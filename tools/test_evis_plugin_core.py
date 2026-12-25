#!/usr/bin/env python3
"""The core of libevis.so inside LLVM's own `opt` and rustc: evis_common, evis_plan, evis_loop_utils, evis_contract and evis_plugin.

    pare_slot.py --slots 1 -- python3 -B tools/test_evis_plugin_core.py [-v] [Class[.test]] ...

The engines belong to other tracks. Here stubs take their place, written into target/e0-core-test/ (which git ignores) and built there from a copy
of llvm-plugin/, also when the real ones exist. So this file tests the core and nothing else. The stubs write down what they are asked, "lower" a loop by marking it,
and two of them do a small rewrite with the tools of evis_loop_utils.cpp, which is then compiled and run against the original.

What is compared with something that was not written for this test: contracts with the frozen reference, canonical JSON and
digests with plan_schema.py, the numbers of the fast mode with the contracts, processor features with LLVM's table read in another way and with this machine.
"""
import copy
import functools
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from evis_opt import plan_schema as ps  # noqa: E402
from pare_alive2 import cases  # noqa: E402

PLUGIN = ROOT / "llvm-plugin"
WORK = ROOT / "target/e0-core-test"
RUN = WORK / f"run/{os.getpid()}"
CORE = ("evis_common.cpp", "evis_plan.cpp", "evis_loop_utils.cpp", "evis_contract.cpp", "evis_plugin.cpp")
FEAT = {n: 1 << i for i, n in enumerate("64bit sse2 ssse3 sse4.1 sse4.2 crc32 popcnt pclmul avx avx2 fma bmi bmi2 adx vpclmulqdq avx512f avx512vl avx512bw gfni".split())}

# -- stubs --------------------------------------------------------------------------------------------------------------------------------

STUB_HEAD = r"""
#include "llvm/ADT/STLExtras.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdlib>
using namespace llvm;
namespace {
std::string envOf(const char *N) { const char *V = std::getenv(N); return V ? V : ""; }
void event(json::Object O) { evis::JsonLog::write(envOf("EVIS_TEST_EVENTS"), std::move(O)); }
}
"""

STUB_VEC = r"""// a stub for tools/test_evis_plugin_core.py
#include "evis_vec.h"
#include "evis_digests.h"
""" + STUB_HEAD + r"""
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"
#include "llvm/Support/MemoryBuffer.h"

namespace evis::vec {

struct PreparedSymbolic { std::string Id; };

std::shared_ptr<PreparedSymbolic> prepareSymbolic(LoopSite &S, const LoweringEntry &E) {
  event(json::Object{{"do", "prepare"}, {"id", E.Id}, {"aa", S.AA != nullptr}});
  if (E.paramBool("refuse_prepare")) {
    S.fail("the turn is not the one that was proved");
    return nullptr;
  }
  auto R = std::make_shared<PreparedSymbolic>();
  R->Id = E.Id;
  return R;
}

// for (i = 0; i < n; ++i) d[i] = s[i] + 1, with a kernel in assembly for whole blocks of 8
static bool increment(LoopSite &S, const LoweringEntry &E) {
  BasicBlock *H = S.L.getHeader();
  auto *I = cast<PHINode>(&H->front());
  auto *C = cast<ICmpInst>(cast<CondBrInst>(H->getTerminator())->getCondition());
  StoreInst *Store = nullptr;
  for (BasicBlock *B : S.L.blocks())
    for (Instruction &X : *B)
      if (auto *T = dyn_cast<StoreInst>(&X))
        Store = T;
  Function &F = S.F;
  Steps By;
  By.set(I, APInt(64, 1));
  Counted Turns;
  if (!Turns.add({Exit{C->getInversePredicate(), Lin::of(C->getOperand(0), 64), Lin::of(C->getOperand(1), 64)}}, By, S.L))
    return S.fail(Turns.Why);
  Module &M = *F.getParent();
  Type *P = PointerType::get(M.getContext(), 0), *I64 = Type::getInt64Ty(M.getContext());
  auto *Kernel = emitAsmKernelFunction(M, "evis_test_inc", "xor eax, eax\n.Lnext:\nmov cl, byte ptr [rsi + rax]\ninc cl\nmov byte ptr [rdi + rax], cl\ninc rax\ncmp rax, rdx\njb .Lnext\nret\n",
                                       FunctionType::get(Type::getVoidTy(M.getContext()), {P, P, I64}, false));
  if (emitAsmKernelFunction(M, "evis_test_inc", "ret", Kernel->getFunctionType()) != Kernel)
    return S.fail("a second copy of the kernel");
  Lin To = Lin::of(F.getArg(0), 64), From = Lin::of(F.getArg(1), 64);
  To.add(I, APInt(64, 1)), From.add(I, APInt(64, 1));
  if (!LinearEmitter::isAddress(To) || !Store)
    return S.fail("not the loop of this test");
  LoopGuard::PreheaderFork Fork(S.L, E.paramBool("every_turn"));
  IRBuilder<> B(Fork.Test->getTerminator());
  LinearEmitter At{B, Fork.At};
  Value *K = B.CreateAnd(Turns.emit(At), B.getInt64(-8)), *D = At.pointer(To), *Src = At.pointer(From);
  Value *Safe = E.paramBool("forward") ? emitForwardApart(B, D, Src, K) : emitApart(B, D, K, Src, K);
  Value *Ok = B.CreateAnd(B.CreateICmpUGE(K, B.getInt64(16)), Safe);
  BasicBlock *Fast = BasicBlock::Create(M.getContext(), "fast", &F, Fork.Rest);
  IRBuilder<>(Fast).CreateCall(Kernel, {D, Src, K});
  Fork.close(Ok, Fast, Fast, K, By);
  LoopGuard::markLoweredLoop(S.L);
  return true;
}

bool lowerSymbolic(LoopSite &S, const LoweringEntry &E, PreparedSymbolic *Known) {
  event(json::Object{{"do", "lower"}, {"id", E.Id}, {"known", Known && Known->Id == E.Id}, {"aa", S.AA != nullptr}});
  if (E.paramBool("refuse"))
    return S.fail("refused by the test");
  if (E.paramStr("do") == "increment")
    return increment(S, E);
  if (E.paramStr("do") == "break") { // a mistake of an engine
    S.L.getHeader()->getTerminator()->eraseFromParent();
    return true;
  }
  if (E.paramStr("do") == "kill") // changes the numbers of all blocks behind it
    new UnreachableInst(S.F.getContext(), BasicBlock::Create(S.F.getContext(), "dead", &S.F, S.L.getHeader()));
  LoopGuard::markLoweredLoop(S.L);
  return true;
}

bool lowerPixel(LoopSite &S, const PixelKernelEntry &K) {
  event(json::Object{{"do", "pixel"}, {"name", K.Name}, {"formula", K.Formula}, {"function", S.F.getName()}});
  if (pixelFormula(S) != K.Formula)
    return S.fail("another formula");
  LoopGuard::markLoweredLoop(S.L);
  return true;
}

// "stores <n>" for a loop with n stores of bytes
std::string pixelFormula(LoopSite &S) {
  unsigned N = 0;
  for (BasicBlock *B : S.L.blocks())
    for (Instruction &I : *B)
      if (auto *T = dyn_cast<StoreInst>(&I))
        N += T->getValueOperand()->getType()->isIntegerTy(8);
  return N ? "stores " + std::to_string(N) : "";
}

void surveySymbolic(Module &, FunctionAnalysisManager &, const FunctionFingerprint &, StringRef Hook, StringRef Dir) { event(json::Object{{"do", "survey_vec"}, {"hook", Hook}, {"to", Dir}}); }
void surveySymbolicFunction(Function &F, FunctionAnalysisManager &, const FunctionFingerprint &FP, StringRef Hook, StringRef Dir) {
  event(json::Object{{"do", "survey_vec"}, {"hook", Hook}, {"to", Dir}, {"function", F.getName()}, {"ir", FP.own(F)}});
}
void surveyPixel(Module &, StringRef Path) { event(json::Object{{"do", "survey_pixel"}, {"to", Path}}); }
void surveyPixelFunction(Function &F, StringRef Path) { event(json::Object{{"do", "survey_pixel"}, {"to", Path}, {"function", F.getName()}}); }

// -- questions to the core that no pass asks -------------------------------------------------------------------------------------------------

static void bounds(Module &M) {
  LLVMContext &C = M.getContext();
  Type *I8 = Type::getInt8Ty(C), *I64 = Type::getInt64Ty(C);
  for (CmpInst::Predicate P : {CmpInst::ICMP_EQ, CmpInst::ICMP_ULT, CmpInst::ICMP_ULE, CmpInst::ICMP_UGT, CmpInst::ICMP_UGE, CmpInst::ICMP_NE, CmpInst::ICMP_SLT})
    for (int DA : {0, 1, -1, 2, 3, -3, 7, -128})
      for (int DB : {0, 1, -1, 3, -5}) {
        const std::string Name = ("bound_" + CmpInst::getPredicateName(P) + "_" + Twine(DA + 128) + "_" + Twine(DB + 128)).str();
        auto *F = Function::Create(FunctionType::get(I64, {I8, I8}, false), GlobalValue::ExternalLinkage, Name, M);
        Value *A = F->getArg(0), *B = F->getArg(1);
        auto X = Bound::of(Exit{P, Lin::of(A, 8), Lin::of(B, 8)}, [&](const Lin &L) -> std::optional<APInt> {
          APInt R(8, 0);
          for (auto &[V, K] : L.T)
            R += K * APInt(8, uint64_t(V == A ? DA : DB), true);
          return R;
        });
        if (!X) {
          F->eraseFromParent();
          continue;
        }
        IRBuilder<> E(BasicBlock::Create(C, "", F));
        const Now At;
        LinearEmitter L{E, At};
        E.CreateRet(X->emit(L));
        event(json::Object{{"bound", Name}, {"predicate", CmpInst::getPredicateName(P)}, {"da", DA}, {"db", DB}, {"kind", int(X->Kind)}});
      }
  for (bool Forward : {false, true}) {
    auto *F = Function::Create(FunctionType::get(Type::getInt1Ty(C), {I8, I8, I8, I8}, false), GlobalValue::ExternalLinkage, Forward ? "forward_apart" : "apart", M);
    IRBuilder<> E(BasicBlock::Create(C, "", F));
    E.CreateRet(Forward ? emitForwardApart(E, F->getArg(0), F->getArg(2), F->getArg(1)) : emitApart(E, F->getArg(0), F->getArg(1), F->getArg(2), F->getArg(3)));
  }
}

PreservedAnalyses EvisVecKernelsPass::run(Module &M, ModuleAnalysisManager &MAM) {
  auto &FAM = MAM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
  const std::string Unit = envOf("EVIS_TEST_UNIT"), Arg = envOf("EVIS_TEST_ARG");
  SmallVector<Function *> All;
  for (Function &F : M)
    if (!F.isDeclaration())
      All.push_back(&F);
  if (Unit == "digests")
    event(json::Object{{"vec", evisVecSourceKey()}, {"seq", evisSeqKernelDigest()}, {"id", evisPluginBuildId()}});
  if (Unit == "bounds")
    bounds(M);
  if (Unit == "canonical") {
    auto Text = MemoryBuffer::getFile(Arg);
    SmallVector<StringRef, 0> Lines;
    (*Text)->getBuffer().split(Lines, '\n', -1, false);
    for (StringRef L : Lines) {
      auto V = json::parse(L);
      if (!V) {
        event(json::Object{{"error", toString(V.takeError())}});
        continue;
      }
      event(json::Object{{"text", canonicalJson(*V)}, {"whole", canonicalJson(*V, "")}, {"sha", sha256Hex(canonicalJson(*V))}});
    }
  }
  if (Unit == "scope") { // would a PassBuilder of our own get our passes?
    auto Ours = [] {
      PassBuilder PB;
      llvmGetPassPluginInfo().RegisterPassBuilderCallbacks(PB);
      std::string S;
      raw_string_ostream OS(S);
      PB.buildPerModuleDefaultPipeline(OptimizationLevel::O2).printPipeline(OS, [](StringRef N) { return N; });
      return S.find("evis::") != std::string::npos;
    };
    const bool Outside = Ours();
    bool Inside, Nested;
    {
      InternalPipelineScope A;
      {
        InternalPipelineScope B;
        Inside = Ours();
      }
      Nested = Ours(); // still in the first one
    }
    event(json::Object{{"before", Outside}, {"inside", Inside}, {"nested", Nested}, {"after", Ours()}});
  }
  if (Unit == "fingerprints") {
    const FunctionFingerprint New(M), X86(M, FunctionFingerprint::Scheme::PareX86), Hints(M, FunctionFingerprint::Scheme::PareHints);
    for (Function *F : All)
      event(json::Object{{"function", F->getName()}, {"evis", New.own(*F)}, {"x86", X86.own(*F)}, {"hints", Hints.transitive(*F, OptimizationLevel::O3)}, {"deep", New.transitive(*F, OptimizationLevel::O3)}});
    for (Function *F : All) { // asked again after a change, and after the change is taken back
      const std::string Was = New.own(*F);
      Instruction *I = BinaryOperator::CreateAdd(ConstantInt::get(Type::getInt32Ty(M.getContext()), 1), ConstantInt::get(Type::getInt32Ty(M.getContext()), 2), "", F->getEntryBlock().getTerminator()->getIterator());
      New.forget(*F);
      const std::string Then = New.own(*F);
      I->eraseFromParent();
      New.forget(*F);
      event(json::Object{{"again", F->getName()}, {"differs", Then != Was}, {"same", New.own(*F) == Was}});
    }
  }
  bool Changed = Unit == "bounds";
  for (Function *F : All) {
    if (Unit == "features") {
      const TargetFeatures &T = TargetFeatures::of(*F);
      event(json::Object{{"function", F->getName()}, {"mask", int64_t(T.Mask)}, {"enabled", json::Array(T.Enabled)}, {"json", T.Json}, {"dq", T.hasByName("avx512dq")}, {"plus_dq", T.hasByName("+avx512dq")},
             {"same", &T == &TargetFeatures::of(*F)}});
    }
    if (Unit == "eligible") {
      DominatorTree DT(*F);
      LoopInfo LI(DT);
      event(json::Object{{"function", F->getName()}, {"plain", isFunctionEligible(*F)}, {"small", isFunctionEligible(*F, true)}, {"strict", isFunctionEligible(*F, true, false)},
             {"entry", LI.empty() ? json::Value(nullptr) : json::Value(isStandardLoopEntry(**LI.begin()))}});
    }
    if (Unit == "peel") {
      DominatorTree DT(*F);
      LoopInfo LI(DT);
      std::string Why;
      if (LI.empty())
        continue;
      if (LoopGuard::canPeelLoop(**LI.begin(), Why))
        LoopGuard::peelLoop(**LI.begin(), unsigned(std::atoi(Arg.c_str())), DT, LI), Changed = true;
      event(json::Object{{"function", F->getName()}, {"why", Why}});
    }
    if (Unit == "outline") {
      SmallVector<BasicBlock *> Out;
      for (BasicBlock &B : *F)
        if (B.getName().starts_with("out"))
          Out.push_back(&B);
      if (Out.empty())
        continue;
      DominatorTree DT(*F);
      OutlineOptions O;
      O.Suffix = "cold";
      O.PreserveMost = O.ColdStub = true;
      OutlineResult R = Outliner::extractRegion(*F, Out, DT, O);
      event(json::Object{{"function", F->getName()}, {"why", R.Why}, {"made", R.Fn ? json::Value(R.Fn->getName()) : json::Value(nullptr)}, {"most", R.UsedPreserveMost}, {"tree", DT.verify()}});
      Changed |= R.Fn != nullptr;
    }
    if (Unit == "rehearse") {
      const size_t Functions = M.size();
      std::string Good, Bad;
      bool Fine, Broken;
      {
        CloneRehearsal R(*F, &FAM);
        const LoopInfo &LI = FAM.getResult<LoopAnalysis>(R.fn());
        if (!LI.empty())
          LoopGuard::peelLoop(**LI.begin(), 2, FAM.getResult<DominatorTreeAnalysis>(R.fn()), LI);
        Function *Extra = Function::Create(FunctionType::get(Type::getVoidTy(M.getContext()), false), GlobalValue::InternalLinkage, "extra", M);
        ReturnInst::Create(M.getContext(), BasicBlock::Create(M.getContext(), "", Extra));
        IRBuilder<>(&*R.fn().getEntryBlock().getFirstInsertionPt()).CreateCall(Extra);
        R.track(Extra);
        Fine = R.verify(Good);
      }
      {
        CloneRehearsal R(*F, &FAM);
        FAM.getResult<LoopAnalysis>(R.fn());
        Broken = !R.verify(Bad, /*InjectFault=*/true);
      }
      event(json::Object{{"function", F->getName()}, {"fine", Fine}, {"broken", Broken}, {"why", Bad}, {"left", int64_t(M.size() - Functions)}});
    }
  }
  return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

} // namespace evis::vec
"""
STUB_SEQ = r"""// a stub for tools/test_evis_plugin_core.py
#include "evis_seq.h"
#include "evis_digests.h"
""" + STUB_HEAD + r"""
#include "llvm/IR/IntrinsicInst.h"

namespace evis {
std::string legacySeqLowerDigest() { return std::string(64, 'b'); }
std::string legacySeqParsersDigest() { return std::string(64, 'c'); }
} // namespace evis

namespace evis::seq {

// Eight bytes at a time while none of them is a line feed: the gate of the parsers, with copies of the first turns
static bool scan(LoopSite &S, const LoweringEntry &E) {
  BasicBlock *H = S.L.getHeader();
  auto *P = cast<PHINode>(&H->front());
  auto *Hash = cast<PHINode>(P->getNextNode());
  auto *C = cast<ICmpInst>(cast<CondBrInst>(H->getTerminator())->getCondition());
  Steps By;
  By.set(P, APInt(64, 1));
  By.set(Hash, APInt(32, 3));
  Counted Turns;
  if (!Turns.add({Exit{C->getPredicate(), Lin::of(C->getOperand(0), 64), Lin::of(C->getOperand(1), 64)}}, By, S.L))
    return S.fail(Turns.Why);
  std::string Why;
  if (!LoopGuard::canPeelLoop(S.L, Why))
    return S.fail(Why);
  LoopGuard::TurnGate G(S.L, S.DT, S.LI, DebugLoc(), unsigned(E.paramInt("peel")), unsigned(E.paramInt("again")));
  LinearEmitter At{G.B, G.P.At};
  Value *Due = G.B.CreateICmpUGE(Turns.emit(At), G.B.getInt64(8)), *Here = At.pointer(Lin::of(P, 64));
  BasicBlock *Visit = G.block("visit"), *Go = G.block("go");
  G.B.SetInsertPoint(Visit);
  Value *V = G.B.CreateAlignedLoad(FixedVectorType::get(G.B.getInt8Ty(), 8), Here, Align(1));
  Value *Hit = G.B.CreateBitCast(G.B.CreateICmpEQ(V, G.B.CreateVectorSplat(8, G.B.getInt8(10))), G.B.getInt8Ty());
  Value *K = G.B.CreateZExt(G.B.CreateBinaryIntrinsic(Intrinsic::cttz, Hit, G.B.getFalse()), G.B.getInt64Ty());
  G.B.CreateCondBr(G.B.CreateICmpNE(K, G.B.getInt64(0)), Go, G.No);
  G.leave(Go, K, 8, By);
  G.close(Visit, Due);
  LoopGuard::markLoweredLoop(S.L);
  return true;
}

bool lowerSingle(LoopSite &S, const LoweringEntry &E, FunctionAnalysisManager &, FunctionPassManager *Polish) {
  json::Array Loads;
  for (LoadInst *L : S.Loads)
    Loads.push_back(L ? json::Value(L->getName()) : json::Value(nullptr));
  event(json::Object{{"do", "lower"}, {"id", E.Id}, {"loads", std::move(Loads)}, {"polish", Polish != nullptr}});
  if (E.paramBool("refuse"))
    return S.fail("refused by the test");
  if (E.paramStr("do") == "scan")
    return scan(S, E);
  LoopGuard::markLoweredLoop(S.L);
  return true;
}

bool lowerParserRunGroup(Function &, Loop &L, DominatorTree &, LoopInfo &, const TargetFeatures &, AAResults &, LoadInst *Byte, ArrayRef<const LoweringEntry *> Group, MutableArrayRef<std::string> Why) {
  json::Array Ids;
  bool Any = false;
  for (size_t I = 0; I < Group.size(); ++I) {
    Ids.push_back(Group[I]->Id);
    if (Group[I]->paramBool("refuse"))
      Why[I] = "refused by the test";
    else
      Any = true;
  }
  event(json::Object{{"do", "group"}, {"ids", std::move(Ids)}, {"load", Byte->getName()}});
  if (Any)
    LoopGuard::markLoweredLoop(L);
  return Any;
}

bool tryOptInVecPrefix(Function &F, FunctionAnalysisManager &, FunctionPassManager &, const SmallPtrSetImpl<const BasicBlock *> &Claimed) {
  std::vector<std::string> Names;
  for (const BasicBlock *B : Claimed)
    Names.push_back(B->getName().str());
  llvm::sort(Names);
  event(json::Object{{"do", "opt_in"}, {"function", F.getName()}, {"claimed", json::Array(Names)}});
  if (envOf("EVIS_TEST_ADD") != "1")
    return false;
  auto *New = Function::Create(FunctionType::get(Type::getVoidTy(F.getContext()), false), GlobalValue::InternalLinkage, F.getName() + ".new", *F.getParent());
  ReturnInst::Create(F.getContext(), BasicBlock::Create(F.getContext(), "", New));
  IRBuilder<>(&*F.getEntryBlock().getFirstInsertionPt()).CreateCall(New);
  return true;
}

static json::Object about(Function &F, const FunctionFingerprint &FP) {
  DominatorTree DT(F);
  LoopInfo LI(DT);
  json::Object Heads;
  int64_t N = 0;
  for (BasicBlock &B : F) {
    if (LI.isLoopHeader(&B))
      Heads[B.hasName() ? B.getName().str() : std::to_string(N)] = N;
    ++N;
  }
  return json::Object{{"ir", FP.own(F)}, {"heads", std::move(Heads)}};
}

void SeqSurvey::tables(Module &M) { event(json::Object{{"do", "tables"}, {"module", M.getModuleIdentifier()}}); }
void SeqSurvey::lower(Function &F, const FunctionFingerprint &FP) { Functions[F.getName().str()] = about(F, FP); }
void SeqSurvey::parsers(Function &F, FunctionAnalysisManager &, const FunctionFingerprint &FP) { Parsers[F.getName().str()] = about(F, FP); }
void SeqSurvey::write(const Module &M, StringRef Hook, StringRef LowerDir, StringRef ParsersDir) {
  for (auto [Dir, What] : {std::make_pair(LowerDir, &Functions), std::make_pair(ParsersDir, &Parsers)})
    if (!Dir.empty())
      JsonLog::write((Dir + "/survey.json").str(), json::Object{{"module", M.getModuleIdentifier()}, {"hook", Hook}, {"functions", json::Object(*What)}});
  *this = SeqSurvey();
}
void surveyLowerModule(Module &M, const FunctionFingerprint &FP, StringRef Hook, StringRef Dir) {
  SeqSurvey S;
  for (Function &F : M)
    if (!F.isDeclaration())
      S.lower(F, FP);
  S.write(M, Hook, Dir, "");
}
void surveyParsersModule(Module &M, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, StringRef Hook, StringRef Dir) {
  SeqSurvey S;
  for (Function &F : M)
    if (!F.isDeclaration())
      S.parsers(F, FAM, FP);
  S.write(M, Hook, "", Dir);
}
void surveyVecPrefixFunction(Function &F, FunctionAnalysisManager &, FunctionPassManager &, StringRef To) { event(json::Object{{"do", "survey_prefix"}, {"function", F.getName()}, {"to", To}}); }

PreservedAnalyses EvisSeqKernelsPass::run(Module &, ModuleAnalysisManager &) {
  event(json::Object{{"do", "seq_kernels"}});
  return PreservedAnalyses::all();
}

} // namespace evis::seq
"""

STUB_HINTS = r"""// a stub for tools/test_evis_plugin_core.py
#include "evis_hints.h"
""" + STUB_HEAD + r"""
namespace evis::hints {

struct HintsLinkState { int Seen = 0; };
std::shared_ptr<HintsLinkState> makeHintsLinkState() { return std::make_shared<HintsLinkState>(); }

EvisClangGuardPass::EvisClangGuardPass(FunctionPassManager C) : Cleanup(std::move(C)) {}
PreservedAnalyses EvisClangGuardPass::run(Module &, ModuleAnalysisManager &) {
  event(json::Object{{"do", "guard"}});
  return PreservedAnalyses::all();
}

EvisHintsPass::EvisHintsPass(OptimizationLevel L, FunctionPassManager C, bool Rewrite, std::shared_ptr<HintsLinkState> Link)
    : Level(L), Cleanup(std::make_shared<FunctionPassManager>(std::move(C))), Rewrite(Rewrite), Link(std::move(Link)) {}
PreservedAnalyses EvisHintsPass::run(Module &, ModuleAnalysisManager &) {
  event(json::Object{{"do", "hints"}, {"rewrite", Rewrite}, {"link", Link != nullptr}});
  return PreservedAnalyses::all();
}
PreservedAnalyses EvisHintsPass::run(Function &F, FunctionAnalysisManager &) {
  ++Link->Seen;
  event(json::Object{{"do", "hints"}, {"function", F.getName()}, {"link", Link != nullptr}});
  return PreservedAnalyses::all();
}
PreservedAnalyses EvisHintsLinkEndPass::run(Module &, ModuleAnalysisManager &) {
  event(json::Object{{"do", "hints_end"}, {"seen", Link->Seen}});
  return PreservedAnalyses::all();
}

AntiSlpConfig AntiSlpConfig::from(const EvisConfig &C) {
  AntiSlpConfig R;
  R.Enabled = C.AntiSlp.Mode != EvisConfig::AntiSlpMode::Off;
  R.Speculative = C.AntiSlp.Mode == EvisConfig::AntiSlpMode::Auto;
  R.Target64Bit = C.AntiSlp.Width64;
  R.Target32Bit = C.AntiSlp.Width32;
  return R;
}
class AntiSlpVeto {};
std::shared_ptr<AntiSlpVeto> registerAntiSlpVeto(PassBuilder &, const AntiSlpConfig &C) {
  event(json::Object{{"do", "veto"}, {"auto", C.Speculative}, {"words", C.Target32Bit}});
  return std::make_shared<AntiSlpVeto>();
}
PreservedAnalyses EvisAntiSlpPass::run(Function &F, FunctionAnalysisManager &) {
  event(json::Object{{"do", "anti_slp"}, {"function", F.getName()}, {"veto", Veto != nullptr}});
  return PreservedAnalyses::all();
}
PreservedAnalyses EvisTracePass::run(Module &, ModuleAnalysisManager &) {
  event(json::Object{{"do", "trace"}});
  return PreservedAnalyses::all();
}

} // namespace evis::hints
"""

# -- programs ----------------------------------------------------------------------------------------------------------------------------------

LAYOUT = 'target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"\n'
LINUX = LAYOUT + 'target triple = "x86_64-unknown-linux-gnu"\n'

LOOPS = LINUX + """
define i64 @inc(ptr %d, ptr %s, i64 %n) {
entry:
  br label %head
head:
  %i = phi i64 [ 0, %entry ], [ %j, %body ]
  %c = icmp ult i64 %i, %n
  br i1 %c, label %body, label %exit
body:
  %p = getelementptr i8, ptr %s, i64 %i
  %v = load i8, ptr %p
  %w = add i8 %v, 1
  %q = getelementptr i8, ptr %d, i64 %i
  store i8 %w, ptr %q
  %j = add i64 %i, 1
  br label %head
exit:
  ret i64 %i
}
define i64 @scan(ptr %p0, ptr %end) {
entry:
  br label %head
head:
  %p = phi ptr [ %p0, %entry ], [ %next, %body ]
  %h = phi i32 [ 7, %entry ], [ %h2, %body ]
  %done = icmp eq ptr %p, %end
  br i1 %done, label %exit, label %test
test:
  %byte = load i8, ptr %p
  %stop = icmp eq i8 %byte, 10
  br i1 %stop, label %found, label %body
body:
  %next = getelementptr i8, ptr %p, i64 1
  %h2 = add i32 %h, 3
  br label %head
found:
  %a = ptrtoint ptr %p to i64
  %a2 = add i64 %a, 1000000
  br label %exit
exit:
  %r = phi i64 [ 5, %head ], [ %a2, %found ]
  %k = zext i32 %h to i64
  %m = mul i64 %k, 1000003
  %t = xor i64 %r, %m
  ret i64 %t
}
define i64 @nest(ptr %s, i64 %n, i64 %m) {
entry:
  br label %outer
outer:
  %i = phi i64 [ 0, %entry ], [ %i2, %latch ]
  %sum = phi i64 [ 1, %entry ], [ %sum3, %latch ]
  %c = icmp ult i64 %i, %n
  br i1 %c, label %inner, label %exit
inner:
  %j = phi i64 [ 0, %outer ], [ %j2, %inner2 ]
  %sum2 = phi i64 [ %sum, %outer ], [ %sum4, %inner2 ]
  %c2 = icmp ult i64 %j, %m
  br i1 %c2, label %inner2, label %latch
inner2:
  %x = add i64 %i, %j
  %y = and i64 %x, 63
  %p = getelementptr i8, ptr %s, i64 %y
  %v = load i8, ptr %p
  %v2 = zext i8 %v to i64
  %mix = mul i64 %sum2, 31
  %sum4 = add i64 %mix, %v2
  %j2 = add i64 %j, 1
  %bad = icmp eq i8 %v, 13
  br i1 %bad, label %exit, label %inner
latch:
  %sum3 = xor i64 %sum2, %i
  %i2 = add i64 %i, 1
  br label %outer
exit:
  %r = phi i64 [ %sum, %outer ], [ %sum4, %inner2 ]
  ret i64 %r
}
define i64 @pick(ptr %s, i64 %n) {
entry:
  br label %head
head:
  %i = phi i64 [ 0, %entry ], [ %i2, %latch ]
  %st = phi i64 [ 0, %entry ], [ %st2, %latch ]
  %p = getelementptr i8, ptr %s, i64 %i
  %v = load i8, ptr %p
  switch i8 %v, label %latch [ i8 1, label %one
                               i8 2, label %two
                               i8 3, label %exit
                               i8 4, label %exit ]
one:
  %a = add i64 %st, 5
  br label %latch
two:
  %b = mul i64 %st, 3
  br label %latch
latch:
  %st2 = phi i64 [ %st, %head ], [ %a, %one ], [ %b, %two ]
  %i2 = add i64 %i, 1
  %more = icmp ult i64 %i2, %n
  br i1 %more, label %head, label %exit
exit:
  %r = phi i64 [ %i, %head ], [ %i, %head ], [ %st2, %latch ]
  ret i64 %r
}
"""

LOOPS_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
uint64_t inc(uint8_t *, uint8_t *, uint64_t), old_inc(uint8_t *, uint8_t *, uint64_t);
uint64_t scan(uint8_t *, uint8_t *), old_scan(uint8_t *, uint8_t *);
uint64_t nest(uint8_t *, uint64_t, uint64_t), old_nest(uint8_t *, uint64_t, uint64_t);
uint64_t pick(uint8_t *, uint64_t), old_pick(uint8_t *, uint64_t);
#define CHECK(X) do { if (!(X)) { printf("round %d: %s\n", round, #X); return 1; } } while (0)
int main(void) {
  static uint8_t a[512], b[512];
  srand(1);
  for (int round = 0; round < 60000; ++round) {
    int kinds = 1 + rand() % 4 == 1 ? 256 : 1 + rand() % 20;
    for (int i = 0; i < 512; ++i) a[i] = b[i] = rand() % kinds;
    uint64_t n = rand() % 3 ? rand() % 24 : rand() % 200, d = rand() % 250, s = rand() % 250;
    CHECK(inc(a + d, a + s, n) == old_inc(b + d, b + s, n));
    CHECK(!memcmp(a, b, sizeof a));
    CHECK(scan(a + s, a + s + n) == old_scan(a + s, a + s + n));
    CHECK(nest(a + s, n % 9, d % 9) == old_nest(a + s, n % 9, d % 9));
    CHECK(pick(a + s, n) == old_pick(a + s, n));
  }
  puts("ok");
  return 0;
}
"""

# %one and %two stand beside each other, %inner stands in %outer
CLAIMS = LINUX + """
define void @f(ptr %d, i64 %n) {
entry:
  br label %one
one:
  %i = phi i64 [ 0, %entry ], [ %i2, %one ]
  %p = getelementptr i8, ptr %d, i64 %i
  %a = load i8, ptr %p
  %b = load i8, ptr %d
  store i8 %b, ptr %p
  %i2 = add i64 %i, 1
  %c = icmp ult i64 %i2, %n
  br i1 %c, label %one, label %two
two:
  %j = phi i64 [ 0, %one ], [ %j2, %two ]
  %q = getelementptr i8, ptr %d, i64 %j
  %e = load i8, ptr %q
  %e2 = add i8 %e, 3
  store i8 %e2, ptr %q
  store i8 %e, ptr %d
  %j2 = add i64 %j, 1
  %c2 = icmp ult i64 %j2, %n
  br i1 %c2, label %two, label %outer
outer:
  %k = phi i64 [ 0, %two ], [ %k2, %latch ]
  br label %inner
inner:
  %l = phi i64 [ 0, %outer ], [ %l2, %inner ]
  %at = add i64 %k, %l
  %r = getelementptr i32, ptr %d, i64 %at
  store i32 5, ptr %r
  %l2 = add i64 %l, 1
  %c3 = icmp ult i64 %l2, %n
  br i1 %c3, label %inner, label %latch
latch:
  %k2 = add i64 %k, 1
  %c4 = icmp ult i64 %k2, %n
  br i1 %c4, label %outer, label %exit
exit:
  ret void
}
define void @g(ptr %d, i64 %n) {
entry:
  br label %only
only:
  %i = phi i64 [ 0, %entry ], [ %i2, %only ]
  %p = getelementptr i16, ptr %d, i64 %i
  store i16 9, ptr %p
  %i2 = add i64 %i, 1
  %c = icmp ult i64 %i2, %n
  br i1 %c, label %only, label %exit
exit:
  ret void
}
"""
HEADS = {"one": 1, "two": 2, "outer": 3, "inner": 4, "only": 1}

FACTS = LINUX + """
declare void @grow(ptr)
declare void @panic() noreturn
declare i32 @llvm.x86.sse42.crc32.32.8(i32, i8)
define i64 @f(ptr %s, i64 %n, i64 %cap, ptr %out, i32 %crc0) {
entry:
  br label %outer
outer:
  %i = phi i64 [ 0, %entry ], [ %i2, %latch ]
  %c = icmp ult i64 %i, %n
  br i1 %c, label %inner, label %exit
inner:
  %j = phi i64 [ 0, %outer ], [ %j2, %push ]
  %p = getelementptr i8, ptr %s, i64 %j
  %v = load i8, ptr %p
  switch i8 %v, label %check [ i8 1, label %latch
                               i8 2, label %exit
                               i8 3, label %bad ]
check:
  %full = icmp eq i64 %j, %cap
  br i1 %full, label %more, label %push
more:
  call void @grow(ptr %out)
  br label %push
push:
  %q = getelementptr i32, ptr %out, i64 %j
  %w = zext i8 %v to i32
  store i32 %w, ptr %q
  %j2 = add i64 %j, 1
  br label %inner
latch:
  %i2 = add i64 %i, 1
  br label %outer
bad:
  br label %worse
worse:
  call void @panic()
  unreachable
exit:
  br label %sum
sum:
  %k = phi i64 [ 0, %exit ], [ %k2, %sum ]
  %crc = phi i32 [ %crc0, %exit ], [ %crc2, %sum ]
  %p3 = getelementptr i8, ptr %s, i64 %k
  %b = load i8, ptr %p3
  %crc2 = call i32 @llvm.x86.sse42.crc32.32.8(i32 %crc, i8 %b)
  %k2 = add i64 %k, 1
  %c3 = icmp ult i64 %k2, %n
  br i1 %c3, label %sum, label %pix
pix:
  %m = phi i64 [ 0, %sum ], [ %m2, %pix ]
  %p4 = getelementptr i8, ptr %s, i64 %m
  %b4 = load i8, ptr %p4
  %b5 = xor i8 %b4, 1
  %q4 = getelementptr i8, ptr %out, i64 %m
  store i8 %b5, ptr %q4
  %m2 = add i64 %m, 1
  %c4 = icmp ult i64 %m2, %n
  br i1 %c4, label %pix, label %flt
flt:
  %x = phi i64 [ 0, %pix ], [ %x2, %flt ]
  %acc = phi double [ 0.0, %pix ], [ %acc2, %flt ]
  %p5 = getelementptr double, ptr %out, i64 %x
  %b6 = load double, ptr %p5
  %vec = load <4 x float>, ptr %out
  store <4 x float> %vec, ptr %s
  %acc2 = fadd double %acc, %b6
  %x2 = add i64 %x, 1
  %c5 = icmp ult i64 %x2, %n
  br i1 %c5, label %flt, label %end
end:
  %z = zext i32 %crc2 to i64
  ret i64 %z
}
"""

# Something of everything, and a lot of the standard library through it
RUST = r"""
#![crate_type = "lib"]
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;

#[inline(never)] fn step(x: u32, b: u8) -> u32 { (x >> 8) ^ TABLE[((x ^ b as u32) & 255) as usize] }
const fn table() -> [u32; 256] { let mut t = [0; 256]; let mut i = 0; while i < 256 { let mut c = i as u32; let mut k = 0;
    while k < 8 { c = if c & 1 != 0 { (c >> 1) ^ 0xedb88320 } else { c >> 1 }; k += 1; } t[i] = c; i += 1; } t }
static TABLE: [u32; 256] = table();
#[inline(never)] fn weigh(s: &[u8]) -> u64 { let mut n = 0u64; for &b in s { n = n.wrapping_mul(31).wrapping_add(b as u64); } n }

#[no_mangle] pub fn crc(s: &[u8]) -> u32 { let mut c = !0; for &b in s { c = step(c, b); } !c }
#[no_mangle] pub fn sum(s: &[u8]) -> u64 { s.iter().map(|&x| x as u64).sum() }
#[no_mangle] pub fn dot(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() }
#[no_mangle] pub fn find(s: &[u8], x: u8) -> Option<usize> { s.iter().position(|&b| b == x) }
#[no_mangle] pub fn invert(s: &mut [u8]) { for b in s { *b = !*b; } }
#[no_mangle] pub fn gray(d: &mut [u8], s: &[u8]) { for (o, p) in d.iter_mut().zip(s.chunks_exact(3)) { *o = ((p[0] as u32 * 77 + p[1] as u32 * 150 + p[2] as u32 * 29) >> 8) as u8; } }
#[no_mangle] pub fn keep(s: &[u8]) -> Vec<u8> { let mut v = Vec::new(); for &b in s { if b != b' ' { v.push(b); } } v }
#[no_mangle] pub fn lines(s: &[u8]) -> Vec<u64> { s.split(|&b| b == b'\n').map(weigh).collect() }
#[no_mangle] pub fn matrix(a: &[f64; 64], b: &[f64; 64]) -> [f64; 64] { let mut c = [0.0; 64]; for i in 0..8 { for j in 0..8 { for k in 0..8 { c[i * 8 + j] += a[i * 8 + k] * b[k * 8 + j]; } } } c }
#[no_mangle] pub fn words(s: &str) -> BTreeMap<String, usize> { let mut m = BTreeMap::new(); for w in s.split_whitespace() { *m.entry(w.to_lowercase()).or_insert(0) += 1; } m }
#[no_mangle] pub fn count(s: &[u32]) -> HashMap<u32, u32> { let mut m = HashMap::new(); for &x in s { *m.entry(x).or_insert(0) += 1; } m }
#[no_mangle] pub fn sorted(mut s: Vec<(u32, String)>) -> Vec<(u32, String)> { s.sort(); s.dedup(); s }
#[no_mangle] pub fn quick(s: &mut [u64]) { s.sort_unstable(); }
#[no_mangle] pub fn show(m: &BTreeMap<String, Vec<f64>>) -> String { let mut o = String::new(); for (k, v) in m { write!(o, "{k:>8}={v:?};").unwrap(); } o }
#[no_mangle] pub fn number(s: &str) -> Result<i64, std::num::ParseIntError> { s.split(',').map(|x| x.trim().parse::<i64>()).sum() }
#[no_mangle] pub fn bigmul(a: &[u64], b: &[u64], r: &mut [u64]) { for (i, &x) in a.iter().enumerate() { let mut c = 0u128; for (j, &y) in b.iter().enumerate() {
    let t = x as u128 * y as u128 + r[i + j] as u128 + c; r[i + j] = t as u64; c = t >> 64; } r[i + b.len()] = c as u64; } }
#[no_mangle] pub fn escape(s: &str) -> String { let mut o = String::with_capacity(s.len()); for c in s.chars() { match c { '"' => o.push_str("\\\""), '\\' => o.push_str("\\\\"), '\n' => o.push_str("\\n"), c if c < ' ' => { write!(o, "\\u{:04x}", c as u32).unwrap() }, c => o.push(c) } } o }
"""

# -- tools ----------------------------------------------------------------------------------------------------------------------------------------


def sha(x):
    return hashlib.sha256(x if isinstance(x, bytes) else x.encode()).hexdigest()


def run(cmd, env=None, ok=True, **kw):
    """The environment without a variable of any plugin, plus `env`."""
    clean = {k: v for k, v in os.environ.items() if not re.match(r"EVIS_(?!SLOT|WORKERS|CPP|BUILD)|PARE_(?!LLVM|RUST|WORKERS|BUILD)", k)}
    r = subprocess.run([str(c) for c in cmd], env={**clean, **{k: str(v) for k, v in (env or {}).items()}}, capture_output=True, text=True, **kw)
    if ok and r.returncode:
        raise AssertionError(f"{' '.join(map(str, cmd))[:300]}\nexit {r.returncode}\n{r.stdout[-3000:]}\n{r.stderr[-6000:]}")
    return r


@functools.cache
def dev():
    return Path(run([PLUGIN / "fetch_headers.sh"]).stdout.split()[-1])


@functools.cache
def sysroot():
    return Path(run(["rustc", "--print", "sysroot"]).stdout.strip())


def put(path, data):
    """Whole or not at all, and not if it is there already."""
    if path.exists() and path.read_bytes() == data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def tool(name):
    return dev() / "bin" / name


def llvm(name, *args, **kw):
    kw["env"] = {"LD_LIBRARY_PATH": sysroot() / "lib", **(kw.get("env") or {})}
    return run([tool(name), *args], **kw)


@functools.cache
def evis():
    """libevis.so from the files under test, with stubs for the engines. Only what differs is written, so several tests may do this at once."""
    to = WORK / "llvm-plugin"
    want = {f"{d}/{f.name}": f.read_bytes() for d in ("src", "include", "evis") for f in (PLUGIN / d).iterdir() if f.is_file() and (d != "evis" or f.suffix != ".cpp" or f.name in CORE)}
    want |= {f: (PLUGIN / f).read_bytes() for f in ("build_evis.sh", "fetch_headers.sh")}
    want |= {"evis/evis_vec.cpp": STUB_VEC.encode(), "evis/evis_seq.cpp": STUB_SEQ.encode(), "evis/evis_hints.cpp": STUB_HINTS.encode()}
    for f in to.rglob("*"):
        if f.is_file() and str(f.relative_to(to)) not in want and not f.name.endswith(".tmp"):
            f.unlink(missing_ok=True)
    for name, data in want.items():
        put(to / name, data)
    for f in ("build_evis.sh", "fetch_headers.sh"):
        (to / f).chmod(0o755)
    return Path(run([to / "build_evis.sh", WORK]).stdout.split()[-1])


# Captured on d738878 after byte-for-byte parity with the standalone extractor.
# Each digest covers all JSONL records in emission order, including summaries.
GOLDEN = json.loads((ROOT / "tools/fixtures/evis_contract.json").read_text())


@functools.cache
def digests():
    return Test.unit("digests", LINUX)[0]


@functools.cache
def rust_bitcode():
    """The Rust program as rustc hands it to LLVM, optimized by nobody"""
    out = RUN / "rust"
    out.mkdir(parents=True)
    (out / "corpus.rs").write_text(RUST)
    run(["rustc", "-Copt-level=3", "-Cno-prepopulate-passes", "-Ccodegen-units=1", "--emit=llvm-bc", "-o", out / "corpus.bc", out / "corpus.rs"])
    return out / "corpus.bc"


@functools.cache
def rust_simple():
    """The same after LLVM has inlined and simplified, but not yet vectorized: what a contract pass sees"""
    llvm("opt", "-passes=lto-pre-link<O3>", rust_bitcode(), "-o", RUN / "rust/simple.bc")
    return RUN / "rust/simple.bc"


def lines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()] if Path(path).exists() else []


class Test(unittest.TestCase):
    maxDiff = 3000
    count = 0

    @staticmethod
    def folder():
        Test.count += 1
        d = RUN / str(Test.count)
        d.mkdir(parents=True)
        return d

    @staticmethod
    def opt(source, passes, env=None, plugin=None, more=(), ok=True):
        """(the module afterwards as text, stderr, events of the stubs, the log)"""
        d = Test.folder()
        if isinstance(source, str):
            (d / "in.ll").write_text(source)
            source = d / "in.ll"
        env = {"EVIS_TEST_EVENTS": d / "events", "EVIS_LOG": d / "log", **(env or {})}
        load = [] if plugin is False else [f"-load-pass-plugin={plugin or evis()}"]
        r = llvm("opt", *load, f"-passes={passes}", "-S", source, "-o", d / "out.ll", *more, env=env, ok=ok)
        out = (d / "out.ll").read_text() if (d / "out.ll").exists() else ""
        return Result(out, r.stderr, lines(d / "events"), lines(d / "log"), r.returncode, d)

    @staticmethod
    def unit(name, source, arg="", passes="evis-vec-kernels", **env):
        return Test.opt(source, passes, {"EVIS_TEST_UNIT": name, "EVIS_TEST_ARG": arg, **env}).events

    def runs_like(self, new, old=LOOPS, driver=LOOPS_C):
        """Compiles both and lets the driver compare them."""
        d = self.folder()
        (d / "new.ll").write_text(new)
        (d / "old.ll").write_text(re.sub(r"(define [^@]*)@", r"\1@old_", old))
        (d / "main.c").write_text(driver)
        for x in ("new", "old"):
            llvm("llc", "-O1", "-filetype=obj", "-relocation-model=pic", d / f"{x}.ll", "-o", d / f"{x}.o")
        run(["gcc", "-O1", d / "main.c", d / "new.o", d / "old.o", "-o", d / "main"])
        self.assertEqual(run([d / "main"], ok=False).stdout, "ok\n")


class Result:
    def __init__(self, ir, err, events, log, code, folder):
        self.ir, self.err, self.log, self.code, self.folder = ir, err, log, code, folder
        self.all = events
        self.events = [e for e in events if e.get("do") != "veto"]  # that one is hooked up in every run, before anybody reads a plan

    def did(self, what):
        return [e for e in self.all if e.get("do") == what]

    def became(self):
        return {e["id"]: (e["action"], e["why"]) for e in self.log}


def without_name(ir):
    """The first lines name the file."""
    return re.sub(r"^(; ModuleID|source_filename).*\n", "", ir, flags=re.M)


# -- plans ------------------------------------------------------------------------------------------------------------------------------------------


def heads_and_prints(source, passes="evis-survey"):
    """{hook: {function: {"ir", "heads"}}} as the survey of Engine B says it"""
    d = Test.folder()
    Test.opt(source, passes, {"EVIS_SURVEY": d / "survey", "EVIS_SURVEY_ENGINES": "seq"})
    return {s["hook"]: s["functions"] for s in lines(d / "survey/seq/survey.json")}


def entry(id_, kind, function, header, ir, hook="optimizer_early", priority=0, **params):
    return {"id": id_, "engine": kind[:3], "kind": kind, "function": function, "region": f"{function}#H{header}", "hook": hook, "ir_sha256": ir, "header": header, "priority": priority,
            "params": params, "proof": "bitwuzla+z3:test"}


def plan_of(*lowering, **sections):
    return ps.build_plan({"stage2_lowering": list(lowering), **sections}, digests()["vec"], digests()["seq"])


def save(plan):
    path = Test.folder() / "plan.json"
    path.write_text(plan if isinstance(plan, str) else json.dumps(plan))
    return path


H = "a" * 64


def every_section():
    """A plan with something in every section, all of it well-formed."""
    hint = lambda k, **kw: {"id": k, "kind": k, "tests": "t", "block": 1, "requires": [], **kw}  # noqa: E731
    version = {"id": "v", "kind": "version", "tests": "t", "block": 2, "requires": ["guard"], "loop": {"header": 2, "depth": 1}, "ways": [{"block": 2, "to": 3, "tests": "t"}], "first": 2,
               "guard": [{"op": "arg", "w": 64, "at": 0}, {"op": "const", "w": 64, "v": "7"}, {"op": "ult", "w": 1, "a": [0, 1]}]}
    return plan_of(entry("a#1", "vec_lanes", "a", 5, H, lanes=8, turn_sha256=H, nested={"deep": [1, {"x": "y"}], "ü": "\U0001f600\x7f\U00020000\U0010ffff"}), entry("b#1", "seq_crc_fold", "b", 14, H, loads=["15:0"], width=64),
                   entry("c#1", "seq_parser_run", "c", 22, H, loads=["3:0"]), entry("c#2", "seq_parser_run", "c", 22, H, loads=["3:0"]), entry("c#3", "seq_crc32c_step", "c", 1, H, priority=-3),
                   stage0_clang_guards=[{"id": "g#0", "module_sha256": H, "function": "g", "header": 2, "draft_sha256": H, "noalias": [0, 1], "proof": "p"}],
                   stage1_hints=[{"id": "d", "module": "m", "function": "d", "hook": "optimizer_early", "ir_sha256": H, "blocks": 9, "proof": "p",
                                  "hints": [hint("edge", to=2), hint("bit", at=0, value=True), hint("table", at=1, w=8, of={"op": "arg", "w": 2, "at": 0}, values=["1", "2", "3", "255"]), version]}],
                   pixel_kernels=[{"formula": "stores 9", "asm": "ret", "min": 16, "proof": "p"}],
                   stage3_anti_slp=[{"id": "s", "function": "s", "hook": "optimizer_early", "ir_sha256": "", "header": -1, "widths": [64], "mode": "suppress_64", "proof": "semantics_preserving"}])


def leaves(x, at=()):
    if isinstance(x, (dict, list)):
        for k, y in x.items() if isinstance(x, dict) else enumerate(x):
            yield from leaves(y, (*at, k))
    else:
        yield at, x


def changed(plan, at, value):
    p = copy.deepcopy(plan)
    x = p
    for k in at[:-1]:
        x = x[k]
    x[at[-1]] = value
    return p


def resealed(plan):
    """What somebody would write who edits a plan and knows how the digests are made."""
    p = copy.deepcopy(plan)
    for s in ps.SECTIONS:
        p[s] = [{**e, "sha256": ps.entry_sha256(e)} for e in p[s]]
    p["digests"]["plan_sha256"] = ps.plan_sha256(p["digests"]["vec_source"], p["digests"]["seq_kernels"], [e["sha256"] for _, _, e in ps.entries_of(p)])
    return p


# -- tests ------------------------------------------------------------------------------------------------------------------------------------------


class Build(Test):
    def test_one_symbol_goes_out(self):
        names = [x.split()[-1] for x in run(["nm", "-D", "--defined-only", evis()]).stdout.splitlines()]
        self.assertEqual(names, ["llvmGetPassPluginInfo"])

    def test_no_warnings(self):
        """Each of the five files alone, with -Wall -Wextra -Werror."""
        r = run([PLUGIN / "build_evis.sh", "--compile-only", *(PLUGIN / "evis" / f for f in CORE)])
        self.assertEqual(len(re.findall("^ok ", r.stderr, re.M)), len(CORE))
        self.assertNotIn("warning", r.stderr)

    def test_vector_intrinsics(self):
        text = (PLUGIN / "evis/evis_contract.cpp").read_text()
        body = re.search(r"bool pare::vectorIntrinsic.*?\n}\n", text, re.S)[0]
        self.assertEqual(re.findall(r"case Intrinsic::(\w+):", body), GOLDEN["intrinsics"])


class Features(Test):
    V3 = {"64bit", "sse2", "ssse3", "sse4.1", "sse4.2", "crc32", "popcnt", "avx", "avx2", "fma", "bmi", "bmi2"}

    @staticmethod
    def ask(triple, **functions):
        head = f'target triple = "{triple}"\n' if triple else ""
        ir = head + "".join(f"define void @{n}() {' '.join(f'{chr(34)}{k}{chr(34)}={chr(34)}{v}{chr(34)}' for k, v in a.items())} {{\n  ret void\n}}\n" for n, a in functions.items())
        return {e["function"]: e for e in Test.unit("features", ir)}

    @staticmethod
    def names(e):
        return {n for n, b in FEAT.items() if e["mask"] & b}

    CASES = {
        "v3": {"target-cpu": "x86-64-v3"},
        "v3_no_avx2": {"target-cpu": "x86-64-v3", "target-features": "-avx2"},
        "v3_no_sse42": {"target-cpu": "x86-64-v3", "target-features": "-sse4.2"},
        "on_and_off": {"target-cpu": "x86-64", "target-features": "+avx2,-avx2"},
        "off_and_on": {"target-cpu": "x86-64", "target-features": "-avx2,+avx2,+vpclmulqdq"},
        "base": {"target-cpu": "x86-64"},
        "clang": {"target-cpu": "x86-64-v3", "target-features": "+avx,+avx2,+bmi,+bmi2,+cmov,+crc32,+cx16,+cx8,+f16c,+fma,+fxsr,+lzcnt,+mmx,+movbe,+popcnt,+sahf,+sse,+sse2,+sse3,+sse4.1,+sse4.2,+ssse3,+x87,+xsave", "tune-cpu": "generic"},
        "only_features": {"target-features": "+adx,+bmi2"},
        "nothing": {},
        "server": {"target-cpu": "icelake-server"},
        "unknown": {"target-cpu": "a-processor-of-tomorrow"},
    }

    def test_x86_64(self):
        got = self.ask("x86_64-unknown-linux-gnu", **self.CASES)
        n = {k: self.names(v) for k, v in got.items()}
        self.assertEqual(n["v3"], self.V3)
        self.assertEqual(n["clang"], self.V3)  # clang does not write +64bit
        self.assertEqual(n["v3_no_avx2"], self.V3 - {"avx2"})
        self.assertEqual(n["v3_no_sse42"], self.V3 - {"sse4.2", "avx", "avx2", "fma"})
        self.assertEqual(n["base"], {"64bit", "sse2"})
        self.assertEqual(n["on_and_off"] & {"avx2", "avx"}, {"avx"})
        self.assertLessEqual({"avx2", "vpclmulqdq", "pclmul"}, n["off_and_on"])
        self.assertLessEqual({"64bit", "adx", "bmi2"}, n["only_features"])
        self.assertNotIn("avx", n["only_features"])
        self.assertLessEqual({"64bit"}, n["nothing"])
        self.assertNotIn("avx", n["nothing"] | n["unknown"])
        self.assertLessEqual(self.V3 | {"adx", "vpclmulqdq", "avx512f", "avx512vl", "avx512bw", "gfni", "pclmul"}, n["server"])
        for k, e in got.items():
            self.assertTrue(e["same"])
            self.assertEqual((e["dq"], e["plus_dq"]), (k == "server",) * 2, k)
            self.assertEqual(json.loads(e["json"])["enabled"], e["enabled"])
            self.assertEqual(e["enabled"], sorted(e["enabled"]))

    def test_other_targets(self):
        names = lambda t: {k: self.names(e) for k, e in self.ask(t, **self.CASES).items()}  # noqa: E731
        linux = names("x86_64-unknown-linux-gnu")
        empty = names("")
        for k in ("v3", "clang", "v3_no_avx2", "base", "only_features", "server"):
            self.assertEqual(empty[k], linux[k], k)
        self.assertEqual(names("x86_64-pc-windows-msvc"), linux)
        for t in ("i386-unknown-linux-gnu", "i686-pc-windows-msvc", "x86_64-unknown-linux-gnux32", "aarch64-unknown-linux-gnu"):
            for k, e in self.ask(t, **self.CASES).items():
                self.assertEqual((e["mask"], e["dq"]), (0, False), (t, k))

    def test_native(self):
        """rustc writes `native` out before LLVM sees it. Compared with what Linux says about this processor."""
        d = self.folder()
        (d / "n.rs").write_text('#![crate_type = "lib"]\n#[no_mangle] pub fn f(x: u32) -> u32 { x + 1 }\n')
        run(["rustc", "-O", "-Ctarget-cpu=native", "--emit=llvm-ir", "-o", d / "n.ll", d / "n.rs"])
        got = self.names(self.unit("features", d / "n.ll")[0])
        flags = set(re.search(r"^flags\s*:(.*)", Path("/proc/cpuinfo").read_text(), re.M)[1].split())
        linux = {"lm": "64bit", "sse4_1": "sse4.1", "sse4_2": "sse4.2", "bmi1": "bmi", "pclmulqdq": "pclmul"}
        want = {linux.get(f, f) for f in flags} & set(FEAT) | ({"crc32"} if "sse4_2" in flags else set())
        self.assertEqual(got, want)

    def test_without_a_registered_target(self):
        """TargetParser has a table of its own, for a program that never registered x86. Both have to say the same."""
        d = self.folder()
        (d / "in.ll").write_text(LINUX + "".join(f"define void @{n}() {' '.join(f'{chr(34)}{k}{chr(34)}={chr(34)}{v}{chr(34)}' for k, v in a.items())} {{\n  ret void\n}}\n" for n, a in self.CASES.items()))
        (d / "main.cpp").write_text(r"""
#include "evis_common.cpp"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Support/SourceMgr.h"
int main(int, char **V) {
  LLVMContext C;
  SMDiagnostic E;
  auto M = parseIRFile(V[1], E, C);
  for (Function &F : *M)
    outs() << F.getName() << " " << evis::TargetFeatures::of(F).Mask << "\n";
}
""")
        lib = next((sysroot() / "lib").glob("libLLVM.so.*"))
        run(["g++", "-std=c++17", "-O0", "-fno-exceptions", "-fno-rtti", "-D_GNU_SOURCE", "-D_GLIBCXX_USE_CXX11_ABI=1", "-I", PLUGIN / "evis", "-isystem", dev() / "include", d / "main.cpp", "-o", d / "main",
             lib, f"-Wl,-rpath,{lib.parent}"])
        got = {k: int(v) for k, v in (x.split() for x in run([d / "main", d / "in.ll"]).stdout.splitlines())}
        want = {k: e["mask"] for k, e in self.ask("x86_64-unknown-linux-gnu", **self.CASES).items()}
        self.assertEqual({k: self.names({"mask": v}) for k, v in got.items()}, {k: self.names({"mask": v}) for k, v in want.items()})


class Json(Test):
    @staticmethod
    def ask(texts):
        d = Test.folder()
        (d / "in").write_text("".join(t + "\n" for t in texts))
        return Test.unit("canonical", LINUX, d / "in")

    def test_the_text_written_by_hand(self):
        """Schema.test_canonical_text of test_evis_arbiter_cli.py"""
        value = {"b": [1, -2, True, None, [], {}], "a": {"sha256": "keep", "ü": "\x7f\n\t\"\\/é\U0001f600\x00"}, "sha256": "drop", "B": 18446744073709551615}
        want = r'{"B":18446744073709551615,"a":{"sha256":"keep","\u00fc":"\u007f\n\t\"\\/\u00e9\ud83d\ude00\u0000"},"b":[1,-2,true,null,[],{}]}'
        for ascii_ in (True, False):
            got = self.ask([json.dumps(value, ensure_ascii=ascii_)])[0]
            self.assertEqual((got["text"], got["sha"]), (want, sha(want)))
            self.assertEqual(got["whole"], want[:-1] + ',"sha256":"drop"}')

    def test_random_values(self):
        rng = random.Random(4)
        letters = ["a", "Z", "~", "\x7f", "\x80", "é", "ÿ", "\u2028", "\ud7ff", "\ue000", "\uffff", "\U00010000", "\U0001f600", "\U0010ffff", '"', "\\", "/", "\b", "\f", "\n", "\r", "\t", "\x00", "\x1f", " "]
        numbers = [0, -1, 1, 2**31, -2**31, 2**53, 2**53 + 1, 2**63 - 1, 2**63, -2**63, 2**64 - 1]
        text = lambda: "".join(rng.choice(letters) for _ in range(rng.randrange(6)))  # noqa: E731

        def value(depth):
            k = rng.randrange(8 if depth else 5)
            return (None if k == 0 else rng.random() < 0.5 if k == 1 else rng.choice(numbers) if k == 2 else rng.randrange(-2**63, 2**64) if k == 3 else text() if k == 4
                    else [value(depth - 1) for _ in range(rng.randrange(4))] if k == 5 else {text(): value(depth - 1) for _ in range(rng.randrange(5))})

        values = [{**{text(): value(4) for _ in range(5)}, "sha256": text()} for _ in range(1500)] + [value(3) for _ in range(300)]
        plain = [json.dumps(v, ensure_ascii=False) for v in values]
        got = self.ask([json.dumps(v) if i % 2 and max(p) <= "\uffff" else p for i, (v, p) in enumerate(zip(values, plain))])  # LLVM reads some \ud840\udc00 wrongly, see Plans
        self.assertEqual(len(got), len(values))
        for v, g in zip(values, got):
            self.assertEqual(g["text"], ps.canonical_json(v))
            self.assertEqual(g["sha"], sha(g["text"]))
            if isinstance(v, dict) and "" not in v:
                self.assertEqual(g["whole"], ps.canonical_json(v, skip_top_key=None))

    def test_numbers_that_no_two_printers_agree_on(self):
        for g in self.ask(['{"x":0.5}', '{"x":[1,{"y":1e300}]}', '{"x":18446744073709551616}', '{"sha256":0.5,"x":0.1}']):
            self.assertEqual(g["text"], "")


class Plans(Test):
    def refused(self, plan, why=""):
        """Nothing is changed, and the reason is said once."""
        r = self.opt(CLAIMS, "evis-lower", {"EVIS_PLAN": save(plan)})
        self.assertEqual(len(re.findall("plan refused, nothing is changed", r.err)), 1, r.err or "accepted")
        self.assertIn(why, r.err)
        self.assertEqual((r.events, r.log), ([], []))
        return r

    def accepted(self, plan, **env):
        r = self.opt(CLAIMS, "evis-lower", {"EVIS_PLAN": save(plan), **env})
        self.assertEqual(r.err, "")
        return r

    def test_what_python_seals_is_accepted(self):
        prints = heads_and_prints(CLAIMS)["optimizer_early"]
        plan = every_section()
        plan = ps.build_plan({**{s: plan[s] for s in ps.SECTIONS}, "stage2_lowering": plan["stage2_lowering"] + [entry("f#one", "vec_lanes", "f", 1, prints["f"]["ir"])]}, digests()["vec"], digests()["seq"])
        r = self.accepted(plan)
        self.assertEqual(r.became(), {"f#one": ("lowered", "")})
        for text in (json.dumps(plan, indent=3), json.dumps(plan, ensure_ascii=False), json.dumps(dict(reversed(plan.items())))):  # the layout of the file does not matter
            self.assertEqual(self.accepted(text).became(), {"f#one": ("lowered", "")})

    def test_every_leaf_is_covered(self):
        """Change any value anywhere, one at a time, without new digests."""
        plan = every_section()
        d = self.folder()
        refused = 0
        names = []
        for at, x in leaves(plan):
            for new in ([not x] if isinstance(x, bool) else [x + 1] if isinstance(x, int) else [x + "x", ""] if isinstance(x, str) else [1]):
                if new != x:
                    names.append((at, new))
        for i in range(0, len(names), 40):  # `opt` reads one plan, so a small loop in the shell saves nothing. Python is told apart by `verify_plan`
            for at, new in names[i:i + 40]:
                p = changed(plan, at, new)
                self.assertFalse(ps.verify_plan(p)[0], at)
                (d / f"{len(list(d.iterdir()))}.json").write_text(json.dumps(p))
        (d / "in.ll").write_text(LINUX)
        for f in sorted(d.glob("*.json")):
            r = llvm("opt", f"-load-pass-plugin={evis()}", "-passes=evis-lower", "-disable-output", d / "in.ll", env={"EVIS_PLAN": f})
            self.assertIn("plan refused", r.stderr, names[int(f.stem)])
            refused += 1
        self.assertGreater(refused, 150)

    def test_with_new_digests(self):
        """Who knows how the digests are made still cannot write what no engine should see."""
        plan = every_section()
        self.assertEqual(resealed(plan), plan)
        lower = plan["stage2_lowering"]
        for why, edit in {
            "no proof": lambda p: p["stage2_lowering"][0].update(proof=" "),
            "no kind": lambda p: p["stage2_lowering"][0].update(kind="seq_scan"),
            "one of vec, seq": lambda p: p["stage2_lowering"][0].update(engine="hints"),
            "one of optimizer_early": lambda p: p["stage2_lowering"][0].update(hook="late"),
            "priority is not an integer": lambda p: p["stage2_lowering"][0].update(priority="9"),
            "header is missing": lambda p: p["stage2_lowering"][0].pop("header"),
            "params is not an object": lambda p: p["stage2_lowering"][0].update(params=[]),
            "used twice": lambda p: p["stage2_lowering"].append(dict(lower[0])),
            "belongs to pixel_kernels": lambda p: p["stage2_lowering"][0].update(asm="ret"),
            "is missing": lambda p: p["pixel_kernels"].append(p["stage2_lowering"].pop(0)),
            "stage1_hints[1]": lambda p: p["stage1_hints"].append(p["stage2_lowering"].pop(0)),
            "stage3_anti_slp[1]": lambda p: p["stage3_anti_slp"].append(p["stage2_lowering"].pop(1)),
            "stage2_lowering[5]": lambda p: p["stage2_lowering"].append(p["stage3_anti_slp"].pop(0)),
            "min is less than 16": lambda p: p["pixel_kernels"][0].update(min=8),
            "a second kernel": lambda p: p["pixel_kernels"].append({**p["pixel_kernels"][0], "asm": "nop"}),
            "a malformed hint": lambda p: p["stage1_hints"][0]["hints"][0].pop("to"),
            "mode does not go with widths": lambda p: p["stage3_anti_slp"][0].update(widths=[32]),
            "not a list of parameters": lambda p: p["stage0_clang_guards"][0].update(noalias=[0, 0]),
            "vector engine": lambda p: p["digests"].update(vec_source=H),
            "other kernels": lambda p: p["digests"].update(seq_kernels=H),
            "arbiter": lambda p: p["arbiter"]["tie_break"].reverse(),
            "arbiter: ": lambda p: p["arbiter"].update(policy="all"),
            "schema": lambda p: p.update(schema="evis.plan.v2"),
            "version": lambda p: p.update(version=2),
            "covered by no digest": lambda p: p.update(more=1),
        }.items():
            with self.subTest(why):
                p = copy.deepcopy(plan)
                edit(p)
                self.refused(resealed(p), why)
        for width in (0, 65):  # an operation that is not defined for all inputs
            p = copy.deepcopy(plan)
            p["stage1_hints"][0]["hints"][3]["guard"][0]["w"] = width
            self.refused(resealed(p), "a malformed hint")

    def test_text_that_two_readers_understand_differently(self):
        text = json.dumps(every_section())
        self.accepted(text)
        for why, (old, new) in {
            "twice": ('"lanes": 8', '"lanes": 8, "lanes": 8'),
            "a fraction": ('"lanes": 8', '"lanes": 8.0'),
            "minus": ('"priority": -3', '"priority": -3.0'),
            "an exponent": ('"lanes": 8', '"lanes": 8e0'),
            "too large": ('"lanes": 8', '"lanes": 18446744073709551616'),
            "does not fit": ('"lanes": 8', '"lanes": -9223372036854775809'),
            "half a pair": ('"x": "y"', '"x": "\\ud800"'),
            "cut off": (text[-40:], ""),
            "more behind it": (text[-1:], "} {}"),
            "not UTF-8": ('"tests": "t"', '"tests": "\udcff"'),
        }.items():
            with self.subTest(why):
                self.assertIn(old, text)
                bad = text[:-len(old)] + new if text.endswith(old) else text.replace(old, new, 1)
                path = self.folder() / "plan.json"
                path.write_bytes(bad.encode("utf-8", "surrogateescape"))
                r = self.opt(CLAIMS, "evis-lower", {"EVIS_PLAN": path})
                self.assertIn("plan refused", r.err)
        for bad in ("", "[]", "null", "{}", "[" * 100000):
            self.refused(bad)
        self.assertIn("plan refused", self.opt(CLAIMS, "evis-lower", {"EVIS_PLAN": "/no/such/plan"}).err)

    def test_a_refused_plan_leaves_no_trace(self):
        p = changed(every_section(), ("stage2_lowering", 0, "params", "nested", "deep", 1, "x"), "z")
        for passes in ("default<O3>", "lto<O3>"):
            with self.subTest(passes):
                self.assertEqual(without_name(self.opt(CLAIMS, passes, {"EVIS_PLAN": save(p)}).ir), without_name(self.opt(CLAIMS, passes, plugin=False).ir))

    def test_old_plans(self):
        """The variables of the old plugins, with the old rules. A plan of pare_x86_ext is always refused."""
        prints = {k: v["ir"] for k, v in self.old_prints().items()}
        d = self.folder()

        def old(name, kernels, **more):  # write_plan of pare_opt_x86/kernels.py
            e = {"function": "f", "header": 1, "kind": "scan", "ir": prints["f"], "hook": "optimizer_early", "proof": "p", "region": "f#L0", **more}
            e = {"digest": sha("".join(sorted(f"{k}={v}\n" for k, v in e.items()))), **e}
            (d / name).write_text(json.dumps({"version": 1, "kernels": kernels, "digest": sha(f"{kernels}\n{e['digest']}\n"), "entries": [e]}))

        old("old.json", "b" * 64)
        old("ext.json", H)
        r = self.opt(CLAIMS, "pare-x86-lower", {"PARE_X86_PLAN": d / "old.json", "PARE_X86_EXT_PLAN": d / "ext.json", "PARE_X86_LOG": d / "log"})
        self.assertEqual(r.became(), {"f#L0/scan": ("lowered", "")}, r.err)
        self.assertEqual(len(re.findall("plan refused", r.err)), 1)
        self.assertIn("ext.json", r.err)
        r = self.opt(CLAIMS, "pare-x86-lower", {"PARE_X86_PLAN": d / "old.json", "EVIS_LEGACY_ENV": "0"})
        self.assertEqual((r.log, r.err), ([], ""))
        old("bad.json", "c" * 64)
        old("edited.json", "b" * 64)
        (d / "edited.json").write_text((d / "edited.json").read_text().replace('"header": 1', '"header": 9'))
        for name, why in (("bad", "other kernels"), ("edited", "changed after it was proved")):
            r = self.opt(CLAIMS, "pare-x86-lower", {"PARE_X86_PLAN": d / f"{name}.json"})
            self.assertEqual(r.log, [])
            self.assertIn(why, r.err)

    def old_prints(self):
        d = self.folder()
        self.opt(CLAIMS, "pare-x86-lower", {"PARE_X86_SURVEY": d})
        return lines(d / "survey.json")[0]["functions"]


class Fingerprints(Test):
    def test_what_changes_them(self):
        base = {e["function"]: e for e in self.unit("fingerprints", CLAIMS) if "function" in e}
        again = [e for e in self.unit("fingerprints", CLAIMS) if "again" in e]
        self.assertTrue(again and all(e["differs"] and e["same"] for e in again))
        of = lambda ir, f="g": {k: v for k, v in next(e for e in self.unit("fingerprints", ir) if e.get("function") == f).items() if k != "function"}  # noqa: E731
        self.assertEqual(of(CLAIMS), {k: v for k, v in base["g"].items() if k != "function"})
        self.assertEqual(of(CLAIMS.replace("add i8 %e, 3", "add i8 %e, 4")), of(CLAIMS))  # another function
        for old, new in (("store i16 9", "store i16 8"), ("@g(ptr %d", "@g(ptr noalias %d"), ("i16 9, ptr %p", "i16 9, ptr %p, align 1"), ("icmp ult i64 %i2, %n\n  br i1 %c, label %only, label %exit", "icmp ule i64 %i2, %n\n  br i1 %c, label %only, label %exit"),
                         ("e-m:e-", "e-m:e-p:64:64-")):
            now = of(CLAIMS.replace(old, new))
            self.assertNotEqual(CLAIMS, CLAIMS.replace(old, new))
            for k in ("evis", "deep"):
                self.assertNotEqual(now[k], base["g"][k], (old, k))

    def test_which_argument(self):
        """f(a, b) and f(b, a): with names in the IR the old hash of the hints could not tell them apart, this one can."""
        ir = LINUX + "define i32 @f(i32 {}, i32 {}) {{\n  %r = sub i32 %a, %b\n  ret i32 %r\n}}\n"
        x, y = (self.unit("fingerprints", ir.format(*p))[0] for p in (("%a", "%b"), ("%b", "%a")))
        self.assertNotEqual(x["evis"], y["evis"])
        self.assertNotEqual(x["x86"], y["x86"])
        self.assertEqual(x["hints"], y["hints"])  # known, and only so for the plans of the old plugin

    def test_debug_and_profile_do_not_count(self):
        ir = LINUX + "define void @f(i1 %c) {{\n  br i1 %c, label %a, label %b{}\na:\n  ret void\nb:\n  ret void\n}}\n{}"
        x = self.unit("fingerprints", ir.format("", ""))[0]
        y = self.unit("fingerprints", ir.format(", !prof !0", '!0 = !{!"branch_weights", i32 1, i32 9}\n'))[0]
        self.assertEqual((x["evis"], x["deep"]), (y["evis"], y["deep"]))
        self.assertTrue(x["x86"] != y["x86"] and x["hints"] != y["hints"])  # the old hashes take the weights with them

    def of_file(self, path, *more):
        r = self.opt(path, "evis-vec-kernels", {"EVIS_TEST_UNIT": "fingerprints"}, more=more)
        return {e["function"]: (e["evis"], e["deep"]) for e in r.events if "function" in e}

    def test_the_same_with_and_without_debug_info(self):
        d = self.folder()
        run(["rustc", "-Copt-level=3", "-Cno-prepopulate-passes", "-Ccodegen-units=1", "-g", "--emit=llvm-bc", "-o", d / "g.bc", rust_bitcode().parent / "corpus.rs"])
        llvm("opt", "-passes=lto-pre-link<O3>", d / "g.bc", "-S", "-o", d / "g.ll")
        self.assertGreater((d / "g.ll").read_text().count("#dbg_"), 1000)
        with_debug, without = self.of_file(d / "g.ll"), self.of_file(d / "g.ll", "-strip-debug")
        self.assertGreater(len(without), 40)
        self.assertEqual(with_debug, without)

    def test_the_same_from_text_and_bitcode(self):
        """The order in which uses are kept is not the same after reading. It must not get into the hash."""
        d = self.folder()
        llvm("opt", "-passes=no-op-module", rust_simple(), "-S", "-o", d / "simple.ll")
        got = self.of_file(rust_simple())
        self.assertEqual(self.of_file(d / "simple.ll"), got)
        self.assertEqual(len({x for x, _ in got.values()}), len(got))


class LoopTools(Test):
    """evis_loop_utils.cpp: the changed loops are compiled and run against the original ones."""

    def lowered(self, function, header, kind, **params):
        prints = heads_and_prints(LOOPS)["optimizer_early"]
        e = entry("x", kind, function, prints[function]["heads"][header], prints[function]["ir"], **params)
        r = self.opt(LOOPS, "evis-lower", {"EVIS_PLAN": save(plan_of(e))})
        self.assertEqual(r.became(), {"x": ("lowered", "")}, r.err)
        self.assertIn('"evis.lowered"', r.ir)
        return r.ir

    def test_fork_bound_apart_and_kernel(self):
        for every in (False, True):
            with self.subTest(every_turn=every):
                ir = self.lowered("inc", "head", "vec_lanes", do="increment", every_turn=every)
                self.assertEqual(ir.count("call void @evis_test_inc"), 1)
                self.assertIn(".Levis_test_inc_next", ir)
                self.runs_like(ir)

    def test_forward_copy(self):
        """Overlap is fine if the destination is behind the source or in front of it by more than the length. The kernel goes byte by byte upwards, so it is right in both cases."""
        self.runs_like(self.lowered("inc", "head", "vec_lanes", do="increment", forward=True))

    def test_turn_gate(self):
        for peel, again in ((0, 0), (1, 0), (3, 0), (3, 2), (8, 4)):
            with self.subTest(peel=peel, again=again):
                self.runs_like(self.lowered("scan", "head", "seq_scan", do="scan", peel=peel, again=again))

    def test_peel(self):
        for n in (1, 2, 5):
            with self.subTest(n):
                r = self.opt(LOOPS, "evis-vec-kernels", {"EVIS_TEST_UNIT": "peel", "EVIS_TEST_ARG": n})
                self.assertEqual([e["why"] for e in r.events], [""] * 4)
                self.assertGreater(len(r.ir), len(LOOPS) * 1.3)
                self.runs_like(r.ir)

    def test_the_kernel_twice_in_one_program(self):
        """Two modules bring the same kernel. The linker keeps one, and LLVM's linker does not find a second definition."""
        ir = self.lowered("inc", "head", "vec_lanes", do="increment")
        d = self.folder()
        for x in "ab":
            (d / f"{x}.ll").write_text(re.sub(r"(define [^@]*)@", rf"\1@{x}_", ir))
            llvm("llc", "-filetype=obj", "-relocation-model=pic", d / f"{x}.ll", "-o", d / f"{x}.o")
        run(["gcc", "-shared", d / "a.o", d / "b.o", "-o", d / "both.so"])
        self.assertNotIn("evis_test_inc", run(["nm", "-D", d / "both.so"]).stdout)
        self.assertEqual(run(["nm", d / "both.so"]).stdout.count(" evis_test_inc\n"), 1)
        llvm("llvm-link", d / "a.ll", d / "b.ll", "-S", "-o", d / "both.ll")
        llvm("llc", "-filetype=obj", d / "both.ll", "-o", d / "both.o")
        self.assertEqual(run(["nm", d / "both.o"]).stdout.count(" evis_test_inc\n"), 1)

    def test_bounds_for_all_inputs(self):
        """8 bits wide, so all of them can be tried. No turn before the bound leaves the loop. If the step is 1 the bound is the exact turn.
        An empty area may be called not apart (its start can lie in the other one), everything else is exact."""
        r = self.opt(LINUX, "evis-vec-kernels", {"EVIS_TEST_UNIT": "bounds"})
        made = [e for e in r.events if "bound" in e]
        self.assertEqual({e["predicate"] for e in made} - {"ne", "slt"}, {"eq", "ult", "ule", "ugt", "uge"})
        self.assertGreater(len(made), 60)
        self.assertFalse([e for e in made if e["predicate"] in ("ne", "slt") and (e["da"] or e["db"])])
        sign = {"eq": "==", "ne": "!=", "ult": "<", "ule": "<=", "ugt": ">", "uge": ">="}
        code = ["#include <stdint.h>", "#include <stdio.h>", "typedef uint8_t u8;", "_Bool apart(u8, u8, u8, u8), forward_apart(u8, u8, u8, u8);"]
        body = []
        for e in made:
            code.append(f"int64_t {e['bound']}(u8, u8);")
            c = f"(int8_t)x < (int8_t)y" if e["predicate"] == "slt" else f"x {sign[e['predicate']]} y"
            exact = int(abs(e["da"] - e["db"]) == 1)
            body.append(f"for (int a = 0; a < 256; ++a) for (int b = 0; b < 256; ++b) {{ int64_t t = 0; u8 x = a, y = b; while (t < 256 && !({c})) ++t, x += {e['da']}, y += {e['db']};"
                        f" int64_t n = {e['bound']}(a, b); int never = t == 256; if (n < 0 || (!never && n > t) || ({exact} && !never && n != t && n)) return printf(\"{e['bound']} %d %d: %ld, not %ld\\n\", a, b, (long)n, (long)t), 1;"
                        f" loose += !never && n != t; all += !never; }}")
        body.append("for (int d = 0; d < 256; ++d) for (int m = 0; m < 256; m += 3) for (int n = 0; n < 256; n += 5) { int meet = 0; for (int i = 0; i < m; ++i) meet |= (u8)(i - d) < n;"
                    " int says = apart(9, m, (u8)(9 + d), n); if (m && n ? says != !meet : says && meet) return printf(\"apart %d %d %d\\n\", d, m, n), 1; }")
        body.append("for (int d = 0; d < 256; ++d) for (int n = 0; n < 256; ++n) if (forward_apart((u8)(77 + d), n, 77, 0) != (d == 0 || d >= n)) return printf(\"forward %d %d\\n\", d, n), 1;")
        code += ["int main(void) { long loose = 0, all = 0;", *body, 'fprintf(stderr, "%ld of %ld are not exact\\n", loose, all); puts("ok"); return 0; }']
        d = self.folder()
        (d / "main.c").write_text("\n".join(code))
        llvm("llc", "-O1", "-filetype=obj", "-relocation-model=pic", r.folder / "out.ll", "-o", d / "bounds.o")
        run(["gcc", "-O1", d / "main.c", d / "bounds.o", "-o", d / "main"])
        self.assertEqual(run([d / "main"], ok=False).stdout, "ok\n")

    OUTLINE = LINUX + """
define double @live(ptr %p, double %x, i64 %n) {
entry:
  %c = icmp eq i64 %n, 0
  br i1 %c, label %out1, label %end
out1:
  store i64 77, ptr %p
  %q = getelementptr i64, ptr %p, i64 1
  br label %out2
out2:
  store i64 78, ptr %q
  br label %end
end:
  %r = fadd double %x, 1.0
  ret double %r
}
define i64 @dead(ptr %p, double %x, i64 %n) alwaysinline {
entry:
  %y = fptosi double %x to i64
  %c = icmp eq i64 %n, 0
  br i1 %c, label %out1, label %end
out1:
  store i64 %y, ptr %p
  %z = load i64, ptr %p
  %z2 = mul i64 %z, 3
  br label %end
end:
  %r = phi i64 [ %z2, %out1 ], [ %y, %entry ]
  ret i64 %r
}
declare void @may_throw()
define void @throws(i1 %c) {
entry:
  br i1 %c, label %out1, label %end
out1:
  call void @may_throw()
  br label %end
end:
  ret void
}
"""

    def test_outline(self):
        r = self.opt(self.OUTLINE, "evis-vec-kernels", {"EVIS_TEST_UNIT": "outline"})
        got = {e["function"]: e for e in r.events}
        self.assertEqual({k: (e["made"], e["most"], e["tree"]) for k, e in got.items()}, {"live": ("live.cold", False, True), "dead": ("dead.cold", True, True), "throws": (None, False, True)})
        self.assertIn("unwind", got["throws"]["why"])
        for name, conv in (("live", ""), ("dead", "preserve_mostcc ")):
            self.assertRegex(r.ir, rf"define internal {conv}[^\n]*@{name}\.cold\(")
            self.assertRegex(r.ir, rf"call {conv}[^\n]*@{name}\.cold\(")
        attributes = dict(re.findall(r"attributes #(\d+) = \{(.*?)\}", r.ir))
        for name in ("live", "dead"):
            a = attributes[re.search(rf"define internal [^\n]*@{name}\.cold\([^\n]*?#(\d+)", r.ir)[1]]
            self.assertIn('"evis-outlined"', a)
            self.assertIn("noinline", a)
            self.assertNotIn("alwaysinline", a)
        self.runs_like(r.ir, self.OUTLINE, r"""
#include <stdint.h>
#include <stdio.h>
double live(int64_t *, double, int64_t), old_live(int64_t *, double, int64_t);
int64_t dead(int64_t *, double, int64_t), old_dead(int64_t *, double, int64_t);
void may_throw(void) {}
int main(void) {
  for (int n = 0; n < 3; ++n) {
    int64_t a[2] = {1, 2}, b[2] = {1, 2};
    if (live(a, n + 0.5, n) != old_live(b, n + 0.5, n) || a[0] != b[0] || a[1] != b[1]) return puts("live"), 1;
    if (dead(a, n + 40.5, n) != old_dead(b, n + 40.5, n) || a[0] != b[0]) return puts("dead"), 1;
  }
  puts("ok");
}
""")

    def test_rehearsal_leaves_nothing(self):
        r = self.opt(LOOPS, "evis-vec-kernels,function(print<loops>)", {"EVIS_TEST_UNIT": "rehearse"})  # the printer asks the analysis manager again
        self.assertEqual(len(r.events), 4)
        for e in r.events:
            self.assertEqual((e["fine"], e["broken"], e["left"]), (True, True, 0), e)
            self.assertIn("LLVM does not accept", e["why"])
        self.assertEqual(without_name(r.ir), without_name(self.opt(LOOPS, "verify", plugin=False).ir))

    def test_who_may_be_rewritten(self):
        body = "() {} {{\n  ret void\n}}\n"
        kinds = {"plain": "", "minsize": "minsize", "optnone": "noinline optnone", "naked": "naked", "nofloat": "noimplicitfloat", "asan": "sanitize_address", "strict": "strictfp", "outlined": '"evis-outlined"', "coroutine": "presplitcoroutine"}
        ir = LINUX + "".join(f"define void @{n}{body.format(a)}" for n, a in kinds.items()) + "define available_externally void @elsewhere() {\n  ret void\n}\n"
        got = {e["function"]: (e["plain"], e["small"], e["strict"]) for e in self.unit("eligible", ir)}
        self.assertEqual({k for k, v in got.items() if any(v)}, {"plain", "minsize", "strict"})
        self.assertEqual((got["plain"], got["minsize"], got["strict"]), ((True,) * 3, (False, True, True), (True, True, False)))


class Lower(Test):
    """EvisLowerPass: which entries are tried, in which order, and which loops they get."""

    def lower(self, *entries, source=CLAIMS, passes="evis-lower", sections=None, **env):
        prints = heads_and_prints(source)["optimizer_early"]
        es = [entry(i, k, f, HEADS[h], prints[f]["ir"], priority=p, **kw) for i, k, f, h, p, kw in entries]
        r = self.opt(source, passes, {"EVIS_PLAN": save(plan_of(*es, **(sections or {}))), **env})
        self.assertEqual(r.err, "")
        return r

    def test_survey_counts_blocks_as_the_plan_does(self):
        got = heads_and_prints(CLAIMS)["optimizer_early"]
        self.assertEqual({**got["f"]["heads"], **got["g"]["heads"]}, HEADS)

    def test_understood_before_anything_changes(self):
        """prepareSymbolic for all loops of all functions, then the first rewrite. One that is not understood is not lowered."""
        r = self.lower(("a", "vec_lanes", "f", "one", 1, {}), ("b", "seq_scan", "f", "two", 9, {"do": ""}), ("c", "vec_copy", "f", "inner", 5, {}), ("d", "vec_lanes", "g", "only", 0, {}), ("e", "vec_copy", "f", "outer", 7, {"refuse_prepare": True}))
        does = [(e["do"], e["id"]) for e in r.events]
        self.assertEqual({x for x in does[:4]}, {("prepare", i) for i in "aced"})
        self.assertEqual(does[4:], [("lower", "b"), ("lower", "c"), ("lower", "a"), ("lower", "d")])  # by priority within a function
        self.assertTrue(all(e["known"] and e["aa"] for e in r.did("lower") if e["id"] != "b"))
        self.assertEqual(r.became(), {**{i: ("lowered", "") for i in "abcd"}, "e": ("skipped", "the turn is not the one that was proved")})
        self.assertEqual(r.ir.count('"evis.lowered"'), 1)
        self.assertEqual(len(re.findall(r"br i1 .*!llvm\.loop", r.ir)), 4)

    def test_no_nested_overlap(self):
        for first, second in (("inner", "outer"), ("outer", "inner")):
            with self.subTest(first):
                r = self.lower(("x", "vec_lanes", "f", first, 5, {}), ("y", "seq_scan", "f", second, 1, {}), ("z", "seq_scan", "f", "one", 0, {}))
                self.assertEqual(r.became(), {"x": ("lowered", ""), "y": ("skipped", "a loop inside or around this one was lowered"), "z": ("lowered", "")})
                self.assertEqual([e["id"] for e in r.did("lower")], ["x", "z"])

    def test_who_fails_leaves_the_loop_to_others(self):
        r = self.lower(("x", "vec_lanes", "f", "inner", 5, {"refuse": True}), ("y", "seq_scan", "f", "outer", 1, {}))
        self.assertEqual(r.became(), {"x": ("skipped", "refused by the test"), "y": ("lowered", "")})

    def test_one_entry_for_a_loop(self):
        """The plan names one loop twice: priority, then the list of kinds."""
        r = self.lower(("low", "vec_lanes", "f", "one", 1, {}), ("high", "seq_scan", "f", "one", 2, {}), ("late", "seq_scan", "g", "only", 0, {}), ("soon", "vec_lanes", "g", "only", 0, {}))
        self.assertEqual(r.became(), {"high": ("lowered", ""), "low": ("skipped", "the arbiter gave this loop to high"), "soon": ("lowered", ""), "late": ("skipped", "the arbiter gave this loop to soon")})

    def test_parsers_share_a_loop(self):
        run_ = lambda i, load="1:0", **kw: (i, "seq_parser_run", "f", "one", 0, {"loads": [load], **kw})  # noqa: E731
        r = self.lower(*(run_(f"p{i}", refuse=i == 1) for i in range(5)), run_("other", "1:1"))
        self.assertEqual([(e["ids"], e["load"]) for e in r.did("group")], [(["p0", "p1", "p2", "p3"], "a")])
        self.assertEqual(r.became(), {**{f"p{i}": ("lowered", "") for i in (0, 2, 3)}, "p1": ("skipped", "refused by the test"), "p4": ("skipped", "too many ways through one loop"),
                                      "other": ("skipped", "the arbiter gave this loop to p0")})
        r = self.lower(run_("p", "1:7"))
        self.assertEqual(r.became(), {"p": ("skipped", "the load that decides is not there")})

    def test_loads_are_found_before_anything_changes(self):
        """The first rewrite puts a block in front of the second loop, so its number is another one afterwards."""
        r = self.lower(("a", "vec_lanes", "f", "one", 9, {"do": "kill"}), ("b", "seq_scan", "f", "two", 1, {"loads": "2:0,1:1,9:9"}))
        self.assertEqual(r.became(), {"a": ("lowered", ""), "b": ("lowered", "")})
        self.assertEqual(r.did("lower")[1]["loads"], ["e", "b", None])

    def test_another_function_than_the_proved_one(self):
        prints = heads_and_prints(CLAIMS)["optimizer_early"]
        plan = save(plan_of(entry("a", "vec_lanes", "f", 1, prints["f"]["ir"]), entry("b", "seq_scan", "f", 2, H), entry("c", "vec_lanes", "g", 1, prints["g"]["ir"])))
        r = self.opt(CLAIMS, "evis-lower", {"EVIS_PLAN": plan})  # one stale entry spoils the function, not the module
        no = ("skipped", "the function is not the one that was proved")
        self.assertEqual(r.became(), {"a": no, "b": no, "c": ("lowered", "")})
        r = self.opt(CLAIMS.replace("store i16 9", "store i16 8"), "evis-lower", {"EVIS_PLAN": plan})
        self.assertEqual(r.became()["c"], no)
        self.assertEqual(r.did("lower"), [])

    def test_places_where_no_loop_is(self):
        prints = heads_and_prints(CLAIMS)["optimizer_early"]
        r = self.opt(CLAIMS, "evis-lower", {"EVIS_PLAN": save(plan_of(*(entry(f"h{h}", "seq_scan", "f", h, prints["f"]["ir"]) for h in (0, 5, 99, -1))))})
        self.assertEqual(set(r.became().values()), {("skipped", "no loop starts at this block")})
        self.assertEqual(r.events, [])

    def test_not_twice(self):
        r = self.lower(("a", "seq_scan", "f", "one", 0, {}), passes="evis-lower,evis-lower")
        self.assertEqual([(e["action"], e["why"]) for e in r.log], [("lowered", ""), ("skipped", "this loop was lowered before")])  # marks do not count for the fingerprint

    def test_attributes(self):
        source = CLAIMS.replace("@g(ptr %d, i64 %n) {", "@g(ptr %d, i64 %n) minsize {").replace("@f(ptr %d, i64 %n) {", "@f(ptr %d, i64 %n) sanitize_address {")
        r = self.lower(("a", "vec_lanes", "g", "only", 0, {}), ("b", "seq_scan", "f", "one", 0, {}), source=source)
        self.assertEqual(set(r.became().values()), {("skipped", "an attribute of the function forbids it")})
        self.assertEqual(self.lower(("a", "seq_scan", "g", "only", 0, {}), source=source).became(), {"a": ("lowered", "")})

    def test_engines_that_are_switched_off(self):
        es = (("a", "vec_lanes", "f", "one", 0, {}), ("b", "seq_scan", "f", "two", 0, {}), ("c", "seq_parser_bits", "g", "only", 0, {}))
        off = ("skipped", "this engine is switched off")
        self.assertEqual(self.lower(*es, EVIS_ENGINES="vec").became(), {"a": ("lowered", ""), "b": off, "c": off})
        self.assertEqual(self.lower(*es, EVIS_ENGINES="seq").became(), {"a": off, "b": ("lowered", ""), "c": ("lowered", "")})
        self.assertEqual(self.lower(*es, passes="pare-x86-parsers").became(), {"c": ("lowered", "")})

    def test_pixel_kernels(self):
        """By formula, for loops that no entry names, and as entries that bring their kernel along."""
        kernels = {"pixel_kernels": [{"formula": "stores 1", "asm": "ret", "min": 16, "proof": "p"}]}
        name = "evis_pixel_" + sha("ret")[:16]
        r = self.lower(sections=kernels)
        self.assertEqual([(e["name"], e["function"]) for e in r.did("pixel")], [(name, "f")])  # %one. %two has two stores, the others none of bytes
        self.assertEqual([(e["id"], e["kind"], e["header"], e["action"]) for e in r.log], [(name, "vec_pixel", 1, "lowered")])
        self.assertEqual(self.lower(("a", "seq_scan", "f", "one", 0, {}), sections=kernels).did("pixel"), [])
        r = self.lower(("k", "vec_pixel", "f", "two", 0, {"formula": "stores 2", "asm": "nop", "min": 32}), ("l", "vec_pixel", "f", "one", 0, {"formula": "stores 1"}), ("m", "vec_pixel", "g", "only", 0, {"formula": "stores 5"}), sections=kernels)
        self.assertEqual(r.became(), {"k": ("lowered", ""), "l": ("lowered", ""), "m": ("skipped", "no kernel for this formula")})
        self.assertIn("evis_pixel_" + sha("nop")[:16], [e["name"] for e in r.did("pixel")])
        self.assertEqual(self.lower(sections=kernels, EVIS_ENGINES="seq").did("pixel"), [])

    def test_vec_prefix(self):
        """Without a plan for it, if the environment says so. It hears which loops are taken, loops around and inside them included, and may add functions."""
        r = self.lower(("a", "seq_scan", "f", "inner", 0, {}), ("b", "seq_scan", "f", "two", 0, {"refuse": True}), EVIS_VEC_PREFIX="1", EVIS_TEST_ADD="1")
        self.assertEqual([(e["function"], e["claimed"]) for e in r.did("opt_in")], [("f", ["inner", "outer", "two"]), ("g", [])])
        self.assertIn("@f.new", r.ir)
        r = self.opt(CLAIMS, "evis-lower", {"EVIS_VEC_PREFIX": "1"})
        self.assertEqual([e["function"] for e in r.did("opt_in")], ["f", "g"])
        self.assertEqual(self.opt(CLAIMS, "evis-lower").events, [])
        self.assertTrue(self.lower(("a", "seq_vec_prefix", "f", "one", 0, {})).did("lower")[0]["polish"])

    def test_broken_code_is_never_compiled(self):
        prints = heads_and_prints(CLAIMS)["optimizer_early"]
        r = self.opt(CLAIMS, "evis-lower", {"EVIS_PLAN": save(plan_of(entry("a", "vec_lanes", "f", 1, prints["f"]["ir"], do="break")))}, ok=False)
        self.assertNotEqual(r.code, 0)
        self.assertIn("evis: broken IR in f after a", r.err)


class Pipeline(Test):
    """Where the passes stand in LLVM's own pipelines, and that fat LTO gets its own fingerprints."""

    @staticmethod
    def order(passes, env):
        """Our passes in the order of the pipeline"""
        r = llvm("opt", f"-load-pass-plugin={evis()}", f"-passes={passes}", "-print-pipeline-passes", "-disable-output", os.devnull, env=env, input="", ok=False)  # `opt` wants to read back what it prints, and passes of a plugin have no name there
        return [m[1] for m in re.finditer(r"evis::(?:\{anonymous\}::|\(anonymous namespace\)::|\w+::)*(\w+?)Pass\b", r.stdout)]

    def everything(self):
        d = self.folder()
        return {"EVIS_PLAN": save(every_section()), "EVIS_SURVEY": d / "survey", "EVIS_CONTRACT_OUT": d / "contract", "EVIS_CLANG_GUARD": "plan", "EVIS_HINTS_FLAGS": f"trace={d / 'trace'}", "EVIS_ANTI_SLP": "auto"}

    def test_order(self):
        env = self.everything()
        early = ["EvisClangGuard", "EvisHints", "EvisContract", "EvisSurvey", "EvisLower"]
        late = ["EvisContract", "EvisHints", "EvisSurvey", "EvisLower", "EvisAntiSlp"]
        self.assertEqual(self.order("default<O3>", env), [*early, "EvisAntiSlp", "EvisTrace", "EvisPostOpt"])
        self.assertEqual(self.order("lto<O3>", env), ["EvisLinkSurvey", *late, "EvisLinkSurvey", "EvisHintsLinkEnd", "EvisTrace", "EvisPostOpt"])
        self.assertEqual(self.order("thinlto<O3>", env), [*early, "EvisAntiSlp", "EvisTrace", "EvisPostOpt"])
        self.assertEqual([x for x in self.order("lto-pre-link<O3>", env) if x not in ("EvisAntiSlp", "EvisTrace")], early[:4])
        self.assertEqual([x for x in self.order("thinlto-pre-link<O3>", env) if x not in ("EvisAntiSlp", "EvisTrace")], [])
        self.assertEqual(self.order("default<O0>", env), [])
        self.assertEqual(self.order("default<O3>", {}), [])

    def test_the_veto_is_registered_once(self):
        r = self.opt(CLAIMS, "default<O3>", self.everything())
        self.assertEqual(r.did("veto"), [{"do": "veto", "auto": True, "words": True}])
        self.assertEqual({(e["function"], e["veto"]) for e in r.did("anti_slp")}, {("f", True), ("g", True)})
        self.assertEqual(self.opt(CLAIMS, "default<O3>", {**self.everything(), "EVIS_ANTI_SLP": "off"}).did("veto"), [])

    def test_nothing_asked_nothing_done(self):
        for passes in ("default<O2>", "lto<O3>", "thinlto-pre-link<O3>"):
            r = self.opt(CLAIMS, passes)
            self.assertEqual((r.events, r.err), ([], ""))
            self.assertEqual(without_name(r.ir), without_name(self.opt(CLAIMS, passes, plugin=False).ir))

    def test_our_own_pipelines_stay_ours(self):
        """A PassBuilder made inside of InternalPipelineScope gets nothing, also not after an inner scope has ended."""
        got = self.unit("scope", CLAIMS, EVIS_VEC_PREFIX="1")
        self.assertEqual(got[-1], {"before": True, "inside": False, "nested": False, "after": True})

    def test_surveys_have_folders_of_their_own(self):
        d = self.folder()
        r = self.opt(CLAIMS, "default<O3>", {"EVIS_SURVEY": d / "s"})
        self.assertEqual({e["to"] for e in r.events if e["do"].startswith("survey")}, {str(d / x) for x in ("s/vec", "s/pixel.jsonl", "s/vec_prefix.jsonl")})
        self.assertEqual({p.parent.name for p in d.rglob("survey.json")}, {"seq", "parsers"})
        self.assertEqual(without_name(r.ir), without_name(self.opt(CLAIMS, "default<O3>", plugin=False).ir))

    def test_fat_lto(self):
        """Survey a link, plan for it, link again. A plan for the other place in the pipeline does nothing there, and the other way around."""
        d = self.folder()
        env = {"EVIS_SURVEY": d / "s", "EVIS_CONTRACT_OUT": d / "c"}
        r = self.opt(CLAIMS, "lto<O3>", env)
        link = lines(d / "s/seq/survey.json")[0]
        self.assertEqual((link["hook"], set(link["functions"])), ("vectorizer_start", {"f", "g"}))
        self.assertEqual([e["do"] for e in r.events if e["do"] == "tables"], ["tables"])
        contracts = [c for f in (d / "c").glob("contracts-*") for c in lines(f)]
        loops = [c for c in contracts if c.get("kind") == "loop"]
        self.assertEqual({c["metadata"]["hook"] for c in loops}, {"vectorizer_start"})
        self.assertEqual({(c["metadata"]["function"], c["metadata"]["header_block"]) for c in loops}, {(f, h) for f, x in link["functions"].items() for h in x["heads"].values()})
        self.assertIn("pare.llvm_post_opt.v1", {c["schema"] for c in contracts})

        early = heads_and_prints(CLAIMS, "default<O3>")["optimizer_early"]
        at = lambda x: min(x["heads"].values())  # noqa: E731
        plan = save(plan_of(entry("link", "seq_scan", "g", at(link["functions"]["g"]), link["functions"]["g"]["ir"], hook="vectorizer_start"), entry("link2", "vec_lanes", "f", at(link["functions"]["f"]), link["functions"]["f"]["ir"], hook="vectorizer_start"),
                            entry("module", "seq_scan", "g", at(early["g"]), early["g"]["ir"])))
        r = self.opt(CLAIMS, "lto<O3>", {"EVIS_PLAN": plan})
        self.assertEqual(r.became(), {"link": ("lowered", ""), "link2": ("lowered", "")}, r.err)
        self.assertNotEqual(without_name(r.ir), without_name(self.opt(CLAIMS, "lto<O3>", plugin=False).ir))
        self.assertEqual(self.opt(CLAIMS, "default<O3>", {"EVIS_PLAN": plan}).became(), {"module": ("lowered", "")})
        r = self.opt(CLAIMS, "lto-pre-link<O3>", {"EVIS_PLAN": plan})  # the link has to see what was proved
        self.assertEqual((r.became(), without_name(r.ir)), ({}, without_name(self.opt(CLAIMS, "lto-pre-link<O3>", plugin=False).ir)))

    def test_both_steps_of_fat_lto(self):
        """Compile for the link, link, then once more with the plan of the link."""
        d = self.folder()
        first = self.opt(CLAIMS, "lto-pre-link<O3>").ir
        self.opt(first, "lto<O3>", {"EVIS_SURVEY": d / "s", "EVIS_SURVEY_ENGINES": "seq"})
        g = lines(d / "s/seq/survey.json")[0]["functions"]["g"]
        plan = save(plan_of(entry("x", "seq_scan", "g", min(g["heads"].values()), g["ir"], hook="vectorizer_start")))
        self.assertEqual(self.opt(self.opt(CLAIMS, "lto-pre-link<O3>", {"EVIS_PLAN": plan}).ir, "lto<O3>", {"EVIS_PLAN": plan}).became(), {"x": ("lowered", "")})

    def test_all_names(self):
        for name in ("evis-contract evis-contract-module evis-post-opt evis-hints evis-clang-guard evis-survey evis-lower evis-vec-kernels evis-seq-kernels evis-trace evis-vec-prefix function(evis-contract) function(evis-survey) "
                     "function(evis-lower) evis-anti-slp pare-contract pare-contract-module pare-post-opt pare-x86-lower pare-x86-ext pare-x86-parsers pare-x86-pixel pare-vec-prefix pare-hints pare-clang-guard pare-x86-kernels "
                     "pare-parsers-kernels").split():
            with self.subTest(name):
                self.assertEqual(without_name(self.opt(CLAIMS, name).ir), without_name(self.opt(CLAIMS, "verify", plugin=False).ir))


def contracts_of(plugin, source, passes, env, var="PARE_CONTRACT_OUT"):
    """All lines that one run of opt writes, as text, and the time of the contract passes with all analyses that they ask for"""
    d = Test.folder()
    (d / "out").mkdir()
    r = llvm("opt", f"-load-pass-plugin={plugin}", f"-passes={passes}", "-disable-output", "-time-passes", source, env={**env, var: d / "out"})
    spent = sum(float(m[1]) for m in re.finditer(r"([\d.]+) \([ \d.]+%\)  (?:\S*ContractPass|(?!Verifier)\w+Analysis)$", r.stderr, re.M))
    files = sorted((d / "out").glob("*.jsonl"))
    return [x for f in files for x in f.read_text().splitlines()], spent, r.stderr


class Contracts(Test):
    ALL = {f"PARE_CONTRACT_{x}": "1" for x in ("UNDEF", "FLOAT", "BLOCKS", "FUNCTION", "LOCS")}

    def check_reference(self, key, source, records):
        # opt records its input path, including the worktree and process-specific scratch directory.
        text = "\n".join(records).replace(json.dumps(str(source)), json.dumps(source.name))
        self.assertEqual(sha(text), GOLDEN["sha256"][key], key)
        return records

    def same(self, key, source, passes, env):
        return self.check_reference(key, source, contracts_of(evis(), source, passes, env)[0])

    def test_contract_text(self):
        """Every byte except the input directory, including the order of records and keys."""
        seen = 0
        for passes in ("pare-contract", "pare-contract-module", "default<O3>", "lto<O3>"):
            for calls in ("0", "1"):
                for mode, more in enumerate(({}, self.ALL, {**self.ALL, "PARE_CONTRACT_FUNCTION": "0", "PARE_CONTRACT_ACYCLIC": "60", "PARE_CONTRACT_BLOCKS_MIN": "3"})):
                    with self.subTest(passes=passes, calls=calls, more=sorted(more)):
                        source = rust_bitcode() if passes == "default<O3>" else rust_simple()
                        got = self.same(f"{passes}-{calls}-{mode}", source, passes, {"PARE_CONTRACT_CALLS": calls, **more})
                        self.assertEqual(json.loads(got[-1])["schema"], "pare.process_summary.v1")
                        seen += len(got)
        self.assertGreater(seen, 5000)

    def test_undef_and_poison(self):
        """The cases of WD-01."""
        d = self.folder()
        self.assertGreater(len(cases.CASES), 20)
        marked = 0
        for c in cases.CASES:
            (d / "in.ll").write_text(c.ir)
            for passes in ("pare-contract", "pare-contract-module"):
                with self.subTest(c.name, passes=passes):
                    got = self.same(f"{c.name}-{passes}", d / "in.ll", passes, {"PARE_CONTRACT_CALLS": str(int(passes != "pare-contract")), **self.ALL})
                    marked += sum("maybe_undef" in x or '"op":"undef"' in x for x in got)
        self.assertGreater(marked, 20)

    def full(self, flags="calls,undef,float,blocks,function,locs", source=None, **env):
        return contracts_of(evis(), source or rust_simple(), "evis-contract", {"EVIS_CONTRACT_FLAGS": flags, **env}, "EVIS_CONTRACT_OUT")

    def test_the_new_variables(self):
        expected = self.check_reference("pare-contract-module-1-1", rust_simple(), self.full()[0])
        plain = [json.loads(x) for x in self.full("undef,float")[0]]  # without calls, but where the module passes stand: the place has to be right
        self.assertEqual({c["metadata"]["hook"] for c in plain if "metadata" in c}, {"optimizer_early"})
        records = self.same("plain", rust_simple(), "pare-contract", {"PARE_CONTRACT_UNDEF": "1", "PARE_CONTRACT_FLOAT": "1"})
        before = [json.loads(x) for x in records]
        for c in before:
            c.get("metadata", {}).pop("hook", None)
        for c in plain:
            c.get("metadata", {}).pop("hook", None)
        self.assertEqual(plain, before)
        self.assertEqual(self.full("undef,float")[0], self.full("")[0])  # the defaults
        self.assertEqual(self.full(EVIS_CONTRACT_MODE="off")[0], [])
        got, _, err = self.full(PARE_CONTRACT_OUT=self.folder(), PARE_CONTRACT_TEXT="1", PARE_CONTRACT_CALLS="0")  # the new ones win
        self.assertEqual(got, expected, err)

    def test_on_demand(self):
        """The same text as in the mode `full`, for what is listed, what stands inside of it and what it refers to. Nothing else."""
        full = {}
        order = []
        for x in self.full()[0]:
            c = json.loads(x)
            if "metadata" in c:
                full[c["metadata"]["region_id"]] = x
                order.append(c)
        loops = [c for c in order if c["kind"] == "loop"]
        header = {(c["metadata"]["function"], c["metadata"]["header_block"]): c["metadata"]["region_id"] for c in loops}
        parent = {c["metadata"]["region_id"]: header.get((c["metadata"]["function"], c["metadata"].get("parent_header"))) for c in loops}

        def ask(*wants, flags="calls,undef,float,blocks,function,locs"):
            f = self.folder() / "filter"
            f.write_text("\n".join(wants) + "\n")
            got, _, err = self.full(flags, EVIS_CONTRACT_MODE="on_demand", EVIS_CONTRACT_FILTER=f)
            out = {}
            for x in got:
                c = json.loads(x)
                if "metadata" in c:
                    out[c["metadata"]["region_id"]] = x
            return out, err

        nested = [r for r, p in parent.items() if p]
        self.assertGreater(len(nested), 10)
        rng = random.Random(3)
        for region in rng.sample(nested, 6):
            c = json.loads(full[region])["metadata"]
            top = parent[region]
            with self.subTest(top):
                got, err = ask(top)
                self.assertNotRegex(err, r"evis: ")
                inside = {r for r in parent if r == top or parent[r] == top or (parent[r] and parent[parent[r]] == top)}
                self.assertLessEqual(inside & set(got), set(got))
                self.assertIn(region, got)
                for r, x in got.items():
                    known = json.loads(full[r]) if r in full else None
                    mine = json.loads(x)
                    for y in (known, mine):  # written for itself in one mode and for a caller in the other
                        y and y["metadata"].pop("on_demand", None)
                    self.assertEqual(mine, known, r)
                extra = {r for r in got if r.split("#")[0] != c["function"]}
                self.assertLessEqual(extra, {r for r in got if any(r in t or r.split("#")[0] in t for q, t in got.items() if q != r)})
            got, _ = ask(f"{c['function']}#H{c['header_block']}", flags="undef,float")
            self.assertIn(region, got)
            self.assertEqual({r.split("#")[0] for r in got}, {c["function"]})
        whole, _ = ask("gray", "no_such_function", "crc")
        want = {r for r in full if r.split("#")[0] in ("gray", "crc")}
        self.assertLessEqual(want, set(whole))
        for r in want:
            a, b = json.loads(whole[r]), json.loads(full[r])
            self.assertEqual(a, b, r)
        self.assertEqual(ask("no_such_function")[0], {})
        self.assertIn("needs EVIS_CONTRACT_FILTER", self.full(EVIS_CONTRACT_MODE="on_demand")[2])
        self.assertIn("cannot read", self.full(EVIS_CONTRACT_MODE="on_demand", EVIS_CONTRACT_FILTER="/no/such")[2])

    def facts(self, source, passes="evis-contract", **env):
        got, spent, err = contracts_of(evis(), source, passes, {"EVIS_CONTRACT_MODE": "fast", **env}, "EVIS_CONTRACT_OUT")
        return [json.loads(x) for x in got], spent, err

    def test_fast_facts_by_hand(self):
        d = self.folder()
        (d / "in.ll").write_text(FACTS)
        got = {x["loop_id"]: x for x in self.facts(d / "in.ll")[0]}
        self.assertEqual({x["schema"] for x in got.values()}, {"evis.fast_facts.v1"})
        keys = ("header_block", "depth", "innermost", "blocks", "phis", "exits", "has_calls", "has_panics", "has_switch", "load_widths", "store_widths", "candidate_tags")
        self.assertEqual({k: tuple(x[n] for n in keys) for k, x in got.items()}, {
            "f#L0": (1, 1, False, 6, 1, 2, True, True, True, ["i8"], ["i32"], ["parser_candidate"]),
            "f#L1": (2, 2, True, 4, 1, 2, True, True, True, ["i8"], ["i32"], ["parser_candidate", "vec_prefix_candidate"]),
            "f#L2": (10, 1, True, 1, 2, 1, False, False, False, ["i8"], [], ["crc_candidate"]),
            "f#L3": (11, 1, True, 1, 1, 1, False, False, False, ["i8"], ["i8"], ["vec_candidate", "pixel_candidate"]),
            "f#L4": (12, 1, True, 1, 2, 1, False, False, False, ["float", "vector"], ["vector"], ["vec_candidate"]),
        })
        self.assertEqual((got["f#L4"]["has_floats"], got["f#L4"]["has_vectors"], got["f#L3"]["has_floats"]), (True, True, False))
        prints = {e["function"]: e["evis"] for e in self.unit("fingerprints", d / "in.ll") if "function" in e}
        self.assertEqual({x["function_fp"] for x in got.values()}, {prints["f"]})

    def test_fast_facts_agree_with_contracts(self):
        facts, fast, _ = self.facts(rust_simple())
        text, full, _ = self.full()
        loops = {c["metadata"]["region_id"]: c for c in map(json.loads, text) if c.get("kind") == "loop"}
        self.assertEqual([f["loop_id"] for f in facts if f["loop_id"] not in loops], [])
        self.assertEqual({f["loop_id"] for f in facts}, set(loops))
        self.assertGreater(len(facts), 100)
        for f in facts:
            m = loops[f["loop_id"]]["metadata"]
            self.assertEqual((f["header_block"], f["depth"], f["innermost"], f["blocks"], f.get("source")), (m["header_block"], m["depth"], m["innermost"], m["blocks"], m.get("source")))
        tags = {}
        for f in facts:
            for t in f["candidate_tags"]:
                tags.setdefault(t, set()).add(f["function"])
        for function, tag in (("gray", "pixel_candidate"), ("find", "parser_candidate"), ("invert", "vec_candidate"), ("keep", "vec_prefix_candidate")):
            self.assertIn(function, tags.get(tag, ()), tag)

    def test_fast_is_fast(self):
        """And asks for no more than it says. The time is that of the pass and its analyses by LLVM's own clock, the best of five. Nearly all of what is left is the fingerprint."""
        r = llvm("opt", f"-load-pass-plugin={evis()}", "-passes=evis-contract", "-disable-output", "-debug-pass-manager", rust_simple(), env={"EVIS_CONTRACT_MODE": "fast", "EVIS_CONTRACT_OUT": self.folder()})
        asked = set(re.findall(r"Running analysis: (\w+)", r.stderr))
        self.assertLessEqual({"DominatorTreeAnalysis", "LoopAnalysis"}, asked)
        self.assertFalse(asked & {"ScalarEvolutionAnalysis", "MemorySSAAnalysis", "AAManager", "BasicAA", "AssumptionAnalysis", "TargetLibraryAnalysis"}, asked)
        fast = min(self.facts(rust_simple())[1] for _ in range(5))
        full = min(self.full()[1] for _ in range(5))
        plain = min(self.full("undef,float")[1] for _ in range(5))
        n = len(self.facts(rust_simple())[0])
        print(f"\n    {n} loops: fast {fast * 1000:.1f} ms, full {plain * 1000:.1f} ms ({plain / fast:.1f}x), full with everything {full * 1000:.1f} ms ({full / fast:.1f}x)", file=sys.stderr)
        self.assertGreater(full, fast)

    def test_large_modules(self):
        """The time for one function does not grow with the module. It did when instructions were printed one by one: 30 times that of the full mode here."""
        d = self.folder()
        body = "".join(f"  %a{i} = add i64 %i, {i}\n  %b{i} = xor i64 %a{i}, %n\n" for i in range(20))
        (d / "in.ll").write_text(LINUX + "".join(f"define i64 @f{k}(i64 %n) {{\nentry:\n  br label %h\nh:\n  %i = phi i64 [ 0, %entry ], [ %b19, %h ]\n{body}  %c = icmp eq i64 %b19, %n\n"
                                                 "  br i1 %c, label %x, label %h\nx:\n  ret i64 %b19\n}\n" for k in range(4000)))
        facts, fast, _ = self.facts(d / "in.ll")
        self.assertEqual(len({x["function_fp"] for x in facts}), 4000)
        full = self.full("undef,float", source=d / "in.ll")[1]
        print(f"\n    4000 functions with a loop each: fast {fast * 1000:.0f} ms, full {full * 1000:.0f} ms", file=sys.stderr)
        self.assertLess(fast, 3 * full)

    def test_reading_changes_nothing(self):
        """The rest of the pipeline gives the same code, whether somebody has looked or not."""
        for passes in ("default<O3>", "lto<O3>"):
            want = without_name(self.opt(rust_simple(), passes, plugin=False).ir)
            f = self.folder() / "filter"
            f.write_text("gray\nfind#L0\n")
            for mode in ("full", "fast", "on_demand"):
                with self.subTest(passes=passes, mode=mode):
                    got = self.opt(rust_simple(), passes, {"EVIS_CONTRACT_OUT": self.folder(), "EVIS_CONTRACT_MODE": mode, "EVIS_CONTRACT_FILTER": f, "EVIS_CONTRACT_FLAGS": "calls,undef,float,blocks,function"})
                    self.assertTrue(without_name(got.ir) == want)


class Rustc(Test):
    """In the program that it is made for."""

    def build(self, env, *more, plugin=True, source=RUST, emit="asm"):
        d = self.folder()
        put(RUN / "corpus.rs", source.encode())  # one place for all, because its name gets into the program
        load = [f"-Zllvm-plugins={evis()}"] if plugin else []
        run(["rustc", *load, "-Copt-level=3", f"--emit={emit}", "-o", d / "out.s", RUN / "corpus.rs", *more], env={"RUSTC_BOOTSTRAP": "1", **env})
        return re.sub(r"\.ident.*", "", (d / "out.s").read_text()) if emit == "asm" else None

    def test_contracts_and_surveys(self):
        want = self.build({}, "-Ccodegen-units=1", plugin=False)
        d = self.folder()
        env = {"EVIS_CONTRACT_OUT": d / "c", "EVIS_CONTRACT_FLAGS": "calls,undef,float", "EVIS_SURVEY": d / "s", "EVIS_TEST_EVENTS": d / "events"}
        self.assertEqual(self.build(env, "-Ccodegen-units=1"), want)
        got = [c for f in (d / "c").glob("*.jsonl") for c in lines(f)]
        self.assertGreater(sum(c.get("kind") == "loop" for c in got), 80)
        self.assertEqual(got[-1]["schema"], "pare.process_summary.v1")

    def test_several_threads(self):
        """rustc runs LLVM in one thread for each unit. Every line has to be whole, and every loop there once."""
        d = self.folder()
        more = "".join(f"pub mod m{i} {{ #[inline(never)] pub fn sum(s: &[u{8 << i % 4}]) -> u64 {{ let mut t = {i}u64; for &x in s {{ t = t.rotate_left({i + 1}) ^ x as u64; }} t }} }}\n" for i in range(16))
        self.build({"EVIS_CONTRACT_OUT": d / "c", "EVIS_CONTRACT_MODE": "fast", "EVIS_TEST_EVENTS": d / "events", "EVIS_VEC_PREFIX": "1"}, "-Ccodegen-units=8", source=RUST + more, emit="link")  # for one file with assembly rustc makes one unit
        got = [c for f in (d / "c").glob("fast_facts-*") for c in lines(f)]
        self.assertGreater(len(got), 80)
        self.assertGreater(len({c["module"] for c in got}), 1)
        self.assertEqual(len({(c["module"], c["loop_id"]) for c in got}), len(got))


def main():
    os.environ["PATH"] = f"{Path.home() / '.cargo/bin'}:{os.environ['PATH']}"
    os.environ.setdefault("RUSTUP_TOOLCHAIN", "nightly-2026-08-15")
    start = time.time()
    shutil.rmtree(RUN, ignore_errors=True)  # of an old process with the same number
    RUN.mkdir(parents=True)
    print(f"built {evis().relative_to(ROOT)} in {time.time() - start:.0f} s", file=sys.stderr)
    if unittest.main(verbosity=2, exit=False).result.wasSuccessful():
        shutil.rmtree(RUN)
    else:
        sys.exit(f"what was tried is in {RUN.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
