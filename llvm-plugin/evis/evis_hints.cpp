// evis_hints.cpp - Engine C: facts for LLVM instead of code. Stage 1 (proved hints), stage 3 (multiplications that are better left alone) and
// the trace. The port of pare_hints.cpp as of B2-T3.
//
// STAGE 1 proves nothing. It believes the plan, whose every line went through hacks.gate, and it makes sure that the plan speaks about
// this very code:
//   1. PlanLoader has checked the hashes of the plan and that every operation of a test is defined for all inputs;
//   2. the fingerprint of the function is the recorded one. It covers the text of all its instructions, attributes, metadata other than debug
//      info, the constants it refers to, and the same for every function it can reach by direct calls, since a contract may have taken
//      those in. One changed bit anywhere and the function is left alone;
//   3. the branch is where it should be, tests what it should test, and lies in the loop the proof was about; what holds only under a
//      condition is used in a copy of the loop, behind a test of that very condition. The old loop stays and runs whenever the test fails;
//   4. the edit is done on a copy first (CloneRehearsal) and LLVM's verifier has to accept that. Only then the function itself is touched.
// Whatever does not fit is skipped and counted. All facts of a plan are about the unchanged program, so all functions of a module are compared
// before the first one is changed.
//
// The place is OptimizerEarly: inlining and simplification are over, the loop vectorizer has not started, and the contracts are from the same
// place. A link with fat LTO has no such place for a module, so there it is VectorizerStart, one function at a time.
//
// STAGE 3 needs no proof: it leaves out one optional pass of LLVM for a function and changes no instruction. See class AntiSlpVeto.
#include "evis_hints.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/LoopIterator.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/GetElementPtrTypeIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassInstrumentation.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/KnownBits.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"
#include "llvm/Transforms/Scalar/ADCE.h"
#include "llvm/Transforms/Scalar/LICM.h"
#include "llvm/Transforms/Scalar/LoopPassManager.h"
#include "llvm/Transforms/Scalar/LoopRotation.h"
#include "llvm/Transforms/Scalar/LoopUnrollPass.h"
#include "llvm/Transforms/Scalar/SimplifyCFG.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include "llvm/Transforms/Vectorize/LoopVectorize.h"
#include "llvm/Transforms/Vectorize/SLPVectorizer.h"

#include <atomic>
#include <ctime>
#include <map>
#include <set>
#include <tuple>
#include <unistd.h>

using namespace llvm;

namespace evis::hints {
namespace {

constexpr const char TraceName[] = "evis.hint"; // on a loop, only while there is a trace

using Scheme = FunctionFingerprint::Scheme;

bool ours(const Function &F) { return !F.isDeclaration() && !F.hasAvailableExternallyLinkage(); }

// What a branch or a value tests, in one word or three. Not a proof of anything, but a wrong place seldom reads the same.
std::string describe(const Value *V) {
  std::string S;
  raw_string_ostream OS(S);
  if (auto *C = dyn_cast<ICmpInst>(V))
    OS << "icmp " << ICmpInst::getPredicateName(C->getPredicate()) << " " << *C->getOperand(0)->getType();
  else if (auto *I = dyn_cast<Instruction>(V))
    OS << I->getOpcodeName() << " " << *I->getType();
  else
    OS << (isa<Constant>(V) ? "constant " : "argument ") << *V->getType();
  return S;
}

// ---------------------------------------------------------------------------------------------
// Fingerprints

// Those of one module, in the old way and in the new one. Each is made when somebody asks for it: a manifest of the old plugin holds hashes of
// the old kind, and a plan may come from either.
class Prints {
  const Module &M;
  OptimizationLevel Level;
  std::unique_ptr<FunctionFingerprint> Evis, Pare;

public:
  Prints(const Module &M, OptimizationLevel Level) : M(M), Level(Level) {}

  FunctionFingerprint &by(Scheme How) {
    std::unique_ptr<FunctionFingerprint> &P = How == Scheme::Evis ? Evis : Pare;
    if (!P)
      P = std::make_unique<FunctionFingerprint>(M, How);
    return *P;
  }
  std::string transitive(const Function &F, Scheme How) { return by(How).transitive(F, Level); }
  std::string passing(const Function &F, Scheme How) { return by(How).passing(F, Level); }
};

Scheme schemeOf(const HintPlan &P) { return P.Origin == PlanOrigin::Evis ? Scheme::Evis : Scheme::PareHints; }

// Who asks by the old name gets the fingerprints that the old planner puts into the old manifest.
Scheme schemeOfRecord() { return EvisConfig::get().Legacy.Hints.Survey.empty() ? Scheme::Evis : Scheme::PareHints; }

// ---------------------------------------------------------------------------------------------
// Recording

// One line about F, for the planner. Looks only.
std::string record(Function &F, FunctionAnalysisManager &FAM, StringRef Print, StringRef Hook) {
  AnalysisCacheGuard Quiet(F, FAM);
  DenseMap<const BasicBlock *, int> Id;
  for (const BasicBlock &B : F)
    Id[&B] = int(Id.size());
  LoopInfo &LI = FAM.getResult<LoopAnalysis>(F); // the order of its blocks is the order of a contract's instructions
  std::string S;
  raw_string_ostream OS(S);
  json::OStream J(OS);
  J.object([&] {
    J.attribute("schema", "pare.hint_record.v1"); // the planner knows this one, and reads the same from both
    J.attribute("module", json::fixUTF8(F.getParent()->getModuleIdentifier()));
    J.attribute("function", json::fixUTF8(F.getName()));
    J.attribute("fingerprint", Print);
    J.attribute("hook", Hook);
    J.attribute("args", int64_t(F.arg_size()));
    J.attributeArray("blocks", [&] { // opcodes, the loop around, what the branch tests, where it goes
      for (const BasicBlock &B : F)
        J.object([&] {
          J.attributeArray("ops", [&] {
            for (const Instruction &I : B)
              J.value(I.getOpcodeName());
          });
          const Loop *L = LI.getLoopFor(&B);
          J.attribute("loop", L ? Id.lookup(L->getHeader()) : -1);
          const Instruction *T = B.getTerminator();
          if (auto *Br = dyn_cast<CondBrInst>(T))
            J.attribute("tests", describe(Br->getCondition()));
          else if (auto *Sw = dyn_cast<SwitchInst>(T))
            J.attribute("tests", "switch " + describe(Sw->getCondition()));
          J.attributeArray("to", [&] {
            for (const BasicBlock *X : successors(&B))
              J.value(Id.lookup(X));
          });
          J.attributeArray("bits", [&] { // conditions computed here: position, description
            int At = 0;
            for (const Instruction &I : B) {
              if (I.getType()->isIntegerTy(1) && !I.isTerminator())
                J.array([&] {
                  J.value(At);
                  J.value(describe(&I));
                });
              ++At;
            }
          });
        });
    });
    J.attributeArray("loops", [&] {
      for (const Loop *L : LI.getLoopsInPreorder())
        J.object([&] {
          J.attribute("header", Id.lookup(L->getHeader()));
          J.attribute("depth", int64_t(L->getLoopDepth()));
          J.attributeArray("blocks", [&] {
            for (const BasicBlock *B : L->blocks())
              J.value(Id.lookup(B));
          });
        });
    });
  });
  return S;
}

std::string recordFile() { // a new one for every module, whatever else runs in this process or beside it
  static std::atomic<unsigned> Number{0};
  timespec T;
  clock_gettime(CLOCK_REALTIME, &T);
  return EvisConfig::get().surveyPath(Engine_Hints) + "/record-" + std::to_string(::getpid()) + "-" +
         std::to_string(uint64_t(T.tv_sec) * 1000000000u + uint64_t(T.tv_nsec)) + "-" + std::to_string(Number++) + ".jsonl";
}

// ---------------------------------------------------------------------------------------------
// Applying

struct Size {
  uint64_t Blocks = 0, Instructions = 0, Branches = 0, Panics = 0;
  void add(const Function &F) {
    for (const BasicBlock &B : F) {
      ++Blocks;
      for (const Instruction &I : B) {
        ++Instructions;
        Branches += isa<CondBrInst>(I) || isa<SwitchInst>(I);
        if (auto *C = dyn_cast<CallBase>(&I))
          Panics += C->doesNotReturn();
      }
    }
  }
};

struct Job {
  Function *F;
  const HintPlan *P;
  std::vector<const HintItem *> Use;
};

using Closing = std::map<int, SmallPtrSet<const BasicBlock *, 4>>; // block -> ways out of it that are never taken

class Applier {
  Module &M;
  const EvisConfig &Cfg = EvisConfig::get();
  std::vector<std::pair<std::string, std::string>> Log; // hint, what became of it
  std::vector<GlobalVariable *> Made;                   // tables
  std::map<std::string, unsigned> Skipped;
  unsigned Applied = 0, Rejected = 0;

public:
  explicit Applier(Module &M) : M(M) {}

  void skip(const HintItem &H, const char *Why) {
    ++Skipped[Why];
    Log.push_back({H.Id, Why});
  }
  void skip(const HintPlan &P, const char *Why) {
    for (const HintItem &H : P.Hints)
      skip(H, Why);
  }
  bool skippedAny() const { return !Skipped.empty(); }
  void done(const Job &J, const std::map<const HintItem *, const char *> &Left) {
    for (const HintItem *H : J.Use) {
      if (auto It = Left.find(H); It != Left.end()) {
        skip(*H, It->second);
        continue;
      }
      ++Applied;
      Log.push_back({H->Id, "applied"});
    }
  }

  // Keeps the hints that fit the function. Looks only.
  void select(Job &J) {
    Function &F = *J.F;
    std::vector<BasicBlock *> At;
    for (BasicBlock &B : F)
      At.push_back(&B);
    DominatorTree DT(F);
    LoopInfo LI(DT);
    Closing Closed;
    std::set<const HintItem *> Odd; // numbers of blocks that there are not, or the same way a second time
    std::set<std::pair<int, int>> Twice;
    for (const HintItem &H : J.P->Hints) {
      if (!inside(H, int(At.size())) || (H.Kind == HintItem::Edge && !Twice.insert({H.Block, H.To}).second))
        Odd.insert(&H);
      else if (H.Kind == HintItem::Edge)
        Closed[H.Block].insert(At[size_t(H.To)]);
    }
    for (const HintItem &H : J.P->Hints)
      if (const char *Why = Odd.count(&H)                                          ? "malformed"
                            : H.Kind == HintItem::Version && !Cfg.Hints.Versions ? "not asked for"
                                                                                 : misfit(H, At, DT, LI, Closed))
        skip(H, Why);
      else
        J.Use.push_back(&H);
  }

  // Does it, on the function or on a copy of it. Places are found before anything moves. Returns what came to nothing, and why.
  // If ExitLost is non-null, appends headers of loops (and their ancestors) that lose an exit during hint application.
  std::map<const HintItem *, const char *> edit(Function &F, const Job &J, SmallVectorImpl<WeakTrackingVH> *ExitLost = nullptr) {
    std::vector<BasicBlock *> At;
    for (BasicBlock &B : F)
      At.push_back(&B);
    std::vector<std::pair<Instruction *, const HintItem *>> Bits;
    std::vector<Copy> Copies;
    std::vector<std::tuple<Instruction *, Value *, const HintItem *>> Entries; // a value, and the number it depends on
    for (const HintItem *H : J.Use) {
      if (H->Kind == HintItem::Table)
        Entries.push_back({instruction(At[size_t(H->Block)], H->At), outer(F, At, H->Guard[0]), H});
      if (H->Kind == HintItem::Bit)
        Bits.push_back({instruction(At[size_t(H->Block)], H->At), H});
      if (H->Kind != HintItem::Version)
        continue;
      Copy C{H, WeakTrackingVH(At[size_t(H->Header)]), {}, {}};
      for (const HintWay &W : H->Ways)
        C.Cuts.push_back({WeakTrackingVH(At[size_t(W.Block)]), ways(At[size_t(W.Block)], At[size_t(W.To)])});
      for (const HintOp &X : H->Guard)
        if (X.What == HintOp::Arg || X.What == HintOp::Outer)
          C.Values.push_back(WeakTrackingVH(outer(F, At, X)));
      Copies.push_back(std::move(C));
    }
    SmallVector<std::pair<WeakTrackingVH, unsigned>, 8> LoopExitsBefore;
    auto countExitEdges = [](const Loop &L) {
      SmallVector<std::pair<BasicBlock *, BasicBlock *>, 8> Edges;
      L.getExitEdges(Edges);
      return unsigned(Edges.size());
    };
    auto recordAncestors = [&](Loop *L) {
      for (; L; L = L->getParentLoop())
        ExitLost->push_back(WeakTrackingVH(L->getHeader()));
    };
    if (ExitLost) {
      DominatorTree PreDT(F);
      LoopInfo PreLI(PreDT);
      for (Loop *L : PreLI.getLoopsInPreorder())
        LoopExitsBefore.push_back({WeakTrackingVH(L->getHeader()), countExitEdges(*L)});
      for (const HintItem *H : J.Use)
        if (H->Kind == HintItem::Edge)
          if (Loop *L = PreLI.getLoopFor(At[size_t(H->Block)]); L && !L->contains(At[size_t(H->To)]))
            recordAncestors(L);
      for (auto &[I, H] : Bits) {
        (void)H;
        if (Loop *L = PreLI.getLoopFor(I->getParent()))
          for (const User *U : I->users())
            if (auto *Br = dyn_cast<CondBrInst>(U);
                Br && L->contains(Br->getParent()) && (!L->contains(Br->getSuccessor(0)) || !L->contains(Br->getSuccessor(1)))) {
              recordAncestors(L);
              break;
            }
      }
    }
    SmallVector<WeakTrackingVH, 8> Dead; // deleted at the end: the condition of a closed branch may have a hint of its own
    for (const HintItem *H : J.Use)
      if (H->Kind == HintItem::Edge)
        close(At[size_t(H->Block)], ways(At[size_t(H->Block)], At[size_t(H->To)]), Dead);
    for (auto &[I, Of, H] : Entries) {
      I->replaceAllUsesWith(entry(*H, I->getParent(), Of));
      Dead.push_back(I);
    }
    // What is proved is the value of a bit that has one. Whoever only puts the constant in its place may do that for poison and undef as well. But to
    // assume either is undefined, even where a select would have hidden it. So that is only for bits that always have a value.
    std::optional<DominatorTree> Now; // since the edges were closed
    for (auto &[I, H] : Bits) {
      SmallPtrSet<const User *, 2> Keep;
      if (Cfg.Hints.Assume && !Now)
        Now.emplace(F);
      if (Cfg.Hints.Assume && isGuaranteedNotToBeUndefOrPoison(I, /*AC=*/nullptr, I, &*Now)) {
        IRBuilder<> B(I->getParent(), isa<PHINode>(I) ? I->getParent()->getFirstInsertionPt() : std::next(I->getIterator()));
        Value *Fact = I;
        if (!H->Value)
          Keep.insert(cast<User>(Fact = B.CreateNot(I)));
        CallInst *A = B.CreateAssumption(Fact);
        if (H->Value)
          Keep.insert(A);
      }
      I->replaceUsesWithIf(ConstantInt::getBool(F.getContext(), H->Value), [&](const Use &U) { return !Keep.contains(U.getUser()); });
      Dead.push_back(I);
    }
    std::map<const HintItem *, const char *> Left;
    auto Sweep = [&] {
      for (WeakTrackingVH &V : Dead)
        if (auto *I = dyn_cast_or_null<Instruction>(V))
          RecursivelyDeleteTriviallyDeadInstructions(I);
      Dead.clear();
      removeUnreachableBlocks(F);
    };
    Sweep();
    for (Copy &C : Copies) {
      if (const char *Why = version(F, C, Dead))
        Left[C.H] = Why;
      else if (ExitLost)
        ExitLost->push_back(C.Header);
      Sweep();
    }
    if (ExitLost && !LoopExitsBefore.empty()) {
      DominatorTree PostDT(F);
      LoopInfo PostLI(PostDT);
      for (auto &[Hdr, OldExits] : LoopExitsBefore)
        if (auto *H = dyn_cast_or_null<BasicBlock>(static_cast<Value *>(Hdr)))
          if (Loop *L = PostLI.getLoopFor(H); L && L->getHeader() == H && countExitEdges(*L) < OldExits)
            recordAncestors(L);
    }
    return Left;
  }
  void keep() { Made.clear(); } // the tables of the last edit stay

  // Takes away versions of loops that LLVM vectorizes as they are, checks and all: if it can say beforehand in which turn each check would fail, it runs
  // the turns before that in vectors by itself. Then a version saves checks only in the turns that are left over for the end, fewer than one
  // turn of the vector loop does at once, and pays its test at every entry. For bytes these can be a hundred turns, for four doubles they are three.
  // Found out by letting LLVM do it, on a copy that has all hints but the versions.
  void dropIdle(Job &J, FunctionAnalysisManager &FAM) {
    Job Rest{J.F, J.P, {}};
    copy_if(J.Use, std::back_inserter(Rest.Use), [](const HintItem *H) { return H->Kind != HintItem::Version; });
    if (Rest.Use.size() == J.Use.size())
      return;
    std::map<std::string, uint64_t> Steps; // turns of the old loop in one of the vector loop
    {
      CloneRehearsal Trial(*J.F, &FAM);
      Function &F = Trial.fn();
      std::vector<BasicBlock *> At;
      for (BasicBlock &B : F)
        At.push_back(&B);
      std::vector<std::pair<const HintItem *, WeakTrackingVH>> Headers;
      for (const HintItem *H : J.Use)
        if (H->Kind == HintItem::Version)
          Headers.push_back({H, WeakTrackingVH(At[size_t(H->Header)])});
      edit(F, Rest);
      for (GlobalVariable *G : Made)
        Trial.track(G);
      Made.clear();
      {
        DominatorTree DT(F);
        LoopInfo LI(DT);
        for (auto &[H, V] : Headers)
          if (auto *B = dyn_cast_or_null<BasicBlock>(V))
            if (Loop *L = LI.getLoopFor(B); L && L->getHeader() == B)
              name(*L, H->Id);
      }
      FunctionPassManager Usual;
      Usual.addPass(createFunctionToLoopPassAdaptor(LoopRotatePass()));
      Usual.addPass(LoopVectorizePass());
      FAM.invalidate(F, PreservedAnalyses::none());
      Usual.run(F, FAM);
      DominatorTree DT(F);
      LoopInfo LI(DT);
      for (const Loop *L : LI.getLoopsInPreorder()) // what is left of a loop for the last turns keeps its name
        if (MDNode *N = findOptionMDForLoop(L, TraceName); N && N->getNumOperands() == 2 && findOptionMDForLoop(L, "llvm.loop.isvectorized"))
          if (uint64_t &S = Steps[cast<MDString>(N->getOperand(1))->getString().str()]; true)
            S = std::max(S, step(*L));
    }
    erase_if(J.Use, [&](const HintItem *H) {
      auto It = H->Kind == HintItem::Version ? Steps.find(H->Id) : Steps.end();
      if (It == Steps.end() || It->second < 2)
        return false;
      const auto Test = count_if(H->Guard, [](const HintOp &X) { return X.What != HintOp::Const && X.What != HintOp::Arg && X.What != HintOp::Outer; });
      // Half of these turns on average, and a comparison and a branch for each way. The planner wants the test back twice as well (MARGIN in versions.py).
      const bool Idle = (It->second - 1) / 2.0 * 2 * double(H->Ways.size()) < 2.0 * double(Test);
      if (Idle)
        skip(*H, "LLVM vectorizes the loop as it is");
      return Idle;
    });
  }
  // By how much the counter of a loop grows in one turn, if its last branch asks for that counter. Else 0.
  static uint64_t step(const Loop &L) {
    using namespace PatternMatch;
    const BasicBlock *Latch = L.getLoopLatch();
    auto *Br = Latch ? dyn_cast<CondBrInst>(Latch->getTerminator()) : nullptr;
    Value *Count;
    const APInt *By;
    if (!Br || !match(Br->getCondition(), m_ICmp(m_Add(m_Value(Count), m_APInt(By)), m_Value())))
      return 0;
    auto *P = dyn_cast<PHINode>(Count);
    return P && P->getParent() == L.getHeader() && !By->isNegative() ? By->getLimitedValue() : 0;
  }

  // Innermost loops with multiple exits or an uncountable (data-dependent) exit, e.g. linked-list walks or search loops.
  // Unrolling an enclosing loop around one of these duplicates unpredictable branches across static copies.
  static unsigned earlyExitLoops(Function &F, FunctionAnalysisManager &FAM) {
    const LoopInfo &LI = FAM.getResult<LoopAnalysis>(F);
    ScalarEvolution &SE = FAM.getResult<ScalarEvolutionAnalysis>(F);
    unsigned N = 0;
    for (const Loop *L : LI.getLoopsInPreorder()) {
      if (!L->isInnermost())
        continue;
      SmallVector<BasicBlock *, 8> Exits;
      L->getExitingBlocks(Exits);
      if (Exits.size() > 1 || isa<SCEVCouldNotCompute>(SE.getBackedgeTakenCount(L)))
        ++N;
    }
    return N;
  }

  // Innermost scalar loops (excluding loops already vectorized by LLVM).
  static unsigned scalarLoops(Function &F, FunctionAnalysisManager &FAM) {
    const LoopInfo &LI = FAM.getResult<LoopAnalysis>(F);
    unsigned N = 0;
    for (const Loop *L : LI.getLoopsInPreorder())
      if (L->isInnermost() && !findOptionMDForLoop(L, "llvm.loop.isvectorized"))
        ++N;
    return N;
  }

  // A tiny register-only loop (<= 8 non-PHI/non-debug/non-assume instructions, no memory/calls) that already
  // had a small constant bound receives remainder-free constant unrolling from plain LLVM; stripping its constant
  // exit leaves either a runtime-unroll remainder branch (double mispredict) or a 1x loop capped by taken-branch
  // front-end bandwidth on OoO x86-64 cores.
  static bool isTinyPureLoop(const Loop &L) {
    unsigned Insts = 0;
    for (const BasicBlock *B : L.blocks()) {
      for (const Instruction &I : *B) {
        if (isa<PHINode>(I) || isa<DbgInfoIntrinsic>(I))
          continue;
        if (const auto *II = dyn_cast<IntrinsicInst>(&I); II && II->getIntrinsicID() == Intrinsic::assume)
          continue;
        if (I.mayReadOrWriteMemory() || isa<CallBase>(I))
          return false;
        if (++Insts > 8)
          return false;
      }
    }
    return Insts > 0;
  }

  // Metadata-only unroll pin on loops that lost an exit and all their ancestor loops (same metadata mechanism as `mark`).
  static void pinUnroll(Function &F, ArrayRef<WeakTrackingVH> ExitLost) {
    if (ExitLost.empty())
      return;
    DominatorTree DT(F);
    LoopInfo LI(DT);
    SmallPtrSet<Loop *, 8> Seen;
    for (const WeakTrackingVH &V : ExitLost) {
      auto *H = dyn_cast_or_null<BasicBlock>(static_cast<Value *>(V));
      if (!H)
        continue;
      for (Loop *L = LI.getLoopFor(H); L; L = L->getParentLoop())
        if (Seen.insert(L).second)
          L->setLoopAlreadyUnrolled();
    }
  }

  // Surgical metadata-only unroll pin on specific innermost loops whose small constant upper bound was removed by a hint.
  static void pinLoopsOnly(Function &F, ArrayRef<WeakTrackingVH> Headers) {
    if (Headers.empty())
      return;
    DominatorTree DT(F);
    LoopInfo LI(DT);
    SmallPtrSet<Loop *, 8> Seen;
    for (const WeakTrackingVH &V : Headers) {
      auto *H = dyn_cast_or_null<BasicBlock>(static_cast<Value *>(V));
      if (!H)
        continue;
      if (Loop *L = LI.getLoopFor(H); L && Seen.insert(L).second)
        L->setLoopAlreadyUnrolled();
    }
  }

  // The same on a copy that is thrown away, whatever comes out. False if LLVM does not accept it.
  // Also rehearses Cleanup when an exit was removed from a loop, setting PinUnroll if Cleanup proliferates innermost early-exit loops,
  // or recording PinConstBlocks / DropConstBlocks when deleting a small constant-bounded exit turns a loop runtime-bounded and downstream
  // runtime unrolling splits it into an unrolled loop plus remainder loop.
  bool rehearse(const Job &J, FunctionAnalysisManager &FAM, FunctionPassManager &Cleanup, bool &PinUnroll, SmallVectorImpl<int> &PinConstBlocks,
                SmallVectorImpl<int> &DropConstBlocks) {
    PinUnroll = false;
    PinConstBlocks.clear();
    DropConstBlocks.clear();
    CloneRehearsal Trial(*J.F, &FAM);

    // Snapshot multi-exit innermost loops with a small constant upper bound (<= 128) BEFORE editing.
    constexpr unsigned kSmallConstBound = 128;
    SmallVector<std::pair<WeakTrackingVH, int>, 4> SmallConstBefore;
    const bool MayDropExit = Cfg.Hints.Cleanup && !Cfg.Hints.Placebo &&
                             any_of(J.Use, [](const HintItem *H) { return H->Kind == HintItem::Edge || H->Kind == HintItem::Bit; });
    if (MayDropExit) {
      DenseMap<const BasicBlock *, int> BlockIdx;
      int Idx = 0;
      for (const BasicBlock &B : Trial.fn())
        BlockIdx[&B] = Idx++;
      const LoopInfo &PreLI = FAM.getResult<LoopAnalysis>(Trial.fn());
      ScalarEvolution &PreSE = FAM.getResult<ScalarEvolutionAnalysis>(Trial.fn());
      for (const Loop *L : PreLI.getLoopsInPreorder()) {
        if (!L->isInnermost())
          continue;
        SmallVector<BasicBlock *, 8> Exits;
        L->getExitingBlocks(Exits);
        if (Exits.size() <= 1)
          continue;
        const unsigned MaxTC = PreSE.getSmallConstantMaxTripCount(L);
        if (MaxTC > 0 && MaxTC <= kSmallConstBound)
          SmallConstBefore.push_back({WeakTrackingVH(L->getHeader()), BlockIdx.lookup(L->getHeader())});
      }
      FAM.invalidate(Trial.fn(), PreservedAnalyses::none());
    }

    SmallVector<WeakTrackingVH, 8> ExitLost;
    const auto Left = edit(Trial.fn(), J, &ExitLost);
    for (GlobalVariable *G : Made)
      Trial.track(G);
    Made.clear();
    std::string Why;
    if (!Trial.verify(Why, Cfg.FaultInject)) {
      errs() << "evis_hints: " << J.F->getName() << " is left as it was, LLVM does not accept the changed copy: " << Why << "\n";
      ++Rejected;
      for (const HintItem *H : J.Use)
        skip(*H, "refused by the verifier");
      return false;
    }
    if (!Cfg.Hints.Cleanup || Cfg.Hints.Placebo || Left.size() == J.Use.size() || ExitLost.empty())
      return true;
    const unsigned Versions = unsigned(count_if(J.Use, [&](const HintItem *H) { return H->Kind == HintItem::Version && !Left.count(H); }));
    FAM.invalidate(Trial.fn(), PreservedAnalyses::none());

    // Detect loops whose small constant upper bound disappeared when an edge/bit hint closed their constant exit.
    SmallVector<std::pair<WeakTrackingVH, int>, 4> LostConst;
    if (!SmallConstBefore.empty()) {
      const LoopInfo &PostLI = FAM.getResult<LoopAnalysis>(Trial.fn());
      ScalarEvolution &PostSE = FAM.getResult<ScalarEvolutionAnalysis>(Trial.fn());
      for (const auto &[VH, OrigIdx] : SmallConstBefore) {
        auto *H = dyn_cast_or_null<BasicBlock>(static_cast<Value *>(VH));
        const Loop *L = H ? PostLI.getLoopFor(H) : nullptr;
        if (!L || !L->isInnermost() || L->getHeader() != H)
          continue;
        const unsigned PostMaxTC = PostSE.getSmallConstantMaxTripCount(L);
        if (PostMaxTC == 0 || PostMaxTC > kSmallConstBound)
          LostConst.push_back({WeakTrackingVH(H), OrigIdx});
      }
    }

    const unsigned Before = earlyExitLoops(Trial.fn(), FAM);
    const unsigned ScalarPreCleanup = LostConst.empty() ? 0 : scalarLoops(Trial.fn(), FAM);
    FAM.invalidate(Trial.fn(), Cleanup.run(Trial.fn(), FAM));
    const unsigned After = earlyExitLoops(Trial.fn(), FAM);
    PinUnroll = After > Before + Versions;

    // If a small constant-bounded loop became runtime-bounded, probe downstream vectorization + runtime unrolling
    // on the throwaway clone (with all unrelated loops pinned so only the affected loop can unroll).
    if (!PinUnroll && !LostConst.empty()) {
      DenseMap<const BasicBlock *, int> WatchIdx;
      for (const auto &[VH, OrigIdx] : LostConst)
        if (auto *H = dyn_cast_or_null<BasicBlock>(static_cast<Value *>(VH)))
          WatchIdx[H] = OrigIdx;
      DenseMap<int, bool> TinyPure;
      const LoopInfo &MidLI = FAM.getResult<LoopAnalysis>(Trial.fn());
      bool AnyAlive = false;
      for (Loop *L : MidLI.getLoopsInPreorder()) {
        if (!L->isInnermost())
          continue;
        if (auto It = WatchIdx.find(L->getHeader()); It != WatchIdx.end()) {
          AnyAlive = true;
          TinyPure[It->second] = isTinyPureLoop(*L);
        } else {
          L->setLoopAlreadyUnrolled();
        }
      }
      auto Classify = [&] {
        for (const auto &[VH, OrigIdx] : LostConst) {
          if (TinyPure.lookup(OrigIdx))
            DropConstBlocks.push_back(OrigIdx);
          else
            PinConstBlocks.push_back(OrigIdx);
        }
      };
      const unsigned ScalarPostCleanup = scalarLoops(Trial.fn(), FAM);
      if (ScalarPostCleanup > ScalarPreCleanup + Versions) {
        Classify();
      } else if (AnyAlive) {
        FAM.invalidate(Trial.fn(), PreservedAnalyses::none());
        FunctionPassManager UnrollProbe;
        UnrollProbe.addPass(LoopVectorizePass());
        UnrollProbe.addPass(LoopUnrollPass(LoopUnrollOptions(/*OptLevel=*/3)));
        FAM.invalidate(Trial.fn(), UnrollProbe.run(Trial.fn(), FAM));
        if (scalarLoops(Trial.fn(), FAM) > ScalarPostCleanup)
          Classify();
      }
    }
    return true;
  }

  void write(const Size &Before, const Size &Edited, const Size &After, size_t Functions) const {
    const std::string Path = Cfg.logPath(Engine_Hints);
    if (Path.empty())
      return;
    std::string S;
    raw_string_ostream OS(S);
    json::OStream J(OS);
    auto Sizes = [&](const char *Key, const Size &X) {
      J.attributeObject(Key, [&] {
        J.attribute("blocks", int64_t(X.Blocks));
        J.attribute("instructions", int64_t(X.Instructions));
        J.attribute("branches", int64_t(X.Branches));
        J.attribute("panic_calls", int64_t(X.Panics));
      });
    };
    J.object([&] {
      J.attribute("schema", "pare.hint_stats.v1");
      J.attribute("engine", "hints");
      J.attribute("module", json::fixUTF8(M.getModuleIdentifier()));
      J.attribute("manifest", PlanLoader::get().Digests.PlanSha256);
      J.attribute("placebo", Cfg.Hints.Placebo);
      J.attribute("applied", int64_t(Applied));
      J.attributeObject("skipped", [&] {
        for (auto &[Why, N] : Skipped)
          J.attribute(Why, int64_t(N));
      });
      J.attribute("functions", int64_t(Functions));
      J.attribute("rejected_functions", int64_t(Rejected));
      Sizes("before", Before);
      Sizes("edited", Edited);
      Sizes("after", After);
      J.attributeArray("hints", [&] {
        for (auto &[Id, What] : Log)
          J.array([&] {
            J.value(json::fixUTF8(Id));
            J.value(What);
          });
      });
    });
    JsonLog::append(Path, S);
  }

private:
  struct Copy { // a version of a loop to be made. Handles, since hints without a condition go first and may take things away
    const HintItem *H;
    WeakTrackingVH Header;
    std::vector<std::pair<WeakTrackingVH, SmallVector<unsigned, 2>>> Cuts; // block, which of its ways
    std::vector<WeakTrackingVH> Values;                                    // for the leaves of the guard, in order
  };

  // Whether everything that is used as an index below is one. The loader answers for widths and operands, but only here is it known how many blocks
  // there are, and a wrong number would read behind the end.
  static bool inside(const HintItem &H, int Blocks) {
    auto Block = [&](int B) { return B >= 0 && B < Blocks; };
    if (!Block(H.Block) || H.Header >= Blocks || any_of(H.Guard, [&](const HintOp &X) { return X.What == HintOp::Outer && !Block(X.Block); }))
      return false;
    switch (H.Kind) {
    case HintItem::Edge: return Block(H.To);
    case HintItem::Bit: return true;
    case HintItem::Table:
      return H.Guard.size() == 1 && (H.Guard[0].What == HintOp::Arg || H.Guard[0].What == HintOp::Outer) && H.Guard[0].Width <= 8 &&
             H.Values.size() == size_t(1) << H.Guard[0].Width && H.Width >= 1 && H.Width <= 64;
    case HintItem::Version: {
      std::set<std::pair<int, int>> Twice; // a way can be closed once
      return Block(H.Header) && !H.Ways.empty() && !H.Guard.empty() && H.Guard.back().Width == 1 && H.First < int(H.Guard.size()) &&
             all_of(H.Ways, [&](const HintWay &W) { return Block(W.Block) && Block(W.To) && Twice.insert({W.Block, W.To}).second; });
    }
    }
    return false;
  }

  static const char *misfit(const HintItem &H, ArrayRef<BasicBlock *> At, const DominatorTree &DT, const LoopInfo &LI, const Closing &Closed) {
    BasicBlock *B = At[size_t(H.Block)];
    if (H.Header >= 0) {
      const Loop *L = LI.getLoopFor(At[size_t(H.Header)]);
      if (!L || L->getHeader() != At[size_t(H.Header)] || int(L->getLoopDepth()) != H.Depth || !L->contains(B))
        return "not the loop of the proof";
    }
    if (H.Kind == HintItem::Table) {
      auto *I = dyn_cast_or_null<PHINode>(instruction(B, H.At));
      Value *Of = outer(*B->getParent(), At, H.Guard[0]);
      if (!I || !I->getType()->isIntegerTy(H.Width) || describe(I) != H.Tests)
        return "no such value";
      auto *N = dyn_cast_or_null<Instruction>(Of);
      if (!Of || !Of->getType()->isIntegerTy(H.Guard[0].Width) || (N && (N == I || !DT.dominates(N, &*B->getFirstInsertionPt()))))
        return "the number is not there yet";
      return nullptr;
    }
    if (H.Kind == HintItem::Bit) {
      Instruction *I = instruction(B, H.At);
      if (!I || !I->getType()->isIntegerTy(1) || I->isTerminator())
        return "no such condition";
      return describe(I) == H.Tests ? nullptr : "the condition is another one";
    }
    if (H.Kind == HintItem::Version) {
      const Loop *L = LI.getLoopFor(At[size_t(H.Header)]);
      if ("loop of " + std::to_string(L->getNumBlocks()) != H.Tests || H.Block != H.Header || !L->isInnermost())
        return "not the loop of the proof";
      Closing Here;
      for (const HintWay &W : H.Ways) {
        if (auto It = Closed.find(W.Block); It != Closed.end())
          Here[W.Block].insert(It->second.begin(), It->second.end());
        Here[W.Block].insert(At[size_t(W.To)]);
      }
      for (const HintWay &W : H.Ways) {
        if (!L->contains(At[size_t(W.Block)]) || L->contains(At[size_t(W.To)]))
          return "the branch does not leave the loop";
        if (const char *Why = blocked(At[size_t(W.Block)], At[size_t(W.To)], W.Tests, Here[W.Block]))
          return Why;
      }
      for (const HintOp &X : H.Guard)
        if (X.What == HintOp::Arg || X.What == HintOp::Outer) {
          Value *V = outer(*B->getParent(), At, X);
          if (!V || !V->getType()->isIntegerTy(X.Width))
            return "no such value in front of the loop";
        }
      return nullptr;
    }
    return blocked(B, At[size_t(H.To)], H.Tests, Closed.at(H.Block));
  }

  static Value *outer(Function &F, ArrayRef<BasicBlock *> At, const HintOp &X) {
    if (X.What == HintOp::Arg)
      return X.At >= 0 && size_t(X.At) < F.arg_size() ? F.getArg(unsigned(X.At)) : nullptr;
    return instruction(At[size_t(X.Block)], X.At);
  }

  // Why the way from B to To cannot be closed, or null.
  static const char *blocked(BasicBlock *B, BasicBlock *To, StringRef Tests, const SmallPtrSet<const BasicBlock *, 4> &Never) {
    if (all_of(successors(B), [&](const BasicBlock *S) { return Never.contains(S); }))
      return "every way out would be closed"; // then the block is dead itself. Another hint may say so, this one does not
    Instruction *T = B->getTerminator();
    if (auto *Br = dyn_cast<CondBrInst>(T)) {
      if ((Br->getSuccessor(0) == To) == (Br->getSuccessor(1) == To))
        return "the branch does not go there";
      return describe(Br->getCondition()) == Tests ? nullptr : "the branch tests something else";
    }
    if (auto *Sw = dyn_cast<SwitchInst>(T)) {
      if (!is_contained(successors(Sw), To))
        return "the branch does not go there";
      if (isa<UnreachableInst>(To->getFirstNonPHIOrDbg())) // `close` would put the same thing in its place, and Cleanup would run for nothing
        return "the branch already leads to unreachable";
      return "switch " + describe(Sw->getCondition()) == Tests ? nullptr : "the branch tests something else";
    }
    return "no branch";
  }

  static Instruction *instruction(BasicBlock *B, int N) {
    if (N >= 0)
      for (Instruction &I : *B)
        if (!N--)
          return &I;
    return nullptr;
  }

  // The entry of a table, at the start of block B. A small table is a constant that is shifted.
  Value *entry(const HintItem &H, BasicBlock *Where, Value *Of) {
    IRBuilder<> B(Where, Where->getFirstInsertionPt());
    const size_t Bits = H.Values.size() * H.Width;
    Type *T = B.getIntNTy(H.Width);
    if (!isGuaranteedNotToBeUndefOrPoison(Of, nullptr, &*B.GetInsertPoint()))
      Of = B.CreateFreeze(Of);
    if (Bits <= 64) {
      uint64_t All = 0;
      for (size_t I = 0; I < H.Values.size(); ++I)
        All |= H.Values[I] << (I * H.Width);
      return B.CreateTrunc(B.CreateLShr(B.getInt64(All), B.CreateMul(B.CreateZExt(Of, B.getInt64Ty()), B.getInt64(H.Width))), T);
    }
    Type *Cell = B.getIntNTy(unsigned(std::max<uint64_t>(8, PowerOf2Ceil(H.Width))));
    std::vector<Constant *> Cells;
    for (uint64_t V : H.Values)
      Cells.push_back(ConstantInt::get(Cell, V));
    auto *Array = ArrayType::get(Cell, Cells.size());
    auto *G = new GlobalVariable(M, Array, /*isConstant=*/true, GlobalValue::PrivateLinkage, ConstantArray::get(Array, Cells), "evis_table");
    G->setUnnamedAddr(GlobalValue::UnnamedAddr::Global);
    Made.push_back(G);
    Value *P = B.CreateInBoundsGEP(Array, G, {B.getInt64(0), B.CreateZExt(Of, B.getInt64Ty())});
    return B.CreateTrunc(B.CreateLoad(Cell, P), T);
  }

  // Two versions of a loop: the one that is there loses the ways that are never taken if the guard holds, a copy of the old one runs
  // if it does not. Looks at everything before it changes anything. Returns why it did nothing, or null.
  const char *version(Function &F, Copy &C, SmallVectorImpl<WeakTrackingVH> &Dead) {
    DominatorTree DT(F);
    LoopInfo LI(DT);
    auto *Header = dyn_cast_or_null<BasicBlock>(C.Header);
    Loop *L = Header ? LI.getLoopFor(Header) : nullptr;
    if (!L || L->getHeader() != Header || !L->isInnermost() || !L->getLoopLatch())
      return "nothing is left of the loop";
    if (!L->isSafeToClone() || any_of(predecessors(Header), [](const BasicBlock *P) { return isa<IndirectBrInst>(P->getTerminator()) || isa<CallBrInst>(P->getTerminator()); }))
      return "a loop that cannot be copied";
    for (auto &[B, Ways] : C.Cuts) {
      auto *From = dyn_cast_or_null<BasicBlock>(B);
      if (!From || !L->contains(From) || any_of(Ways, [&](unsigned N) { return N >= From->getTerminator()->getNumSuccessors() || L->contains(From->getTerminator()->getSuccessor(N)); }))
        return "nothing is left of the loop";
    }
    for (WeakTrackingVH &V : C.Values)
      if (auto *I = dyn_cast_or_null<Instruction>(V); !V || (I && (L->contains(I) || !DT.dominates(I, Header))))
        return "no such value in front of the loop";

    simplifyLoop(L, &DT, &LI, nullptr, nullptr, nullptr, /*PreserveLCSSA=*/false); // a block in front of it, and exits of its own
    formLCSSA(*L, DT, &LI, nullptr);
    BasicBlock *Check = L->getLoopPreheader();
    if (!Check || !L->hasDedicatedExits())
      return "a loop that cannot be copied";
    BasicBlock *Fast = SplitBlock(Check, Check->getTerminator(), &DT, &LI);
    ValueToValueMapTy Map;
    SmallVector<BasicBlock *, 8> Blocks, Exits;
    cloneLoopWithPreheader(Fast, Check, L, Map, ".slow", &LI, &DT, Blocks);
    remapInstructionsInBlocks(Blocks, Map);
    L->getUniqueExitBlocks(Exits);
    for (BasicBlock *E : Exits)
      for (PHINode &P : E->phis())
        for (unsigned I = 0, N = P.getNumIncomingValues(); I < N; ++I) {
          Value *V = P.getIncomingValue(I), *W = Map.lookup(V);
          P.addIncoming(W ? W : V, cast<BasicBlock>(Map.lookup(P.getIncomingBlock(I))));
        }

    // The test and the fast loop have to see the same values. An undefined one could be another one at every look.
    Instruction *T = Check->getTerminator();
    IRBuilder<> B(T);
    std::vector<Value *> Values;
    for (WeakTrackingVH &H : C.Values) {
      Value *V = H;
      if (!isGuaranteedNotToBeUndefOrPoison(V, nullptr, T, &DT)) {
        Value *Fixed = B.CreateFreeze(V);
        V->replaceUsesWithIf(Fixed, [&](const Use &U) {
          auto *I = dyn_cast<Instruction>(U.getUser());
          return I && (I->getParent() == Fast || L->contains(I));
        });
        V = Fixed;
      }
      Values.push_back(V);
    }
    auto *Slow = cast<BasicBlock>(Map.lookup(Fast));
    guard(B, C.H->Guard, Values, C.H->First, Slow, Fast);
    T->eraseFromParent();
    for (auto &[From, Ways] : C.Cuts)
      close(cast<BasicBlock>(From), Ways, Dead);
    mark(*L, *C.H); // after that, since the name of a loop hangs on its last branch
    return nullptr;
  }

  // What becomes of the two loops is up to LLVM. To keep it from unrolling the old one changed nothing, and to tell it that the old one runs for
  // few turns made the inflate loop of yazi slower (0.857 instead of 0.841 of the instructions of the workload).
  void mark(Loop &Fast, const HintItem &H) const {
    if (Cfg.Hints.Vector != EvisConfig::VectorMode::Off)
      addStringMetadataToLoop(&Fast, "llvm.loop.vectorize.enable", 1);
    if (!Cfg.Hints.Trace.empty())
      name(Fast, H.Id);
  }
  static void name(Loop &L, StringRef Id) {
    LLVMContext &Ctx = L.getHeader()->getContext();
    L.setLoopID(makePostTransformationMetadata(Ctx, L.getLoopID(), {}, {MDNode::get(Ctx, {MDString::get(Ctx, TraceName), MDString::get(Ctx, Id)})}));
  }

  // Computes the test at B and ends the block: to Yes if it holds, else to No. If operation `First` is false, it goes to No right there.
  static void guard(IRBuilder<> &B, ArrayRef<HintOp> Ops, ArrayRef<Value *> Values, int First, BasicBlock *No, BasicBlock *Yes) {
    std::vector<Value *> V;
    size_t Leaf = 0;
    for (const HintOp &X : Ops) {
      auto A = [&](int I) { return V[size_t(X.Args[size_t(I)])]; };
      Type *T = B.getIntNTy(X.Width);
      auto Make = [&]() -> Value * {
        switch (X.What) {
        case HintOp::Const: return ConstantInt::get(T, X.Value);
        case HintOp::Arg:
        case HintOp::Outer: return Values[Leaf++];
        case HintOp::Add: return B.CreateAdd(A(0), A(1));
        case HintOp::Sub: return B.CreateSub(A(0), A(1));
        case HintOp::Mul: return B.CreateMul(A(0), A(1));
        case HintOp::And: return B.CreateAnd(A(0), A(1));
        case HintOp::Or: return B.CreateOr(A(0), A(1));
        case HintOp::Xor: return B.CreateXor(A(0), A(1));
        case HintOp::UMin: return B.CreateBinaryIntrinsic(Intrinsic::umin, A(0), A(1));
        case HintOp::UMax: return B.CreateBinaryIntrinsic(Intrinsic::umax, A(0), A(1));
        case HintOp::SMin: return B.CreateBinaryIntrinsic(Intrinsic::smin, A(0), A(1));
        case HintOp::SMax: return B.CreateBinaryIntrinsic(Intrinsic::smax, A(0), A(1));
        case HintOp::Shl: return B.CreateShl(A(0), A(1));
        case HintOp::LShr: return B.CreateLShr(A(0), A(1));
        case HintOp::UDiv: return B.CreateUDiv(A(0), A(1));
        case HintOp::URem: return B.CreateURem(A(0), A(1));
        case HintOp::Eq: return B.CreateICmpEQ(A(0), A(1));
        case HintOp::ULt: return B.CreateICmpULT(A(0), A(1));
        case HintOp::ULe: return B.CreateICmpULE(A(0), A(1));
        case HintOp::SLt: return B.CreateICmpSLT(A(0), A(1));
        case HintOp::SLe: return B.CreateICmpSLE(A(0), A(1));
        case HintOp::ZExt: return B.CreateZExt(A(0), T);
        case HintOp::SExt: return B.CreateSExt(A(0), T);
        case HintOp::Trunc: return B.CreateTrunc(A(0), T);
        case HintOp::Not: return B.CreateNot(A(0));
        case HintOp::Ite: return B.CreateSelect(A(0), A(1), A(2));
        }
        llvm_unreachable("all kinds are there");
      };
      V.push_back(Make());
      if (int(V.size()) == First + 1 && V.size() < Ops.size()) {
        BasicBlock *Rest = BasicBlock::Create(B.getContext(), "", Yes->getParent(), Yes);
        B.CreateCondBr(V.back(), Rest, No);
        B.SetInsertPoint(Rest);
      }
    }
    B.CreateCondBr(V.back(), Yes, No, MDBuilder(B.getContext()).createLikelyBranchWeights());
  }

  static SmallVector<unsigned, 2> ways(const BasicBlock *From, const BasicBlock *To) {
    SmallVector<unsigned, 2> Out;
    const Instruction *T = From->getTerminator();
    for (unsigned I = 0; I < T->getNumSuccessors(); ++I)
      if (T->getSuccessor(I) == To)
        Out.push_back(I);
    return Out;
  }

  void close(BasicBlock *From, ArrayRef<unsigned> Ways, SmallVectorImpl<WeakTrackingVH> &Dead) const {
    Instruction *T = From->getTerminator();
    if (auto *Br = dyn_cast<CondBrInst>(T)) {
      Value *C = Br->getCondition();
      bool First = Ways[0] == 0;
      if (Cfg.Hints.Assume) {
        IRBuilder<> B(Br);
        B.CreateAssumption(First ? B.CreateNot(C) : C);
      }
      Br->getSuccessor(!First)->removePredecessor(From, /*KeepOneInputPHIs=*/true);
      auto *New = UncondBrInst::Create(Br->getSuccessor(First), Br->getIterator());
      New->setDebugLoc(Br->getDebugLoc());
      Br->eraseFromParent();
      Dead.push_back(C);
      return;
    }
    auto *Sw = cast<SwitchInst>(T);
    BasicBlock *Never = BasicBlock::Create(From->getContext(), "", From->getParent());
    new UnreachableInst(From->getContext(), Never);
    for (unsigned I : Ways) {
      Sw->getSuccessor(I)->removePredecessor(From, /*KeepOneInputPHIs=*/true);
      Sw->setSuccessor(I, Never);
    }
  }
};

// The vectorizer and what goes with it, for loops that carry `llvm.loop.vectorize.enable` and no others.
FunctionPassManager vectorizer() {
  FunctionPassManager P;
  P.addPass(createFunctionToLoopPassAdaptor(LoopRotatePass()));
  P.addPass(LoopVectorizePass(LoopVectorizeOptions(/*InterleaveOnlyWhenForced=*/true, /*VectorizeOnlyWhenForced=*/true)));
  P.addPass(InstCombinePass());
  P.addPass(SimplifyCFGPass());
  P.addPass(createFunctionToLoopPassAdaptor(LICMPass(LICMOptions()), /*UseMemorySSA=*/true));
  P.addPass(LoopUnrollPass(LoopUnrollOptions(/*OptLevel=*/3, /*OnlyWhenForced=*/true)));
  P.addPass(InstCombinePass());
  P.addPass(SimplifyCFGPass());
  return P;
}

// Whether the plan speaks about this place. The old manifests do not say from which one they are, and there the fingerprint decides alone.
bool proved(const HintPlan &P, StringRef Hook) { return P.Origin != PlanOrigin::Evis || P.Hook == Hook; }

// Puts the hints of `Mine` into M. True if a function was changed or at least simplified once more.
// `RehearsalCleanup` probes on a throwaway clone whether downstream -O3 simplification would unroll
// an enclosing loop around an early-exit loop; `Cleanup` performs the actual post-hint simplification.
bool apply(Module &M, FunctionAnalysisManager &FAM, FunctionPassManager &Cleanup, FunctionPassManager &RehearsalCleanup,
           ArrayRef<const HintPlan *> Mine, StringRef Hook, function_ref<std::string(const Function &, Scheme)> PrintOf) {
  if (all_of(Mine, [](const HintPlan *P) { return P->Hints.empty(); }))
    return false;
  const EvisConfig::HintsEnv &Env = EvisConfig::get().Hints;
  Applier A(M);
  std::vector<Job> Jobs;
  for (const HintPlan *P : Mine) {
    Function *F = M.getFunction(P->Function);
    if (!F || !ours(*F))
      A.skip(*P, "no such function");
    else if (!proved(*P, Hook))
      A.skip(*P, "proved at another place of the pipeline");
    else if (int(F->size()) != P->Blocks || PrintOf(*F, schemeOf(*P)) != P->IrSha256)
      A.skip(*P, "the function is not the one of the proof");
    else if (any_of(Jobs, [&](const Job &J) { return J.F == F; }))
      A.skip(*P, "a second entry for the same function");
    else {
      Job J{F, P, {}};
      A.select(J);
      A.dropIdle(J, FAM);
      if (!J.Use.empty())
        Jobs.push_back(std::move(J));
    }
  }
  Size Before, Edited, After;
  size_t Functions = 0;
  for (Job &J : Jobs) {
    bool Nothing = false;
    bool PinUnroll = false;
    SmallVector<int, 4> PinConstBlocks;
    SmallVector<int, 4> DropConstBlocks;
    if (!A.rehearse(J, FAM, RehearsalCleanup, PinUnroll, PinConstBlocks, DropConstBlocks))
      continue;
    if (!DropConstBlocks.empty()) {
      const size_t BeforeUse = J.Use.size();
      erase_if(J.Use, [&](const HintItem *H) {
        if (!is_contained(DropConstBlocks, H->Header))
          return false;
        A.skip(*H, "tiny constant-bounded loop keeps remainder-free unrolling");
        return true;
      });
      if (J.Use.empty())
        continue;
      if (J.Use.size() < BeforeUse) {
        DropConstBlocks.clear();
        if (!A.rehearse(J, FAM, RehearsalCleanup, PinUnroll, PinConstBlocks, DropConstBlocks))
          continue;
        PinConstBlocks.append(DropConstBlocks.begin(), DropConstBlocks.end());
      } else {
        PinConstBlocks.append(DropConstBlocks.begin(), DropConstBlocks.end());
      }
    }
    ++Functions;
    Before.add(*J.F);
    if (!Env.Placebo) {
      SmallVector<WeakTrackingVH, 4> PinConstHandles;
      if (!PinConstBlocks.empty()) {
        SmallVector<BasicBlock *, 32> OrigBlocks;
        for (BasicBlock &B : *J.F)
          OrigBlocks.push_back(&B);
        for (int Idx : PinConstBlocks)
          if (Idx >= 0 && Idx < int(OrigBlocks.size()))
            PinConstHandles.push_back(WeakTrackingVH(OrigBlocks[size_t(Idx)]));
      }
      SmallVector<WeakTrackingVH, 8> ExitLost;
      const auto Left = A.edit(*J.F, J, PinUnroll ? &ExitLost : nullptr);
      A.keep();
      if (verifyFunction(*J.F, &errs())) // the copy was fine, so this cannot happen. If it does, no code is better than wrong code
        report_fatal_error("evis_hints: broken IR");
      A.done(J, Left);
      Nothing = Left.size() == J.Use.size();
      if (!Nothing && Env.Cleanup) {
        if (PinUnroll)
          Applier::pinUnroll(*J.F, ExitLost);
        else if (!PinConstHandles.empty())
          Applier::pinLoopsOnly(*J.F, PinConstHandles);
      }
    }
    Edited.add(*J.F);
    if (!Nothing && !Env.Placebo) // else the function is what it was
      FAM.invalidate(*J.F, PreservedAnalyses::none());
    if (Env.Cleanup && !Nothing) { // for a placebo too: it is there to show what this does without a proof
      FAM.invalidate(*J.F, Cleanup.run(*J.F, FAM));
      if (verifyFunction(*J.F, &errs()))
        report_fatal_error("evis_hints: broken IR after simplification");
    }
    After.add(*J.F);
  }
  A.write(Before, Edited, After, Functions);
  return Functions != 0;
}

bool records() {
  const EvisConfig &C = EvisConfig::get();
  return C.runs(Engine_Hints) && C.surveys(Engine_Hints);
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Stage 1

struct HintsLinkState {
  const Module *Of = nullptr;
  std::unique_ptr<Prints> Seen;
  bool Applies = false;              // the plan has entries for this module
  bool Needs[2] = {false, false};    // which fingerprints they and the record are made of: Evis, PareHints
  std::set<std::string> Came;
  std::string File; // of the record

  static size_t index(Scheme How) { return How == Scheme::Evis ? 0 : 1; }

  void begin(const Module &M, OptimizationLevel Level) {
    if (Of == &M)
      return;
    *this = HintsLinkState();
    Of = &M;
    Seen = std::make_unique<Prints>(M, Level);
    if (records())
      Needs[index(schemeOfRecord())] = true;
    if (EvisConfig::get().runs(Engine_Hints))
      for (const HintPlan &P : PlanLoader::get().Stage1Hints)
        if (P.Module == M.getModuleIdentifier())
          Applies = Needs[index(schemeOf(P))] = true;
  }
};

std::shared_ptr<HintsLinkState> makeHintsLinkState() { return std::make_shared<HintsLinkState>(); }

EvisHintsPass::EvisHintsPass(OptimizationLevel L, FunctionPassManager C, bool Rewrite, std::shared_ptr<HintsLinkState> Link)
    : Level(L), Cleanup(std::make_shared<FunctionPassManager>(std::move(C))), Rewrite(Rewrite), Link(std::move(Link)) {
  if (EvisConfig::get().Hints.Vector == EvisConfig::VectorMode::Early)
    Cleanup->addPass(vectorizer());
}

PreservedAnalyses EvisHintsPass::run(Module &M, ModuleAnalysisManager &MAM) {
  FunctionAnalysisManager &FAM = MAM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
  Prints All(M, Level); // of the module as it is now. Nobody asks after the first change
  if (records()) {
    std::string S;
    for (Function &F : M)
      if (ours(F))
        S += (S.empty() ? "" : "\n") + record(F, FAM, All.transitive(F, schemeOfRecord()), HookOptimizerEarly);
    if (!S.empty())
      JsonLog::append(recordFile(), S);
  }
  if (!Rewrite || !EvisConfig::get().runs(Engine_Hints))
    return PreservedAnalyses::all();
  SmallVector<const HintPlan *, 8> Mine;
  for (const HintPlan &P : PlanLoader::get().Stage1Hints)
    if (P.Module == M.getModuleIdentifier())
      Mine.push_back(&P);
  if (!apply(M, FAM, *Cleanup, *Cleanup, Mine, HookOptimizerEarly, [&](const Function &F, Scheme How) { return All.transitive(F, How); }))
    return PreservedAnalyses::all();
  PreservedAnalyses PA; // function analyses of what was changed have been thrown away one by one
  PA.preserveSet<AllAnalysesOn<Function>>();
  PA.preserve<FunctionAnalysisManagerModuleProxy>();
  return PA;
}

PreservedAnalyses EvisHintsPass::run(Function &F, FunctionAnalysisManager &FAM) {
  if (!Link)
    Link = makeHintsLinkState();
  Module &M = *F.getParent();
  Link->begin(M, Level);
  const bool Records = records();
  if (!ours(F) || (!Records && !Link->Applies))
    return PreservedAnalyses::all();
  // Also of functions without hints: a later one may call them, and has to see what the planner saw.
  std::string Now[2];
  for (Scheme How : {Scheme::Evis, Scheme::PareHints})
    if (Link->Needs[HintsLinkState::index(How)])
      Now[HintsLinkState::index(How)] = Link->Seen->passing(F, How);
  Link->Came.insert(F.getName().str());
  if (Records) {
    if (Link->File.empty())
      Link->File = recordFile();
    JsonLog::append(Link->File, record(F, FAM, Now[HintsLinkState::index(schemeOfRecord())], HookVectorizerStart));
  }
  if (!Rewrite || !Link->Applies)
    return PreservedAnalyses::all();
  const auto Mine = PlanLoader::get().hints(M.getModuleIdentifier(), F.getName());
  return apply(M, FAM, *Cleanup, *Cleanup, Mine, HookVectorizerStart, [&](const Function &, Scheme How) { return Now[HintsLinkState::index(How)]; }) ? PreservedAnalyses::none()
                                                                                                                                                     : PreservedAnalyses::all();
}

PreservedAnalyses EvisHintsLinkEndPass::run(Module &M, ModuleAnalysisManager &) {
  if (!Link)
    return PreservedAnalyses::all();
  if (EvisConfig::get().runs(Engine_Hints)) {
    Applier A(M);
    for (const HintPlan &P : PlanLoader::get().Stage1Hints)
      if (P.Module == M.getModuleIdentifier() && !Link->Came.count(P.Function))
        A.skip(P, "no such function");
    if (A.skippedAny())
      A.write({}, {}, {}, 0);
  }
  *Link = HintsLinkState();
  return PreservedAnalyses::all();
}

// ---------------------------------------------------------------------------------------------
// Stage 3: multiplications side by side

// Useful vector instructions for each packed product of 32 bits, from which on SLP is right after all. Fewer than for 64 bits (MostOthers): `vpmulld` is two
// micro-operations and not seven instructions, so there is less to win back.
constexpr unsigned kMostOthers32 = 8;
// Up to so many lanes a chain of `vpmulld` is slower than one of `imul` even if SLP moves nothing between registers. One link takes 10 cycles as a vector. As
// single products it takes one cycle for each lane, since a core starts one `imul` per cycle, and 3 at least. With 8 lanes the two are close,
// and then the moves decide (AntiSlpConfig::MinExtractInsert).
constexpr unsigned kFewLanes32 = 4;

AntiSlpConfig AntiSlpConfig::from(const EvisConfig &C) {
  AntiSlpConfig A;
  A.Enabled = C.AntiSlp.Mode != EvisConfig::AntiSlpMode::Off && C.runs(Engine_AntiSlp);
  A.Speculative = C.AntiSlp.Mode == EvisConfig::AntiSlpMode::Auto;
  A.Target64Bit = C.AntiSlp.Width64;
  A.Target32Bit = C.AntiSlp.Width32;
  return A;
}

// Below AVX-512DQ x86 has no vector instruction for the low 64 bits of a 64-bit product. A vector of them becomes three `vpmuludq`, two shifts
// and two additions, one after the other, and often a way into vector registers and back. For 32 bits there is `vpmulld`, on every processor, and it
// takes ten cycles. LLVM's SLP pass takes the lanes of a hash for a bargain all the same: it counts instructions, and in a chain of
// multiplications the time goes by latency. `imul` needs 3 cycles.
//
// So the SLP pass is left out for a function if the plan names it, or if all of this holds for one of the two widths:
//   1. it is compiled for x86-64, and for 64 bits without AVX-512DQ, which is asked of LLVM's own table of processors with the function's
//      attributes. AVX-512DQ does not make `vpmulld` any faster;
//   2. one of its blocks has two such multiplications that do not wait for each other, each mixed with xor, shift or rotate. A sum of products is no
//      mixing: there vectors can pay. No name and no constant is looked for;
//   3. they are in a chain, for without one latency does not matter. For 64 bits: what they give is multiplied again or carried into the next turn.
//      For 32 bits, where a vector is worth much more, the block has to be in a loop and the chain has to close around it (loopCarried);
//   4. SLP, let loose on a copy of the function just then, does pack multiplications of this kind. The copy is thrown away;
//   5. it packs no floating point there, which would be lost as well, and not much else: a vector multiplication costs about ten
//      cycles more than `imul`, and in ten cycles a core does some 40 instructions. Every other vector of four saves three. For 32 bits there
//      also have to be few lanes, or moves between general and vector registers.
// Nothing else is touched: the loop vectorizer has run, all other functions get their SLP pass, and no attribute or instruction is
// added. What the pass would have done is an optimization, so leaving it out cannot change a result.
//
// A function that this plugin has moved out, or that has a loop with a kernel of ours in it, keeps its SLP pass whatever the plan or the trial says:
// what is there was measured with that pass.
class AntiSlpVeto {
  const AntiSlpConfig Cfg;
  FunctionAnalysisManager *FAM = nullptr;
  const Function *Next = nullptr;      // whose passes run now
  const AntiSlpEntry *Named = nullptr; // the plan about it
  std::string Print;                   // of it, as it came to VectorizerStart

  struct Count { // vectors of products, byte-assembled loads, floating point, anything else, and moves between the two kinds of registers
    unsigned Packed64 = 0, Packed32 = 0, PackedByteLoad = 0, Floats = 0, Others = 0, Crossings = 0;
    unsigned Lanes32 = 0; // of the widest vector of 32-bit products
    std::map<unsigned, unsigned> ByLanes; // how many vectors of 32-bit products there are of each width
  };
  struct Shape { // which of the rules has something to say, by what stands in the function
    bool Wide = false, Narrow = false, ByteLoad = false;
    bool any() const { return Wide || Narrow || ByteLoad; }
  };
  static constexpr unsigned kMostOthersByteLoad = 2;

public:
  explicit AntiSlpVeto(const AntiSlpConfig &C) : Cfg(C) {}

  void enter(const Function &F, FunctionAnalysisManager &A) {
    Next = &F;
    FAM = &A;
    const EvisPlan &P = PlanLoader::get();
    Named = P.antiSlp(F.getName(), HookVectorizerStart);
    if (!Named)
      Named = P.antiSlp(F.getName(), HookOptimizerEarly);
    // The log says the fingerprint too, for a plan that is to hold for this version of the function only.
    const bool Says = !EvisConfig::get().logPath(Engine_AntiSlp).empty() &&
                      any_of(F, [&](const BasicBlock &B) { return (wants(64) && several(B, 64)) || (wants(32) && several(B, 32)) || hasByteAssembledLoad(B); });
    Print = (Named && !Named->IrSha256.empty()) || (Says && ours(F)) ? FunctionFingerprint(*F.getParent()).own(F) : "";
  }

  // Whether F can do without its SLP pass, asked right before that would run.
  bool better(const Function &F) const {
    if (Next != &F || !FAM || !ours(F) || F.hasOptNone())
      return false;
    const Shape S = Cfg.Speculative ? shape(F) : Shape();
    if (!Named && !S.any())
      return false;
    if (F.hasFnAttribute(OutlinedAttr) || lowered(F))
      return say(F, "a kernel is in it", "", S, {}, "");
    if (Named) {
      if (Named->IrSha256.empty() || Named->IrSha256 == Print)
        return say(F, "without SLP", Named->Id, S, {}, "the plan names it");
      if (!S.any())
        return say(F, "the function is not the one of the plan", Named->Id, S, {}, "");
    }
    const Count N = trial(const_cast<Function &>(F));
    const bool Wide = S.Wide && N.Packed64, Narrow = S.Narrow && N.Packed32, ByteLd = S.ByteLoad && N.PackedByteLoad;
    if (!Wide && !Narrow && !ByteLd)
      return say(F, "SLP packs none of them", "", S, N, "");
    if (N.Floats)
      return say(F, "SLP packs floating point too", "", S, N, "");
    // What one rule does not speak about is something else that SLP does well.
    if (Wide && N.Others + (Narrow ? 0 : N.Packed32) <= Cfg.MostOthers * N.Packed64)
      return say(F, "without SLP", "", S, N, "64-bit products without a vector instruction");
    const bool Slower = N.Lanes32 <= kFewLanes32 || N.Crossings >= Cfg.MinExtractInsert;
    if (Narrow && Slower && N.Others + (Wide ? 0 : N.Packed64) <= kMostOthers32 * N.Packed32)
      return say(F, "without SLP", "", S, N, "32-bit products in a chain around a loop");
    if (ByteLd && N.Others + (Wide ? 0 : N.Packed64) + (Narrow ? 0 : N.Packed32) <= kMostOthersByteLoad * N.PackedByteLoad)
      return say(F, "without SLP", "", S, N, "byte-assembled integer load");
    return say(F, Narrow && !Wide && !ByteLd && !Slower ? "SLP packs many lanes and moves little" : "SLP packs much else", "", S, N, "");
  }

private:
  // What SLP adds to F. It runs on a copy, and nothing of that is left, in the module or in the analysis manager.
  Count trial(Function &F) const {
    const Count Before = count(F);
    CloneRehearsal Trial(F, FAM);
    SLPVectorizerPass().run(Trial.fn(), *FAM);
    const Count After = count(Trial.fn());
    auto More = [](unsigned B, unsigned A) { return A > B ? A - B : 0; };
    Count New;
    New.Packed64 = More(Before.Packed64, After.Packed64);
    New.Packed32 = More(Before.Packed32, After.Packed32);
    New.PackedByteLoad = More(Before.PackedByteLoad, After.PackedByteLoad);
    New.Floats = More(Before.Floats, After.Floats);
    New.Others = More(Before.Others, After.Others);
    New.Crossings = More(Before.Crossings, After.Crossings);
    for (auto [Lanes, N] : After.ByLanes) // a wide vector that the loop vectorizer or the source put there says nothing about SLP
      if (auto Was = Before.ByLanes.find(Lanes); N > (Was == Before.ByLanes.end() ? 0 : Was->second))
        New.Lanes32 = Lanes; // the map is in order
    return New;
  }

  // Reason: why the pass is left out, or empty if it stays.
  bool say(const Function &F, const char *What, StringRef Entry, const Shape &S, const Count &N, StringRef Reason) const {
    const std::string Path = EvisConfig::get().logPath(Engine_AntiSlp);
    if (!Path.empty())
      JsonLog::write(Path, json::Object{{"schema", "pare.antislp.v1"},
                                        {"engine", "anti_slp"},
                                        {"module", json::fixUTF8(F.getParent()->getModuleIdentifier())},
                                        {"function", json::fixUTF8(F.getName())},
                                        {"what", What},
                                        {"veto_reason", Reason},
                                        {"entry", json::fixUTF8(Entry)}, // of the plan, if that decided
                                        {"ir_sha256", Print},
                                        {"multiplications", int64_t(N.Packed64 + N.Packed32)}, // vectors of them that SLP makes
                                        {"packed_64", int64_t(N.Packed64)},
                                        {"packed_32", int64_t(N.Packed32)},
                                        {"byte_load", S.ByteLoad},
                                        {"packed_byte_load", int64_t(N.PackedByteLoad)},
                                        {"lanes_32", int64_t(N.Lanes32)},
                                        {"loop_carried_32", S.Narrow},
                                        {"floats", int64_t(N.Floats)},
                                        {"others", int64_t(N.Others)},
                                        {"crossings", int64_t(N.Crossings)}, // decides for 32 bits and many lanes only
                                        {"many_crossings", N.Crossings >= Cfg.MinExtractInsert}});
    return !Reason.empty();
  }

  // Compiled for x86-64. There a vector of 32-bit products takes 10 cycles and a product alone 3, whatever else the processor can do.
  static bool lacks32(const Function &F) { return F.hasFnAttribute("target-cpu") && TargetFeatures::of(F).Mask; }
  // And for a processor that has no instruction for a vector of 64-bit products.
  static bool lacks64(const Function &F) { return lacks32(F) && !TargetFeatures::of(F).hasByName("avx512dq"); }

  // Whether products of this width are looked at. A plan can ask for the trial with 32 bits for one function.
  bool wants(unsigned Bits) const { return (Bits == 64 ? Cfg.Target64Bit : Cfg.Target32Bit) || (Named && is_contained(Named->Widths, Bits)); }

  Shape shape(const Function &F) const {
    Shape S;
    S.Wide = wants(64) && any_of(F, [&](const BasicBlock &B) { return side64(B); }) && lacks64(F);
    if (wants(32) && any_of(F, [&](const BasicBlock &B) { return several(B, 32); }) && lacks32(F)) {
      DominatorTree DT(const_cast<Function &>(F));
      LoopInfo LI(DT);
      S.Narrow = any_of(F, [&](const BasicBlock &B) { return side32(B, LI); });
    }
    S.ByteLoad = lacks32(F) && any_of(F, [&](const BasicBlock &B) { return hasByteAssembledLoad(B); });
    return S;
  }

  static bool lowered(const Function &F) {
    if (none_of(F, [](const BasicBlock &B) { return B.getTerminator()->hasMetadata(LLVMContext::MD_loop); }))
      return false; // no loop is marked with anything
    DominatorTree DT(const_cast<Function &>(F));
    LoopInfo LI(DT);
    return any_of(LI.getLoopsInPreorder(), [](const Loop *L) { return LoopGuard::isLowered(*L); });
  }

  static bool several(const BasicBlock &B, unsigned Bits) {
    return count_if(B, [&](const Instruction &I) { return I.getOpcode() == Instruction::Mul && I.getType()->isIntegerTy(Bits); }) >= 2;
  }

  // Whether this is a product of so many bits, or a vector of them, for which vectors are slow: put together from others, or ten cycles in one instruction.
  static bool slow(const Instruction &I, unsigned Bits) {
    if (I.getOpcode() != Instruction::Mul || !I.getType()->getScalarType()->isIntegerTy(Bits))
      return false;
    const DataLayout &DL = I.getDataLayout();
    const Value *A = I.getOperand(0), *B = I.getOperand(1);
    const APInt *C;
    if (PatternMatch::match(B, PatternMatch::m_APInt(C)) && (C->isPowerOf2() || (*C - 1).isPowerOf2() || (*C + 1).isPowerOf2()))
      return false; // a shift, and an addition or subtraction
    if (Bits == 32)
      return true;
    if (computeKnownBits(A, DL).countMinLeadingZeros() >= 32 && computeKnownBits(B, DL).countMinLeadingZeros() >= 32)
      return false; // one pmuludq
    return ComputeNumSignBits(A, DL) <= 32 || ComputeNumSignBits(B, DL) <= 32; // else one pmuldq
  }

  static bool stirs(const Value *V) {
    if (auto *C = dyn_cast<IntrinsicInst>(V))
      return C->getIntrinsicID() == Intrinsic::fshl || C->getIntrinsicID() == Intrinsic::fshr;
    auto *I = dyn_cast<BinaryOperator>(V);
    return I && (I->getOpcode() == Instruction::Xor || I->getOpcode() == Instruction::Shl || I->getOpcode() == Instruction::LShr);
  }

  // The products in a sum, 2 for two or more.
  static unsigned products(const Value *V, unsigned Depth = 0) {
    auto *I = dyn_cast<BinaryOperator>(V);
    if (!I || Depth == 8)
      return 0;
    if (I->getOpcode() == Instruction::Mul)
      return 1;
    return I->getOpcode() == Instruction::Add ? std::min(2u, products(I->getOperand(0), Depth + 1) + products(I->getOperand(1), Depth + 1)) : 0;
  }

  static bool mixed(const Instruction &I) {
    return any_of(I.operands(), [](const Use &U) { return stirs(U.get()); }) || any_of(I.users(), [&](const User *U) {
             return stirs(U) || (U->getType() == I.getType() && products(U) == 1 && !isa<PHINode>(U) && cast<Instruction>(U)->getOpcode() == Instruction::Add && any_of(U->users(), stirs));
           });
  }

  // Two of them in one block that do not wait for each other. The rank of a value is the number of multiplications on the longest way to it, and of two
  // with the same rank neither can depend on the other. Chain: one of them waits for another, or the next turn of a loop of one block waits for one.
  static bool besides(const BasicBlock &B, unsigned Bits, bool &Chain) {
    Chain = false;
    if (!several(B, Bits))
      return false;
    DenseMap<const Value *, unsigned> Rank;
    SmallSet<unsigned, 8> Seen;
    bool Two = false;
    for (const Instruction &I : B) {
      if (isa<PHINode>(I))
        continue;
      unsigned R = 0;
      for (const Use &U : I.operands())
        R = std::max(R, Rank.lookup(U.get()));
      if (slow(I, Bits)) {
        if (mixed(I)) {
          Two |= !Seen.insert(R).second;
          Chain |= R > 0;
        }
        ++R;
      }
      Rank[&I] = R;
    }
    for (const PHINode &P : B.phis())
      if (int N = P.getBasicBlockIndex(&B); N >= 0 && P.getType()->isIntegerTy(Bits))
        Chain |= Rank.lookup(P.getIncomingValue(unsigned(N))) > 0;
    return Two;
  }

  static bool side64(const BasicBlock &B) {
    bool Chain;
    return besides(B, 64, Chain) && Chain;
  }

  // In a straight line, or where turns do not wait for each other, `vpmulld` is as good as any instruction: pixels, filters, matrices.
  static bool side32(const BasicBlock &B, const LoopInfo &LI) {
    const Loop *L = LI.getLoopFor(&B);
    bool Chain;
    return L && besides(B, 32, Chain) && loopCarried(*L, LI);
  }

  // Whether a mixed 32-bit product lies on a chain that closes around the loop: it depends on a header phi whose value, one or more turns later, depends on
  // that product. Only then every turn waits for it. It is not enough that a product gets into the next turn: a checksum over products
  // does that, and it waits for its addition alone.
  static bool loopCarried(const Loop &L, const LoopInfo &LI) {
    SmallVector<const PHINode *, 32> Phis;
    for (const PHINode &P : L.getHeader()->phis())
      Phis.push_back(&P);
    if (Phis.empty() || Phis.size() > 64)
      return false;
    struct Way { // header phis that a value depends on, one bit each, and those of them with such a product in between
      uint64_t All = 0, Product = 0;
      void add(const Way &O) { All |= O.All, Product |= O.Product; }
    };
    DenseMap<const Value *, Way> Of;
    for (size_t I = 0; I < Phis.size(); ++I)
      Of[Phis[I]].All = uint64_t(1) << I;
    LoopBlocksRPO Order(const_cast<Loop *>(&L));
    Order.perform(&LI);
    for (const BasicBlock *B : Order)
      for (const Instruction &I : *B) {
        if (isa<PHINode>(I) && B == L.getHeader())
          continue;
        Way W;
        for (const Use &U : I.operands())
          W.add(Of.lookup(U.get()));
        if (slow(I, 32) && mixed(I))
          W.Product |= W.All;
        Of[&I] = W;
      }
    SmallVector<Way, 32> Next(Phis.size()); // what the value for the next turn depends on
    for (size_t I = 0; I < Phis.size(); ++I)
      for (unsigned N = 0; N < Phis[I]->getNumIncomingValues(); ++N)
        if (L.contains(Phis[I]->getIncomingBlock(N)))
          Next[I].add(Of.lookup(Phis[I]->getIncomingValue(N)));
    SmallVector<uint64_t, 32> Later; // the same after any number of turns
    for (const Way &W : Next)
      Later.push_back(W.All);
    for (size_t K = 0; K < Later.size(); ++K)
      for (uint64_t &X : Later)
        if (X >> K & 1)
          X |= Later[K];
    for (size_t I = 0; I < Next.size(); ++I)
      for (size_t J = 0; J < Next.size(); ++J)
        if ((Next[I].Product >> J & 1) && (I == J || (Later[J] >> I & 1)))
          return true;
    return false;
  }

  // Decomposes an integer index expression into linear terms + constant offset.
  static bool decomposeIndex(const Value *V, int64_t Scale, SmallVectorImpl<std::pair<const Value *, int64_t>> &Terms, int64_t &Offset, unsigned Depth = 0) {
    if (Depth > 8)
      return false;
    if (auto *CI = dyn_cast<ConstantInt>(V)) {
      if (CI->getBitWidth() > 64)
        return false;
      Offset += CI->getSExtValue() * Scale;
      return true;
    }
    if (auto *BO = dyn_cast<BinaryOperator>(V)) {
      const unsigned Op = BO->getOpcode();
      if (Op == Instruction::Add)
        return decomposeIndex(BO->getOperand(0), Scale, Terms, Offset, Depth + 1) && decomposeIndex(BO->getOperand(1), Scale, Terms, Offset, Depth + 1);
      if (Op == Instruction::Sub)
        return decomposeIndex(BO->getOperand(0), Scale, Terms, Offset, Depth + 1) && decomposeIndex(BO->getOperand(1), -Scale, Terms, Offset, Depth + 1);
      if (Op == Instruction::Or) {
        if (auto *PDI = dyn_cast<PossiblyDisjointInst>(BO); PDI && PDI->isDisjoint())
          return decomposeIndex(BO->getOperand(0), Scale, Terms, Offset, Depth + 1) && decomposeIndex(BO->getOperand(1), Scale, Terms, Offset, Depth + 1);
      }
      if (Op == Instruction::Shl) {
        if (auto *CI = dyn_cast<ConstantInt>(BO->getOperand(1)); CI && CI->getValue().ult(62))
          return decomposeIndex(BO->getOperand(0), Scale << CI->getZExtValue(), Terms, Offset, Depth + 1);
      }
      if (Op == Instruction::Mul) {
        if (auto *CI = dyn_cast<ConstantInt>(BO->getOperand(1)); CI && CI->getBitWidth() <= 64)
          return decomposeIndex(BO->getOperand(0), Scale * CI->getSExtValue(), Terms, Offset, Depth + 1);
        if (auto *CI = dyn_cast<ConstantInt>(BO->getOperand(0)); CI && CI->getBitWidth() <= 64)
          return decomposeIndex(BO->getOperand(1), Scale * CI->getSExtValue(), Terms, Offset, Depth + 1);
      }
    }
    Terms.push_back({V, Scale});
    return true;
  }

  // Decomposes a byte pointer into (base pointer, normalized linear terms, constant byte offset). Null on failure.
  static const Value *decomposeByteAddr(const Value *Ptr, const DataLayout &DL, SmallVectorImpl<std::pair<const Value *, int64_t>> &Terms, int64_t &Offset) {
    Terms.clear();
    Offset = 0;
    const Value *Cur = Ptr;
    for (unsigned Depth = 0; Depth < 16; ++Depth) {
      if (auto *BC = dyn_cast<BitCastOperator>(Cur)) {
        Cur = BC->getOperand(0);
        continue;
      }
      auto *GEP = dyn_cast<GEPOperator>(Cur);
      if (!GEP)
        break;
      for (gep_type_iterator GTI = gep_type_begin(GEP), E = gep_type_end(GEP); GTI != E; ++GTI) {
        Value *Idx = GTI.getOperand();
        if (StructType *STy = GTI.getStructTypeOrNull()) {
          auto *CI = dyn_cast<ConstantInt>(Idx);
          if (!CI)
            return nullptr;
          Offset += int64_t(DL.getStructLayout(STy)->getElementOffset(CI->getZExtValue()));
        } else {
          const TypeSize Stride = GTI.getSequentialElementStride(DL);
          if (!Stride.isFixed())
            return nullptr;
          if (!decomposeIndex(Idx, int64_t(Stride.getFixedValue()), Terms, Offset))
            return nullptr;
        }
      }
      Cur = GEP->getPointerOperand();
    }
    llvm::sort(Terms, [](const auto &A, const auto &B) { return A.first < B.first; });
    SmallVector<std::pair<const Value *, int64_t>, 4> Merged;
    for (const auto &[Val, Scale] : Terms) {
      if (!Merged.empty() && Merged.back().first == Val)
        Merged.back().second += Scale;
      else
        Merged.push_back({Val, Scale});
    }
    Terms.clear();
    for (const auto &P : Merged)
      if (P.second != 0)
        Terms.push_back(P);
    return Cur;
  }

  // Detects an OR-reduction tree of 4 (i32) or 8 (i64) byte loads from contiguous offsets shifted by
  // contiguous multiples of 8 (little-endian 0,8,...,56 or big-endian 56,...,8,0) with no intervening writes.
  static bool hasByteAssembledLoad(const BasicBlock &B) {
    const DataLayout &DL = B.getDataLayout();
    DenseMap<const Instruction *, unsigned> Ord;
    SmallVector<unsigned, 8> Writes;
    unsigned Pos = 0;
    for (const Instruction &I : B) {
      Ord[&I] = Pos;
      if (I.mayWriteToMemory()) {
        const bool Benign = isa<AssumeInst>(I) || (isa<IntrinsicInst>(I) && cast<IntrinsicInst>(I).onlyAccessesInaccessibleMemory());
        if (!Benign)
          Writes.push_back(Pos);
      }
      ++Pos;
    }
    for (const Instruction &I : B) {
      auto *Root = dyn_cast<BinaryOperator>(&I);
      if (!Root || Root->getOpcode() != Instruction::Or)
        continue;
      const unsigned Bits = Root->getType()->isIntegerTy(64) ? 64 : Root->getType()->isIntegerTy(32) ? 32 : 0;
      if (!Bits)
        continue;
      // Only start at the root of an OR tree in this block.
      const bool FedIntoOr = any_of(Root->users(), [&](const User *U) {
        auto *BO = dyn_cast<BinaryOperator>(U);
        return BO && BO->getOpcode() == Instruction::Or && BO->getParent() == &B;
      });
      if (FedIntoOr)
        continue;
      const unsigned Bytes = Bits / 8;
      SmallVector<const Value *, 8> Leaves;
      SmallVector<const Value *, 8> Work{Root};
      SmallPtrSet<const Value *, 16> Visited;
      bool Bad = false;
      while (!Work.empty()) {
        const Value *V = Work.pop_back_val();
        if (!Visited.insert(V).second) {
          Bad = true;
          break;
        }
        if (auto *BO = dyn_cast<BinaryOperator>(V); BO && BO->getOpcode() == Instruction::Or && BO->getParent() == &B) {
          Work.push_back(BO->getOperand(0));
          Work.push_back(BO->getOperand(1));
        } else {
          Leaves.push_back(V);
          if (Leaves.size() > Bytes) {
            Bad = true;
            break;
          }
        }
      }
      if (Bad || Leaves.size() != Bytes)
        continue;
      const Value *CommonBase = nullptr;
      SmallVector<std::pair<const Value *, int64_t>, 4> CommonTerms, Terms;
      SmallVector<std::pair<int64_t, unsigned>, 8> OffShifts;
      unsigned MinOrd = UINT_MAX, MaxOrd = 0;
      bool Ok = true;
      for (const Value *Leaf : Leaves) {
        unsigned Shift = 0;
        const Value *Inner = Leaf;
        if (auto *BO = dyn_cast<BinaryOperator>(Leaf); BO && BO->getOpcode() == Instruction::Shl) {
          auto *CI = dyn_cast<ConstantInt>(BO->getOperand(1));
          if (!CI || CI->getValue().uge(Bits) || (CI->getZExtValue() % 8) != 0) {
            Ok = false;
            break;
          }
          Shift = unsigned(CI->getZExtValue());
          Inner = BO->getOperand(0);
        }
        auto *Z = dyn_cast<ZExtInst>(Inner);
        if (!Z || !Z->getSrcTy()->isIntegerTy(8)) {
          Ok = false;
          break;
        }
        auto *Ld = dyn_cast<LoadInst>(Z->getOperand(0));
        if (!Ld || !Ld->isSimple() || Ld->getParent() != &B || !Ld->getType()->isIntegerTy(8)) {
          Ok = false;
          break;
        }
        int64_t Off = 0;
        const Value *Base = decomposeByteAddr(Ld->getPointerOperand(), DL, Terms, Off);
        if (!Base) {
          Ok = false;
          break;
        }
        if (!CommonBase) {
          CommonBase = Base;
          CommonTerms = Terms;
        } else if (CommonBase != Base || CommonTerms != Terms) {
          Ok = false;
          break;
        }
        const unsigned LdOrd = Ord.lookup(Ld);
        MinOrd = std::min(MinOrd, LdOrd);
        MaxOrd = std::max(MaxOrd, LdOrd);
        OffShifts.push_back({Off, Shift});
      }
      if (!Ok)
        continue;
      if (any_of(Writes, [&](unsigned W) { return W > MinOrd && W < MaxOrd; }))
        continue;
      llvm::sort(OffShifts, [](const auto &A, const auto &B) { return A.first < B.first; });
      const int64_t BaseOff = OffShifts[0].first;
      bool IsLE = true, IsBE = true;
      for (unsigned K = 0; K < Bytes; ++K) {
        if (OffShifts[K].first != BaseOff + int64_t(K)) {
          IsLE = IsBE = false;
          break;
        }
        IsLE &= OffShifts[K].second == 8 * K;
        IsBE &= OffShifts[K].second == 8 * (Bytes - 1 - K);
      }
      if (IsLE || IsBE)
        return true;
    }
    return false;
  }

  // Checks if `I` is an SLP-packed byte-assembled load: vector_reduce_or(shl(zext(<N x i8> load), <LE/BE *8>)).
  static bool matchPackedByteLoad(const Instruction &I, SmallPtrSetImpl<const Instruction *> &Idiom) {
    auto *II = dyn_cast<IntrinsicInst>(&I);
    if (!II || II->getIntrinsicID() != Intrinsic::vector_reduce_or)
      return false;
    auto *Shl = dyn_cast<BinaryOperator>(II->getArgOperand(0));
    if (!Shl || Shl->getOpcode() != Instruction::Shl)
      return false;
    auto *VTy = dyn_cast<FixedVectorType>(Shl->getType());
    if (!VTy)
      return false;
    const unsigned N = VTy->getNumElements();
    const unsigned Bits = VTy->getElementType()->isIntegerTy(64) ? 64 : VTy->getElementType()->isIntegerTy(32) ? 32 : 0;
    if (!((N == 8 && Bits == 64) || (N == 4 && Bits == 32)))
      return false;
    auto *CShift = dyn_cast<Constant>(Shl->getOperand(1));
    if (!CShift)
      return false;
    SmallVector<unsigned, 8> Shifts(N);
    for (unsigned K = 0; K < N; ++K) {
      auto *Elem = dyn_cast_or_null<ConstantInt>(CShift->getAggregateElement(K));
      if (!Elem || Elem->getValue().uge(Bits) || (Elem->getZExtValue() % 8) != 0)
        return false;
      Shifts[K] = unsigned(Elem->getZExtValue());
    }
    const Value *Src = Shl->getOperand(0);
    const ShuffleVectorInst *Shuf = nullptr;
    if (auto *SV = dyn_cast<ShuffleVectorInst>(Src)) {
      Shuf = SV;
      Src = SV->getOperand(0);
    }
    auto *Z = dyn_cast<ZExtInst>(Src);
    if (!Z)
      return false;
    auto *SrcVTy = dyn_cast<FixedVectorType>(Z->getSrcTy());
    if (!SrcVTy || SrcVTy->getNumElements() != N || !SrcVTy->getElementType()->isIntegerTy(8))
      return false;
    const Value *ZSrc = Z->getOperand(0);
    if (!Shuf) {
      if (auto *SV = dyn_cast<ShuffleVectorInst>(ZSrc)) {
        Shuf = SV;
        ZSrc = SV->getOperand(0);
      }
    }
    auto *Ld = dyn_cast<LoadInst>(ZSrc);
    if (!Ld || !Ld->isSimple())
      return false;
    SmallVector<int, 8> ByteShift(N, -1);
    for (unsigned K = 0; K < N; ++K) {
      int Lane = int(K);
      if (Shuf) {
        Lane = Shuf->getMaskValue(K);
        if (Lane < 0 || Lane >= int(N))
          return false;
      }
      if (ByteShift[Lane] != -1)
        return false;
      ByteShift[Lane] = int(Shifts[K]);
    }
    bool IsLE = true, IsBE = true;
    for (unsigned K = 0; K < N; ++K) {
      IsLE &= ByteShift[K] == int(8 * K);
      IsBE &= ByteShift[K] == int(8 * (N - 1 - K));
    }
    if (!IsLE && !IsBE)
      return false;
    Idiom.insert(Shl);
    Idiom.insert(Z);
    if (Shuf)
      Idiom.insert(Shuf);
    return true;
  }

  static Count count(const Function &F) {
    Count N;
    SmallPtrSet<const Instruction *, 16> ByteLoadIdiom;
    for (const BasicBlock &B : F)
      for (const Instruction &I : B)
        if (matchPackedByteLoad(I, ByteLoadIdiom))
          ++N.PackedByteLoad;
    for (const BasicBlock &B : F)
      for (const Instruction &I : B) {
        const bool Vector = I.getType()->isVectorTy();
        N.Crossings += isa<ExtractElementInst>(I) || isa<InsertElementInst>(I) || (isa<BitCastInst>(I) && Vector != I.getOperand(0)->getType()->isVectorTy());
        if (!Vector || !(isa<BinaryOperator>(I) || isa<UnaryOperator>(I) || isa<CallBase>(I) || isa<CastInst>(I)))
          continue;
        if (ByteLoadIdiom.contains(&I))
          continue;
        if (I.getType()->isFPOrFPVectorTy())
          ++N.Floats;
        else if (slow(I, 64))
          ++N.Packed64;
        else if (slow(I, 32)) {
          ++N.Packed32;
          ++N.ByLanes[cast<VectorType>(I.getType())->getElementCount().getKnownMinValue()];
        } else
          ++N.Others;
      }
    return N;
  }
};

std::shared_ptr<AntiSlpVeto> registerAntiSlpVeto(PassBuilder &PB, const AntiSlpConfig &Cfg) {
  PassInstrumentationCallbacks *Ask = PB.getPassInstrumentationCallbacks();
  if (!Cfg.Enabled || !Ask)
    return nullptr;
  auto Veto = std::make_shared<AntiSlpVeto>(Cfg);
  Ask->registerShouldRunOptionalPassCallback([Veto](StringRef Pass, Any IR) {
    if (Pass != SLPVectorizerPass::name())
      return true;
    const auto *F = any_cast<const Function *>(&IR);
    return !F || !Veto->better(**F);
  });
  return Veto;
}

PreservedAnalyses EvisAntiSlpPass::run(Function &F, FunctionAnalysisManager &FAM) {
  if (Veto) {
    Veto->enter(F, FAM);
  } else if (Cfg.Enabled) { // nobody will ask. Only the log says what the answer would have been
    AntiSlpVeto Alone(Cfg);
    Alone.enter(F, FAM);
    Alone.better(F);
  }
  return PreservedAnalyses::all();
}

// ---------------------------------------------------------------------------------------------
// At the very end. Looks only

PreservedAnalyses EvisTracePass::run(Module &M, ModuleAnalysisManager &) {
  const std::string &Path = EvisConfig::get().Hints.Trace;
  if (Path.empty())
    return PreservedAnalyses::all();
  std::string S;
  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    DominatorTree DT(F);
    LoopInfo LI(DT);
    for (const Loop *L : LI.getLoopsInPreorder()) {
      MDNode *Name = findOptionMDForLoop(L, TraceName);
      if (!Name || Name->getNumOperands() != 2)
        continue;
      int64_t Instructions = 0, Wide = 0;
      for (const BasicBlock *B : L->blocks())
        for (const Instruction &I : *B) {
          ++Instructions;
          Wide += I.getType()->isVectorTy() || any_of(I.operands(), [](const Use &U) { return U->getType()->isVectorTy(); });
        }
      SmallVector<BasicBlock *, 8> Exits;
      L->getExitingBlocks(Exits);
      raw_string_ostream OS(S);
      OS << (S.empty() ? "" : "\n")
         << json::Value(json::Object{{"id", json::fixUTF8(cast<MDString>(Name->getOperand(1))->getString())},
                                     {"function", json::fixUTF8(F.getName())},
                                     {"blocks", int64_t(L->getNumBlocks())},
                                     {"exits", int64_t(Exits.size())},
                                     {"instructions", Instructions},
                                     {"vector_instructions", Wide},
                                     {"vectorized", findOptionMDForLoop(L, "llvm.loop.isvectorized") != nullptr}});
    }
  }
  if (!S.empty())
    JsonLog::append(Path, S);
  return PreservedAnalyses::all();
}

} // namespace evis::hints
