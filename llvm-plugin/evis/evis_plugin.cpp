// evis_plugin.cpp - the entry point of libevis.so: which pass runs where, EvisSurveyPass and EvisLowerPass.
//
//   OptimizerEarly                 clang guard, hints, contract, survey, lower     (module passes)
//   VectorizerStart                anti-SLP; under fat LTO also contract, survey, hints, lower (function passes)
//   OptimizerLast                  post-opt report, trace
//   FullLinkTimeOptimizationEarly  tables for the survey
//   FullLinkTimeOptimizationLast   survey files, end of the hints, trace, post-opt report
//
// A link with fat LTO has no OptimizerEarly. The functions come by one at a time where the vectorizer starts, so the same work is done there with other
// fingerprints ("vectorizer_start"). LLVM asks for the callbacks while it puts a pipeline together, in the order of the pipeline, and that is how
// VectorizerStart knows whether OptimizerEarly came before it.
//
// EVIS_PIPELINE_HOOK=vectorizer_start asks for that place in an ordinary compilation as well (evis-cc does). Then OptimizerEarly only has the clang guard, whose
// drafts and proofs are about the code there, and the tables for the survey, and OptimizerLast writes what FullLinkTimeOptimizationLast writes for a link.
// Not set, or optimizer_early: everything is where it is in the list above. In front of a later link it is ignored.
//
// A module that is compiled for a later fat link (FullLTOPreLink) is described and surveyed, but not rewritten: the link would see functions that
// nobody has proved. In front of a ThinLTO link nothing happens, because the whole pipeline runs again behind it.

#include "evis_common.h"
#include "evis_contract.h"
#include "evis_hints.h"
#include "evis_seq.h"
#include "evis_vec.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Vectorize/LoopVectorize.h"

#include <cstdlib>

using namespace llvm;

namespace evis {
namespace {

constexpr uint32_t kSurveyed = Engine_Vec | Engine_Pixel | Engine_Seq | Engine_Parsers | Engine_VecPrefix;

// The two ways to write a function down, each made when it is first needed. For one module, or one function, that nobody changes meanwhile.
class Prints {
  const Module &M;
  std::unique_ptr<FunctionFingerprint> New, Old;

public:
  explicit Prints(const Module &M) : M(M) {}
  const FunctionFingerprint &of(FunctionFingerprint::Scheme How) {
    std::unique_ptr<FunctionFingerprint> &P = How == FunctionFingerprint::Scheme::Evis ? New : Old;
    if (!P)
      P = std::make_unique<FunctionFingerprint>(M, How);
    return *P;
  }
  void forget(const Function &F) {
    for (auto *P : {&New, &Old})
      if (*P)
        (*P)->forget(F);
  }
  bool isFor(const Module &N) const { return &M == &N; }
};

// ---------------------------------------------------------------------------------------------------------------------
// Surveys

// A survey that an old variable asks for is read by an old planner, which knows the old fingerprints only.
FunctionFingerprint::Scheme schemeOf(EngineBit E) {
  const EvisConfig::LegacyFiles &L = EvisConfig::get().Legacy;
  const bool Old = (E == Engine_Seq && !L.Lower.Survey.empty()) || (E == Engine_Parsers && !L.Parsers.Survey.empty()) || (E == Engine_Vec && !L.Ext.Survey.empty());
  return Old ? FunctionFingerprint::Scheme::PareX86 : FunctionFingerprint::Scheme::Evis;
}

// What the function passes of a fat LTO link collect until its end.
struct LinkSurvey {
  seq::SeqSurvey Seq;
  std::unique_ptr<Prints> P;
};

struct EvisSurveyPass : PassInfoMixin<EvisSurveyPass> {
  uint32_t Only; // engines
  std::shared_ptr<FunctionPassManager> Polish;
  std::shared_ptr<LinkSurvey> Link; // the function form needs it
  EvisSurveyPass(uint32_t Only, std::shared_ptr<FunctionPassManager> Polish, std::shared_ptr<LinkSurvey> Link = nullptr)
      : Only(Only), Polish(std::move(Polish)), Link(std::move(Link)) {}
  static bool isRequired() { return true; }

  bool asked(EngineBit E) const { return (Only & E) && EvisConfig::get().surveys(E); }

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &MAM) {
    const EvisConfig &C = EvisConfig::get();
    FunctionAnalysisManager &FAM = MAM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
    const AnalysisCacheGuard Keep(M, FAM);
    Prints P(M);
    if (asked(Engine_Seq))
      seq::surveyLowerModule(M, P.of(schemeOf(Engine_Seq)), HookOptimizerEarly, C.surveyPath(Engine_Seq));
    if (asked(Engine_Parsers))
      seq::surveyParsersModule(M, FAM, P.of(schemeOf(Engine_Parsers)), HookOptimizerEarly, C.surveyPath(Engine_Parsers));
    if (asked(Engine_Vec))
      vec::surveySymbolic(M, FAM, P.of(schemeOf(Engine_Vec)), HookOptimizerEarly, C.surveyPath(Engine_Vec));
    if (asked(Engine_Pixel))
      vec::surveyPixel(M, C.surveyPath(Engine_Pixel));
    if (asked(Engine_VecPrefix)) { // last, since it tries things on copies
      std::vector<Function *> All;
      for (Function &F : M)
        if (!F.isDeclaration())
          All.push_back(&F);
      const std::string To = C.surveyPath(Engine_VecPrefix);
      for (Function *F : All)
        seq::surveyVecPrefixFunction(*F, FAM, *Polish, To);
    }
    return PreservedAnalyses::all();
  }

  PreservedAnalyses run(Function &F, FunctionAnalysisManager &FAM) {
    const EvisConfig &C = EvisConfig::get();
    const AnalysisCacheGuard Keep(F, FAM);
    if (FAM.getResult<LoopAnalysis>(F).empty()) // nothing to plan in it
      return PreservedAnalyses::all();
    if (!Link->P || !Link->P->isFor(*F.getParent()))
      Link->P = std::make_unique<Prints>(*F.getParent());
    Prints &P = *Link->P;
    P.forget(F); // it may have come by before
    if (asked(Engine_Seq))
      Link->Seq.lower(F, P.of(schemeOf(Engine_Seq)));
    if (asked(Engine_Parsers))
      Link->Seq.parsers(F, FAM, P.of(schemeOf(Engine_Parsers)));
    if (asked(Engine_Vec))
      vec::surveySymbolicFunction(F, FAM, P.of(schemeOf(Engine_Vec)), HookVectorizerStart, C.surveyPath(Engine_Vec));
    if (asked(Engine_Pixel))
      vec::surveyPixelFunction(F, C.surveyPath(Engine_Pixel));
    if (asked(Engine_VecPrefix))
      seq::surveyVecPrefixFunction(F, FAM, *Polish, C.surveyPath(Engine_VecPrefix));
    P.forget(F);
    return PreservedAnalyses::all();
  }
};

// Before and after the function passes of a link.
struct EvisLinkSurveyPass : PassInfoMixin<EvisLinkSurveyPass> {
  std::shared_ptr<LinkSurvey> Link;
  bool End;
  EvisLinkSurveyPass(std::shared_ptr<LinkSurvey> Link, bool End) : Link(std::move(Link)), End(End) {}
  static bool isRequired() { return true; }

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    const EvisConfig &C = EvisConfig::get();
    if (!End) {
      Link->Seq.tables(M);
      return PreservedAnalyses::all();
    }
    auto Folder = [&](EngineBit E) { return C.surveys(E) ? C.surveyPath(E) : std::string(); };
    Link->Seq.write(M, HookVectorizerStart, Folder(Engine_Seq), Folder(Engine_Parsers));
    Link->P.reset();
    return PreservedAnalyses::all();
  }
};

// ---------------------------------------------------------------------------------------------------------------------
// Lowering

EngineBit engineOf(const LoweringEntry &E) {
  if (E.Kind == "vec_pixel")
    return Engine_Pixel;
  if (E.Kind == "seq_vec_prefix")
    return Engine_VecPrefix;
  if (E.Engine == "vec")
    return Engine_Vec;
  return E.Origin == PlanOrigin::LegacyParsers || StringRef(E.Kind).starts_with("seq_parser_") ? Engine_Parsers : Engine_Seq;
}

// Whether an engine may touch this function at all. The engines differ in what they allow, as the old plugins did.
bool allowed(const Function &F, EngineBit E) {
  switch (E) {
  case Engine_Vec: return isFunctionEligible(F, /*AllowMinSize=*/false, /*AllowStrictFP=*/false);
  case Engine_VecPrefix: return isFunctionEligible(F, /*AllowMinSize=*/false);
  case Engine_Pixel:
    // A call from a function with another convention would have to keep registers that these kernels do not keep.
    return isFunctionEligible(F, /*AllowMinSize=*/true) && is_contained({CallingConv::C, CallingConv::Fast, CallingConv::Cold}, F.getCallingConv());
  default: return isFunctionEligible(F, /*AllowMinSize=*/true);
  }
}

// An entry, and the place that it is about. Found before anything changes, for its numbers count the blocks and loads of the untouched function.
// LLVM keeps the handles up to date: a block that is erased becomes null, one that is replaced becomes the other one.
struct Spot {
  const LoweringEntry *E;
  EngineBit By;
  WeakTrackingVH Header;
  SmallVector<WeakTrackingVH, 4> Loads;  // null where there is none
  SmallVector<WeakTrackingVH, 4> Around; // headers of the loops around this one
  std::shared_ptr<vec::PreparedSymbolic> Known;
  bool Open = true; // nothing has been said about it yet

  explicit Spot(const LoweringEntry &E) : E(&E), By(engineOf(E)) {}

  BasicBlock *header() const { return cast_or_null<BasicBlock>(static_cast<Value *>(Header)); }
  SmallVector<LoadInst *, 4> loads() const {
    SmallVector<LoadInst *, 4> R;
    for (const WeakTrackingVH &X : Loads)
      R.push_back(dyn_cast_or_null<LoadInst>(static_cast<Value *>(X)));
    return R;
  }
  void say(const Function &F, bool Done, StringRef Why) {
    Open = false;
    JsonLog::entry(*F.getParent(), By, *E, Done ? "lowered" : "skipped", Why);
  }
};

bool holds(ArrayRef<WeakTrackingVH> L, const Value *V) {
  return any_of(L, [&](const WeakTrackingVH &X) { return static_cast<Value *>(X) == V; });
}

// Each loop goes to one entry, and to one that succeeded: who fails has changed nothing, so the next one may try. A loop inside or around one that was
// lowered is not touched any more. Its proof is about code that is no longer there, and a fast loop in a fast loop would test everything twice.
class ClaimedLoops {
  SmallVector<const Spot *, 4> Of;
  SmallVector<WeakTrackingVH, 4> Others; // loops that no entry names

public:
  void claim(const Spot &X) { Of.push_back(&X); }
  void claim(BasicBlock *Header) { Others.push_back(Header); }
  bool empty() const { return Of.empty() && Others.empty(); }

  const char *inTheWayOf(const Spot &X) const {
    const BasicBlock *H = X.header();
    for (const Spot *C : Of) {
      if (C->header() == H)
        return "another entry was there first";
      if (holds(C->Around, H) || holds(X.Around, C->header()))
        return "a loop inside or around this one was lowered";
    }
    return nullptr;
  }
  // The headers of all loops, as they are now, that are claimed or have something to do with one that is.
  void headers(const LoopInfo &LI, SmallPtrSetImpl<const BasicBlock *> &Out) const {
    auto Add = [&](const BasicBlock *H) {
      if (!H)
        return;
      Out.insert(H);
      const Loop *L = LI.getLoopFor(H);
      for (const Loop *Up = L; Up; Up = Up->getParentLoop())
        Out.insert(Up->getHeader());
      if (L && L->getHeader() == H)
        for (const Loop *In : L->getLoopsInPreorder())
          Out.insert(In->getHeader());
    };
    for (const Spot *C : Of)
      Add(C->header());
    for (const WeakTrackingVH &X : Others)
      Add(cast_or_null<BasicBlock>(static_cast<Value *>(X)));
  }
};

struct EvisLowerPass : PassInfoMixin<EvisLowerPass> {
  uint32_t Only; // engines
  std::shared_ptr<FunctionPassManager> Polish; // null if nothing needs it
  std::shared_ptr<Prints> Kept; // keeps module-wide table fingerprints stable under Fat LTO
  EvisLowerPass(uint32_t Only, std::shared_ptr<FunctionPassManager> Polish) : Only(Only), Polish(std::move(Polish)) {}
  static bool isRequired() { return true; }

  struct Work {
    Function *F;
    std::vector<Spot> Spots; // in the order in which they are tried
  };

  static bool pixels() { return !PlanLoader::get().PixelKernels.empty() && EvisConfig::get().runs(Engine_Pixel); }
  static bool prefixes() { return EvisConfig::get().VecPrefix.On && EvisConfig::get().runs(Engine_VecPrefix); }
  static bool wanted() { return !PlanLoader::get().Stage2Lowering.empty() || pixels() || prefixes(); }

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &MAM) {
    if (!wanted())
      return PreservedAnalyses::all();
    FunctionAnalysisManager &FAM = MAM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
    std::vector<Work> All; // a list, since engines add functions to the module
    Prints P(M);
    for (Function &F : M)
      if (!F.isDeclaration())
        All.push_back(find(F, FAM, P, HookOptimizerEarly));
    for (Work &W : All)
      prepare(W, FAM);
    // From here on functions change. No fingerprint is asked for any more.
    bool Changed = false;
    for (Work &W : All)
      Changed |= lower(W, FAM);
    if (!Changed)
      return PreservedAnalyses::all();
    PreservedAnalyses PA; // the functions that did change were taken care of one by one
    PA.preserveSet<AllAnalysesOn<Function>>();
    PA.preserve<FunctionAnalysisManagerModuleProxy>();
    return PA;
  }

  // Under fat LTO. Of the other functions some have been worked on already and some have not, as it was when this one was surveyed.
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &FAM) {
    if (!wanted())
      return PreservedAnalyses::all();
    if (!Kept || !Kept->isFor(*F.getParent()))
      Kept = std::make_shared<Prints>(*F.getParent());
    Prints &P = *Kept;
    P.forget(F);
    Work W = find(F, FAM, P, HookVectorizerStart);
    prepare(W, FAM);
    return lower(W, FAM) ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }

private:
  // The entries for F at this place that may be tried. The log says what is wrong with the others.
  Work find(Function &F, FunctionAnalysisManager &FAM, Prints &P, StringRef Hook) const {
    Work W{&F, {}};
    for (const LoweringEntry *E : PlanLoader::get().lowering(F.getName(), Hook))
      if (Only & engineOf(*E))
        W.Spots.emplace_back(*E);
    if (W.Spots.empty())
      return W;
    // One that does not fit means that this is another function than the planner saw. Then the others only fit by accident.
    const bool Same = all_of(W.Spots, [&](const Spot &X) {
      const auto How = X.E->Origin == PlanOrigin::Evis ? FunctionFingerprint::Scheme::Evis : FunctionFingerprint::Scheme::PareX86;
      return P.of(How).own(F) == X.E->IrSha256;
    });
    for (Spot &X : W.Spots) {
      if (!Same)
        X.say(F, false, "the function is not the one that was proved");
      else if (!X.E->Rejected.empty())
        X.say(F, false, X.E->Rejected);
      else if (!EvisConfig::get().runs(X.By))
        X.say(F, false, "this engine is switched off");
      else if (!allowed(F, X.By))
        X.say(F, false, "an attribute of the function forbids it");
    }
    if (!Same)
      W.Spots.clear();
    if (none_of(W.Spots, [](const Spot &X) { return X.Open; }))
      return W;

    SmallVector<BasicBlock *, 32> Blocks;
    for (BasicBlock &B : F)
      Blocks.push_back(&B);
    const LoopInfo &LI = FAM.getResult<LoopAnalysis>(F);
    for (Spot &X : W.Spots) {
      if (X.E->Header < 0 || uint64_t(X.E->Header) >= Blocks.size())
        continue; // Header stays null
      BasicBlock *H = Blocks[size_t(X.E->Header)];
      X.Header = H;
      if (const Loop *L = LI.getLoopFor(H); L && L->getHeader() == H)
        for (const Loop *Up = L->getParentLoop(); Up; Up = Up->getParentLoop())
          X.Around.push_back(Up->getHeader());
      for (const std::string &Name : X.E->paramStrList("loads")) // "block:n" is the n-th load of a block
        X.Loads.push_back(load(Blocks, Name));
    }
    return W;
  }

  static LoadInst *load(ArrayRef<BasicBlock *> Blocks, StringRef Name) {
    auto [Block, Number] = Name.split(':');
    uint64_t B, N;
    if (Block.getAsInteger(10, B) || Number.getAsInteger(10, N) || B >= Blocks.size())
      return nullptr;
    for (Instruction &I : *Blocks[size_t(B)])
      if (auto *L = dyn_cast<LoadInst>(&I); L && !N--)
        return L;
    return nullptr;
  }

  // The loop of an entry as it is now. Null, and Why, if nothing can be put in front of it.
  static Loop *loopOf(const Spot &X, const LoopInfo &LI, std::string &Why) {
    BasicBlock *H = X.header();
    Loop *L = H ? LI.getLoopFor(H) : nullptr;
    if (!L || L->getHeader() != H)
      Why = "no loop starts at this block";
    else if (!isStandardLoopEntry(*L))
      Why = "the loop is entered in an unusual way";
    else if (LoopGuard::isLowered(*L))
      Why = "this loop was lowered before";
    return Why.empty() ? L : nullptr;
  }

  static LoopSite site(Function &F, Loop &L, FunctionAnalysisManager &FAM, const LoweringEntry *E = nullptr, ArrayRef<LoadInst *> Loads = {}) {
    return LoopSite(F, L, FAM.getResult<DominatorTreeAnalysis>(F), FAM.getResult<LoopAnalysis>(F), TargetFeatures::of(F), &FAM.getResult<AAManager>(F), nullptr, E, Loads);
  }

  static bool isSymbolic(const LoweringEntry &E) { return E.Kind == "vec_lanes" || E.Kind == "vec_copy"; }

  // What the loops of Engine A do has to be understood while all loops of the function are as they were proved. See PreparedSymbolic in evis_vec.h.
  static void prepare(Work &W, FunctionAnalysisManager &FAM) {
    for (Spot &X : W.Spots) {
      if (!X.Open || !isSymbolic(*X.E))
        continue;
      std::string Why;
      if (Loop *L = loopOf(X, FAM.getResult<LoopAnalysis>(*W.F), Why)) {
        LoopSite S = site(*W.F, *L, FAM, X.E, X.loads());
        X.Known = vec::prepareSymbolic(S, *X.E);
        Why = S.Why;
      }
      if (!X.Known)
        X.say(*W.F, false, Why.empty() ? "the loop was not understood" : Why);
    }
  }

  // After every rewrite, not only in the end: the next engine has to find a function that LLVM accepts, and analyses that are about it.
  static void changed(Function &F, FunctionAnalysisManager &FAM, StringRef By) {
    if (verifyFunction(F, &errs()))
      report_fatal_error(Twine("evis: broken IR in ") + F.getName() + " after " + By);
    FAM.invalidate(F, PreservedAnalyses::none());
  }

  // vec_pixel brings its kernel along. Without one it means the kernel in "pixel_kernels" for the same formula.
  static bool pixel(LoopSite &S, const LoweringEntry &E) {
    const std::string Formula = E.paramStr("formula");
    if (!E.has("asm")) {
      const PixelKernelEntry *K = PlanLoader::get().pixel(Formula);
      return K ? vec::lowerPixel(S, *K) : S.fail("no kernel for this formula");
    }
    PixelKernelEntry K;
    K.Formula = Formula;
    K.Asm = E.paramStr("asm");
    K.Proof = E.Proof;
    K.Sha256 = E.Sha256;
    K.Min = E.paramInt("min", 16);
    K.Name = "evis_pixel_" + sha256Hex(K.Asm).substr(0, 16);
    K.Origin = E.Origin;
    if (K.Formula.empty() || K.Asm.empty() || K.Min < 16)
      return S.fail("not a complete kernel");
    return vec::lowerPixel(S, K);
  }

  bool lower(Work &W, FunctionAnalysisManager &FAM) const {
    ClaimedLoops Claimed;
    bool Changed = false;
    for (size_t I = 0; I < W.Spots.size(); ++I)
      Changed |= W.Spots[I].Open && entry(W, I, Claimed, FAM);
    if ((Only & Engine_Pixel) && pixels() && allowed(*W.F, Engine_Pixel))
      Changed |= offerPixels(W, Claimed, FAM);
    if ((Only & Engine_VecPrefix) && prefixes() && Polish && allowed(*W.F, Engine_VecPrefix)) {
      SmallPtrSet<const BasicBlock *, 8> Taken;
      Claimed.headers(FAM.getResult<LoopAnalysis>(*W.F), Taken);
      for (const Spot &X : W.Spots) // whatever became of it: the plan names this loop
        if (X.header())
          Taken.insert(X.header());
      if (seq::tryOptInVecPrefix(*W.F, FAM, *Polish, Taken)) {
        changed(*W.F, FAM, "vec_prefix");
        Changed = true;
      }
    }
    return Changed;
  }

  // Number I, and the entries that share its gate.
  bool entry(Work &W, size_t I, ClaimedLoops &Claimed, FunctionAnalysisManager &FAM) const {
    Function &F = *W.F;
    Spot &X = W.Spots[I];
    if (const char *Why = Claimed.inTheWayOf(X)) {
      X.say(F, false, Why);
      return false;
    }
    std::string Why;
    Loop *L = loopOf(X, FAM.getResult<LoopAnalysis>(F), Why);
    if (!L) {
      if (X.E->Kind == "seq_limbs" && X.E->paramBool("unrolled")) {
        Why.clear();
        bool Done = seq::lowerUnrolledLimbsFunction(
            F, TargetFeatures::of(F), &FAM.getResult<AAManager>(F),
            X.E->Header, unsigned(X.E->paramInt("limbs", 0)), X.E->paramStr("mode", ""), Why);
        X.say(F, Done, Done ? StringRef() : StringRef(Why));
        if (Done)
          changed(F, FAM, X.E->Id);
        return Done;
      }
      X.say(F, false, Why);
      return false;
    }
    const SmallVector<LoadInst *, 4> Loads = X.loads();
    bool Done;
    if (X.E->Kind == "seq_parser_run") {
      SmallVector<Spot *, 4> Same;
      SmallVector<const LoweringEntry *, 4> Group;
      for (size_t J = I; J < W.Spots.size(); ++J)
        if (Spot &Y = W.Spots[J]; Y.Open && Y.E->Kind == X.E->Kind && Y.header() == X.header() && Y.loads() == Loads)
          Same.push_back(&Y), Group.push_back(Y.E);
      SmallVector<std::string, 4> Says(Same.size());
      if (Loads.size() != 1 || !Loads[0]) {
        Done = false;
        fill(Says, "the load that decides is not there");
      } else {
        Done = seq::lowerParserRunGroup(F, *L, FAM.getResult<DominatorTreeAnalysis>(F), FAM.getResult<LoopAnalysis>(F), TargetFeatures::of(F), FAM.getResult<AAManager>(F), Loads[0], Group, Says);
      }
      for (size_t J = 0; J < Same.size(); ++J)
        Same[J]->say(F, Done && Says[J].empty(), Done || !Says[J].empty() ? StringRef(Says[J]) : StringRef("the engine does not say why"));
    } else {
      LoopSite S = site(F, *L, FAM, X.E, Loads);
      Done = isSymbolic(*X.E)              ? vec::lowerSymbolic(S, *X.E, X.Known.get())
             : X.E->Kind == "vec_pixel"    ? pixel(S, *X.E)
             : X.By == Engine_VecPrefix && !Polish ? S.fail("no passes to simplify the new function with")
                                           : seq::lowerSingle(S, *X.E, FAM, Polish.get());
      X.say(F, Done, Done ? StringRef() : S.Why.empty() ? StringRef("the engine does not say why") : StringRef(S.Why));
    }
    if (!Done)
      return false;
    changed(F, FAM, X.E->Id);
    Claimed.claim(X);
    return true;
  }

  // "pixel_kernels": any innermost loop with the same formula. Only the formula ties a kernel to a loop, so no entry has to name it.
  static bool offerPixels(Work &W, ClaimedLoops &Claimed, FunctionAnalysisManager &FAM) {
    Function &F = *W.F;
    SmallVector<WeakTrackingVH, 8> Heads;
    {
      const LoopInfo &LI = FAM.getResult<LoopAnalysis>(F);
      SmallPtrSet<const BasicBlock *, 8> Taken;
      Claimed.headers(LI, Taken);
      for (const Spot &X : W.Spots)
        if (X.By == Engine_Pixel) // it had its turn
          Taken.insert(X.header());
      for (Loop *L : LI.getLoopsInPreorder())
        if (L->isInnermost() && !Taken.contains(L->getHeader()) && !LoopGuard::isLowered(*L) && isStandardLoopEntry(*L))
          Heads.push_back(L->getHeader());
    }
    bool Changed = false;
    for (const WeakTrackingVH &X : Heads) {
      auto *H = cast_or_null<BasicBlock>(static_cast<Value *>(X));
      Loop *L = H ? FAM.getResult<LoopAnalysis>(F).getLoopFor(H) : nullptr;
      if (!L || L->getHeader() != H)
        continue;
      LoopSite Asks = site(F, *L, FAM);
      const std::string Formula = vec::pixelFormula(Asks);
      const PixelKernelEntry *K = Formula.empty() ? nullptr : PlanLoader::get().pixel(Formula);
      if (!K)
        continue;
      LoopSite S = site(F, *L, FAM);
      LoweringEntry E; // only for the log
      E.Id = K->Name;
      E.Engine = "vec";
      E.Kind = "vec_pixel";
      E.Function = F.getName().str();
      E.Origin = K->Origin;
      E.Header = std::distance(F.begin(), H->getIterator());
      const bool Done = vec::lowerPixel(S, *K);
      JsonLog::entry(*F.getParent(), Engine_Pixel, E, Done ? "lowered" : "skipped", Done ? "" : S.Why);
      if (!Done)
        continue;
      changed(F, FAM, K->Name);
      Claimed.claim(H);
      Changed = true;
    }
    return Changed;
  }
};

// ---------------------------------------------------------------------------------------------------------------------
// The pipeline

using Contract = contract::EvisContractPass;

} // namespace

namespace contract { // evis_contract.cpp. evis_contract.h is frozen
EvisContractPass fullLinkContract(OptimizationLevel L);
bool wantsFullLink();
} // namespace contract

namespace {

// EVIS_PIPELINE_HOOK. Read here and not in EvisConfig: evis_common.h is a part of the key of all kernels of Engine A, and this changes none of them.
bool hooksLate() {
  static const bool Yes = [] {
    const char *V = std::getenv("EVIS_PIPELINE_HOOK");
    const StringRef S = V ? V : "";
    if (!S.empty() && S != HookOptimizerEarly && S != HookVectorizerStart)
      errs() << "evis: EVIS_PIPELINE_HOOK=" << S << ": " << HookOptimizerEarly << " or " << HookVectorizerStart << ", ignored\n";
    return S == HookVectorizerStart;
  }();
  return Yes;
}

// What the callbacks of one PassBuilder share.
struct Wiring {
  PassBuilder &PB;
  const EvisConfig &C = EvisConfig::get();
  const EvisPlan &Plan = PlanLoader::get();
  const contract::Config &Terms;
  bool Early = false; // OptimizerEarly has been asked, and the vectorizer of the same pipeline has not
  bool Late = false;  // OptimizerEarly has left everything to VectorizerStart, and OptimizerLast of the same pipeline has not been asked
  std::shared_ptr<LinkSurvey> Survey = std::make_shared<LinkSurvey>();
  std::shared_ptr<hints::HintsLinkState> Link = hints::makeHintsLinkState();
  hints::AntiSlpConfig Slp;
  std::shared_ptr<hints::AntiSlpVeto> Veto;

  static const contract::Config &terms() {
    static const contract::Config T = contract::Config::from(EvisConfig::get());
    return T;
  }

  explicit Wiring(PassBuilder &PB) : PB(PB), Terms(terms()), Slp(hints::AntiSlpConfig::from(C)) {
    Slp.Enabled &= C.runs(Engine_AntiSlp);
  }

  bool describes() const { return Terms.ExtractMode != contract::Mode::Off; }
  // The old plugin without PARE_CONTRACT_CALLS looks at functions right before the vectorizer, in every pipeline.
  bool describesLate() const { return describes() && C.Contract.Legacy && !Terms.Calls && Terms.ExtractMode == contract::Mode::Full; }
  bool reports() const { return Terms.PostOptReport && (Terms.ExtractMode == contract::Mode::Full || Terms.ExtractMode == contract::Mode::OnDemand); }
  bool guards() const { return C.ClangGuard.Mode != EvisConfig::GuardMode::Off && C.runs(Engine_ClangGuard); }
  bool hintsRecord() const { return C.surveys(Engine_Hints); }
  bool hintsApply() const { return C.runs(Engine_Hints) && !Plan.Stage1Hints.empty(); }
  bool surveys(uint32_t Only = kSurveyed) const {
    return any_of(ArrayRef<EngineBit>({Engine_Vec, Engine_Pixel, Engine_Seq, Engine_Parsers, Engine_VecPrefix}), [&](EngineBit E) { return (Only & E) && C.surveys(E); });
  }

  // Passes that the plugin runs by itself. While they are put together our own callbacks add nothing.
  FunctionPassManager cleanup(OptimizationLevel L) const {
    const InternalPipelineScope Inside;
    return PB.buildFunctionSimplificationPipeline(L, ThinOrFullLTOPhase::None);
  }
  // For the function that seq_vec_prefix makes. Null if no pass will ask for it.
  std::shared_ptr<FunctionPassManager> polish(OptimizationLevel L, uint32_t Only = kSurveyed) const {
    const bool Needed = (Only & Engine_VecPrefix) && (C.VecPrefix.On || C.surveys(Engine_VecPrefix) || any_of(Plan.Stage2Lowering, [](const LoweringEntry &E) { return E.Kind == "seq_vec_prefix"; }));
    if (!Needed)
      return nullptr;
    auto P = std::make_shared<FunctionPassManager>(cleanup(L));
    P->addPass(LoopVectorizePass());
    return P;
  }
  hints::EvisHintsPass hint(OptimizationLevel L, bool Rewrite = true, std::shared_ptr<hints::HintsLinkState> Late = nullptr) const {
    return hints::EvisHintsPass(L, cleanup(L), Rewrite, std::move(Late));
  }

  void optimizerEarly(ModulePassManager &MPM, OptimizationLevel L, ThinOrFullLTOPhase Phase) {
    if (Phase == ThinOrFullLTOPhase::ThinLTOPreLink)
      return;
    Late = hooksLate() && Phase == ThinOrFullLTOPhase::None;
    Early = !Late;
    const bool Rewrite = Phase != ThinOrFullLTOPhase::FullLTOPreLink;
    if (guards())
      MPM.addPass(hints::EvisClangGuardPass(cleanup(L)));
    if (Late) {
      if (surveys(Engine_Seq | Engine_Parsers))
        MPM.addPass(EvisLinkSurveyPass(Survey, /*End=*/false));
      return;
    }
    if (hintsRecord() || hintsApply())
      MPM.addPass(hint(L, Rewrite));
    if (describes() && !describesLate())
      MPM.addPass(Contract(L));
    if (surveys())
      MPM.addPass(EvisSurveyPass(kSurveyed, polish(L)));
    if (Rewrite && EvisLowerPass::wanted())
      MPM.addPass(EvisLowerPass(Engine_All, polish(L)));
  }

  void vectorizerStart(FunctionPassManager &FPM, OptimizationLevel L) {
    const bool Link_ = !std::exchange(Early, false); // nothing of ours has run in this pipeline
    if (describesLate() || (describes() && Link_))
      FPM.addPass(Contract(L));
    if (Link_) {
      if (hintsRecord() || hintsApply())
        FPM.addPass(hint(L, /*Rewrite=*/true, Link));
      if (surveys())
        FPM.addPass(EvisSurveyPass(kSurveyed, polish(L), Survey));
      if (EvisLowerPass::wanted())
        FPM.addPass(EvisLowerPass(Engine_All, polish(L)));
    }
    if (Slp.Enabled) // directly in front of the vectorizers: it leaves the analysis manager for the veto
      FPM.addPass(hints::EvisAntiSlpPass(Slp, Veto));
  }

  // What the function passes at VectorizerStart have collected.
  void flush(ModulePassManager &MPM) {
    if (surveys(Engine_Seq | Engine_Parsers))
      MPM.addPass(EvisLinkSurveyPass(Survey, /*End=*/true));
    if (hintsRecord() || hintsApply())
      MPM.addPass(hints::EvisHintsLinkEndPass(Link));
  }

  void linkLast(ModulePassManager &MPM, OptimizationLevel L) {
    flush(MPM);
    if (!C.Hints.Trace.empty())
      MPM.addPass(hints::EvisTracePass());
    if (reports())
      MPM.addPass(contract::EvisPostOptPass(L));
  }

  void connect(const std::shared_ptr<Wiring> &Me) {
    Veto = Slp.Enabled ? hints::registerAntiSlpVeto(PB, Slp) : nullptr;
    auto Quiet = [](OptimizationLevel L) { return L == OptimizationLevel::O0 || InternalPipelineScope::active(); };
    PB.registerOptimizerEarlyEPCallback([Me, Quiet](ModulePassManager &MPM, OptimizationLevel L, ThinOrFullLTOPhase Phase) {
      if (!Quiet(L))
        Me->optimizerEarly(MPM, L, Phase);
    });
    PB.registerVectorizerStartEPCallback([Me, Quiet](FunctionPassManager &FPM, OptimizationLevel L) {
      if (!Quiet(L))
        Me->vectorizerStart(FPM, L);
    });
    PB.registerOptimizerLastEPCallback([Me, Quiet](ModulePassManager &MPM, OptimizationLevel L, ThinOrFullLTOPhase Phase) {
      if (Quiet(L))
        return;
      if (std::exchange(Me->Late, false))
        Me->flush(MPM);
      if (!Me->C.Hints.Trace.empty())
        MPM.addPass(hints::EvisTracePass());
      if (Me->reports() && Phase != ThinOrFullLTOPhase::ThinLTOPreLink && Phase != ThinOrFullLTOPhase::FullLTOPreLink)
        MPM.addPass(contract::EvisPostOptPass(L));
    });
    PB.registerFullLinkTimeOptimizationEarlyEPCallback([Me, Quiet](ModulePassManager &MPM, OptimizationLevel L) {
      if (!Quiet(L) && Me->describes() && contract::wantsFullLink())
        MPM.addPass(contract::fullLinkContract(L));
      if (!Quiet(L) && Me->surveys(Engine_Seq | Engine_Parsers))
        MPM.addPass(EvisLinkSurveyPass(Me->Survey, /*End=*/false));
    });
    PB.registerFullLinkTimeOptimizationLastEPCallback([Me, Quiet](ModulePassManager &MPM, OptimizationLevel L) {
      if (!Quiet(L))
        Me->linkLast(MPM, L);
    });
  }

  // `opt -passes=<name>`. The old names do what they did, for one engine each.
  bool parse(StringRef Name, ModulePassManager &MPM) const {
    const OptimizationLevel O3 = OptimizationLevel::O3;
    auto Engine = [&](uint32_t Only) {
      if (surveys(Only))
        MPM.addPass(EvisSurveyPass(Only, polish(O3, Only)));
      MPM.addPass(EvisLowerPass(Only, polish(O3, Only)));
    };
    if (Name == "evis-contract" || Name == "evis-contract-module" || Name == "pare-contract-module")
      MPM.addPass(Contract(O3));
    else if (Name == "evis-post-opt" || Name == "pare-post-opt")
      MPM.addPass(contract::EvisPostOptPass(O3));
    else if (Name == "evis-clang-guard" || Name == "pare-clang-guard")
      MPM.addPass(hints::EvisClangGuardPass(cleanup(O3)));
    else if (Name == "evis-hints" || Name == "pare-hints")
      MPM.addPass(hint(O3));
    else if (Name == "evis-survey")
      MPM.addPass(EvisSurveyPass(kSurveyed, polish(O3)));
    else if (Name == "evis-lower")
      MPM.addPass(EvisLowerPass(Engine_All, polish(O3)));
    else if (Name == "pare-x86-lower")
      Engine(Engine_Seq);
    else if (Name == "pare-x86-parsers")
      Engine(Engine_Parsers);
    else if (Name == "pare-x86-ext")
      Engine(Engine_Vec);
    else if (Name == "pare-x86-pixel")
      Engine(Engine_Pixel);
    else if (Name == "evis-vec-prefix" || Name == "pare-vec-prefix")
      Engine(Engine_VecPrefix);
    else if (Name == "evis-trace")
      MPM.addPass(hints::EvisTracePass());
    else if (Name == "evis-vec-kernels")
      MPM.addPass(vec::EvisVecKernelsPass());
    else if (Name == "evis-seq-kernels" || Name == "pare-x86-kernels" || Name == "pare-parsers-kernels")
      MPM.addPass(seq::EvisSeqKernelsPass());
    else
      return false;
    return true;
  }

  bool parse(StringRef Name, FunctionPassManager &FPM) const {
    const OptimizationLevel O3 = OptimizationLevel::O3;
    if (Name == "evis-contract" || Name == "pare-contract")
      FPM.addPass(Contract(O3));
    else if (Name == "evis-survey")
      FPM.addPass(EvisSurveyPass(kSurveyed, polish(O3), Survey));
    else if (Name == "evis-lower")
      FPM.addPass(EvisLowerPass(Engine_All, polish(O3)));
    else if (Name == "evis-anti-slp")
      FPM.addPass(hints::EvisAntiSlpPass(Slp)); // without the veto: by itself it writes to the log what it would do. See evis_hints.h
    else
      return false;
    return true;
  }
};

} // namespace
} // namespace evis

extern "C" LLVM_ATTRIBUTE_VISIBILITY_DEFAULT PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "evis", LLVM_VERSION_STRING, [](PassBuilder &PB) {
            if (evis::InternalPipelineScope::active()) // a PassBuilder that one of our own passes has made
              return;
            auto W = std::make_shared<evis::Wiring>(PB);
            PB.registerPipelineParsingCallback([W](StringRef Name, ModulePassManager &MPM, ArrayRef<PassBuilder::PipelineElement>) { return W->parse(Name, MPM); });
            PB.registerPipelineParsingCallback([W](StringRef Name, FunctionPassManager &FPM, ArrayRef<PassBuilder::PipelineElement>) { return W->parse(Name, FPM); });
            if (W->C.active()) // else this plugin adds nothing to any pipeline
              W->connect(W);
          }};
}
