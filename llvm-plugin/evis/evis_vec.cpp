// evis_vec.cpp - Engine A: what its files have in common. That is little: who is asked about an entry, and the kernels in assembly, to be looked at
// and proved.
//
//   opt -load-pass-plugin=libevis.so -passes=evis-vec-kernels empty.ll | llc
//
// writes the LZ77 copy and the kernels of "pixel_kernels" of EVIS_PLAN into a module, exactly as a lowered program gets them.
//
// "vec_lanes" with "reductions" among its parameters belongs to evis_vec_reduce.cpp, with "cold" to evis_vec_coldexit.cpp, with "dynout" to evis_vec_dynout.cpp.
// Any other "vec_lanes" and "vec_copy" is for evis_vec_symbolic.cpp.
#include "evis_vec.h"

#include "llvm/IR/Module.h"

using namespace llvm;

namespace evis::vec {

namespace detail {
Function *copyKernel(Module &M); // evis_vec_symbolic.cpp
struct PreparedLanes;
std::shared_ptr<PreparedLanes> prepareLanes(LoopSite &S, const LoweringEntry &E);
bool lowerLanes(LoopSite &S, const LoweringEntry &E, PreparedLanes *Known);
void surveyLanes(Module &M, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, StringRef Hook, StringRef OutDir);
void surveyLanesFunction(Function &F, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, StringRef Hook, StringRef OutDir);

struct PreparedReduce; // evis_vec_reduce.cpp
std::shared_ptr<PreparedReduce> prepareReduce(LoopSite &S, const LoweringEntry &E);
bool lowerReduce(LoopSite &S, const LoweringEntry &E, const PreparedReduce *Known);
void surveyReduce(Module &M, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, StringRef Hook, StringRef OutDir);

struct PreparedColdExit; // evis_vec_coldexit.cpp
std::shared_ptr<PreparedColdExit> prepareColdExit(LoopSite &S, const LoweringEntry &E);
bool lowerColdExit(LoopSite &S, const LoweringEntry &E, const PreparedColdExit *Known);
void surveyColdExit(Module &M, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, StringRef Hook, StringRef OutDir); // into <OutDir>/coldexit

struct PreparedDynOut; // evis_vec_dynout.cpp
std::shared_ptr<PreparedDynOut> prepareDynOut(LoopSite &S, const LoweringEntry &E);
bool lowerDynOut(LoopSite &S, const LoweringEntry &E, const PreparedDynOut *Known);
void surveyDynOut(Module &M, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, StringRef Hook, StringRef OutDir); // into <OutDir>/dynout

unsigned pixelPointers(StringRef Formula); // evis_vec_pixel.cpp
Function *pixelKernel(Module &M, const PixelKernelEntry &K, unsigned Pointers);
} // namespace detail

struct PreparedSymbolic { // one of the four
  std::shared_ptr<detail::PreparedLanes> Lanes;
  std::shared_ptr<detail::PreparedReduce> Reduce;
  std::shared_ptr<detail::PreparedColdExit> ColdExit;
  std::shared_ptr<detail::PreparedDynOut> DynOut;
};

namespace {
enum class Family : uint8_t { Lanes, Reduce, ColdExit, DynOut, Unclear };
// Each parameter names one file. An entry with two of them is for nobody.
Family familyOf(const LoweringEntry &E) {
  const bool Reduce = E.has("reductions"), ColdExit = E.has("cold"), DynOut = E.has("dynout");
  if (Reduce + ColdExit + DynOut > 1 || (E.Kind != "vec_lanes" && (Reduce || ColdExit || DynOut)))
    return Family::Unclear;
  return Reduce ? Family::Reduce : ColdExit ? Family::ColdExit : DynOut ? Family::DynOut : Family::Lanes;
}
constexpr const char *kUnclear = "an entry for more than one file of Engine A";
} // namespace

std::shared_ptr<PreparedSymbolic> prepareSymbolic(LoopSite &S, const LoweringEntry &E) {
  PreparedSymbolic R;
  bool Done = false;
  switch (familyOf(E)) {
  case Family::Lanes: Done = bool(R.Lanes = detail::prepareLanes(S, E)); break;
  case Family::Reduce: Done = bool(R.Reduce = detail::prepareReduce(S, E)); break;
  case Family::ColdExit: Done = bool(R.ColdExit = detail::prepareColdExit(S, E)); break;
  case Family::DynOut: Done = bool(R.DynOut = detail::prepareDynOut(S, E)); break;
  case Family::Unclear: S.fail(kUnclear); break;
  }
  return Done ? std::make_shared<PreparedSymbolic>(std::move(R)) : nullptr;
}

bool lowerSymbolic(LoopSite &S, const LoweringEntry &E, PreparedSymbolic *Known) {
  switch (familyOf(E)) {
  case Family::Lanes: return detail::lowerLanes(S, E, Known ? Known->Lanes.get() : nullptr);
  case Family::Reduce: return detail::lowerReduce(S, E, Known ? Known->Reduce.get() : nullptr);
  case Family::ColdExit: return detail::lowerColdExit(S, E, Known ? Known->ColdExit.get() : nullptr);
  case Family::DynOut: return detail::lowerDynOut(S, E, Known ? Known->DynOut.get() : nullptr);
  case Family::Unclear: break;
  }
  return S.fail(kUnclear);
}

void surveySymbolic(Module &M, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, StringRef Hook, StringRef OutDir) {
  detail::surveyLanes(M, FAM, FP, Hook, OutDir);
  // OutDir is <EVIS_SURVEY>/vec. Reductions go to a folder beside it, the other two to <EVIS_SURVEY>/vec/coldexit and <EVIS_SURVEY>/vec/dynout. The survey of
  // the old plugin has none of them: nobody reads them there.
  if (const EvisConfig &C = EvisConfig::get(); !C.Survey.empty()) {
    detail::surveyReduce(M, FAM, FP, Hook, C.Survey);
    detail::surveyColdExit(M, FAM, FP, Hook, OutDir);
    detail::surveyDynOut(M, FAM, FP, Hook, OutDir);
  }
}

// Fat LTO. These three are looked for in whole modules only. An entry for one is lowered in a link all the same.
void surveySymbolicFunction(Function &F, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, StringRef Hook, StringRef OutDir) {
  detail::surveyLanesFunction(F, FAM, FP, Hook, OutDir);
}

PreservedAnalyses EvisVecKernelsPass::run(Module &M, ModuleAnalysisManager &) {
  if (detail::bitopsSamples(M)) // the module asks for these and nothing else
    return PreservedAnalyses::none();
  detail::copyKernel(M);
  for (const PixelKernelEntry &K : PlanLoader::get().PixelKernels) {
    if (const unsigned Pointers = detail::pixelPointers(K.Formula))
      detail::pixelKernel(M, K, Pointers);
    else
      errs() << "evis vec: this kernel has no formula: " << K.Formula << "\n";
  }
  return PreservedAnalyses::none();
}

} // namespace evis::vec
