// evis_vec.cpp - Engine A: what its files have in common. That is little: who is asked about an entry, and the kernels in assembly, to be looked at
// and proved.
//
//   opt -load-pass-plugin=libevis.so -passes=evis-vec-kernels empty.ll | llc
//
// writes the LZ77 copy and the kernels of "pixel_kernels" of EVIS_PLAN into a module, exactly as a lowered program gets them.
//
// "vec_lanes" with "reductions" among its parameters belongs to evis_vec_reduce.cpp, any other "vec_lanes" and "vec_copy" to evis_vec_symbolic.cpp.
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

unsigned pixelPointers(StringRef Formula); // evis_vec_pixel.cpp
Function *pixelKernel(Module &M, const PixelKernelEntry &K, unsigned Pointers);
} // namespace detail

struct PreparedSymbolic { // one of the two
  std::shared_ptr<detail::PreparedLanes> Lanes;
  std::shared_ptr<detail::PreparedReduce> Reduce;
};

static bool reduces(const LoweringEntry &E) { return E.Kind == "vec_lanes" && E.has("reductions"); }

std::shared_ptr<PreparedSymbolic> prepareSymbolic(LoopSite &S, const LoweringEntry &E) {
  PreparedSymbolic R;
  if (reduces(E))
    R.Reduce = detail::prepareReduce(S, E);
  else
    R.Lanes = detail::prepareLanes(S, E);
  return R.Reduce || R.Lanes ? std::make_shared<PreparedSymbolic>(std::move(R)) : nullptr;
}

bool lowerSymbolic(LoopSite &S, const LoweringEntry &E, PreparedSymbolic *Known) {
  if (reduces(E))
    return detail::lowerReduce(S, E, Known ? Known->Reduce.get() : nullptr);
  return detail::lowerLanes(S, E, Known ? Known->Lanes.get() : nullptr);
}

void surveySymbolic(Module &M, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, StringRef Hook, StringRef OutDir) {
  detail::surveyLanes(M, FAM, FP, Hook, OutDir);
  // OutDir is <EVIS_SURVEY>/vec, and reductions go to a folder beside it. The survey of the old plugin has none: nobody reads one there.
  if (const EvisConfig &C = EvisConfig::get(); !C.Survey.empty())
    detail::surveyReduce(M, FAM, FP, Hook, C.Survey);
}

// Fat LTO. Reductions are looked for in whole modules only. An entry for one is lowered in a link all the same.
void surveySymbolicFunction(Function &F, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, StringRef Hook, StringRef OutDir) {
  detail::surveyLanesFunction(F, FAM, FP, Hook, OutDir);
}

PreservedAnalyses EvisVecKernelsPass::run(Module &M, ModuleAnalysisManager &) {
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
