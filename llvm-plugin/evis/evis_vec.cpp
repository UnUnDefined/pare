// evis_vec.cpp - Engine A: what vec_lanes, vec_copy and vec_pixel have in common. That is little: the kernels in assembly, to be looked at and proved.
//
//   opt -load-pass-plugin=libevis.so -passes=evis-vec-kernels empty.ll | llc
//
// writes the LZ77 copy and the kernels of "pixel_kernels" of EVIS_PLAN into a module, exactly as a lowered program gets them.
#include "evis_vec.h"

#include "llvm/IR/Module.h"

using namespace llvm;

namespace evis::vec {

namespace detail {
Function *copyKernel(Module &M);                   // evis_vec_symbolic.cpp
unsigned pixelPointers(StringRef Formula);         // evis_vec_pixel.cpp
Function *pixelKernel(Module &M, const PixelKernelEntry &K, unsigned Pointers);
} // namespace detail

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
