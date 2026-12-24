// evis_vec.h - Engine A: loops whose turns do not depend on each other, several turns at once. FROZEN (Wave E.0).
//
// evis_vec_symbolic.cpp is pare_x86_ext.cpp (vec_lanes, vec_copy), evis_vec_pixel.cpp is pare_x86_pixel.cpp (vec_pixel), evis_vec.cpp what
// both share. Its callers are EvisLowerPass and EvisSurveyPass in evis_plugin.cpp.
#ifndef EVIS_VEC_H
#define EVIS_VEC_H

#include "evis_common.h"

namespace evis::vec {

// -- extension point 1: reductions --------------------------------------------------------------------------------------

enum class ReduceOp : uint8_t { None, Add, Xor, Or, And, UMin, UMax, SMin, SMax, FAddReassoc };

struct ReductionSlot {
  llvm::PHINode *Phi = nullptr;
  ReduceOp Op = ReduceOp::None;
  unsigned WidthBits = 0;
  uint64_t IdentityBits = 0;   // 0 for Add, Xor, Or and UMax, all ones for And and UMin, the largest signed number for SMin, the smallest for SMax,
                               // the bits of -0.0 for FAddReassoc
  unsigned LaneExprNodeId = 0; // the node for what one turn contributes
};

// -- extension point 2: how a stream is read and written ------------------------------------------------------------------

enum class AccessStrategy : uint8_t {
  Contiguous,    // |Stride| == ElemBytes: vmovdqu
  FrameWeave,    // 0 < Stride <= 16, ElemBytes < Stride: whole frames and vpshufb
  GatherScatter, // Stride > 16, or few fields of a frame: vpgatherdd/q, or small loads put together
};

struct StreamAccessPlan {
  unsigned StreamIndex = 0;
  int64_t StrideBytes = 0;
  unsigned SpanBytes = 0;
  AccessStrategy Strategy = AccessStrategy::Contiguous;
};

// -- lowering -----------------------------------------------------------------------------------------------------------

// What a loop does, understood and compared with "turn_sha256" of its entry. Private to evis_vec_symbolic.cpp.
//
// It exists because of functions with several loops: lowering the first one changes what stands in front of the second one, and so may
// change the text whose hash was proved. So EvisLowerPass calls prepareSymbolic for every vec_lanes and vec_copy entry of a function before
// the first rewrite of any engine, as pare_x86_ext.cpp did (`LowerPass::ask`), and passes the result on. In between DT and LI are made anew:
// nothing in here may point to a Loop, a DominatorTree or an AAResults. lowerSymbolic takes those from its site.
struct PreparedSymbolic;
std::shared_ptr<PreparedSymbolic> prepareSymbolic(LoopSite &S, const LoweringEntry &E); // null, and S.Why, if the loop is not the one that was proved

// "vec_lanes" and "vec_copy". Needs S.AA. Without `Known` it prepares by itself, which is fine for a function with one entry.
bool lowerSymbolic(LoopSite &S, const LoweringEntry &E, PreparedSymbolic *Known = nullptr);

// "vec_pixel": the formula of the loop has to be that of K, letter by letter. Nothing else binds a kernel to a loop, so EvisLowerPass may also
// offer it loops that no entry names. For a loop whose formula is not known beforehand see pixelFormula.
bool lowerPixel(LoopSite &S, const PixelKernelEntry &K);

// The formula of this loop, the key for EvisPlan::pixel(). Empty, and S.Why, if it has none. Changes nothing.
std::string pixelFormula(LoopSite &S);

// -- surveys. They change nothing ---------------------------------------------------------------------------------------

void surveySymbolic(llvm::Module &M, llvm::FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, llvm::StringRef Hook, llvm::StringRef OutDir);
// Fat LTO: one function, a file of its own. The name of the file is made of hook, module and function.
void surveySymbolicFunction(llvm::Function &F, llvm::FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, llvm::StringRef Hook, llvm::StringRef OutDir);
void surveyPixel(llvm::Module &M, llvm::StringRef OutPath); // appends lines
void surveyPixelFunction(llvm::Function &F, llvm::StringRef OutPath);

// The kernels as functions, to be compiled and proved: `opt -passes=evis-vec-kernels`. The LZ77 copy, and those of "pixel_kernels" in EVIS_PLAN.
// The blocks of vec_lanes are written by the survey, since each belongs to a turn.
struct EvisVecKernelsPass : llvm::PassInfoMixin<EvisVecKernelsPass> {
  llvm::PreservedAnalyses run(llvm::Module &M, llvm::ModuleAnalysisManager &MAM);
  static bool isRequired() { return true; }
};

} // namespace evis::vec

#endif // EVIS_VEC_H
