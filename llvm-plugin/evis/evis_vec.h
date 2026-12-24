// evis_vec.h - Engine A: loops whose turns do not depend on each other, several turns at once. FROZEN (Wave E.0).
//
// evis_vec_symbolic.cpp is pare_x86_ext.cpp (vec_lanes, vec_copy), evis_vec_pixel.cpp is pare_x86_pixel.cpp (vec_pixel). Three more files have loops of
// their own kind, all of them "vec_lanes" with one parameter more: evis_vec_reduce.cpp ("reductions"), evis_vec_coldexit.cpp ("cold") and evis_vec_dynout.cpp
// ("dynout"). evis_vec_bitops.cpp and evis_vec_callee_inline.cpp help evis_vec_symbolic.cpp. evis_vec.cpp decides who is asked. Its callers are EvisLowerPass and EvisSurveyPass in evis_plugin.cpp.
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

// What a loop does, understood and compared with "turn_sha256" of its entry. Private to the file that the entry is for.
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

// -- between the files of Engine A ----------------------------------------------------------------------------------------

namespace detail {

// evis_vec_callee_inline.cpp: a function in place of its call.
// What the walker lends to `traceCallee`. A term is a `const Node *` there, and nobody looks into it here. Null: refused, and the walker has written down why.
struct TurnHost {
  using Term = const void *;
  using Ends = llvm::SmallVector<std::pair<llvm::PHINode *, Term>, 8>; // the phis of a block, or the one value that is returned, without a phi
  virtual ~TurnHost() = default;
  virtual bool no(const llvm::Twine &Why) = 0;                          // false
  virtual Term value(llvm::Value *V) = 0;
  virtual bool bound(const llvm::Value *V) const = 0;
  virtual void bind(llvm::Value *V, Term X) = 0;                        // null takes it away
  virtual bool step(llvm::Instruction &I) = 0;                          // counts it, computes it and binds what it gives
  virtual bool arrive(llvm::BasicBlock *B, llvm::BasicBlock *From, Ends &Phis) = 0;
  virtual Term known(Term X) = 0;                                       // with what the way to this place says about it
  virtual const llvm::APInt *number(Term X) const = 0;                  // null: not a constant
  virtual bool data(Term X) const = 0;                                  // does it depend on what the turn loads?
  virtual Term is(Term X, const llvm::APInt &K) = 0;
  virtual Term either(Term X, Term Y) = 0;
  virtual std::optional<bool> decide(const llvm::Instruction *I, Term X) = 0; // of what no data decides: one of the two is assumed for all turns
  virtual bool fork(Term X, llvm::function_ref<bool(Ends &)> Yes, llvm::function_ref<bool(Ends &)> No, Ends &Last) = 0;
};
bool traceCallee(llvm::CallBase &C, TurnHost &H, TurnHost::Term &Result); // Result stays null for a function that returns nothing
bool writesThrough(const llvm::Instruction &I);                           // may this call of a function store something?

// evis_vec_bitops.cpp: single operations that evis_vec_symbolic.cpp has no form for. Its `Op` has them in the same order.
enum class BitopKind : uint8_t { BitReverse, Ctlz, Cttz, UAddSat, USubSat, SAddSat, SSubSat, UDiv, URem, SDiv, SRem };
struct BitopsOp {
  BitopKind Kind;
  unsigned Width;
  llvm::APInt Divisor; // of the last four. For the others 0
};
std::optional<BitopsOp> surveyBitopsOp(const llvm::Instruction &I, std::string &Why);
llvm::Value *emitBitopsOp(llvm::IRBuilder<> &B, const BitopsOp &Op, llvm::Value *X, llvm::Value *Y);
unsigned bitopsSamples(llvm::Module &M); // what `!evis.bitops` asks for, see there

} // namespace detail

// The kernels as functions, to be compiled and proved: `opt -passes=evis-vec-kernels`. The LZ77 copy, and those of "pixel_kernels" in EVIS_PLAN.
// The blocks of vec_lanes are written by the survey, since each belongs to a turn.
struct EvisVecKernelsPass : llvm::PassInfoMixin<EvisVecKernelsPass> {
  llvm::PreservedAnalyses run(llvm::Module &M, llvm::ModuleAnalysisManager &MAM);
  static bool isRequired() { return true; }
};

} // namespace evis::vec

#endif // EVIS_VEC_H
