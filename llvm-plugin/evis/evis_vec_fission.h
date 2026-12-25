// evis_vec_fission.h - Engine A: loops whose turns depend on each other, but where most of one turn does not. evis_vec_fission.cpp says how.
//
// The names follow those of the other files of Engine A, so that evis_vec.cpp can ask this one in the same way: an entry of "vec_lanes" with "fission" among
// its parameters. What an entry needs: "fission": 1, "turn_sha256", "lanes" as the survey says, and "min", the fewest turns that pay.
#ifndef EVIS_VEC_FISSION_H
#define EVIS_VEC_FISSION_H

#include "evis_vec.h"

namespace evis::vec::detail {

// One turn, understood and taken apart. Points into the function, and is only good as long as nobody has changed it.
struct PreparedFission;

// Null, and S.Why, if the loop is not the one that was proved. Needs S.AA. Makes its own ScalarEvolution if S.SE is null.
std::shared_ptr<PreparedFission> prepareFission(LoopSite &S, const LoweringEntry &E);

// `Known` says that the loop was the right one before others were lowered. It is understood again all the same. False, S.Why, and nothing has changed, if the
// loop stays as it is. DT and LI do not know the new blocks: whoever goes on with this function makes them anew.
bool lowerFission(LoopSite &S, const LoweringEntry &E, const PreparedFission *Known = nullptr);

// <OutDir>/fission/<id>.json and .ll. Changes nothing.
void surveyFission(llvm::Module &M, llvm::FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, llvm::StringRef Hook, llvm::StringRef OutDir);
void surveyFissionFunction(llvm::Function &F, llvm::FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, llvm::StringRef Hook, llvm::StringRef OutDir);

} // namespace evis::vec::detail

#endif // EVIS_VEC_FISSION_H
