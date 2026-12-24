// evis_vec_lower.cpp - Engine A: a `TurnPlan` as code, W turns at once, in the five phases that evis_vec_ir.h lists.
//
// NOTHING IS HERE YET. evis_vec_walker.cpp finds no plan for any loop, so nobody comes here either.
#include "evis_vec_ir.h"

using namespace llvm;

namespace evis::vec::ir {

bool lowerTurn(LoopSite &S, const LoweringEntry &, Terms &, const TurnPlan &) { return S.fail("no walker yet"); }

} // namespace evis::vec::ir
