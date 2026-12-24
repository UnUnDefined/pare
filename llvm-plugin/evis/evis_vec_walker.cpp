// evis_vec_walker.cpp - Engine A: one walker for loops that need several of the others at once, like a filter that may panic and adds up what it keeps.
//
// NOTHING IS HERE YET: every loop is refused with "no walker yet", and there is no survey. What is settled is how it fits in:
//
//   evis_vec_ir.h                       TurnPlan, what a turn is, and LoopWalker, who finds it out
//   evis_vec.cpp                        an entry "vec_lanes" with "walker" among its parameters comes here
//   evis_vec_lower.cpp                  the code of a block
//   tools/fixtures/walker_turns.json    what the text of a turn looks like, one for each rule about what goes together
#include "evis_vec_ir.h"

using namespace llvm;

namespace evis::vec {

using namespace ir;

struct LoopWalker::State {
  LoopSite &Site;
  Terms T{Dialect::Walker};
  explicit State(LoopSite &Site) : Site(Site) {}
};

LoopWalker::LoopWalker(LoopSite &Site) : S(std::make_unique<State>(Site)) {}
LoopWalker::~LoopWalker() = default;
Terms &LoopWalker::terms() { return S->T; }
std::unique_ptr<TurnPlan> LoopWalker::walk() {
  S->Site.fail("no walker yet");
  return nullptr;
}

namespace detail {

// What is known about a loop before other loops of the function are lowered. It is derived again afterwards, as in evis_vec_coldexit.cpp.
struct PreparedWalker {
  BasicBlock *Header = nullptr;
};

static std::unique_ptr<TurnPlan> recognize(LoopWalker &W, LoopSite &S, const LoweringEntry &E) {
  auto P = W.walk();
  if (P && P->Turn != E.paramStr("turn_sha256")) {
    S.fail("the turn is not the one that was proved");
    return nullptr;
  }
  return P;
}

// Null, and S.Why, if the loop is not the one that was proved.
std::shared_ptr<PreparedWalker> prepareWalker(LoopSite &S, const LoweringEntry &E) {
  LoopWalker W(S);
  if (!recognize(W, S, E))
    return nullptr;
  return std::make_shared<PreparedWalker>(PreparedWalker{S.L.getHeader()});
}

bool lowerWalker(LoopSite &S, const LoweringEntry &E, const PreparedWalker *Known) {
  if (Known && Known->Header != S.L.getHeader())
    return S.fail("this was prepared for another loop");
  LoopWalker W(S);
  const auto P = recognize(W, S, E);
  return P && lowerTurn(S, E, W.terms(), *P);
}

// Into <OutDir>/walker, see `SurveyFile`.
void surveyWalker(Module &, FunctionAnalysisManager &, const FunctionFingerprint &, StringRef, StringRef) {}
void surveyWalkerFunction(Function &, FunctionAnalysisManager &, const FunctionFingerprint &, StringRef, StringRef) {}

} // namespace detail

} // namespace evis::vec
