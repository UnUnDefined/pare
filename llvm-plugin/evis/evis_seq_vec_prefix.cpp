// evis_seq_vec_prefix.cpp - Engine B: run the turns of a loop that certainly do not grow a buffer in a small function of their own. The rewrite of
// pare_vec_prefix.cpp on the shared core (evis::Outliner, evis::CloneRehearsal).
//
// A loop around Vec::push holds a call of grow_one, so LLVM does not vectorize it. The call happens only if len == cap. This pass counts, before the
// loop and again after every growth, how many turns k certainly take neither that way nor any way out of the loop. If they are enough, they run in
// a second copy of the loop that has no such ways, outlined as @<function>.evis.fast, and the old loop goes on from there. Nothing is assumed about
// the allocator, and not even that len <= cap. Names of functions are never looked at: any call behind a test that can be counted qualifies.
//
//   preheader -> chunk:  how many turns do the ways out allow? Not enough: loop
//                room:   read the header of the buffer. How many do the calls allow? Not enough: loop
//                look:   do the header and the data overlap? They do: loop
//                fast:   call @f.evis.fast(..., k), store len, step the induction variables by k turns
//                loop:   the old loop. After a turn that called something, back to chunk
//
// tools/pare_opt_vec/proofs.py proves the arithmetic below (`forms`) in two solvers, for all numbers, and that k turns of the copy leave the state
// that k turns of the old loop leave. The log names the form of every test used, and proofs.py checks a log against what it proved. What this file has
// to get right itself is the reading of the IR: see linear() and memory().
//
// Two ways lead here. An entry `seq_vec_prefix` of the plan names one loop ("min", "scalar", "cc", with the numbers of the environment where it says
// nothing). EVIS_VEC_PREFIX=1 takes every loop that no entry names. Both do the same: every edit is made on a copy of the function first, and only if
// LLVM's verifier accepts that copy and the outlined loop really came out with vector instructions, the function itself is changed.
#include "evis_seq.h"

#include "llvm/ADT/DepthFirstIterator.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/BasicAliasAnalysis.h"
#include "llvm/Analysis/CaptureTracking.h"
#include "llvm/Analysis/Loads.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/SimplifyQuery.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/Analysis/VectorUtils.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include "llvm/Transforms/Utils/PromoteMemToReg.h"
#include "llvm/Transforms/Utils/SSAUpdater.h"

#include <set>

using namespace llvm;
using namespace llvm::PatternMatch;

namespace evis::seq {

// Between the files of this engine. There is no header for them, evis_seq.h is all that the others see.
namespace detail {
bool lowerVecPrefix(LoopSite &S, FunctionAnalysisManager &FAM, FunctionPassManager &Polish);
} // namespace detail

namespace {

constexpr int64_t MaxStep = 1024;          // of a tested value in one turn
constexpr int64_t MaxSpan = 1024;          // between the lowest and the highest offset of a tested value within a turn
constexpr int64_t MaxStride = 4096;        // bytes that an address moves in one turn
constexpr int64_t MaxOffset = 1 << 20;     // of anything
constexpr uint64_t MaxTurns = 1ull << 40;  // of one chunk, so that the number of bytes cannot overflow
constexpr unsigned MaxLoop = 400;          // instructions
constexpr unsigned MaxChecks = 6;          // overlap tests in front of a chunk

struct Options {
  bool Change = false, Scalar = false, OnlyC = false, Fault = false;
  uint64_t Min = 15;
  std::string Log;

  static Options of(bool Change, StringRef Log) {
    const EvisConfig &C = EvisConfig::get();
    return {Change, C.VecPrefix.Scalar, C.VecPrefix.OnlyC, C.FaultInject, std::max<uint64_t>(C.VecPrefix.Min, 1), Log.str()};
  }
};

// What became of one loop.
struct Report {
  int Header = -1;
  bool Applied = false, Vector = false, Growth = false;
  unsigned Bits = 0, Checks = 0, Slots = 0, Outputs = 0, Size = 0;
  const char *Convention = "";
  std::vector<std::string> Why, Calls, Locs;
  std::vector<json::Object> Forms, Ranges;
};

// ---------------------------------------------------------------------------------------------
// The ways of a loop

using Way = std::pair<BasicBlock *, unsigned>; // out of the block, through successor number

struct Ways {
  SmallPtrSet<BasicBlock *, 16> Doomed; // blocks that make a call or can only go on through one
  SmallVector<Way, 4> Cuts, Exits;      // from the other blocks to these, and out of the loop
  std::vector<std::string> Calls, Why;
};

// What the copy of the loop must not contain, or an empty string.
std::string unfit(const Instruction &I) {
  if (auto *C = dyn_cast<CallBase>(&I)) {
    if (auto *II = dyn_cast<IntrinsicInst>(C)) {
      if (II->isAssumeLikeIntrinsic() || isTriviallyVectorizable(II->getIntrinsicID()))
        return "";
      return Intrinsic::getBaseName(II->getIntrinsicID()).str();
    }
    const Function *F = C->getCalledFunction();
    return F ? F->getName().str() : "a function pointer";
  }
  if (auto *L = dyn_cast<LoadInst>(&I))
    return L->isSimple() ? "" : "a volatile or atomic load";
  if (auto *S = dyn_cast<StoreInst>(&I))
    return S->isSimple() ? "" : "a volatile or atomic store";
  if (I.isEHPad() || isa<AllocaInst>(I) || I.getType()->isTokenTy() || I.mayReadOrWriteMemory() || I.mayThrow())
    return I.getOpcodeName();
  return "";
}

// Could this test be about a count? The answer is only a first guess, forms() decides.
bool counts(const Value *C, unsigned Depth = 0) {
  if (auto *I = dyn_cast<ICmpInst>(C))
    return I->getOperand(0)->getType()->isPointerTy() || I->getOperand(0)->getType()->isIntegerTy();
  const Value *A, *B;
  if (Depth < 4 && (match(C, m_LogicalOr(m_Value(A), m_Value(B))) || match(C, m_LogicalAnd(m_Value(A), m_Value(B)))))
    return counts(A, Depth + 1) || counts(B, Depth + 1);
  return Depth < 4 && match(C, m_Not(m_Value(A))) && counts(A, Depth + 1);
}

Ways ways(const Loop &L, function_ref<bool(const BasicBlock *)> MayCut) {
  Ways W;
  for (BasicBlock *B : L.blocks())
    for (const Instruction &I : *B)
      if (std::string S = unfit(I); !S.empty()) {
        W.Doomed.insert(B);
        if (!is_contained(W.Calls, S))
          W.Calls.push_back(S);
      }
  if (W.Doomed.empty())
    return W;
  for (bool More = true; More;) { // a block is doomed too if it cannot go on without a doomed one
    More = false;
    for (BasicBlock *B : L.blocks()) {
      if (W.Doomed.count(B))
        continue;
      auto Bad = [&](const BasicBlock *S) { return !L.contains(S) || W.Doomed.count(S); };
      const Instruction *T = B->getTerminator();
      if (none_of(successors(B), [&](const BasicBlock *S) { return W.Doomed.count(S); }))
        continue;
      auto *Br = dyn_cast<CondBrInst>(T);
      if (Br && (!Bad(Br->getSuccessor(0)) || !Bad(Br->getSuccessor(1))) && MayCut(B) && counts(Br->getCondition()))
        continue;
      W.Doomed.insert(B);
      More = true;
    }
  }
  if (W.Doomed.count(L.getHeader())) {
    W.Why.push_back("a call in every turn, or behind a test of the data");
    return W;
  }
  for (BasicBlock *B : L.blocks()) {
    if (W.Doomed.count(B))
      continue;
    for (unsigned I = 0, N = B->getTerminator()->getNumSuccessors(); I < N; ++I) {
      BasicBlock *S = B->getTerminator()->getSuccessor(I);
      if (L.contains(S) && W.Doomed.count(S))
        W.Cuts.push_back({B, I});
      else if (!L.contains(S))
        W.Exits.push_back({B, I});
    }
  }
  for (auto &[B, I] : W.Exits)
    if (!isa<CondBrInst>(B->getTerminator()))
      W.Why.push_back("a way out that is not a branch with two ways");
  return W;
}

// ---------------------------------------------------------------------------------------------
// One loop

// Coef * Phi + the sum of Inv + something from Lo to Hi, modulo 2^width. Phi is a header phi, what is in Inv does not change in the loop.
struct Lin {
  PHINode *Phi = nullptr;
  int64_t Coef = 0;
  SmallVector<std::pair<Value *, int64_t>, 3> Inv;
  int64_t Lo = 0, Hi = 0;
  bool exact() const { return Lo == Hi; }
  bool sameBase(const Lin &O) const { return Phi == O.Phi && Coef == O.Coef && Inv == O.Inv; }
};

struct Slot { // a place in memory with a fixed address: a field of the header of a buffer
  Value *Base;
  int64_t Offset;
  Type *Ty;
  Align A;
  uint64_t Size;
  bool Written = false;
  Value *Ptr = nullptr;
  StoreInst *Back = nullptr;
};

struct Edge {
  WeakTrackingVH Test;
  bool Taken;     // the way is taken if the test has this value
  bool Cut;       // to a call. Otherwise out of the loop
  BasicBlock *In; // the copy
  int Index;      // of the block in the function before any change
};

class Prefix {
  Function &G;
  const DataLayout &DL;
  const TargetLibraryInfo &TLI;
  const Options &Opt;
  Report &R;
  LLVMContext &C;
  Type *I64;

  std::optional<AssumptionCache> AC;
  std::optional<DominatorTree> DT;
  std::optional<LoopInfo> LI;
  Loop *Fast = nullptr;
  BasicBlock *Chunk = nullptr, *Calc = nullptr, *Room = nullptr, *Look = nullptr, *Again = nullptr, *FastPH = nullptr, *Done = nullptr;
  PHINode *Turn = nullptr;
  SmallVector<Slot, 4> Slots;
  DenseMap<PHINode *, std::pair<int64_t, int64_t>> Steps;
  DenseMap<std::pair<Value *, unsigned>, std::optional<Lin>> Known; // what `linear` has found for one question, by value and depth
  DenseMap<Value *, Value *> Frozen;
  Value *K = nullptr;

public:
  Function *Out = nullptr;
  int Unprovable = -1; // the block of a cut that cannot be counted. Another attempt may leave it alone

  Prefix(Function &G, const TargetLibraryInfo &TLI, const Options &Opt, Report &R) : G(G), DL(G.getDataLayout()), TLI(TLI), Opt(Opt), R(R), C(G.getContext()), I64(Type::getInt64Ty(C)) {}

private:
  bool no(const Twine &Why) {
    std::string S = Why.str();
    if (!is_contained(R.Why, S))
      R.Why.push_back(S);
    return false;
  }

  // -- what a value is ---------------------------------------------------------------------------

  static bool small(int64_t V) { return V >= -MaxOffset && V <= MaxOffset; }

  std::optional<Lin> plus(const std::optional<Lin> &A, const std::optional<Lin> &B, int64_t Times) {
    if (!A || !B || (A->Phi && B->Phi))
      return std::nullopt;
    Lin S = *A;
    if (B->Phi)
      S.Phi = B->Phi, S.Coef = B->Coef * Times;
    for (auto &[V, N] : B->Inv) {
      auto *It = find_if(S.Inv, [&, X = V](auto &P) { return P.first == X; });
      if (It == S.Inv.end())
        S.Inv.push_back({V, N * Times});
      else if ((It->second += N * Times) == 0)
        S.Inv.erase(It);
    }
    S.Lo += Times > 0 ? B->Lo * Times : B->Hi * Times;
    S.Hi += Times > 0 ? B->Hi * Times : B->Lo * Times;
    return sane(S);
  }

  static std::optional<Lin> sane(const Lin &S) {
    if (!small(S.Lo) || !small(S.Hi) || !small(S.Coef) || any_of(S.Inv, [](auto &P) { return !small(P.second); }) || S.Inv.size() > 4)
      return std::nullopt;
    return S;
  }

  static std::optional<Lin> number(int64_t V) {
    Lin S;
    S.Lo = S.Hi = V;
    return sane(S);
  }

  static std::optional<Lin> hull(const std::optional<Lin> &A, const std::optional<Lin> &B) {
    if (!A || !B || !A->sameBase(*B))
      return std::nullopt;
    Lin S = *A;
    S.Lo = std::min(A->Lo, B->Lo);
    S.Hi = std::max(A->Hi, B->Hi);
    return S;
  }

  // Everything here holds modulo 2^width, whatever flags the instructions carry.
  std::optional<Lin> linear(Value *V, unsigned Depth = 0) {
    if (Depth > 24 || (!V->getType()->isPointerTy() && !V->getType()->isIntegerTy()))
      return std::nullopt;
    if (!isa<Instruction>(V))
      return form(V, Depth);
    if (!Depth) // Steps may have changed since the last question
      Known.clear();
    if (auto It = Known.find({V, Depth}); It != Known.end()) // sums of sums of the same values: 2^24 ways otherwise
      return It->second;
    std::optional<Lin> R = form(V, Depth);
    Known[{V, Depth}] = R;
    return R;
  }
  std::optional<Lin> form(Value *V, unsigned Depth) {
    if (auto *N = dyn_cast<ConstantInt>(V))
      return N->getValue().getSignificantBits() <= 32 ? number(N->getSExtValue()) : invariant(V);
    if (Fast->isLoopInvariant(V)) {
      if (V->getType()->isPointerTy()) { // so that ptr + 8 and ptr are seen to be related
        APInt Off(DL.getIndexTypeSizeInBits(V->getType()), 0);
        Value *B = V->stripAndAccumulateConstantOffsets(DL, Off, /*AllowNonInbounds=*/true);
        if (Off.getSignificantBits() <= 32 && B->getType() == V->getType() && dominatesGuard(B))
          return plus(invariant(B), number(Off.getSExtValue()), 1);
      }
      return invariant(V);
    }
    auto *I = cast<Instruction>(V);
    auto At = [&](unsigned N) { return linear(I->getOperand(N), Depth + 1); };
    if (auto *P = dyn_cast<PHINode>(I)) {
      if (P->getParent() == Fast->getHeader()) {
        if (auto It = Steps.find(P); It != Steps.end() && It->second == std::make_pair(int64_t(0), int64_t(0)))
          return invariant(P->getIncomingValueForBlock(FastPH));
        Lin S;
        S.Phi = P;
        S.Coef = 1;
        return S;
      }
      std::optional<Lin> S = linear(P->getIncomingValue(0), Depth + 1);
      for (unsigned N = 1; S && N < P->getNumIncomingValues(); ++N)
        S = hull(S, linear(P->getIncomingValue(N), Depth + 1));
      return S;
    }
    if (auto *GEP = dyn_cast<GEPOperator>(I)) {
      const unsigned Bits = DL.getIndexTypeSizeInBits(GEP->getType());
      SmallMapVector<Value *, APInt, 4> Var;
      APInt Off(Bits, 0);
      if (GEP->getType()->isVectorTy() || !GEP->collectOffset(DL, Bits, Var, Off) || Off.getSignificantBits() > 32)
        return std::nullopt;
      std::optional<Lin> S = plus(linear(GEP->getPointerOperand(), Depth + 1), number(Off.getSExtValue()), 1);
      for (auto &[X, Scale] : Var)
        if (X->getType()->getIntegerBitWidth() != Bits || Scale.getSignificantBits() > 32)
          return std::nullopt;
        else
          S = plus(S, linear(X, Depth + 1), Scale.getSExtValue());
      return S;
    }
    switch (I->getOpcode()) {
    case Instruction::Add: return plus(At(0), At(1), 1);
    case Instruction::Sub: return plus(At(0), At(1), -1);
    case Instruction::Or: return cast<PossiblyDisjointInst>(I)->isDisjoint() ? plus(At(0), At(1), 1) : std::nullopt;
    case Instruction::PtrToInt: return I->getType()->isIntegerTy(DL.getPointerSizeInBits()) ? At(0) : std::nullopt;
    case Instruction::Mul:
      if (auto *N = dyn_cast<ConstantInt>(I->getOperand(1)); N && N->getValue().getSignificantBits() <= 32 && small(N->getSExtValue()) && N->getSExtValue())
        return plus(number(0), At(0), N->getSExtValue());
      return std::nullopt;
    case Instruction::Shl:
      if (auto *N = dyn_cast<ConstantInt>(I->getOperand(1)); N && N->getValue().ult(16))
        return plus(number(0), At(0), int64_t(1) << N->getZExtValue());
      return std::nullopt;
    case Instruction::ZExt: { // of a bit: push if something holds, without a branch
      Lin S;
      S.Hi = 1;
      return I->getOperand(0)->getType()->isIntegerTy(1) ? std::optional<Lin>(S) : std::nullopt;
    }
    case Instruction::Select: return hull(At(1), At(2));
    default: return std::nullopt;
    }
  }

  std::optional<Lin> invariant(Value *V) {
    Lin S;
    S.Inv.push_back({V, 1});
    return S;
  }

  bool dominatesGuard(const Value *V) const {
    auto *I = dyn_cast<Instruction>(V);
    return !I || DT->dominates(I, Look->getTerminator());
  }

  // How far a header phi moves in one turn. Not there if nobody knows.
  void steps() {
    Steps.clear();
    BasicBlock *Latch = Fast->getLoopLatch();
    for (bool More = true; More;) {
      More = false;
      for (PHINode &P : Fast->getHeader()->phis()) {
        if (Steps.count(&P) || !(P.getType()->isIntegerTy() || P.getType()->isPointerTy()))
          continue;
        std::optional<Lin> S = linear(P.getIncomingValueForBlock(Latch));
        if (S && S->Phi == &P && S->Coef == 1 && S->Inv.empty()) {
          Steps[&P] = {S->Lo, S->Hi};
          More = true;
        } else if (S && !S->Phi && S->exact() && S->Lo == 0 && S->Inv.size() == 1 && S->Inv[0].second == 1 && S->Inv[0].first == P.getIncomingValueForBlock(FastPH)) {
          Steps[&P] = {0, 0}; // through another phi that does not change
          More = true;
        }
      }
    }
  }

  // Step of a linear value: lowest and highest.
  std::optional<std::pair<int64_t, int64_t>> step(const Lin &S) {
    if (!S.Phi)
      return std::make_pair(int64_t(0), int64_t(0));
    auto It = Steps.find(S.Phi);
    if (It == Steps.end())
      return std::nullopt;
    int64_t A = It->second.first * S.Coef, B = It->second.second * S.Coef;
    return std::make_pair(std::min(A, B), std::max(A, B));
  }

  // -- values in front of the copy ------------------------------------------------------------------

  // The guard and the copy have to see the same value. An undefined one could be another one at every look.
  // Values needed only after the raw length check are frozen in `Calc` (or `Room`/`Look`), never ahead of `Chunk`.
  Value *fixed(Value *V, BasicBlock *At = nullptr) {
    if (isa<Constant>(V) && isGuaranteedNotToBeUndefOrPoison(V))
      return V;
    if (auto It = Frozen.find(V); It != Frozen.end()) {
      if (At == Chunk)
        if (auto *FI = dyn_cast<Instruction>(It->second); FI && FI->getParent() == Calc)
          FI->moveBefore(Chunk->getFirstInsertionPt());
      return It->second;
    }
    auto *P = dyn_cast<PHINode>(V);
    if (!(P && P->getParent() == Chunk) && isGuaranteedNotToBeUndefOrPoison(V, &*AC, Chunk->getTerminator(), &*DT)) // the phis are not complete yet
      return V;
    auto *D = dyn_cast<Instruction>(V);
    BasicBlock *Where = D && (D->getParent() == Room || D->getParent() == Look) ? D->getParent() : (At == Chunk ? Chunk : Calc);
    IRBuilder<> B(Where, D && D->getParent() == Where && !isa<PHINode>(D) ? std::next(D->getIterator()) : Where->getFirstInsertionPt());
    return Frozen[V] = B.CreateFreeze(V, "evis.fixed");
  }

  static bool inRoom(const Value *V, const BasicBlock *Room) {
    auto *I = dyn_cast<Instruction>(V);
    return I && I->getParent() == Room;
  }
  bool needs(const Lin &S, const BasicBlock *Where) { return any_of(S.Inv, [&](auto &P) { return inRoom(P.first, Where); }) || (S.Phi && inRoom(S.Phi->getIncomingValueForBlock(FastPH), Where)); }

  // The value of S with this offset after `After` turns (0 if null), as a number of this width.
  Value *value(IRBuilder<> &B, const Lin &S, int64_t Offset, unsigned Width, Value *After = nullptr, int64_t Step = 0, BasicBlock *FreezeAt = nullptr) {
    Type *T = B.getIntNTy(Width);
    Value *Sum = nullptr;
    auto Term = [&](Value *V, int64_t Times) {
      if (V->getType()->isPointerTy())
        V = B.CreatePtrToInt(V, T);
      if (Times != 1)
        V = B.CreateMul(V, ConstantInt::get(T, uint64_t(Times), /*IsSigned=*/true));
      Sum = Sum ? B.CreateAdd(Sum, V) : V;
    };
    if (S.Phi)
      Term(fixed(S.Phi->getIncomingValueForBlock(FastPH), FreezeAt), S.Coef);
    for (auto &[V, N] : S.Inv)
      Term(fixed(V, FreezeAt), N);
    if (After && Step)
      Term(B.CreateZExtOrTrunc(After, T), Step);
    if (Offset || !Sum)
      Term(ConstantInt::get(T, uint64_t(Offset), /*IsSigned=*/true), 1);
    return Sum;
  }

  // Raw-length bound recorded for a `!Late` counted exit so `Chunk` can reject short runs with a single sub+cmp+jb
  // BEFORE `Calc` runs `usub_sat`, `xor`, `lshr`/`udiv`, `umin`, or `Room` loads buffer headers.
  struct RawBound {
    Lin X, Y;
    unsigned Width;
    int64_t M;
    bool Up, Signed;
  };

  Value *rawLengthTest(IRBuilder<> &B, const RawBound &RB) {
    const unsigned __int128 Need128 = static_cast<unsigned __int128>(Opt.Min) * static_cast<unsigned __int128>(uint64_t(RB.M));
    if (Need128 >> RB.Width)
      return nullptr;
    const uint64_t Need = uint64_t(Need128);
    // Exact unsigned bound with matching-sign offset: fold `X.Lo` into the immediate threshold so `Limit - Base >= Need + |Lo|`
    // needs only sub + cmp (no extra lea). If `Base + Lo` wraps around 2^Width, conservatively falls back to `Again` (the original loop).
    if (!RB.Signed && RB.X.exact() && RB.Up && RB.X.Lo >= 0) {
      const unsigned __int128 Total = Need128 + static_cast<unsigned __int128>(uint64_t(RB.X.Lo));
      if (!(Total >> RB.Width)) {
        Value *Base = value(B, RB.X, 0, RB.Width, nullptr, 0, Chunk);
        Value *Limit = value(B, RB.Y, RB.Y.Lo, RB.Width, nullptr, 0, Chunk);
        return B.CreateICmpUGE(B.CreateSub(Limit, Base), ConstantInt::get(Limit->getType(), uint64_t(Total)));
      }
    }
    if (!RB.Signed && RB.X.exact() && !RB.Up && RB.X.Lo <= 0) {
      const unsigned __int128 Total = Need128 + static_cast<unsigned __int128>(uint64_t(-RB.X.Lo));
      if (!(Total >> RB.Width)) {
        Value *Base = value(B, RB.X, 0, RB.Width, nullptr, 0, Chunk);
        Value *Limit = value(B, RB.Y, RB.Y.Lo, RB.Width, nullptr, 0, Chunk);
        return B.CreateICmpUGE(B.CreateSub(Base, Limit), ConstantInt::get(Limit->getType(), uint64_t(Total)));
      }
    }
    // General `!Late` bound (including signed: `(Limit ^ Top) - (Bound ^ Top) == Limit - Bound` mod 2^W).
    Value *Bound = value(B, RB.X, RB.Up ? RB.X.Hi : RB.X.Lo, RB.Width, nullptr, 0, Chunk);
    Value *Limit = value(B, RB.Y, RB.Y.Lo, RB.Width, nullptr, 0, Chunk);
    Value *Diff = RB.Up ? B.CreateSub(Limit, Bound) : B.CreateSub(Bound, Limit);
    return B.CreateICmpUGE(Diff, ConstantInt::get(Diff->getType(), Need));
  }

  // -- Forms: how many turns certainly do not take a way. This is what proofs.py is about ------------------
  //
  // The tested value X starts as A and moves by at most m per turn towards Y, which does not change. With D = usub.sat(Y, A) going up and
  // usub.sat(A, Y) going down, the first D / m turns see X < Y (X > Y): neither equal nor beyond, and nothing wraps around. If the step or
  // the offset is not one number, A is the end nearer to Y, and the other end must not be on the other side of zero.
  // Signed numbers are compared as unsigned ones with the top bit flipped.

  bool forms(Value *T, bool Taken, bool Cut, SmallVectorImpl<std::pair<Value *, bool>> &Turns, SmallVectorImpl<RawBound> &Raw, unsigned Depth = 0) {
    if (auto *N = dyn_cast<ConstantInt>(T))
      return N->isOne() != Taken || no("a way that is always taken");
    Value *P, *Q;
    if (Depth < 4 && match(T, m_Not(m_Value(P))))
      return forms(P, !Taken, Cut, Turns, Raw, Depth + 1);
    const bool Or = match(T, m_LogicalOr(m_Value(P), m_Value(Q)));
    if (Depth < 4 && (Or || match(T, m_LogicalAnd(m_Value(P), m_Value(Q))))) {
      if (Or == Taken) // both parts have to stay false (true)
        return forms(P, Taken, Cut, Turns, Raw, Depth + 1) && forms(Q, Taken, Cut, Turns, Raw, Depth + 1);
      const size_t Kept = R.Why.size(), RawKept = Raw.size();
      if (forms(P, Taken, Cut, Turns, Raw, Depth + 1)) {
        R.Why.resize(Kept);
        return true;
      }
      Raw.resize(RawKept);
      if (forms(Q, Taken, Cut, Turns, Raw, Depth + 1)) { // one is enough
        R.Why.resize(Kept);
        return true;
      }
      Raw.resize(RawKept);
      return false;
    }
    auto *I = dyn_cast<ICmpInst>(T);
    if (!I)
      return no(Cut ? "the test in front of the call is not a comparison" : "a way out that depends on the data");
    Value *L = I->getOperand(0), *H = I->getOperand(1);
    CmpInst::Predicate Pred = Taken ? I->getPredicate() : I->getInversePredicate();
    std::optional<Lin> X = linear(L), Y = linear(H);
    if (!X || !Y || (X->Phi && Y->Phi))
      return no(Cut ? "the test in front of the call is not about a count" : "a way out that depends on the data");
    if (!X->Phi && Y->Phi)
      std::swap(X, Y), Pred = CmpInst::getSwappedPredicate(Pred);
    const unsigned Width = L->getType()->isPointerTy() ? DL.getPointerSizeInBits() : L->getType()->getIntegerBitWidth();
    if (Width != 8 && Width != 16 && Width != 32 && Width != 64)
      return no("a count of an odd width");
    if (needs(*X, Look) || needs(*Y, Look))
      return no("a limit that is only known when it is too late");
    const bool Late = needs(*X, Room) || needs(*Y, Room);
    IRBuilder<> B((Late ? Room : Calc)->getTerminator());
    if (!X->Phi && X->exact() && Y->exact()) { // the same answer in every turn
      Value *Now = B.CreateICmp(Pred, value(B, *X, X->Lo, Width), value(B, *Y, Y->Lo, Width));
      Turns.push_back({B.CreateSelect(Now, B.getInt64(0), B.getInt64(MaxTurns)), Late});
      R.Forms.push_back(json::Object{{"form", "same"}, {"cut", Cut}, {"width", Width}});
      return true;
    }
    auto S = step(*X);
    if (!S || !X->Phi)
      return no(Cut ? "the length does not grow by a known number" : "a way out that depends on the data");
    if (!Y->exact())
      return no("the limit is not one number");
    const bool Up = S->first >= 0 && S->second > 0, Down = S->second <= 0 && S->first < 0;
    if (!Up && !Down)
      return no("a count that goes both ways");
    const bool Signed = CmpInst::isSigned(Pred);
    const bool Fits = Pred == CmpInst::ICMP_EQ || (Up && (Pred == CmpInst::ICMP_UGE || Pred == CmpInst::ICMP_UGT || Pred == CmpInst::ICMP_SGE || Pred == CmpInst::ICMP_SGT)) ||
                      (Down && (Pred == CmpInst::ICMP_ULE || Pred == CmpInst::ICMP_ULT || Pred == CmpInst::ICMP_SLE || Pred == CmpInst::ICMP_SLT));
    if (!Fits)
      return no(Cut ? "the call happens until a limit is reached, not from then on" : "a way out that is open from the start");
    const int64_t M = Up ? S->second : -S->first;
    const bool Exact = S->first == S->second && X->exact();
    if (M > MaxStep || X->Hi - X->Lo > MaxSpan || (Width < 64 && ((uint64_t(M) | uint64_t(X->Hi - X->Lo)) >> Width))) // or do not fit into the number
      return no("a count with steps that are too large");
    if (!Late)
      Raw.push_back({*X, *Y, Width, M, Up, Signed});
    Value *Lo = value(B, *X, X->Lo, Width), *Hi = X->exact() ? Lo : value(B, *X, X->Hi, Width), *Limit = value(B, *Y, Y->Lo, Width);
    if (Signed) {
      Constant *Top = ConstantInt::get(Limit->getType(), APInt::getSignMask(Width));
      const bool One = Lo == Hi;
      Lo = B.CreateXor(Lo, Top);
      Hi = One ? Lo : B.CreateXor(Hi, Top);
      Limit = B.CreateXor(Limit, Top);
    }
    Value *D = Up ? B.CreateBinaryIntrinsic(Intrinsic::usub_sat, Limit, Hi) : B.CreateBinaryIntrinsic(Intrinsic::usub_sat, Lo, Limit);
    if (Lo != Hi)
      D = B.CreateSelect(B.CreateICmpULE(Lo, Hi), D, ConstantInt::get(D->getType(), 0));
    if (M > 1)
      D = isPowerOf2_64(uint64_t(M)) ? B.CreateLShr(D, Log2_64(uint64_t(M))) : B.CreateUDiv(D, ConstantInt::get(D->getType(), uint64_t(M)));
    Turns.push_back({B.CreateZExt(D, I64), Late});
    R.Forms.push_back(json::Object{{"form", Up ? "up" : "down"}, {"test", ICmpInst::getPredicateName(Pred).str()}, {"cut", Cut}, {"width", Width}, {"m", M}, {"exact", Exact}, {"span", X->Hi - X->Lo}});
    return true;
  }

  // -- memory ---------------------------------------------------------------------------------------------

  // Is this instruction of the header reached in every turn that starts?
  bool first(const Instruction *I) const {
    if (I->getParent() != Fast->getHeader())
      return false;
    for (const Instruction &X : *I->getParent()) {
      if (&X == I)
        return true;
      if (!isGuaranteedToTransferExecutionToSuccessor(&X))
        return false;
    }
    return false;
  }

  // Is this read reached in every turn of the copy? Then it may be done in `look` already, where it is certain that there will be a turn.
  // But only if nothing is written before it: if that hits the header, the old loop could take another way in the middle of the turn.
  bool every(const Instruction *I) const {
    if (!DT->dominates(I->getParent(), Fast->getLoopLatch()))
      return false;
    for (const BasicBlock *B : Fast->blocks())
      for (const Instruction &X : *B)
        if (!isGuaranteedToTransferExecutionToSuccessor(&X) || (isa<StoreInst>(X) && !DT->dominates(I, &X)))
          return false;
    return true;
  }

  // Fields of the header go into registers: read once in front of the copy, written once after it. memory() makes sure that nobody else looks.
  bool promote() {
    for (unsigned Round = 0; Round < 3; ++Round) { // a header may be found through another one
      MapVector<std::pair<Value *, int64_t>, SmallVector<Instruction *, 4>> Fields;
      for (BasicBlock *B : Fast->blocks())
        for (Instruction &I : *B) {
          Value *P = getLoadStorePointerOperand(&I);
          if (!P)
            continue;
          APInt Off(DL.getIndexTypeSizeInBits(P->getType()), 0);
          Value *Base = P->stripAndAccumulateConstantOffsets(DL, Off, /*AllowNonInbounds=*/true);
          auto *GV = dyn_cast<GlobalVariable>(getUnderlyingObject(Base));
          if (Base->getType() == P->getType() && Fast->isLoopInvariant(Base) && dominatesGuard(Base) && Off.getSignificantBits() <= 32 && !(GV && GV->isConstant()))
            Fields[{Base, Off.getSExtValue()}].push_back(&I);
        }
      if (Fields.empty())
        return true;
      SmallVector<AllocaInst *, 4> Cells;
      BasicBlock *Latch = Fast->getLoopLatch();
      for (auto &[Key, Uses] : Fields) {
        Slot S{Key.first, Key.second, getLoadStoreType(Uses[0]), getLoadStoreAlignment(Uses[0]), 0};
        const LoadInst *Sure = nullptr, *Later = nullptr;
        bool Always = false, Read = false;
        for (Instruction *I : Uses) {
          if (getLoadStoreType(I) != S.Ty)
            return no("a field of the header is used with two types");
          S.A = std::min(S.A, getLoadStoreAlignment(I));
          S.Written |= isa<StoreInst>(I);
          Read |= isa<LoadInst>(I);
          Always |= isa<StoreInst>(I) && DT->dominates(I->getParent(), Latch);
          if (first(I) && isa<LoadInst>(I) && !Sure)
            Sure = cast<LoadInst>(I);
          if (isa<LoadInst>(I) && !Later && every(I))
            Later = cast<LoadInst>(I);
        }
        TypeSize Size = DL.getTypeStoreSize(S.Ty);
        if (Size.isScalable() || Size.isZero() || Size.getFixedValue() > 64 || !S.Ty->isSingleValueType())
          return no("a field of the header that is not a plain value");
        S.Size = Size.getFixedValue();
        for (const Slot &O : Slots)
          if (O.Base == S.Base && O.Offset < S.Offset + int64_t(S.Size) && S.Offset < O.Offset + int64_t(O.Size))
            return no("fields of the header that overlap");
        auto *Def = dyn_cast<Instruction>(S.Base);
        BasicBlock *At = Def && Def->getParent() == Look ? Look : Room;
        IRBuilder<> B(At->getTerminator());
        S.Ptr = S.Offset ? B.CreateGEP(B.getInt8Ty(), S.Base, B.getInt64(uint64_t(S.Offset)), "evis.field") : S.Base;
        const bool Blind = Always && !Read; // every turn writes it and none reads it, so what is there now does not matter
        if (!Blind && !Sure && !isDereferenceableAndAlignedPointer(S.Ptr, S.Ty, S.A, SimplifyQuery(DL, &TLI, &*DT, &*AC, At->getTerminator()))) {
          if (!Later)
            return no("a header that may not be there to read");
          Sure = Later, At = Look;
          B.SetInsertPoint(Look->getTerminator());
        }
        // The copy writes the field back at its end, whatever its turns did. If the program might not have written it, then another thread may have done so
        // in the meantime, or the page may be read-only. Neither can be with an object of this function that is writable and whose address nobody else ever
        // gets. LICM asks for the same.
        if (S.Written && !Always) {
          bool OnlyKnown = false;
          const Value *O = getUnderlyingObject(S.Base);
          if (!isIdentifiedFunctionLocal(O) || !isWritableObject(O, OnlyKnown) || PointerMayBeCaptured(O, /*ReturnCaptures=*/false) ||
              !isDereferenceableAndAlignedPointer(S.Ptr, S.Ty, S.A, SimplifyQuery(DL, &TLI, &*DT, &*AC, At->getTerminator())))
            return no("a header that a turn may leave alone, and somebody else may see it or it may not be there to write");
        }
        Value *V = PoisonValue::get(S.Ty);
        if (!Blind) {
          LoadInst *Init = B.CreateAlignedLoad(S.Ty, S.Ptr, S.A, "evis.header");
          if (Sure)
            Init->copyMetadata(*Sure, {LLVMContext::MD_range, LLVMContext::MD_nonnull, LLVMContext::MD_noundef, LLVMContext::MD_align});
          V = Init;
          if (!isGuaranteedNotToBeUndefOrPoison(Init, &*AC, At->getTerminator(), &*DT))
            V = B.CreateFreeze(Init, "evis.header.fixed");
        }
        IRBuilder<> E(&G.getEntryBlock(), G.getEntryBlock().getFirstInsertionPt());
        AllocaInst *Cell = E.CreateAlloca(S.Ty, nullptr, "evis.cell");
        IRBuilder<>(FastPH->getTerminator()).CreateStore(V, Cell);
        for (Instruction *I : Uses)
          I->setOperand(isa<StoreInst>(I) ? unsigned(StoreInst::getPointerOperandIndex()) : unsigned(LoadInst::getPointerOperandIndex()), Cell);
        if (S.Written) {
          IRBuilder<> D(Done->getTerminator());
          S.Back = D.CreateAlignedStore(D.CreateLoad(S.Ty, Cell), S.Ptr, S.A);
        }
        Cells.push_back(Cell);
        Slots.push_back(S);
      }
      for (AllocaInst *A : Cells)
        if (!isAllocaPromotable(A))
          return no("a header that does not fit into registers");
      PromoteMemToReg(Cells, *DT, &*AC);
    }
    return true;
  }

  // Nothing in the copy may touch what is kept in registers. What LLVM cannot tell apart is compared in front of the copy, for all k turns.
  bool memory(SmallVectorImpl<Value *> &Checks) {
    BasicAAResult BAA(DL, G, TLI, *AC, &*DT);
    AAResults AA(TLI);
    AA.addAAResult(BAA);
    struct Range {
      Lin S;
      Value *Base; // of the header that it must not touch, and which bytes of that are used
      int64_t From, To;
    };
    SmallVector<Range, 8> Ranges; // Hi includes the size
    for (BasicBlock *B : Fast->blocks())
      for (Instruction &I : *B) {
        Value *P = getLoadStorePointerOperand(&I);
        if (!P)
          continue;
        TypeSize Size = DL.getTypeStoreSize(getLoadStoreType(&I));
        if (Size.isScalable())
          return no("vectors of unknown length");
        for (const Slot &S : Slots) {
          if (!isa<StoreInst>(I) && !S.Written)
            continue;
          // No tags: scopes that are declared in a loop say something about one turn only, and this is about all of them.
          if (AA.isNoAlias(MemoryLocation(P, LocationSize::precise(Size)), MemoryLocation(S.Ptr, LocationSize::precise(S.Size))))
            continue;
          std::optional<Lin> X = linear(P);
          auto Move = X ? step(*X) : std::nullopt;
          if (!Move || (Move->first < 0 && Move->second > 0) || std::max(-Move->first, Move->second) > MaxStride)
            return no(isa<StoreInst>(I) ? "a write to a place that nobody knows, and it could be the header" : "a read from a place that nobody knows, and it could be the header");
          X->Hi += int64_t(Size.getFixedValue());
          const int64_t From = S.Offset, To = S.Offset + int64_t(S.Size);
          auto *It = find_if(Ranges, [&](const Range &R) { return R.Base == S.Base && R.S.sameBase(*X) && std::max(R.To, To) - std::min(R.From, From) <= 64; });
          if (It == Ranges.end())
            Ranges.push_back({*X, S.Base, From, To});
          else
            It->S.Lo = std::min(It->S.Lo, X->Lo), It->S.Hi = std::max(It->S.Hi, X->Hi), It->From = std::min(It->From, From), It->To = std::max(It->To, To);
        }
      }
    IRBuilder<> B(Look->getTerminator());
    auto Apart = [&](Value *P, Value *N, Value *Q, Value *M) {
      Checks.push_back(B.CreateICmpUGE(B.CreateSub(Q, P), N));
      Checks.push_back(B.CreateICmpUGE(B.CreateSub(P, Q), M));
      ++R.Checks;
    };
    for (Range &X : Ranges) {
      auto [Low, High] = *step(X.S);
      const int64_t M = std::max(-Low, High);
      Value *Way = B.CreateMul(B.CreateSub(K, B.getInt64(1)), B.getInt64(uint64_t(M)));
      R.Ranges.push_back(json::Object{{"way", Low < 0 ? "down" : "up"}, {"stride", M}, {"span", X.S.Hi - X.S.Lo}});
      Value *Start = value(B, X.S, X.S.Lo, 64);
      if (Low < 0)
        Start = B.CreateSub(Start, Way);
      Value *Head = B.CreatePtrToInt(X.Base, I64);
      if (X.From)
        Head = B.CreateAdd(Head, B.getInt64(uint64_t(X.From)));
      Apart(Start, B.CreateAdd(Way, B.getInt64(uint64_t(X.S.Hi - X.S.Lo))), Head, B.getInt64(uint64_t(X.To - X.From)));
    }
    for (size_t I = 0; I < Slots.size(); ++I)
      for (size_t J = 0; J < I; ++J) {
        const Slot &S = Slots[I], &O = Slots[J];
        if (S.Base == O.Base || (!S.Written && !O.Written) || AA.isNoAlias(MemoryLocation(S.Ptr, LocationSize::precise(S.Size)), MemoryLocation(O.Ptr, LocationSize::precise(O.Size))))
          continue;
        Apart(B.CreatePtrToInt(S.Ptr, I64), B.getInt64(S.Size), B.CreatePtrToInt(O.Ptr, I64), B.getInt64(O.Size));
      }
    return R.Checks <= MaxChecks || no("too many overlap tests");
  }

  // -- after k turns -----------------------------------------------------------------------------------------

  // What V, a value at the end of a turn, is at the end of turn number k. Null if it has to come out of the copy.
  Value *after(IRBuilder<> &B, Value *V) {
    if (!isa<Instruction>(V) || !Fast->contains(cast<Instruction>(V)))
      return Frozen.count(V) ? Frozen[V] : V;
    std::optional<Lin> S = linear(V);
    auto Move = S ? step(*S) : std::nullopt;
    if (!Move || !S->exact() || Move->first != Move->second)
      return nullptr;
    Value *Turns = B.CreateSub(K, B.getInt64(1));
    if (!V->getType()->isPointerTy())
      return value(B, *S, S->Lo, V->getType()->getIntegerBitWidth(), Turns, Move->first);
    Lin Rest = *S;
    Value *Base = nullptr; // one pointer, the rest are numbers
    unsigned Pointers = 0;
    if (S->Phi && S->Phi->getType()->isPointerTy())
      ++Pointers, Base = S->Coef == 1 ? S->Phi->getIncomingValueForBlock(FastPH) : nullptr, Rest.Phi = nullptr;
    for (auto &[X, N] : S->Inv)
      if (X->getType()->isPointerTy())
        ++Pointers, Base = N == 1 ? X : nullptr;
    if (Pointers != 1 || !Base)
      return nullptr;
    erase_if(Rest.Inv, [](auto &P) { return P.first->getType()->isPointerTy(); });
    return B.CreateGEP(B.getInt8Ty(), fixed(Base), value(B, Rest, Rest.Lo, 64, Turns, Move->first));
  }

  // -- the way back to `chunk` after a growth --------------------------------------------------------------------
  // The rest of such a turn runs in a copy, so that the old loop does not have to remember that it grew.

  void again(const SmallPtrSetImpl<BasicBlock *> &InLoop, BasicBlock *Header, BasicBlock *Latch, ArrayRef<Way> Cuts, ArrayRef<std::pair<PHINode *, PHINode *>> Phis) {
    SetVector<BasicBlock *> Rest;
    for (auto &[B, I] : Cuts)
      Rest.insert(B->getTerminator()->getSuccessor(I));
    for (size_t I = 0; I < Rest.size(); ++I)
      for (BasicBlock *S : successors(Rest[I]))
        if (S != Header && InLoop.count(S))
          Rest.insert(S);
    ValueToValueMapTy Map;
    SmallVector<BasicBlock *, 16> Copies;
    for (BasicBlock *B : Rest) {
      BasicBlock *N = CloneBasicBlock(B, Map, ".grown", &G);
      Map[B] = N;
      Copies.push_back(N);
    }
    SmallPtrSet<BasicBlock *, 16> IsCopy(Copies.begin(), Copies.end());
    // phis: from the copies of the blocks before, and from the old loop where it turns to the call
    for (BasicBlock *B : Rest)
      for (PHINode &P : B->phis()) {
        auto *N = cast<PHINode>(Map[&P]);
        for (unsigned I = N->getNumIncomingValues(); I--;)
          if (!Rest.contains(P.getIncomingBlock(I)))
            N->removeIncomingValue(I, /*DeletePHIIfEmpty=*/false);
      }
    remapInstructionsInBlocks(Copies, Map);
    for (BasicBlock *B : Rest)
      for (PHINode &P : B->phis())
        for (auto &[From, I] : Cuts)
          if (From->getTerminator()->getSuccessor(I) == B)
            cast<PHINode>(Map[&P])->addIncoming(P.getIncomingValueForBlock(From), From);
    auto Of = [&](Value *V) -> Value * {
      Value *N = Map.lookup(V);
      return N ? N : V;
    };
    for (BasicBlock *B : Rest) { // ways out of the loop
      auto *N = cast<BasicBlock>(Map[B]);
      for (BasicBlock *S : successors(B)) // one entry per edge
        if (!InLoop.count(S))
          for (PHINode &P : S->phis())
            P.addIncoming(Of(P.getIncomingValueForBlock(B)), N);
    }
    if (Rest.contains(Latch)) {
      auto *N = cast<BasicBlock>(Map[Latch]);
      N->getTerminator()->replaceSuccessorWith(Header, Chunk);
      N->getTerminator()->setMetadata(LLVMContext::MD_loop, nullptr);
      for (auto &[Old, New] : Phis)
        New->addIncoming(Of(Old->getIncomingValueForBlock(Latch)), N);
    }
    for (auto &[From, I] : Cuts) {
      BasicBlock *To = From->getTerminator()->getSuccessor(I);
      To->removePredecessor(From, /*KeepOneInputPHIs=*/true);
      From->getTerminator()->setSuccessor(I, cast<BasicBlock>(Map[To]));
    }
    // With two calls in a turn, the copy of the second one is reached from the old loop too. Then a value has two origins.
    // Snapshot (B, D, N) before SSAUpdater inserts new PHINodes into blocks of Rest (which are not in Map).
    SmallVector<std::tuple<BasicBlock *, Instruction *, Instruction *>, 32> Cloned;
    for (BasicBlock *B : Rest)
      for (Instruction &D : *B)
        if (auto *N = dyn_cast_or_null<Instruction>(Map.lookup(&D)))
          Cloned.push_back({B, &D, N});
    for (auto &[B, D, N] : Cloned) {
      SSAUpdater SSA;
      bool Ready = false;
      for (Use &U : make_early_inc_range(N->uses())) {
        auto *I = cast<Instruction>(U.getUser());
        if (I->getParent() == N->getParent() && !isa<PHINode>(I))
          continue;
        if (auto *P = dyn_cast<PHINode>(I); P && P->getIncomingBlock(U) == N->getParent())
          continue;
        if (!Ready) {
          SSA.Initialize(D->getType(), D->getName());
          SSA.AddAvailableValue(B, D);
          SSA.AddAvailableValue(N->getParent(), N);
          Ready = true;
        }
        SSA.RewriteUse(U);
      }
    }
  }

  // Research D3, 3a. The copy becomes a function with registers of its own and a fixed place in a line of the cache. preserve_most keeps the general
  // registers but no vector register, so the Outliner takes it only if none of those is needed after the call (Outliner::hasLiveVectorOrFP).
  bool outline(ArrayRef<BasicBlock *> Blocks) {
    DT->recalculate(G);
    OutlineOptions How;
    How.Suffix = "evis.fast";
    How.PreserveMost = !Opt.OnlyC;
    const OutlineResult X = Outliner::extractRegion(G, Blocks, *DT, How);
    if (!X.Fn)
      return no(X.Why.empty() ? "LLVM cannot outline it" : X.Why);
    Out = X.Fn;
    R.Convention = X.UsedPreserveMost ? "preserve_most" : "c";
    return true;
  }

public:
  bool run(BasicBlock *Header, const SmallSet<int, 4> &Leave) {
    DenseMap<const BasicBlock *, int> Index;
    for (BasicBlock &B : G)
      Index.try_emplace(&B, int(Index.size()));
    auto IndexOf = [&](const BasicBlock *B) { auto It = Index.find(B); return It == Index.end() ? -1 : It->second; };
    AC.emplace(G);
    DT.emplace(G);
    LI.emplace(*DT);
    Loop *L = LI->getLoopFor(Header);
    if (!L || L->getHeader() != Header || !L->isInnermost())
      return no("not an innermost loop");
    simplifyLoop(L, &*DT, &*LI, nullptr, &*AC, nullptr, /*PreserveLCSSA=*/false);
    if (!L->isInnermost() || !L->getLoopPreheader() || !L->getLoopLatch() || !L->hasDedicatedExits() || !L->isSafeToClone())
      return no("a loop of an odd shape");
    formLCSSA(*L, *DT, &*LI, nullptr);
    Header = L->getHeader();
    BasicBlock *Latch = L->getLoopLatch();
    Ways W = ways(*L, [&](const BasicBlock *B) { return !Leave.count(IndexOf(B)); });
    for (std::string &S : W.Why)
      no(S);
    if (!W.Why.empty())
      return false;
    if (W.Cuts.empty())
      return no("no call behind a test");
    addStringMetadataToLoop(L, "llvm.loop.unroll.disable"); // the call kept LLVM from doing so
    SmallVector<BasicBlock *, 16> Blocks(L->blocks());
    SmallPtrSet<BasicBlock *, 16> InLoop(Blocks.begin(), Blocks.end());

    // the blocks in front: Chunk (raw length-first test) -> Calc (full early forms) -> Room (header loads & late forms) -> Look (overlap checks)
    BasicBlock *PH = L->getLoopPreheader();
    Chunk = SplitBlock(PH, PH->getTerminator(), &*DT, &*LI);
    Calc = SplitBlock(Chunk, Chunk->getTerminator(), &*DT, &*LI);
    Room = SplitBlock(Calc, Calc->getTerminator(), &*DT, &*LI);
    Look = SplitBlock(Room, Room->getTerminator(), &*DT, &*LI);
    Again = SplitBlock(Look, Look->getTerminator(), &*DT, &*LI);
    Chunk->setName("evis.chunk"), Calc->setName("evis.calc"), Room->setName("evis.room"), Look->setName("evis.look"), Again->setName("evis.again");
    FastPH = BasicBlock::Create(C, "evis.fast", &G, Again);
    Done = BasicBlock::Create(C, "evis.done", &G, Again);
    UncondBrInst::Create(Again, Done);
    SmallVector<std::pair<PHINode *, PHINode *>, 8> Phis; // of the old loop, and in Chunk
    SmallVector<PHINode *, 8> Merged;                       // in Again
    for (PHINode &P : Header->phis()) {
      auto *X = PHINode::Create(P.getType(), 2, P.getName() + ".chunk", Chunk->begin());
      auto *Y = PHINode::Create(P.getType(), 5, P.getName() + ".again", Again->begin());
      X->addIncoming(P.getIncomingValueForBlock(Again), PH);
      Y->addIncoming(X, Chunk);
      Y->addIncoming(X, Calc);
      Y->addIncoming(X, Room);
      Y->addIncoming(X, Look);
      P.setIncomingValueForBlock(Again, Y);
      Phis.push_back({&P, X});
      Merged.push_back(Y);
    }
    auto Later = [&](Type *T, BasicBlock *B) { return new FreezeInst(PoisonValue::get(T), "evis.later", B->getTerminator()->getIterator()); };
    Instruction *RawEnough = Later(Type::getInt1Ty(C), Chunk), *Enough = Later(Type::getInt1Ty(C), Calc), *Pays = Later(Type::getInt1Ty(C), Room), *Good = Later(Type::getInt1Ty(C), Look), *Turns = Later(I64, Look);
    ReplaceInstWithInst(Chunk->getTerminator(), CondBrInst::Create(RawEnough, Calc, Again));
    ReplaceInstWithInst(Calc->getTerminator(), CondBrInst::Create(Enough, Room, Again));
    ReplaceInstWithInst(Room->getTerminator(), CondBrInst::Create(Pays, Look, Again));
    ReplaceInstWithInst(Look->getTerminator(), CondBrInst::Create(Good, FastPH, Again));

    // the copy, without the blocks that call something
    ValueToValueMapTy Map;
    SmallVector<BasicBlock *, 16> Copy;
    for (BasicBlock *B : Blocks)
      if (!W.Doomed.count(B)) {
        BasicBlock *N = CloneBasicBlock(B, Map, ".fast", &G);
        Map[B] = N;
        Copy.push_back(N);
      }
    remapInstructionsInBlocks(Copy, Map);
    auto *FastHeader = cast<BasicBlock>(Map[Header]);
    BasicBlock *FastLatch = Map.count(Latch) ? cast<BasicBlock>(Map[Latch]) : nullptr;
    UncondBrInst::Create(FastHeader, FastPH);
    if (!FastLatch)
      return no("every turn ends behind a call");
    SmallPtrSet<BasicBlock *, 16> IsCopy(Copy.begin(), Copy.end());
    for (BasicBlock *B : Copy)
      for (PHINode &P : B->phis())
        for (unsigned I = P.getNumIncomingValues(); I--;)
          if (BasicBlock *From = P.getIncomingBlock(I); B == FastHeader && From == Again)
            P.setIncomingBlock(I, FastPH);
          else if (!IsCopy.count(From))
            P.removeIncomingValue(I, /*DeletePHIIfEmpty=*/false);
    for (auto &[P, X] : Phis)
      cast<PHINode>(Map[P])->setIncomingValueForBlock(FastPH, X);
    SmallVector<Edge, 8> Edges;
    for (bool Cut : {true, false})
      for (auto &[B, I] : Cut ? W.Cuts : W.Exits) {
        auto *From = cast<BasicBlock>(Map[B]);
        auto *Br = cast<CondBrInst>(From->getTerminator());
        Edges.push_back({Br->getCondition(), I == 0, Cut, From, IndexOf(B)});
        auto *New = UncondBrInst::Create(Br->getSuccessor(1 - I), Br->getIterator());
        New->setDebugLoc(Br->getDebugLoc());
        Br->eraseFromParent();
      }
    if (FastLatch->getTerminator()->getNumSuccessors() != 1)
      return no("a loop of an odd shape");
    Turn = PHINode::Create(I64, 2, "evis.turn", FastHeader->begin());
    {
      IRBuilder<> B(FastLatch->getTerminator());
      Value *Next = B.CreateNUWAdd(Turn, B.getInt64(1), "evis.next");
      B.CreateCondBr(B.CreateICmpEQ(Next, Turns), Done, FastHeader);
      FastLatch->getTerminator()->eraseFromParent();
      Turn->addIncoming(B.getInt64(0), FastPH);
      Turn->addIncoming(Next, FastLatch);
    }
    df_iterator_default_set<BasicBlock *, 16> Reached; // what only a call led to is of no use here
    for (BasicBlock *B : depth_first_ext(FastPH, Reached))
      (void)B;
    SmallVector<BasicBlock *, 8> Useless;
    for (BasicBlock *B : Copy)
      if (!Reached.count(B))
        Useless.push_back(B);
    erase_if(Edges, [&](const Edge &E) { return is_contained(Useless, E.In); });
    if (is_contained(Useless, FastLatch))
      return no("every turn ends behind a call");
    DeleteDeadBlocks(Useless);
    DT->recalculate(G);
    LI->releaseMemory();
    LI->analyze(*DT);
    Fast = LI->getLoopFor(FastHeader);
    if (!Fast || Fast->getHeader() != FastHeader || !Fast->isInnermost())
      return no("a loop of an odd shape");
    for (BasicBlock *B : Fast->blocks())
      R.Size += unsigned(B->size());
    if (R.Size > MaxLoop)
      return no("a loop that is too large");

    // how many turns
    if (!promote())
      return false;
    R.Slots = unsigned(Slots.size());
    steps();
    SmallVector<std::pair<Value *, bool>, 8> Counts;
    SmallVector<RawBound, 4> RawBounds;
    bool Fine = true;
    for (Edge &E : Edges) {
      const bool Known = E.Test && forms(E.Test, E.Taken, E.Cut, Counts, RawBounds);
      if (!Known && E.Cut && Unprovable < 0)
        Unprovable = E.Index;
      Fine &= Known;
    }
    IRBuilder<> B(Room->getTerminator()), Q(Calc->getTerminator()), RB(Chunk->getTerminator());
    auto Least = [&](IRBuilder<> &Where, Value *A, Value *X) { return A ? Where.CreateBinaryIntrinsic(Intrinsic::umin, A, X) : X; };
    Value *Early = nullptr;
    for (auto &[V, Late] : Counts)
      if (!Late)
        Early = Least(Q, Early, V);
    Value *UnclampedK = Early;
    for (auto &[V, Late] : Counts)
      if (Late)
        UnclampedK = Least(B, UnclampedK, V);
    UnclampedK = UnclampedK ? UnclampedK : B.getInt64(0);
    // Keep the 64-bit MaxTurns clamp in `Look` (behind Chunk/Calc/Room) whenever Opt.Min <= MaxTurns so short runs avoid
    // hoisting `movabs $MaxTurns` into the preheader, while still guaranteeing `K <= MaxTurns` before `memory(Checks)` and `Turns`.
    if (Opt.Min <= MaxTurns) {
      IRBuilder<> L0(&*Look->getFirstInsertionPt());
      K = Least(L0, L0.getInt64(MaxTurns), UnclampedK);
    } else {
      K = Least(B, B.getInt64(MaxTurns), UnclampedK);
    }
    Fine &= Fine && !Counts.empty();
    SmallVector<Value *, 8> Checks;
    if (Fine)
      Fine = memory(Checks);
    if (!Fine)
      return no(R.Why.empty() ? "nothing to count" : R.Why.front());
    Value *RawAll = nullptr;
    for (const RawBound &Bound : RawBounds)
      if (Value *Cond = rawLengthTest(RB, Bound))
        RawAll = RawAll ? RB.CreateAnd(RawAll, Cond) : Cond;
    RawEnough->replaceAllUsesWith(RawAll ? RawAll : RB.getTrue());
    Pays->replaceAllUsesWith(B.CreateICmpUGE(Opt.Min <= MaxTurns ? UnclampedK : K, B.getInt64(Opt.Min), "evis.pays"));
    IRBuilder<> A(Look->getTerminator());
    Value *All = A.getTrue();
    for (Value *V : Checks)
      All = A.CreateAnd(All, V);
    Good->replaceAllUsesWith(All);
    Enough->replaceAllUsesWith(Early ? Q.CreateICmpUGE(Early, Q.getInt64(Opt.Min)) : Q.getTrue());
    Turns->replaceAllUsesWith(K);
    for (Instruction *I : {Good, Pays, Enough, RawEnough, Turns})
      I->eraseFromParent();

    // the state after them
    IRBuilder<> D(&*Done->getFirstInsertionPt());
    if (Done->getTerminator() != &Done->front()) // in front of the stores
      D.SetInsertPoint(&Done->front());
    SmallPtrSet<Value *, 2> Outputs;
    auto State = [&](Value *V) {
      if (Value *X = after(D, V))
        return X;
      Outputs.insert(V);
      return V;
    };
    for (size_t I = 0; I < Phis.size(); ++I)
      Merged[I]->addIncoming(State(cast<PHINode>(Map[Phis[I].first])->getIncomingValueForBlock(FastLatch)), Done);
    for (Slot &S : Slots)
      if (S.Written)
        S.Back->setOperand(0, State(S.Back->getValueOperand()));
    R.Outputs = unsigned(Outputs.size());
    if (Outputs.size() > 1)
      return no("more than one result besides counts");
    SmallPtrSet<BasicBlock *, 16> Mine(Fast->blocks().begin(), Fast->blocks().end());
    Mine.insert(FastPH);
    for (auto &Pair : Frozen) {
      Value *Same = Pair.second;
      Pair.first->replaceUsesWithIf(Same, [&](const Use &U) { auto *I = dyn_cast<Instruction>(U.getUser()); return I && I != Same && Mine.count(I->getParent()); });
    }
    for (Edge &E : Edges)
      if (auto *I = dyn_cast_or_null<Instruction>(E.Test))
        RecursivelyDeleteTriviallyDeadInstructions(I);
    SmallVector<BasicBlock *, 16> Region{FastPH};
    append_range(Region, Fast->blocks());

    again(InLoop, Header, Latch, W.Cuts, Phis);
    removeUnreachableBlocks(G);
    return outline(Region);
  }
};

// ---------------------------------------------------------------------------------------------
// Functions

// The way runtime_bench.py writes a place: file and line, innermost first.
std::string leaf(const DILocation *D) {
  std::string S;
  for (; D; D = D->getInlinedAt()) {
    StringRef F = D->getFilename();
    if (size_t At = F.rfind('/'); At != StringRef::npos)
      F = F.substr(At + 1);
    S += (S.empty() ? "" : "<") + F.str() + ":" + std::to_string(D->getLine());
  }
  return S;
}

// Does a loop fill a buffer that a call makes larger when it is full? The form of the loop says so, never the name of a function:
//   1. the call does not happen in every turn,
//   2. the branch that decides about it compares a cursor with a capacity, and the capacity was loaded from an object,
//   3. the call gets this object and may write to it,
//   4. behind the call the address of the buffer comes from the object again, and nobody goes on with the old one: a phi of the header merges the two,
//      or who does not call loads it as well,
//   5. the loop goes on behind the call.
// The answer goes to the log, and a loop of this form is written down even if no test in front of the call can be counted. What may be changed is not
// decided here but by forms() and memory().
class Growth {
  const Loop &L;
  const DominatorTree &DT;
  const DataLayout &DL;
  using Values = SmallPtrSet<const Value *, 8>;

  // A place in an object: what its address was made from, and how many bytes further.
  struct Field {
    const Value *Base = nullptr;
    int64_t At = 0;
  };
  Field field(const Value *Ptr) const {
    Field F, One;
    F.Base = GetPointerBaseWithConstantOffset(Ptr, F.At, DL);
    if (!isa<PHINode>(F.Base))
      return F;
    for (const Value *X : copies(F.Base)) { // where several ways have computed the same address, LLVM may leave a phi of them
      if (isa<PHINode>(X))
        continue;
      Field Next;
      Next.Base = GetPointerBaseWithConstantOffset(X, Next.At, DL);
      if (One.Base && (One.Base != Next.Base || One.At != Next.At))
        return F;
      One = Next;
    }
    return One.Base ? Field{One.Base, One.At + F.At} : F;
  }

  // Everything that V may be a copy of.
  static Values copies(const Value *V) {
    Values Seen;
    SmallVector<const Value *, 8> Todo{V};
    while (!Todo.empty())
      if (const Value *X = Todo.pop_back_val(); Seen.insert(X).second)
        if (auto *P = dyn_cast<PHINode>(X))
          append_range(Todo, P->incoming_values());
    return Seen;
  }

  // What is added up in V.
  static void terms(const Value *V, SmallVectorImpl<const Value *> &Out, unsigned Depth = 0) {
    const Value *A, *B;
    if (Depth < 4 && (match(V, m_Add(m_Value(A), m_Value(B))) || match(V, m_Sub(m_Value(A), m_Value(B))))) {
      terms(A, Out, Depth + 1);
      terms(B, Out, Depth + 1);
    } else if (auto *G = dyn_cast<GEPOperator>(V); Depth < 4 && G && G->hasAllConstantIndices())
      terms(G->getPointerOperand(), Out, Depth + 1);
    else if (Depth < 4 && (isa<CastInst>(V) || isa<FreezeInst>(V)))
      terms(cast<Instruction>(V)->getOperand(0), Out, Depth + 1);
    else if (!isa<Constant>(V))
      Out.push_back(V);
  }

  // Of all branches with one way that leads to B and one that does not, the last one in front of it.
  const Value *decides(const BasicBlock *B) const {
    for (const DomTreeNode *N = DT.getNode(B)->getIDom(); N && L.contains(N->getBlock()); N = N->getIDom())
      if (auto *Br = dyn_cast<CondBrInst>(N->getBlock()->getTerminator()))
        if (DT.dominates(BasicBlockEdge(N->getBlock(), Br->getSuccessor(0)), B) != DT.dominates(BasicBlockEdge(N->getBlock(), Br->getSuccessor(1)), B))
          return Br->getCondition();
    return nullptr;
  }

  // Can To be reached from the end of From within the same turn?
  bool reaches(const BasicBlock *From, const BasicBlock *To) const {
    SmallPtrSet<const BasicBlock *, 16> Seen;
    SmallVector<const BasicBlock *, 8> Todo{From};
    while (!Todo.empty())
      for (const BasicBlock *S : successors(Todo.pop_back_val()))
        if (L.contains(S) && S != L.getHeader() && Seen.insert(S).second)
          Todo.push_back(S);
    return Seen.count(To) != 0;
  }
  bool behind(const Instruction &X, const CallBase &C) const { return X.getParent() == C.getParent() ? C.comesBefore(&X) : reaches(C.getParent(), X.getParent()); }
  bool always(const BasicBlock *B) const {
    SmallVector<BasicBlock *, 4> Latches;
    L.getLoopLatches(Latches);
    return all_of(Latches, [&](const BasicBlock *X) { return DT.dominates(B, X); });
  }

  // The accesses of the loop to the buffer at the address X, also through phis if asked for.
  SmallVector<const Instruction *, 4> accesses(const Value *X, bool Phis) const {
    SmallVector<const Instruction *, 4> Out;
    Values Seen;
    SmallVector<const Value *, 8> Todo{X};
    while (!Todo.empty()) {
      const Value *V = Todo.pop_back_val();
      if (!Seen.insert(V).second)
        continue;
      for (const User *U : V->users()) {
        auto *I = dyn_cast<Instruction>(U);
        if (!I || !L.contains(I))
          continue;
        if (auto *G = dyn_cast<GetElementPtrInst>(I); (G && G->getPointerOperand() == V) || (Phis && isa<PHINode>(I)))
          Todo.push_back(I);
        else if (getLoadStorePointerOperand(I) == V || isa<MemIntrinsic>(I))
          Out.push_back(I);
      }
    }
    return Out;
  }

  // Is this number moved by the loop itself? It may also stay in memory, next to the capacity.
  bool cursor(const Value *V, const Field &Capacity) const {
    const Values All = copies(V);
    auto Kept = [&](const Value *X) { // in a field that the loop writes
      auto *From = dyn_cast<LoadInst>(X);
      if (!From || !L.contains(From))
        return false;
      const Field F = field(From->getPointerOperand());
      return F.Base == Capacity.Base && F.At != Capacity.At && any_of(L.blocks(), [&](const BasicBlock *B) {
        return any_of(*B, [&](const Instruction &I) {
          auto *To = dyn_cast<StoreInst>(&I);
          const Field T = To ? field(To->getPointerOperand()) : Field();
          return To && T.Base == F.Base && T.At == F.At;
        });
      });
    };
    auto Last = [&](const Value *X) { return Kept(X) || (isa<PHINode>(X) && All.count(X)); }; // what it was a moment ago
    return any_of(All, [&](const Value *X) {
      auto *I = dyn_cast<Instruction>(X);
      return Kept(X) || (I && L.contains(I) && isa<BinaryOperator, GetElementPtrInst>(I) && any_of(I->operands(), [&](const Use &U) { return any_of(copies(U), Last); }));
    });
  }

  // The places that a number may have been loaded from.
  SmallVector<Field, 2> loaded(const Value *V) const {
    SmallVector<Field, 2> Out;
    for (const Value *X : copies(V))
      if (auto *I = dyn_cast<LoadInst>(X))
        Out.push_back(field(I->getPointerOperand()));
    return Out;
  }

  // Point 3: does the call get the object around this field, and may it write to it?
  bool gets(const CallBase &C, const Field &F) const {
    for (unsigned I = 0; I < C.arg_size(); ++I) {
      const Value *A = C.getArgOperand(I);
      if (!A->getType()->isPointerTy() || C.onlyReadsMemory(I))
        continue;
      const Field O = field(A);
      const uint64_t Size = C.getParamDereferenceableBytes(I); // 0: nobody says
      if (O.Base == F.Base && F.At >= O.At && (!Size || uint64_t(F.At - O.At) < Size))
        return true;
    }
    return false;
  }

  // Point 4
  bool fresh(const CallBase &C, const Field &Capacity) const {
    for (const BasicBlock *B : L.blocks())
      for (const Instruction &I : *B) {
        auto *X = dyn_cast<LoadInst>(&I);
        if (!X || !X->getType()->isPointerTy())
          continue;
        const Field F = field(X->getPointerOperand());
        if (F.Base != Capacity.Base || F.At == Capacity.At || !gets(C, F) || accesses(X, /*Phis=*/true).empty())
          continue;
        if (!behind(*X, C)) { // in front of the call: then the next turn has the new one, and what is left of this one must not use the old
          if (always(B) && none_of(accesses(X, /*Phis=*/false), [&](const Instruction *A) { return behind(*A, C); }))
            return true;
          continue;
        }
        if (!DT.dominates(C.getParent(), B)) // whoever does not call loads it as well
          return true;
        for (const PHINode &P : L.getHeader()->phis()) // the new one and the one that the turn began with
          if (const Values All = copies(&P); All.count(X) && any_of(L.blocks(), [&](const BasicBlock *From) { return is_contained(successors(From), L.getHeader()) && copies(P.getIncomingValueForBlock(From)).count(&P); }))
            return true;
      }
    return false;
  }

  bool grows(const CallBase &C) const {
    const BasicBlock *B = C.getParent(), *Next = B;
    if (auto *I = dyn_cast<InvokeInst>(&C))
      Next = I->getNormalDest();
    if (isa<IntrinsicInst, CallBrInst>(C) || always(B) || !L.contains(Next)) // 1 and 5
      return false;
    const Value *Test = decides(B);
    if (!Test)
      return false;
    SmallVector<const Value *, 4> Todo{Test};
    for (unsigned N = 0; N < Todo.size() && N < 16; ++N) {
      const Value *P, *Q;
      if (match(Todo[N], m_Not(m_Value(P)))) {
        Todo.push_back(P);
        continue;
      }
      if (match(Todo[N], m_LogicalOr(m_Value(P), m_Value(Q))) || match(Todo[N], m_LogicalAnd(m_Value(P), m_Value(Q)))) {
        append_values(Todo, P, Q);
        continue;
      }
      auto *Cmp = dyn_cast<ICmpInst>(Todo[N]);
      if (!Cmp)
        continue;
      SmallVector<const Value *, 4> Sum;
      terms(Cmp->getOperand(0), Sum);
      terms(Cmp->getOperand(1), Sum);
      for (const Value *V : Sum)
        for (const Field &F : loaded(V))
          if (gets(C, F) && any_of(Sum, [&](const Value *Other) { return Other != V && cursor(Other, F); }) && fresh(C, F)) // 2, 3 and 4
            return true;
    }
    return false;
  }

public:
  Growth(const Loop &L, const DominatorTree &DT) : L(L), DT(DT), DL(L.getHeader()->getDataLayout()) {}

  bool operator()() const {
    return any_of(L.blocks(), [&](const BasicBlock *B) {
      return any_of(*B, [&](const Instruction &I) { auto *C = dyn_cast<CallBase>(&I); return C && grows(*C); });
    });
  }
};

class Work {
  Module &M;
  FunctionAnalysisManager &AM;
  FunctionPassManager &Passes;
  const Options Opt;

public:
  Work(Module &M, FunctionAnalysisManager &AM, FunctionPassManager &Passes, Options Opt) : M(M), AM(AM), Passes(Passes), Opt(std::move(Opt)) {}

  // On top of what isFunctionEligible refuses: functions that are to be small or that hardly ever run.
  static bool allowed(const Function &F) { return isFunctionEligible(F) && !F.hasOptSize() && !F.hasMinSize() && !F.hasFnAttribute(Attribute::Cold); }

  // Did LLVM make vector code of it? The widest register it uses says how.
  static unsigned bits(const Function &F) {
    uint64_t Most = 0;
    for (const BasicBlock &B : F)
      for (const Instruction &I : B)
        if (isa<LoadInst, StoreInst>(I))
          if (auto *T = dyn_cast<FixedVectorType>(getLoadStoreType(&I)))
            Most = std::max<uint64_t>(Most, T->getPrimitiveSizeInBits());
    return unsigned(Most);
  }

  void polish(Function &F) {
    Passes.run(F, AM);
    DominatorTree DT(F);
    LoopInfo LI(DT);
    for (Loop *L : LI.getLoopsInPreorder())
      if (L->isInnermost() && L->getLoopLatch()) // last, because it hangs on the latch
        addStringMetadataToLoop(L, "llvm.loop.align", 64);
    AM.invalidate(F, PreservedAnalyses::none());
  }

  // On a copy that is thrown away, whatever comes out. CloneRehearsal erases the copy and then the function that was outlined from it, and clears the
  // analyses of both before that, so FAM keeps no pointer to either.
  bool rehearse(Function &F, BasicBlock *Header, const TargetLibraryInfo &TLI, Report &R, SmallSet<int, 4> &Leave) {
    for (unsigned Attempt = 0; Attempt < 6; ++Attempt) {
      CloneRehearsal Trial(F, &AM);
      Report Fresh;
      Fresh.Calls = R.Calls, Fresh.Locs = R.Locs, Fresh.Growth = R.Growth, Fresh.Header = R.Header;
      R = std::move(Fresh);
      Prefix P(Trial.fn(), TLI, Opt, R);
      bool Good = P.run(cast<BasicBlock>(Trial.VMap[Header]), Leave);
      if (P.Out)
        Trial.track(P.Out);
      if (Good) {
        std::string Why;
        Good = Trial.verify(Why, Opt.Fault);
        if (Good) {
          polish(*P.Out);
          R.Bits = bits(*P.Out);
          R.Vector = R.Bits != 0;
          raw_string_ostream OS(Why);
          Good = !verifyFunction(*P.Out, &OS);
        }
        if (!Good) {
          R.Why.push_back("refused by the verifier");
          errs() << "evis: seq_vec_prefix: " << F.getName() << " is left as it was, LLVM does not accept the changed copy: " << Why << "\n";
        } else if (!R.Vector && !Opt.Scalar)
          R.Why.push_back("LLVM does not vectorize what is left"), Good = false;
      }
      if (Good || P.Unprovable < 0 || !Leave.insert(P.Unprovable).second)
        return Good;
    }
    return false;
  }

  // The loop itself, after the copy was fine.
  void change(Function &F, BasicBlock *Header, const TargetLibraryInfo &TLI, const SmallSet<int, 4> &Leave) {
    Report Real;
    Prefix P(F, TLI, Opt, Real);
    if (!P.run(Header, Leave) || verifyFunction(F, &errs()) || verifyFunction(*P.Out, &errs())) // this cannot happen
      report_fatal_error("evis: seq_vec_prefix: the function does not behave like its copy");
    polish(*P.Out);
    if (verifyFunction(*P.Out, &errs()))
      report_fatal_error("evis: seq_vec_prefix: broken IR after simplification");
  }

  // One loop that the plan names. Nothing is asked about a growing buffer: the plan has decided.
  bool named(Function &F, BasicBlock *Header, std::string &Why) {
    if (!allowed(F)) {
      Why = "an attribute of the function forbids it";
      return false;
    }
    Report R;
    int I = 0;
    for (BasicBlock &B : F) {
      if (&B == Header)
        R.Header = I;
      ++I;
    }
    const TargetLibraryInfo &TLI = AM.getResult<TargetLibraryAnalysis>(F);
    SmallSet<int, 4> Leave;
    if (rehearse(F, Header, TLI, R, Leave)) {
      change(F, Header, TLI, Leave);
      R.Applied = true;
    } else
      Why = R.Why.empty() ? "nothing to gain" : R.Why.front();
    if (!Opt.Log.empty())
      write(F, R);
    return R.Applied;
  }

  // Every loop with a call behind a test, or with a growing buffer, whose header is not in Claimed.
  bool all(Function &F, const SmallPtrSetImpl<const BasicBlock *> &Claimed) {
    if (!allowed(F))
      return false;
    struct Candidate {
      WeakTrackingVH Header;
      Report R;
      bool Try;
    };
    std::vector<Candidate> Todo;
    {
      DominatorTree DT(F);
      LoopInfo LI(DT);
      DenseMap<const BasicBlock *, int> Index;
      for (BasicBlock &B : F)
        Index.try_emplace(&B, int(Index.size()));
      for (Loop *L : LI.getLoopsInPreorder()) {
        // Also not one around such a loop: seq_vec_prefix puts one around the loop that it changes, and that is no news for the log.
        if (LoopGuard::isLowered(*L) || any_of(L->blocks(), [&](const BasicBlock *B) { return Claimed.count(B) != 0; }))
          continue;
        Ways W = ways(*L, [](const BasicBlock *) { return true; });
        Report R;
        R.Calls = W.Calls;
        if (W.Calls.empty())
          continue;
        R.Growth = Growth(*L, DT)();
        if (W.Cuts.empty() && !R.Growth)
          continue;
        R.Header = Index.lookup(L->getHeader());
        R.Why = W.Why;
        if (!L->isInnermost())
          R.Why.push_back("another loop inside");
        if (!Opt.Log.empty()) {
          std::set<std::string> Locs;
          for (BasicBlock *B : L->blocks())
            for (Instruction &I : *B)
              if (const DILocation *D = I.getDebugLoc())
                Locs.insert(leaf(D));
          R.Locs.assign(Locs.begin(), Locs.end());
        }
        const bool Try = R.Why.empty();
        Todo.push_back({L->getHeader(), std::move(R), Try});
      }
    }
    if (Todo.empty())
      return false;
    const TargetLibraryInfo &TLI = AM.getResult<TargetLibraryAnalysis>(F);
    bool Changed = false;
    for (Candidate &T : Todo) {
      auto *Header = dyn_cast_or_null<BasicBlock>(T.Header);
      if (T.Try && Header) {
        SmallSet<int, 4> Leave;
        if (rehearse(F, Header, TLI, T.R, Leave) && Opt.Change) {
          change(F, Header, TLI, Leave);
          T.R.Applied = Changed = true;
        }
      }
      if (!Opt.Log.empty())
        write(F, T.R);
    }
    return Changed;
  }

  // tools/pare_opt_vec/proofs.py reads these lines and checks `forms` and `ranges` against what it proved.
  void write(const Function &F, const Report &R) {
    auto List = [](const std::vector<std::string> &L) {
      json::Array A;
      for (const std::string &X : L)
        A.push_back(json::fixUTF8(X));
      return A;
    };
    auto Objects = [](const std::vector<json::Object> &L) {
      json::Array A;
      for (const json::Object &X : L)
        A.push_back(json::Object(X));
      return A;
    };
    JsonLog::write(Opt.Log, json::Object{{"schema", "pare.vec_prefix.v1"},
                                         {"module", json::fixUTF8(M.getModuleIdentifier())},
                                         {"function", json::fixUTF8(F.getName())},
                                         {"header", R.Header},
                                         {"growth", R.Growth},
                                         {"applied", R.Applied},
                                         {"vector", R.Vector},
                                         {"bits", int64_t(R.Bits)},
                                         {"size", int64_t(R.Size)},
                                         {"slots", int64_t(R.Slots)},
                                         {"checks", int64_t(R.Checks)},
                                         {"outputs", int64_t(R.Outputs)},
                                         {"convention", R.Convention},
                                         {"min", int64_t(Opt.Min)},
                                         {"why", List(R.Why)},
                                         {"calls", List(R.Calls)},
                                         {"locs", List(R.Locs)},
                                         {"forms", Objects(R.Forms)},
                                         {"ranges", Objects(R.Ranges)}});
  }
};

} // namespace

// ---------------------------------------------------------------------------------------------------------------------

// Like the old function form, for a caller that walks over functions one at a time. The new function goes to the end of the module. The caller
// invalidates the analyses of F if this returns true.
bool tryOptInVecPrefix(Function &F, FunctionAnalysisManager &FAM, FunctionPassManager &PolishFPM, const SmallPtrSetImpl<const BasicBlock *> &ClaimedHeaders) {
  const EvisConfig &C = EvisConfig::get();
  if (!C.VecPrefix.On || F.isDeclaration())
    return false;
  return Work(*F.getParent(), FAM, PolishFPM, Options::of(/*Change=*/true, C.logPath(Engine_VecPrefix))).all(F, ClaimedHeaders);
}

void surveyVecPrefixFunction(Function &F, FunctionAnalysisManager &FAM, FunctionPassManager &PolishFPM, StringRef OutFile) {
  if (F.isDeclaration() || OutFile.empty())
    return;
  AnalysisCacheGuard Quiet(F, FAM);
  Work(*F.getParent(), FAM, PolishFPM, Options::of(/*Change=*/false, OutFile)).all(F, SmallPtrSet<const BasicBlock *, 1>());
}

namespace detail {

bool lowerVecPrefix(LoopSite &S, FunctionAnalysisManager &FAM, FunctionPassManager &Polish) {
  const LoweringEntry &E = *S.Entry;
  Options O = Options::of(/*Change=*/true, EvisConfig::get().logPath(Engine_VecPrefix));
  if (E.has("min"))
    O.Min = uint64_t(E.min());
  if (O.Min > 1u << 20)
    return S.fail("a number of turns that makes no sense");
  O.Scalar = E.paramBool("scalar", O.Scalar);
  const std::string Convention = E.paramStr("cc", O.OnlyC ? "c" : "");
  if (!Convention.empty() && Convention != "c" && Convention != "preserve_most")
    return S.fail("no such calling convention");
  O.OnlyC = Convention == "c";
  std::string Why;
  return Work(*S.F.getParent(), FAM, Polish, std::move(O)).named(S.F, S.L.getHeader(), Why) || S.fail(Why);
}

} // namespace detail
} // namespace evis::seq
