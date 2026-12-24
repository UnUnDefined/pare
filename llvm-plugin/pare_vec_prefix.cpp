// pare_vec_prefix.cpp - run the turns of a loop that certainly do not grow a buffer in a small function of their own.
//
// A loop around Vec::push holds a call of grow_one, so LLVM does not vectorize it. The call happens only if len == cap. This pass counts,
// before the loop and again after every growth, how many turns k certainly take neither that way nor any way out of the loop. If they are
// enough, they run in a second copy of the loop that has no such ways, outlined as @<function>.pare.fast, and the old loop goes on from
// there. Nothing is assumed about the allocator, and not even that len <= cap. Names of functions are never looked at: any call behind a
// test that can be counted qualifies.
//
//   preheader -> chunk:  how many turns do the ways out allow? Not enough: loop
//                room:   read the header of the buffer. How many do the calls allow? Not enough: loop
//                look:   do the header and the data overlap? They do: loop
//                fast:   call @f.pare.fast(..., k), store len, step the induction variables by k turns
//                loop:   the old loop. After a turn that called something, back to chunk
//
// tools/pare_opt_vec/proofs.py proves the arithmetic below (`Forms`) in two solvers, for all numbers, and that k turns of the copy leave the
// state that k turns of the old loop leave. The log names the form of every test used, and proofs.py checks a log against what it proved.
// What this file has to get right itself is the reading of the IR: see linear() and memory().
//
// Loaded with `rustc -Zllvm-plugins=libpare_vec_prefix.so`. Without PARE_VEC or PARE_VEC_SURVEY no pass is registered. Environment:
//   PARE_VEC=1               change the code
//   PARE_VEC_SURVEY=<file>   only look, and append one JSON line per loop with a call behind a test, or with a growing buffer
//   PARE_VEC_LOG=<file>      the same lines while the code is changed
//   PARE_VEC_MIN=<n>         fewest turns worth a call (DefaultMin)
//   PARE_VEC_SCALAR=1        take loops too that LLVM does not vectorize afterwards
//   PARE_VEC_CC=c            the C calling convention always. For measurements
//   PARE_VEC_FAULT=1         break the IR of the trial run, to test that nothing gets past it
//
// Every edit is made on a copy of the function first. Only if LLVM's verifier accepts that copy and the outlined loop really came out with
// vector instructions, the function itself is changed.

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/BasicAliasAnalysis.h"
#include "llvm/Analysis/CFG.h"
#include "llvm/Analysis/Loads.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/SimplifyQuery.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/Analysis/VectorUtils.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/CodeExtractor.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include "llvm/Transforms/Utils/PromoteMemToReg.h"
#include "llvm/Transforms/Utils/SSAUpdater.h"
#include "llvm/Transforms/Vectorize/LoopVectorize.h"

#include <cstdlib>
#include <fcntl.h>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace llvm;
using namespace llvm::PatternMatch;

namespace {

constexpr int64_t MaxStep = 1024;          // of a tested value in one turn
constexpr int64_t MaxSpan = 1024;          // between the lowest and the highest offset of a tested value within a turn
constexpr int64_t MaxStride = 4096;        // bytes that an address moves in one turn
constexpr int64_t MaxOffset = 1 << 20;     // of anything
constexpr uint64_t MaxTurns = 1ull << 40;  // of one chunk, so that the number of bytes cannot overflow
constexpr unsigned MaxLoop = 400;          // instructions
constexpr unsigned MaxChecks = 6;          // overlap tests in front of a chunk
constexpr uint64_t DefaultMin = 15;        // a buffer that just grew from 16 to 32 has room for 15 more
constexpr const char *Mark = "pare-vec-fast";

const char *text(const char *Name) {
  const char *V = std::getenv(Name);
  return V && *V ? V : nullptr;
}

struct Options {
  bool Change = false, Scalar = false, OnlyC = false, Fault = false;
  uint64_t Min = DefaultMin;
  std::string Log;

  static const Options &get() {
    static const Options O = [] {
      Options O;
      auto On = [](const char *N) { const char *V = text(N); return V && StringRef(V) == "1"; };
      O.Change = On("PARE_VEC") && !text("PARE_VEC_SURVEY");
      O.Scalar = On("PARE_VEC_SCALAR");
      O.Fault = On("PARE_VEC_FAULT");
      if (const char *V = text("PARE_VEC_CC"))
        O.OnlyC = StringRef(V) == "c";
      if (const char *V = text("PARE_VEC_MIN"))
        if (uint64_t N; !StringRef(V).getAsInteger(10, N) && N >= 1 && N <= (1u << 20))
          O.Min = N;
      if (const char *V = text(O.Change ? "PARE_VEC_LOG" : "PARE_VEC_SURVEY"))
        O.Log = V;
      return O;
    }();
    return O;
  }
};

void append(const std::string &Path, StringRef Line) { // one write, so that lines of several processes do not mix
  int Fd = ::open(Path.c_str(), O_CREAT | O_APPEND | O_WRONLY | O_CLOEXEC, 0644);
  if (Fd < 0 || ::write(Fd, Line.data(), Line.size()) != ssize_t(Line.size()))
    errs() << "pare_vec_prefix: cannot write " << Path << "\n";
  if (Fd >= 0)
    ::close(Fd);
}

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
  BasicBlock *Chunk = nullptr, *Room = nullptr, *Look = nullptr, *Again = nullptr, *FastPH = nullptr, *Done = nullptr;
  PHINode *Turn = nullptr;
  SmallVector<Slot, 4> Slots;
  DenseMap<PHINode *, std::pair<int64_t, int64_t>> Steps;
  DenseMap<Value *, Value *> Frozen;
  Value *K = nullptr;

public:
  Function *Out = nullptr;
  CallInst *Call = nullptr;
  int Unprovable = -1; // the block of a cut that cannot be counted. Another attempt may leave it alone

  Prefix(Function &G, const TargetLibraryInfo &TLI, Report &R) : G(G), DL(G.getDataLayout()), TLI(TLI), Opt(Options::get()), R(R), C(G.getContext()), I64(Type::getInt64Ty(C)) {}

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
      if (auto *N = dyn_cast<ConstantInt>(I->getOperand(1)); N && N->getZExtValue() < 16)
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
  Value *fixed(Value *V) {
    if (isa<Constant>(V) && isGuaranteedNotToBeUndefOrPoison(V))
      return V;
    if (auto It = Frozen.find(V); It != Frozen.end())
      return It->second;
    auto *P = dyn_cast<PHINode>(V);
    if (!(P && P->getParent() == Chunk) && isGuaranteedNotToBeUndefOrPoison(V, &*AC, Chunk->getTerminator(), &*DT)) // the phis are not complete yet
      return V;
    auto *D = dyn_cast<Instruction>(V);
    BasicBlock *Where = D && (D->getParent() == Room || D->getParent() == Look) ? D->getParent() : Chunk;
    IRBuilder<> B(Where, D && D->getParent() == Where && !isa<PHINode>(D) ? std::next(D->getIterator()) : Where->getFirstInsertionPt());
    return Frozen[V] = B.CreateFreeze(V, "pare.fixed");
  }

  static bool inRoom(const Value *V, const BasicBlock *Room) {
    auto *I = dyn_cast<Instruction>(V);
    return I && I->getParent() == Room;
  }
  bool needs(const Lin &S, const BasicBlock *Where) { return any_of(S.Inv, [&](auto &P) { return inRoom(P.first, Where); }) || (S.Phi && inRoom(S.Phi->getIncomingValueForBlock(FastPH), Where)); }

  // The value of S with this offset after `After` turns (0 if null), as a number of this width.
  Value *value(IRBuilder<> &B, const Lin &S, int64_t Offset, unsigned Width, Value *After = nullptr, int64_t Step = 0) {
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
      Term(fixed(S.Phi->getIncomingValueForBlock(FastPH)), S.Coef);
    for (auto &[V, N] : S.Inv)
      Term(fixed(V), N);
    if (After && Step)
      Term(B.CreateZExtOrTrunc(After, T), Step);
    if (Offset || !Sum)
      Term(ConstantInt::get(T, uint64_t(Offset), /*IsSigned=*/true), 1);
    return Sum;
  }

  // -- Forms: how many turns certainly do not take a way. This is what proofs.py is about ------------------
  //
  // The tested value X starts as A and moves by at most m per turn towards Y, which does not change. With D = usub.sat(Y, A) going up and
  // usub.sat(A, Y) going down, the first D / m turns see X < Y (X > Y): neither equal nor beyond, and nothing wraps around. If the step or
  // the offset is not one number, A is the end nearer to Y, and the other end must not be on the other side of zero.
  // Signed numbers are compared as unsigned ones with the top bit flipped.

  bool forms(Value *T, bool Taken, bool Cut, SmallVectorImpl<std::pair<Value *, bool>> &Turns, unsigned Depth = 0) {
    if (auto *N = dyn_cast<ConstantInt>(T))
      return N->isOne() != Taken || no("a way that is always taken");
    Value *P, *Q;
    if (Depth < 4 && match(T, m_Not(m_Value(P))))
      return forms(P, !Taken, Cut, Turns, Depth + 1);
    const bool Or = match(T, m_LogicalOr(m_Value(P), m_Value(Q)));
    if (Depth < 4 && (Or || match(T, m_LogicalAnd(m_Value(P), m_Value(Q))))) {
      if (Or == Taken) // both parts have to stay false (true)
        return forms(P, Taken, Cut, Turns, Depth + 1) && forms(Q, Taken, Cut, Turns, Depth + 1);
      const size_t Kept = R.Why.size();
      if (forms(P, Taken, Cut, Turns, Depth + 1) || forms(Q, Taken, Cut, Turns, Depth + 1)) { // one is enough
        R.Why.resize(Kept);
        return true;
      }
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
    IRBuilder<> B((Late ? Room : Chunk)->getTerminator());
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
        S.Ptr = S.Offset ? B.CreateGEP(B.getInt8Ty(), S.Base, B.getInt64(uint64_t(S.Offset)), "pare.field") : S.Base;
        const bool Blind = Always && !Read; // every turn writes it and none reads it, so what is there now does not matter
        if (!Blind && !Sure && !isDereferenceableAndAlignedPointer(S.Ptr, S.Ty, S.A, SimplifyQuery(DL, &TLI, &*DT, &*AC, At->getTerminator()))) {
          if (!Later)
            return no("a header that may not be there to read");
          Sure = Later, At = Look;
          B.SetInsertPoint(Look->getTerminator());
        }
        if (S.Written && !Always) {
          bool OnlyKnown = false;
          APInt Off(64, 0);
          const Value *O = getUnderlyingObject(S.Base);
          if (!isWritableObject(O, OnlyKnown) || (OnlyKnown && !isDereferenceableAndAlignedPointer(S.Ptr, S.Ty, S.A, SimplifyQuery(DL, &TLI, &*DT, &*AC, At->getTerminator()))))
            return no("a header that may not be there to write");
        }
        Value *V = PoisonValue::get(S.Ty);
        if (!Blind) {
          LoadInst *Init = B.CreateAlignedLoad(S.Ty, S.Ptr, S.A, "pare.header");
          if (Sure)
            Init->copyMetadata(*Sure, {LLVMContext::MD_range, LLVMContext::MD_nonnull, LLVMContext::MD_noundef, LLVMContext::MD_align});
          V = Init;
          if (!isGuaranteedNotToBeUndefOrPoison(Init, &*AC, At->getTerminator(), &*DT))
            V = B.CreateFreeze(Init, "pare.header.fixed");
        }
        IRBuilder<> E(&G.getEntryBlock(), G.getEntryBlock().getFirstInsertionPt());
        AllocaInst *Cell = E.CreateAlloca(S.Ty, nullptr, "pare.cell");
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
    for (BasicBlock *B : Rest)
      for (Instruction &D : *B) {
        auto *N = cast<Instruction>(Map[&D]);
        SSAUpdater SSA;
        bool Ready = false;
        for (Use &U : make_early_inc_range(N->uses())) {
          auto *I = cast<Instruction>(U.getUser());
          if (I->getParent() == N->getParent() && !isa<PHINode>(I))
            continue;
          if (auto *P = dyn_cast<PHINode>(I); P && P->getIncomingBlock(U) == N->getParent())
            continue;
          if (!Ready) {
            SSA.Initialize(D.getType(), D.getName());
            SSA.AddAvailableValue(B, &D);
            SSA.AddAvailableValue(N->getParent(), N);
            Ready = true;
          }
          SSA.RewriteUse(U);
        }
      }
  }

  bool wide(const Value *V) const { return V->getType()->isFPOrFPVectorTy() || V->getType()->isVectorTy(); }

  // preserve_most keeps the general registers, but no vector registers. Is a number in one of those needed after the call?
  bool vectorsLive() {
    DominatorTree Tree(G);
    auto Live = [&](Value &V) {
      if (!wide(&V))
        return false;
      if (auto *I = dyn_cast<Instruction>(&V); I && (I == Call || !Tree.dominates(I, Call)))
        return false;
      return any_of(V.uses(), [&](const Use &U) {
        auto *I = cast<Instruction>(U.getUser());
        if (I == Call)
          return false;
        if (auto *P = dyn_cast<PHINode>(I))
          return isPotentiallyReachable(Call, P->getIncomingBlock(U)->getTerminator(), nullptr, &Tree);
        return isPotentiallyReachable(Call->getNextNode(), I, nullptr, &Tree);
      });
    };
    return any_of(G.args(), Live) || any_of(instructions(), [&](Instruction *I) { return Live(*I); });
  }
  std::vector<Instruction *> instructions() {
    std::vector<Instruction *> S;
    for (BasicBlock &B : G)
      for (Instruction &I : B)
        S.push_back(&I);
    return S;
  }

  // Research D3, 3a. The copy becomes a function with registers of its own and a fixed place in a line of the cache.
  bool outline(ArrayRef<BasicBlock *> Blocks) {
    DT->recalculate(G);
    CodeExtractorAnalysisCache Cache(G);
    CodeExtractor CE(Blocks, &*DT, /*AggregateArgs=*/false, nullptr, nullptr, nullptr, /*AllowVarArgs=*/false, /*AllowAlloca=*/false, nullptr, {}, "pare.fast",
                     /*ArgsInZeroAddressSpace=*/false, /*VoidReturnWithSingleOutput=*/false);
    if (!CE.isEligible())
      return no("LLVM cannot outline it");
    Out = CE.extractCodeRegion(Cache);
    if (!Out)
      return no("LLVM cannot outline it");
    for (User *U : Out->users())
      Call = cast<CallInst>(U);
    if (!Out->hasOneUse())
      report_fatal_error("pare_vec_prefix: an outlined loop with more than one call");
    for (Attribute::AttrKind A : {Attribute::AlwaysInline, Attribute::InlineHint, Attribute::Cold, Attribute::NoReturn})
      Out->removeFnAttr(A); // copied from the function around, and the first one would undo everything
    Out->addFnAttr(Attribute::NoInline);
    Out->addFnAttr(Attribute::NoUnwind);
    Out->addFnAttr(Mark);
    Out->setPersonalityFn(nullptr);
    Out->setAlignment(Align(64));
    Out->setLinkage(GlobalValue::InternalLinkage);
    const Triple &T = G.getParent()->getTargetTriple();
    const bool Most = !Opt.OnlyC && T.isX86_64() && !T.isOSWindows() && !vectorsLive();
    R.Convention = Most ? "preserve_most" : "c";
    if (Most) { // on both sides, a difference is undefined behaviour
      Out->setCallingConv(CallingConv::PreserveMost);
      Call->setCallingConv(CallingConv::PreserveMost);
    }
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

    // the blocks in front
    BasicBlock *PH = L->getLoopPreheader();
    Chunk = SplitBlock(PH, PH->getTerminator(), &*DT, &*LI);
    Room = SplitBlock(Chunk, Chunk->getTerminator(), &*DT, &*LI);
    Look = SplitBlock(Room, Room->getTerminator(), &*DT, &*LI);
    Again = SplitBlock(Look, Look->getTerminator(), &*DT, &*LI);
    Chunk->setName("pare.chunk"), Room->setName("pare.room"), Look->setName("pare.look"), Again->setName("pare.again");
    FastPH = BasicBlock::Create(C, "pare.fast", &G, Again);
    Done = BasicBlock::Create(C, "pare.done", &G, Again);
    UncondBrInst::Create(Again, Done);
    SmallVector<std::pair<PHINode *, PHINode *>, 8> Phis; // of the old loop, and in Chunk
    SmallVector<PHINode *, 8> Merged;                       // in Again
    for (PHINode &P : Header->phis()) {
      auto *X = PHINode::Create(P.getType(), 2, P.getName() + ".chunk", Chunk->begin());
      auto *Y = PHINode::Create(P.getType(), 4, P.getName() + ".again", Again->begin());
      X->addIncoming(P.getIncomingValueForBlock(Again), PH);
      Y->addIncoming(X, Chunk);
      Y->addIncoming(X, Room);
      Y->addIncoming(X, Look);
      P.setIncomingValueForBlock(Again, Y);
      Phis.push_back({&P, X});
      Merged.push_back(Y);
    }
    auto Later = [&](Type *T, BasicBlock *B) { return new FreezeInst(PoisonValue::get(T), "pare.later", B->getTerminator()->getIterator()); };
    Instruction *Enough = Later(Type::getInt1Ty(C), Chunk), *Pays = Later(Type::getInt1Ty(C), Room), *Good = Later(Type::getInt1Ty(C), Look), *Turns = Later(I64, Look);
    ReplaceInstWithInst(Chunk->getTerminator(), CondBrInst::Create(Enough, Room, Again));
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
    Turn = PHINode::Create(I64, 2, "pare.turn", FastHeader->begin());
    {
      IRBuilder<> B(FastLatch->getTerminator());
      Value *Next = B.CreateNUWAdd(Turn, B.getInt64(1), "pare.next");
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
    bool Fine = true;
    for (Edge &E : Edges) {
      const bool Known = E.Test && forms(E.Test, E.Taken, E.Cut, Counts);
      if (!Known && E.Cut && Unprovable < 0)
        Unprovable = E.Index;
      Fine &= Known;
    }
    IRBuilder<> B(Room->getTerminator()), Q(Chunk->getTerminator());
    auto Least = [&](IRBuilder<> &Where, Value *A, Value *X) { return A ? Where.CreateBinaryIntrinsic(Intrinsic::umin, A, X) : X; };
    Value *Early = nullptr;
    for (auto &[V, Late] : Counts)
      if (!Late)
        Early = Least(Q, Early, V);
    K = Early;
    for (auto &[V, Late] : Counts)
      if (Late)
        K = Least(B, K, V);
    K = Least(B, B.getInt64(MaxTurns), K ? K : B.getInt64(0));
    Fine &= Fine && !Counts.empty();
    SmallVector<Value *, 8> Checks;
    if (Fine)
      Fine = memory(Checks);
    if (!Fine)
      return no(R.Why.empty() ? "nothing to count" : R.Why.front());
    Pays->replaceAllUsesWith(B.CreateICmpUGE(K, B.getInt64(Opt.Min), "pare.pays"));
    IRBuilder<> A(Look->getTerminator());
    Value *All = A.getTrue();
    for (Value *V : Checks)
      All = A.CreateAnd(All, V);
    Good->replaceAllUsesWith(All);
    Enough->replaceAllUsesWith(Early ? Q.CreateICmpUGE(Early, Q.getInt64(Opt.Min)) : Q.getTrue());
    Turns->replaceAllUsesWith(K);
    for (Instruction *I : {Good, Pays, Enough, Turns})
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

bool grows(StringRef Name) {
  return Name.contains("grow_one") || Name.contains("reserve_for_push") || Name.contains("finish_grow") || Name.contains("do_reserve_and_handle") || Name.contains("grow_amortized") ||
         Name.contains("7reserve") || Name.contains("_M_realloc") || Name.contains("_M_default_append");
}

class Work {
  Module &M;
  FunctionAnalysisManager &AM;
  FunctionPassManager &Passes;
  const Options &Opt = Options::get();

public:
  Work(Module &M, FunctionAnalysisManager &AM, FunctionPassManager &Passes) : M(M), AM(AM), Passes(Passes) {}

  static bool allowed(const Function &F) {
    return !F.isDeclaration() && !F.hasAvailableExternallyLinkage() && !F.hasFnAttribute(Mark) && !F.hasOptNone() && !F.hasOptSize() && !F.hasMinSize() && !F.hasFnAttribute(Attribute::Naked) &&
           !F.hasFnAttribute(Attribute::NoImplicitFloat) && !F.hasFnAttribute(Attribute::SanitizeMemory) && !F.hasFnAttribute(Attribute::SanitizeThread) && !F.hasFnAttribute(Attribute::Cold) &&
           !F.hasFnAttribute(Attribute::SanitizeHWAddress) && !F.isPresplitCoroutine();
  }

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

  bool broken(Function &F, StringRef Name) {
    std::string Why;
    raw_string_ostream OS(Why);
    if (!verifyFunction(F, &OS))
      return false;
    errs() << "pare_vec_prefix: " << Name << " is left as it was, LLVM does not accept the changed copy: " << Why << "\n";
    return true;
  }

  // On a copy that is thrown away, whatever comes out.
  bool rehearse(Function &F, BasicBlock *Header, const TargetLibraryInfo &TLI, Report &R, SmallSet<int, 4> &Leave) {
    for (unsigned Attempt = 0; Attempt < 6; ++Attempt) {
      ValueToValueMapTy Map;
      Function *Copy = CloneFunction(&F, Map);
      const std::vector<std::string> Calls = R.Calls, Locs = R.Locs;
      const bool Growth = R.Growth;
      const int At = R.Header;
      R = Report();
      R.Calls = Calls, R.Locs = Locs, R.Growth = Growth, R.Header = At;
      Prefix P(*Copy, TLI, R);
      bool Good = P.run(cast<BasicBlock>(Map[Header]), Leave);
      if (Good) {
        if (Opt.Fault) // a block that ends nowhere
          Copy->back().getTerminator()->eraseFromParent();
        if (broken(*Copy, F.getName()) || broken(*P.Out, F.getName())) {
          R.Why.push_back("refused by the verifier");
          Good = false;
        } else {
          polish(*P.Out);
          R.Bits = bits(*P.Out);
          R.Vector = R.Bits != 0;
          if (broken(*P.Out, F.getName()))
            R.Why.push_back("refused by the verifier"), Good = false;
          else if (!R.Vector && !Opt.Scalar)
            R.Why.push_back("LLVM does not vectorize what is left"), Good = false;
        }
      }
      Copy->eraseFromParent();
      if (P.Out) {
        AM.clear(*P.Out, P.Out->getName());
        P.Out->eraseFromParent();
      }
      if (Good || P.Unprovable < 0 || !Leave.insert(P.Unprovable).second)
        return Good;
    }
    return false;
  }

  bool one(Function &F, SmallVectorImpl<Function *> &New) {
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
        Ways W = ways(*L, [](const BasicBlock *) { return true; });
        Report R;
        R.Calls = W.Calls;
        R.Growth = any_of(W.Calls, grows);
        if (W.Calls.empty() || (W.Cuts.empty() && !R.Growth))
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
        const bool Good = rehearse(F, Header, TLI, T.R, Leave);
        if (Good && Opt.Change) {
          Report Real;
          Prefix P(F, TLI, Real);
          if (!P.run(Header, Leave) || verifyFunction(F, &errs()) || verifyFunction(*P.Out, &errs())) // the copy was fine, so this cannot happen
            report_fatal_error("pare_vec_prefix: the function does not behave like its copy");
          polish(*P.Out);
          if (verifyFunction(*P.Out, &errs()))
            report_fatal_error("pare_vec_prefix: broken IR after simplification");
          New.push_back(P.Out);
          T.R.Applied = Changed = true;
        }
      }
      if (!Opt.Log.empty())
        write(F, T.R);
    }
    return Changed;
  }

  void write(const Function &F, const Report &R) {
    std::string S;
    raw_string_ostream OS(S);
    json::OStream J(OS);
    auto List = [&](const char *Key, const std::vector<std::string> &L) {
      J.attributeArray(Key, [&] {
        for (const std::string &X : L)
          J.value(json::fixUTF8(X));
      });
    };
    J.object([&] {
      J.attribute("schema", "pare.vec_prefix.v1");
      J.attribute("module", json::fixUTF8(M.getModuleIdentifier()));
      J.attribute("function", json::fixUTF8(F.getName()));
      J.attribute("header", R.Header);
      J.attribute("growth", R.Growth);
      J.attribute("applied", R.Applied);
      J.attribute("vector", R.Vector);
      J.attribute("bits", int64_t(R.Bits));
      J.attribute("size", int64_t(R.Size));
      J.attribute("slots", int64_t(R.Slots));
      J.attribute("checks", int64_t(R.Checks));
      J.attribute("outputs", int64_t(R.Outputs));
      J.attribute("convention", R.Convention);
      J.attribute("min", int64_t(Opt.Min));
      List("why", R.Why);
      List("calls", R.Calls);
      List("locs", R.Locs);
      for (auto &[Key, L] : {std::make_pair("forms", &R.Forms), std::make_pair("ranges", &R.Ranges)})
        J.attributeArray(Key, [&, List = L] {
          for (const json::Object &O : *List)
            J.value(json::Object(O));
        });
    });
    OS << "\n";
    append(Opt.Log, S);
  }
};

struct ModuleForm : PassInfoMixin<ModuleForm> {
  FunctionPassManager Passes;
  explicit ModuleForm(FunctionPassManager P) : Passes(std::move(P)) {}
  static bool isRequired() { return true; }

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &MAM) {
    FunctionAnalysisManager &AM = MAM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
    std::vector<Function *> All;
    for (Function &F : M)
      All.push_back(&F);
    Work W(M, AM, Passes);
    SmallVector<Function *, 8> New;
    for (Function *F : All)
      if (W.one(*F, New))
        AM.invalidate(*F, PreservedAnalyses::none());
    if (New.empty())
      return PreservedAnalyses::all();
    PreservedAnalyses PA;
    PA.preserveSet<AllAnalysesOn<Function>>();
    PA.preserve<FunctionAnalysisManagerModuleProxy>();
    return PA;
  }
};

// For fat LTO, where no place for a module pass lies between inlining and the vectorizer. The new function goes to the end of the module,
// and the loop over all functions that called us gets there later.
struct FunctionForm : PassInfoMixin<FunctionForm> {
  std::shared_ptr<FunctionPassManager> Passes;
  explicit FunctionForm(FunctionPassManager P) : Passes(std::make_shared<FunctionPassManager>(std::move(P))) {}
  static bool isRequired() { return true; }

  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM) {
    SmallVector<Function *, 8> New;
    return Work(*F.getParent(), AM, *Passes).one(F, New) ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

FunctionPassManager polish(PassBuilder &PB, OptimizationLevel L) {
  FunctionPassManager P = PB.buildFunctionSimplificationPipeline(L, ThinOrFullLTOPhase::None);
  P.addPass(LoopVectorizePass());
  return P;
}

} // namespace

extern "C" LLVM_ATTRIBUTE_VISIBILITY_DEFAULT PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "pare_vec_prefix", LLVM_VERSION_STRING, [](PassBuilder &PB) {
            const Options &O = Options::get();
            if (!O.Change && O.Log.empty())
              return;
            auto Early = std::make_shared<bool>(false);
            PB.registerOptimizerEarlyEPCallback([&PB, Early](ModulePassManager &MPM, OptimizationLevel L, ThinOrFullLTOPhase Phase) {
              if (L == OptimizationLevel::O0 || Phase == ThinOrFullLTOPhase::ThinLTOPreLink)
                return;
              *Early = true; // the vectorizer of this pipeline comes right after
              if (Phase != ThinOrFullLTOPhase::FullLTOPreLink)
                MPM.addPass(ModuleForm(polish(PB, L)));
            });
            PB.registerVectorizerStartEPCallback([&PB, Early](FunctionPassManager &FPM, OptimizationLevel L) {
              if (L == OptimizationLevel::O0 || std::exchange(*Early, false))
                return;
              FPM.addPass(FunctionForm(polish(PB, L)));
            });
            PB.registerPipelineParsingCallback([&PB](StringRef Name, ModulePassManager &MPM, ArrayRef<PassBuilder::PipelineElement>) {
              if (Name != "pare-vec-prefix")
                return false;
              MPM.addPass(ModuleForm(polish(PB, OptimizationLevel::O3)));
              return true;
            });
          }};
}
