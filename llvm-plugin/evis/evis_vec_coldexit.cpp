// evis_vec_coldexit.cpp - Engine A, "vec_lanes" with "cold" among the parameters: loops that a turn may leave through a cold path.
//
// THE REWRITE. As in evis_vec_symbolic.cpp: in front of a loop goes a test and a fast loop that performs the first K turns, W at a time, and then the
// untouched loop goes on. Every panic, every call and every odd turn stays with the original code, with the same arguments, in the same place, after
// the same stores.
//
// COLD PATHS. `isColdBailoutBlock` finds them by their shape: a block that ends the program or never returns, a call that a turn can go around. No
// name is looked at. The fast loop has none of these blocks. What decides about one of them is a guard, of one of two kinds:
//
//   Class 1  A counter or a value from outside decides (`i < len`, `len == cap`). Then the number of turns until it happens is computed in front of
//            the loop (`turnsUntil`), and the fast loop does not ask at all.
//   Class 2  Data decides (`x + k` overflows, `index < table.len()`). Then a block has TWO PHASES. The first one loads what the guards of its W turns
//            need, and nothing else, and asks all of them at once. If one of them fails the block has stored nothing and loaded nothing that stands
//            behind a guard, and the original loop does these turns again, up to the one that fails. The second one does the rest.
//
// WHAT THE FIRST PHASE MAY READ. A turn that the loop never gets to may have no memory. So a block looks only at bytes that share a page with a byte
// that its first turn reads in any case, for each stream by itself (`Page`). A block that would go on into the next page moves back by a few turns.
// They are done twice, which nobody sees because no turn reads what the loop writes.
//
// COMING BACK. A cold path that returns to the loop (a vector that grows) leaves it with new numbers, and often with room for many turns. With "again"
// the original loop goes back to the test after such a turn (`Redirect`). It does so on credit: 8 times in vain, and the credit is full again
// whenever the fast loop has done something.
//
// WHAT A TURN BEGINS WITH is a symbol for every carried value, also where the program begins with a constant. So one proof is about the first time and
// about every time that the loop comes back.
//
// WHY IT MAY BE BELIEVED. A plan entry is a hint: the turn is derived again here and must hash to the turn that was proved. What is proved, and from
// what, stands in tools/pare_opt_x86_ext/coldexit_proofs.py.
//
// `Terms`, `Maker` and `turnsUntil` are those of evis_vec_symbolic.cpp, word for word. This file may not include that one, and evis_vec.h is frozen.
#include "evis_digests.h"
#include "evis_vec.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/Loads.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Scalar/LoopPassManager.h"
#include "llvm/Transforms/Scalar/LoopRotation.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include "llvm/Transforms/Utils/SSAUpdater.h"
#include "llvm/Transforms/Vectorize/LoopVectorize.h"

#include <functional>

using namespace llvm;

namespace evis::vec::detail {

// -- cold blocks ----------------------------------------------------------------------------------------------------------

namespace {
// Can a turn get from the header back to the header without B?
bool bypassed(const BasicBlock *B, const Loop &L) {
  const BasicBlock *H = L.getHeader();
  SmallPtrSet<const BasicBlock *, 16> Seen;
  SmallVector<const BasicBlock *, 16> Work{H};
  while (!Work.empty()) {
    const BasicBlock *X = Work.pop_back_val();
    for (const BasicBlock *Y : successors(X)) {
      if (Y == H)
        return true;
      if (Y != B && L.contains(Y) && Seen.insert(Y).second)
        Work.push_back(Y);
    }
  }
  return false;
}
} // namespace

// A block that no turn on the hot path goes through, by nothing but its shape and the attributes of what it calls:
//   a) it ends the program: `unreachable`, a call that does not return, an invoke from which no way leads back into the loop;
//   b) it is a part of the loop that calls something, and a turn can go around it.
bool isColdBailoutBlock(BasicBlock *B, Loop &L) {
  if (B == L.getHeader())
    return false;
  if (isa<UnreachableInst>(B->getTerminator()))
    return true;
  bool Calls = false;
  for (Instruction &I : *B)
    if (auto *C = dyn_cast<CallBase>(&I); C && !isa<IntrinsicInst>(C)) {
      if (C->doesNotReturn())
        return true;
      Calls = true;
    }
  if (!L.contains(B)) // an ordinary way out
    return false;
  if (auto *I = dyn_cast<InvokeInst>(B->getTerminator()); I && !L.contains(I->getNormalDest()))
    return true;
  return Calls && bypassed(B, L);
}

namespace {

// Does the program never do anything ordinary again once it is in B? All ways from there end it, or unwind.
bool isDeadEnd(BasicBlock *B, Loop &L) {
  SmallSetVector<BasicBlock *, 16> Todo;
  Todo.insert(B);
  for (unsigned I = 0; I < Todo.size(); ++I) {
    BasicBlock *X = Todo[I];
    if (X == L.getHeader() || isa<ReturnInst>(X->getTerminator()) || Todo.size() > 64)
      return false;
    if (any_of(*X, [](Instruction &C) { return isa<CallBase>(C) && cast<CallBase>(C).doesNotReturn(); }))
      continue;
    if (auto *C = dyn_cast<InvokeInst>(X->getTerminator()))
      Todo.insert(C->getNormalDest());
    else
      Todo.insert(succ_begin(X), succ_end(X));
  }
  return true;
}

using IR = IRBuilder<>;

// The cold block that every way from B leads to, or null.
BasicBlock *coldFrom(BasicBlock *B, Loop &L) {
  for (unsigned I = 0; B && B != L.getHeader() && I < 8; ++I, B = B->getUniqueSuccessor())
    if (isColdBailoutBlock(B, L))
      return B;
  return nullptr;
}


// -- formulas -----------------------------------------------------------------------------------------------------

// All values are bit vectors of at most 64 bits, floats and pointers too.
enum class Op : uint8_t {
  Const, Sym, Init, Start, Turn, // a number; a value from before the loop; memory before the loop; a carried value; the turn number
  Sum,                           // C[0] + the sum of A[i] * C[i + 1]
  Mul, And, Or, Xor, Not, Shl, LShr, AShr, ZExt, SExt,
  Ext,    // W bits of A[0] from bit C[0] on
  Concat, // lowest first
  Load,   // memory at A[0], which moves with the turn or depends on data
  Eq, ULt, SLt, Select, UMin, UMax, SMin, SMax,
  FAdd, FSub, FMul, FDiv, FSqrt, FMA, FPExt, FPTrunc, SIToFP, UIToFP, FCmp
};
const char *const kOpNames[] = {"const", "sym", "init", "start", "turn", "sum", "mul", "and", "or", "xor", "not", "shl", "lshr", "ashr", "zext", "sext",
                                "ext", "concat", "load", "eq", "ult", "slt", "select", "umin", "umax", "smin", "smax",
                                "fadd", "fsub", "fmul", "fdiv", "fsqrt", "fma", "fpext", "fptrunc", "sitofp", "uitofp", "fcmp"};

struct Node {
  Op K;
  unsigned W, Id;
  SmallVector<const Node *, 3> A;
  SmallVector<APInt, 2> C;
  Value *V = nullptr;
  bool Turns = false, Data = false, Open = false; // depends on the turn number; on what a turn loads; on a value nobody has explained yet
  bool isConst() const { return K == Op::Const; }
  bool isConst(uint64_t X) const { return K == Op::Const && C[0] == X; }
  bool fixed() const { return !Turns && !Data && !Open; }
};
using N = const Node *;

struct Lin {
  APInt C;
  SmallVector<std::pair<N, APInt>, 4> T;
  explicit Lin(APInt C) : C(std::move(C)) {}
  void add(N X, const APInt &K) {
    for (auto &[Y, L] : T)
      if (Y == X) {
        L += K;
        return;
      }
    T.push_back({X, K});
  }
  void add(const Lin &X, const APInt &K) {
    C += X.C * K;
    for (auto &[Y, L] : X.T)
      add(Y, L * K);
  }
};

using Facts = DenseMap<N, bool>;

// Formulas, each of them stored once. The rules here only make them smaller: the planner proves the result, not the rules.
struct Terms {
  std::map<std::string, std::unique_ptr<Node>> All;
  DenseMap<N, APInt> Tops;

  N make(Op K, unsigned W, ArrayRef<N> A, ArrayRef<APInt> C = {}, Value *V = nullptr) {
    std::string Key;
    raw_string_ostream OS(Key);
    OS << int(K) << ',' << W << ',' << (const void *)V;
    for (N X : A)
      OS << ',' << X->Id;
    for (const APInt &X : C)
      OS << ';' << toString(X, 16, false);
    auto &Slot = All[Key];
    if (!Slot) {
      Slot = std::make_unique<Node>();
      Slot->K = K, Slot->W = W, Slot->Id = All.size(), Slot->V = V;
      Slot->A.assign(A.begin(), A.end()), Slot->C.assign(C.begin(), C.end());
      Slot->Turns = K == Op::Turn, Slot->Data = K == Op::Load, Slot->Open = K == Op::Start;
      for (N X : A)
        Slot->Turns |= X->Turns, Slot->Data |= X->Data, Slot->Open |= X->Open;
    }
    return Slot.get();
  }
  N num(const APInt &X) { return make(Op::Const, X.getBitWidth(), {}, X); }
  N num(unsigned W, uint64_t X) { return num(APInt(W, X)); }
  N turn(unsigned W = 64) { return make(Op::Turn, W, {}); }
  N bit(bool X) { return num(1, X); }

  // An upper bound, as an unsigned number. With `Given`, for turns in which these facts hold.
  APInt top(N X, const Facts *Given = nullptr) {
    if (!Given)
      if (auto It = Tops.find(X); It != Tops.end())
        return It->second;
    unsigned W = X->W;
    APInt Max = APInt::getMaxValue(W), R = Max;
    auto Of = [&](unsigned I) { return top(X->A[I], Given); };
    switch (X->K) {
    case Op::Const: R = X->C[0]; break;
    case Op::ZExt: R = Of(0).zext(W); break;
    case Op::And: R = APIntOps::umin(Of(0), Of(1)); break;
    case Op::Or:
    case Op::Xor: {
      unsigned Bits = std::max(Of(0).getActiveBits(), Of(1).getActiveBits());
      R = APInt::getLowBitsSet(W, Bits);
      break;
    }
    case Op::LShr:
      if (X->A[1]->isConst())
        R = Of(0).lshr(X->A[1]->C[0]);
      break;
    case Op::Shl:
      if (X->A[1]->isConst()) {
        APInt T = Of(0);
        unsigned S = X->A[1]->C[0].getLimitedValue(W);
        if (T.getActiveBits() + S <= W)
          R = T.shl(S);
      }
      break;
    case Op::Sum: {
      APInt S = X->C[0].zext(2 * W + 8), One(2 * W + 8, 1);
      for (unsigned I = 0; I < X->A.size(); ++I)
        S += Of(I).zext(2 * W + 8) * X->C[I + 1].zext(2 * W + 8);
      if (S.getActiveBits() <= W)
        R = S.trunc(W);
      break;
    }
    case Op::Mul: {
      APInt S = Of(0).zext(2 * W) * Of(1).zext(2 * W);
      if (S.getActiveBits() <= W)
        R = S.trunc(W);
      break;
    }
    case Op::Ext:
      if (APInt T = Of(0).lshr(X->C[0]); T.getActiveBits() <= W)
        R = T.trunc(W);
      break;
    case Op::Select: R = APIntOps::umax(Of(1), Of(2)); break;
    case Op::UMin: R = APIntOps::umin(Of(0), Of(1)); break;
    case Op::UMax: R = APIntOps::umax(Of(0), Of(1)); break;
    default: break;
    }
    if (Given)
      for (auto &[F, Is] : *Given) {
        if (F->K == Op::ULt && Is && F->A[0] == X && F->A[1]->isConst())
          R = APIntOps::umin(R, F->A[1]->C[0] - 1);
        if (F->K == Op::SLt && !Is && F->A[0] == X && F->A[1]->isConst(0))
          R = APIntOps::umin(R, APInt::getSignedMaxValue(W));
      }
    else
      Tops[X] = R;
    return R;
  }
  bool positive(N X) { return !top(X).isNegative(); }

  Lin lin(N X) {
    Lin R(APInt(X->W, 0));
    if (X->isConst())
      R.C = X->C[0];
    else if (X->K == Op::Sum) {
      R.C = X->C[0];
      for (unsigned I = 0; I < X->A.size(); ++I)
        R.add(X->A[I], X->C[I + 1]);
    } else if (X->K == Op::Shl && X->A[1]->isConst())
      R.add(lin(X->A[0]), APInt::getOneBitSet(X->W, X->A[1]->C[0].getLimitedValue(X->W - 1)));
    else
      R.add(X, APInt(X->W, 1));
    return R;
  }
  N sum(Lin X) {
    erase_if(X.T, [](auto &Y) { return Y.second.isZero(); });
    if (X.T.empty())
      return num(X.C);
    llvm::sort(X.T, [](auto &P, auto &Q) { return P.first->Id < Q.first->Id; });
    if (X.C.isZero() && X.T.size() == 1) {
      auto &[Y, K] = X.T[0];
      if (K.isOne())
        return Y;
      if (K.isPowerOf2() && Y->Data)
        return make(Op::Shl, Y->W, {Y, num(Y->W, K.logBase2())});
    }
    SmallVector<N, 4> A;
    SmallVector<APInt, 4> C{X.C};
    for (auto &[Y, K] : X.T)
      A.push_back(Y), C.push_back(K);
    return make(Op::Sum, X.C.getBitWidth(), A, C);
  }
  N add(N X, N Y) {
    Lin R = lin(X);
    R.add(lin(Y), APInt(X->W, 1));
    return sum(std::move(R));
  }
  N sub(N X, N Y) {
    Lin R = lin(X);
    R.add(lin(Y), APInt::getAllOnes(X->W));
    return sum(std::move(R));
  }
  N plus(N X, int64_t K) { return add(X, num(APInt(X->W, K, true, true))); }
  N times(N X, const APInt &K) {
    Lin R(APInt(X->W, 0));
    R.add(lin(X), K);
    return sum(std::move(R));
  }
  N mul(N X, N Y) {
    if (X->isConst())
      std::swap(X, Y);
    if (Y->isConst())
      return times(X, Y->C[0]);
    if (X->Id > Y->Id)
      std::swap(X, Y);
    return make(Op::Mul, X->W, {X, Y});
  }
  N notOf(N X) {
    if (X->isConst())
      return num(~X->C[0]);
    if (X->K == Op::Not)
      return X->A[0];
    return make(Op::Not, X->W, {X});
  }
  N both(Op K, N X, N Y) { // and, or, xor
    if (X->isConst() || (!Y->isConst() && X->Id > Y->Id))
      std::swap(X, Y);
    if (X->isConst())
      return num(K == Op::And ? X->C[0] & Y->C[0] : K == Op::Or ? X->C[0] | Y->C[0] : X->C[0] ^ Y->C[0]);
    if (X == Y)
      return K == Op::Xor ? num(X->W, 0) : X;
    if (Y->isConst()) {
      const APInt &C = Y->C[0];
      if (C.isZero())
        return K == Op::And ? Y : X;
      if (C.isAllOnes())
        return K == Op::And ? X : K == Op::Or ? Y : notOf(X);
      if (K == Op::And) {
        if (C.isMask() && top(X).ule(C))
          return X;
        if (X->K == Op::And && X->A[1]->isConst())
          return both(K, X->A[0], num(C & X->A[1]->C[0]));
        for (unsigned S : {8u, 16u, 32u})
          if (S < X->W && C.getActiveBits() <= S)
            return zext(both(K, ext(X, 0, S), num(C.trunc(S))), X->W);
      }
    }
    return make(K, X->W, {X, Y});
  }
  N shl(N X, N By) {
    if (!By->isConst())
      return make(Op::Shl, X->W, {X, By});
    unsigned S = By->C[0].getLimitedValue(X->W);
    return S >= X->W ? num(X->W, 0) : times(X, APInt::getOneBitSet(X->W, S));
  }
  N lshr(N X, N By) {
    if (!By->isConst())
      return make(Op::LShr, X->W, {X, By});
    unsigned S = By->C[0].getLimitedValue(X->W);
    if (S >= X->W)
      return num(X->W, 0);
    if (!S)
      return X;
    if (X->isConst())
      return num(X->C[0].lshr(S));
    if (X->K == Op::ZExt) {
      N Y = X->A[0];
      return S >= Y->W ? num(X->W, 0) : zext(lshr(Y, num(Y->W, S)), X->W);
    }
    if (N Y = ext(X, S, X->W - S); Y->K != Op::Ext)
      return zext(Y, X->W);
    return make(Op::LShr, X->W, {X, By});
  }
  N ashr(N X, N By) {
    if (By->isConst(0))
      return X;
    if (X->isConst() && By->isConst())
      return num(X->C[0].ashr(By->C[0]));
    if (positive(X))
      return lshr(X, By);
    return make(Op::AShr, X->W, {X, By});
  }
  N zext(N X, unsigned W) {
    if (X->W == W)
      return X;
    if (X->isConst())
      return num(X->C[0].zext(W));
    return make(Op::ZExt, W, {X->K == Op::ZExt ? X->A[0] : X});
  }
  N sext(N X, unsigned W) {
    if (X->W == W)
      return X;
    if (X->isConst())
      return num(X->C[0].sext(W));
    if (X->W > 1 && positive(X))
      return zext(X, W);
    return make(Op::SExt, W, {X->K == Op::SExt ? X->A[0] : X});
  }
  N memory(Op K, N At, unsigned Bytes) { return make(K, 8 * Bytes, {At}); }
  N ext(N X, unsigned Lo, unsigned W) {
    if (!Lo && W == X->W)
      return X;
    switch (X->K) {
    case Op::Const: return num(X->C[0].extractBits(W, Lo));
    case Op::Ext: return ext(X->A[0], Lo + X->C[0].getZExtValue(), W);
    case Op::Turn:
      if (!Lo)
        return turn(W);
      break;
    case Op::ZExt: {
      N Y = X->A[0];
      if (Lo >= Y->W)
        return num(W, 0);
      return Lo + W <= Y->W ? ext(Y, Lo, W) : zext(ext(Y, Lo, Y->W - Lo), W);
    }
    case Op::SExt: {
      N Y = X->A[0];
      if (Lo + W <= Y->W)
        return ext(Y, Lo, W);
      if (!Lo)
        return sext(Y, W);
      break;
    }
    case Op::Concat: {
      SmallVector<N, 8> P;
      unsigned At = 0;
      for (N Y : X->A) {
        unsigned B = std::max(At, Lo), E = std::min(At + Y->W, Lo + W);
        if (B < E)
          P.push_back(ext(Y, B - At, E - B));
        At += Y->W;
      }
      return concat(P);
    }
    case Op::Load:
    case Op::Init:
      if (Lo % 8 == 0 && W % 8 == 0 && (X->K == Op::Init || isPowerOf2_32(W))) // no element has 3 bytes
        return memory(X->K, plus(X->A[0], Lo / 8), W / 8);
      break;
    case Op::And:
    case Op::Or:
    case Op::Xor: return both(X->K, ext(X->A[0], Lo, W), ext(X->A[1], Lo, W));
    case Op::Not: return notOf(ext(X->A[0], Lo, W));
    case Op::Select: return select(X->A[0], ext(X->A[1], Lo, W), ext(X->A[2], Lo, W));
    case Op::Shl:
      if (X->A[1]->isConst()) {
        unsigned S = X->A[1]->C[0].getZExtValue();
        if (Lo >= S)
          return ext(X->A[0], Lo - S, W);
        if (Lo + W <= S)
          return num(W, 0);
        if (!Lo)
          return times(ext(X->A[0], 0, W), APInt::getOneBitSet(W, S));
      }
      break;
    case Op::LShr:
      if (X->A[1]->isConst()) {
        unsigned S = X->A[1]->C[0].getZExtValue();
        if (Lo + S >= X->W)
          return num(W, 0);
        if (Lo + S + W <= X->W)
          return ext(X->A[0], Lo + S, W);
        return zext(ext(X->A[0], Lo + S, X->W - Lo - S), W);
      }
      break;
    case Op::AShr:
      if (X->A[1]->isConst() && Lo + W + X->A[1]->C[0].getZExtValue() <= X->W)
        return ext(X->A[0], Lo + X->A[1]->C[0].getZExtValue(), W);
      break;
    case Op::Sum:
      if (!Lo) {
        Lin R(X->C[0].trunc(W));
        for (unsigned I = 0; I < X->A.size(); ++I)
          R.add(lin(ext(X->A[I], 0, W)), X->C[I + 1].trunc(W));
        return sum(std::move(R));
      }
      break;
    case Op::Mul:
      if (!Lo)
        return mul(ext(X->A[0], 0, W), ext(X->A[1], 0, W));
      break;
    case Op::UMin:
    case Op::UMax:
      if (!Lo && top(X->A[0]).getActiveBits() <= W && top(X->A[1]).getActiveBits() <= W)
        return order(X->K, ext(X->A[0], 0, W), ext(X->A[1], 0, W));
      break;
    default: break;
    }
    // Small numbers in wide lanes: compute with narrow ones.
    if (Lo && X->Data)
      for (unsigned S : {16u, 32u})
        if (S < X->W && Lo + W <= S && top(X).getActiveBits() <= S)
          if (N Y = ext(X, 0, S); Y->K != Op::Ext) // else nothing is known about X, and this would go round in circles
            return ext(Y, Lo, W);
    return make(Op::Ext, W, {X}, APInt(32, Lo));
  }
  // The number of bytes from X to Y if that does not depend on anything.
  std::optional<int64_t> distance(N X, N Y) {
    N D = sub(Y, X);
    return D->isConst() ? std::optional<int64_t>(D->C[0].getSExtValue()) : std::nullopt;
  }
  N concat(ArrayRef<N> Parts) {
    SmallVector<N, 8> P;
    for (N X : Parts) {
      if (X->K == Op::Concat) {
        append_range(P, X->A);
        continue;
      }
      if (!P.empty()) {
        N L = P.back();
        if (L->isConst() && X->isConst()) {
          P.back() = num(X->C[0].concat(L->C[0]));
          continue;
        }
        if (L->K == Op::Ext && X->K == Op::Ext && L->A[0] == X->A[0] && L->C[0] + L->W == X->C[0]) {
          P.back() = ext(L->A[0], L->C[0].getZExtValue(), L->W + X->W);
          continue;
        }
      }
      P.push_back(X);
    }
    if (P.size() == 1)
      return P[0];
    unsigned W = 0;
    for (N X : P)
      W += X->W;
    if ((W == 16 || W == 32 || W == 64) && (P[0]->K == Op::Load || P[0]->K == Op::Init)) {
      unsigned At = 0;
      if (all_of(P, [&](N X) {
            bool Ok = X->K == P[0]->K && distance(P[0]->A[0], X->A[0]) == int64_t(At / 8);
            At += X->W;
            return Ok;
          }))
        return memory(P[0]->K, P[0]->A[0], W / 8);
    }
    return make(Op::Concat, W, P);
  }
  N eq(N X, N Y) {
    if (X == Y)
      return bit(true);
    if (X->isConst() || (!Y->isConst() && X->Id > Y->Id))
      std::swap(X, Y);
    if (!X->Data && !Y->Data) { // X - Y = 0, with a sign that does not depend on the order
      Lin D = lin(sub(X, Y));
      if (D.T.empty())
        return bit(D.C.isZero());
      if (min_element(D.T, [](auto &P, auto &Q) { return P.first->Id < Q.first->Id; })->second.isNegative()) {
        Lin M(APInt(X->W, 0));
        M.add(D, APInt::getAllOnes(X->W));
        D = M;
      }
      X = sum(D), Y = num(X->W, 0);
    }
    if (X->isConst())
      return bit(X->C[0] == Y->C[0]);
    if (Y->isConst()) {
      if (X->W == 1)
        return Y->isConst(1) ? X : notOf(X);
      if (Y->C[0].ugt(top(X)))
        return bit(false);
      if (X->K == Op::ZExt)
        return eq(X->A[0], num(Y->C[0].trunc(X->A[0]->W)));
    }
    return make(Op::Eq, 1, {X, Y});
  }
  N ult(N X, N Y) {
    if (X == Y || Y->isConst(0))
      return bit(false);
    if (X->isConst()) {
      if (Y->isConst())
        return bit(X->C[0].ult(Y->C[0]));
      if (X->C[0].isMaxValue() || top(Y).ule(X->C[0]))
        return bit(false);
      return notOf(ult(Y, num(X->C[0] + 1)));
    }
    if (Y->isConst()) {
      if (top(X).ult(Y->C[0]))
        return bit(true);
      if (Y->isConst(1))
        return eq(X, num(X->W, 0));
      if (X->K == Op::ZExt)
        return ult(X->A[0], num(Y->C[0].trunc(X->A[0]->W)));
    }
    return make(Op::ULt, 1, {X, Y});
  }
  N slt(N X, N Y) {
    if (X == Y)
      return bit(false);
    if (X->isConst() && Y->isConst())
      return bit(X->C[0].slt(Y->C[0]));
    if (positive(X) && positive(Y))
      return ult(X, Y);
    if (X->isConst())
      return X->C[0].isMaxSignedValue() ? bit(false) : notOf(slt(Y, num(X->C[0] + 1)));
    if (Y->isConst(0)) {
      if (positive(X))
        return bit(false);
      if (X->K == Op::Concat)
        return slt(X->A.back(), num(X->A.back()->W, 0));
      if (X->K == Op::Load && X->W > 8)
        return slt(ext(X, X->W - 8, 8), num(8, 0));
    }
    return make(Op::SLt, 1, {X, Y});
  }
  N select(N C, N X, N Y) {
    if (C->isConst())
      return C->isConst(1) ? X : Y;
    if (X == Y)
      return X;
    if (C->K == Op::Not)
      return select(C->A[0], Y, X);
    if (X->K == Op::Select && X->A[0] == C)
      return select(C, X->A[1], Y);
    if (Y->K == Op::Select && Y->A[0] == C)
      return select(C, X, Y->A[2]);
    if (X->W == 1 && X->isConst() && Y->isConst())
      return X->isConst(1) ? C : notOf(C);
    // What data decides stays a choice. `select c, x, false` does not look at x if c is false, and `c & x` does: a poisoned x would get through.
    if (C->Data || X->Data || Y->Data)
      return make(Op::Select, X->W, {C, X, Y});
    // Two tests that share an outcome are one test.
    if (Y->K == Op::Select && Y->A[1] == X)
      return select(both(Op::Or, C, Y->A[0]), X, Y->A[2]);
    if (Y->K == Op::Select && Y->A[2] == X)
      return select(both(Op::Or, C, notOf(Y->A[0])), X, Y->A[1]);
    if (X->K == Op::Select && X->A[2] == Y)
      return select(both(Op::And, C, X->A[0]), X->A[1], Y);
    if (X->K == Op::Select && X->A[1] == Y)
      return select(both(Op::And, C, notOf(X->A[0])), X->A[2], Y);
    if (X->W == 1) {
      if (X->isConst())
        return X->isConst(1) ? both(Op::Or, C, Y) : both(Op::And, notOf(C), Y);
      if (Y->isConst())
        return Y->isConst(0) ? both(Op::And, C, X) : both(Op::Or, notOf(C), X);
    }
    return make(Op::Select, X->W, {C, X, Y});
  }
  N order(Op K, N X, N Y) { // the four minima and maxima
    if (X == Y)
      return X;
    if (X->isConst() || (!Y->isConst() && X->Id > Y->Id))
      std::swap(X, Y);
    if (K == Op::SMin && positive(X) && positive(Y))
      K = Op::UMin;
    if (K == Op::SMax && positive(X) && positive(Y))
      K = Op::UMax;
    if (X->isConst())
      return num(K == Op::UMin   ? APIntOps::umin(X->C[0], Y->C[0])
                 : K == Op::UMax ? APIntOps::umax(X->C[0], Y->C[0])
                 : K == Op::SMin ? APIntOps::smin(X->C[0], Y->C[0])
                                 : APIntOps::smax(X->C[0], Y->C[0]));
    if (Y->isConst()) {
      if (K == Op::UMin && top(X).ule(Y->C[0]))
        return X;
      if (K == Op::UMax && Y->isConst(0))
        return X;
      if ((K == Op::UMin || K == Op::UMax) && X->K == Op::ZExt && Y->C[0].getActiveBits() <= X->A[0]->W)
        return zext(order(K, X->A[0], num(Y->C[0].trunc(X->A[0]->W))), X->W);
    }
    return make(K, X->W, {X, Y});
  }

  // The same formula over other arguments.
  N again(N X, ArrayRef<N> A) {
    switch (X->K) {
    case Op::Const:
    case Op::Sym:
    case Op::Start:
    case Op::Turn: return X;
    case Op::Init:
    case Op::Load: return memory(X->K, A[0], X->W / 8);
    case Op::Sum: {
      Lin R(X->C[0]);
      for (unsigned I = 0; I < A.size(); ++I)
        R.add(lin(A[I]), X->C[I + 1]);
      return sum(std::move(R));
    }
    case Op::Mul: return mul(A[0], A[1]);
    case Op::And:
    case Op::Or:
    case Op::Xor: return both(X->K, A[0], A[1]);
    case Op::Not: return notOf(A[0]);
    case Op::Shl: return shl(A[0], A[1]);
    case Op::LShr: return lshr(A[0], A[1]);
    case Op::AShr: return ashr(A[0], A[1]);
    case Op::ZExt: return zext(A[0], X->W);
    case Op::SExt: return sext(A[0], X->W);
    case Op::Ext: return ext(A[0], X->C[0].getZExtValue(), X->W);
    case Op::Concat: return concat(A);
    case Op::Eq: return eq(A[0], A[1]);
    case Op::ULt: return ult(A[0], A[1]);
    case Op::SLt: return slt(A[0], A[1]);
    case Op::Select: return select(A[0], A[1], A[2]);
    case Op::UMin:
    case Op::UMax:
    case Op::SMin:
    case Op::SMax: return order(X->K, A[0], A[1]);
    default: return make(X->K, X->W, A, X->C);
    }
  }
  N replace(N X, function_ref<N(N)> Leaf, DenseMap<N, N> &Memo) {
    if (N Y = Memo.lookup(X))
      return Y;
    N R = Leaf(X);
    if (!R) {
      SmallVector<N, 4> A;
      for (N Y : X->A)
        A.push_back(replace(Y, Leaf, Memo));
      R = again(X, A);
    }
    return Memo[X] = R;
  }
  // What X is `By` turns later.
  N later(N X, int64_t By) {
    DenseMap<N, N> Memo;
    return replace(X, [&](N Y) { return Y->K == Op::Turn ? plus(Y, By) : nullptr; }, Memo);
  }

  // The part of X that does not move, and by how much X moves per turn.
  std::optional<std::pair<N, APInt>> moves(N X) {
    if (X->Data || X->Open)
      return std::nullopt;
    Lin R(X->isConst() ? X->C[0] : APInt(X->W, 0));
    APInt D(X->W, 0);
    if (!X->isConst()) {
      Lin All = lin(X);
      R.C = All.C;
      for (auto &[Y, K] : All.T) {
        if (Y->K == Op::Turn)
          D = K;
        else if (Y->Turns)
          return std::nullopt;
        else
          R.add(Y, K);
      }
    }
    return std::pair{sum(R), D};
  }
  // A fixed address, as one that memory is sorted by and an offset.
  std::pair<N, int64_t> split(N At) {
    Lin X = lin(At);
    int64_t Off = X.C.getSExtValue();
    X.C = APInt(64, 0);
    return {sum(X), Off};
  }
};

// -- one turn, executed ---------------------------------------------------------------------------------------------------

struct Guard {
  enum { Fact, Unsigned, Signed } Kind; // N is `Is`; or: N, a count of fewer than 64 bits, does not wrap around as such a number
  N X;
  bool Is;
};

// A phi of the loop, or some bytes at a fixed address that a turn reads before it writes them.
struct Slot {
  PHINode *P = nullptr;
  N At = nullptr; // address
  unsigned Bytes = 0;
  N Symbol = nullptr, First = nullptr; // before it is explained; its value in front of the loop
  N Form = nullptr;                    // at the beginning of turn t
  N Now = nullptr;                     // at the end of turn t
  enum { Unknown, Same, Counts, Last } Is = Unknown;
};

struct Cell {
  N Root;
  int64_t Off;
  unsigned Bytes;
  N Val;
  bool Written;
};

struct Write { // to memory that moves with the turn, one byte
  N At, Val;
  N Base; // the address without its constant part
  int64_t Off;
  N Word; // the number that it is byte `Byte` of
  unsigned Byte;
};

unsigned bits(Type *Ty) {
  if (Ty->isPointerTy())
    return Ty->getPointerAddressSpace() ? 0 : 64;
  if (Ty->isIntegerTy())
    return Ty->getIntegerBitWidth() <= 64 ? Ty->getIntegerBitWidth() : 0;
  return Ty->isFloatTy() ? 32 : Ty->isDoubleTy() ? 64 : 0;
}

// The one way through a turn that no cold block lies on. Where neither data nor a cold block decides, all ways are tried, see `understand`.
struct Walker {
  Terms &T;
  Function &F;
  Loop &L;
  const DataLayout &DL;
  std::string Why;

  SmallVector<Slot, 16> Slots;
  SmallVector<Cell, 16> Cells;
  SmallVector<Write, 16> Writes;
  DenseMap<Value *, N> Env;
  DenseMap<Value *, std::pair<N, N>> Pairs; // a result and whether it wrapped
  SmallVector<Guard, 16> Guards;
  Facts Known;
  SmallPtrSet<const void *, 16> Looked; // carried values that a turn uses
  SmallVector<N, 16> Real, Early;       // loads that every turn does; those that it does before data can end the loop
  struct Piece {
    N Base;
    int64_t Off;
    unsigned Bytes;
  };
  SmallVector<Piece, 8> Numbers, Pointers; // memory that a turn writes numbers to, and memory that it reads pointers from
  DenseMap<N, std::pair<unsigned, unsigned>> Fetched; // fixed address -> how many guards came before the turn first read it, and bytes
  DenseMap<BasicBlock *, BasicBlock *> Colds;         // see `coldFrom`
  unsigned Executed = 0, Work = 0; // instructions of this turn, and of all that were tried
  unsigned Avoided = 0;            // cold paths that a guard keeps the turn from
  bool Usual = false;              // data may also end the turns in a way that is no error: the program goes on from there
  bool Undecided = false;          // failed only because of the way that was taken

  // Where a turn may go on in two ways: the instruction and how often it was met -> the way.
  SmallVector<std::pair<std::pair<const Instruction *, unsigned>, unsigned>, 8> Ways;
  DenseMap<const Instruction *, unsigned> Met;

  Walker(Terms &T, Function &F, Loop &L) : T(T), F(F), L(L), DL(F.getDataLayout()) {
    for (PHINode &P : L.getHeader()->phis()) {
      Slot S;
      S.P = &P;
      Slots.push_back(S);
    }
  }

  bool no(const Twine &X) {
    if (Why.empty())
      Why = X.str();
    return false;
  }
  N fail(const Twine &X) {
    no(X);
    return nullptr;
  }
  BasicBlock *cold(BasicBlock *B) {
    auto [It, New] = Colds.insert({B, nullptr});
    if (New)
      It->second = coldFrom(B, L);
    return It->second;
  }

  // A value from outside of the loop.
  N outer(Value *V) {
    const unsigned W = bits(V->getType());
    if (!W)
      return fail("a value of a type that is not handled");
    if (auto *C = dyn_cast<ConstantInt>(V))
      return T.num(C->getValue());
    if (auto *C = dyn_cast<ConstantFP>(V))
      return T.num(C->getValueAPF().bitcastToAPInt());
    if (isa<ConstantPointerNull>(V))
      return T.num(64, 0);
    if (V->getType()->isPointerTy()) {
      APInt Off(64, 0);
      Value *Base = V->stripAndAccumulateConstantOffsets(DL, Off, /*AllowNonInbounds=*/true);
      return T.add(T.make(Op::Sym, 64, {}, {}, Base), T.num(Off));
    }
    return T.make(Op::Sym, W, {}, {}, V);
  }
  N value(Value *V) {
    if (auto It = Env.find(V); It != Env.end()) {
      Looked.insert(V);
      return It->second;
    }
    if (auto *I = dyn_cast<Instruction>(V); I && L.contains(I))
      return fail("a value that was not computed on this way");
    if (isa<UndefValue>(V))
      return fail("an undefined value");
    return Env[V] = outer(V);
  }

  // -- facts

  N known(N X) {
    if (X->W != 1 || X->isConst())
      return X;
    if (auto It = Known.find(X); It != Known.end())
      return T.bit(It->second);
    if (X->K == Op::Not)
      return T.notOf(known(X->A[0]));
    if (X->K == Op::And || X->K == Op::Or || X->K == Op::Xor)
      return T.both(X->K, known(X->A[0]), known(X->A[1]));
    if (X->K == Op::Select)
      return T.select(known(X->A[0]), known(X->A[1]), known(X->A[2]));
    return X;
  }
  bool require(N X, bool Is) {
    if (!X)
      return false;
    X = known(X);
    if (X->isConst()) {
      if (X->isConst(Is))
        return true;
      Undecided = true;
      return no("this way is never taken");
    }
    if (X->K == Op::Not)
      return require(X->A[0], !Is);
    if ((X->K == Op::And && Is) || (X->K == Op::Or && !Is))
      return require(X->A[0], Is) && require(X->A[1], Is);
    if (X->K == Op::Select) // `a && b` and `a || b` of the program: if one arm is the other outcome, it was not taken
      for (unsigned Arm : {1u, 2u})
        if (X->A[Arm]->isConst(!Is))
          return require(X->A[0], Arm == 2) && require(X->A[3 - Arm], Is);
    if (X->K == Op::And || X->K == Op::Or) { // one of the two is enough: a counter rather than a flag, a flag rather than data
      N A = X->A[0], B = X->A[1];
      auto Rank = [](N Y) { return Y->Data ? 2 : Y->fixed() ? 1 : 0; };
      if (Rank(B) < Rank(A))
        std::swap(A, B);
      if (Rank(A) < 2)
        return require(A, Is);
    }
    Known[X] = Is;
    Guards.push_back({Guard::Fact, X, Is});
    return true;
  }
  // Which of two ways? 0 comes first.
  unsigned way(const Instruction *I) {
    std::pair<const Instruction *, unsigned> Key{I, Met[I]++};
    for (auto &[K, W] : Ways)
      if (K == Key)
        return W;
    Ways.push_back({Key, 0});
    return 0;
  }
  // A condition that no data decides: assume that it holds, or that it does not.
  std::optional<bool> decide(const Instruction *I, N C, bool First) {
    C = known(C);
    if (C->isConst())
      return C->isConst(1);
    const bool Is = way(I) ? !First : First;
    if (!require(C, Is))
      return std::nullopt;
    return Is;
  }

  // -- numbers that count

  N wider(N X, unsigned W, bool Signed) {
    if (!X)
      return nullptr;
    if (X->Turns && !X->Data && !X->Open && X->W > 1)
      if (auto M = T.moves(X); M && !M->second.isZero()) {
        Guard G{Signed ? Guard::Signed : Guard::Unsigned, X, true};
        if (none_of(Guards, [&](const Guard &H) { return H.Kind == G.Kind && H.X == X; }))
          Guards.push_back(G);
        N Base = Signed ? T.sext(M->first, W) : T.zext(M->first, W);
        return T.add(Base, T.times(T.turn(W), M->second.sext(W)));
      }
    return Signed ? T.sext(X, W) : T.zext(X, W);
  }

  // -- memory

  N begin(Slot &S) { return S.Is == Slot::Unknown ? S.Symbol : S.Form; }
  N carried(N Root, int64_t Off, unsigned Bytes) {
    N At = T.plus(Root, Off);
    for (Slot &S : Slots)
      if (!S.P && S.At == At && S.Bytes == Bytes)
        return begin(S);
    Slot S;
    S.At = At, S.Bytes = Bytes;
    S.Symbol = T.make(Op::Start, 8 * Bytes, {}, APInt(32, Slots.size()));
    S.First = T.memory(Op::Init, At, Bytes);
    Slots.push_back(S);
    return S.Symbol;
  }
  N readCell(N At, unsigned Bytes) {
    auto [Root, Off] = T.split(At);
    SmallVector<N, 8> Parts;
    bool Missing = false, Found = false;
    for (int64_t I = Off; I < Off + Bytes;) {
      Cell *C = find_if(Cells, [&, R = Root](Cell &C) { return C.Root == R && C.Off <= I && I < C.Off + C.Bytes; });
      if (C == Cells.end()) {
        Missing = true, ++I;
        continue;
      }
      Found = true;
      const unsigned Lo = I - C->Off, Len = std::min<int64_t>(C->Bytes - Lo, Off + Bytes - I);
      Parts.push_back(T.ext(C->Val, 8 * Lo, 8 * Len));
      I += Len;
    }
    if (Missing && Found)
      return fail("memory that is only partly known");
    if (Missing) {
      N V = carried(Root, Off, Bytes);
      Cells.push_back({Root, Off, Bytes, V, false});
      return V;
    }
    return T.concat(Parts);
  }
  void writeCell(N At, N Val) {
    auto [Root, Off] = T.split(At);
    const unsigned Bytes = Val->W / 8;
    SmallVector<Cell, 8> Pieces;
    erase_if(Cells, [&, R = Root, O = Off](Cell &C) {
      if (C.Root != R || C.Off + C.Bytes <= O || O + Bytes <= C.Off)
        return false;
      if (C.Off != O || C.Bytes != Bytes)
        for (int64_t I = C.Off; I < C.Off + C.Bytes; ++I)
          if (I < O || I >= O + Bytes)
            Pieces.push_back({R, I, 1, T.ext(C.Val, 8 * (I - C.Off), 8), C.Written});
      return true;
    });
    append_range(Cells, Pieces);
    Cells.push_back({Root, Off, Bytes, Val, true});
  }
  N read(N At, unsigned Bytes) {
    if (!At)
      return nullptr;
    if (At->fixed()) {
      Fetched.try_emplace(At, Guards.size(), Bytes);
      return readCell(At, Bytes);
    }
    SmallVector<N, 8> Parts(Bytes, nullptr);
    unsigned Mine = 0;
    auto [Base, Off] = T.split(At);
    for (Write &W : Writes)
      if (const int64_t D = W.Off - Off; W.Base == Base && D >= 0 && D < Bytes)
        Mine += !Parts[D], Parts[D] = W.Val;
    if (Mine)
      return Mine == Bytes ? T.concat(Parts) : fail("reads back only a part of what it wrote");
    N R = T.memory(Op::Load, At, Bytes);
    if (!is_contained(Real, R)) {
      Real.push_back(R);
      if (none_of(Guards, [](const Guard &G) { return G.X->Data; }))
        Early.push_back(R);
    }
    return R;
  }
  bool write(N At, N Val) {
    if (!At || !Val)
      return false;
    if (At->fixed()) {
      writeCell(At, Val);
      return true;
    }
    if (At->Data)
      return no("data decides where the loop writes");
    auto [Base, Off] = T.split(At);
    for (unsigned I = 0; I < Val->W / 8; ++I) {
      N A = T.plus(At, I), V = T.ext(Val, 8 * I, 8);
      auto *Old = find_if(Writes, [&](Write &W) { return W.At == A; });
      if (Old != Writes.end())
        Old->Val = V, Old->Word = Val, Old->Byte = I;
      else
        Writes.push_back({A, V, Base, Off + I, Val, I});
      if (Writes.size() > 64)
        return no("a turn writes more than 64 bytes");
    }
    return true;
  }

  // -- instructions

  N compare(CmpInst::Predicate P, N X, N Y) {
    switch (P) {
    case CmpInst::ICMP_EQ: return T.eq(X, Y);
    case CmpInst::ICMP_NE: return T.notOf(T.eq(X, Y));
    case CmpInst::ICMP_ULT: return T.ult(X, Y);
    case CmpInst::ICMP_UGE: return T.notOf(T.ult(X, Y));
    case CmpInst::ICMP_UGT: return T.ult(Y, X);
    case CmpInst::ICMP_ULE: return T.notOf(T.ult(Y, X));
    case CmpInst::ICMP_SLT: return T.slt(X, Y);
    case CmpInst::ICMP_SGE: return T.notOf(T.slt(X, Y));
    case CmpInst::ICMP_SGT: return T.slt(Y, X);
    default: return T.notOf(T.slt(Y, X));
    }
  }
  N extremum(const Instruction *I, Op K, N X, N Y) {
    N R = T.order(K, X, Y);
    if (R->Data || R->isConst() || (R->K != Op::UMin && R->K != Op::UMax && R->K != Op::SMin && R->K != Op::SMax))
      return R;
    // The order of the instruction, not the one in which terms are sorted: a way has to mean the same in every round.
    if (!(R->A[0] == X && R->A[1] == Y) && !(R->A[0] == Y && R->A[1] == X))
      X = R->A[0], Y = R->A[1];
    if (X->isConst())
      std::swap(X, Y); // a constant comes second, and is tried first
    const bool Signed = R->K == Op::SMin || R->K == Op::SMax, Min = R->K == Op::UMin || R->K == Op::SMin;
    N Less = Signed ? T.slt(X, Y) : T.ult(X, Y);
    auto D = decide(I, Less, !Min); // X < Y: the minimum is X. First try the other way
    return D ? (*D == Min ? X : Y) : nullptr;
  }
  // `Summary::base` takes the object that an address belongs to from the one pointer in its formula, and asks LLVM about that one. So a pointer may only get
  // into the formula of an address as its base: `p + (int(a) - int(p))` is the number a, but still an address in the object of p. For the same reason
  // `inttoptr` is refused, and a pointer that a turn has written as a number.
  bool hasPointer(N X) {
    SmallPtrSet<N, 16> Seen;
    SmallVector<N, 16> Todo{X};
    while (!Todo.empty()) {
      N Y = Todo.pop_back_val();
      if (!Seen.insert(Y).second)
        continue;
      if (Y->K == Op::Sym && Y->V->getType()->isPointerTy())
        return true;
      if (Y->K != Op::Load && Y->K != Op::Init) // the address of a number is no part of the number
        append_range(Todo, Y->A);
    }
    return false;
  }
  void piece(SmallVectorImpl<Piece> &To, N At, unsigned Bytes) {
    auto [Base, Off] = T.split(At);
    To.push_back({Base, Off, Bytes});
  }
  N gep(GEPOperator *G) {
    N R = value(G->getPointerOperand());
    SmallMapVector<Value *, APInt, 4> Var;
    APInt Off(64, 0);
    if (!R || !G->collectOffset(DL, 64, Var, Off))
      return fail("an address of another kind");
    R = T.add(R, T.num(Off));
    for (auto &[V, K] : Var) {
      N X = value(V);
      if (!X)
        return nullptr;
      if (hasPointer(X))
        return fail("an address made of two pointers");
      X = X->W > 64 ? T.ext(X, 0, 64) : wider(X, 64, /*Signed=*/true);
      R = T.add(R, T.times(X, K));
    }
    return R;
  }
  // The result, and one bit that says whether it is not the true one.
  std::pair<N, N> checked(Intrinsic::ID Id, N X, N Y) {
    const unsigned W = X->W;
    N Zero = T.num(W, 0);
    auto Differ = [&](N A, N B) { return T.both(Op::Xor, A, B); };
    switch (Id) {
    case Intrinsic::uadd_with_overflow: {
      N S = T.add(X, Y);
      if (X->Data || Y->Data)
        return {S, T.ult(S, X)};
      return {S, Y->Turns ? T.ult(T.sub(T.num(APInt::getAllOnes(W)), X), Y) : T.ult(T.sub(T.num(APInt::getAllOnes(W)), Y), X)}; // for `countable`
    }
    case Intrinsic::usub_with_overflow: return {T.sub(X, Y), T.ult(X, Y)};
    case Intrinsic::sadd_with_overflow: {
      N S = T.add(X, Y);
      return {S, T.slt(T.both(Op::And, Differ(X, S), Differ(Y, S)), Zero)};
    }
    case Intrinsic::ssub_with_overflow: {
      N S = T.sub(X, Y);
      return {S, T.slt(T.both(Op::And, Differ(X, Y), Differ(X, S)), Zero)};
    }
    case Intrinsic::umul_with_overflow:
    case Intrinsic::smul_with_overflow: {
      if (W > 32)
        break;
      const bool Signed = Id == Intrinsic::smul_with_overflow;
      N P = Signed ? T.mul(T.sext(X, 2 * W), T.sext(Y, 2 * W)) : T.mul(T.zext(X, 2 * W), T.zext(Y, 2 * W)), S = T.ext(P, 0, W);
      return {S, T.notOf(T.eq(P, Signed ? T.sext(S, 2 * W) : T.zext(S, 2 * W)))};
    }
    default: break;
    }
    return {fail("a checked operation of another kind"), nullptr};
  }
  N call(CallBase &C, bool &Ok) {
    auto *I = dyn_cast<IntrinsicInst>(&C);
    if (!I)
      return fail("a call that every turn makes");
    auto Arg = [&](unsigned K) { return value(I->getArgOperand(K)); };
    switch (I->getIntrinsicID()) {
    case Intrinsic::assume:
    case Intrinsic::experimental_noalias_scope_decl:
    case Intrinsic::sideeffect: Ok = true; return nullptr;
    case Intrinsic::memcpy:
    case Intrinsic::memmove: {
      N To = Arg(0), From = Arg(1), Len = Arg(2);
      if (!To || !From || !Len || !Len->isConst() || Len->C[0].ugt(64) || cast<MemIntrinsic>(I)->isVolatile())
        return fail("copies a block whose size is not known or large");
      SmallVector<N, 16> Bytes;
      const unsigned Size = Len->C[0].getZExtValue();
      for (unsigned K = 0; K < Size; ++K) {
        Bytes.push_back(read(T.plus(From, K), 1));
        if (!Bytes.back())
          return nullptr;
      }
      for (unsigned K = 0; K < Size; ++K)
        if (!write(T.plus(To, K), Bytes[K]))
          return nullptr;
      piece(Numbers, To, Size);
      Ok = true;
      return nullptr;
    }
    default: break;
    }
    N X = I->arg_size() ? Arg(0) : nullptr, Y = I->arg_size() > 1 ? Arg(1) : nullptr;
    if (isa<WithOverflowInst>(I)) {
      if (!X || !Y)
        return nullptr;
      const auto R = checked(I->getIntrinsicID(), X, Y);
      if (R.first)
        Pairs[I] = R, Ok = true;
      return nullptr;
    }
    const unsigned W = bits(I->getType());
    if (!X || !W)
      return fail("a call of " + Intrinsic::getBaseName(I->getIntrinsicID()));
    const bool Fp = I->getType()->isFloatTy() || I->getType()->isDoubleTy();
    switch (I->getIntrinsicID()) {
    case Intrinsic::umin: return Y ? extremum(I, Op::UMin, X, Y) : nullptr;
    case Intrinsic::umax: return Y ? extremum(I, Op::UMax, X, Y) : nullptr;
    case Intrinsic::smin: return Y ? extremum(I, Op::SMin, X, Y) : nullptr;
    case Intrinsic::smax: return Y ? extremum(I, Op::SMax, X, Y) : nullptr;
    case Intrinsic::usub_sat: // max(x, y) - y
      return Y && (X->Data || Y->Data) ? T.sub(T.order(Op::UMax, X, Y), Y) : fail("a saturated count");
    case Intrinsic::uadd_sat: // min(x, ~y) + y
      return Y && (X->Data || Y->Data) ? T.add(T.order(Op::UMin, X, T.notOf(Y)), Y) : fail("a saturated count");
    case Intrinsic::abs: return X->Data ? T.order(Op::SMax, X, T.sub(T.num(W, 0), X)) : fail("a count without its sign");
    case Intrinsic::bswap: {
      SmallVector<N, 8> P;
      for (unsigned K = W; K; K -= 8)
        P.push_back(T.ext(X, K - 8, 8));
      return T.concat(P);
    }
    case Intrinsic::fshl:
    case Intrinsic::fshr: {
      N By = Arg(2);
      if (!Y || !By || !By->isConst())
        return fail("a rotation by a variable");
      unsigned S = By->C[0].urem(W);
      if (I->getIntrinsicID() == Intrinsic::fshr)
        S = (W - S) % W;
      if (!S)
        return I->getIntrinsicID() == Intrinsic::fshl ? X : Y;
      return T.both(Op::Or, T.shl(X, T.num(W, S)), T.lshr(Y, T.num(W, W - S)));
    }
    case Intrinsic::fabs: return Fp ? T.both(Op::And, X, T.num(APInt::getSignedMaxValue(W))) : nullptr;
    case Intrinsic::sqrt: return Fp ? T.make(Op::FSqrt, W, {X}) : nullptr;
    default: return fail("a call of " + Intrinsic::getBaseName(I->getIntrinsicID()));
    }
  }
  N compute(Instruction &I, bool &Ok) {
    if (auto *X = dyn_cast<LoadInst>(&I)) {
      const unsigned W = bits(X->getType()), Bytes = W ? (W + 7) / 8 : 0;
      if (!W || !X->isSimple())
        return fail("a load of an unusual kind");
      N At = value(X->getPointerOperand()), V = read(At, Bytes);
      if (V && X->getType()->isPointerTy())
        piece(Pointers, At, Bytes);
      return V ? T.ext(V, 0, W) : nullptr;
    }
    if (auto *X = dyn_cast<StoreInst>(&I)) {
      const unsigned W = bits(X->getValueOperand()->getType());
      if (!W || !X->isSimple())
        return fail("a store of an unusual kind");
      N V = value(X->getValueOperand()), At = value(X->getPointerOperand());
      Ok = V && write(At, T.zext(V, alignTo(W, 8)));
      if (Ok && !X->getValueOperand()->getType()->isPointerTy())
        piece(Numbers, At, alignTo(W, 8) / 8);
      return nullptr;
    }
    if (auto *X = dyn_cast<GEPOperator>(&I))
      return gep(X);
    if (auto *X = dyn_cast<CallBase>(&I))
      return call(*X, Ok);
    if (auto *X = dyn_cast<ExtractValueInst>(&I)) {
      auto It = Pairs.find(X->getAggregateOperand());
      if (It == Pairs.end() || X->getNumIndices() != 1)
        return fail("a part of something else than a checked operation");
      return X->getIndices()[0] ? It->second.second : It->second.first;
    }
    const unsigned W = bits(I.getType());
    if (!W)
      return fail(Twine("an instruction of another type: ") + I.getOpcodeName());
    if (isa<FreezeInst>(I))
      return value(I.getOperand(0));
    if (auto *X = dyn_cast<SelectInst>(&I)) {
      N C = value(X->getCondition());
      if (!C)
        return nullptr;
      C = known(C);
      if (!C->Data) {
        auto D = decide(&I, C, true);
        return D ? value(*D ? X->getTrueValue() : X->getFalseValue()) : nullptr;
      }
      N A = value(X->getTrueValue()), B = value(X->getFalseValue());
      return A && B ? T.select(C, A, B) : nullptr;
    }
    N X = value(I.getOperand(0)), Y = I.getNumOperands() > 1 ? value(I.getOperand(1)) : nullptr;
    if (!X || (I.getNumOperands() > 1 && !Y) || I.getNumOperands() > 2)
      return fail(Twine("an instruction: ") + I.getOpcodeName());
    if (auto *C = dyn_cast<ICmpInst>(&I))
      return compare(C->getPredicate(), X, Y);
    if (auto *C = dyn_cast<FCmpInst>(&I))
      return T.make(Op::FCmp, 1, {X, Y}, APInt(32, unsigned(C->getPredicate())));
    switch (I.getOpcode()) {
    case Instruction::Add: return T.add(X, Y);
    case Instruction::Sub: return T.sub(X, Y);
    case Instruction::Mul: return T.mul(X, Y);
    case Instruction::And: return T.both(Op::And, X, Y);
    case Instruction::Or:
      // For a counter whose low bits are free an `or` is an `add`.
      if (cast<PossiblyDisjointInst>(&I)->isDisjoint() && !X->Data && !Y->Data && W > 1)
        return T.add(X, Y);
      return T.both(Op::Or, X, Y);
    case Instruction::Xor:
      // ~x is -1 - x, and as such a counter that goes down.
      if (Y->isConst() && Y->C[0].isAllOnes() && !X->Data && W > 1)
        return T.sub(Y, X);
      return T.both(Op::Xor, X, Y);
    case Instruction::Shl: return T.shl(X, Y);
    case Instruction::LShr: return T.lshr(X, Y);
    case Instruction::AShr: return T.ashr(X, Y);
    case Instruction::ZExt: return wider(X, W, false);
    case Instruction::SExt: return wider(X, W, true);
    case Instruction::Trunc: return T.ext(X, 0, W);
    case Instruction::PtrToInt:
    case Instruction::PtrToAddr:
    case Instruction::BitCast: return X->W == W ? X : fail("a pointer of another size");
    case Instruction::IntToPtr: return fail("an integer turned into a pointer"); // see `hasPointer`
    case Instruction::FAdd: return T.make(Op::FAdd, W, {X, Y});
    case Instruction::FSub: return T.make(Op::FSub, W, {X, Y});
    case Instruction::FMul: return T.make(Op::FMul, W, {X, Y});
    case Instruction::FDiv: return T.make(Op::FDiv, W, {X, Y});
    case Instruction::FNeg: return T.both(Op::Xor, X, T.num(APInt::getSignMask(W)));
    case Instruction::FPExt: return T.make(Op::FPExt, W, {X});
    case Instruction::FPTrunc: return T.make(Op::FPTrunc, W, {X});
    case Instruction::SIToFP: return X->W >= 8 && X->W <= 32 ? T.make(Op::SIToFP, W, {X->W < 32 ? T.sext(X, 32) : X}) : fail("a conversion");
    case Instruction::UIToFP: return X->W >= 8 && X->W < 32 ? T.make(Op::SIToFP, W, {T.zext(X, 32)}) : fail("a conversion");
    default: return fail(Twine("an instruction: ") + I.getOpcodeName());
    }
  }

  // -- the way

  using Phis = SmallVector<std::pair<PHINode *, N>, 8>;

  bool arrive(BasicBlock *B, BasicBlock *Prev, Phis &Now) {
    Now.clear();
    for (PHINode &P : B->phis()) {
      Value *V = P.getIncomingValueForBlock(Prev);
      N X = isa<UndefValue>(V) ? T.make(Op::Sym, std::max(bits(P.getType()), 1u), {}, {}, V) : value(V);
      if (!X)
        return false;
      Now.push_back({&P, X});
    }
    return true;
  }
  // May a turn go on here?
  bool stays(BasicBlock *B) { return L.contains(B) && !cold(B); }
  // The turn does not go there.
  void avoid(BasicBlock *B, N Because) {
    Avoided += cold(B) != nullptr;
    Usual |= Because->Data && !isDeadEnd(B, L);
  }

  // The block behind this one. Null: `Why`.
  BasicBlock *next(BasicBlock *B) {
    Instruction *E = B->getTerminator();
    auto No = [&](const Twine &X) -> BasicBlock * {
      no(X);
      return nullptr;
    };
    if (isa<UncondBrInst>(E))
      return E->getSuccessor(0);
    if (auto *C = dyn_cast<CondBrInst>(E)) {
      BasicBlock *Yes = E->getSuccessor(0), *Else = E->getSuccessor(1);
      N X = value(C->getCondition());
      if (!X)
        return nullptr;
      X = known(X);
      if (X->isConst()) {
        avoid(X->isConst(1) ? Else : Yes, X);
        return X->isConst(1) ? Yes : Else;
      }
      const bool InYes = stays(Yes), InElse = stays(Else);
      if (InYes != InElse) {
        if (!require(X, InYes))
          return nullptr;
        avoid(InYes ? Else : Yes, X);
        return InYes ? Yes : Else;
      }
      if (!InYes)
        return No("a turn that always leaves");
      if (X->Data)
        return No("data decides between two ways, and none of them is cold");
      auto D = decide(E, X, true);
      return !D ? nullptr : *D ? Yes : Else;
    }
    if (auto *C = dyn_cast<SwitchInst>(E)) {
      N X = value(C->getCondition());
      if (!X)
        return nullptr;
      if (X->isConst())
        return C->findCaseValue(ConstantInt::get(E->getContext(), X->C[0]))->getCaseSuccessor();
      // One block to go on with; all other values lead out of the loop or to something cold.
      SmallSetVector<BasicBlock *, 4> On;
      for (BasicBlock *Y : successors(B))
        if (stays(Y))
          On.insert(Y);
      if (On.size() != 1 || C->getNumCases() > 16)
        return No("a switch with more than one way to go on");
      const bool Default = C->getDefaultDest() == On[0];
      N Any = T.bit(false);
      for (auto &Case : C->cases())
        if ((Case.getCaseSuccessor() == On[0]) != Default)
          Any = T.both(Op::Or, Any, T.eq(X, T.num(Case.getCaseValue()->getValue())));
      if (!require(Any, !Default))
        return nullptr;
      for (BasicBlock *Y : SmallSetVector<BasicBlock *, 4>(succ_begin(B), succ_end(B)))
        if (Y != On[0])
          avoid(Y, X);
      return On[0];
    }
    return No(Twine("ends a block: ") + E->getOpcodeName());
  }

  // One turn, from the present forms of the slots.
  bool run() {
    Env.clear(), Pairs.clear(), Cells.clear(), Writes.clear(), Guards.clear(), Known.clear(), Met.clear(), Looked.clear(), Real.clear(), Early.clear(), Fetched.clear();
    Numbers.clear(), Pointers.clear();
    Why.clear(), Undecided = Usual = false, Executed = Avoided = 0;
    for (Slot &S : Slots) {
      if (!S.P)
        continue;
      if (!S.First) {
        const unsigned W = bits(S.P->getType());
        if (!W)
          return no("a carried value of a type that is not handled");
        S.First = T.make(Op::Sym, W, {}, {}, S.P); // whatever it is
        S.Symbol = T.make(Op::Start, W, {}, APInt(32, &S - Slots.begin()));
      }
      Env[S.P] = begin(S);
    }
    Phis Now;
    for (BasicBlock *B = L.getHeader();;) {
      for (auto &[P, X] : Now)
        Env[P] = X;
      for (Instruction &I : *B) {
        if (isa<PHINode>(I) || I.isTerminator() || I.isDebugOrPseudoInst())
          continue;
        if (++Executed > 2000 || ++Work > 40000)
          return no("a turn is too long");
        bool Ok = false;
        N X = compute(I, Ok);
        if (!X && !Ok)
          return no(Twine("an instruction: ") + I.getOpcodeName());
        if (X)
          Env[&I] = X;
      }
      ++Executed;
      BasicBlock *Next = next(B);
      if (!Next)
        return no("no way to go on");
      if (!stays(Next)) {
        Undecided = true;
        return no("this way leaves the loop");
      }
      if (!arrive(Next, B, Now))
        return false;
      if (Next == L.getHeader())
        break;
      B = Next;
    }
    for (auto &[P, X] : Now)
      find_if(Slots, [&, P = P](Slot &S) { return S.P == P; })->Now = X;
    for (unsigned I = 0; I < Slots.size(); ++I)
      if (!Slots[I].P) {
        N X = readCell(Slots[I].At, Slots[I].Bytes);
        if (!X)
          return false;
        Slots[I].Now = X;
      }
    for (const Piece &X : Pointers)
      if (any_of(Numbers, [&](const Piece &Y) { return X.Base == Y.Base && X.Off < Y.Off + Y.Bytes && Y.Off < X.Off + X.Bytes; }))
        return no("a pointer that was written as a number");
    return true;
  }

  // The forms of all carried values: each one is tried and then checked by another turn that begins with it.
  bool explain() {
    for (Slot &S : Slots)
      S.Is = Slot::Unknown, S.Form = nullptr;
    for (unsigned Round = 0; Round < 8; ++Round) {
      if (!run())
        return false;
      bool Changed = false, Left = false;
      for (Slot &S : Slots) {
        if (S.Is == Slot::Unknown) {
          Lin D = T.lin(T.sub(S.Now, S.Symbol));
          if (D.T.empty() && D.C.isZero())
            S.Is = Slot::Same, S.Form = S.First;
          else if (D.T.empty())
            S.Is = Slot::Counts, S.Form = T.add(S.First, T.times(T.turn(S.Now->W), D.C));
          else if (!S.Now->Open)
            S.Is = Slot::Last, S.Form = T.later(S.Now, -1);
          else {
            Left = true;
            continue;
          }
          Changed = true;
        } else if (S.Is == Slot::Last) {
          if (S.Now->Open)
            return no("a carried value depends on another one");
          if (N X = T.later(S.Now, -1); X != S.Form)
            S.Form = X, Changed = true;
        } else if (S.Now != (S.Is == Slot::Same ? S.Form : T.later(S.Form, 1)))
          return no("a carried value does not do what it seemed to do");
      }
      if (!Changed) {
        if (Left)
          return no("a carried value that is neither a counter nor the last one of something");
        // The first turn begins with something from outside. That it is what a turn before would have left is nothing one could ask for.
        return none_of(Slots, [&](const Slot &S) { return S.Is == Slot::Last && (!S.P || Looked.contains(S.P)); }) || no("a turn uses what the turn before has left");
      }
    }
    return no("the carried values are not explained");
  }
};

// -- the turn, summed up --------------------------------------------------------------------------------------------------

struct Stream { // memory that is walked through: turn t is at Root + Stride * t
  N Root;
  int64_t Stride, Lo = INT64_MAX, Hi = INT64_MIN; // bytes [Lo, Hi) belong to one turn
  bool Reads = false, Writes = false;
  void cover(int64_t A, int64_t B) { Lo = std::min(Lo, A), Hi = std::max(Hi, B); }
};
constexpr int64_t kLongestStep = 4096;

struct Block { // bytes that do not move
  N Root;
  int64_t Lo, Hi;
  bool Written;
};
struct Out { // one element that a turn writes
  unsigned Stream;
  int64_t Off;
  N Val;
};
// One entry of a table: `Bytes` at Root + Scale * Index, where data says what the index is. Only turns that take place look there.
struct Look {
  N Load, Root;
  int64_t Scale;
  N Index;
  unsigned Bytes;
  N Bound; // the index is less than this number, which does not change; or null
};
// A stream that the first phase reads: the first byte and the last one that a turn reads there in any case, and the last one that it reads at all.
struct Ask {
  unsigned Stream;
  int64_t Low, Sure, High;
  int64_t high(unsigned W, int64_t Stride) const { return High + (W - 1) * Stride; } // for a block
};

// The two nested or neighbouring elements [A, A + N) and [B, B + M) of a stream: does a turn read some of what an earlier one wrote?
bool readsBack(int64_t Write, int64_t WBytes, int64_t Read, int64_t RBytes, int64_t Step) {
  const int64_t Gap = int64_t(uint64_t(Write) - uint64_t(Read)), Width = std::abs(Step);
  if (Gap > (int64_t(1) << 40) || Gap < -(int64_t(1) << 40))
    return true; // nobody has such records, and the numbers below stay small
  const int64_t From = Step > 0 ? Gap - RBytes : -Gap - WBytes, To = Step > 0 ? Gap + WBytes : RBytes - Gap;
  const int64_t D = From < Width ? 1 : From / Width + 1; // the first turn after `From`
  return D * Width < To;
}

struct Summary {
  Terms &T;
  Function &F;
  Loop &L;
  SmallVector<Slot, 16> Slots;
  SmallVector<Cell, 16> Kept; // cells that a turn writes, with what they hold afterwards
  SmallVector<Guard, 16> Once, Count, Stop;
  SmallVector<Stream, 8> Streams;
  SmallVector<Block, 4> Blocks;
  SmallVector<Out, 8> Outs;                        // sorted by stream and offset
  DenseMap<N, std::pair<unsigned, int64_t>> Where; // load -> stream and offset
  SmallVector<Look, 4> Looks;
  SmallSetVector<N, 8> First; // the loads of the first phase
  SmallVector<Ask, 4> Asks;
  SmallVector<BasicBlock *, 4> Rejoin; // cold blocks that come back into the loop
  struct Pair {
    unsigned A, B; // areas: streams, then blocks
    bool Ask;      // when the program runs. Else the compiler knows that they are apart
  };
  SmallVector<Pair, 16> Apart, Beside; // Beside: A is one of `Looks`
  SmallVector<unsigned, 4> Sizes;      // bits of everything that the loop reads in one piece
  MapVector<Value *, N> Outer;         // values from outside that the loop uses
  unsigned Executed, Avoided;
  bool Usual;
  std::string Why, Text;

  Summary(Walker &W, AAResults &AA, DominatorTree &DT) : T(W.T), F(W.F), L(W.L), Slots(W.Slots), Executed(W.Executed), Avoided(W.Avoided), Usual(W.Usual) {
    if (!build(W, AA, DT) && Why.empty())
      Why = "not handled";
    if (!Why.empty())
      return;
    for (BasicBlock *B : L.blocks())
      for (Instruction &I : *B) {
        for (Value *V : I.operands())
          if (auto *X = dyn_cast<Instruction>(V); ((X && !L.contains(X)) || isa<Argument>(V)) && bits(V->getType()))
            Outer.insert({V, W.outer(V)});
        if (I.mayReadFromMemory())
          Sizes.push_back(isa<LoadInst>(I) ? F.getDataLayout().getTypeSizeInBits(I.getType()).getFixedValue() : 8);
      }
    raw_string_ostream(Text) << json::Value(describe(nullptr, this));
  }
  bool ok() const { return Why.empty(); }
  bool no(const Twine &X) {
    if (Why.empty())
      Why = X.str();
    return false;
  }

  // Root, stride and offset of an address that moves with the turn.
  std::optional<std::tuple<N, int64_t, int64_t>> place(N At) {
    auto M = T.moves(At);
    if (!M || M->second.isZero() || M->second.getSignificantBits() > 16)
      return std::nullopt;
    auto [Root, Off] = T.split(M->first);
    return std::tuple{Root, M->second.getSExtValue(), Off};
  }
  unsigned stream(N Root, int64_t Stride) {
    for (unsigned I = 0; I < Streams.size(); ++I)
      if (Streams[I].Root == Root && Streams[I].Stride == Stride)
        return I;
    Stream S;
    S.Root = Root, S.Stride = Stride;
    Streams.push_back(S);
    return Streams.size() - 1;
  }
  // Does one of these loads read all bytes of X?
  bool among(ArrayRef<N> Loads, N X) {
    return any_of(Loads, [&](N Y) {
      auto D = T.distance(Y->A[0], X->A[0]);
      return D && *D >= 0 && *D + X->W / 8 <= Y->W / 8;
    });
  }
  static N bare(N X) { return X->K == Op::ZExt ? X->A[0] : X; }
  // What X is made of. `Asking`: X decides whether the loop goes on, so this belongs to the first phase.
  bool visit(Walker &W, N X, bool Asking, SmallPtrSetImpl<N> &Seen) {
    if (!Seen.insert(X).second || X->K == Op::Init)
      return true;
    if (X->K != Op::Load)
      return all_of(X->A, [&](N Y) { return visit(W, Y, Asking, Seen); });
    N At = X->A[0];
    if (!among(W.Real, X))
      return no("a value from the turn before"); // one that this turn does not load itself
    if (!At->Data) {
      auto P = place(At);
      if (!P)
        return no("an address that does not move in steps");
      auto [Root, Stride, Off] = *P;
      const unsigned S = stream(Root, Stride);
      Streams[S].Reads = true, Streams[S].cover(Off, Off + X->W / 8);
      Where[X] = {S, Off};
      if (Asking)
        First.insert(X);
      return true;
    }
    if (Asking)
      return no("what stands behind a guard decides whether the loop goes on");
    Lin A = T.lin(At), Base(A.C);
    Look R{X, nullptr, 0, nullptr, X->W / 8, nullptr};
    for (auto &[Y, K] : A.T) {
      if (Y->fixed())
        Base.add(Y, K);
      else if (R.Index || !Y->Data || K.isNonPositive() || K.ugt(uint64_t(kLongestStep)))
        return no("an address that is not a table and one index");
      else
        R.Index = Y, R.Scale = K.getSExtValue();
    }
    R.Root = T.sum(Base);
    for (const Guard &G : W.Guards)
      if (G.Kind == Guard::Fact && G.Is && G.X->K == Op::ULt && G.X->A[1]->fixed() && bare(G.X->A[0]) == bare(R.Index))
        R.Bound = G.X->A[1];
    if (!R.Bound)
      if (const APInt Top = T.top(R.Index); Top.ult(1 << 16))
        R.Bound = T.num(64, Top.getZExtValue() + 1);
    Looks.push_back(R);
    return visit(W, R.Index, false, Seen);
  }
  void block(N Root, int64_t Lo, int64_t Hi, bool Written) {
    for (Block &B : Blocks)
      if (B.Root == Root) {
        B.Lo = std::min(B.Lo, Lo), B.Hi = std::max(B.Hi, Hi), B.Written |= Written;
        return;
      }
    Blocks.push_back({Root, Lo, Hi, Written});
  }

  bool build(Walker &W, AAResults &AA, DominatorTree &DT) {
    if (W.Writes.empty())
      return no("writes nothing");
    for (BasicBlock *B : L.blocks())
      if (isColdBailoutBlock(B, L) && none_of(*B, [](Instruction &I) { auto *C = dyn_cast<CallBase>(&I); return C && C->doesNotReturn(); }))
        Rejoin.push_back(B);
    for (const Guard &G : W.Guards) {
      if (G.Kind == Guard::Fact && G.X->Data)
        Stop.push_back(G);
      else if (G.X->Turns)
        Count.push_back(G);
      else
        Once.push_back(G);
    }
    for (const Guard &G : Count)
      if (G.Kind == Guard::Fact && !countable(G))
        return no("an exit whose turn cannot be computed");
    return written(W) && reads(W) && phases(W) && areas(W, AA, DT);
  }
  // What a turn writes, in numbers that are as large as those of the program, but never put together from two that it writes one by one with a gap.
  bool written(Walker &W) {
    std::map<std::pair<unsigned, int64_t>, const Write *> From;
    for (const Write &X : W.Writes) {
      auto P = place(X.At);
      if (!P)
        return no("writes to an address that does not move in steps");
      auto [Root, Stride, Off] = *P;
      const unsigned S = stream(Root, Stride);
      Streams[S].Writes = true, Streams[S].cover(Off, Off + 1);
      From[{S, Off}] = &X;
    }
    for (auto I = From.begin(); I != From.end();) {
      const auto [S, Off] = I->first;
      const Write *Byte = I->second;
      unsigned Size = 1;
      for (unsigned Try : {8u, 4u, 2u}) {
        SmallVector<N, 8> Parts;
        bool Whole = true; // the program wrote these bytes in one piece
        for (unsigned K = 0; K < Try; ++K)
          if (auto It = From.find({S, Off + K}); It != From.end())
            Parts.push_back(It->second->Val), Whole &= It->second->Word == Byte->Word && It->second->Byte == K;
        if (Parts.size() != Try)
          continue;
        N V = Whole && Byte->Word->W == 8 * Try ? Byte->Word : T.concat(Parts);
        if (V->K == Op::Concat && V != Byte->Word)
          continue;
        Outs.push_back({S, Off, V}), Size = Try;
        break;
      }
      if (Size == 1)
        Outs.push_back({S, Off, Byte->Val});
      std::advance(I, Size);
    }
    if (Outs.size() > 16)
      return no("writes too many numbers in a turn");
    for (const Out &A : Outs) // turns must not write over each other
      for (const Out &B : Outs)
        if (A.Stream == B.Stream && readsBack(A.Off, A.Val->W / 8, B.Off, B.Val->W / 8, Streams[A.Stream].Stride))
          return no("writes further than a step");
    return true;
  }
  bool reads(Walker &W) {
    SmallPtrSet<N, 32> Seen, Asked, Last;
    for (const Guard &G : Stop)
      if (!visit(W, G.X, true, Asked))
        return false;
    for (const Out &O : Outs)
      if (!visit(W, O.Val, false, Seen))
        return false;
    for (const Cell &C : W.Cells) {
      block(C.Root, C.Off, C.Off + C.Bytes, C.Written);
      if (C.Written)
        Kept.push_back(C);
    }
    // What is put right after the last fast turn is computed from what that turn has read, after it has written.
    for (const Slot &S : Slots)
      if (S.P && !visit(W, S.Now, false, Last))
        return false;
    for (const Cell &C : Kept)
      if (!visit(W, C.Val, false, Last))
        return false;
    for (N Y : Last)
      if (auto It = Where.find(Y); It != Where.end() && Streams[It->second.first].Writes)
        return no("a carried value was read from what the loop writes");
    for (auto &[X, At] : Where)
      for (const Out &O : Outs)
        if (O.Stream == At.first && readsBack(O.Off, O.Val->W / 8, At.second, X->W / 8, Streams[O.Stream].Stride))
          return no("reads what an earlier turn wrote");
    if (any_of(Streams, [](const Stream &X) { return std::abs(X.Stride) > kLongestStep; }))
      return no("steps that are too long");
    if (Streams.size() + Looks.size() > 5 || Blocks.size() > 6)
      return no("too much memory of different kinds");
    return true;
  }
  // What the first phase may look at.
  bool phases(Walker &W) {
    if (Stop.empty())
      return true;
    if (any_of(Streams, [](const Stream &X) { return X.Reads && X.Writes; })) // a block that moves back does some turns twice, and they would read what they wrote
      return no("data can end the loop, and it changes what it reads");
    for (N X : First) {
      const auto [S, Off] = Where.lookup(X);
      const int64_t Stride = Streams[S].Stride, Bytes = X->W / 8;
      if (Stride != Bytes)
        return no("data can end the loop, and what it reads does not follow each other");
      auto *A = find_if(Asks, [&, S = S](const Ask &Y) { return Y.Stream == S; });
      if (A == Asks.end())
        Asks.push_back({S, INT64_MAX, INT64_MIN, INT64_MIN}), A = &Asks.back();
      A->Low = std::min(A->Low, Off), A->High = std::max(A->High, Off + Bytes - 1);
    }
    for (Ask &A : Asks) {
      bool Low = false;
      for (N X : W.Early) // loads of the program, which may be larger than what is asked about
        if (auto P = X->A[0]->Data ? std::nullopt : place(X->A[0]); P && std::get<0>(*P) == Streams[A.Stream].Root && std::get<1>(*P) == Streams[A.Stream].Stride) {
          const int64_t From = std::get<2>(*P), To = From + X->W / 8 - 1;
          Low |= From <= A.Low && A.Low <= To;
          if (To <= A.High)
            A.Sure = std::max(A.Sure, To);
        }
      if (!Low || A.Sure < A.Low || A.High - A.Low >= kLongestStep)
        return no("data can end the loop and it is not clear what may be read");
    }
    return true;
  }
  // Memory that is written must be apart from everything else, and what is read in front of the loop must be there.
  bool areas(Walker &W, AAResults &AA, DominatorTree &DT) {
    SmallVector<std::pair<N, bool>, 12> Areas;
    for (const Stream &S : Streams)
      Areas.push_back({S.Root, S.Writes});
    for (const Block &B : Blocks)
      Areas.push_back({B.Root, B.Written});
    for (unsigned I = 0; I < Areas.size(); ++I)
      for (unsigned J = I + 1; J < Areas.size(); ++J)
        if (Areas[I].second || Areas[J].second)
          Apart.push_back({I, J, !strangers(Areas[I].first, Areas[J].first, AA)});
    for (unsigned I = 0; I < Looks.size(); ++I)
      for (unsigned J = 0; J < Areas.size(); ++J)
        if (Areas[J].second) {
          const bool Ask = !strangers(Looks[I].Root, Areas[J].first, AA);
          if (Ask && !Looks[I].Bound)
            return no("a table without an end, and perhaps the loop writes to it");
          Beside.push_back({I, J, Ask});
        }
    // Fixed addresses are read in front of the loop. The first turn reads them, too, if nothing is asked before.
    for (const Block &B : Blocks)
      if (!readable(B, DT))
        for (const Slot &S : Slots) {
          if (S.P)
            continue;
          auto [Root, Off] = T.split(S.At);
          if (Root != B.Root)
            continue;
          auto It = W.Fetched.find(S.At);
          if (It == W.Fetched.end() || It->second.first || It->second.second < S.Bytes)
            return no("state at an address that may not be read before the loop");
        }
    return true;
  }
  // The pointer that an address is based on.
  static Value *base(N X) {
    if (X->K == Op::Sym)
      return X->V->getType()->isPointerTy() ? X->V : nullptr;
    Value *R = nullptr;
    if (X->K != Op::Sum)
      return nullptr;
    for (unsigned I = 0; I < X->A.size(); ++I)
      if (X->A[I]->K == Op::Sym && X->A[I]->V->getType()->isPointerTy()) {
        if (R || !X->C[I + 1].isOne())
          return nullptr;
        R = X->A[I]->V;
      }
    return R;
  }
  static bool strangers(N X, N Y, AAResults &AA) {
    Value *A = base(X), *B = base(Y);
    return A && B && AA.isNoAlias(MemoryLocation::getBeforeOrAfter(A), MemoryLocation::getBeforeOrAfter(B));
  }
  bool readable(const Block &B, DominatorTree &DT) {
    Lin X = T.lin(B.Root);
    if (X.T.size() != 1 || X.T[0].first->K != Op::Sym || !X.T[0].second.isOne() || !X.T[0].first->V->getType()->isPointerTy() || isa<PHINode>(X.T[0].first->V))
      return false;
    const int64_t Lo = B.Lo + X.C.getSExtValue(), Hi = B.Hi + X.C.getSExtValue();
    return Lo >= 0 && isDereferenceablePointer(X.T[0].first->V, APInt(64, Hi), SimplifyQuery(F.getDataLayout(), &DT, nullptr, L.getLoopPredecessor()->getTerminator()));
  }
  bool countable(const Guard &G) {
    N X = G.X;
    if (X->K == Op::Eq)
      return !G.Is && T.moves(X->A[0]) && X->A[1]->isConst(0);
    if (X->K != Op::ULt && X->K != Op::SLt)
      return false;
    auto A = T.moves(X->A[0]), B = T.moves(X->A[1]);
    return A && B && (A->second.isZero() || B->second.isZero());
  }

  // The turn as numbered formulas, and everything else in terms of these numbers.
  DenseMap<N, unsigned> Listed; // the numbers in `Text`
  SmallVector<N, 64> Order;
  // `Names` says what the symbols are; without it they are only told apart.
  json::Object describe(function_ref<json::Value(const Value *)> Names, Summary *Keep = nullptr) const {
    DenseMap<N, unsigned> Has;
    SmallVector<N, 64> Li;
    std::function<unsigned(N)> Of = [&](N X) -> unsigned {
      if (auto It = Has.find(X); It != Has.end())
        return It->second;
      for (N Y : X->A)
        Of(Y);
      Li.push_back(X);
      return Has[X] = Li.size() - 1;
    };
    auto Num = [&](N X) { return int64_t(Of(X)); };
    json::Object O;
    json::Array SlotsJ, StreamsJ, BlocksJ, OutsJ, KeptJ, ApartJ, BesideJ, LooksJ, FirstJ, AsksJ;
    for (const Slot &S : Slots) {
      json::Object X{{"first", Num(S.First)}, {"form", Num(S.Form)}, {"now", Num(S.Now)}};
      if (S.P)
        X["phi"] = int64_t(std::distance(S.P->getParent()->begin(), S.P->getIterator()));
      else
        X["at"] = Num(S.At), X["bytes"] = int64_t(S.Bytes);
      SlotsJ.push_back(std::move(X));
    }
    auto GuardsOf = [&](ArrayRef<Guard> List) {
      json::Array R;
      for (const Guard &G : List)
        R.push_back(json::Object{{"kind", G.Kind == Guard::Fact ? "fact" : G.Kind == Guard::Unsigned ? "unsigned" : "signed"}, {"node", Num(G.X)}, {"is", G.Is}});
      return R;
    };
    O["once"] = GuardsOf(Once), O["count"] = GuardsOf(Count), O["stop"] = GuardsOf(Stop);
    for (const Stream &S : Streams)
      StreamsJ.push_back(json::Object{{"root", Num(S.Root)}, {"stride", S.Stride}, {"lo", S.Lo}, {"hi", S.Hi}, {"reads", S.Reads}, {"writes", S.Writes}});
    for (const Block &B : Blocks)
      BlocksJ.push_back(json::Object{{"root", Num(B.Root)}, {"lo", B.Lo}, {"hi", B.Hi}, {"writes", B.Written}});
    for (unsigned I = 0; I < Outs.size(); ++I) {
      if (!I || Outs[I].Stream != Outs[I - 1].Stream)
        OutsJ.push_back(json::Object{{"stream", int64_t(Outs[I].Stream)}, {"elements", json::Array()}});
      OutsJ.back().getAsObject()->getArray("elements")->push_back(json::Array{Outs[I].Off, Num(Outs[I].Val)});
    }
    for (const Cell &C : Kept)
      KeptJ.push_back(json::Object{{"root", Num(C.Root)}, {"off", C.Off}, {"now", Num(C.Val)}});
    for (const Pair &P : Apart)
      ApartJ.push_back(json::Array{int64_t(P.A), int64_t(P.B), P.Ask});
    for (const Pair &P : Beside)
      BesideJ.push_back(json::Array{int64_t(P.A), int64_t(P.B), P.Ask});
    for (const Look &X : Looks)
      LooksJ.push_back(json::Object{{"load", Num(X.Load)}, {"root", Num(X.Root)}, {"scale", X.Scale}, {"index", Num(X.Index)}, {"bytes", int64_t(X.Bytes)}, {"bound", X.Bound ? json::Value(Num(X.Bound)) : json::Value(nullptr)}});
    for (N X : First)
      FirstJ.push_back(Num(X));
    for (const Ask &A : Asks)
      AsksJ.push_back(json::Object{{"stream", int64_t(A.Stream)}, {"low", A.Low}, {"sure", A.Sure}, {"high", A.High + 1}});
    O["slots"] = std::move(SlotsJ), O["streams"] = std::move(StreamsJ), O["blocks"] = std::move(BlocksJ), O["outs"] = std::move(OutsJ), O["kept"] = std::move(KeptJ);
    O["apart"] = std::move(ApartJ), O["beside"] = std::move(BesideJ), O["looks"] = std::move(LooksJ), O["first"] = std::move(FirstJ), O["asks"] = std::move(AsksJ);
    // Turns of other kinds have these, and turns.py reads all of them.
    O["late"] = json::Array(), O["tables"] = json::Array(), O["scratch"] = json::Array(), O["paged"] = nullptr, O["copy"] = false;
    if (Names) { // values from outside that the loop uses, for whoever reads the loop on his own
      json::Array Live;
      for (auto &[V, X] : Outer)
        Live.push_back(json::Object{{"what", Names(V)}, {"node", Num(X)}});
      O["live"] = std::move(Live);
    }
    json::Array Nodes;
    unsigned Syms = 0;
    for (N X : Li) {
      json::Array A, C;
      for (N Y : X->A)
        A.push_back(int64_t(Has[Y]));
      for (const APInt &Y : X->C)
        C.push_back(toString(Y, 10, false));
      json::Object E{{"op", kOpNames[int(X->K)]}, {"w", int64_t(X->W)}, {"a", std::move(A)}, {"c", std::move(C)}};
      if (X->K == Op::Sym)
        E["of"] = Names ? Names(X->V) : json::Value(int64_t(Syms++));
      Nodes.push_back(std::move(E));
    }
    O["nodes"] = std::move(Nodes);
    if (Keep)
      Keep->Listed = Has, Keep->Order = Li;
    return O;
  }
};

// All ways through a turn. The one that reads from most places that move is taken, and of those the shortest, as in evis_vec_symbolic.cpp.
std::unique_ptr<Summary> understand(Terms &T, LoopSite &S) {
  Loop &L = S.L;
  unsigned Size = 0;
  bool Writes = false;
  for (BasicBlock *B : L.blocks()) {
    Size += B->size();
    for (Instruction &I : *B)
      Writes |= isa<StoreInst>(I) || isa<MemIntrinsic>(I);
  }
  auto No = [&](const Twine &Why) {
    S.fail(Why);
    return nullptr;
  };
  if (!Writes)
    return No("writes nothing");
  if (Size > 1500)
    return No("a large loop");
  if (!L.isInnermost())
    return No("a loop with a loop inside");
  if (!L.getLoopPredecessor())
    return No("more than one way into the loop");
  if (Instruction *E = L.getLoopPredecessor()->getTerminator(); !isa<UncondBrInst>(E) && !(isa<CondBrInst>(E) && E->getSuccessor(0) != E->getSuccessor(1)))
    return No("the way into the loop is not a branch");
  Walker W(T, S.F, L);
  std::unique_ptr<Summary> Best;
  std::string Why;
  auto Rank = [](const Summary &S) { return std::pair{-count_if(S.Streams, [](const Stream &X) { return X.Reads; }), long(S.Executed)}; };
  for (unsigned Try = 0; Try < 64; ++Try) {
    if (W.explain()) {
      auto X = std::make_unique<Summary>(W, *S.AA, S.DT);
      if (!X->ok()) {
        if (Why.empty())
          Why = X->Why;
      } else if (!Best || Rank(*X) < Rank(*Best))
        Best = std::move(X);
    } else if (!W.Undecided && Why.empty())
      Why = W.Why;
    while (!W.Ways.empty() && W.Ways.back().second)
      W.Ways.pop_back();
    if (W.Ways.empty())
      break;
    W.Ways.back().second = 1;
  }
  if (!Best)
    return No(Why.empty() ? Twine("no way through a turn can be repeated") : Twine(Why));
  if (!Best->Avoided)
    return No("no cold path");
  return Best;
}

// -- formulas as code ---------------------------------------------------------------------------------------------

Type *vec(IR &B, unsigned Lanes, unsigned W) { return FixedVectorType::get(B.getIntNTy(W), Lanes); }
Type *real(IR &B, unsigned W) { return W == 32 ? B.getFloatTy() : B.getDoubleTy(); }

// The operations that numbers and vectors of numbers share. `Lanes` = 0: plain numbers.
struct Maker {
  IR &B;
  unsigned Lanes;
  Type *ints(unsigned W) { return Lanes ? vec(B, Lanes, W) : B.getIntNTy(W); }
  Type *reals(unsigned W) { return Lanes ? (Type *)FixedVectorType::get(real(B, W), Lanes) : real(B, W); }
  Value *constant(const APInt &C) { return ConstantInt::get(ints(C.getBitWidth()), C); }

  Value *operator()(N X, function_ref<Value *(N)> Get) {
    unsigned W = X->W;
    auto A = [&](unsigned I) { return Get(X->A[I]); };
    auto R = [&](unsigned I) { return B.CreateBitCast(A(I), reals(X->A[I]->W)); };
    auto Bits = [&](Value *V) { return B.CreateBitCast(V, ints(W)); };
    switch (X->K) {
    case Op::Const: return constant(X->C[0]);
    case Op::Sum: {
      Value *S = nullptr;
      for (bool Minus : {false, true}) // what is subtracted comes last, so that there is something to subtract it from
        for (unsigned I = 0; I < X->A.size(); ++I) {
          APInt K = X->C[I + 1];
          bool Down = K.isAllOnes() || (K.isNegative() && (-K).isPowerOf2() && W > 1);
          if (Down != Minus)
            continue;
          if (Down)
            K = -K;
          Value *V = A(I);
          if (!K.isOne())
            V = K.isPowerOf2() ? B.CreateShl(V, constant(APInt(W, K.logBase2()))) : B.CreateMul(V, constant(K));
          S = Down ? (S ? B.CreateSub(S, V) : B.CreateNeg(V)) : (S ? B.CreateAdd(S, V) : V);
        }
      return X->C[0].isZero() ? S : B.CreateAdd(S, constant(X->C[0]));
    }
    case Op::Mul: return B.CreateMul(A(0), A(1));
    case Op::And: return B.CreateAnd(A(0), A(1));
    case Op::Or: return B.CreateOr(A(0), A(1));
    case Op::Xor: return B.CreateXor(A(0), A(1));
    case Op::Not: return B.CreateNot(A(0));
    case Op::Shl: return B.CreateShl(A(0), A(1));
    case Op::LShr: return B.CreateLShr(A(0), A(1));
    case Op::AShr: return B.CreateAShr(A(0), A(1));
    case Op::ZExt: return B.CreateZExt(A(0), ints(W));
    case Op::SExt: return B.CreateSExt(A(0), ints(W));
    case Op::Ext: {
      Value *V = A(0);
      if (!X->C[0].isZero())
        V = B.CreateLShr(V, constant(APInt(X->A[0]->W, X->C[0].getZExtValue())));
      return B.CreateTrunc(V, ints(W));
    }
    case Op::Concat: {
      Value *S = nullptr;
      unsigned At = 0;
      for (unsigned I = 0; I < X->A.size(); ++I) {
        Value *V = B.CreateZExt(A(I), ints(W));
        if (At)
          V = B.CreateShl(V, constant(APInt(W, At)));
        S = S ? B.CreateOr(S, V) : V;
        At += X->A[I]->W;
      }
      return S;
    }
    case Op::Eq: return B.CreateICmpEQ(A(0), A(1));
    case Op::ULt: return B.CreateICmpULT(A(0), A(1));
    case Op::SLt: return B.CreateICmpSLT(A(0), A(1));
    case Op::Select: return B.CreateSelect(A(0), A(1), A(2));
    case Op::UMin: return B.CreateBinaryIntrinsic(Intrinsic::umin, A(0), A(1));
    case Op::UMax: return B.CreateBinaryIntrinsic(Intrinsic::umax, A(0), A(1));
    case Op::SMin: return B.CreateBinaryIntrinsic(Intrinsic::smin, A(0), A(1));
    case Op::SMax: return B.CreateBinaryIntrinsic(Intrinsic::smax, A(0), A(1));
    case Op::FAdd: return Bits(B.CreateFAdd(R(0), R(1)));
    case Op::FSub: return Bits(B.CreateFSub(R(0), R(1)));
    case Op::FMul: return Bits(B.CreateFMul(R(0), R(1)));
    case Op::FDiv: return Bits(B.CreateFDiv(R(0), R(1)));
    case Op::FSqrt: return Bits(B.CreateUnaryIntrinsic(Intrinsic::sqrt, R(0)));
    case Op::FMA: return Bits(B.CreateIntrinsic(Intrinsic::fma, {reals(W)}, {R(0), R(1), R(2)}));
    case Op::FPExt: return Bits(B.CreateFPExt(R(0), reals(W)));
    case Op::FPTrunc: return Bits(B.CreateFPTrunc(R(0), reals(W)));
    case Op::SIToFP: return Bits(B.CreateSIToFP(A(0), reals(W)));
    case Op::UIToFP: return Bits(B.CreateUIToFP(A(0), reals(W)));
    case Op::FCmp: return B.CreateFCmp(CmpInst::Predicate(X->C[0].getZExtValue()), R(0), R(1));
    default: return nullptr;
    }
  }
};

// Plain numbers at one turn. What comes from outside is taken in front of the loop, and frozen: the new code looks at values that the loop might have
// left alone, and a branch on poison is undefined. Where the loop does look, frozen or not is the same.
struct Outside {
  IR B; // in front of everything else
  DenseMap<Value *, Value *> Frozen;
  DenseMap<N, Value *> Loaded;
  DenseMap<Value *, Value *> Begins; // a phi of the header -> what it begins with this time

  explicit Outside(Instruction *Where) : B(Where) {}
  Value *get(Value *V) {
    if (Value *X = Begins.lookup(V))
      V = X;
    if (isGuaranteedNotToBeUndefOrPoison(V))
      return V;
    Value *&F = Frozen[V];
    return F ? F : F = B.CreateFreeze(V);
  }
};

struct Scalars {
  IR &B;
  Terms &T;
  Outside &Out;
  Value *Time; // the turn, or null where nothing depends on it
  DenseMap<N, Value *> Memo = DenseMap<N, Value *>();

  static bool isPointer(N X) { return X->W == 64 && Summary::base(X); } // one pointer from outside and a number
  Value *ptr(N X) {
    Value *V = Summary::base(X);
    if (!V)
      return B.CreateIntToPtr((*this)(X), B.getPtrTy());
    Lin Rest = T.lin(X);
    erase_if(Rest.T, [&](auto &Y) { return Y.first->K == Op::Sym && Y.first->V == V; });
    N By = T.sum(Rest);
    return By->isConst(0) ? Out.get(V) : B.CreateGEP(B.getInt8Ty(), Out.get(V), (*this)(By));
  }
  Value *operator()(N X) {
    if (Value *V = Memo.lookup(X))
      return V;
    Value *V;
    if (X->K == Op::Sym) {
      V = Out.get(X->V);
      if (V->getType()->isPointerTy())
        V = B.CreatePtrToInt(V, B.getInt64Ty());
      else if (V->getType()->isFloatingPointTy())
        V = B.CreateBitCast(V, B.getIntNTy(X->W));
    } else if (X->K == Op::Init) {
      Value *&L = Out.Loaded[X];
      if (!L) {
        Scalars Fixed{Out.B, T, Out, nullptr};
        L = Out.B.CreateFreeze(Out.B.CreateAlignedLoad(B.getIntNTy(X->W), Fixed.ptr(X->A[0]), Align(1)));
      }
      V = L;
    } else if (X->K == Op::Turn)
      V = B.CreateTrunc(Time, B.getIntNTy(X->W));
    else if (X->K == Op::Load)
      V = B.CreateFreeze(B.CreateAlignedLoad(B.getIntNTy(X->W), ptr(X->A[0]), Align(1)));
    else
      V = Maker{B, 0}(X, [&](N Y) { return (*this)(Y); });
    return Memo[X] = V;
  }
};

// W turns at once: `ask`, then a branch, then `act`. `Setup` stands in front of the fast loop, `B` in it.
struct Lanes {
  IR &Setup, &B;
  const Summary &S;
  unsigned W;
  using ByNode = std::function<Value *(N)>;
  using ByNumber = std::function<Value *(unsigned)>;
  ByNode Fixed;                // a number that does not change, made in front of the loop
  ByNumber Stream, Table;      // the address of byte 0 of a stream at the first of these turns; that of one of `Looks` for index 0
  Value *Time;                 // the first of these turns
  bool Acting = false;         // the second phase has begun
  std::string Why;
  DenseMap<N, Value *> Memo;
  std::map<std::pair<N, unsigned>, Value *> Ones; // see `one`

  Lanes(IR &Setup, IR &B, const Summary &S, unsigned W, ByNode Fixed, ByNumber Stream, ByNumber Table, Value *Time)
      : Setup(Setup), B(B), S(S), W(W), Fixed(std::move(Fixed)), Stream(std::move(Stream)), Table(std::move(Table)), Time(Time) {}

  Value *no(const Twine &X) {
    if (Why.empty())
      Why = X.str();
    return nullptr;
  }
  Value *at(Value *P, int64_t Off) { return Off ? B.CreateGEP(B.getInt8Ty(), P, B.getInt64(Off)) : P; }

  // One instruction that loads `Size` from P. LLVM knows only that it reads.
  CallInst *found(const char *Text, const char *Where, Type *Result, Type *Size, Value *P) {
    auto *Ty = FunctionType::get(Result, {B.getPtrTy()}, false);
    CallInst *C = B.CreateCall(Ty, InlineAsm::get(Ty, Text, (Twine(Where) + ",*m,~{dirflag},~{fpsr},~{flags}").str(), false, false, InlineAsm::AD_Intel), {P});
    C->addParamAttr(0, Attribute::get(B.getContext(), Attribute::ElementType, Size));
    C->setOnlyReadsMemory();
    C->setDoesNotThrow();
    C->addFnAttr(Attribute::WillReturn);
    return C;
  }
  // Bytes that may lie behind the end of an object, though never in a page without any byte that the loop reads. LLVM IR has no such load, hence the
  // assembly. It also keeps LLVM from moving anything of the second phase up here: what it cannot read it cannot combine.
  Value *peek(Value *P, unsigned Size) {
    if (Size > 32) {
      SmallVector<Value *, 8> Parts;
      for (unsigned I = 0; I < Size; I += 32)
        Parts.push_back(peek(at(P, I), 32));
      return concatenateVectors(B, Parts);
    }
    const char *Text = Size == 32 ? "vmovdqu $0, ymmword ptr $1" : Size == 16 ? "vmovdqu $0, xmmword ptr $1" : Size == 8 ? "vmovq $0, qword ptr $1" : "vmovd $0, dword ptr $1";
    CallInst *C = found(Text, "=x", vec(B, std::max(Size, 16u), 8), vec(B, Size, 8), P);
    return Size >= 16 ? (Value *)C : B.CreateShuffleVector(C, to_vector(seq<int>(0, Size)));
  }
  // Does the program read this number in one piece? If not, a part of it may be poison, and in a larger number that would spoil the bytes beside it.
  bool whole(N X) const {
    return X->W == 8 || all_of(S.Sizes, [&](unsigned Size) { return Size >= X->W; });
  }
  // A number of a turn that takes place, as the program loads it. Bytes that were never written may be another number each time LLVM looks at the load, or
  // poison, and the proofs take what is loaded for one number. So every load is frozen, also one that is used once: the instructions are the same.
  Value *number(N X, Value *P) {
    if (whole(X))
      return B.CreateFreeze(B.CreateAlignedLoad(B.getIntNTy(X->W), P, Align(1)));
    return B.CreateBitCast(B.CreateFreeze(B.CreateAlignedLoad(vec(B, X->W / 8, 8), P, Align(1))), B.getIntNTy(X->W));
  }
  // A number that the first phase has asked about. An ordinary load of the same bytes may give LLVM another number, if they were never written, and then
  // nobody would have asked about that one. So this is what the machine finds there, as in `peek`.
  Value *asked(N X, Value *P) {
    const char *Text = X->W == 64 ? "mov $0, qword ptr $1" : X->W == 32 ? "mov ${0:k}, dword ptr $1" : X->W == 16 ? "movzx ${0:k}, word ptr $1" : "movzx ${0:k}, byte ptr $1";
    CallInst *C = found(Text, "=r", B.getInt64Ty(), B.getIntNTy(X->W), P);
    if (X->W < 64)
      C->addRangeRetAttr(ConstantRange(APInt(64, 0), APInt::getOneBitSet(64, X->W)));
    return B.CreateTrunc(C, B.getIntNTy(X->W));
  }

  // The value of X in one turn, computed by itself. Only in the second phase, when it is known that this turn takes place.
  Value *one(N X, unsigned Lane) {
    if (X->fixed())
      return Fixed(X);
    if (Value *V = Ones[{X, Lane}])
      return V;
    Value *V;
    if (X->K == Op::Turn)
      V = B.CreateTrunc(B.CreateAdd(Time, B.getInt64(Lane)), B.getIntNTy(X->W));
    else if (X->K == Op::Load && X->A[0]->Data)
      V = look(X, Lane);
    else if (X->K == Op::Load) {
      const auto [I, Off] = S.Where.lookup(X);
      Value *P = at(Stream(I), Off + int64_t(Lane) * S.Streams[I].Stride);
      V = S.First.contains(X) ? asked(X, P) : number(X, P);
    } else
      V = Maker{B, 0}(X, [&](N Y) { return one(Y, Lane); });
    return Ones[{X, Lane}] = V;
  }
  Value *look(N X, unsigned Lane) {
    const Look *It = find_if(S.Looks, [&](const Look &Y) { return Y.Load == X; });
    Value *Far = B.CreateZExtOrTrunc(one(It->Index, Lane), B.getInt64Ty());
    if (It->Scale != 1)
      Far = B.CreateMul(Far, B.getInt64(It->Scale));
    return number(X, B.CreateGEP(B.getInt8Ty(), Table(unsigned(It - S.Looks.begin())), Far));
  }
  // The same number of each turn.
  Value *load(N X) {
    const bool Data = X->A[0]->Data;
    const auto [I, Off] = Data ? std::pair<unsigned, int64_t>() : S.Where.lookup(X);
    const int64_t Step = Data ? 0 : S.Streams[I].Stride, Size = X->W / 8;
    if (S.First.contains(X) && !Acting) // `Summary::phases`: these follow each other
      return B.CreateBitCast(peek(at(Stream(I), Off), W * Size), vec(B, W, X->W));
    if (!Acting)
      return no("a load of the second phase in the first one");
    if (std::abs(Step) == Size) {
      Value *V = B.CreateAlignedLoad(vec(B, W * Size, 8), at(Stream(I), Step > 0 ? Off : Off + (W - 1) * Step), Align(1));
      V = B.CreateBitCast(B.CreateFreeze(V), vec(B, W, X->W));
      return Step > 0 ? V : B.CreateVectorReverse(V);
    }
    Value *V = PoisonValue::get(vec(B, W, X->W));
    for (unsigned Lane = 0; Lane < W; ++Lane)
      V = B.CreateInsertElement(V, one(X, Lane), Lane);
    return V;
  }

  static bool odd(N X) { return X->W != 1 && X->W != 8 && X->W != 16 && X->W != 32 && X->W != 64; }
  Value *splat(Value *V) { return Setup.CreateVectorSplat(W, V); }
  Value *get(N X) {
    if (Value *V = Memo.lookup(X))
      return V;
    if (odd(X))
      return no("numbers of an odd width");
    Value *V = nullptr;
    if (X->isConst())
      V = ConstantInt::get(vec(B, W, X->W), X->C[0]);
    else if (X->fixed())
      V = splat(Fixed(X));
    else if (X->K == Op::Turn) {
      SmallVector<Constant *, 32> C;
      for (unsigned I = 0; I < W; ++I)
        C.push_back(ConstantInt::get(B.getIntNTy(X->W), I));
      V = B.CreateAdd(B.CreateVectorSplat(W, B.CreateTrunc(Time, B.getIntNTy(X->W))), ConstantVector::get(C));
    } else if (X->K == Op::Load)
      V = load(X);
    else if (X->K == Op::ULt && X->A[0]->K == Op::ZExt && X->A[1]->fixed() && !odd(X->A[0]->A[0])) {
      // A small number x is less than n if x <= min(n - 1, the largest one of its size) and n is not 0. That needs no wide lanes.
      N Small = X->A[0]->A[0];
      Value *I = get(Small);
      if (!I)
        return nullptr;
      Value *End = Fixed(X->A[1]), *Most = Setup.CreateSub(End, ConstantInt::get(End->getType(), 1));
      Most = Setup.CreateTrunc(Setup.CreateBinaryIntrinsic(Intrinsic::umin, Most, ConstantInt::get(End->getType(), APInt::getLowBitsSet(X->A[1]->W, Small->W))), Setup.getIntNTy(Small->W));
      V = B.CreateAnd(B.CreateICmpULE(I, splat(Most)), splat(Setup.CreateICmpNE(End, ConstantInt::get(End->getType(), 0))));
    } else {
      for (N Y : X->A)
        if (!get(Y))
          return nullptr;
      V = Maker{B, W}(X, [&](N Y) { return get(Y); });
    }
    if (!V)
      return no("a value that has no form in lanes");
    return Memo[X] = V;
  }

  // The first phase: does one of these turns leave the loop because of data? Null if there is nothing to ask, or `Why`.
  Value *ask() {
    Value *Any = nullptr;
    for (const Guard &G : S.Stop) {
      Value *V = get(G.X);
      if (!V)
        return nullptr;
      // Behind a turn that leaves there may be anything, also a shift by too much. It must not spoil what is known about the others.
      V = B.CreateFreeze(G.Is ? B.CreateNot(V) : V);
      Any = Any ? B.CreateOr(Any, V) : V;
    }
    return Any ? B.CreateICmpNE(B.CreateBitCast(Any, B.getIntNTy(W)), B.getIntN(W, 0)) : nullptr;
  }
  // The second phase, for turns that all take place: the values first, then the stores.
  bool act() {
    Acting = true;
    SmallVector<SmallVector<Value *, 1>, 8> Values;
    for (const Out &O : S.Outs) {
      Values.emplace_back();
      if (O.Val->K == Op::Load && O.Val->A[0]->Data) { // they come one by one and may go one by one
        for (unsigned Lane = 0; Lane < W; ++Lane)
          Values.back().push_back(one(O.Val, Lane));
        continue;
      }
      Values.back().push_back(get(O.Val));
      if (!Values.back()[0])
        return false;
    }
    for (auto [O, V] : zip_equal(S.Outs, Values)) {
      Value *Base = Stream(O.Stream);
      const int64_t Step = S.Streams[O.Stream].Stride;
      if (V.size() == 1 && std::abs(Step) == O.Val->W / 8) {
        B.CreateAlignedStore(Step > 0 ? V[0] : B.CreateVectorReverse(V[0]), at(Base, Step > 0 ? O.Off : O.Off + (W - 1) * Step), Align(1));
        continue;
      }
      for (unsigned Lane = 0; Lane < W; ++Lane) // what lies between may belong to another thread, so no vector is stored
        B.CreateAlignedStore(V.size() == 1 ? B.CreateExtractElement(V[0], Lane) : V[Lane], at(Base, O.Off + int64_t(Lane) * Step), Align(1));
    }
    return true;
  }
};

bool fits(const TargetFeatures &Has) { return Has.has(Feat_AVX2); }

// The page of every byte that the first phase looks at: for each stream the last byte that the first turn reads in any case, and the last one that the
// block reads. If these two are in one page then all bytes are in a page that the loop itself touches.
struct Page {
  IR &B;
  const Summary &S;
  unsigned W;
  using Ends = SmallVector<std::pair<Value *, Value *>, 4>;

  Ends ends(function_ref<Value *(unsigned)> Start) const { // the address of byte 0 of a stream at the first turn of the block
    Ends R;
    for (const Ask &A : S.Asks) {
      Value *P = Start(A.Stream);
      R.push_back({B.CreateAdd(P, B.getInt64(A.Sure)), B.CreateAdd(P, B.getInt64(A.high(W, S.Streams[A.Stream].Stride)))});
    }
    return R;
  }
  Value *near(const Ends &E) const {
    Value *Any = nullptr;
    for (auto &[Sure, Far] : E) {
      Value *X = B.CreateXor(Sure, Far);
      Any = Any ? B.CreateOr(Any, X) : X;
    }
    return B.CreateICmpULT(Any, B.getInt64(4096));
  }
  // So many turns earlier nothing would reach into the next page.
  Value *by(const Ends &E) const {
    Value *Most = B.getInt64(0);
    for (auto [A, X] : zip_equal(S.Asks, E)) {
      Value *Over = B.CreateLShr(B.CreateAnd(X.second, B.getInt64(4095)), B.getInt64(Log2_64(S.Streams[A.Stream].Stride)));
      Value *Mine = B.CreateSelect(B.CreateICmpULT(B.CreateXor(X.first, X.second), B.getInt64(4096)), B.getInt64(0), B.CreateAdd(Over, B.getInt64(1)));
      Most = B.CreateBinaryIntrinsic(Intrinsic::umax, Most, Mine);
    }
    return Most;
  }
  // Are these turns there, fewer than a block, and is all well then?
  Value *fine(const Ends &E, Value *Done, Value *By) const {
    Ends Then;
    for (auto [A, X] : zip_equal(S.Asks, E)) {
      Value *Back = B.CreateMul(By, B.getInt64(S.Streams[A.Stream].Stride));
      Then.push_back({B.CreateSub(X.first, Back), B.CreateSub(X.second, Back)});
    }
    return B.CreateAnd(B.CreateAnd(B.CreateICmpUGE(Done, By), B.CreateICmpULT(By, B.getInt64(W))), near(Then));
  }
};

// How many turns pass before a guard fails, at least. Exact as long as nothing wraps around, and never too many.
Value *turnsUntil(IR &B, Scalars &At, const Guard &G) {
  Terms &T = At.T;
  Type *I64 = B.getInt64Ty();
  auto Wide = [&](Value *V) { return B.CreateZExt(V, I64); };
  auto Over = [&](Value *V, const APInt &D) { return D.isOne() ? V : B.CreateUDiv(V, ConstantInt::get(B.getContext(), D)); };
  auto Num = [&](const APInt &X) { return ConstantInt::get(B.getContext(), X); };
  // Turns t = 0, 1, .. with D * t <= Room, if `Has`. The last + 1 can only wrap to 0, which is safe.
  auto Upto = [&](Value *Has, Value *Room, const APInt &D) {
    Value *R = B.CreateAdd(Wide(Over(Room, D)), B.getInt64(1));
    return Has ? B.CreateSelect(Has, R, B.getInt64(0)) : R;
  };
  if (G.Kind != Guard::Fact) { // Base + D * t stays inside of the numbers of this width
    auto [Base, D] = *T.moves(G.X);
    if (G.Kind == Guard::Signed)
      Base = T.add(Base, T.num(APInt::getSignMask(Base->W)));
    Value *X = At(Base);
    return D.isNegative() ? Upto(nullptr, X, -D) : Upto(nullptr, B.CreateNot(X), D);
  }
  if (G.X->K == Op::Eq) { // Base + D * t is not 0
    auto [Base, D] = *T.moves(G.X->A[0]);
    return D.isNegative() ? Wide(Over(At(Base), -D)) : Wide(Over(At(T.sub(T.num(Base->W, 0), Base)), D));
  }
  N X = G.X->A[0], Y = G.X->A[1];
  if (G.X->K == Op::SLt) { // as unsigned numbers with another zero
    N Zero = T.num(APInt::getSignMask(X->W));
    X = T.add(X, Zero), Y = T.add(Y, Zero);
  }
  auto [A, DA] = *T.moves(X);
  auto [C, DC] = *T.moves(Y);
  Value *VA = At(A), *VC = At(C), *One = Num(APInt(A->W, 1));
  if (G.Is) { // A < C
    Value *Has = B.CreateICmpULT(VA, VC);
    if (!DA.isZero())
      return DA.isNegative() ? Upto(Has, VA, -DA) : Upto(Has, B.CreateSub(B.CreateSub(VC, VA), One), DA);
    return DC.isNegative() ? Upto(Has, B.CreateSub(B.CreateSub(VC, VA), One), -DC) : Upto(Has, B.CreateNot(VC), DC);
  }
  Value *Has = B.CreateICmpUGE(VA, VC); // A >= C
  if (!DA.isZero())
    return DA.isNegative() ? Upto(Has, B.CreateSub(VA, VC), -DA) : Upto(Has, B.CreateNot(VA), DA);
  return DC.isNegative() ? Upto(Has, VC, -DC) : Upto(Has, B.CreateSub(VA, VC), DC);
}

// The turns that all counting conditions allow. The clamp keeps sizes from wrapping: all steps together are less than 2^63 bytes.
Value *turnsOf(IR &B, const Summary &S, Scalars &At) {
  const bool Long = any_of(S.Streams, [](const Stream &X) { return std::abs(X.Stride) > 64; });
  static_assert(kLongestStep <= 1 << 12);
  Value *Turns = B.getInt64(int64_t(1) << (Long ? 50 : 56));
  for (const Guard &G : S.Count)
    Turns = B.CreateBinaryIntrinsic(Intrinsic::umin, Turns, turnsUntil(B, At, G));
  return Turns;
}
constexpr int64_t kMostEntries = int64_t(1) << 40; // of a table whose place is asked for

// Everything that has to be true once, for `Turns` >= 1 turns.
Value *conditions(IR &B, const Summary &S, Scalars &Now, Value *Turns) {
  Value *Ok = B.getTrue();
  for (const Guard &G : S.Once) {
    Value *V = Now(G.X);
    Ok = B.CreateAnd(Ok, G.Is ? V : B.CreateNot(V));
  }
  // The bytes of each area that these turns touch.
  SmallVector<std::pair<Value *, Value *>, 12> Areas, Tables;
  Value *Before = B.CreateSub(Turns, B.getInt64(1));
  for (const Stream &X : S.Streams) {
    Value *Far = B.CreateMul(Before, B.getInt64(std::abs(X.Stride))), *From = B.CreateAdd(Now(X.Root), B.getInt64(X.Lo));
    Areas.push_back({X.Stride > 0 ? From : B.CreateSub(From, Far), B.CreateAdd(Far, B.getInt64(X.Hi - X.Lo))});
  }
  for (const Block &X : S.Blocks)
    Areas.push_back({B.CreateAdd(Now(X.Root), B.getInt64(X.Lo)), B.getInt64(X.Hi - X.Lo)});
  for (const Summary::Pair &P : S.Apart)
    if (P.Ask)
      Ok = B.CreateAnd(Ok, emitApart(B, Areas[P.A].first, Areas[P.A].second, Areas[P.B].first, Areas[P.B].second));
  for (const Summary::Pair &P : S.Beside)
    if (P.Ask) {
      const Look &X = S.Looks[P.A];
      Value *Count = B.CreateZExt(Now(X.Bound), B.getInt64Ty());
      Ok = B.CreateAnd(Ok, B.CreateICmpULE(Count, B.getInt64(kMostEntries)));
      Ok = B.CreateAnd(Ok, emitApart(B, Now(X.Root), B.CreateAdd(B.CreateMul(Count, B.getInt64(X.Scale)), B.getInt64(X.Bytes)), Areas[P.B].first, Areas[P.B].second));
    }
  return Ok;
}

// Blocks in functions of their own, to be compiled and proved: i32 f(ptr numbers, ptr stream0, .., ptr table0, ..). The numbers that do not change are
// read from `numbers`, 8 bytes each. Returns 1, after the first phase, if a turn would leave because of data; and 0 after the second one.
json::Value sample(Module &K, const Function &Like, const Summary &S, unsigned W, const std::string &Name) {
  LLVMContext &C = K.getContext();
  const unsigned Count = S.Streams.size() + S.Looks.size();
  SmallVector<Type *, 6> Args(Count + 1, PointerType::get(C, 0));
  Function *F = Function::Create(FunctionType::get(Type::getInt32Ty(C), Args, false), GlobalValue::ExternalLinkage, Name, K);
  F->setDoesNotThrow();
  for (const char *X : {"target-cpu", "target-features"})
    if (Like.hasFnAttribute(X)) // -Ctarget-cpu=x86-64-v3 sets the first one alone
      F->addFnAttr(Like.getFnAttribute(X));
  for (unsigned I = 1; I <= Count; ++I)
    F->addParamAttr(I, Attribute::NoAlias); // the program has made sure of it
  BasicBlock *Entry = BasicBlock::Create(C, "", F), *First = BasicBlock::Create(C, "ask", F);
  IR Setup(Entry), B(First);
  Setup.SetInsertPoint(Setup.CreateBr(First));
  SmallVector<N, 8> Numbers;
  DenseMap<N, Value *> Got;
  auto Number = [&](N X) {
    Value *&V = Got[X];
    if (!V) {
      V = Setup.CreateAlignedLoad(Setup.getIntNTy(std::max(X->W, 8u)), Setup.CreateGEP(Setup.getInt8Ty(), F->getArg(0), Setup.getInt64(8 * Numbers.size())), Align(1));
      V = Setup.CreateTrunc(V, Setup.getIntNTy(X->W));
      Numbers.push_back(X);
    }
    return V;
  };
  Lanes Do(Setup, B, S, W, Number, [&](unsigned I) { return F->getArg(1 + I); }, [&](unsigned I) { return F->getArg(1 + S.Streams.size() + I); }, nullptr);
  Do.Time = Number(S.T.turn());
  if (Value *Stop = Do.ask()) {
    BasicBlock *Go = BasicBlock::Create(C, "act", F), *Leave = BasicBlock::Create(C, "leave", F);
    B.CreateCondBr(Stop, Leave, Go);
    B.SetInsertPoint(Leave);
    B.CreateRet(B.getInt32(1));
    B.SetInsertPoint(Go);
  }
  if (!Do.Why.empty() || !Do.act()) {
    F->eraseFromParent();
    return Do.Why;
  }
  B.CreateRet(B.getInt32(0));
  json::Array Nums, Asks; // as in the text of the turn; -1 is the number of the first turn
  for (N X : Numbers)
    Nums.push_back(X->K == Op::Turn ? -1 : int64_t(S.Listed.lookup(X)));
  for (const Ask &A : S.Asks)
    Asks.push_back(json::Array{int64_t(A.Stream), A.Low, A.high(W, S.Streams[A.Stream].Stride) + 1});
  return json::Object{{"name", Name}, {"lanes", int64_t(W)}, {"numbers", std::move(Nums)}, {"asks", std::move(Asks)}};
}

// A function without branches that returns an i64, to be read and proved. Its arguments are 8 bytes each behind one pointer.
template <class Make> json::Value reading(Module &K, const std::string &Name, Make &&Of) {
  LLVMContext &C = K.getContext();
  Function *F = Function::Create(FunctionType::get(Type::getInt64Ty(C), {PointerType::get(C, 0)}, false), GlobalValue::ExternalLinkage, Name, K);
  IR B(BasicBlock::Create(C, "", F));
  Instruction *End = B.CreateRet(B.getInt64(0));
  B.SetInsertPoint(End);
  json::Array Nums;
  auto Number = [&](int64_t What) {
    Value *V = B.CreateAlignedLoad(B.getInt64Ty(), B.CreateGEP(B.getInt8Ty(), F->getArg(0), B.getInt64(8 * Nums.size())), Align(1));
    Nums.push_back(What);
    return V;
  };
  Value *R = Of(B, End, Number);
  End->eraseFromParent();
  B.SetInsertPoint(&F->getEntryBlock());
  B.CreateRet(R);
  return json::Object{{"name", Name}, {"numbers", std::move(Nums)}};
}
// How many turns the program lets the fast loop have, 0 if it does not enter it.
json::Value entrance(Module &K, Summary &S, unsigned W, const std::string &Name) {
  return reading(K, Name, [&](IR &B, Instruction *End, auto Number) {
    Outside None(End);
    Scalars At{B, S.T, None, nullptr};
    for (N X : S.Order)
      if (X->K == Op::Sym || X->K == Op::Init)
        At.Memo[X] = B.CreateTrunc(Number(S.Listed.lookup(X)), B.getIntNTy(X->W));
    Value *Turns = turnsOf(B, S, At);
    Value *Ok = B.CreateAnd(B.CreateICmpUGE(Turns, B.getInt64(W)), conditions(B, S, At, Turns));
    return B.CreateSelect(Ok, Turns, B.getInt64(0));
  });
}
// By how many turns a block moves back, W if the program leaves the fast loop instead. Of the number of turns done (-1), and the address of byte 0 at
// the next turn for each stream that is asked.
json::Value paging(Module &K, const Summary &S, unsigned W, const std::string &Name) {
  if (S.Asks.empty())
    return nullptr;
  return reading(K, Name, [&](IR &B, Instruction *, auto Number) {
    const Page P{B, S, W};
    Value *Done = Number(-1);
    const Page::Ends E = P.ends([&](unsigned I) { return Number(I); });
    Value *By = P.by(E);
    return B.CreateSelect(P.near(E), B.getInt64(0), B.CreateSelect(P.fine(E, Done, By), By, B.getInt64(W)));
  });
}

// -- the program ----------------------------------------------------------------------------------------------------------

// The way back to the test. The original loop L gets a block in front of it (Top), and its latch gets one behind it (Turn) that goes to Top instead of
// the header if this turn went through a cold block and there is credit.
struct Redirect {
  BasicBlock *Top = nullptr, *Turn = nullptr;
  PHINode *Credit = nullptr;
  static constexpr unsigned kCredit = 8;

  static bool possible(const Summary &S) {
    BasicBlock *Latch = S.L.getLoopLatch();
    return !S.Rejoin.empty() && Latch && !isa<InvokeInst>(Latch->getTerminator()) && count(successors(Latch), S.L.getHeader()) == 1;
  }
  void open(Summary &S, BasicBlock *Before, const DebugLoc &Loc) {
    BasicBlock *H = S.L.getHeader(), *Latch = S.L.getLoopLatch();
    LLVMContext &C = H->getContext();
    Type *Bit = Type::getInt1Ty(C);
    SSAUpdater Cold;
    Cold.Initialize(Bit, "evis.cold");
    Cold.AddAvailableValue(H, ConstantInt::getFalse(C));
    for (BasicBlock *B : S.Rejoin)
      Cold.AddAvailableValue(B, ConstantInt::getTrue(C));
    Value *Was = Cold.GetValueAtEndOfBlock(Latch);
    Top = BasicBlock::Create(C, "evis.top", H->getParent(), H);
    Turn = BasicBlock::Create(C, "evis.turn", H->getParent(), Latch->getNextNode());
    IR T(Top), X(Turn);
    T.SetCurrentDebugLocation(Loc), X.SetCurrentDebugLocation(Loc);
    Credit = T.CreatePHI(T.getInt32Ty(), 2, "evis.credit");
    Credit->addIncoming(T.getInt32(kCredit), Before);
    for (PHINode &P : H->phis()) {
      PHINode *Q = T.CreatePHI(P.getType(), 2);
      Q->addIncoming(P.getIncomingValueForBlock(Before), Before), Q->addIncoming(P.getIncomingValueForBlock(Latch), Turn);
      P.setIncomingValueForBlock(Before, Q);
    }
    H->replacePhiUsesWith(Before, Top), H->replacePhiUsesWith(Latch, Turn);
    T.CreateBr(H);
    Instruction *Go = X.CreateCondBr(X.CreateAnd(Was, X.CreateICmpNE(Credit, X.getInt32(0))), Top, H);
    Before->getTerminator()->replaceSuccessorWith(H, Top), Latch->getTerminator()->replaceSuccessorWith(H, Turn);
    Go->setMetadata(LLVMContext::MD_loop, Latch->getTerminator()->getMetadata(LLVMContext::MD_loop)); // what is known about the loop stands at its latch
    Latch->getTerminator()->setMetadata(LLVMContext::MD_loop, nullptr);
  }
  void close(Value *Paid) {
    IR X(Turn, Turn->getFirstNonPHIIt());
    Credit->addIncoming(X.CreateSelect(Paid, X.getInt32(kCredit), X.CreateSub(Credit, X.getInt32(1))), Turn);
  }
};

// Put the fast loop in front of the loop. `Least`: with fewer turns than this the loop stays as it is. Nothing is changed if there is no such block.
bool lower(Summary &S, LoopSite &Site, unsigned W, int64_t Least, bool Again) {
  Function &F = S.F;
  Loop &L = Site.L;
  LLVMContext &C = F.getContext();
  Terms &T = S.T;
  if (Again && !Redirect::possible(S))
    return Site.fail("no cold path that comes back, or more than one latch");
  {
    Module Scratch("scratch", C); // nothing may be half done in the real function
    Scratch.setDataLayout(F.getParent()->getDataLayout());
    if (const json::Value Try = sample(Scratch, F, S, W, "f"); !Try.getAsObject())
      return Site.fail(Try.getAsString().value_or("no block"));
  }
  Least = std::max<int64_t>(Least, W);

  BasicBlock *H = L.getHeader(), *Test = L.getLoopPreheader();
  if (!Test)
    Test = SplitEdge(L.getLoopPredecessor(), H);
  const DebugLoc Loc = Test->getTerminator()->getDebugLoc();
  // The rest of the turns stay with this loop, and LLVM may do with it what it likes. Only nobody should lower it for a second time.
  LoopGuard::markLoweredLoop(L, /*DisableVectorize=*/false, /*DisableUnroll=*/false, /*AlignBytes=*/0);
  Redirect Way;
  if (Again) {
    Way.open(S, Test, Loc);
    Test = Way.Top;
  }
  Instruction *Old = Test->getTerminator();
  auto New = [&](const char *Name) { return BasicBlock::Create(C, Name, &F, H); };
  BasicBlock *Test2 = New("evis.ask"), *Enter = New("evis.enter"), *Head = New("evis.fast"), *End = New("evis.end"), *Rest = New("evis.rest");
  SmallVector<std::pair<PHINode *, PHINode *>, 8> Merged;
  IR R(Rest);
  R.SetCurrentDebugLocation(Loc);
  Outside Out(Old);
  for (PHINode &P : H->phis()) {
    Merged.push_back({&P, R.CreatePHI(P.getType(), 4)});
    Out.Begins[&P] = P.getIncomingValueForBlock(Test);
  }
  PHINode *Paid = Again ? R.CreatePHI(R.getInt1Ty(), 4, "evis.paid") : nullptr;
  R.CreateBr(H);
  auto Skip = [&](BasicBlock *From) {
    for (auto &[P, M] : Merged)
      M->addIncoming(Out.Begins[P], From);
    if (Paid)
      Paid->addIncoming(R.getFalse(), From);
  };
  Skip(Test), Skip(Test2);

  // Values from outside go in front of everything that uses them.
  Out.B.SetCurrentDebugLocation(Loc);
  auto *Mark = cast<Instruction>(Out.B.CreateFreeze(PoisonValue::get(Type::getInt1Ty(C))));
  Out.B.SetInsertPoint(Mark);
  IR B(Old);
  B.SetCurrentDebugLocation(Loc);
  Scalars At{B, T, Out, nullptr};
  Value *Turns = turnsOf(B, S, At);
  B.CreateCondBr(B.CreateICmpUGE(Turns, B.getInt64(Least)), Test2, Rest);
  B.SetInsertPoint(Test2);
  Scalars Here{B, T, Out, nullptr};
  B.CreateCondBr(conditions(B, S, Here, Turns), Enter, Rest);

  B.SetInsertPoint(Enter);
  Scalars Fix{B, T, Out, nullptr};
  Value *Limit = B.CreateSub(Turns, B.getInt64(W));
  B.CreateBr(Head);
  IR Setup(Enter->getTerminator()), V(Head);
  Setup.SetCurrentDebugLocation(Loc), V.SetCurrentDebugLocation(Loc);
  B.SetInsertPoint(Enter->getTerminator());
  PHINode *K = V.CreatePHI(V.getInt64Ty(), 2);
  K->addIncoming(V.getInt64(0), Enter);
  Value *Time = K;
  SmallVector<Value *, 8> Base, Tables;
  for (const Stream &X : S.Streams)
    Base.push_back(Fix.ptr(X.Root));
  for (const Look &X : S.Looks)
    Tables.push_back(Fix.ptr(X.Root));
  auto Place = [&](unsigned I, Value *When) { return V.CreateGEP(V.getInt8Ty(), Base[I], V.CreateMul(When, V.getInt64(S.Streams[I].Stride))); };
  MDNode *Rare = MDBuilder(C).createUnlikelyBranchWeights(), *Often = MDBuilder(C).createLikelyBranchWeights();
  BasicBlock *Leave = S.Stop.empty() ? nullptr : New("evis.leave");
  if (Leave) {
    Leave->moveBefore(End);
    IR Q(Leave);
    Q.SetCurrentDebugLocation(Loc);
    Q.CreateCondBr(Q.CreateICmpEQ(K, Q.getInt64(0)), Rest, End);
    Skip(Leave);
  }
  if (!S.Asks.empty()) { // only a guard on something that no load has a part in would leave this empty
    BasicBlock *Back = New("evis.back"), *Go = New("evis.go");
    Back->moveBefore(Leave), Go->moveBefore(Leave);
    const Page P{V, S, W};
    const Page::Ends E = P.ends([&](unsigned I) { return V.CreatePtrToInt(Place(I, K), V.getInt64Ty()); });
    V.CreateCondBr(P.near(E), Go, Back, Often);
    V.SetInsertPoint(Back);
    Value *By = P.by(E), *Fine = P.fine(E, K, By), *Earlier = V.CreateSub(K, By);
    V.CreateCondBr(Fine, Go, Leave);
    V.SetInsertPoint(Go);
    PHINode *From = V.CreatePHI(V.getInt64Ty(), 2);
    From->addIncoming(K, Head), From->addIncoming(Earlier, Back);
    Time = From;
  }
  Lanes Do(Setup, V, S, W, [&](N X) { return Fix(X); }, [&](unsigned I) { return Place(I, Time); }, [&](unsigned I) { return Tables[I]; }, Time);
  if (Value *Stop = Do.ask()) {
    BasicBlock *Act = New("evis.act");
    Act->moveBefore(Leave);
    V.CreateCondBr(Stop, Leave, Act, Rare);
    V.SetInsertPoint(Act);
  }
  if (!Do.Why.empty() || !Do.act())
    report_fatal_error("evis vec: a block that was possible is not");
  Value *Next = V.CreateAdd(Time, V.getInt64(W));
  K->addIncoming(Next, V.GetInsertBlock());
  Instruction *Latch = V.CreateCondBr(V.CreateICmpULE(Next, Limit), Head, End);
  LoopGuard::markLoweredLatch(*Latch); // these are vectors already

  // The state after `Done` >= 1 turns is what turn Done - 1 leaves behind.
  B.SetInsertPoint(End);
  PHINode *Done = B.CreatePHI(B.getInt64Ty(), 2);
  for (BasicBlock *P : predecessors(End))
    Done->addIncoming(P == Latch->getParent() ? Next : K, P);
  Scalars Final{B, T, Out, B.CreateSub(Done, B.getInt64(1))};
  SmallVector<std::pair<Value *, Value *>, 16> Stores;
  for (const Cell &X : S.Kept) {
    if (X.Val->K == Op::Init && X.Val->A[0] == T.plus(X.Root, X.Off))
      continue; // as it was
    Value *Now = Scalars::isPointer(X.Val) ? Final.ptr(X.Val) : Final(X.Val);
    Stores.push_back({Now, Final.ptr(T.plus(X.Root, X.Off))});
  }
  for (auto &[P, M] : Merged) {
    const Slot *X = find_if(S.Slots, [&, P = P](const Slot &Y) { return Y.P == P; });
    Value *Now = P->getType()->isPointerTy() ? Final.ptr(X->Now) : Final(X->Now);
    M->addIncoming(P->getType()->isFloatingPointTy() ? B.CreateBitCast(Now, P->getType()) : Now, End);
  }
  for (auto &[Now, P] : Stores)
    B.CreateAlignedStore(Now, P, Align(1));
  B.CreateBr(Rest);
  if (Paid)
    Paid->addIncoming(R.getTrue(), End);
  for (auto &[P, M] : Merged) {
    const int I = P->getBasicBlockIndex(Test);
    P->setIncomingValue(I, M), P->setIncomingBlock(I, Rest);
  }
  Old->eraseFromParent();
  Mark->eraseFromParent();
  if (Again)
    Way.close(Paid);
  return true;
}

bool allowed(const Function &F) { return isFunctionEligible(F, /*AllowMinSize=*/false, /*AllowStrictFP=*/false); }

// Which loops does LLVM turn into vectors itself? Asked on a copy, with the passes that come before its vectorizer.
SmallPtrSet<BasicBlock *, 8> vectorized(Function &F, ArrayRef<BasicBlock *> Headers, FunctionAnalysisManager &FAM) {
  SmallPtrSet<BasicBlock *, 8> R;
  CloneRehearsal Copy(F, &FAM);
  Function &G = Copy.fn();
  {
    auto &LI = FAM.getResult<LoopAnalysis>(G);
    for (unsigned I = 0; I < Headers.size(); ++I)
      if (Loop *L = LI.getLoopFor(cast<BasicBlock>(Copy.VMap[Headers[I]])))
        addStringMetadataToLoop(L, ("evis.loop." + Twine(I)).str().c_str());
  }
  FunctionPassManager FPM;
  FPM.addPass(createFunctionToLoopPassAdaptor(LoopRotatePass()));
  FPM.addPass(LoopVectorizePass());
  FPM.run(G, FAM);
  FAM.invalidate(G, PreservedAnalyses::none());
  for (Loop *L : FAM.getResult<LoopAnalysis>(G).getLoopsInPreorder())
    if (getBooleanLoopAttribute(L, "llvm.loop.isvectorized"))
      for (unsigned I = 0; I < Headers.size(); ++I)
        if (findOptionMDForLoop(L, ("evis.loop." + Twine(I)).str()))
          R.insert(Headers[I]);
  return R;
}

} // namespace

// -- what the glue calls --------------------------------------------------------------------------------------------------

// <OutDir>/coldexit/<id>.json and .ll, in the form of the other surveys of Engine A. They have a folder of their own because those who read the others
// would take these blocks for theirs. Changes nothing.
void surveyColdExit(Module &M, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, StringRef Hook, StringRef OutDir) {
  AnalysisCacheGuard Clean(M, FAM);
  Module K("evis-vec-coldexit", M.getContext());
  K.setDataLayout(M.getDataLayout()), K.setTargetTriple(M.getTargetTriple());
  json::Object Functions, Turns;
  json::Array Loops;
  SmallVector<Function *> All; // copies of functions are made on the way
  for (Function &F : M)
    if (!F.isDeclaration())
      All.push_back(&F);
  for (Function *F : All) {
    Functions[F->getName().str()] = FP.own(*F);
    const TargetFeatures &Has = TargetFeatures::of(*F);
    if (!allowed(*F) || !fits(Has))
      continue;
    auto &LI = FAM.getResult<LoopAnalysis>(*F);
    auto &DT = FAM.getResult<DominatorTreeAnalysis>(*F);
    auto &AA = FAM.getResult<AAManager>(*F);
    DenseMap<const BasicBlock *, int64_t> Number;
    for (BasicBlock &B : *F)
      Number.try_emplace(&B, int64_t(Number.size()));
    auto Names = [&](const Value *V) -> json::Value {
      if (auto *P = dyn_cast<PHINode>(V); P && LI.isLoopHeader(P->getParent()) && !Number.empty())
        if (Loop *Of = LI.getLoopFor(P->getParent()); Of->isInnermost())
          return json::Object{{"begins", json::Array{Number.lookup(P->getParent()), int64_t(std::distance(P->getParent()->begin(), P->getIterator()))}}};
      if (auto *A = dyn_cast<Argument>(V))
        return json::Object{{"arg", int64_t(A->getArgNo())}};
      if (auto *I = dyn_cast<Instruction>(V))
        return json::Object{{"at", json::Array{Number.lookup(I->getParent()), int64_t(std::distance(I->getParent()->begin(), I->getIterator()))}}};
      if (auto *G = dyn_cast<GlobalValue>(V))
        return json::Object{{"global", G->getName()}};
      return json::Object{{"other", isa<UndefValue>(V) ? "undef" : "constant"}};
    };
    SmallVector<std::pair<BasicBlock *, json::Object>, 4> Mine;
    for (Loop *L : LI.getLoopsInPreorder()) {
      if (!L->isInnermost() || LoopGuard::isLowered(*L))
        continue;
      LoopSite Site(*F, *L, DT, LI, Has, &AA);
      Terms T;
      json::Object O{{"function", F->getName()}, {"header", Number.lookup(L->getHeader())}, {"innermost", true}};
      if (DebugLoc D = L->getStartLoc())
        O["source"] = (Twine(D->getFilename()) + ":" + Twine(D->getLine())).str();
      json::Array Cold; // for whoever reads this
      SmallSetVector<BasicBlock *, 16> Near(L->block_begin(), L->block_end());
      SmallVector<BasicBlock *> Exits;
      L->getExitBlocks(Exits);
      Near.insert(Exits.begin(), Exits.end());
      for (BasicBlock *B : Near)
        if (isColdBailoutBlock(B, *L))
          Cold.push_back(Number.lookup(B));
      O["cold"] = std::move(Cold);
      auto S = understand(T, Site);
      if (!S) {
        O["why"] = Site.Why;
        if (Site.Why != "writes nothing" && Site.Why != "no cold path")
          Loops.push_back(std::move(O));
        continue;
      }
      const std::string Turn = sha256Hex(S->Text);
      if (!Turns.get(Turn)) { // many functions share a turn
        json::Array Ks;
        for (unsigned W : {4u, 8u, 16u, 32u}) {
          const std::string End = Turn.substr(0, 24) + "_" + std::to_string(W);
          json::Value X = sample(K, *F, *S, W, "pare_coldexit_" + End);
          if (json::Object *Y = X.getAsObject())
            (*Y)["enter"] = entrance(K, *S, W, "pare_coldexit_enter_" + End), (*Y)["page"] = paging(K, *S, W, "pare_coldexit_page_" + End);
          Ks.push_back(std::move(X));
        }
        Turns[Turn] = json::Object{{"blocks", std::move(Ks)}, {"text", S->Text}};
      }
      O["turn"] = Turn, O["steps"] = int64_t(S->Executed), O["avoided"] = int64_t(S->Avoided), O["again"] = Redirect::possible(*S), O["usual"] = S->Usual, O["about"] = S->describe(Names);
      Mine.push_back({L->getHeader(), std::move(O)});
    }
    if (Mine.empty())
      continue;
    SmallVector<BasicBlock *> Headers(make_first_range(Mine));
    auto Theirs = vectorized(*F, Headers, FAM);
    for (auto &[H, O] : Mine) {
      O["vectorized"] = Theirs.contains(H);
      Loops.push_back(std::move(O));
    }
  }
  if (Loops.empty())
    return;
  if (verifyModule(K, &errs()))
    report_fatal_error("evis vec: a sample of a block with a cold exit is broken");
  SmallString<128> Path(OutDir);
  sys::path::append(Path, "coldexit");
  if (std::error_code EC = sys::fs::create_directories(Path)) {
    errs() << "evis vec: " << Path << ": " << EC.message() << "\n";
    return;
  }
  sys::path::append(Path, sha256Hex(M.getModuleIdentifier()).substr(0, 24));
  json::Object O{{"module", M.getModuleIdentifier()}, {"hook", Hook}, {"kernels", evisVecSourceKey()}, {"functions", std::move(Functions)}, {"loops", std::move(Loops)}, {"turns", std::move(Turns)}};
  auto Write = [&](const char *End, function_ref<void(raw_ostream &)> What) {
    std::error_code EC;
    raw_fd_ostream OS((Path + End).str(), EC);
    if (EC)
      errs() << "evis vec: " << Path << End << ": " << EC.message() << "\n";
    else
      What(OS);
  };
  Write(".ll", [&](raw_ostream &OS) { K.print(OS, nullptr); });
  Write(".json", [&](raw_ostream &OS) { OS << json::Value(std::move(O)) << "\n"; });
}

// What is known about a loop before other loops of the function are lowered. After each of them LLVM forgets all its Loops, and with them everything that a
// Summary points to. So this keeps the header and nothing else.
struct PreparedColdExit {
  BasicBlock *Header = nullptr;
};

// Null, and S.Why, if the loop is not the one that was proved. An entry is one of vec_lanes with "cold" among its parameters. The result points into T and S.
static std::unique_ptr<Summary> recognize(Terms &T, LoopSite &S, const LoweringEntry &E) {
  auto No = [&](const char *Why) {
    S.fail(Why);
    return nullptr;
  };
  const int64_t Lanes = E.paramInt("lanes");
  if (E.Kind != "vec_lanes" || E.paramInt("cold") != 1)
    return No("no entry for a loop with a cold exit");
  if (Lanes < 4 || Lanes > 32 || !isPowerOf2_64(uint64_t(Lanes)))
    return No("no such number of lanes");
  if (!allowed(S.F))
    return No("an attribute of the function forbids it");
  if (!fits(S.Features))
    return No("the processor lacks AVX2");
  if (LoopGuard::isLowered(S.L))
    return No("this loop has been lowered already");
  if (!S.AA)
    return No("nobody can say which pointers are apart");
  std::unique_ptr<Summary> R = understand(T, S);
  if (!R)
    return nullptr;
  if (sha256Hex(R->Text) != E.paramStr("turn_sha256"))
    return No("the turn is not the one that was proved");
  if (E.paramInt("again") && !Redirect::possible(*R))
    return No("no cold path that comes back, or more than one latch");
  return R;
}

std::shared_ptr<PreparedColdExit> prepareColdExit(LoopSite &S, const LoweringEntry &E) {
  Terms T;
  if (!recognize(T, S, E))
    return nullptr;
  auto R = std::make_shared<PreparedColdExit>();
  R->Header = S.L.getHeader();
  return R;
}

// `Known` says that the loop was the right one before other loops of the function were lowered. The turn is derived again all the same, since it consists of
// values, and some of them may be others by now: if that changes the turn, the loop stays as it is.
bool lowerColdExit(LoopSite &S, const LoweringEntry &E, const PreparedColdExit *Known) {
  if (Known && Known->Header != S.L.getHeader())
    return S.fail("this was prepared for another loop");
  Terms T;
  std::unique_ptr<Summary> R = recognize(T, S, E);
  return R && lower(*R, S, unsigned(E.paramInt("lanes")), E.min(), E.paramInt("again") != 0);
}

} // namespace evis::vec::detail
