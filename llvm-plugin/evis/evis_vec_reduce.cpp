// evis_vec_reduce.cpp - Engine A, reductions: loops that carry a sum, an xor, or, and, a minimum or a maximum of whole numbers, W turns at once.
//
// THE REWRITE. As everywhere in Engine A the loop itself stays. In front of it goes a test and a fast loop for the first Q * W turns. That one
// carries a vector for each reduction, which begins with the number that changes nothing (0 for a sum). Behind it the lanes are put together,
// the value that the loop would have begun with is added, and the untouched loop goes on from there. It always does at least the last turn, so
// everything that is used behind it is computed by the code that was there before.
//
// WHICH LOOPS. `Walker` executes a turn on symbols, like the one of evis_vec_symbolic.cpp, whose types cannot be used from here. A phi is a
// reduction if a turn makes op(phi, X) of it, on all ways or on some of them (then the others contribute the number that changes nothing), and
// if nothing else in the turn looks at any reduction: no address, no stored value, no condition, no other phi. Loops that also write are fine.
//
// NEVER: floating point, because the order of additions decides how they are rounded (ReduceOp::FAddReassoc); and a loop that data can end,
// because a turn cannot be taken back.
//
// WHY IT MAY BE BELIEVED. A plan names the turn by its hash, and the turn is derived again here. tools/pare_opt_x86_ext/reduce_proofs.py proves with
// two solvers that it is what the contract of layer 1 says about the loop (R0), that the operation may be regrouped (R1), and what the machine
// code of a block (R2) and of the end (R3) does. The survey writes both of these as functions of their own: `emitReduceSample`.
#include "evis_vec.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/LoopIterator.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"
#include "llvm/Transforms/Scalar/LoopPassManager.h"
#include "llvm/Transforms/Scalar/LoopRotation.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include "llvm/Transforms/Vectorize/LoopVectorize.h"

using namespace llvm;

namespace evis {
const char *evisVecSourceKey(); // evis_digests.h
}

namespace evis::vec::detail {

namespace {

using IR = IRBuilder<>;

constexpr unsigned MostSlots = 4;   // reductions in one loop, each needs a register of its own
constexpr unsigned MostStreams = 3; // areas of memory that move: a sample has six arguments, and three are taken
constexpr unsigned SlotBytes = 32;  // between two vectors in `acc_in` and `acc_out` of a sample

// -- the operations -------------------------------------------------------------------------------------------------------

const char *name(ReduceOp Op) {
  switch (Op) {
  case ReduceOp::None: return "none";
  case ReduceOp::Add: return "add";
  case ReduceOp::Xor: return "xor";
  case ReduceOp::Or: return "or";
  case ReduceOp::And: return "and";
  case ReduceOp::UMin: return "umin";
  case ReduceOp::UMax: return "umax";
  case ReduceOp::SMin: return "smin";
  case ReduceOp::SMax: return "smax";
  case ReduceOp::FAddReassoc: return "fadd_reassoc";
  }
  return "none";
}

// Every operation that is lowered. FAddReassoc is not among them, whatever flags an instruction has.
constexpr ReduceOp Known[] = {ReduceOp::Add, ReduceOp::Xor, ReduceOp::Or, ReduceOp::And, ReduceOp::UMin, ReduceOp::UMax, ReduceOp::SMin, ReduceOp::SMax};

APInt identity(ReduceOp Op, unsigned W) {
  switch (Op) {
  case ReduceOp::And:
  case ReduceOp::UMin: return APInt::getAllOnes(W);
  case ReduceOp::SMin: return APInt::getSignedMaxValue(W);
  case ReduceOp::SMax: return APInt::getSignedMinValue(W);
  default: return APInt(W, 0);
  }
}

Intrinsic::ID foldOf(ReduceOp Op) {
  switch (Op) {
  case ReduceOp::Add: return Intrinsic::vector_reduce_add;
  case ReduceOp::Xor: return Intrinsic::vector_reduce_xor;
  case ReduceOp::Or: return Intrinsic::vector_reduce_or;
  case ReduceOp::And: return Intrinsic::vector_reduce_and;
  case ReduceOp::UMin: return Intrinsic::vector_reduce_umin;
  case ReduceOp::UMax: return Intrinsic::vector_reduce_umax;
  case ReduceOp::SMin: return Intrinsic::vector_reduce_smin;
  case ReduceOp::SMax: return Intrinsic::vector_reduce_smax;
  case ReduceOp::None:
  case ReduceOp::FAddReassoc: break;
  }
  report_fatal_error("evis vec: no such reduction");
}

// Op of two numbers or of two vectors. A sum gets no flags: what did not wrap in the order of the loop may do so in another one.
Value *emitScalarOp(IR &B, ReduceOp Op, Value *X, Value *Y) {
  switch (Op) {
  case ReduceOp::Add: return B.CreateAdd(X, Y);
  case ReduceOp::Xor: return B.CreateXor(X, Y);
  case ReduceOp::Or: return B.CreateOr(X, Y);
  case ReduceOp::And: return B.CreateAnd(X, Y);
  case ReduceOp::UMin: return B.CreateBinaryIntrinsic(Intrinsic::umin, X, Y);
  case ReduceOp::UMax: return B.CreateBinaryIntrinsic(Intrinsic::umax, X, Y);
  case ReduceOp::SMin: return B.CreateBinaryIntrinsic(Intrinsic::smin, X, Y);
  case ReduceOp::SMax: return B.CreateBinaryIntrinsic(Intrinsic::smax, X, Y);
  case ReduceOp::None:
  case ReduceOp::FAddReassoc: break;
  }
  report_fatal_error("evis vec: no such reduction");
}

// All lanes, and what the loop begins with.
Value *emitFold(IR &B, ReduceOp Op, Value *Lanes, Value *Init) { return emitScalarOp(B, Op, Init, B.CreateUnaryIntrinsic(foldOf(Op), Lanes)); }

// -- formulas -------------------------------------------------------------------------------------------------------------

// Bit vectors of at most 64 bits, pointers too. The names are those that tools/pare_opt_x86_ext/turns.py reads.
enum class Op : uint8_t {
  Const, Sym, Carried, Turn, // a number; a value from before the loop; a phi of the header that is not explained; the number of the turn
  Sum,                       // C[0] + the sum of A[i] * C[i + 1]
  Mul, And, Or, Xor, Not, Shl, LShr, AShr, ZExt, SExt,
  Ext,  // W bits of A[0] from bit C[0] on
  Load, // memory at A[0]
  Eq, ULt, SLt, Select, UMin, UMax, SMin, SMax
};
const char *const OpNames[] = {"const", "sym", "sym", "turn", "sum", "mul", "and", "or", "xor", "not", "shl", "lshr", "ashr", "zext", "sext",
                               "ext", "load", "eq", "ult", "slt", "select", "umin", "umax", "smin", "smax"};

struct Node {
  Op K;
  unsigned W, Id;
  SmallVector<const Node *, 3> A;
  SmallVector<APInt, 2> C;
  Value *V = nullptr;
  bool Turns = false, Data = false; // depends on the turn; on what a turn loads
  uint32_t Uses = 0;                // which phis of the header that are not explained: a bit for each
  bool isConst() const { return K == Op::Const; }
  bool isConst(uint64_t X) const { return K == Op::Const && C[0] == X; }
  bool fixed() const { return !Turns && !Data && !Uses; }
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

// Formulas, each of them stored once. The rules only make them smaller: the planner proves the result, not the rules.
struct Terms {
  std::map<std::string, std::unique_ptr<Node>> All;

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
      Slot->K = K, Slot->W = W, Slot->Id = unsigned(All.size()), Slot->V = V;
      Slot->A.assign(A.begin(), A.end()), Slot->C.assign(C.begin(), C.end());
      Slot->Turns = K == Op::Turn, Slot->Data = K == Op::Load;
      if (K == Op::Carried)
        Slot->Uses = 1u << C[0].getZExtValue();
      for (N X : A)
        Slot->Turns |= X->Turns, Slot->Data |= X->Data, Slot->Uses |= X->Uses;
    }
    return Slot.get();
  }
  N num(const APInt &X) { return make(Op::Const, X.getBitWidth(), {}, X); }
  N num(unsigned W, uint64_t X) { return num(APInt(W, X)); }
  N bit(bool X) { return num(1, X); }
  N turn(unsigned W = 64) { return make(Op::Turn, W, {}); }

  Lin lin(N X) {
    Lin R(APInt(X->W, 0));
    if (X->isConst())
      R.C = X->C[0];
    else if (X->K == Op::Sum) {
      R.C = X->C[0];
      for (unsigned I = 0; I < X->A.size(); ++I)
        R.add(X->A[I], X->C[I + 1]);
    } else
      R.add(X, APInt(X->W, 1));
    return R;
  }
  N sum(Lin X) {
    erase_if(X.T, [](auto &Y) { return Y.second.isZero(); });
    if (X.T.empty())
      return num(X.C);
    llvm::sort(X.T, [](auto &P, auto &Q) { return P.first->Id < Q.first->Id; });
    if (X.C.isZero() && X.T.size() == 1 && X.T[0].second.isOne())
      return X.T[0].first;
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
  N plus(N X, int64_t K) { return add(X, num(APInt(X->W, uint64_t(K), true, true))); }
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
    return X->K == Op::Not ? X->A[0] : make(Op::Not, X->W, {X});
  }
  N both(Op K, N X, N Y) { // and, or, xor
    if (X->isConst() || (!Y->isConst() && X->Id > Y->Id))
      std::swap(X, Y);
    if (X->isConst())
      return num(K == Op::And ? X->C[0] & Y->C[0] : K == Op::Or ? X->C[0] | Y->C[0] : X->C[0] ^ Y->C[0]);
    if (X == Y)
      return K == Op::Xor ? num(X->W, 0) : X;
    if (Y->isConst()) {
      if (Y->C[0].isZero())
        return K == Op::And ? Y : X;
      if (Y->C[0].isAllOnes())
        return K == Op::And ? X : K == Op::Or ? Y : notOf(X);
    }
    return make(K, X->W, {X, Y});
  }
  N shift(Op K, N X, N By) {
    if (By->isConst()) {
      const unsigned S = unsigned(By->C[0].getLimitedValue(X->W));
      if (S >= X->W)
        return nullptr; // no value
      if (!S)
        return X;
      if (K == Op::Shl)
        return times(X, APInt::getOneBitSet(X->W, S));
      if (X->isConst())
        return num(K == Op::LShr ? X->C[0].lshr(S) : X->C[0].ashr(S));
    }
    return make(K, X->W, {X, By});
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
    if (X->K == Op::ZExt)
      return zext(X, W);
    return make(Op::SExt, W, {X->K == Op::SExt ? X->A[0] : X});
  }
  N low(N X, unsigned W) { // the W lowest bits
    if (W == X->W)
      return X;
    switch (X->K) {
    case Op::Const: return num(X->C[0].trunc(W));
    case Op::Turn: return turn(W);
    case Op::ZExt: return W <= X->A[0]->W ? low(X->A[0], W) : zext(X->A[0], W);
    case Op::SExt: return W <= X->A[0]->W ? low(X->A[0], W) : sext(X->A[0], W);
    case Op::And:
    case Op::Or:
    case Op::Xor: return both(X->K, low(X->A[0], W), low(X->A[1], W));
    case Op::Not: return notOf(low(X->A[0], W));
    case Op::Mul: return mul(low(X->A[0], W), low(X->A[1], W));
    case Op::Select: return select(X->A[0], low(X->A[1], W), low(X->A[2], W));
    case Op::Sum: {
      Lin R(X->C[0].trunc(W));
      for (unsigned I = 0; I < X->A.size(); ++I)
        R.add(lin(low(X->A[I], W)), X->C[I + 1].trunc(W));
      return sum(std::move(R));
    }
    default: return make(Op::Ext, W, {X}, APInt(32, 0));
    }
  }
  N eq(N X, N Y) {
    if (X == Y)
      return bit(true);
    if (!X->Data && !Y->Data) { // X - Y = 0
      X = sub(X, Y), Y = num(X->W, 0);
      if (X->isConst())
        return bit(X->C[0].isZero());
    }
    if (X->isConst() || (!Y->isConst() && X->Id > Y->Id))
      std::swap(X, Y);
    if (Y->isConst() && X->W == 1)
      return Y->isConst(1) ? X : notOf(X);
    return make(Op::Eq, 1, {X, Y});
  }
  N ult(N X, N Y) {
    if (X == Y || Y->isConst(0))
      return bit(false);
    if (X->isConst()) {
      if (Y->isConst())
        return bit(X->C[0].ult(Y->C[0]));
      return X->C[0].isMaxValue() ? bit(false) : notOf(ult(Y, num(X->C[0] + 1)));
    }
    return Y->isConst(1) ? eq(X, num(X->W, 0)) : make(Op::ULt, 1, {X, Y});
  }
  N slt(N X, N Y) {
    if (X == Y)
      return bit(false);
    if (X->isConst()) {
      if (Y->isConst())
        return bit(X->C[0].slt(Y->C[0]));
      return X->C[0].isMaxSignedValue() ? bit(false) : notOf(slt(Y, num(X->C[0] + 1)));
    }
    return make(Op::SLt, 1, {X, Y});
  }
  // Truth values stay a choice and do not become `and` and `or`: where one of the two decides, the other one need not have a value.
  N select(N C, N X, N Y) {
    if (C->isConst())
      return C->isConst(1) ? X : Y;
    if (X == Y)
      return X;
    if (C->K == Op::Not)
      return select(C->A[0], Y, X);
    if (X->W == 1 && X->isConst() && Y->isConst())
      return X->isConst(1) ? C : notOf(C);
    if ((C->K == Op::ULt || C->K == Op::SLt) && ((C->A[0] == X && C->A[1] == Y) || (C->A[0] == Y && C->A[1] == X))) {
      const bool Least = C->A[0] == X, Signed = C->K == Op::SLt;
      return order(Signed ? (Least ? Op::SMin : Op::SMax) : (Least ? Op::UMin : Op::UMax), X, Y);
    }
    return make(Op::Select, X->W, {C, X, Y});
  }
  N land(N X, N Y) { return select(X, Y, bit(false)); }
  N either(N X, N Y) { return select(X, bit(true), Y); }
  N order(Op K, N X, N Y) { // the four minima and maxima
    if (X == Y)
      return X;
    if (X->isConst() || (!Y->isConst() && X->Id > Y->Id))
      std::swap(X, Y);
    if (X->isConst())
      return num(K == Op::UMin   ? APIntOps::umin(X->C[0], Y->C[0])
                 : K == Op::UMax ? APIntOps::umax(X->C[0], Y->C[0])
                 : K == Op::SMin ? APIntOps::smin(X->C[0], Y->C[0])
                                 : APIntOps::smax(X->C[0], Y->C[0]));
    return make(K, X->W, {X, Y});
  }
  N reduce(ReduceOp K, N X, N Y) {
    switch (K) {
    case ReduceOp::Add: return add(X, Y);
    case ReduceOp::Xor: return both(Op::Xor, X, Y);
    case ReduceOp::Or: return both(Op::Or, X, Y);
    case ReduceOp::And: return both(Op::And, X, Y);
    case ReduceOp::UMin: return order(Op::UMin, X, Y);
    case ReduceOp::UMax: return order(Op::UMax, X, Y);
    case ReduceOp::SMin: return order(Op::SMin, X, Y);
    case ReduceOp::SMax: return order(Op::SMax, X, Y);
    case ReduceOp::None:
    case ReduceOp::FAddReassoc: break;
    }
    return nullptr;
  }

  // The part of X that does not move, and by how much X moves per turn.
  std::optional<std::pair<N, APInt>> moves(N X) {
    if (X->Data || X->Uses)
      return std::nullopt;
    Lin All = lin(X), R(All.C);
    APInt D(X->W, 0);
    for (auto &[Y, K] : All.T) {
      if (Y->K == Op::Turn)
        D = K;
      else if (Y->Turns)
        return std::nullopt;
      else
        R.add(Y, K);
    }
    return std::pair{sum(R), D};
  }
  std::optional<int64_t> distance(N X, N Y) { // bytes from X to Y, if that does not depend on anything
    N D = sub(Y, X);
    return D->isConst() ? std::optional<int64_t>(D->C[0].getSExtValue()) : std::nullopt;
  }
};

// Is X = K(A, R) for an R that knows nothing of the carried value A? Then R; for A itself the number that changes nothing. On a way that leaves A alone
// a turn contributes that number as well: select(C, K(A, R), A) is K(A, select(C, R, identity)).
N peel(Terms &T, N X, N A, ReduceOp K) {
  static const std::map<ReduceOp, Op> Kinds{{ReduceOp::Xor, Op::Xor}, {ReduceOp::Or, Op::Or}, {ReduceOp::And, Op::And}, {ReduceOp::UMin, Op::UMin},
                                            {ReduceOp::UMax, Op::UMax}, {ReduceOp::SMin, Op::SMin}, {ReduceOp::SMax, Op::SMax}};
  if (X == A)
    return T.num(identity(K, A->W));
  if (!(X->Uses & A->Uses))
    return nullptr;
  if (X->K == Op::Select) {
    if (X->A[0]->Uses & A->Uses)
      return nullptr;
    N P = peel(T, X->A[1], A, K), Q = peel(T, X->A[2], A, K);
    return P && Q ? T.select(X->A[0], P, Q) : nullptr;
  }
  N In = nullptr, Rest = nullptr; // the part with A, and everything else
  if (K == ReduceOp::Add) {
    if (X->K != Op::Sum)
      return nullptr;
    Lin R(X->C[0]);
    for (unsigned I = 0; I < X->A.size(); ++I) {
      if (!(X->A[I]->Uses & A->Uses)) {
        R.add(X->A[I], X->C[I + 1]);
        continue;
      }
      if (In || !X->C[I + 1].isOne())
        return nullptr;
      In = X->A[I];
    }
    Rest = T.sum(std::move(R));
  } else {
    if (X->K != Kinds.at(K) || ((X->A[0]->Uses & A->Uses) && (X->A[1]->Uses & A->Uses)))
      return nullptr;
    const bool First = (X->A[0]->Uses & A->Uses) != 0;
    In = X->A[First ? 0 : 1], Rest = X->A[First ? 1 : 0];
  }
  N P = peel(T, In, A, K);
  if (!P)
    return nullptr;
  return P->isConst() && P->C[0] == identity(K, A->W) ? Rest : T.reduce(K, P, Rest);
}

// -- one turn, executed ---------------------------------------------------------------------------------------------------

struct Guard {
  enum KindT { Fact, Unsigned, Signed } Kind; // X is `Is`; or: X, a count of fewer than 64 bits, does not wrap around as such a number
  N X;
  bool Is;
  bool operator==(const Guard &G) const { return Kind == G.Kind && X == G.X && Is == G.Is; }
};

// The pointer that an address is based on, or null. AliasAnalysis is asked about it, and what is written in front of the loop takes its place. So it must
// be the one that the program goes through: a formula only knows addresses. `Walker` therefore refuses every step at which the two could part:
// inttoptr, and an index that takes one pointer out of an address and puts another one in.
Value *base(N X) {
  if (X->K == Op::Sym)
    return X->V->getType()->isPointerTy() ? X->V : nullptr;
  if (X->K != Op::Sum)
    return nullptr;
  Value *R = nullptr;
  for (unsigned I = 0; I < X->A.size(); ++I)
    if (X->A[I]->K == Op::Sym && X->A[I]->V->getType()->isPointerTy()) {
      if (R || !X->C[I + 1].isOne())
        return nullptr;
      R = X->A[I]->V;
    }
  return R;
}

struct Walker {
  struct Store {
    N At, Val;
  };
  Terms &T;
  const LoopSite &S;
  const Loop &L;
  const DataLayout &DL;
  const bool Explained; // are the counters known? The first walk only finds out what they are
  std::string Why;
  SmallVector<Guard, 16> Guards;
  SmallVector<Store, 4> Stores;
  SmallPtrSet<N, 16> Sure; // loads that every turn does
  SmallVector<N, 8> Next;  // what each phi of the header ends a turn with
  MapVector<Value *, N> Outer; // values from outside that the loop uses
  unsigned Always = 0, Sometimes = 0, Forks = 0; // instructions

  Walker(Terms &T, const LoopSite &S, bool Explained) : T(T), S(S), L(S.L), DL(S.DL), Explained(Explained) {}

  bool no(const Twine &X) {
    if (Why.empty())
      Why = X.str();
    return false;
  }
  N fail(const Twine &X) {
    no(X);
    return nullptr;
  }

  static unsigned bits(Type *Ty) {
    if (Ty->isPointerTy())
      return Ty->getPointerAddressSpace() ? 0 : 64;
    return Ty->isIntegerTy() && Ty->getIntegerBitWidth() <= 64 ? Ty->getIntegerBitWidth() : 0;
  }
  N outer(Value *V) {
    const unsigned W = bits(V->getType());
    if (!W)
      return fail(V->getType()->isFPOrFPVectorTy() ? "floating point" : "a value of a type that is not handled");
    if (isa<UndefValue>(V))
      return fail("an undefined value");
    if (auto *C = dyn_cast<ConstantInt>(V))
      return T.num(C->getValue());
    if (isa<ConstantPointerNull>(V))
      return T.num(64, 0);
    N X;
    if (V->getType()->isPointerTy()) {
      APInt Off(64, 0);
      Value *Base = V->stripAndAccumulateConstantOffsets(DL, Off, /*AllowNonInbounds=*/true);
      X = T.add(T.make(Op::Sym, 64, {}, {}, Base), T.num(Off));
    } else
      X = T.make(Op::Sym, W, {}, {}, V);
    Outer[V] = X;
    return X;
  }

private:
  DenseMap<Value *, N> Env;
  DenseMap<std::pair<const BasicBlock *, const BasicBlock *>, N> Edge; // when a turn that goes on takes this way
  N Here = nullptr;                                                    // when it comes to this block

  N value(Value *V) {
    if (N X = Env.lookup(V))
      return X;
    if (auto *I = dyn_cast<Instruction>(V); I && L.contains(I))
      return fail("a value from a way that was not taken");
    N X = outer(V);
    if (X)
      Env[V] = X;
    return X;
  }

  // X has to be `Is` in every turn that goes on. That is also asked of turns that do not come this way, which is more than needed.
  bool require(N X, bool Is) {
    if (!Explained)
      return true;
    if (X->isConst())
      return X->isConst(Is) || no("no turn is followed by another one");
    if (X->K == Op::Not)
      return require(X->A[0], !Is);
    if (X->K == Op::Select && X->A[2]->isConst(0) && Is)
      return require(X->A[0], true) && require(X->A[1], true);
    if (X->K == Op::Select && X->A[1]->isConst(1) && !Is)
      return require(X->A[0], false) && require(X->A[2], false);
    if ((X->K == Op::And && Is) || (X->K == Op::Or && !Is))
      return require(X->A[0], Is) && require(X->A[1], Is);
    if (X->Uses)
      return no("a carried value decides when the loop ends");
    if (X->Data)
      return no("data can end the loop, and a turn of a reduction cannot be taken back");
    const Guard G{Guard::Fact, X, Is};
    if (!is_contained(Guards, G))
      Guards.push_back(G);
    return true;
  }

  // A counter in more bits is the same counter as long as it does not wrap around in the bits that it has.
  N wider(N X, unsigned W, bool Signed) {
    if (Explained && X->Turns && X->W > 1)
      if (auto M = T.moves(X); M && !M->second.isZero()) {
        const Guard G{Signed ? Guard::Signed : Guard::Unsigned, X, true};
        if (!is_contained(Guards, G))
          Guards.push_back(G);
        return T.add(Signed ? T.sext(M->first, W) : T.zext(M->first, W), T.times(T.turn(W), M->second.sext(W)));
      }
    return Signed ? T.sext(X, W) : T.zext(X, W);
  }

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
  N gep(GEPOperator &G) {
    N R = value(G.getPointerOperand());
    SmallMapVector<Value *, APInt, 4> Var;
    APInt Off(64, 0);
    if (!R || !G.getType()->isPointerTy() || !G.collectOffset(DL, 64, Var, Off))
      return fail("an address of another kind");
    const Value *From = base(R);
    R = T.add(R, T.num(Off));
    for (auto &[V, K] : Var) {
      N X = value(V);
      if (!X)
        return nullptr;
      R = T.add(R, T.times(wider(X, 64, /*Signed=*/true), K));
    }
    // p + (q as usize - p as usize) is the address of q, but it is a pointer into what p points into.
    if (const Value *To = base(R); To && To != From)
      return fail("an index that leads from one pointer to another");
    return R;
  }
  static bool element(Type *Ty) { return Ty->isIntegerTy(8) || Ty->isIntegerTy(16) || Ty->isIntegerTy(32) || Ty->isIntegerTy(64); }

  N load(LoadInst &I) {
    N At = value(I.getPointerOperand());
    if (!At)
      return nullptr;
    if (!element(I.getType()) || !I.isSimple())
      return fail(I.getType()->isFPOrFPVectorTy() ? "floating point" : "a load of an unusual kind");
    const unsigned W = I.getType()->getIntegerBitWidth();
    if (Explained)
      for (const Store &X : reverse(Stores)) // what this turn wrote. Other areas are apart, or the fast loop is not entered
        if (auto D = T.distance(X.At, At)) {
          if (*D == 0 && X.Val->W == W)
            return X.Val;
          if (*D < int64_t(X.Val->W / 8) && -*D < int64_t(W / 8))
            return fail("reads back only a part of what it wrote");
        }
    N X = T.make(Op::Load, W, {At});
    if (Here->isConst(1))
      Sure.insert(X);
    return X;
  }
  bool store(StoreInst &I) {
    N At = value(I.getPointerOperand()), Val = value(I.getValueOperand());
    if (!At || !Val)
      return false;
    if (!element(I.getValueOperand()->getType()) || !I.isSimple())
      return no("a store of an unusual kind");
    if (!Here->isConst(1))
      return no("only some turns write");
    if (Explained)
      for (Store &X : Stores)
        if (auto D = T.distance(X.At, At)) {
          if (*D == 0 && X.Val->W == Val->W) {
            X.Val = Val;
            return true;
          }
          if (*D < int64_t(X.Val->W / 8) && -*D < int64_t(Val->W / 8))
            return no("writes over a part of what it wrote");
        }
    Stores.push_back({At, Val});
    return true;
  }
  N call(CallBase &C, bool &Done) {
    auto *I = dyn_cast<IntrinsicInst>(&C);
    if (!I)
      return fail("a call");
    auto Two = [&](Op K) -> N {
      N X = value(I->getArgOperand(0)), Y = value(I->getArgOperand(1));
      return X && Y ? T.order(K, X, Y) : nullptr;
    };
    switch (I->getIntrinsicID()) {
    case Intrinsic::assume:
    case Intrinsic::experimental_noalias_scope_decl:
    case Intrinsic::sideeffect: Done = true; return nullptr;
    case Intrinsic::umin: return Two(Op::UMin);
    case Intrinsic::umax: return Two(Op::UMax);
    case Intrinsic::smin: return Two(Op::SMin);
    case Intrinsic::smax: return Two(Op::SMax);
    case Intrinsic::abs: {
      N X = value(I->getArgOperand(0));
      return X ? T.order(Op::SMax, X, T.times(X, APInt::getAllOnes(X->W))) : nullptr; // also right for the smallest number, which stays as it is
    }
    default: return fail("a call of " + Intrinsic::getBaseName(I->getIntrinsicID()));
    }
  }
  N compute(Instruction &I, bool &Done) {
    if (auto *X = dyn_cast<LoadInst>(&I))
      return load(*X);
    if (auto *X = dyn_cast<StoreInst>(&I)) {
      Done = store(*X);
      return nullptr;
    }
    if (auto *X = dyn_cast<GEPOperator>(&I))
      return gep(*X);
    if (auto *X = dyn_cast<CallBase>(&I))
      return call(*X, Done);
    if (isa<FPMathOperator>(I) || isa<FCmpInst>(I))
      return fail("floating point");
    const unsigned W = bits(I.getType());
    if (!W || I.getNumOperands() > 3)
      return fail(Twine("an instruction: ") + I.getOpcodeName());
    SmallVector<N, 3> A;
    for (Value *V : I.operands()) {
      A.push_back(value(V));
      if (!A.back())
        return nullptr;
    }
    if (auto *C = dyn_cast<ICmpInst>(&I))
      return compare(C->getPredicate(), A[0], A[1]);
    if (I.isShift()) {
      N R = T.shift(I.getOpcode() == Instruction::Shl ? Op::Shl : I.getOpcode() == Instruction::LShr ? Op::LShr : Op::AShr, A[0], A[1]);
      return R ? R : fail("a shift by too much");
    }
    switch (I.getOpcode()) {
    case Instruction::Freeze: return A[0];
    case Instruction::Select: return T.select(A[0], A[1], A[2]);
    case Instruction::Add: return T.add(A[0], A[1]);
    case Instruction::Sub: return T.sub(A[0], A[1]);
    case Instruction::Mul: return T.mul(A[0], A[1]);
    case Instruction::And: return T.both(Op::And, A[0], A[1]);
    case Instruction::Or: // for a counter whose low bits are free an `or` is an `add`
      return cast<PossiblyDisjointInst>(&I)->isDisjoint() && A[0]->Turns && !A[0]->Data && !A[1]->Data && W > 1 ? T.add(A[0], A[1]) : T.both(Op::Or, A[0], A[1]);
    case Instruction::Xor: // ~x is -1 - x, and as such a counter that goes down
      return A[1]->isConst() && A[1]->C[0].isAllOnes() && A[0]->Turns && !A[0]->Data && W > 1 ? T.sub(A[1], A[0]) : T.both(Op::Xor, A[0], A[1]);
    case Instruction::ZExt: return wider(A[0], W, false);
    case Instruction::SExt: return wider(A[0], W, true);
    case Instruction::Trunc: return T.low(A[0], W);
    case Instruction::IntToPtr: return fail("a pointer made from a number"); // it can point into anything whose address is known, see `base`
    case Instruction::PtrToInt:
    case Instruction::PtrToAddr:
    case Instruction::BitCast: return A[0]->W == W ? A[0] : fail("a pointer of another size");
    default: return fail(Twine("an instruction: ") + I.getOpcodeName());
    }
  }

  void way(const BasicBlock *From, const BasicBlock *To, N When) {
    N &E = Edge[{From, To}];
    E = E ? T.either(E, When) : When;
  }
  bool leave(BasicBlock *B) {
    Instruction *E = B->getTerminator();
    if (isa<UncondBrInst>(E)) {
      way(B, E->getSuccessor(0), Here);
      return true;
    }
    if (auto *C = dyn_cast<CondBrInst>(E)) {
      N X = value(C->getCondition());
      if (!X)
        return false;
      BasicBlock *Yes = E->getSuccessor(0), *No = E->getSuccessor(1);
      if (!L.contains(Yes) || !L.contains(No)) {
        way(B, L.contains(Yes) ? Yes : No, Here);
        return Yes == No || require(X, L.contains(Yes));
      }
      way(B, Yes, T.land(Here, X)), way(B, No, T.land(Here, T.notOf(X)));
      return true;
    }
    auto *W = dyn_cast<SwitchInst>(E);
    if (!W)
      return no("a turn that ends in an unusual way");
    N X = value(W->getCondition()), None = T.bit(true);
    if (!X)
      return false;
    for (auto &Case : W->cases()) {
      N Is = T.eq(X, T.num(Case.getCaseValue()->getValue()));
      None = T.land(None, T.notOf(Is));
      if (L.contains(Case.getCaseSuccessor()))
        way(B, Case.getCaseSuccessor(), T.land(Here, Is));
      else if (!require(Is, false))
        return false;
    }
    if (!L.contains(W->getDefaultDest()))
      return no("a switch that leaves the loop");
    way(B, W->getDefaultDest(), T.land(Here, None));
    return true;
  }

public:
  bool walk(ArrayRef<N> Begin) {
    BasicBlock *H = L.getHeader(), *Latch = L.getLoopLatch();
    LoopBlocksRPO Order(const_cast<Loop *>(&L));
    Order.perform(&S.LI);
    for (BasicBlock *B : Order) {
      if (B == H) {
        Here = T.bit(true);
        for (auto [P, X] : zip_equal(H->phis(), Begin))
          Env[&P] = X;
      } else {
        Here = T.bit(false);
        for (BasicBlock *P : predecessors(B)) {
          N E = Edge.lookup({P, B});
          if (!E)
            return no("a circle inside of a turn");
          Here = T.either(Here, E);
        }
        if (S.DT.dominates(B, Latch)) // the ways out are ruled out by guards
          Here = T.bit(true);
        for (PHINode &P : B->phis()) {
          N X = nullptr;
          for (unsigned I = P.getNumIncomingValues(); I--;) {
            N Y = value(P.getIncomingValue(I));
            if (!Y)
              return false;
            X = X ? T.select(Edge.lookup({P.getIncomingBlock(I), B}), Y, X) : Y;
          }
          Env[&P] = X;
          ++Always;
        }
        Forks += !Here->isConst(1);
      }
      for (Instruction &I : *B) {
        if (I.isTerminator() || isa<PHINode>(I) || I.isDebugOrPseudoInst())
          continue;
        ++(Here->isConst(1) ? Always : Sometimes);
        bool Done = false;
        if (N X = compute(I, Done))
          Env[&I] = X;
        else if (!Done)
          return no(Twine("an instruction: ") + I.getOpcodeName());
      }
      ++(Here->isConst(1) ? Always : Sometimes);
      if (!leave(B))
        return false;
    }
    for (PHINode &P : H->phis()) {
      Next.push_back(value(P.getIncomingValueForBlock(Latch)));
      if (!Next.back())
        return false;
    }
    return true;
  }
};

// -- what a turn does, sorted ----------------------------------------------------------------------------------------------

struct Slot { // a phi of the header that stays as it is or counts
  PHINode *P;
  N First, Form;
  APInt Step;
};
struct Reduction {
  PHINode *P;
  ReduceOp Op;
  N Init, Acc, Lane; // what the loop begins with, the symbol for what a turn begins with, and what a turn contributes
};
struct Stream {
  N Root;
  int64_t Stride, Lo, Hi; // a turn touches bytes Lo to Hi, seen from Root + Stride * turn
  bool Reads, Writes;
};

} // namespace

struct PreparedReduce { // what is known about one loop. Points into the function: only good as long as nobody has changed it
  Terms T;
  const BasicBlock *Header = nullptr;
  std::string Text, Turn; // the turn as JSON, and its hash
  SmallVector<Slot, 8> Slots;
  SmallVector<Reduction, MostSlots> Reductions;
  SmallVector<Guard, 8> Once, Count;
  SmallVector<Stream, MostStreams> Streams;
  SmallVector<std::pair<unsigned, N>, 4> Outs; // stream, value. Both the place and the size of a turn's share are those of the stream's stride
  DenseMap<N, std::pair<unsigned, int64_t>> Where; // load -> stream, offset
  DenseMap<unsigned, int64_t> OutAt;               // stream -> offset of what is written
  struct Pair {
    unsigned A, B;
    bool Ask; // does the program have to compare the addresses?
  };
  SmallVector<Pair, 4> Apart;
  MapVector<Value *, N> Outer;
  DenseMap<N, unsigned> Listed; // numbers in Text
  unsigned Steps = 0, Forks = 0;

  bool fits(unsigned W) const {
    return (W == 4 || W == 8 || W == 16 || W == 32) && all_of(Reductions, [&](const Reduction &R) { return W * R.Acc->W <= 256; });
  }

  bool understand(LoopSite &S);
  json::Object describe(function_ref<json::Value(const Value *)> Names, bool Keep);

private:
  bool memory(LoopSite &S, const Walker &W);
  bool visit(LoopSite &S, const Walker &W, N X, SmallPtrSetImpl<N> &Seen);
  std::optional<unsigned> stream(LoopSite &S, N At, unsigned Bytes, bool Write, int64_t &Off);
};

namespace {

bool countable(Terms &T, const Guard &G) {
  if (G.Kind != Guard::Fact)
    return true;
  N X = G.X;
  if (X->K == Op::Eq)
    return !G.Is && X->A[1]->isConst(0) && T.moves(X->A[0]);
  if (X->K != Op::ULt && X->K != Op::SLt)
    return false;
  auto A = T.moves(X->A[0]), B = T.moves(X->A[1]);
  return A && B && (A->second.isZero() || B->second.isZero());
}

const char *exitKind(const PHINode &P, const Loop &L) {
  auto Outside = [&](const Value *V) { return any_of(V->users(), [&](const User *U) { return !L.contains(cast<Instruction>(U)); }); };
  return Outside(P.getIncomingValueForBlock(L.getLoopLatch())) ? "latch_value" : Outside(&P) ? "header_value" : "unused";
}

} // namespace

std::optional<unsigned> PreparedReduce::stream(LoopSite &S, N At, unsigned Bytes, bool Write, int64_t &Off) {
  auto No = [&](const char *Why) {
    S.fail(Why);
    return std::nullopt;
  };
  if (At->Uses)
    return No("a carried value decides about an address");
  auto M = T.moves(At);
  if (!M)
    return No("data decides about an address");
  if (M->second.isZero())
    return No(Write ? "writes to one place in every turn" : "reads one place in every turn");
  if (M->second.getSignificantBits() > 16) // before std::abs: the smallest number has none
    return No("elements with gaps between them");
  const int64_t Stride = M->second.getSExtValue();
  if (std::abs(Stride) != int64_t(Bytes))
    return No("elements with gaps between them");
  Lin X = T.lin(M->first);
  if (X.C.getSignificantBits() > 16)
    return No("an offset that is far from the start");
  Off = X.C.getSExtValue();
  X.C = APInt(64, 0);
  N Root = T.sum(X);
  if (std::abs(Off) > 4096)
    return No("an offset that is far from the start");
  auto *It = find_if(Streams, [&](const Stream &Y) { return Y.Root == Root && Y.Stride == Stride; });
  if (It == Streams.end()) {
    if (Streams.size() == MostStreams)
      return No("too much memory of different kinds");
    Streams.push_back({Root, Stride, Off, Off + Bytes, false, false});
    It = &Streams.back();
  }
  It->Lo = std::min(It->Lo, Off), It->Hi = std::max(It->Hi, Off + int64_t(Bytes));
  (Write ? It->Writes : It->Reads) = true;
  return unsigned(It - Streams.begin());
}

bool PreparedReduce::visit(LoopSite &S, const Walker &W, N X, SmallPtrSetImpl<N> &Seen) {
  if (!Seen.insert(X).second)
    return true;
  if (X->K == Op::Load) { // its address is not computed but known
    if (!W.Sure.contains(X))
      return S.fail("only some turns read something");
    int64_t Off = 0;
    auto I = stream(S, X->A[0], X->W / 8, false, Off);
    if (I)
      Where[X] = {*I, Off};
    return I.has_value();
  }
  return all_of(X->A, [&](N Y) { return visit(S, W, Y, Seen); });
}

bool PreparedReduce::memory(LoopSite &S, const Walker &W) {
  SmallPtrSet<N, 32> Seen;
  for (const Reduction &R : Reductions)
    if (!visit(S, W, R.Lane, Seen))
      return false;
  for (const Walker::Store &X : W.Stores)
    if (!visit(S, W, X.Val, Seen))
      return false;
  for (const Walker::Store &X : W.Stores) {
    int64_t Off = 0;
    auto I = stream(S, X.At, X.Val->W / 8, true, Off);
    if (!I)
      return false;
    if (!OutAt.try_emplace(*I, Off).second)
      return S.fail("a turn writes into the share of another one");
    Outs.push_back({*I, X.Val});
  }
  // A stream that is read and written: later turns must not read what earlier ones wrote.
  for (auto &[X, At] : Where) {
    const Stream &Y = Streams[At.first];
    if (!Y.Writes)
      continue;
    const int64_t Lo = OutAt.lookup(At.first), Hi = Lo + std::abs(Y.Stride), A = At.second, B = A + X->W / 8;
    if (Y.Stride > 0 ? A + Y.Stride < Hi : B + Y.Stride > Lo)
      return S.fail("reads what an earlier turn wrote");
  }
  for (unsigned I = 0; I < Streams.size(); ++I)
    for (unsigned J = I + 1; J < Streams.size(); ++J)
      if (Streams[I].Writes || Streams[J].Writes) {
        Value *A = base(Streams[I].Root), *B = base(Streams[J].Root);
        const bool Strangers = S.AA && A && B && S.AA->isNoAlias(MemoryLocation::getBeforeOrAfter(A), MemoryLocation::getBeforeOrAfter(B));
        Apart.push_back({I, J, !Strangers});
      }
  return true;
}

bool PreparedReduce::understand(LoopSite &S) {
  Loop &L = S.L;
  BasicBlock *H = L.getHeader(), *From = L.getLoopPredecessor(), *Latch = L.getLoopLatch();
  Header = H;
  if (!L.isInnermost() || !Latch || !From || !isStandardLoopEntry(L))
    return S.fail("not a loop with one way in, one way back and none inside");
  unsigned Size = 0, Phis = 0;
  for (BasicBlock *B : L.blocks())
    Size += unsigned(B->size());
  for (PHINode &P : H->phis()) {
    ++Phis;
    if (P.getType()->isFPOrFPVectorTy())
      return S.fail("carries a floating-point number: the order of the operations decides how it is rounded, so FAddReassoc is refused");
  }
  if (Size > 600 || Phis > 32)
    return S.fail("a large loop");

  // First walk: which phis stay as they are, and which count?
  SmallVector<N, 8> Begin, First;
  Walker One(T, S, /*Explained=*/false), Two(T, S, /*Explained=*/true);
  auto Bad = [&](const Walker &W) { return S.fail(W.Why); };
  for (PHINode &P : H->phis()) {
    First.push_back(Two.outer(P.getIncomingValueForBlock(From)));
    if (!First.back())
      return Bad(Two);
    Begin.push_back(T.make(Op::Carried, First.back()->W, {}, APInt(32, Begin.size())));
  }
  if (!One.walk(Begin))
    return Bad(One);
  SmallVector<unsigned, MostSlots> Open;
  unsigned I = 0;
  for (PHINode &P : H->phis()) {
    if (N D = T.sub(One.Next[I], Begin[I]); D->isConst()) {
      Begin[I] = T.add(First[I], T.times(T.turn(D->W), D->C[0]));
      Slots.push_back({&P, First[I], Begin[I], D->C[0]});
    } else
      Open.push_back(I);
    ++I;
  }
  if (Open.empty())
    return S.fail("no reduction");

  // Second walk: with formulas for these.
  if (!Two.walk(Begin))
    return Bad(Two);
  uint32_t Mine = 0;
  for (unsigned J : Open)
    Mine |= Begin[J]->Uses;
  I = 0;
  for (PHINode &P : H->phis()) {
    if (!is_contained(Open, I)) {
      const Slot &X = *find_if(Slots, [&](const Slot &Y) { return Y.P == &P; });
      if (Two.Next[I] != T.add(X.Form, T.num(X.Step)))
        return S.fail("a counter that is something else at a second look");
    } else {
      const unsigned W = Begin[I]->W;
      if (!P.getType()->isIntegerTy() || (W != 8 && W != 16 && W != 32 && W != 64))
        return S.fail("a carried value that is neither a counter nor a whole number of 8 to 64 bits");
      N Lane = nullptr;
      ReduceOp How = ReduceOp::None;
      for (ReduceOp K : Known)
        if (!Lane && (Lane = peel(T, Two.Next[I], Begin[I], K)))
          How = K;
      if (!Lane)
        return S.fail("a carried value that is neither a counter nor a reduction");
      if (Lane->Uses & Mine)
        return S.fail("a reduction that depends on another carried value");
      Reductions.push_back({&P, How, First[I], Begin[I], Lane});
    }
    ++I;
  }
  if (Reductions.size() > MostSlots)
    return S.fail("more reductions than registers for them");
  for (const Walker::Store &X : Two.Stores)
    if ((X.At->Uses | X.Val->Uses) & Mine)
      return S.fail("a store sees a reduction before the loop has ended");

  for (const Guard &G : Two.Guards) {
    if (!G.X->Turns)
      Once.push_back(G);
    else if (countable(T, G))
      Count.push_back(G);
    else
      return S.fail("an exit whose turn cannot be computed");
  }
  if (Count.empty())
    return S.fail("no way out that counts");
  if (!memory(S, Two))
    return false;
  Outer = Two.Outer;
  Steps = Two.Always + Two.Sometimes / 2, Forks = Two.Forks;
  raw_string_ostream(Text) << json::Value(describe(nullptr, /*Keep=*/true));
  Turn = sha256Hex(Text);
  return true;
}

// The turn as numbered formulas, in the form that turns.py reads for all of Engine A, and "reductions". `Names` says what the symbols are; without it
// they are only told apart.
json::Object PreparedReduce::describe(function_ref<json::Value(const Value *)> Names, bool Keep) {
  SmallVector<N, 64> Order;
  DenseMap<N, unsigned> At;
  std::function<int64_t(N)> Num = [&](N X) -> int64_t {
    if (auto It = At.find(X); It != At.end())
      return It->second;
    for (N Y : X->A)
      Num(Y);
    Order.push_back(X);
    return At[X] = unsigned(Order.size() - 1);
  };
  auto Place = [](const PHINode *P) { return int64_t(std::distance(P->getParent()->begin(), P->getIterator())); };
  auto GuardsOf = [&](ArrayRef<Guard> List) {
    json::Array R;
    for (const Guard &G : List)
      R.push_back(json::Object{{"kind", G.Kind == Guard::Fact ? "fact" : G.Kind == Guard::Unsigned ? "unsigned" : "signed"}, {"node", Num(G.X)}, {"is", G.Is}});
    return R;
  };
  json::Object O;
  json::Array SlotsJ, ReductionsJ, StreamsJ, OutsJ, ApartJ, Nodes;
  for (const Slot &X : Slots)
    SlotsJ.push_back(json::Object{{"phi", Place(X.P)}, {"first", Num(X.First)}, {"form", Num(X.Form)}, {"now", Num(T.add(X.Form, T.num(X.Step)))}});
  for (const Reduction &R : Reductions)
    ReductionsJ.push_back(json::Object{{"phi_index", Place(R.P)}, {"op", name(R.Op)}, {"width", int64_t(R.Acc->W)}, {"identity", identity(R.Op, R.Acc->W).getZExtValue()},
                                       {"lane_node", Num(R.Lane)}, {"init_node", Num(R.Init)}, {"acc_node", Num(R.Acc)}});
  O["once"] = GuardsOf(Once), O["count"] = GuardsOf(Count);
  for (const Stream &X : Streams)
    StreamsJ.push_back(json::Object{{"root", Num(X.Root)}, {"stride", X.Stride}, {"lo", X.Lo}, {"hi", X.Hi}, {"reads", X.Reads}, {"writes", X.Writes}});
  for (auto &[I, X] : Outs)
    OutsJ.push_back(json::Object{{"stream", int64_t(I)}, {"elements", json::Array{json::Array{OutAt.lookup(I), Num(X)}}}});
  for (const Pair &X : Apart)
    ApartJ.push_back(json::Array{int64_t(X.A), int64_t(X.B), X.Ask});
  O["slots"] = std::move(SlotsJ), O["reductions"] = std::move(ReductionsJ), O["streams"] = std::move(StreamsJ), O["outs"] = std::move(OutsJ), O["apart"] = std::move(ApartJ);
  for (const char *None : {"stop", "late", "tables", "blocks", "scratch", "kept"}) // other loops of Engine A have these
    O[None] = json::Array();
  O["paged"] = nullptr, O["copy"] = false;
  if (Names) { // values from outside that the loop uses, for whoever reads the loop on his own
    json::Array Live;
    for (auto &[V, X] : Outer)
      Live.push_back(json::Object{{"what", Names(V)}, {"node", Num(X)}});
    O["live"] = std::move(Live);
  }
  unsigned Syms = 0;
  for (N X : Order) {
    json::Array A, C;
    for (N Y : X->A)
      A.push_back(int64_t(At[Y]));
    if (X->K != Op::Carried)
      for (const APInt &Y : X->C)
        C.push_back(toString(Y, 10, false));
    json::Object E{{"op", OpNames[int(X->K)]}, {"w", int64_t(X->W)}, {"a", std::move(A)}, {"c", std::move(C)}};
    if (X->K == Op::Sym || X->K == Op::Carried)
      E["of"] = !Names ? json::Value(int64_t(Syms++)) : X->K == Op::Sym ? Names(X->V) : json::Value(json::Object{{"acc", int64_t(X->C[0].getZExtValue())}});
    Nodes.push_back(std::move(E));
  }
  O["nodes"] = std::move(Nodes);
  if (Keep)
    Listed = std::move(At);
  return O;
}

namespace {

// -- formulas as code -------------------------------------------------------------------------------------------------------

// The operations that numbers and vectors of numbers share. `Lanes` = 0: plain numbers.
struct Maker {
  IR &B;
  unsigned Lanes;
  Type *ints(unsigned W) const { return Lanes ? static_cast<Type *>(FixedVectorType::get(B.getIntNTy(W), Lanes)) : B.getIntNTy(W); }
  Value *constant(const APInt &C) const { return ConstantInt::get(ints(C.getBitWidth()), C); }

  Value *operator()(N X, function_ref<Value *(N)> Get) const {
    const unsigned W = X->W;
    auto A = [&](unsigned I) { return Get(X->A[I]); };
    switch (X->K) {
    case Op::Const: return constant(X->C[0]);
    case Op::Sum: {
      Value *S = nullptr;
      for (bool Minus : {false, true}) // what is subtracted comes last, so that there is something to subtract it from
        for (unsigned I = 0; I < X->A.size(); ++I) {
          APInt K = X->C[I + 1];
          const bool Down = W > 1 && K.isNegative() && (-K).isPowerOf2();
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
    case Op::Ext: return B.CreateTrunc(A(0), ints(W)); // `low` makes no others
    case Op::Eq: return B.CreateICmpEQ(A(0), A(1));
    case Op::ULt: return B.CreateICmpULT(A(0), A(1));
    case Op::SLt: return B.CreateICmpSLT(A(0), A(1));
    case Op::Select: return B.CreateSelect(A(0), A(1), A(2));
    case Op::UMin: return B.CreateBinaryIntrinsic(Intrinsic::umin, A(0), A(1));
    case Op::UMax: return B.CreateBinaryIntrinsic(Intrinsic::umax, A(0), A(1));
    case Op::SMin: return B.CreateBinaryIntrinsic(Intrinsic::smin, A(0), A(1));
    case Op::SMax: return B.CreateBinaryIntrinsic(Intrinsic::smax, A(0), A(1));
    case Op::Sym:
    case Op::Carried:
    case Op::Turn:
    case Op::Load: break;
    }
    report_fatal_error("evis vec: a formula that is no operation");
  }
};

// Values from outside, frozen: the new code looks at some that the loop might have left alone, and a branch on poison is undefined.
struct Outside {
  IR B; // at the end of the block in front of everything
  DenseMap<Value *, Value *> Frozen;
  explicit Outside(Instruction *Where) : B(Where) {}
  Value *get(Value *V) {
    if (isGuaranteedNotToBeUndefOrPoison(V))
      return V;
    Value *&F = Frozen[V];
    return F ? F : F = B.CreateFreeze(V);
  }
};

// Formulas that do not depend on the turn, as plain numbers.
struct Scalars {
  IR &B;
  Terms &T;
  Outside &Out;
  DenseMap<N, Value *> Memo = DenseMap<N, Value *>();

  Value *ptr(N X) {
    Value *V = base(X);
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
    } else
      V = Maker{B, 0}(X, [&](N Y) { return (*this)(Y); });
    return Memo[X] = V;
  }
};

// W turns at once.
struct Lanes {
  IR &B;
  PreparedReduce &S;
  unsigned W;
  function_ref<Value *(N)> Fixed;           // a number that does not change
  function_ref<Value *(unsigned)> Pointer;  // byte 0 of a stream at the first of these turns
  function_ref<Value *()> Time;             // the first of these turns, 64 bits
  DenseMap<N, Value *> Memo = DenseMap<N, Value *>();

  Type *type(unsigned Bits) { return FixedVectorType::get(B.getIntNTy(Bits), W); }
  // A stream that goes down has its later turns in front.
  Value *place(unsigned I, int64_t Off) {
    const int64_t Stride = S.Streams[I].Stride, By = Stride > 0 ? Off : Off + (int64_t(W) - 1) * Stride;
    return By ? B.CreateGEP(B.getInt8Ty(), Pointer(I), B.getInt64(uint64_t(By))) : Pointer(I);
  }
  Value *turned(unsigned I, Value *V) { return S.Streams[I].Stride > 0 ? V : B.CreateVectorReverse(V); }

  Value *operator()(N X) {
    if (Value *V = Memo.lookup(X))
      return V;
    Value *V;
    if (X->isConst())
      V = Maker{B, W}(X, nullptr);
    else if (X->fixed())
      V = B.CreateVectorSplat(W, Fixed(X));
    else if (auto M = S.T.moves(X)) { // base + D * turn
      SmallVector<Constant *, 32> Far;
      for (unsigned I = 0; I < W; ++I)
        Far.push_back(ConstantInt::get(B.getContext(), M->second * APInt(X->W, I, false, true)));
      Value *First = B.CreateMul(B.CreateTrunc(Time(), B.getIntNTy(X->W)), ConstantInt::get(B.getContext(), M->second));
      if (!M->first->isConst(0))
        First = B.CreateAdd(First, Fixed(M->first));
      V = B.CreateAdd(B.CreateVectorSplat(W, First), ConstantVector::get(Far));
    } else if (X->K == Op::Load) {
      auto [I, Off] = S.Where.lookup(X);
      V = turned(I, B.CreateAlignedLoad(type(X->W), place(I, Off), Align(1)));
    } else
      V = Maker{B, W}(X, [&](N Y) { return (*this)(Y); });
    return Memo[X] = V;
  }

  // The new accumulators of a block that begins with `Acc`, and what it writes. All loads come before all stores.
  SmallVector<Value *, MostSlots> block(ArrayRef<Value *> Acc) {
    SmallVector<Value *, MostSlots> R;
    SmallVector<Value *, 4> Vals;
    for (auto [X, A] : zip_equal(S.Reductions, Acc))
      R.push_back(emitScalarOp(B, X.Op, A, (*this)(X.Lane)));
    for (auto &[I, X] : S.Outs)
      Vals.push_back((*this)(X));
    for (auto [X, V] : zip_equal(S.Outs, Vals))
      B.CreateAlignedStore(turned(X.first, V), place(X.first, S.OutAt.lookup(X.first)), Align(1));
    return R;
  }
};

// -- the program --------------------------------------------------------------------------------------------------------------

// How many turns pass before a guard fails, at least. Exact as long as nothing wraps around, and never too many. The same as in
// evis_vec_symbolic.cpp, instruction by instruction: proofs.py proves both of them from their IR.
Value *turnsUntil(IR &B, Scalars &At, const Guard &G) {
  Terms &T = At.T;
  Type *I64 = B.getInt64Ty();
  auto Num = [&](const APInt &X) { return ConstantInt::get(B.getContext(), X); };
  auto Wide = [&](Value *V) { return B.CreateZExt(V, I64); };
  auto Over = [&](Value *V, const APInt &D) { return D.isOne() ? V : B.CreateUDiv(V, Num(D)); };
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

// The turns that all counting conditions allow. The clamp keeps sizes from wrapping.
Value *turnsOf(IR &B, const PreparedReduce &S, Scalars &At) {
  Value *Turns = B.getInt64(uint64_t(1) << 56);
  for (const Guard &G : S.Count)
    Turns = B.CreateBinaryIntrinsic(Intrinsic::umin, Turns, turnsUntil(B, At, G));
  return Turns;
}

bool asks(const PreparedReduce &S) { return !S.Once.empty() || any_of(S.Apart, [](const PreparedReduce::Pair &X) { return X.Ask; }); }

// Everything that has to be true once, for `Turns` >= 1 turns.
Value *conditions(IR &B, const PreparedReduce &S, Scalars &Now, Value *Turns) {
  Value *Ok = B.getTrue();
  for (const Guard &G : S.Once) {
    Value *V = Now(G.X);
    Ok = B.CreateAnd(Ok, G.Is ? V : B.CreateNot(V));
  }
  if (none_of(S.Apart, [](const PreparedReduce::Pair &X) { return X.Ask; }))
    return Ok;
  SmallVector<std::pair<Value *, Value *>, MostStreams> Areas; // the bytes that these turns touch
  Value *Before = B.CreateSub(Turns, B.getInt64(1));
  for (const Stream &X : S.Streams) {
    Value *Far = B.CreateMul(Before, B.getInt64(uint64_t(std::abs(X.Stride)))), *From = B.CreateAdd(Now(X.Root), B.getInt64(uint64_t(X.Lo)));
    Areas.push_back({X.Stride > 0 ? From : B.CreateSub(From, Far), B.CreateAdd(Far, B.getInt64(uint64_t(X.Hi - X.Lo)))});
  }
  for (const PreparedReduce::Pair &X : S.Apart)
    if (X.Ask)
      Ok = B.CreateAnd(Ok, emitApart(B, Areas[X.A].first, Areas[X.A].second, Areas[X.B].first, Areas[X.B].second));
  return Ok;
}

void lower(PreparedReduce &S, LoopSite &Site, unsigned W, int64_t Least) {
  Loop &L = Site.L;
  Function &F = Site.F;
  LLVMContext &C = F.getContext();
  Terms &T = S.T;
  const DebugLoc Loc = L.getLoopPredecessor()->getTerminator()->getDebugLoc();

  LoopGuard::PreheaderFork P(L, /*EveryTurn=*/false);
  auto New = [&](const char *Name) { return BasicBlock::Create(C, Name, &F, P.Rest); };
  BasicBlock *Ask = asks(S) ? New("evis.ask") : nullptr, *Enter = New("evis.enter"), *Fast = New("evis.fast"), *End = New("evis.end");
  Instruction *Old = P.Test->getTerminator();
  Outside Out(Old);
  IR B(Old);
  Out.B.SetCurrentDebugLocation(Loc), B.SetCurrentDebugLocation(Loc);

  Scalars AtTest{B, T, Out};
  Value *Turns = turnsOf(B, S, AtTest);
  Value *Enough = B.CreateICmpUGE(Turns, B.getInt64(uint64_t(std::max<int64_t>(Least, W))));
  if (Ask) {
    B.SetInsertPoint(Ask);
    Scalars AtAsk{B, T, Out};
    B.CreateCondBr(conditions(B, S, AtAsk, Turns), Enter, P.Rest);
    P.skip(Ask);
  }

  B.SetInsertPoint(Enter);
  Scalars AtEnter{B, T, Out};
  SmallVector<Value *, MostStreams> Base;
  for (const Stream &X : S.Streams)
    Base.push_back(AtEnter.ptr(X.Root));
  Value *Limit = B.CreateSub(Turns, B.getInt64(W));
  B.SetInsertPoint(B.CreateBr(Fast)); // `Lanes` puts numbers that do not change in front of this

  IR V(Fast);
  V.SetCurrentDebugLocation(Loc);
  PHINode *K = V.CreatePHI(V.getInt64Ty(), 2);
  K->addIncoming(V.getInt64(0), Enter);
  SmallVector<Value *, MostSlots> Acc;
  for (const Reduction &R : S.Reductions) {
    PHINode *A = V.CreatePHI(FixedVectorType::get(V.getIntNTy(R.Acc->W), W), 2, "evis.acc");
    A->addIncoming(ConstantVector::getSplat(ElementCount::getFixed(W), ConstantInt::get(C, identity(R.Op, R.Acc->W))), Enter);
    Acc.push_back(A);
  }
  auto Fixed = [&](N X) { return AtEnter(X); };
  auto Pointer = [&](unsigned I) { return V.CreateGEP(V.getInt8Ty(), Base[I], V.CreateMul(K, V.getInt64(uint64_t(S.Streams[I].Stride)))); };
  auto Time = [&]() -> Value * { return K; };
  Lanes Do{V, S, W, Fixed, Pointer, Time};
  auto Now = Do.block(Acc);
  Value *Next = V.CreateAdd(K, V.getInt64(W));
  K->addIncoming(Next, Fast);
  for (auto [A, X] : zip_equal(Acc, Now))
    cast<PHINode>(A)->addIncoming(X, Fast);
  Instruction *Latch = V.CreateCondBr(V.CreateICmpULE(Next, Limit), Fast, End);
  LoopGuard::markLoweredLatch(*Latch, /*DisableVectorize=*/true, /*DisableUnroll=*/false);

  B.SetInsertPoint(End);
  auto Behind = [&](Value *X) { // LCSSA: outside of the loop a phi stands for its values
    PHINode *Y = B.CreatePHI(X->getType(), 1);
    Y->addIncoming(X, Fast);
    return Y;
  };
  Value *Done = Behind(Next);
  SmallVector<Value *, MostSlots> Last;
  for (Value *X : Now)
    Last.push_back(Behind(X));
  Steps Moves;
  DenseMap<PHINode *, Value *> States;
  for (const Slot &X : S.Slots)
    Moves.set(X.P, X.Step);
  for (auto [R, X] : zip_equal(S.Reductions, Last))
    States[R.P] = emitFold(B, R.Op, X, P.At.lookup(R.P));
  P.close(Enough, Ask ? Ask : Enter, End, Done, Moves, States);
  // What is left for the loop itself are fewer than W turns, or runs that the test has sent there because they are short.
  LoopGuard::markLoweredLoop(L, /*DisableVectorize=*/true, /*DisableUnroll=*/false, /*AlignBytes=*/0);
}

bool allowed(const Function &F) { return isFunctionEligible(F, /*AllowMinSize=*/false, /*AllowStrictFP=*/false); }

// -- to be proved -----------------------------------------------------------------------------------------------------------------

Function *sample(Module &K, const Function *Like, Type *Result, unsigned Args, const Twine &Name) {
  LLVMContext &C = K.getContext();
  SmallVector<Type *, 6> Types(Args, PointerType::get(C, 0));
  Function *F = Function::Create(FunctionType::get(Result, Types, false), GlobalValue::ExternalLinkage, Name, K);
  F->setDoesNotThrow();
  if (Like)
    for (const char *X : {"target-cpu", "target-features"})
      if (Like->hasFnAttribute(X)) // -Ctarget-cpu=x86-64-v3 sets the first one alone
        F->addFnAttr(Like->getFnAttribute(X));
  BasicBlock::Create(C, "", F);
  return F;
}
Value *field(IR &B, Value *P, uint64_t Off) { return B.CreateGEP(B.getInt8Ty(), P, B.getInt64(Off)); }

// i64 f(ptr numbers): how many turns the program lets the fast loop have, 0 if it does not enter it. What comes from outside is read from `numbers`, 8
// bytes each. Only to be read and proved: proofs.entrance.
json::Value entrance(Module &K, PreparedReduce &S, const std::string &Name) {
  Function *F = sample(K, nullptr, Type::getInt64Ty(K.getContext()), 1, Name);
  IR B(&F->getEntryBlock());
  Outside None(B.CreateRet(B.getInt64(0)));
  Instruction *End = F->getEntryBlock().getTerminator();
  B.SetInsertPoint(End);
  Scalars At{B, S.T, None};
  SmallVector<std::pair<unsigned, N>, 16> Symbols;
  for (auto &[X, I] : S.Listed)
    if (X->K == Op::Sym)
      Symbols.push_back({I, X});
  llvm::sort(Symbols, less_first());
  json::Array Nums;
  for (auto &[I, X] : Symbols) {
    At.Memo[X] = B.CreateTrunc(B.CreateAlignedLoad(B.getInt64Ty(), field(B, F->getArg(0), 8 * Nums.size()), Align(1)), B.getIntNTy(X->W));
    Nums.push_back(int64_t(I));
  }
  Value *Turns = turnsOf(B, S, At);
  Value *Ok = B.CreateAnd(B.CreateICmpUGE(Turns, B.getInt64(4)), conditions(B, S, At, Turns));
  Value *R = B.CreateSelect(Ok, Turns, B.getInt64(0));
  End->eraseFromParent();
  B.SetInsertPoint(&F->getEntryBlock());
  B.CreateRet(R);
  return json::Object{{"name", Name}, {"numbers", std::move(Nums)}};
}

// Which loops does LLVM turn into vectors itself? Asked on a copy, with the passes that come before its vectorizer.
SmallPtrSet<BasicBlock *, 8> vectorized(Function &F, ArrayRef<BasicBlock *> Headers, FunctionAnalysisManager &FAM) {
  SmallPtrSet<BasicBlock *, 8> R;
  CloneRehearsal Copy(F, &FAM);
  Function &G = Copy.fn();
  auto Mark = [](unsigned I) { return ("evis.loop." + Twine(I)).str(); };
  auto &LI = FAM.getResult<LoopAnalysis>(G);
  for (auto [I, H] : enumerate(Headers))
    if (Loop *L = LI.getLoopFor(cast<BasicBlock>(Copy.VMap[H])))
      addStringMetadataToLoop(L, Mark(unsigned(I)).c_str());
  FunctionPassManager FPM;
  FPM.addPass(InstCombinePass()); // makes op(phi, select(c, x, identity)) of select(c, op(phi, x), phi), which the vectorizer needs
  FPM.addPass(createFunctionToLoopPassAdaptor(LoopRotatePass()));
  FPM.addPass(LoopVectorizePass());
  FPM.run(G, FAM);
  FAM.invalidate(G, PreservedAnalyses::none());
  for (Loop *L : FAM.getResult<LoopAnalysis>(G).getLoopsInPreorder())
    if (getBooleanLoopAttribute(L, "llvm.loop.isvectorized"))
      for (auto [I, H] : enumerate(Headers))
        if (findOptionMDForLoop(L, Mark(unsigned(I))))
          R.insert(H);
  return R;
}

} // namespace

// -- what evis_vec.cpp and evis_plugin.cpp need of this file: they declare it for themselves, since evis_vec.h is frozen ----------------------

// The reductions of a loop, in the order of their phis. Empty, and S.Why, if it has none that can be lowered. Changes nothing.
SmallVector<ReductionSlot, 4> detectReductions(LoopSite &S) {
  PreparedReduce R;
  SmallVector<ReductionSlot, 4> Out;
  if (R.understand(S))
    for (const Reduction &X : R.Reductions)
      Out.push_back({X.P, X.Op, X.Acc->W, identity(X.Op, X.Acc->W).getZExtValue(), R.Listed.lookup(X.Lane)});
  return Out;
}

// Two functions, to be compiled and proved:
//   void pare_ext_<hash>_<W>_reduce(ptr numbers, ptr acc_in, ptr acc_out, ptr stream0, ..)   one block of W turns
//   void pare_fold_<hash>_<W>(ptr acc_in, ptr init_in, ptr scalar_out)                      what stands behind the fast loop
// Vectors lie 32 bytes apart, numbers 8. `numbers` are values that do not change. Returns what a prover has to know, or why there is no such block.
// `For` ends the names, for a turn that is there more than once, see surveyReduce.
json::Value emitReduceSample(Module &K, const Function &Like, PreparedReduce &S, unsigned W, StringRef For) {
  if (!S.fits(W))
    return "more than one register for a reduction";
  LLVMContext &C = K.getContext();
  const std::string Id = S.Turn.substr(0, 24) + "_" + std::to_string(W) + For.str(), Name = "pare_ext_" + Id + "_reduce", Fold = "pare_fold_" + Id;
  auto Vector = [&](const Reduction &R) { return FixedVectorType::get(IntegerType::get(C, R.Acc->W), W); };

  Function *F = sample(K, &Like, Type::getVoidTy(C), 3 + unsigned(S.Streams.size()), Name);
  for (unsigned I = 0; I < F->arg_size(); ++I)
    F->addParamAttr(I, Attribute::NoAlias); // the program has made sure of it
  IR B(&F->getEntryBlock());
  json::Array Nums; // as in the text of the turn; -1 is the number of the first turn
  auto Read = [&](unsigned Bits, int64_t Node) {
    Value *V = B.CreateAlignedLoad(B.getIntNTy(std::max(Bits, 8u)), field(B, F->getArg(0), 8 * Nums.size()), Align(1));
    Nums.push_back(Node);
    return B.CreateTrunc(V, B.getIntNTy(Bits));
  };
  DenseMap<N, Value *> Got;
  std::function<Value *(N)> Number = [&](N X) -> Value * {
    if (Value *V = Got.lookup(X))
      return V;
    auto It = S.Listed.find(X); // a part of a formula need not have a number of its own
    Value *V = It != S.Listed.end() && !X->isConst() ? Read(X->W, It->second) : Maker{B, 0}(X, Number);
    return Got[X] = V;
  };
  Value *First = nullptr;
  auto Time = [&] { return First ? First : First = Read(64, -1); };
  auto Pointer = [&](unsigned I) -> Value * { return F->getArg(3 + I); };
  SmallVector<Value *, MostSlots> Acc;
  for (auto [I, R] : enumerate(S.Reductions))
    Acc.push_back(B.CreateAlignedLoad(Vector(R), field(B, F->getArg(1), SlotBytes * I), Align(1)));
  Lanes Do{B, S, W, Number, Pointer, Time};
  for (auto [I, X] : enumerate(Do.block(Acc)))
    B.CreateAlignedStore(X, field(B, F->getArg(2), SlotBytes * I), Align(1));
  B.CreateRetVoid();

  Function *G = sample(K, &Like, Type::getVoidTy(C), 3, Fold);
  G->addParamAttr(2, Attribute::NoAlias);
  IR E(&G->getEntryBlock());
  SmallVector<Value *, MostSlots> All;
  for (auto [I, R] : enumerate(S.Reductions)) {
    // Volatile: this load stands for a register of the fast loop. LLVM would take it apart into two halves, and the code proved would not be the program's.
    Value *X = E.CreateAlignedLoad(Vector(R), field(E, G->getArg(0), SlotBytes * I), Align(1), /*isVolatile=*/true);
    All.push_back(emitFold(E, R.Op, X, E.CreateAlignedLoad(E.getIntNTy(R.Acc->W), field(E, G->getArg(1), 8 * I), Align(1))));
  }
  for (auto [I, X] : enumerate(All))
    E.CreateAlignedStore(X, field(E, G->getArg(2), 8 * I), Align(1));
  E.CreateRetVoid();
  return json::Object{{"name", Name}, {"fold", Fold}, {"lanes", int64_t(W)}, {"numbers", std::move(Nums)}};
}

// <OutDir>/reduce/<id>.json and .ll, in the form of the other surveys of Engine A. They have a folder of their own because those who read the others would
// take these blocks for theirs. Changes nothing.
//
// "turns" has the samples of a turn under its hash. They are compiled as the function that they come from. If another function of the module has the same
// turn and is compiled for something else (`target_feature`), its loops need samples of their own: "samples" of such a loop says under which key.
void surveyReduce(Module &M, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, StringRef Hook, StringRef OutDir) {
  AnalysisCacheGuard Clean(M, FAM);
  Module K("evis-vec-reduce", M.getContext());
  K.setDataLayout(M.getDataLayout()), K.setTargetTriple(M.getTargetTriple());
  json::Object Functions, Turns;
  json::Array Loops;
  StringMap<SmallVector<std::string, 1>> Compiled; // turn -> for which processors there are samples of it
  SmallVector<Function *> All; // copies of functions are made on the way
  for (Function &F : M)
    if (!F.isDeclaration())
      All.push_back(&F);
  for (Function *F : All) {
    Functions[F->getName().str()] = FP.own(*F);
    const TargetFeatures &Has = TargetFeatures::of(*F);
    if (!allowed(*F) || !Has.has(Feat_AVX2))
      continue;
    const std::string Processor = Has.Cpu + " " + join(Has.Enabled, ",");
    auto &LI = FAM.getResult<LoopAnalysis>(*F);
    auto &DT = FAM.getResult<DominatorTreeAnalysis>(*F);
    auto &AA = FAM.getResult<AAManager>(*F);
    DenseMap<const BasicBlock *, int64_t> Number;
    for (BasicBlock &B : *F)
      Number.try_emplace(&B, int64_t(Number.size()));
    auto Names = [&](const Value *V) -> json::Value {
      if (auto *A = dyn_cast<Argument>(V))
        return json::Object{{"arg", int64_t(A->getArgNo())}};
      if (auto *I = dyn_cast<Instruction>(V))
        return json::Object{{"at", json::Array{Number.lookup(I->getParent()), int64_t(std::distance(I->getParent()->begin(), I->getIterator()))}}};
      if (auto *G = dyn_cast<GlobalValue>(V))
        return json::Object{{"global", G->getName()}};
      return json::Object{{"other", "constant"}};
    };
    SmallVector<std::pair<BasicBlock *, json::Object>, 4> Mine;
    for (Loop *L : LI.getLoopsInPreorder()) {
      if (!L->isInnermost() || LoopGuard::isLowered(*L))
        continue;
      LoopSite Site(*F, *L, DT, LI, Has, &AA);
      PreparedReduce S;
      json::Object O{{"function", F->getName()}, {"header", Number.lookup(L->getHeader())}, {"innermost", true}};
      if (DebugLoc D = L->getStartLoc())
        O["source"] = (Twine(D->getFilename()) + ":" + Twine(D->getLine())).str();
      if (!S.understand(Site)) {
        O["why"] = Site.Why;
        if (Site.Why != "no reduction")
          Loops.push_back(std::move(O));
        continue;
      }
      auto &Known = Compiled[S.Turn];
      auto *Mine_ = find(Known, Processor);
      const size_t At = size_t(Mine_ - Known.begin());
      const std::string For = At ? "_p" + std::to_string(At) : "", Samples = S.Turn + For;
      if (Mine_ == Known.end()) { // many functions share a turn
        Known.push_back(Processor);
        json::Array Ks;
        for (unsigned W : {4u, 8u, 16u, 32u})
          Ks.push_back(emitReduceSample(K, *F, S, W, For));
        Turns[Samples] = json::Object{{"blocks", std::move(Ks)}, {"text", S.Text}, {"lanes", entrance(K, S, "pare_enter_" + S.Turn.substr(0, 24) + For + "_reduce")}, {"copy", nullptr}};
      }
      if (!For.empty())
        O["samples"] = Samples;
      json::Object About = S.describe(Names, /*Keep=*/false);
      json::Array List;
      for (const json::Value &X : *About.getArray("reductions"))
        List.push_back(X);
      for (auto [X, R] : zip_equal(List, S.Reductions))
        (*X.getAsObject())["exit_kind"] = exitKind(*R.P, *L);
      O["reductions"] = std::move(List), O["about"] = std::move(About);
      O["turn"] = S.Turn, O["steps"] = int64_t(S.Steps), O["forks"] = int64_t(S.Forks);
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
    report_fatal_error("evis vec: a sample of a reduction is broken");
  SmallString<128> Path(OutDir);
  sys::path::append(Path, "reduce");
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

// Null, and S.Why, if the loop is not the one that was proved. An entry is one of vec_lanes with "reductions" among its parameters.
std::shared_ptr<PreparedReduce> prepareReduce(LoopSite &S, const LoweringEntry &E) {
  auto No = [&](const char *Why) {
    S.fail(Why);
    return nullptr;
  };
  const json::Array *Want = E.Params.getArray("reductions");
  if (E.Kind != "vec_lanes" || !Want || Want->empty())
    return No("no entry for a reduction");
  for (const json::Value &X : *Want)
    if (const json::Object *O = X.getAsObject(); !O || none_of(Known, [&](ReduceOp K) { return O->getString("op") == StringRef(name(K)); }))
      return No("an operation that may not be regrouped");
  if (!allowed(S.F))
    return No("an attribute of the function forbids it");
  if (!S.Features.has(Feat_AVX2))
    return No("the processor lacks AVX2");
  if (LoopGuard::isLowered(S.L))
    return No("this loop has been lowered already");
  if (!S.AA)
    return No("nobody can say which pointers are apart");
  auto R = std::make_shared<PreparedReduce>();
  if (!R->understand(S))
    return nullptr;
  if (R->Turn != E.paramStr("turn_sha256"))
    return No("the turn is not the one that was proved");
  if (Want->size() != R->Reductions.size())
    return No("an entry for other reductions");
  for (auto [X, Y] : zip_equal(*Want, R->Reductions))
    if (const json::Object &O = *X.getAsObject(); O.getString("op") != StringRef(name(Y.Op)) || O.getInteger("width") != int64_t(Y.Acc->W))
      return No("an entry for other reductions");
  const int64_t Lanes = E.paramInt("lanes");
  if (Lanes < 0 || Lanes > 32 || !R->fits(unsigned(Lanes)) || E.paramInt("width", Lanes) != Lanes)
    return No("no such number of lanes");
  return R;
}

// `Known` says that the loop was the right one before other loops of the function were lowered. It is derived again all the same, because it points to
// values, and some of them may be others by now: if that changes the turn, the loop stays as it is.
bool lowerReduce(LoopSite &S, const LoweringEntry &E, const PreparedReduce *Known) {
  if (Known && Known->Header != S.L.getHeader())
    return S.fail("this was prepared for another loop");
  auto R = prepareReduce(S, E);
  if (!R)
    return false;
  lower(*R, S, unsigned(E.paramInt("lanes")), E.min());
  return true;
}

} // namespace evis::vec::detail
