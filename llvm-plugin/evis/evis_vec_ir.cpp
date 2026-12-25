// evis_vec_ir.cpp - Engine A: formulas and what becomes of them, see evis_vec_ir.h.
#include "evis_vec_ir.h"
#include "evis_digests.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"
#include <charconv>
#include <cstdint>
#include <numeric>

namespace evis::vec::ir {

// -- formulas ---------------------------------------------------------------------------------------------------------------

const char *opName(Op K, Dialect D) {
  static const char *const Names[] = {"const", "sym", "init", "start", "carried", "kept", "turn", "sum", "mul", "and", "or", "xor", "not", "shl", "lshr", "ashr", "zext", "sext",
                                      "ext", "concat", "load", "eq", "ult", "slt", "select", "umin", "umax", "smin", "smax",
                                      "fadd", "fsub", "fmul", "fdiv", "fsqrt", "fma", "fpext", "fptrunc", "sitofp", "uitofp", "fcmp",
                                      "bitreverse", "ctlz", "cttz", "uadd_sat", "usub_sat", "sadd_sat", "ssub_sat", "udiv", "urem", "sdiv", "srem"};
  static_assert(std::size(Names) == size_t(Op::SRem) + 1);
  return K == Op::Carried && D == Dialect::Reduce ? "sym" : Names[size_t(K)]; // a reduction's phi is one more number to the proof
}

void Lin::add(N X, const APInt &K) {
  for (auto &[Y, L] : T)
    if (Y == X) {
      L += K;
      return;
    }
  T.push_back({X, K});
}
void Lin::add(const Lin &X, const APInt &K) {
  C += X.C * K;
  for (auto &[Y, L] : X.T)
    add(Y, L * K);
}

Value *baseOf(N X) {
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

const char *PointerGuard::refuse(Dialect D, const Instruction &I) {
  if (!isa<IntToPtrInst>(I))
    return nullptr;
  switch (D) {
  case Dialect::Lanes:
  case Dialect::Walker:
  case Dialect::Reduce: break;
  case Dialect::ColdExit: return "an integer turned into a pointer";
  case Dialect::DynOut: return "a number that becomes a pointer: inttoptr"; // nobody knows which memory it means
  }
  return "a pointer made from a number";
}
const char *PointerGuard::refuseSum(N Address, N Then) {
  const Value *To = baseOf(Then);
  return To && To != baseOf(Address) ? "an index that leads from one pointer to another" : nullptr;
}
const char *PointerGuard::refuseIndex(N Index) {
  SmallPtrSet<N, 16> Seen;
  SmallVector<N, 16> Todo{Index};
  while (!Todo.empty()) {
    N Y = Todo.pop_back_val();
    if (!Seen.insert(Y).second)
      continue;
    if (Y->K == Op::Sym && Y->V->getType()->isPointerTy())
      return "an address made of two pointers";
    if (Y->K != Op::Load && Y->K != Op::Init) // the address of a number is no part of the number
      append_range(Todo, Y->A);
  }
  return nullptr;
}

// -- what both families do ----------------------------------------------------------------------------------------------------

// Is this number of bits surely less than W? Constants that are not have been dealt with before.
static bool below(N By, unsigned W) {
  if (By->K == Op::ZExt)
    return (By->A[0]->W < 7 && 1u << By->A[0]->W <= W) || below(By->A[0], W);
  return By->isConst() || (By->K == Op::And && any_of(By->A, [&](N X) { return X->isConst() && X->C[0].ult(W); }));
}
static void appendDec(SmallVectorImpl<char> &Out, uint64_t Val) {
  char Buf[24];
  auto [Ptr, Ec] = std::to_chars(Buf, Buf + sizeof(Buf), Val);
  (void)Ec;
  Out.append(Buf, Ptr);
}
static void appendHex(SmallVectorImpl<char> &Out, uint64_t Val, const char *Digits) {
  char Buf[16];
  char *End = Buf + sizeof(Buf), *P = End;
  do {
    *--P = Digits[Val & 0xf];
    Val >>= 4;
  } while (Val);
  Out.append(P, End);
}
static void appendAPIntHex(SmallVectorImpl<char> &Out, const APInt &X) {
  static constexpr char Upper[] = "0123456789ABCDEF";
  if (X.getBitWidth() <= 64) {
    appendHex(Out, X.getZExtValue(), Upper);
    return;
  }
  const uint64_t *Raw = X.getRawData();
  unsigned Top = X.getNumWords();
  while (Top > 0 && Raw[Top - 1] == 0)
    --Top;
  if (Top == 0) {
    Out.push_back('0');
    return;
  }
  appendHex(Out, Raw[Top - 1], Upper);
  for (unsigned I = Top - 1; I > 0; --I) {
    uint64_t Word = Raw[I - 1];
    char Buf[16];
    for (int J = 15; J >= 0; --J) {
      Buf[J] = Upper[Word & 0xf];
      Word >>= 4;
    }
    Out.append(Buf, Buf + 16);
  }
}
N Formulas::make(Op K, unsigned W, ArrayRef<N> A, ArrayRef<APInt> C, Value *V) {
  static constexpr char Lower[] = "0123456789abcdef";
  SmallString<128> Buf;
  appendDec(Buf, unsigned(K));
  Buf.push_back(',');
  appendDec(Buf, W);
  Buf.append(",0x");
  appendHex(Buf, reinterpret_cast<uintptr_t>(V), Lower);
  for (N X : A) {
    Buf.push_back(',');
    appendDec(Buf, X->Id);
  }
  for (const APInt &X : C) {
    Buf.push_back(';');
    appendAPIntHex(Buf, X);
  }
  auto &Slot = All[std::string(Buf.data(), Buf.size())];
  if (!Slot) {
    Slot = std::make_unique<Node>();
    Slot->K = K, Slot->W = W, Slot->Id = unsigned(All.size()), Slot->V = V;
    Slot->A.assign(A.begin(), A.end()), Slot->C.assign(C.begin(), C.end());
    Slot->Turns = K == Op::Turn, Slot->Data = K == Op::Load, Slot->Open = K == Op::Start, Slot->Keeps = K == Op::Kept;
    Slot->Shifts = (K == Op::Shl || K == Op::LShr || K == Op::AShr) && !below(A[1], W);
    if (K == Op::Carried)
      Slot->Uses = 1u << C[0].getZExtValue();
    for (N X : A) {
      Slot->Turns |= X->Turns, Slot->Data |= X->Data, Slot->Open |= X->Open, Slot->Keeps |= X->Keeps;
      Slot->Shifts |= X->Shifts, Slot->Uses |= X->Uses;
    }
  }
  return Slot.get();
}
Lin Formulas::parts(N X) const {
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
N Formulas::made(Lin X) {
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
N Formulas::add(N X, N Y) {
  Lin R = lin(X);
  R.add(lin(Y), APInt(X->W, 1));
  return sum(std::move(R));
}
N Formulas::sub(N X, N Y) {
  Lin R = lin(X);
  R.add(lin(Y), APInt::getAllOnes(X->W));
  return sum(std::move(R));
}
N Formulas::plus(N X, int64_t K) { return add(X, num(APInt(X->W, uint64_t(K), true, true))); }
N Formulas::times(N X, const APInt &K) {
  Lin R(APInt(X->W, 0));
  R.add(lin(X), K);
  return sum(std::move(R));
}
N Formulas::mul(N X, N Y) {
  if (X->isConst())
    std::swap(X, Y);
  if (Y->isConst())
    return times(X, Y->C[0]);
  if (X->Id > Y->Id)
    std::swap(X, Y);
  return make(Op::Mul, X->W, {X, Y});
}
N Formulas::notOf(N X) {
  if (X->isConst())
    return num(~X->C[0]);
  return X->K == Op::Not ? X->A[0] : make(Op::Not, X->W, {X});
}
N Formulas::zext(N X, unsigned W) {
  if (X->W == W)
    return X;
  if (X->isConst())
    return num(X->C[0].zext(W));
  return make(Op::ZExt, W, {X->K == Op::ZExt ? X->A[0] : X});
}
std::optional<std::pair<N, APInt>> Formulas::moves(N X) {
  if (X->Data || X->Open || X->Uses || X->Keeps)
    return std::nullopt;
  Lin Terms = lin(X), R(Terms.C);
  APInt D(X->W, 0);
  for (auto &[Y, K] : Terms.T) {
    if (Y->K == Op::Turn)
      D = K;
    else if (Y->Turns)
      return std::nullopt;
    else
      R.add(Y, K);
  }
  return std::pair{sum(R), D};
}
std::optional<int64_t> Formulas::distance(N X, N Y) {
  N D = sub(Y, X);
  return D->isConst() ? std::optional<int64_t>(D->C[0].getSExtValue()) : std::nullopt;
}
SmallVector<Value *, 16> Formulas::values() const {
  SmallVector<Value *, 16> R;
  for (auto &[Key, X] : All)
    if (X->V)
      R.push_back(X->V);
  return R;
}

// -- Lanes and ColdExit ---------------------------------------------------------------------------------------------------------

// An upper bound, as an unsigned number. With `Given`, for turns in which these facts hold.
APInt Terms::top(N X, const Facts *Given) {
  if (!Given)
    return topWith(X, nullptr, Tops);
  DenseMap<N, APInt> Local;
  return topWith(X, Given, Local);
}
APInt Terms::topWith(N X, const Facts *Given, DenseMap<N, APInt> &Cache) {
  if (auto It = Cache.find(X); It != Cache.end())
    return It->second;
  unsigned W = X->W;
  APInt Max = APInt::getMaxValue(W), R = Max;
  auto Of = [&](unsigned I) { return topWith(X->A[I], Given, Cache); };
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
    const unsigned Wide = 2 * W + 8;
    APInt S = X->C[0].zext(Wide);
    bool Over = false; // with more than 256 parts
    for (unsigned I = 0; I < X->A.size() && !Over; ++I)
      S = S.uadd_ov(Of(I).zext(Wide) * X->C[I + 1].zext(Wide), Over);
    if (!Over && S.getActiveBits() <= W)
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
  case Op::Ctlz:
  case Op::Cttz: R = APInt(W, W); break;
  case Op::UDiv: R = Of(0).udiv(X->C[0]); break;
  case Op::URem: R = APIntOps::umin(Of(0), X->C[0] - 1); break;
  default: break;
  }
  if (Given)
    for (auto &[F, Is] : *Given) {
      if (F->K == Op::ULt && Is && F->A[0] == X && F->A[1]->isConst())
        R = APIntOps::umin(R, F->A[1]->C[0] - 1);
      if (F->K == Op::SLt && !Is && F->A[0] == X && F->A[1]->isConst(0))
        R = APIntOps::umin(R, APInt::getSignedMaxValue(W));
    }
  Cache[X] = R;
  return R;
}
Lin Terms::lin(N X) {
  if (X->K != Op::Shl || !X->A[1]->isConst())
    return parts(X);
  Lin R(APInt(X->W, 0));
  R.add(lin(X->A[0]), APInt::getOneBitSet(X->W, X->A[1]->C[0].getLimitedValue(X->W - 1)));
  return R;
}
N Terms::sum(Lin X) {
  erase_if(X.T, [](auto &Y) { return Y.second.isZero(); });
  if (X.C.isZero() && X.T.size() == 1)
    if (auto &[Y, K] = X.T[0]; K.isPowerOf2() && !K.isOne() && Y->Data)
      return make(Op::Shl, Y->W, {Y, num(Y->W, K.logBase2())});
  return made(std::move(X));
}
N Terms::both(Op K, N X, N Y) { // and, or, xor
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
N Terms::shl(N X, N By) {
  if (!By->isConst())
    return make(Op::Shl, X->W, {X, By});
  unsigned S = By->C[0].getLimitedValue(X->W);
  return S >= X->W ? num(X->W, 0) : times(X, APInt::getOneBitSet(X->W, S));
}
N Terms::lshr(N X, N By) {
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
N Terms::ashr(N X, N By) {
  if (By->isConst(0))
    return X;
  if (X->isConst() && By->isConst())
    return num(X->C[0].ashr(By->C[0]));
  if (positive(X))
    return lshr(X, By);
  return make(Op::AShr, X->W, {X, By});
}
N Terms::sext(N X, unsigned W) {
  if (X->W == W)
    return X;
  if (X->isConst())
    return num(X->C[0].sext(W));
  if (X->W > 1 && positive(X))
    return zext(X, W);
  return make(Op::SExt, W, {X->K == Op::SExt ? X->A[0] : X});
}
N Terms::ext(N X, unsigned Lo, unsigned W) {
  if (!Lo && W == X->W)
    return X;
  const std::pair<N, uint64_t> Key{X, (uint64_t(Lo) << 32) | W};
  if (auto It = Exts.find(Key); It != Exts.end())
    return It->second;
  N R = extUncached(X, Lo, W);
  Exts[Key] = R;
  return R;
}
N Terms::extUncached(N X, unsigned Lo, unsigned W) {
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
N Terms::concat(ArrayRef<N> Parts) {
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
N Terms::eq(N X, N Y) {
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
N Terms::ult(N X, N Y) {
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
N Terms::slt(N X, N Y) {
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
N Terms::select(N C, N X, N Y) {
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
N Terms::order(Op K, N X, N Y) { // the four minima and maxima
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
N Terms::again(N X, ArrayRef<N> A) {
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
N Terms::replace(N X, function_ref<N(N)> Leaf, DenseMap<N, N> &Memo) {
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
N Terms::later(N X, int64_t By) {
  DenseMap<N, N> Memo;
  return replace(X, [&](N Y) { return Y->K == Op::Turn ? plus(Y, By) : nullptr; }, Memo);
}
// A fixed address, as one that memory is sorted by and an offset.
std::pair<N, int64_t> Terms::split(N At) {
  Lin X = lin(At);
  int64_t Off = X.C.getSExtValue();
  X.C = APInt(64, 0);
  return {sum(X), Off};
}

// -- Reduce and DynOut -----------------------------------------------------------------------------------------------------------

N LeanTerms::both(Op K, N X, N Y) { // and, or, xor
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
N LeanTerms::shift(Op K, N X, N By) {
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
N LeanTerms::sext(N X, unsigned W) {
  if (X->W == W)
    return X;
  if (X->isConst())
    return num(X->C[0].sext(W));
  if (X->K == Op::ZExt)
    return zext(X, W);
  return make(Op::SExt, W, {X->K == Op::SExt ? X->A[0] : X});
}
N LeanTerms::low(N X, unsigned W) { // the W lowest bits
  if (W == X->W)
    return X;
  const std::pair<N, unsigned> Key{X, W};
  if (auto It = Lows.find(Key); It != Lows.end())
    return It->second;
  N R = lowUncached(X, W);
  Lows[Key] = R;
  return R;
}
N LeanTerms::lowUncached(N X, unsigned W) {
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
N LeanTerms::eq(N X, N Y) {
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
N LeanTerms::ult(N X, N Y) {
  if (X == Y || Y->isConst(0))
    return bit(false);
  if (X->isConst()) {
    if (Y->isConst())
      return bit(X->C[0].ult(Y->C[0]));
    return X->C[0].isMaxValue() ? bit(false) : notOf(ult(Y, num(X->C[0] + 1)));
  }
  return Y->isConst(1) ? eq(X, num(X->W, 0)) : make(Op::ULt, 1, {X, Y});
}
N LeanTerms::slt(N X, N Y) {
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
N LeanTerms::select(N C, N X, N Y) {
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
N LeanTerms::order(Op K, N X, N Y) { // the four minima and maxima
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
N LeanTerms::reduce(ReduceOp K, N X, N Y) {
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
N LeanTerms::peel(N X, N A, ReduceOp K) {
  static const std::map<ReduceOp, Op> Kinds{{ReduceOp::Xor, Op::Xor}, {ReduceOp::Or, Op::Or}, {ReduceOp::And, Op::And}, {ReduceOp::UMin, Op::UMin},
                                            {ReduceOp::UMax, Op::UMax}, {ReduceOp::SMin, Op::SMin}, {ReduceOp::SMax, Op::SMax}};
  // `acc = c ? acc + x : acc + y` again and again: each choice has the one before it on both sides. So every choice is looked at once.
  DenseMap<N, N> Chosen;
  auto Peel = [&](auto &&Self, N X) -> N {
    if (X == A)
      return num(identity(K, A->W));
    if (!(X->Uses & A->Uses))
      return nullptr;
    if (X->K == Op::Select) {
      if (X->A[0]->Uses & A->Uses)
        return nullptr;
      if (auto It = Chosen.find(X); It != Chosen.end())
        return It->second;
      N P = Self(Self, X->A[1]), Q = Self(Self, X->A[2]);
      N R = P && Q ? select(X->A[0], P, Q) : nullptr;
      Chosen[X] = R;
      return R;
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
      Rest = sum(std::move(R));
    } else {
      if (X->K != Kinds.at(K) || ((X->A[0]->Uses & A->Uses) && (X->A[1]->Uses & A->Uses)))
        return nullptr;
      const bool First = (X->A[0]->Uses & A->Uses) != 0;
      In = X->A[First ? 0 : 1], Rest = X->A[First ? 1 : 0];
    }
    N P = Self(Self, In);
    if (!P)
      return nullptr;
    return P->isConst() && P->C[0] == identity(K, A->W) ? Rest : reduce(K, P, Rest);
  };
  return Peel(Peel, X);
}
// X with other nodes in place of some. All rules are applied again, so that what gets simpler does.
N LeanTerms::with(N X, DenseMap<N, N> &To) {
  if (N Y = To.lookup(X))
    return Y;
  if (X->A.empty())
    return X;
  SmallVector<N, 4> A;
  bool Same = true;
  for (N Y : X->A) {
    A.push_back(with(Y, To));
    Same &= A.back() == Y;
  }
  N R = Same ? X : again(X, A);
  To[X] = R;
  return R;
}
N LeanTerms::clock(N X) { // with turns in place of what was kept: as if every turn kept something
  DenseMap<N, N> To{{make(Op::Kept, 64, {}), turn()}};
  return with(X, To);
}
N LeanTerms::again(N X, ArrayRef<N> A) {
  switch (X->K) {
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
  case Op::Shl:
  case Op::LShr:
  case Op::AShr: {
    N R = shift(X->K, A[0], A[1]);
    return R ? R : make(X->K, X->W, A); // no value, on a way that is not taken
  }
  case Op::ZExt: return zext(A[0], X->W);
  case Op::SExt: return sext(A[0], X->W);
  case Op::Ext: return low(A[0], X->W); // `low` makes no others
  case Op::Load: return make(Op::Load, X->W, A);
  case Op::Eq: return eq(A[0], A[1]);
  case Op::ULt: return ult(A[0], A[1]);
  case Op::SLt: return slt(A[0], A[1]);
  case Op::Select: return select(A[0], A[1], A[2]);
  case Op::UMin:
  case Op::UMax:
  case Op::SMin:
  case Op::SMax: return order(X->K, A[0], A[1]);
  default: return X; // nothing is below it
  }
}

const char *name(ReduceOp Op) {
  if (isOrdered(Op))
    return Op == FAddOrdered ? "fadd_ordered" : Op == FSubOrdered ? "fsub_ordered" : "fmul_ordered";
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
APInt identity(ReduceOp Op, unsigned W) {
  switch (Op) {
  case ReduceOp::And:
  case ReduceOp::UMin: return APInt::getAllOnes(W);
  case ReduceOp::SMin: return APInt::getSignedMaxValue(W);
  case ReduceOp::SMax: return APInt::getSignedMinValue(W);
  default: return APInt(W, 0);
  }
}
static Intrinsic::ID foldOf(ReduceOp Op) {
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
Value *emitFold(IR &B, ReduceOp Op, Value *Lanes, Value *Init) { return emitScalarOp(B, Op, Init, B.CreateUnaryIntrinsic(foldOf(Op), Lanes)); }

// -- formulas as code -------------------------------------------------------------------------------------------------------

Type *vec(IR &B, unsigned Lanes, unsigned W) { return FixedVectorType::get(B.getIntNTy(W), Lanes); }
Type *Maker::reals(unsigned W) const {
  Type *One = W == 32 ? B.getFloatTy() : B.getDoubleTy();
  return Lanes ? FixedVectorType::get(One, Lanes) : One;
}
Value *Maker::operator()(N X, function_ref<Value *(N)> Get) const {
  unsigned W = X->W;
  auto A = [&](unsigned I) { return Get(X->A[I]); };
  auto R = [&](unsigned I) { return B.CreateBitCast(A(I), reals(X->A[I]->W)); };
  auto Bits = [&](Value *V) { return B.CreateBitCast(V, ints(W)); };
  if (X->K >= Op::BitReverse) {
    SmallVector<Value *, 2> Of;
    for (unsigned I = 0; I < X->A.size(); ++I)
      Of.push_back(A(I));
    return BitopEmitter::emit(B, X, Of);
  }
  switch (X->K) {
  case Op::Const: return constant(X->C[0]);
  case Op::Sum: {
    Value *S = nullptr;
    for (bool Minus : {false, true}) // what is subtracted comes last, so that there is something to subtract it from
      for (unsigned I = 0; I < X->A.size(); ++I) {
        APInt K = X->C[I + 1];
        const bool Down = W > 1 ? K.isNegative() && (-K).isPowerOf2() : K.isOne() && !lean(D); // of one bit, 1 is -1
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
  default: break;
  }
  if (lean(D))
    report_fatal_error("evis vec: a formula that is no operation");
  return nullptr; // `Lanes` says no
}

Value *freezeLanes(IR &B, Value *Lanes) {
  const unsigned Floats = Lanes->getType()->getPrimitiveSizeInBits().getFixedValue() / 32;
  Type *T = FixedVectorType::get(B.getFloatTy(), Floats);
  SmallVector<int, 32> Wide(2 * Floats, PoisonMaskElem);
  std::iota(Wide.begin(), Wide.begin() + Floats, 0);
  Value *Fenced = B.CreateIntrinsic(Intrinsic::arithmetic_fence, {T}, {B.CreateBitCast(Lanes, T)});
  Value *Frozen = B.CreateFreeze(B.CreateShuffleVector(Fenced, Wide));
  return B.CreateBitCast(B.CreateShuffleVector(Frozen, ArrayRef(Wide).take_front(Floats)), Lanes->getType());
}

Value *Outside::get(Value *V) {
  Value *Is = At ? At->lookup(V) : nullptr;
  if (Is)
    V = Is;
  if (isGuaranteedNotToBeUndefOrPoison(V))
    return V;
  Value *&F = Frozen[V];
  return F ? F : F = (Is && Here ? *Here : B).CreateFreeze(V);
}

Value *Scalars::ptr(N X) {
  Value *V = T.base(X);
  if (!V)
    return B.CreateIntToPtr((*this)(X), B.getPtrTy());
  Lin Rest = T.lin(X);
  erase_if(Rest.T, [&](auto &Y) { return Y.first->K == Op::Sym && Y.first->V == V; });
  N By = T.sum(Rest);
  return By->isConst(0) ? Out.get(V) : B.CreateGEP(B.getInt8Ty(), Out.get(V), (*this)(By));
}
Value *Scalars::operator()(N X) {
  if (Value *V = Memo.lookup(X))
    return V;
  if (!Time && (X->K == Op::Turn || X->K == Op::Load))
    report_fatal_error("evis vec: a formula of a turn in front of the loop");
  Value *V;
  if (X->K == Op::Sym) {
    V = Out.get(X->V);
    if (V->getType()->isPointerTy())
      V = B.CreatePtrToInt(V, B.getInt64Ty());
    else if (V->getType()->isFloatingPointTy())
      V = B.CreateBitCast(V, B.getIntNTy(X->W));
  } else if (X->K == Op::Init) {
    V = Out.Loaded.lookup(X);
    if (!V) {
      Scalars Fixed{Out.B, T, Out}; // it may load something as well
      Value *Pointer = Fixed.ptr(X->A[0]), *If = nullptr;
      // This may be a part of what a turn reads in one piece, or several such pieces together: all that there is to say about any of these bytes has to hold.
      for (const Fence &G : Out.Fences)
        if (auto At = T.distance(G.Root, X->A[0]); At && *At < G.Hi && G.Lo < *At + int64_t(X->W / 8)) {
          Value *Is = Fixed(G.If);
          If = If && If != Is ? Out.B.CreateAnd(If, Is) : Is;
        }
      if (If) {
        Type *One = vec(B, 1, X->W);
        V = Out.B.CreateMaskedLoad(One, Pointer, Align(1), Out.B.CreateBitCast(If, vec(B, 1, 1)), Constant::getNullValue(One));
        V = Out.B.CreateBitCast(V, B.getIntNTy(X->W));
      } else
        V = Out.B.CreateAlignedLoad(B.getIntNTy(X->W), Pointer, Align(1));
      Out.Loaded[X] = V = Out.B.CreateFreeze(V);
    }
  } else if (X->K == Op::Turn)
    V = B.CreateTrunc(Time, B.getIntNTy(X->W));
  else if (X->K == Op::Load)
    V = B.CreateFreeze(B.CreateAlignedLoad(B.getIntNTy(X->W), ptr(X->A[0]), Align(1)));
  else
    V = Maker{B, 0, T.D}(X, [&](N Y) { return (*this)(Y); });
  return Memo[X] = V;
}

Value *BitopEmitter::emit(IR &B, N X, ArrayRef<Value *> A) {
  return detail::emitBitopsOp(B, {detail::BitopKind(unsigned(X->K) - unsigned(Op::BitReverse)), X->W, X->C.empty() ? APInt(X->W, 0) : X->C[0]}, A[0], A.size() > 1 ? A[1] : nullptr);
}

bool CalleeInliner::call(CallBase &C, detail::TurnHost &H, N &Result) {
  detail::TurnHost::Term R = nullptr;
  const bool Done = detail::traceCallee(C, H, R);
  Result = static_cast<N>(R);
  return Done;
}

Value *turnsUntil(IR &B, Scalars &At, const Guard &G) {
  Formulas &T = At.T;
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

// -- surveys ---------------------------------------------------------------------------------------------------------------

SmallVector<Function *> defined(Module &M) {
  SmallVector<Function *> R;
  for (Function &F : M)
    if (!F.isDeclaration())
      R.push_back(&F);
  return R;
}

std::string surveyId(const Module &M, StringRef Hook, const Function *Alone) {
  return sha256Hex(Alone ? (Hook + "\n" + M.getModuleIdentifier() + "\n" + Alone->getName()).str() : M.getModuleIdentifier()).substr(0, 24);
}

SurveyFile::SurveyFile(const char *Samples, const Module &M) : M(M), K(Samples, M.getContext()) { K.setDataLayout(M.getDataLayout()), K.setTargetTriple(M.getTargetTriple()); }

void SurveyFile::write(StringRef Hook, StringRef OutDir, StringRef Kind, const Function *Alone) {
  if (Loops.empty())
    return;
  if (verifyModule(K, &errs()))
    report_fatal_error("evis vec: a sample of the survey " + Kind + " is broken");
  SmallString<128> Path(OutDir);
  sys::path::append(Path, Kind);
  if (std::error_code EC = sys::fs::create_directories(Path)) {
    errs() << "evis vec: " << Path << ": " << EC.message() << "\n";
    return;
  }
  sys::path::append(Path, surveyId(M, Hook, Alone));
  json::Object O{{"module", M.getModuleIdentifier()}, {"hook", Hook}, {"kernels", evisVecSourceKey()}, {"functions", std::move(Functions)}, {"loops", std::move(Loops)}, {"turns", std::move(Turns)}};
  if (!Refused.empty())
    O["refused"] = std::move(Refused);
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

} // namespace evis::vec::ir
