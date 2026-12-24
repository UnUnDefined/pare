// evis_vec_dynout.cpp - Engine A, loops whose output does not keep step with their input, and copies whose length is only known when they run.
//
//   compact  A turn writes one element and moves on, or it does neither: filters. Eight turns at once: a mask says who is kept, a table of 256 rows
//            says how to put those side by side, and exactly as many bytes are written as eight turns of the loop write.
//   expand   A turn writes 1 to 4 elements. For most data it is always the same number: escaping, UTF-16 to UTF-8. W turns at once if all of them are of
//            that kind. If one is not, nothing has been written, and the loop itself goes on, until such a turn is done. Turns
//            that always write the same number (RGB to RGBA) are the case without a question.
//   copy     dst[i] = dst[i - distance], and memcpy and memmove of a length that is only known when they run. The length is asked first:
//            16 to 31 bytes are two overlapping moves right here, from 32 on a kernel is called where that pays (for memcpy: only if the plan
//            says so), and everything else stays what it was.
//
// THE REWRITE is that of Engine A: the loop itself stays, and in front of it, or of each of its turns, goes a test and a fast loop. The untouched loop
// always does at least the last turn, so all that is used behind it is computed by the code that was there before.
//
// WHERE A TURN WRITES depends on all turns before it. A phi that data moves is a cursor. In a compaction it is now + unit * kept, where `kept` counts the turns
// that kept something. That is never more than the turns so far, which is all that is needed: what has to hold for a cursor in the loop is
// asked in front of it for every value that it could have (`room`). In an expansion that is under way every cursor is a counter. A filter may write into its
// own input, as Vec::retain does: what a turn writes lies where turns up to that one have read (`conditions`). Not so if a turn reads after it has written.
//
// WHAT IS WRITTEN. Not one byte behind the last element that the loop itself would have written: another thread, a canary or a page that nobody may touch
// can begin there: `exactWrite`. Only with "slack" in the plan are whole vectors written, and
// only if nobody can tell: into memory that this function has just been given and that nobody has written to (`freshRoom`). Whoever read those
// bytes would read undefined ones, and any value will do for them.
//
// UNDEF AND POISON. The proofs know numbers only. So the new code freezes what it is made of, once for all of its uses: values from outside and carried ones in
// `Outside`, memory in `Lanes::load`. One number for every use is among what the loop itself may have done.
//
// WHY IT MAY BE BELIEVED. A plan names the turn by its hash, and the turn is derived again here. tools/pare_opt_x86_ext/dynout_proofs.py proves with two
// solvers that the turn is what the contract of layer 1 says, that the conditions in front are enough, and what the machine code of each
// piece does: for a compaction for all 256 masks, together with the bytes of the table. The survey writes these pieces as functions.
#include "evis_vec.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/CFG.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsX86.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"
#include "llvm/Transforms/Scalar/LoopPassManager.h"
#include "llvm/Transforms/Scalar/LoopRotation.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include "llvm/Transforms/Utils/ValueMapper.h"
#include "llvm/Transforms/Vectorize/LoopVectorize.h"

using namespace llvm;

namespace evis {
const char *evisVecSourceKey(); // evis_digests.h
}

namespace evis::vec::detail {

Function *copyKernel(Module &M); // evis_vec_symbolic.cpp: (dst, distance, length), right if the source does not begin inside of dst[1 .. length): distance <= ~length

namespace {

using IR = IRBuilder<>;

constexpr unsigned MostStreams = 3; // areas that are read: a sample has six arguments, and numbers, output and sometimes the values take the others
constexpr unsigned MostWays = 64;   // ways through a turn
constexpr unsigned MostGrowth = 4;  // elements that a turn writes

// Copies rsi[0 .. rdx) to rdi, rdx >= 4. Every store lies inside rdi[0 .. rdx). Right if rdi - rsi is 0 or, unsigned, at least rdx. This is kParserCopy of
// evis_seq_kernels.inc, letter by letter, which files of this engine may not include. tools/test_evis_vec_dynout.py compares the two texts, and
// dynout_proofs.py proves the one that stands here. Python finds it by the words in front of it and behind it.
const char kWideCopy[] = R"pare(
    cmp rdx, 32
    jb 2f
    vmovdqu ymm1, ymmword ptr [rsi + rdx - 32]
    lea rcx, [rdx - 32]
    xor eax, eax
    .p2align 6
6:
    vmovdqu ymm0, ymmword ptr [rsi + rax]
    vmovdqu ymmword ptr [rdi + rax], ymm0
    add rax, 32
    cmp rax, rcx
    jb 6b
    vmovdqu ymmword ptr [rdi + rdx - 32], ymm1
    jmp 5f
2:
    cmp edx, 16
    jb 3f
    vmovdqu xmm0, xmmword ptr [rsi]
    vmovdqu xmm1, xmmword ptr [rsi + rdx - 16]
    vmovdqu xmmword ptr [rdi], xmm0
    vmovdqu xmmword ptr [rdi + rdx - 16], xmm1
    jmp 5f
3:
    cmp edx, 8
    jb 4f
    mov rax, qword ptr [rsi]
    mov rcx, qword ptr [rsi + rdx - 8]
    mov qword ptr [rdi], rax
    mov qword ptr [rdi + rdx - 8], rcx
    jmp 5f
4:
    mov eax, dword ptr [rsi]
    mov ecx, dword ptr [rsi + rdx - 4]
    mov dword ptr [rdi], eax
    mov dword ptr [rdi + rdx - 4], ecx
5:
)pare";

// -- formulas -------------------------------------------------------------------------------------------------------------

// Bit vectors of at most 64 bits, pointers too. The names are those that tools/pare_opt_x86_ext/turns.py reads. `Carried` never leaves this file.
enum class Op : uint8_t {
  Const, Sym, // a number; a value from before the loop, or what a phi of the header has where the new code stands
  Carried,    // a phi of the header that is not explained
  Kept,       // how far the cursors have moved
  Turn,       // the number of the turn, counted from there
  Sum,        // C[0] + the sum of A[i] * C[i + 1]
  Mul, And, Or, Xor, Not, Shl, LShr, AShr, ZExt, SExt,
  Ext,  // W bits of A[0] from bit C[0] on
  Load, // memory at A[0]
  Eq, ULt, SLt, Select, UMin, UMax, SMin, SMax
};
const char *const OpNames[] = {"const", "sym", "carried", "kept", "turn", "sum", "mul", "and", "or", "xor", "not", "shl", "lshr", "ashr", "zext", "sext",
                               "ext", "load", "eq", "ult", "slt", "select", "umin", "umax", "smin", "smax"};

struct Node {
  Op K;
  unsigned W, Id;
  SmallVector<const Node *, 3> A;
  SmallVector<APInt, 2> C;
  Value *V = nullptr;
  bool Turns = false, Data = false, Keeps = false; // depends on the turn; on what a turn loads; on how far the cursors are
  bool Shifts = false;                             // by a number that is not known, which may be too much: then it has no value
  uint32_t Uses = 0;                               // which phis of the header that are not explained: a bit for each
  bool isConst() const { return K == Op::Const; }
  bool isConst(uint64_t X) const { return K == Op::Const && C[0] == X; }
  bool fixed() const { return !Turns && !Data && !Keeps && !Uses; }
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
  bool Numbers = false; // a pointer becomes a number in this loop. q + (p - q) is p as a formula, but memory of q: no address says any more what it is based on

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
      Slot->Turns = K == Op::Turn, Slot->Data = K == Op::Load, Slot->Keeps = K == Op::Kept;
      Slot->Shifts = (K == Op::Shl || K == Op::LShr || K == Op::AShr) && !A[1]->isConst();
      if (K == Op::Carried)
        Slot->Uses = 1u << C[0].getZExtValue();
      for (N X : A)
        Slot->Turns |= X->Turns, Slot->Data |= X->Data, Slot->Keeps |= X->Keeps, Slot->Shifts |= X->Shifts, Slot->Uses |= X->Uses;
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
  // The part of X that does not move, and by how much X moves per turn.
  std::optional<std::pair<N, APInt>> moves(N X) {
    if (X->Data || X->Uses || X->Keeps)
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

  // X with other nodes in place of some. All rules are applied again, so that what gets simpler does.
  N with(N X, DenseMap<N, N> &To) {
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
  N clock(N X) { // with turns in place of what was kept: as if every turn kept something
    DenseMap<N, N> To{{make(Op::Kept, 64, {}), turn()}};
    return with(X, To);
  }

private:
  N again(N X, ArrayRef<N> A) {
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
    case Op::Const:
    case Op::Sym:
    case Op::Carried:
    case Op::Kept:
    case Op::Turn: break;
    }
    return X;
  }
};

// -- one turn, way by way -------------------------------------------------------------------------------------------------

struct Guard {
  enum KindT { Fact, Unsigned, Signed } Kind; // X is `Is`; or: X, a count of fewer than 64 bits, does not wrap around as such a number
  N X;
  bool Is;
  bool operator==(const Guard &G) const { return Kind == G.Kind && X == G.X && Is == G.Is; }
};
struct Store {
  N At, Val;
};
struct Way { // from the header back to it
  SmallVector<Guard, 8> Guards;
  SmallVector<Store, 4> Stores;
  SmallPtrSet<N, 16> Loads;
  SmallVector<N, 8> Next; // what each phi of the header ends the turn with
  unsigned Steps = 0;     // instructions
  bool Rereads = false;   // loads something after it has stored something, and nobody has said yet that this is another place
};
struct Fork { // where ways part. Without a condition: the end of way number Yes
  N Cond = nullptr;
  unsigned Yes = 0, No = 0;
};

// Follows every way through a turn by itself. What a block does that several ways share is looked at once for each of them.
struct Walker {
  using End = std::optional<unsigned>; // number of a fork
  struct Path {
    DenseMap<Value *, N> Env;
    DenseMap<N, bool> Known; // what was decided on the way here
    SmallPtrSet<const BasicBlock *, 16> Been;
    Way Does;
  };
  Terms &T;
  const LoopSite &S;
  const Loop &L;
  const DataLayout &DL;
  const bool Explained; // are the counters known? The first walk only finds out what they are
  std::string Why;
  std::vector<Way> Ways;
  std::vector<Fork> Forks;
  MapVector<Value *, N> Outer; // values from outside that the loop uses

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
  End none(const Twine &X) {
    no(X);
    return std::nullopt;
  }

  static unsigned bits(Type *Ty) {
    if (Ty->isPointerTy())
      return Ty->getPointerAddressSpace() ? 0 : 64;
    return Ty->isIntegerTy() && Ty->getIntegerBitWidth() <= 64 ? Ty->getIntegerBitWidth() : 0;
  }
  N now(PHINode &P) { return T.make(Op::Sym, bits(P.getType()), {}, {}, &P); }
  N outer(Value *V) {
    if (N X = Outer.lookup(V))
      return X;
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

  // Every way from the header back to it, and the number of the first fork.
  End walk(ArrayRef<N> Begin) {
    Path P;
    for (auto [X, Y] : zip_equal(L.getHeader()->phis(), Begin))
      P.Env[&X] = Y;
    return go(L.getHeader(), nullptr, std::move(P));
  }

  // Where a formula and no branch decides how far a cursor moves, or where something is written, the way is taken apart.
  bool straighten(ArrayRef<N> Begin, uint32_t Cursors) {
    for (unsigned F = 0; F < Forks.size(); ++F) {
      if (Forks[F].Cond)
        continue;
      const unsigned I = Forks[F].Yes;
      N C = nullptr;
      for (unsigned J = 0; J < Begin.size() && !C; ++J)
        if (Cursors >> J & 1)
          if (N D = T.sub(Ways[I].Next[J], Begin[J]); !D->isConst() && !(C = decides(D)))
            return no("a carried value that is neither a counter nor moved by a few known steps");
      for (const Store &X : Ways[I].Stores)
        if (!C && X.At->Data)
          C = decides(X.At);
      if (!C)
        continue;
      if (C->Uses)
        return no("a cursor decides how far it moves");
      if (Ways.size() == MostWays)
        return no("too many ways through a turn");
      Way Other = Ways[I];
      given(Ways[I], C, true), given(Other, C, false);
      Ways.push_back(std::move(Other));
      Forks[F] = {C, unsigned(Forks.size()), unsigned(Forks.size() + 1)};
      Forks.push_back({nullptr, I}), Forks.push_back({nullptr, unsigned(Ways.size() - 1)});
    }
    return true;
  }

  // One bit: does the data of this turn lead to one of these ways?
  N when(unsigned F, function_ref<bool(unsigned)> In) const {
    const Fork &X = Forks[F];
    return X.Cond ? T.select(X.Cond, when(X.Yes, In), when(X.No, In)) : T.bit(In(X.Yes));
  }
  // What `Of` says about the way that is taken. Null where it does not matter.
  N pick(unsigned F, function_ref<N(unsigned)> Of) const {
    const Fork &X = Forks[F];
    if (!X.Cond)
      return Of(X.Yes);
    N A = pick(X.Yes, Of), B = pick(X.No, Of);
    return !A ? B : !B ? A : T.select(X.Cond, A, B);
  }

private:
  static N decides(N X) { // the condition of one bit that X is a choice by
    if (X->K == Op::Select && X->W > 1)
      return X->A[0];
    if ((X->K == Op::ZExt || X->K == Op::SExt) && X->A[0]->W == 1)
      return X->A[0];
    if (X->K == Op::Load)
      return nullptr;
    for (N Y : X->A)
      if (N C = decides(Y))
        return C;
    return nullptr;
  }
  void given(Way &W, N C, bool Is) {
    DenseMap<N, N> To{{C, T.bit(Is)}};
    for (Store &X : W.Stores)
      X.At = T.with(X.At, To), X.Val = T.with(X.Val, To);
    for (N &X : W.Next)
      X = T.with(X, To);
    for (Guard &G : W.Guards)
      G.X = T.with(G.X, To);
    erase_if(W.Guards, [](const Guard &G) { return G.Kind == Guard::Fact && G.X->isConst(G.Is); });
    SmallPtrSet<N, 16> Loads;
    for (N X : W.Loads)
      Loads.insert(T.with(X, To));
    W.Loads = std::move(Loads);
  }

  N value(Path &P, Value *V) {
    if (N X = P.Env.lookup(V))
      return X;
    if (auto *I = dyn_cast<Instruction>(V); I && L.contains(I))
      return fail("a value from a way that was not taken");
    return outer(V);
  }
  static std::optional<bool> settled(const Path &P, N X) {
    if (X->isConst())
      return X->isConst(1);
    if (auto It = P.Known.find(X); It != P.Known.end())
      return It->second;
    if (X->K == Op::Not)
      if (auto Y = settled(P, X->A[0]))
        return !*Y;
    return std::nullopt;
  }

  // X has to be `Is` in every turn that comes this way and goes on. It is asked of all turns, which is more than needed.
  bool require(Path &P, N X, bool Is) {
    if (X->isConst())
      return X->isConst(Is) || no("a way through the turn that always ends the loop");
    if (X->K == Op::Not)
      return require(P, X->A[0], !Is);
    if (X->K == Op::Select && X->A[2]->isConst(0) && Is)
      return require(P, X->A[0], true) && require(P, X->A[1], true);
    if (X->K == Op::Select && X->A[1]->isConst(1) && !Is)
      return require(P, X->A[0], false) && require(P, X->A[2], false);
    if ((X->K == Op::And && Is) || (X->K == Op::Or && !Is))
      return require(P, X->A[0], Is) && require(P, X->A[1], Is);
    if (X->Data)
      return no("data can end the loop, and what the turns behind it read may not be there");
    if (Explained) {
      const Guard G{Guard::Fact, X, Is};
      if (!is_contained(P.Does.Guards, G))
        P.Does.Guards.push_back(G);
    }
    return true;
  }

  // A counter in more bits is the same counter as long as it does not wrap around in the bits that it has.
  N wider(Path &P, N X, unsigned W, bool Signed) {
    if (Explained && X->Turns && X->W > 1)
      if (auto M = T.moves(X); M && !M->second.isZero()) {
        const Guard G{Signed ? Guard::Signed : Guard::Unsigned, X, true};
        if (!is_contained(P.Does.Guards, G))
          P.Does.Guards.push_back(G);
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
  N gep(Path &P, GEPOperator &G) {
    N R = value(P, G.getPointerOperand());
    SmallMapVector<Value *, APInt, 4> Var;
    APInt Off(64, 0);
    if (!R || !G.getType()->isPointerTy() || !G.collectOffset(DL, 64, Var, Off))
      return fail("an address of another kind");
    R = T.add(R, T.num(Off));
    for (auto &[V, K] : Var) {
      N X = value(P, V);
      if (!X)
        return nullptr;
      R = T.add(R, T.times(wider(P, X, 64, /*Signed=*/true), K));
    }
    return R;
  }
  static bool element(Type *Ty) { return Ty->isIntegerTy(8) || Ty->isIntegerTy(16) || Ty->isIntegerTy(32) || Ty->isIntegerTy(64); }

  // Do accesses of A and B bytes, the second one D bytes behind the first, share a byte?
  static bool meet(int64_t D, unsigned A, unsigned B) { return D < int64_t(A) && -D < int64_t(B); }

  N load(Path &P, LoadInst &I) {
    N At = value(P, I.getPointerOperand());
    if (!At)
      return nullptr;
    if (!element(I.getType()) || !I.isSimple())
      return fail(I.getType()->isFPOrFPVectorTy() ? "floating point" : "a load of an unusual kind");
    const unsigned W = I.getType()->getIntegerBitWidth();
    for (const Store &X : reverse(P.Does.Stores)) // what this turn wrote. Other areas are apart, or the fast loop is not entered
      if (auto D = T.distance(X.At, At)) {
        if (*D == 0 && X.Val->W == W)
          return X.Val;
        if (meet(*D, X.Val->W / 8, W / 8))
          return fail("reads back only a part of what it wrote");
      }
    N X = T.make(Op::Load, W, {At});
    P.Does.Loads.insert(X);
    P.Does.Rereads |= !P.Does.Stores.empty();
    return X;
  }
  bool store(Path &P, StoreInst &I) {
    N At = value(P, I.getPointerOperand()), Val = value(P, I.getValueOperand());
    if (!At || !Val)
      return false;
    if (!element(I.getValueOperand()->getType()) || !I.isSimple())
      return no("a store of an unusual kind");
    for (Store &X : P.Does.Stores)
      if (auto D = T.distance(X.At, At)) {
        if (*D == 0 && X.Val->W == Val->W) {
          X.Val = Val;
          return true;
        }
        if (meet(*D, X.Val->W / 8, Val->W / 8))
          return no("writes over a part of what it wrote");
      }
    P.Does.Stores.push_back({At, Val});
    return true;
  }
  N call(Path &P, CallBase &C, bool &Done) {
    auto *I = dyn_cast<IntrinsicInst>(&C);
    if (!I)
      return fail("a call");
    auto Two = [&](Op K) -> N {
      N X = value(P, I->getArgOperand(0)), Y = value(P, I->getArgOperand(1));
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
    default: return fail("a call of " + Intrinsic::getBaseName(I->getIntrinsicID()));
    }
  }
  N compute(Path &P, Instruction &I, bool &Done) {
    if (auto *X = dyn_cast<LoadInst>(&I))
      return load(P, *X);
    if (auto *X = dyn_cast<StoreInst>(&I)) {
      Done = store(P, *X);
      return nullptr;
    }
    if (auto *X = dyn_cast<GEPOperator>(&I))
      return gep(P, *X);
    if (auto *X = dyn_cast<CallBase>(&I))
      return call(P, *X, Done);
    if (isa<FPMathOperator>(I) || isa<FCmpInst>(I))
      return fail("floating point");
    const unsigned W = bits(I.getType());
    if (!W || I.getNumOperands() > 3)
      return fail(Twine("an instruction: ") + I.getOpcodeName());
    SmallVector<N, 3> A;
    for (Value *V : I.operands()) {
      A.push_back(value(P, V));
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
    case Instruction::Freeze: // what formulas are made of is frozen in the new code, and besides shifts nothing in them makes poison
      return A[0]->Shifts ? fail("a freeze of a shift that may have no value") : A[0];
    case Instruction::Select:
      if (auto Is = settled(P, A[0]))
        return A[*Is ? 1 : 2];
      return T.select(A[0], A[1], A[2]);
    case Instruction::Add: return T.add(A[0], A[1]);
    case Instruction::Sub: return T.sub(A[0], A[1]);
    case Instruction::Mul: return T.mul(A[0], A[1]);
    case Instruction::And: return T.both(Op::And, A[0], A[1]);
    case Instruction::Or: // for a counter whose low bits are free an `or` is an `add`
      return cast<PossiblyDisjointInst>(&I)->isDisjoint() && A[0]->Turns && !A[0]->Data && !A[1]->Data && W > 1 ? T.add(A[0], A[1]) : T.both(Op::Or, A[0], A[1]);
    case Instruction::Xor: // ~x is -1 - x, and as such a counter that goes down
      return A[1]->isConst() && A[1]->C[0].isAllOnes() && A[0]->Turns && !A[0]->Data && W > 1 ? T.sub(A[1], A[0]) : T.both(Op::Xor, A[0], A[1]);
    case Instruction::ZExt: return wider(P, A[0], W, false);
    case Instruction::SExt: return wider(P, A[0], W, true);
    case Instruction::Trunc: return T.low(A[0], W);
    case Instruction::PtrToInt:
    case Instruction::PtrToAddr: T.Numbers = true; [[fallthrough]];
    case Instruction::BitCast: return A[0]->W == W ? A[0] : fail("a pointer of another size");
    case Instruction::IntToPtr: return fail("a number that becomes a pointer: inttoptr"); // nobody knows which memory it means
    default: return fail(Twine("an instruction: ") + I.getOpcodeName());
    }
  }

  // On from here if X is true, and if it is not. If that is known already there is only one way.
  End part(N X, Path P, function_ref<End(Path, bool)> Go) {
    if (auto Is = settled(P, X))
      return Go(std::move(P), *Is);
    const unsigned At = unsigned(Forks.size());
    Forks.push_back({X});
    for (bool Is : {true, false}) {
      Path Q = P;
      Q.Known[X] = Is;
      End R = Go(std::move(Q), Is);
      if (!R)
        return std::nullopt;
      (Is ? Forks[At].Yes : Forks[At].No) = *R;
    }
    return At;
  }
  End finish(const BasicBlock *Latch, Path P) {
    if (Ways.size() == MostWays)
      return none("too many ways through a turn");
    for (PHINode &X : L.getHeader()->phis()) {
      P.Does.Next.push_back(value(P, X.getIncomingValueForBlock(Latch)));
      if (!P.Does.Next.back())
        return std::nullopt;
    }
    Ways.push_back(std::move(P.Does));
    Forks.push_back({nullptr, unsigned(Ways.size() - 1)});
    return unsigned(Forks.size() - 1);
  }
  End go(BasicBlock *B, const BasicBlock *From, Path P) {
    for (;;) {
      if (From && B == L.getHeader())
        return finish(From, std::move(P));
      if (!P.Been.insert(B).second)
        return none("a circle inside of a turn");
      if (From) {
        SmallVector<std::pair<PHINode *, N>, 4> Now; // all at once: one may be made of another
        for (PHINode &X : B->phis()) {
          Now.push_back({&X, value(P, X.getIncomingValueForBlock(From))});
          if (!Now.back().second)
            return std::nullopt;
        }
        for (auto &[X, Y] : Now)
          P.Env[X] = Y;
      }
      for (Instruction &I : *B) {
        if (I.isTerminator() || isa<PHINode>(I) || I.isDebugOrPseudoInst())
          continue;
        ++P.Does.Steps;
        bool Done = false;
        if (N X = compute(P, I, Done))
          P.Env[&I] = X;
        else if (!Done)
          return none(Twine("an instruction: ") + I.getOpcodeName());
      }
      ++P.Does.Steps;
      Instruction *E = B->getTerminator();
      From = B;
      if (isa<UncondBrInst>(E)) {
        B = E->getSuccessor(0);
        continue;
      }
      if (auto *W = dyn_cast<SwitchInst>(E))
        return choose(*W, std::move(P));
      auto *C = dyn_cast<CondBrInst>(E);
      if (!C)
        return none("a turn that ends in an unusual way");
      N X = value(P, C->getCondition());
      if (!X)
        return std::nullopt;
      BasicBlock *Yes = E->getSuccessor(0), *No = E->getSuccessor(1);
      if (Yes != No && L.contains(Yes) && L.contains(No))
        return part(X, std::move(P), [&](Path Q, bool Is) { return go(Is ? Yes : No, From, std::move(Q)); });
      if (Yes != No && !require(P, X, L.contains(Yes)))
        return std::nullopt;
      B = L.contains(Yes) ? Yes : No;
    }
  }
  End choose(SwitchInst &W, Path P) {
    N X = value(P, W.getCondition());
    if (!X)
      return std::nullopt;
    if (!L.contains(W.getDefaultDest()))
      return none("a switch that leaves the loop");
    MapVector<BasicBlock *, N> To; // for which numbers it goes there
    for (auto &Case : W.cases()) {
      N Is = T.eq(X, T.num(Case.getCaseValue()->getValue()));
      BasicBlock *B = Case.getCaseSuccessor();
      if (!L.contains(B)) {
        if (!require(P, Is, false))
          return std::nullopt;
      } else if (B != W.getDefaultDest()) {
        N &E = To[B];
        E = E ? T.either(E, Is) : Is;
      }
    }
    const SmallVector<std::pair<BasicBlock *, N>, 4> List(To.begin(), To.end());
    std::function<End(unsigned, Path)> Next = [&](unsigned I, Path Q) -> End {
      if (I == List.size())
        return go(W.getDefaultDest(), W.getParent(), std::move(Q));
      return part(List[I].second, std::move(Q), [&](Path R, bool Is) { return Is ? go(List[I].first, W.getParent(), std::move(R)) : Next(I + 1, std::move(R)); });
    };
    return Next(0, std::move(P));
  }
};

// -- what a turn does, sorted ----------------------------------------------------------------------------------------------

enum class Mode { Compact, Expand, Copy, Blocks };
const char *const ModeNames[] = {"compact", "expand", "copy", "blocks"};

struct Slot { // a phi of the header that stays as it is or counts
  PHINode *P;
  N Form;
  APInt Step;
};
struct Cursor { // a phi that data moves: now + Unit * kept
  PHINode *P;
  int64_t Unit;
  uint64_t Step, Most; // units that a turn moves it by: in the fast loop at most, and at most whatever happens
};
struct Room { // a condition about cursors, in units
  Guard G;
  uint64_t Step, Most;
};
struct Stream { // an area that is read
  N Root;
  int64_t Stride, Lo, Hi; // a turn reads bytes Lo to Hi, seen from Root + Stride * turn
  bool Ask;               // does the program have to ask how it lies to the output?
};
struct Element {
  int64_t Off;
  N Val;
};

} // namespace

struct PreparedDynOut { // what is known about one loop. Points into the function: only good as long as nobody has changed it
  Terms T;
  const BasicBlock *Header = nullptr;
  std::string Text, Turn; // the turn as JSON, and its hash
  Mode How = Mode::Compact;
  SmallVector<Slot, 8> Slots;
  SmallVector<Cursor, 4> Cursors;
  SmallVector<Guard, 8> Once, Count;
  SmallVector<Room, 4> Rooms;
  SmallVector<Stream, MostStreams> Streams;
  N When = nullptr;                                // compact: is it kept? expand: is it of the usual kind?
  SmallVector<Element, 4> Elements;                // what is written if so
  N Out = nullptr;                                 // the address of byte 0 of the output, before the first turn. Copies: of the first byte
  N Distance = nullptr;                            // copies: from the byte that is read to the one that is written
  int64_t Stride = 0;                              // bytes that such a turn writes
  int Tells = -1;                                  // expand: turns of the usual kind, and no others, move this cursor by its Step
  bool Scribbles = false;                          // compact: turns that keep nothing write as well, and the next turn writes over it
  bool Rereads = false;                            // some turn loads after it has stored: input and output must have nothing in common, not even in one turn
  SmallVector<MemTransferInst *, 4> Blocks;        // "blocks"
  DenseMap<N, std::pair<unsigned, int64_t>> Where; // load -> stream, offset
  MapVector<Value *, N> Outer;
  DenseMap<N, unsigned> Listed; // numbers in Text
  unsigned Steps = 0, Forks = 0;

  bool asks() const { return How == Mode::Expand && !When->isConst(); }
  unsigned element() const { return unsigned(Stride); }
  bool fits(unsigned W) const;
  bool understand(LoopSite &S);
  json::Object describe(function_ref<json::Value(const Value *)> Names, bool Keep);

private:
  bool compact(LoopSite &S, Walker &W, unsigned First, ArrayRef<N> Begin, ArrayRef<unsigned> Open);
  bool expand(LoopSite &S, Walker &W, unsigned First, ArrayRef<N> Begin, ArrayRef<unsigned> Open);
  bool copy(LoopSite &S);
  bool guards(LoopSite &S, const Walker &W, ArrayRef<N> Begin, ArrayRef<unsigned> Open);
  bool memory(LoopSite &S, const Walker &W);
  bool visit(LoopSite &S, const Walker &W, N X, SmallPtrSetImpl<N> &Seen);
  bool apart(LoopSite &S, N X) const;
};

namespace {

// The pointer that an address is based on, or null.
Value *base(const Terms &T, N X) {
  if (T.Numbers)
    return nullptr;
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

// X = Root + Stride * Clock + Off, where Clock is the turn or how far the cursors are, and nothing in Root moves.
struct Place {
  N Root;
  int64_t Stride, Off;
};
std::optional<Place> placed(Terms &T, N X, Op Clock) {
  Lin R = T.lin(X);
  Place P{nullptr, 0, R.C.getSExtValue()};
  for (auto &[Y, K] : R.T)
    if (Y->K == Clock)
      P.Stride = K.getSExtValue();
    else if (!Y->fixed())
      return std::nullopt;
  erase_if(R.T, [&](auto &Y) { return Y.first->K == Clock; });
  R.C = APInt(64, 0);
  P.Root = T.sum(R);
  return std::abs(P.Off) <= 4096 ? std::optional(P) : std::nullopt;
}

// These elements lie side by side, and together they are Stride bytes.
bool seamless(SmallVectorImpl<Element> &L, int64_t Stride) {
  llvm::sort(L, [](const Element &X, const Element &Y) { return X.Off < Y.Off; });
  for (unsigned I = 1; I < L.size(); ++I)
    if (L[I - 1].Off + L[I - 1].Val->W / 8 != L[I].Off)
      return false;
  return !L.empty() && L.back().Off + L.back().Val->W / 8 - L.front().Off == Stride;
}

} // namespace

bool PreparedDynOut::fits(unsigned W) const {
  if (How == Mode::Compact)
    return W == (Stride == 1 ? 16 : 8);
  return How == Mode::Expand && (W == 8 || W == 16 || W == 32) && W * Stride <= 128 && all_of(Streams, [&](const Stream &X) { return W * X.Stride <= 64; });
}

// LLVM's own analyses say that these two have no byte in common, whatever the loop does.
bool PreparedDynOut::apart(LoopSite &S, N X) const {
  Value *A = base(T, Out), *B = base(T, X);
  return S.AA && A && B && S.AA->isNoAlias(MemoryLocation::getBeforeOrAfter(A), MemoryLocation::getBeforeOrAfter(B));
}

bool PreparedDynOut::visit(LoopSite &S, const Walker &W, N X, SmallPtrSetImpl<N> &Seen) {
  if (!Seen.insert(X).second)
    return true;
  if (X->K == Op::Load) { // its address is not computed but known
    if (X->Uses || X->Keeps)
      return S.fail("a cursor decides about an address that is read");
    if (!all_of(W.Ways, [&](const Way &Y) { return Y.Loads.contains(X); }))
      return S.fail("only some turns read something");
    auto P = placed(T, X->A[0], Op::Turn);
    if (!P)
      return S.fail("data decides about an address");
    if (P->Stride <= 0 || P->Stride > 16)
      return S.fail(P->Stride ? "an area that is not read forward in small steps" : "reads one place in every turn");
    const int64_t End = P->Off + X->W / 8;
    auto *It = find_if(Streams, [&](const Stream &Y) { return Y.Root == P->Root && Y.Stride == P->Stride; });
    if (It == Streams.end()) {
      if (Streams.size() == MostStreams)
        return S.fail("too much memory of different kinds");
      Streams.push_back({P->Root, P->Stride, P->Off, End, !apart(S, P->Root)});
      It = &Streams.back();
    }
    It->Lo = std::min(It->Lo, P->Off), It->Hi = std::max(It->Hi, End);
    Where[X] = {unsigned(It - Streams.begin()), P->Off};
    return true;
  }
  if (X->Keeps || X->Uses)
    return S.fail("what a turn writes depends on where it writes");
  return all_of(X->A, [&](N Y) { return visit(S, W, Y, Seen); });
}

bool PreparedDynOut::memory(LoopSite &S, const Walker &W) {
  SmallPtrSet<N, 32> Seen;
  if (!visit(S, W, When, Seen))
    return false;
  for (const Element &X : Elements)
    if (!visit(S, W, X.Val, Seen))
      return false;
  return all_of(Streams, [](const Stream &X) { return X.Hi - X.Lo <= X.Stride; }) || S.fail("a turn reads what others read as well");
}

// What has to hold for turns to go on. The conditions of all ways count: a block reads what its last turn reads, so all of its turns have to come.
bool PreparedDynOut::guards(LoopSite &S, const Walker &W, ArrayRef<N> Begin, ArrayRef<unsigned> Open) {
  for (const Way &X : W.Ways)
    for (const Guard &G : X.Guards) {
      if (G.X->Uses) {
        if (G.X->Turns || G.Kind != Guard::Fact)
          return S.fail("a condition about a cursor and something else that moves");
        DenseMap<N, N> To;
        Room R{G, 0, 0};
        for (auto [J, C] : zip_equal(Open, Cursors))
          if (G.X->Uses >> J & 1) {
            if (How == Mode::Expand && !To.empty())
              return S.fail("a condition about two cursors");
            To[Begin[J]] = T.add(T.make(Op::Sym, 64, {}, {}, C.P), T.times(T.make(Op::Kept, 64, {}), APInt(64, uint64_t(C.Unit))));
            R.Step = C.Step, R.Most = C.Most;
          }
        R.G.X = T.with(G.X, To);
        if (R.G.X->Uses || !countable(T, {G.Kind, T.clock(R.G.X), G.Is}))
          return S.fail("an exit that depends on a cursor in a way that cannot be computed");
        if (none_of(Rooms, [&](const Room &Y) { return Y.G == R.G; }))
          Rooms.push_back(R);
      } else if (!G.X->Turns) {
        if (!is_contained(Once, G))
          Once.push_back(G);
      } else if (!countable(T, G))
        return S.fail("an exit whose turn cannot be computed");
      else if (!is_contained(Count, G))
        Count.push_back(G);
    }
  return !Count.empty() || S.fail("no way out that counts");
}

// Is every turn one of two kinds: one element at the cursors, which then move on, or nothing?
bool PreparedDynOut::compact(LoopSite &S, Walker &W, unsigned First, ArrayRef<N> Begin, ArrayRef<unsigned> Open) {
  auto Moves = [&](unsigned I, unsigned J) { return T.sub(W.Ways[I].Next[J], Begin[J])->C[0].getSExtValue(); };
  auto Kept = [&](unsigned I) { return any_of(Open, [&](unsigned J) { return Moves(I, J) != 0; }); };
  std::optional<unsigned> One;
  N At = nullptr;
  unsigned Writers = 0;
  for (unsigned I = 0; I < W.Ways.size(); ++I) {
    const Way &X = W.Ways[I];
    if (Kept(I)) {
      if (One && !all_of(Open, [&](unsigned J) { return Moves(I, J) == Moves(*One, J); }))
        return false;
      One = One.value_or(I);
      if (X.Stores.size() != 1)
        return false;
    } else if (X.Stores.size() > 1)
      return false;
    for (const Store &Y : X.Stores) {
      if ((At && At != Y.At) || (Stride && Stride != Y.Val->W / 8))
        return Stride = 0, false;
      At = Y.At, Stride = Y.Val->W / 8, ++Writers;
    }
  }
  unsigned Takers = 0;
  for (unsigned I = 0; I < W.Ways.size(); ++I)
    Takers += Kept(I);
  if (!One || !At || (Writers != Takers && Writers != W.Ways.size()) || (Stride != 1 && Stride != 2 && Stride != 4))
    return Stride = 0, false;
  Scribbles = Writers != Takers;
  DenseMap<N, N> To;
  for (unsigned J : Open) {
    PHINode *P = &*std::next(S.L.getHeader()->phis().begin(), J);
    Cursors.push_back({P, Moves(*One, J), 1, 1});
    To[Begin[J]] = T.add(W.now(*P), T.times(T.make(Op::Kept, 64, {}), APInt(64, uint64_t(Cursors.back().Unit))));
  }
  auto P = placed(T, T.with(At, To), Op::Kept);
  if (!P || P->Stride != Stride)
    return Cursors.clear(), Stride = 0, Scribbles = false;
  How = Mode::Compact, Out = T.plus(P->Root, P->Off);
  When = T.with(W.when(First, Kept), To);
  Elements.push_back({0, T.with(W.pick(First, [&](unsigned I) { return Kept(I) ? W.Ways[I].Stores[0].Val : nullptr; }), To)});
  for (unsigned I = 0; I < W.Ways.size(); ++I)
    Steps += W.Ways[I].Steps;
  Steps = (Steps + unsigned(W.Ways.size()) / 2) / unsigned(W.Ways.size());
  return true;
}

// Ways that write as many bytes to the same places are of one kind. The fast loop is for the kind that writes the least, which for escaping and for text is
// the usual one. No profile is looked at. A wrong guess costs time, since the question is asked before anything is written.
bool PreparedDynOut::expand(LoopSite &S, Walker &W, unsigned First, ArrayRef<N> Begin, ArrayRef<unsigned> Open) {
  struct Kind {
    SmallVector<int64_t, 4> Moves;
    N Root = nullptr;
    int64_t Stride = 0;
    SmallVector<std::pair<int64_t, unsigned>, 4> Shape; // offset, bits
    SmallVector<unsigned, 4> Ways;
    DenseMap<N, N> To;
  };
  std::vector<Kind> Kinds;
  for (unsigned I = 0; I < W.Ways.size(); ++I) {
    Kind K;
    K.Ways.push_back(I);
    for (unsigned J : Open) {
      PHINode *P = &*std::next(S.L.getHeader()->phis().begin(), J);
      K.Moves.push_back(T.sub(W.Ways[I].Next[J], Begin[J])->C[0].getSExtValue());
      K.To[Begin[J]] = T.add(W.now(*P), T.times(T.turn(), APInt(64, uint64_t(K.Moves.back()))));
    }
    SmallVector<Element, 4> All;
    bool Ok = !W.Ways[I].Stores.empty();
    for (const Store &X : W.Ways[I].Stores) {
      auto P = placed(T, T.with(X.At, K.To), Op::Turn);
      Ok &= P && P->Stride > 0 && (!K.Root || (K.Root == P->Root && K.Stride == P->Stride));
      if (!Ok)
        break;
      K.Root = P->Root, K.Stride = P->Stride;
      All.push_back({P->Off, X.Val});
    }
    if (!Ok || !seamless(All, K.Stride))
      continue;
    for (const Element &X : All)
      K.Shape.push_back({X.Off, X.Val->W});
    auto It = find_if(Kinds, [&](const Kind &Y) { return Y.Moves == K.Moves && Y.Root == K.Root && Y.Stride == K.Stride && Y.Shape == K.Shape; });
    if (It == Kinds.end())
      Kinds.push_back(std::move(K));
    else
      It->Ways.push_back(I);
  }
  if (Kinds.empty())
    return S.fail("no way through a turn writes elements side by side");
  if (any_of(W.Ways, [](const Way &X) { return X.Stores.empty(); })) // nothing says that keeping is the usual thing for a filter
    return S.fail("some turns write nothing, and what the others write is not one element of 1, 2 or 4 bytes");
  Kind &K = *std::min_element(Kinds.begin(), Kinds.end(), [](const Kind &X, const Kind &Y) { return std::make_pair(X.Stride, -int64_t(X.Ways.size())) < std::make_pair(Y.Stride, -int64_t(Y.Ways.size())); });
  if (K.Shape.size() > MostGrowth || K.Stride > 16)
    return S.fail("a turn writes more than four elements");
  for (auto [C, J] : enumerate(Open)) {
    int64_t Up = 0, Down = 0;
    for (const Way &X : W.Ways) {
      const int64_t D = T.sub(X.Next[J], Begin[J])->C[0].getSExtValue();
      Up = std::max(Up, D), Down = std::max(Down, -D);
    }
    if ((Up && Down) || std::max(Up, Down) > 64)
      return S.fail("a cursor that goes both ways, or far");
    Cursors.push_back({&*std::next(S.L.getHeader()->phis().begin(), J), Up ? 1 : -1, uint64_t(std::abs(K.Moves[C])), uint64_t(std::max(Up, Down))});
  }
  auto In = [&](unsigned I) { return is_contained(K.Ways, I); };
  for (auto [C, J] : enumerate(Open))
    if (Tells < 0 && all_of(seq(W.Ways.size()), [&, C = C, J = J](size_t I) { return In(unsigned(I)) || T.sub(W.Ways[I].Next[J], Begin[J])->C[0].getSExtValue() != K.Moves[C]; }))
      Tells = int(C);
  How = Mode::Expand, Out = K.Root, Stride = K.Stride;
  When = T.with(W.when(First, In), K.To);
  for (auto &[Off, Bits] : K.Shape)
    Elements.push_back({Off, T.with(W.pick(First, [&, Off = Off](unsigned I) -> N {
                          if (!In(I))
                            return nullptr;
                          for (const Store &X : W.Ways[I].Stores)
                            if (placed(T, T.with(X.At, K.To), Op::Turn)->Off == Off)
                              return X.Val;
                          return nullptr;
                        }), K.To)});
  for (unsigned I : K.Ways)
    Steps += W.Ways[I].Steps;
  Steps = (Steps + unsigned(K.Ways.size()) / 2) / unsigned(K.Ways.size());
  return true;
}

// dst[i] = dst[i - distance], or two areas that nobody knows to be apart: one byte after the other, so a later byte may be a copy of an earlier one.
bool PreparedDynOut::copy(LoopSite &S) {
  if (!Cursors.empty() || !When->isConst(1) || Stride != 1 || Elements.size() != 1 || Elements[0].Val->K != Op::Load || Rereads)
    return false;
  auto P = placed(T, Elements[0].Val->A[0], Op::Turn);
  if (!P || P->Stride != 1 || apart(S, P->Root))
    return false;
  N To = T.plus(Out, Elements[0].Off), D = T.sub(To, T.plus(P->Root, P->Off));
  if (D->isConst())
    return false;
  How = Mode::Copy, Out = To, Distance = D;
  Elements.clear(), Streams.clear(), Where.clear();
  return true;
}

bool PreparedDynOut::understand(LoopSite &S) {
  Loop &L = S.L;
  BasicBlock *H = L.getHeader(), *From = L.getLoopPredecessor(), *Latch = L.getLoopLatch();
  Header = H;
  if (!L.isInnermost() || !Latch || !From || !isStandardLoopEntry(L))
    return S.fail("not a loop with one way in, one way back and none inside");
  unsigned Size = 0, Phis = 0;
  for (BasicBlock *B : L.blocks())
    for (Instruction &I : *B) {
      ++Size;
      if (auto *M = dyn_cast<MemTransferInst>(&I); M && M->getIntrinsicID() != Intrinsic::memcpy_inline && !M->isVolatile() && !isa<ConstantInt>(M->getLength()) && !M->getDestAddressSpace() && !M->getSourceAddressSpace() &&
                                                   M->getLength()->getType()->getIntegerBitWidth() <= 64)
        Blocks.push_back(M);
    }
  auto Seal = [&] {
    raw_string_ostream(Text) << json::Value(describe(nullptr, /*Keep=*/true));
    Turn = sha256Hex(Text);
    return true;
  };
  if (!Blocks.empty()) {
    How = Mode::Blocks;
    return Seal();
  }
  for (PHINode &P : H->phis()) {
    ++Phis;
    if (!Walker::bits(P.getType()))
      return S.fail(P.getType()->isFPOrFPVectorTy() ? "carries a floating-point number" : "carries a value of a type that is not handled");
  }
  if (Size > 600 || Phis > 32)
    return S.fail("a large loop");

  // First walk: which phis count, and which are moved by data?
  SmallVector<N, 8> Begin;
  Walker One(T, S, /*Explained=*/false), Two(T, S, /*Explained=*/true);
  auto Bad = [&](const Walker &W) { return S.fail(W.Why); };
  for (PHINode &P : H->phis())
    Begin.push_back(T.make(Op::Carried, Walker::bits(P.getType()), {}, APInt(32, Begin.size())));
  if (!One.walk(Begin))
    return Bad(One);
  SmallVector<unsigned, 4> Open;
  uint32_t Mine = 0;
  unsigned I = 0;
  for (PHINode &P : H->phis()) {
    N D = T.sub(One.Ways[0].Next[I], Begin[I]);
    if (D->isConst() && all_of(One.Ways, [&](const Way &X) { return T.sub(X.Next[I], Begin[I]) == D; })) {
      Begin[I] = T.add(Two.now(P), T.times(T.turn(D->W), D->C[0]));
      Slots.push_back({&P, Begin[I], D->C[0]});
    } else {
      if (D->W != 64)
        return S.fail("a carried value that is neither a counter nor a cursor of 64 bits");
      Open.push_back(I), Mine |= 1u << I;
    }
    ++I;
  }

  // Second walk: with formulas for those that count.
  const auto Start = Two.walk(Begin);
  if (!Start || !Two.straighten(Begin, Mine))
    return Bad(Two);
  for (const Way &X : Two.Ways) {
    I = 0;
    for (PHINode &P : H->phis()) {
      if (auto *Y = find_if(Slots, [&](const Slot &Z) { return Z.P == &P; }); Y != Slots.end() && X.Next[I] != T.add(Y->Form, T.num(Y->Step)))
        return S.fail("a counter that is something else at a second look");
      ++I;
    }
  }
  if (all_of(Two.Ways, [](const Way &X) { return X.Stores.empty(); }))
    return S.fail("writes nothing");
  Rereads = any_of(Two.Ways, [](const Way &X) { return X.Rereads; });
  if (Open.empty() || !compact(S, Two, *Start, Begin, Open))
    if (!expand(S, Two, *Start, Begin, Open))
      return false;
  if (Open.empty() && !When->isConst(1))
    return S.fail("turns of different kinds, but no cursor");
  if (!guards(S, Two, Begin, Open) || !memory(S, Two))
    return false;
  if (Open.empty() && !copy(S) && all_of(Streams, [&](const Stream &X) { return X.Stride == Stride; }))
    return S.fail("the output keeps step with the input: this is for the other kernels of Engine A");
  Outer = Two.Outer;
  Forks = unsigned(Two.Ways.size()) - 1;
  if (!Steps)
    Steps = Two.Ways[0].Steps;
  return Seal();
}

// The turn as numbered formulas, in the form that turns.py reads for all of Engine A, and what is special here. `Names` says what the symbols are;
// without it they are only told apart.
json::Object PreparedDynOut::describe(function_ref<json::Value(const Value *)> Names, bool Keep) {
  json::Object O{{"mode", ModeNames[int(How)]}};
  if (How == Mode::Blocks) {
    json::Array List;
    for (const MemTransferInst *M : Blocks)
      List.push_back(isa<MemMoveInst>(M) ? "memmove" : "memcpy");
    O["copies"] = std::move(List);
    return O;
  }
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
  auto About = [&](const Guard &G) {
    return json::Object{{"kind", G.Kind == Guard::Fact ? "fact" : G.Kind == Guard::Unsigned ? "unsigned" : "signed"}, {"node", Num(G.X)}, {"is", G.Is}};
  };
  json::Array SlotsJ, CursorsJ, OnceJ, CountJ, RoomJ, StreamsJ, ElementsJ, Nodes;
  for (const Slot &X : Slots)
    SlotsJ.push_back(json::Object{{"phi", Place(X.P)}, {"first", Num(T.make(Op::Sym, X.Form->W, {}, {}, X.P))}, {"form", Num(X.Form)}, {"now", Num(T.add(X.Form, T.num(X.Step)))}});
  for (const Cursor &X : Cursors)
    CursorsJ.push_back(json::Object{{"phi", Place(X.P)}, {"first", Num(T.make(Op::Sym, 64, {}, {}, X.P))}, {"unit", X.Unit}, {"step", int64_t(X.Step)}, {"most", int64_t(X.Most)}});
  for (const Guard &G : Once)
    OnceJ.push_back(About(G));
  for (const Guard &G : Count)
    CountJ.push_back(About(G));
  for (const Room &X : Rooms) {
    json::Object R = About(X.G);
    R["step"] = int64_t(X.Step), R["most"] = int64_t(X.Most);
    RoomJ.push_back(std::move(R));
  }
  for (const Stream &X : Streams)
    StreamsJ.push_back(json::Object{{"root", Num(X.Root)}, {"stride", X.Stride}, {"lo", X.Lo}, {"hi", X.Hi}, {"ask", X.Ask}});
  for (const Element &X : Elements)
    ElementsJ.push_back(json::Array{X.Off, Num(X.Val)});
  O["slots"] = std::move(SlotsJ), O["cursors"] = std::move(CursorsJ), O["once"] = std::move(OnceJ), O["count"] = std::move(CountJ), O["room"] = std::move(RoomJ);
  O["streams"] = std::move(StreamsJ), O["when"] = Num(When), O["elements"] = std::move(ElementsJ), O["scribbles"] = Scribbles, O["rereads"] = Rereads;
  O["out"] = json::Object{{"root", Num(Out)}, {"stride", Stride}};
  O["distance"] = Distance ? json::Value(Num(Distance)) : json::Value(nullptr);
  O["tables"] = json::Array(), O["blocks"] = json::Array();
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
    for (const APInt &Y : X->C)
      C.push_back(toString(Y, 10, false));
    json::Object E{{"op", OpNames[int(X->K)]}, {"w", int64_t(X->W)}, {"a", std::move(A)}, {"c", std::move(C)}};
    if (X->K == Op::Sym)
      E["of"] = Names ? Names(X->V) : json::Value(int64_t(Syms++));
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
    case Op::Kept:
    case Op::Turn:
    case Op::Load: break;
    }
    report_fatal_error("evis vec: a formula that is no operation");
  }
};

// Values from outside, frozen: the new code looks at some that the loop might have left alone, and a branch on poison is undefined. The name of a phi of the
// header stands for what that phi is where the new code stands.
struct Outside {
  IR Front, Here; // where values from before the loop are frozen, and phis
  const Now *At;
  DenseMap<Value *, Value *> Frozen;
  Outside(Instruction *Front, Instruction *Here, const Now *At) : Front(Front), Here(Here), At(At) {}
  Value *get(Value *V) {
    IR *B = &Front;
    if (Value *Is = At ? At->lookup(V) : nullptr)
      V = Is, B = &Here;
    if (isGuaranteedNotToBeUndefOrPoison(V))
      return V;
    Value *&F = Frozen[V];
    return F ? F : F = B->CreateFreeze(V);
  }
};

// Formulas that do not depend on the turn, as plain numbers.
struct Scalars {
  IR &B;
  Terms &T;
  Outside &Out;
  DenseMap<N, Value *> Memo = DenseMap<N, Value *>();

  Value *ptr(N X) {
    Value *V = base(T, X);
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

Value *bytesAt(IR &B, Value *P, Value *Off) { return B.CreateGEP(B.getInt8Ty(), P, Off); }
Value *field(IR &B, Value *P, uint64_t Off) { return Off ? bytesAt(B, P, B.getInt64(Off)) : P; }

// W turns at once: what they read, what they decide, and what they would write.
struct Lanes {
  IR &B;
  PreparedDynOut &S;
  unsigned W;
  function_ref<Value *(N)> Fixed;          // a number that does not change
  function_ref<Value *(unsigned)> Pointer; // byte 0 of a stream at the first of these turns
  function_ref<Value *()> Time;            // the first of these turns, 64 bits
  DenseMap<N, Value *> Memo = DenseMap<N, Value *>();
  DenseMap<unsigned, Value *> Read = DenseMap<unsigned, Value *>();

  Type *type(unsigned Bits) { return FixedVectorType::get(B.getIntNTy(Bits), W); }
  Value *load(N X) { // all bytes of the area, once and frozen: who is kept and what is written has to be about the same number, also where memory holds none
    auto [I, Off] = S.Where.lookup(X);
    const Stream &Y = S.Streams[I];
    const unsigned Size = X->W / 8;
    Value *&All = Read[I];
    if (!All)
      All = B.CreateFreeze(B.CreateAlignedLoad(FixedVectorType::get(B.getInt8Ty(), unsigned((W - 1) * Y.Stride + Y.Hi - Y.Lo)), field(B, Pointer(I), uint64_t(Y.Lo)), Align(1)));
    if (Y.Stride == Size && Y.Hi - Y.Lo == Size)
      return B.CreateBitCast(All, type(X->W));
    // Elements with others between them: each time the bytes that are wanted
    SmallVector<int, 64> Mine;
    for (unsigned Lane = 0; Lane < W; ++Lane)
      for (unsigned J = 0; J < Size; ++J)
        Mine.push_back(int(Lane * Y.Stride + Off - Y.Lo + J));
    return B.CreateBitCast(B.CreateShuffleVector(All, Mine), type(X->W));
  }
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
    } else if (X->K == Op::Load)
      V = load(X);
    else
      V = Maker{B, W}(X, [&](N Y) { return (*this)(Y); });
    return Memo[X] = V;
  }

  // The bits of `when`, frozen, as a number of W bits.
  Value *mask() { return B.CreateFreeze(B.CreateBitCast((*this)(S.When), B.getIntNTy(W))); }

  // All that W turns write, as one vector of bytes in the order of memory.
  Value *output() {
    if (S.Elements.size() == 1)
      return (*this)(S.Elements[0].Val);
    const unsigned Out = unsigned(S.Stride);
    SmallVector<int, 128> Order(W * Out, -1);
    SmallVector<Value *, 4> Parts;
    unsigned Begin = 0, Widest = 0;
    for (const Element &X : S.Elements)
      Widest = std::max(Widest, X.Val->W / 8);
    for (const Element &X : S.Elements) {
      const unsigned Size = X.Val->W / 8;
      Value *V = B.CreateBitCast((*this)(X.Val), FixedVectorType::get(B.getInt8Ty(), W * Size));
      SmallVector<int, 128> Pad(W * Widest, -1);
      for (unsigned I = 0; I < W * Size; ++I)
        Pad[I] = int(I);
      Parts.push_back(Size == Widest ? V : B.CreateShuffleVector(V, Pad));
      for (unsigned Lane = 0; Lane < W; ++Lane)
        for (unsigned J = 0; J < Size; ++J)
          Order[Lane * Out + unsigned(X.Off - S.Elements[0].Off) + J] = int(Begin + Lane * Size + J);
      Begin += W * Widest;
    }
    return B.CreateShuffleVector(concatenateVectors(B, Parts), Order);
  }
};

// -- pieces of code that are proved by themselves -----------------------------------------------------------------------------------

// A table that every function of a module shares.
GlobalVariable *table(Module &M, StringRef Name, Constant *C) {
  if (GlobalVariable *G = M.getGlobalVariable(Name, /*AllowInternal=*/true))
    return G;
  auto *G = new GlobalVariable(M, C->getType(), /*isConstant=*/true, GlobalValue::PrivateLinkage, C, Name);
  G->setUnnamedAddr(GlobalValue::UnnamedAddr::Global);
  G->setAlignment(Align(64));
  return G;
}

// 256 rows of 8 elements: row m names the elements that m keeps, from the lowest bit on. For elements of 1 and 2 bytes the rows are operands of vpshufb, with zeros
// (0x80) behind the last one that is kept, for 4 bytes of vpermd. 2, 4 and 8 KiB, so that a table fits into the first cache.
GlobalVariable *rows(Module &M, unsigned E) {
  LLVMContext &C = M.getContext();
  SmallVector<uint8_t, 0> Bytes;
  SmallVector<uint32_t, 0> Dwords;
  for (unsigned Mask = 0; Mask < 256; ++Mask) {
    unsigned Kept = 0;
    for (unsigned I = 0; I < 8; ++I)
      if (Mask >> I & 1) {
        for (unsigned J = 0; J < E && E < 4; ++J)
          Bytes.push_back(uint8_t(I * E + J));
        if (E == 4)
          Dwords.push_back(I);
        ++Kept;
      }
    if (E == 4)
      Dwords.append(8 - Kept, 0);
    else
      Bytes.append((8 - Kept) * E, 0x80);
  }
  return table(M, ("evis.compact." + Twine(E)).str(), E == 4 ? ConstantDataArray::get(C, Dwords) : ConstantDataArray::get(C, Bytes));
}

// Eight elements of anything and then the numbers from 0 on. A row that begins at element n moves the first n elements of a vector of eight to its end.
GlobalVariable *stairs(Module &M, unsigned E) {
  LLVMContext &C = M.getContext();
  if (E == 4)
    return table(M, "evis.stairs.4", ConstantDataArray::get(C, ArrayRef<uint32_t>{0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7}));
  SmallVector<uint8_t, 32> Bytes(16, 0x80);
  for (unsigned I = 0; I < 16; ++I)
    Bytes.push_back(uint8_t(I));
  return table(M, "evis.stairs.1", ConstantDataArray::get(C, Bytes));
}

Value *shuffled(IR &B, unsigned E, Value *V, Value *Row) {
  return E == 4 ? B.CreateIntrinsic(Intrinsic::x86_avx2_permd, {V, Row}) : B.CreateIntrinsic(Intrinsic::x86_ssse3_pshuf_b_128, {V, Row});
}

// Where stores go that must have no effect: 16 bytes of the stack. LLVM would see that nobody reads them, and make a branch around each store that may go there,
// so the address passes through an empty piece of assembly.
Value *aside(IR &B) {
  IR Entry(&*B.GetInsertBlock()->getParent()->getEntryBlock().getFirstNonPHIOrDbgOrAlloca());
  AllocaInst *A = Entry.CreateAlloca(FixedVectorType::get(B.getInt8Ty(), 16), nullptr, "evis.aside");
  A->setAlignment(Align(16));
  return B.CreateCall(InlineAsm::get(FunctionType::get(B.getPtrTy(), {B.getPtrTy()}, false), "", "=r,0", /*hasSideEffects=*/false), {A});
}

BasicBlock *block(IR &B, const Twine &Name) {
  BasicBlock *Here = B.GetInsertBlock();
  return BasicBlock::Create(B.getContext(), Name, Here->getParent(), Here->getNextNode());
}

// The first Count elements of V go to To, and no other byte there is written. Count <= 8. V has 16 bytes for E = 1 and 2, and 32 for E = 4. Always four stores, and
// no branch, which would be mispredicted all the time: four elements from the front and the last four, if there are four; two from the front, if
// there are two; the last one, if there is one. A store that is not wanted goes to Aside, 16 bytes of the stack.
void exactWrite(IR &B, Value *V, Value *Count, unsigned E, Value *To, Value *Aside) {
  Module &M = *B.GetInsertBlock()->getModule();
  Type *I8 = B.getInt8Ty(), *I64 = B.getInt64Ty();
  auto Part = [&](Value *X, unsigned N, unsigned At) -> Value * { // N elements of the eight in X, from element At on
    if (N * E == 16)
      return B.CreateShuffleVector(X, {int(At), int(At + 1), int(At + 2), int(At + 3)});
    Type *Ty = B.getIntNTy(8 * E * N);
    if (X->getType() == I64)
      return B.CreateTrunc(B.CreateLShr(X, uint64_t(8 * E * At)), Ty);
    const unsigned All = unsigned(X->getType()->getPrimitiveSizeInBits());
    return B.CreateExtractElement(B.CreateBitCast(X, FixedVectorType::get(Ty, All / (8 * E * N))), uint64_t(At / N));
  };
  Value *Size = B.CreateMul(Count, B.getInt64(E)), *Back; // the last `Count` elements of Back are the first ones of V
  if (E == 1) {
    V = Part(B.CreateBitCast(V, FixedVectorType::get(I64, 2)), 8, 0); // eight bytes hold all there is
    Back = B.CreateShl(V, B.CreateAnd(B.CreateNeg(B.CreateShl(Count, uint64_t(3))), B.getInt64(63)));
  } else {
    Type *Ty = E == 4 ? FixedVectorType::get(B.getInt32Ty(), 8) : FixedVectorType::get(I8, 16);
    Back = shuffled(B, E, V, B.CreateAlignedLoad(Ty, bytesAt(B, stairs(M, E), Size), Align(1)));
  }
  auto If = [&](unsigned Least, Value *At) {
    Value *P = B.CreateSelect(B.CreateICmpUGE(Count, B.getInt64(Least)), At, Aside);
    if (auto *I = dyn_cast<SelectInst>(P)) // so that LLVM does not make a branch of it
      I->setMetadata(LLVMContext::MD_unpredictable, MDNode::get(B.getContext(), {}));
    return P;
  };
  auto Behind = [&](unsigned N) { return bytesAt(B, To, B.CreateSub(Size, B.getInt64(N * E))); };
  B.CreateAlignedStore(Part(V, 4, 0), If(4, To), Align(1));
  B.CreateAlignedStore(Part(Back, 4, 4), If(4, Behind(4)), Align(1));
  B.CreateAlignedStore(Part(V, 2, 0), If(2, To), Align(1));
  B.CreateAlignedStore(Part(Back, 1, 7), If(1, Behind(1)), Align(1));
}

// Eight elements, number Half of those in V: the ones that bits 8 * Half .. of Mask (64 bits) keep go to To, side by side. Returns how many. With Slack all eight
// elements are written, those that are not kept as something, and there is no need for Aside.
Value *compactEight(IR &B, Value *V, Value *Mask, unsigned E, unsigned Half, Value *To, Value *Aside) {
  Module &M = *B.GetInsertBlock()->getModule();
  Value *Mine = B.CreateAnd(Half ? B.CreateLShr(Mask, uint64_t(8 * Half)) : Mask, B.getInt64(255));
  Value *Count = B.CreateUnaryIntrinsic(Intrinsic::ctpop, Mine);
  Value *Row = bytesAt(B, rows(M, E), B.CreateShl(Mine, uint64_t(E == 1 ? 3 : E == 2 ? 4 : 5)));
  auto *Sixteen = FixedVectorType::get(B.getInt8Ty(), 16);
  if (E == 4)
    V = shuffled(B, E, V, B.CreateAlignedLoad(FixedVectorType::get(B.getInt32Ty(), 8), Row, Align(32)));
  else if (E == 2)
    V = shuffled(B, E, B.CreateBitCast(V, Sixteen), B.CreateAlignedLoad(Sixteen, Row, Align(16)));
  else {
    SmallVector<int, 16> Upper, Wide;
    for (int I = 0; I < 16; ++I)
      Upper.push_back(I < 8 ? I + int(8 * Half) : -1), Wide.push_back(I < 8 ? I : -1);
    Value *Order = B.CreateShuffleVector(B.CreateAlignedLoad(FixedVectorType::get(B.getInt8Ty(), 8), Row, Align(8)), Wide);
    V = shuffled(B, E, Half ? B.CreateShuffleVector(V, Upper) : V, Order);
  }
  if (Aside)
    exactWrite(B, V, Count, E, To, Aside);
  else if (E == 1)
    B.CreateAlignedStore(B.CreateExtractElement(B.CreateBitCast(V, FixedVectorType::get(B.getInt64Ty(), 2)), uint64_t(0)), To, Align(1));
  else
    B.CreateAlignedStore(V, To, Align(1));
  return Count;
}

// Copies of Len bytes whose length is only known now, the length first. What is behind it: nothing was done; they are copied; or a kernel has to do it.
enum class Copies { Loop, Apart, Move }; // one byte after the other; areas that are the same or have no byte in common; as if all was read before anything is written
struct Ways3 {
  BasicBlock *Near, *Far; // two moves of 16 bytes stand in Near; in Far the kernel may be called: its own condition holds. Both have no end yet
};
Ways3 lengthFirst(IR &B, Copies How, Value *To, Value *From, Value *Len, BasicBlock *None, SmallVectorImpl<BasicBlock *> &Leaves) {
  Type *Sixteen = FixedVectorType::get(B.getInt8Ty(), 16);
  Value *I32 = B.getInt64(32), *I16 = B.getInt64(16);
  BasicBlock *Short = block(B, "evis.short"), *Near = block(B, "evis.near"), *Long = block(B, How == Copies::Apart ? "evis.far" : "evis.long"), *Far = Long;
  auto Distance = [&] { return B.CreateSub(B.CreatePtrToInt(To, B.getInt64Ty()), B.CreatePtrToInt(From, B.getInt64Ty())); };
  Leaves.push_back(Short);
  B.CreateCondBr(B.CreateICmpULT(Len, I32), Short, Long);
  B.SetInsertPoint(Short);
  Value *Fits = B.CreateICmpUGE(Len, I16);
  if (How == Copies::Loop) // Len <= To - From <= -32: the first move does not write what the second one reads. From 16 on that would be right as well, but the
                           // processor waits for a store that a load needs only a part of, and then LLVM's own code is faster
    Fits = B.CreateAnd(Fits, B.CreateICmpULE(B.CreateSub(Distance(), Len), B.CreateSub(B.getInt64(uint64_t(-32)), Len)));
  B.CreateCondBr(Fits, Near, None);
  if (How != Copies::Apart) {
    Far = block(B, "evis.far");
    Leaves.push_back(Long);
    B.SetInsertPoint(Long);
    Value *Ok;
    if (How == Copies::Loop) { // what the kernel needs, and that a call pays: both below 64 is better off with LLVM's own code
      Value *D = Distance();
      Ok = B.CreateAnd(B.CreateICmpULE(D, B.CreateNot(Len)), B.CreateICmpUGE(B.CreateOr(D, Len), B.getInt64(64)));
    } else
      Ok = emitForwardApart(B, To, From, Len);
    B.CreateCondBr(Ok, Far, None);
  }
  B.SetInsertPoint(Near);
  Value *Behind = B.CreateSub(Len, I16);
  auto Load = [&](Value *Off) { return B.CreateAlignedLoad(Sixteen, bytesAt(B, From, Off), Align(1)); };
  auto Store = [&](Value *V, Value *Off) { B.CreateAlignedStore(V, bytesAt(B, To, Off), Align(1)); };
  Value *First = Load(B.getInt64(0));
  if (How == Copies::Loop) {
    Store(First, B.getInt64(0));
    Store(Load(Behind), Behind);
  } else {
    Value *Last = Load(Behind);
    Store(First, B.getInt64(0));
    Store(Last, Behind);
  }
  return {Near, Far};
}

// kWideCopy as a function that leaves all general registers alone but r11, as preserve_most asks for.
void callWideCopy(IR &B, Value *To, Value *From, Value *Len) {
  static const std::string Body = std::string("\n    push rax\n    push rcx") + kWideCopy + "    pop rcx\n    pop rax\n    vzeroupper\n    ret\n";
  static const std::string Name = "evis_dynout_copy_" + sha256Hex(Body).substr(0, 16);
  Module &M = *B.GetInsertBlock()->getModule();
  Function *K = emitAsmKernelFunction(M, Name, Body, FunctionType::get(B.getVoidTy(), {B.getPtrTy(), B.getPtrTy(), B.getInt64Ty()}, false));
  K->setCallingConv(CallingConv::PreserveMost);
  CallInst *C = B.CreateCall(K, {To, From, Len});
  C->setCallingConv(CallingConv::PreserveMost);
  C->setDoesNotThrow();
}

// The copy of evis_vec_symbolic.cpp behind a function that saves what it changes. So a loop that copies little pays for a call
// only where it makes one.
void callOverlappingCopy(IR &B, Value *To, Value *Distance, Value *Len) {
  Function &Like = *B.GetInsertBlock()->getParent();
  Module &M = *Like.getParent();
  Function *K = copyKernel(M);
  const std::string Name = (K->getName() + ".far").str();
  Function *F = M.getFunction(Name);
  if (!F) {
    F = Function::Create(FunctionType::get(B.getVoidTy(), {B.getPtrTy(), B.getInt64Ty(), B.getInt64Ty()}, false), GlobalValue::InternalLinkage, Name, M);
    F->setCallingConv(CallingConv::PreserveMost);
    F->setDoesNotThrow();
    F->addFnAttr(Attribute::NoInline);
    for (const char *X : {"target-cpu", "target-features"})
      if (Like.hasFnAttribute(X))
        F->addFnAttr(Like.getFnAttribute(X));
    IR G(BasicBlock::Create(M.getContext(), "", F));
    G.CreateCall(K, {F->getArg(0), F->getArg(1), F->getArg(2)});
    G.CreateRetVoid();
  }
  CallInst *C = B.CreateCall(F, {To, Distance, Len});
  C->setCallingConv(CallingConv::PreserveMost);
  C->setDoesNotThrow();
}

// -- conditions -----------------------------------------------------------------------------------------------------------------------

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

// The turns that a condition about cursors leaves. U is for how many units it holds, counted from where the cursors are. After t turns of the fast loop they
// have moved by Step * t. A block that begins there reads what its last turn reads, so that one has to come, however far the W - 1 turns before it move
// the cursors: Step * t + Most * (W - 1) < U. The result is the largest number of turns whose last block may still begin.
Value *turnsWithin(IR &B, Scalars &At, const Room &R, unsigned W) {
  Value *U = turnsUntil(B, At, {R.G.Kind, At.T.clock(R.G.X), R.G.Is});
  if (R.Step == 1 && R.Most == 1)
    return U;
  Value *Need = B.getInt64(R.Most * (W - 1) + 1), *Left = B.CreateSub(U, Need), *Turns = B.getInt64(uint64_t(1) << 56);
  if (R.Step)
    Turns = B.CreateAdd(R.Step == 1 ? Left : B.CreateUDiv(Left, B.getInt64(R.Step)), B.getInt64(W));
  return B.CreateSelect(B.CreateICmpUGE(U, Need), Turns, B.getInt64(0));
}

// The turns that all counting conditions allow. The clamp keeps sizes from wrapping. If turns write what only the next one makes good, that one has to be a
// whole turn, which writes: one less.
Value *turnsOf(IR &B, const PreparedDynOut &S, Scalars &At, unsigned W) {
  Value *Turns = B.getInt64(uint64_t(1) << 56);
  for (const Guard &G : S.Count)
    Turns = B.CreateBinaryIntrinsic(Intrinsic::umin, Turns, turnsUntil(B, At, G));
  for (const Room &R : S.Rooms)
    Turns = B.CreateBinaryIntrinsic(Intrinsic::umin, Turns, turnsWithin(B, At, R, W));
  return S.Scribbles ? B.CreateSub(B.CreateBinaryIntrinsic(Intrinsic::umax, Turns, B.getInt64(1)), B.getInt64(1)) : Turns;
}

// Memory that nobody has written to yet: Size bytes from Object on.
struct Fresh {
  Value *Object, *Size;
};

// Everything that has to be true once, for `Turns` >= 1 turns. However the data is, all that these turns write lies in the first Stride * Turns bytes behind the
// cursor, and nothing that they have not read yet may lie there.
Value *conditions(IR &B, PreparedDynOut &S, Scalars &At, Value *Turns, const Fresh *Room) {
  Value *Ok = B.getTrue();
  for (const Guard &G : S.Once) {
    Value *V = At(G.X);
    Ok = B.CreateAnd(Ok, G.Is ? V : B.CreateNot(V));
  }
  if (S.How == Mode::Copy)
    return Ok;
  Value *To = nullptr, *Size = nullptr;
  auto Output = [&] {
    if (!To) {
      To = At(S.T.plus(S.Out, S.How == Mode::Expand ? S.Elements[0].Off : 0));
      Size = B.CreateMul(Turns, B.getInt64(uint64_t(S.Stride)));
    }
  };
  for (const Stream &X : S.Streams)
    if (X.Ask) {
      Output();
      Value *Far = B.CreateMul(B.CreateSub(Turns, B.getInt64(1)), B.getInt64(uint64_t(X.Stride)));
      Value *From = B.CreateAdd(At(X.Root), B.getInt64(uint64_t(X.Lo))), *Whole = B.CreateAdd(Far, B.getInt64(uint64_t(X.Hi - X.Lo)));
      Value *Good = emitApart(B, From, Whole, To, Size);
      // A filter may also write into what it reads, as long as it begins to write where it begins to read, or before: turn T has written at most
      // Stride * T bytes, exactly, and what it reads lies behind them. Whole vectors would go further. And it has to read before it writes: where both begin at the same
      // byte, the first turns write what they have read.
      if (S.How == Mode::Compact && !Room && !S.Rereads && X.Stride >= S.Stride)
        Good = B.CreateOr(Good, B.CreateICmpULE(B.CreateSub(From, To), B.getInt64(uint64_t(1) << 62)));
      Ok = B.CreateAnd(Ok, Good);
    }
  if (Room) { // the last vector ends at most Stride * Turns bytes behind the cursor as well. malloc may have given nothing, and a loop that keeps nothing does not notice
    Output();
    Value *Object = At.Out.get(Room->Object), *Whole = At.Out.get(Room->Size);
    if (Object->getType()->isPointerTy())
      Object = B.CreatePtrToInt(Object, B.getInt64Ty());
    Value *Used = B.CreateSub(To, Object);
    Ok = B.CreateAnd(Ok, B.CreateICmpNE(Object, B.getInt64(0)));
    Ok = B.CreateAnd(Ok, B.CreateAnd(B.CreateICmpULE(Used, Whole), B.CreateICmpULE(Size, B.CreateSub(Whole, Used))));
  }
  return Ok;
}

// -- the program --------------------------------------------------------------------------------------------------------------

// Has the output just been given to this function, with nothing in it? Then the bytes behind the last element are undefined for whoever reads them, and stay so
// until somebody writes them. Every use of that memory in front of the loop is a reason to say no, whatever it does, and so is every use behind
// the loop from which the loop can be reached again. The loop itself is such a use: it must not be reached a second time, because it would find what it has written.
std::optional<Fresh> freshRoom(const PreparedDynOut &S, LoopSite &Site) {
  const BasicBlock *H = Site.L.getHeader();
  Value *P = base(S.T, S.Out);
  if (auto *X = dyn_cast_or_null<PHINode>(P); X && X->getParent() == H)
    P = X->getIncomingValueForBlock(Site.L.getLoopPredecessor());
  Value *O = P ? getUnderlyingObject(P, 0) : nullptr;
  Fresh R{O, nullptr};
  if (auto *A = dyn_cast_or_null<AllocaInst>(O)) {
    if (auto Size = A->getAllocationSize(Site.DL); Size && !Size->isScalable())
      R.Size = ConstantInt::get(Type::getInt64Ty(H->getContext()), Size->getFixedValue());
  } else if (auto *C = dyn_cast_or_null<CallBase>(O)) {
    const Attribute Kind = C->getFnAttr(Attribute::AllocKind), Args = C->getFnAttr(Attribute::AllocSize);
    if (!C->hasRetAttr(Attribute::NoAlias) || !Kind.isValid() || !Args.isValid() || (Kind.getAllocKind() & AllocFnKind::Uninitialized) == AllocFnKind::Unknown ||
        (Kind.getAllocKind() & AllocFnKind::Realloc) != AllocFnKind::Unknown)
      return std::nullopt;
    auto [Size, Times] = Args.getAllocSizeArgs();
    if (!Times && C->getArgOperand(Size)->getType()->isIntegerTy(64))
      R.Size = C->getArgOperand(Size);
  }
  if (!R.Size)
    return std::nullopt;
  SmallVector<BasicBlock *, 4> Exits;
  Site.L.getExitBlocks(Exits);
  if (Site.L.getParentLoop() || any_of(Exits, [&](const BasicBlock *X) { return isPotentiallyReachable(X, H, nullptr, &Site.DT, &Site.LI); })) // not every circle is a loop
    return std::nullopt;
  SmallVector<Value *, 8> Todo{O};
  SmallPtrSet<Value *, 16> Seen;
  while (!Todo.empty()) {
    Value *V = Todo.pop_back_val();
    if (!Seen.insert(V).second)
      continue;
    for (User *U : V->users()) {
      auto *I = dyn_cast<Instruction>(U);
      if (!I)
        return std::nullopt;
      if (isa<GetElementPtrInst, CastInst, PHINode, SelectInst, FreezeInst>(I)) {
        Todo.push_back(I);
        continue;
      }
      if (Site.L.contains(I) || isa<ICmpInst>(I) || I->isLifetimeStartOrEnd())
        continue;
      if (isPotentiallyReachable(I, &*H->getFirstNonPHIIt(), nullptr, &Site.DT, &Site.LI))
        return std::nullopt;
    }
  }
  return R;
}

Value *moved(IR &B, Value *V, Value *By) { return V->getType()->isPointerTy() ? bytesAt(B, V, By) : B.CreateAdd(V, By); }

// A copy of a loop as it is, for whoever has done some of its turns elsewhere. Afterwards every value that is used behind the loop goes through a phi.
class Untouched {
  SmallVector<std::pair<PHINode *, PHINode *>, 8> Begin; // header phi -> its value where the copy begins

public:
  BasicBlock *Entry; // goes to the copy

  Untouched(LoopSite &Site) {
    Loop &L = Site.L;
    formLCSSA(L, Site.DT, &Site.LI, nullptr);
    BasicBlock *H = L.getHeader(), *Pre = L.getLoopPredecessor();
    Function *F = H->getParent();
    LLVMContext &C = F->getContext();
    const SmallVector<BasicBlock *, 16> Body(L.blocks());
    SmallVector<MDNode *, 4> Scopes;
    identifyNoAliasScopesToClone(Body, Scopes);
    struct Out { // an edge that leaves the loop, seen from a phi behind it
      PHINode *P;
      BasicBlock *From;
      Value *V;
    };
    SmallVector<Out, 8> Outs;
    SmallPtrSet<BasicBlock *, 4> Exits;
    for (BasicBlock *B : Body)
      for (BasicBlock *To : successors(B))
        if (!L.contains(To) && Exits.insert(To).second)
          for (PHINode &P : To->phis())
            for (unsigned I = 0; I < P.getNumIncomingValues(); ++I)
              if (L.contains(P.getIncomingBlock(I)))
                Outs.push_back({&P, P.getIncomingBlock(I), P.getIncomingValue(I)});
    Entry = BasicBlock::Create(C, "evis.untouched", F);
    ValueToValueMapTy Map;
    SmallVector<BasicBlock *, 16> New;
    for (BasicBlock *B : Body)
      New.push_back(cast<BasicBlock>(Map[B] = CloneBasicBlock(B, Map, ".untouched", F)));
    remapInstructionsInBlocks(New, Map);
    cloneAndAdaptNoAliasScopes(Scopes, New, C, "untouched");
    auto In = [&](Value *V) -> Value * {
      auto It = Map.find(V);
      return It == Map.end() ? V : static_cast<Value *>(It->second);
    };
    for (const Out &X : Outs)
      X.P->addIncoming(In(X.V), cast<BasicBlock>(In(X.From)));
    IR B(Entry);
    B.SetCurrentDebugLocation(Pre->getTerminator()->getDebugLoc());
    for (PHINode &P : H->phis()) {
      auto *Q = cast<PHINode>(In(&P));
      const unsigned I = unsigned(Q->getBasicBlockIndex(Pre));
      PHINode *M = B.CreatePHI(P.getType(), 3);
      Q->setIncomingValue(I, M), Q->setIncomingBlock(I, Entry);
      for (int J; (J = Q->getBasicBlockIndex(Pre)) >= 0;) // a switch may have several edges to the loop. Entry has one
        Q->removeIncomingValue(unsigned(J), /*DeletePHIIfEmpty=*/false);
      Begin.push_back({&P, M});
    }
    B.CreateBr(cast<BasicBlock>(In(H)));
    LoopGuard::markLoweredLatch(*cast<BasicBlock>(In(L.getLoopLatch()))->getTerminator(), /*DisableVectorize=*/false, /*DisableUnroll=*/false, /*AlignBytes=*/0);
  }

  // `From` goes to Entry, and the phis of the loop have these values there.
  void enter(BasicBlock *From, const Now &At) {
    for (auto &[P, M] : Begin)
      M->addIncoming(At.lookup(P), From);
  }
};

// There are two loops behind the fast one. The first one does the turns that the fast one has left. The second is a copy of the loop as it was, for whoever is not
// let into the fast one, and there is no way back from it: LLVM makes of it what it made of the loop before.
//
// Where turns of another kind send the program back, the first loop does turns until it has done one of the other kind, or W, and goes back to ask.
// `Credit` counts whether that pays, in turns: a question costs `Asking`, what the fast loop does is income. With so many turns of the other
// kind that it does not pay, the program soon runs the second loop. This is about time only: the fast loop may be entered in front of any turn.
constexpr int64_t Asking = 24, FirstCredit = 2 * Asking, MostCredit = 256; // measured: see docs/wave_g_t3_dynout_report.md

void lower(PreparedDynOut &S, LoopSite &Site, unsigned W, int64_t Least, const Fresh *Room) {
  Loop &L = Site.L;
  Function &F = Site.F;
  LLVMContext &C = F.getContext();
  Terms &T = S.T;
  BasicBlock *Pre = L.getLoopPredecessor();
  const DebugLoc Loc = Pre->getTerminator()->getDebugLoc();

  const bool Asks = S.asks();
  BasicBlock *Back = L.getLoopLatch(), *H = L.getHeader();
  PHINode *Wait = nullptr, *Credit = nullptr;
  Untouched Plain(Site);
  Type *I64 = Type::getInt64Ty(C);
  if (Asks) {
    Wait = PHINode::Create(I64, 2, "evis.wait", H->getFirstNonPHIIt());
    Credit = PHINode::Create(I64, 2, "evis.credit", H->getFirstNonPHIIt());
    for (BasicBlock *X : predecessors(H))
      Wait->addIncoming(ConstantInt::get(I64, 0), X), Credit->addIncoming(ConstantInt::get(I64, FirstCredit), X);
  }
  LoopGuard::markLoweredLoop(L, /*DisableVectorize=*/true, /*DisableUnroll=*/true, /*AlignBytes=*/0); // while the LoopInfo still knows it
  LoopGuard::PreheaderFork P(L, /*EveryTurn=*/Asks);
  if (Asks) {
    if (Back == H) // a loop of one block, which are two now
      Back = P.Rest;
    auto Here = [&](const PHINode *X) -> Value * { return find_if(P.Merged, [&](auto &Y) { return Y.first == X; })->second; };
    IR Tail(Back->getTerminator());
    Tail.SetCurrentDebugLocation(Loc);
    Value *Next = Tail.CreateSub(Here(Wait), Tail.getInt64(1));
    if (S.Tells >= 0) {
      const Cursor &X = S.Cursors[unsigned(S.Tells)];
      auto Number = [&](Value *V) { return V->getType()->isPointerTy() ? Tail.CreatePtrToInt(V, Tail.getInt64Ty()) : V; };
      Value *Usual = Tail.CreateICmpEQ(Tail.CreateSub(Number(X.P->getIncomingValueForBlock(Back)), Number(Here(X.P))), Tail.getInt64(uint64_t(X.Unit * int64_t(X.Step))));
      Next = Tail.CreateSelect(Usual, Next, Tail.getInt64(0));
    }
    Wait->setIncomingValueForBlock(Back, Next);
    Credit->setIncomingValueForBlock(Back, Here(Credit));
  }
  auto New = [&](const char *Name) { return BasicBlock::Create(C, Name, &F, P.Rest); };
  BasicBlock *Ask = New("evis.ask"), *Enter = New("evis.enter"), *Fast = New("evis.fast"), *End = New("evis.end");
  Instruction *Old = P.Test->getTerminator();
  Outside Out(Asks && isa<UncondBrInst, CondBrInst, SwitchInst>(Pre->getTerminator()) ? Pre->getTerminator() : Old, Old, &P.At);
  IR B(Old);
  Out.Front.SetCurrentDebugLocation(Loc), Out.Here.SetCurrentDebugLocation(Loc), B.SetCurrentDebugLocation(Loc);
  const uint64_t Fewest = uint64_t(std::max<int64_t>(Least, W));

  Scalars At{B, T, Out};
  auto Unless = [&](Value *Ok, BasicBlock *Go) { // to Go, or to the copy of the loop
    B.CreateCondBr(Ok, Go, Plain.Entry);
    Plain.enter(B.GetInsertBlock(), P.At);
    B.SetInsertPoint(Go);
  };
  auto Before = [&](const char *Name) { return BasicBlock::Create(C, Name, &F, Enter); };
  Value *First = Asks ? B.CreateICmpEQ(Wait, B.getInt64(0)) : B.getTrue();
  B.SetInsertPoint(Ask);
  if (Asks)
    Unless(B.CreateICmpSGE(Credit, B.getInt64(0)), Before("evis.count"));
  Value *Turns = turnsOf(B, S, At, W);
  Unless(B.CreateICmpUGE(Turns, B.getInt64(Fewest)), Before("evis.apart"));
  Unless(conditions(B, S, At, Turns, Room), Enter);

  B.SetInsertPoint(Enter);
  SmallVector<Value *, MostStreams> Base;
  for (const Stream &X : S.Streams)
    Base.push_back(At.ptr(X.Root));
  Value *To = At.ptr(S.Out), *Limit = B.CreateSub(Turns, B.getInt64(W));
  Value *Aside = S.How == Mode::Compact && !Room ? aside(B) : nullptr;
  B.SetInsertPoint(B.CreateBr(Fast)); // `Lanes` puts numbers that do not change in front of this

  IR V(Fast);
  V.SetCurrentDebugLocation(Loc);
  PHINode *K = V.CreatePHI(V.getInt64Ty(), 2), *Kept = S.How == Mode::Compact ? V.CreatePHI(V.getInt64Ty(), 2) : nullptr;
  K->addIncoming(V.getInt64(0), Enter);
  auto Fixed = [&](N X) { return At(X); };
  auto Pointer = [&](unsigned I) { return bytesAt(V, Base[I], V.CreateMul(K, V.getInt64(uint64_t(S.Streams[I].Stride)))); };
  auto Time = [&]() -> Value * { return K; };
  Lanes Do{V, S, W, Fixed, Pointer, Time};
  Value *Now = nullptr;
  if (Kept) {
    Kept->addIncoming(V.getInt64(0), Enter);
    Value *Mask = V.CreateZExt(Do.mask(), V.getInt64Ty()), *Vals = Do(S.Elements[0].Val);
    Now = Kept;
    for (unsigned Half = 0; Half < W / 8; ++Half) {
      Value *Here = bytesAt(V, To, V.CreateMul(Now, V.getInt64(S.element())));
      Now = V.CreateAdd(Now, compactEight(V, Vals, Mask, S.element(), Half, Here, Aside));
    }
  } else {
    if (S.asks()) {
      Value *All = V.CreateICmpEQ(Do.mask(), ConstantInt::get(C, APInt::getAllOnes(W)));
      BasicBlock *Go = BasicBlock::Create(C, "evis.go", &F, End);
      V.CreateCondBr(All, Go, End);
      V.SetInsertPoint(Go);
    }
    Value *Here = bytesAt(V, To, V.CreateAdd(V.CreateMul(K, V.getInt64(uint64_t(S.Stride))), V.getInt64(uint64_t(S.Elements[0].Off))));
    V.CreateAlignedStore(Do.output(), Here, Align(1));
  }
  Value *Next = V.CreateAdd(K, V.getInt64(W));
  BasicBlock *Last = V.GetInsertBlock();
  K->addIncoming(Next, Last);
  if (Kept)
    Kept->addIncoming(Now, Last);
  Instruction *Latch = V.CreateCondBr(V.CreateICmpULE(Next, Limit), Fast, End);
  LoopGuard::markLoweredLatch(*Latch, /*DisableVectorize=*/true, /*DisableUnroll=*/true, /*AlignBytes=*/32);

  B.SetInsertPoint(End);
  PHINode *Done = B.CreatePHI(B.getInt64Ty(), 2);
  Done->addIncoming(Next, Last);
  if (S.asks())
    Done->addIncoming(K, Fast);
  Steps Moves;
  DenseMap<PHINode *, Value *> States;
  for (const Slot &X : S.Slots)
    Moves.set(X.P, X.Step);
  PHINode *All = nullptr;
  if (Kept) {
    All = B.CreatePHI(B.getInt64Ty(), 1);
    All->addIncoming(Now, Last);
  }
  for (const Cursor &X : S.Cursors)
    if (All)
      States[X.P] = moved(B, P.At.lookup(X.P), B.CreateMul(All, B.getInt64(uint64_t(X.Unit))));
    else
      Moves.set(X.P, APInt(64, uint64_t(X.Unit * int64_t(X.Step))));
  if (Asks) {
    States[Wait] = B.getInt64(W);
    States[Credit] = B.CreateBinaryIntrinsic(Intrinsic::smin, B.CreateAdd(Credit, B.CreateSub(Done, B.getInt64(Asking))), B.getInt64(MostCredit));
  }
  P.close(First, Ask, End, Done, Moves, States);
  ConstantFoldTerminator(P.Test);
}

// dst[i] = dst[i - distance]
void lowerCopy(PreparedDynOut &S, LoopSite &Site) {
  Loop &L = Site.L;
  Function &F = Site.F;
  const DebugLoc Loc = L.getLoopPredecessor()->getTerminator()->getDebugLoc();
  Untouched Plain(Site);
  LoopGuard::markLoweredLoop(L, /*DisableVectorize=*/true, /*DisableUnroll=*/true, /*AlignBytes=*/0); // for the last turn alone
  LoopGuard::PreheaderFork P(L, /*EveryTurn=*/false);
  BasicBlock *Ask = BasicBlock::Create(F.getContext(), "evis.length", &F, P.Rest), *End = BasicBlock::Create(F.getContext(), "evis.end", &F, P.Rest);
  Instruction *Old = P.Test->getTerminator();
  Outside Out(Old, Old, &P.At);
  IR B(Old);
  Out.Front.SetCurrentDebugLocation(Loc), Out.Here.SetCurrentDebugLocation(Loc), B.SetCurrentDebugLocation(Loc);
  Scalars At{B, S.T, Out};
  B.SetInsertPoint(Ask);
  Value *Turns = turnsOf(B, S, At, 1), *Ok = B.CreateAnd(B.CreateICmpUGE(Turns, B.getInt64(16)), conditions(B, S, At, Turns, nullptr));
  BasicBlock *Sure = BasicBlock::Create(F.getContext(), "evis.sure", &F, P.Rest);
  B.CreateCondBr(Ok, Sure, Plain.Entry);
  Plain.enter(Ask, P.At);
  B.SetInsertPoint(Sure);
  Value *To = At.ptr(S.Out), *From = At.ptr(S.T.sub(S.Out, S.Distance));
  SmallVector<BasicBlock *, 2> Leaves;
  const Ways3 X = lengthFirst(B, Copies::Loop, To, From, Turns, Plain.Entry, Leaves);
  for (BasicBlock *Y : Leaves)
    Plain.enter(Y, P.At);
  B.SetInsertPoint(X.Near);
  B.CreateBr(End);
  B.SetInsertPoint(X.Far);
  callOverlappingCopy(B, To, At(S.Distance), Turns);
  B.CreateBr(End);
  Steps Moves;
  for (const Slot &Y : S.Slots)
    Moves.set(Y.P, Y.Step);
  P.close(B.getTrue(), Ask, End, Turns, Moves);
  ConstantFoldTerminator(P.Test);
}

// memcpy and memmove in the loop. 16 to 31 bytes are copied in place, 32 to `Most` by the kernel, if Most >= 32. Everything else stays the call that it was.
void lowerBlocks(PreparedDynOut &S, LoopSite &Site, uint64_t Most) {
  LoopGuard::markLoweredLoop(Site.L, /*DisableVectorize=*/true, /*DisableUnroll=*/false, /*AlignBytes=*/0);
  for (MemTransferInst *M : S.Blocks) {
    const bool Moves = isa<MemMoveInst>(M);
    BasicBlock *Head = M->getParent(), *Rest = Head->splitBasicBlock(M->getIterator(), "evis.call"), *Behind = Rest->splitBasicBlock(std::next(M->getIterator()), "evis.copied");
    Instruction *Old = Head->getTerminator();
    IR B(Old);
    B.SetCurrentDebugLocation(M->getDebugLoc());
    auto Sure = [&](Value *V) { return isGuaranteedNotToBeUndefOrPoison(V) ? V : B.CreateFreeze(V); };
    Value *To = Sure(M->getRawDest()), *From = Sure(M->getRawSource()), *Len = B.CreateZExt(Sure(M->getLength()), B.getInt64Ty());
    Old->eraseFromParent();
    B.SetInsertPoint(Head);
    B.SetCurrentDebugLocation(M->getDebugLoc());
    SmallVector<BasicBlock *, 2> Leaves;
    const Ways3 X = lengthFirst(B, Moves ? Copies::Move : Copies::Apart, To, From, Len, Rest, Leaves);
    B.SetInsertPoint(X.Near);
    B.CreateBr(Behind);
    B.SetInsertPoint(X.Far);
    if (Most < 32) {
      B.CreateBr(Rest);
      continue;
    }
    BasicBlock *Call = block(B, "evis.wide");
    B.CreateCondBr(B.CreateICmpULE(Len, B.getInt64(Most)), Call, Rest);
    B.SetInsertPoint(Call);
    callWideCopy(B, To, From, Len);
    B.CreateBr(Behind);
  }
}

bool allowed(const Function &F) { return isFunctionEligible(F, /*AllowMinSize=*/false, /*AllowStrictFP=*/false); }

// -- to be proved -----------------------------------------------------------------------------------------------------------------

Function *sample(Module &K, const Function *Like, Type *Result, ArrayRef<Type *> Types, const Twine &Name) {
  Function *F = Function::Create(FunctionType::get(Result, Types, false), GlobalValue::ExternalLinkage, Name, K);
  F->setDoesNotThrow();
  if (Like)
    for (const char *X : {"target-cpu", "target-features"})
      if (Like->hasFnAttribute(X)) // -Ctarget-cpu=x86-64-v3 sets the first one alone
        F->addFnAttr(Like->getFnAttribute(X));
  BasicBlock::Create(K.getContext(), "", F);
  return F;
}

// Pieces that do not depend on a turn are made once for each kind of processor.
std::string flavour(const Function &F) {
  std::string All;
  for (const char *X : {"target-cpu", "target-features"})
    All += F.getFnAttribute(X).getValueAsString().str() + "\n";
  return sha256Hex(All).substr(0, 8);
}

// i64 f(ptr numbers): how many turns the program lets the fast loop have, 0 if it does not enter it. What comes from outside is read from `numbers`, 8
// bytes each; with `Slack` -2 is the address of the memory that the output lies in, and -3 how many bytes it has. Only to be read and proved.
json::Value entrance(Module &K, PreparedDynOut &S, unsigned W, const std::string &Name, bool Slack = false) {
  Function *F = sample(K, nullptr, Type::getInt64Ty(K.getContext()), {PointerType::get(K.getContext(), 0)}, Name);
  IR B(&F->getEntryBlock());
  Instruction *End = B.CreateRet(B.getInt64(0));
  Outside None(End, End, nullptr);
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
  Fresh Room{nullptr, nullptr};
  if (Slack)
    for (Value **X : {&Room.Object, &Room.Size}) {
      *X = B.CreateAlignedLoad(B.getInt64Ty(), field(B, F->getArg(0), 8 * Nums.size()), Align(1));
      Nums.push_back(X == &Room.Object ? -2 : -3);
    }
  Value *Turns = turnsOf(B, S, At, W);
  Value *Ok = B.CreateAnd(B.CreateICmpUGE(Turns, B.getInt64(S.How == Mode::Copy ? 16 : W)), conditions(B, S, At, Turns, Slack ? &Room : nullptr));
  Value *R = B.CreateSelect(Ok, Turns, B.getInt64(0));
  End->eraseFromParent();
  B.SetInsertPoint(&F->getEntryBlock());
  B.CreateRet(R);
  return json::Object{{"name", Name}, {"numbers", std::move(Nums)}, {"lanes", int64_t(W)}};
}

// i64 f(ptr vals, ptr out, i64 mask): `compactEight` for elements that lie in `vals`. Returns how many it has kept.
std::string emitCompactSample(Module &K, const Function &Like, unsigned E, unsigned Half, bool Slack) {
  const std::string Name = (Twine("pare_dynout_") + (Slack ? "slack_" : "compact_") + Twine(E) + "_" + Twine(Half) + "_" + flavour(Like)).str();
  if (K.getFunction(Name))
    return Name;
  Type *Ptr = PointerType::get(K.getContext(), 0), *I64 = Type::getInt64Ty(K.getContext());
  Function *F = sample(K, &Like, I64, {Ptr, Ptr, I64}, Name);
  IR B(&F->getEntryBlock());
  // Volatile: this load stands for a register of the fast loop, and LLVM would take it apart.
  Value *V = B.CreateAlignedLoad(FixedVectorType::get(B.getIntNTy(8 * E), E == 1 ? 16 : 8), F->getArg(0), Align(1), /*isVolatile=*/true);
  B.CreateRet(compactEight(B, V, F->getArg(2), E, Half, F->getArg(1), Slack ? nullptr : aside(B)));
  return Name;
}

// i64 f(ptr to, ptr from, i64 length): `lengthFirst`. 0: nothing was done, 1: all is copied, 2: a kernel is called.
std::string emitCopySample(Module &K, const Function &Like, Copies How) {
  const std::string Name = std::string("pare_dynout_pair_") + (How == Copies::Loop ? "loop_" : How == Copies::Apart ? "apart_" : "move_") + flavour(Like);
  if (K.getFunction(Name))
    return Name;
  Type *Ptr = PointerType::get(K.getContext(), 0), *I64 = Type::getInt64Ty(K.getContext());
  Function *F = sample(K, &Like, I64, {Ptr, Ptr, I64}, Name);
  BasicBlock *None = BasicBlock::Create(K.getContext(), "", F);
  IR B(None);
  B.CreateRet(B.getInt64(0));
  B.SetInsertPoint(&F->getEntryBlock());
  SmallVector<BasicBlock *, 2> Leaves;
  const Ways3 X = lengthFirst(B, How, F->getArg(0), F->getArg(1), F->getArg(2), None, Leaves);
  B.SetInsertPoint(X.Near);
  B.CreateRet(B.getInt64(1));
  B.SetInsertPoint(X.Far);
  B.CreateRet(B.getInt64(2));
  return Name;
}

// What a block of W turns does, as functions to be compiled and proved. `numbers` are values that do not change, 8 bytes each.
//   compact  i64 pare_dynout_front_<hash>_<W>(ptr numbers, ptr vals, ptr stream0, ..)    the mask, and all elements in `vals`
//            i64 pare_dynout_compact_<E>_<half>_<cpu>(ptr vals, ptr out, i64 mask)       what follows, once for each eight turns
//   expand   i32 pare_dynout_expand_<hash>_<W>(ptr numbers, ptr out, ptr stream0, ..)    0: W turns are done. Otherwise nothing is written
json::Value emitDynOutSample(Module &K, const Function &Like, PreparedDynOut &S, unsigned W) {
  if (!S.fits(W))
    return "too much for one block";
  const bool Compact = S.How == Mode::Compact;
  const std::string Id = S.Turn.substr(0, 24) + "_" + std::to_string(W), Name = (Compact ? "pare_dynout_front_" : "pare_dynout_expand_") + Id;
  LLVMContext &C = K.getContext();
  SmallVector<Type *, 6> Types(2 + S.Streams.size(), PointerType::get(C, 0));
  Function *F = sample(K, &Like, Compact ? Type::getInt64Ty(C) : Type::getInt32Ty(C), Types, Name);
  for (unsigned I = 0; I < F->arg_size(); ++I)
    F->addParamAttr(I, Attribute::NoAlias); // the program has made sure of it
  IR Front(&F->getEntryBlock());
  Front.SetInsertPoint(Front.CreateUnreachable());
  json::Array Nums; // as in the text of the turn; -1 is the number of the first turn
  auto Read = [&](unsigned Bits, int64_t Node) {
    Value *V = Front.CreateAlignedLoad(Front.getIntNTy(std::max(Bits, 8u)), field(Front, F->getArg(0), 8 * Nums.size()), Align(1));
    Nums.push_back(Node);
    return Front.CreateTrunc(V, Front.getIntNTy(Bits));
  };
  DenseMap<N, Value *> Got;
  std::function<Value *(N)> Number = [&](N X) -> Value * {
    if (Value *V = Got.lookup(X))
      return V;
    auto It = S.Listed.find(X); // a part of a formula need not have a number of its own
    Value *V = It != S.Listed.end() && !X->isConst() ? Read(X->W, It->second) : Maker{Front, 0}(X, Number);
    return Got[X] = V;
  };
  Value *First = nullptr;
  auto Time = [&] { return First ? First : First = Read(64, -1); };
  auto Pointer = [&](unsigned I) -> Value * { return F->getArg(2 + I); };
  BasicBlock *Body = BasicBlock::Create(C, "", F);
  IR B(Body);
  Lanes Do{B, S, W, Number, Pointer, Time};
  json::Object O{{"name", Name}, {"lanes", int64_t(W)}};
  if (Compact) {
    Value *Mask = B.CreateZExt(Do.mask(), B.getInt64Ty());
    B.CreateAlignedStore(Do(S.Elements[0].Val), F->getArg(1), Align(1), /*isVolatile=*/true);
    B.CreateRet(Mask);
    json::Array Units, Slack;
    for (unsigned Half = 0; Half < W / 8; ++Half) {
      Units.push_back(emitCompactSample(K, Like, S.element(), Half, false));
      Slack.push_back(emitCompactSample(K, Like, S.element(), Half, true));
    }
    O["units"] = std::move(Units), O["slack"] = std::move(Slack);
  } else {
    if (S.asks()) {
      Value *All = B.CreateICmpEQ(Do.mask(), ConstantInt::get(C, APInt::getAllOnes(W)));
      BasicBlock *Go = BasicBlock::Create(C, "", F), *Stop = BasicBlock::Create(C, "", F);
      B.CreateCondBr(All, Go, Stop);
      B.SetInsertPoint(Stop);
      B.CreateRet(B.getInt32(1));
      B.SetInsertPoint(Go);
    }
    B.CreateAlignedStore(Do.output(), field(B, F->getArg(1), uint64_t(S.Elements[0].Off)), Align(1));
    B.CreateRet(B.getInt32(0));
  }
  Instruction *End = F->getEntryBlock().getTerminator();
  Front.CreateBr(Body);
  End->eraseFromParent();
  O["numbers"] = std::move(Nums);
  O["entrance"] = entrance(K, S, W, "pare_enter_" + Id + "_dynout");
  if (Compact)
    O["entrance_slack"] = entrance(K, S, W, "pare_enter_" + Id + "_dynout_slack", /*Slack=*/true);
  return O;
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

// <OutDir>/dynout/<id>.json and .ll, in the form of the other surveys of Engine A. They have a folder of their own because those who read the others would
// take these blocks for theirs. Changes nothing.
void surveyDynOut(Module &M, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, StringRef Hook, StringRef OutDir) {
  AnalysisCacheGuard Clean(M, FAM);
  Module K("evis-vec-dynout", M.getContext());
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
    if (!allowed(*F) || !Has.has(Feat_AVX2 | Feat_POPCNT))
      continue;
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
      PreparedDynOut S;
      json::Object O{{"function", F->getName()}, {"header", Number.lookup(L->getHeader())}, {"innermost", true}};
      if (DebugLoc D = L->getStartLoc())
        O["source"] = (Twine(D->getFilename()) + ":" + Twine(D->getLine())).str();
      if (!S.understand(Site)) {
        O["why"] = Site.Why;
        Loops.push_back(std::move(O));
        continue;
      }
      if (!Turns.get(S.Turn)) { // many functions share a turn
        json::Array Ks;
        json::Object Is{{"text", S.Text}};
        if (S.How == Mode::Compact || S.How == Mode::Expand)
          for (unsigned W : {8u, 16u, 32u})
            Ks.push_back(emitDynOutSample(K, *F, S, W));
        else if (S.How == Mode::Copy) {
          Ks.push_back(json::Object{{"name", emitCopySample(K, *F, Copies::Loop)}, {"entrance", entrance(K, S, 1, "pare_enter_" + S.Turn.substr(0, 24) + "_1_dynout")}});
        } else
          for (bool Moves : {false, true})
            if (any_of(S.Blocks, [&](const MemTransferInst *X) { return isa<MemMoveInst>(X) == Moves; }))
              Ks.push_back(json::Object{{"name", emitCopySample(K, *F, Moves ? Copies::Move : Copies::Apart)}});
        Is["blocks"] = std::move(Ks);
        Turns[S.Turn] = std::move(Is);
      }
      O["about"] = S.describe(Names, /*Keep=*/false), O["mode"] = ModeNames[int(S.How)];
      O["fresh"] = S.How == Mode::Compact && freshRoom(S, Site).has_value();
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
    report_fatal_error("evis vec: a sample of a loop with a cursor is broken");
  SmallString<128> Path(OutDir);
  sys::path::append(Path, "dynout");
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

// Null, and S.Why, if the loop is not the one that was proved. An entry is one with "dynout" among its parameters: {"mode": one of ModeNames}.
std::shared_ptr<PreparedDynOut> prepareDynOut(LoopSite &S, const LoweringEntry &E) {
  auto No = [&](const char *Why) {
    S.fail(Why);
    return nullptr;
  };
  const json::Object *Want = E.Params.getObject("dynout");
  if ((E.Kind != "vec_lanes" && E.Kind != "vec_dynout" && E.Kind != "vec_dyn_copy") || !Want)
    return No("no entry for a loop with a cursor or a copy");
  if (!allowed(S.F))
    return No("an attribute of the function forbids it");
  if (!S.Features.has(Feat_AVX2 | Feat_POPCNT))
    return No("the processor lacks AVX2 or POPCNT");
  if (LoopGuard::isLowered(S.L))
    return No("this loop has been lowered already");
  if (!S.AA)
    return No("nobody can say which pointers are apart");
  auto R = std::make_shared<PreparedDynOut>();
  if (!R->understand(S))
    return nullptr;
  if (R->Turn != E.paramStr("turn_sha256"))
    return No("the turn is not the one that was proved");
  if (Want->getString("mode") != StringRef(ModeNames[int(R->How)]))
    return No("an entry for a loop of another kind");
  if (R->How != Mode::Blocks && !LoopGuard::canPeelLoop(S.L, S.Why)) // `Untouched`
    return nullptr;
  if (R->How == Mode::Copy || R->How == Mode::Blocks) {
    if (!S.F.getParent()->getTargetTriple().isOSBinFormatELF()) // the kernels are functions of the System V convention in sections of ELF
      return No("not an ELF target");
    return R;
  }
  const int64_t W = E.paramInt("lanes");
  if (W < 0 || W > 32 || !R->fits(unsigned(W)) || E.paramInt("width", W) != W)
    return No("no such number of lanes");
  if (Want->getBoolean("slack").value_or(false) && (R->How != Mode::Compact || !freshRoom(*R, S)))
    return No("the bytes behind the output may matter to somebody");
  return R;
}

// `Known` says that the loop was the right one before other loops of the function were lowered. It is derived again all the same, because it points to
// values, and some of them may be others by now: if that changes the turn, the loop stays as it is.
bool lowerDynOut(LoopSite &S, const LoweringEntry &E, const PreparedDynOut *Known) {
  if (Known && Known->Header != S.L.getHeader())
    return S.fail("this was prepared for another loop");
  auto R = prepareDynOut(S, E);
  if (!R)
    return false;
  const json::Object &Want = *E.Params.getObject("dynout");
  Function &F = S.F;
  if (R->How == Mode::Copy)
    lowerCopy(*R, S);
  else if (R->How == Mode::Blocks)
    lowerBlocks(*R, S, uint64_t(std::clamp<int64_t>(Want.getInteger("longest").value_or(0), 0, int64_t(1) << 40)));
  else {
    std::optional<Fresh> Room;
    if (Want.getBoolean("slack").value_or(false))
      Room = freshRoom(*R, S);
    lower(*R, S, unsigned(E.paramInt("lanes")), E.min(), Room ? &*Room : nullptr);
  }
  if (verifyFunction(F, &errs()))
    report_fatal_error("evis vec: broken IR in " + F.getName() + " after a loop with a cursor or a copy");
  return true;
}

} // namespace evis::vec::detail
