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
//   partition  A turn is 4, 8, 12 or 16 copies of one step that the source has written out: each step writes its element at one or more cursors, whatever
//            the element is, and a bit of data says which of them move on. Four steps at once, in place: one turn stays one turn. See `partition`.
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
#include "evis_vec_ir.h"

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
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"
#include "llvm/Transforms/Scalar/LoopPassManager.h"
#include "llvm/Transforms/Scalar/LoopRotation.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include "llvm/Transforms/Utils/ValueMapper.h"
#include "llvm/Transforms/Vectorize/LoopVectorize.h"

#include <array>
#include <map>

using namespace llvm;

namespace evis::vec::detail {

using namespace ir;

// An address that the program writes down as a number. In evis_vec_symbolic.cpp.
std::optional<APInt> constantAddress(const Value *V, const DataLayout &DL);

namespace {

constexpr unsigned MostStreams = 3; // areas that are read: a sample has six arguments, and numbers, output and sometimes the values take the others
constexpr unsigned MostWays = 64;   // ways through a turn
constexpr unsigned MostGrowth = 4;  // elements that a turn writes
constexpr unsigned Four = 4;        // steps of a partition at once: 16 masks
constexpr unsigned MostSteps = 16;  // steps of a partition that count for one cursor, in one turn
constexpr unsigned MostTargets = 4; // outputs of a partition
constexpr uint64_t MostTurns = uint64_t(1) << 55; // and its last turn. All that two areas of a partition get in so many turns is less than 2^64 bytes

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

// -- one turn, way by way -------------------------------------------------------------------------------------------------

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
  SmallVector<std::pair<N, unsigned>, 16> After; // each of those loads, and how many stores there were before it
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
  LeanTerms &T;
  const LoopSite &S;
  const Loop &L;
  const DataLayout &DL;
  const bool Explained; // are the counters known? The first walk only finds out what they are
  bool Alone = false;   // for a partition: a turn by itself, from any carried values. Then no formula knows the turn, and a counter whose low bits are free is any number
  SmallVector<N, 4> Free; // `Alone`: numbers that have to be 0 for that, bits of a carried value
  std::string Why;
  std::vector<Way> Ways;
  std::vector<Fork> Forks;
  MapVector<Value *, N> Outer; // values from outside that the loop uses

  Walker(LeanTerms &T, const LoopSite &S, bool Explained) : T(T), S(S), L(S.L), DL(S.DL), Explained(Explained) {}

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
    if (auto A = constantAddress(V, DL))
      return T.num(*A);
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
    SmallPtrSet<N, 16> Seen;
    return decides(X, Seen);
  }
  static N decides(N X, SmallPtrSetImpl<N> &Seen) {
    if (!Seen.insert(X).second) // nothing was found there
      return nullptr;
    if (X->K == Op::Select && X->W > 1)
      return X->A[0];
    if ((X->K == Op::ZExt || X->K == Op::SExt) && X->A[0]->W == 1)
      return X->A[0];
    if (X->K == Op::Load)
      return nullptr;
    for (N Y : X->A)
      if (N C = decides(Y, Seen))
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
    for (auto &X : W.After)
      X.first = T.with(X.first, To);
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
    SmallDenseSet<std::pair<N, unsigned>, 8> Seen;
    return require(P, X, Is, Seen);
  }
  bool require(Path &P, N X, bool Is, SmallDenseSet<std::pair<N, unsigned>, 8> &Seen) {
    if (!Seen.insert({X, Is}).second) // conditions share their parts, and 40 levels of that are 2^40 ways to the same few
      return true;
    if (X->isConst())
      return X->isConst(Is) || no("a way through the turn that always ends the loop");
    if (X->K == Op::Not)
      return require(P, X->A[0], !Is, Seen);
    if (X->K == Op::Select && X->A[2]->isConst(0) && Is)
      return require(P, X->A[0], true, Seen) && require(P, X->A[1], true, Seen);
    if (X->K == Op::Select && X->A[1]->isConst(1) && !Is)
      return require(P, X->A[0], false, Seen) && require(P, X->A[2], false, Seen);
    if ((X->K == Op::And && Is) || (X->K == Op::Or && !Is))
      return require(P, X->A[0], Is, Seen) && require(P, X->A[1], Is, Seen);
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
  static bool meet(int64_t D, unsigned A, unsigned B) { return D < int64_t(A) && D > -int64_t(B); }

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
    if (!P.Does.Stores.empty())
      P.Does.Rereads = true, P.Does.After.push_back({X, unsigned(P.Does.Stores.size())});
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
      if (Alone && cast<PossiblyDisjointInst>(&I)->isDisjoint() && !A[0]->Data && A[1]->isConst() && W > 1) {
        if (N Low = T.both(Op::And, A[0], A[1]); !is_contained(Free, Low))
          Free.push_back(Low);
        return T.add(A[0], A[1]);
      }
      return cast<PossiblyDisjointInst>(&I)->isDisjoint() && A[0]->Turns && !A[0]->Data && !A[1]->Data && W > 1 ? T.add(A[0], A[1]) : T.both(Op::Or, A[0], A[1]);
    case Instruction::Xor: // ~x is -1 - x, and as such a counter that goes down
      return A[1]->isConst() && A[1]->C[0].isAllOnes() && (A[0]->Turns || Alone) && !A[0]->Data && W > 1 ? T.sub(A[1], A[0]) : T.both(Op::Xor, A[0], A[1]);
    case Instruction::ZExt: return wider(P, A[0], W, false);
    case Instruction::SExt: return wider(P, A[0], W, true);
    case Instruction::Trunc: return T.low(A[0], W);
    case Instruction::PtrToInt:
    case Instruction::PtrToAddr: T.Numbers = true; [[fallthrough]];
    case Instruction::BitCast: return A[0]->W == W ? A[0] : fail("a pointer of another size");
    case Instruction::IntToPtr: return fail(PointerGuard::refuse(T.D, I));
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

enum class Mode { Compact, Expand, Copy, Blocks, Partition };
const char *const ModeNames[] = {"compact", "expand", "copy", "blocks", "partition"};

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

// A partition. All formulas are about one turn by itself: a carried value is what it is when that turn begins.
struct Group { // steps that count for the same cursors, in the order of the program
  SmallVector<N, 8> When; // one bit for each step
  bool Reversed = false;  // the first step reads the highest address: the lanes of a vector are in the order of memory
};
struct Target { // an output: elements side by side from Root on
  unsigned Group;
  bool Kept, Up;          // the steps whose bit is `Kept` stay; upwards or downwards from Root, where the next one goes when the turn begins
  unsigned Size;          // bytes of an element
  N Root;
  SmallVector<N, 8> Vals; // what each step writes, whether it stays or not
};
struct Carried { // a phi of the header: + Always + Unit * how many bits of the group are 1
  PHINode *P;
  APInt Always, Unit;
  int Group; // -1: Unit is 0
};
struct Pair { // two areas, of which at least the first is written
  enum KindT : uint8_t { Apart, Behind } How; // no byte in common, or the output runs behind the input that its elements come from
  unsigned Out;
  bool Read; // the second one is stream With, else target With
  unsigned With;
  bool Ask;
};

} // namespace

struct PreparedDynOut { // what is known about one loop. Points into the function: only good as long as nobody has changed it
  LeanTerms T{Dialect::DynOut};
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
  SmallVector<Group, 4> Groups;                    // "partition", and what follows
  SmallVector<Target, MostTargets> Targets;
  SmallVector<Carried, 8> Phis;
  SmallVector<Pair, 16> Pairs;
  SmallVector<std::pair<unsigned, unsigned>, 16> Order; // the stores of a turn as the program does them: target, step
  SmallVector<N, 4> Free;                               // these are 0 whenever a turn begins
  std::optional<Guard> More;                            // the loop goes on behind a turn that begins like this
  DenseMap<N, std::pair<unsigned, int64_t>> Where; // load -> stream, offset
  MapVector<Value *, N> Outer;
  DenseMap<N, unsigned> Listed; // numbers in Text
  unsigned Steps = 0, Forks = 0;

  bool asks() const { return How == Mode::Expand && !When->isConst(); }
  unsigned element() const { return unsigned(Stride); }
  bool fits(unsigned W) const;
  bool understand(LoopSite &S, bool Cut); // Cut: is it a partition? Otherwise: is it anything else?
  json::Object describe(function_ref<json::Value(const Value *)> Names, bool Keep);

private:
  bool compact(LoopSite &S, Walker &W, unsigned First, ArrayRef<N> Begin, ArrayRef<unsigned> Open);
  bool expand(LoopSite &S, Walker &W, unsigned First, ArrayRef<N> Begin, ArrayRef<unsigned> Open);
  bool copy(LoopSite &S);
  std::optional<bool> partition(LoopSite &S);
  bool reads(LoopSite &S, N X, SmallPtrSetImpl<N> &Seen);
  bool guards(LoopSite &S, const Walker &W, ArrayRef<N> Begin, ArrayRef<unsigned> Open);
  bool memory(LoopSite &S, const Walker &W);
  bool visit(LoopSite &S, const Walker &W, N X, SmallPtrSetImpl<N> &Seen);
  bool apart(LoopSite &S, N X) const;
};

namespace {

bool countable(LeanTerms &T, const Guard &G) {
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
std::optional<Place> placed(LeanTerms &T, N X, Op Clock) {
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
  return P.Off >= -4096 && P.Off <= 4096 ? std::optional(P) : std::nullopt; // the smallest number has no std::abs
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
  Value *A = T.base(Out), *B = T.base(X);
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
      Up = std::max(Up, D), Down = std::max(Down, D < -64 ? 65 : -D); // -D may not be a number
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

// -- partitions ----------------------------------------------------------------------------------------------------------------
//
//   dest[n] = x; other[i - n] = x; n += x < pivot;        and the same again for the next elements of the input: 4 to 16 steps in one turn
//
// Every step writes its element to each output, and what a step writes where the cursor does not move on, the next one writes over. So the bytes that a turn writes to an
// output are: the elements that stay, side by side, and behind them the last element of all if that one does not stay. Four steps at once read all of their elements first,
// make a mask of the four bits, and write exactly these bytes: a table of 16 rows says which element goes where, and which places are written at all.
//
// THE REWRITE is another one than for the other kinds. One turn of the loop stays one turn, with the same exit, so that no turns are left over. In front of the loop stands
// one question for all turns, and who does not pass goes to an untouched copy of the loop.
//
// ALIASING. All that a turn reads is read before it writes. That is right if no store of the turn changes what a later step reads, and if two outputs have no byte in common.
// Areas are asked to be apart for all turns together. Where an output runs behind the input of its own steps, as when a sort partitions in place, they need not be: the
// distance is 0 or whole elements, and it never gets smaller, for a cursor moves on by at most one element where the input moves on by one (`Pair::Behind`).
//
// None of this is believed: dynout_proofs.py proves it from the contract, turn by turn, and that the question in front is enough for every turn that the loop can do.

namespace {

// C + what no data decides + the sum of K * bit, for bits that data decides.
struct Tally {
  Lin Rest;
  SmallVector<std::pair<N, APInt>, 8> Bits;
  explicit Tally(unsigned W) : Rest(APInt(W, 0)) {}
  void bit(N X, APInt K) {
    if (X->K == Op::Not)
      Rest.C += K, K = -K, X = X->A[0];
    for (auto &[Y, Z] : Bits)
      if (Y == X) {
        Z += K;
        return;
      }
    Bits.push_back({X, std::move(K)});
  }
};
// A narrow cursor that is widened is taken for the same number in every width. The program says so (nsw), and the proof has to find that.
enum class Widen : uint8_t { No, Signed, Unsigned };
bool tally(LeanTerms &T, N X, const APInt &K, Widen How, Tally &Out) {
  const unsigned W = K.getBitWidth();
  if (!X->Data) {
    Out.Rest.add(T.lin(How == Widen::Unsigned ? T.zext(X, W) : T.sext(X, W)), K);
    return true;
  }
  switch (X->K) {
  case Op::Sum:
    Out.Rest.C += K * X->C[0].sextOrTrunc(W);
    for (unsigned I = 0; I < X->A.size(); ++I)
      if (!tally(T, X->A[I], K * X->C[I + 1].sextOrTrunc(W), How, Out))
        return false;
    return true;
  case Op::ZExt:
  case Op::SExt:
    if (X->A[0]->W == 1) {
      Out.bit(X->A[0], X->K == Op::ZExt ? K : -K);
      return true;
    }
    return How == Widen::No && tally(T, X->A[0], K, X->K == Op::SExt ? Widen::Signed : Widen::Unsigned, Out);
  case Op::Not:
    if (X->W == 1)
      return false;
    Out.Rest.C -= K;
    return tally(T, X->A[0], -K, How, Out);
  default: return false;
  }
}

// The operands of Y in the order that those of A have, a formula like it. Those of x == y and the like are sorted by age, which says nothing here.
SmallVector<N, 4> operands(N Y, N A) {
  SmallVector<N, 4> R(Y->A.begin(), Y->A.end());
  auto Kind = [](N X) { return std::make_tuple(X->K, X->W, X->Data); };
  if (is_contained({Op::Eq, Op::And, Op::Or, Op::Xor, Op::Mul}, Y->K) && R.size() == 2 && A->A.size() == 2 && Kind(R[0]) != Kind(A->A[0]) && Kind(R[1]) == Kind(A->A[0]))
    std::swap(R[0], R[1]);
  return R;
}

// Are these four the same formula about four elements? Then `Pack` makes one vector of them. What no data decides may differ by a number.
bool alike(LeanTerms &T, ArrayRef<N> X) {
  N A = X[0];
  if (none_of(X, [](N Y) { return Y->Data; }))
    return all_of(X, [&](N Y) { return Y->W == A->W && T.sub(Y, A)->isConst(); });
  if (!all_of(X, [&](N Y) { return Y->K == A->K && Y->W == A->W && Y->A.size() == A->A.size() && Y->C.size() == A->C.size() && !Y->Shifts; }))
    return false;
  if (A->K == Op::Load)
    return all_of(X, [&](N Y) { return T.distance(A->A[0], Y->A[0]).has_value(); });
  for (unsigned I = A->K == Op::Sum ? 1 : 0; I < A->C.size(); ++I)
    if (!all_of(X, [&](N Y) { return Y->C[I] == A->C[I]; }))
      return false;
  SmallVector<SmallVector<N, 4>, Four> Of;
  for (N Y : X)
    Of.push_back(operands(Y, A));
  for (unsigned I = 0; I < A->A.size(); ++I) {
    for (unsigned J = 0; J < I; ++J) // `Maker` asks for operands by what they are, and that has to be the same operand in all four
      if (A->A[I] == A->A[J] && !all_of(Of, [&](const auto &Y) { return Y[I] == Y[J]; }))
        return false;
    SmallVector<N, Four> Y;
    for (const auto &Z : Of)
      Y.push_back(Z[I]);
    if (!alike(T, Y))
      return false;
  }
  return true;
}

// The condition for another turn, as one about the number of the turn. Nothing if it cannot be counted.
std::optional<Guard> turnsFor(LeanTerms &T, const PreparedDynOut &S) {
  DenseMap<N, N> To;
  for (const Carried &C : S.Phis) {
    const unsigned W = C.Always.getBitWidth();
    N Now = T.make(Op::Sym, W, {}, {}, C.P);
    To[Now] = C.Group < 0 ? T.add(Now, T.times(T.turn(W), C.Always)) : T.make(Op::Start, W, {}, {}, C.P);
  }
  const Guard G{Guard::Fact, T.with(S.More->X, To), S.More->Is};
  return !G.X->isConst() && !G.X->Open && !G.X->Data && countable(T, G) ? std::optional(G) : std::nullopt;
}

} // namespace

// What a step looks at. The streams of a partition hold all that one turn reads of an area.
bool PreparedDynOut::reads(LoopSite &S, N X, SmallPtrSetImpl<N> &Seen) {
  if (!Seen.insert(X).second)
    return true;
  if (X->K != Op::Load)
    return all_of(X->A, [&](N Y) { return reads(S, Y, Seen); });
  N At = X->A[0];
  if (At->Data)
    return S.fail("data decides about an address that is read");
  Lin R = T.lin(At);
  const int64_t Off = R.C.getSExtValue(), End = Off + X->W / 8;
  if (Off < -4096 || End > 4096)
    return S.fail("an address far away from the others");
  R.C = APInt(64, 0);
  N Root = T.sum(R);
  auto *It = find_if(Streams, [&](const Stream &Y) { return Y.Root == Root; });
  if (It == Streams.end()) {
    if (Streams.size() == MostStreams)
      return S.fail("too much memory of different kinds");
    DenseMap<N, N> Later;
    for (const Carried &C : Phis) {
      N Now = T.make(Op::Sym, C.Always.getBitWidth(), {}, {}, C.P);
      if (C.Group < 0)
        Later[Now] = T.add(Now, T.num(C.Always));
      else // a formula that is no number, wherever it stands
        Later[Now] = T.make(Op::Start, C.Always.getBitWidth(), {}, {}, C.P);
    }
    N Moves = T.sub(T.with(Root, Later), Root);
    if (!Moves->isConst() || Moves->isConst(0))
      return S.fail(Moves->isConst() ? "reads one place in every turn" : "a cursor decides about an address that is read");
    Streams.push_back({Root, Moves->C[0].getSExtValue(), Off, End, true});
    It = &Streams.back();
  }
  It->Lo = std::min(It->Lo, Off), It->Hi = std::max(It->Hi, End);
  Where[X] = {unsigned(It - Streams.begin()), Off};
  return true;
}

// Nothing: this is a loop of another kind. False: it is one of this kind, and S.Why says why it is left alone.
std::optional<bool> PreparedDynOut::partition(LoopSite &S) {
  Loop &L = S.L;
  BasicBlock *H = L.getHeader();
  if (L.getNumBlocks() != 1 || L.getExitingBlock() != H || count_if(*H, [](const Instruction &I) { return isa<StoreInst>(I); }) < int(Four))
    return std::nullopt;
  Walker W(T, S, /*Explained=*/true);
  W.Alone = true;
  SmallVector<N, 8> Begin;
  for (PHINode &P : H->phis())
    Begin.push_back(W.now(P));
  if (!W.walk(Begin) || W.Ways.size() != 1)
    return std::nullopt;
  const Way &Turn = W.Ways[0];

  // Carried values: a number is added in every turn, and one for each bit that is 1.
  SmallVector<Tally, 8> Ends;
  size_t Most = 0;
  for (auto [P, X, Y] : zip_equal(H->phis(), Begin, Turn.Next)) {
    Tally R(X->W);
    if (!tally(T, T.sub(Y, X), APInt(X->W, 1), Widen::No, R) || !T.sum(R.Rest)->isConst())
      return std::nullopt;
    Most = std::max(Most, R.Bits.size());
    Ends.push_back(std::move(R));
  }
  if (Most < Four)
    return std::nullopt;

  // Stores, sorted by where they go. The step that a store belongs to is the number of bits that its address knows.
  struct Written {
    Tally At;
    unsigned Number;
  };
  MapVector<N, SmallVector<Written, 8>> Outs;
  for (auto [I, X] : enumerate(Turn.Stores)) {
    Tally R(64);
    if (!tally(T, X.At, APInt(64, 1), Widen::No, R))
      return S.fail("data decides about an address that is written");
    Lin Root = R.Rest;
    Root.C = APInt(64, 0);
    Outs[T.sum(Root)].push_back({std::move(R), unsigned(I)});
  }
  if (Outs.empty())
    return S.fail("writes nothing");
  if (Outs.size() > MostTargets)
    return S.fail("more outputs than are handled");
  Order.assign(Turn.Stores.size(), {0, 0});
  for (auto &[Root, List] : Outs) {
    llvm::sort(List, [](const Written &X, const Written &Y) { return std::make_pair(X.At.Bits.size(), X.Number) < std::make_pair(Y.At.Bits.size(), Y.Number); });
    const unsigned Steps = unsigned(List.size());
    if (Steps < Four)
      return S.fail("an output that not every step writes");
    SmallVector<N, 8> Bits; // in the order of the steps, without the last one
    APInt K = List[1].At.Bits.size() == 1 ? List[1].At.Bits[0].second : APInt(64, 0);
    for (unsigned I = 0; I < Steps; ++I) {
      const auto &Here = List[I].At.Bits;
      if (Here.size() != I || !all_of(Here, [&](auto &X) { return X.second == K; }) || !all_of(Bits, [&](N X) { return any_of(Here, [&](auto &Y) { return Y.first == X; }); }))
        return S.fail("steps that do not move a cursor one after the other");
      for (auto &[X, Z] : Here)
        if (!is_contained(Bits, X))
          Bits.push_back(X);
    }
    // At = Root + C + K * kept, or Root + C + K * (kept - steps)
    const APInt C = List[0].At.Rest.C;
    const bool Kept = all_of(List, [&](const Written &X) { return X.At.Rest.C == C; });
    if (!Kept)
      for (unsigned I = 0; I < Steps; ++I)
        if (List[I].At.Rest.C != C - K * APInt(64, I))
          return S.fail("an output that does not follow its cursor");
    const APInt Unit = Kept ? K : -K;
    Target O{0, Kept, !Unit.isNegative(), unsigned(Unit.abs().getLimitedValue(64)), T.add(Root, T.num(C)), {}};
    if (O.Size != 4 && O.Size != 8)
      return S.fail("elements of another size than 4 or 8 bytes");
    for (const Written &X : List) {
      O.Vals.push_back(Turn.Stores[X.Number].Val);
      if (O.Vals.back()->W != 8 * O.Size)
        return S.fail("elements with gaps, or on top of each other");
      Order[X.Number] = {unsigned(Targets.size()), unsigned(O.Vals.size() - 1)};
    }
    // The carried value that counts these steps knows the last bit too.
    auto *End = find_if(Ends, [&](const Tally &X) { return X.Bits.size() == Steps && all_of(Bits, [&](N Y) { return any_of(X.Bits, [&](auto &Z) { return Z.first == Y; }); }); });
    if (End == Ends.end())
      return S.fail("no carried value counts what goes to an output");
    for (auto &[X, Z] : End->Bits)
      if (!is_contained(Bits, X))
        Bits.push_back(X);
    auto *G = find_if(Groups, [&](const Group &X) { return X.When == Bits; });
    O.Group = unsigned(G - Groups.begin());
    if (G == Groups.end())
      Groups.push_back({Bits, false});
    Targets.push_back(std::move(O));
  }
  for (const Group &G : Groups)
    if (G.When.size() % Four || G.When.size() > MostSteps)
      return S.fail("not 4, 8, 12 or 16 steps in one turn");
  for (auto [P, R] : zip_equal(H->phis(), Ends)) {
    Carried X{&P, R.Rest.C, APInt(R.Rest.C.getBitWidth(), 0), -1};
    if (!R.Bits.empty()) {
      auto *G = find_if(Groups, [&, &R = R](const Group &Y) { return Y.When.size() == R.Bits.size() && all_of(R.Bits, [&](auto &Z) { return is_contained(Y.When, Z.first); }); });
      if (G == Groups.end() || !all_of(R.Bits, [&, &R = R](auto &Z) { return Z.second == R.Bits[0].second; }))
        return S.fail("a carried value that counts something else than the steps of one output");
      X.Unit = R.Bits[0].second, X.Group = int(G - Groups.begin());
    }
    Phis.push_back(std::move(X));
  }

  // What is read, and in which order.
  SmallVector<uint32_t, 4> Reads(Groups.size(), 0); // streams, a bit for each
  for (auto [I, G] : enumerate(Groups)) {
    int64_t First[2][MostStreams]; // the lowest byte that the first two steps read of each stream
    std::fill_n(&First[0][0], 2 * MostStreams, INT64_MAX);
    for (unsigned Step = 0; Step < G.When.size(); ++Step) {
      SmallPtrSet<N, 32> Seen;
      if (!reads(S, G.When[Step], Seen))
        return false;
      for (const Target &O : Targets)
        if (O.Group == I && !reads(S, O.Vals[Step], Seen))
          return false;
      for (N X : Seen)
        if (X->K == Op::Load) {
          auto [Stream, Off] = Where.lookup(X);
          Reads[I] |= 1u << Stream;
          if (Step < 2)
            First[Step][Stream] = std::min(First[Step][Stream], Off);
        }
    }
    if (!Reads[I])
      return S.fail("nothing that is read decides where something goes");
    G.Reversed = First[1][countr_zero(Reads[I])] < First[0][countr_zero(Reads[I])];
  }
  for (const Stream &X : Streams) {
    const uint64_t Moves = uint64_t(std::abs(X.Stride));
    if (uint64_t(X.Hi - X.Lo) != Moves)
      return S.fail("a turn does not read all of what it moves on by, or more");
    SmallVector<bool, 128> Has(size_t(X.Hi - X.Lo), false);
    for (auto &[Y, At] : Where)
      if (&Streams[At.first] == &X)
        std::fill_n(Has.begin() + (At.second - X.Lo), Y->W / 8, true);
    if (is_contained(Has, false))
      return S.fail("bytes between the elements that the loop does not read");
  }
  auto Same = [&](const Group &G, ArrayRef<N> All) {
    for (unsigned I = 0; I < All.size(); I += Four) {
      const ArrayRef<N> X = All.slice(I, Four);
      if (!alike(T, X))
        return false;
      // Every load of these four lies in one window of four elements
      SmallVector<N, 16> Todo(X);
      DenseMap<unsigned, int64_t> Window;
      SmallPtrSet<N, 32> Seen;
      while (!Todo.empty()) {
        N Y = Todo.pop_back_val();
        if (!Seen.insert(Y).second)
          continue;
        append_range(Todo, Y->A);
        if (Y->K != Op::Load)
          continue;
        auto [K, Off] = Where.lookup(Y);
        const Stream &Z = Streams[K];
        const int64_t Wide = (Z.Hi - Z.Lo) / int64_t(G.When.size() / Four), At = (Off - Z.Lo) / Wide;
        if ((Off - Z.Lo) % Wide + Y->W / 8 > Wide || Window.try_emplace(K, At).first->second != At)
          return false;
      }
    }
    return true;
  };
  for (const Group &G : Groups) {
    for (const Stream &X : Streams)
      if ((X.Hi - X.Lo) % int64_t(G.When.size()) || (X.Hi - X.Lo) / int64_t(G.When.size() / Four) > 64)
        return S.fail("steps that read another number of bytes each");
    if (!Same(G, G.When))
      return S.fail("steps that decide in different ways");
  }
  for (const Target &O : Targets)
    if (!Same(Groups[O.Group], O.Vals))
      return S.fail("steps that write different things");

  // When does the loop end?
  if (Turn.Guards.size() != 1 || Turn.Guards[0].Kind != Guard::Fact)
    return S.fail("not one way out that counts");
  More = Turn.Guards[0];
  Free.assign(W.Free.begin(), W.Free.end());

  // Which areas may lie on top of each other?
  auto Based = [&](N X) { return T.base(X) != nullptr; };
  if (!all_of(Targets, [&](const Target &X) { return Based(X.Root); }) || !all_of(Streams, [&](const Stream &X) { return Based(X.Root); }))
    return S.fail("an address that is based on no pointer");
  auto Unknown = [&](N X, N Y) { return !S.AA || !S.AA->isNoAlias(MemoryLocation::getBeforeOrAfter(T.base(X)), MemoryLocation::getBeforeOrAfter(T.base(Y))); };
  for (auto [I, O] : enumerate(Targets)) {
    const int64_t Moves = int64_t(O.Size * O.Vals.size());
    for (auto [J, X] : enumerate(Streams)) {
      // An output may run behind the input if a step writes only where the turn does not read any more, or what is there anyway.
      const bool Own = (Reads[O.Group] >> J & 1) && X.Stride == (O.Up ? Moves : -Moves) && Groups[O.Group].Reversed == !O.Up && all_of(Turn.After, [&, &O = O, &X = X, I = I, J = J](const std::pair<N, unsigned> &Y) {
        auto At = Where.find(Y.first);
        if (At == Where.end())
          return false;
        auto [Stream, Off] = At->second;
        const int64_t Wide = Y.first->W / 8, Ahead = O.Up ? Off - X.Lo : X.Hi - Off - Wide, Size = O.Size;
        return Stream != J || all_of(ArrayRef(Order).take_front(Y.second), [&](auto &Z) {
                 const int64_t Written = int64_t(Z.second) * Size; // as far as this step may be from where the turn begins
                 return Z.first != I || Ahead >= Written + Size || (Ahead == Written && O.Vals[Z.second] == Y.first);
               });
      });
      Pairs.push_back({Own ? Pair::Behind : Pair::Apart, unsigned(I), true, unsigned(J), Unknown(O.Root, X.Root)});
    }
    for (unsigned J = unsigned(I) + 1; J < Targets.size(); ++J)
      Pairs.push_back({Pair::Apart, unsigned(I), false, J, Unknown(O.Root, Targets[J].Root)});
  }
  for (Stream &X : Streams)
    X.Ask = any_of(Pairs, [&](const Pair &Y) { return Y.Ask && Y.Read && &Streams[Y.With] == &X; });
  How = Mode::Partition, Outer = W.Outer, Steps = Turn.Steps;
  if (!turnsFor(T, *this))
    return S.fail("an exit whose turn cannot be computed");
  return true;
}

bool PreparedDynOut::understand(LoopSite &S, bool Cut) {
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
  if (Cut)
    return partition(S).value_or(false) && Seal();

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

// What kind of loop is this? One that is nearly a partition may still be of another kind. If it is none at all, the reason is the one of the partition, if there is one.
static std::shared_ptr<PreparedDynOut> understood(LoopSite &S) {
  std::string Why;
  for (bool Cut : {true, false}) {
    auto R = std::make_shared<PreparedDynOut>();
    if (R->understand(S, Cut))
      return R;
    if (Cut)
      std::swap(Why, S.Why);
  }
  if (!Why.empty())
    S.Why = std::move(Why);
  return nullptr;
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
  auto Bare = [](const APInt &X) { return toString(X, 10, false); };
  if (How == Mode::Partition) {
    json::Array GroupsJ, TargetsJ, PhisJ, PairsJ, OrderJ, FreeJ;
    auto All = [&](ArrayRef<N> X) {
      json::Array R;
      for (N Y : X)
        R.push_back(Num(Y));
      return R;
    };
    for (const Carried &X : Phis)
      PhisJ.push_back(json::Object{{"phi", Place(X.P)}, {"first", Num(T.make(Op::Sym, X.Always.getBitWidth(), {}, {}, X.P))}, {"always", Bare(X.Always)}, {"unit", Bare(X.Unit)}, {"group", X.Group}});
    for (const Group &X : Groups)
      GroupsJ.push_back(json::Object{{"when", All(X.When)}, {"reversed", X.Reversed}});
    for (const Target &X : Targets)
      TargetsJ.push_back(json::Object{{"group", int64_t(X.Group)}, {"kept", X.Kept}, {"up", X.Up}, {"size", int64_t(X.Size)}, {"root", Num(X.Root)}, {"vals", All(X.Vals)}});
    for (const Pair &X : Pairs)
      PairsJ.push_back(json::Object{{"how", X.How == Pair::Behind ? "behind" : "apart"}, {"out", int64_t(X.Out)}, {"read", X.Read}, {"with", int64_t(X.With)}, {"ask", X.Ask}});
    for (auto [X, Y] : this->Order)
      OrderJ.push_back(json::Array{int64_t(X), int64_t(Y)});
    O["phis"] = std::move(PhisJ), O["groups"] = std::move(GroupsJ), O["targets"] = std::move(TargetsJ), O["pairs"] = std::move(PairsJ), O["order"] = std::move(OrderJ);
    O["free"] = All(Free), O["more"] = About(*More);
  }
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
  O["streams"] = std::move(StreamsJ);
  if (How != Mode::Partition) {
    O["when"] = Num(When), O["elements"] = std::move(ElementsJ), O["scribbles"] = Scribbles, O["rereads"] = Rereads;
    O["out"] = json::Object{{"root", Num(Out)}, {"stride", Stride}};
  }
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
      C.push_back(Bare(Y));
    json::Object E{{"op", opName(X->K, T.D)}, {"w", int64_t(X->W)}, {"a", std::move(A)}, {"c", std::move(C)}};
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
      V = Maker{B, W, Dialect::DynOut}(X, nullptr);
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
      V = Maker{B, W, Dialect::DynOut}(X, [&](N Y) { return (*this)(Y); });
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

// Four steps of a partition at once, in the order of memory: what they read, decide and write.
struct Pack {
  using Lanes4 = std::array<N, Four>;
  IR &B;
  PreparedDynOut &S;
  function_ref<Value *(N)> Fixed;          // a number that no data decides
  function_ref<Value *(unsigned)> Pointer; // the root of a stream in this turn
  std::map<std::pair<unsigned, int64_t>, Value *> Read = std::map<std::pair<unsigned, int64_t>, Value *>();
  std::map<Lanes4, Value *> Memo = std::map<Lanes4, Value *>();

  Lanes4 lanes(const Group &G, ArrayRef<N> Steps, unsigned Chunk) const {
    Lanes4 R;
    for (unsigned I = 0; I < Four; ++I)
      R[G.Reversed ? Four - 1 - I : I] = Steps[Four * Chunk + I];
    return R;
  }
  Value *load(const Lanes4 &X, unsigned Chunks) { // all four elements in one piece, once and frozen: who goes where and what is written have to be about the same numbers
    const auto [K, First] = S.Where.lookup(X[0]);
    const Stream &Y = S.Streams[K];
    const int64_t Wide = (Y.Hi - Y.Lo) / Chunks, At = Y.Lo + (First - Y.Lo) / Wide * Wide;
    Value *&All = Read[{K, At}];
    if (!All)
      All = B.CreateFreeze(B.CreateAlignedLoad(FixedVectorType::get(B.getInt8Ty(), unsigned(Wide)), bytesAt(B, Pointer(K), B.getInt64(uint64_t(At))), Align(1)));
    SmallVector<int, 64> Mine;
    for (N Z : X)
      for (unsigned J = 0; J < Z->W / 8; ++J)
        Mine.push_back(int(S.Where.lookup(Z).second - At + J));
    const bool Whole = Mine.size() == size_t(Wide) && all_of(seq(Mine.size()), [&](size_t J) { return Mine[J] == int(J); });
    return B.CreateBitCast(Whole ? All : B.CreateShuffleVector(All, Mine), FixedVectorType::get(B.getIntNTy(X[0]->W), Four));
  }
  Value *operator()(const Lanes4 &X, unsigned Chunks) {
    if (auto It = Memo.find(X); It != Memo.end())
      return It->second;
    N A = X[0];
    SmallVector<Constant *, Four> More; // what the others have more than the first one
    Value *V;
    if (!A->Data) {
      for (N Y : X)
        More.push_back(ConstantInt::get(B.getContext(), S.T.sub(Y, A)->C[0]));
      V = B.CreateVectorSplat(Four, Fixed(A));
    } else if (A->K == Op::Load)
      V = load(X, Chunks);
    else {
      V = Maker{B, Four, Dialect::DynOut}(A, [&](N Y) {
        const unsigned I = unsigned(find(A->A, Y) - A->A.begin());
        return (*this)({Y, operands(X[1], A)[I], operands(X[2], A)[I], operands(X[3], A)[I]}, Chunks);
      });
      if (A->K == Op::Sum)
        for (N Y : X)
          More.push_back(ConstantInt::get(B.getContext(), Y->C[0] - A->C[0]));
    }
    if (!all_of(More, [](const Constant *C) { return C->isNullValue(); }))
      V = B.CreateAdd(V, ConstantVector::get(More));
    return Memo[X] = V;
  }
};

// 16 rows for the masks of four steps, whose bits are in the order of memory. In a row stand the lanes that go to each place of a vector, as operands of vpermd or vpermilps, and
// then, all ones or zero, which places are written: those of the steps that stay, side by side, and the next one for the last step if that one does not. The first place is
// the lowest one if the output grows upwards, and else the highest one.
struct Row4 {
  std::array<int, Four> Lane; // -1: not written
};
Row4 row4(unsigned Mask, bool Kept, bool Up, bool Reversed) {
  Row4 R{{-1, -1, -1, -1}};
  unsigned Count = 0;
  for (unsigned Step = 0; Step < Four; ++Step) { // as the program does it: write, and move on if the bit says so
    const unsigned Lane = Reversed ? Four - 1 - Step : Step;
    R.Lane[Up ? Count : Four - 1 - Count] = int(Lane);
    Count += (Mask >> Lane & 1) == unsigned(Kept);
  }
  return R;
}
std::string variant(const Target &O, bool Reversed) { return (Twine(O.Size) + "_" + (O.Kept ? "yes" : "no") + (O.Up ? "up" : "down") + (Reversed ? "rev" : "fwd")).str(); }
unsigned kind(const Target &O, bool Reversed) { return unsigned(O.Kept) | unsigned(O.Up) << 1 | unsigned(Reversed) << 2; }
// The rows of all 8 kinds, in the order of `kind`, for elements of one size: a loop that writes to four outputs needs one address for them and not four.
GlobalVariable *places(Module &M, unsigned Size) {
  const unsigned Each = Size / 4; // numbers of 32 bits for each element
  SmallVector<uint32_t, 0> All;
  for (unsigned Kind = 0; Kind < 8; ++Kind)
    for (unsigned Mask = 0; Mask < 1u << Four; ++Mask) {
      const Row4 R = row4(Mask, Kind & 1, Kind >> 1 & 1, Kind >> 2 & 1);
      for (int Lane : R.Lane)
        for (unsigned J = 0; J < Each; ++J)
          All.push_back(Lane < 0 ? 0 : unsigned(Lane) * Each + J);
      for (int Lane : R.Lane)
        All.append(Each, Lane < 0 ? 0 : ~0u);
    }
  return table(M, "evis.partition." + std::to_string(Size), ConstantDataArray::get(M.getContext(), All));
}

// Four steps write to one output, at To. Exactly the bytes that the program writes: nothing behind them is touched. Returns by how many elements To moves, which is less than 0
// for an output that grows downwards.
Value *writeFour(IR &B, const Target &O, bool Reversed, Value *V, Value *Mask, Value *To) {
  Module &M = *B.GetInsertBlock()->getModule();
  const bool Wide = O.Size == 8;
  const unsigned Bytes = Four * O.Size;
  Value *Row = bytesAt(B, bytesAt(B, places(M, O.Size), B.CreateShl(Mask, uint64_t(Wide ? 6 : 5))), B.getInt64((kind(O, Reversed) << Four) * 2 * Bytes));
  auto *Dwords = FixedVectorType::get(B.getInt32Ty(), Bytes / 4);
  auto *Elements = FixedVectorType::get(B.getIntNTy(8 * O.Size), Four);
  Value *Lane = B.CreateAlignedLoad(Dwords, Row, Align(Bytes)), *Which = B.CreateAlignedLoad(Elements, bytesAt(B, Row, B.getInt64(Bytes)), Align(Bytes));
  if (Wide)
    V = B.CreateIntrinsic(Intrinsic::x86_avx2_permd, {B.CreateBitCast(V, Dwords), Lane});
  else
    V = B.CreateIntrinsic(Intrinsic::x86_avx_vpermilvar_ps, {B.CreateBitCast(V, FixedVectorType::get(B.getFloatTy(), Four)), Lane});
  Value *At = O.Up ? To : bytesAt(B, To, B.getInt64(uint64_t(-int64_t((Four - 1) * O.Size))));
  B.CreateIntrinsic(Wide ? Intrinsic::x86_avx2_maskstore_q_256 : Intrinsic::x86_avx2_maskstore_d, {At, Which, B.CreateBitCast(V, Elements)});
  Value *Moves = B.CreateUnaryIntrinsic(Intrinsic::ctpop, Mask);
  if (!O.Kept)
    Moves = B.CreateSub(B.getInt64(Four), Moves);
  return O.Up ? Moves : B.CreateNeg(Moves);
}

// All that a turn of a partition reads, decides and computes, before it writes anything
struct TurnOf4 {
  SmallVector<SmallVector<Value *, 4>, 4> Masks; // for each group and each four steps, 64 bits
  SmallVector<SmallVector<Value *, 4>, 4> Vals;  // the same for each target
  SmallVector<Value *, 4> Ones;                  // for each group: how many bits are 1

  TurnOf4(IR &B, PreparedDynOut &S, Pack &Do) {
    for (const Group &G : S.Groups) {
      const unsigned Chunks = unsigned(G.When.size() / Four);
      Value *Sum = nullptr;
      Masks.emplace_back();
      for (unsigned I = 0; I < Chunks; ++I) {
        Value *Bits = B.CreateFreeze(B.CreateBitCast(Do(Do.lanes(G, G.When, I), Chunks), B.getIntNTy(Four)));
        Masks.back().push_back(B.CreateZExt(Bits, B.getInt64Ty()));
        Value *N1 = B.CreateUnaryIntrinsic(Intrinsic::ctpop, Masks.back().back());
        Sum = Sum ? B.CreateAdd(Sum, N1) : N1;
      }
      Ones.push_back(Sum);
    }
    for (const Target &O : S.Targets) {
      const Group &G = S.Groups[O.Group];
      const unsigned Chunks = unsigned(G.When.size() / Four);
      Vals.emplace_back();
      for (unsigned I = 0; I < Chunks; ++I)
        Vals.back().push_back(Do(Do.lanes(G, O.Vals, I), Chunks));
    }
  }
  // What a carried value ends the turn with
  Value *next(IR &B, const Carried &X, Value *Now) const {
    Value *By = B.CreateAdd(B.CreateMul(B.CreateZExtOrTrunc(Ones[unsigned(X.Group)], B.getIntNTy(X.Unit.getBitWidth())), ConstantInt::get(B.getContext(), X.Unit)), ConstantInt::get(B.getContext(), X.Always));
    return Now->getType()->isPointerTy() ? bytesAt(B, Now, By) : B.CreateAdd(Now, By);
  }
};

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

// The turns that a condition about cursors leaves. U is for how many units it holds, counted from where the cursors are. After t turns of the fast loop they
// have moved by Step * t. A block that begins there reads what its last turn reads, so that one has to come, however far the W - 1 turns before it move
// the cursors: Step * t + Most * (W - 1) < U. The result is the largest number of turns whose last block may still begin.
Value *turnsWithin(IR &B, LeanTerms &T, Scalars &At, const Room &R, unsigned W) {
  Value *U = turnsUntil(B, At, {R.G.Kind, T.clock(R.G.X), R.G.Is});
  if (R.Step == 1 && R.Most == 1)
    return U;
  Value *Need = B.getInt64(R.Most * (W - 1) + 1), *Left = B.CreateSub(U, Need), *Turns = B.getInt64(uint64_t(1) << 56);
  if (R.Step)
    Turns = B.CreateAdd(R.Step == 1 ? Left : B.CreateUDiv(Left, B.getInt64(R.Step)), B.getInt64(W));
  return B.CreateSelect(B.CreateICmpUGE(U, Need), Turns, B.getInt64(0));
}

// The turns that all counting conditions allow. The clamp keeps sizes from wrapping. If turns write what only the next one makes good, that one has to be a
// whole turn, which writes: one less.
Value *turnsOf(IR &B, PreparedDynOut &S, Scalars &At, unsigned W) {
  Value *Turns = B.getInt64(uint64_t(1) << 56);
  for (const Guard &G : S.Count)
    Turns = B.CreateBinaryIntrinsic(Intrinsic::umin, Turns, turnsUntil(B, At, G));
  for (const Room &R : S.Rooms)
    Turns = B.CreateBinaryIntrinsic(Intrinsic::umin, Turns, turnsWithin(B, S.T, At, R, W));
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

// The number of the last turn, from 0 on, as seen from where the loop begins. Only right if it is at most `MostTurns`, and then the loop ends behind that turn or before:
// the condition for another one does not hold any more.
Value *lastTurn(IR &B, PreparedDynOut &S, Scalars &At) { return turnsUntil(B, At, *turnsFor(S.T, S)); }

// What has to be true once, for `Turns` turns of a partition
Value *partitionApart(IR &B, PreparedDynOut &S, Scalars &At, Value *Turns) {
  Value *Ok = B.getTrue();
  for (N X : S.Free)
    Ok = B.CreateAnd(Ok, B.CreateICmpEQ(At(X), ConstantInt::get(B.getContext(), APInt(X->W, 0))));
  SmallDenseMap<uint64_t, Value *, 4> Sizes;
  auto Size = [&](uint64_t Each) {
    Value *&V = Sizes[Each];
    return V ? V : V = B.CreateMul(Turns, B.getInt64(Each));
  };
  auto Moves = [&](unsigned I) { return uint64_t(S.Targets[I].Size) * S.Targets[I].Vals.size(); };
  SmallVector<Value *, MostTargets> Written(S.Targets.size(), nullptr);
  SmallVector<Value *, MostStreams> Read(S.Streams.size(), nullptr);
  auto Out = [&](unsigned I) { // the lowest address that all turns together may write
    const Target &O = S.Targets[I];
    if (!Written[I])
      Written[I] = O.Up ? At(O.Root) : B.CreateSub(At(S.T.plus(O.Root, O.Size)), Size(Moves(I)));
    return Written[I];
  };
  auto In = [&](unsigned I) {
    const Stream &X = S.Streams[I];
    if (!Read[I])
      Read[I] = X.Stride > 0 ? At(S.T.plus(X.Root, X.Lo)) : B.CreateSub(At(S.T.plus(X.Root, X.Hi)), Size(uint64_t(-X.Stride)));
    return Read[I];
  };
  // [a, a + m) and [b, b + n) are apart if b - a is at least m and at most 2^64 - n. That is one comparison, and b - m is the same for all areas of one size.
  std::map<std::pair<Value *, uint64_t>, Value *> Less;
  auto Far = [&](Value *A, uint64_t M, Value *To, uint64_t Each) {
    Value *&V = Less[{To, M}];
    if (!V)
      V = B.CreateSub(To, Size(M));
    return B.CreateICmpULE(B.CreateSub(V, A), B.CreateNeg(Size(M + Each)));
  };
  Value *Odd[2] = {}; // for elements of 4 and of 8 bytes: what may not be a part of one
  for (const Pair &X : S.Pairs) {
    if (!X.Ask)
      continue;
    const Target &O = S.Targets[X.Out];
    if (X.How == Pair::Apart) {
      Ok = B.CreateAnd(Ok, Far(Out(X.Out), Moves(X.Out), X.Read ? In(X.With) : Out(X.With), X.Read ? uint64_t(std::abs(S.Streams[X.With].Stride)) : Moves(X.With)));
      continue;
    }
    // How far the input is ahead of the output: 0, or whole elements, and less than all around minus all that is written
    const Stream &Y = S.Streams[X.With];
    Value *Ahead = O.Up ? B.CreateSub(At(S.T.plus(Y.Root, Y.Lo)), At(O.Root)) : B.CreateSub(At(O.Root), At(S.T.plus(Y.Root, Y.Hi - int64_t(O.Size))));
    Value *&Any = Odd[O.Size == 8];
    Any = Any ? B.CreateOr(Any, Ahead) : Ahead;
    Ok = B.CreateAnd(Ok, B.CreateICmpULE(Ahead, B.CreateNeg(Size(Moves(X.Out)))));
  }
  for (unsigned I = 0; I < 2; ++I)
    if (Odd[I])
      Ok = B.CreateAnd(Ok, B.CreateICmpEQ(B.CreateAnd(Odd[I], B.getInt64(I ? 7 : 3)), B.getInt64(0)));
  return Ok;
}

// -- the program --------------------------------------------------------------------------------------------------------------

// Has the output just been given to this function, with nothing in it? Then the bytes behind the last element are undefined for whoever reads them, and stay so
// until somebody writes them. Every use of that memory in front of the loop is a reason to say no, whatever it does, and so is every use behind
// the loop from which the loop can be reached again. The loop itself is such a use: it must not be reached a second time, because it would find what it has written.
std::optional<Fresh> freshRoom(const PreparedDynOut &S, LoopSite &Site) {
  const BasicBlock *H = Site.L.getHeader();
  Value *P = S.T.base(S.Out);
  if (auto *X = dyn_cast_or_null<PHINode>(P); X && X->getParent() == H)
    P = X->getIncomingValueForBlock(Site.L.getLoopPredecessor());
  Value *O = P ? getUnderlyingObject(P, 4096) : nullptr; // not 0: in dead code a pointer may be made of itself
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
  LeanTerms &T = S.T;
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
  Out.B.SetCurrentDebugLocation(Loc), Out.Here->SetCurrentDebugLocation(Loc), B.SetCurrentDebugLocation(Loc);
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

// One turn of a partition stays one turn. All that is written, and the values that count, are computed four steps at once; everything else stays as it was.
void lowerPartition(PreparedDynOut &S, LoopSite &Site, int64_t Least) {
  Loop &L = Site.L;
  Function &F = Site.F;
  LLVMContext &C = F.getContext();
  BasicBlock *H = L.getHeader(), *Pre = L.getLoopPredecessor();
  const DebugLoc Loc = Pre->getTerminator()->getDebugLoc();
  Untouched Plain(Site);
  LoopGuard::markLoweredLoop(L, /*DisableVectorize=*/true, /*DisableUnroll=*/true, /*AlignBytes=*/32);

  // In front: how many turns, and are the areas as they have to be?
  BasicBlock *Ask = BasicBlock::Create(C, "evis.ask", &F, H), *Apart = BasicBlock::Create(C, "evis.apart", &F, H);
  Now Begin, Same;
  for (PHINode &P : H->phis())
    Begin[&P] = P.getIncomingValueForBlock(Pre), Same[&P] = &P;
  Pre->getTerminator()->replaceSuccessorWith(H, Ask);
  IR B(Ask);
  Instruction *Mark = B.CreateUnreachable();
  Outside Out(Mark, Mark, &Begin);
  B.SetInsertPoint(Mark);
  Out.B.SetCurrentDebugLocation(Loc), Out.Here->SetCurrentDebugLocation(Loc), B.SetCurrentDebugLocation(Loc);
  Scalars At{B, S.T, Out};
  for (PHINode &P : H->phis()) // what the loop begins with is what was looked at
    Out.get(&P);
  Value *Last = lastTurn(B, S, At);
  const uint64_t Fewest = uint64_t(std::max<int64_t>(Least, 1));
  // Fewest - 1 <= Last <= MostTurns
  Value *Enough = B.CreateICmpULE(B.CreateSub(Last, B.getInt64(Fewest - 1)), B.getInt64(MostTurns - (Fewest - 1)));
  B.SetInsertPoint(Apart);
  Instruction *End = B.CreateUnreachable();
  B.SetInsertPoint(End);
  B.SetCurrentDebugLocation(Loc);
  Value *Ok = partitionApart(B, S, At, B.CreateAdd(Last, B.getInt64(1)));
  for (auto [Where, Is, Then] : {std::tuple(Mark, Enough, Apart), std::tuple(End, Ok, H)}) {
    B.SetInsertPoint(Where);
    B.CreateCondBr(Is, Then, Plain.Entry);
    Plain.enter(Where->getParent(), Begin);
    Where->eraseFromParent();
  }
  for (PHINode &P : H->phis()) {
    Value *First = Out.get(&P);
    for (int I; (I = P.getBasicBlockIndex(Pre)) >= 0;)
      P.removeIncomingValue(unsigned(I), /*DeletePHIIfEmpty=*/false);
    P.addIncoming(First, Apart);
  }

  // The turn
  Instruction *Latch = H->getTerminator();
  SmallVector<Instruction *, 16> Old;
  for (Instruction &I : *H)
    if (isa<StoreInst>(I))
      Old.push_back(&I);
  Outside In(Ask->getTerminator(), Latch, &Same);
  In.Frozen = Out.Frozen; // one number for the question in front and for the loop
  IR V(Latch);
  V.SetCurrentDebugLocation(Loc), In.B.SetCurrentDebugLocation(Loc), In.Here->SetCurrentDebugLocation(Loc);
  Scalars Do{V, S.T, In};
  auto Fixed = [&](N X) { return Do(X); };
  auto Pointer = [&](unsigned I) { return Do.ptr(S.Streams[I].Root); };
  Pack Four4{V, S, Fixed, Pointer};
  const TurnOf4 Turn(V, S, Four4);
  for (auto [I, O] : enumerate(S.Targets)) {
    Value *To = Do.ptr(O.Root);
    for (auto [J, X] : enumerate(Turn.Vals[I])) {
      Value *Moves = writeFour(V, O, S.Groups[O.Group].Reversed, X, Turn.Masks[O.Group][J], To);
      if (J + 1 < Turn.Vals[I].size())
        To = bytesAt(V, To, V.CreateMul(Moves, V.getInt64(O.Size)));
    }
  }
  for (const Carried &X : S.Phis)
    if (X.Group >= 0) {
      Value *Was = X.P->getIncomingValueForBlock(H), *Is = Turn.next(V, X, In.get(X.P));
      X.P->setIncomingValueForBlock(H, Is);
      Was->replaceUsesOutsideBlock(Is, H);
    }
  for (Instruction *I : Old)
    I->eraseFromParent();
  for (Instruction &I : make_early_inc_range(reverse(*H)))
    if (isInstructionTriviallyDead(&I))
      I.eraseFromParent();
  // What is left of the old turn moves the pointers on. It goes behind the new code, or both the old and the new pointers need a register all the time.
  Instruction *Behind = Latch;
  SmallPtrSet<const User *, 16> Moved{Latch};
  for (Instruction &I : make_early_inc_range(reverse(make_range(H->getFirstNonPHIIt(), Latch->getIterator()))))
    if (!I.mayReadOrWriteMemory() && all_of(I.users(), [&](const User *U) { return isa<PHINode>(U) || cast<Instruction>(U)->getParent() != H || Moved.contains(U); })) {
      I.moveBefore(Behind->getIterator());
      Behind = &I, Moved.insert(&I);
    }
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
  Out.B.SetCurrentDebugLocation(Loc), Out.Here->SetCurrentDebugLocation(Loc), B.SetCurrentDebugLocation(Loc);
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
  Outside None(End);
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
  auto Leave = [&](Value *R) {
    End->eraseFromParent();
    B.SetInsertPoint(&F->getEntryBlock());
    B.CreateRet(R);
    return json::Object{{"name", Name}, {"numbers", std::move(Nums)}, {"lanes", int64_t(W)}};
  };
  if (S.How == Mode::Partition) { // how many turns the loop has, or 0 if the program goes to the copy of the loop
    Value *Last = lastTurn(B, S, At), *Turns = B.CreateAdd(Last, B.getInt64(1));
    Value *Ok = B.CreateAnd(B.CreateICmpULE(Last, B.getInt64(MostTurns)), partitionApart(B, S, At, Turns));
    return Leave(B.CreateSelect(Ok, Turns, B.getInt64(0)));
  }
  Fresh Room{nullptr, nullptr};
  if (Slack)
    for (Value **X : {&Room.Object, &Room.Size}) {
      *X = B.CreateAlignedLoad(B.getInt64Ty(), field(B, F->getArg(0), 8 * Nums.size()), Align(1));
      Nums.push_back(X == &Room.Object ? -2 : -3);
    }
  Value *Turns = turnsOf(B, S, At, W);
  Value *Ok = B.CreateAnd(B.CreateICmpUGE(Turns, B.getInt64(S.How == Mode::Copy ? 16 : W)), conditions(B, S, At, Turns, Slack ? &Room : nullptr));
  return Leave(B.CreateSelect(Ok, Turns, B.getInt64(0)));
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
    Value *V = It != S.Listed.end() && !X->isConst() ? Read(X->W, It->second) : Maker{Front, 0, Dialect::DynOut}(X, Number);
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

// i64 f(ptr vals, ptr to, i64 mask): `writeFour` for elements that lie in `vals`. Returns by how many elements `to` moves.
std::string emitFourSample(Module &K, const Function &Like, const Target &O, bool Reversed) {
  const std::string Name = "pare_dynout_four_" + variant(O, Reversed) + "_" + flavour(Like);
  if (K.getFunction(Name))
    return Name;
  Type *Ptr = PointerType::get(K.getContext(), 0), *I64 = Type::getInt64Ty(K.getContext());
  Function *F = sample(K, &Like, I64, {Ptr, Ptr, I64}, Name);
  IR B(&F->getEntryBlock());
  Value *V = B.CreateAlignedLoad(FixedVectorType::get(B.getIntNTy(8 * O.Size), Four), F->getArg(0), Align(1), /*isVolatile=*/true);
  B.CreateRet(writeFour(B, O, Reversed, V, F->getArg(2), F->getArg(1)));
  return Name;
}

// i64 pare_dynout_turn_<hash>_4(ptr numbers, ptr vals, ptr stream0, ..): all of a turn of a partition but its stores. Returns the masks of all groups, four bits for four steps, the
// first ones lowest. `vals` gets what each target would be given, in the order of memory, and then what the carried values end with, 8 bytes each.
json::Value emitPartitionSample(Module &K, const Function &Like, PreparedDynOut &S) {
  const std::string Id = S.Turn.substr(0, 24) + "_" + std::to_string(Four), Name = "pare_dynout_turn_" + Id;
  LLVMContext &C = K.getContext();
  SmallVector<Type *, 6> Types(2 + S.Streams.size(), PointerType::get(C, 0));
  Function *F = sample(K, &Like, Type::getInt64Ty(C), Types, Name);
  for (unsigned I = 0; I < F->arg_size(); ++I)
    F->addParamAttr(I, Attribute::NoAlias);
  IR Front(&F->getEntryBlock());
  Front.SetInsertPoint(Front.CreateUnreachable());
  json::Array Nums, Units;
  DenseMap<N, Value *> Got;
  std::function<Value *(N)> Number = [&](N X) -> Value * { // as in `emitDynOutSample`
    if (Value *V = Got.lookup(X))
      return V;
    auto It = S.Listed.find(X);
    if (X->isConst() || It == S.Listed.end())
      return Got[X] = Maker{Front, 0, Dialect::DynOut}(X, Number);
    Value *V = Front.CreateAlignedLoad(Front.getIntNTy(std::max(X->W, 8u)), field(Front, F->getArg(0), 8 * Nums.size()), Align(1));
    Nums.push_back(int64_t(It->second));
    return Got[X] = Front.CreateTrunc(V, Front.getIntNTy(X->W));
  };
  auto Pointer = [&](unsigned I) -> Value * { return F->getArg(2 + I); };
  BasicBlock *Body = BasicBlock::Create(C, "", F);
  IR B(Body);
  Pack Do{B, S, Number, Pointer};
  const TurnOf4 Turn(B, S, Do);
  uint64_t At = 0;
  for (auto [I, O] : enumerate(S.Targets)) {
    for (Value *V : Turn.Vals[I])
      B.CreateAlignedStore(V, field(B, F->getArg(1), At), Align(1), /*isVolatile=*/true), At += Four * O.Size;
    Units.push_back(emitFourSample(K, Like, O, S.Groups[O.Group].Reversed));
  }
  for (const Carried &X : S.Phis)
    if (X.Group >= 0) {
      Value *Now = Number(S.T.make(Op::Sym, X.Always.getBitWidth(), {}, {}, X.P));
      B.CreateAlignedStore(B.CreateZExt(Turn.next(B, X, Now), B.getInt64Ty()), field(B, F->getArg(1), At), Align(1)), At += 8;
    }
  Value *All = B.getInt64(0);
  unsigned Shift = 0;
  for (auto &G : Turn.Masks)
    for (Value *M : G)
      All = B.CreateOr(All, B.CreateShl(M, uint64_t(Shift))), Shift += Four;
  B.CreateRet(All);
  Instruction *End = F->getEntryBlock().getTerminator();
  Front.CreateBr(Body);
  End->eraseFromParent();
  return json::Object{{"name", Name}, {"lanes", int64_t(Four)}, {"numbers", std::move(Nums)}, {"units", std::move(Units)}, {"entrance", entrance(K, S, Four, "pare_enter_" + Id + "_dynout")}};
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

void look(SurveyFile &X, Function &F, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP) {
  X.Functions[F.getName().str()] = FP.own(F);
  const TargetFeatures &Has = TargetFeatures::of(F);
  if (!allowed(F) || !Has.has(Feat_AVX2 | Feat_POPCNT))
    return;
  auto &LI = FAM.getResult<LoopAnalysis>(F);
  auto &DT = FAM.getResult<DominatorTreeAnalysis>(F);
  auto &AA = FAM.getResult<AAManager>(F);
  DenseMap<const BasicBlock *, int64_t> Number;
  for (BasicBlock &B : F)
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
    LoopSite Site(F, *L, DT, LI, Has, &AA);
    json::Object O{{"function", F.getName()}, {"header", Number.lookup(L->getHeader())}, {"innermost", true}};
    if (DebugLoc D = L->getStartLoc())
      O["source"] = (Twine(D->getFilename()) + ":" + Twine(D->getLine())).str();
    const auto Known = understood(Site);
    if (!Known) {
      O["why"] = Site.Why;
      X.Loops.push_back(std::move(O));
      continue;
    }
    PreparedDynOut &S = *Known;
    if (!X.Turns.get(S.Turn)) { // many functions share a turn
      json::Array Ks;
      json::Object Is{{"text", S.Text}};
      if (S.How == Mode::Compact || S.How == Mode::Expand)
        for (unsigned W : {8u, 16u, 32u})
          Ks.push_back(emitDynOutSample(X.K, F, S, W));
      else if (S.How == Mode::Partition)
        Ks.push_back(emitPartitionSample(X.K, F, S));
      else if (S.How == Mode::Copy) {
        Ks.push_back(json::Object{{"name", emitCopySample(X.K, F, Copies::Loop)}, {"entrance", entrance(X.K, S, 1, "pare_enter_" + S.Turn.substr(0, 24) + "_1_dynout")}});
      } else
        for (bool Moves : {false, true})
          if (any_of(S.Blocks, [&](const MemTransferInst *B) { return isa<MemMoveInst>(B) == Moves; }))
            Ks.push_back(json::Object{{"name", emitCopySample(X.K, F, Moves ? Copies::Move : Copies::Apart)}});
      Is["blocks"] = std::move(Ks);
      X.Turns[S.Turn] = std::move(Is);
    }
    O["about"] = S.describe(Names, /*Keep=*/false), O["mode"] = ModeNames[int(S.How)];
    O["fresh"] = S.How == Mode::Compact && freshRoom(S, Site).has_value();
    O["turn"] = S.Turn, O["steps"] = int64_t(S.Steps), O["forks"] = int64_t(S.Forks);
    Mine.push_back({L->getHeader(), std::move(O)});
  }
  if (Mine.empty())
    return;
  SmallVector<BasicBlock *> Headers(make_first_range(Mine));
  auto Theirs = vectorized(F, Headers, FAM);
  for (auto &[H, O] : Mine) {
    O["vectorized"] = Theirs.contains(H);
    X.Loops.push_back(std::move(O));
  }
}

} // namespace

// -- what evis_vec.cpp and evis_plugin.cpp need of this file: they declare it for themselves, since evis_vec.h is frozen ----------------------

// <OutDir>/dynout/<id>.json and .ll, in the form of the other surveys of Engine A. They have a folder of their own because those who read the others would
// take these blocks for theirs. Changes nothing.
void surveyDynOut(Module &M, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, StringRef Hook, StringRef OutDir) {
  AnalysisCacheGuard Clean(M, FAM);
  SurveyFile X("evis-vec-dynout", M);
  for (Function *F : defined(M))
    look(X, *F, FAM, FP);
  X.write(Hook, OutDir, "dynout");
}

void surveyDynOutFunction(Function &F, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, StringRef Hook, StringRef OutDir) {
  if (F.isDeclaration())
    return;
  AnalysisCacheGuard Clean(F, FAM);
  SurveyFile X("evis-vec-dynout", *F.getParent());
  look(X, F, FAM, FP);
  X.write(Hook, OutDir, "dynout", &F);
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
  auto R = understood(S);
  if (!R)
    return nullptr;
  if (R->Turn != E.paramStr("turn_sha256"))
    return No("the turn is not the one that was proved");
  if (Want->getString("mode") != StringRef(ModeNames[int(R->How)]))
    return No("an entry for a loop of another kind");
  if (R->How != Mode::Blocks && !LoopGuard::canPeelLoop(S.L, S.Why)) // `Untouched`
    return nullptr;
  if (R->How == Mode::Copy || R->How == Mode::Blocks) {
    if (const Triple &TT = S.F.getParent()->getTargetTriple(); !TT.isOSBinFormatELF() || TT.isOSWindows()) // the kernels are functions of the System V convention in sections of ELF
      return No("not an ELF target");
    return R;
  }
  const int64_t W = E.paramInt("lanes");
  if (R->How == Mode::Partition) {
    if (W != int64_t(Four) || E.paramInt("width", W) != W)
      return No("no such number of lanes");
    return R;
  }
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
  else if (R->How == Mode::Partition)
    lowerPartition(*R, S, E.min());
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
