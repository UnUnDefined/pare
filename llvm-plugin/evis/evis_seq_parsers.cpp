// evis_seq_parsers.cpp - Engine B: parsers. The two rewrites of pare_x86_parsers.cpp for loops that read one byte per turn, on the shared core:
// seq_parser_run and seq_parser_bits. As everywhere in this engine no loop is replaced. A "fast forward" performs K turns at once and enters the
// untouched loop again with its phis moved on. Every way out of the loop and every odd turn stay with the original code.
//
// RUN. In one state of a parser most bytes do nothing but move on, or are copied to the output. The first 8 turns are copies in front of the loop,
// without a counter (LoopGuard::TurnGate). Behind them, if at least 16 turns are left, stands a gate in front of the next turn:
//   1. The dry run: the next turn again, the same loads in the same order, without its stores. Wherever it would leave the idle path the gate gives
//      up. So nothing is read that the loop would not have read, and tables that exist only at run time are asked about the state the parser is
//      really in. The stores it leaves out must not matter to any of its loads, and that has to be known now: the tests of step 5 come too late.
//   2. The state must stay what it is, and every counter tells how many turns are left before it matters.
//   3. The bytes that are idle in this state: a set known now, or built from the 256 entries of the loop's own table.
//   4. The scan. It finds K, the number of idle bytes from here on. It never asks a page that the loop would not touch.
//   5. If the loop copies: exactly K bytes, after a test that input and output do not overlap in a way that matters.
// One to four such ways through a loop share one gate. With "gate": "preheader" there are no copies: the gate is asked once, in front of the loop.
//
// BITS. A loop whose state is one to three bits, each of which moves by s' = (s & k(x)) ^ c(x), 64 bytes at a time with a carry-less product and one
// addition. See `bits` below.
//
// SEVERAL LOOPS IN ONE FUNCTION. A scan is about 150 bytes and wants six vector registers. A function that enters its loops once a word pays for
// that in every short word, even if it never gets to the gate. There the scan and the copy are functions of their own (`far`), called with
// preserve_most, and what stays in the function is a call.
//
// WHY IT MAY BE BELIEVED. A plan entry is only a hint. `Walk` executes one turn for each of the 256 bytes, `Model` derives from it what every turn of
// a run does, and anything not understood leaves the function alone.
#include "evis_seq.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/ConstantRange.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsX86.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <bitset>
#include <map>
#include <set>

using namespace llvm;

namespace evis::seq {
#include "evis_seq_kernels.inc"

// Between the files of this engine. There is no header for them, evis_seq.h is all that the others see.
namespace detail {
bool lowerParserBits(LoopSite &S);
void emitParserKernels(Module &M);
bool skips(StringRef Class, ArrayRef<std::string> T, unsigned B);    // evis_seq_lower.cpp
bool wellFormed(StringRef Class, ArrayRef<std::string> T);           // evis_seq_lower.cpp
} // namespace detail

namespace {

const ScanClass *classNamed(StringRef Name) {
  if (Name == kNib.Name)
    return &kNib;
  const ScanClass *C = find_if(kClasses, [&](const ScanClass &X) { return Name == X.Name; });
  return C == std::end(kClasses) ? nullptr : C;
}

// A parameter that is a list, as one text with commas. Old plans have it like this, evis.plan.v1 may have a list.
std::string listed(const LoweringEntry &E, StringRef Key) { return join(E.paramStrList(Key), ","); }

// -- one turn, for one value of the byte --------------------------------------------------------------------------

// What is known about a value: nothing, a linear form, that it is the bit P(A, B), or that all or any of some bits are set.
struct Know {
  enum { Nothing, Linear, Compare, All, Any } Kind = Nothing;
  Lin A{APInt(1, 0)}, B{APInt(1, 0)};
  CmpInst::Predicate P = CmpInst::ICMP_EQ;
  std::vector<Know> Of;

  static Know linear(Lin L) {
    Know K;
    K.Kind = Linear, K.A = std::move(L);
    return K;
  }
  static Know constant(APInt C) { return linear(Lin(std::move(C))); }
  static Know symbol(Value *V, unsigned W) {
    Lin L(APInt(W, 0));
    L.add(V, APInt(W, 1));
    return linear(std::move(L));
  }
  static Know compare(CmpInst::Predicate P, Lin A, Lin B) {
    Know K;
    K.Kind = Compare, K.P = P, K.A = std::move(A), K.B = std::move(B);
    return K;
  }
  bool isConst() const { return Kind == Linear && A.isConst(); }
  bool isTrue() const { return isConst() && A.C.isOne(); }
  bool isFalse() const { return isConst() && A.C.isZero(); }

  Know inverted() const {
    Know K = *this;
    if (Kind == Linear)
      K.A.C += 1; // one bit wide
    else if (Kind == Compare)
      K.P = CmpInst::getInversePredicate(P);
    else if (Kind != Nothing) {
      K.Kind = Kind == All ? Any : All;
      for (Know &X : K.Of)
        X = X.inverted();
    }
    return K;
  }

  static void text(const Lin &L, raw_ostream &OS) {
    OS << L.width() << ":";
    L.C.print(OS, false);
    SmallVector<std::pair<Value *, APInt>, 4> T(L.T.begin(), L.T.end());
    llvm::sort(T, [](auto &X, auto &Y) { return X.first < Y.first; });
    for (auto &[V, K] : T) {
      OS << "+" << static_cast<const void *>(V) << "*";
      K.print(OS, false);
    }
  }
  void text(raw_ostream &OS) const {
    OS << int(Kind) << "(";
    if (Kind == Linear || Kind == Compare)
      text(A, OS);
    if (Kind == Compare)
      OS << " " << int(P) << " ", text(B, OS);
    for (const Know &X : Of)
      X.text(OS);
    OS << ")";
  }
};

// Follows one turn with the byte that `Byte` loads set to X. Where neither the byte nor the end of the loop decides which way
// to go, `Take` says it: 0 and 1 for a condition, 0 for the default of a switch and i for its i-th case.
struct Walk {
  struct Read {
    LoadInst *I;
    Know At;
    bool ByByte;     // its address contains the byte
    unsigned Before; // the number of stores that precede it in the turn
    int From = -1;   // the one of them whose value it certainly reads
  };
  struct Write {
    StoreInst *I;
    Know At, What;
  };
  using State = SmallDenseMap<const Value *, APInt, 4>;

  static constexpr const char *Leaves = "leaves the loop";
  std::string Why;  // what was not understood. Then nothing else may be used
  unsigned More = 0; // the number of ways at the first fork that `Take` does not cover
  SmallVector<BasicBlock *, 8> Blocks;
  SmallVector<Instruction *, 32> Code;
  std::vector<Read> Reads;
  std::vector<Write> Writes;
  std::vector<Know> Needs;                             // hold in every idle turn
  SmallVector<std::pair<SelectInst *, bool>, 2> Picks; // and these conditions are like this
  std::vector<std::pair<PHINode *, Know>> Next;
  MapVector<Instruction *, std::vector<Know>> Opaque; // a value that is its own symbol -> what it is computed from

  const unsigned X;

  // With `Fold` the entries of constant tables are constants, without it they are values that the program has to look up. That
  // is the better view of a table of classes if the class is what the state decides about.
  // `State` gives header phis a value. Without `AA` two addresses are only apart if their distance is a number.
  Walk(const Loop &L, LoadInst *Byte, unsigned X, ArrayRef<int> Take, bool Fold, const DataLayout &DL, BatchAAResults *AA, const State *Given = nullptr)
      : X(X), L(L), Byte(Byte), Take(Take), Fold(Fold), DL(DL), AA(AA), Given(Given) {
    run();
  }

  // Is it known now that a store does not change what a load of the same turn reads?
  bool apart(const Write &S, const LoadInst &I, const Know &At) const {
    const TypeSize Stored = DL.getTypeStoreSize(S.I->getValueOperand()->getType()), Loaded = DL.getTypeStoreSize(I.getType());
    if (Stored.isScalable() || Loaded.isScalable())
      return false;
    if (S.At.Kind == Know::Linear && At.Kind == Know::Linear)
      if (Lin D = At.A.minus(S.At.A); D.isConst()) // in [size of the store, 2^64 - size of the load]
        return D.C.uge(Stored.getFixedValue()) && (-D.C).uge(Loaded.getFixedValue());
    if (!AA)
      return false;
    // Without the metadata of either: what it promises may be about one turn, or about a way that the dry run does not take.
    const MemoryLocation Read(I.getPointerOperand(), LocationSize::precise(Loaded));
    return !isModSet(AA->getModRefInfoMask(Read)) || AA->isNoAlias(MemoryLocation(S.I->getPointerOperand(), LocationSize::precise(Stored)), Read);
  }

  Know get(Value *V) const {
    unsigned W = widthOf(V->getType());
    if (!W || isa<UndefValue>(V)) // and poison
      return {};
    if (auto *C = dyn_cast<ConstantInt>(V))
      return Know::constant(C->getValue());
    if (isa<ConstantPointerNull>(V))
      return Know::constant(APInt(64, 0));
    if (auto *C = dyn_cast<Constant>(V)) {
      if (!V->getType()->isPointerTy())
        return {};
      APInt Off(64, 0);
      Value *Base = C->stripAndAccumulateConstantOffsets(DL, Off, /*AllowNonInbounds=*/true);
      if (!isa<GlobalVariable>(Base))
        return {};
      Know K = Know::symbol(Base, 64);
      K.A.C = Off;
      return K;
    }
    auto *I = dyn_cast<Instruction>(V);
    if (I && L.contains(I) && !(isa<PHINode>(I) && I->getParent() == L.getHeader())) {
      auto It = Known.find(V);
      return It == Known.end() ? Know() : It->second;
    }
    if (Given)
      if (auto It = Given->find(V); It != Given->end())
        return Know::constant(It->second);
    if (V->getType()->isPointerTy()) { // two places in one object, computed in front of the loop: the same base
      APInt Off(64, 0);
      Value *Base = V->stripAndAccumulateConstantOffsets(DL, Off, /*AllowNonInbounds=*/true);
      if (Base != V && Base->getType() == V->getType() && !isa<Constant>(Base)) {
        Know K = Know::symbol(Base, 64);
        K.A.C = Off;
        return K;
      }
    }
    return Know::symbol(V, W);
  }

  // Everything an idle turn does except for the way it takes and what it needs.
  std::string effects() const {
    std::string S;
    raw_string_ostream OS(S);
    for (auto &[P, K] : Next)
      OS << "n", K.text(OS);
    for (const Write &W : Writes) {
      OS << "w", W.At.text(OS);
      if (W.What.isConst() && W.What.A.width() == 8 && W.What.A.C == X)
        OS << "x";
      else
        W.What.text(OS);
    }
    return S;
  }
  std::string way() const {
    std::string S;
    raw_string_ostream OS(S);
    for (BasicBlock *B : Blocks)
      OS << static_cast<const void *>(B) << ",";
    for (const Know &K : Needs)
      OS << "?", K.text(OS);
    for (const Read &R : Reads) {
      OS << "r" << static_cast<const void *>(R.I);
      Know At = R.At;
      if (R.ByByte && At.Kind == Know::Linear)
        At.A.C -= X;
      At.text(OS);
    }
    for (auto &[I, Of] : Opaque) {
      OS << "o" << static_cast<const void *>(I);
      for (const Know &K : Of)
        K.text(OS);
    }
    return S;
  }

private:
  const Loop &L;
  LoadInst *Byte;
  ArrayRef<int> Take;
  bool Fold;
  const DataLayout &DL;
  BatchAAResults *AA;
  const State *Given;
  DenseMap<const Value *, Know> Known;
  SmallPtrSet<const Value *, 2> Born; // allocas that begin or end their life in the turn

  bool fail(const Twine &T) {
    if (Why.empty())
      Why = T.str();
    return false;
  }

  // Whether the byte takes part in an address.
  bool byByte(const Value *V, unsigned Depth = 0) const {
    if (V == Byte)
      return true;
    auto *I = dyn_cast<Instruction>(V);
    if (!I || Depth > 6 || !L.contains(I) || isa<PHINode, LoadInst>(I))
      return false;
    return any_of(I->operands(), [&](const Value *O) { return byByte(O, Depth + 1); });
  }

  std::optional<int> choose(unsigned Ways) {
    if (!Take.empty()) {
      int R = Take.front();
      Take = Take.drop_front();
      if (R >= 0 && unsigned(R) < Ways)
        return R;
      fail("no such way at a fork");
      return std::nullopt;
    }
    More = Ways;
    fail("a fork");
    return std::nullopt;
  }

  bool require(const Know &C, bool Is) {
    Know K = Is ? C : C.inverted();
    if (K.isConst())
      return K.isTrue() || fail("a condition that cannot hold");
    switch (K.Kind) {
    case Know::Linear: // one bit: it is 1
      Needs.push_back(Know::compare(CmpInst::ICMP_EQ, K.A, Lin(APInt(1, 1))));
      return true;
    case Know::Compare:
      Needs.push_back(K);
      return true;
    case Know::All:
      return all_of(K.Of, [&](const Know &X) { return require(X, true); });
    case Know::Any:
      return fail("a branch with more than one reason");
    case Know::Nothing:
      break;
    }
    return fail("a branch on something that is not known");
  }

  static Know join(decltype(Know::Kind) Kind, Know A, Know B) {
    if (A.Kind == Know::Nothing || B.Kind == Know::Nothing)
      return {};
    for (auto [X, Y] : {std::pair(&A, &B), std::pair(&B, &A)})
      if (X->isConst())
        return X->isTrue() == (Kind == Know::All) ? *Y : *X;
    Know K;
    K.Kind = Kind;
    for (Know *Y : {&A, &B})
      if (Y->Kind == Kind)
        K.Of.insert(K.Of.end(), Y->Of.begin(), Y->Of.end());
      else
        K.Of.push_back(*Y);
    return K;
  }

  Know compare(CmpInst::Predicate P, const Know &A, const Know &B) const {
    if (A.Kind != Know::Linear || B.Kind != Know::Linear)
      return {};
    if (A.isConst() && B.isConst())
      return Know::constant(APInt(1, ICmpInst::compare(A.A.C, B.A.C, P)));
    Lin D = A.A.minus(B.A);
    if (D.isConst() && ICmpInst::isEquality(P))
      return Know::constant(APInt(1, D.C.isZero() == (P == CmpInst::ICMP_EQ)));
    return Know::compare(P, A.A, B.A);
  }

  Know gep(GEPOperator &G) const {
    Know Base = get(G.getPointerOperand());
    SmallMapVector<Value *, APInt, 4> Var;
    APInt Off(64, 0);
    if (Base.Kind != Know::Linear || !G.collectOffset(DL, 64, Var, Off))
      return {};
    Base.A.C += Off;
    for (auto &[V, Scale] : Var) {
      Know X = get(V);
      if (X.Kind != Know::Linear || (X.A.width() != 64 && !X.isConst()))
        return {};
      Base.A.add(X.A.width() == 64 ? X.A : Lin(X.A.C.sextOrTrunc(64)), Scale);
    }
    return Base;
  }

  // A value that is a function of its operands but no linear form: a symbol of its own.
  Know opaque(Instruction &I) {
    std::vector<Know> Of;
    for (Value *V : I.operands())
      if (auto *F = dyn_cast<Function>(V); !F) {
        Of.push_back(get(V));
        if (Of.back().Kind == Know::Nothing)
          return {};
      }
    Opaque[&I] = std::move(Of);
    return Know::symbol(&I, widthOf(I.getType()));
  }

  Know eval(Instruction &I) {
    unsigned W = widthOf(I.getType());
    if (!W)
      return {};
    if (auto *G = dyn_cast<GEPOperator>(&I))
      return gep(*G);
    auto Op = [&](unsigned N) { return get(I.getOperand(N)); };
    if (auto *C = dyn_cast<ICmpInst>(&I)) {
      Know K = compare(C->getPredicate(), Op(0), Op(1));
      return K;
    }
    // With nothing but constants this is LLVM's own constant folder. Poison is not a constant.
    SmallVector<Constant *, 3> Ops;
    for (Value *V : I.operands()) {
      Know K = get(V);
      if (auto *C = dyn_cast<Function>(V))
        Ops.push_back(C);
      else if (K.isConst() && V->getType()->isIntegerTy())
        Ops.push_back(ConstantInt::get(V->getContext(), K.A.C));
      else
        break;
    }
    if (Ops.size() == I.getNumOperands()) {
      if (auto *C = dyn_cast_or_null<ConstantInt>(ConstantFoldInstOperands(&I, Ops, DL)))
        return Know::constant(C->getValue());
      return {};
    }
    switch (I.getOpcode()) {
    case Instruction::Or:
      if (W == 1)
        return join(Know::Any, Op(0), Op(1));
      if (!cast<PossiblyDisjointInst>(I).isDisjoint())
        return opaque(I);
      [[fallthrough]]; // without a common bit it is a sum
    case Instruction::Add:
    case Instruction::Sub: {
      Know A = Op(0), B = Op(1);
      if (A.Kind != Know::Linear || B.Kind != Know::Linear)
        return {};
      A.A.add(B.A, I.getOpcode() == Instruction::Sub ? APInt::getAllOnes(W) : APInt(W, 1));
      return A;
    }
    case Instruction::And:
      return W == 1 ? join(Know::All, Op(0), Op(1)) : opaque(I);
    case Instruction::Xor: {
      Know A = Op(0), B = Op(1);
      if (W == 1 && B.isConst())
        return B.isTrue() ? A.inverted() : A;
      return opaque(I);
    }
    case Instruction::Mul:
    case Instruction::Shl: {
      Know A = Op(0), B = Op(1);
      if (A.Kind != Know::Linear || !B.isConst() || (I.getOpcode() == Instruction::Shl && B.A.C.uge(W)))
        return opaque(I);
      Lin R(APInt(W, 0));
      R.add(A.A, I.getOpcode() == Instruction::Shl ? APInt(W, 1).shl(B.A.C) : B.A.C);
      return Know::linear(R);
    }
    case Instruction::Trunc: {
      Know A = Op(0);
      return A.Kind == Know::Linear ? Know::linear(A.A.trunc(W)) : Know();
    }
    case Instruction::PtrToInt:
      return W == 64 ? Op(0) : Know();
    case Instruction::Freeze: // of a value that is not poison it is the value; of poison it may be anything, so this too
      return Op(0);
    case Instruction::Select: {
      Know C = Op(0), A = Op(1), B = Op(2);
      if (C.isConst())
        return C.isTrue() ? A : B;
      if (W == 1 && B.isFalse())
        return join(Know::All, C, A);
      if (W == 1 && A.isTrue())
        return join(Know::Any, C, B);
      if (A.Kind == Know::Linear && B.Kind == Know::Linear && A.A == B.A)
        return A;
      if (C.Kind == Know::Nothing)
        return {};
      auto D = choose(2);
      if (!D || !require(C, *D))
        return {};
      Picks.push_back({cast<SelectInst>(&I), *D != 0});
      return *D ? A : B;
    }
    case Instruction::ZExt:
    case Instruction::SExt:
    case Instruction::LShr:
    case Instruction::AShr:
    case Instruction::UDiv:
    case Instruction::URem:
    case Instruction::Call: // `harmless`, and a function of its operands
      return opaque(I);
    default:
      return {};
    }
  }

  // A load that yields the same for the whole turn: the last store to the same address, a constant, or a symbol. No store in between may be one that
  // could go to this address as well. Then the load is a symbol of its own, and `Model::memory` decides whether that will do.
  Know load(Read &R) {
    LoadInst &I = *R.I;
    const Know &At = R.At;
    unsigned W = widthOf(I.getType());
    if (!W || At.Kind != Know::Linear)
      return {};
    for (unsigned J = Writes.size(); J-- > 0;) {
      const Write &S = Writes[J];
      if (S.At.Kind == Know::Linear && S.At.A == At.A) {
        if (S.I->getValueOperand()->getType() != I.getType())
          return {};
        R.From = int(J);
        return S.What;
      }
      if (!apart(S, I, At))
        break;
    }
    if (At.A.T.size() == 1 && At.A.T[0].second.isOne() && (Fold || !R.ByByte))
      if (auto *G = dyn_cast<GlobalVariable>(At.A.T[0].first); G && G->isConstant() && G->hasDefinitiveInitializer()) {
        if (auto *C = dyn_cast_or_null<ConstantInt>(ConstantFoldLoadFromConst(G->getInitializer(), I.getType(), At.A.C, DL)))
          return Know::constant(C->getValue());
        return {};
      }
    for (const Read &Q : Reads) // the same address again, and no store in between that could go there
      if (Q.I != &I && Q.I->getType() == I.getType() && Q.At.Kind == Know::Linear && Q.At.A == At.A && Q.I != Byte &&
          all_of(ArrayRef(Writes).drop_front(Q.Before), [&](const Write &S) { return apart(S, I, At); }))
        if (auto It = Known.find(Q.I); It != Known.end())
          return It->second;
    return Know::symbol(&I, W);
  }

  bool call(CallInst &C) {
    if (auto *I = dyn_cast<IntrinsicInst>(&C))
      switch (I->getIntrinsicID()) {
      case Intrinsic::lifetime_start:
      case Intrinsic::lifetime_end:
        Born.insert(getUnderlyingObject(I->getArgOperand(0)));
        return true;
      case Intrinsic::assume:
      case Intrinsic::experimental_noalias_scope_decl:
      case Intrinsic::donothing:
        return true;
      default:
        if (I->doesNotAccessMemory() && I->willReturn() && I->doesNotThrow() && !I->isConvergent()) {
          Known[I] = eval(*I);
          return true;
        }
      }
    return fail("a call");
  }

  bool run() {
    BasicBlock *H = L.getHeader(), *B = H, *From = nullptr;
    SmallPtrSet<BasicBlock *, 16> Seen;
    for (;;) {
      if (!Seen.insert(B).second)
        return fail("a turn passes a block twice");
      Blocks.push_back(B);
      for (Instruction &I : *B) {
        Code.push_back(&I);
        if (auto *P = dyn_cast<PHINode>(&I)) {
          if (B != H)
            Known[P] = get(P->getIncomingValueForBlock(From));
          continue;
        }
        if (I.isTerminator())
          break;
        if (auto *X = dyn_cast<LoadInst>(&I)) {
          if (!X->isSimple() || X->getPointerAddressSpace())
            return fail("a load that is atomic or volatile");
          Read R{X, get(X->getPointerOperand()), byByte(X->getPointerOperand()), unsigned(Writes.size())};
          Know V = X == Byte ? Know::constant(APInt(8, this->X)) : load(R);
          Reads.push_back(std::move(R));
          Known[X] = std::move(V);
        } else if (auto *X = dyn_cast<StoreInst>(&I)) {
          if (!X->isSimple() || X->getPointerAddressSpace())
            return fail("a store that is atomic or volatile");
          Writes.push_back({X, get(X->getPointerOperand()), get(X->getValueOperand())});
        } else if (auto *C = dyn_cast<CallInst>(&I)) {
          if (!call(*C))
            return false;
        } else if (I.mayReadOrWriteMemory() || I.mayThrow() || !I.willReturn())
          return fail("an instruction with side effects");
        else if (!I.getType()->isVoidTy()) {
          Known[&I] = eval(I);
          if (!Why.empty())
            return false;
        }
      }
      BasicBlock *To = nullptr;
      Instruction *T = B->getTerminator();
      if (auto *U = dyn_cast<UncondBrInst>(T))
        To = U->getSuccessor(0);
      else if (auto *C = dyn_cast<CondBrInst>(T)) {
        Know V = get(C->getCondition());
        BasicBlock *Yes = C->getSuccessor(0), *No = C->getSuccessor(1);
        bool Is;
        if (V.isConst())
          Is = V.isTrue();
        else if (V.Kind == Know::Nothing)
          return fail("a branch on something that is not known");
        else {
          if (L.contains(Yes) != L.contains(No))
            Is = L.contains(Yes);
          else if (auto D = choose(2))
            Is = *D != 0;
          else
            return false;
          if (!require(V, Is))
            return false;
        }
        To = Is ? Yes : No;
      } else if (auto *S = dyn_cast<SwitchInst>(T)) {
        Know V = get(S->getCondition());
        if (V.isConst())
          To = S->findCaseValue(ConstantInt::get(S->getContext(), V.A.C))->getCaseSuccessor();
        else if (V.Kind != Know::Linear || S->getNumCases() > 16)
          return fail("a branch on something that is not known");
        else {
          auto D = choose(S->getNumCases() + 1);
          if (!D)
            return false;
          int N = 0;
          for (auto &Case : S->cases())
            if (++N == *D || *D == 0) {
              if (!require(compare(*D ? CmpInst::ICMP_EQ : CmpInst::ICMP_NE, V, Know::constant(Case.getCaseValue()->getValue())), true))
                return false;
              if (*D)
                To = Case.getCaseSuccessor();
            }
          if (!*D)
            To = S->getDefaultDest();
        }
      } else
        return fail("an unusual end of a block");
      if (!L.contains(To))
        return fail(Leaves);
      From = B;
      if (To == H)
        break;
      B = To;
    }
    for (PHINode &P : H->phis())
      Next.push_back({&P, get(P.getIncomingValueForBlock(From))});
    if (any_of(Reads, [&](const Read &R) { return Born.count(getUnderlyingObject(R.I->getPointerOperand())); }) ||
        any_of(Writes, [&](const Write &R) { return Born.count(getUnderlyingObject(R.I->getPointerOperand())); }))
      return fail("memory that lives for a part of the turn");
    return true;
  }
};

// -- what all turns of a run have in common -----------------------------------------------------------------------

struct Model;
SmallPtrSet<Instruction *, 32> needed(const Walk &W, const Model &M, const Loop &L);

// Derived from the turn of one byte. It holds for every byte whose turn has the same `effects`, and if `Dry` the same `way`.
struct Model {
  struct Pair { // memory that must not overlap, to be tested by the program
    Lin A, B;
    uint64_t SizeA, SizeB; // 0: as many bytes as are skipped
    bool Forward;          // B is read at the pace at which A is written: 0 or at least K bytes ahead is enough
  };

  const Walk &W;
  Loop &L;
  std::string Why;
  Steps Moves;                                // every header phi
  std::vector<std::pair<Know, Value *>> Held; // a value of the dry run that must be equal to this symbol, so that it stays
  std::vector<Bound> Bounds;
  std::vector<const Walk::Read *> Tables; // indexed by the byte: they must give all bytes of the run the same value
  std::vector<const Walk::Write *> Cells; // the last store to each address that stays the same
  const Walk::Write *Out = nullptr;       // the store that copies
  const Walk::Read *In = nullptr;
  std::vector<Pair> Apart;
  bool Dry = false;

  Model(const Walk &W, Loop &L, LoadInst *Byte, BatchAAResults &AA, const DataLayout &DL) : W(W), L(L), Byte(Byte), AA(AA), DL(DL) { build(); }

  // How much a form changes per turn. Nothing if that is not the same every turn.
  std::optional<APInt> step(const Lin &X) {
    APInt R(X.width(), 0);
    for (auto &[V, K] : X.T) {
      auto S = symbol(V);
      if (!S || S->getBitWidth() < X.width())
        return std::nullopt;
      R += S->zextOrTrunc(X.width()) * K;
    }
    return R;
  }

  bool isUsed(const Value *V) const { return Used.count(V); }

private:
  LoadInst *Byte;
  BatchAAResults &AA;
  const DataLayout &DL;
  DenseMap<Value *, std::optional<APInt>> Step;
  DenseSet<const Value *> Used;

  bool fail(const Twine &T) {
    if (Why.empty())
      Why = T.str();
    return false;
  }

  bool still(const Know &K) {
    auto Zero = [&](const Lin &X) {
      auto S = step(X);
      return S && S->isZero();
    };
    switch (K.Kind) {
    case Know::Nothing:
      return false;
    case Know::Linear:
      return Zero(K.A);
    case Know::Compare:
      return Zero(K.A) && Zero(K.B);
    default:
      return all_of(K.Of, [&](const Know &X) { return still(X); });
    }
  }

  std::optional<APInt> symbol(Value *V) {
    unsigned W0 = widthOf(V->getType());
    auto *I = dyn_cast<Instruction>(V);
    if (!I || !L.contains(I))
      return APInt(W0, 0);
    if (auto It = Step.find(V); It != Step.end())
      return It->second;
    Step[V] = std::nullopt; // while it is computed, and for good if it is not understood
    std::optional<APInt> R;
    if (auto *X = dyn_cast<LoadInst>(I)) {
      auto Read = find_if(W.Reads, [&](const Walk::Read &R) { return R.I == X; });
      if (Read == W.Reads.end() || Read->At.Kind != Know::Linear)
        return std::nullopt;
      Lin At = Read->At.A;
      auto Walks = step(At);
      if (!Walks || !Walks->isZero())
        return std::nullopt;
      R = APInt(W0, 0);
      if (!Read->ByByte)
        for (const Walk::Write &S : W.Writes)
          if (S.At.Kind == Know::Linear && S.At.A == At) { // the last one counts
            R = std::nullopt;
            if (S.What.Kind != Know::Linear)
              continue;
            Lin D = S.What.A;
            if (D.width() != W0)
              continue;
            D.add(V, APInt::getAllOnes(W0));
            if (D.isConst())
              R = D.C;
            else if (auto Still = step(S.What.A); Still && Still->isZero())
              R = *Still, Held.push_back({S.What, V});
          }
    } else if (auto It = W.Opaque.find(I); It != W.Opaque.end()) {
      if (all_of(It->second, [&](const Know &K) { return still(K); }))
        R = APInt(W0, 0);
    }
    return Step[V] = R;
  }

  void use(const Lin &X) {
    for (auto &[V, K] : X.T) {
      auto *I = dyn_cast<Instruction>(V);
      if (!I || !L.contains(I) || !Used.insert(V).second || isa<PHINode>(I))
        continue;
      Dry = true;
      if (auto It = W.Opaque.find(I); It != W.Opaque.end())
        for (const Know &K : It->second)
          use(K);
      for (const Walk::Read &R : W.Reads)
        if (R.I == I)
          use(R.At);
    }
  }
  void use(const Know &K) {
    if (K.Kind == Know::Linear || K.Kind == Know::Compare)
      use(K.A);
    if (K.Kind == Know::Compare)
      use(K.B);
    for (const Know &X : K.Of)
      use(X);
  }

  std::optional<Bound> bound(const Know &K) {
    return Bound::of(Exit{CmpInst::getInversePredicate(K.P), K.A, K.B}, [&](const Lin &X) { return step(X); });
  }

  struct Area {
    Lin At;
    uint64_t Size; // 0: one byte per turn
    Value *Pointer;
  };

  // Known now, for any two turns of the run.
  bool apart(const Area &X, const Area &Y) {
    if (AA.isNoAlias(MemoryLocation::getBeforeOrAfter(X.Pointer), MemoryLocation::getBeforeOrAfter(Y.Pointer)))
      return true;
    if (!X.Size || !Y.Size)
      return false;
    Lin D = Y.At.minus(X.At); // must lie in [size of X, 2^64 - size of Y]
    ConstantRange R(D.C);
    for (auto &[V, K] : D.T) {
      if (V->getType()->isPointerTy())
        return false;
      ConstantRange One = ConstantRange::fromKnownBits(computeKnownBits(V, DL), /*IsSigned=*/false);
      if (One.getBitWidth() != 64)
        return false;
      R = R.add(One.multiply(ConstantRange(K)));
    }
    return ConstantRange(APInt(64, X.Size), APInt(64, 0) - Y.Size + 1).contains(R);
  }

  bool build() {
    for (auto &[P, K] : W.Next) {
      unsigned N = widthOf(P->getType());
      if (!N || K.Kind != Know::Linear)
        return fail("a value changes in a way that is not known");
      Lin D = K.A;
      D.add(P, APInt::getAllOnes(N));
      Step[P] = D.isConst() ? D.C : APInt(N, 0);
      Moves.set(P, *Step[P]);
      if (!D.isConst())
        Held.push_back({K, P});
    }
    for (size_t I = 0; I < Held.size(); ++I) // `step` may add to the list
      if (!still(Know(Held[I].first)))
        return fail("a value is neither a counter nor stays what it is");

    for (const Walk::Read &R : W.Reads)
      if (R.I == Byte)
        In = &R;
    if (!In || !isPlace(In->At))
      return fail("the address of the byte is not known");
    if (auto S = step(In->At.A); !S || !S->isOne())
      return fail("the loop does not walk forward byte by byte");
    use(In->At);

    for (const Know &K : W.Needs) {
      auto B = bound(K);
      if (!B)
        return fail("a condition that ends the run in a turn that cannot be computed");
      use(K);
      if (none_of(Bounds, [&](const Bound &X) { return X.E == B->E; }))
        Bounds.push_back(*B);
    }
    Dry |= !W.Picks.empty();
    for (auto &[P, K] : W.Next)
      use(K);

    for (const Walk::Write &S : W.Writes) {
      auto By = isPlace(S.At) ? step(S.At.A) : std::nullopt;
      Type *T = S.I->getValueOperand()->getType();
      if (!By)
        return fail("a store to an address that is not known");
      use(S.At);
      if (By->isZero()) {
        if (!widthOf(T) || widthOf(T) % 8 || S.What.Kind != Know::Linear || !step(S.What.A))
          return fail("a store of a value that is not known");
        use(S.What);
        erase_if(Cells, [&](const Walk::Write *X) { return X->At.A == S.At.A; });
        Cells.push_back(&S);
      } else if (By->isOne() && T->isIntegerTy(8) && S.What.isConst()) {
        if (Out)
          return fail("two stores that move");
        Out = &S;
      } else
        return fail("a store that is no copy of the byte");
    }

    for (const Walk::Read &R : W.Reads)
      if (Used.count(R.I) && R.ByByte) {
        if (!R.I->getType()->isIntegerTy(8))
          return fail("a table with entries of more than one byte");
        Tables.push_back(&R);
      }
    return memory();
  }

public:
  static bool isPlace(const Know &K) { return K.Kind == Know::Linear && LinearEmitter::isAddress(K.A); }

private:
  uint64_t sizeOf(Type *T) const { return DL.getTypeStoreSize(T).getFixedValue(); }

  bool memory() {
    auto Of = [&](const Walk::Read &R) -> Area {
      if (&R == In)
        return {R.At.A, 0, R.I->getPointerOperand()};
      Lin At = R.At.A;
      if (R.ByByte)
        At.C -= W.X;
      return {At, R.ByByte ? 256 : sizeOf(R.I->getType()), R.I->getPointerOperand()};
    };
    std::vector<Area> Stores;
    for (const Walk::Write &S : W.Writes)
      Stores.push_back({S.At.A, &S == Out ? 0 : sizeOf(S.I->getValueOperand()->getType()), S.I->getPointerOperand()});
    // The loads of the dry run. It does more than those whose value matters: it also asks conditions of which the answer is known.
    SmallPtrSet<Instruction *, 32> Need;
    if (Dry && !Stores.empty())
      Need = needed(W, *this, L);

    for (unsigned I = 0; I < Stores.size(); ++I) {
      for (unsigned J = 0; J < I; ++J) {
        if (Stores[I].At == Stores[J].At) {
          if (Stores[I].Size != Stores[J].Size)
            return fail("two stores of different sizes to one address");
          continue;
        }
        if (!apart(Stores[I], Stores[J]))
          Apart.push_back({Stores[I].At, Stores[J].At, Stores[I].Size, Stores[J].Size, false});
      }
      for (const Walk::Read &R : W.Reads) {
        if (&R != In && !Used.count(R.I)) { // nobody looks at it, but with another value the dry run may go to a place that the loop never sees
          if (I < R.Before && R.From < 0 && Need.count(R.I) && !W.apart(W.Writes[I], *R.I, R.At))
            return fail("a load that may see a store of the same turn");
          continue;
        }
        Area A = Of(R);
        if (I >= R.Before && A.At == Stores[I].At && A.Size == Stores[I].Size && A.Size)
          continue; // `symbol` has passed the value on to the next turn. In the same turn `Walk` does, and then nobody looks at the load
        if (apart(Stores[I], A))
          continue;
        if (I < R.Before && &R != In) // the dry run leaves the store out, and what it reads decides where it reads next
          return fail("a load that may see a store of the same turn");
        if (I < R.Before)
          return fail("the byte may be one that the same turn has written");
        Apart.push_back({Stores[I].At, A.At, Stores[I].Size, A.Size, &R == In && Stores[I].Size == 0});
      }
    }
    return true;
  }
};

// -- RUN ----------------------------------------------------------------------------------------------------------

using Bytes = std::bitset<256>;
using IR = IRBuilder<>;

bool skipsByte(StringRef Class, ArrayRef<std::string> T, unsigned B) {
  if (Class == kNib.Name)
    return (B < 128 ? uint8_t(T[0][B & 15]) : 0) != B;
  return detail::skips(Class, T, B);
}

Value *x86(IR &B, Intrinsic::ID I, ArrayRef<Value *> Args) { return B.CreateIntrinsic(I, {}, Args); }

// The rows of class `full` for "not idle", where idle is: the entry of the table is `Want`, and `Never` does not have the byte.
// A row has one bit per high half for each low half; the first row is for bytes below 0x80. Both are in both lanes.
std::pair<Value *, Value *> rows(IR &B, Value *Table, Value *Want, const Bytes &Never) {
  auto *V32 = FixedVectorType::get(B.getInt8Ty(), 32);
  Value *All = B.CreateVectorSplat(32, Want), *Row[2];
  SmallVector<int, 32> Swap;
  for (int I = 0; I < 32; ++I)
    Swap.push_back(I ^ 16);
  for (unsigned Half = 0; Half < 2; ++Half) {
    Value *Sum = nullptr;
    for (unsigned J = 0; J < 4; ++J) {
      Value *Entries = B.CreateAlignedLoad(V32, B.CreateConstGEP1_64(B.getInt8Ty(), Table, 128 * Half + 32 * J), Align(1));
      SmallVector<uint8_t, 32> Bit;
      for (unsigned I = 0; I < 32; ++I)
        Bit.push_back(uint8_t(1 << (2 * J + (I >= 16))));
      Value *Stop = B.CreateAnd(B.CreateSExt(B.CreateICmpNE(Entries, All), V32), ConstantDataVector::get(B.getContext(), Bit));
      Sum = Sum ? B.CreateOr(Sum, Stop) : Stop;
    }
    Sum = B.CreateOr(Sum, B.CreateShuffleVector(Sum, Swap));
    SmallVector<uint8_t, 32> Fixed(32, 0);
    for (unsigned I = 0; I < 128; ++I)
      if (Never[128 * Half + I])
        Fixed[I & 15] |= uint8_t(1 << (I >> 4)), Fixed[16 + (I & 15)] |= uint8_t(1 << (I >> 4));
    Row[Half] = B.CreateOr(Sum, ConstantDataVector::get(B.getContext(), Fixed)); // folds away for zeros
  }
  return {Row[0], Row[1]};
}

CallInst *assembly(IR &B, StringRef Text, Type *Result, ArrayRef<Value *> Args, StringRef Constraints) {
  SmallVector<Type *, 8> Types;
  for (Value *V : Args)
    Types.push_back(V->getType());
  auto *T = FunctionType::get(Result, Types, false);
  // Marked as touching memory, so that nothing moves across it.
  CallInst *C = B.CreateCall(T, InlineAsm::get(T, Text, (Constraints + ",~{memory},~{dirflag},~{fpsr},~{flags}").str(), /*hasSideEffects=*/true, false, InlineAsm::AD_Intel), Args);
  C->setDoesNotThrow();
  C->addFnAttr(Attribute::WillReturn);
  return C;
}

// A vector register that a scan wants to hold something, from ymm3 on. Row: the 16 bytes that both lanes have, if they are known now.
struct Register {
  Value *V;
  std::string Row;
};

std::string scanText(const ScanClass &C) {
  std::string Text = kRun;
  for (size_t At; (At = Text.find("@CLASS@")) != std::string::npos;)
    Text.replace(At, 7, C.Text);
  return Text;
}

// The proved texts as functions of their own, for functions with several loops. Around them is only what the call needs: tables that are known now
// come from behind the code, others in ymm0 and up, and all general registers but the result are given back, as preserve_most asks for. It asks
// for no vector register, and the caller expects clean upper halves.
CallInst *callFar(IR &B, StringRef Name, const std::string &Body, Type *Result, ArrayRef<Value *> Args) {
  SmallVector<Type *, 4> Types;
  for (Value *V : Args)
    Types.push_back(V->getType());
  Module &M = *B.GetInsertBlock()->getModule();
  // Nothing is said about memory, so that nothing moves across the call: the scan reads whole blocks, more than the loop would.
  Function *K = emitAsmKernelFunction(M, (Name + "_" + sha256Hex(Body).substr(0, 16)).str(), Body, FunctionType::get(Result, Types, false));
  K->setCallingConv(CallingConv::PreserveMost);
  CallInst *C = B.CreateCall(K, Args);
  C->setCallingConv(CallingConv::PreserveMost);
  C->setDoesNotThrow();
  C->addFnAttr(Attribute::WillReturn);
  return C;
}

std::string farScanBody(const ScanClass &C, ArrayRef<Register> Tables) {
  std::string Before = "\n    push rcx\n    push rdx\n", Behind;
  unsigned Passed = 0;
  for (unsigned I = 0; I < Tables.size(); ++I) {
    const std::string To = "ymm" + std::to_string(3 + I), &Row = Tables[I].Row;
    if (Row.empty()) {
      Before += "    vmovdqa " + To + ", ymm" + std::to_string(Passed++) + "\n"; // goes up, so none is lost: there are at most three
      continue;
    }
    Before += "    vbroadcasti128 " + To + ", xmmword ptr [rip + .Lrow" + std::to_string(I) + "]\n";
    Behind += ".Lrow" + std::to_string(I) + ":\n    .byte ";
    for (unsigned J = 0; J < 16; ++J)
      Behind += (J ? "," : "") + std::to_string(uint8_t(Row[J]));
    Behind += "\n";
  }
  return Before + scanText(C) + "    pop rdx\n    pop rcx\n    vzeroupper\n    ret\n" + (Behind.empty() ? "" : "    .p2align 4\n" + Behind);
}

Value *farStop(IR &B, const ScanClass &C, ArrayRef<Register> Tables, Value *From, Value *Turns) {
  SmallVector<Value *, 4> Args{From, Turns};
  for (const Register &R : Tables)
    if (R.Row.empty())
      Args.push_back(R.V);
  return callFar(B, std::string("evis_seq_run_") + C.Name, farScanBody(C, Tables), B.getInt64Ty(), Args);
}

std::string farCopyBody() { return std::string("\n    push rax\n    push rcx") + kParserCopy + "    pop rcx\n    pop rax\n    vzeroupper\n    ret\n"; }

void farCopy(IR &B, Value *To, Value *From, Value *Count) { callFar(B, "evis_seq_copy", farCopyBody(), B.getVoidTy(), {To, From, Count}); }

// Whether the kernels of a loop in this function stand somewhere else. Asked before anything is changed.
bool keepsKernelsFar(const Function &F, const LoopInfo &LI) {
  unsigned Loops = 0;
  for (const Loop *L : LI)
    Loops += unsigned(L->getLoopsInPreorder().size());
  return Loops > 1 && F.getParent()->getTargetTriple().isOSBinFormatELF();
}

// Moves blocks behind a gate into a function of their own that is seldom called. Whoever runs through the function around it on a short input should not pay for
// the vector registers, tables and saved registers of a kernel that it never reaches. `Blocks` are entered at the first one only and left for one
// block only. If LLVM cannot do it they stay where they are, and are as right there.
void moveOut(Function &F, ArrayRef<BasicBlock *> Blocks, StringRef Suffix, StringRef By) {
  DominatorTree Tree(F); // the one of the caller is about the function as it was
  OutlineOptions O;
  O.Suffix = Suffix;
  O.PreserveMost = true; // the Outliner looks whether a vector register is needed behind the call
  O.ColdStub = true;
  const OutlineResult R = Outliner::extractRegion(F, Blocks, Tree, O);
  if (verifyFunction(F, &errs()) || (R.Fn && verifyFunction(*R.Fn, &errs())))
    report_fatal_error("evis: broken IR in " + F.getName() + " after moving out " + By + (R.Fn ? "" : ", which failed: " + R.Why));
}

// k: the first k <= Turns bytes at From are idle.
Value *findStop(IR &B, const ScanClass &C, ArrayRef<Register> Tables, Value *From, Value *Turns, bool Far) {
  if (Far)
    return farStop(B, C, Tables, From, Turns);
  std::string Text = scanText(C), Constraints = "={rax},{rdi},{rsi}";
  SmallVector<Value *, 8> Args{From, Turns};
  for (unsigned I = 0; I < Tables.size(); ++I) {
    Args.push_back(Tables[I].V);
    Constraints += ",{ymm" + std::to_string(3 + I) + "}";
  }
  return assembly(B, Text, B.getInt64Ty(), Args, Constraints + ",~{rcx},~{rdx}," + C.Clobber);
}

void copyBytes(IR &B, Value *To, Value *From, Value *Count, bool Far) {
  if (Far)
    farCopy(B, To, From, Count);
  else
    assembly(B, kParserCopy, B.getVoidTy(), {To, From, Count}, "{rdi},{rsi},{rdx},~{rax},~{rcx},~{ymm0},~{ymm1}");
}

Constant *lanes(IR &B, StringRef Row) {
  SmallVector<uint8_t, 32> V;
  for (unsigned I = 0; I < 32; ++I)
    V.push_back(uint8_t(Row[I & 15]));
  return ConstantDataVector::get(B.getContext(), V);
}

std::optional<SmallVector<int, 4>> numbers(StringRef S) {
  SmallVector<int, 4> R;
  SmallVector<StringRef, 4> Parts;
  if (!S.empty())
    S.split(Parts, ',');
  for (StringRef P : Parts) {
    int N;
    if (P.getAsInteger(10, N))
      return std::nullopt;
    R.push_back(N);
  }
  return R;
}

// The instructions of a turn that its way and its results depend on.
SmallPtrSet<Instruction *, 32> needed(const Walk &W, const Model &M, const Loop &L) {
  SmallPtrSet<Instruction *, 32> Need;
  SmallVector<Value *, 16> Todo;
  DenseMap<BasicBlock *, BasicBlock *> Before;
  for (unsigned I = 0; I < W.Blocks.size(); ++I) {
    if (I)
      Before[W.Blocks[I]] = W.Blocks[I - 1];
    Instruction *T = W.Blocks[I]->getTerminator();
    if (auto *C = dyn_cast<CondBrInst>(T))
      Todo.push_back(C->getCondition());
    else if (auto *S = dyn_cast<SwitchInst>(T))
      Todo.push_back(S->getCondition());
  }
  for (auto &[S, Is] : W.Picks)
    Todo.push_back(S->getCondition());
  for (Instruction *I : W.Code)
    if (M.isUsed(I))
      Todo.push_back(I);
  while (!Todo.empty()) {
    auto *I = dyn_cast<Instruction>(Todo.pop_back_val());
    if (!I || !L.contains(I) || !Need.insert(I).second)
      continue;
    if (auto *P = dyn_cast<PHINode>(I)) {
      if (P->getParent() != L.getHeader())
        Todo.push_back(P->getIncomingValueForBlock(Before.lookup(P->getParent())));
      continue;
    }
    if (auto R = find_if(W.Reads, [&](const Walk::Read &R) { return R.I == I; }); R != W.Reads.end() && R->From >= 0)
      Todo.push_back(W.Writes[size_t(R->From)].I->getValueOperand()); // in place of the load
    else
      append_range(Todo, I->operands());
  }
  return Need;
}

// The next turn along the way of `W`, without its stores. `B` stands in an open block and ends in one that is reached only if
// the turn goes that way. `Map` gets the values. Every load is one that the loop itself would do next.
void dryRun(IR &B, const Walk &W, const SmallPtrSetImpl<Instruction *> &Need, BasicBlock *Header, BasicBlock *No, DenseMap<Value *, Value *> &Map) {
  auto Now = [&](Value *V) {
    auto It = Map.find(V);
    return It == Map.end() ? V : It->second;
  };
  Function *F = B.GetInsertBlock()->getParent();
  for (unsigned N = 0; N < W.Blocks.size(); ++N) {
    BasicBlock *Old = W.Blocks[N], *From = !N ? nullptr : W.Blocks[N - 1], *To = N + 1 < W.Blocks.size() ? W.Blocks[N + 1] : Header;
    if (Old != Header) {
      SmallVector<std::pair<PHINode *, Value *>, 4> Values;
      for (PHINode &P : Old->phis())
        if (Need.count(&P))
          Values.push_back({&P, Now(P.getIncomingValueForBlock(From))});
      for (auto &[P, V] : Values)
        Map[P] = V;
    }
    for (Instruction &I : *Old) {
      if (isa<PHINode>(I) || I.isTerminator() || !Need.count(&I))
        continue;
      if (auto *X = dyn_cast<LoadInst>(&I)) {
        if (auto R = find_if(W.Reads, [&](const Walk::Read &R) { return R.I == X; }); R != W.Reads.end() && R->From >= 0) {
          Value *Passed = Now(W.Writes[size_t(R->From)].I->getValueOperand());
          Map[X] = Passed;
          continue;
        }
      }
      Instruction *C = I.clone();
      for (Use &U : C->operands())
        U.set(Now(U.get()));
      C->setAAMetadata(AAMDNodes()); // promises about one turn of the loop
      B.Insert(C);
      Map[&I] = C;
    }
    Instruction *T = Old->getTerminator();
    if (isa<UncondBrInst>(T))
      continue;
    BasicBlock *Next = BasicBlock::Create(B.getContext(), "evis.dry", F, No);
    Instruction *C = T->clone();
    for (Use &U : C->operands())
      if (!isa<BasicBlock>(U.get()))
        U.set(Now(U.get()));
    for (unsigned I = 0; I < C->getNumSuccessors(); ++I)
      C->setSuccessor(I, T->getSuccessor(I) == To ? Next : No);
    C->setMetadata(LLVMContext::MD_loop, nullptr);
    C->setMetadata(LLVMContext::MD_prof, nullptr);
    B.Insert(C);
    B.SetInsertPoint(Next);
  }
}

// The number of turns in front of the gate that are copies: as many as the plan says, or none if the loop cannot be copied so
// often. Asked before anything is changed.
constexpr unsigned kLongest = 96, kMostCopies = 32; // LLVM instructions in one turn, turns
unsigned copies(const Loop &L, int64_t Peel) {
  unsigned Size = 0;
  for (const BasicBlock *X : L.blocks())
    Size += X->size();
  std::string Why;
  return Size <= kLongest && LoopGuard::canPeelLoop(L, Why) ? unsigned(std::clamp<int64_t>(Peel, 0, kMostCopies)) : 0;
}
// Without copies more turns must be left before anything is asked, for the question comes in front of every short input.
int64_t fewest(const LoweringEntry &E, unsigned Peel) { return Peel ? E.min() : std::max<int64_t>(E.min(), E.paramInt("alone", 48)); }

// "gate": "turn", which is also what no word means, or "preheader".
std::optional<bool> inPreheader(const LoweringEntry &E) {
  const std::string Gate = E.paramStr("gate", "turn");
  return Gate == "preheader" ? std::optional<bool>(true) : Gate == "turn" ? std::optional<bool>(false) : std::nullopt;
}

// One entry of the plan, checked: a way through the turn, the bytes that are idle on it, and what such a turn does.
struct Variant {
  struct Table {
    Lin Base, Offset;
    uint64_t Last; // the largest offset at which 256 bytes are there
    LoadInst *I;
  };
  const LoweringEntry &E;
  int64_t Long;
  bool ByTable = false;
  const ScanClass *Class = nullptr;
  SmallVector<std::string, 6> Rows;
  Bytes Idle;
  SmallVector<int, 4> Take;
  std::unique_ptr<Walk> W;
  std::unique_ptr<Model> M;
  std::vector<Table> Tables;
  SmallPtrSet<Instruction *, 32> Need;

  explicit Variant(const LoweringEntry &E) : E(E), Long(E.paramInt("long", 16)) {}
  bool prepare(Site &S, LoadInst *Byte, AAResults &Aliases);
  // Out: where a run ends that is not to go on to the loop by itself. Then the number of its turns is returned, else null.
  Value *emit(LoopGuard::TurnGate &G, BasicBlock *Fast, BasicBlock *No, BasicBlock *Header, bool Far, BasicBlock *Out);
  BasicBlock *End = nullptr; // the last block of emit()
  Value *enough(LoopGuard::TurnGate &G, const Loop &L);
  int64_t Fewest = 1; // turns that must be left
  bool GoesOn = false; // the loop may take another turn behind a run. A search does not: there is no second run to come back for
};

bool Variant::prepare(Site &S, LoadInst *Byte, AAResults &Aliases) {
  Function &F = S.F;
  Loop &L = S.L;
  const DataLayout &DL = F.getDataLayout();
  if (!S.Features.has(Feat_AVX2 | Feat_BMI | Feat_BMI2))
    return S.fail("the function is not compiled for AVX2 and BMI2");
  if (!Byte || !L.contains(Byte) || !Byte->getType()->isIntegerTy(8) || Byte->getPointerAddressSpace())
    return S.fail("there is no load of one byte where the plan says");
  auto Ways = numbers(listed(E, "ways"));
  if (!Ways)
    return S.fail("the ways are no numbers");
  Take = *Ways;
  const bool Fold = E.paramBool("fold", true);
  if (!inPreheader(E))
    return S.fail("no such place for a gate");
  if (Long < 1 || Long > 1 << 20)
    return S.fail("a length that makes no sense");

  // The bytes that the kernel will skip, whatever the plan calls them.
  const std::string Named = E.paramStr("class"), Asked = E.paramStr("set"), Hex16 = listed(E, "tables");
  ByTable = Named == "rows";
  Class = classNamed(ByTable ? "full" : Named);
  if (!Class)
    return S.fail("no such class of bytes");
  if (ByTable) {
    std::string Set;
    if (Asked.size() != 64 || !tryGetFromHex(Asked, Set))
      return S.fail("a set that is not 256 bits");
    for (unsigned B = 0; B < 256; ++B)
      Idle[B] = uint8_t(Set[B / 8]) >> (B % 8) & 1;
  } else {
    SmallVector<StringRef, 6> Hex;
    if (!Hex16.empty())
      StringRef(Hex16).split(Hex, ',');
    for (StringRef X : Hex) {
      std::string Row;
      if (X.size() != 32 || !tryGetFromHex(X, Row))
        return S.fail("a table that is not 16 bytes");
      Rows.push_back(Row);
    }
    if (Rows.size() != Class->Tables || (Class != &kNib && !detail::wellFormed(Class->Name, Rows)))
      return S.fail("the tables do not fit the class");
    for (unsigned B = 0; B < 256; ++B)
      Idle[B] = skipsByte(Class->Name, Rows, B);
  }
  if (Idle.none())
    return S.fail("no byte is idle");

  unsigned First = 0;
  while (!Idle[First])
    ++First;
  BatchAAResults AA(Aliases);
  AA.enableCrossIterationMode();
  W = std::make_unique<Walk>(L, Byte, First, Take, Fold, DL, &AA);
  if (!W->Why.empty())
    return S.fail("byte " + Twine(First) + ": " + W->Why);
  M = std::make_unique<Model>(*W, L, Byte, AA, DL);
  if (!M->Why.empty())
    return S.fail(M->Why);
  std::string Effects = W->effects(), Way = W->way();
  for (unsigned B = First + 1; B < 256; ++B)
    if (Idle[B]) {
      Walk V(L, Byte, B, Take, Fold, DL, &AA);
      if (!V.Why.empty())
        return S.fail("byte " + Twine(B) + ": " + V.Why);
      if (V.effects() != Effects)
        return S.fail("byte " + Twine(B) + " does something else");
      if (V.way() == Way)
        continue;
      Model N(V, L, Byte, AA, DL);
      if (M->Dry || N.Dry || !N.Why.empty() || !M->Apart.empty() || !N.Apart.empty())
        return S.fail("byte " + Twine(B) + " goes another way");
      for (const Bound &X : N.Bounds)
        if (none_of(M->Bounds, [&](const Bound &Y) { return X.E == Y.E; }))
          M->Bounds.push_back(X);
    }
  GoesOn = ByTable;
  for (unsigned B = 0; B < 256 && !GoesOn; ++B)
    GoesOn = !Idle[B] && Walk(L, Byte, B, Take, Fold, DL, &AA).Why != Walk::Leaves;
  if (M->Tables.empty() == ByTable)
    return S.fail(ByTable ? "the loop has no table" : "the loop asks a table");

  for (const Walk::Read *R : M->Tables) {
    Lin Base = R->At.A, Offset(R->At.A.C - W->X);
    Value *Object = nullptr;
    for (auto &[V, K] : R->At.A.T)
      if (V->getType()->isPointerTy())
        Object = V;
      else
        Offset.add(V, K);
    Base.C -= W->X;
    bool Null = false;
    uint64_t Size = 0;
    if (Object && !(isa<Instruction>(Object) && L.contains(cast<Instruction>(Object)))) {
      // The table may be a part of a larger object. Whether that was freed since does not matter here: the turn that is about
      // to run reads the same table, so the program itself relies on it being alive.
      APInt Inside(64, 0);
      Size = Object->stripAndAccumulateConstantOffsets(DL, Inside, /*AllowNonInbounds=*/true)->getPointerDereferenceableBytes(DL, Null, nullptr);
      Size = Inside.ugt(Size) ? 0 : Size - Inside.getZExtValue();
    }
    if (Null || Size < 256 || (Offset.isConst() && Offset.C.ugt(Size - 256)))
      return S.fail("the table is not known to have 256 bytes");
    Tables.push_back({Base, Offset, Size - 256, R->I});
  }
  for (const Walk::Write *X : M->Cells)
    if (X->I->getValueOperand()->getType()->isPointerTy() && !Model::isPlace(X->What))
      return S.fail("a stored pointer that is not one pointer and an offset");
  Need = needed(*W, *M, L);
  return true;
}

// The first question at the gate: are there enough turns left? Only for the bounds that can be computed without a load.
Value *Variant::enough(LoopGuard::TurnGate &G, const Loop &L) {
  auto Free = [&](const Lin &X) {
    return all_of(X.T, [&](auto &V) {
      auto *I = dyn_cast<Instruction>(V.first);
      return !I || !L.contains(I) || G.P.At.count(I);
    });
  };
  LinearEmitter Now{G.B, G.P.At};
  Value *Ok = G.B.getTrue();
  for (const Bound &Y : M->Bounds)
    if (Y.Kind != Bound::Invariant && Free(Y.E.A) && Free(Y.E.B))
      Ok = G.B.CreateAnd(Ok, G.B.CreateICmpUGE(Y.emit(Now), G.B.getInt64(Fewest)));
  return Ok;
}

Value *Variant::emit(LoopGuard::TurnGate &G, BasicBlock *Fast, BasicBlock *No, BasicBlock *Header, bool Far, BasicBlock *Out) {
  IR &B = G.B;
  LLVMContext &X = B.getContext();
  Type *I64 = B.getInt64Ty();
  BasicBlock *Scan = G.block("evis.scan");
  End = G.block("evis.end");
  B.SetInsertPoint(Fast);
  DebugLoc Where = B.getCurrentDebugLocation();
  DenseMap<Value *, Value *> Map;
  for (auto &[Phi, Merged] : G.P.Merged)
    Map[Phi] = G.P.At.lookup(Phi);
  Now At = G.P.At;
  Value *Ok = nullptr;
  auto Must = [&](Value *V) { Ok = Ok ? B.CreateAnd(Ok, V) : V; };
  if (M->Dry) {
    dryRun(B, *W, Need, Header, No, Map);
    B.SetCurrentDebugLocation(Where);
    for (Instruction *I : W->Code)
      if (M->isUsed(I) && !isa<PHINode>(I))
        At[I] = Map.lookup(I);
  }
  LinearEmitter Now{B, At};
  for (auto &[Pick, Is] : W->Picks) {
    auto It = Map.find(Pick->getCondition());
    Value *V = B.CreateFreeze(It == Map.end() ? Pick->getCondition() : It->second);
    Must(Is ? V : B.CreateNot(V));
  }
  for (auto &[K, V] : M->Held) {
    Value *Is = Now.value(V), *New = Now.integer(K.A);
    if (Is->getType()->isPointerTy())
      Is = B.CreatePtrToInt(Is, I64);
    Must(B.CreateICmpEQ(Is, New));
  }
  for (const Table &T : Tables)
    if (!T.Offset.isConst())
      Must(B.CreateICmpULE(Now.integer(T.Offset), B.getInt64(T.Last)));
  Value *Turns = nullptr;
  for (const Bound &Y : M->Bounds)
    if (!M->Dry || Y.Kind != Bound::Invariant) { // the dry run has seen those that do not change
      Value *V = Y.emit(Now);
      Turns = Turns ? B.CreateBinaryIntrinsic(Intrinsic::umin, Turns, V) : V;
    }
  if (!Turns)
    Turns = B.getInt64(INT64_MAX);
  Must(B.CreateICmpUGE(Turns, B.getInt64(Fewest)));
  B.CreateCondBr(Ok, Scan, No);

  B.SetInsertPoint(Scan);
  SmallVector<Register, 6> Registers;
  if (ByTable) {
    Value *Low = nullptr, *High = nullptr;
    for (const Table &T : Tables) {
      auto [R0, R4] = rows(B, Now.pointer(T.Base), Now.value(T.I), Low ? Bytes() : ~Idle);
      Low = Low ? B.CreateOr(Low, R0) : R0, High = High ? B.CreateOr(High, R4) : R4;
    }
    std::string Bit;
    for (unsigned I = 0; I < 16; ++I)
      Bit.push_back(char(1 << (I & 7)));
    auto Fixed = [&](const std::string &Row) { return Register{lanes(B, Row), Row}; };
    Registers = {{Low, ""}, Fixed(Bit), Fixed(std::string(16, 15)), Fixed(std::string(16, 0)), {High, ""}, Fixed(std::string(16, char(128)))};
  } else
    for (const std::string &R : Rows)
      Registers.push_back({lanes(B, R), R});
  Value *From = Now.pointer(M->In->At.A), *K = findStop(B, *Class, Registers, From, Turns, Far);
  Value *Good = B.CreateICmpUGE(K, B.getInt64(M->Out ? kParserCopyMin : 1));
  for (const Model::Pair &Y : M->Apart) {
    Value *SizeA = Y.SizeA ? B.getInt64(Y.SizeA) : K, *SizeB = Y.SizeB ? B.getInt64(Y.SizeB) : K, *PA = Now.pointer(Y.A), *PB = Now.pointer(Y.B);
    Good = B.CreateAnd(Good, Y.Forward ? emitForwardApart(B, PA, PB, K) : emitApart(B, PA, SizeA, PB, SizeB));
  }
  B.CreateCondBr(Good, End, No);

  B.SetInsertPoint(End);
  if (M->Out)
    copyBytes(B, Now.pointer(M->Out->At.A), From, K, Far);
  Value *Before = B.CreateSub(K, B.getInt64(1));
  for (const Walk::Write *Y : M->Cells) { // what the last of the K turns stores
    Type *T = Y->I->getValueOperand()->getType();
    APInt By = *M->step(Y->What.A);
    Value *V;
    if (T->isPointerTy()) {
      V = Now.pointer(Y->What.A);
      if (!By.isZero())
        V = B.CreateGEP(B.getInt8Ty(), V, B.CreateMul(Before, ConstantInt::get(X, By)));
    } else {
      V = Now.integer(Y->What.A);
      if (!By.isZero())
        V = B.CreateAdd(V, B.CreateMul(B.CreateZExtOrTrunc(Before, T), ConstantInt::get(X, By)));
    }
    B.CreateAlignedStore(V, Now.pointer(Y->At.A), Y->I->getAlign());
  }
  if (!Out) {
    G.leave(End, K, Long, M->Moves);
    return nullptr;
  }
  B.CreateBr(Out);
  return K;
}

// -- BITS ---------------------------------------------------------------------------------------------------------
//
// The state of the loop is one of a few values. The plan writes each of them as a row of one to three bits, the layers. In
// layer j a turn on byte x does s' = (s & k(x)) ^ c(x), where k and c may also depend on the bits of earlier layers from
// before the turn. For the 64 turns of a block, with K and C the bits of k and c and s the state in front of it:
//
//     P = clmul(C, ~0)    G = ~K & (P ^ C)    B = G | K    T, carry = G + B + s    S = P ^ ((T ^ G ^ B) >> 1 | carry << 63)
//
// Bit i of S is the state after turn i, and S << 1 | s has the states before each turn. If every k is 1 this is P ^ -s,
// and if no byte has k = c = 1 then P can be 0. `Leave` marks the turns that the original loop has to do itself.

struct Layer {
  Value *After, *Before; // 64 bits each
};

Layer layer(IR &B, Value *K, Value *C, Value *S, bool Toggles, bool NoToggles) {
  Type *I64 = B.getInt64Ty();
  Value *P = B.getInt64(0), *After;
  if (!NoToggles) {
    auto *V2 = FixedVectorType::get(I64, 2);
    Value *X = B.CreateInsertElement(Constant::getNullValue(V2), C, uint64_t(0));
    P = B.CreateExtractElement(x86(B, Intrinsic::x86_pclmulqdq, {X, Constant::getAllOnesValue(V2), B.getInt8(0)}), uint64_t(0));
  }
  if (Toggles)
    After = B.CreateXor(P, B.CreateNeg(S));
  else {
    Value *G = B.CreateAnd(B.CreateNot(K), B.CreateXor(P, C)), *W = B.CreateOr(G, K);
    Value *Sum = x86(B, Intrinsic::x86_addcarry_64, {B.CreateTrunc(S, B.getInt8Ty()), G, W}), *T = B.CreateExtractValue(Sum, 1), *Carry = B.CreateZExt(B.CreateExtractValue(Sum, 0), I64);
    After = B.CreateXor(P, B.CreateOr(B.CreateLShr(B.CreateXor(B.CreateXor(T, G), W), 1), B.CreateShl(Carry, 63)));
  }
  return {After, B.CreateOr(B.CreateShl(After, 1), S)};
}

// 64 bytes, and which of them are in a set, one bit each.
struct Block {
  IR &B;
  Value *Half[2];
  std::map<std::string, Value *> Known;

  Value *mask(const Bytes &Set) {
    if (Set.none() || Set.all())
      return B.getInt64(Set.all() ? ~uint64_t(0) : 0);
    std::string Name = Set.to_string();
    if (auto It = Known.find(Name); It != Known.end())
      return It->second;
    Value *R;
    if (Set.count() > 128)
      R = B.CreateNot(mask(~Set));
    else {
      Value *Low = half(Half[0], Set), *High = half(Half[1], Set);
      R = B.CreateOr(B.CreateZExt(Low, B.getInt64Ty()), B.CreateShl(B.CreateZExt(High, B.getInt64Ty()), 32));
    }
    return Known[Name] = R;
  }

private:
  Value *half(Value *V, const Bytes &Set) {
    Value *Is = nullptr;
    if (Set.count() <= 3) {
      for (unsigned X = 0; X < 256; ++X)
        if (Set[X]) {
          Value *E = B.CreateICmpEQ(V, B.CreateVectorSplat(32, B.getInt8(uint8_t(X))));
          Is = Is ? B.CreateOr(Is, E) : E;
        }
    } else { // rows by the low half of the byte with one bit per high half, as in the class `full`
      std::string Row[2] = {std::string(16, 0), std::string(16, 0)}, Bit;
      for (unsigned X = 0; X < 256; ++X)
        if (Set[X])
          Row[X >> 7][X & 15] = char(uint8_t(Row[X >> 7][X & 15]) | 1 << (X >> 4 & 7));
      for (unsigned I = 0; I < 16; ++I)
        Bit.push_back(char(1 << (I & 7)));
      auto Look = [&](StringRef T, Value *I) { return x86(B, Intrinsic::x86_avx2_pshuf_b, {lanes(B, T), I}); };
      Value *High = B.CreateAnd(B.CreateLShr(V, 4), B.CreateVectorSplat(32, B.getInt8(15)));
      Value *R = Row[0] == Row[1] ? Look(Row[0], B.CreateAnd(V, B.CreateVectorSplat(32, B.getInt8(15)))) : Look(Row[0], V);
      if (Row[0] != Row[1] && Row[1] != std::string(16, 0))
        R = B.CreateOr(R, Look(Row[1], B.CreateXor(V, B.CreateVectorSplat(32, B.getInt8(128)))));
      Is = B.CreateICmpNE(B.CreateAnd(R, Look(Bit, High)), Constant::getNullValue(V->getType()));
    }
    return B.CreateBitCast(Is, B.getInt32Ty());
  }
};

// Which bytes do what, for each row of bits. A row that no state has, and a turn that leaves, may do anything.
struct Law {
  unsigned Layers = 0;
  Bytes K[3][4], C[3][4];     // of layer j, by the bits of the layers before it
  Bytes Leave[8];             // by all bits
  std::vector<std::array<Bytes, 8>> Counts; // sets of turns to be counted, by all bits
};

struct Blocked { // what one block says
  SmallVector<Layer, 3> Layers;
  Value *Leave;
  SmallVector<Value *, 2> Counts;
};

Blocked block(Block &M, const Law &L, ArrayRef<Value *> State, Value *Pad) {
  IR &B = M.B;
  Blocked R;
  // Where the earlier bits have the value Row.
  auto Where = [&](unsigned Row, unsigned Bits, Value *V) -> Value * {
    for (unsigned J = 0; J < Bits; ++J) {
      if (auto *C = dyn_cast<ConstantInt>(V); C && C->isZero())
        return V;
      Value *Is = R.Layers[J].Before;
      V = B.CreateAnd(V, Row >> J & 1 ? Is : B.CreateNot(Is));
    }
    return V;
  };
  auto Pick = [&](const Bytes *Sets, unsigned Bits) {
    bool Same = all_of(llvm::seq(0u, 1u << Bits), [&](unsigned I) { return Sets[I] == Sets[0]; });
    if (Same)
      return M.mask(Sets[0]);
    Value *V = B.getInt64(0);
    for (unsigned I = 0; I < 1u << Bits; ++I)
      V = B.CreateOr(V, Where(I, Bits, M.mask(Sets[I])));
    return V;
  };
  for (unsigned J = 0; J < L.Layers; ++J) {
    bool Toggles = true, NoToggles = true;
    for (unsigned I = 0; I < 1u << J; ++I)
      Toggles &= L.K[J][I].all(), NoToggles &= (L.K[J][I] & L.C[J][I]).none();
    Value *K = B.CreateOr(Pick(L.K[J], J), Pad), *C = B.CreateAnd(Pick(L.C[J], J), B.CreateNot(Pad));
    R.Layers.push_back(layer(B, K, C, State[J], Toggles, NoToggles));
  }
  R.Leave = B.CreateAnd(Pick(L.Leave, L.Layers), B.CreateNot(Pad));
  for (const auto &Sets : L.Counts)
    R.Counts.push_back(B.CreateAnd(Pick(Sets.data(), L.Layers), B.CreateNot(Pad)));
  return R;
}

// 32 bytes of a block that lies inside one page. Some may lie outside of the object, which no load in IR may touch.
Value *alignedLoad(IR &B, Value *P) {
  return assembly(B, "vmovdqa $0, ymmword ptr [$1]", FixedVectorType::get(B.getInt8Ty(), 32), {P}, "=x,r");
}

bool bits(Site &S) {
  Function &F = S.F;
  Loop &L = S.L;
  const DataLayout &DL = F.getDataLayout();
  if (!S.Features.has(Feat_AVX2 | Feat_BMI | Feat_BMI2 | Feat_PCLMUL | Feat_POPCNT))
    return S.fail("the function is not compiled for AVX2, BMI2 and PCLMULQDQ");
  LoadInst *Byte = S.Loads.size() == 1 ? S.Loads[0] : nullptr;
  if (!Byte || !L.contains(Byte) || !Byte->getType()->isIntegerTy(8) || Byte->getPointerAddressSpace())
    return S.fail("there is no load of one byte where the plan says");
  const bool Fold = S.Entry->paramBool("fold", true);
  const std::optional<bool> InFront = inPreheader(*S.Entry);
  if (!InFront)
    return S.fail("no such place for a gate");
  int64_t Peel = S.Entry->paramInt("peel", 8), Long = S.Entry->paramInt("long", 48);
  if (Long < 1 || Long > 1 << 20)
    return S.fail("a length that makes no sense");

  auto Phis = numbers(listed(*S.Entry, "phis")), Codes = numbers(listed(*S.Entry, "codes"));
  SmallVector<StringRef, 8> Rows;
  std::string States_ = S.Entry->paramStr("states"); // "0;1;2", or a list of such rows
  if (States_.empty())
    States_ = join(S.Entry->paramStrList("states"), ";");
  StringRef(States_).split(Rows, ';');
  if (!Phis || !Codes || Phis->empty() || Phis->size() > 3 || Codes->size() != Rows.size() || Rows.size() < 2 || Rows.size() > 8)
    return S.fail("the states are not understood");
  SmallVector<PHINode *, 3> State;
  for (int N : *Phis) {
    int I = 0;
    for (PHINode &P : L.getHeader()->phis())
      if (I++ == N && P.getType()->isIntegerTy() && widthOf(P.getType()) <= 64)
        State.push_back(&P);
  }
  if (State.size() != Phis->size() || SmallPtrSet<PHINode *, 3>(State.begin(), State.end()).size() != State.size())
    return S.fail("there is no such state");
  Law Rule;
  Rule.Layers = unsigned(S.Entry->paramInt("layers", 0));
  if (Rule.Layers < 1 || Rule.Layers > 3)
    return S.fail("not one to three layers");
  std::vector<SmallVector<APInt, 3>> Values;
  for (unsigned I = 0; I < Rows.size(); ++I) {
    auto V = numbers(Rows[I]);
    if (!V || V->size() != State.size() || (*Codes)[I] < 0 || (*Codes)[I] >= 1 << Rule.Layers || count(*Codes, (*Codes)[I]) != 1)
      return S.fail("the states are not understood");
    SmallVector<APInt, 3> Row;
    for (unsigned J = 0; J < State.size(); ++J) {
      if (unsigned Wide = widthOf(State[J]->getType()); Wide < 64 && uint64_t((*V)[J]) >> Wide)
        return S.fail("a state that its variable cannot hold");
      Row.push_back(APInt(widthOf(State[J]->getType()), uint64_t((*V)[J]), /*isSigned=*/true, /*implicitTrunc=*/true));
    }
    if (is_contained(Values, Row))
      return S.fail("the states are not understood");
    Values.push_back(std::move(Row));
  }

  // What each state does with each byte. What is not understood is left to the loop.
  struct Turn_ {
    bool Stays = false;
    unsigned To = 0;
    SmallVector<APInt, 8> Move; // of each header phi that is no state
  };
  std::vector<std::array<Turn_, 256>> Does(Values.size());
  std::vector<Know> Needs;
  StringSet<> SeenNeeds;
  std::optional<Lin> Address;
  SmallVector<PHINode *, 8> Others;
  for (PHINode &P : L.getHeader()->phis())
    if (!is_contained(State, &P))
      Others.push_back(&P);
  SmallVector<SmallVector<APInt, 2>, 8> Kinds(Others.size()); // the changes that were seen
  unsigned Good = 0;
  for (unsigned I = 0; I < Values.size(); ++I)
    for (unsigned X = 0; X < 256; ++X) {
      Walk::State Given;
      for (unsigned J = 0; J < State.size(); ++J)
        Given.insert({State[J], Values[I][J]});
      Walk W(L, Byte, X, {}, Fold, DL, /*AA=*/nullptr, &Given); // a turn that stores is none of these
      if (!W.Why.empty() || !W.Writes.empty())
        continue;
      Turn_ T;
      SmallVector<APInt, 3> New;
      bool Ok = true;
      for (auto &[P, K] : W.Next) {
        if (is_contained(State, P)) {
          Ok &= K.isConst();
          continue;
        }
        if (K.Kind != Know::Linear) {
          Ok = false;
          break;
        }
        Lin D = K.A;
        D.add(P, APInt::getAllOnes(D.width()));
        Ok &= D.isConst();
        T.Move.push_back(D.C);
      }
      if (!Ok)
        continue;
      for (PHINode *P : State)
        New.push_back(find_if(W.Next, [&](auto &N) { return N.first == P; })->second.A.C);
      auto To = find(Values, New);
      if (To == Values.end())
        continue;
      // Conditions may ask counters and values from outside, nothing that the turn has read.
      auto Clean = [&](const Lin &A) {
        return all_of(A.T, [&](auto &V) {
          auto *Q = dyn_cast<Instruction>(V.first);
          return !Q || !L.contains(Q) || (isa<PHINode>(Q) && Q->getParent() == L.getHeader());
        });
      };
      if (!all_of(W.Needs, [&](const Know &K) { return Clean(K.A) && Clean(K.B); }))
        continue;
      const Know *At = nullptr;
      for (const Walk::Read &R : W.Reads)
        if (R.I == Byte)
          At = &R.At;
      if (!At || !Model::isPlace(*At) || !Clean(At->A) || (Address && !(*Address == At->A)))
        continue;
      bool Few = true;
      for (unsigned J = 0; J < Others.size(); ++J)
        Few &= is_contained(Kinds[J], T.Move[J]) || Kinds[J].size() < 2;
      if (!Few)
        continue; // a third way to change a counter
      for (unsigned J = 0; J < Others.size(); ++J)
        if (!is_contained(Kinds[J], T.Move[J]))
          Kinds[J].push_back(T.Move[J]);
      Address = At->A;
      for (const Know &K : W.Needs) {
        std::string Text;
        raw_string_ostream OS(Text);
        K.text(OS);
        if (SeenNeeds.insert(Text).second)
          Needs.push_back(K);
      }
      T.Stays = true, T.To = unsigned(To - Values.begin());
      Does[I][X] = std::move(T);
      ++Good;
    }
  if (!Good)
    return S.fail("no turn is understood");

  DenseMap<Value *, APInt> Step; // counters that change by the same in every turn
  for (unsigned J = 0; J < Others.size(); ++J)
    if (Kinds[J].size() == 1)
      Step.insert({Others[J], Kinds[J][0]});
  auto StepOf = [&](const Lin &X) -> std::optional<APInt> {
    APInt R(X.width(), 0);
    for (auto &[V, K] : X.T) {
      auto *I = dyn_cast<Instruction>(V);
      if (!I || !L.contains(I))
        continue;
      auto It = Step.find(V);
      if (It == Step.end() || It->second.getBitWidth() < X.width())
        return std::nullopt;
      R += It->second.zextOrTrunc(X.width()) * K;
    }
    return R;
  };
  if (auto By = StepOf(*Address); !By || !By->isOne())
    return S.fail("the loop does not walk forward byte by byte");
  SmallVector<Bound, 4> Bounds;
  for (const Know &K : Needs) {
    auto X = Bound::of(Exit{CmpInst::getInversePredicate(K.P), K.A, K.B}, StepOf);
    if (!X)
      return S.fail("a condition that ends the run in a turn that cannot be computed");
    Bounds.push_back(*X);
  }

  // The law of each layer. For a byte on which only one value of the bit is known to stay, the other one is free.
  for (unsigned J = 0; J < Rule.Layers; ++J)
    for (unsigned Row = 0; Row < 1u << J; ++Row)
      for (unsigned X = 0; X < 256; ++X) {
        std::optional<bool> New[2];
        for (unsigned I = 0; I < Values.size(); ++I) {
          unsigned Code = unsigned((*Codes)[I]);
          if ((Code & ((1u << J) - 1)) != Row || !Does[I][X].Stays)
            continue;
          bool To = unsigned((*Codes)[Does[I][X].To]) >> J & 1;
          auto &N = New[Code >> J & 1];
          if (N && *N != To)
            return S.fail("a layer needs a bit that comes after it");
          N = To;
        }
        bool Zero = New[0] ? *New[0] : New[1] ? !*New[1] : false, One = New[1] ? *New[1] : !Zero;
        Rule.C[J][Row][X] = Zero, Rule.K[J][Row][X] = Zero != One;
      }
  for (unsigned Row = 0; Row < 8; ++Row)
    Rule.Leave[Row].reset();
  for (unsigned Row = 0; Row < 1u << Rule.Layers; ++Row) {
    int I = int(find(*Codes, int(Row)) - Codes->begin());
    for (unsigned X = 0; X < 256; ++X) // a row that no state has is never reached
      Rule.Leave[Row][X] = I < int(Codes->size()) && !Does[I][X].Stays;
  }
  SmallVector<unsigned, 2> Counted_;
  for (unsigned J = 0; J < Others.size(); ++J)
    if (Kinds[J].size() == 2) {
      std::array<Bytes, 8> Sets;
      if (!Kinds[J][0].isZero()) // count the turns that do something
        std::swap(Kinds[J][0], Kinds[J][1]);
      for (unsigned I = 0; I < Values.size(); ++I)
        for (unsigned X = 0; X < 256; ++X)
          Sets[(*Codes)[I]][X] = Does[I][X].Stays && Does[I][X].Move[J] == Kinds[J][1];
      Counted_.push_back(J), Rule.Counts.push_back(Sets);
    }
  if (Counted_.size() > 3)
    return S.fail("more than three counters that depend on the byte");

  // From here on the function changes.
  const bool Cold = S.Entry->paramBool("outline", false) || keepsKernelsFar(F, S.LI);
  LLVMContext &X = F.getContext();
  LoopGuard::markLoweredLoop(L);
  const unsigned Copies = *InFront ? 0 : copies(L, Peel);
  LoopGuard::TurnGate G(L, S.DT, S.LI, Byte->getDebugLoc(), Copies, Copies ? copies(L, S.Entry->paramInt("again", 8)) : 0);
  IR &B = G.B;
  Type *I64 = B.getInt64Ty();
  BasicBlock *Fast = G.block("evis.gate"), *End_ = G.block("evis.end");
  B.SetInsertPoint(Fast);
  LinearEmitter E{B, G.P.At};
  Value *Turns = nullptr, *Ok = nullptr;
  for (const Bound &Y : Bounds) {
    Value *V = Y.emit(E);
    Turns = Turns ? B.CreateBinaryIntrinsic(Intrinsic::umin, Turns, V) : V;
  }
  Turns = Turns ? B.CreateBinaryIntrinsic(Intrinsic::umin, Turns, B.getInt64(INT64_MAX)) : B.getInt64(INT64_MAX);
  Ok = B.CreateICmpUGE(Turns, B.getInt64(fewest(*S.Entry, Copies)));
  SmallVector<Value *, 3> Bit(Rule.Layers, B.getInt64(0));
  Value *Any = nullptr;
  for (unsigned I = 0; I < Values.size(); ++I) {
    Value *Is = nullptr;
    for (unsigned J = 0; J < State.size(); ++J) {
      Value *Same = B.CreateICmpEQ(E.value(State[J]), ConstantInt::get(X, Values[I][J]));
      Is = Is ? B.CreateAnd(Is, Same) : Same;
    }
    Any = Any ? B.CreateOr(Any, Is) : Is;
    for (unsigned J = 0; J < Rule.Layers; ++J)
      if ((*Codes)[I] >> J & 1)
        Bit[J] = B.CreateOr(Bit[J], B.CreateZExt(Is, I64));
  }
  Value *From = E.pointer(*Address), *Number = B.CreatePtrToInt(From, I64), *Offset = B.CreateAnd(Number, 63), *Base = B.CreateGEP(B.getInt8Ty(), From, B.CreateNeg(Offset));
  BasicBlock *Enter = G.block("evis.enter"), *Body = G.block("evis.block"), *Next = G.block("evis.next"),
             *Stop = G.block("evis.stop");
  B.CreateCondBr(B.CreateAnd(Ok, Any), Enter, G.No);
  B.SetInsertPoint(Enter);
  Value *End = B.CreateAdd(Offset, Turns), *Pad0 = B.CreateNot(B.CreateShl(B.getInt64(~uint64_t(0)), Offset));
  B.CreateBr(Body);

  // `At` is the offset of the block from the first one, and End > At: the loop still reads a byte of this block.
  B.SetInsertPoint(Body);
  PHINode *At = B.CreatePHI(I64, 2), *Pad = B.CreatePHI(I64, 2);
  SmallVector<PHINode *, 3> Now, Sum;
  for (Value *V : Bit)
    Now.push_back(B.CreatePHI(I64, 2)), Now.back()->addIncoming(V, Enter);
  for (unsigned J = 0; J < Counted_.size(); ++J)
    Sum.push_back(B.CreatePHI(I64, 2)), Sum.back()->addIncoming(B.getInt64(0), Enter);
  At->addIncoming(B.getInt64(0), Enter), Pad->addIncoming(Pad0, Enter);
  Value *Here = B.CreateGEP(B.getInt8Ty(), Base, At);
  Block M{B, {alignedLoad(B, Here), alignedLoad(B, B.CreateConstGEP1_64(B.getInt8Ty(), Here, 32))}, {}};
  SmallVector<Value *, 3> In(Now.begin(), Now.end());
  Blocked R = block(M, Rule, In, Pad);
  Value *Left = B.CreateSub(End, At);
  Value *Past = B.CreateSelect(B.CreateICmpULT(Left, B.getInt64(64)), B.CreateShl(B.getInt64(~uint64_t(0)), B.CreateAnd(Left, 63)), B.getInt64(0));
  Value *Leave = B.CreateOr(R.Leave, Past), *Then = B.CreateAdd(At, B.getInt64(64));
  B.CreateCondBr(B.CreateICmpEQ(Leave, B.getInt64(0)), Next, Stop);

  B.SetInsertPoint(Next); // all 64 turns
  SmallVector<Value *, 3> After, Total;
  for (Layer &Y : R.Layers)
    After.push_back(B.CreateLShr(Y.After, 63));
  for (unsigned J = 0; J < Sum.size(); ++J)
    Total.push_back(B.CreateAdd(Sum[J], B.CreateUnaryIntrinsic(Intrinsic::ctpop, R.Counts[J])));
  BasicBlock *Whole = G.block("evis.whole"); // the turns end with the block
  LoopGuard::markLoweredLatch(*B.CreateCondBr(B.CreateICmpULT(Then, End), Body, Whole), /*DisableVectorize=*/true, /*DisableUnroll=*/false);
  At->addIncoming(Then, Next), Pad->addIncoming(B.getInt64(0), Next);
  for (unsigned J = 0; J < Now.size(); ++J)
    Now[J]->addIncoming(After[J], Next);
  for (unsigned J = 0; J < Sum.size(); ++J)
    Sum[J]->addIncoming(Total[J], Next);

  B.SetInsertPoint(Stop); // the turns in front of the first mark
  Value *Turn = B.CreateBinaryIntrinsic(Intrinsic::cttz, Leave, B.getTrue()), *Below = B.CreateNot(B.CreateShl(B.getInt64(~uint64_t(0)), Turn));
  SmallVector<Value *, 3> AtStop, TotalAtStop;
  for (Layer &Y : R.Layers)
    AtStop.push_back(B.CreateAnd(B.CreateLShr(Y.Before, Turn), 1));
  for (unsigned J = 0; J < Sum.size(); ++J)
    TotalAtStop.push_back(B.CreateAdd(Sum[J], B.CreateUnaryIntrinsic(Intrinsic::ctpop, B.CreateAnd(R.Counts[J], Below))));
  Value *Where = B.CreateAdd(At, Turn);
  B.CreateBr(End_);
  B.SetInsertPoint(Whole);
  B.CreateBr(End_);

  B.SetInsertPoint(End_);
  auto Both = [&](Value *S1, Value *S2) {
    PHINode *P = B.CreatePHI(S1->getType(), 2);
    P->addIncoming(S1, Stop), P->addIncoming(S2, Whole);
    return P;
  };
  Value *Reached = Both(Where, Then);
  SmallVector<Value *, 3> Last, Amount;
  for (unsigned J = 0; J < Now.size(); ++J)
    Last.push_back(Both(AtStop[J], After[J]));
  for (unsigned J = 0; J < Sum.size(); ++J)
    Amount.push_back(Both(TotalAtStop[J], Total[J]));
  Value *K = B.CreateSub(Reached, Offset), *Code = B.getInt64(0);
  DenseMap<PHINode *, Value *> States;
  for (unsigned J = 0; J < Last.size(); ++J)
    Code = B.CreateOr(Code, B.CreateShl(Last[J], J));
  BasicBlock *Done = End_;
  if (Cold) { // what comes next is about the variables of this loop and stays with it
    Done = G.block("evis.bits_done");
    B.CreateBr(Done);
    B.SetInsertPoint(Done);
  }
  for (unsigned J = 0; J < State.size(); ++J) {
    Value *V = ConstantInt::get(X, Values[0][J]);
    for (unsigned I = 1; I < Values.size(); ++I)
      V = B.CreateSelect(B.CreateICmpEQ(Code, B.getInt64(uint64_t((*Codes)[I]))), ConstantInt::get(X, Values[I][J]), V);
    States[State[J]] = V;
  }
  Steps Moves;
  for (unsigned J = 0; J < Others.size(); ++J)
    Moves.set(Others[J], Kinds[J].empty() ? APInt(widthOf(Others[J]->getType()), 0) : Kinds[J][0]);
  for (unsigned N = 0; N < Counted_.size(); ++N) {
    PHINode *P = Others[Counted_[N]];
    const APInt &Usual = Kinds[Counted_[N]][0], &Other = Kinds[Counted_[N]][1];
    bool Ptr = P->getType()->isPointerTy();
    Type *T = Ptr ? I64 : P->getType();
    Value *By = B.CreateAdd(B.CreateMul(B.CreateZExtOrTrunc(K, T), ConstantInt::get(X, Usual)), B.CreateMul(B.CreateZExtOrTrunc(Amount[N], T), ConstantInt::get(X, Other - Usual)));
    Value *Was = G.P.At.lookup(P);
    States[P] = Ptr ? B.CreateGEP(B.getInt8Ty(), Was, By) : B.CreateAdd(Was, By);
  }
  G.leave(Done, K, Long, Moves, States);
  G.close(Fast, B.getTrue());
  if (Cold)
    moveOut(F, {Enter, Body, Next, Stop, Whole, End_}, "evis.parser_bits", "seq_parser_bits");
  return true;
}

// -- the survey ---------------------------------------------------------------------------------------------------

std::string spot(const Instruction *I, const DenseMap<const BasicBlock *, unsigned> &Number) {
  unsigned N = 0;
  for (const Instruction &X : *I->getParent())
    if (&X == I)
      break;
    else
      N += X.getOpcode() == I->getOpcode();
  return (Twine(Number.lookup(I->getParent())) + ":" + Twine(N)).str();
}

// What the planner starts from: for every loop, byte and way through the turn, the largest set of bytes that do the same.
void look(Loop &L, LoadInst *Byte, bool Fold, BatchAAResults &AA, const DataLayout &DL, const DenseMap<const BasicBlock *, unsigned> &Number, json::Array &Out, std::set<std::string> &Not) {
  StringSet<> Seen;
  unsigned Budget = 96;
  for (unsigned Probe : {unsigned('a'), unsigned('0'), unsigned(' '), 0xc3u}) {
    std::vector<SmallVector<int, 4>> Todo{{}};
    while (!Todo.empty() && Budget--) {
      SmallVector<int, 4> Take = Todo.back();
      Todo.pop_back();
      Walk W(L, Byte, Probe, Take, Fold, DL, &AA);
      if (W.More && Take.size() < 8) {
        for (unsigned I = W.More; I-- > 0;) {
          Todo.push_back(Take);
          Todo.back().push_back(int(I));
        }
        continue;
      }
      if (!W.Why.empty()) {
        Not.insert(W.Why);
        continue;
      }
      Model M(W, L, Byte, AA, DL);
      if (!M.Why.empty()) {
        Not.insert(M.Why);
        continue;
      }
      std::string Effects = W.effects(), Way = W.way(), Ways;
      for (int I : Take)
        Ways += (Ways.empty() ? "" : ",") + std::to_string(I);
      if (!Seen.insert(Ways + "|" + Effects + (M.Dry ? Way : "")).second)
        continue;
      std::string Set(32, 0);
      unsigned Count = 0;
      StringMap<bool> Fits; // another way with the same effects, by the rule of `Variant::prepare`
      Fits[Way] = true;
      for (unsigned B = 0; B < 256; ++B) {
        Walk V(L, Byte, B, Take, Fold, DL, &AA);
        if (!V.Why.empty() || V.effects() != Effects)
          continue;
        auto [It, New] = Fits.try_emplace(V.way(), false);
        if (New && !M.Dry && M.Apart.empty()) {
          Model N(V, L, Byte, AA, DL);
          It->second = N.Why.empty() && !N.Dry && N.Apart.empty();
        }
        if (It->second)
          Set[B / 8] = char(uint8_t(Set[B / 8]) | 1 << (B % 8)), ++Count;
      }
      json::Array Tables, Cells, Moves, Asks; // Asks: what a state must be, or not be. The program checks it in front of a run
      for (auto &[Phi, By] : M.Moves) {
          const Value *P = Phi;
        auto Ask = [&](const char *How, const APInt &V) { Asks.push_back(json::Array{int64_t(Moves.size()), How, toString(V, 10, /*Signed=*/false)}); };
        for (auto &[K, V] : M.Held)
          if (V == P && K.isConst())
            Ask("eq", K.A.C);
        for (const Know &K : W.Needs)
          if (K.Kind == Know::Compare && ICmpInst::isEquality(K.P)) {
            Lin D = K.A.minus(K.B);
            if (D.T.size() == 1 && D.T[0].first == P && D.width() == widthOf(P->getType()) && (D.T[0].second.isOne() || D.T[0].second.isAllOnes()))
              Ask(K.P == CmpInst::ICMP_EQ ? "eq" : "ne", D.T[0].second.isOne() ? -D.C : D.C);
          }
        Moves.push_back(By.getSignificantBits() <= 63 ? By.getSExtValue() : INT64_MIN);
      }
      for (const Walk::Read *R : M.Tables)
        Tables.push_back(spot(R->I, Number));
      for (const Walk::Write *X : M.Cells)
        Cells.push_back(spot(X->I, Number));
      Out.push_back(json::Object{{"header", Number.lookup(L.getHeader())}, {"loads", spot(Byte, Number)}, {"ways", Ways}, {"fold", Fold}, {"set", toHex(Set, true)}, {"bytes", Count}, {"dry", M.Dry},
                                 {"held", int64_t(M.Held.size())}, {"moves", std::move(Moves)}, {"asks", std::move(Asks)}, {"tables", std::move(Tables)}, {"cells", std::move(Cells)}, {"copies", M.Out ? spot(M.Out->I, Number) : ""}, {"guards", int64_t(M.Apart.size())}});
    }
  }
}

// What a loop needs from outside, and its own state: the values that a function with its body in it would be called with. Constants are none.
size_t liveIns(const Loop &L) {
  SmallPtrSet<const Value *, 16> In;
  for (const PHINode &P : L.getHeader()->phis())
    In.insert(&P);
  for (const BasicBlock *B : L.blocks())
    for (const Instruction &I : *B)
      for (const Value *V : I.operands())
        if (isa<Argument>(V) || (isa<Instruction>(V) && !L.contains(cast<Instruction>(V))))
          In.insert(V);
  return In.size();
}

constexpr size_t kMostArguments = 6; // in registers: rdi, rsi, rdx, rcx, r8, r9

} // namespace

// ---------------------------------------------------------------------------------------------------------------------

bool lowerParserRunGroup(Function &F, Loop &L, DominatorTree &DT, LoopInfo &LI, const TargetFeatures &Features, AAResults &AA, LoadInst *ByteLoad,
                         ArrayRef<const LoweringEntry *> Group, MutableArrayRef<std::string> WhyOut) {
  auto All = [&](StringRef Why) {
    for (std::string &X : WhyOut)
      X = Why.str();
    return false;
  };
  if (Group.empty() || Group.size() != WhyOut.size())
    return false;
  if (!isFunctionEligible(F, /*AllowMinSize=*/true))
    return All("an attribute of the function forbids it");
  if (!isStandardLoopEntry(L))
    return All("the loop is entered in an unusual way");
  if (LoopGuard::isLowered(L))
    return All("another entry was there first");
  if (Group.size() > 4)
    return All("too many ways for one loop");

  std::vector<std::unique_ptr<Variant>> Good;
  for (size_t I = 0; I < Group.size(); ++I) {
    LoopSite S(F, L, DT, LI, Features, &AA, nullptr, Group[I], ByteLoad ? ArrayRef<LoadInst *>(ByteLoad) : ArrayRef<LoadInst *>());
    auto V = std::make_unique<Variant>(*Group[I]);
    if (Group[I]->Kind != "seq_parser_run")
      S.fail("no such kind of rewrite");
    else if (V->prepare(S, ByteLoad, AA))
      Good.push_back(std::move(V));
    WhyOut[I] = S.Why;
  }
  if (Good.empty())
    return false;

  // From here on the function changes.
  BasicBlock *Header = L.getHeader();
  int64_t Peel = kMostCopies;
  for (auto &V : Good)
    Peel = std::min(Peel, *inPreheader(V->E) ? 0 : V->E.paramInt("peel", 8));
  unsigned Copies = copies(L, Peel);
  const bool GoesOn = Copies && any_of(Good, [](auto &V) { return V->GoesOn; });
  // The whole way behind the gate becomes a function of its own if the plan says so, if the function has other loops, or if the loop is a search: that
  // one gets here once at most, and many get through it on a few bytes. In there the kernel stands in line, so there is one call and not two.
  // Not so for a loop that comes back again and again and has more state than fits into the registers for arguments: every run would write it to
  // the stack and read it back (6% of csv_core). There the gate stays, and only the scan and the copy are functions, as before.
  const bool Asked = any_of(Good, [](auto &V) { return V->E.paramBool("outline", false); }), Many = keepsKernelsFar(F, LI);
  const bool Heavy = GoesOn && liveIns(L) > kMostArguments, Cold = !Heavy && (Asked || Many || (!GoesOn && Copies));
  const bool Far = !Cold && (Many || (Asked && F.getParent()->getTargetTriple().isOSBinFormatELF()));
  if (Cold && !GoesOn) // every copy of a turn takes a place in the branch predictor
    Copies = copies(L, std::min<int64_t>(Peel, 4));
  const unsigned Again = GoesOn ? copies(L, Good[0]->E.paramInt("again", 8)) : 0;
  LoopGuard::markLoweredLoop(L); // now, while the LoopInfo still knows the loop
  LoopGuard::TurnGate G(L, DT, LI, ByteLoad->getDebugLoc(), Copies, Again);
  Value *Due = nullptr;
  for (auto &V : Good) {
    V->Fewest = fewest(V->E, Copies);
    Value *Ok = V->enough(G, L);
    Due = Due ? G.B.CreateOr(Due, Ok) : Ok;
  }
  // If it is moved out, all ways end in Out, with the number of turns that are done: 0 if there was no run. What follows from it is computed behind the
  // call, so that one number comes back, and with several ways also which one was taken. Both in one register was tried: the call got shorter,
  // but LLVM then kept fewer values of the loop in registers, and the program that has such a loop was slower.
  IR &B = G.B;
  BasicBlock *Before = G.No->getPrevNode();
  SmallVector<BasicBlock *, 5> Begin;
  for (size_t I = 0; I < Good.size(); ++I)
    Begin.push_back(G.block("evis.gate"));
  BasicBlock *Out = Cold ? G.block("evis.out") : nullptr, *Miss = Cold ? G.block("evis.miss") : G.No;
  Begin.push_back(Miss);
  SmallVector<Value *, 4> Turns;
  for (size_t I = 0; I < Good.size(); ++I)
    Turns.push_back(Good[I]->emit(G, Begin[I], Begin[I + 1], Header, Far, Out));
  if (!Cold) {
    G.close(Begin[0], Due);
  } else {
    B.SetInsertPoint(Miss);
    B.CreateBr(Out);
    SmallVector<BasicBlock *, 16> Blocks{Begin[0]}; // the way in comes first
    for (BasicBlock *X = Before->getNextNode(); X != G.No; X = X->getNextNode())
      if (X != Begin[0])
        Blocks.push_back(X);
    B.SetInsertPoint(Out);
    const unsigned Ways = unsigned(Good.size());
    PHINode *K = B.CreatePHI(B.getInt64Ty(), Ways + 1), *Way = Ways > 1 ? B.CreatePHI(B.getInt64Ty(), Ways + 1) : nullptr;
    K->addIncoming(B.getInt64(0), Miss);
    if (Way)
      Way->addIncoming(B.getInt64(Ways), Miss);
    BasicBlock *After = G.block("evis.after");
    B.CreateBr(After);
    SmallVector<BasicBlock *, 4> Leave;
    for (size_t I = 0; I < Good.size(); ++I) {
      K->addIncoming(Turns[I], Good[I]->End);
      if (Way)
        Way->addIncoming(B.getInt64(I), Good[I]->End);
      Leave.push_back(G.block("evis.leave"));
    }
    B.SetInsertPoint(After);
    if (Way) {
      SwitchInst *S = B.CreateSwitch(Way, G.No, Ways);
      for (size_t I = 0; I < Good.size(); ++I)
        S->addCase(B.getInt64(I), Leave[I]);
    } else {
      B.CreateCondBr(B.CreateICmpNE(K, B.getInt64(0)), Leave[0], G.No);
    }
    for (size_t I = 0; I < Good.size(); ++I)
      G.leave(Leave[I], K, Good[I]->Long, Good[I]->M->Moves);
    G.close(Begin[0], Due);
    moveOut(F, Blocks, "evis.parser_run", "seq_parser_run");
  }
  if (verifyFunction(F, &errs()))
    report_fatal_error("evis: broken IR in " + F.getName() + " after seq_parser_run");
  return true;
}

// Leaves no trace in the cache of analyses, since some passes behave differently when one of them is there.
void SeqSurvey::parsers(Function &F, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP) {
  if (F.isDeclaration() || !isFunctionEligible(F, /*AllowMinSize=*/true))
    return;
  DominatorTree DT(F);
  LoopInfo LI(DT);
  if (LI.empty())
    return;
  AnalysisCacheGuard Quiet(F, FAM);
  DenseMap<const BasicBlock *, unsigned> Number;
  for (BasicBlock &B : F)
    Number.insert({&B, Number.size()});
  json::Array Loops;
  std::map<unsigned, std::set<std::string>> Not; // why ways through a loop were no use
  std::optional<BatchAAResults> AA;
  const DataLayout &DL = F.getDataLayout();
  for (Loop *L : LI.getLoopsInPreorder()) {
    if (!isStandardLoopEntry(*L))
      continue;
    const unsigned Header = Number.lookup(L->getHeader());
    for (BasicBlock *B : L->blocks())
      if (LI.getLoopFor(B) == L)
        for (Instruction &I : *B)
          if (auto *X = dyn_cast<LoadInst>(&I); X && X->getType()->isIntegerTy(8) && X->isSimple() && !X->getPointerAddressSpace() && !L->isLoopInvariant(X->getPointerOperand())) {
            if (!AA)
              AA.emplace(FAM.getResult<AAManager>(F)), AA->enableCrossIterationMode();
            for (bool Fold : {true, false})
              look(*L, X, Fold, *AA, DL, Number, Loops, Not[Header]);
          }
  }
  if (Not.empty())
    return;
  json::Object Refused;
  for (auto &[Header, Reasons] : Not)
    Refused[std::to_string(Header)] = json::Array(Reasons);
  Parsers[F.getName().str()] = json::Object{{"ir", FP.own(F)}, {"loops", std::move(Loops)}, {"refused", std::move(Refused)}};
}

void surveyParsersModule(Module &M, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, StringRef Hook, StringRef OutDir) {
  SeqSurvey S;
  for (Function &F : M)
    S.parsers(F, FAM, FP);
  S.write(M, Hook, "", OutDir);
}

namespace detail {

bool lowerParserBits(LoopSite &S) { return bits(S); }

// void f(ptr bytes, ptr state, ptr out): `block` for one law. state: a word per layer, then the pad at 24. out: After and Before of each layer, the
// marks, the turns to count.
static void sampleOfBits(Module &M, StringRef Name, const Law &L) {
  IR B(M.getContext());
  Function *F = Function::Create(FunctionType::get(B.getVoidTy(), {B.getPtrTy(), B.getPtrTy(), B.getPtrTy()}, false), GlobalValue::ExternalLinkage, Name, M);
  F->setDoesNotThrow();
  F->addParamAttr(2, Attribute::NoAlias);
  B.SetInsertPoint(BasicBlock::Create(M.getContext(), "", F));
  auto *V32 = FixedVectorType::get(B.getInt8Ty(), 32);
  auto At = [&](unsigned Arg, unsigned Offset) { return B.CreateConstGEP1_64(B.getInt8Ty(), F->getArg(Arg), Offset); };
  Block K{B, {B.CreateAlignedLoad(V32, At(0, 0), Align(1)), B.CreateAlignedLoad(V32, At(0, 32), Align(1))}, {}};
  SmallVector<Value *, 3> State;
  for (unsigned J = 0; J < L.Layers; ++J)
    State.push_back(B.CreateAlignedLoad(B.getInt64Ty(), At(1, 8 * J), Align(8)));
  Blocked R = block(K, L, State, B.CreateAlignedLoad(B.getInt64Ty(), At(1, 24), Align(8)));
  unsigned N = 0;
  auto Put = [&](Value *V) { B.CreateAlignedStore(V, At(2, 8 * N++), Align(8)); };
  for (const Layer &Y : R.Layers)
    Put(Y.After), Put(Y.Before);
  Put(R.Leave);
  for (Value *V : R.Counts)
    Put(V);
  B.CreateRetVoid();
}

// The kernels of the parsers: those in LLVM IR under the names of the old plugin, and those that a function with several loops calls.
void emitParserKernels(Module &M) {
  IR B(M.getContext());
  { // void pare_rows(ptr table, i8 want, ptr out)
    Function *F = Function::Create(FunctionType::get(B.getVoidTy(), {B.getPtrTy(), B.getInt8Ty(), B.getPtrTy()}, false), GlobalValue::ExternalLinkage, "pare_rows", M);
    F->setDoesNotThrow();
    F->addParamAttr(2, Attribute::NoAlias);
    B.SetInsertPoint(BasicBlock::Create(M.getContext(), "", F));
    auto [Low, High] = rows(B, F->getArg(0), F->getArg(1), Bytes());
    B.CreateAlignedStore(Low, F->getArg(2), Align(1));
    B.CreateAlignedStore(High, B.CreateConstGEP1_64(B.getInt8Ty(), F->getArg(2), 32), Align(1));
    B.CreateRetVoid();
  }
  auto Of = [](StringRef S) {
    Bytes R;
    for (char C : S)
      R.set(uint8_t(C));
    return R;
  };
  const Bytes All = Bytes().set(), Quote = Of("\""), Slash = Of("\\");
  Law L;
  L.Layers = 1, L.K[0][0] = All, L.C[0][0] = Quote; // every quote toggles; commas are counted outside
  L.Counts = {{Of(","), Bytes()}};
  sampleOfBits(M, "pare_bits_toggle", L);
  L = Law(), L.Layers = 1, L.K[0][0] = ~Of("#\n"), L.C[0][0] = Of("#"); // from # to the end of the line; all bytes in there
  L.Counts = {{Bytes(), All}};
  sampleOfBits(M, "pare_bits_latch", L);
  L = Law(), L.Layers = 1, L.K[0][0] = Slash, L.C[0][0] = Slash; // is the next byte escaped
  L.Counts = {{Bytes(), Of("n")}};
  sampleOfBits(M, "pare_bits_parity", L);
  L = Law(), L.Layers = 2, L.K[0][0] = Slash, L.C[0][0] = Slash; // the same, then the quotes that are not escaped
  L.K[1][0] = L.K[1][1] = All, L.C[1][0] = Quote;
  L.Leave[0] = L.Leave[1] = Slash;
  L.Counts = {{Of(","), Bytes(), Bytes(), Of("{}[]:,")}};
  sampleOfBits(M, "pare_bits_two", L);
  L.Layers = 3; // and comments that start outside of quotes, with what they do left open for five kinds of bytes
  L.K[2][0] = ~Of("#\n"), L.K[2][1] = L.K[2][3] = All, L.K[2][2] = ~Of("\n\x80\xff"), L.C[2][0] = Of("#");
  L.Leave[4] = Of("\r"), L.Leave[5] = Bytes(), L.Leave[6] = L.Leave[7] = Of("abcdefghijklmnopqrstuvwxyz");
  L.Counts = {};
  sampleOfBits(M, "pare_bits_three", L);
  // One for each class of bytes, with tables as an example. Those of a plan differ in the bytes behind the code.
  Type *I64 = B.getInt64Ty(), *Ptr = B.getPtrTy();
  auto Emit = [&](const Twine &Name, const std::string &Body, Type *Result, ArrayRef<Type *> Types) {
    emitAsmKernelFunction(M, (Name + "_" + sha256Hex(Body).substr(0, 16)).str(), Body, FunctionType::get(Result, Types, false));
  };
  Emit("evis_seq_copy", farCopyBody(), B.getVoidTy(), {Ptr, Ptr, I64});
  const std::string Zero(16, 0), Low(16, 15), Top(16, char(128)), Comma(16, ','), Back(16, '\\'), Ends(16, '"');
  std::string Bit, Nib;
  for (unsigned I = 0; I < 16; ++I)
    Bit.push_back(char(1 << (I & 7))), Nib.push_back(char(I == 2 ? '"' : I == 12 ? '\\' : (I + 1) & 15));
  auto Known = [](std::initializer_list<std::string> Rows) {
    SmallVector<Register, 6> R;
    for (const std::string &X : Rows)
      R.push_back({nullptr, X});
    return R;
  };
  auto Mixed = [](unsigned Seed) { // tools/test_evis_seq_plugin.py knows them too
    std::string R;
    for (unsigned I = 0; I < 16; ++I)
      R.push_back(char(uint8_t(53 * I + Seed)));
    return R;
  };
  for (auto &[Class, Tables] : std::initializer_list<std::pair<const char *, SmallVector<Register, 6>>>{{"eq1", Known({Ends})},
                                                                                                       {"eq2", Known({Ends, Back})},
                                                                                                       {"eq3", Known({Ends, Back, Comma})},
                                                                                                       {"range", Known({std::string(16, 'a'), std::string(16, 25)})},
                                                                                                       {"sign", Known({})},
                                                                                                       {"nib", Known({Nib})},
                                                                                                       {"low", Known({Mixed(7), Bit, Low, Zero})},
                                                                                                       {"high", Known({Mixed(7), Bit, Low, Zero})},
                                                                                                       {"full", Known({Mixed(7), Bit, Low, Zero, Mixed(100), Top})}})
    Emit(Twine("evis_seq_run_") + Class, farScanBody(*classNamed(Class), Tables), I64, {Ptr, I64});
  // The one whose rows are made at run time: i64 (ptr, i64, <32 x i8> low, <32 x i8> high)
  auto *V32 = FixedVectorType::get(B.getInt8Ty(), 32);
  Emit("evis_seq_run_rows", farScanBody(*classNamed("full"), {{nullptr, ""}, {nullptr, Bit}, {nullptr, Low}, {nullptr, Zero}, {nullptr, ""}, {nullptr, Top}}), I64, {Ptr, I64, V32, V32});
}

} // namespace detail
} // namespace evis::seq
