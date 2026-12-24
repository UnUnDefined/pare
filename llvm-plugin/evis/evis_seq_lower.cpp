// evis_seq_lower.cpp - Engine B: replace turns of a scalar loop by proved x86-64 code. The rewrites of pare_x86_lower.cpp on the shared core:
// seq_scan, seq_limbs, seq_hex_decode, seq_hex_encode, seq_adler4, seq_crc32c, seq_crc32c_step, seq_crc_fold.
//
// THE REWRITE. No loop is ever replaced (the one exception, a single value, is the step of a CRC-32C). In front of a loop, or of each of its turns,
// goes a test and a "fast forward": code that performs the next K turns of the loop at once and then enters the untouched loop with its phis moved
// on by K turns. Every way out of the loop, every value used after it and every odd turn stay with the original code. So the only claim to get right
// is: "these K turns happen, none of them leaves the loop, and this is what they do".
//
// PEELING. A search that ends after three bytes must not pay for a vector. With `peel` = P, P plain copies of a turn go in front of the test, so a
// search that ends within P turns runs the instructions of the original loop and no others. The copies are for long texts that stop early. A text that
// is too short for the kernel gets nothing from them, and LLVM makes worse code of them than of the loop. So if a search begins where its text
// begins (`Length::Whole`), a first test sends a short text straight to the untouched loop, past the copies. A search from somewhere inside a text is
// another matter: much is left behind it, it ends at the next delimiter, and the test would only cost. There the copies come first. A loop that can
// never take `min` turns, as the one for the last n & 7 bytes, is not touched at all: LLVM unrolls it completely, which it may not do with a loop
// that we have changed.
//
// WHY IT MAY BE BELIEVED. A plan entry is only a hint. Whatever it says is derived again here from the IR:
//   * `Turn` executes one turn with linear forms for the counters and constants for the bytes that matter. It must understand every instruction on
//     the way, else the loop is skipped.
//   * How many turns are left comes from the exits it saw, with unsigned arithmetic that is exact for all inputs (evis::Bound).
//   * scan: all 256 bytes are tried, so the set of bytes with an idle turn is known, not believed.
//   * limbs, codecs and sums: what a turn computes is compared with the kernel on edge cases and random values. The proof for all values is the
//     planner's; it holds for this very function because the fingerprint must match.
// Anything unexpected leaves the function alone, and nothing is changed before the last check has passed.
//
// SIZE. In a function with more than one loop the search of seq_scan (up to 250 bytes) and the blocks of seq_crc_fold (up to 700) stand in functions of
// their own, so that the other loops stay close together. A function with one loop has them in line.
#include "evis_seq.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsX86.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/Support/ErrorHandling.h"

#include <random>

#ifdef __SANITIZE_ADDRESS__ // with ASan, g++ 13 takes an IRBuilder in its own constructor for uninitialized, and SANITIZE=1 build_evis.sh stops there
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

using namespace llvm;

namespace evis::seq {
#include "evis_seq_kernels.inc"

// Between the files of this engine. There is no header for them, evis_seq.h is all that the others see.
namespace detail {
bool lowerCounted(LoopSite &S);
void emitLowerKernels(Module &M, StringRef Folds);
bool skips(StringRef Class, ArrayRef<std::string> T, unsigned B);
bool wellFormed(StringRef Class, ArrayRef<std::string> T);
} // namespace detail

namespace {
using detail::skips;
using detail::wellFormed;

// -- a turn of a loop, executed -----------------------------------------------------------------------------------

// What is known about a value: nothing, a linear form, or that it is the bit `P(L, R)`.
struct Val {
  enum { Unknown, Linear, Compare } Kind = Unknown;
  Lin L{APInt(1, 0)}, R{APInt(1, 0)};
  CmpInst::Predicate P = CmpInst::ICMP_EQ;

  static Val linear(Lin L) {
    Val V;
    V.Kind = Linear;
    V.L = std::move(L);
    return V;
  }
  static Val constant(APInt C) { return linear(Lin(std::move(C))); }
  bool isConst() const { return Kind == Linear && L.isConst(); }
};

struct Access {
  Instruction *I;
  Val Address, Value;
};

using Fixed = DenseMap<const Value *, APInt>;

// Follows control through one turn. `Why` says what it did not understand; then nothing else may be used.
struct Turn {
  std::string Why;
  SmallVector<Exit, 4> Exits; // in the order of the program: tests on counters that did not leave
  SmallVector<Access, 4> Loads, Stores;
  SmallVector<std::pair<PHINode *, Val>, 8> Next;
  SmallVector<const Instruction *, 32> Path;
  BasicBlock *Left = nullptr; // a constant condition leaves the loop

  Turn(Loop &L, const Fixed &F, const DataLayout &DL) : L(L), F(F), DL(DL) { run(); }

private:
  Loop &L;
  const Fixed &F;
  const DataLayout &DL;
  DenseMap<const Value *, Val> Known;

  bool fail(const Twine &T) {
    Why = T.str();
    return false;
  }

  Val get(Value *V) {
    unsigned W = widthOf(V->getType());
    if (!W)
      return {};
    if (auto It = F.find(V); It != F.end())
      return Val::constant(It->second);
    if (auto *C = dyn_cast<ConstantInt>(V))
      return Val::constant(C->getValue());
    if (isa<ConstantPointerNull>(V))
      return Val::constant(APInt(64, 0));
    if (isa<UndefValue>(V)) // and poison
      return {};
    if (auto *C = dyn_cast<Constant>(V)) {
      if (!V->getType()->isPointerTy())
        return {};
      APInt Off(64, 0);
      Value *Base = C->stripAndAccumulateConstantOffsets(DL, Off, /*AllowNonInbounds=*/true);
      if (!isa<GlobalVariable>(Base))
        return {};
      Lin R(Off);
      R.add(Base, APInt(64, 1));
      return Val::linear(R);
    }
    auto *I = dyn_cast<Instruction>(V);
    if (I && L.contains(I) && !(isa<PHINode>(I) && I->getParent() == L.getHeader()))
      return Known.lookup(V); // unknown when the path did not pass it
    Lin R(APInt(W, 0));
    R.add(V, APInt(W, 1));
    return Val::linear(R);
  }

  Val compare(ICmpInst &I) {
    Val A = get(I.getOperand(0)), B = get(I.getOperand(1));
    if (A.Kind != Val::Linear || B.Kind != Val::Linear)
      return {};
    CmpInst::Predicate P = I.getPredicate();
    if (A.isConst() && B.isConst())
      return Val::constant(APInt(1, ICmpInst::compare(A.L.C, B.L.C, P)));
    Lin D = A.L.minus(B.L);
    if (D.isConst() && ICmpInst::isEquality(P))
      return Val::constant(APInt(1, D.C.isZero() == (P == CmpInst::ICMP_EQ)));
    Val R;
    R.Kind = Val::Compare;
    R.P = P, R.L = A.L, R.R = B.L;
    return R;
  }

  static Val inverted(Val V) {
    if (V.Kind == Val::Compare)
      V.P = CmpInst::getInversePredicate(V.P);
    else if (V.isConst())
      V.L.C.flipAllBits();
    else
      return {};
    return V;
  }

  Val gep(GEPOperator &G) {
    Val Base = get(G.getPointerOperand());
    if (Base.Kind != Val::Linear)
      return {};
    SmallMapVector<Value *, APInt, 4> Var;
    APInt Off(64, 0);
    if (!G.collectOffset(DL, 64, Var, Off))
      return {};
    Lin R = Base.L;
    R.C += Off;
    for (auto &[V, Scale] : Var) {
      Val X = get(V);
      if (X.Kind != Val::Linear || (X.L.width() != 64 && !X.isConst()))
        return {};
      R.add(X.L.width() == 64 ? X.L : Lin(X.L.C.sextOrTrunc(64)), Scale);
    }
    return Val::linear(R);
  }

  Val load(LoadInst &I, const Val &Address) {
    if (Address.Kind != Val::Linear || Address.L.T.size() != 1 || !Address.L.T[0].second.isOne())
      return {};
    auto *G = dyn_cast<GlobalVariable>(Address.L.T[0].first);
    if (!G || !G->isConstant() || !G->hasDefinitiveInitializer())
      return {};
    if (auto *C = dyn_cast_or_null<ConstantInt>(
            ConstantFoldLoadFromConst(G->getInitializer(), I.getType(), Address.L.C, DL)))
      return Val::constant(C->getValue());
    return {};
  }

  Val eval(Instruction &I) {
    unsigned W = widthOf(I.getType());
    if (!W)
      return {};
    if (auto *G = dyn_cast<GEPOperator>(&I))
      return gep(*G);
    if (auto *C = dyn_cast<ICmpInst>(&I))
      return compare(*C);
    // With nothing but constants this is LLVM's own constant folder. Poison is not a constant.
    SmallVector<Constant *, 3> Ops;
    for (Value *V : I.operands()) {
      Val X = get(V);
      if (auto *C = dyn_cast<Function>(V))
        Ops.push_back(C);
      else if (X.isConst() && V->getType()->isIntegerTy())
        Ops.push_back(ConstantInt::get(V->getContext(), X.L.C));
      else
        break;
    }
    if (Ops.size() == I.getNumOperands()) {
      if (auto *C = dyn_cast_or_null<ConstantInt>(ConstantFoldInstOperands(&I, Ops, DL)))
        return Val::constant(C->getValue());
      return {};
    }
    auto Op = [&](unsigned N) { return get(I.getOperand(N)); };
    APInt One(W, 1);
    if (I.isBitwiseLogicOp()) { // x | 0, x ^ 0 and x & -1 are x
      const APInt Neutral = I.getOpcode() == Instruction::And ? APInt::getAllOnes(W) : APInt::getZero(W);
      for (unsigned N : {0u, 1u})
        if (Val A = Op(N); A.isConst() && A.L.C == Neutral)
          return Op(1 - N);
    }
    if (I.getOpcode() == Instruction::Or && W == 1) {
      Val A = Op(0), B = Op(1);
      if (A.isConst())
        return A.L.C.isZero() ? B : A;
      return B.isConst() ? (B.L.C.isZero() ? A : B) : Val();
    }
    switch (I.getOpcode()) {
    case Instruction::Or: // without a common bit it is a sum
      if (!cast<PossiblyDisjointInst>(I).isDisjoint())
        return {};
      [[fallthrough]];
    case Instruction::Add:
    case Instruction::Sub: {
      Val A = Op(0), B = Op(1);
      if (A.Kind != Val::Linear || B.Kind != Val::Linear)
        return {};
      A.L.add(B.L, I.getOpcode() == Instruction::Sub ? APInt::getAllOnes(W) : One);
      return A;
    }
    case Instruction::And: {
      Val A = Op(0), B = Op(1);
      if (W > 1)
        return {};
      if (A.isConst())
        return A.L.C.isZero() ? A : B;
      return B.isConst() ? (B.L.C.isZero() ? B : A) : Val();
    }
    case Instruction::Xor: {
      Val A = Op(0), B = Op(1);
      if (W > 1 || !B.isConst())
        return {};
      return B.L.C.isZero() ? A : inverted(A);
    }
    case Instruction::Mul:
    case Instruction::Shl: {
      Val A = Op(0), B = Op(1);
      if (A.Kind != Val::Linear || !B.isConst() || (I.getOpcode() == Instruction::Shl && B.L.C.uge(W)))
        return {};
      Lin R(APInt(W, 0));
      R.add(A.L, I.getOpcode() == Instruction::Shl ? One.shl(B.L.C) : B.L.C);
      return Val::linear(R);
    }
    case Instruction::Trunc: {
      Val A = Op(0);
      return A.Kind == Val::Linear ? Val::linear(A.L.trunc(W)) : Val();
    }
    case Instruction::PtrToInt: {
      Val A = Op(0);
      return A.Kind == Val::Linear && W == 64 ? A : Val();
    }
    case Instruction::Select: {
      Val C = Op(0), A = Op(1), B = Op(2);
      if (C.isConst())
        return C.L.C.isZero() ? B : A;
      if (W == 1 && A.isConst() && B.isConst() && A.L.C != B.L.C)
        return A.L.C.isZero() ? inverted(C) : C;
      if (A.Kind == Val::Linear && B.Kind == Val::Linear && A.L == B.L)
        return A;
      return {};
    }
    case Instruction::Freeze: {
      Val A = Op(0);
      return A.isConst() || isGuaranteedNotToBePoison(I.getOperand(0)) ? A : Val();
    }
    default:
      return {};
    }
  }

  bool harmless(CallInst &C) {
    if (auto *I = dyn_cast<IntrinsicInst>(&C))
      switch (I->getIntrinsicID()) {
      case Intrinsic::assume:
      case Intrinsic::lifetime_start:
      case Intrinsic::lifetime_end:
      case Intrinsic::experimental_noalias_scope_decl:
      case Intrinsic::donothing:
        return true;
      default:
        return I->doesNotAccessMemory() && I->willReturn() && I->doesNotThrow() && !I->isConvergent();
      }
    return false;
  }

  bool run() {
    BasicBlock *H = L.getHeader(), *B = H, *From = nullptr;
    SmallPtrSet<BasicBlock *, 16> Seen;
    for (;;) {
      if (!Seen.insert(B).second)
        return fail("a turn passes a block twice");
      for (Instruction &I : *B) {
        Path.push_back(&I);
        if (auto *P = dyn_cast<PHINode>(&I)) {
          if (B != H)
            Known[P] = get(P->getIncomingValueForBlock(From));
          continue;
        }
        if (I.isTerminator())
          break;
        if (F.count(&I)) {
          if (auto *X = dyn_cast<LoadInst>(&I); X && !X->isSimple())
            return fail("a load that is atomic or volatile");
          else if (X)
            Loads.push_back({X, get(X->getPointerOperand()), Val::constant(F.lookup(&I))});
          else
            return fail("only loads can be fixed");
          continue;
        }
        if (auto *X = dyn_cast<LoadInst>(&I)) {
          if (!X->isSimple())
            return fail("a load that is atomic or volatile");
          Val A = get(X->getPointerOperand()), V = load(*X, A);
          if (!V.isConst()) {
            if (unsigned W = widthOf(X->getType())) { // some value, the same wherever this turn uses it
              V = Val::constant(APInt(W, 0));
              V.L.add(X, APInt(W, 1));
            }
            Loads.push_back({X, A, V});
          }
          Known[X] = V;
          continue;
        }
        if (auto *X = dyn_cast<StoreInst>(&I)) {
          if (!X->isSimple())
            return fail("a store that is atomic or volatile");
          Stores.push_back({X, get(X->getPointerOperand()), get(X->getValueOperand())});
          continue;
        }
        if (auto *C = dyn_cast<CallInst>(&I); C && !harmless(*C))
          return fail("a call");
        else if (!C && (I.mayReadOrWriteMemory() || I.mayThrow() || !I.willReturn()))
          return fail("an instruction with side effects");
        if (!I.getType()->isVoidTy())
          Known[&I] = eval(I);
      }
      BasicBlock *To = nullptr;
      Instruction *T = B->getTerminator();
      if (auto *U = dyn_cast<UncondBrInst>(T))
        To = U->getSuccessor(0);
      else if (auto *C = dyn_cast<CondBrInst>(T)) {
        Val V = get(C->getCondition());
        BasicBlock *Yes = C->getSuccessor(0), *No = C->getSuccessor(1);
        if (V.isConst())
          To = V.L.C.isZero() ? No : Yes;
        else if (V.Kind != Val::Compare)
          return fail("a branch on something that is not known");
        else if (L.contains(Yes) == L.contains(No))
          return fail("a counter decides between two ways through the loop");
        else {
          bool Leaves = L.contains(No);
          Exit E{Leaves ? V.P : CmpInst::getInversePredicate(V.P), V.L, V.R};
          Exits.push_back(E);
          To = Leaves ? No : Yes;
        }
      } else if (auto *S = dyn_cast<SwitchInst>(T)) {
        Val V = get(S->getCondition());
        if (!V.isConst())
          return fail("a switch on something that is not known");
        To = S->findCaseValue(ConstantInt::get(S->getContext(), V.L.C))->getCaseSuccessor();
      } else
        return fail("a terminator that is not a branch");
      From = B;
      if (!L.contains(To)) {
        Left = To;
        return true;
      }
      if (To == H)
        break;
      B = To;
    }
    for (PHINode &P : H->phis())
      Next.push_back({&P, get(P.getIncomingValueForBlock(From))});
    return true;
  }
};

// -- scan ---------------------------------------------------------------------------------------------------------

// The change of every header phi in one turn. Those in `State` are allowed to change in other ways.
bool steps(const Turn &T, Steps &Out, SmallVectorImpl<PHINode *> *State = nullptr) {
  for (auto &[P, V] : T.Next) {
    unsigned W = widthOf(P->getType());
    if (W && V.Kind == Val::Linear) {
      Lin D = V.L;
      D.add(P, APInt::getAllOnes(W));
      if (D.isConst()) {
        Out.set(P, D.C);
        continue;
      }
    }
    if (!State)
      return false;
    State->push_back(P);
  }
  return true;
}

bool sameSteps(const Steps &A, const Steps &B) {
  return A.size() == B.size() && std::equal(A.begin(), A.end(), B.begin(), [](auto &X, auto &Y) { return X.first == Y.first && X.second == Y.second; });
}

bool isAddress(const Val &V) { return V.Kind == Val::Linear && LinearEmitter::isAddress(V.L); }

// `Size` bytes from this address on may be read. It is one pointer that does not change in the loop. That its object may have
// been freed since the function began does not matter: the turns that are skipped read from it.
bool readable(const Lin &X, uint64_t Size, const Function &F) {
  bool Null = false;
  return X.T.size() == 1 && X.C.isZero() && !(isa<Instruction>(X.T[0].first) && isa<PHINode>(X.T[0].first)) &&
         X.T[0].first->getPointerDereferenceableBytes(F.getDataLayout(), Null, nullptr) >= Size && !Null;
}

// Whether the kernels of a loop in this function stand somewhere else, as in evis_seq_parsers.cpp. Asked before anything is changed.
bool keepsKernelsFar(const Site &S) {
  size_t Loops = 0;
  for (const Loop *L : S.LI)
    Loops += L->getLoopsInPreorder().size();
  return Loops > 1 && S.F.getParent()->getTargetTriple().isOSBinFormatELF();
}

std::string scanText(const ScanClass &C) {
  std::string Text = kScan;
  for (size_t At; (At = Text.find("@CLASS@")) != std::string::npos;)
    Text.replace(At, 7, C.Text);
  return Text;
}

// The proved text as a function of its own: i64 (ptr from, i64 turns), with the rows behind the code. It gives back all general registers but the
// result, which is what preserve_most asks for and more than the C convention does. Neither of them promises a vector register to the caller, and
// both expect clean upper halves, so it does not matter what is live there.
std::string farScanBody(const ScanClass &C, ArrayRef<std::string> Tables) {
  std::string Before = "\n    push rcx\n    push rdx\n", Behind;
  for (unsigned I = 0; I < Tables.size(); ++I) {
    const std::string N = std::to_string(I);
    Before += "    vbroadcasti128 ymm" + std::to_string(3 + I) + ", xmmword ptr [rip + .Lrow" + N + "]\n";
    Behind += ".Lrow" + N + ":\n    .byte ";
    for (unsigned J = 0; J < 16; ++J)
      Behind += (J ? "," : "") + std::to_string(uint8_t(Tables[I][J]));
    Behind += "\n";
  }
  return Before + scanText(C) + "    pop rdx\n    pop rcx\n    vzeroupper\n    ret\n" + (Behind.empty() ? "" : "    .p2align 4\n" + Behind);
}

CallInst *farScan(IRBuilder<> &B, const ScanClass &C, ArrayRef<std::string> Tables, Value *From, Value *Turns) {
  const std::string Body = farScanBody(C, Tables);
  auto *T = FunctionType::get(B.getInt64Ty(), {B.getPtrTy(), B.getInt64Ty()}, false);
  // In a COMDAT, on a cache line. The name has the hash of the text in it, so two copies with the same name are the same.
  Function *K = emitAsmKernelFunction(*B.GetInsertBlock()->getModule(), std::string("evis_seq_scan_") + C.Name + "_" + sha256Hex(Body).substr(0, 16), Body, T);
  K->setCallingConv(CallingConv::PreserveMost);
  K->addFnAttr(OutlinedAttr);
  CallInst *R = B.CreateCall(K, {From, Turns});
  R->setCallingConv(CallingConv::PreserveMost);
  return R;
}

// Do the 256 bytes at `Base` have the values that `Want` gives? Entries without a value may be anything.
Value *tableHolds(IRBuilder<> &B, Value *Base, function_ref<std::optional<uint8_t>(unsigned)> Want) {
  Value *Differs = nullptr;
  auto *V32 = FixedVectorType::get(B.getInt8Ty(), 32);
  for (unsigned J = 0; J < 256; J += 32) {
    SmallVector<uint8_t, 32> Value_, Mask;
    for (unsigned X = J; X < J + 32; ++X) {
      auto W = Want(X);
      Value_.push_back(W.value_or(0)), Mask.push_back(W ? 255 : 0);
    }
    if (all_of(Mask, [](uint8_t X) { return X == 0; }))
      continue;
    Value *X = B.CreateAlignedLoad(V32, B.CreateConstGEP1_64(B.getInt8Ty(), Base, J), Align(1));
    X = B.CreateXor(X, ConstantDataVector::get(B.getContext(), Value_)); // folds away for zeros
    X = B.CreateAnd(X, ConstantDataVector::get(B.getContext(), Mask));
    Differs = Differs ? B.CreateOr(Differs, X) : X;
  }
  auto *I256 = B.getIntNTy(256);
  return B.CreateICmpEQ(B.CreateBitCast(Differs, I256), ConstantInt::get(I256, 0));
}

// What LLVM knows about the number of turns
struct Length {
  unsigned Most = 0;  // it is never more than this. 0 if LLVM does not know
  bool Whole = false; // it depends on one number, and that does not move with a loop around this one: the length of a text, searched from its beginning
};

Length lengthOf(const Site &S) {
  TargetLibraryInfoImpl Impl(S.F.getParent()->getTargetTriple());
  TargetLibraryInfo TLI(Impl, &S.F);
  AssumptionCache AC(S.F);
  ScalarEvolution SE(S.F, TLI, AC, S.DT, S.LI);
  struct Numbers { // in a formula
    const Loop &L;
    SmallPtrSet<const Value *, 4> All;
    bool Move = false;
    bool follow(const SCEV *X) {
      if (auto *U = dyn_cast<SCEVUnknown>(X)) {
        All.insert(U->getValue());
        auto *P = dyn_cast<PHINode>(U->getValue());
        for (const Loop *Outer = L.getParentLoop(); P && Outer; Outer = Outer->getParentLoop())
          Move |= P->getParent() == Outer->getHeader();
      }
      Move |= isa<SCEVAddRecExpr>(X);
      return true;
    }
    bool isDone() const { return false; }
  } N{S.L, {}};
  unsigned Counted = 0;
  SmallVector<BasicBlock *, 4> Exits;
  S.L.getExitingBlocks(Exits);
  for (BasicBlock *B : Exits)
    if (const SCEV *X = SE.getExitCount(&S.L, B); !isa<SCEVCouldNotCompute>(X)) {
      ++Counted;
      visitAll(X, N);
    }
  return {SE.getSmallConstantMaxTripCount(&S.L), Counted == 1 && N.All.size() == 1 && !N.Move};
}

bool scan(Site &S) {
  Function &F = S.F;
  Loop &L = S.L;
  if (!S.Features.has(Feat_AVX2 | Feat_BMI | Feat_BMI2))
    return S.fail("the function is not compiled for AVX2 and BMI2");
  const std::string Class = S.Entry->paramStr("class");
  const ScanClass *C = find_if(kClasses, [&](const ScanClass &X) { return Class == X.Name; });
  if (C == std::end(kClasses))
    return S.fail("no such class of bytes");
  SmallVector<std::string, 6> Tables;
  for (const std::string &X : S.Entry->paramStrList("tables")) {
    std::string Row;
    if (X.size() != 32 || !tryGetFromHex(X, Row))
      return S.fail("a table that is not 16 bytes");
    Tables.push_back(Row);
  }
  if (Tables.size() != C->Tables || !wellFormed(C->Name, Tables))
    return S.fail("the tables do not fit the class");

  // The byte, and if the plan names a second load: the entry of a table that this module does not define. Then the program
  // checks that the entries of all bytes to be skipped have the value that the plan expects.
  LoadInst *Load = S.Loads.empty() || S.Loads.size() > 2 ? nullptr : S.Loads[0], *Foreign = S.Loads.size() == 2 ? S.Loads[1] : nullptr;
  int64_t Expected = S.Entry->paramInt("entry", 0);
  std::optional<Lin> Table;
  if (S.Loads.size() == 2 && (!Foreign || !L.contains(Foreign) || !Foreign->getType()->isIntegerTy(8) || Foreign == Load || Expected < 0 || Expected > 255))
    return S.fail("there is no table entry of one byte where the plan says");
  if (!Load || !L.contains(Load) || !Load->getType()->isIntegerTy(8) || Load->getPointerAddressSpace())
    return S.fail("there is no load of one byte where the plan says");
  const Length Known = lengthOf(S);
  if (Known.Most && Known.Most < S.Entry->min())
    return S.fail("it never takes enough turns");

  Counted N;
  Steps First;
  std::optional<Lin> Address;
  unsigned Idle = 0;
  for (unsigned B = 0; B < 256; ++B) {
    if (!skips(C->Name, Tables, B))
      continue;
    Fixed Given;
    Given.insert({Load, APInt(8, B)});
    if (Foreign)
      Given.insert({Foreign, APInt(8, Expected)});
    Turn T(L, Given, F.getDataLayout());
    if (!T.Why.empty())
      return S.fail("byte " + Twine(B) + ": " + T.Why);
    if (Foreign) {
      if (T.Loads.size() != 2 || T.Loads[1].I != Foreign || !isAddress(T.Loads[1].Address))
        return S.fail("byte " + Twine(B) + " does not look into the table");
      Lin Base = T.Loads[1].Address.L;
      Base.C -= B;
      if (!Table)
        Table = Base;
      if (!(*Table == Base))
        return S.fail("byte " + Twine(B) + " does not select its own entry of the table");
      T.Loads.pop_back();
    }
    if (T.Left)
      return S.fail("byte " + Twine(B) + " leaves the loop");
    if (!T.Stores.empty())
      return S.fail("byte " + Twine(B) + " writes");
    if (T.Loads.size() != 1 || T.Loads[0].I != Load || !isAddress(T.Loads[0].Address))
      return S.fail("byte " + Twine(B) + " reads something else");
    Steps Mine;
    if (!steps(T, Mine))
      return S.fail("byte " + Twine(B) + " changes a value that is not a counter");
    if (!Idle++) {
      First = Mine;
      Address = T.Loads[0].Address.L;
    } else if (!(*Address == T.Loads[0].Address.L) ||
               !sameSteps(Mine, First))
      return S.fail("byte " + Twine(B) + " moves the counters differently");
    if (!N.add(T.Exits, Mine, L))
      return S.fail(N.Why);
  }
  if (!Idle)
    return S.fail("no byte is idle");
  auto Step = stepOf(*Address, First, L);
  if (!Step || !Step->isOne())
    return S.fail("the loop does not walk forward byte by byte");
  if (Foreign && !readable(*Table, 256, F))
    return S.fail("the table is not known to have 256 bytes");

  const int64_t Count = S.Entry->paramInt("peel", 0);
  const bool EveryTurn = S.Entry->paramBool("every_turn");
  if (Count < 0 || Count > 64)
    return S.fail("no such number of turns to peel");
  if (Count && !LoopGuard::canPeelLoop(L, S.Why))
    return false;

  LLVMContext &X = F.getContext();
  DebugLoc Where = Load->getDebugLoc();
  const bool Far = keepsKernelsFar(S);
  // Does the length come before the copies? Only if a counter knows it there. A test that is the same in every turn says nothing about it.
  const bool Sized = Count && Known.Whole && any_of(N.Bounds, [](const Bound &E) { return E.Kind == Bound::Equal || E.Kind == Bound::Down || E.Kind == Bound::Up; });
  // With `Sized`, `min` is asked for in front of the copies, and behind them stands what is left of it. Asked again it must be: a copy may go on
  // behind a byte that matters, and such a turn may move the counters by more. The kernel needs one turn at least.
  const int64_t Least = Sized ? std::max<int64_t>(S.Entry->min() - Count, 1) : S.Entry->min();
  // Now, while the LoopInfo still knows the loop. With `Sized` every short text falls into it, past what would fill it up to a cache line.
  LoopGuard::markLoweredLoop(L, /*DisableVectorize=*/true, /*DisableUnroll=*/true, /*AlignBytes=*/Sized ? 0 : 64);
  LoopGuard::Peeled Front;
  if (Count)
    Front = LoopGuard::peelLoop(L, unsigned(Count), S.DT, S.LI);
  LoopGuard::PreheaderFork P(L, EveryTurn && !Count);
  IRBuilder<> B(P.Test->getTerminator());
  B.SetCurrentDebugLocation(Where);
  LinearEmitter M{B, P.At};
  Value *Turns = N.emit(M), *Ok = B.CreateICmpUGE(Turns, B.getInt64(Least));
  BasicBlock *Fast = BasicBlock::Create(X, "evis.scan", &F, P.Rest), *First32 = Fast, *End = Fast;
  B.SetInsertPoint(Fast);
  if (Foreign) {
    First32 = BasicBlock::Create(X, "evis.table", &F, Fast), End = BasicBlock::Create(X, "evis.end", &F, P.Rest);
    B.SetInsertPoint(First32);
    Value *Good = tableHolds(B, M.pointer(*Table), [&](unsigned C) -> std::optional<uint8_t> {
      return skips(Class, Tables, C) ? std::optional<uint8_t>(Expected) : std::nullopt;
    });
    B.CreateCondBr(Good, Fast, End);
    B.SetInsertPoint(Fast);
  }
  Value *From = M.pointer(*Address);
  CallInst *K;
  if (Far) {
    K = farScan(B, *C, Tables, From, Turns);
  } else {
    std::string Constraints = "={rax},{rdi},{rsi}";
    SmallVector<Value *, 8> Args{From, Turns};
    SmallVector<Type *, 8> Types{B.getPtrTy(), B.getInt64Ty()};
    auto *V32 = FixedVectorType::get(B.getInt8Ty(), 32);
    for (unsigned I = 0; I < Tables.size(); ++I) {
      SmallVector<Constant *, 32> Bytes;
      for (unsigned J = 0; J < 32; ++J)
        Bytes.push_back(B.getInt8(uint8_t(Tables[I][J & 15])));
      Args.push_back(ConstantVector::get(Bytes));
      Types.push_back(V32);
      Constraints += ",{ymm" + std::to_string(3 + I) + "}";
    }
    // `memory` and the side effect are for the code generator. It does not look at what the call says about memory: without them the scan is an
    // instruction on registers, and the scheduler puts it in front of a store that it has to see.
    Constraints += std::string(",~{rcx},~{rdx},") + C->Clobber + ",~{memory},~{dirflag},~{fpsr},~{flags}";
    auto *Type = FunctionType::get(B.getInt64Ty(), Types, false);
    K = B.CreateCall(Type, InlineAsm::get(Type, scanText(*C), Constraints, /*hasSideEffects=*/true, false, InlineAsm::AD_Intel), Args);
  }
  K->setOnlyReadsMemory();
  K->setDoesNotThrow();
  K->addFnAttr(Attribute::WillReturn);
  Value *Skipped = K;
  if (Foreign) {
    B.CreateBr(End);
    B.SetInsertPoint(End);
    PHINode *Both = B.CreatePHI(B.getInt64Ty(), 2);
    Both->addIncoming(B.getInt64(0), First32), Both->addIncoming(K, Fast);
    Skipped = Both;
  }
  SmallVector<Value *, 8> Moved = P.close(Ok, First32, End, Skipped, First);
  if (Sized) {
    BasicBlock *Before = Front.Phis[0]->getIncomingBlock(0u); // nobody else comes to the first copy yet
    Now Start;
    for (auto [Q, M] : zip_equal(Front.Phis, P.Merged))
      Start[M.first] = Q->getIncomingValue(0u);
    Instruction *Old = Before->getTerminator();
    IRBuilder<> A(Old);
    A.SetCurrentDebugLocation(Where);
    // Who has no more turns than there are copies never gets behind them.
    Value *Long = A.CreateICmpUGE(N.emit(LinearEmitter{A, Start}), A.getInt64(std::max<int64_t>(S.Entry->min(), Count + 1)));
    A.CreateCondBr(Long, Front.First, P.Rest);
    Old->eraseFromParent();
    for (auto &[Phi, M] : P.Merged)
      M->addIncoming(Start.lookup(Phi), Before);
  }
  if (Count && EveryTurn) {
    // This loop goes on after a byte that matters, so there may be more to skip behind it. Back to the first copy, but only if
    // the kernel was worth its cost this time and enough is left for another go. A text full of such bytes stays scalar.
    Instruction *Old = End->getTerminator();
    IRBuilder<> A(Old);
    A.SetCurrentDebugLocation(Where);
    Value *Paid = A.CreateICmpUGE(Skipped, A.getInt64(S.Entry->paramInt("paid", 16)));
    Value *More = A.CreateICmpUGE(A.CreateSub(Turns, Skipped), A.getInt64(S.Entry->min() + Count));
    A.CreateCondBr(A.CreateAnd(Paid, More), Front.First, P.Rest);
    Old->eraseFromParent();
    for (auto [Q, V] : zip_equal(Front.Phis, Moved))
      Q->addIncoming(V, End);
  }
  return true;
}

// -- limbs --------------------------------------------------------------------------------------------------------

APInt sample(std::mt19937_64 &R, unsigned W) {
  static const uint64_t Edge[] = {0, 1, 2, 0x7fffffffffffffff, 0x8000000000000000, 0xfffffffffffffffe, 0xffffffffffffffff};
  uint64_t V = R() % 4 ? R() : Edge[R() % std::size(Edge)];
  return APInt(64, V).zextOrTrunc(W);
}

// i64 (ptr acc, ptr b, i64 c, i64 n, i64 carry). In a COMDAT, so that every codegen unit can bring a copy. The old plugin had a plain global
// symbol, and two units with limbs in them did not link.
Function *mulAcc(Module &M) {
  Type *I64 = Type::getInt64Ty(M.getContext()), *Ptr = PointerType::get(M.getContext(), 0);
  Function *K = emitAsmKernelFunction(M, "evis_seq_mul_acc_" + sha256Hex(kMulAcc).substr(0, 16), kMulAcc, FunctionType::get(I64, {Ptr, Ptr, I64, I64, I64}, false));
  K->setOnlyAccessesArgMemory();
  return K;
}

bool limbs(Site &S) {
  Function &F = S.F;
  Loop &L = S.L;
  if (!S.Features.has(Feat_ADX | Feat_BMI2 | Feat_64Bit))
    return S.fail("the function is not compiled for ADX and BMI2");
  if (!F.getParent()->getTargetTriple().isOSBinFormatELF()) // the kernel is a function of the System V convention in a section of ELF
    return S.fail("not an ELF target");
  const Fixed Nothing;
  Turn T(L, Nothing, F.getDataLayout());
  if (!T.Why.empty() || T.Left)
    return S.fail("a turn: " + T.Why);
  Steps Mine;
  SmallVector<PHINode *, 2> State;
  steps(T, Mine, &State);
  if (State.size() != 1 || !State[0]->getType()->isIntegerTy(64))
    return S.fail("not one carry of 64 bits");
  if (T.Loads.size() != 2 || T.Stores.size() != 1)
    return S.fail("not two loads and one store");
  Access &St = T.Stores[0];
  for (Access *A : {&T.Loads[0], &T.Loads[1], &St}) {
    auto Step = isAddress(A->Address) ? stepOf(A->Address.L, Mine, L) : std::nullopt;
    if (!Step || *Step != 8)
      return S.fail("an access that does not walk limb by limb");
  }
  if (!cast<StoreInst>(St.I)->getValueOperand()->getType()->isIntegerTy(64))
    return S.fail("the store is not a limb");
  bool Swap = T.Loads[1].Address.L == St.Address.L;
  Access &Acc = T.Loads[Swap], &By = T.Loads[!Swap];
  if (!(Acc.Address.L == St.Address.L) || !Acc.I->getType()->isIntegerTy(64) || !By.I->getType()->isIntegerTy(64))
    return S.fail("the loop does not update a number in place");
  Counted N;
  if (!N.add(T.Exits, Mine, L))
    return S.fail(N.Why);
  if (N.Bounds.empty())
    return S.fail("the loop has no counter");

  // The multiplier: the one value from outside that is neither part of an address nor of an exit test.
  SmallPtrSet<Value *, 8> Known;
  auto Note = [&](const Lin &X) {
    for (auto &[V, K] : X.T)
      Known.insert(V);
  };
  for (Access *A : {&T.Loads[0], &T.Loads[1], &St})
    Note(A->Address.L);
  for (const Exit &E : T.Exits)
    Note(E.A), Note(E.B);
  SetVector<Value *> Outside;
  for (const Instruction *I : T.Path)
    if (!isa<PHINode>(I))
      for (Value *V : I->operands())
        if (!isa<Constant>(V) && !isa<BasicBlock>(V) && !isa<MetadataAsValue>(V) && L.isLoopInvariant(V) && !Known.count(V))
          Outside.insert(V);
  if (Outside.size() != 1)
    return S.fail("not one multiplier");
  Value *By64 = Outside[0], *Factor = By64;
  if (auto *Z = dyn_cast<ZExtInst>(By64); Z && Z->getType()->isIntegerTy(128))
    Factor = Z->getOperand(0);
  if (!Factor->getType()->isIntegerTy(64))
    return S.fail("the multiplier is not a limb");

  std::mt19937_64 R(20261223);
  for (unsigned I = 0; I < 4000; ++I) {
    APInt A = sample(R, 64), X = sample(R, 64), C = sample(R, 64), Carry = sample(R, 64);
    Fixed Given;
    Given.insert({Acc.I, A});
    Given.insert({By.I, X});
    Given.insert({State[0], Carry});
    Given.insert({By64, C.zextOrTrunc(By64->getType()->getIntegerBitWidth())});
    Turn U(L, Given, F.getDataLayout());
    if (!U.Why.empty() || U.Left || U.Stores.size() != 1)
      return S.fail("a turn with numbers: " + U.Why);
    APInt Sum = X.zext(128) * C.zext(128) + A.zext(128) + Carry.zext(128);
    const auto *Next = find_if(U.Next, [&](auto &Y) { return Y.first == State[0]; });
    if (!U.Stores[0].Value.isConst() || U.Stores[0].Value.L.C != Sum.trunc(64) || !Next->second.isConst() ||
        Next->second.L.C != Sum.lshr(64).trunc(64))
      return S.fail("the loop does not compute acc + b * c + carry");
  }

  DebugLoc Where = St.I->getDebugLoc();
  LoopGuard::markLoweredLoop(L);
  LoopGuard::PreheaderFork P(L, /*EveryTurn=*/false);
  IRBuilder<> B(P.Test->getTerminator());
  B.SetCurrentDebugLocation(Where);
  LinearEmitter M{B, P.At};
  // The clamp keeps Size from wrapping: 2^61 turns would be 0 bytes, and whatever overlaps would pass for apart. The loop does the turns above it.
  Value *Turns = B.CreateBinaryIntrinsic(Intrinsic::umin, N.emit(M), B.getInt64(int64_t(1) << 56)), *Long = B.CreateICmpUGE(Turns, B.getInt64(S.Entry->min()));
  Value *A = M.pointer(Acc.Address.L), *X = M.pointer(By.Address.L), *Size = B.CreateShl(Turns, 3);
  Value *Ok = B.CreateAnd(Long, B.CreateOr(B.CreateICmpEQ(A, X), emitApart(B, A, Size, X, Size)));
  BasicBlock *Fast = BasicBlock::Create(F.getContext(), "evis.limbs", &F, P.Rest);
  B.SetInsertPoint(Fast);
  CallInst *Carry = B.CreateCall(mulAcc(*F.getParent()), {A, X, Factor, Turns, P.At[State[0]]});
  DenseMap<PHINode *, Value *> States;
  States[State[0]] = Carry;
  P.close(Ok, Fast, Fast, Turns, Mine, States);
  return true;
}

// -- kernels in LLVM IR -------------------------------------------------------------------------------------------
//
// One block of turns each. `EvisSeqKernelsPass` puts every one of them into a function of its own; proofs.py compiles those
// and proves the machine code, for all inputs.

using IR = IRBuilder<>;

Constant *bytes(IR &B, ArrayRef<uint8_t> Row, unsigned Lanes = 2) {
  SmallVector<uint8_t, 32> All;
  for (unsigned I = 0; I < Lanes; ++I)
    All.append(Row.begin(), Row.end());
  return ConstantDataVector::get(B.getContext(), All);
}
Value *x86(IR &B, Intrinsic::ID I, ArrayRef<Value *> Args) { return B.CreateIntrinsic(I, {}, Args); }
Type *vec(IR &B, unsigned N, unsigned W) { return FixedVectorType::get(B.getIntNTy(W), N); }

// 32 hex digits to 16 bytes. `Bad` has a bit for every byte that is no digit.
struct HexBlock {
  Value *Out, *Bad;
};
HexBlock hexDecodeBlock(IR &B, Value *V) {
  uint8_t Rows[16] = {}, Bits[16] = {}, Add[16] = {};
  for (unsigned C = 0; C < 128; ++C)
    if (isHexDigit(C))
      Rows[C & 15] |= 1 << (C >> 4);
  for (unsigned H = 0; H < 8; ++H)
    Bits[H] = 1 << H;
  Add[4] = Add[6] = 9;
  Value *High = B.CreateLShr(V, B.CreateVectorSplat(32, B.getInt8(4)));
  Value *Row = x86(B, Intrinsic::x86_avx2_pshuf_b, {bytes(B, Rows), V}); // 0 for bytes from 0x80 on
  Value *Bit = x86(B, Intrinsic::x86_avx2_pshuf_b, {bytes(B, Bits), High});
  Value *Bad = B.CreateICmpEQ(B.CreateAnd(Row, Bit), Constant::getNullValue(V->getType()));
  Value *Digit = B.CreateAdd(B.CreateAnd(V, B.CreateVectorSplat(32, B.getInt8(15))),
                             x86(B, Intrinsic::x86_avx2_pshuf_b, {bytes(B, Add), High}));
  Value *Pairs = x86(B, Intrinsic::x86_avx2_pmadd_ub_sw, {Digit, bytes(B, {16, 1}, 16)});
  return {B.CreateTrunc(Pairs, vec(B, 16, 8)), B.CreateBitCast(Bad, B.getInt32Ty())};
}

// 16 bytes to 32 digits out of a table of 16.
Value *hexEncodeBlock(IR &B, Value *V, Value *Table) {
  Value *W = B.CreateZExt(V, vec(B, 16, 16));
  Value *Nibbles = B.CreateOr(B.CreateShl(W, B.CreateVectorSplat(16, B.getInt16(8))), B.CreateLShr(W, B.CreateVectorSplat(16, B.getInt16(4))));
  Nibbles = B.CreateAnd(B.CreateBitCast(Nibbles, vec(B, 32, 8)), B.CreateVectorSplat(32, B.getInt8(15)));
  SmallVector<int, 32> Twice;
  for (int I = 0; I < 32; ++I)
    Twice.push_back(I & 15);
  return x86(B, Intrinsic::x86_avx2_pshuf_b, {B.CreateShuffleVector(Table, Twice), Nibbles});
}

// Eight turns of a[j] += x[4 t + j], b[j] += a[j] over four lanes. The upper halves of A and S hold a second share of
// a[j] and b[j]; Later collects the sums of A that b still has to get 8 times.
struct SumBlock {
  Value *A, *S, *Later;
};
SumBlock adler4Block(IR &B, Value *V, SumBlock Now) {
  V = x86(B, Intrinsic::x86_avx2_pshuf_b, {V, bytes(B, {0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15})});
  SmallVector<uint8_t, 32> Weights;
  for (unsigned I = 0; I < 32; ++I)
    Weights.push_back((I < 16 ? 8 : 4) - I % 4); // byte I now belongs to turn (I < 16 ? 0 : 4) + I % 4
  Value *Ones = B.CreateVectorSplat(16, B.getInt16(1)), *One8 = B.CreateVectorSplat(32, B.getInt8(1));
  auto Sum = [&](Value *W) {
    return x86(B, Intrinsic::x86_avx2_pmadd_wd, {x86(B, Intrinsic::x86_avx2_pmadd_ub_sw, {V, W}), Ones});
  };
  return {B.CreateAdd(Now.A, Sum(One8)), B.CreateAdd(Now.S, Sum(ConstantDataVector::get(B.getContext(), Weights))),
          B.CreateAdd(Now.Later, Now.A)};
}

// Eight turns of the bitwise CRC-32C over one byte each.
Value *crc32cStep(IR &B, Value *Crc, Value *Byte) { return x86(B, Intrinsic::x86_sse42_crc32_32_8, {Crc, Byte}); }

Value *crc32cBlock(IR &B, Value *Crc, Value *Eight) {
  return B.CreateTrunc(x86(B, Intrinsic::x86_sse42_crc32_64_64, {B.CreateZExt(Crc, B.getInt64Ty()), Eight}), B.getInt32Ty());
}

// -- folding a CRC by carry-less multiplication --
//
// For any polynomial of 8 to 64 bits and both bit orders. A register of w bits is kept in one of 64: a CRC of w bits modulo P is
// one of 64 bits modulo P * x^(64 - w). So there is one kernel, and all of its constants are powers of x modulo that
// polynomial, computed here.
//
// Four lanes of 128 bits hold a message of 64 bytes whose CRC, from 0, is the CRC of everything read so far. A block of 64 more
// bytes D turns the message A into A * x^512 + D, and each half of a lane may be multiplied by x^k mod P in place of x^k. At the end
// the lanes are folded into one, and that is reduced after Barrett.
//
// `Msb`: the first bit of the message is the highest of a lane, so bytes are reversed when they are read. Otherwise the first bit
// is the lowest, a product of two reversed numbers comes out divided by x, and the constants make up for it.
struct CrcSpec {
  unsigned Width = 0;
  bool Lsb = false;
  uint64_t Poly = 0; // as the loop has it, without the leading term

  bool valid() const {
    return (Width == 8 || Width == 16 || Width == 32 || Width == 64) && Poly && (Width == 64 || Poly >> Width == 0);
  }
  uint64_t step(uint64_t State, uint8_t Byte) const { // one byte of the message, by definition
    const uint64_t Mask = Width == 64 ? ~uint64_t(0) : (uint64_t(1) << Width) - 1;
    State ^= Lsb ? uint64_t(Byte) : uint64_t(Byte) << (Width - 8);
    for (int I = 0; I < 8; ++I)
      State = Lsb ? State >> 1 ^ (State & 1 ? Poly : 0) : (State << 1 ^ (State >> (Width - 1) & 1 ? Poly : 0)) & Mask;
    return State;
  }
  uint64_t low() const { return Lsb ? reverseBits(Poly) : Poly << (64 - Width); } // P * x^(64 - w) without x^64, highest bit first
  uint64_t power(unsigned E) const { // x^E modulo that
    uint64_t R = 1;
    while (E--)
      R = R << 1 ^ (R >> 63 ? low() : 0);
    return R;
  }
  uint64_t factor(unsigned E) const { return Lsb ? reverseBits(power(E - 1)) : power(E); } // multiplies half a lane by x^E
  uint64_t quotient() const { // x^128 / P without x^64
    uint64_t Q = 0, R = low();
    for (int I = 0; I < 64; ++I) {
      Q = Q << 1 | R >> 63;
      R = R << 1 ^ (R >> 63 ? low() : 0);
    }
    return Q;
  }
};

struct CrcFold {
  IR &B;
  CrcSpec C;
  bool Wide; // two registers of 256 bits instead of four of 128
  using Lanes = SmallVector<Value *, 4>;

  unsigned registers() const { return Wide ? 2 : 4; }
  unsigned bytesEach() const { return Wide ? 32 : 16; }
  Type *lane(bool W) const { return vec(B, W ? 4 : 2, 64); }

  Constant *pair(uint64_t Low, uint64_t High, bool W) const {
    SmallVector<uint64_t, 4> K{Low, High};
    if (W)
      K.append({Low, High});
    return ConstantDataVector::get(B.getContext(), K);
  }
  Value *times(Value *X, Value *Y, unsigned Halves, bool W) const {
    return x86(B, W ? Intrinsic::x86_pclmulqdq_256 : Intrinsic::x86_pclmulqdq, {X, Y, B.getInt8(uint8_t(Halves))});
  }
  // The same lanes, `Bits` further to the front of the message.
  Value *ahead(Value *X, unsigned Bits, bool W) const {
    uint64_t First = C.factor(Bits + 64), Second = C.factor(Bits);
    Constant *K = C.Lsb ? pair(First, Second, W) : pair(Second, First, W);
    return B.CreateXor(times(X, K, 0x00, W), times(X, K, 0x11, W));
  }
  Value *half(Value *V, unsigned I) const { return B.CreateExtractElement(V, I); }

  Lanes read(function_ref<Value *(unsigned Offset, Type *)> Load) const {
    Lanes R;
    for (unsigned I = 0; I < registers(); ++I) {
      Value *V = Load(I * bytesEach(), vec(B, bytesEach(), 8));
      if (!C.Lsb) {
        SmallVector<int, 32> Turned;
        for (unsigned J = 0; J < bytesEach(); ++J)
          Turned.push_back(int(J ^ 15));
        V = B.CreateShuffleVector(V, Turned);
      }
      R.push_back(B.CreateBitCast(V, lane(Wide)));
    }
    return R;
  }
  // The first 64 bytes, with the checksum so far in front of them.
  Lanes start(Value *State, Lanes Data) const {
    Value *S = B.CreateZExt(State, B.getInt64Ty());
    if (!C.Lsb && C.Width < 64)
      S = B.CreateShl(S, 64 - C.Width);
    Data[0] = B.CreateXor(Data[0], B.CreateInsertElement(Constant::getNullValue(lane(Wide)), S, uint64_t(C.Lsb ? 0 : 1)));
    return Data;
  }
  Lanes block(Lanes Now, const Lanes &Data) const {
    for (unsigned I = 0; I < registers(); ++I)
      Now[I] = B.CreateXor(ahead(Now[I], 512, Wide), Data[I]);
    return Now;
  }
  Value *end(Lanes X) const {
    if (Wide) {
      Value *Y = B.CreateXor(ahead(X[0], 256, true), X[1]);
      X = {B.CreateShuffleVector(Y, ArrayRef<int>{0, 1}), B.CreateShuffleVector(Y, ArrayRef<int>{2, 3})};
    }
    Value *A = X[0];
    for (unsigned I = 1; I < X.size(); ++I)
      A = B.CreateXor(ahead(A, 128, false), X[I]);
    // 128 bits A stand for A * x^64 modulo P. The first half goes to where 128 bits are enough, then T = high * x^64 + low, and
    // high * x^64 is a multiple of P plus what this leaves: q = high * (x^128 / P) / x^64, and q * P is subtracted.
    Constant *Zero = Constant::getNullValue(lane(false));
    const uint64_t P0 = C.low(), Mu = C.quotient();
    if (C.Lsb) {
      Value *T = B.CreateXor(times(A, pair(C.factor(128), 0, false), 0x00, false), B.CreateShuffleVector(A, Zero, ArrayRef<int>{1, 2}));
      Constant *K = pair(reverseBits(Mu) << 1 | 1, reverseBits(P0) << 1 | 1, false); // the leading terms sit in bit 0
      Value *Q = times(T, K, 0x00, false), *Multiple = times(Q, K, 0x10, false);
      Value *R = B.CreateXor(T, Multiple);
      if (P0 & 1) // the last term of P does not fit into 64 bits
        R = B.CreateXor(R, B.CreateShuffleVector(Zero, Q, ArrayRef<int>{0, 2}));
      return B.CreateTrunc(half(R, 1), B.getIntNTy(C.Width));
    }
    Value *T = B.CreateXor(times(A, pair(0, C.factor(128), false), 0x11, false), B.CreateShuffleVector(Zero, A, ArrayRef<int>{0, 2}));
    Constant *K = pair(Mu, P0, false);
    Value *Q = B.CreateXor(T, times(T, K, 0x01, false));
    Value *R = half(B.CreateXor(T, times(Q, K, 0x11, false)), 0);
    return B.CreateTrunc(C.Width < 64 ? B.CreateLShr(R, 64 - C.Width) : R, B.getIntNTy(C.Width));
  }
};

// Reads 32 bytes of which some may lie behind the end of what the program may read. IR has no such load. Why `memory` and a side effect: see `scan`.
Value *looseLoad(IR &B, Value *P) {
  auto *T = FunctionType::get(vec(B, 32, 8), {B.getPtrTy()}, false);
  CallInst *C = B.CreateCall(T, InlineAsm::get(T, "vmovdqu $0, ymmword ptr [$1]", "=x,r,~{memory},~{dirflag},~{fpsr},~{flags}", /*hasSideEffects=*/true, false, InlineAsm::AD_Intel), {P});
  C->setOnlyReadsMemory();
  C->setDoesNotThrow();
  C->addFnAttr(Attribute::WillReturn);
  return C;
}

// -- block loops --------------------------------------------------------------------------------------------------

// The part that the block kernels share: where the new code stands, how many turns there are, and a loop over blocks.
struct Blocks {
  Site &S;
  LoopGuard::PreheaderFork P;
  IR B;
  LinearEmitter M;
  Value *Turns; // turns that no counter stops

  Blocks(Site &S, const Counted &N, DebugLoc Where) // from here on the function changes
      : S(S), P(S.L, /*EveryTurn=*/false), B(P.Test->getTerminator()), M{B, P.At}, Turns(nullptr) {
    LoopGuard::markLoweredLoop(S.L);
    B.SetCurrentDebugLocation(Where);
    // The clamp keeps sizes from wrapping when data may end the loop earlier than its counter says.
    Turns = B.CreateBinaryIntrinsic(Intrinsic::umin, N.emit(M), B.getInt64(int64_t(1) << 56));
  }
  BasicBlock *block(const Twine &Name) { return BasicBlock::Create(B.getContext(), Name, &S.F, P.Rest); }
  // The branch back in a loop over blocks. LLVM may still unroll it, as it did with the old plugin's.
  void again(Value *More, BasicBlock *Head, BasicBlock *End) { LoopGuard::markLoweredLatch(*B.CreateCondBr(More, Head, End), /*DisableVectorize=*/true, /*DisableUnroll=*/false); }
  Value *bytesOf(unsigned PerTurn) { return B.CreateMul(Turns, B.getInt64(PerTurn)); }
};

// Every value given to `Loads`, with random numbers for `State`; calls `Check` with the turn.
template <class Fn> bool trials(Site &S, ArrayRef<LoadInst *> Loads, ArrayRef<PHINode *> State, unsigned Count, Fn Check) {
  std::mt19937_64 R(20261223);
  for (unsigned I = 0; I < Count; ++I) {
    Fixed Given;
    SmallVector<APInt, 8> X, Y;
    for (unsigned J = 0; J < Loads.size(); ++J) {
      // All values of each load, first with each other one held at a digit, then all at random.
      uint64_t V = I < 256 * Loads.size() ? (I / 256 == J ? I % 256 : '0' + J) : R();
      X.push_back(APInt(64, V).trunc(Loads[J]->getType()->getIntegerBitWidth()));
      Given.insert({Loads[J], X.back()});
    }
    for (PHINode *P : State) {
      Y.push_back(sample(R, 64).trunc(P->getType()->getIntegerBitWidth()));
      Given.insert({P, Y.back()});
    }
    if (!Check(Turn(S.L, Given, S.F.getDataLayout()), X, Y))
      return false;
  }
  return true;
}

// What all turns must have in common: the counters, the exits and the addresses.
struct Common {
  Steps Moves;
  Counted Count;
  SmallVector<Lin, 8> At; // addresses of the loads, then of the stores

  bool take(Site &S, const Turn &T, ArrayRef<PHINode *> State) {
    if (!T.Why.empty())
      return S.fail("a turn: " + T.Why);
    if (T.Left)
      return S.fail("a turn leaves the loop");
    Steps Mine, All;
    SmallVector<PHINode *, 8> Other;
    steps(T, All, &Other);
    for (auto &[P, By] : All)
      if (!is_contained(State, P))
        Mine.set(P, By);
    if (!all_of(Other, [&](PHINode *P) { return is_contained(State, P); }))
      return S.fail("a value that is neither a counter nor a sum");
    SmallVector<Lin, 8> Here;
    for (const auto *List : {&T.Loads, &T.Stores})
      for (const Access &A : *List) {
        if (!isAddress(A.Address))
          return S.fail("an address that is not linear");
        Here.push_back(A.Address.L);
      }
    if (!Count.add(T.Exits, Mine, S.L))
      return S.fail(Count.Why);
    if (First) {
      First = false;
      Moves = Mine, At = Here;
      return true;
    }
    if (!sameSteps(Mine, Moves) || Here.size() != At.size() || !std::equal(Here.begin(), Here.end(), At.begin()))
      return S.fail("turns that differ in more than their data");
    return true;
  }
  // Access I moves by `Step` bytes per turn.
  bool walks(unsigned I, uint64_t Step, const Loop &L) const {
    auto X = stepOf(At[I], Moves, L);
    return X && *X == Step;
  }
  // Access J lies `Off` bytes behind access I.
  bool behind(unsigned I, unsigned J, uint64_t Off) const {
    Lin D = At[J].minus(At[I]);
    return D.isConst() && D.C == Off;
  }

private:
  bool First = true;
};

bool theseLoads(Site &S, unsigned N) {
  if (S.Loads.size() != N)
    return S.fail("another number of loads");
  for (LoadInst *I : S.Loads)
    if (!I || !S.L.contains(I) || !I->getType()->isIntegerTy(8) || I->getPointerAddressSpace())
      return S.fail("there is no load of one byte where the plan says");
  return true;
}

int digit(uint64_t C) { return C < 128 && isHexDigit(char(C)) ? int(hexDigitValue(char(C))) : -1; }

// dst[i] = digit(src[2 i]) << 4 | digit(src[2 i + 1]), and a turn without two digits leaves the loop. The plan names the
// two loads of digits. If the table that maps them is not visible in this module it names the two table loads as well;
// then the program compares the 256 bytes of the table with the expected ones before it takes the fast path.
bool hexDecode(Site &S) {
  Function &F = S.F;
  if (!S.Features.has(Feat_AVX2))
    return S.fail("the function is not compiled for AVX2");
  bool Foreign = S.Loads.size() == 4;
  if (!theseLoads(S, Foreign ? 4 : 2))
    return false;
  Common C;
  std::optional<Lin> Table;
  std::mt19937_64 R(20261223);
  for (unsigned I = 0; I < 6144; ++I) {
    // Each side through all 256 values next to a digit, then pairs of digits and pairs of anything.
    static const char Digits[] = "0123456789abcdefABCDEF";
    unsigned X = I < 256 ? I : I < 4096 ? Digits[R() % 22] : R() % 256, Y = I >= 256 && I < 512 ? I - 256 : I < 4096 ? Digits[R() % 22] : R() % 256;
    int H = digit(X), L = digit(Y);
    Fixed Given;
    Given.insert({S.Loads[0], APInt(8, X)});
    Given.insert({S.Loads[1], APInt(8, Y)});
    if (Foreign) {
      Given.insert({S.Loads[2], APInt(8, uint8_t(H))});
      Given.insert({S.Loads[3], APInt(8, uint8_t(L))});
    }
    if (H < 0 || L < 0)
      continue; // the kernel stops in front of such a turn
    Turn T(S.L, Given, F.getDataLayout());
    if (Foreign && T.Why.empty()) { // the addresses of the table loads do depend on the data
      SmallVector<Access, 4> Rest;
      for (Access &A : T.Loads) {
        int Which = A.I == S.Loads[2] ? 0 : A.I == S.Loads[3] ? 1 : -1;
        if (Which < 0) {
          Rest.push_back(A);
          continue;
        }
        if (!isAddress(A.Address))
          return S.fail("an address that is not linear");
        Lin Base = A.Address.L;
        Base.C -= Which ? Y : X;
        if (!Table)
          Table = Base;
        if (!(*Table == Base))
          return S.fail("the digits do not select an entry of one table");
      }
      if (T.Loads.size() != 4 || Rest.size() != 2)
        return S.fail("other accesses than two digits and two entries");
      T.Loads = Rest;
    }
    if (!C.take(S, T, {}))
      return false;
    if (T.Loads.size() != 2 || T.Stores.size() != 1 || T.Loads[0].I == T.Loads[1].I)
      return S.fail("other accesses than two loads and one store");
    if (T.Loads[0].I != S.Loads[0])
      return S.fail("the second digit is read first");
    const Val &V = T.Stores[0].Value;
    if (!V.isConst() || V.L.width() != 8 || V.L.C != uint64_t(H << 4 | L))
      return S.fail("the loop does not decode hex digits");
  }
  if (C.At.size() != 3 || !C.behind(0, 1, 1) || !C.walks(0, 2, S.L) || !C.walks(2, 1, S.L))
    return S.fail("the loop does not walk through its digits");
  if (Foreign && !readable(*Table, 256, F))
    return S.fail("the table is not known to have 256 bytes");

  Blocks K(S, C.Count, S.Loads[0]->getDebugLoc());
  IR &B = K.B;
  Value *Src = K.M.pointer(C.At[0]), *Dst = K.M.pointer(C.At[2]);
  Value *Ok = B.CreateAnd(B.CreateICmpUGE(K.Turns, B.getInt64(std::max<int64_t>(S.Entry->min(), 16))),
                          // A block reads its 32 digits before it writes. The loop writes dst[t] before it reads src[2 t'] with
                          // t' > t, which is another byte whenever dst <= src.
                          B.CreateOr(B.CreateICmpULE(Dst, Src), emitApart(B, Src, K.bytesOf(2), Dst, K.Turns)));
  if (Foreign)
    Ok = B.CreateAnd(Ok, emitApart(B, K.M.pointer(*Table), B.getInt64(256), Dst, K.Turns));
  BasicBlock *Fast = K.block("evis.hex"), *Edge = K.block("evis.edge"), *Body = K.block("evis.block"), *Write = K.block("evis.write"), *End = K.block("evis.end");
  B.SetInsertPoint(Fast);
  Value *Count = B.CreateLShr(K.Turns, 4);
  BasicBlock *Head = K.block("evis.head");
  Head->moveBefore(Edge);
  if (Foreign) {
    Value *Good = tableHolds(B, K.M.pointer(*Table), [](unsigned X) { return std::optional<uint8_t>(uint8_t(digit(X))); });
    B.CreateCondBr(Good, Head, End);
  } else
    B.CreateBr(Head);
  B.SetInsertPoint(Head);
  PHINode *I = B.CreatePHI(B.getInt64Ty(), 2);
  I->addIncoming(B.getInt64(0), Fast);
  Value *From = B.CreateGEP(B.getInt8Ty(), Src, B.CreateShl(I, 5));
  Value *Low = B.CreateAnd(B.CreatePtrToInt(From, B.getInt64Ty()), 4095);
  // The first of the 32 digits is certainly read by the loop, so its page exists.
  B.CreateCondBr(B.CreateICmpUGT(Low, B.getInt64(4064)), Edge, Body);
  // The block reaches into the next page. The last 32 bytes of this page show whether the loop gets there: only if
  // all digits up to the end of the page are digits.
  B.SetInsertPoint(Edge);
  Value *Shift = B.CreateSub(Low, B.getInt64(4064));
  Value *Tail = looseLoad(B, B.CreateGEP(B.getInt8Ty(), From, B.CreateNeg(Shift)));
  Value *Wrong = B.CreateLShr(hexDecodeBlock(B, Tail).Bad, B.CreateTrunc(Shift, B.getInt32Ty()));
  B.CreateCondBr(B.CreateICmpEQ(Wrong, B.getInt32(0)), Body, End);
  B.SetInsertPoint(Body);
  HexBlock H = hexDecodeBlock(B, looseLoad(B, From));
  B.CreateCondBr(B.CreateICmpEQ(H.Bad, B.getInt32(0)), Write, End);
  B.SetInsertPoint(Write);
  B.CreateAlignedStore(H.Out, B.CreateGEP(B.getInt8Ty(), Dst, B.CreateShl(I, 4)), Align(1));
  Value *Next = B.CreateAdd(I, B.getInt64(1));
  I->addIncoming(Next, Write);
  K.again(B.CreateICmpULT(Next, Count), Head, End);
  B.SetInsertPoint(End);
  PHINode *Done = B.CreatePHI(B.getInt64Ty(), 4);
  if (Foreign)
    Done->addIncoming(B.getInt64(0), Fast);
  Done->addIncoming(I, Edge), Done->addIncoming(I, Body), Done->addIncoming(Next, Write);
  K.P.close(Ok, Fast, End, B.CreateShl(Done, 4), C.Moves);
  return true;
}

// dst[2 i] = table[src[i] >> 4], dst[2 i + 1] = table[src[i] & 15].
bool hexEncode(Site &S) {
  Function &F = S.F;
  if (!S.Features.has(Feat_AVX2))
    return S.fail("the function is not compiled for AVX2");
  if (!theseLoads(S, 1))
    return false;
  Steps Moves;
  Counted Count;
  std::optional<Lin> Src, Dst, Table;
  for (unsigned X = 0; X < 256; ++X) { // every byte there is
    Fixed Given;
    Given.insert({S.Loads[0], APInt(8, X)});
    Turn T(S.L, Given, F.getDataLayout());
    if (!T.Why.empty() || T.Left)
      return S.fail("a turn: " + T.Why);
    Steps Mine;
    if (!steps(T, Mine))
      return S.fail("a value that is not a counter");
    if (T.Loads.size() != 3 || T.Stores.size() != 2 || T.Loads[0].I != S.Loads[0])
      return S.fail("other accesses than three loads and two stores");
    for (const auto *List : {&T.Loads, &T.Stores})
      for (const Access &A : *List)
        if (!isAddress(A.Address))
          return S.fail("an address that is not linear");
    Lin High = T.Loads[1].Address.L, Low = T.Loads[2].Address.L;
    unsigned Hi = 1, Lo = 2;
    auto Holds = [&](unsigned Which, unsigned Store) { // the store writes exactly what the load has read
      const Val &V = T.Stores[Store].Value;
      return V.Kind == Val::Linear && V.L.C.isZero() && V.L.T.size() == 1 && V.L.T[0].first == T.Loads[Which].I && V.L.T[0].second.isOne() &&
             V.L.width() == 8;
    };
    if (!Holds(Hi, 0)) {
      std::swap(Hi, Lo);
      std::swap(High, Low);
    }
    if (!Holds(Hi, 0) || !Holds(Lo, 1))
      return S.fail("the stores do not write what the tables give");
    High.C -= X >> 4, Low.C -= X & 15;
    Lin First = T.Stores[0].Address.L, Second = T.Stores[1].Address.L;
    Second.C -= 1;
    if (!(High == Low) || !(First == Second))
      return S.fail("the loop does not look up two halves of a byte");
    if (!Src) {
      Moves = Mine, Src = T.Loads[0].Address.L, Dst = First, Table = High;
    } else if (!(*Src == T.Loads[0].Address.L) || !(*Dst == First) || !(*Table == High))
      return S.fail("the addresses depend on the data");
    if (!Count.add(T.Exits, Mine, S.L))
      return S.fail(Count.Why);
  }
  auto StepSrc = stepOf(*Src, Moves, S.L), StepDst = stepOf(*Dst, Moves, S.L), StepTable = stepOf(*Table, Moves, S.L);
  if (!StepSrc || !StepDst || !StepTable || *StepSrc != 1 || *StepDst != 2 || !StepTable->isZero())
    return S.fail("the loop does not walk through its bytes");
  // All 16 entries are read at once, so they must be readable even if the data never asks for some of them.
  if (!readable(*Table, 16, F))
    return S.fail("the table is not known to have 16 bytes");

  Blocks K(S, Count, S.Loads[0]->getDebugLoc());
  IR &B = K.B;
  Value *From = K.M.pointer(*Src), *To = K.M.pointer(*Dst), *Digits = K.M.pointer(*Table), *Size = K.bytesOf(2);
  Value *Ok = B.CreateAnd(B.CreateICmpUGE(K.Turns, B.getInt64(std::max<int64_t>(S.Entry->min(), 16))),
                          B.CreateAnd(emitApart(B, From, K.Turns, To, Size), emitApart(B, Digits, B.getInt64(16), To, Size)));
  BasicBlock *Fast = K.block("evis.hex"), *Body = K.block("evis.block"), *End = K.block("evis.end");
  B.SetInsertPoint(Fast);
  Value *Row = B.CreateAlignedLoad(vec(B, 16, 8), Digits, Align(1)), *Blocks = B.CreateLShr(K.Turns, 4);
  B.CreateBr(Body);
  B.SetInsertPoint(Body);
  PHINode *I = B.CreatePHI(B.getInt64Ty(), 2);
  I->addIncoming(B.getInt64(0), Fast);
  // No data ends this loop, so all K.Turns turns happen and every byte read here is read by the loop as well.
  Value *V = B.CreateAlignedLoad(vec(B, 16, 8), B.CreateGEP(B.getInt8Ty(), From, B.CreateShl(I, 4)), Align(1));
  B.CreateAlignedStore(hexEncodeBlock(B, V, Row), B.CreateGEP(B.getInt8Ty(), To, B.CreateShl(I, 5)), Align(1));
  Value *Next = B.CreateAdd(I, B.getInt64(1));
  I->addIncoming(Next, Body);
  K.again(B.CreateICmpULT(Next, Blocks), Body, End);
  B.SetInsertPoint(End);
  K.P.close(Ok, Fast, End, B.CreateShl(Blocks, 4), Moves);
  return true;
}

// a[j] += x[4 t + j], then b[j] += a[j], for j = 0 .. 3, all modulo 2^32.
bool adler4(Site &S) {
  Function &F = S.F;
  if (!S.Features.has(Feat_AVX2))
    return S.fail("the function is not compiled for AVX2");
  if (!theseLoads(S, 4))
    return false;
  const DataLayout &DL = F.getDataLayout();
  SmallVector<PHINode *, 8> State;
  for (PHINode &P : S.L.getHeader()->phis())
    if (P.getType()->isIntegerTy(32))
      State.push_back(&P);
  if (State.size() != 8)
    return S.fail("not eight sums");
  // Which sum is which: a byte of 1 reaches a[j] and b[j]; from there a[j] reaches b[j], and b[j] only itself.
  auto After = [&](int Byte, int Phi, SmallVectorImpl<unsigned> &Ones) {
    Fixed Given;
    for (int J = 0; J < 4; ++J)
      Given.insert({S.Loads[J], APInt(8, J == Byte)});
    for (int J = 0; J < 8; ++J)
      Given.insert({State[J], APInt(32, J == Phi)});
    Turn T(S.L, Given, DL);
    if (!T.Why.empty() || T.Left)
      return false;
    for (unsigned J = 0; J < 8; ++J) {
      const auto *N = find_if(T.Next, [&](auto &X) { return X.first == State[J]; });
      if (!N->second.isConst())
        return false;
      if (N->second.L.C.isOne())
        Ones.push_back(J);
    }
    return true;
  };
  unsigned A[4], Sum[4];
  for (int J = 0; J < 4; ++J) {
    SmallVector<unsigned, 8> Both, From;
    if (!After(J, -1, Both) || Both.size() != 2 || !After(-1, Both[0], From))
      return S.fail("the loop does not add up four lanes");
    bool FirstIsA = From.size() == 2;
    A[J] = Both[!FirstIsA], Sum[J] = Both[FirstIsA];
  }
  Common C;
  if (!trials(S, S.Loads, State, 4096, [&](const Turn &T, ArrayRef<APInt> X, ArrayRef<APInt> Y) {
        if (!C.take(S, T, State))
          return false;
        if (T.Loads.size() != 4 || !T.Stores.empty())
          return S.fail("other accesses than four loads");
        for (unsigned J = 0; J < 4; ++J) {
          APInt NewA = Y[A[J]] + X[J].zext(32), NewB = Y[Sum[J]] + NewA;
          for (auto [P, V] : {std::pair(State[A[J]], NewA), std::pair(State[Sum[J]], NewB)}) {
            const auto *N = find_if(T.Next, [&, P = P](auto &Z) { return Z.first == P; });
            if (!N->second.isConst() || N->second.L.C != V)
              return S.fail("the loop does not compute these sums");
          }
        }
        return true;
      }))
    return false;
  // The accesses of the turn are in the order of the program; the plan names them by lane.
  Fixed Zero;
  for (LoadInst *I : S.Loads)
    Zero.insert({I, APInt(8, 0)});
  Turn T(S.L, Zero, DL);
  SmallVector<Lin, 4> Lane;
  for (LoadInst *I : S.Loads)
    Lane.push_back(find_if(T.Loads, [&](auto &X) { return X.I == I; })->Address.L);
  for (unsigned J = 0; J < 4; ++J) {
    Lin D = Lane[J].minus(Lane[0]);
    if (!D.isConst() || D.C != J)
      return S.fail("the lanes are not next to each other");
  }
  auto Step = stepOf(Lane[0], C.Moves, S.L);
  if (!Step || *Step != 4)
    return S.fail("the loop does not walk by four bytes");

  Blocks K(S, C.Count, S.Loads[0]->getDebugLoc());
  IR &B = K.B;
  Value *From = K.M.pointer(Lane[0]), *Ok = B.CreateICmpUGE(K.Turns, B.getInt64(std::max<int64_t>(S.Entry->min(), 8)));
  BasicBlock *Fast = K.block("evis.sums"), *Body = K.block("evis.block"), *End = K.block("evis.end");
  B.SetInsertPoint(Fast);
  Type *V8 = vec(B, 8, 32);
  auto Pack = [&](unsigned *Which) {
    Value *V = Constant::getNullValue(V8);
    for (unsigned J = 0; J < 4; ++J)
      V = B.CreateInsertElement(V, K.P.At[State[Which[J]]], J);
    return V;
  };
  Value *Count = B.CreateLShr(K.Turns, 3), *A0 = Pack(A), *S0 = Pack(Sum);
  B.CreateBr(Body);
  B.SetInsertPoint(Body);
  PHINode *I = B.CreatePHI(B.getInt64Ty(), 2), *PA = B.CreatePHI(V8, 2), *PS = B.CreatePHI(V8, 2), *PL = B.CreatePHI(V8, 2);
  // Nothing but the counter ends this loop, so all of these bytes are read by the loop as well.
  Value *V = B.CreateAlignedLoad(vec(B, 32, 8), B.CreateGEP(B.getInt8Ty(), From, B.CreateShl(I, 5)), Align(1));
  SumBlock N = adler4Block(B, V, {PA, PS, PL});
  Value *Next = B.CreateAdd(I, B.getInt64(1));
  I->addIncoming(B.getInt64(0), Fast), I->addIncoming(Next, Body);
  PA->addIncoming(A0, Fast), PA->addIncoming(N.A, Body);
  PS->addIncoming(S0, Fast), PS->addIncoming(N.S, Body);
  PL->addIncoming(Constant::getNullValue(V8), Fast), PL->addIncoming(N.Later, Body);
  K.again(B.CreateICmpULT(Next, Count), Body, End);
  B.SetInsertPoint(End);
  Value *Sums = B.CreateAdd(N.S, B.CreateShl(N.Later, 3));
  auto Fold = [&](Value *X) {
    return B.CreateAdd(B.CreateShuffleVector(X, ArrayRef<int>{0, 1, 2, 3}), B.CreateShuffleVector(X, ArrayRef<int>{4, 5, 6, 7}));
  };
  Value *FA = Fold(N.A), *FS = Fold(Sums);
  DenseMap<PHINode *, Value *> States;
  for (unsigned J = 0; J < 4; ++J) {
    States[State[A[J]]] = B.CreateExtractElement(FA, J);
    States[State[Sum[J]]] = B.CreateExtractElement(FS, J);
  }
  K.P.close(Ok, Fast, End, B.CreateShl(Count, 3), C.Moves, States);
  return true;
}

uint32_t crc32cByte(uint32_t Crc, uint8_t X) {
  Crc ^= X;
  for (int I = 0; I < 8; ++I)
    Crc = Crc >> 1 ^ (Crc & 1 ? 0x82F63B78 : 0);
  return Crc;
}

// Whether V is computed from A, B and constant tables alone, and from both, wherever it is computed.
bool madeOf(Value *V, const Value *A, const Value *B, const Loop &L) {
  SmallPtrSet<const Value *, 16> Seen;
  SmallVector<Value *> Work{V};
  while (!Work.empty()) {
    Value *X = Work.pop_back_val();
    if (!Seen.insert(X).second || X == A || X == B || isa<Constant>(X))
      continue;
    auto *I = dyn_cast<Instruction>(X);
    if (!I || !L.contains(I) || !isa<BinaryOperator, CastInst, GetElementPtrInst, LoadInst>(I))
      return false;
    if (auto *Y = dyn_cast<LoadInst>(I)) {
      auto *G = dyn_cast<GlobalVariable>(getUnderlyingObject(Y->getPointerOperand()));
      if (!Y->isSimple() || !G || !G->isConstant() || !G->hasDefinitiveInitializer())
        return false;
    }
    append_range(Work, I->operands());
  }
  return Seen.contains(A) && Seen.contains(B);
}

// crc = one step of CRC-32C (reflected 0x82F63B78) per byte. With Blocks, eight bytes at a time in front of the loop; in
// the loop, one instruction for the step.
bool crc32c(Site &S, bool Blocks8) {
  if (!S.Features.has(Feat_CRC32 | Feat_64Bit))
    return S.fail("the function is not compiled for the CRC32 instruction");
  if (!theseLoads(S, 1))
    return false;
  SmallVector<PHINode *, 1> State;
  for (PHINode &P : S.L.getHeader()->phis())
    if (P.getType()->isIntegerTy(32))
      State.push_back(&P);
  if (State.size() != 1)
    return S.fail("not one checksum");
  Common C;
  if (!trials(S, S.Loads, State, 8192, [&](const Turn &T, ArrayRef<APInt> X, ArrayRef<APInt> Y) {
        if (!C.take(S, T, State))
          return false;
        if (T.Loads.size() != 1 || !T.Stores.empty())
          return S.fail("other accesses than one load");
        const auto *N = find_if(T.Next, [&](auto &Z) { return Z.first == State[0]; });
        return (N->second.isConst() && N->second.L.C == crc32cByte(Y[0].getZExtValue(), X[0].getZExtValue())) || S.fail("the loop does not compute CRC-32C");
      }))
    return false;
  if (!C.walks(0, 1, S.L))
    return S.fail("the loop does not walk byte by byte");

  // The step is a function of the checksum and the byte and nothing else, so what was seen in turns that go on also
  // holds for the last one.
  BasicBlock *Latch = S.L.getLoopLatch();
  auto *Step = Latch ? dyn_cast<Instruction>(State[0]->getIncomingValueForBlock(Latch)) : nullptr;
  if (!Step || isa<PHINode>(Step) || !S.Loads[0]->getType()->isIntegerTy(8) || !madeOf(Step, State[0], S.Loads[0], S.L))
    return S.fail("the new checksum is not one value made of the old one and the byte");
  auto Replace = [&] {
    IR At(Step);
    Step->replaceAllUsesWith(crc32cStep(At, State[0], S.Loads[0]));
    return true;
  };
  if (!Blocks8) {
    LoopGuard::markLoweredLoop(S.L);
    return Replace();
  }

  Blocks K(S, C.Count, S.Loads[0]->getDebugLoc());
  IR &B = K.B;
  Value *From = K.M.pointer(C.At[0]), *Ok = B.CreateICmpUGE(K.Turns, B.getInt64(std::max<int64_t>(S.Entry->min(), 8)));
  BasicBlock *Fast = K.block("evis.crc"), *Body = K.block("evis.block"), *End = K.block("evis.end");
  B.SetInsertPoint(Fast);
  Value *Count = B.CreateLShr(K.Turns, 3);
  B.CreateBr(Body);
  B.SetInsertPoint(Body);
  PHINode *I = B.CreatePHI(B.getInt64Ty(), 2), *Crc = B.CreatePHI(B.getInt32Ty(), 2);
  Value *V = B.CreateAlignedLoad(B.getInt64Ty(), B.CreateGEP(B.getInt8Ty(), From, B.CreateShl(I, 3)), Align(1));
  Value *New = crc32cBlock(B, Crc, V), *Next = B.CreateAdd(I, B.getInt64(1));
  I->addIncoming(B.getInt64(0), Fast), I->addIncoming(Next, Body);
  Crc->addIncoming(K.P.At[State[0]], Fast), Crc->addIncoming(New, Body);
  K.again(B.CreateICmpULT(Next, Count), Body, End);
  B.SetInsertPoint(End);
  DenseMap<PHINode *, Value *> States;
  States[State[0]] = New;
  K.P.close(Ok, Fast, End, B.CreateShl(Count, 3), C.Moves, States);
  return Replace();
}

// state = CRC(state, the next bytes), any polynomial. The plan names the loads of a turn in the order of the message.
bool crcFold(Site &S) {
  Function &F = S.F;
  if (!S.Features.has(Feat_PCLMUL | Feat_SSSE3))
    return S.fail("the function is not compiled for carry-less multiplication");
  CrcSpec C;
  C.Width = unsigned(S.Entry->paramInt("width", 0));
  const std::string Order = S.Entry->paramStr("order"), Poly = S.Entry->paramStr("poly");
  C.Lsb = Order == "lsb";
  if (StringRef(Poly).getAsInteger(16, C.Poly) || !C.valid() || (!C.Lsb && Order != "msb"))
    return S.fail("no such CRC");
  if (S.Loads.empty() || S.Loads.size() > 16)
    return S.fail("no loads, or too many");
  unsigned Bytes = 0; // of a turn
  SmallVector<unsigned, 16> Offset;
  for (LoadInst *I : S.Loads) {
    if (!I || !S.L.contains(I) || !I->getType()->isIntegerTy() || I->getPointerAddressSpace() || I->getType()->getIntegerBitWidth() % 8 ||
        I->getType()->getIntegerBitWidth() > 64)
      return S.fail("there is no load of whole bytes where the plan says");
    Offset.push_back(Bytes);
    Bytes += I->getType()->getIntegerBitWidth() / 8;
  }
  if (Bytes > 64 || 64 % Bytes)
    return S.fail("blocks do not end where turns do");
  if (const unsigned Most = lengthOf(S).Most; Most && Most < S.Entry->min())
    return S.fail("it never takes enough turns");

  // The checksum: the one phi of its width that is not a counter.
  SmallVector<PHINode *, 2> State;
  {
    const Fixed Nothing;
    Turn T(S.L, Nothing, F.getDataLayout());
    Steps Mine;
    if (!T.Why.empty())
      return S.fail("a turn: " + T.Why);
    steps(T, Mine, &State);
  }
  if (State.size() != 1 || !State[0]->getType()->isIntegerTy(C.Width))
    return S.fail("not one checksum");
  Common K0;
  if (!trials(S, S.Loads, State, 8192, [&](const Turn &T, ArrayRef<APInt> X, ArrayRef<APInt> Y) {
        if (!K0.take(S, T, State))
          return false;
        if (T.Loads.size() != S.Loads.size() || !T.Stores.empty())
          return S.fail("other accesses than the message");
        uint64_t Want = Y[0].getZExtValue();
        for (const APInt &V : X)
          for (unsigned I = 0; I < V.getBitWidth(); I += 8)
            Want = C.step(Want, uint8_t(V.extractBitsAsZExtValue(8, I)));
        const auto *N = find_if(T.Next, [&](auto &Z) { return Z.first == State[0]; });
        return (N->second.isConst() && N->second.L.C == APInt(C.Width, Want)) || S.fail("the loop does not compute this CRC");
      }))
    return false;
  // The accesses of a turn are in the order of the program, the plan has them in the order of the message.
  Fixed Zero;
  for (LoadInst *I : S.Loads)
    Zero.insert({I, APInt(I->getType()->getIntegerBitWidth(), 0)});
  Turn T(S.L, Zero, F.getDataLayout());
  std::optional<Lin> From;
  for (unsigned I = 0; I < S.Loads.size(); ++I) {
    const auto *A = find_if(T.Loads, [&](auto &X) { return X.I == S.Loads[I]; });
    if (A == T.Loads.end())
      return S.fail("a load is missing");
    if (!From)
      From = A->Address.L;
    Lin D = A->Address.L.minus(*From);
    if (!D.isConst() || D.C != Offset[I])
      return S.fail("the bytes of a turn are not next to each other");
  }
  auto Step = stepOf(*From, K0.Moves, S.L);
  if (!Step || *Step != Bytes)
    return S.fail("the loop does not walk through its message");

  const bool Wide = S.Features.has(Feat_AVX2 | Feat_VPCLMULQDQ), Far = keepsKernelsFar(S);
  Blocks K(S, K0.Count, S.Loads[0]->getDebugLoc());
  IR &B = K.B;
  CrcFold X{B, C, Wide};
  const unsigned PerBlock = 64 / Bytes; // turns
  Value *Src = K.M.pointer(*From), *Ok = B.CreateICmpUGE(K.Turns, B.getInt64(std::max<int64_t>(S.Entry->min(), PerBlock)));
  BasicBlock *Fast = K.block("evis.crc"), *Head = K.block("evis.head"), *Body = K.block("evis.block"), *End = K.block("evis.end");
  // Nothing but the counter ends this loop, so all of these bytes are read by the loop as well. If they were never written, each look at
  // them may give another number, and both the loop and the kernel look more than once. The freeze takes one number for every byte, which
  // the loop is free to do as well. Each byte is read by one load only.
  auto Read = [&](Value *At) {
    return X.read([&](unsigned Off, Type *Ty) -> Value * {
      return B.CreateFreeze(B.CreateAlignedLoad(Ty, B.CreateConstGEP1_64(B.getInt8Ty(), At, Off), Align(1)));
    });
  };
  B.SetInsertPoint(Fast);
  Value *Count = B.CreateUDiv(K.Turns, B.getInt64(PerBlock));
  CrcFold::Lanes First = X.start(B.CreateFreeze(K.P.At[State[0]]), Read(Src));
  B.CreateBr(Head);
  B.SetInsertPoint(Head);
  PHINode *I = B.CreatePHI(B.getInt64Ty(), 2);
  CrcFold::Lanes Now;
  for (Value *V : First)
    Now.push_back(B.CreatePHI(V->getType(), 2));
  B.CreateCondBr(B.CreateICmpULT(I, Count), Body, End);
  B.SetInsertPoint(Body);
  CrcFold::Lanes New = X.block(Now, Read(B.CreateGEP(B.getInt8Ty(), Src, B.CreateShl(I, 6))));
  Value *Next = B.CreateAdd(I, B.getInt64(1));
  LoopGuard::markLoweredLatch(*B.CreateBr(Head), /*DisableVectorize=*/true, /*DisableUnroll=*/false);
  I->addIncoming(B.getInt64(1), Fast), I->addIncoming(Next, Body);
  for (unsigned J = 0; J < Now.size(); ++J)
    cast<PHINode>(Now[J])->addIncoming(First[J], Fast), cast<PHINode>(Now[J])->addIncoming(New[J], Body);
  B.SetInsertPoint(End);
  DenseMap<PHINode *, Value *> States;
  States[State[0]] = X.end(Now);
  BasicBlock *Last = End;
  if (Far) { // the counters move on out here, so that the checksum is the only thing that the region hands over
    Last = K.block("evis.after");
    B.CreateBr(Last);
    B.SetInsertPoint(Last);
    Count = B.CreateUDiv(K.Turns, B.getInt64(PerBlock));
  }
  K.P.close(Ok, Fast, Last, B.CreateMul(Count, B.getInt64(PerBlock)), K0.Moves, States);
  if (Far) {
    DominatorTree Tree(F);
    OutlineOptions O;
    O.Suffix = "evis.crc";
    O.PreserveMost = true; // or a short text pays for the registers that a long one needs. Not used where a vector register is live across the call
    Outliner::extractRegion(F, {Fast, Head, Body, End}, Tree, O); // if LLVM cannot, the region stays where it is, and is as right there
  }
  return true;
}

} // namespace

namespace detail {

// The class of a byte, as the kernel computes it: true if the kernel may skip it.
bool skips(StringRef Class, ArrayRef<std::string> T, unsigned B) {
  auto At = [&](unsigned I, unsigned J) { return uint8_t(T[I][J]); };
  if (Class == "low" || Class == "high" || Class == "full") {
    unsigned Row = B < 128 ? At(0, B & 15) : Class == "full" ? At(4, B & 15) : 0;
    bool Hit = Row & At(1, B >> 4);
    return Class == "high" ? Hit : !Hit;
  }
  if (Class == "range")
    return uint8_t(B - At(0, 0)) <= At(1, 0);
  if (Class == "sign")
    return B < 128;
  for (const std::string &X : T)
    if (uint8_t(X[0]) == B)
      return false;
  return true;
}

// Constant registers must hold what the text of the kernel takes for granted.
bool wellFormed(StringRef Class, ArrayRef<std::string> T) {
  auto All = [&](unsigned I, uint8_t B) { return all_of(T[I], [&](char C) { return uint8_t(C) == B; }); };
  if (Class == "low" || Class == "high")
    return All(2, 15) && All(3, 0);
  if (Class == "full")
    return All(2, 15) && All(3, 0) && All(5, 128);
  if (Class == "sign")
    return true;
  return all_of(T, [](const std::string &X) { return X.find_first_not_of(X[0]) == std::string::npos; });
}

// Every kind but those of the parsers and seq_vec_prefix.
bool lowerCounted(LoopSite &S) {
  const std::string &Kind = S.Entry->Kind;
  return Kind == "seq_scan"          ? scan(S)
         : Kind == "seq_limbs"       ? limbs(S)
         : Kind == "seq_hex_decode"  ? hexDecode(S)
         : Kind == "seq_hex_encode"  ? hexEncode(S)
         : Kind == "seq_adler4"      ? adler4(S)
         : Kind == "seq_crc_fold"    ? crcFold(S)
         : Kind == "seq_crc32c"      ? crc32c(S, /*Blocks8=*/true)
         : Kind == "seq_crc32c_step" ? crc32c(S, /*Blocks8=*/false)
                                     : S.fail("no such kind of rewrite");
}

// Each block kernel as a function on memory: void kernel(ptr in, ptr out). Folds is "width:lsb|msb:polynomial,...": for each the three parts of a
// fold, with both widths of registers. Lanes are stored as they are; `end` and `start` read and write a checksum of `width` bits.
void emitLowerKernels(Module &M, StringRef Folds) {
  LLVMContext &X = M.getContext();
  IR B(X);
  auto Start = [&](const char *Name) {
    Function *F = Function::Create(FunctionType::get(B.getVoidTy(), {B.getPtrTy(), B.getPtrTy()}, false), GlobalValue::ExternalLinkage, Name, M);
    F->setDoesNotThrow();
    F->addParamAttr(1, Attribute::NoAlias);
    B.SetInsertPoint(BasicBlock::Create(X, "", F));
    return std::pair<Value *, Value *>(F->getArg(0), F->getArg(1));
  };
  auto Load = [&](Type *T, Value *P, unsigned Off) { return B.CreateAlignedLoad(T, B.CreateConstGEP1_64(B.getInt8Ty(), P, Off), Align(1)); };
  auto Store = [&](Value *V, Value *P, unsigned Off) { B.CreateAlignedStore(V, B.CreateConstGEP1_64(B.getInt8Ty(), P, Off), Align(1)); };
  {
    auto [In, Out] = Start("pare_hex_decode");
    HexBlock H = hexDecodeBlock(B, Load(vec(B, 32, 8), In, 0));
    Store(H.Out, Out, 0), Store(H.Bad, Out, 16);
    B.CreateRetVoid();
  }
  {
    auto [In, Out] = Start("pare_hex_encode");
    Store(hexEncodeBlock(B, Load(vec(B, 16, 8), In, 0), Load(vec(B, 16, 8), In, 16)), Out, 0);
    B.CreateRetVoid();
  }
  {
    auto [In, Out] = Start("pare_adler4");
    Type *V8 = vec(B, 8, 32);
    SumBlock N = adler4Block(B, Load(vec(B, 32, 8), In, 0), {Load(V8, In, 32), Load(V8, In, 64), Load(V8, In, 96)});
    Store(N.A, Out, 0), Store(N.S, Out, 32), Store(N.Later, Out, 64);
    B.CreateRetVoid();
  }
  {
    auto [In, Out] = Start("pare_crc32c");
    Store(crc32cBlock(B, Load(B.getInt32Ty(), In, 0), Load(B.getInt64Ty(), In, 4)), Out, 0);
    B.CreateRetVoid();
  }
  {
    auto [In, Out] = Start("pare_crc32c_byte");
    Store(crc32cStep(B, Load(B.getInt32Ty(), In, 0), Load(B.getInt8Ty(), In, 4)), Out, 0);
    B.CreateRetVoid();
  }
  SmallVector<StringRef, 8> Asked;
  Folds.split(Asked, ',', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
  for (StringRef A : Asked) {
    SmallVector<StringRef, 3> Part;
    A.trim().split(Part, ':');
    CrcSpec C;
    if (Part.size() != 3)
      continue;
    C.Lsb = Part[1] == "lsb";
    if (Part[0].getAsInteger(10, C.Width) || Part[2].getAsInteger(16, C.Poly) || !C.valid())
      report_fatal_error("evis: no such CRC: " + A);
    for (bool Wide : {false, true}) {
      CrcFold X{B, C, Wide};
      const std::string Name = ("_" + Twine(Wide ? 256 : 128) + "_" + Part[0] + Part[1] + "_" + Part[2]).str();
      Type *Word = B.getIntNTy(C.Width);
      auto Lanes = [&](Value *In) {
        CrcFold::Lanes R;
        for (unsigned I = 0; I < X.registers(); ++I)
          R.push_back(Load(X.lane(Wide), In, I * X.bytesEach()));
        return R;
      };
      auto Keep = [&](const CrcFold::Lanes &L, Value *Out) {
        for (unsigned I = 0; I < L.size(); ++I)
          Store(L[I], Out, I * X.bytesEach());
        B.CreateRetVoid();
      };
      {
        auto [In, Out] = Start(("pare_crc_start" + Name).c_str());
        Keep(X.start(Load(Word, In, 64), X.read([&, In = In](unsigned Off, Type *T) { return Load(T, In, Off); })), Out);
      }
      {
        auto [In, Out] = Start(("pare_crc_block" + Name).c_str());
        Keep(X.block(Lanes(In), X.read([&, In = In](unsigned Off, Type *T) { return Load(T, In, 64 + Off); })), Out);
      }
      {
        auto [In, Out] = Start(("pare_crc_end" + Name).c_str());
        Store(X.end(Lanes(In)), Out, 0);
        B.CreateRetVoid();
      }
    }
  }
  mulAcc(M);
}

} // namespace detail
} // namespace evis::seq
