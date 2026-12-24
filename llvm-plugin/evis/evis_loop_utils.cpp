// evis_loop_utils.cpp - linear forms, turn counts, places for new code in front of a loop, outlining, trial copies and assembly kernels.
//
// Everything here comes from the older plugins, where up to five copies of it existed: `Lin`, `Bound`, `Emitter`, `Place` and `peel` from
// pare_x86_lower.cpp, `Gate` and the bound for states from pare_x86_parsers.cpp (as of B2-T5), the outliner from pare_vec_prefix.cpp, the COMDAT
// form of a kernel from pare_x86_ext.cpp. This file is part of digests.vec_source: an edit makes old plans of Engine A invalid.

#include "evis_common.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/CFG.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/CodeExtractor.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"
#include "llvm/Transforms/Utils/LoopUtils.h"

using namespace llvm;

namespace evis {

bool isStandardLoopEntry(const Loop &L) {
  const BasicBlock *H = L.getHeader();
  return !H->isEHPad() && all_of(predecessors(H), [](const BasicBlock *P) { return isa<UncondBrInst, CondBrInst, SwitchInst, InvokeInst>(P->getTerminator()); });
}

// ---------------------------------------------------------------------------------------------------------------------
// Linear forms

unsigned widthOf(Type *T) {
  if (auto *I = dyn_cast<IntegerType>(T))
    return I->getBitWidth() <= 128 ? I->getBitWidth() : 0;
  if (auto *P = dyn_cast<PointerType>(T))
    return P->getAddressSpace() == 0 ? 64 : 0;
  return 0;
}

std::optional<APInt> stepOf(const Lin &X, const Steps &S, const Loop &L) {
  APInt R(X.width(), 0);
  for (auto &[V, K] : X.T) {
    if (const APInt *By = S.find(V)) {
      if (By->getBitWidth() < X.width()) // it may have been extended in either way
        return std::nullopt;
      R += By->trunc(X.width()) * K;
      continue;
    }
    if (auto *I = dyn_cast<Instruction>(V); I && L.contains(I))
      return std::nullopt; // something this turn has read
    if (auto *A = dyn_cast<Argument>(V); A && !A->getParent())
      return std::nullopt; // a symbol that an engine made up
  }
  return R;
}

Value *LinearEmitter::value(Value *V) const {
  if (auto It = At.find(V); It != At.end())
    V = It->second;
  if (isGuaranteedNotToBeUndefOrPoison(V))
    return V;
  Value *&F = Frozen[V];
  return F ? F : F = B.CreateFreeze(V);
}

Value *LinearEmitter::integer(const Lin &X) const {
  const unsigned W = X.width();
  Value *R = nullptr;
  auto Plus = [&](Value *V) { R = R ? B.CreateAdd(R, V) : V; };
  for (auto &[V, K] : X.T) {
    Value *Y = value(V);
    if (Y->getType()->isPointerTy())
      Y = B.CreatePtrToInt(Y, B.getInt64Ty());
    if (Y->getType()->getIntegerBitWidth() > W)
      Y = B.CreateTrunc(Y, B.getIntNTy(W));
    if (K.isAllOnes() && R) {
      R = B.CreateSub(R, Y);
      continue;
    }
    Plus(K.isOne() ? Y : B.CreateMul(Y, ConstantInt::get(B.getContext(), K)));
  }
  Constant *C = ConstantInt::get(B.getContext(), X.C);
  if (!R)
    return C;
  return X.C.isZero() ? R : B.CreateAdd(R, C);
}

bool LinearEmitter::isAddress(const Lin &X) {
  if (X.width() != 64)
    return false;
  unsigned Pointers = 0;
  for (auto &[V, K] : X.T) {
    if (V->getType()->isPointerTy() && !K.isOne())
      return false;
    Pointers += V->getType()->isPointerTy();
  }
  return Pointers == 1;
}

Value *LinearEmitter::pointer(const Lin &X) const {
  Lin Rest(X.C);
  Value *Base = nullptr;
  for (auto &[V, K] : X.T)
    if (V->getType()->isPointerTy() && K.isOne() && !Base)
      Base = V;
    else
      Rest.add(V, K);
  if (!Base)
    report_fatal_error("evis: an address without a pointer");
  Value *I = integer(Rest);
  if (auto *C = dyn_cast<ConstantInt>(I); C && C->isZero())
    return value(Base);
  return B.CreateGEP(B.getInt8Ty(), value(Base), I);
}

namespace {

// V, Turns turns of By further on. Nothing is said about wrapping around.
Value *further(IRBuilder<> &B, Value *V, const APInt &By, Value *Turns) {
  if (By.isZero())
    return V;
  const bool Ptr = V->getType()->isPointerTy();
  Value *K = B.CreateZExtOrTrunc(Turns, Ptr ? B.getInt64Ty() : V->getType());
  if (!By.isOne())
    K = B.CreateMul(K, ConstantInt::get(B.getContext(), By));
  return Ptr ? B.CreateGEP(B.getInt8Ty(), V, K) : B.CreateAdd(V, K);
}

// The value of header phi P behind Turns turns: as States says, or moved by its step.
Value *behind(IRBuilder<> &B, PHINode *P, Value *Here, Value *Turns, const Steps &S, const DenseMap<PHINode *, Value *> &States) {
  if (Value *V = States.lookup(P))
    return V;
  const APInt *By = S.find(P);
  if (!By)
    report_fatal_error("evis: a value of the loop that is neither a counter nor a state");
  return further(B, Here, *By, Turns);
}

} // namespace

Value *LinearEmitter::moved(const Lin &X, const APInt &Step, Value *Turns, Type *T) const {
  if (T->isPointerTy())
    return further(B, pointer(X), Step, Turns);
  return further(B, integer(X), Step, Turns);
}

// ---------------------------------------------------------------------------------------------------------------------
// How many turns

std::optional<Bound> Bound::of(Exit E, const Steps &S, const Loop &L) {
  return of(std::move(E), [&](const Lin &X) { return stepOf(X, S, L); });
}

// Only shapes whose count is exact without assuming that nothing wraps around.
std::optional<Bound> Bound::of(Exit E, function_ref<std::optional<APInt>(const Lin &)> StepOf) {
  auto DA = StepOf(E.A), DB = StepOf(E.B);
  if (!DA || !DB)
    return std::nullopt;
  if (DA->isZero() && DB->isZero())
    return Bound{Invariant, E, *DA, false};
  if (E.P == CmpInst::ICMP_EQ) { // A - B walks towards 0 in steps of |d| from the side it is on
    Lin D = E.A.minus(E.B), Zero(APInt(D.width(), 0));
    APInt Per = *DA - *DB;
    if (Per.isZero())
      return Bound{Invariant, E, Per, false};
    if (Per.isNegative()) // the distance left is D itself
      return Bound{Equal, Exit{E.P, D, Zero}, -Per, false};
    return Bound{Equal, Exit{E.P, Zero.minus(D), Zero}, Per, false};
  }
  if (!CmpInst::isUnsigned(E.P))
    return std::nullopt;
  if (DA->isZero()) {
    std::swap(E.A, E.B), std::swap(DA, DB);
    E.P = CmpInst::getSwappedPredicate(E.P);
  }
  if (!DB->isZero())
    return std::nullopt;
  const bool Falls = DA->isNegative(), Below = E.P == CmpInst::ICMP_ULT || E.P == CmpInst::ICMP_ULE;
  if (Falls != Below)
    return std::nullopt;
  return Bound{Falls ? Down : Up, E, Falls ? -*DA : *DA, E.P == CmpInst::ICMP_ULT || E.P == CmpInst::ICMP_UGT};
}

Value *Bound::emit(const LinearEmitter &M) const {
  IRBuilder<> &B = M.B;
  Type *I64 = B.getInt64Ty();
  if (Kind == Never)
    return ConstantInt::get(I64, INT64_MAX);
  if (Kind == Invariant)
    return B.CreateSelect(B.CreateICmp(E.P, M.integer(E.A), M.integer(E.B)), ConstantInt::get(I64, 0), ConstantInt::get(I64, INT64_MAX));
  auto Over = [&](Value *X) -> Value * { return Step.isOne() ? X : B.CreateUDiv(X, ConstantInt::get(B.getContext(), Step)); };
  Value *R, *A = M.integer(E.A);
  if (Kind == Equal) {
    R = Over(A); // |d| * t = A is not reached by t < floor(A / |d|)
  } else {
    // Down leaves when A < B (strict) or A <= B; stays for t with A - s*t >= B or > B. Up is the mirror image.
    Value *X = M.integer(E.B), *Room = Kind == Down ? B.CreateSub(A, X) : B.CreateSub(X, A);
    Value *Has = Kind == Down ? B.CreateICmp(Strict ? CmpInst::ICMP_UGE : CmpInst::ICMP_UGT, A, X) : B.CreateICmp(Strict ? CmpInst::ICMP_ULE : CmpInst::ICMP_ULT, A, X);
    Constant *One = ConstantInt::get(A->getType(), 1);
    // Strict: turns with s*t <= Room. Otherwise s*t < Room, that is s*t <= Room - 1.
    Value *Last = Over(Strict ? Room : B.CreateSub(Room, One));
    // Last + 1 can only wrap to 0, which is a safe answer.
    R = B.CreateSelect(Has, B.CreateAdd(Last, One), ConstantInt::get(A->getType(), 0));
  }
  return R->getType()->getIntegerBitWidth() > 64 ? B.CreateTrunc(B.CreateBinaryIntrinsic(Intrinsic::umin, R, ConstantInt::get(R->getType(), INT64_MAX)), I64) : B.CreateZExt(R, I64);
}

bool Counted::add(ArrayRef<Exit> Exits, const Steps &S, const Loop &L) {
  for (const Exit &E : Exits) {
    if (is_contained(Seen, E))
      continue;
    Seen.push_back(E);
    auto X = Bound::of(E, S, L);
    if (!X) {
      Why = "an exit whose turn cannot be computed";
      return false;
    }
    Bounds.push_back(*X);
  }
  return true;
}

Value *Counted::emit(const LinearEmitter &M) const {
  Value *N = nullptr;
  for (const Bound &X : Bounds) {
    Value *V = X.emit(M);
    N = N ? M.B.CreateBinaryIntrinsic(Intrinsic::umin, N, V) : V;
  }
  return N ? N : ConstantInt::get(M.B.getInt64Ty(), INT64_MAX);
}

// ---------------------------------------------------------------------------------------------------------------------
// Two areas of memory

namespace {

Value *asNumber(IRBuilder<> &B, Value *V) { return V->getType()->isPointerTy() ? B.CreatePtrToInt(V, B.getInt64Ty()) : V; }

} // namespace

Value *emitApart(IRBuilder<> &B, Value *PtrA, Value *SizeA, Value *PtrB, Value *SizeB) {
  Value *D = B.CreateSub(asNumber(B, PtrB), asNumber(B, PtrA));
  return B.CreateAnd(B.CreateICmpUGE(D, SizeA), B.CreateICmpUGE(B.CreateNeg(D), SizeB));
}

Value *emitForwardApart(IRBuilder<> &B, Value *Dst, Value *Src, Value *Len) {
  Value *D = B.CreateSub(asNumber(B, Dst), asNumber(B, Src));
  return B.CreateOr(B.CreateICmpEQ(D, ConstantInt::get(D->getType(), 0)), B.CreateICmpUGE(D, Len));
}

// ---------------------------------------------------------------------------------------------------------------------
// Places for new code

LoopGuard::PreheaderFork::PreheaderFork(Loop &L, bool EveryTurn) : L(L) {
  BasicBlock *H = L.getHeader();
  if (EveryTurn) {
    Rest = H->splitBasicBlock(H->getFirstNonPHIIt(), "evis.rest");
    Test = H;
    for (PHINode &P : H->phis()) {
      auto *M = PHINode::Create(P.getType(), 2, "", Rest->getFirstNonPHIIt());
      P.replaceAllUsesWith(M);
      M->addIncoming(&P, H);
      Merged.push_back({&P, M});
      At[&P] = &P;
    }
    return;
  }
  Test = L.getLoopPreheader();
  if (!Test)
    Test = InsertPreheaderForLoop(&L, nullptr, nullptr, nullptr, /*PreserveLCSSA=*/false);
  if (!Test)
    report_fatal_error("evis: a loop that has no place in front of it. isStandardLoopEntry was not asked");
  Rest = BasicBlock::Create(H->getContext(), "evis.rest", H->getParent(), H);
  IRBuilder<> B(Rest);
  B.SetCurrentDebugLocation(Test->getTerminator()->getDebugLoc());
  B.CreateBr(H);
  for (PHINode &P : H->phis()) {
    const int I = P.getBasicBlockIndex(Test);
    auto *M = PHINode::Create(P.getType(), 2, "", Rest->getFirstNonPHIIt());
    M->addIncoming(P.getIncomingValue(unsigned(I)), Test);
    At[&P] = P.getIncomingValue(unsigned(I));
    P.setIncomingValue(unsigned(I), M);
    P.setIncomingBlock(unsigned(I), Rest);
    Merged.push_back({&P, M});
  }
  Test->getTerminator()->replaceSuccessorWith(H, Rest);
}

void LoopGuard::PreheaderFork::skip(BasicBlock *From) {
  for (auto &[P, M] : Merged)
    M->addIncoming(At.lookup(P), From);
}

SmallVector<Value *, 8> LoopGuard::PreheaderFork::close(Value *Ok, BasicBlock *Fast, BasicBlock *End, Value *Turns, const Steps &S, const DenseMap<PHINode *, Value *> &States) {
  SmallVector<Value *, 8> Moved;
  Instruction *Old = Test->getTerminator();
  IRBuilder<> B(Old);
  B.CreateCondBr(Ok, Fast, Rest);
  Old->eraseFromParent();
  B.SetInsertPoint(End);
  for (auto &[P, M] : Merged) {
    Value *V = behind(B, P, At.lookup(P), Turns, S, States);
    M->addIncoming(V, End);
    Moved.push_back(V);
  }
  B.CreateBr(Rest);
  return Moved;
}

bool LoopGuard::canPeelLoop(const Loop &L, std::string &Why) {
  for (const BasicBlock *B : L.blocks()) {
    if (B->isEHPad() || B->hasAddressTaken() || !isa<UncondBrInst, CondBrInst, SwitchInst>(B->getTerminator())) {
      Why = "a block that cannot be copied";
      return false;
    }
    for (const Instruction &I : *B) {
      auto *C = dyn_cast<CallBase>(&I);
      if (I.getType()->isTokenTy() || isa<AllocaInst>(I) || (C && (C->cannotDuplicate() || C->isConvergent()))) {
        Why = "an instruction that cannot be copied";
        return false;
      }
    }
  }
  return true;
}

// Each copy leaves the way a turn does, or goes on to the next one; after the last one comes the gate. Nothing about the program changes: these are
// the first turns.
LoopGuard::Peeled LoopGuard::peelLoop(Loop &L, unsigned Count, const DominatorTree &DT, const LoopInfo &LI) {
  if (!Count)
    return Peeled();
  formLCSSA(L, DT, &LI, nullptr); // from here on only phis of exit blocks see values of the loop
  BasicBlock *H = L.getHeader(), *Pre = L.getLoopPreheader();
  Function *F = H->getParent();
  if (!Pre)
    Pre = InsertPreheaderForLoop(&L, nullptr, nullptr, nullptr, /*PreserveLCSSA=*/true);
  if (!Pre)
    report_fatal_error("evis: a loop that has no place in front of it. isStandardLoopEntry was not asked");
  const SmallVector<BasicBlock *, 8> Body(L.blocks());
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

  Peeled R;
  R.Gate = BasicBlock::Create(F->getContext(), "evis.gate", F, H);
  std::unique_ptr<ValueToValueMapTy> Before;
  auto In = [](ValueToValueMapTy &Map, Value *V) -> Value * {
    auto It = Map.find(V);
    return It == Map.end() ? V : static_cast<Value *>(It->second);
  };
  // The edges from one turn to the next lead from the copies of the latches in `Map` to `To`.
  auto Next = [&](ValueToValueMapTy &Map, BasicBlock *To) {
    for (BasicBlock *B : Body)
      if (is_contained(successors(B), H))
        cast<BasicBlock>(In(Map, B))->getTerminator()->replaceSuccessorWith(cast<BasicBlock>(In(Map, H)), To);
  };
  auto Arrive = [&](PHINode &P, PHINode *Q, ValueToValueMapTy &Map) {
    for (unsigned I = 0; I < P.getNumIncomingValues(); ++I)
      if (L.contains(P.getIncomingBlock(I)))
        Q->addIncoming(In(Map, P.getIncomingValue(I)), cast<BasicBlock>(In(Map, P.getIncomingBlock(I))));
  };
  for (unsigned N = 0; N < Count; ++N) {
    auto Map = std::make_unique<ValueToValueMapTy>();
    SmallVector<BasicBlock *, 8> New;
    for (BasicBlock *B : Body) {
      BasicBlock *C = CloneBasicBlock(B, *Map, ".peel", F);
      (*Map)[B] = C;
      C->moveBefore(R.Gate);
      C->getTerminator()->setMetadata(LLVMContext::MD_loop, nullptr);
      New.push_back(C);
    }
    remapInstructionsInBlocks(New, *Map);
    cloneAndAdaptNoAliasScopes(Scopes, New, F->getContext(), "peel");
    for (PHINode &P : H->phis()) {
      auto *Q = cast<PHINode>(In(*Map, &P));
      while (Q->getNumIncomingValues())
        Q->removeIncomingValue(0u, /*DeletePHIIfEmpty=*/false);
      if (Before) {
        Arrive(P, Q, *Before);
      } else {
        Q->addIncoming(P.getIncomingValueForBlock(Pre), Pre);
        R.Phis.push_back(Q);
      }
    }
    auto *Head = cast<BasicBlock>(In(*Map, H));
    if (Before) {
      Next(*Before, Head);
    } else {
      R.First = Head;
      Pre->getTerminator()->replaceSuccessorWith(H, Head);
    }
    for (const Out &X : Outs)
      X.P->addIncoming(In(*Map, X.V), cast<BasicBlock>(In(*Map, X.From)));
    Before = std::move(Map);
  }
  Next(*Before, R.Gate);
  IRBuilder<> B(R.Gate);
  B.SetCurrentDebugLocation(Pre->getTerminator()->getDebugLoc());
  for (PHINode &P : H->phis()) {
    PHINode *G = B.CreatePHI(P.getType(), 2);
    Arrive(P, G, *Before);
    const int I = P.getBasicBlockIndex(Pre);
    P.setIncomingValue(unsigned(I), G);
    P.setIncomingBlock(unsigned(I), R.Gate);
  }
  B.CreateBr(H);
  return R;
}

namespace {

// From the way in through `Peel` copies to the gate, which is the new preheader. If `Again`, as many more copies lead to the same gate. They have no
// way in yet: TurnGate::leave makes it.
LoopGuard::Peeled turns(Loop &L, const DominatorTree &DT, const LoopInfo &LI, unsigned Peel, unsigned Again) {
  if (!Peel)
    return {};
  BasicBlock *First = LoopGuard::peelLoop(L, Peel, DT, LI).Gate;
  if (!Again)
    return {};
  DominatorTree Now(*First->getParent());
  LoopInfo Loops(Now);
  LoopGuard::Peeled R = LoopGuard::peelLoop(*Loops.getLoopFor(L.getHeader()), Again, Now, Loops);
  First->getTerminator()->replaceSuccessorWith(R.First, R.Gate);
  auto Mine = First->phis().begin();
  auto Theirs = R.Gate->phis().begin();
  for (PHINode *Q : R.Phis) {
    Q->removeIncomingValue(First, /*DeletePHIIfEmpty=*/false);
    (Theirs++)->addIncoming(&*Mine++, First);
  }
  return R;
}

} // namespace

LoopGuard::TurnGate::TurnGate(Loop &L, const DominatorTree &DT, const LoopInfo &LI, const DebugLoc &Where, unsigned Peel, unsigned Again)
    : Back(turns(L, DT, LI, Peel, Again)), P(L, /*EveryTurn=*/false), B(P.Test->getContext()) {
  No = BasicBlock::Create(B.getContext(), "evis.no", P.Rest->getParent(), P.Rest);
  B.SetInsertPoint(P.Test->getTerminator());
  B.SetCurrentDebugLocation(Where);
}

BasicBlock *LoopGuard::TurnGate::block(const Twine &Name) { return BasicBlock::Create(B.getContext(), Name, P.Rest->getParent(), No); }

void LoopGuard::TurnGate::leave(BasicBlock *End, Value *K, int64_t Long, const Steps &Moves, const DenseMap<PHINode *, Value *> &States) {
  B.SetInsertPoint(End);
  for (unsigned I = 0; I < P.Merged.size(); ++I) {
    auto [Phi, Merged] = P.Merged[I];
    Value *V = behind(B, Phi, P.At.lookup(Phi), K, Moves, States);
    Merged->addIncoming(V, End);
    if (Back.First)
      Back.Phis[I]->addIncoming(V, End);
  }
  if (Back.First)
    B.CreateCondBr(B.CreateICmpUGE(K, B.getInt64(uint64_t(Long))), Back.First, P.Rest);
  else
    B.CreateBr(P.Rest);
}

void LoopGuard::TurnGate::close(BasicBlock *Fast, Value *Due) {
  Instruction *Old = P.Test->getTerminator();
  B.SetInsertPoint(Old);
  B.CreateCondBr(Due, Fast, P.Rest);
  Old->eraseFromParent();
  P.skip(No);
  B.SetInsertPoint(No);
  B.CreateBr(P.Rest);
}

namespace {

constexpr const char kLowered[] = "evis.lowered";

// The notes of a loop, with what this plugin has to say in place of what was said about the same things.
MDNode *notes(LLVMContext &C, const MDNode *Old, bool DisableVectorize, bool DisableUnroll, unsigned AlignBytes) {
  SmallVector<Metadata *, 8> Ops{nullptr}; // room for the node itself
  if (Old)
    for (const MDOperand &X : drop_begin(Old->operands())) {
      auto *N = dyn_cast_or_null<MDNode>(X.get());
      auto *S = N && N->getNumOperands() ? dyn_cast_or_null<MDString>(N->getOperand(0).get()) : nullptr;
      if (S) {
        const StringRef Name = S->getString();
        if (Name == kLowered || (DisableVectorize && (Name.starts_with("llvm.loop.vectorize.") || Name.starts_with("llvm.loop.interleave."))) ||
            (DisableUnroll && Name.starts_with("llvm.loop.unroll.")) || (AlignBytes && Name == "llvm.loop.align"))
          continue;
      }
      Ops.push_back(X.get());
    }
  auto Say = [&](StringRef Name, Constant *V) {
    SmallVector<Metadata *, 2> N{MDString::get(C, Name)};
    if (V)
      N.push_back(ConstantAsMetadata::get(V));
    Ops.push_back(MDNode::get(C, N));
  };
  if (DisableVectorize)
    Say("llvm.loop.vectorize.enable", ConstantInt::getFalse(C));
  if (DisableUnroll)
    Say("llvm.loop.unroll.disable", nullptr);
  if (AlignBytes)
    Say("llvm.loop.align", ConstantInt::get(Type::getInt32Ty(C), AlignBytes));
  Say(kLowered, nullptr);
  MDNode *R = MDNode::getDistinct(C, Ops);
  R->replaceOperandWith(0, R);
  return R;
}

} // namespace

void LoopGuard::markLoweredLoop(Loop &L, bool DisableVectorize, bool DisableUnroll, unsigned AlignBytes) {
  L.setLoopID(notes(L.getHeader()->getContext(), L.getLoopID(), DisableVectorize, DisableUnroll, AlignBytes));
}

void LoopGuard::markLoweredLatch(Instruction &Latch, bool DisableVectorize, bool DisableUnroll, unsigned AlignBytes) {
  Latch.setMetadata(LLVMContext::MD_loop, notes(Latch.getContext(), Latch.getMetadata(LLVMContext::MD_loop), DisableVectorize, DisableUnroll, AlignBytes));
}

bool LoopGuard::isLowered(const Loop &L) { return findOptionMDForLoop(&L, kLowered) != nullptr; }

// ---------------------------------------------------------------------------------------------------------------------
// Moving a region into a function of its own

namespace {

bool inVectorRegister(Type *T) { // or in one of the x87, which preserve_most does not keep either
  if (T->isFPOrFPVectorTy() || T->isVectorTy())
    return true;
  return any_of(T->subtypes(), inVectorRegister);
}

} // namespace

bool Outliner::hasLiveVectorOrFP(Function &Caller, CallInst *Call) {
  DominatorTree Tree(Caller);
  const Instruction *Behind = Call->getNextNode();
  auto Live = [&](Value &V) {
    if (!inVectorRegister(V.getType()))
      return false;
    if (auto *I = dyn_cast<Instruction>(&V); I && (I == Call || !isPotentiallyReachable(I, Call, nullptr, &Tree)))
      return false; // it does not exist yet when the call is made
    return any_of(V.uses(), [&](const Use &U) {
      auto *I = cast<Instruction>(U.getUser());
      if (I == Call)
        return false;
      if (auto *P = dyn_cast<PHINode>(I))
        return isPotentiallyReachable(Behind, P->getIncomingBlock(U)->getTerminator(), nullptr, &Tree);
      return isPotentiallyReachable(Behind, I, nullptr, &Tree);
    });
  };
  return any_of(Caller.args(), Live) || any_of(instructions(Caller), Live);
}

OutlineResult Outliner::extractRegion(Function &Caller, ArrayRef<BasicBlock *> Blocks, DominatorTree &DT, const OutlineOptions &Opt) {
  OutlineResult R;
  if (Blocks.empty()) {
    R.Why = "nothing to outline";
    return R;
  }
  for (const BasicBlock *B : Blocks) {
    if (B->getParent() != &Caller || B->isEHPad()) {
      R.Why = "a block that cannot be moved";
      return R;
    }
    for (const Instruction &I : *B)
      if (I.mayThrow(/*IncludePhaseOneUnwind=*/true) || isa<InvokeInst>(I)) {
        R.Why = "something in it may unwind";
        return R;
      }
  }
  CodeExtractorAnalysisCache Cache(Caller);
  CodeExtractor CE(Blocks, &DT, /*AggregateArgs=*/false, nullptr, nullptr, nullptr, /*AllowVarArgs=*/false, /*AllowAlloca=*/false, nullptr, {}, Opt.Suffix.str(),
                   /*ArgsInZeroAddressSpace=*/false, /*VoidReturnWithSingleOutput=*/false);
  if (!CE.isEligible()) {
    R.Why = "LLVM cannot outline it";
    return R;
  }
  Function *Out = CE.extractCodeRegion(Cache);
  DT.recalculate(Caller);
  if (!Out) {
    R.Why = "LLVM cannot outline it";
    return R;
  }
  if (!Out->hasOneUse() || !isa<CallInst>(Out->user_back()))
    report_fatal_error("evis: an outlined region with more than one call");
  auto *Call = cast<CallInst>(Out->user_back());
  // Copied from the function around it. AlwaysInline would undo everything, and what is said about memory was about the other one.
  for (Attribute::AttrKind A : {Attribute::NoReturn, Attribute::Memory, Attribute::Cold, Attribute::Hot})
    Out->removeFnAttr(A);
  if (Opt.StripInlineHints)
    for (Attribute::AttrKind A : {Attribute::AlwaysInline, Attribute::InlineHint})
      Out->removeFnAttr(A);
  if (Opt.ColdStub)
    Out->addFnAttr(Attribute::Cold);
  if (!Out->hasFnAttribute(Attribute::AlwaysInline)) // LLVM does not accept the two together
    Out->addFnAttr(Attribute::NoInline);
  Out->addFnAttr(Attribute::NoUnwind);
  Out->addFnAttr(OutlinedAttr);
  Out->setPersonalityFn(nullptr);
  if (Opt.AlignBytes)
    Out->setAlignment(Align(Opt.AlignBytes));
  Out->setLinkage(GlobalValue::InternalLinkage);
  const Triple &T = Caller.getParent()->getTargetTriple();
  R.UsedPreserveMost = Opt.PreserveMost && T.isX86_64() && !T.isX32() && !T.isOSWindows() && !hasLiveVectorOrFP(Caller, Call);
  const CallingConv::ID Conv = R.UsedPreserveMost ? CallingConv::PreserveMost : CallingConv::C;
  Out->setCallingConv(Conv);
  Call->setCallingConv(Conv);
  R.Fn = Out;
  R.Call = Call;
  return R;
}

// ---------------------------------------------------------------------------------------------------------------------
// Trying something on a copy first

CloneRehearsal::CloneRehearsal(Function &Orig, FunctionAnalysisManager *FAM) : FAM(FAM) { Clone = CloneFunction(&Orig, VMap); }

CloneRehearsal::~CloneRehearsal() {
  // First the analyses, then the function: a result that is left would point to nothing, and be found again by the next function at this address.
  auto Drop = [&](Function *F) {
    if (FAM)
      FAM->clear(*F, F->getName());
    if (!F->use_empty())
      F->replaceAllUsesWith(PoisonValue::get(F->getType()));
    F->eraseFromParent();
  };
  Drop(Clone);
  for (Function *F : reverse(ExtraFns))
    Drop(F);
  for (GlobalVariable *G : reverse(ExtraGlobals)) {
    if (!G->use_empty())
      G->replaceAllUsesWith(PoisonValue::get(G->getType()));
    G->eraseFromParent();
  }
}

bool CloneRehearsal::verify(std::string &Why, bool InjectFault) {
  if (InjectFault) // a block that ends nowhere
    Clone->back().getTerminator()->eraseFromParent();
  std::string S;
  raw_string_ostream OS(S);
  bool Bad = verifyFunction(*Clone, &OS);
  for (Function *F : ExtraFns)
    if (!F->isDeclaration())
      Bad |= verifyFunction(*F, &OS);
  if (Bad)
    Why = "LLVM does not accept the changed copy: " + S;
  return !Bad;
}

// ---------------------------------------------------------------------------------------------------------------------
// Kernels in assembly

Function *emitAsmKernelFunction(Module &M, StringRef Name, StringRef IntelAsmBody, FunctionType *FT, unsigned AlignLog2, bool Nest7thParam) {
  if (Function *F = M.getFunction(Name))
    return F;
  const std::string N = Name.str(), Mine = ".L" + N + "_";
  std::string Asm = IntelAsmBody.str();
  for (size_t At = 0; (At = Asm.find(".L", At)) != std::string::npos; At += Mine.size()) // labels of this kernel only
    Asm.replace(At, 2, Mine);
  if (Asm.empty() || Asm.back() != '\n')
    Asm += '\n';
  // Every module that needs the function brings a copy, and the linker keeps one. When LLVM links modules it puts their assembly into one text, where a
  // second definition would be an error: .ifndef leaves that one out.
  M.appendModuleInlineAsm(".ifndef " + N + "\n.section .text." + N + ",\"axG\",@progbits," + N + ",comdat\n.weak " + N + "\n.hidden " + N + "\n.p2align " + std::to_string(AlignLog2) +
                          "\n.type " + N + ",@function\n" + N + ":\n.intel_syntax noprefix\n" + Asm + ".att_syntax\n.size " + N + ",.-" + N + "\n.text\n.endif\n");
  Function *F = Function::Create(FT, GlobalValue::ExternalLinkage, Name, M);
  F->setVisibility(GlobalValue::HiddenVisibility);
  F->setDSOLocal(true);
  F->setDoesNotThrow();
  F->setWillReturn();
  F->addFnAttr(Attribute::NoCallback);
  F->addFnAttr(Attribute::NoFree);
  F->addFnAttr(Attribute::NoRecurse);
  if (Nest7thParam && FT->getNumParams() >= 7)
    F->addParamAttr(6, Attribute::Nest);
  return F;
}

} // namespace evis
