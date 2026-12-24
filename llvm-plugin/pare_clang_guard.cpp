// pare_clang_guard.cpp - what C and C++ do not say: that the buffers of a loop do not overlap.
//
// In Rust `&mut [u8]` comes with `noalias`. In C a store through `uint8_t *` may change anything, the length and the pointers
// that the loop itself reads from a struct or a std::vector included. So they are loaded again in every turn, no turn count is
// known in front of the loop, and neither LLVM's vectorizer nor the kernels of pare_x86_lower.cpp can do anything with it.
//
//   PARE_GUARD_DRAFT=<dir>   write drafts, see below, and one JSON file that says what is what. Nothing gets faster
//   PARE_GUARD_PLAN=<file>   finish the drafts that tools/pare_clang/apart_guard.py has proved. Every other loop stays as it is
//   PARE_GUARD_ALL=1         also loops that read no lengths or pointers from memory. LLVM's vectorizer tests those by itself
//   PARE_GUARD_LOG=<file>    one JSON line per loop: what was done, or why not
//
// Without one of the first two the plugin adds no pass at all. It has to be loaded in front of the other plugins, which then see its result.
//
// THE REWRITE. The loop itself is not touched. In front of it goes
//
//     held  = freeze(load cell) ...                  every length or pointer that the loop reads from an address that never changes
//     if (f.pare.guard.N(values, cells))             enough turns, not absurdly many, and every range written is apart from all others
//       f.pare.fast.N(values, held)                  a copy of the loop in a function of its own, with `held` in place of the loads
//     else
//       the old loop, byte for byte
//
// THE POLARITY. `apart` is true when it is SAFE. LLVM's own runtime checks (LoopAccessAnalysis, addRuntimeChecks) are true on
// CONFLICT. Nothing in this file calls those.
//
// WHY IT MAY BE BELIEVED. A draft is the rewrite without a single `noalias`. The contract plugin reads the draft: the old loop, the
// copy and the guard, each as terms. apart_guard.py proves from these, with Bitwuzla and Z3, that
//   1. the guard implies that in no two turns a store of the copy meets another access through another pointer, or a cell;
//   2. one turn of the copy does what one turn of the old loop does, as long as the cells hold what they held.
// So the formula that is proved is the one that was emitted, not a second one that should be equal. Only then this pass runs again,
// makes the same draft, compares its hash with the proved one, and adds `noalias` to the parameters that the proof names. The plan
// is tied to the whole module by a hash.
//
// TRUSTED here: that `held` is what the cell contains when the loop begins (`contentOf`), that guard, copy and call get the same
// frozen values, and LLVM's own utilities for copying a loop and moving it into a function.

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/MustExecute.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/CodeExtractor.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include <cstdlib>
#include <optional>

using namespace llvm;

namespace {

constexpr uint64_t MinTurns = 32;            // below this the tests cost more than they can bring back
constexpr uint64_t MaxTurns = 1ull << 40;    // so that no size wraps: a step has at most 2^16 bytes
constexpr uint64_t MaxStep = 1ull << 16;
constexpr uint64_t MaxTable = 1ull << 20;    // how far an address that is not linear may wander
constexpr unsigned MaxTests = 16;

bool wants(const char *Name) {
  const char *V = std::getenv(Name);
  return V && *V;
}

std::string sha256(StringRef Text) {
  SHA256 H;
  H.update(Text);
  auto D = H.final();
  return toHex(ArrayRef<uint8_t>(D.data(), D.size()), /*LowerCase=*/true);
}

std::string textOf(const Module &M) {
  std::string S;
  raw_string_ostream(S) << M;
  return S;
}

void append(const char *Path, json::Object O) {
  if (!Path || !*Path)
    return;
  std::string S;
  raw_string_ostream(S) << json::Value(std::move(O)) << "\n";
  std::error_code EC;
  raw_fd_ostream OS(Path, EC, sys::fs::OF_Append);
  if (!EC)
    OS << S;
}

// [X, X + SizeX) and [Y, Y + SizeY) share no byte: true when SAFE. Exact for all inputs, addresses that wrap around included.
Value *apart(IRBuilder<> &B, Value *X, Value *SizeX, Value *Y, Value *SizeY) {
  return B.CreateAnd(B.CreateICmpUGE(B.CreateSub(Y, X), SizeX), B.CreateICmpUGE(B.CreateSub(X, Y), SizeY));
}

// -- one loop -----------------------------------------------------------------------------------------------------

struct Cell { // a value that the loop reads from memory in every turn, from an address that never changes
  WeakTrackingVH Load; // in the old loop
  WeakTrackingVH Address, Held;
  uint64_t Bytes;
  unsigned Hull = 0; // which pointer of the guard covers it, and how far behind it lies
  int64_t Offset = 0;
};

struct Draft {
  Function *Fast = nullptr, *Guard = nullptr;
  CallInst *CallFast = nullptr, *CallGuard = nullptr;
  WeakTrackingVH Header; // of the old loop
  SmallVector<Cell, 8> Cells;
  SmallVector<WeakTrackingVH, 16> Given; // what the parameters of both functions stand for in the caller, before `freeze`
  unsigned Tests = 0;
  std::string Digest;
};

// A range of bytes that the copy touches: [Base + Lo, + Step * (turns - 1) + Bytes).
struct Span {
  Value *Base;
  const SCEV *Lo;
  uint64_t Step, Bytes;
  bool Write;
};

// SCEVs of the copy as code in the guard. No flags, so nothing here can be poison.
struct Emitter {
  IRBuilder<> &B;
  DenseMap<const Value *, Value *> Args;
  DenseMap<const SCEV *, Value *> Known;

  explicit Emitter(IRBuilder<> &B) : B(B) {}

  // Pointers come out as integers. Null if there is something the guard cannot compute.
  Value *emit(const SCEV *S) {
    if (Value *V = Known.lookup(S))
      return V;
    Value *V = make(S);
    return V ? Known[S] = V : nullptr;
  }

private:
  Value *make(const SCEV *S) {
    Type *T = S->getType()->isPointerTy() ? B.getInt64Ty() : S->getType();
    auto Fold = [&](auto Join) -> Value * {
      Value *R = nullptr;
      for (const SCEV *Op : cast<SCEVNAryExpr>(S)->operands()) {
        Value *V = emit(Op);
        if (!V)
          return nullptr;
        R = R ? Join(R, V) : V;
      }
      return R;
    };
    auto Pick = [&](Intrinsic::ID I) { return Fold([&](Value *X, Value *Y) { return B.CreateBinaryIntrinsic(I, X, Y); }); };
    switch (S->getSCEVType()) {
    case scConstant:
      return cast<SCEVConstant>(S)->getValue();
    case scTruncate:
    case scZeroExtend:
    case scSignExtend: {
      Value *V = emit(cast<SCEVCastExpr>(S)->getOperand(0));
      return !V ? nullptr : S->getSCEVType() == scTruncate ? B.CreateTrunc(V, T) : S->getSCEVType() == scZeroExtend ? B.CreateZExt(V, T) : B.CreateSExt(V, T);
    }
    case scPtrToInt:
    case scPtrToAddr: {
      Value *V = emit(cast<SCEVCastExpr>(S)->getOperand(0));
      return V && V->getType() == T ? V : nullptr;
    }
    case scAddExpr:
      return Fold([&](Value *X, Value *Y) { return B.CreateAdd(X, Y); });
    case scMulExpr:
      return Fold([&](Value *X, Value *Y) { return B.CreateMul(X, Y); });
    case scUDivExpr: {
      auto *D = cast<SCEVUDivExpr>(S);
      auto *By = dyn_cast<SCEVConstant>(static_cast<const SCEV *>(D->getRHS()));
      Value *V = By && !By->getAPInt().isZero() ? emit(D->getLHS()) : nullptr;
      return V ? B.CreateUDiv(V, By->getValue()) : nullptr;
    }
    case scUMaxExpr:
      return Pick(Intrinsic::umax);
    case scSMaxExpr:
      return Pick(Intrinsic::smax);
    case scUMinExpr:
    case scSequentialUMinExpr: // all values are frozen, so the order does not matter
      return Pick(Intrinsic::umin);
    case scSMinExpr:
      return Pick(Intrinsic::smin);
    case scUnknown: {
      Value *V = cast<SCEVUnknown>(S)->getValue();
      if (auto It = Args.find(V); It != Args.end())
        V = It->second;
      else if (!isa<GlobalVariable>(V))
        return nullptr;
      return V->getType()->isPointerTy() ? B.CreatePtrToInt(V, B.getInt64Ty()) : V;
    }
    default:
      return nullptr;
    }
  }
};

struct Maker {
  Function &F;
  std::string Name; // of the function that this is about, also when `F` is a copy for trying out
  std::string Why;
  SmallVector<Function *, 2> Made;

  Maker(Function &F, StringRef Name) : F(F), Name(Name) {}

  std::nullopt_t no(const Twine &T) {
    Why = T.str();
    return std::nullopt;
  }

  // Instructions that the copy may contain. Anything that could end the program, take time or touch memory unseen is out.
  static const char *unwelcome(const Loop &L) {
    for (BasicBlock *B : L.blocks()) {
      if (B->isEHPad())
        return "exception handling";
      if (!isa<UncondBrInst, CondBrInst, SwitchInst>(B->getTerminator()))
        return "a terminator that is no branch";
      for (Instruction &I : *B) {
        if (auto *X = dyn_cast<LoadInst>(&I); X && X->isSimple() && !X->getPointerAddressSpace())
          continue;
        if (auto *X = dyn_cast<StoreInst>(&I); X && X->isSimple() && !X->getPointerAddressSpace())
          continue;
        if (auto *X = dyn_cast<IntrinsicInst>(&I); X && X->doesNotAccessMemory() && X->willReturn() && X->doesNotThrow() && !X->isConvergent())
          continue;
        if (isa<CallBase>(I))
          return "a call";
        if (I.mayReadOrWriteMemory() || I.mayThrow() || !I.willReturn())
          return "an instruction with side effects";
      }
    }
    return nullptr;
  }

  // The same address: one value, or one base and one offset.
  static bool same(const Value *X, const Value *Y, const DataLayout &DL) {
    APInt A(64, 0), C(64, 0);
    return X == Y || (X->stripAndAccumulateConstantOffsets(DL, A, true) == Y->stripAndAccumulateConstantOffsets(DL, C, true) && A == C);
  }

  // What the cell contains at the end of `At`. A load a little further up that nothing can have changed since then, or else a
  // new load. That one cannot fail: the first turn of the loop reads the same address, whatever happens. It carries no
  // promises of the old load, whose value may be another one if the guard is about to say no.
  static Value *contentOf(LoadInst *Old, Value *Address, BasicBlock *At) {
    const DataLayout &DL = Old->getDataLayout();
    unsigned Left = 100;
    for (BasicBlock *B = At; B && Left; B = B->getSinglePredecessor())
      for (Instruction &I : reverse(*B)) {
        if (!Left--)
          break;
        if (auto *X = dyn_cast<LoadInst>(&I); X && X->isSimple() && X->getType() == Old->getType() && same(X->getPointerOperand(), Address, DL))
          return X;
        if (I.mayWriteToMemory()) {
          Left = 0;
          break;
        }
        if (&I == &At->front() && B == At && At->isEntryBlock())
          Left = 0;
      }
    IRBuilder<> B(At->getTerminator());
    return B.CreateAlignedLoad(Old->getType(), Address, Old->getAlign(), "pare.cell");
  }

  // V computed in front of the loop, at the end of `At`. Null if that needs memory or something that may fail.
  static Value *outside(Value *V, const Loop &L, BasicBlock *At, unsigned Depth = 0) {
    if (L.isLoopInvariant(V))
      return V;
    auto *I = dyn_cast<Instruction>(V);
    if (!I || Depth > 4 || !isa<GetElementPtrInst, CastInst, BinaryOperator>(I) || !isSafeToSpeculativelyExecute(I))
      return nullptr;
    SmallVector<Value *, 4> Ops;
    for (Value *X : I->operands()) {
      Ops.push_back(outside(X, L, At, Depth + 1));
      if (!Ops.back())
        return nullptr;
    }
    Instruction *N = I->clone();
    for (unsigned J = 0; J < Ops.size(); ++J)
      N->setOperand(J, Ops[J]);
    N->dropPoisonGeneratingAnnotations();
    N->insertBefore(At->getTerminator()->getIterator());
    return N;
  }

  // Replaces the loads of cells in the copy by values from in front of it. `Back` leads from the copy to the old loop.
  void hold(Loop &Copy, BasicBlock *Test, const DenseMap<Value *, Value *> &Back, const Loop &Old, const DominatorTree &DT, Draft &D) {
    SimpleLoopSafetyInfo Safe;
    Safe.computeLoopSafetyInfo(&Old);
    ICFLoopSafetyInfo Order;
    Order.computeLoopSafetyInfo(&Old);
    SmallPtrSet<Value *, 8> Late; // held values that the old loop only reads after it has written something
    for (bool Again = true; Again;) {
      Again = false;
      SmallVector<LoadInst *, 16> Loads;
      for (BasicBlock *B : Copy.blocks())
        for (Instruction &I : *B)
          if (auto *X = dyn_cast<LoadInst>(&I))
            Loads.push_back(X);
      for (LoadInst *X : Loads) {
        auto *O = cast<LoadInst>(Back.lookup(X));
        Type *T = X->getType();
        if (!(T->isPointerTy() || (T->isIntegerTy() && T->getIntegerBitWidth() <= 64 && T->getIntegerBitWidth() % 8 == 0)) || !Safe.isGuaranteedToExecute(*O, &DT, &Old))
          continue;
        if (auto *G = dyn_cast<GlobalVariable>(getUnderlyingObject(X->getPointerOperand())); G && G->isConstant())
          continue; // nothing can change it
        // An address made of another held value is only certain to be the one that the first turn uses if that value was read before
        // the first store. Else the old program might never have looked there.
        SmallPtrSet<Value *, 8> Seen;
        SmallVector<Value *, 8> Work{X->getPointerOperand()};
        bool Sure = true;
        while (!Work.empty()) {
          Value *V = Work.pop_back_val();
          if (!Seen.insert(V).second)
            continue;
          Sure &= !Late.contains(V);
          if (auto *I = dyn_cast<Instruction>(V); I && (Copy.contains(I) || I->getParent() == Test) && !isa<LoadInst, PHINode>(I))
            append_range(Work, I->operands());
        }
        Value *Address = outside(X->getPointerOperand(), Copy, Test);
        if (!Address)
          continue;
        // `p[4*i]`, `p[4*i+1]`, ... read `p` once each. All of them get one value, or the guard would find that `p` overlaps itself.
        const DataLayout &DL = F.getDataLayout();
        auto *Twin = find_if(D.Cells, [&](const Cell &C) { return C.Load->getType() == T && same(C.Address, Address, DL); });
        Value *Raw, *Held;
        if (Twin != D.Cells.end()) {
          Raw = Held = Twin->Held;
          if (auto *Z = dyn_cast<FreezeInst>(Held))
            Raw = Z->getOperand(0);
        } else if (Sure) {
          Raw = Held = contentOf(O, Address, Test);
          if (!isGuaranteedNotToBeUndefOrPoison(Raw))
            Held = IRBuilder<>(Test->getTerminator()).CreateFreeze(Raw, "pare.held");
        } else
          continue;
        D.Cells.push_back({O, Address, Held, F.getDataLayout().getTypeStoreSize(T).getFixedValue()});
        if (!Order.doesNotWriteMemoryBefore(*O, &Old))
          Late.insert(Held);
        X->replaceAllUsesWith(Held);
        X->eraseFromParent();
        // A pointer that was loaded in front of the loop and is loaded again at the end of each turn.
        for (PHINode &P : make_early_inc_range(Copy.getHeader()->phis())) {
          bool Same = true, Any = false;
          for (unsigned I = 0; I < P.getNumIncomingValues(); ++I) {
            Value *V = P.getIncomingValue(I);
            Any |= V == Held && Copy.contains(P.getIncomingBlock(I));
            Same &= V == Held || V == Raw || V == &P;
          }
          if (Same && Any) {
            P.replaceAllUsesWith(Held);
            P.eraseFromParent();
          }
        }
        Again = true;
      }
    }
  }

  // Where the copy reads and writes. False if something cannot be said in front of it.
  bool spans(ScalarEvolution &SE, Loop &L, const SCEV *Turns, SmallVectorImpl<Span> &Out) {
    Type *I64 = Type::getInt64Ty(F.getContext());
    for (BasicBlock *B : L.blocks())
      for (Instruction &I : *B) {
        auto *Ld = dyn_cast<LoadInst>(&I);
        auto *St = dyn_cast<StoreInst>(&I);
        if (!Ld && !St)
          continue;
        const SCEV *At = SE.getSCEV(Ld ? Ld->getPointerOperand() : St->getPointerOperand());
        auto *Root = dyn_cast<SCEVUnknown>(SE.getPointerBase(At));
        if (!Root || !isa<Argument, GlobalVariable>(Root->getValue()))
          return no("an address whose pointer is not known in front of the loop"), false;
        if (auto *G = dyn_cast<GlobalVariable>(Root->getValue()); G && G->isConstant() && Ld)
          continue; // nothing can change it
        const SCEV *Off = SE.getMinusSCEV(At, Root);
        if (isa<SCEVCouldNotCompute>(Off) || Off->getType() != I64)
          return no("an offset that is not known"), false;
        TypeSize Size = SE.getDataLayout().getTypeStoreSize(Ld ? Ld->getType() : St->getValueOperand()->getType());
        if (Size.isScalable())
          return no("a size that is not known"), false;
        Span S{Root->getValue(), SE.getZero(I64), 0, Size.getFixedValue(), St != nullptr};
        SmallVector<const SCEV *, 4> Parts;
        if (auto *A = dyn_cast<SCEVAddExpr>(Off))
          for (const SCEV *X : A->operands())
            Parts.push_back(X);
        else
          Parts.push_back(Off);
        for (const SCEV *X : Parts) {
          if (SE.isLoopInvariant(X, &L)) {
            S.Lo = SE.getAddExpr(S.Lo, X);
            continue;
          }
          if (auto *R = dyn_cast<SCEVAddRecExpr>(X); R && R->getLoop() == &L && R->isAffine())
            if (auto *K = dyn_cast<SCEVConstant>(R->getStepRecurrence(SE)); K && K->getAPInt().abs().ule(MaxStep) && !S.Step) {
              S.Lo = SE.getAddExpr(S.Lo, R->getStart());
              S.Step = K->getAPInt().abs().getZExtValue();
              if (K->getAPInt().isNegative()) // the last turn has the lowest address
                S.Lo = SE.getAddExpr(S.Lo, SE.getMulExpr(K, Turns));
              continue;
            }
          ConstantRange R = SE.getUnsignedRange(X);
          if (R.isFullSet() || (R.getUnsignedMax() - R.getUnsignedMin()).ugt(MaxTable))
            return no("an address that is neither linear nor in a small table"), false;
          S.Lo = SE.getAddExpr(S.Lo, SE.getConstant(R.getUnsignedMin()));
          S.Bytes += (R.getUnsignedMax() - R.getUnsignedMin()).getZExtValue();
        }
        // Ranges that lie a fixed distance from each other become one.
        bool Joined = false;
        for (Span &O : Out) {
          auto *Gap = O.Base == S.Base && O.Step == S.Step ? dyn_cast<SCEVConstant>(SE.getMinusSCEV(S.Lo, O.Lo)) : nullptr;
          if (!Gap || Gap->getAPInt().abs().ugt(4096))
            continue;
          int64_t G = Gap->getAPInt().getSExtValue();
          uint64_t End = std::max<int64_t>(O.Bytes, G + int64_t(S.Bytes));
          if (G < 0)
            O.Lo = S.Lo, End += uint64_t(-G);
          O.Bytes = End, O.Write |= S.Write, Joined = true;
          break;
        }
        if (!Joined)
          Out.push_back(S);
      }
    return true;
  }

  // Cells next to each other are tested as one range.
  void hulls(Draft &D, SmallVectorImpl<std::pair<Value *, uint64_t>> &Out) {
    const DataLayout &DL = F.getDataLayout();
    struct Hull {
      Value *Base;
      int64_t Lo, Hi;
      SmallVector<unsigned, 4> Members;
    };
    SmallVector<Hull, 4> All;
    SmallVector<unsigned, 8> By;
    SmallVector<std::pair<Value *, int64_t>, 8> Where;
    for (unsigned I = 0; I < D.Cells.size(); ++I) {
      APInt Off(64, 0);
      Value *Base = cast<Value>(D.Cells[I].Address)->stripAndAccumulateConstantOffsets(DL, Off, true);
      Where.push_back({Base, Off.getSExtValue()});
      By.push_back(I);
    }
    llvm::stable_sort(By, [&](unsigned A, unsigned C) { return Where[A].second < Where[C].second; });
    for (unsigned I : By) {
      auto [Base, Off] = Where[I];
      int64_t End = Off + int64_t(D.Cells[I].Bytes);
      auto *H = find_if(All, [&, Base = Base, Off = Off](Hull &X) { return X.Base == Base && Off <= X.Hi + 32; });
      if (H == All.end()) {
        All.push_back({Base, Off, End, {I}});
        continue;
      }
      H->Hi = std::max(H->Hi, End);
      H->Members.push_back(I);
    }
    for (Hull &H : All) {
      for (unsigned I : H.Members)
        D.Cells[I].Hull = Out.size(), D.Cells[I].Offset = Where[I].second - H.Lo;
      Out.push_back({D.Cells[H.Members[0]].Address, uint64_t(H.Hi - H.Lo)});
    }
  }

  std::optional<Draft> make(BasicBlock *Header, unsigned Number) {
    Draft D;
    DominatorTree DT(F);
    LoopInfo LI(DT);
    Loop *L = LI.getLoopFor(Header);
    if (!L || L->getHeader() != Header || !L->isInnermost())
      return no("no innermost loop");
    if (const char *W = unwelcome(*L))
      return no(W);
    if (none_of(L->blocks(), [](BasicBlock *B) { return any_of(*B, [](Instruction &I) { return isa<StoreInst>(I); }); }))
      return no("the loop writes nothing");
    if (!L->isSafeToClone() || Header->isEHPad() || any_of(predecessors(Header), [](BasicBlock *P) { return !isa<UncondBrInst, CondBrInst, SwitchInst>(P->getTerminator()); }))
      return no("a loop that cannot be copied");

    simplifyLoop(L, &DT, &LI, nullptr, nullptr, nullptr, /*PreserveLCSSA=*/false); // a block in front of it, and exits of its own
    formLCSSA(*L, DT, &LI, nullptr);
    BasicBlock *Test = L->getLoopPreheader();
    if (!Test || !L->hasDedicatedExits())
      return no("a loop that cannot be copied");
    BasicBlock *Slow = SplitBlock(Test, Test->getTerminator(), &DT, &LI);
    ValueToValueMapTy Map;
    SmallVector<BasicBlock *, 8> Blocks, Exits;
    Loop *Copy = cloneLoopWithPreheader(Slow, Test, L, Map, ".pare", &LI, &DT, Blocks);
    remapInstructionsInBlocks(Blocks, Map);
    L->getUniqueExitBlocks(Exits);
    for (BasicBlock *E : Exits)
      for (PHINode &P : E->phis())
        for (unsigned I = 0, N = P.getNumIncomingValues(); I < N; ++I) {
          Value *V = P.getIncomingValue(I), *W = Map.lookup(V);
          P.addIncoming(W ? W : V, cast<BasicBlock>(Map.lookup(P.getIncomingBlock(I))));
        }
    Instruction *Old = Test->getTerminator();
    auto *Fork = IRBuilder<>(Old).CreateCondBr(ConstantInt::getTrue(F.getContext()), Blocks[0], Slow);
    Old->eraseFromParent();
    DenseMap<Value *, Value *> Back;
    for (BasicBlock *B : L->blocks())
      for (Instruction &I : *B)
        if (Value *V = Map.lookup(&I))
          Back[V] = &I;
    DT.recalculate(F);
    hold(*Copy, Test, Back, *L, DT, D);
    if (D.Cells.empty() && !wants("PARE_GUARD_ALL"))
      return no("reads no length or pointer from memory: LLVM tests such loops by itself");

    DT.recalculate(F);
    CodeExtractorAnalysisCache Cache(F);
    CodeExtractor CE(Blocks, &DT, /*AggregateArgs=*/false, nullptr, nullptr, nullptr, /*AllowVarArgs=*/false, /*AllowAlloca=*/false, nullptr, {},
                     "pare.fast", /*ArgsInZeroAddressSpace=*/false, /*VoidReturnWithSingleOutput=*/false);
    if (!CE.isEligible())
      return no("a loop that cannot be moved into a function");
    SetVector<Value *> In, Outs;
    D.Fast = CE.extractCodeRegion(Cache, In, Outs);
    if (!D.Fast)
      return no("a loop that cannot be moved into a function");
    Made.push_back(D.Fast);
    D.Fast->setName(Name + ".pare.fast." + Twine(Number));
    D.CallFast = cast<CallInst>(D.Fast->user_back());
    D.Fast->removeFnAttr(Attribute::AlwaysInline);
    D.Fast->removeFnAttr(Attribute::InlineHint);
    D.Fast->removeFnAttr(Attribute::Memory); // what the caller does with its arguments says nothing about these
    D.Fast->addFnAttr(Attribute::NoInline);
    if (any_of(D.Fast->args(), [](Argument &A) { return A.hasNoAliasAttr(); }))
      return no("a promise that nobody has proved");

    // Guard and copy see the same values. An undefined one could be another one at every look.
    for (Use &U : D.CallFast->args()) {
      Value *V = U.get();
      D.Given.push_back(V);
      if (!isGuaranteedNotToBeUndefOrPoison(V, nullptr, Fork, &DT))
        U.set(IRBuilder<>(Fork).CreateFreeze(V, "pare.same"));
      if (auto *A = dyn_cast<FreezeInst>(V))
        for (Cell &C : D.Cells)
          if (C.Held == A)
            D.Given.back() = A;
    }

    // What the guard has to say, read off the copy.
    DominatorTree FDT(*D.Fast);
    LoopInfo FLI(FDT);
    AssumptionCache AC(*D.Fast);
    TargetLibraryInfoImpl TLII(F.getParent()->getTargetTriple());
    TargetLibraryInfo TLI(TLII, D.Fast);
    ScalarEvolution SE(*D.Fast, TLI, AC, FDT, FLI);
    if (FLI.getTopLevelLoops().size() != 1 || !FLI.getTopLevelLoops()[0]->isInnermost())
      return no("not one loop");
    Loop *FL = FLI.getTopLevelLoops()[0];
    const SCEV *Turns = SE.getBackedgeTakenCount(FL);
    if (isa<SCEVCouldNotCompute>(Turns))
      Turns = SE.getSymbolicMaxBackedgeTakenCount(FL);
    if (isa<SCEVCouldNotCompute>(Turns) || SE.getTypeSizeInBits(Turns->getType()) > 64)
      return no("no bound for the number of turns");
    if (Turns->getType()->isPointerTy())
      return no("a number of turns that is a pointer");
    Turns = SE.getNoopOrZeroExtend(Turns, Type::getInt64Ty(F.getContext()));
    if (auto *K = dyn_cast<SCEVConstant>(Turns); K && K->getAPInt().ult(MinTurns - 1))
      return no("too few turns");
    SmallVector<Span, 8> Ranges;
    if (!spans(SE, *FL, Turns, Ranges))
      return std::nullopt;
    SmallVector<std::pair<Value *, uint64_t>, 4> Hulls;
    hulls(D, Hulls);

    // The guard: a function of the same values and one pointer for each group of cells.
    SmallVector<Type *, 16> Types;
    for (Argument &A : D.Fast->args())
      Types.push_back(A.getType());
    Types.append(Hulls.size(), PointerType::get(F.getContext(), 0));
    D.Guard = Function::Create(FunctionType::get(Type::getInt1Ty(F.getContext()), Types, false), GlobalValue::InternalLinkage, Name + ".pare.guard." + Twine(Number), F.getParent());
    Made.push_back(D.Guard);
    D.Guard->setDoesNotThrow();
    D.Guard->setWillReturn();
    D.Guard->setDoesNotAccessMemory();
    for (const char *A : {"target-cpu", "target-features", "tune-cpu"})
      if (F.hasFnAttribute(A))
        D.Guard->addFnAttr(F.getFnAttribute(A));
    IRBuilder<> B(BasicBlock::Create(F.getContext(), "", D.Guard));
    Emitter E(B);
    for (Argument &A : D.Fast->args())
      E.Args[&A] = D.Guard->getArg(A.getArgNo());
    Value *N = E.emit(Turns);
    if (!N)
      return no("a number of turns that the guard cannot compute");
    Value *Ok = B.CreateICmpULT(B.CreateSub(N, B.getInt64(MinTurns - 1)), B.getInt64(MaxTurns));
    struct Place {
      const Value *Base;
      Value *At, *Size;
      bool Write;
    };
    SmallVector<Place, 8> Places;
    for (const Span &S : Ranges) {
      Value *Lo = E.emit(SE.getAddExpr(SE.getPtrToIntExpr(SE.getSCEV(S.Base), B.getInt64Ty()), S.Lo));
      if (!Lo)
        return no("an address that the guard cannot compute");
      Value *Size = S.Step ? B.CreateAdd(B.CreateMul(N, B.getInt64(S.Step)), B.getInt64(S.Bytes)) : B.getInt64(S.Bytes);
      Places.push_back({S.Base, Lo, Size, S.Write});
    }
    for (unsigned I = 0; I < Hulls.size(); ++I)
      Places.push_back({nullptr, B.CreatePtrToInt(D.Guard->getArg(D.Fast->arg_size() + I), B.getInt64Ty()), B.getInt64(Hulls[I].second), false});
    for (unsigned I = 0; I < Places.size(); ++I)
      for (unsigned J = I + 1; J < Places.size(); ++J) {
        const Place &X = Places[I], &Y = Places[J];
        if (!(X.Write || Y.Write) || X.Base == Y.Base)
          continue;
        Ok = B.CreateAnd(Ok, apart(B, X.At, X.Size, Y.At, Y.Size));
        ++D.Tests;
      }
    if (!D.Tests)
      return no("nothing to test");
    if (D.Tests > MaxTests)
      return no("too many tests");
    B.CreateRet(Ok);

    SmallVector<Value *, 16> Now(D.CallFast->args());
    for (auto &[P, Size] : Hulls)
      Now.push_back(P);
    D.CallGuard = IRBuilder<>(Fork).CreateCall(D.Guard, Now);
    Fork->setCondition(D.CallGuard);
    Fork->setMetadata(LLVMContext::MD_prof, MDBuilder(F.getContext()).createLikelyBranchWeights());
    D.Header = Header;
    D.Digest = digest(D);
    return D;
  }

  // Of the copy and the guard, without names, which depend on everything else in the module.
  static std::string digest(const Draft &D) {
    std::string S;
    raw_string_ostream OS(S);
    for (Function *G : {D.Fast, D.Guard}) {
      for (Argument &A : G->args())
        A.setName("");
      for (BasicBlock &B : *G) {
        B.setName("");
        for (Instruction &I : B)
          if (!I.getType()->isVoidTy())
            I.setName("");
      }
      G->print(OS);
    }
    std::string R; // `#12` and `!34` are numbers that LLVM hands out in the order in which it prints
    for (size_t I = 0; I < S.size(); ++I) {
      R += S[I];
      if (S[I] == '#' || S[I] == '!')
        while (I + 1 < S.size() && isDigit(S[I + 1]))
          ++I;
    }
    return sha256(R);
  }

  void undo() {
    for (Function *G : reverse(Made)) {
      G->replaceAllUsesWith(PoisonValue::get(G->getType()));
      G->eraseFromParent();
    }
    Made.clear();
  }
};

// -- the module ---------------------------------------------------------------------------------------------------

json::Array placeOf(const Value *V) { // [block, instruction], as the contract plugin counts them
  auto *I = cast<Instruction>(V);
  int64_t B = 0, N = 0;
  for (const BasicBlock &X : *I->getFunction()) {
    if (&X == I->getParent())
      break;
    ++B;
  }
  for (const Instruction &X : *I->getParent()) {
    if (&X == I)
      break;
    ++N;
  }
  return json::Array{B, N};
}

json::Object describe(const Draft &D, StringRef Id) {
  json::Array Args, Cells;
  for (unsigned I = 0; I < D.Given.size(); ++I) {
    const Value *V = D.Given[I];
    int64_t K = find_if(D.Cells, [&](const Cell &C) { return C.Held == V; }) - D.Cells.begin();
    if (K < int64_t(D.Cells.size()))
      Args.push_back(json::Object{{"cell", K}});
    else if (auto *A = dyn_cast<Argument>(V))
      Args.push_back(json::Object{{"arg", int64_t(A->getArgNo())}});
    else if (isa<Instruction>(V))
      Args.push_back(json::Object{{"at", placeOf(V)}});
    else
      Args.push_back(json::Object{{"other", true}});
  }
  for (const Cell &C : D.Cells) {
    const Value *Raw = C.Held;
    if (auto *Z = dyn_cast<FreezeInst>(Raw))
      Raw = Z->getOperand(0);
    Cells.push_back(json::Object{{"load", placeOf(C.Load)}, {"bytes", int64_t(C.Bytes)}, {"hull", int64_t(C.Hull)}, {"offset", C.Offset},
                                 {"held", isa<Instruction>(Raw) ? json::Value(placeOf(Raw)) : json::Value(nullptr)}});
  }
  const auto *H = cast<BasicBlock>(D.Header);
  int64_t N = 0;
  for (const BasicBlock &B : *H->getParent()) {
    if (&B == H)
      break;
    ++N;
  }
  return json::Object{{"id", Id},           {"function", H->getParent()->getName()}, {"header_block", N}, {"fast", D.Fast->getName()}, {"guard", D.Guard->getName()},
                      {"digest", D.Digest}, {"tests", int64_t(D.Tests)},              {"args", std::move(Args)}, {"cells", std::move(Cells)}};
}

struct GuardPass : PassInfoMixin<GuardPass> {
  FunctionPassManager Cleanup;
  explicit GuardPass(FunctionPassManager C) : Cleanup(std::move(C)) {}
  static bool isRequired() { return true; }

  struct Plan {
    StringMap<json::Object> Loops; // id -> entry
    std::string Why;
  };

  static Plan read(const char *Path, StringRef Module) {
    Plan P;
    auto File = MemoryBuffer::getFile(Path);
    if (!File) {
      P.Why = "the plan cannot be read";
      return P;
    }
    auto J = json::parse((*File)->getBuffer());
    if (!J) {
      consumeError(J.takeError());
      P.Why = "the plan is not JSON";
      return P;
    }
    auto *O = J->getAsObject();
    auto *Loops = O ? O->getArray("loops") : nullptr;
    if (!Loops || O->getInteger("version").value_or(0) != 1) {
      P.Why = "the plan has another format";
      return P;
    }
    if (O->getString("module").value_or("") != Module) {
      P.Why = "the plan was proved for another module";
      return P;
    }
    std::string All = Module.str() + "\n";
    for (json::Value &V : *Loops) {
      auto *E = V.getAsObject();
      auto *Params = E ? E->getArray("noalias") : nullptr;
      if (!Params || !E->getString("id") || !E->getString("digest") || E->getString("proof").value_or("").empty()) {
        P.Why = "an entry without a proof";
        break;
      }
      All += E->getString("id")->str() + " " + E->getString("digest")->str() + " " + E->getString("proof")->str();
      for (json::Value &X : *Params)
        All += " " + std::to_string(X.getAsInteger().value_or(-1));
      All += "\n";
      P.Loops[*E->getString("id")] = *E;
    }
    if (P.Why.empty() && sha256(All) != O->getString("digest").value_or(""))
      P.Why = "the plan was changed after it was proved";
    if (!P.Why.empty())
      P.Loops.clear();
    return P;
  }

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &MAM) {
    FunctionAnalysisManager &AM = MAM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
    const char *Dir = std::getenv("PARE_GUARD_DRAFT"), *Path = std::getenv("PARE_GUARD_PLAN"), *Log = std::getenv("PARE_GUARD_LOG");
    const bool Finish = Path && *Path;
    const std::string Print = sha256(textOf(M));
    std::optional<Plan> P;
    if (Finish) {
      P = read(Path, Print);
      if (!P->Why.empty()) {
        errs() << "pare_clang_guard: plan refused, nothing is changed: " << P->Why << "\n";
        append(Log, json::Object{{"module", M.getModuleIdentifier()}, {"action", "refused"}, {"why", P->Why}});
        return PreservedAnalyses::all();
      }
    }
    auto Say = [&](StringRef Id, StringRef What, StringRef Why) { append(Log, json::Object{{"module", M.getModuleIdentifier()}, {"loop", Id}, {"action", What}, {"why", Why}}); };

    SmallVector<Function *> All;
    for (Function &F : M)
      if (!F.isDeclaration() && !F.hasAvailableExternallyLinkage() && !F.hasOptNone() && !F.hasFnAttribute(Attribute::Naked) && !F.hasFnAttribute(Attribute::OptimizeForSize) &&
          !F.hasFnAttribute(Attribute::SanitizeAddress) && !F.hasFnAttribute(Attribute::SanitizeMemory) && !F.hasFnAttribute(Attribute::SanitizeThread) &&
          !F.hasPersonalityFn())
        All.push_back(&F);
    std::vector<std::pair<std::string, Draft>> Done;
    bool Changed = false;
    for (Function *F : All) {
      SmallVector<BasicBlock *, 8> Headers; // of the untouched function: the numbers of the loops
      {
        DominatorTree DT(*F);
        LoopInfo LI(DT);
        for (Loop *L : LI.getLoopsInPreorder())
          if (L->isInnermost())
            Headers.push_back(L->getHeader());
      }
      bool Touched = false;
      for (unsigned N = 0; N < Headers.size(); ++N) {
        const std::string Id = (F->getName() + "#" + Twine(N)).str();
        const json::Object *E = nullptr;
        if (Finish) {
          auto It = P->Loops.find(Id);
          if (It == P->Loops.end())
            continue;
          E = &It->second;
        }
        // On a copy first, which is thrown away. If anything goes wrong there, the function has not been touched.
        std::string Digest, Why;
        {
          ValueToValueMapTy Map;
          Function *Trial = CloneFunction(F, Map);
          Maker T(*Trial, F->getName());
          auto D = T.make(cast<BasicBlock>(Map.lookup(Headers[N])), N);
          Why = T.Why;
          if (D && (verifyFunction(*Trial) || verifyFunction(*D->Fast) || verifyFunction(*D->Guard)))
            Why = "LLVM does not accept the result", D.reset();
          if (D)
            Digest = D->Digest;
          Trial->eraseFromParent();
          T.undo();
        }
        if (Digest.empty()) {
          Say(Id, "skipped", Why);
          continue;
        }
        if (E && E->getString("digest").value_or("") != Digest) {
          Say(Id, "skipped", "this is not the draft that was proved");
          continue;
        }
        Maker T(*F, F->getName());
        auto D = T.make(Headers[N], N);
        if (!D || D->Digest != Digest) // it worked a moment ago. No code is better than wrong code
          report_fatal_error("pare_clang_guard: the second draft is not the first");
        Touched = Changed = true;
        if (E)
          finish(*D, *E, AM);
        Say(Id, E ? "guarded" : "drafted", "");
        Done.push_back({Id, *D});
      }
      if (Touched) {
        if (verifyFunction(*F, &errs()))
          report_fatal_error("pare_clang_guard: broken IR in " + F->getName());
        AM.invalidate(*F, PreservedAnalyses::none());
      }
    }
    if (!Finish) {
      json::Array Loops;
      for (auto &[Id, D] : Done)
        Loops.push_back(describe(D, Id));
      std::error_code EC;
      raw_fd_ostream OS((Twine(Dir) + "/" + sha256(M.getModuleIdentifier()).substr(0, 24) + ".json").str(), EC);
      if (EC)
        report_fatal_error("pare_clang_guard: the draft cannot be written");
      OS << json::Value(json::Object{{"version", 1}, {"module", Print}, {"name", M.getModuleIdentifier()}, {"min_turns", int64_t(MinTurns)}, {"loops", std::move(Loops)}}) << "\n";
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }

  // The proof is there. Now the copy may know it, and LLVM may simplify it once more with that knowledge.
  void finish(Draft &D, const json::Object &E, FunctionAnalysisManager &AM) {
    for (const json::Value &V : *E.getArray("noalias")) {
      int64_t I = V.getAsInteger().value_or(-1);
      if (I < 0 || I >= int64_t(D.Fast->arg_size()) || !D.Fast->getArg(unsigned(I))->getType()->isPointerTy())
        report_fatal_error("pare_clang_guard: no such parameter");
      D.Fast->addParamAttr(unsigned(I), Attribute::NoAlias);
    }
    InlineFunctionInfo Info;
    if (!InlineFunction(*D.CallGuard, Info).isSuccess())
      report_fatal_error("pare_clang_guard: the guard cannot be inlined");
    D.CallGuard = nullptr;
    D.Guard->eraseFromParent();
    D.Guard = nullptr;
    AM.invalidate(*D.Fast, PreservedAnalyses::none());
    AM.invalidate(*D.Fast, Cleanup.run(*D.Fast, AM));
    if (verifyFunction(*D.Fast, &errs()))
      report_fatal_error("pare_clang_guard: broken IR after simplification");
  }
};

} // namespace

extern "C" LLVM_ATTRIBUTE_VISIBILITY_DEFAULT PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "pare_clang_guard", LLVM_VERSION_STRING, [](PassBuilder &PB) {
            if (!wants("PARE_GUARD_DRAFT") && !wants("PARE_GUARD_PLAN"))
              return;
            PB.registerOptimizerEarlyEPCallback([&PB](ModulePassManager &MPM, OptimizationLevel L, ThinOrFullLTOPhase Phase) {
              if (L != OptimizationLevel::O0 && Phase != ThinOrFullLTOPhase::ThinLTOPreLink)
                MPM.addPass(GuardPass(PB.buildFunctionSimplificationPipeline(L, ThinOrFullLTOPhase::None)));
            });
            PB.registerPipelineParsingCallback([&PB](StringRef Name, ModulePassManager &MPM, ArrayRef<PassBuilder::PipelineElement>) {
              if (Name != "pare-clang-guard")
                return false;
              MPM.addPass(GuardPass(PB.buildFunctionSimplificationPipeline(OptimizationLevel::O3, ThinOrFullLTOPhase::None)));
              return true;
            });
          }};
}
