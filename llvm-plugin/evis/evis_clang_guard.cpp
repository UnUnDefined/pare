// evis_clang_guard.cpp - stage 0: what C and C++ do not say, that the buffers of a loop do not overlap. The port of pare_clang_guard.cpp.
//
// In Rust `&mut [u8]` comes with `noalias`. In C a store through `uint8_t *` may change anything, the length and the pointers
// that the loop itself reads from a struct or a std::vector included. So they are loaded again in every turn, no turn count is
// known in front of the loop, and neither LLVM's vectorizer nor the kernels of the other engines can do anything with it.
//
//   EVIS_CLANG_GUARD=draft   write drafts, see below, and one JSON file that says what is what, to the survey folder. Nothing gets faster
//   EVIS_CLANG_GUARD=plan    finish the drafts of the plan (stage0_clang_guards). Every other loop stays as it is
//   EVIS_CLANG_GUARD_ALL=1   also loops that read no lengths or pointers from memory. LLVM's vectorizer tests those by itself
//
// PARE_GUARD_DRAFT, _PLAN, _ALL and _LOG do the same. The pass goes in front of everything else, so that all others see its result.
//
// THE REWRITE. The loop itself is not touched. In front of it goes
//
//     held  = freeze(load cell) ...                  every length or pointer that the loop reads from an address that never changes
//     if (f.pare.guard.N(values, cells))             enough turns, not absurdly many, and every range written is apart from all others
//       f.pare.fast.N(values, held)                  a copy of the loop in a function of its own, with `held` in place of the loads
//     else
//       the old loop, byte for byte
//
// THE POLARITY. `emitApart` is true when it is SAFE. LLVM's own runtime checks (LoopAccessAnalysis, addRuntimeChecks) are true on
// CONFLICT. Nothing in this file calls those.
//
// WHY IT MAY BE BELIEVED. A draft is the rewrite without a single `noalias`. The contract pass reads the draft: the old loop, the
// copy and the guard, each as terms. apart_guard.py proves from these, with Bitwuzla and Z3, that
//   1. the guard implies that in no two turns a store of the copy meets another access through another pointer, or a cell;
//   2. one turn of the copy does what one turn of the old loop does, as long as the cells hold what they held.
// So the formula that is proved is the one that was emitted, not a second one that should be equal. Only then this pass runs again,
// makes the same draft, compares its hash with the proved one, and adds `noalias` to the parameters that the proof names. The plan
// is tied to the whole module by a hash.
//
// TRUSTED here: that `held` is what the cell contains when the loop begins (`contentOf`), that guard, copy and call get the same
// frozen values, and LLVM's own utilities for copying a loop and moving it into a function.
#include "evis_hints.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/MustExecute.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"
#include "llvm/Transforms/Utils/LoopUtils.h"

using namespace llvm;

namespace evis::hints {
namespace {

constexpr uint64_t MinTurns = 32;            // below this alias tests cost more than they can bring back
constexpr uint64_t MinNoWrapTurns = 4;       // pure inlined 32-bit index no-wrap guard: pays from 4 turns on
constexpr uint64_t MaxTurns = 1ull << 40;    // so that no size wraps: a step has at most 2^16 bytes
constexpr uint64_t MaxU32 = 0xFFFFFFFFull;
constexpr uint64_t MaxU16 = 0xFFFFull;
constexpr uint64_t MaxU16Prod = MaxU16 * MaxU16; // 0xFFFE0001 < MaxU32, provable in 16x16 BV without 64-bit mul
constexpr uint64_t MaxStep = 1ull << 16;
constexpr uint64_t MaxTable = 1ull << 20;    // how far an address that is not linear may wander
constexpr unsigned MaxTests = 24;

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
  bool HasStore = false;
  unsigned NoWrapCount = 0;
  uint64_t FloorTurns = MinTurns;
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
  std::string Why = {};
  SmallVector<Function *, 2> Made = {};

  Maker(Function &F, StringRef Name) : F(F), Name(Name) {}

  std::nullopt_t no(const Twine &T) {
    Why = T.str();
    return std::nullopt;
  }

  // The digest contains the names. If one is taken, LLVM would give the trial and the function itself two different ones.
  std::string fastName(unsigned Number) const { return Name + ".pare.fast." + std::to_string(Number); }
  std::string guardName(unsigned Number) const { return Name + ".pare.guard." + std::to_string(Number); }
  bool taken(unsigned Number) const { return F.getParent()->getNamedValue(fastName(Number)) || F.getParent()->getNamedValue(guardName(Number)); }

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

  // The function around the loop may throw and catch, only the loop may not: no landing pad in it or right behind it, and nothing that could unwind. `unwelcome` lets
  // none of that through, and Outliner::extractRegion refuses it in the copy. This stands in front of both, so that no change of theirs lets a draft begin here.
  static bool mayUnwind(const Loop &L) {
    SmallVector<BasicBlock *, 8> Exits;
    L.getExitBlocks(Exits);
    return any_of(Exits, [](const BasicBlock *B) { return B->isEHPad(); }) || any_of(L.blocks(), [](const BasicBlock *B) {
             return B->isEHPad() || any_of(*B, [](const Instruction &I) { return isa<InvokeInst>(I) || I.mayThrow(/*IncludePhaseOneUnwind=*/true); });
           });
  }

  // True if GEP feeds a LoadInst or StoreInst in L (through up to 4 chained GEPs).
  static bool gepFeedsMem(const GetElementPtrInst *GEP, const Loop &L, unsigned Depth = 0) {
    if (Depth > 4)
      return false;
    for (const User *U : GEP->users()) {
      if (auto *I = dyn_cast<Instruction>(U); I && L.contains(I)) {
        if (isa<LoadInst, StoreInst>(I))
          return true;
        if (auto *Sub = dyn_cast<GetElementPtrInst>(I); Sub && gepFeedsMem(Sub, L, Depth + 1))
          return true;
      }
    }
    return false;
  }

  // True if V (inside L) is an i32 arithmetic/trunc expression lacking guaranteed no-wrap.
  static bool exprMayWrapU32(const Value *V, const Loop &L, unsigned Depth = 0) {
    if (Depth > 8)
      return false;
    auto *I = dyn_cast<Instruction>(V);
    if (!I || !L.contains(I))
      return false;
    if (isa<TruncInst>(I))
      return true;
    if (isa<PHINode>(I))
      return I->getType()->isIntegerTy(32);
    if (auto *BO = dyn_cast<BinaryOperator>(I)) {
      const unsigned Op = BO->getOpcode();
      if (Op == Instruction::Add || Op == Instruction::Sub || Op == Instruction::Mul) {
        if (!BO->hasNoUnsignedWrap())
          return true;
        return exprMayWrapU32(BO->getOperand(0), L, Depth + 1) || exprMayWrapU32(BO->getOperand(1), L, Depth + 1);
      }
    }
    return false;
  }

  // True if I is a 32-bit unsigned index wrap root feeding a memory GEP in L:
  //   (1) zext i32 (expr) to i64 where expr is an i32 add/sub/mul/trunc/phi in L lacking nuw, or
  //   (2) and i64 (expr), 0xFFFFFFFF where expr is an i64 add/sub/mul in L (IndVarSimplify-widened u32 mask).
  static bool isNoWrapRoot(const Instruction &I, const Loop &L) {
    bool Match = false;
    if (auto *Z = dyn_cast<ZExtInst>(&I); Z && Z->getSrcTy()->isIntegerTy(32) && Z->getDestTy()->isIntegerTy(64)) {
      Match = exprMayWrapU32(Z->getOperand(0), L);
    } else if (auto *BO = dyn_cast<BinaryOperator>(&I); BO && BO->getOpcode() == Instruction::And && BO->getType()->isIntegerTy(64)) {
      const Value *Inner = nullptr;
      if (auto *C = dyn_cast<ConstantInt>(BO->getOperand(1)); C && C->getZExtValue() == MaxU32)
        Inner = BO->getOperand(0);
      else if (auto *C = dyn_cast<ConstantInt>(BO->getOperand(0)); C && C->getZExtValue() == MaxU32)
        Inner = BO->getOperand(1);
      if (auto *InnerI = dyn_cast_or_null<Instruction>(Inner); InnerI && L.contains(InnerI))
        if (auto *IBO = dyn_cast<BinaryOperator>(InnerI))
          Match = IBO->getOpcode() == Instruction::Add || IBO->getOpcode() == Instruction::Sub || IBO->getOpcode() == Instruction::Mul;
    }
    if (!Match)
      return false;
    for (const User *U : I.users())
      if (auto *GEP = dyn_cast<GetElementPtrInst>(U); GEP && L.contains(GEP) && gepFeedsMem(GEP, L))
        return true;
    return false;
  }

  static bool hasNoWrapCandidate(const Loop &L) {
    return any_of(L.blocks(), [&](const BasicBlock *B) { return any_of(*B, [&](const Instruction &I) { return isNoWrapRoot(I, L); }); });
  }

  // Matches a single-latch modular equality exit `icmp eq/ne (trunc? {Start, +, Step}), Limit` where Step is a small power of 2.
  struct ModEqInfo {
    const SCEV *Start = nullptr, *Limit = nullptr;
    uint64_t Step = 0;
    unsigned Bits = 0;
  };
  static bool matchModEq(ScalarEvolution &SE, const Loop &FL, ModEqInfo &Out) {
    BasicBlock *Latch = FL.getLoopLatch();
    if (!Latch || FL.getExitingBlock() != Latch)
      return false;
    auto *Br = dyn_cast<CondBrInst>(Latch->getTerminator());
    if (!Br)
      return false;
    auto *IC = dyn_cast<ICmpInst>(Br->getCondition());
    if (!IC)
      return false;
    const bool ExitOnTrue = !FL.contains(Br->getSuccessor(0));
    if (ExitOnTrue != (IC->getPredicate() == ICmpInst::ICMP_EQ) || (!ExitOnTrue && IC->getPredicate() != ICmpInst::ICMP_NE))
      return false;
    Type *CmpTy = IC->getOperand(0)->getType();
    if (!CmpTy->isIntegerTy(32) && !CmpTy->isIntegerTy(64))
      return false;
    Value *LimV = nullptr, *IvV = nullptr;
    if (FL.isLoopInvariant(IC->getOperand(0)) && !FL.isLoopInvariant(IC->getOperand(1)))
      LimV = IC->getOperand(0), IvV = IC->getOperand(1);
    else if (FL.isLoopInvariant(IC->getOperand(1)) && !FL.isLoopInvariant(IC->getOperand(0)))
      LimV = IC->getOperand(1), IvV = IC->getOperand(0);
    else
      return false;
    auto *AR = dyn_cast<SCEVAddRecExpr>(SE.getSCEV(IvV));
    if (!AR || AR->getLoop() != &FL || !AR->isAffine())
      return false;
    auto *StepC = dyn_cast<SCEVConstant>(AR->getStepRecurrence(SE));
    if (!StepC || StepC->getAPInt().isNegative() || StepC->getAPInt().isZero())
      return false;
    const uint64_t S = StepC->getAPInt().getZExtValue();
    if (S > 64 || !isPowerOf2_64(S))
      return false;
    Out = {AR->getStart(), SE.getSCEV(LimV), S, CmpTy->getIntegerBitWidth()};
    return true;
  }

  // Exact overflow-free u64 interval analysis + i64 index widening for 32-bit unsigned index wrap roots in FL.
  // Maintains the invariant: whenever all emitted Conds hold, for every iteration k in [0, N],
  //   Lo <= Wide(k) <= Hi <= 0xFFFFFFFF (exact u64, no wrap/underflow), and Wide(k) equals the zext32/masked original.
  struct NoWrapBound {
    Value *Lo = nullptr, *Hi = nullptr, *Wide = nullptr;
  };
  static unsigned applyNoWrap(ScalarEvolution &SE, Loop &FL, Value *N, IRBuilder<> &GB, Emitter &E, SmallVectorImpl<Value *> &Conds) {
    BasicBlock *Pre = FL.getLoopPreheader();
    if (!Pre)
      return 0;
    SmallVector<Instruction *, 8> Roots;
    for (BasicBlock *B : FL.blocks())
      for (Instruction &I : *B)
        if (isNoWrapRoot(I, FL))
          Roots.push_back(&I);
    if (Roots.empty())
      return 0;
    Type *I64 = GB.getInt64Ty();
    SmallPtrSet<Value *, 16> CondSeen;
    auto AddCond = [&](Value *C) {
      if (auto *CI = dyn_cast<ConstantInt>(C); CI && CI->isOne())
        return;
      if (CondSeen.insert(C).second)
        Conds.push_back(C);
    };
    std::function<bool(Value *, unsigned)> Can = [&](Value *V, unsigned Depth) -> bool {
      if (Depth > 10)
        return false;
      if (auto *CI = dyn_cast<ConstantInt>(V))
        return CI->getBitWidth() <= 64 && CI->getZExtValue() <= MaxU32;
      if (FL.isLoopInvariant(V)) {
        if (!V->getType()->isIntegerTy(32) && !V->getType()->isIntegerTy(64))
          return false;
        const SCEV *S = SE.getSCEV(V);
        if (isa<SCEVCouldNotCompute>(S))
          return false;
        // Dry-check via E.Known/Args/Global/Constant without mutating? Emitter only builds in GB if we emit; check simple SCEV support.
        SmallVector<const SCEV *, 8> Stack{S};
        while (!Stack.empty()) {
          const SCEV *Cur = Stack.pop_back_val();
          if (isa<SCEVConstant>(Cur))
            continue;
          if (auto *U = dyn_cast<SCEVUnknown>(Cur)) {
            if (!E.Args.count(U->getValue()) && !isa<GlobalVariable>(U->getValue()))
              return false;
            continue;
          }
          if (auto *C = dyn_cast<SCEVCastExpr>(Cur)) {
            Stack.push_back(C->getOperand(0));
            continue;
          }
          if (auto *NA = dyn_cast<SCEVNAryExpr>(Cur); NA && isa<SCEVAddExpr, SCEVMulExpr, SCEVUMaxExpr, SCEVSMaxExpr, SCEVUMinExpr, SCEVSMinExpr>(Cur)) {
            for (const SCEV *Op : NA->operands())
              Stack.push_back(Op);
            continue;
          }
          return false;
        }
        return true;
      }
      if (auto *Tr = dyn_cast<TruncInst>(V); Tr && Tr->getSrcTy()->isIntegerTy(64) && Tr->getDestTy()->isIntegerTy(32))
        return Can(Tr->getOperand(0), Depth + 1);
      if (auto *Z = dyn_cast<ZExtInst>(V); Z && Z->getSrcTy()->isIntegerTy(32) && Z->getDestTy()->isIntegerTy(64))
        return Can(Z->getOperand(0), Depth + 1);
      if (auto *P = dyn_cast<PHINode>(V); P && P->getParent() == FL.getHeader() && (P->getType()->isIntegerTy(32) || P->getType()->isIntegerTy(64))) {
        auto *AR = dyn_cast<SCEVAddRecExpr>(SE.getSCEV(P));
        if (!AR || AR->getLoop() != &FL || !AR->isAffine())
          return false;
        const SCEV *StartS = AR->getStart(), *StepS = AR->getStepRecurrence(SE);
        if (!SE.isLoopInvariant(StartS, &FL) || !SE.isLoopInvariant(StepS, &FL))
          return false;
        if (P->getType()->isIntegerTy(64)) {
          auto *K = dyn_cast<SCEVConstant>(StepS);
          if (!K || K->getAPInt().isNegative() || K->getAPInt().ugt(MaxU32))
            return false;
        }
        // Verify StartS (and StepS) can be emitted by checking unknowns.
        auto Emittable = [&](const SCEV *S) {
          SmallVector<const SCEV *, 8> Stack{S};
          while (!Stack.empty()) {
            const SCEV *Cur = Stack.pop_back_val();
            if (isa<SCEVConstant>(Cur))
              continue;
            if (auto *U = dyn_cast<SCEVUnknown>(Cur)) {
              if (!E.Args.count(U->getValue()) && !isa<GlobalVariable>(U->getValue()))
                return false;
              continue;
            }
            if (auto *C = dyn_cast<SCEVCastExpr>(Cur)) {
              Stack.push_back(C->getOperand(0));
              continue;
            }
            if (auto *NA = dyn_cast<SCEVNAryExpr>(Cur); NA && isa<SCEVAddExpr, SCEVMulExpr, SCEVUMaxExpr, SCEVSMaxExpr, SCEVUMinExpr, SCEVSMinExpr>(Cur)) {
              for (const SCEV *Op : NA->operands())
                Stack.push_back(Op);
              continue;
            }
            return false;
          }
          return true;
        };
        return Emittable(StartS) && Emittable(StepS);
      }
      if (auto *BO = dyn_cast<BinaryOperator>(V); BO && (BO->getType()->isIntegerTy(32) || BO->getType()->isIntegerTy(64))) {
        const unsigned Op = BO->getOpcode();
        if (Op == Instruction::Add || Op == Instruction::Sub || Op == Instruction::Mul)
          return Can(BO->getOperand(0), Depth + 1) && Can(BO->getOperand(1), Depth + 1);
      }
      return false;
    };

    DenseMap<Value *, NoWrapBound> Memo;
    std::function<NoWrapBound(Value *)> Build = [&](Value *V) -> NoWrapBound {
      if (auto It = Memo.find(V); It != Memo.end())
        return It->second;
      NoWrapBound Res;
      if (auto *CI = dyn_cast<ConstantInt>(V)) {
        Value *K = GB.getInt64(CI->getZExtValue());
        Res = {K, K, ConstantInt::get(I64, CI->getZExtValue())};
      } else if (FL.isLoopInvariant(V)) {
        Value *GV = E.emit(SE.getSCEV(V));
        if (V->getType()->isIntegerTy(32)) {
          Value *GZ = GB.CreateZExt(GV, I64);
          Value *FZ = IRBuilder<>(Pre->getTerminator()).CreateZExt(V, I64);
          Res = {GZ, GZ, FZ};
        } else {
          AddCond(GB.CreateICmpULE(GV, GB.getInt64(MaxU32)));
          Res = {GV, GV, V};
        }
      } else if (auto *Tr = dyn_cast<TruncInst>(V)) {
        Res = Build(Tr->getOperand(0));
      } else if (auto *Z = dyn_cast<ZExtInst>(V)) {
        Res = Build(Z->getOperand(0));
      } else if (auto *P = dyn_cast<PHINode>(V)) {
        auto *AR = cast<SCEVAddRecExpr>(SE.getSCEV(P));
        const SCEV *StartS = AR->getStart(), *StepS = AR->getStepRecurrence(SE);
        Value *GStart = E.emit(StartS);
        if (P->getType()->isIntegerTy(32))
          GStart = GB.CreateZExt(GStart, I64);
        else
          AddCond(GB.CreateICmpULE(GStart, GB.getInt64(MaxU32)));
        Value *Hi = GStart;
        if (auto *K = dyn_cast<SCEVConstant>(StepS)) {
          const uint64_t StepC = K->getAPInt().getZExtValue();
          if (StepC > 0) {
            AddCond(GB.CreateICmpULE(N, GB.getInt64(MaxU32 / StepC)));
            Value *Span = StepC == 1 ? N : GB.CreateMul(N, GB.getInt64(StepC));
            Hi = GB.CreateAdd(GStart, Span);
            AddCond(GB.CreateICmpULE(Hi, GB.getInt64(MaxU32)));
          }
        } else {
          Value *GStep = GB.CreateZExt(E.emit(StepS), I64);
          Value *IsZero = GB.CreateICmpEQ(GStep, GB.getInt64(0));
          AddCond(GB.CreateOr(IsZero, GB.CreateICmpULE(N, GB.getInt64(MaxU32))));
          Value *SafeN = GB.CreateSelect(IsZero, GB.getInt64(0), N);
          Value *Prod = GB.CreateMul(SafeN, GStep);
          Value *Rem = GB.CreateSub(GB.getInt64(MaxU32), GStart);
          AddCond(GB.CreateICmpULE(Prod, Rem));
          Hi = GB.CreateAdd(GStart, Prod);
        }
        Value *Wide = P;
        if (P->getType()->isIntegerTy(32)) {
          IRBuilder<> HB(FL.getHeader(), FL.getHeader()->getFirstInsertionPt());
          Wide = HB.CreateZExt(P, I64);
        }
        Res = {GStart, Hi, Wide};
      } else {
        auto *BO = cast<BinaryOperator>(V);
        NoWrapBound A = Build(BO->getOperand(0)), B = Build(BO->getOperand(1));
        IRBuilder<> FB(BO);
        const bool SameOps = BO->getType()->isIntegerTy(64) && A.Wide == BO->getOperand(0) && B.Wide == BO->getOperand(1);
        Value *Lo = nullptr, *Hi = nullptr, *Wide = nullptr;
        switch (BO->getOpcode()) {
        case Instruction::Add:
          Lo = GB.CreateAdd(A.Lo, B.Lo);
          Hi = GB.CreateAdd(A.Hi, B.Hi);
          AddCond(GB.CreateICmpULE(Hi, GB.getInt64(MaxU32)));
          Wide = SameOps ? static_cast<Value *>(BO) : FB.CreateAdd(A.Wide, B.Wide);
          break;
        case Instruction::Sub:
          AddCond(GB.CreateICmpUGE(A.Lo, B.Hi));
          Lo = GB.CreateSub(A.Lo, B.Hi);
          Hi = GB.CreateSub(A.Hi, B.Lo);
          Wide = SameOps ? static_cast<Value *>(BO) : FB.CreateSub(A.Wide, B.Wide);
          break;
        case Instruction::Mul:
          if (auto *CA = dyn_cast<ConstantInt>(A.Hi); CA && CA == dyn_cast<ConstantInt>(A.Lo)) {
            Lo = GB.CreateMul(A.Lo, B.Lo);
            Hi = GB.CreateMul(A.Hi, B.Hi);
            AddCond(GB.CreateICmpULE(Hi, GB.getInt64(MaxU32)));
          } else if (auto *CB = dyn_cast<ConstantInt>(B.Hi); CB && CB == dyn_cast<ConstantInt>(B.Lo)) {
            Lo = GB.CreateMul(A.Lo, B.Lo);
            Hi = GB.CreateMul(A.Hi, B.Hi);
            AddCond(GB.CreateICmpULE(Hi, GB.getInt64(MaxU32)));
          } else {
            // Runtime x Runtime product: guarding both operands <= 0xFFFF ensures product <= 0xFFFE0001 < UINT32_MAX
            // with zero preheader multiplies and instant 16x16 Bitwuzla+Z3 verification.
            AddCond(GB.CreateICmpULE(A.Hi, GB.getInt64(MaxU16)));
            AddCond(GB.CreateICmpULE(B.Hi, GB.getInt64(MaxU16)));
            if (auto *CB = dyn_cast<ConstantInt>(B.Lo); CB && CB->isOne())
              Lo = A.Lo;
            else if (auto *CA = dyn_cast<ConstantInt>(A.Lo); CA && CA->isOne())
              Lo = B.Lo;
            else if (auto *CB = dyn_cast<ConstantInt>(B.Lo); CB && CB->isZero())
              Lo = GB.getInt64(0);
            else if (auto *CA = dyn_cast<ConstantInt>(A.Lo); CA && CA->isZero())
              Lo = GB.getInt64(0);
            else
              Lo = GB.getInt64(0);
            Hi = GB.getInt64(MaxU16Prod);
          }
          Wide = SameOps ? static_cast<Value *>(BO) : FB.CreateMul(A.Wide, B.Wide);
          break;
        default:
          llvm_unreachable("unexpected binary op in applyNoWrap");
        }
        Res = {Lo, Hi, Wide};
      }
      Memo[V] = Res;
      return Res;
    };

    SmallVector<WeakTrackingVH, 8> Dead;
    unsigned Rewritten = 0;
    for (Instruction *Root : Roots) {
      Value *Inner = nullptr;
      if (auto *Z = dyn_cast<ZExtInst>(Root))
        Inner = Z->getOperand(0);
      else if (auto *BO = dyn_cast<BinaryOperator>(Root)) {
        auto *C1 = dyn_cast<ConstantInt>(BO->getOperand(1));
        Inner = (C1 && C1->getZExtValue() == MaxU32) ? BO->getOperand(0) : BO->getOperand(1);
      }
      if (!Inner || !Can(Inner, 0))
        continue;
      NoWrapBound B = Build(Inner);
      Root->replaceAllUsesWith(B.Wide);
      Dead.push_back(Root);
      ++Rewritten;
    }
    for (WeakTrackingVH &V : Dead)
      if (auto *I = dyn_cast_or_null<Instruction>(V))
        RecursivelyDeleteTriviallyDeadInstructions(I);
    return Rewritten;
  }

  // Why nothing can come of this loop, as far as that can be seen without touching it, or null.
  static const char *refused(const Loop &L) {
    if (const char *W = unwelcome(L))
      return W;
    const bool HasStore = any_of(L.blocks(), [](const BasicBlock *B) { return any_of(*B, [](const Instruction &I) { return isa<StoreInst>(I); }); });
    if (!HasStore && !hasNoWrapCandidate(L))
      return "the loop writes nothing";
    BasicBlock *Header = L.getHeader();
    if (!L.isSafeToClone() || Header->isEHPad() || any_of(predecessors(Header), [](BasicBlock *P) { return !isa<UncondBrInst, CondBrInst, SwitchInst>(P->getTerminator()); }))
      return "a loop that cannot be copied";
    if (mayUnwind(L))
      return "something in the loop may unwind";
    return nullptr;
  }

  // The same address: one value, or one base and one offset.
  static bool same(const Value *X, const Value *Y, const DataLayout &DL) {
    if (X == Y)
      return true;
    if (X->getType() != Y->getType() || !X->getType()->isPointerTy())
      return false;
    const unsigned Bits = DL.getIndexTypeSizeInBits(X->getType());
    APInt A(Bits, 0), C(Bits, 0);
    return X->stripAndAccumulateConstantOffsets(DL, A, true) == Y->stripAndAccumulateConstantOffsets(DL, C, true) && A == C;
  }

  // What the cell contains at the end of `At`. A load a little further up that nothing can have changed since then, or else a
  // new load. That one cannot fail: the first turn of the loop reads the same address, whatever happens. It carries no
  // promises of the old load, whose value may be another one if the guard is about to say no.
  static Value *contentOf(LoadInst *Old, Value *Address, BasicBlock *At) {
    const DataLayout &DL = Old->getDataLayout();
    unsigned Left = 100;
    for (BasicBlock *B = At; B && Left; B = B->getSinglePredecessor())
      for (Instruction &I : reverse(*B)) {
        if (!Left) // no farther, and not to the block before this one either: what was not looked at may write to the cell
          break;
        --Left;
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
  bool hulls(Draft &D, SmallVectorImpl<std::pair<Value *, uint64_t>> &Out) {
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
      Value *Addr = cast<Value>(D.Cells[I].Address);
      APInt Off(DL.getIndexTypeSizeInBits(Addr->getType()), 0);
      Value *Base = Addr->stripAndAccumulateConstantOffsets(DL, Off, true);
      if (Off.getSignificantBits() > 48) // no address, and the end of it may not be a number
        return no("a cell that is too far from its pointer"), false;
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
    return true;
  }

  std::optional<Draft> make(BasicBlock *Header, unsigned Number) {
    if (taken(Number))
      return no("this loop has been guarded before");
    Draft D;
    DominatorTree DT(F);
    LoopInfo LI(DT);
    Loop *L = LI.getLoopFor(Header);
    if (!L || L->getHeader() != Header || !L->isInnermost())
      return no("no innermost loop");
    if (const char *W = refused(*L))
      return no(W);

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
    // Count distinct values defined in Copy that escape through Exits. When there are >= 2 live-outs,
    // LLVM's CodeExtractor stores each live-out through an out-pointer parameter right at its definition;
    // inserting a dedicated LCSSA exit block inside `Blocks` keeps those stores outside the loop body.
    SmallPtrSet<Value *, 8> LiveOuts;
    for (BasicBlock *E : Exits)
      for (PHINode &P : E->phis())
        for (unsigned I = 0, N = P.getNumIncomingValues(); I < N; ++I)
          if (Value *W = Map.lookup(P.getIncomingValue(I)); W && isa<Instruction>(W) && Copy->contains(cast<Instruction>(W)))
            LiveOuts.insert(W);
    if (LiveOuts.size() >= 2) {
      SmallVector<BasicBlock *, 4> AddedExits;
      for (BasicBlock *E : Exits) {
        BasicBlock *CopyExit = BasicBlock::Create(F.getContext(), E->getName() + ".pare.exit", &F, E);
        IRBuilder<>(CopyExit).CreateBr(E);
        SmallVector<BasicBlock *, 4> FromCopy;
        for (BasicBlock *CB : Blocks) {
          Instruction *Term = CB->getTerminator();
          bool Edges = false;
          for (unsigned S = 0; S < Term->getNumSuccessors(); ++S)
            if (Term->getSuccessor(S) == E) {
              Term->setSuccessor(S, CopyExit);
              Edges = true;
            }
          if (Edges)
            FromCopy.push_back(CB);
        }
        for (PHINode &P : E->phis()) {
          PHINode *LP = PHINode::Create(P.getType(), FromCopy.size(), P.getName() + ".pare.lcssa", CopyExit->begin());
          for (unsigned I = 0, N = P.getNumIncomingValues(); I < N; ++I) {
            auto *Pred = cast<BasicBlock>(Map.lookup(P.getIncomingBlock(I)));
            if (is_contained(FromCopy, Pred)) {
              Value *V = P.getIncomingValue(I), *W = Map.lookup(V);
              LP->addIncoming(W ? W : V, Pred);
            }
          }
          P.addIncoming(LP, CopyExit);
        }
        AddedExits.push_back(CopyExit);
      }
      append_range(Blocks, AddedExits);
    } else {
      for (BasicBlock *E : Exits)
        for (PHINode &P : E->phis())
          for (unsigned I = 0, N = P.getNumIncomingValues(); I < N; ++I) {
            Value *V = P.getIncomingValue(I), *W = Map.lookup(V);
            P.addIncoming(W ? W : V, cast<BasicBlock>(Map.lookup(P.getIncomingBlock(I))));
          }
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
    D.HasStore = any_of(L->blocks(), [](const BasicBlock *B) { return any_of(*B, [](const Instruction &I) { return isa<StoreInst>(I); }); });
    if (D.HasStore)
      hold(*Copy, Test, Back, *L, DT, D);
    const bool WantNoWrap = hasNoWrapCandidate(*Copy);
    if (!WantNoWrap && D.Cells.empty() && !EvisConfig::get().ClangGuard.All)
      return no("reads no length or pointer from memory: LLVM tests such loops by itself");

    DT.recalculate(F);
    OutlineOptions Out;
    Out.Suffix = "pare.fast";
    const OutlineResult R = Outliner::extractRegion(F, Blocks, DT, Out);
    if (!R.Fn)
      return no("a loop that cannot be moved into a function: " + R.Why);
    D.Fast = R.Fn;
    Made.push_back(D.Fast);
    D.Fast->setName(fastName(Number));
    D.CallFast = R.Call;
    // Other functions that were moved out hold a finished kernel, and the engines leave them alone. This one is a plain loop, and they are what
    // it is for.
    D.Fast->removeFnAttr(OutlinedAttr);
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
    ModEqInfo ModInfo;
    // For modular equality exits `icmp eq/ne {Start,+,Step}, Limit` with Step > 1, SCEV's trip count
    // assumes `(Limit - Start) % Step == 0`; always emit the explicit divisibility check in D.Guard.
    const bool HasModEq = !D.HasStore && matchModEq(SE, *FL, ModInfo) && (ModInfo.Step > 1 || isa<SCEVCouldNotCompute>(Turns));
    if (!HasModEq && isa<SCEVCouldNotCompute>(Turns))
      Turns = SE.getSymbolicMaxBackedgeTakenCount(FL);
    if (!HasModEq) {
      if (isa<SCEVCouldNotCompute>(Turns) || SE.getTypeSizeInBits(Turns->getType()) > 64)
        return no("no bound for the number of turns");
      if (Turns->getType()->isPointerTy())
        return no("a number of turns that is a pointer");
      Turns = SE.getNoopOrZeroExtend(Turns, Type::getInt64Ty(F.getContext()));
    }
    SmallVector<std::pair<Value *, uint64_t>, 4> Hulls;
    if (D.HasStore && !hulls(D, Hulls))
      return std::nullopt;

    // The guard: a function of the same values and one pointer for each group of cells.
    SmallVector<Type *, 16> Types;
    for (Argument &A : D.Fast->args())
      Types.push_back(A.getType());
    Types.append(Hulls.size(), PointerType::get(F.getContext(), 0));
    D.Guard = Function::Create(FunctionType::get(Type::getInt1Ty(F.getContext()), Types, false), GlobalValue::InternalLinkage, guardName(Number), F.getParent());
    Made.push_back(D.Guard);
    D.Guard->setDoesNotThrow();
    D.Guard->setWillReturn();
    D.Guard->setDoesNotAccessMemory();
    for (const char *A : {"target-cpu", "target-features", "tune-cpu"})
      if (F.hasFnAttribute(A))
        D.Guard->addFnAttr(F.getFnAttribute(A));
    BasicBlock *EntryBB = BasicBlock::Create(F.getContext(), "entry", D.Guard);
    BasicBlock *ChecksBB = BasicBlock::Create(F.getContext(), "checks", D.Guard);
    BasicBlock *ShortBB = BasicBlock::Create(F.getContext(), "short", D.Guard);
    IRBuilder<> B(EntryBB);
    Emitter E(B);
    for (Argument &A : D.Fast->args())
      E.Args[&A] = D.Guard->getArg(A.getArgNo());
    Value *N = nullptr, *ModDiff = nullptr;
    Type *ModCmpTy = nullptr;
    if (HasModEq) {
      Value *StartV = E.emit(ModInfo.Start), *LimV = E.emit(ModInfo.Limit);
      if (!StartV || !LimV)
        return no("a number of turns that the guard cannot compute");
      ModCmpTy = StartV->getType();
      ModDiff = B.CreateSub(LimV, StartV);
      Value *TurnsCmp = ModInfo.Step > 1 ? B.CreateLShr(ModDiff, ConstantInt::get(ModCmpTy, Log2_64(ModInfo.Step))) : ModDiff;
      N = ModInfo.Bits == 32 ? B.CreateZExt(TurnsCmp, B.getInt64Ty()) : TurnsCmp;
    } else {
      N = E.emit(Turns);
      if (!N)
        return no("a number of turns that the guard cannot compute");
    }
    // Emit divisibility, no-wrap bounds, address spans, and pointer overlap checks strictly in ChecksBB
    // so short runs execute ONLY the raw trip-count test in EntryBB before branching to ShortBB.
    B.SetInsertPoint(ChecksBB);
    Value *DivOk = nullptr;
    if (HasModEq && ModInfo.Step > 1)
      DivOk = B.CreateICmpEQ(B.CreateAnd(ModDiff, ConstantInt::get(ModCmpTy, ModInfo.Step - 1)), ConstantInt::get(ModCmpTy, 0));
    SmallVector<Value *, 8> NoWrapConds;
    if (WantNoWrap) {
      D.NoWrapCount = applyNoWrap(SE, *FL, N, B, E, NoWrapConds);
      if (D.NoWrapCount)
        SE.forgetLoop(FL);
    }
    if (!D.HasStore && !D.NoWrapCount)
      return no("no 32-bit index wrap to guard");
    if (D.HasStore && !D.NoWrapCount && D.Cells.empty() && !EvisConfig::get().ClangGuard.All)
      return no("reads no length or pointer from memory: LLVM tests such loops by itself");
    D.FloorTurns = (D.NoWrapCount > 0 && !D.HasStore) ? MinNoWrapTurns : MinTurns;
    if (!HasModEq)
      if (auto *K = dyn_cast<SCEVConstant>(Turns); K && K->getAPInt().ult(D.FloorTurns - 1))
        return no("too few turns");
    IRBuilder<> EB(EntryBB);
    Value *TripOk = EB.CreateICmpULT(EB.CreateSub(N, EB.getInt64(D.FloorTurns - 1)), EB.getInt64(MaxTurns));
    EB.CreateCondBr(TripOk, ChecksBB, ShortBB)->setMetadata(LLVMContext::MD_prof, MDBuilder(F.getContext()).createLikelyBranchWeights());
    IRBuilder<>(ShortBB).CreateRet(EB.getFalse());

    Value *Ok = B.getTrue();
    if (DivOk) {
      Ok = B.CreateAnd(Ok, DivOk);
      ++D.Tests;
    }
    for (Value *C : NoWrapConds) {
      Ok = B.CreateAnd(Ok, C);
      ++D.Tests;
    }
    if (D.HasStore) {
      SmallVector<Span, 8> Ranges;
      if (!spans(SE, *FL, Turns, Ranges))
        return std::nullopt;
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
          Ok = B.CreateAnd(Ok, emitApart(B, X.At, X.Size, Y.At, Y.Size));
          ++D.Tests;
        }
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
    return sha256Hex(R);
  }
};

// -- the module ---------------------------------------------------------------------------------------------------

int64_t numberOf(const BasicBlock *B) {
  int64_t N = 0;
  for (const BasicBlock &X : *B->getParent()) {
    if (&X == B)
      break;
    ++N;
  }
  return N;
}

json::Array placeOf(const Value *V) { // [block, instruction], as the contract pass counts them
  auto *I = cast<Instruction>(V);
  int64_t N = 0;
  for (const Instruction &X : *I->getParent()) {
    if (&X == I)
      break;
    ++N;
  }
  return json::Array{numberOf(I->getParent()), N};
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
  return json::Object{{"id", Id},
                      {"function", H->getParent()->getName()},
                      {"header_block", numberOf(H)},
                      {"fast", D.Fast->getName()},
                      {"guard", D.Guard->getName()},
                      {"digest", D.Digest},
                      {"tests", int64_t(D.Tests)},
                      {"no_wrap", int64_t(D.NoWrapCount)},
                      {"min_turns", int64_t(D.FloorTurns)},
                      {"args", std::move(Args)},
                      {"cells", std::move(Cells)}};
}

// Why the proof cannot be about this draft, or null.
const char *misfit(const Draft &D, const ClangGuardEntry &E) {
  if (D.Digest != E.DraftSha256)
    return "this is not the draft that was proved";
  if (any_of(E.NoAlias, [&](int64_t I) { return I < 0 || I >= int64_t(D.Fast->arg_size()) || !D.Fast->getArg(unsigned(I))->getType()->isPointerTy(); }))
    return "no such parameter";
  return nullptr;
}

// The proof is there. Now the copy may know it, and LLVM may simplify it once more with that knowledge.
void finish(Draft &D, const ClangGuardEntry &E, FunctionPassManager &Cleanup, FunctionAnalysisManager &FAM) {
  for (int64_t I : E.NoAlias)
    D.Fast->addParamAttr(unsigned(I), Attribute::NoAlias);
  InlineFunctionInfo Info;
  if (!InlineFunction(*D.CallGuard, Info).isSuccess())
    report_fatal_error("evis_clang_guard: the guard cannot be inlined");
  D.CallGuard = nullptr;
  D.Guard->eraseFromParent();
  D.Guard = nullptr;
  FAM.invalidate(*D.Fast, PreservedAnalyses::none());
  FAM.invalidate(*D.Fast, Cleanup.run(*D.Fast, FAM));
  if (verifyFunction(*D.Fast, &errs()))
    report_fatal_error("evis_clang_guard: broken IR after simplification");
}

} // namespace

EvisClangGuardPass::EvisClangGuardPass(FunctionPassManager C) : Cleanup(std::move(C)) {}

PreservedAnalyses EvisClangGuardPass::run(Module &M, ModuleAnalysisManager &MAM) {
  const EvisConfig &Cfg = EvisConfig::get();
  const bool Finish = Cfg.ClangGuard.Mode == EvisConfig::GuardMode::Plan;
  const std::vector<ClangGuardEntry> &Entries = PlanLoader::get().Stage0ClangGuards;
  if (Cfg.ClangGuard.Mode == EvisConfig::GuardMode::Off || !Cfg.runs(Engine_ClangGuard) || (Finish && Entries.empty()))
    return PreservedAnalyses::all();
  const std::string Path = Cfg.logPath(Engine_ClangGuard);
  auto Say = [&](StringRef Id, StringRef What, StringRef Why) {
    if (!Path.empty())
      JsonLog::write(Path, json::Object{{"engine", "clang_guard"}, {"module", json::fixUTF8(M.getModuleIdentifier())}, {"loop", json::fixUTF8(Id)}, {"action", What}, {"why", json::fixUTF8(Why)}});
  };
  std::string Dir;
  if (!Finish && (!Cfg.surveys(Engine_ClangGuard) || (Dir = Cfg.surveyPath(Engine_ClangGuard)).empty())) {
    errs() << "evis_clang_guard: nothing is drafted, since there is no folder for the description. EVIS_SURVEY names one\n";
    return PreservedAnalyses::all();
  }

  // One plan may be about many modules, and two C files may each have a static function of the same name. So the module comes first, then the name.
  const std::string Print = FunctionFingerprint::moduleDigest(M);
  StringMap<const ClangGuardEntry *> Mine;
  if (Finish) {
    for (const ClangGuardEntry &E : Entries) {
      if (E.ModuleSha256 == Print)
        Mine[E.Id] = &E;
      else if (const Function *F = M.getFunction(E.Function); F && !F->isDeclaration())
        Say(E.Id, "skipped", "the plan was proved for another module");
    }
    if (Mine.empty())
      return PreservedAnalyses::all();
  }

  FunctionAnalysisManager &FAM = MAM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
  SmallVector<Function *> All;
  for (Function &F : M)
    if (isFunctionEligible(F) && !F.hasFnAttribute(Attribute::OptimizeForSize)) // also one that catches exceptions, see `mayUnwind`
      All.push_back(&F);
  json::Array Drafts;
  std::vector<std::pair<std::string, Draft>> Done;
  bool Changed = false;
  for (Function *F : All) {
    SmallVector<BasicBlock *, 8> Headers; // of the untouched function: the numbers of the loops
    SmallVector<const char *, 8> Refused;  // most loops are, and a function with a thousand of them is not copied for each
    {
      DominatorTree DT(*F);
      LoopInfo LI(DT);
      for (Loop *L : LI.getLoopsInPreorder())
        if (L->isInnermost())
          Headers.push_back(L->getHeader()), Refused.push_back(Maker::refused(*L));
    }
    bool Touched = false;
    for (unsigned N = 0; N < Headers.size(); ++N) {
      const std::string Id = (F->getName() + "#" + Twine(N)).str();
      const ClangGuardEntry *E = Mine.lookup(Id);
      if (Finish && !E)
        continue;
      if (Refused[N] && !Maker(*F, F->getName()).taken(N)) {
        Say(Id, "skipped", Refused[N]);
        continue;
      }
      // On a copy first, which is thrown away. If anything goes wrong there, the function has not been touched.
      std::string Digest, Why;
      {
        CloneRehearsal Trial(*F, &FAM);
        Maker T(Trial.fn(), F->getName());
        auto D = T.make(cast<BasicBlock>(Trial.VMap.lookup(Headers[N])), N);
        for (Function *G : T.Made)
          Trial.track(G);
        Why = T.Why;
        if (D) {
          std::string Said;
          const char *No = E ? misfit(*D, *E) : nullptr;
          if (No)
            Why = No;
          else if (!Trial.verify(Said, Cfg.FaultInject))
            Why = "LLVM does not accept the result";
          else
            Digest = D->Digest;
        }
      }
      if (Digest.empty()) {
        Say(Id, "skipped", Why);
        continue;
      }
      Maker T(*F, F->getName());
      auto D = T.make(Headers[N], N);
      if (!D || D->Digest != Digest) // it worked a moment ago. No code is better than wrong code
        report_fatal_error("evis_clang_guard: the second draft is not the first");
      Touched = Changed = true;
      if (E)
        finish(*D, *E, Cleanup, FAM);
      Say(Id, E ? "guarded" : "drafted", "");
      Done.push_back({Id, *D});
    }
    if (Touched) {
      if (verifyFunction(*F, &errs()))
        report_fatal_error("evis_clang_guard: broken IR in " + F->getName());
      FAM.invalidate(*F, PreservedAnalyses::none());
    }
  }
  if (!Finish) {
    for (auto &[Id, D] : Done) // now that no block moves any more
      Drafts.push_back(describe(D, Id));
    std::error_code EC;
    raw_fd_ostream OS(Dir + "/" + sha256Hex(M.getModuleIdentifier()).substr(0, 24) + ".json", EC);
    if (EC)
      report_fatal_error("evis_clang_guard: the draft cannot be written");
    OS << json::Value(json::Object{{"version", 1}, {"module", Print}, {"name", json::fixUTF8(M.getModuleIdentifier())}, {"min_turns", int64_t(MinTurns)}, {"loops", std::move(Drafts)}}) << "\n";
  }
  return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

} // namespace evis::hints
