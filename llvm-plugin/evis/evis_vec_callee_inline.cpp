// evis_vec_callee_inline.cpp - Engine A: a turn that calls a small function is a turn that does what the function does.
//
// `Walker` in evis_vec_symbolic.cpp executes one turn of a loop on symbols, and a call used to end that. Here the call is followed: the arguments
// are bound to what the turn passes, the body is executed by the walker itself, instruction for instruction, and what comes back is the value of the call.
// So several turns at once can run the function side by side. The function is not changed and not copied, and the untouched loop goes on calling it.
//
// WHICH FUNCTIONS. A rule about their shape, no names (`whyNotInline`): defined here and not replaceable, no way back to an earlier block, at most
// `kCalleeInsts` instructions in `kCalleeBlocks` blocks, no call in it but of intrinsics, no way out but to return, nothing volatile or atomic, no pointer made from
// a number, no stack of its own, and it writes only through pointers that it was given. Whether the walker understands each instruction is for the walker
// to say: there is one set of rules for formulas, and it is not here.
//
// WHAT STAYS WITH THE WALKER. Memory, facts, counters, and the choice between two ways that data makes: if only one of them writes, the loop is refused, in a function
// as in the loop itself. What a function does with addresses it was given are the reads and writes of the turn, so the tests whether two areas are apart cover them.
//
// WHY IT MAY BE BELIEVED. As everywhere in Engine A the formula of the turn, now with the function in it, is made again when the plan is applied and has to have the hash
// that was proved. If somebody changes the function, the hash is another one, although the fingerprint of the caller stays the same. The planner proves with both solvers
// that this turn is the one in the contract of the loop, in which layer 1 has put the function by itself (or as a step of its own, see `callees` in
// tools/evis_opt/vec.py), and that the machine code does several of them.
//
// Attributes and flags such as `nonnull` or `nsw` are promises. They are not used, and without them there are fewer results that are allowed, never others.
#include "evis_vec.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Operator.h"

using namespace llvm;

namespace evis::vec::detail {

// >>> evis_vec_symbolic.cpp needs this too
// What the walker lends to `traceCallee`. A term is a `const Node *` there, and nobody looks into it here. Null: refused, and the walker has written down why.
struct TurnHost {
  using Term = const void *;
  using Ends = llvm::SmallVector<std::pair<llvm::PHINode *, Term>, 8>; // the phis of a block, or the one value that is returned, without a phi
  virtual ~TurnHost() = default;
  virtual bool no(const llvm::Twine &Why) = 0;                          // false
  virtual Term value(llvm::Value *V) = 0;
  virtual bool bound(const llvm::Value *V) const = 0;
  virtual void bind(llvm::Value *V, Term X) = 0;                        // null takes it away
  virtual bool step(llvm::Instruction &I) = 0;                          // counts it, computes it and binds what it gives
  virtual bool arrive(llvm::BasicBlock *B, llvm::BasicBlock *From, Ends &Phis) = 0;
  virtual Term known(Term X) = 0;                                       // with what the way to this place says about it
  virtual const llvm::APInt *number(Term X) const = 0;                  // null: not a constant
  virtual bool data(Term X) const = 0;                                  // does it depend on what the turn loads?
  virtual Term is(Term X, const llvm::APInt &K) = 0;
  virtual Term either(Term X, Term Y) = 0;
  virtual std::optional<bool> decide(const llvm::Instruction *I, Term X) = 0; // of what no data decides: one of the two is assumed for all turns
  virtual bool fork(Term X, llvm::function_ref<bool(Ends &)> Yes, llvm::function_ref<bool(Ends &)> No, Ends &Last) = 0;
};
bool traceCallee(llvm::CallBase &C, TurnHost &H, TurnHost::Term &Result); // Result stays null for a function that returns nothing
bool writesThrough(const llvm::Instruction &I);                           // may this call of a function store something?
// <<<

namespace {

constexpr unsigned kCalleeInsts = 300, kCalleeBlocks = 16, kCalleeCases = 16;

// A block that only says that nobody comes here, behind a `switch` that names all there is
bool nobodyComes(const BasicBlock &B) {
  return isa<UnreachableInst>(*B.getFirstNonPHIOrDbg()) && !pred_empty(&B) &&
         all_of(predecessors(&B), [&](const BasicBlock *P) {
           auto *S = dyn_cast<SwitchInst>(P->getTerminator());
           return S && S->getDefaultDest() == &B && none_of(S->cases(), [&](auto &Case) { return Case.getCaseSuccessor() == &B; });
         });
}

// Is everything that P may point into something that the caller has passed?
bool passedIn(const Value *P) {
  SmallVector<const Value *, 4> From;
  getUnderlyingObjects(P, From);
  return !From.empty() && all_of(From, [](const Value *V) { return isa<Argument>(V); });
}

// Null if the function that C runs can stand in its place, else the reason why not.
const char *whyNotInline(const CallBase &C) {
  const Function *H = C.getCalledFunction(), &F = *C.getFunction();
  if (!isa<CallInst>(C))
    return "a call that may be unwound";
  if (!H)
    return C.isInlineAsm() ? "a call of assembly" : "a call of a function that is not known";
  if (H->isIntrinsic() || H->isDeclaration())
    return "a call of a function that is defined elsewhere";
  if (H == &F)
    return "a call of itself";
  if (!H->hasExactDefinition() || H->hasFnAttribute(Attribute::NoIPA))
    return "a call of a function that may be replaced";
  if (H->isVarArg() || C.hasOperandBundles() || C.isMustTailCall() || C.getCallingConv() != H->getCallingConv() || C.getFunctionType() != H->getFunctionType())
    return "a call with a convention of its own";
  for (auto Kind : {Attribute::Naked, Attribute::ReturnsTwice, Attribute::PresplitCoroutine, Attribute::OptimizeNone, Attribute::StrictFP, Attribute::Convergent})
    if (H->hasFnAttribute(Kind) || C.hasFnAttr(Kind))
      return "a call of a function of an unusual kind";
  for (unsigned I = 0; I < C.arg_size(); ++I)
    for (auto Kind : {Attribute::ByVal, Attribute::ByRef, Attribute::InAlloca, Attribute::Preallocated, Attribute::Nest, Attribute::SwiftError, Attribute::SwiftSelf, Attribute::SwiftAsync})
      if (C.paramHasAttr(I, Kind) || H->hasParamAttribute(I, Kind))
        return "a call that passes an argument in an unusual way";
  for (const fltSemantics *S : {&APFloat::IEEEsingle(), &APFloat::IEEEdouble()})
    if (H->getDenormalMode(*S) != F.getDenormalMode(*S))
      return "a call of a function that rounds the smallest numbers in another way";
  if (H->doesNotReturn() || C.doesNotReturn())
    return "a call that does not come back";
  if (H->size() > kCalleeBlocks)
    return "a call of a function with many blocks";
  unsigned Size = 0;
  for (const Instruction &I : instructions(*H)) {
    if (I.isDebugOrPseudoInst())
      continue;
    if (++Size > kCalleeInsts)
      return "a call of a large function";
    if (isa<UnreachableInst>(I)) {
      if (!nobodyComes(*I.getParent()))
        return "a call of a function that may panic";
      continue;
    }
    if (I.isTerminator()) {
      if (!isa<ReturnInst, UncondBrInst, CondBrInst, SwitchInst>(I))
        return isa<InvokeInst>(I) ? "a call of a function that catches a panic" : "a call of a function that ends in an unusual way";
      continue;
    }
    if (I.isVolatile() || I.isAtomic())
      return "a call of a function with a volatile or atomic access";
    if (isa<IntToPtrInst>(I) || any_of(I.operands(), [](const Use &U) { return Operator::getOpcode(U.get()) == Instruction::IntToPtr; }))
      return "a call of a function that makes a pointer from a number";
    if (isa<AllocaInst>(I))
      return "a call of a function with a stack of its own";
    if (auto *Inner = dyn_cast<CallBase>(&I); Inner && !isa<IntrinsicInst>(Inner))
      return Inner->getCalledFunction() == H ? "a call of a function that calls itself"
             : Inner->doesNotReturn()        ? "a call of a function that may panic"
                                             : "a call of a function that calls another one";
    if (!I.mayWriteToMemory())
      continue;
    if (auto *S = dyn_cast<StoreInst>(&I)) {
      if (!passedIn(S->getPointerOperand()))
        return "a call of a function that writes to memory it was not given";
    } else if (auto *M = dyn_cast<AnyMemIntrinsic>(&I)) {
      if (!passedIn(M->getRawDest()))
        return "a call of a function that writes to memory it was not given";
    } else if (!isa<AssumeInst>(I) && !I.isLifetimeStartOrEnd() && cast<IntrinsicInst>(I).getIntrinsicID() != Intrinsic::experimental_noalias_scope_decl &&
               cast<IntrinsicInst>(I).getIntrinsicID() != Intrinsic::sideeffect)
      return "a call of a function with an effect that is not handled";
  }
  // Post order: whatever a block can go to has had its turn before. If not, there is a way back.
  SmallPtrSet<const BasicBlock *, 16> Done;
  for (const BasicBlock *B : post_order(&H->getEntryBlock())) {
    if (any_of(successors(B), [&](const BasicBlock *S) { return !Done.contains(S); }))
      return "a call of a function with a loop";
    Done.insert(B);
  }
  if (none_of(Done, [](const BasicBlock *B) { return isa<ReturnInst>(B->getTerminator()); }))
    return "a call that does not come back";
  return nullptr;
}

class Tracer {
  using Term = TurnHost::Term;
  using Ends = TurnHost::Ends;
  using Way = std::pair<BasicBlock *, Term>;
  Function &F;
  TurnHost &H;
  DenseMap<const BasicBlock *, BasicBlock *> After; // the first block that every way from here goes through. Null: they only meet behind the call

  // Every value of this function that U uses was computed on this way. `value` would take any other for one that does not change during the loop.
  bool ready(const Value *V) const { return !isa<Instruction, Argument>(V) || H.bound(V); }
  bool ready(const User &U) {
    return all_of(U.operands(), [&](const Use &V) { return ready(V.get()); }) || H.no("a value of a function that was not computed on this way");
  }
  bool arrive(BasicBlock *B, BasicBlock *From, Ends &Now) {
    return (all_of(B->phis(), [&](PHINode &P) { return ready(P.getIncomingValueForBlock(From)); }) || H.no("a value of a function that was not computed on this way")) && H.arrive(B, From, Now);
  }

  void meet() {
    DenseMap<const BasicBlock *, unsigned> Rank; // smaller for what comes later
    Rank[nullptr] = 0;
    for (BasicBlock *B : post_order(&F.getEntryBlock())) {
      if (nobodyComes(*B))
        continue;
      BasicBlock *R = nullptr;
      bool Any = false;
      for (BasicBlock *S : successors(B)) {
        if (nobodyComes(*S))
          continue;
        if (!Any)
          R = S, Any = true;
        while (R != S) {
          BasicBlock *&Later = Rank.lookup(R) > Rank.lookup(S) ? R : S;
          Later = After.lookup(Later);
        }
      }
      After[B] = R;
      const unsigned Next = Rank.size();
      Rank[B] = Next;
    }
  }

  // One of several blocks behind From, each with its condition; the last one is what is left.
  bool pick(ArrayRef<Way> Ways, BasicBlock *From, BasicBlock *Join, Ends &Last) {
    auto Go = [&](Ends &P) { return walk(Ways[0].first, From, Join, P); };
    auto Other = [&](Ends &P) { return pick(Ways.drop_front(), From, Join, P); };
    if (Ways.size() == 1)
      return Go(Last);
    Term X = H.known(Ways[0].second);
    if (const APInt *K = H.number(X))
      return K->isZero() ? Other(Last) : Go(Last);
    return H.fork(X, Go, Other, Last);
  }

  // Where the turn goes on behind B: one block, or several with conditions on data. Empty: refused
  SmallVector<Way, 4> behind(BasicBlock *B) {
    Instruction *E = B->getTerminator();
    if (isa<UncondBrInst>(E))
      return {{E->getSuccessor(0), nullptr}};
    auto *Branch = dyn_cast<CondBrInst>(E);
    auto *Switch = dyn_cast<SwitchInst>(E);
    Value *On = Branch ? Branch->getCondition() : Switch->getCondition();
    if (!ready(On))
      return H.no("a value of a function that was not computed on this way"), SmallVector<Way, 4>();
    Term X = H.value(On);
    if (!X)
      return {};
    X = H.known(X);
    const APInt *K = H.number(X);
    if (Branch) {
      BasicBlock *Yes = E->getSuccessor(0), *No = E->getSuccessor(1);
      if (K)
        return {{K->isZero() ? No : Yes, nullptr}};
      if (H.data(X))
        return Yes == No ? SmallVector<Way, 4>{{Yes, nullptr}} : SmallVector<Way, 4>{{Yes, X}, {No, nullptr}};
      auto D = H.decide(E, X);
      return D ? SmallVector<Way, 4>{{*D ? Yes : No, nullptr}} : SmallVector<Way, 4>();
    }
    if (K) {
      BasicBlock *To = Switch->findCaseValue(ConstantInt::get(E->getContext(), *K))->getCaseSuccessor();
      if (nobodyComes(*To))
        return H.no("a switch that goes nowhere"), SmallVector<Way, 4>();
      return {{To, nullptr}};
    }
    if (!H.data(X) || Switch->getNumCases() > kCalleeCases)
      return H.no("a switch that data does not decide, or a large one"), SmallVector<Way, 4>();
    MapVector<BasicBlock *, Term> To;
    for (auto &Case : Switch->cases()) {
      Term Is = H.is(X, Case.getCaseValue()->getValue());
      Term &Any = To[Case.getCaseSuccessor()];
      Any = Any ? H.either(Any, Is) : Is;
    }
    SmallVector<Way, 4> Ways;
    BasicBlock *Default = Switch->getDefaultDest();
    for (auto &[Block, Is] : To)
      if (Block != Default)
        Ways.push_back({Block, Is});
    if (!nobodyComes(*Default))
      Ways.push_back({Default, nullptr});
    if (Ways.empty())
      H.no("a switch that goes nowhere");
    return Ways;
  }

  // From B, where the function comes from From, to the beginning of Join, or to the end if that is null.
  bool walk(BasicBlock *B, BasicBlock *From, BasicBlock *Join, Ends &Last) {
    Ends Now;
    if (From && !arrive(B, From, Now))
      return false;
    for (bool Began = From;; Began = true) {
      if (Began && B == Join) {
        Last = std::move(Now);
        return true;
      }
      for (auto &[P, X] : Now)
        H.bind(P, X);
      for (Instruction &I : *B) {
        if (isa<PHINode>(I) || I.isDebugOrPseudoInst())
          continue;
        if (!I.isTerminator() && !ready(I))
          return false;
        if (!H.step(I))
          return false;
      }
      if (auto *R = dyn_cast<ReturnInst>(B->getTerminator())) {
        Last.clear();
        if (Value *V = R->getReturnValue()) {
          Term X = ready(*R) ? H.value(V) : nullptr;
          if (!X)
            return false;
          Last.push_back({nullptr, X});
        }
        return true;
      }
      SmallVector<Way, 4> Ways = behind(B);
      if (Ways.empty())
        return false;
      if (Ways.size() == 1) {
        if (!arrive(Ways[0].first, B, Now))
          return false;
        B = Ways[0].first;
        continue;
      }
      BasicBlock *To = After.lookup(B);
      if (!pick(Ways, B, To, Now))
        return false;
      if (!To) { // every way has returned
        Last = std::move(Now);
        return true;
      }
      B = To;
    }
  }

public:
  Tracer(Function &F, TurnHost &H) : F(F), H(H) { meet(); }

  bool run(CallBase &C, Term &Result) {
    SmallVector<Term, 8> Given;
    for (Argument &A : F.args()) { // all of them first: they belong to the caller. One that nobody uses may be anything
      Given.push_back(A.use_empty() ? nullptr : H.value(C.getArgOperand(A.getArgNo())));
      if (!Given.back() && !A.use_empty())
        return false;
    }
    for (Instruction &I : instructions(F)) // from an earlier call in the same turn
      H.bind(&I, nullptr);
    for (Argument &A : F.args())
      H.bind(&A, Given[A.getArgNo()]);
    Ends Last;
    if (!walk(&F.getEntryBlock(), nullptr, nullptr, Last))
      return false;
    Result = Last.empty() ? nullptr : Last[0].second;
    return true;
  }
};

} // namespace

bool traceCallee(CallBase &C, TurnHost &H, TurnHost::Term &Result) {
  Result = nullptr;
  if (const char *Why = whyNotInline(C))
    return H.no(Why);
  return Tracer(*C.getCalledFunction(), H).run(C, Result);
}

bool writesThrough(const Instruction &I) {
  auto *C = dyn_cast<CallInst>(&I);
  return C && !isa<IntrinsicInst>(C) && C->mayWriteToMemory() && !whyNotInline(*C);
}

} // namespace evis::vec::detail
