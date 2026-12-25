// callgraph.cpp - calls to functions of the same module: which are known, which are written out, which are one step.

#include "contract_internal.h"

#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/Analysis/ValueTracking.h"

namespace pare {

// Set by evis_contract.cpp while it looks at a linked module: what metadata.hook says then. json_emit.cpp knows two places only.
thread_local const char *PlaceInstead = nullptr;

// Every contract that was made with a CallGraphInfo goes out here. No quote stands in a name without a backslash in front of it, so the first
// place that reads like this is the right one.
void writeContract(StringRef Line) {
  static constexpr StringRef Says = "\"hook\":\"optimizer_early\"";
  const size_t At = PlaceInstead ? Line.find(Says) : StringRef::npos;
  if (At == StringRef::npos)
    return sink().line(Line);
  sink().line((Line.take_front(At) + "\"hook\":\"" + PlaceInstead + "\"" + Line.drop_front(At + Says.size())).str());
}

// Everything that Ptr can point into, looked for through any chain of GEPs, casts, phis and selects, around loops as well. It ends at the values
// that Enough says yes to, and at those that say nothing about where they come from, such as a pointer that was loaded: the caller has to look at
// each. Offsets do not matter, for an object is all of it. Empty if there are more than a few, and that means anything.
SmallVector<const Value *, 4> pointees(const Value *Ptr, function_ref<bool(const Value *)> Enough) {
  SmallVector<const Value *, 4> Out;
  SmallPtrSet<const Value *, 16> Seen;
  SmallVector<const Value *, 8> Work{Ptr};
  while (!Work.empty()) {
    const Value *V = Work.pop_back_val();
    if (!Seen.insert(V).second)
      continue;
    if (Seen.size() > 64 || Out.size() == 8)
      return {};
    if (!Enough(V)) {
      if (auto *P = dyn_cast<PHINode>(V)) {
        Work.append(P->value_op_begin(), P->value_op_end());
        continue;
      }
      if (auto *S = dyn_cast<SelectInst>(V)) {
        Work.push_back(S->getTrueValue());
        Work.push_back(S->getFalseValue());
        continue;
      }
      if (const Value *Up = getUnderlyingObject(V, 1); Up != V) {
        Work.push_back(Up);
        continue;
      }
    }
    Out.push_back(V);
  }
  return Out;
}

// F may have changed since it was last looked at. What was written about it stays true, since passes keep
// the behaviour, but nothing that points into its old body may be used again.
void CallGraphInfo::refresh(const Function *F) {
  Callee *Old = of(F);
  if (!Old || (Old->Small == Callee::Open && Old->Step == Callee::Open && Old->Loops.empty()))
    return;
  auto New = std::make_unique<Callee>();
  New->Fn = F;
  New->Scc = Old->Scc;
  New->Version = Old->Version + (Old->Line.empty() && !Old->Emitted ? 0 : 1);
  New->Id = (F->getName() + "#fn").str() + (New->Version ? "." + std::to_string(New->Version) : "");
  Of[F] = New.get();
  All.push_back(std::move(New));
}

// Is the body that this call runs known, and the call nothing but a jump there and back? Sets X if so.
Reason CallGraphInfo::judge(const CallBase &C, const TargetLibraryInfo &TLI, Callee *&X) const {
  X = nullptr;
  const Function *H = C.getCalledFunction();
  if (!H) {
    if (isa<Function>(C.getCalledOperand()->stripPointerCasts()))
      return {"unsupported_call", "called with another type"};
    return {"indirect_call", "<indirect>"};
  }
  std::string Name = H->getName().str();
  // Weak definitions may be replaced by any other, and of an ODR definition the linker may keep a copy
  // that was optimized differently. Neither body says what the call does.
  if (!H->hasExactDefinition() || H->hasFnAttribute(Attribute::NoIPA))
    return {"external_call", Name};
  // LLVM gives a call to `memcmp` the meaning of the C library, whatever the module defines under that
  // name. Then neither reading of it is safe.
  if (LibFunc LF; TLI.getLibFunc(C, LF))
    return {"unsupported_call", Name + ": the name of a library function"};
  bool Plain = !C.hasOperandBundles() && C.getCallingConv() == H->getCallingConv() && C.getFunctionType() == H->getFunctionType() &&
               !H->isVarArg() && !H->hasFnAttribute(Attribute::Naked) && !H->hasFnAttribute(Attribute::ReturnsTwice) &&
               !H->hasFnAttribute(Attribute::PresplitCoroutine);
  for (unsigned I = 0; I < C.arg_size(); ++I)
    for (auto Kind : {Attribute::ByVal, Attribute::ByRef, Attribute::InAlloca, Attribute::Preallocated, Attribute::Nest, Attribute::SwiftError})
      Plain &= !C.paramHasAttr(I, Kind) && !(I < H->arg_size() && H->hasParamAttribute(I, Kind));
  if (!Plain)
    return {"unsupported_call", Name + ": calling convention"};
  X = of(H);
  if (Callee *From = of(C.getFunction()); !X || !From || X->Scc == From->Scc) {
    X = nullptr;
    return {"recursive_call", Name};
  }
  return {};
}

// Can the body stand in place of the call?
bool CallGraphInfo::small(Callee &Asked) {
  // Whoever calls a function that nobody has looked at yet waits for it on a stack of our own: there are chains of thousands of calls.
  SmallVector<Callee *, 8> Work;
  auto Look = [&](Callee &X) {
    const Function &H = *X.Fn;
    if (H.getInstructionCount() > MaxInline)
      return false;
    const TargetLibraryInfo &TLI = FAM.getResult<TargetLibraryAnalysis>(const_cast<Function &>(H));
    ReversePostOrderTraversal<const Function *> Rpo(&H);
    X.Order.assign(Rpo.begin(), Rpo.end());
    for (const BasicBlock *B : X.Order) {
      X.Reached.insert(B);
      if (any_of(successors(B), [&](const BasicBlock *S) { return X.Reached.contains(S); }))
        return false; // an edge back: some cycle
    }
    findCold(H, X.Cold);
    if (X.Cold.contains(&H.getEntryBlock()))
      return false;
    SmallPtrSet<const Callee *, 4> Stacks;
    for (const BasicBlock *B : X.Order) {
      if (X.Cold.contains(B)) {
        X.Panics = true;
        continue;
      }
      for (const Instruction &I : *B) {
        ++X.Own;
        if (auto *A = dyn_cast<AllocaInst>(&I)) {
          if (!A->isStaticAlloca())
            return false;
          X.Allocas = true;
          continue;
        }
        if (auto *C = dyn_cast<CallBase>(&I); C && ordinary(*C, TLI)) {
          Callee *Y;
          if (judge(*C, TLI, Y).Code)
            return false;
          bool Never;
          if (Y->Small == Callee::Open) {
            Work.push_back(Y);
            return false;
          }
          if (Y->Small == Callee::Yes) {
            if (Y->Allocas && !Stacks.insert(Y).second)
              return false; // one stack slot cannot be two
            X.Weight += Y->Weight;
            X.Allocas |= Y->Allocas;
            Never = Y->Panics;
          } else if (step(*Y)) {
            Never = Y->CanPanic;
          } else {
            return false;
          }
          X.Panics |= Never;
          if (auto *Inv = dyn_cast<InvokeInst>(C); Inv && Never && !X.Cold.contains(Inv->getUnwindDest()))
            return false;
          continue;
        }
        if (classify(I, TLI).Code)
          return false;
      }
    }
    X.Weight += X.Own;
    return X.Weight <= MaxInline;
  };
  if (Asked.Small == Callee::Open)
    Work.push_back(&Asked);
  while (!Work.empty()) {
    Callee &X = *Work.back();
    const size_t Before = Work.size();
    X.Small = Callee::No;
    const bool Yes = Look(X);
    if (Work.size() == Before) {
      X.Small = Yes ? Callee::Yes : Callee::No;
      Work.pop_back();
      continue;
    }
    X.Small = Callee::Open; // from the beginning, once the other one is known
    X.Own = X.Weight = 0, X.Allocas = X.Panics = false;
    X.Order.clear(), X.Reached.clear(), X.Cold.clear();
  }
  return Asked.Small == Callee::Yes;
}

// Tarjan's strongly connected components of the direct calls, without recursion. They come out callees
// first. Linear in functions and calls.
void CallGraphInfo::components() {
  struct Visit {
    Callee *X;
    std::vector<Callee *> To;
    size_t Next = 0;
  };
  auto Targets = [&](Callee *X) {
    std::vector<Callee *> To;
    for (const BasicBlock &B : *X->Fn)
      for (const Instruction &I : B)
        if (auto *C = dyn_cast<CallBase>(&I))
          if (const Function *H = C->getCalledFunction())
            if (Callee *Y = Of.lookup(H))
              To.push_back(Y);
    return To;
  };
  DenseMap<const Callee *, unsigned> Index, Low;
  DenseSet<const Callee *> Open;
  std::vector<Callee *> Stack;
  std::vector<Visit> Work;
  unsigned Counter = 0;
  int Sccs = 0;
  auto Enter = [&](Callee *X) {
    Index[X] = Low[X] = Counter++;
    Stack.push_back(X);
    Open.insert(X);
    Work.push_back({X, Targets(X)});
  };
  for (auto &Root : All) {
    if (Index.count(Root.get()))
      continue;
    Enter(Root.get());
    while (!Work.empty()) {
      Visit &V = Work.back();
      if (V.Next < V.To.size()) {
        Callee *Y = V.To[V.Next++];
        if (!Index.count(Y))
          Enter(Y); // V is not valid any more
        else if (Open.contains(Y))
          Low[V.X] = std::min(Low[V.X], Index[Y]);
        continue;
      }
      Callee *X = V.X;
      Work.pop_back();
      if (!Work.empty())
        Low[Work.back().X] = std::min(Low[Work.back().X], Low[X]);
      if (Low[X] != Index[X])
        continue;
      for (Callee *Y = nullptr; Y != X;) {
        Y = Stack.back();
        Stack.pop_back();
        Open.erase(Y);
        Y->Scc = Sccs;
        Order.push_back(Y);
      }
      ++Sccs;
    }
  }
}

// How a call is taken in: the body in place of it, one step, or for some reason not at all.
Reason Extractor::plan(const CallBase &C, Callee *&X, bool &Inline) {
  if (Reason R = Ctx->judge(C, tli(), X); R.Code)
    return R;
  bool Once = !L && !LI.getLoopFor(site(&C)->getParent());
  Inline = Ctx->small(*X) && X->Own <= Budget && (!X->Allocas || (Once && !Stacks.contains(X)));
  if (!Inline && !Ctx->step(*X))
    return {"incomplete_callee", (X->Fn->getName() + ": " + X->Why).str()};
  if (auto *Inv = dyn_cast<InvokeInst>(&C); Inv && (Inline ? X->Panics : X->CanPanic) && !cold().contains(Inv->getUnwindDest()))
    return {"unsupported_call", ("invoke with a handler " + X->Fn->getName()).str()};
  return {};
}

bool Extractor::callOut(const CallBase &C, int Guard) {
  Callee *X;
  bool Inline;
  if (Reason R = plan(C, X, Inline); R.Code) {
    reject(R.Code, R.Detail, &C);
    return false;
  }
  UsesInner = true; // one instruction, many terms; and a guard that changes within a block
  return Inline ? inlineCall(C, *X, Guard) : stepCall(C, *X, Guard);
}

// The guard of what follows the instruction just evaluated.
int Extractor::past(int Guard) {
  int R = After < 0 ? Guard : After;
  After = -1;
  return R;
}

bool Extractor::actsOnUnwind(const CallBase &C) {
  auto *Inv = dyn_cast<InvokeInst>(&C);
  return Inv && panic(Inv->getUnwindDest()).Effects;
}

// A panic in a called function. It leaves F as well, through whatever cleans up on the way.
void Extractor::thrown(const CallBase &C, int Cond, std::string Callee, bool Acts) {
  ExitEdge X{C.getParent(), nullptr, Cond, Ord++, {}};
  X.Callee = std::move(Callee);
  X.Acts = Acts || actsOnUnwind(C);
  for (const Frame *Fr = Cur; Fr; Fr = Fr->Up)
    X.Acts |= actsOnUnwind(*Fr->Call);
  const Instruction *At = site(&C);
  X.Thrown = cast<CallBase>(At);
  X.From = At->getParent();
  Exits.push_back(std::move(X));
}

// The body in place of the call. Exactly one return is reached, unless the function panics: every edge
// into a panic path is an exit of this region, and what follows the call runs only if none was taken.
bool Extractor::inlineCall(const CallBase &C, Callee &X, int Guard) {
  const Function &H = *X.Fn;
  std::vector<Nodes> Args;
  for (const Argument &P : H.args()) {
    Args.emplace_back();
    if (!P.use_empty() && !operand(C.getArgOperand(P.getArgNo()), Body, Args.back()))
      return false;
  }
  for (const Argument &P : H.args()) {
    Actual[&P] = C.getArgOperand(P.getArgNo());
    if (P.use_empty())
      Body.Map.erase(&P);
    else
      Body.Map[&P] = Args[P.getArgNo()];
    promised(&P, P.hasAttribute(Attribute::NoUndef), Args[P.getArgNo()], Guard);
  }
  unsigned Depth = 1;
  for (const Frame *Fr = Cur; Fr; Fr = Fr->Up)
    ++Depth;
  InlinedCalls.push_back({InstId.lookup(site(&C)), &X, Depth});
  Budget -= std::min(Budget, X.Own);
  if (X.Allocas)
    Stacks.insert(&X);
  size_t Before = Exits.size();
  std::vector<Returned> Ends;
  Frame Fr{&C, &X, Cur, {}};
  Cur = &Fr;
  bool Ok = evalBody(X.Order, Guard, Ends);
  if (Ok)
    for (const BasicBlock *B : X.Order)
      for (const Instruction &I : *B)
        if (!X.Cold.contains(B) && !Fr.Done.contains(&I)) {
          reject("unhandled_instruction", I.getOpcodeName(), &I);
          Ok = false;
        }
  Cur = Fr.Up;
  if (!Ok)
    return false;
  Nodes Out;
  SmallVector<unsigned, 2> W;
  if (!C.getType()->isVoidTy() && !widths(C.getType(), W))
    return fail(Body, typeReason(C.getType()), "result of a call", &C);
  SmallVector<int, 4> Back;
  for (const Returned &E : reverse(Ends)) {
    Back.push_back(E.Guard);
    for (size_t J = 0; J < E.Values.size(); ++J)
      if (Out.size() <= J)
        Out.push_back(E.Values[J]);
      else
        Out[J] = G.choose(E.Guard, E.Values[J], Out[J]);
  }
  for (size_t J = Out.size(); J < W.size(); ++J)
    Out.push_back(G.cst(W[J], 0)); // it always panics, or is not called at all
  if (Exits.size() != Before)
    After = G.lor(Back);
  define(C, "inlined_call", Out);
  return true;
}

void Extractor::define(const CallBase &C, const char *R, const Nodes &Out) {
  account(&C, R, Out);
  if (Out.empty())
    return;
  if (C.getType()->isPointerTy())
    Pointers.insert(Out[0]);
  Body.Map[&C] = Out;
}

// The call as one step: whatever the contract of the function says happens. Here its results are
// unknown, memory it may write is unknown afterwards, and it may panic if the function can.
bool Extractor::stepCall(const CallBase &C, Callee &X, int Guard) {
  const Function &H = *X.Fn;
  LoopCall Call;
  Call.Fn = &X;
  for (const Argument &P : H.args()) {
    const Value *V = C.getArgOperand(P.getArgNo());
    Nodes N;
    if (!operand(V, Body, N))
      return false;
    Call.Args.append(N);
    Call.ArgObjects.push_back(V->getType()->isPointerTy() ? stable(V) : nullptr);
  }
  bool Dead = G.isFalse(Guard);
  Nodes Out;
  for (unsigned W : X.Returns)
    Out.push_back(Dead ? G.cst(W, 0) : G.leaf("call_out", W, CallLeaves++, false));
  define(C, Dead ? "hint" : "call", Out);
  if (Dead)
    return true;
  Effect E = effect(C, "fn_call", Guard);
  E.InnerCopy = true;
  E.Kind = "child";
  E.Call = int(Calls.size());
  for (const ChildInfo::Access &A : X.Memory) {
    const Value *Obj = A.Ptr;
    if (auto *P = dyn_cast_or_null<Argument>(Obj))
      Obj = Call.ArgObjects[P->getArgNo()];
    if (A.Reads && !is_contained(Call.Reads, Obj))
      Call.Reads.push_back(Obj);
    if (A.Writes && !is_contained(Call.Writes, Obj))
      Call.Writes.push_back(Obj);
  }
  E.Store = !Call.Writes.empty();
  Effects.push_back(std::move(E));
  Call.Returns = Out;
  Call.Conds = {Guard};
  if (X.CanPanic) {
    int Sel = G.leaf("call_exit", 1, CallLeaves++, false); // comes back
    Call.Selectors = {Sel};
    Call.Conds = {G.land(Guard, Sel), G.land(Guard, G.lnot(Sel))};
    thrown(C, Call.Conds[1], X.PanicCallee, X.PanicActs);
    After = Call.Conds[0];
  }
  promised(&C, C.hasRetAttr(Attribute::NoUndef), Out, After < 0 ? Guard : After);
  Calls.push_back(std::move(Call));
  return true;
}

void Extractor::touched(const LoopCall &C, std::vector<ChildInfo::Access> &Out) {
  for (const Value *V : C.Reads)
    Out.push_back({V, true, false});
  for (const Value *V : C.Writes)
    Out.push_back({V, false, true});
}

// Do all loops that run as a step have a bound?
bool Extractor::steady() const {
  return all_of(Calls, [](const LoopCall &C) { return C.Child ? C.Child->Bounded : C.Fn->Bounded; });
}

// What a caller has to know to run the whole function as one step. Its own stack is gone by then.
bool Extractor::describe(Callee &X) {
  SmallVector<unsigned, 2> W;
  for (const Argument &A : F.args())
    if (!widths(A.getType(), W)) {
      reject(typeReason(A.getType()), "argument");
      return false;
    }
  W.clear();
  if (!F.getReturnType()->isVoidTy() && !widths(F.getReturnType(), W)) {
    reject(typeReason(F.getReturnType()), "return value");
    return false;
  }
  X.Returns.assign(W.begin(), W.end());
  X.Bounded = steady();
  for (const ExitEdge &E : Exits) {
    if (!E.To && !E.Thrown)
      continue;
    Panic P = E.Thrown ? Panic{E.Callee, E.Acts} : panic(E.To);
    if (!X.CanPanic)
      X.PanicCallee = P.Callee;
    X.CanPanic = true;
    X.PanicActs |= P.Effects;
  }
  std::vector<ChildInfo::Access> All;
  for (const Effect &E : Effects) {
    if (E.Call >= 0) {
      const LoopCall &C = Calls[size_t(E.Call)];
      touched(C, All);
      if (C.Fn && !is_contained(X.Uses, C.Fn))
        X.Uses.push_back(C.Fn);
      continue;
    }
    if (StringRef(E.Kind) != "lut")
      All.push_back({E.Object, !E.Store, E.Store});
    if (E.Two)
      All.push_back({E.Source2.Object, true, false});
  }
  // An argument and a global mean something to a caller, and a stack slot is of no interest to it. Any other pointer came from somewhere, and
  // if that is one of several places, all of them count.
  auto Named = [&](const Value *V) {
    auto *P = dyn_cast<Argument>(V);
    return P ? P->getParent() == &F : isa<GlobalValue, AllocaInst>(V);
  };
  auto Add = [&](const Value *V, const ChildInfo::Access &A) {
    if (none_of(X.Memory, [&](const ChildInfo::Access &Z) { return Z.Ptr == V && Z.Reads == A.Reads && Z.Writes == A.Writes; }))
      X.Memory.push_back({V, A.Reads, A.Writes});
  };
  for (const ChildInfo::Access &A : All) {
    const SmallVector<const Value *, 4> From = A.Ptr ? pointees(A.Ptr, Named) : SmallVector<const Value *, 4>();
    if (From.empty() || !all_of(From, Named))
      Add(nullptr, A);
    else
      for (const Value *V : From)
        if (!isa<AllocaInst>(V))
          Add(V, A);
  }
  return true;
}

// Blocks from which the function cannot return: every path ends in a panic, an abort or an unwind.
void findCold(const Function &F, SmallPtrSetImpl<const BasicBlock *> &Cold) {
  auto Walk = post_order(&F);
  const std::vector<const BasicBlock *> Order(Walk.begin(), Walk.end());
  for (bool Changed = true; Changed;) {
    Changed = false;
    for (const BasicBlock *B : Order) {
      const Instruction *T = B->getTerminator();
      if (!Cold.contains(B) && (isa<UnreachableInst, ResumeInst>(T) ||
                                (!succ_empty(B) && all_of(successors(B), [&](const BasicBlock *S) { return Cold.contains(S); })))) {
        Cold.insert(B);
        Changed = true;
      }
    }
  }
}

// A call to an ordinary function: not an intrinsic, assembly or a library function with a known meaning.
bool ordinary(const CallBase &C, const TargetLibraryInfo &TLI) {
  if (!isa<CallInst, InvokeInst>(C) || C.isInlineAsm())
    return false;
  const Function *Callee = C.getCalledFunction();
  return !Callee || (!Callee->isIntrinsic() && !memoryLibcall(C, TLI));
}

bool CallGraphInfo::step(Callee &X) {
  if (X.Step != Callee::Open)
    return X.Step == Callee::Yes;
  X.Step = Callee::No;
  Sink &S = sink();
  Function &F = const_cast<Function &>(*X.Fn);
  X.Asked = S.wantsAcyclic(F);
  if (Depth >= MaxCallDepth) {
    X.Why = "calls nested too deep";
    return false;
  }
  ++Depth;
  Touched.push_back({&F, Used::of(F, FAM)});
  LoopInfo &LI = FAM.getResult<LoopAnalysis>(F);
  auto E = std::make_unique<Extractor>(F, nullptr, FAM, LI, X.Loops, Common, this);
  bool Ok = E->run() && E->describe(X), Straight = LI.empty();
  if (Ok) {
    X.Step = Callee::Yes;
  } else {
    SmallVector<StringRef, 4> Codes;
    for (auto &[I, R] : E->Unaccounted)
      if (!is_contained(Codes, StringRef(R.Code)))
        Codes.push_back(R.Code);
    X.Why = join(Codes, ", ");
  }
  X.Seen = Straight ? &S.AcyclicSeen : &S.Whole;
  X.Kept = !Ok ? nullptr : Straight ? &S.AcyclicComplete : &S.WholeComplete;
  if (Ok || X.Asked) {
    std::unique_ptr<Extractor> Fast = Ok ? nullptr : withoutCalls(*E);
    if (Fast) {
      Callee Unused; // only to find out what it refers to
      if (Fast->describe(Unused)) {
        X.Uses = Unused.Uses;
        X.Kept = Straight ? &S.AcyclicGuarded : &S.WholeGuarded;
        E = std::move(Fast);
      }
    }
    if (Ok && Straight && S.FunctionMode)
      E->summarizeFunction();
    X.Line = E->json(X.Id, 0, Level, X.Kept != nullptr, !X.Asked);
  }
  --Depth;
  return Ok;
}

void CallGraphInfo::emit(Callee &X) {
  SmallVector<Callee *, 8> Work{&X};
  while (!Work.empty()) {
    Callee &Y = *Work.pop_back_val();
    if (Y.Emitted || Y.Line.empty())
      continue;
    Y.Emitted = true;
    writeContract(Y.Line.text());
    Y.Line = Json();
    ++*Y.Seen;
    if (Y.Kept)
      ++*Y.Kept;
    sink().OnDemand += !Y.Asked;
    Work.append(Y.Uses.begin(), Y.Uses.end());
  }
}

} // namespace pare
