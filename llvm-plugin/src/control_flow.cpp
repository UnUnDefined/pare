// control_flow.cpp - blocks, path conditions, phis, and the run over one region.

#include "contract_internal.h"

#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/Analysis/LoopIterator.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Dominators.h"

namespace pare {

const std::vector<BasicBlock *> &Extractor::rpo(Loop *X) {
  auto &V = RpoCache[X];
  if (V.empty()) {
    LoopBlocksDFS D(X);
    D.perform(&LI);
    V.assign(D.beginRPO(), D.endRPO());
  }
  return V;
}

// Conditions of the outgoing edges of B, given that B is reached under Guard.
bool Extractor::terminator(const BasicBlock *B, int Guard, Env &E, DenseMap<Edge, int> &Edges) {
  const Instruction *T = B->getTerminator();
  SmallMapVector<const BasicBlock *, SmallVector<int, 4>, 4> Out;
  if (isa<UncondBrInst>(T)) {
    Out[T->getSuccessor(0)].push_back(Guard);
  } else if (auto *Br = dyn_cast<CondBrInst>(T)) {
    Nodes C;
    if (!operand(Br->getCondition(), E, C))
      return false;
    if (E.Loop)
      Uses.push_back({C[0], Guard});
    int Way = G.path(C[0]);
    Out[Br->getSuccessor(0)].push_back(G.land(Guard, Way));
    Out[Br->getSuccessor(1)].push_back(G.land(Guard, G.lnot(Way)));
  } else if (auto *S = dyn_cast<SwitchInst>(T)) {
    Nodes C;
    if (!operand(S->getCondition(), E, C))
      return false;
    if (E.Loop)
      Uses.push_back({C[0], Guard});
    int None = Guard;
    for (auto &Case : S->cases()) {
      int Eq = G.path(G.mk("eq", 1, {C[0], G.cst(Case.getCaseValue()->getValue())}));
      Out[Case.getCaseSuccessor()].push_back(G.land(Guard, Eq));
      None = G.land(None, G.lnot(Eq));
    }
    Out[S->getDefaultDest()].push_back(None);
  } else if (auto *Inv = dyn_cast<InvokeInst>(T); Inv && E.Loop && Ctx) {
    // Where it lands after a panic is a cleanup that ends in another one (see plan), so that way out is
    // the panic itself.
    if (!evalInst(*Inv, E, Guard))
      return false;
    Out[Inv->getNormalDest()].push_back(past(Guard));
    Out[Inv->getUnwindDest()].push_back(G.fls());
  } else {
    return fail(E, "unsupported_terminator", T->getOpcodeName(), T);
  }
  bool Leaves = false;
  for (auto &[To, Conds] : Out) {
    int C = G.lor(Conds);
    Edges[{B, To}] = C;
    if (E.Loop && leaves(To)) {
      Leaves = true;
      if (G.isFalse(C))
        continue;
      Panic P;
      if (cold().contains(To))
        P = panic(To);
      if (P.Never && steady()) // it is undefined to go there, if nothing before it runs forever
        Assumes.push_back({G.lnot(C), G.tru()});
      if (Cur) {
        const Frame *Here = Cur;
        Cur = Cur->Up; // the call that led here is what does not come back
        thrown(*Here->Call, C, P.Callee, P.Effects);
        Cur = const_cast<Frame *>(Here);
      } else {
        Exits.push_back({B, To, C, Ord++, {}});
      }
    }
  }
  if (!isa<InvokeInst>(T))
    account(T, Leaves ? "exit" : "branch");
  return true;
}

// Value of a phi given the conditions of its incoming edges. Exactly one edge is taken.
bool Extractor::mergePhi(const PHINode &P, ArrayRef<std::pair<const BasicBlock *, int>> In, Env &E, Nodes &Out) {
  bool First = true, Dead = all_of(In, [&](auto &X) { return G.isFalse(X.second); });
  const unsigned Fl = sink().Float ? fastMath(P) : 0;
  for (auto It = In.rbegin(); It != In.rend(); ++It) {
    Nodes V;
    if (!Dead && G.isFalse(It->second))
      continue; // the value on an edge that is never taken does not matter
    if (!operand(P.getIncomingValueForBlock(It->first), E, V))
      return false;
    if (First)
      Out = V;
    else
      for (size_t J = 0; J < V.size(); ++J)
        Out[J] = G.choose(It->second, V[J], Out[J], Fl);
    First = false;
  }
  return !First;
}

bool Extractor::evalBlock(const BasicBlock *B, int Guard) {
  for (const Instruction &I : *B) {
    if (isa<PHINode>(I) || I.isTerminator())
      continue;
    if (!evalInst(I, Body, Guard))
      return false;
    Guard = past(Guard);
  }
  return terminator(B, Guard, Body, EdgeCond);
}

// A whole function, F itself or an inlined one, entered under Entry. Panic paths are not followed: each
// edge into one is an exit. Loops of F are steps, an inlined function has none. The returns of F are
// exits, those of an inlined function go to Ends.
bool Extractor::evalBody(ArrayRef<const BasicBlock *> Order, int Entry, std::vector<Returned> &Ends) {
  for (const BasicBlock *B : Order) {
    if (cold().contains(B) || Skip.contains(B))
      continue;
    const Piece *Part = Cur || !Seg ? nullptr : &Seg->Pieces[Seg->At.lookup(B)];
    if (Loop *Y = Cur || Part ? nullptr : LI.getLoopFor(B)) {
      if (Y->getHeader() == B && !Y->getParentLoop() && !innerLoop(Y))
        return false;
      continue;
    }
    int Guard = Entry;
    if (Part ? B != Order[0] : !B->isEntryBlock()) {
      SmallVector<std::pair<const BasicBlock *, int>, 4> In;
      if (!incoming(B, nullptr, nullptr, In, Guard) || !setPhis(B, In, "merge"))
        return false;
    }
    for (const Instruction &I : make_range(Part ? Part->First->getIterator() : B->begin(), Part && Part->Stop ? Part->Stop->getIterator() : B->end())) {
      if (isa<PHINode>(I) || I.isTerminator())
        continue;
      if (isa<AllocaInst>(I) && Part)
        continue;
      if (isa<AllocaInst>(I)) {
        int N = G.leaf("opaque", 64, int(Opaque.size()), true);
        Opaque.push_back({"alloca", &I});
        Pointers.insert(N);
        Body.Map[&I] = {N};
        account(&I, "alloca", {N});
        continue;
      }
      if (!evalInst(I, Body, Guard)) {
        if (Part && !Unaccounted.empty() && Unaccounted.back().first < 0) // it can be left out next time
          Unaccounted.back().first = InstId.lookup(&I);
        return false;
      }
      Guard = past(Guard);
    }
    if (Part && Part->Stop) {
      if (!G.isFalse(Guard)) {
        Exits.push_back({B, nullptr, Guard, Ord++, {}});
        Exits.back().Stop = Part->Stop;
      }
      continue;
    }
    auto *R = dyn_cast<ReturnInst>(B->getTerminator());
    if (!R) {
      if (!terminator(B, Guard, Body, EdgeCond))
        return false;
      continue;
    }
    Nodes V;
    if (R->getReturnValue() && !operand(R->getReturnValue(), Body, V))
      return false;
    account(R, "return", V);
    if (G.isFalse(Guard))
      continue;
    if (Cur)
      Ends.push_back({Guard, V});
    else
      Exits.push_back({B, nullptr, Guard, Ord++, V});
  }
  return true;
}

bool Extractor::incoming(const BasicBlock *B, const Loop *Within, const Loop *NotWithin,
              SmallVectorImpl<std::pair<const BasicBlock *, int>> &In, int &Guard) {
  SmallPtrSet<const BasicBlock *, 4> Seen;
  SmallVector<int, 4> Conds;
  for (const BasicBlock *P : predecessors(B)) {
    if ((Within ? !Within->contains(P) : !reached(P)) || (NotWithin && NotWithin->contains(P)) || Skip.contains(P) ||
        !Seen.insert(P).second)
      continue;
    auto It = EdgeCond.find({P, B});
    if (It == EdgeCond.end()) {
      reject("irreducible_cfg", "");
      return false;
    }
    In.push_back({P, It->second});
    Conds.push_back(It->second);
  }
  Guard = G.lor(Conds);
  return true;
}

bool Extractor::setPhis(const BasicBlock *B, ArrayRef<std::pair<const BasicBlock *, int>> In, const char *R) {
  SmallVector<std::pair<const PHINode *, Nodes>, 4> New; // phis of a block are assigned in parallel
  for (const PHINode &P : B->phis()) {
    SmallVector<unsigned, 2> W;
    Nodes V;
    if (!widths(P.getType(), W)) {
      reject(typeReason(P.getType()), "phi", &P);
      return false;
    }
    if (!mergePhi(P, In, Body, V))
      return false;
    New.push_back({&P, V});
  }
  for (auto &[P, V] : New) {
    account(P, R, V);
    if (P->getType()->isPointerTy())
      Pointers.insert(V[0]);
    Body.Map[P] = V;
  }
  return true;
}

bool Extractor::evalIteration(Loop *X, int HeaderGuard) {
  for (BasicBlock *B : rpo(X)) {
    if (Skip.contains(B))
      continue;
    Loop *In = LI.getLoopFor(B);
    if (In != X) {
      while (In->getParentLoop() != X)
        In = In->getParentLoop();
      if (In->getHeader() == B && !innerLoop(In))
        return false;
      continue;
    }
    int Guard = HeaderGuard;
    if (B != X->getHeader()) {
      SmallVector<std::pair<const BasicBlock *, int>, 4> Preds;
      if (!incoming(B, X, nullptr, Preds, Guard) || !setPhis(B, Preds, "merge"))
        return false;
    }
    if (!evalBlock(B, Guard))
      return false;
  }
  return true;
}

Extractor::Checkpoint Extractor::save() {
  return {G.N.size(),     Effects.size(), Exits.size(), Assumes.size(), Uses.size(), Calls.size(), Inlined.size(),
          LiveIns.size(), Unaccounted.size(), InlinedCalls.size(), Budget, Ord, CallLeaves, Body.Map, EdgeCond, Role, RoleNodes};
}

void Extractor::restore(Checkpoint &&C) {
  int Mark = int(C.Graph);
  G.rollback(C.Graph);
  Effects.resize(C.Effects);
  Exits.erase(Exits.begin() + long(C.Exits), Exits.end());
  Assumes.resize(C.Assumes);
  Uses.resize(C.Uses);
  Calls.erase(Calls.begin() + long(C.Calls), Calls.end());
  Inlined.resize(C.Inlined);
  LiveIns.erase(LiveIns.begin() + long(C.LiveIns), LiveIns.end());
  Unaccounted.resize(C.Unaccounted);
  InlinedCalls.resize(C.InlinedCalls);
  Budget = C.Budget;
  After = -1;
  Ord = C.Ord;
  CallLeaves = C.CallLeaves;
  Body.Map = std::move(C.Map);
  EdgeCond = std::move(C.EdgeCond);
  Role = std::move(C.Role);
  RoleNodes = std::move(C.RoleNodes);
  forget(Mark);
}

// Node numbers from Mark on will be given out again.
void Extractor::forget(int Mark) {
  auto Stale = [&](int N) { return N >= Mark; };
  auto Purge = [&](auto &Set) {
    SmallVector<int, 32> Drop;
    for (int N : Set)
      if (Stale(N))
        Drop.push_back(N);
    for (int N : Drop)
      Set.erase(N);
  };
  Purge(Pointers);
  Purge(Barrier);
  SmallVector<int, 32> Drop;
  for (auto &[N, X] : PackOf)
    if (Stale(N) || any_of(X.second, Stale))
      Drop.push_back(N);
  for (int N : Drop)
    PackOf.erase(N);
  Drop.clear();
  for (auto &[N, X] : PartOf)
    if (Stale(N) || Stale(X.Whole))
      Drop.push_back(N);
  for (int N : Drop)
    PartOf.erase(N);
}

void Extractor::fact(int N, int Guard) {
  if ((G[N].Flags & Poisons) && FactSet.insert({N, Guard}).second)
    Facts.push_back({N, Guard});
}

// The same as poisonFacts, over terms. Works where one instruction has several terms (inlined inner
// loops) and on regions without a loop.
void Extractor::termFacts(ArrayRef<std::pair<int, int>> From) {
  SmallVector<std::pair<int, int>, 32> Work(From.begin(), From.end());
  DenseMap<int, SmallVector<int, 2>> Seen;
  unsigned Budget = 8192;
  while (!Work.empty() && Budget--) {
    auto [N, Guard] = Work.pop_back_val();
    if (N < 0)
      continue;
    const Node X = G[N];
    if (X.Op == "livein")
      Work.push_back({definition(X.Aux), Guard});
    else if (X.Op == "phi" && G.isTrue(Guard)) // looked at in every turn, so in the first
      Work.push_back({Phis[size_t(X.Aux)].Init, Guard});
    if (X.A.empty() || G.isFalse(Guard) || Barrier.contains(N))
      continue;
    auto &Guards = Seen[N];
    if (is_contained(Guards, Guard) || is_contained(Guards, G.tru()) || Guards.size() >= 4)
      continue;
    Guards.push_back(Guard);
    OpName Op = X.Op;
    if (Op == "freeze")
      continue;
    fact(N, Guard);
    if (Op == "ite") {
      Work.push_back({X.A[0], Guard});
      Work.push_back({X.A[1], G.land(Guard, X.A[0])});
      Work.push_back({X.A[2], G.land(Guard, G.lnot(X.A[0]))});
    } else if (X.W == 1 && (Op == "and" || Op == "or")) {
      // may stand for a select or a join of paths: the right side counts only if the left decides nothing
      Work.push_back({X.A[0], Guard});
      Work.push_back({X.A[1], G.land(Guard, Op == "and" ? X.A[0] : G.lnot(X.A[0]))});
    } else {
      for (int A : X.A)
        Work.push_back({A, Guard});
    }
  }
}

void Extractor::poisonFacts() {
  if (UsesInner || !L)
    return termFacts(Uses);
  SmallVector<std::pair<const Value *, int>, 32> Work;
  DenseMap<const Value *, SmallVector<int, 2>> Seen;
  for (BasicBlock *B : rpo(L)) {
    SmallVector<std::pair<const BasicBlock *, int>, 4> In;
    int Guard = G.tru();
    if (B != L->getHeader() && !incoming(B, L, nullptr, In, Guard))
      return;
    for (const Instruction &I : *B) {
      SmallVector<const Value *, 4> Ops;
      if (auto *S = dyn_cast<StoreInst>(&I))
        Ops.push_back(S->getPointerOperand());
      else if (auto *D = dyn_cast<LoadInst>(&I))
        Ops.push_back(D->getPointerOperand());
      else if (auto *C = dyn_cast<CondBrInst>(&I))
        Ops.push_back(C->getCondition());
      else if (auto *W = dyn_cast<SwitchInst>(&I))
        Ops.push_back(W->getCondition());
      else if (I.getOpcode() == Instruction::UDiv || I.getOpcode() == Instruction::URem ||
               I.getOpcode() == Instruction::SDiv || I.getOpcode() == Instruction::SRem)
        Ops.push_back(I.getOperand(1));
      else if (auto *A = dyn_cast<AssumeInst>(&I))
        Ops.push_back(A->getArgOperand(0));
      for (const Value *V : Ops)
        Work.push_back({V, Guard});
      if (I.getOpcode() == Instruction::SDiv || I.getOpcode() == Instruction::SRem) { // see `divided`
        Nodes By;
        if (operand(I.getOperand(1), Body, By) && By.size() == 1)
          if (int Minus = G.mk("eq", 1, {By[0], G.cst(APInt::getAllOnes(G[By[0]].W))}); !G.isFalse(Minus))
            Work.push_back({I.getOperand(0), G.land(Guard, Minus)});
      }
    }
  }
  unsigned Budget = 2048;
  while (!Work.empty() && Budget--) {
    auto [V, Guard] = Work.pop_back_val();
    auto *I = dyn_cast<Instruction>(V);
    if (!I)
      continue;
    auto &Guards = Seen[V];
    if (is_contained(Guards, Guard) || is_contained(Guards, G.tru()) || Guards.size() >= 4)
      continue;
    Guards.push_back(Guard);
    Nodes N;
    if (inside(I)) {
      N = Body.Map.lookup(V);
    } else if (!outerOperand(V, N)) {
      continue;
    }
    for (int X : N) {
      fact(X, Guard);
      if (G[X].Op == "gep") { // the indices, scaled and summed up, are no IR values of their own
        SmallVector<int, 8> Sums{G[X].A[1]};
        for (unsigned K = 0; !Sums.empty() && K < 64; ++K) {
          const Node Y = G[Sums.back()];
          fact(Sums.pop_back_val(), Guard);
          if (Y.Op == "add" || Y.Op == "mul")
            for (int Z : Y.A)
              if (G[Z].Op == "add" || G[Z].Op == "mul" || G[Z].Op == "trunc")
                Sums.push_back(Z);
        }
      }
    }
    for (const Use &U : I->operands())
      if (propagatesPoison(U))
        Work.push_back({U.get(), Guard});
    if (auto *P = dyn_cast<PHINode>(I); P && P->getParent() == L->getHeader() && G.isTrue(Guard))
      if (const BasicBlock *Entry = L->getLoopPredecessor()) // looked at in every turn, so in the first
        Work.push_back({P->getIncomingValueForBlock(Entry), Guard});
    if (auto *P = dyn_cast<PHINode>(I); P && inside(P) && P->getParent() != L->getHeader())
      for (unsigned K = 0; K < P->getNumIncomingValues(); ++K) {
        auto It = EdgeCond.find({P->getIncomingBlock(K), P->getParent()});
        if (It != EdgeCond.end())
          Work.push_back({P->getIncomingValue(K), G.land(Guard, It->second)});
      }
    // select c, x, y passes on the poison of the arm it picks.
    if (auto *S = dyn_cast<SelectInst>(I)) {
      Nodes C = inside(I) ? Body.Map.lookup(S->getCondition()) : Nodes();
      if (C.size() == 1) {
        Work.push_back({S->getTrueValue(), G.land(Guard, C[0])});
        Work.push_back({S->getFalseValue(), G.land(Guard, G.lnot(C[0]))});
      }
    }
  }
}

// Does nobody but this function get to know where Slot is, apart from the panic itself? What a panic is given is its message, and that is not
// compared. A message is made of slots that point to each other, so a slot may also hold the address of another one, as long as nobody takes it
// out again (`Holds`).
static bool ownSlot(const Value *Slot, bool Holds, SmallDenseMap<const Value *, bool, 8> &Seen) {
  if (auto [It, New] = Seen.try_emplace(Slot, Holds); !New) {
    if (It->second || !Holds)
      return true;
    It->second = true;
  }
  SmallVector<const Value *, 8> Work{Slot};
  SmallPtrSet<const Value *, 16> Names{Slot};
  for (unsigned Budget = 256; !Work.empty();)
    for (const Use &U : Work.pop_back_val()->uses()) {
      auto *I = dyn_cast<Instruction>(U.getUser());
      if (!I || !Budget--)
        return false;
      if (auto *S = dyn_cast<StoreInst>(I)) {
        if (U.getOperandNo() == StoreInst::getPointerOperandIndex())
          continue;
        const Value *To = getUnderlyingObject(S->getPointerOperand(), 4096); // not 0: in dead code a pointer may be made of itself
        if (!isa<AllocaInst>(To) || !ownSlot(To, true, Seen))
          return false;
      } else if (isa<GetElementPtrInst, PHINode, SelectInst, BitCastInst>(I)) {
        if (Names.insert(I).second)
          Work.push_back(I);
      } else if (auto *C = dyn_cast<CallBase>(I)) {
        if (C->doesNotReturn() || isa<LifetimeIntrinsic, DbgInfoIntrinsic>(C) || (isa<MemIntrinsic>(C) && U.getOperandNo() == 0))
          continue;
        if (Holds || !C->isDataOperand(&U) || !C->doesNotCapture(C->getDataOperandNo(&U)))
          return false;
      } else if (Holds || !isa<LoadInst, ICmpInst>(I)) {
        return false;
      }
    }
  return true;
}

// Does every way from B end in `unreachable`, for certain, with nothing on it that could stop the program or leave the function before that?
// Known: blocks for which that was found, at which depth. A switch has hundreds of successors, and most of them are the same block.
static bool undefinedFrom(const BasicBlock *B, SmallDenseSet<std::pair<const BasicBlock *, unsigned>, 8> &Known, unsigned Depth = 0) {
  if (Known.contains({B, Depth}))
    return true;
  if (Depth > 8 || !all_of(make_range(B->begin(), B->getTerminator()->getIterator()), [](const Instruction &I) { return isGuaranteedToTransferExecutionToSuccessor(&I); }))
    return false;
  const Instruction *T = B->getTerminator();
  if (!isa<UnreachableInst>(T) &&
      !(isa<UncondBrInst, CondBrInst, SwitchInst>(T) && all_of(successors(B), [&](const BasicBlock *S) { return undefinedFrom(S, Known, Depth + 1); })))
    return false; // and with that the answer to the whole question is no
  Known.insert({B, Depth});
  return true;
}

// A block that can only end in a panic, or, which is something else, in `unreachable` without one: then it is undefined to go there.
Extractor::Panic Extractor::panic(const BasicBlock *From) {
  Panic R;
  bool Bare = false;
  SmallDenseMap<const Value *, bool, 8> Slots;
  SmallVector<const BasicBlock *, 8> Work{From};
  SmallPtrSet<const BasicBlock *, 8> Seen{From};
  while (!Work.empty()) {
    const BasicBlock *B = Work.pop_back_val();
    const CallBase *Last = nullptr; // what does not come back
    for (const Instruction &I : *B) {
      auto *C = dyn_cast<CallBase>(&I);
      if (C && C->doesNotReturn()) {
        if (R.Callee.empty())
          R.Callee = C->getCalledFunction() ? C->getCalledFunction()->getName().str() : "<indirect>";
        Last = C;
        break;
      }
      if (I.isVolatile() || I.isAtomic()) {
        R.Effects = true;
        continue;
      }
      if (!I.mayWriteToMemory() || isa<LifetimeIntrinsic, AssumeInst, DbgInfoIntrinsic>(I))
        continue;
      const Value *Ptr = getLoadStorePointerOperand(&I);
      if (!Ptr && isa<MemIntrinsic>(I))
        Ptr = cast<MemIntrinsic>(I).getRawDest();
      const Value *Slot = Ptr ? getUnderlyingObject(Ptr, 4096) : nullptr;
      if (!Slot || !isa<AllocaInst>(Slot) || !ownSlot(Slot, false, Slots))
        R.Effects = true;
    }
    Bare |= !Last && isa<UnreachableInst>(B->getTerminator());
    for (const BasicBlock *S : successors(B)) {
      if (Last && (!isa<InvokeInst>(Last) || S == cast<InvokeInst>(Last)->getNormalDest()))
        continue;
      if (Seen.insert(S).second)
        Work.push_back(S);
    }
    if (Seen.size() > 64) {
      R.Effects = true;
      break;
    }
  }
  if (Bare) { // some ways are a panic and others are not, or it is not clear
    SmallDenseSet<std::pair<const BasicBlock *, unsigned>, 8> Known;
    R.Never = undefinedFrom(From, Known);
    R.Effects |= !R.Never;
  }
  return R;
}

// ctlz(x, true) is poison if x is 0. Readers know the number that ctlz(x, false) has there, and they see to it that a freeze of it is not
// taken for that number. But a result, or a value in memory, is compared as it is. So there the term says what it is: undefined for this x.
// Only for code without loops, which is all that one function can be exchanged for. Whoever has not asked for undefined values gets no contract
// if such a value is stored, see `undefinedUses`.
void Extractor::spellOut() {
  if (L || none_of(G.N, [](const Node &X) { return X.Flags & Partial; }))
    return;
  auto Spelled = [&](int Root, int Guard) {
    SmallVector<int, 32> Work{Root}, Order;
    DenseMap<int, int> Now;
    bool Any = false;
    while (!Work.empty()) {
      int N = Work.pop_back_val();
      if (!Now.try_emplace(N, N).second || G[N].Op == "freeze")
        continue;
      Any |= bool(G[N].Flags & Partial);
      Order.push_back(N);
      Work.append(G[N].A.begin(), G[N].A.end());
    }
    if (!Any)
      return Root;
    llvm::sort(Order); // operands come first
    for (int N : Order) {
      const Node X = G[N];
      SmallVector<int, 3> A;
      for (int Y : X.A)
        A.push_back(Now.lookup(Y));
      int R = X.A == Operands(A) ? N : G.mk(X.Op, X.W, A, X.Flags, X.Aux);
      if (X.Flags & Partial) {
        int Hole = G.mk("eq", 1, {A[0], G.cst(X.Op == "abs" ? APInt::getSignedMinValue(X.W) : APInt(X.W, 0))});
        if (!G.isFalse(assuming(Hole, {Guard}, false))) // readers refuse a term that is there, needed or not
          R = G.ite(Hole, undefined(X.W, false), R);
      }
      Now[N] = R;
    }
    return defined(Now.lookup(Root), {Guard});
  };
  for (Effect &E : Effects)
    if (E.Store && E.Val >= 0)
      E.Val = Spelled(E.Val, E.Guard);
  for (ExitEdge &X : Exits)
    for (int &V : X.Values)
      V = Spelled(V, X.Cond);
}

bool Extractor::run() {
  if (!Skip.empty())
    spread();
  auto Own = [&](const BasicBlock *BB) { return Seg || LI.getLoopFor(BB) == L; };
  unsigned Mine = 0;
  auto Collect = [&](const BasicBlock *BB) {
    for (const Instruction &I : *BB) {
      InstId[&I] = int(Insts.size());
      Insts.push_back(&I);
      Mine += Own(BB);
    }
  };
  if (Seg)
    each(*Seg, [&](const Instruction &I) {
      InstId[&I] = int(Insts.size());
      Insts.push_back(&I);
      ++Mine;
    });
  else if (L)
    for (const BasicBlock *BB : L->blocks())
      Collect(BB);
  else
    for (const BasicBlock &BB : F)
      Collect(&BB);
  Role.assign(Insts.size(), nullptr);
  RoleNodes.resize(Insts.size());
  if (!DL.isLittleEndian() || DL.getPointerSizeInBits(0) != 64 || DL.getIndexSizeInBits(0) != 64) { // every address and every lane is written for that
    reject("unsupported_target", "not little-endian with 64-bit pointers");
    return false;
  }
  if (Mine > MaxInstructions || Insts.size() > 4 * MaxInstructions) {
    reject("too_large", Twine(Mine) + " instructions");
    return false;
  }
  // Instructions of nested loops are judged when that loop is unrolled or called.
  for (const Instruction *I : Insts) {
    const BasicBlock *BB = I->getParent();
    if (!Own(BB) || Skip.contains(BB) || (!L && (Cold.contains(BB) || (isa<AllocaInst>(I) && cast<AllocaInst>(I)->isStaticAlloca()))))
      continue;
    if (auto *C = dyn_cast<CallBase>(I); C && Ctx && ordinary(*C, TLI)) {
      Callee *X;
      bool Inline;
      if (Reason R = plan(*C, X, Inline); R.Code) {
        reject(R.Code, R.Detail, I);
        Blocked.push_back(BB);
      }
      continue;
    }
    if (Reason R = classify(*I, TLI); R.Code)
      reject(R.Code, R.Detail, I);
  }
  if (!Unaccounted.empty()) {
    OnlyCalls = Blocked.size() == Unaccounted.size() && !is_contained(Blocked, L ? L->getHeader() : &F.getEntryBlock());
    return false;
  }
  if (!(L ? runLoop() : Seg ? runSegment() : runAcyclic()))
    return false;
  definedEffects();
  spellOut();
  for (Effect &E : Effects) {
    if (E.Call >= 0)
      continue;
    auto Place = [&](Stream &S, bool Load) {
      int A = defined(assuming(S.Addr, {E.Guard}), {E.Guard}); // the address only matters when the access happens
      if (A != S.Addr) {
        S.Addr = A;
        if (S.Bytes) // still the address of a real access, so not poison
          termFacts({{A, E.Guard}});
      }
      footprint(S, Load, E.InnerCopy, E.Guard);
      // What keeps the index inside the table is often decided before the segment starts. The source is undefined
      // otherwise, which is as good as an llvm.assume at the load.
      if (Seg && StringRef(S.Kind) == "lut" && S.RangeHi >= S.Bytes &&
          top(S.ObjectOffset).ugt(S.RangeHi - S.Bytes))
        Assumes.push_back({G.mk("ule", 1, {S.ObjectOffset, G.cst(64, uint64_t(S.RangeHi - S.Bytes))}), E.Guard});
    };
    Place(E, !E.Store);
    if (E.Two)
      Place(E.Source2, true);
  }
  if (!Unaccounted.empty())
    return false;
  undefinedUses();
  if (!Unaccounted.empty())
    return false;
  ranges();
  if (!dependences() || !liveOuts())
    return false;
  for (size_t I = 0; I < LiveIns.size(); ++I)
    definition(int(I));
  // The golden rule: nothing in the region may be left without a role.
  for (size_t I = 0; I < Insts.size(); ++I)
    if (!Role[I])
      reject("unhandled_instruction", Insts[I]->getOpcodeName(), Insts[I]);
  if (G.full())
    reject("too_large", "term graph");
  return Unaccounted.empty();
}

// A whole function as one step from the arguments to what it returns, writes and may panic with. Loops
// in it are steps of their own.
bool Extractor::runAcyclic() {
  if (Cold.contains(&F.getEntryBlock())) {
    reject("noreturn_function", "");
    return false;
  }
  if (!LI.empty())
    SE = &AM.getResult<ScalarEvolutionAnalysis>(F);
  ReversePostOrderTraversal<const Function *> Order(&F);
  Reached.insert(Order.begin(), Order.end());
  for (const BasicBlock &B : F)
    if (Cold.contains(&B) || !Reached.contains(&B))
      for (const Instruction &I : B)
        account(&I, "panic_path");
  std::vector<const BasicBlock *> Blocks(Order.begin(), Order.end());
  std::vector<Returned> None;
  if (!evalBody(Blocks, G.tru(), None) || !fallback())
    return false;
  if (Ctx && none_of(Exits, [](const ExitEdge &X) { return !X.To && !X.Thrown; })) {
    reject("noreturn_function", "");
    return false;
  }
  termFacts(Uses);
  return true;
}

// A summary that is given up halfway leaves no nodes behind: they would refer to effects that are
// never written out.
void Extractor::summarizeFunction() {
  size_t Before = G.N.size();
  Summing = true;
  bool Ok = summarizeAll();
  Summing = false;
  if (!Ok) {
    G.rollback(Before);
    forget(int(Before));
  }
}

bool Extractor::summarizeAll() {
  DenseMap<Edge, int> Edges;
  ReversePostOrderTraversal<const Function *> Order(&F);
  const SmallPtrSet<const BasicBlock *, 16> Runs(Order.begin(), Order.end());
  Ord = 0;
  if (L) {
    Enter = G.fls();
    Outer.Map.clear();
  }
  SmallVector<int, 4> EnterConds;
  for (const BasicBlock *B : Order) {
    if (L && L->contains(B))
      continue;
    SmallVector<std::pair<const BasicBlock *, int>, 4> In;
    SmallVector<int, 4> Conds;
    SmallPtrSet<const BasicBlock *, 4> Seen;
    for (const BasicBlock *P : predecessors(B)) {
      if (!Seen.insert(P).second)
        continue;
      int C = -1;
      if (L && L->contains(P)) {
        for (size_t I = 0; I < Exits.size(); ++I)
          if (Exits[I].From == P && Exits[I].To == B)
            C = G.leaf("exit", 1, int(I), true);
        if (C < 0)
          continue; // that edge is never taken
      } else {
        auto It = Edges.find({P, B});
        if (It == Edges.end() && !Runs.contains(P))
          continue; // nobody ever gets there
        if (It == Edges.end()) { // an edge back that belongs to no loop
          FunctionFail = "irreducible_cfg";
          return false;
        }
        C = It->second;
      }
      In.push_back({P, C});
      Conds.push_back(C);
    }
    int Guard = B->isEntryBlock() ? G.tru() : G.lor(Conds);
    SmallVector<std::pair<const PHINode *, Nodes>, 4> New;
    for (const PHINode &P : B->phis()) {
      Nodes V;
      if (!mergePhi(P, In, Outer, V)) {
        FunctionFail = "phi";
        return false;
      }
      New.push_back({&P, V});
    }
    for (auto &[P, V] : New)
      Outer.Map[P] = V;
    std::string LastCall;
    for (const Instruction &I : *B) {
      if (isa<PHINode>(I) || I.isTerminator())
        continue;
      if (isa<AllocaInst>(I)) {
        Outer.Map[&I] = {G.leaf("opaque", 64, int(Opaque.size()), true)};
        Opaque.push_back({"alloca", &I});
        continue;
      }
      if (auto *C = dyn_cast<CallInst>(&I);
          C && (classifyCall(*C, TLI).Code || isa<MemIntrinsic>(C) || memoryLibcall(*C, TLI) || vectorLoad(C->getIntrinsicID()))) {
        const Function *Callee = C->getCalledFunction();
        LastCall = Callee ? Callee->getName().str() : "<indirect>";
        OuterEffect X{"call", &I, Guard};
        X.Ord = Ord++;
        OuterEffects.push_back(X);
        SmallVector<unsigned, 2> W;
        if (!C->getType()->isVoidTy() && widths(C->getType(), W)) {
          Nodes N;
          for (unsigned Y : W) {
            N.push_back(G.leaf("opaque", Y, int(Opaque.size()), true));
            Opaque.push_back({"call", &I});
          }
          Outer.Map[&I] = N;
        }
        continue;
      }
      if (Outer.Map.count(&I))
        continue; // already evaluated by a slice
      if (!evalInst(I, Outer, Guard)) {
        FunctionFail = I.getOpcodeName();
        return false;
      }
    }
    const Instruction *T = B->getTerminator();
    if (auto *R = dyn_cast<ReturnInst>(T)) {
      End X{"return", Guard, {}, ""};
      if (R->getReturnValue() && !operand(R->getReturnValue(), Outer, X.N)) {
        FunctionFail = "return value";
        return false;
      }
      Ends.push_back(X);
    } else if (isa<UnreachableInst>(T)) {
      Ends.push_back({"unreachable", Guard, {}, LastCall});
    } else if (!terminator(B, Guard, Outer, Edges)) {
      FunctionFail = T->getOpcodeName();
      return false;
    }
    if (L)
      for (const BasicBlock *S : successors(B))
        if (S == L->getHeader())
          if (auto It = Edges.find({B, S}); It != Edges.end() && !is_contained(EnterConds, It->second))
            EnterConds.push_back(It->second);
  }
  if (L) {
    Enter = G.lor(EnterConds);
    for (LiveIn &X : LiveIns) { // definitions over the complete entry region
      Nodes N;
      X.Def = -1;
      if (X.PhiEntry) {
        SmallVector<std::pair<const BasicBlock *, int>, 4> In;
        for (const BasicBlock *P : predecessors(L->getHeader()))
          if (!L->contains(P))
            if (auto It = Edges.find({P, L->getHeader()}); It != Edges.end())
              In.push_back({P, It->second});
        if (!mergePhi(*cast<PHINode>(X.V), In, Outer, N))
          continue;
      } else if (!operand(X.V, Outer, N)) {
        continue;
      }
      X.Def = N[X.Comp];
    }
  }
  FunctionOk = true;
  return true;
}

} // namespace pare
