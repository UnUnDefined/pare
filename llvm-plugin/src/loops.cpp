// loops.cpp - one turn of a loop, nested loops, SCEV and affine forms, trip counts.

#include "contract_internal.h"

#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/IR/Dominators.h"

namespace pare {

SmallVector<const Value *, 4> pointees(const Value *Ptr, function_ref<bool(const Value *)> Enough); // callgraph.cpp

// For loops with others inside them. One alone has at most MaxInnerTrip turns of MaxInstructions, and one that makes terms ends at MaxNodes, but one whose
// terms all fold goes on for as long as it has turns.
constexpr uint64_t MaxNested = 1u << 16;

// A loop inside the region: run it if it is short and its trip count is fixed, else refer to its
// own contract.
bool Extractor::innerLoop(Loop *Y) {
  bool Small = true;
  uint64_t Work = 0; // instructions to go through. Five loops of 60 turns inside each other are 60^5 times the innermost one
  DenseMap<const Loop *, uint64_t> Runs;
  for (Loop *S : Y->getLoopsInPreorder()) { // the outer ones first
    unsigned T = SE->getSmallConstantTripCount(S);
    Small &= T && T <= MaxInnerTrip;
    if (!Small)
      break;
    const uint64_t Times = Runs[S] = std::min<uint64_t>((S == Y ? 1 : Runs.lookup(S->getParentLoop())) * T, MaxNested + 1);
    for (const BasicBlock *B : S->blocks())
      if (LI.getLoopFor(B) == S)
        Work += Times * B->size();
  }
  Small &= Y->isInnermost() || Work <= MaxNested;
  if (Small) {
    Checkpoint C = save();
    if (inlineInner(Y))
      return true;
    restore(std::move(C));
  }
  return callChild(Y);
}

// One execution of an inner loop stands for whatever its contract says. Its results are fresh
// unknowns, one exit is taken, and memory it may write is unknown afterwards. That is all the
// parent claims; the child's own claims are checked on the child.
bool Extractor::callChild(Loop *Y) {
  const BasicBlock *H = Y->getHeader();
  auto It = Children.find(Y);
  if (It == Children.end() || !It->second.Complete) {
    reject("incomplete_child_loop", It == Children.end() ? "" : Twine(It->second.Id), &H->front());
    return false;
  }
  const ChildInfo &Info = It->second;
  SmallVector<std::pair<const BasicBlock *, int>, 4> In;
  int Guard;
  if (!incoming(H, L, Y, In, Guard))
    return false;
  // The objects of this region that a pointer of Y can point into. Y may move it, and so may this region from one turn to the next: what counts is
  // where it started. A value that is another one in each turn of either is no object, and one that nobody can follow is anything.
  auto Fixed = [&](const Value *V) {
    auto *I = dyn_cast<Instruction>(V);
    return !varies(V) && !foreign(V) && !(I && Y->contains(I));
  };
  auto Objects = [&](const Value *Ptr) -> SmallVector<const Value *, 4> {
    if (!Ptr)
      return {nullptr};
    if (!L && !Seg) { // a whole function: its caller knows nothing but arguments and globals, so name those if it is certain which
      auto Named = [](const Value *V) { return isa<Argument, GlobalValue, AllocaInst>(V); };
      if (SmallVector<const Value *, 4> From = pointees(Ptr, Named); !From.empty() && all_of(From, [&](const Value *V) { return Named(V) && !foreign(V); }))
        return From;
    }
    if (const Value *Obj = stable(Ptr); Obj && (Fixed(Obj) || isa<AllocaInst>(Obj)))
      return {Obj};
    SmallVector<const Value *, 4> From = pointees(Ptr, [&](const Value *V) { return isa<PHINode, SelectInst>(V) && Fixed(V); });
    if (From.empty() || !all_of(From, Fixed))
      return {nullptr};
    return From;
  };
  LoopCall Call;
  Call.Child = &Info;
  for (const LiveIn &X : Info.Ins) {
    Nodes N;
    if (X.PhiEntry ? !mergePhi(*cast<PHINode>(X.V), In, Body, N) : !operand(X.V, Body, N))
      return false;
    Call.Args.push_back(N[X.Comp]);
  }
  bool Dead = G.isFalse(Guard);
  if (!Dead) {
    Effect E = effect(H->front(), "loop_call", Guard);
    E.InnerCopy = true;
    E.Kind = "child";
    E.Call = int(Calls.size());
    for (const ChildInfo::Access &A : Info.Memory)
      for (const Value *Obj : Objects(A.Ptr)) {
        if (A.Reads && !is_contained(Call.Reads, Obj))
          Call.Reads.push_back(Obj);
        if (A.Writes && !is_contained(Call.Writes, Obj))
          Call.Writes.push_back(Obj);
      }
    E.Store = !Call.Writes.empty();
    Effects.push_back(std::move(E));
  }
  // Exactly one exit is taken: the first whose selector is set, else the last one.
  SmallVector<Loop::Edge, 4> Leaving;
  Y->getExitEdges(Leaving);
  for (auto &Ed : Leaving)
    EdgeCond[{Ed.first, Ed.second}] = G.fls();
  int Rest = Guard;
  for (size_t K = 0; K < Info.Exits.size(); ++K) {
    ExitEdge X = Info.Exits[K];
    int Taken = Rest;
    if (K + 1 < Info.Exits.size() && !Dead) {
      int Sel = G.leaf("call_exit", 1, CallLeaves++, false);
      Call.Selectors.push_back(Sel);
      Taken = G.land(Rest, Sel);
      Rest = G.land(Rest, G.lnot(Sel));
    }
    Call.Conds.push_back(Taken);
    if (!X.Thrown)
      EdgeCond[{X.From, X.To}] = Taken;
    if ((X.Thrown || leaves(X.To)) && !Dead) {
      X.Cond = Taken;
      X.Ord = Ord++;
      Exits.push_back(std::move(X));
    }
  }
  for (auto &[I, Theirs] : Info.Outs) {
    Nodes N;
    for (int X : Theirs) {
      SmallVector<unsigned, 2> W;
      widths(I->getType(), W);
      unsigned Bits = W[N.size()];
      N.push_back(Dead ? G.cst(Bits, 0) : G.leaf("call_out", Bits, CallLeaves++, false));
      if (!Dead)
        Call.Outs.push_back({N.back(), X});
    }
    if (I->getType()->isPointerTy())
      Pointers.insert(N[0]);
    Body.Map[I] = N;
  }
  for (const BasicBlock *B : Y->blocks())
    for (const Instruction &I : *B)
      account(&I, "child");
  if (!Dead)
    Calls.push_back(std::move(Call));
  return true;
}

// Inline an inner loop by running it. Its trip count is not taken from SCEV: iteration stops when
// the back-edge condition folds to false, and any earlier possible exit is a rejection.
bool Extractor::inlineInner(Loop *Y) {
  const BasicBlock *H = Y->getHeader();
  SmallVector<std::pair<const BasicBlock *, int>, 4> In;
  int Guard;
  if (!incoming(H, L, Y, In, Guard) || !setPhis(H, In, "inner_phi"))
    return false;
  SmallVector<BasicBlock *, 2> Latches;
  Y->getLoopLatches(Latches);
  SmallVector<Loop::Edge, 4> Leaving;
  Y->getExitEdges(Leaving);
  for (unsigned Trip = 1;; ++Trip) {
    if (!evalIteration(Y, Guard))
      return false;
    In.clear();
    SmallVector<int, 4> Conds;
    for (BasicBlock *B : Latches) {
      In.push_back({B, EdgeCond.lookup({B, H})});
      Conds.push_back(In.back().second);
    }
    int Again = G.lor(Conds);
    if (G.isFalse(Again)) {
      Inlined.push_back({H, Trip});
      return true;
    }
    for (auto &Ed : Leaving)
      if (!G.isFalse(EdgeCond.lookup({Ed.first, Ed.second}))) {
        reject("nested_loop", "inner trip count depends on data");
        return false;
      }
    if (Trip >= MaxInnerTrip) {
      reject("nested_loop", "inner trip count over limit");
      return false;
    }
    if (!setPhis(H, In, "inner_phi"))
      return false;
    Guard = Again;
  }
}

int Extractor::scevNode(const SCEV *S) {
  auto It = ScevMemo.find(S);
  if (It != ScevMemo.end())
    return It->second;
  int R = scevNodeImpl(S);
  ScevMemo[S] = R;
  return R;
}

int Extractor::scevNodeImpl(const SCEV *S) {
  if (G.full() || isa<SCEVCouldNotCompute>(S))
    return -1;
  Type *T = S->getType();
  unsigned W = T->isPointerTy() ? 64 : T->getIntegerBitWidth();
  if (W > 128)
    return -1;
  auto Chain = [&](OpName Op) {
    int R = -1;
    for (const SCEV *O : S->operands()) {
      int X = scevNode(O);
      if (X < 0)
        return -1;
      R = R < 0 ? X : G.mk(Op, W, {R, X});
    }
    return R;
  };
  switch (S->getSCEVType()) {
  case scConstant: return G.cst(cast<SCEVConstant>(S)->getAPInt());
  case scTruncate:
  case scZeroExtend:
  case scSignExtend: {
    int X = scevNode(cast<SCEVCastExpr>(S)->getOperand());
    return X < 0 ? -1
                 : G.mk(S->getSCEVType() == scTruncate     ? "trunc"
                        : S->getSCEVType() == scZeroExtend ? "zext"
                                                           : "sext",
                        W, {X});
  }
  case scPtrToAddr:
  case scPtrToInt: {
    int X = scevNode(cast<SCEVCastExpr>(S)->getOperand());
    return X < 0 ? -1 : resize(X, W);
  }
  case scAddExpr: return Chain("add");
  case scMulExpr: return Chain("mul");
  case scUMaxExpr: return Chain("umax");
  case scSMaxExpr: return Chain("smax");
  case scUMinExpr:
  case scSequentialUMinExpr: return Chain("umin");
  case scSMinExpr: return Chain("smin");
  case scUDivExpr: return Chain("udiv");
  case scAddRecExpr: {
    auto *AR = cast<SCEVAddRecExpr>(S);
    if (AR->getLoop() != L || !AR->isAffine())
      return -1;
    int A = scevNode(AR->getStart()), B = scevNode(AR->getStepRecurrence(*SE));
    return A < 0 || B < 0 ? -1 : G.mk("add", W, {A, G.mk("mul", W, {B, iter(W)})});
  }
  case scUnknown: {
    const Value *V = cast<SCEVUnknown>(S)->getValue();
    Nodes N;
    if (varies(V))
      return -1;
    if (auto *C = dyn_cast<Constant>(V)) {
      Env Quiet{false};
      return constant(C, Quiet, N) && N.size() == 1 ? N[0] : -1;
    }
    SmallVector<unsigned, 2> Ws;
    if (!widths(V->getType(), Ws) || Ws.size() != 1)
      return -1;
    return liveIn(V, N) ? N[0] : -1;
  }
  default:
    return -1;
  }
}

bool Extractor::flagsHold(int N) {
  SmallVector<int, 8> Have;
  for (auto &[X, When] : Facts) {
    if (X != N)
      continue;
    if (G.isTrue(When) || When == Now)
      return true;
    if (Now < 0)
      continue;
    if (Have.empty())
      Have = conjuncts({Now});
    if (all_of(conjuncts({When}), [&](int C) { return is_contained(Have, C); }))
      return true;
  }
  return false;
}

// Self: a phi that may appear as an atom of its own. Expand: replace live-ins by definitions.
// Any: values that change during the loop may be atoms too.
bool Extractor::linear(int N, Linear &Out, int Self, bool Expand, bool Any, unsigned Depth) {
  // Sums of sums of the same values have 2^60 ways to the leaves. After a while what was found for a term at a depth is kept until the question is
  // answered. Most questions are over before that.
  unsigned Steps = 0;
  DenseMap<std::pair<int, unsigned>, std::pair<bool, Linear>> Known;
  auto Of = [&](auto &&Next, int N, Linear &Out, unsigned Depth) -> bool {
    const Node X = G[N]; // a copy, terms are added below
    Out = Linear(X.W);
    if (X.W > 64 || X.W < 8 || Depth > 64)
      return false;
    OpName Op = X.Op;
    APInt One(X.W, 1);
    auto Sub = [&](int M, Linear &R) {
      const bool Keep = ++Steps > 256;
      if (Keep)
        if (auto It = Known.find({M, Depth + 1}); It != Known.end()) {
          R = It->second.second;
          return It->second.first;
        }
      const bool Ok = Next(Next, M, R, Depth + 1);
      if (Keep)
        Known.insert_or_assign({M, Depth + 1}, std::make_pair(Ok, R));
      return Ok;
    };
    if (Op == "const") {
      Out.K = X.V;
      return true;
    }
    if (Op == "iter" || (Op == "trunc" && G[X.A[0]].Op == "iter")) {
      Out.Step = One;
      return true;
    }
    if (Op == "add" || Op == "gep" || Op == "sub" || (Op == "or" && (X.Flags & Disjoint))) {
      Linear A, B;
      if (!Sub(X.A[0], A) || !Sub(X.A[1], B))
        return false;
      Out.add(A, One);
      Out.add(B, Op == "sub" ? -One : One);
      return true;
    }
    if ((Op == "mul" || Op == "shl") && G.isConst(X.A[1])) {
      APInt M = G[X.A[1]].V;
      if (Op == "shl" && M.uge(X.W))
        return false;
      Linear A;
      if (!Sub(X.A[0], A))
        return false;
      Out.add(A, Op == "shl" ? One.shl(M) : M);
      return true;
    }
    if (Op == "trunc" && G[X.A[0]].W <= 64) { // truncation distributes over sums
      Linear A;
      if (Sub(X.A[0], A)) {
        Out.K = A.K.trunc(X.W);
        Out.Step = A.Step.trunc(X.W);
        for (auto &[Atom, C] : A.C) {
          Linear T(X.W);
          T.C.insert_or_assign(G.mk("trunc", X.W, {Atom}), One);
          Out.add(T, C.trunc(X.W));
        }
        return true;
      }
    }
    if ((Op == "zext" || Op == "sext") && X.W == 64) { // widening does only where nothing wraps
      const Node Y = G[X.A[0]];
      unsigned Need = Op == "zext" ? NUW : NSW;
      auto Wide = [&](int M) { return G.mk(X.Op, 64, {M}); };
      auto Ext = [&](const APInt &V) { return Op == "zext" ? V.zext(64) : V.sext(64); };
      if ((Y.Op == "add" && (Y.Flags & Need) && flagsHold(X.A[0])) ||
          (Y.Op == "or" && Op == "zext" && (Y.Flags & Disjoint) && flagsHold(X.A[0]))) {
        Linear A, B;
        if (!Sub(Wide(Y.A[0]), A) || !Sub(Wide(Y.A[1]), B))
          return false;
        Out.add(A, One);
        Out.add(B, One);
        return true;
      }
      if (Y.Op == "mul" && G.isConst(Y.A[1]) && (Y.Flags & Need) && flagsHold(X.A[0])) {
        Linear A;
        if (!Sub(Wide(Y.A[0]), A))
          return false;
        Out.add(A, Ext(G[Y.A[1]].V));
        return true;
      }
      if (Y.Op == "phi" && X.A[0] != Self && !CountedExits.empty()) {
        const Phi P = Phis[size_t(Y.Aux)];
        Linear A;
        if (P.Step >= 0 && G.isConst(P.Step) && (Op == "zext" ? P.NUW : P.NSW) && Sub(Wide(P.Start), A)) {
          Out.add(A, One);
          Out.Step += Ext(G[P.Step].V);
          return true;
        }
      }
    }
    if (Op == "phi" && N != Self) {
      const Phi P = Phis[size_t(X.Aux)];
      Linear A;
      if (P.Step >= 0 && G.isConst(P.Step) && Sub(P.Start, A)) {
        Out.add(A, One);
        Out.Step += G[P.Step].V;
        return true;
      }
      if (!Any)
        return false;
    }
    if (Op == "livein" && Expand) {
      int D = definition(X.Aux);
      if (D >= 0) {
        D = assuming(D, EntryConds);
        if (D != N)
          return Sub(D, Out);
      }
    }
    if (N != Self && !X.Inv && !Any)
      return false;
    Out.C.insert_or_assign(N, One);
    return true;
  };
  return Of(Of, N, Out, Depth);
}

void Extractor::affinePhis() {
  for (Phi &P : Phis) {
    Type *T = P.P->getType();
    if (!SE->isSCEVable(T))
      continue;
    const SCEV *S = SE->getSCEV(const_cast<PHINode *>(P.P));
    auto *AR = dyn_cast<SCEVAddRecExpr>(S);
    if (!AR || AR->getLoop() != L || !AR->isAffine() || !SE->isAvailableAtLoopEntry(AR->getStart(), L))
      continue;
    int A = scevNode(AR->getStart()), B = scevNode(AR->getStepRecurrence(*SE));
    if (A >= 0 && B >= 0) {
      // SCEV may know the start under another name, e.g. through a phi outside. What the phi holds on
      // entry is the start by definition.
      P.Start = P.Init;
      P.Step = B;
      P.Source = "scev";
      P.NUW = AR->hasNoUnsignedWrap();
      P.NSW = AR->hasNoSignedWrap();
    }
  }
  // SCEV cannot see through induction variables that saturate on the last iteration (common at
  // -Copt-level=1). Their step is affine on every path that takes the back edge.
  for (bool Changed = true; Changed;) {
    Changed = false;
    for (Phi &P : Phis) {
      if (P.Step >= 0 || G[P.Node].W > 64 || G[P.Node].W < 8)
        continue;
      int Next = P.Next;
      Linear N, I;
      if (linear(Next, N, P.Node, false)) {
        auto Self = N.C.find(P.Node);
        if (Self != N.C.end() && Self->second.isOne() && N.C.size() == 1 && N.Step.isZero()) {
          P.Start = P.Init;
          P.Step = G.cst(N.K);
          P.Source = "term_induction";
          Changed = true;
          continue;
        }
        if (Self != N.C.end())
          continue;
        // next(K) = a + K*s is the value at K+1, so the phi is affine if init = a - s.
        Linear NX;
        if (linear(Next, NX, -1, true) && linear(P.Init, I, -1, true)) {
          Linear Want = NX;
          Want.K -= NX.Step;
          Want.Step = APInt(NX.W, 0);
          if (Want == I) {
            P.Start = P.Init;
            P.Step = G.cst(NX.Step);
            P.Source = "term_induction";
            Changed = true;
          }
        }
      } else if (saturating(P)) {
        Changed = true;
      }
    }
  }
}

// next = p + (c ? s : 0), where c is "not at the end yet" for a second counter that the back edge
// also tests: assume p = init + K*s and check that c then says the same as a back-edge condition.
bool Extractor::saturating(Phi &P) {
  int Cond = -1;
  SmallVector<int, 8> Work{P.Next};
  for (unsigned Steps = 0; !Work.empty() && Steps < 64 && Cond < 0; ++Steps) {
    int X = Work.pop_back_val();
    OpName Op = G[X].Op;
    if (Op == "ite" || (Op == "zext" && G[G[X].A[0]].W == 1))
      Cond = G[X].A[0];
    else
      Work.append(G[X].A.begin(), G[X].A.end());
  }
  Linear N, D, E;
  if (Cond < 0 || !linear(assuming(P.Next, {Backedge, Cond}), N, P.Node, false))
    return false;
  auto Self = N.C.find(P.Node);
  if (Self == N.C.end() || !Self->second.isOne() || N.C.size() != 1 || !N.Step.isZero())
    return false;
  Phi Old = P;
  P.Start = assuming(P.Init, EntryConds);
  P.Step = G.cst(N.K);
  P.Source = "term_induction";
  if (unequal(Cond, D)) {
    for (int X : conjuncts({Backedge}))
      if (unequal(X, E) && (D == E || D == E.negated()))
        return true;
  }
  P = Old;
  return false;
}

// X says A != B; Out = A - B over live-in definitions.
bool Extractor::unequal(int X, Linear &Out) {
  if (G[X].Op != "not" || G[G[X].A[0]].Op != "eq")
    return false;
  X = G[X].A[0];
  Linear A, B;
  int P = G[X].A[0], Q = G[X].A[1];
  if (!linear(P, A, -1, true) || !linear(Q, B, -1, true))
    return false;
  Out = Linear(A.W);
  Out.add(A, APInt(A.W, 1));
  Out.add(B, APInt::getAllOnes(A.W));
  return true;
}

int Extractor::linearNode(const Linear &X) {
  int R = -1;
  for (auto &[A, C] : X.C) {
    int T = C.isOne() ? A : G.mk("mul", X.W, {A, G.cst(C)});
    R = R < 0 ? T : G.mk("add", X.W, {R, T});
  }
  int K = G.cst(X.K);
  return R < 0 ? K : X.K.isZero() ? R : G.mk("add", X.W, {R, K});
}

void Extractor::entryConditions() {
  DominatorTree &DT = AM.getResult<DominatorTreeAnalysis>(F);
  auto *N = DT.getNode(L->getHeader());
  for (unsigned Steps = 0; N && N->getIDom() && Steps < 16 && EntryConds.size() < 12; ++Steps) {
    N = N->getIDom();
    auto *Br = dyn_cast<CondBrInst>(N->getBlock()->getTerminator());
    if (!Br || Br->getSuccessor(0) == Br->getSuccessor(1))
      continue;
    for (unsigned S = 0; S < 2; ++S)
      if (DT.dominates(BasicBlockEdge(N->getBlock(), Br->getSuccessor(S)), L->getHeader())) {
        Nodes C;
        if (varies(Br->getCondition()))
          continue;
        Env Quiet{false};
        bool Ok = isa<Constant>(Br->getCondition()) ? constant(cast<Constant>(Br->getCondition()), Quiet, C)
                                                    : outerOperand(Br->getCondition(), C);
        if (Ok && C.size() == 1)
          EntryConds.push_back(S ? G.lnot(C[0]) : C[0]);
      }
  }
}

bool Extractor::runLoop() {
  if (L->hasNoExitBlocks()) {
    reject("no_exit", "");
    return false;
  }
  UsesInner |= !L->isInnermost();
  SE = &AM.getResult<ScalarEvolutionAnalysis>(F);
  const BasicBlock *H = L->getHeader();
  const BasicBlock *Entry = L->getLoopPredecessor();
  for (const PHINode &P : H->phis()) {
    SmallVector<unsigned, 2> W;
    if (!widths(P.getType(), W)) {
      reject(typeReason(P.getType()), "phi", &P);
      return false;
    }
    Nodes Init, N;
    Entering = true;
    bool Known = Entry ? operand(P.getIncomingValueForBlock(Entry), Body, Init) : liveIn(&P, Init, true);
    Entering = false;
    if (!Known)
      return false;
    for (unsigned C = 0; C < W.size(); ++C) {
      Phi X{&P, C};
      X.Node = G.leaf("phi", W[C], int(Phis.size()), false);
      X.Init = Init[C];
      N.push_back(X.Node);
      Phis.push_back(X);
    }
    if (P.getType()->isPointerTy())
      Pointers.insert(N[0]);
    account(&P, "phi", N);
    Body.Map[&P] = N;
  }
  if (!evalIteration(L, G.tru()))
    return false;
  if (Exits.empty()) {
    reject("no_exit", "");
    return false;
  }

  SmallVector<BasicBlock *, 2> Latches;
  L->getLoopLatches(Latches);
  SmallVector<std::pair<const BasicBlock *, int>, 4> Back;
  SmallVector<int, 4> Conds;
  for (BasicBlock *X : Latches) {
    if (Skip.contains(X))
      continue;
    Back.push_back({X, EdgeCond.lookup({X, H})});
    Conds.push_back(Back.back().second);
  }
  if (!fallback())
    return false;
  if (Back.empty()) {
    reject("no_fast_path", "");
    return false;
  }
  Backedge = defined(G.lor(Conds));
  if (!Skip.empty() && G.isFalse(Backedge)) {
    reject("no_fast_path", "");
    return false;
  }
  for (size_t I = 0; I < Phis.size();) {
    const PHINode *P = Phis[I].P;
    Nodes N;
    if (!mergePhi(*P, Back, Body, N))
      return false;
    for (int X : N)
      Phis[I++].Next = defined(assuming(X, {Backedge}), {Backedge});
    if (!sink().Undef && mentionsUndef(Phis[I - 1].Next)) { // sooner than undefinedUses, which would find it too
      reject("undef_value", "");
      return false;
    }
  }
  entryConditions();
  poisonFacts();
  affinePhis();
  trip();
  return true;
}

// A number K such that X, which every further turn needs, is false in iteration K. All sums are
// modulo 2^W, so the cases below say when nothing wraps around on the way: `i < n; i += 2` has no
// such K for n near 2^W. -1 if there is no safe formula. check_self proves each one again.
int Extractor::countFrom(int X, bool &Exact, int &Requires) {
  Exact = true;
  Requires = -1;
  bool Neg = G[X].Op == "not";
  const Node Y = G[Neg ? G[X].A[0] : X];
  OpName Op = Y.Op;
  if (Y.A.size() != 2 || G[Y.A[0]].W > 64 || G[Y.A[0]].W < 8)
    return -1;
  unsigned W = G[Y.A[0]].W;
  APInt One(W, 1);
  int Zero = G.cst(W, 0);
  if (Op == "eq" && Neg) { // d + K*s != 0
    int Distance = -1;
    bool Up = false;
    APInt Stride(W, 0);
    for (bool Expand : {false, true}) {
      Linear D, B;
      if (!linear(Y.A[0], D, -1, Expand) || !linear(Y.A[1], B, -1, Expand))
        return -1;
      D.add(B, APInt::getAllOnes(W));
      APInt S = D.Step, M = S.abs();
      if (M.isZero() || M.isNegative())
        return -1;
      D.Step = APInt(W, 0);
      if (!S.isNegative())
        D = D.negated();
      if (!Expand) {
        Distance = linearNode(D);
        Stride = M;
        Up = !S.isNegative();
      }
      bool Whole = D.K.srem(M).isZero();
      D.K = D.K.sdiv(M);
      for (auto &[A, C] : D.C) {
        Whole &= C.srem(M).isZero();
        C = C.sdiv(M);
      }
      if (Whole) {
        Exact = M.isOne(); // else d + K*s may be 0 modulo 2^W before that
        return linearNode(D);
      }
    }
    // `p != end; p += 8` with nothing known about end - p. If that is no multiple of 8 the pointer
    // runs past the end until it wraps around, which is undefined. LLVM uses that silently; here it
    // is a condition that the contract states.
    if (Distance < 0 || Stride.isOne() || (Up && G.isConst(Y.A[1]) && G[Y.A[1]].V.isZero()))
      return -1; // the last case is a pointer compared with null
    bool Shift = Stride.isPowerOf2();
    if (!Shift || lowZeros(Distance) < Stride.logBase2())
      Requires = G.mk("eq", 1, {Shift ? G.mk("and", W, {Distance, G.cst(Stride - 1)}) : G.mk("urem", W, {Distance, G.cst(Stride)}), Zero});
    return Shift ? G.mk("lshr", W, {Distance, G.cst(W, Stride.logBase2())}) : G.mk("udiv", W, {Distance, G.cst(Stride)});
  }
  bool Signed = Op == "slt";
  if (Op != "ult" && !Signed)
    return -1;
  const char *Max = Signed ? "smax" : "umax";
  int P = Y.A[0], Q = Y.A[1];
  bool Right = G[P].Inv; // which side moves
  int B = Right ? P : Q;
  Linear A;
  if (!G[B].Inv || !linear(Right ? Q : P, A, -1, false) || A.Step.isZero())
    return -1;
  APInt S = A.Step, M = S.abs();
  bool Up = !S.isNegative();
  A.Step = APInt(W, 0);
  int Start = linearNode(A);
  auto Turns = [&](int D) { // ceil(D / M)
    if (M.isOne())
      return D;
    int Less = G.mk("sub", W, {D, G.cst(One)});
    return G.ite(G.mk("eq", 1, {D, Zero}), Zero, G.mk("add", W, {G.mk("udiv", W, {Less, G.cst(M)}), G.cst(One)}));
  };
  auto Past = [&](int From, int To) { // From passes To by one step: 0 if it already has
    int D = G.mk("sub", W, Up ? ArrayRef<int>({To, From}) : ArrayRef<int>({From, To}));
    int T = G.mk("add", W, {M.isOne() ? D : G.mk("udiv", W, {D, G.cst(M)}), G.cst(One)});
    return G.ite(Up ? G.mk("ult", 1, {To, From}) : G.mk("ult", 1, {From, To}), Zero, T);
  };
  if (!Right && !Neg && Up) { // x < B
    if (!M.isOne() && (Signed || top(B).ugt(-M)))
      return -1;
    return Turns(G.mk("sub", W, {G.mk(Max, W, {B, Start}), Start}));
  }
  if (Right && !Neg && !Up) { // x > B
    if (!M.isOne() && (Signed || !G.isConst(B) || G[B].V.ult(M - 1)))
      return -1;
    return Turns(G.mk("sub", W, {G.mk(Max, W, {Start, B}), B}));
  }
  if (Signed)
    return -1;
  if (!Right && Neg && !Up) { // x >= B
    if (!G.isConst(B) || G[B].V.ult(M))
      return -1;
    if (G[B].V == M) // the remaining-length test of chunks_exact(B)
      return G.mk("udiv", W, {Start, B});
    return Past(Start, B);
  }
  if (Right && Neg && Up) // x <= B
    return top(B).ugt(APInt::getMaxValue(W) - M) ? -1 : Past(Start, B);
  return -1;
}

bool Extractor::exactInScev(const BasicBlock *B) {
  const SCEV *S = SE->getExitCount(L, B, ScalarEvolution::Exact);
  return !isa<SCEVCouldNotCompute>(S);
}

void Extractor::trip() {
  // From the terms: each test that every further turn has to pass, and the exit it belongs to.
  SmallPtrSet<const BasicBlock *, 4> Done;
  SmallVector<Counted, 4> Found;
  // What holds where the loop is left, and the last exit that says so. There may be a thousand exits, each behind the tests of all others.
  std::optional<DenseMap<int, const ExitEdge *>> Says;
  for (int X : implied(Backedge)) {
    bool Exact;
    int Requires;
    int N = countFrom(X, Exact, Requires);
    if (N < 0)
      continue;
    int Leave = G.lnot(X);
    if (!Says) {
      Says.emplace();
      for (const ExitEdge &Y : Exits)
        if (!Y.Thrown)
          for (int C : conjuncts({Y.Cond}))
            if (LI.getLoopFor(Y.From) == L)
              (*Says)[C] = &Y;
    }
    if (const ExitEdge *E = Says->lookup(Leave))
      Found.push_back({E->From, N, Exact || exactInScev(E->From), "term", Requires});
    else
      Found.push_back({L->getHeader(), N, false, "term", Requires});
  }
  // One count per exit, and one that always holds before one that needs a condition.
  for (bool Always : {true, false})
    for (const Counted &C : Found)
      if ((C.Requires < 0) == Always && Done.insert(C.B).second)
        CountedExits.push_back(C);
  // The remaining exits as SCEV counts them.
  SmallVector<BasicBlock *, 4> Exiting;
  L->getExitingBlocks(Exiting);
  for (BasicBlock *B : Exiting) {
    if (LI.getLoopFor(B) != L || Done.contains(B) || Skip.contains(B))
      continue; // the exit of a loop inside this one, or no part of the fast path
    for (auto Kind : {ScalarEvolution::Exact, ScalarEvolution::SymbolicMaximum}) {
      const SCEV *S = SE->getExitCount(L, B, Kind);
      if (isa<SCEVCouldNotCompute>(S) || !SE->isAvailableAtLoopEntry(S, L))
        continue;
      if (Kind != ScalarEvolution::Exact && isa<SCEVConstant>(S))
        continue; // found by trying values out, no induction shows it
      if (int N = scevNode(S); N >= 0) {
        CountedExits.push_back({B, N, Kind == ScalarEvolution::Exact, "scev"});
        break;
      }
    }
  }
  if (CountedExits.empty())
    return; // transition_only: what one turn does is known, how many there are is not
  // The loop as a whole, in terms of the exits above and not of any further claim.
  unsigned W = 0;
  for (const Counted &C : CountedExits)
    if (C.Requires < 0) {
      W = std::max(W, G[C.Count].W);
      Bounded = true;
    }
  if (Bounded && W <= 64) {
    for (const Counted &C : CountedExits)
      if (C.Requires < 0)
        SymMax = SymMax < 0 ? resize(C.Count, W) : G.mk("umin", W, {SymMax, resize(C.Count, W)});
    if (Exits.size() == 1 && CountedExits[0].Exact)
      Btc = CountedExits[0].Count;
    if (APInt T = top(SymMax); !T.isAllOnes())
      ConstMax = toString(T, 10, false);
  }
  if (sink().Text)
    raw_string_ostream(BtcText) << *SE->getSymbolicMaxBackedgeTakenCount(L);
}

bool Extractor::liveOuts() {
  if (!L)
    return true;
  for (size_t I = 0; I < Exits.size(); ++I) {
    if (Exits[I].Thrown)
      continue; // nothing of this function is looked at any more
    for (const PHINode &P : Exits[I].To->phis()) {
      Nodes N;
      if (!operand(P.getIncomingValueForBlock(Exits[I].From), Body, N))
        return false;
      ExitValues.push_back({int(I), &P, N});
    }
  }
  for (const Instruction *I : Insts) {
    if (Skip.contains(I->getParent()))
      continue;
    bool Direct = false;
    for (const User *U : I->users()) {
      auto *J = dyn_cast<Instruction>(U);
      if (!J || (L->contains(J) && !Skip.contains(J->getParent()))) // what the fast path leaves to somebody else still needs it
        continue;
      auto *P = dyn_cast<PHINode>(J);
      if (P) {
        bool Edge = true;
        for (unsigned K = 0; K < P->getNumIncomingValues(); ++K)
          if (P->getIncomingValue(K) == I && !L->contains(P->getIncomingBlock(K)))
            Edge = false;
        if (Edge)
          continue;
      }
      Direct = true;
    }
    if (Direct)
      DirectOuts.push_back({I, Body.Map.lookup(I)});
  }
  return true;
}

ChildInfo Extractor::childInfo(std::string Id, bool Complete) {
  ChildInfo X;
  X.Id = std::move(Id);
  X.Complete = Complete;
  if (!Complete)
    return X;
  X.Ins = LiveIns;
  X.Bounded = Bounded && steady();
  X.Exits = Exits;
  for (const Instruction *I : Insts)
    if (any_of(I->users(), [&](const User *U) { return !L->contains(cast<Instruction>(U)); }))
      X.Outs.push_back({I, Body.Map.lookup(I)});
  for (const Effect &E : Effects) {
    if (E.Call >= 0) {
      const LoopCall &C = Calls[size_t(E.Call)];
      if (C.Child)
        append_range(X.Memory, C.Child->Memory);
      else
        touched(C, X.Memory);
      continue;
    }
    // One of several constant tables that a load picks from has no pointer of its own.
    X.Memory.push_back({!E.Ptr && StringRef(E.Kind) == "lut" ? E.Object : E.Ptr, !E.Store, E.Store});
    if (E.Two)
      X.Memory.push_back({E.Source2.Ptr, true, false});
  }
  return X;
}

} // namespace pare
