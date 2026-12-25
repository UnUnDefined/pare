// footprint.cpp - where accesses go, and what may overlap.

#include "contract_internal.h"

#include "llvm/Analysis/MemoryBuiltins.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"

namespace pare {

// The atom of a sum that plays the pointer: the object itself if it is there, else any pointer.
// The choice is a matter of presentation, the claim is about the whole sum.
int Extractor::pointerOf(const Linear &X, const Value *Object) {
  int Any = -1;
  for (auto &[A, C] : X.C) {
    if (!C.isOne() || !Pointers.contains(A) || (L && !G[A].Inv))
      continue;
    if (G[A].Op == "livein" && LiveIns[size_t(G[A].Aux)].V == Object)
      return A;
    if (Any < 0)
      Any = A;
  }
  return Any;
}

// Address = Base + Start + Stride * iteration, read off the address term itself.
bool Extractor::linearRange(Stream &S, bool Expand) {
  Linear X;
  if (!linear(S.Addr, X, -1, Expand))
    return false;
  int Base = pointerOf(X, S.Object);
  if (Base < 0)
    return false;
  S.Base = Base;
  S.Kind = X.Step.isZero() ? "invariant" : "affine";
  S.Stride = G.cst(X.Step);
  X.C.erase(Base);
  X.Step = APInt(64, 0);
  S.Start = linearNode(X);
  S.Source = "term_linear";
  return true;
}

// Can N be the sum of Base and Offset as far as this contract tells? What a nested loop or a called function
// hands back is unknown here, even where LLVM knows how two such values belong together.
bool Extractor::follows(int N, int Base, int Offset) const {
  auto Given = [&](SmallVector<int, 16> Work) {
    DenseSet<int> Seen, Leaves;
    while (!Work.empty()) {
      int X = Work.pop_back_val();
      if (!Seen.insert(X).second)
        continue;
      if (G[X].Op == "call_out")
        Leaves.insert(X);
      Work.append(G[X].A.begin(), G[X].A.end());
    }
    return Leaves;
  };
  DenseSet<int> Known = Given({Base, Offset});
  return all_of(Given({N}), [&](int X) { return Known.contains(X); });
}

void Extractor::footprint(Stream &S, bool Load, bool InnerCopy, int Guard) {
  // A load from a table whose contents are fixed: the whole table bounds it.
  if (Load && S.Bytes && S.Global >= 0 && Globals[size_t(S.Global)]->Immutable && S.ObjectOffset >= 0) {
    S.Kind = "lut";
    S.Source = "initializer";
    S.RangeHi = Globals[size_t(S.Global)]->Size;
    return;
  }
  Now = Guard;
  if (L && linearRange(S, false))
    return;
  if (L && !InnerCopy && S.Ptr) {
    const SCEV *P = SE->getSCEV(const_cast<Value *>(S.Ptr));
    const SCEV *BaseS = SE->getPointerBase(P);
    auto *U = dyn_cast<SCEVUnknown>(BaseS);
    if (U && !varies(U->getValue())) {
      const SCEV *Off = SE->removePointerBase(P);
      auto *AR = dyn_cast<SCEVAddRecExpr>(Off);
      const SCEV *Start = nullptr, *Step = nullptr;
      if (AR && AR->getLoop() == L && AR->isAffine()) {
        Start = AR->getStart();
        Step = AR->getStepRecurrence(*SE);
      } else if (SE->isLoopInvariant(Off, L)) {
        Start = Off;
        Step = SE->getZero(Off->getType());
      }
      int B = scevNode(BaseS);
      if (Start && B >= 0 && SE->isAvailableAtLoopEntry(Start, L)) {
        int A = scevNode(Start), T = scevNode(Step);
        if (A >= 0 && T >= 0) {
          S.Base = B;
          S.Start = S.PtrOffset ? G.mk("add", 64, {A, G.cst(64, S.PtrOffset)}) : A;
          S.Stride = T;
          S.Kind = Step->isZero() ? "invariant" : "affine";
          S.Source = "scev";
          if (sink().Text)
            raw_string_ostream(S.Text) << *P;
          return;
        }
      }
      if (B >= 0 && !Start && S.Bytes) {
        ConstantRange R = SE->getUnsignedRange(Off);
        if (!R.isFullSet() && R.getUnsignedMax().ult(uint64_t(1) << 32)) {
          S.Kind = "bounded_range";
          S.Source = "scev_range";
          S.Base = B;
          S.RangeLo = R.getUnsignedMin().getZExtValue() + S.PtrOffset;
          S.RangeHi = R.getUnsignedMax().getZExtValue() + S.PtrOffset + S.Bytes;
          return;
        }
      }
    }
  }
  if (linearRange(S, L != nullptr))
    return;
  // Any access outside a stack slot or global variable is undefined behaviour in the source.
  if (S.Bytes && S.Object && (isa<AllocaInst>(S.Object) || isa<GlobalVariable>(S.Object))) {
    uint64_t Size = 0;
    if (getObjectSize(S.Object, Size, DL, &TLI) && Size) {
      S.Kind = "bounded_object";
      S.Source = "object_size";
      S.RangeHi = Size;
      return;
    }
  }
  // From here on the address follows no formula in the iteration number.
  Linear X;
  if (linear(S.Addr, X, -1, false, /*Any=*/true) && (bounded(S, X, Guard) || cursor(S, X)))
    return;
  Nodes Obj;
  if (S.Object && S.ObjectOffset >= 0 && operand(S.Object, Body, Obj) && Obj.size() == 1 && follows(S.Addr, Obj[0], S.ObjectOffset)) {
    S.Kind = "in_object";
    S.Source = "provenance";
    S.Base = Obj[0];
    S.Start = S.ObjectOffset;
  }
}

// Address = Base + Start + Scale * Index with Index < Bound, from a test the access is guarded by
// (a slice bounds check), or from the width of the index. In a loop, all but Index is invariant.
bool Extractor::bounded(Stream &S, const Linear &A, int Guard) {
  SmallVector<int, 4> Var;
  for (auto &[N, C] : A.C)
    if (!G[N].Inv && !(Pointers.contains(N) && C.isOne()))
      Var.push_back(N);
  if (Var.empty())
    return false;
  auto Try = [&](int Index, int Bound, bool Inclusive, const char *Source) {
    Linear X;
    if (G[Index].W != 64 || !linear(Index, X, -1, false, true))
      return false;
    int Pivot = -1;
    for (int V : Var)
      if (X.C.count(V))
        Pivot = V;
    if (Pivot < 0)
      return false;
    APInt M, Rem;
    APInt::udivrem(A.C.at(Pivot), X.C.at(Pivot), M, Rem);
    if (!Rem.isZero() || M.isZero() || M.ugt(1u << 20))
      return false;
    Linear Rest = A;
    Rest.add(X, -M);
    if (!Rest.Step.isZero() || (L && any_of(Rest.C, [&](auto &Y) { return !G[Y.first].Inv; })))
      return false;
    int Base = pointerOf(Rest, S.Object);
    if (Base < 0)
      return false;
    Rest.C.erase(Base);
    if (!L && !Rest.C.empty())
      return false;
    S.Kind = "bounded_symbolic";
    S.Source = Source;
    S.Base = Base;
    S.Start = linearNode(Rest);
    S.Index = Index;
    S.Scale = M.getZExtValue();
    S.Bound = Bound;
    S.Inclusive = Inclusive;
    return true;
  };
  SmallVector<int, 8> Known{Guard};
  Known.append(EntryConds.begin(), EntryConds.end());
  for (int C : conjuncts(Known)) {
    bool Neg = G[C].Op == "not";
    const Node Y = G[Neg ? G[C].A[0] : C];
    if (Y.Op != "ult")
      continue;
    int Index = Y.A[Neg ? 1 : 0], Bound = Y.A[Neg ? 0 : 1]; // x < n, or not n < x
    if (G[Index].Inv || (L && !G[Bound].Inv))
      continue;
    if (G[Index].W < 64) { // the address uses the widened index
      int Wide = -1;
      for (int V : Var)
        if (G[V].Op == "zext" && G[V].A[0] == Index)
          Wide = V;
      if (Wide < 0)
        continue;
      Index = Wide;
      Bound = G.mk("zext", 64, {Bound});
    }
    if (Try(Index, Bound, Neg, "guard"))
      return true;
  }
  if (Var.size() == 1)
    if (APInt T = top(Var[0]); T.ult(uint64_t(1) << 32))
      return Try(Var[0], G.cst(T + 1), false, "width");
  return false;
}

// Address = Base + Start + Scale * p where the loop only ever moves p up, by at most Advance a
// turn. How far it gets in total is not known.
bool Extractor::cursor(Stream &S, const Linear &A) {
  int P = -1;
  for (auto &[N, C] : A.C)
    if (!G[N].Inv) {
      if (P >= 0 || G[N].Op != "phi" || C.ugt(1u << 20))
        return false;
      P = N;
    }
  APInt Most(64, 0);
  if (P < 0 || !A.Step.isZero() || G[P].W != 64 || !advance(Phis[size_t(G[P].Aux)].Next, P, Most) || Most.ugt(1u << 30))
    return false;
  Linear Rest = A;
  S.Scale = A.C.at(P).getZExtValue();
  Rest.C.erase(P);
  int Base = pointerOf(Rest, S.Object);
  if (Base >= 0)
    Rest.C.erase(Base);
  S.Kind = "monotonic_cursor";
  S.Source = "step";
  S.Base = Base;
  S.Start = linearNode(Rest);
  S.Cursor = G[P].Aux;
  S.Advance = Most.getZExtValue();
  return true;
}

// N = P + d with 0 <= d <= Most on every path?
bool Extractor::advance(int N, int P, APInt &Most, unsigned Depth) {
  DenseMap<std::pair<int, unsigned>, std::pair<bool, APInt>> Known; // a choice of a choice of ...: both sides go on with the same one
  auto Of = [&](auto &&Self, int N, APInt &Most, unsigned Depth) -> bool {
    auto Next = [&](int M, APInt &R) {
      if (auto It = Known.find({M, Depth + 1}); It != Known.end()) {
        R = It->second.second;
        return It->second.first;
      }
      const bool Ok = Self(Self, M, R, Depth + 1);
      Known.insert_or_assign({M, Depth + 1}, std::make_pair(Ok, R));
      return Ok;
    };
    if (G[N].Op == "ite" && Depth < 16) {
      int X = G[N].A[1], Y = G[N].A[2];
      APInt A(64, 0), B(64, 0);
      if (!Next(X, A) || !Next(Y, B))
        return false;
      Most = APIntOps::umax(A, B);
      return true;
    }
    Linear X;
    if (!linear(N, X, P, false, true) || !X.Step.isZero())
      return false;
    if (X.C.size() == 1 && X.C.begin()->second.isOne() && G[X.C.begin()->first].Op == "ite" && Depth < 16) {
      if (!Next(X.C.begin()->first, Most))
        return false;
      Most += X.K;
      return X.K.ult(1u << 30);
    }
    auto It = X.C.find(P);
    if (It == X.C.end() || !It->second.isOne())
      return false;
    Most = X.K;
    for (auto &[A, C] : X.C) {
      if (Most.ugt(1u << 30))
        return false;
      if (A == P)
        continue;
      APInt T = top(A);
      if (C.ugt(1u << 20) || T.ugt(1u << 30))
        return false;
      Most += C * T;
    }
    return Most.ule(1u << 30);
  };
  return Of(Of, N, Most, Depth);
}

void Extractor::ranges() {
  int Max = Btc >= 0 ? Btc : SymMax;
  for (Effect &E : Effects) {
    if (!E.Bytes || E.Base < 0 || E.Start < 0 || E.Stride < 0)
      continue;
    int First = G.mk("add", 64, {E.Base, E.Start});
    if (StringRef(E.Kind) == "invariant") {
      E.Lo = First;
      E.Hi = G.mk("add", 64, {First, G.cst(64, E.Bytes)});
    } else if (Max >= 0 && G.isConst(E.Stride) && G[Max].W <= 64) {
      int Span = G.mk("mul", 64, {E.Stride, resize(Max, 64)});
      int Last = G.mk("add", 64, {First, Span});
      bool Down = G[E.Stride].V.isNegative();
      E.Lo = Down ? Last : First;
      E.Hi = G.mk("add", 64, {Down ? First : Last, G.cst(64, E.Bytes)});
    }
  }
}

// Aliasing is decided between underlying objects that do not change during the region, with no
// metadata attached. Per-iteration !noalias / !alias.scope facts therefore cannot enter.
bool Extractor::dependences() {
  AAResults &AA = AM.getResult<AAManager>(F);
  MapVector<const Value *, SmallVector<int, 4>> Stores, All;
  DenseMap<const Value *, bool> Scoped;
  auto Note = [&](MapVector<const Value *, SmallVector<int, 4>> &To, const Value *Obj, size_t I) {
    if (auto &V = To[Obj]; V.empty() || V.back() != int(I))
      V.push_back(int(I));
    Scoped[Obj] |= Effects[I].ScopedNoAlias;
  };
  for (size_t I = 0; I < Effects.size(); ++I) {
    const Effect &E = Effects[I];
    if (E.Call >= 0) {
      for (const Value *V : Calls[size_t(E.Call)].Reads)
        Note(All, V, I);
      for (const Value *V : Calls[size_t(E.Call)].Writes) {
        Note(All, V, I);
        Note(Stores, V, I);
      }
      continue;
    }
    if (StringRef(E.Kind) == "lut")
      continue;
    Note(All, E.Object, I);
    if (E.Store)
      Note(Stores, E.Object, I);
    if (E.Two)
      Note(All, E.Source2.Object, I);
  }
  if (Stores.size() * All.size() > MaxPairs) {
    reject("too_large", "dependence pairs");
    return false;
  }
  for (auto &[A, EA] : Stores)
    for (auto &[B, EB] : All) {
      Dep D{A, B, "may_alias", EA, EB, Scoped[A] || Scoped[B]};
      if (A && A == B)
        D.Relation = "same_object";
      else if (A && B && (foreign(A) || foreign(B))) { // a stack slot newer than all that came from outside
        if (isa<Argument, GlobalVariable, AllocaInst>(A) && isa<Argument, GlobalVariable, AllocaInst>(B))
          D.Relation = "no_alias";
      } else if (A && B &&
                 AA.alias(MemoryLocation::getBeforeOrAfter(A), MemoryLocation::getBeforeOrAfter(B)) == AliasResult::NoAlias)
        D.Relation = "no_alias";
      Deps.push_back(std::move(D));
    }
  return true;
}

} // namespace pare
