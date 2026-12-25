// terms.cpp - terms: a hash-consed DAG of fixed-width bit-vector operations, undefined values in it, and constant tables.

#include "contract_internal.h"

namespace pare {

// OR of path conditions. Only sound boolean identities; keeps join guards of diamonds small.
int Graph::lor(SmallVector<int, 4> L) {
  // What stands in front of I is settled: neither true nor false, and nothing behind it goes together with it. After every change the first pair
  // that goes together is taken, but it is looked for among the new pairs only: a block may have thousands of predecessors.
  for (size_t I = 0; I < L.size();) {
    if (isTrue(L[I]))
      return L[I];
    if (isFalse(L[I]) && L.size() > 1) {
      L.erase(L.begin() + I);
      continue;
    }
    int M = -1;
    size_t J = I + 1;
    while (J < L.size() && (M = merge(L[I], L[J])) < 0)
      ++J;
    if (M < 0) {
      ++I;
      continue;
    }
    L[I] = M;
    L.erase(L.begin() + J);
    for (size_t K = 0; K < I;) {
      if (M = merge(L[K], L[I]); M < 0) {
        ++K;
        continue;
      }
      L[K] = M;
      L.erase(L.begin() + I);
      I = K, K = 0;
    }
  }
  if (L.empty())
    return fls();
  int R = L[0];
  for (size_t I = 1; I < L.size(); ++I) {
    int X = L[I];
    if (!(*this)[R].Undef && !(*this)[X].Undef)
      R = mk("or", 1, {R, X});
    else
      R = (*this)[R].Undef && !(*this)[X].Undef ? ite(X, tru(), R) : ite(R, tru(), X);
  }
  return R;
}

int Graph::land(int A, int B) {
  if (isFalse(A) || isFalse(B))
    return fls();
  if (isTrue(A) || A == B)
    return B;
  if (isTrue(B))
    return A;
  if (!(*this)[A].Undef && !(*this)[B].Undef)
    return mk("and", 1, {A, B});
  return (*this)[A].Undef && !(*this)[B].Undef ? ite(B, A, fls()) : ite(A, B, fls());
}

int Graph::path(int N, unsigned &Budget) {
  const Node X = (*this)[N];
  if (X.W != 1 || !X.Loose || X.A.empty() || !Budget)
    return N;
  --Budget;
  if (X.Op == "not")
    return lnot(path(X.A[0], Budget));
  int P, Q;
  if (both(N, P, Q)) {
    P = path(P, Budget);
    return isFalse(P) ? P : land(P, path(Q, Budget));
  }
  if (either(N, P, Q)) {
    P = path(P, Budget);
    return isTrue(P) ? P : lor({P, path(Q, Budget)});
  }
  if (X.Op == "ite" && !(X.Flags & Poisons)) {
    P = path(X.A[0], Budget);
    if (isConst(P))
      return path(isTrue(P) ? X.A[1] : X.A[2], Budget);
    return choose(P, path(X.A[1], Budget), path(X.A[2], Budget));
  }
  return N;
}

int Graph::merge(int A, int B) {
  if (A == B)
    return A;
  if (complement(A, B))
    return tru();
  int A0 = -1, A1 = -1, B0 = -1, B1 = -1;
  const bool AndA = both(A, A0, A1), AndB = both(B, B0, B1);
  if (AndB && (B0 == A || B1 == A)) // absorption
    return A;
  if (AndA && (A0 == B || A1 == B))
    return B;
  if (AndA && AndB) {
    if (A0 == B0 && complement(A1, B1))
      return A0;
    if (A1 == B1 && complement(A0, B0))
      return A1;
  }
  return -1;
}

bool Graph::broken(OpName Op, unsigned W, ArrayRef<int> A, unsigned Flags) const {
  if (!(Flags & Poisons) || !all_of(A, [&](int I) { return isConst(I); }))
    return false;
  const APInt &X = (*this)[A[0]].V;
  if (A.size() == 1) {
    if (Op == "zext")
      return (Flags & NNeg) && X.isNegative();
    return Op == "trunc" && (((Flags & NUW) && X.getActiveBits() > W) || ((Flags & NSW) && X.getSignificantBits() > W));
  }
  if (A.size() != 2)
    return false;
  const APInt &Y = (*this)[A[1]].V;
  auto Wraps = [&](auto Unsigned, auto Signed) {
    bool U = false, S = false;
    (void)(X.*Unsigned)(Y, U);
    (void)(X.*Signed)(Y, S);
    return ((Flags & NUW) && U) || ((Flags & NSW) && S);
  };
  using Over = APInt (APInt::*)(const APInt &, bool &) const;
  if (Op == "add")
    return Wraps(Over(&APInt::uadd_ov), Over(&APInt::sadd_ov));
  if (Op == "sub")
    return Wraps(Over(&APInt::usub_ov), Over(&APInt::ssub_ov));
  if (Op == "mul")
    return Wraps(Over(&APInt::umul_ov), Over(&APInt::smul_ov));
  if (Op == "shl")
    return Y.uge(W) || Wraps(Over(&APInt::ushl_ov), Over(&APInt::sshl_ov));
  if (Op == "lshr" || Op == "ashr")
    return Y.uge(W) || ((Flags & Exact) && X.countr_zero() < Y.getZExtValue());
  if (Op == "udiv" || Op == "sdiv")
    return (Flags & Exact) && !Y.isZero() && !(Op == "udiv" ? X.urem(Y) : X.srem(Y)).isZero();
  if (Op == "or")
    return (Flags & Disjoint) && X.intersects(Y);
  if (Op == "gep") { // a number is the address of no object, and moving it by nothing is fine
    bool U;
    (void)X.uadd_ov(Y, U);
    return !Y.isZero() && ((Flags & InBounds) || ((Flags & NUW) && U) || ((Flags & NSW) && U != Y.isNegative()));
  }
  return (Flags & SameSign) && X.isNegative() != Y.isNegative(); // comparisons
}

// The simplest term that says the same. A value that is undef or poison is no number, so whatever can make it one must not get lost: `and` is
// poison if either side is, also next to a false one, and a `select` is where its condition is. What has flags is only worked out if they hold.
int Graph::fold(OpName Op, unsigned W, ArrayRef<int> A, unsigned Flags) {
  auto Loose = [&](int I) { return (*this)[I].Loose; };
  if (Op == "ite") {
    if (isTrue(A[0]))
      return A[1];
    if (isFalse(A[0]))
      return A[2];
    if (A[1] == A[2] && !Loose(A[0]))
      return A[1];
    if (!Loose(A[0]) && !(Flags & Poisons)) // the same question twice has the same answer
      for (unsigned I = 1; I < 3; ++I)
        if (const Node &X = (*this)[A[I]]; X.Op == "ite" && X.A[0] == A[0])
          return I == 1 ? ite(A[0], X.A[1], A[2], Flags) : ite(A[0], A[1], X.A[2], Flags);
    if (W == 1 && !(Flags & Poisons)) {
      int C = A[0], X = A[1], Y = A[2];
      if (isTrue(X) && isFalse(Y))
        return C;
      if (isFalse(X) && isTrue(Y))
        return lnot(C);
      if ((*this)[C].Undef || (*this)[X].Undef || (*this)[Y].Undef)
        return -1; // an arm that is not taken does not count here, and it does below `and` and `or`
      if (isTrue(X))
        return mk("or", 1, {C, Y});
      if (isFalse(X))
        return mk("and", 1, {lnot(C), Y});
      if (isTrue(Y))
        return mk("or", 1, {lnot(C), X});
      if (isFalse(Y))
        return mk("and", 1, {C, X});
    }
    return -1;
  }
  if (Op == "not") {
    if (isConst(A[0]))
      return cst(~(*this)[A[0]].V);
    return (*this)[A[0]].Op == "not" ? (*this)[A[0]].A[0] : -1;
  }
  if (A.size() == 1) {
    if (Op == "trunc" && !(Flags & NSW) && (*this)[A[0]].Op == "zext" && !((*this)[A[0]].Flags & NNeg) && (*this)[(*this)[A[0]].A[0]].W == W)
      return (*this)[A[0]].A[0];
    if (!isConst(A[0]))
      return ((Op == "zext" || Op == "sext" || Op == "trunc") && (*this)[A[0]].W == W) ? A[0] : -1;
    if (broken(Op, W, A, Flags))
      return -1;
    const APInt V = (*this)[A[0]].V;
    if (Op == "zext")
      return cst(V.zext(W));
    if (Op == "sext")
      return cst(V.sext(W));
    if (Op == "trunc")
      return cst(V.trunc(W));
    return Op == "freeze" ? A[0] : -1;
  }
  if (A.size() != 2)
    return -1;
  // Comparisons have one spelling: eq, ult, slt and their negations.
  int P = A[0], Q = A[1];
  if (Op == "ne")
    return lnot(mk("eq", 1, {P, Q}, Flags));
  if (Op == "ugt" || Op == "sgt")
    return mk(Op == "ugt" ? OpName("ult") : OpName("slt"), 1, {Q, P}, Flags);
  if (Op == "uge" || Op == "sge")
    return lnot(mk(Op == "uge" ? OpName("ult") : OpName("slt"), 1, {P, Q}, Flags));
  if (Op == "ule" || Op == "sle")
    return lnot(mk(Op == "ule" ? OpName("ult") : OpName("slt"), 1, {Q, P}, Flags));
  bool C0 = isConst(A[0]), C1 = isConst(A[1]);
  if (C0 && C1) {
    if (broken(Op, W, A, Flags))
      return -1;
    const APInt X = (*this)[A[0]].V, Y = (*this)[A[1]].V;
    auto B = [&](bool R) { return cst(1, R); };
    if (Op == "add" || Op == "gep")
      return cst(X + Y);
    if (Op == "sub")
      return cst(X - Y);
    if (Op == "mul")
      return cst(X * Y);
    if (Op == "and")
      return cst(X & Y);
    if (Op == "or")
      return cst(X | Y);
    if (Op == "xor")
      return cst(X ^ Y);
    if (Op == "shl" && Y.ult(W))
      return cst(X.shl(Y));
    if (Op == "lshr" && Y.ult(W))
      return cst(X.lshr(Y));
    if (Op == "ashr" && Y.ult(W))
      return cst(X.ashr(Y));
    if (Op == "eq")
      return B(X == Y);
    if (Op == "ult")
      return B(X.ult(Y));
    if (Op == "slt")
      return B(X.slt(Y));
    return -1;
  }
  if (Op == "eq" && !(Flags & Poisons) && !Loose(Q) && (*this)[P].Op == "ite" && ((*this)[P].A[1] == Q || (*this)[P].A[2] == Q)) {
    int C = (*this)[P].A[0], X = (*this)[P].A[1], Y = (*this)[P].A[2]; // which of two pointers is it
    return X == Q ? ite(C, tru(), mk("eq", 1, {Y, Q})) : ite(C, mk("eq", 1, {X, Q}), tru());
  }
  if (Op == "eq" && !(Flags & Poisons) && C1 && (*this)[P].Op == "ite") {
    int C = (*this)[P].A[0], X = (*this)[P].A[1], Y = (*this)[P].A[2];
    if (isConst(X) || isConst(Y)) { // a null check on an Option decides which arm was taken
      int E = mk("eq", 1, {X, Q}), N = mk("eq", 1, {Y, Q});
      return ite(C, E, N);
    }
  }
  if (W == 1 && (Op == "and" || Op == "or" || Op == "xor")) {
    int K = C0 ? A[0] : C1 ? A[1] : -1, O = C0 ? A[1] : A[0];
    if (K >= 0) {
      bool One = (*this)[K].V.isOne();
      if (Op == "xor")
        return One ? mk("not", 1, {O}) : O;
      if (One == (Op == "and"))
        return O;
      return Loose(O) || (Flags & Poisons) ? -1 : K;
    }
    if (A[0] == A[1] && Op != "xor" && !(Flags & Poisons))
      return A[0];
  }
  if (C1 && (*this)[A[1]].V.isZero() && !Flags &&
      (Op == "add" || Op == "sub" || Op == "or" || Op == "xor" || Op == "shl" || Op == "lshr" || Op == "ashr"))
    return A[0];
  if (C1 && (*this)[A[1]].V.isZero() && Op == "gep") // whatever the flags: a step of nothing wraps nowhere, and is in bounds of anything
    return A[0];
  return -1;
}

int Extractor::pack(ArrayRef<int> A) {
  unsigned W = G[A[0]].W, Total = W * unsigned(A.size());
  if (A.size() == 1)
    return A[0];
  if (auto It = PartOf.find(A[0]); It != PartOf.end() && It->second.Index == 0 && G[It->second.Whole].W == Total) {
    bool Same = true;
    for (unsigned I = 0; I < A.size() && Same; ++I) {
      auto J = PartOf.find(A[I]);
      Same = J != PartOf.end() && J->second.Whole == It->second.Whole && J->second.W == W && J->second.Index == I;
    }
    if (Same)
      return It->second.Whole;
  }
  int R = -1;
  for (unsigned I = 0; I < A.size(); ++I) {
    int X = G.mk("zext", Total, {A[I]});
    if (I)
      X = G.mk("shl", Total, {X, G.cst(Total, I * W)});
    R = R < 0 ? X : G.mk("or", Total, {R, X}, Disjoint);
  }
  PackOf[R] = {W, Nodes(A.begin(), A.end())};
  return R;
}

Nodes Extractor::unpack(int N, unsigned W) {
  unsigned Total = G[N].W, Count = Total / W;
  if (Count == 1)
    return {N};
  Nodes Out;
  if (auto It = PackOf.find(N); It != PackOf.end()) {
    auto [Have, Lanes] = It->second;
    if (W % Have == 0) {
      for (unsigned I = 0; I < Count; ++I)
        Out.push_back(pack(ArrayRef<int>(Lanes).slice(I * (W / Have), W / Have)));
      return Out;
    }
    if (Have % W == 0) {
      for (int X : Lanes)
        Out.append(unpack(X, W));
      return Out;
    }
  }
  for (unsigned I = 0; I < Count; ++I) {
    int X = I ? G.mk("lshr", Total, {N, G.cst(Total, I * W)}) : N;
    Out.push_back(G.mk("trunc", W, {X}));
    if (!G.isConst(Out.back()))
      PartOf.try_emplace(Out.back(), Part{N, W, I});
  }
  return Out;
}

const char *Extractor::typeReason(Type *T) {
  if (T->isVectorTy())
    return "vector_op";
  if (T->isFloatingPointTy())
    return "float_op";
  if (T->isIntegerTy())
    return "wide_int";
  if (T->isPointerTy())
    return "address_space";
  return "aggregate_value";
}

int Extractor::global(const GlobalValue *GV) {
  for (size_t I = 0; I < Globals.size(); ++I)
    if (Globals[I]->G == GV)
      return int(I);
  Globals.push_back(&Common.of(GV, DL));
  return int(Globals.size()) - 1;
}

int Extractor::undefined(unsigned W, bool Turning) {
  return G.leaf("undef", W, Undefs++, !(Turning && L && !Entering));
}

int Extractor::resize(int A, unsigned W) {
  unsigned From = G[A].W;
  return From == W ? A : G.mk(From > W ? "trunc" : "zext", W, {A});
}

// Largest unsigned value of a term, read off its shape. The checker can derive every step again.
APInt Extractor::top(int N, unsigned Depth) {
  const Node X = G[N];
  APInt All = APInt::getMaxValue(X.W);
  if (Depth > 12)
    return All;
  OpName Op = X.Op;
  auto T = [&](unsigned I) { return top(X.A[I], Depth + 1); };
  if (Op == "const")
    return X.V;
  if (Op == "zext")
    return T(0).zext(X.W);
  if (Op == "freeze")
    return T(0);
  if (Op == "trunc")
    return T(0).getActiveBits() <= X.W ? T(0).trunc(X.W) : All;
  if (Op == "ite")
    return APIntOps::umax(T(1), T(2));
  if (Op == "umin" || (Op == "and" && X.W > 1))
    return APIntOps::umin(T(0), T(1));
  if (Op == "umax")
    return APIntOps::umax(T(0), T(1));
  if (Op == "or" || Op == "xor")
    return APInt::getLowBitsSet(X.W, std::max(T(0).getActiveBits(), T(1).getActiveBits()));
  if (Op == "ctpop" || Op == "ctlz" || Op == "cttz")
    return X.W > 8 ? APInt(X.W, X.W) : All;
  if (Op == "add") {
    bool Over;
    APInt R = T(0).uadd_ov(T(1), Over);
    return Over ? All : R;
  }
  if (X.A.size() == 2 && G.isConst(X.A[1])) {
    APInt C = G[X.A[1]].V;
    bool Over;
    if (Op == "lshr" && C.ult(X.W))
      return T(0).lshr(C);
    if (Op == "urem" && !C.isZero())
      return APIntOps::umin(T(0), C - 1);
    if (Op == "udiv" && !C.isZero())
      return T(0).udiv(C);
    if ((Op == "mul" || Op == "shl") && (Op == "mul" || C.ult(X.W))) {
      APInt R = T(0).umul_ov(Op == "mul" ? C : APInt(X.W, 1).shl(C), Over);
      return Over ? All : R;
    }
  }
  if (Op == "livein") {
    if (auto R = rangeOf(LiveIns[size_t(X.Aux)].V); R && R->getBitWidth() == X.W)
      return R->getUnsignedMax();
    if (int D = definition(X.Aux); D >= 0 && D != N)
      return top(D, Depth + 1);
  }
  return All;
}

// The literals of a conjunction, looking through and / not-or, and through what `land` and `lor` make of them.
SmallVector<int, 8> Extractor::conjuncts(ArrayRef<int> True) {
  SmallVector<int, 8> Work(True.begin(), True.end()), Out;
  SmallDenseSet<int, 16> Seen;
  while (!Work.empty()) {
    int C = Work.pop_back_val();
    if (C < 0 || G.isConst(C) || !Seen.insert(C).second)
      continue;
    int X = G[C].Op == "not" ? G[C].A[0] : -1, P, Q;
    if (G.both(C, P, Q)) {
      Work.append({P, Q});
    } else if (X >= 0 && G.either(X, P, Q)) {
      Work.push_back(G.lnot(P));
      Work.push_back(G.lnot(Q));
    } else {
      Out.push_back(C);
    }
  }
  return Out;
}

// Rewrite N under the assumption that every condition in True holds.
// Narrow: only what decides about undefined values matters, numbers without one in them stay as they are.
int Extractor::assuming(int N, ArrayRef<int> True, bool Narrow) {
  ++Round;
  int T = G.tru(), Fa = G.fls();
  for (int C : conjuncts(True)) {
    replace(C, T);
    if (G[C].Op == "not")
      replace(G[C].A[0], Fa);
  }
  unsigned Budget = 512;
  return rebuild(N, Budget, Narrow);
}

int Extractor::rebuild(int N, unsigned &Budget, bool Narrow) {
  if (size_t(N) < Replaced.size() && Replaced[size_t(N)].first == Round)
    return Replaced[size_t(N)].second;
  if (G[N].A.empty() || !Budget || (Narrow && G[N].W > 1 && !mentionsUndef(N)))
    return N;
  --Budget;
  SmallVector<int, 3> A(G[N].A.begin(), G[N].A.end());
  bool Changed = false;
  for (int &X : A) {
    int Y = rebuild(X, Budget, Narrow);
    Changed |= Y != X;
    X = Y;
  }
  int R = Changed ? G.mk(G[N].Op, G[N].W, A, G[N].Flags, G[N].Aux) : N;
  replace(N, R);
  return R;
}

// N without the undefined values that nobody can see: what counts only under a condition is simplified under it. That is the arm of an `ite`,
// and nothing else: `and` and `or` are undefined where one side is, whatever the other one says.
// The result is N wherever all of True hold. Only for terms with an undefined value in them, others stay as they are.
int Extractor::defined(int N, ArrayRef<int> True) {
  unsigned Budget = 64;
  return definedUnder(N, True, Budget);
}

// True is what is new: N holds nothing any more that earlier conditions could simplify.
int Extractor::definedUnder(int N, ArrayRef<int> True, unsigned &Budget) {
  if (!True.empty() && N >= 0 && mentionsUndef(N) && !isUndef(N))
    N = assuming(N, True, true);
  if (N < 0 || !mentionsUndef(N) || G[N].A.empty() || !Budget)
    return N;
  --Budget;
  const Node X = G[N];
  OpName Op = X.Op;
  auto Under = [&](int M, int C) { return definedUnder(M, C, Budget); };
  SmallVector<int, 3> A(X.A.begin(), X.A.end());
  A[0] = definedUnder(A[0], {}, Budget);
  if (Op == "ite") {
    A[1] = Under(A[1], A[0]);
    A[2] = Under(A[2], G.lnot(A[0]));
  } else {
    for (size_t I = 1; I < A.size(); ++I)
      A[I] = definedUnder(A[I], {}, Budget);
  }
  return G.mk(X.Op, X.W, A, X.Flags, X.Aux);
}

void Extractor::definedEffects() {
  for (Effect &E : Effects) {
    E.Guard = defined(E.Guard);
    if (E.Store || E.Op == StringRef("mem_find"))
      E.Val = defined(E.Val, {E.Guard});
    E.Len = defined(E.Len, {E.Guard});
    if (E.Call >= 0) {
      for (int &X : Calls[size_t(E.Call)].Args)
        X = defined(X, {E.Guard});
      for (int &X : Calls[size_t(E.Call)].Conds)
        X = defined(X);
    }
  }
  for (ExitEdge &X : Exits)
    X.Cond = defined(X.Cond);
  for (auto &[N, Guard] : Assumes) {
    Guard = defined(Guard);
    N = defined(N, {Guard});
  }
}

void Extractor::undefinedUses() {
  SmallVector<int, 256> Work{Backedge};
  auto Address = [&](const Stream &S) { Work.append({S.Addr, S.Base, S.Start, S.Stride, S.Index, S.Bound}); };
  for (const Effect &E : Effects) {
    Address(E);
    Address(E.Source2);
    Work.append({E.Guard, E.Val, E.Len});
  }
  for (const LoopCall &C : Calls) {
    Work.append(C.Args.begin(), C.Args.end());
    Work.append(C.Conds.begin(), C.Conds.end());
  }
  for (const ExitEdge &X : Exits)
    Work.push_back(X.Cond);
  for (const Phi &P : Phis)
    Work.append({P.Next, P.Start, P.Step});
  for (const Counted &C : CountedExits)
    Work.append({C.Count, C.Requires});
  if (none_of(Work, [&](int X) { return X >= 0 && mentionsUndef(X); }))
    return;
  UndefDecides = true;
  if (!sink().Undef)
    reject("undef_value", "");
}

// Is an undefined value part of anything the contract says about the region?
bool Extractor::hasUndef() {
  if (UndefDecides)
    return true;
  auto Any = [&](ArrayRef<int> V) { return any_of(V, [&](int N) { return N >= 0 && mentionsUndef(N); }); };
  auto Given = [&](const ExitEdge &X) {
    for (size_t I = 0; I < X.Values.size(); ++I)
      if (!is_contained(X.Absent, int(I)) && mentionsUndef(X.Values[I]))
        return true;
    return false;
  };
  return any_of(Phis, [&](const Phi &P) { return Any({P.Init}); }) || any_of(Exits, Given) ||
         any_of(ExitValues, [&](const ExitValue &X) { return Any(X.N); }) || any_of(DirectOuts, [&](auto &X) { return Any(X.second); }) ||
         any_of(LiveIns, [&](const LiveIn &X) { return Any({X.Def}); }) ||
         (FunctionOk && (Any({Enter}) || any_of(Ends, [&](const End &X) { return Any({X.Guard}) || Any(X.N); }) ||
                         any_of(OuterEffects, [&](const OuterEffect &X) { return Any({X.Guard, X.Addr, X.Val}); })));
}

// Literals that hold whenever N does; of a disjunction, those that both sides share.
SmallVector<int, 8> Extractor::implied(int N, unsigned Depth) {
  using List = SmallVector<int, 8>;
  DenseMap<std::pair<int, unsigned>, List> Known; // six levels of ten `or` each, two sides of each: 20^6 ways to a few terms
  auto Of = [&](auto &&Self, int N, unsigned Depth) -> List {
    if (auto It = Known.find({N, Depth}); It != Known.end())
      return It->second;
    List Out;
    for (int C : conjuncts({N})) {
      int A, B;
      if (!G.either(C, A, B) || Depth >= 6) {
        Out.push_back(C);
        continue;
      }
      List P = Self(Self, A, Depth + 1), Q = Self(Self, B, Depth + 1);
      for (int X : P)
        if (is_contained(Q, X))
          Out.push_back(X);
    }
    Known[{N, Depth}] = Out;
    return Out;
  };
  return Of(Of, N, Depth);
}

// How many low bits of N are zero for certain.
unsigned Extractor::lowZeros(int N, unsigned Depth) {
  const Node X = G[N]; // a copy, definition() may add terms
  if (G.isConst(N))
    return X.V.countr_zero();
  OpName Op = X.Op;
  if (Op == "livein" && Depth <= 12) {
    int D = definition(X.Aux);
    return D < 0 || D == N ? 0 : lowZeros(D, Depth + 1);
  }
  if (Depth > 12 || X.A.empty())
    return 0;
  auto Of = [&](unsigned I) { return lowZeros(X.A[I], Depth + 1); };
  if (Op == "and")
    return std::max(Of(0), Of(1));
  if (Op == "add" || Op == "sub" || Op == "gep" || Op == "or" || Op == "xor" || Op == "umin" || Op == "umax")
    return std::min(Of(0), Of(1));
  if (Op == "ite")
    return std::min(Of(1), Of(2));
  if (Op == "mul")
    return std::min(X.W, Of(0) + Of(1));
  if (Op == "shl" && G.isConst(X.A[1]))
    return unsigned(std::min<uint64_t>(X.W, Of(0) + G[X.A[1]].V.getLimitedValue(X.W)));
  if (Op == "zext" || Op == "sext" || Op == "trunc")
    return std::min(Of(0), X.W);
  return 0;
}

unsigned wrapFlags(const Value &V) {
  auto *O = dyn_cast<OverflowingBinaryOperator>(&V);
  return O ? (O->hasNoUnsignedWrap() ? NUW : 0u) | (O->hasNoSignedWrap() ? NSW : 0u) : 0u;
}

unsigned fastMath(const Value &V) {
  auto *Op = dyn_cast<FPMathOperator>(&V);
  if (!Op)
    return 0;
  FastMathFlags F = Op->getFastMathFlags();
  return (F.noNaNs() ? NNaN : 0u) | (F.noInfs() ? NInf : 0u) | (F.noSignedZeros() ? NSZ : 0u) | (F.allowReciprocal() ? ARcp : 0u) |
         (F.allowContract() ? Contract : 0u) | (F.approxFunc() ? AFn : 0u) | (F.allowReassoc() ? Reassoc : 0u);
}

} // namespace pare
