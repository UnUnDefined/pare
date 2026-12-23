// terms.cpp - terms: a hash-consed DAG of fixed-width bit-vector operations, undefined values in it, and constant tables.

#include "contract_internal.h"

namespace pare {

// OR of path conditions. Only sound boolean identities; keeps join guards of diamonds small.
int Graph::lor(SmallVector<int, 4> L) {
  for (bool Changed = true; Changed;) {
    Changed = false;
    for (size_t I = 0; I < L.size() && !Changed; ++I) {
      if (isTrue(L[I]))
        return L[I];
      if (isFalse(L[I]) && L.size() > 1) {
        L.erase(L.begin() + I);
        Changed = true;
        break;
      }
      for (size_t J = I + 1; J < L.size(); ++J)
        if (int M = merge(L[I], L[J]); M >= 0) {
          L[I] = M;
          L.erase(L.begin() + J);
          Changed = true;
          break;
        }
    }
  }
  if (L.empty())
    return fls();
  int R = L[0];
  for (size_t I = 1; I < L.size(); ++I)
    R = mk("or", 1, {R, L[I]});
  return R;
}

int Graph::merge(int A, int B) {
  if (A == B)
    return A;
  if (complement(A, B))
    return tru();
  auto IsAnd = [&](int X) { return StringRef((*this)[X].Op) == "and"; };
  for (int S = 0; S < 2; ++S, std::swap(A, B)) {
    if (IsAnd(B) && ((*this)[B].A[0] == A || (*this)[B].A[1] == A))
      return A; // absorption
  }
  if (IsAnd(A) && IsAnd(B)) {
    int A0 = (*this)[A].A[0], A1 = (*this)[A].A[1], B0 = (*this)[B].A[0], B1 = (*this)[B].A[1];
    if (A0 == B0 && complement(A1, B1))
      return A0;
    if (A1 == B1 && complement(A0, B0))
      return A1;
  }
  return -1;
}

int Graph::fold(StringRef Op, unsigned W, ArrayRef<int> A, unsigned Flags) {
  if (Op == "ite") {
    if (isTrue(A[0]))
      return A[1];
    if (isFalse(A[0]))
      return A[2];
    if (A[1] == A[2])
      return A[1];
    if (W == 1) {
      int C = A[0], X = A[1], Y = A[2];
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
    return StringRef((*this)[A[0]].Op) == "not" ? (*this)[A[0]].A[0] : -1;
  }
  if (A.size() == 1) {
    if (Op == "trunc" && StringRef((*this)[A[0]].Op) == "zext" && (*this)[(*this)[A[0]].A[0]].W == W)
      return (*this)[A[0]].A[0];
    if (!isConst(A[0]))
      return ((Op == "zext" || Op == "sext" || Op == "trunc") && (*this)[A[0]].W == W) ? A[0] : -1;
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
    return mk(Op == "ugt" ? "ult" : "slt", 1, {Q, P}, Flags);
  if (Op == "uge" || Op == "sge")
    return lnot(mk(Op == "uge" ? "ult" : "slt", 1, {P, Q}, Flags));
  if (Op == "ule" || Op == "sle")
    return lnot(mk(Op == "ule" ? "ult" : "slt", 1, {Q, P}, Flags));
  bool C0 = isConst(A[0]), C1 = isConst(A[1]);
  if (C0 && C1) {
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
  if (Op == "eq" && StringRef((*this)[P].Op) == "ite" && ((*this)[P].A[1] == Q || (*this)[P].A[2] == Q)) {
    int C = (*this)[P].A[0], X = (*this)[P].A[1], Y = (*this)[P].A[2]; // which of two pointers is it
    return X == Q ? ite(C, tru(), mk("eq", 1, {Y, Q})) : ite(C, mk("eq", 1, {X, Q}), tru());
  }
  if (Op == "eq" && C1 && StringRef((*this)[P].Op) == "ite") {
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
      if (Op == "and")
        return One ? O : K;
      if (Op == "or")
        return One ? K : O;
      return One ? mk("not", 1, {O}) : O;
    }
    if (A[0] == A[1] && Op != "xor")
      return A[0];
  }
  if (C1 && (*this)[A[1]].V.isZero() && !Flags &&
      (Op == "add" || Op == "sub" || Op == "or" || Op == "xor" || Op == "shl" || Op == "lshr" || Op == "ashr"))
    return A[0];
  if (C1 && (*this)[A[1]].V.isZero() && Op == "gep")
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
    if (Globals[I].G == GV)
      return int(I);
  GlobalInfo Info;
  Info.G = GV;
  Info.Interposable = GV->isInterposable();
  Info.ThreadLocal = GV->isThreadLocal();
  if (auto *V = dyn_cast<GlobalVariable>(GV)) {
    Info.Variable = true;
    Info.Constant = V->isConstant();
    Info.ExternInit = V->isExternallyInitialized();
    Info.Definitive = V->hasDefinitiveInitializer();
    if (V->getValueType()->isSized())
      Info.Size = DL.getTypeAllocSize(V->getValueType()).getFixedValue();
    Info.Immutable = Info.Constant && Info.Definitive && !Info.ExternInit && !Info.Interposable && !Info.ThreadLocal;
    if (Info.Immutable && Info.Size && Info.Size <= (1u << 20)) {
      std::string B(Info.Size, '\0');
      uint64_t Store = DL.getTypeStoreSize(V->getValueType()).getFixedValue();
      if (Store == Info.Size && constantBytes(V->getInitializer(), DL, B, 0, Info.Size)) {
        Info.HasBytes = true;
        Info.Bytes = std::move(B);
      }
    }
  }
  Globals.push_back(std::move(Info));
  return int(Globals.size()) - 1;
}

int Extractor::undefined(unsigned W, bool Turning) {
  return G.leaf("undef", W, Undefs++, !(Turning && L && !Entering));
}

bool Extractor::mentionsUndef(int N) {
  for (size_t I = UndefBelow.size(); I <= size_t(N); ++I)
    UndefBelow.push_back(isUndef(int(I)) || any_of(G[int(I)].A, [&](int A) { return UndefBelow[size_t(A)]; }));
  return UndefBelow[size_t(N)];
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
  StringRef Op = X.Op;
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

// The literals of a conjunction, looking through and / not-or.
SmallVector<int, 8> Extractor::conjuncts(ArrayRef<int> True) {
  SmallVector<int, 8> Work(True.begin(), True.end()), Out;
  DenseSet<int> Seen;
  while (!Work.empty()) {
    int C = Work.pop_back_val();
    if (C < 0 || G.isConst(C) || !Seen.insert(C).second)
      continue;
    int X = StringRef(G[C].Op) == "not" ? G[C].A[0] : -1;
    if (StringRef(G[C].Op) == "and") {
      Work.append(G[C].A.begin(), G[C].A.end());
    } else if (X >= 0 && StringRef(G[X].Op) == "or") {
      int P = G[X].A[0], Q = G[X].A[1];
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
  DenseMap<int, int> Known;
  int T = G.tru(), Fa = G.fls();
  for (int C : conjuncts(True)) {
    Known[C] = T;
    if (StringRef(G[C].Op) == "not")
      Known[G[C].A[0]] = Fa;
  }
  unsigned Budget = 512;
  return rebuild(N, Known, Budget, Narrow);
}

int Extractor::rebuild(int N, DenseMap<int, int> &Known, unsigned &Budget, bool Narrow) {
  auto It = Known.find(N);
  if (It != Known.end())
    return It->second;
  if (G[N].A.empty() || !Budget || (Narrow && G[N].W > 1 && !mentionsUndef(N)))
    return N;
  --Budget;
  SmallVector<int, 3> A(G[N].A.begin(), G[N].A.end());
  bool Changed = false;
  for (int &X : A) {
    int Y = rebuild(X, Known, Budget, Narrow);
    Changed |= Y != X;
    X = Y;
  }
  Node Old = G[N];
  int R = Changed ? G.mk(Old.Op, Old.W, A, Old.Flags, Old.Aux) : N;
  Known[N] = R;
  return R;
}

// N without the undefined values that nobody can see: what counts only under a condition is simplified under it.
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
  StringRef Op = X.Op;
  auto Under = [&](int M, int C) { return definedUnder(M, C, Budget); };
  SmallVector<int, 3> A(X.A.begin(), X.A.end());
  bool Junction = X.W == 1 && (Op == "and" || Op == "or");
  if (Junction && mentionsUndef(A[0]) && !mentionsUndef(A[1])) {
    A[0] = Under(A[0], Op == "and" ? A[1] : G.lnot(A[1]));
  } else {
    A[0] = definedUnder(A[0], {}, Budget);
    if (Op == "ite") {
      A[1] = Under(A[1], A[0]);
      A[2] = Under(A[2], G.lnot(A[0]));
    } else if (Junction) {
      A[1] = Under(A[1], Op == "and" ? A[0] : G.lnot(A[0]));
    } else {
      for (size_t I = 1; I < A.size(); ++I)
        A[I] = definedUnder(A[I], {}, Budget);
    }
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
}

void Extractor::undefinedUses() {
  SmallVector<int, 64> Work{Backedge};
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
  DenseSet<int> Seen;
  while (!Work.empty()) {
    int X = Work.pop_back_val();
    if (X < 0 || !Seen.insert(X).second)
      continue;
    if (isUndef(X)) {
      UndefDecides = true;
      if (!sink().Undef)
        reject("undef_value", "");
      return;
    }
    Work.append(G[X].A.begin(), G[X].A.end());
  }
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
  SmallVector<int, 8> Out;
  for (int C : conjuncts({N})) {
    if (StringRef(G[C].Op) != "or" || Depth >= 6) {
      Out.push_back(C);
      continue;
    }
    SmallVector<int, 8> P = implied(G[C].A[0], Depth + 1), Q = implied(G[C].A[1], Depth + 1);
    for (int X : P)
      if (is_contained(Q, X))
        Out.push_back(X);
  }
  return Out;
}

// How many low bits of N are zero for certain.
unsigned Extractor::lowZeros(int N, unsigned Depth) {
  const Node X = G[N]; // a copy, definition() may add terms
  if (G.isConst(N))
    return X.V.countr_zero();
  StringRef Op = X.Op;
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

unsigned fastMath(const Value &V) {
  auto *Op = dyn_cast<FPMathOperator>(&V);
  if (!Op)
    return 0;
  FastMathFlags F = Op->getFastMathFlags();
  return (F.noNaNs() ? NNaN : 0u) | (F.noInfs() ? NInf : 0u) | (F.noSignedZeros() ? NSZ : 0u) | (F.allowReciprocal() ? ARcp : 0u) |
         (F.allowContract() ? Contract : 0u) | (F.approxFunc() ? AFn : 0u) | (F.allowReassoc() ? Reassoc : 0u);
}

// Returns false for undef, poison, padding we do not know, and relocated pointers.
bool constantBytes(const Constant *C, const DataLayout &DL, std::string &Out, uint64_t At, uint64_t End) {
  Type *T = C->getType();
  uint64_t Size = DL.getTypeStoreSize(T).getFixedValue();
  if (At + Size > End)
    return false;
  if (C->isNullValue()) {
    std::fill_n(Out.begin() + At, Size, '\0');
    return true;
  }
  auto PutInt = [&](const APInt &V) {
    if (V.getBitWidth() % 8)
      return false;
    for (uint64_t I = 0; I < Size; ++I)
      Out[At + I] = char(V.extractBitsAsZExtValue(8, unsigned(I * 8)));
    return true;
  };
  if (auto *CI = dyn_cast<ConstantInt>(C); CI && T->isIntegerTy())
    return PutInt(CI->getValue());
  if (auto *CF = dyn_cast<ConstantFP>(C); CF && T->isFloatingPointTy() && Size * 8 == T->getPrimitiveSizeInBits())
    return PutInt(CF->getValueAPF().bitcastToAPInt());
  if (auto *CD = dyn_cast<ConstantDataSequential>(C)) {
    uint64_t Step = DL.getTypeAllocSize(CD->getElementType()).getFixedValue();
    for (unsigned I = 0, E = CD->getNumElements(); I != E; ++I)
      if (!constantBytes(CD->getElementAsConstant(I), DL, Out, At + I * Step, End))
        return false;
    return true;
  }
  if (auto *CA = dyn_cast<ConstantArray>(C)) {
    uint64_t Step = DL.getTypeAllocSize(CA->getType()->getElementType()).getFixedValue();
    for (unsigned I = 0, E = CA->getNumOperands(); I != E; ++I)
      if (!constantBytes(CA->getOperand(I), DL, Out, At + I * Step, End))
        return false;
    return true;
  }
  if (auto *CS = dyn_cast<ConstantStruct>(C)) {
    const StructLayout *SL = DL.getStructLayout(CS->getType());
    uint64_t Covered = 0;
    for (unsigned I = 0, E = CS->getNumOperands(); I != E; ++I) {
      uint64_t Off = SL->getElementOffset(I).getFixedValue();
      if (Off != Covered) // padding has no defined value
        return false;
      if (!constantBytes(CS->getOperand(I), DL, Out, At + Off, End))
        return false;
      Covered = Off + DL.getTypeStoreSize(CS->getOperand(I)->getType()).getFixedValue();
    }
    return Covered == SL->getSizeInBytes().getFixedValue();
  }
  return false;
}

} // namespace pare
