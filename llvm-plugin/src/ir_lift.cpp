// ir_lift.cpp - from LLVM values and instructions to terms and effects.

#include "ir_lift.h"

#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/GetElementPtrTypeIterator.h"
#include "llvm/IR/IntrinsicsX86.h"

namespace pare {

// The instruction of F that stands for I: I itself, or the call that led to it.
const Instruction *Extractor::site(const Instruction *I) const {
  for (const Frame *Fr = Cur; Fr; Fr = Fr->Up)
    I = Fr->Call;
  return I;
}

const TargetLibraryInfo &Extractor::tli() const {
  return Cur ? AM.getResult<TargetLibraryAnalysis>(const_cast<Function &>(*Cur->X->Fn)) : TLI;
}

// Defined in an inlined function?
bool Extractor::foreign(const Value *V) const {
  if (auto *I = dyn_cast<Instruction>(V))
    return I->getFunction() != &F;
  if (auto *A = dyn_cast<Argument>(V))
    return A->getParent() != &F;
  return false;
}

// Through arguments of inlined functions back to what was passed.
const Value *Extractor::outward(const Value *V) const {
  for (auto It = Actual.find(V); It != Actual.end(); It = Actual.find(V))
    V = It->second;
  return V;
}

// Code that nobody reaches may have a pointer that is made of itself, and a phi of code that is reached may name it. Such a circle has no object, and
// any value in it will do.
constexpr unsigned MaxUp = 4096;

const Value *Extractor::under(const Value *Ptr) const {
  unsigned Steps = 0;
  while (Seg && ++Steps <= MaxUp) { // what comes from outside is an input, whatever it was made from
    auto *I = dyn_cast<Instruction>(Ptr);
    if (I && !foreign(I) && !inside(I))
      return Ptr;
    const Value *Up = getUnderlyingObject(Ptr, 1);
    Up = Up == Ptr ? outward(Ptr) : Up;
    if (Up == Ptr)
      return Ptr;
    Ptr = Up;
  }
  for (unsigned Round = 0;; ++Round) { // once for each function written out around this one, and all of them together have MaxInline instructions
    const Value *Obj = getUnderlyingObject(Ptr, MaxUp);
    Ptr = outward(Obj);
    if ((Ptr == Obj && getUnderlyingObject(Obj, 1) == Obj) || Round > MaxInline)
      return Obj;
  }
}

// The object Ptr points into, if that is one value of F for the whole region (or a stack slot of an
// inlined function, which runs once then). Null if not.
const Value *Extractor::stable(const Value *Ptr) const {
  const Value *Obj = under(Ptr);
  if (foreign(Obj))
    return isa<AllocaInst>(Obj) ? Obj : nullptr;
  if (!varies(Obj))
    return Obj;
  SmallVector<const Value *, 4> All;
  getUnderlyingObjects(Obj, All, nullptr, MaxUp);
  return All.size() == 1 && !varies(All[0]) ? All[0] : nullptr;
}

// Does the value change while the region runs?
bool Extractor::varies(const Value *V) const {
  auto *I = dyn_cast<Instruction>(V);
  return I && L && L->contains(I);
}

// Defined inside the region?
bool Extractor::inside(const Value *V) const {
  auto *I = dyn_cast<Instruction>(V);
  return I && (Seg ? InstId.contains(I) : !L || L->contains(I));
}

bool Extractor::leaves(const BasicBlock *To) const {
  if (Cur)
    return Cur->X->Cold.contains(To);
  if (Seg)
    return !Seg->At.contains(To) || To == Seg->Pieces[0].B;
  return (L ? !L->contains(To) : Cold.contains(To)) || Skip.contains(To);
}

void Extractor::reject(const char *Code, const Twine &Detail, const Instruction *I) {
  // bN, new in LLVM 23: bits that may carry a pointer, or be poison one by one. No term stands for that.
  auto Bytes = [](const Value *V) { return V->getType()->isByteOrByteVectorTy(); };
  if (I && (Bytes(I) || any_of(I->operands(), [&](const Use &U) { return Bytes(U.get()); })))
    Code = "byte_type";
  auto It = I ? InstId.find(site(I)) : InstId.end();
  Unaccounted.push_back({It == InstId.end() ? -1 : It->second, {Code, Detail.str()}});
}

bool Extractor::fail(Env &E, const char *Code, const Twine &Detail, const Instruction *I) {
  if (E.Loop)
    reject(Code, Detail, I);
  return false;
}

// Nothing happens here. In an inlined loop another copy of the instruction may have acted.
void Extractor::unreached(const Instruction *I) {
  if (Cur)
    Cur->Done.insert(I);
  if (auto It = InstId.find(I); It != InstId.end() && !Role[size_t(It->second)])
    account(I, "hint");
}

void Extractor::account(const Instruction *I, const char *R, ArrayRef<int> N) {
  if (Summing)
    return;
  if (Cur)
    Cur->Done.insert(I);
  auto It = InstId.find(I);
  if (It == InstId.end())
    return;
  Role[size_t(It->second)] = R;
  RoleNodes[size_t(It->second)].assign(N.begin(), N.end());
}

// Scalar components of a type, or false. Floating-point values are carried as raw bits, small
// vectors lane by lane.
bool Extractor::widths(Type *T, SmallVectorImpl<unsigned> &W) {
  if (auto *IT = dyn_cast<IntegerType>(T)) {
    W.push_back(IT->getBitWidth());
    return IT->getBitWidth() <= MaxBits;
  }
  if (T->isPointerTy()) {
    W.push_back(64);
    return T->getPointerAddressSpace() == 0;
  }
  if (ieee(T)) {
    W.push_back(unsigned(T->getPrimitiveSizeInBits().getFixedValue()));
    return true;
  }
  if (laneable(T)) {
    auto *VT = cast<FixedVectorType>(T);
    W.append(VT->getNumElements(), unsigned(VT->getElementType()->getPrimitiveSizeInBits().getFixedValue()));
    return true;
  }
  if (auto *ST = dyn_cast<StructType>(T)) {
    for (Type *E : ST->elements())
      if (!widths(E, W))
        return false;
    return !W.empty();
  }
  if (auto *AT = dyn_cast<ArrayType>(T)) {
    if (AT->getNumElements() > 8)
      return false;
    for (uint64_t I = 0; I < AT->getNumElements(); ++I)
      if (!widths(AT->getElementType(), W))
        return false;
    return !W.empty() && W.size() <= 64;
  }
  return false;
}

const char *Extractor::fields(Type *T, uint64_t Off, SmallVectorImpl<Field> &Out) {
  if (auto *ST = dyn_cast<StructType>(T)) {
    const StructLayout *SL = DL.getStructLayout(ST);
    for (unsigned I = 0; I < ST->getNumElements(); ++I)
      if (const char *Why = fields(ST->getElementType(I), Off + SL->getElementOffset(I).getFixedValue(), Out))
        return Why;
    return nullptr;
  }
  if (auto *AT = dyn_cast<ArrayType>(T)) {
    uint64_t Step = DL.getTypeAllocSize(AT->getElementType()).getFixedValue();
    for (uint64_t I = 0; I < AT->getNumElements(); ++I)
      if (const char *Why = fields(AT->getElementType(), Off + I * Step, Out))
        return Why;
    return nullptr;
  }
  SmallVector<unsigned, 2> W;
  if (!widths(T, W))
    return typeReason(T);
  if (W[0] % 8)
    return "non_byte_sized_mem";
  if (tooWideForMemory(T))
    return "vector_op";
  Out.push_back({Off, DL.getTypeStoreSize(T).getFixedValue(), W[0], unsigned(W.size())});
  return nullptr;
}

bool Extractor::constant(const Constant *C, Env &E, Nodes &Out) {
  if (auto *CI = dyn_cast<ConstantInt>(C); CI && C->getType()->isIntegerTy()) {
    if (CI->getBitWidth() > MaxBits)
      return fail(E, "wide_int", "constant");
    Out.push_back(G.cst(CI->getValue()));
    return true;
  }
  if (isa<ConstantPointerNull>(C)) {
    Out.push_back(G.cst(64, 0));
    return true;
  }
  if (isa<UndefValue>(C)) { // poison included; undefinedUses() decides where it is tolerable
    SmallVector<unsigned, 2> W;
    if (!widths(C->getType(), W))
      return fail(E, typeReason(C->getType()), "undef");
    for (unsigned X : W)
      Out.push_back(undefined(X, E.Loop));
    return true;
  }
  if (auto *CF = dyn_cast<ConstantFP>(C); CF && !C->getType()->isVectorTy()) { // equal lanes make one too: see below
    Type *T = C->getType();
    if (!ieee(T))
      return fail(E, typeReason(T), "constant");
    Out.push_back(G.cst(CF->getValueAPF().bitcastToAPInt()));
    return true;
  }
  if (auto *GV = dyn_cast<GlobalValue>(C)) {
    if (GV->isThreadLocal())
      return fail(E, "thread_local", GV->getName());
    if (GV->getType()->getPointerAddressSpace() != 0)
      return fail(E, "address_space", GV->getName());
    Out.push_back(G.leaf("global", 64, global(GV), true));
    Pointers.insert(Out.back());
    return true;
  }
  if (Type *T = C->getType(); isa<StructType>(T) || isa<ArrayType>(T) || laneable(T)) {
    uint64_t Count = isa<StructType>(T)  ? cast<StructType>(T)->getNumElements()
                     : isa<ArrayType>(T) ? cast<ArrayType>(T)->getNumElements()
                                         : cast<FixedVectorType>(T)->getNumElements();
    if (Count > 64)
      return fail(E, "aggregate_value", "constant");
    for (unsigned I = 0; I < Count; ++I) {
      const Constant *El = C->getAggregateElement(I);
      if (!El || !constant(El, E, Out))
        return El ? false : fail(E, typeReason(T), "constant");
    }
    return true;
  }
  if (auto *CE = dyn_cast<ConstantExpr>(C)) {
    if (auto *GEP = dyn_cast<GEPOperator>(CE)) {
      APInt Off(64, 0);
      Nodes B;
      if (!GEP->getType()->isPointerTy() || !GEP->accumulateConstantOffset(DL, Off) ||
          !operand(GEP->getPointerOperand(), E, B))
        return fail(E, "constant_expr", "getelementptr");
      Out.push_back(G.mk("gep", 64, {B[0], G.cst(Off)}, gepFlags(*GEP)));
      return true;
    }
    Nodes A, B;
    SmallVector<unsigned, 2> W;
    if (!widths(CE->getType(), W) || W.size() != 1 || !operand(CE->getOperand(0), E, A) || A.size() != 1)
      return fail(E, "constant_expr", CE->getOpcodeName());
    switch (CE->getOpcode()) {
    case Instruction::PtrToInt:
    case Instruction::PtrToAddr:
    case Instruction::IntToPtr:
    case Instruction::BitCast:
    case Instruction::Trunc:
      if (CE->getOpcode() == Instruction::Trunc && cast<Operator>(CE)->hasPoisonGeneratingFlags())
        return fail(E, "constant_expr", "trunc with flags");
      Out.push_back(resize(A[0], W[0]));
      return true;
    case Instruction::Add:
    case Instruction::Sub:
    case Instruction::Xor:
      if (!operand(CE->getOperand(1), E, B))
        return false;
      Out.push_back(G.mk(CE->getOpcode() == Instruction::Add   ? "add"
                         : CE->getOpcode() == Instruction::Sub ? "sub"
                                                               : "xor",
                         W[0], {A[0], B[0]}, wrapFlags(*CE)));
      if (G.broken(G[Out.back()].Op, W[0], G[Out.back()].A, G[Out.back()].Flags))
        Out.back() = undefined(W[0], E.Loop);
      return true;
    default:
      return fail(E, "constant_expr", CE->getOpcodeName());
    }
  }
  return fail(E, typeReason(C->getType()), "constant");
}

bool Extractor::liveIn(const Value *V, Nodes &Out, bool PhiEntry) {
  for (const LiveIn &X : LiveIns)
    if (X.V == V && X.PhiEntry == PhiEntry)
      Out.push_back(X.Node);
  if (!Out.empty())
    return true;
  SmallVector<unsigned, 2> W;
  if (!widths(V->getType(), W)) {
    reject(typeReason(V->getType()), "live-in");
    return false;
  }
  for (unsigned C = 0; C < W.size(); ++C) {
    LiveIn X{V, C};
    X.PhiEntry = PhiEntry;
    X.Node = G.leaf("livein", W[C], int(LiveIns.size()), true, wellDefined(V));
    if (V->getType()->isPointerTy())
      Pointers.insert(X.Node);
    LiveIns.push_back(X);
    Out.push_back(X.Node);
  }
  return true;
}

bool Extractor::operand(const Value *V, Env &E, Nodes &Out) {
  if (auto *C = dyn_cast<Constant>(V))
    return constant(C, E, Out);
  auto It = E.Map.find(V);
  if (It != E.Map.end()) {
    Out = It->second;
    return true;
  }
  if (E.Loop) {
    if (inside(V) || foreign(V))
      return fail(E, "use_before_definition", "", dyn_cast<Instruction>(V));
    if (!isa<Argument>(V) && !isa<Instruction>(V))
      return fail(E, "unsupported_op", "operand kind");
    if (L)
      return liveIn(V, Out);
    if (Seg)
      return input(V, Out);
    return outerValue(V, Out) || fail(E, typeReason(V->getType()), "argument");
  }
  return outerValue(V, Out);
}

bool Extractor::input(const Value *V, Nodes &Out) {
  SmallVector<unsigned, 2> W;
  if (!widths(V->getType(), W))
    return fail(Body, typeReason(V->getType()), "input");
  for (unsigned C = 0; C < W.size(); ++C) {
    Out.push_back(G.leaf("arg", W[C], int(Inputs.size()), true, wellDefined(V)));
    Inputs.push_back({V, C});
  }
  if (V->getType()->isPointerTy())
    Pointers.insert(Out[0]);
  Body.Map[V] = Out;
  return true;
}

// Position of an argument when every aggregate argument is spread into its scalar components.
int Extractor::argumentIndex(const Argument *A) {
  int At = 0;
  for (const Argument &X : F.args()) {
    if (&X == A)
      return At;
    SmallVector<unsigned, 2> W;
    At += widths(X.getType(), W) ? int(W.size()) : 1;
  }
  return -1;
}

bool Extractor::outerValue(const Value *V, Nodes &Out) {
  SmallVector<unsigned, 2> W;
  if (!widths(V->getType(), W))
    return false;
  if (auto *A = dyn_cast<Argument>(V)) {
    int First = argumentIndex(A);
    if (First < 0)
      return false;
    for (unsigned X : W)
      Out.push_back(G.leaf("arg", X, First++, true, wellDefined(A)));
  } else if (auto *I = dyn_cast<Instruction>(V); I && varies(I)) {
    auto It = Body.Map.find(V); // only used by the function summary, after the body is known
    if (It == Body.Map.end())
      return false;
    for (int N : It->second)
      Out.push_back(G.leaf("loopout", G[N].W, N, true));
  } else {
    auto *J = dyn_cast<Instruction>(V);
    bool Pure = J && !isa<PHINode>(J) && !J->mayReadOrWriteMemory() && !isa<AllocaInst>(J) && !J->isTerminator() &&
                !classify(*J, TLI).Code && SliceBudget;
    if (Pure) {
      --SliceBudget;
      if (evalInst(*J, Outer, G.tru())) {
        Out = Outer.Map[V];
        return true;
      }
    }
    const char *Kind = !J ? "other" : isa<LoadInst>(J) ? "load" : isa<PHINode>(J) ? "phi"
                       : isa<CallBase>(J) ? "call" : isa<AllocaInst>(J) ? "alloca" : "other";
    Out.clear();
    for (unsigned X : W) {
      Out.push_back(G.leaf("opaque", X, int(Opaque.size()), true));
      Opaque.push_back({Kind, V});
    }
  }
  if (V->getType()->isPointerTy())
    Pointers.insert(Out[0]);
  Outer.Map[V] = Out;
  return true;
}

unsigned Extractor::gepFlags(const GEPOperator &GEP) {
  return (GEP.isInBounds() ? InBounds : 0u) | (GEP.hasNoUnsignedWrap() ? NUW : 0u) |
         (GEP.hasNoUnsignedSignedWrap() ? NSW : 0u); // NSW on gep means nusw
}

// LangRef: an index narrower than the pointer index type is sign-extended, a wider one truncated. With nusw (which inbounds implies) none of
// these wraps as a signed number, and with nuw not as an unsigned one: the truncation, the index times the size of the element, and the sum of
// the offsets, one after the other and without the base. Adding that to the base is what the flags on the `gep` itself are about.
bool Extractor::gepOffset(const GEPOperator &GEP, Env &E, int &Off) {
  const unsigned Wrap = (GEP.hasNoUnsignedSignedWrap() ? NSW : 0u) | (GEP.hasNoUnsignedWrap() ? NUW : 0u);
  // The offsets as `collectOffset` has them: all numbers in one, and a value that is an index twice only once. Fine if nothing can wrap
  // on the way, that is without flags, or if there is one term and nothing to add to it.
  SmallMapVector<Value *, APInt, 4> Var;
  APInt C(64, 0);
  if (!GEP.collectOffset(DL, 64, Var, C))
    return false;
  auto Term = [&](Value *V, const APInt &Scale, int &X) {
    Nodes I;
    if (!operand(V, E, I) || I.size() != 1)
      return false;
    unsigned W = G[I[0]].W;
    X = W == 64 ? I[0] : W < 64 ? G.mk("sext", 64, {I[0]}) : G.mk("trunc", 64, {I[0]}, Wrap);
    if (!Scale.isOne())
      X = G.mk("mul", 64, {X, G.cst(Scale)}, Wrap);
    return true;
  };
  const auto Variable = count_if(GEP.indices(), [](const Use &U) { return !isa<Constant>(U); });
  if (!Wrap || Variable == 0 || (Variable == 1 && Var.size() == 1 && C.isZero())) {
    Off = G.cst(C);
    for (auto &[V, Scale] : Var) {
      int X;
      if (!Term(V, Scale, X))
        return false;
      Off = G.isConst(Off) && G[Off].V.isZero() ? X : G.mk("add", 64, {X, Off});
    }
    return true;
  }
  Off = G.cst(64, 0);
  for (auto It = gep_type_begin(GEP), End = gep_type_end(GEP); It != End; ++It) {
    Value *V = It.getOperand();
    int X;
    if (StructType *S = It.getStructTypeOrNull()) {
      auto *Field = cast<Constant>(V);
      X = G.cst(64, DL.getStructLayout(S)->getElementOffset(unsigned(Field->getUniqueInteger().getZExtValue())));
    } else if (TypeSize Size = It.getSequentialElementStride(DL); Size.isScalable()) {
      return false;
    } else if (!Term(V, APInt(64, Size.getFixedValue()), X)) {
      return false;
    }
    Off = G.isConst(Off) && G[Off].V.isZero() ? X : G.isConst(X) && G[X].V.isZero() ? Off : G.mk("add", 64, {X, Off}, Wrap);
  }
  return true;
}

// Address minus Obj, provided every step from Obj to Ptr is a GEP.
bool Extractor::offsetFrom(const Value *Ptr, const Value *Obj, Env &E, int &Off) {
  Off = G.cst(64, 0);
  for (unsigned Steps = 0; Ptr != Obj; ++Steps) {
    if (const Value *Up = outward(Ptr); Up != Ptr) {
      Ptr = Up;
      continue;
    }
    auto *GEP = dyn_cast<GEPOperator>(Ptr);
    int O;
    if (!GEP || Steps > 16 || !GEP->getType()->isPointerTy() || !gepOffset(*GEP, E, O))
      return false;
    Off = G.isConst(Off) && G[Off].V.isZero() ? O : G.mk("add", 64, {O, Off});
    Ptr = GEP->getPointerOperand();
  }
  return true;
}

// Fill in where an address points. An object is reported only if it is the same one for the whole
// region: a pointer that walks through one buffer keeps its object, one that is reloaded does not.
void Extractor::locate(Stream &S, const Value *Ptr, int Addr, uint64_t Off, uint64_t Bytes) {
  S.Ptr = Ptr;
  S.PtrOffset = Off;
  S.Bytes = Bytes;
  S.Addr = Off ? G.mk("gep", 64, {Addr, G.cst(64, Off)}) : Addr;
  const Value *Obj = under(Ptr);
  S.Object = stable(Ptr);
  if (S.Object == Obj) {
    if (!offsetFrom(Ptr, Obj, Body, S.ObjectOffset))
      S.ObjectOffset = -1;
    else if (Off)
      S.ObjectOffset = G.mk("add", 64, {S.ObjectOffset, G.cst(64, Off)});
  }
  if (Cur) { // pointers of another function mean nothing outside it
    S.Ptr = S.Object;
    S.PtrOffset = 0;
  }
  if (auto *GV = dyn_cast_or_null<GlobalValue>(S.Object))
    S.Global = global(GV);
}

Effect Extractor::effect(const Instruction &I, const char *Op, int Guard) {
  Effect X;
  X.Op = Op;
  X.I = &I;
  X.Inst = InstId.lookup(site(&I));
  X.Block = BlockId.lookup(site(&I)->getParent());
  X.Ord = Ord++;
  X.Guard = Guard;
  AAMDNodes Tags = I.getAAMetadata();
  X.ScopedNoAlias = Tags.Scope || Tags.NoAlias;
  X.Nontemporal = I.hasMetadata(LLVMContext::MD_nontemporal);
  X.InnerCopy = Cur || (!Seg && LI.getLoopFor(I.getParent()) != L); // not an instruction of each turn of L
  return X;
}

// One ordinary access of up to 32 bytes at Ptr + Off. Val < 0 for a load; returns the value.
int Extractor::access(const Instruction &I, const Value *Ptr, int Addr, uint64_t Off, uint64_t Bytes, int Guard, int Val, uint64_t Align) {
  Effect X = effect(I, Val >= 0 ? "store" : "load", Guard);
  X.Store = Val >= 0;
  locate(X, Ptr, Addr, Off, Bytes);
  X.Align = Off ? MinAlign(Align, Off) : Align;
  X.Val = X.Store ? Val : G.leaf("load", unsigned(Bytes) * 8, int(Effects.size()), false, isa<LoadInst>(I) && wellDefined(&I));
  Uses.push_back({X.Addr, Guard});
  int V = X.Val;
  Effects.push_back(std::move(X));
  return V;
}

// A load through a pointer that picks one of a few constant tables: one guarded load per table.
bool Extractor::splitTable(const Instruction &I, const Value *Ptr, uint64_t Bytes, int Guard, uint64_t Align, int &Out) {
  const Value *Root = Ptr;
  for (unsigned N = 0; N < 16 && isa<GEPOperator>(Root); ++N)
    Root = cast<GEPOperator>(Root)->getPointerOperand();
  SmallVector<const Value *, 4> From;
  if (auto *S = dyn_cast<SelectInst>(Root))
    From = {S->getTrueValue(), S->getFalseValue()};
  else if (auto *P = dyn_cast<PHINode>(Root))
    for (const Value *V : P->incoming_values())
      if (!is_contained(From, V))
        From.push_back(V);
  if (From.size() < 2 || From.size() > 4)
    return false;
  SmallVector<std::pair<int, APInt>, 4> Tables;
  for (const Value *V : From) {
    APInt C(64, 0);
    auto *GV = dyn_cast<GlobalVariable>(V->stripAndAccumulateConstantOffsets(DL, C, /*AllowNonInbounds=*/true));
    if (!GV)
      return false;
    int Id = global(GV);
    if (!Globals[size_t(Id)]->Immutable || !Globals[size_t(Id)]->HasBytes)
      return false;
    Tables.push_back({Id, C});
  }
  Nodes R;
  int Off;
  if (!operand(Root, Body, R) || !offsetFrom(Ptr, Root, Body, Off))
    return false;
  SmallVector<std::pair<int, int>, 4> Got; // condition, value
  int Rest = Guard;
  for (size_t K = 0; K < Tables.size(); ++K) {
    auto &[Id, C] = Tables[K];
    int Table = G.leaf("global", 64, Id, true);
    Pointers.insert(Table);
    int Is = K + 1 < Tables.size() ? G.mk("eq", 1, {R[0], G.mk("gep", 64, {Table, G.cst(C)})}) : G.tru();
    Effect X = effect(I, "load", G.land(Rest, Is));
    X.Object = Globals[size_t(Id)]->G;
    X.Global = Id;
    X.Bytes = Bytes;
    X.Align = Align;
    X.ObjectOffset = G.mk("add", 64, {Off, G.cst(C)});
    X.Addr = G.mk("gep", 64, {Table, X.ObjectOffset});
    X.Val = G.leaf("load", unsigned(Bytes) * 8, int(Effects.size()), false);
    Got.push_back({Is, X.Val});
    Effects.push_back(std::move(X));
    Rest = G.land(Rest, G.lnot(Is));
  }
  Out = Got.back().second;
  for (size_t K = Got.size() - 1; K-- > 0;)
    Out = G.ite(Got[K].first, Got[K].second, Out);
  return true;
}

bool Extractor::evalMemory(const Instruction &I, Env &E, int Guard) {
  bool IsStore = isa<StoreInst>(I);
  const Value *Ptr = getLoadStorePointerOperand(&I);
  Type *T = getLoadStoreType(&I);
  SmallVector<unsigned, 2> W;
  SmallVector<Field, 2> Fs;
  if (!widths(T, W))
    return fail(E, typeReason(T), I.getOpcodeName(), &I);
  if (const char *Why = fields(T, 0, Fs))
    return fail(E, Why, I.getOpcodeName(), &I);
  if (Ptr->getType()->getPointerAddressSpace() != 0)
    return fail(E, "address_space", I.getOpcodeName(), &I);
  Nodes A, V, Out;
  if (!operand(Ptr, E, A) || (IsStore && !operand(I.getOperand(0), E, V)))
    return false;
  uint64_t Align = getLoadStoreAlignment(&I).value();
  if (E.Loop && G.isFalse(Guard)) { // unreachable copy inside an inlined inner loop
    if (!IsStore) {
      for (unsigned X : W)
        Out.push_back(G.cst(X, 0));
      E.Map[&I] = Out;
    }
    unreached(&I);
    return true;
  }
  bool Split = Fs.size() != 1;
  size_t At = 0;
  for (const Field &Fd : Fs) {
    int X = -1;
    if (IsStore)
      X = pack(ArrayRef<int>(V).slice(At, Fd.Lanes));
    At += Fd.Lanes;
    if (!E.Loop) {
      OuterEffect Y{IsStore ? "store" : "load", &I, Guard};
      Y.Addr = Fd.Off ? G.mk("gep", 64, {A[0], G.cst(64, Fd.Off)}) : A[0];
      Y.Ord = Ord++;
      Y.Bytes = Fd.Bytes;
      Y.Object = getUnderlyingObject(Ptr, MaxUp);
      if (!offsetFrom(Ptr, Y.Object, E, Y.ObjectOffset))
        Y.ObjectOffset = -1;
      else if (Fd.Off)
        Y.ObjectOffset = G.mk("add", 64, {Y.ObjectOffset, G.cst(64, Fd.Off)});
      Y.Val = X = IsStore ? X : G.leaf("oload", unsigned(Fd.Bytes) * 8, int(OuterEffects.size()), true);
      OuterEffects.push_back(Y);
    } else if (!IsStore && Fs.size() == 1 && splitTable(I, Ptr, Fd.Bytes, Guard, Align, X)) {
      Split = true;
    } else {
      X = access(I, Ptr, A[0], Fd.Off, Fd.Bytes, Guard, X, Align);
    }
    if (!IsStore)
      Out.append(unpack(X, Fd.Lane));
    else
      Out.push_back(X);
  }
  if (!IsStore) {
    if (T->isPointerTy())
      Pointers.insert(Out[0]);
    E.Map[&I] = Out;
  }
  if (E.Loop) {
    account(&I, IsStore ? (Split ? "split_store" : "store") : Split ? "split_load" : "load", Out);
    if (!IsStore)
      promised(&I, I.hasMetadata(LLVMContext::MD_noundef), Out, Guard);
  }
  return true;
}

// memcpy, memmove, memset. Short constant lengths become single accesses, all loads before any
// store, which is right for overlapping buffers too. Everything else is one bulk effect.
bool Extractor::evalBulk(const MemIntrinsic &C, int Guard) {
  Nodes D, S, N;
  auto *Copy = dyn_cast<MemTransferInst>(&C);
  if (!operand(C.getRawDest(), Body, D) || !operand(Copy ? Copy->getRawSource() : C.getArgOperand(1), Body, S) ||
      !operand(C.getLength(), Body, N))
    return false;
  if (G[N[0]].W > 64) // the top half would be lost
    return fail(Body, "unsupported_call", "a length of more than 64 bits", &C);
  int Len = resize(N[0], 64);
  uint64_t DA = C.getDestAlign().valueOrOne().value(), SA = Copy ? Copy->getSourceAlign().valueOrOne().value() : 1;
  if (G.isFalse(Guard) || (G.isConst(Len) && G[Len].V.isZero())) {
    unreached(&C);
    return true;
  }
  if (G.isConst(Len) && G[Len].V.ule(MaxExpand)) {
    uint64_t Size = G[Len].V.getZExtValue();
    // LangRef: they are the same place, or they do not overlap. Nothing new if the two pointers say so already.
    if (Copy && !isa<MemMoveInst>(C) && Size > 1 &&
        !(!Cur && AM.getResult<AAManager>(F).isNoAlias(MemoryLocation::getForDest(&C), MemoryLocation::getForSource(Copy)))) {
      auto Apart = [&](int P, int Q) { return G.mk("uge", 1, {G.mk("sub", 64, {P, Q}), G.cst(64, Size)}); };
      int Holds = G.lor({G.mk("eq", 1, {D[0], S[0]}), G.land(Apart(D[0], S[0]), Apart(S[0], D[0]))});
      if (!G.isTrue(Holds))
        Assumes.push_back({Holds, Guard});
    }
    SmallVector<int, 8> Vals;
    for (uint64_t At = 0; At < Size; At += chunk(Size - At)) {
      unsigned Bytes = chunk(Size - At);
      if (Copy)
        Vals.push_back(access(C, Copy->getRawSource(), S[0], At, Bytes, Guard, -1, SA));
      else
        Vals.push_back(Bytes == 1 ? S[0] : G.mk("mul", Bytes * 8, {G.mk("zext", Bytes * 8, {S[0]}),
                                                                   G.cst(APInt::getSplat(Bytes * 8, APInt(8, 1)))}));
    }
    size_t K = 0;
    for (uint64_t At = 0; At < Size; At += chunk(Size - At))
      access(C, C.getRawDest(), D[0], At, chunk(Size - At), Guard, Vals[K++], DA);
    account(&C, "bulk");
    return true;
  }
  Effect X = effect(C, !Copy                 ? "bulk_fill"
                       : isa<MemMoveInst>(C) ? "bulk_copy_overlap"
                                             : "bulk_copy_disjoint", Guard);
  X.Store = true;
  X.Len = Len;
  X.Align = DA;
  X.SourceAlign = SA;
  locate(X, C.getRawDest(), D[0], 0, 0);
  if (Copy) {
    X.Two = true;
    locate(X.Source2, Copy->getRawSource(), S[0], 0, 0);
  } else {
    X.Val = S[0];
  }
  Effects.push_back(std::move(X));
  account(&C, "bulk");
  return true;
}

// bcmp, memcmp, memchr. The C standard fixes only the sign of the result (for bcmp: zero or not),
// so an exact value is given only if nothing but that is looked at.
bool Extractor::evalLibcall(const CallInst &C, LibFunc LF, int Guard) {
  Nodes P, Q, N;
  if (!operand(C.getArgOperand(0), Body, P) || !operand(C.getArgOperand(1), Body, Q) || !operand(C.getArgOperand(2), Body, N))
    return false;
  unsigned W = C.getType()->isPointerTy() ? 64 : C.getType()->getIntegerBitWidth();
  if (G[N[0]].W > 64)
    return fail(Body, "unsupported_call", "a length of more than 64 bits", &C);
  int Len = resize(N[0], 64);
  auto Def = [&](int R) {
    if (C.getType()->isPointerTy())
      Pointers.insert(R);
    Body.Map[&C] = {R};
    account(&C, "compare", {R});
    return true;
  };
  if (G.isFalse(Guard) || (G.isConst(Len) && G[Len].V.isZero())) {
    Body.Map[&C] = {G.cst(W, 0)};
    unreached(&C);
    return true;
  }
  bool Find = LF == LibFunc_memchr, Equality = isOnlyUsedInZeroEqualityComparison(&C);
  if (!Find && G.isConst(Len) && G[Len].V.ule(MaxExpand) &&
      (Equality || (LF == LibFunc_memcmp && isOnlyUsedInZeroComparison(&C)))) {
    uint64_t Size = G[Len].V.getZExtValue();
    SmallVector<std::pair<int, int>, 8> Pairs;
    for (uint64_t At = 0; At < Size; At += chunk(Size - At)) {
      int A = access(C, C.getArgOperand(0), P[0], At, chunk(Size - At), Guard, -1, 1);
      Pairs.push_back({A, access(C, C.getArgOperand(1), Q[0], At, chunk(Size - At), Guard, -1, 1)});
    }
    int R = Equality ? G.tru() : G.cst(W, 0);
    for (auto &[A, B] : reverse(Pairs)) {
      int Same = G.mk("eq", 1, {A, B});
      if (Equality) {
        R = G.mk("and", 1, {Same, R});
        continue;
      }
      unsigned Bits = G[A].W;
      int X = Bits > 8 ? G.mk("bswap", Bits, {A}) : A, Y = Bits > 8 ? G.mk("bswap", Bits, {B}) : B;
      R = G.ite(Same, R, G.ite(G.mk("ult", 1, {X, Y}), G.cst(APInt::getAllOnes(W)), G.cst(W, 1)));
    }
    return Def(Equality ? G.mk("zext", W, {G.lnot(R)}) : R);
  }
  Effect X = effect(C, Find ? "mem_find" : "mem_compare", Guard);
  X.Signed = LF == LibFunc_memcmp;
  X.Len = Len;
  locate(X, C.getArgOperand(0), P[0], 0, 0);
  if (Find) {
    X.Val = G.mk("trunc", 8, {Q[0]});
  } else {
    X.Two = true;
    locate(X.Source2, C.getArgOperand(1), Q[0], 0, 0);
  }
  int R = X.Result = G.leaf("mem_result", W, int(Effects.size()), false);
  Effects.push_back(std::move(X));
  return Def(R);
}

bool Extractor::evalCall(const CallInst &C, Env &E, int Guard) {
  Reason R = classifyCall(C, tli());
  if (R.Code)
    return fail(E, R.Code, R.Detail, &C);
  Intrinsic::ID ID = C.getIntrinsicID();
  if (vectorLoad(ID)) {
    Nodes P;
    SmallVector<unsigned, 32> W;
    if (!E.Loop || !widths(C.getType(), W) || !operand(C.getArgOperand(0), E, P))
      return false;
    if (G.isFalse(Guard)) {
      E.Map[&C] = Nodes(W.size(), G.cst(W[0], 0));
      unreached(&C);
      return true;
    }
    Nodes Out = unpack(access(C, C.getArgOperand(0), P[0], 0, W.size() * W[0] / 8, Guard, -1, 1), W[0]);
    account(&C, "load", Out);
    E.Map[&C] = std::move(Out);
    return true;
  }
  if (vectorIntrinsic(ID) || ieeeIntrinsic(ID)) {
    SmallVector<Nodes, 3> A;
    Nodes Out;
    for (const Use &U : C.args()) {
      A.emplace_back();
      if (!operand(U.get(), E, A.back()))
        return false;
    }
    if (!(vectorIntrinsic(ID) ? evalVector(C, ID, A, Out) : evalIeee(C, ID, A, Out)))
      return fail(E, "unsupported_call", C.getCalledFunction()->getName(), &C);
    Barrier.insert(Out.begin(), Out.end());
    account(&C, "term", Out);
    E.Map[&C] = std::move(Out);
    return true;
  }
  if (auto *M = dyn_cast<MemIntrinsic>(&C))
    return E.Loop && evalBulk(*M, Guard);
  if (ID == Intrinsic::not_intrinsic) {
    std::optional<LibFunc> LF = memoryLibcall(C, tli());
    return E.Loop && LF && evalLibcall(C, *LF, Guard);
  }
  SmallVector<Nodes, 3> A;
  auto Lanes = [&](unsigned N) { // the first N arguments, each with the same number of lanes
    for (unsigned I = 0; I < N; ++I) {
      A.emplace_back();
      if (!operand(C.getArgOperand(I), E, A.back()) || A.back().size() != A[0].size())
        return false;
    }
    return true;
  };
  auto Args = [&](unsigned N) { return Lanes(N) && A[0].size() == 1; };
  auto Def = [&](Nodes N) {
    account(&C, "term", N);
    E.Map[&C] = std::move(N);
    return true;
  };
  auto Simple = [&](OpName Op, unsigned N) {
    if (!Lanes(N))
      return false;
    Nodes Out;
    for (size_t J = 0; J < A[0].size(); ++J) {
      SmallVector<int, 3> X;
      for (auto &Y : A)
        X.push_back(Y[J]);
      Out.push_back(G.mk(Op, G[X[0]].W, X));
    }
    return Def(Out);
  };
  // The second operand says whether there is one number for which the result is poison: 0, or the lowest one for `abs`.
  auto Count = [&](OpName Op) {
    if (!Lanes(1))
      return false;
    const Value *X = C.getArgOperand(0);
    bool Poison = !cast<Constant>(C.getArgOperand(1))->isNullValue();
    if (Poison && Op != "abs" && isKnownNonZero(X, SimplifyQuery(DL)))
      Poison = false;
    if (Poison && Op == "abs" && ComputeNumSignBits(X, DL) > 1)
      Poison = false;
    Nodes Out;
    for (int Y : A[0]) {
      bool Number = G.isConst(Y) && !(Op == "abs" ? G[Y].V.isMinSignedValue() : G[Y].V.isZero());
      Out.push_back(G.mk(Op, G[Y].W, {Y}, Poison && !Number ? unsigned(Partial) : 0));
    }
    return Def(Out);
  };
  auto Overflow = [&](OpName Op, OpName Ov) {
    if (!Lanes(2))
      return false;
    Nodes Out, Flags;
    for (size_t J = 0; J < A[0].size(); ++J) {
      Out.push_back(G.mk(Op, G[A[0][J]].W, {A[0][J], A[1][J]}));
      Flags.push_back(G.mk(Ov, 1, {A[0][J], A[1][J]}));
    }
    Out.append(Flags);
    return Def(Out);
  };
  auto Target = [&](Nodes N) {
    Barrier.insert(N.begin(), N.end());
    return Def(N);
  };
  switch (ID) {
  case Intrinsic::assume:
    if (!Args(1))
      return false;
    if (E.Loop) {
      Assumes.push_back({A[0][0], Guard});
      Uses.push_back({A[0][0], Guard});
    }
    for (unsigned I = 0; E.Loop && I < C.getNumOperandBundles(); ++I) {
      OperandBundleUse U = C.getOperandBundleAt(I);
      Nodes P;
      StringRef Tag = U.getTagName();
      if (Tag == "ignore" || Tag == "cold")
        continue;
      if (Tag == "nonnull" && U.Inputs.size() == 1 && operand(U.Inputs[0], E, P)) {
        Assumes.push_back({G.mk("ne", 1, {P[0], G.cst(64, 0)}), Guard});
        continue;
      }
      auto *By = Tag == "align" && U.Inputs.size() == 2 ? dyn_cast<ConstantInt>(U.Inputs[1]) : nullptr;
      if (By && By->getValue().isPowerOf2() && By->getValue().getActiveBits() <= 32 && operand(U.Inputs[0], E, P)) {
        if (int Low = G.mk("and", 64, {P[0], G.cst(64, By->getZExtValue() - 1)}); !By->isOne())
          Assumes.push_back({G.mk("eq", 1, {Low, G.cst(64, 0)}), Guard});
        continue;
      }
      // Whoever reads this as the code that is to be put in must know that it can be undefined here.
      return fail(E, "unsupported_call", "an assumption of another kind", &C);
    }
    account(&C, "assume", {A[0][0]});
    return true;
  case Intrinsic::lifetime_start:
  case Intrinsic::lifetime_end:
    account(&C, "lifetime");
    return true;
  case Intrinsic::experimental_noalias_scope_decl:
    account(&C, "noalias_scope");
    return true;
  case Intrinsic::dbg_declare:
  case Intrinsic::dbg_value:
  case Intrinsic::dbg_label:
  case Intrinsic::dbg_assign:
  case Intrinsic::donothing:
    account(&C, "debug");
    return true;
  case Intrinsic::prefetch:
  case Intrinsic::var_annotation:
    account(&C, "hint");
    return true;
  case Intrinsic::umin: return Simple("umin", 2);
  case Intrinsic::umax: return Simple("umax", 2);
  case Intrinsic::smin: return Simple("smin", 2);
  case Intrinsic::smax: return Simple("smax", 2);
  case Intrinsic::abs: return Count("abs");
  case Intrinsic::ctpop: return Simple("ctpop", 1);
  case Intrinsic::ctlz: return Count("ctlz");
  case Intrinsic::cttz: return Count("cttz");
  case Intrinsic::bswap: return Simple("bswap", 1);
  case Intrinsic::bitreverse: return Simple("bitreverse", 1);
  case Intrinsic::fshl: return Simple("fshl", 3);
  case Intrinsic::fshr: return Simple("fshr", 3);
  case Intrinsic::uadd_sat: return Simple("uadd_sat", 2);
  case Intrinsic::usub_sat: return Simple("usub_sat", 2);
  case Intrinsic::sadd_sat: return Simple("sadd_sat", 2);
  case Intrinsic::ssub_sat: return Simple("ssub_sat", 2);
  case Intrinsic::ushl_sat: return Simple("ushl_sat", 2);
  case Intrinsic::sshl_sat: return Simple("sshl_sat", 2);
  // LLVM answers this after us, and what is no number yet can be one by then: is.constant(zext(is.constant(X))) is true,
  // since the inner answer is a number once it is given. So neither 0 nor 1 would be safe to write down, and the
  // answer is left open. What is claimed about the region then holds for both.
  case Intrinsic::is_constant: return Def({manifest(C) ? G.tru() : undefined(1, E.Loop)});
  case Intrinsic::expect: // no freeze: poison goes through
  case Intrinsic::expect_with_probability:
  case Intrinsic::annotation:
  case Intrinsic::ptr_annotation:
  case Intrinsic::launder_invariant_group:
  case Intrinsic::strip_invariant_group:
    return Lanes(1) && Def(A[0]); // the first argument, unchanged
  case Intrinsic::x86_sse42_crc32_32_8:
  case Intrinsic::x86_sse42_crc32_32_16:
  case Intrinsic::x86_sse42_crc32_32_32:
  case Intrinsic::x86_sse42_crc32_64_64:
    if (!Args(2)) // the 64-bit form ignores the top half of the state and clears it in the result
      return false;
    return Target({resize(G.mk("crc32c", 32, {resize(A[0][0], 32), A[1][0]}), C.getType()->getIntegerBitWidth())});
  case Intrinsic::uadd_with_overflow: return Overflow("add", "uadd_ov");
  case Intrinsic::usub_with_overflow: return Overflow("sub", "usub_ov");
  case Intrinsic::umul_with_overflow: return Overflow("mul", "umul_ov");
  case Intrinsic::sadd_with_overflow: return Overflow("add", "sadd_ov");
  case Intrinsic::ssub_with_overflow: return Overflow("sub", "ssub_ov");
  case Intrinsic::smul_with_overflow: return Overflow("mul", "smul_ov");
  case Intrinsic::ucmp:
  case Intrinsic::scmp: {
    if (!Lanes(2))
      return false;
    unsigned W = C.getType()->getScalarSizeInBits();
    bool S = ID == Intrinsic::scmp;
    Nodes Out;
    for (size_t J = 0; J < A[0].size(); ++J) {
      int Lt = G.mk(S ? "slt" : "ult", 1, {A[0][J], A[1][J]}), Gt = G.mk(S ? "sgt" : "ugt", 1, {A[0][J], A[1][J]});
      Out.push_back(G.ite(Lt, G.cst(APInt::getAllOnes(W)), G.ite(Gt, G.cst(W, 1), G.cst(W, 0))));
    }
    return Def(Out);
  }
  case Intrinsic::x86_addcarry_32:
  case Intrinsic::x86_addcarry_64:
  case Intrinsic::x86_subborrow_32:
  case Intrinsic::x86_subborrow_64: {
    // {i8 carry-out, iN result} = (i8 carry-in, iN a, iN b); any nonzero carry-in counts as one.
    if (!Lanes(3))
      return false;
    bool Sub = ID == Intrinsic::x86_subborrow_32 || ID == Intrinsic::x86_subborrow_64;
    unsigned W = G[A[1][0]].W;
    int Cin = G.mk("ne", 1, {A[0][0], G.cst(8, 0)});
    const char *Op = Sub ? "sub" : "add";
    int X = G.mk("zext", W + 1, {A[1][0]}), Y = G.mk("zext", W + 1, {A[2][0]});
    int Wide = G.mk(Op, W + 1, {G.mk(Op, W + 1, {X, Y}), G.mk("zext", W + 1, {Cin})});
    int Top = G.mk("trunc", 1, {G.mk("lshr", W + 1, {Wide, G.cst(W + 1, W)})});
    return Target({G.mk("zext", 8, {Top}), G.mk("trunc", W, {Wide})});
  }
  default:
    return fail(E, "unsupported_call", C.getCalledFunction()->getName(), &C);
  }
}

// First scalar component of the aggregate member selected by Idx, and its component count.
bool Extractor::member(Type *T, ArrayRef<unsigned> Idx, unsigned &First, unsigned &Count) {
  First = 0;
  for (unsigned I : Idx) {
    auto *ST = dyn_cast<StructType>(T);
    auto *AT = dyn_cast<ArrayType>(T);
    if (!ST && !AT)
      return false;
    for (unsigned J = 0; J < I; ++J) {
      SmallVector<unsigned, 2> W;
      if (!widths(ST ? ST->getElementType(J) : AT->getElementType(), W))
        return false;
      First += W.size();
    }
    T = ST ? ST->getElementType(I) : AT->getElementType();
  }
  SmallVector<unsigned, 2> W;
  if (!widths(T, W))
    return false;
  Count = W.size();
  return true;
}

// -- undef and poison -------------------------------------------------------------------------

constexpr unsigned MaxCone = 64; // values looked at below one freeze

// What breaks one of these is poison, whatever it was before. For the two about dereferenceable bytes LLVM says more: it is undefined behaviour
// at once, as if noundef stood there too. That is only relied on for "noundef" of the arguments of F itself, see `never`: elsewhere noundef has to
// be there, see `wellDefined`.
constexpr Attribute::AttrKind Narrowing[] = {Attribute::Range,           Attribute::NonNull,        Attribute::Alignment,
                                             Attribute::NoFPClass,       Attribute::Dereferenceable, Attribute::DereferenceableOrNull};

// isGuaranteedNotToBeUndefOrPoison, but a pointer that only says how many bytes can be read behind it has not said that it is a value.
bool wellDefined(const Value *V) {
  constexpr Attribute::AttrKind D = Attribute::Dereferenceable, N = Attribute::DereferenceableOrNull;
  bool Bytes = false, Sure = false;
  if (auto *A = dyn_cast<Argument>(V)) {
    Bytes = A->hasAttribute(D) || A->hasAttribute(N);
    Sure = A->hasAttribute(Attribute::NoUndef) || A->hasPassPointeeByValueCopyAttr();
  } else if (auto *C = dyn_cast<CallBase>(V)) {
    Bytes = C->hasRetAttr(D) || C->hasRetAttr(N);
    Sure = C->hasRetAttr(Attribute::NoUndef);
  } else if (auto *I = dyn_cast<LoadInst>(V)) {
    Bytes = I->hasMetadata(LLVMContext::MD_dereferenceable) || I->hasMetadata(LLVMContext::MD_dereferenceable_or_null);
    Sure = I->hasMetadata(LLVMContext::MD_noundef);
  }
  return Bytes ? Sure : isGuaranteedNotToBeUndefOrPoison(V);
}

// What is passed for an argument of an inlined function, and what the function makes of it: the value itself, unless it breaks a promise that
// is made in the function or at the call. `Sure`: whoever passes undef or poison there, or breaks the promise, is undefined already.
struct Passed {
  const Value *V = nullptr; // null: A is no argument of a function that is being inlined
  bool Narrowed = true, Sure = false;
};
static Passed given(const Extractor &X, const Argument &A) {
  auto It = X.Actual.find(&A);
  if (It == X.Actual.end())
    return {};
  const CallBase *C = nullptr;
  for (const Extractor::Frame *Fr = X.Cur; Fr && !C; Fr = Fr->Up)
    if (Fr->X->Fn == A.getParent())
      C = Fr->Call;
  Passed P{It->second};
  if (!C) // that call is over, and nobody knows any more which one it was
    return P;
  const unsigned I = A.getArgNo();
  P.Sure = A.hasAttribute(Attribute::NoUndef) || C->paramHasAttr(I, Attribute::NoUndef);
  P.Narrowed = any_of(Narrowing, [&](Attribute::AttrKind K) { return A.hasAttribute(K) || C->paramHasAttr(I, K); });
  return P;
}

// The value that V is under another name: these calls hand on their first argument.
static const Value *passed(const Value *V) {
  auto *II = dyn_cast<IntrinsicInst>(V);
  if (!II || II->hasPoisonGeneratingAnnotations())
    return V;
  switch (II->getIntrinsicID()) {
  case Intrinsic::expect:
  case Intrinsic::expect_with_probability:
  case Intrinsic::annotation:
  case Intrinsic::ptr_annotation:
  case Intrinsic::launder_invariant_group:
  case Intrinsic::strip_invariant_group: return II->getArgOperand(0);
  default: return V;
  }
}

// Is V never undef (Undef) or never poison? LLVM asks both at once, and then a counter with nuw is lost: it can be poison, but the loop
// branches on it and is undefined then, which rules out poison. And it is never undef, which nothing else would rule out.
static bool never(const Extractor &X, const Value *V, bool Undef, SmallPtrSetImpl<const Value *> &Seen) {
  if (!Seen.insert(V).second)
    return true; // seen before: fine as long as nothing on the way back to it is not
  if (auto *A = dyn_cast<Argument>(V)) {
    Passed P = given(X, *A);
    if (P.V ? wellDefined(V) : isGuaranteedNotToBeUndefOrPoison(V))
      return true;
    return P.V && (P.Sure || ((Undef || !P.Narrowed) && Seen.size() <= MaxCone && never(X, P.V, Undef, Seen)));
  }
  if (Undef ? isGuaranteedNotToBeUndef(V) : isGuaranteedNotToBePoison(V))
    return true;
  if (Seen.size() > MaxCone)
    return false;
  if (const Value *Up = passed(V); Up != V)
    return never(X, Up, Undef, Seen);
  auto *I = dyn_cast<Instruction>(V);
  if (!I || canCreateUndefOrPoison(cast<Operator>(I), /*ConsiderFlagsAndMetadata=*/!Undef) || (!Undef && I->hasPoisonGeneratingAnnotations()))
    return false; // flags make poison and not undef
  return all_of(I->operands(), [&](const Use &U) { return never(X, U.get(), Undef, Seen); });
}

bool neverPoison(const Extractor &X, const Value *V) {
  SmallPtrSet<const Value *, 16> Seen, Again;
  return wellDefined(V) || (never(X, V, false, Seen) && never(X, V, true, Again));
}

// A constant that is a number, or the address of something. Not undef or poison, nothing with one of them in it, and no expression that says it
// does not wrap.
static bool solid(const Constant *C) {
  if (isa<ConstantInt, ConstantFP, ConstantPointerNull, ConstantAggregateZero, ConstantData, GlobalValue, ConstantTokenNone>(C))
    return !isa<UndefValue>(C);
  if (auto *CE = dyn_cast<ConstantExpr>(C); CE && cast<Operator>(CE)->hasPoisonGeneratingFlags())
    return false;
  return isa<ConstantExpr, ConstantAggregate>(C) && all_of(C->operands(), [](const Use &U) { return solid(cast<Constant>(U.get())); });
}

// A promise about the result of a call that breaks nothing: what counts bits is never more than there are.
static bool harmless(const IntrinsicInst &C) {
  Intrinsic::ID ID = C.getIntrinsicID();
  std::optional<ConstantRange> R = C.getRange();
  if (!R || C.getRetAttributes().getNumAttributes() != 1 || C.hasMetadata(LLVMContext::MD_range) ||
      !(ID == Intrinsic::ctpop || ID == Intrinsic::ctlz || ID == Intrinsic::cttz))
    return false;
  unsigned W = R->getBitWidth();
  return isUIntN(W, uint64_t(W) + 1) && R->contains(ConstantRange(APInt(W, 0), APInt(W, W) + 1));
}

// Do the terms say for each way in which V can be undef or poison that it is? `Makers` gets the instructions that can make it
// so. False as soon as one way has no term: an argument, a loaded value, what a loop carries from turn to turn.
static bool shown(const Extractor &X, const Env &E, const Value *V, SmallPtrSetImpl<const Value *> &Seen, SmallVectorImpl<const Instruction *> &Makers) {
  if (!Seen.insert(V).second || neverPoison(X, V))
    return true;
  if (auto *C = dyn_cast<Constant>(V)) // undef is a term, but the terms above it may have been simplified without it
    return solid(C);
  if (Seen.size() > MaxCone)
    return false;
  if (auto *A = dyn_cast<Argument>(V)) {
    Passed P = given(X, *A);
    return P.V && !P.Narrowed && shown(X, E, P.V, Seen, Makers);
  }
  if (const Value *Up = passed(V); Up != V)
    return shown(X, E, Up, Seen, Makers);
  auto *I = dyn_cast<Instruction>(V);
  auto It = E.Map.find(V);
  if (!I || It == E.Map.end() || isa<LoadInst>(I))
    return false;
  for (int N : It->second)
    if (X.G[N].A.empty() && !X.G.isConst(N) && !X.isUndef(N))
      return false; // comes from outside
  // In an inlined loop the terms of the turns before are no longer at hand.
  if (!X.foreign(I) && X.LI.getLoopFor(I->getParent()) != (X.L ? X.L : X.Seg ? X.Seg->Around : nullptr))
    return false;
  if (auto *P = dyn_cast<PHINode>(I); P && (P->hasPoisonGeneratingFlags() || (!X.foreign(I) && X.LI.isLoopHeader(I->getParent()))))
    return false;
  // With nuw a negative index of less than 64 bits is no poison by itself, and LLVM may treat it as if it were. The terms do not say so.
  if (auto *GEP = dyn_cast<GEPOperator>(I); GEP && GEP->hasNoUnsignedWrap() && any_of(GEP->indices(), [&](const Use &U) {
        return U->getType()->getScalarSizeInBits() < 64 && !isa<ConstantInt>(U) && !isKnownNonNegative(U, SimplifyQuery(X.DL));
      }))
    return false;
  if (isa<SelectInst>(I) && I->hasPoisonGeneratingFlags() && !sink().Float)
    return false;
  if (auto *C = dyn_cast<CallBase>(I)) {
    auto *II = dyn_cast<IntrinsicInst>(C);
    if (!II || (C->hasPoisonGeneratingAnnotations() && !harmless(*II)))
      return false;
    Intrinsic::ID ID = II->getIntrinsicID(); // the readers know when these have no value
    bool Known = ID == Intrinsic::abs || ID == Intrinsic::ctlz || ID == Intrinsic::cttz || ID == Intrinsic::ushl_sat || ID == Intrinsic::sshl_sat;
    if (!Known && canCreateUndefOrPoison(cast<Operator>(I), /*ConsiderFlagsAndMetadata=*/false))
      return false;
  }
  if (canCreateUndefOrPoison(cast<Operator>(I)))
    Makers.push_back(I);
  return all_of(I->operands(), [&](const Use &U) { return shown(X, E, U.get(), Seen, Makers); });
}

// Terms are simplified as they are made, and `p & false` is false although it is poison when p is. So whatever can make
// poison has to be found again below the finished terms, with its flags.
static bool kept(const Extractor &X, const Env &E, ArrayRef<int> Roots, ArrayRef<const Instruction *> Makers) {
  const Graph &G = X.G;
  DenseSet<int> Below;
  SmallVector<int, 32> Work(Roots.begin(), Roots.end());
  while (!Work.empty()) {
    int N = Work.pop_back_val();
    if (Below.insert(N).second && G[N].Op != "freeze")
      Work.append(G[N].A.begin(), G[N].A.end());
  }
  return all_of(Makers, [&](const Instruction *I) {
    return all_of(E.Map.find(I)->second, [&](int N) {
      if (G[N].Op == "not")
        N = G[N].A[0];
      bool Flagged = !I->hasPoisonGeneratingFlags() || ((G[N].Flags & Poisons) && (!isa<TruncInst>(I) || G[N].Op == "trunc"));
      return !G.isConst(N) && Flagged && Below.contains(N);
    });
  });
}

// `select a, b, false` has become `a & b`. The first does not care what b is when a is false, the second does. In more than one
// bit it stays what it was.
static int unfolded(Extractor &X, Env &E, const Value *V, int N, unsigned Depth = 0) {
  auto *S = dyn_cast<SelectInst>(V);
  if (!S || !V->getType()->isIntegerTy(1) || Depth > 8 || !E.Map.contains(V))
    return N;
  Graph &G = X.G;
  auto Side = [&](const Value *U) {
    Nodes T;
    return X.operand(U, E, T) && T.size() == 1 ? unfolded(X, E, U, T[0], Depth + 1) : -1;
  };
  int C = Side(S->getCondition()), P = Side(S->getTrueValue()), Q = Side(S->getFalseValue());
  if (C < 0 || P < 0 || Q < 0)
    return N;
  return G.mk("trunc", 1, {G.ite(C, G.mk("zext", 8, {P}), G.mk("zext", 8, {Q}))});
}

// The terms of a freeze. Of what is undef or poison it makes some value, another one than the next freeze of the same
// thing may make, and in a loop another one in every turn. So unless there is nothing to choose, each gets a number that no
// other has. Readers give a freeze a value of its own where its operand has none by its terms, and where terms do not
// say it (see `shown`) two flags do. They sit on `smax(x, lowest)`, which is x, and of which no bound is read off.
static Nodes frozen(Extractor &X, const Instruction &I, Env &E, const Nodes &A) {
  Graph &G = X.G;
  const Value *V = I.getOperand(0);
  Nodes N, Of = A;
  if (neverPoison(X, V)) {
    for (int T : A)
      N.push_back(G.mk("freeze", G[T].W, {T}));
    return N;
  }
  if (Of.size() == 1)
    Of[0] = unfolded(X, E, V, Of[0]);
  SmallPtrSet<const Value *, 16> Seen;
  SmallVector<const Instruction *, 8> Makers;
  bool Said = shown(X, E, V, Seen, Makers) && (A.size() == 1 || G[A[0]].W > 1 || Makers.empty()) && kept(X, E, Of, Makers);
  int Last = -1;
  for (const Node &T : G.N)
    if (T.Op == "freeze")
      Last = std::max(Last, T.Aux);
  bool Turning = E.Loop && X.L && !X.Entering;
  for (int T : Of) {
    unsigned W = G[T].W;
    if (Turning && G[T].Inv && X.mentionsUndef(T)) // such terms are made again later, and only what is below them counts then
      T = X.undefined(W, true);
    else if (!Said || W > 1)
      T = G.mk("smax", W, {T, G.cst(APInt::getSignedMinValue(W))}, Said ? 0u : InBounds | MaybeUndef);
    int R = G.mk("freeze", W, {T}, 0, ++Last);
    if (Turning && G[R].Op == "freeze")
      G.N[size_t(R)].Inv = false;
    N.push_back(R);
  }
  return N;
}

// What a division under Guard says about its operands. By zero it is undefined at once, not poison, and so is the lowest number by -1, also for
// the remainder. In SMT-LIB both are numbers, so whoever divides has to say it.
void Extractor::divided(int X, int Y, bool Signed, int Guard) {
  if (G.isFalse(Guard))
    return;
  const unsigned W = G[Y].W;
  auto Holds = [&](int N) {
    if (!G.isTrue(N))
      Assumes.push_back({N, Guard});
  };
  Uses.push_back({Y, Guard});
  Holds(G.mk("ne", 1, {Y, G.cst(W, 0)}));
  if (!Signed)
    return;
  int Minus = G.mk("eq", 1, {Y, G.cst(APInt::getAllOnes(W))});
  if (G.isFalse(Minus))
    return;
  Uses.push_back({X, G.land(Guard, Minus)}); // poison may be the lowest number
  Holds(G.lnot(G.land(G.mk("eq", 1, {X, G.cst(APInt::getSignedMinValue(W))}), Minus)));
}

// The index of a lane out of `Size`, made ready for comparing: it is lane J if At is Up + J. An index past the end is poison, and so is At
// then: the sum wraps although it says it does not. If every index of this width is a lane there is nothing to say. Returns how many can be named.
uint64_t Extractor::laneIndex(int &At, uint64_t Size, APInt &Up) {
  const unsigned IW = G[At].W;
  Up = APInt(IW, 0);
  if (IW < 32 && Size >= uint64_t(1) << IW)
    return uint64_t(1) << IW;
  Up -= APInt(IW, Size);
  At = G.mk("add", IW, {At, G.cst(Up)}, NUW);
  return Size;
}

bool Extractor::evalInst(const Instruction &I, Env &E, int Guard) {
  if (G.full())
    return fail(E, "too_large", "term graph", &I);
  if (auto *C = dyn_cast<CallBase>(&I); C && E.Loop && Ctx && ordinary(*C, tli()))
    return callOut(*C, Guard);
  if (Reason R = classify(I, tli()); R.Code)
    return fail(E, R.Code, R.Detail, &I);
  if (isa<LoadInst>(I) || isa<StoreInst>(I))
    return evalMemory(I, E, Guard);
  if (auto *C = dyn_cast<CallInst>(&I))
    return evalCall(*C, E, Guard);

  SmallVector<unsigned, 2> W;
  if (!widths(I.getType(), W))
    return fail(E, typeReason(I.getType()), I.getOpcodeName(), &I);
  auto Def = [&](Nodes N, const char *R = "term") {
    account(&I, R, N);
    if (I.getType()->isPointerTy())
      Pointers.insert(N[0]);
    E.Map[&I] = std::move(N);
    return true;
  };
  SmallVector<Nodes, 3> A;
  // Applies one operator to every lane; the operands have as many lanes as the result or W says.
  auto EachLane = [&](OpName Op, bool Test, unsigned Flags) {
    Nodes N;
    for (size_t J = 0; J < W.size(); ++J) {
      SmallVector<int, 2> X;
      for (auto &Y : A)
        X.push_back(Y[J]);
      const unsigned Wide = Test ? 1 : W[J];
      N.push_back(G.broken(Op, Wide, X, Flags) ? undefined(Wide, E.Loop) : G.mk(Op, Wide, X, Flags));
    }
    return Def(N);
  };
  if (!isa<GetElementPtrInst>(I))
    for (const Value *O : I.operands()) {
      A.emplace_back();
      if (!operand(O, E, A.back()))
        return false;
    }
  if (const char *Op = ieeeOpcode(I.getOpcode())) {
    unsigned Fl = Ieee | fastMath(I) | (I.getOpcode() == Instruction::UIToFP && I.hasNonNeg() ? NNeg : 0u);
    auto *C = dyn_cast<FCmpInst>(&I);
    if (!C)
      return EachLane(Op, false, Fl);
    if ((C->getPredicate() == CmpInst::FCMP_TRUE || C->getPredicate() == CmpInst::FCMP_FALSE) &&
        ((Fl & (NNaN | NInf)) || !neverPoison(*this, I.getOperand(0)) || !neverPoison(*this, I.getOperand(1))))
      return fail(E, "unsupported_op", "fcmp that asks nothing of what may be poison", &I);
    Nodes N;
    for (size_t J = 0; J < W.size(); ++J)
      N.push_back(C->getPredicate() == CmpInst::FCMP_TRUE    ? G.tru()
                  : C->getPredicate() == CmpInst::FCMP_FALSE ? G.fls()
                                                             : G.mk(Op, 1, {A[0][J], A[1][J]}, Fl, int(C->getPredicate())));
    return Def(N);
  }
  if (auto *B = dyn_cast<BinaryOperator>(&I)) {
    unsigned Fl = wrapFlags(*B);
    if (auto *P = dyn_cast<PossiblyExactOperator>(B))
      Fl |= P->isExact() ? Exact : 0u;
    if (auto *D = dyn_cast<PossiblyDisjointInst>(B))
      Fl |= D->isDisjoint() ? Disjoint : 0u;
    const char *Op;
    switch (B->getOpcode()) {
    case Instruction::Add: Op = "add"; break;
    case Instruction::Sub: Op = "sub"; break;
    case Instruction::Mul: Op = "mul"; break;
    case Instruction::UDiv: Op = "udiv"; break;
    case Instruction::SDiv: Op = "sdiv"; break;
    case Instruction::URem: Op = "urem"; break;
    case Instruction::SRem: Op = "srem"; break;
    case Instruction::Shl: Op = "shl"; break;
    case Instruction::LShr: Op = "lshr"; break;
    case Instruction::AShr: Op = "ashr"; break;
    case Instruction::And: Op = "and"; break;
    case Instruction::Or: Op = "or"; break;
    case Instruction::Xor: Op = "xor"; break;
    default: return fail(E, "unsupported_op", I.getOpcodeName(), &I);
    }
    if (E.Loop && B->isIntDivRem())
      for (size_t J = 0; J < W.size(); ++J)
        divided(A[0][J], A[1][J], B->getOpcode() == Instruction::SDiv || B->getOpcode() == Instruction::SRem, Guard);
    return EachLane(Op, false, Fl);
  }
  switch (I.getOpcode()) {
  case Instruction::ICmp: {
    auto &C = cast<ICmpInst>(I);
    const char *Op;
    switch (C.getPredicate()) {
    case CmpInst::ICMP_EQ: Op = "eq"; break;
    case CmpInst::ICMP_NE: Op = "ne"; break;
    case CmpInst::ICMP_ULT: Op = "ult"; break;
    case CmpInst::ICMP_ULE: Op = "ule"; break;
    case CmpInst::ICMP_UGT: Op = "ugt"; break;
    case CmpInst::ICMP_UGE: Op = "uge"; break;
    case CmpInst::ICMP_SLT: Op = "slt"; break;
    case CmpInst::ICMP_SLE: Op = "sle"; break;
    case CmpInst::ICMP_SGT: Op = "sgt"; break;
    case CmpInst::ICMP_SGE: Op = "sge"; break;
    default: return fail(E, "unsupported_op", "icmp predicate", &I);
    }
    return EachLane(Op, true, C.hasSameSign() ? SameSign : 0u);
  }
  case Instruction::ZExt:
    return EachLane("zext", false, I.hasNonNeg() ? NNeg : 0u);
  case Instruction::SExt:
    return EachLane("sext", false, 0);
  case Instruction::Trunc: {
    auto &T = cast<TruncInst>(I);
    const unsigned Fl = (T.hasNoUnsignedWrap() ? NUW : 0u) | (T.hasNoSignedWrap() ? NSW : 0u);
    // Back to what was extended with `nneg`, or not a negative number now: that is the number itself, and poison if it is negative.
    if (all_of(A[0], [&](int X) { return G[X].Op == "zext" && G[G[X].A[0]].W == W[0] && ((G[X].Flags & NNeg) || (Fl & NSW)); })) {
      Nodes N;
      for (int X : A[0]) {
        int Y = G[X].A[0];
        bool Low = top(Y).isNonNegative();
        N.push_back(Low ? Y : G.ite(G.mk("slt", 1, {Y, G.cst(W[0], 0)}), undefined(W[0], E.Loop), Y));
      }
      return Def(N);
    }
    return EachLane("trunc", false, Fl);
  }
  case Instruction::PtrToInt:
  case Instruction::PtrToAddr:
  case Instruction::IntToPtr:
    return Def({resize(A[0][0], W[0])});
  case Instruction::BitCast: { // lane 0 is the low end, x86 is little-endian
    unsigned From = G[A[0][0]].W, Unit = From * unsigned(A[0].size());
    if (Unit != W[0] * W.size())
      return fail(E, "unsupported_op", "bitcast", &I);
    if (Unit > MaxBits) // too wide for one term: in pieces of the wider lanes
      Unit = std::max(From, W[0]);
    if (Unit % From || Unit % W[0])
      return fail(E, "vector_op", "bitcast", &I);
    Nodes N;
    if (W[0] % From && From % W[0]) { // three of 16 bits as two of 24: each is made of the lanes that it has bits of, and of no others
      if (Unit != W[0] * W.size())
        return fail(E, "vector_op", "bitcast", &I);
      for (size_t J = 0; J < W.size(); ++J) {
        const size_t Lo = J * W[0] / From, Hi = ((J + 1) * W[0] - 1) / From;
        int X = pack(ArrayRef<int>(A[0]).slice(Lo, Hi - Lo + 1));
        if (uint64_t Skip = J * W[0] - Lo * From)
          X = G.mk("lshr", G[X].W, {X, G.cst(G[X].W, Skip)});
        N.push_back(resize(X, W[0]));
      }
      return Def(N);
    }
    for (size_t J = 0; J < A[0].size(); J += Unit / From)
      N.append(unpack(pack(ArrayRef<int>(A[0]).slice(J, Unit / From)), W[0]));
    return Def(N);
  }
  case Instruction::ExtractElement: {
    if (G.isConst(A[1][0])) { // also one that is only known here, in an inner loop turn by turn
      uint64_t K = G[A[1][0]].V.getLimitedValue();
      return Def({K < A[0].size() ? A[0][K] : undefined(W[0], E.Loop)});
    }
    // The lane that the index names, and nothing about the others: they may be poison.
    APInt Up;
    int At = A[1][0];
    uint64_t Lanes = laneIndex(At, A[0].size(), Up);
    int R = A[0][Lanes - 1];
    for (uint64_t J = Lanes - 1; J-- > 0;)
      R = G.ite(G.mk("eq", 1, {At, G.cst(Up + J)}), A[0][J], R);
    return Def({R});
  }
  case Instruction::InsertElement: {
    Nodes N = A[0];
    int At = A[2][0];
    if (!G.isConst(At)) {
      APInt Up;
      uint64_t Lanes = laneIndex(At, N.size(), Up);
      for (uint64_t J = 0; J < Lanes; ++J)
        N[J] = G.ite(G.mk("eq", 1, {At, G.cst(Up + J)}), A[1][0], N[J]);
      return Def(N);
    }
    if (uint64_t K = G[At].V.getLimitedValue(); K < N.size())
      N[K] = A[1][0];
    else
      for (int &X : N)
        X = undefined(W[0], E.Loop);
    return Def(N);
  }
  case Instruction::ShuffleVector: {
    Nodes N;
    for (int K : cast<ShuffleVectorInst>(I).getShuffleMask())
      N.push_back(K < 0                       ? undefined(W[0], E.Loop)
                  : size_t(K) < A[0].size() ? A[0][size_t(K)]
                                            : A[1][size_t(K) - A[0].size()]);
    return Def(N);
  }
  case Instruction::Freeze:
    return Def(frozen(*this, I, E, A[0]));
  case Instruction::Select: {
    Nodes N;
    for (unsigned J = 0; J < W.size(); ++J)
      N.push_back(G.ite(A[0][A[0].size() == 1 ? 0 : J], A[1][J], A[2][J], sink().Float ? fastMath(I) : 0));
    return Def(N);
  }
  case Instruction::GetElementPtr: {
    auto &GEP = cast<GEPOperator>(I);
    Nodes B;
    int Off;
    if (!operand(GEP.getPointerOperand(), E, B))
      return false;
    if (!gepOffset(GEP, E, Off))
      return fail(E, "unsupported_op", "getelementptr", &I);
    if (G.broken("gep", 64, {B[0], Off}, gepFlags(GEP)))
      return Def({undefined(64, E.Loop)}, "address");
    return Def({G.mk("gep", 64, {B[0], Off}, gepFlags(GEP))}, "address");
  }
  case Instruction::ExtractValue: {
    unsigned First, Count;
    if (!member(I.getOperand(0)->getType(), cast<ExtractValueInst>(I).getIndices(), First, Count) ||
        First + Count > A[0].size())
      return fail(E, "aggregate_value", I.getOpcodeName(), &I);
    return Def(Nodes(A[0].begin() + First, A[0].begin() + First + Count));
  }
  case Instruction::InsertValue: {
    unsigned First, Count;
    if (!member(I.getType(), cast<InsertValueInst>(I).getIndices(), First, Count) ||
        First + Count > A[0].size() || A[1].size() != Count)
      return fail(E, "aggregate_value", I.getOpcodeName(), &I);
    Nodes N = A[0];
    std::copy(A[1].begin(), A[1].end(), N.begin() + First);
    return Def(N);
  }
  default:
    return fail(E, "unsupported_op", I.getOpcodeName(), &I);
  }
}

// The range the compiler was told a value lies in, if it does. A value outside it is poison, which is not undefined behaviour yet:
// a freeze makes any number of it. Only noundef rules that out. LICM and others keep `range` and drop `noundef`.
std::optional<ConstantRange> Extractor::rangeOf(const Value *V) {
  if (!wellDefined(V))
    return std::nullopt;
  if (auto *A = dyn_cast<Argument>(V)) {
    if (Attribute At = A->getAttribute(Attribute::Range); At.isValid())
      return At.getRange();
  } else if (auto *I = dyn_cast<LoadInst>(V)) {
    if (MDNode *M = I->getMetadata(LLVMContext::MD_range))
      return getConstantRangeFromMetadata(*M);
  } else if (auto *C = dyn_cast<CallBase>(V)) {
    if (MDNode *M = C->getMetadata(LLVMContext::MD_range))
      return getConstantRangeFromMetadata(*M);
    return C->getRange();
  }
  return std::nullopt;
}

// N, which is V, lies in the range that V has. A value outside it is poison, and that is undefined behaviour at once only
// where noundef rules poison out. Rust says both of every bool, char and enum it loads, passes or returns.
void Extractor::promised(const Value *V, bool NoUndef, const Nodes &N, int Guard) {
  if (!NoUndef || N.size() != 1 || G.isConst(N[0]) || G.isFalse(Guard))
    return;
  std::optional<ConstantRange> R = rangeOf(V);
  if (!R || R->isFullSet() || R->isEmptySet() || R->getBitWidth() != G[N[0]].W)
    return;
  int X = R->getLower().isZero() ? N[0] : G.mk("sub", G[N[0]].W, {N[0], G.cst(R->getLower())});
  int Holds = G.mk("ult", 1, {X, G.cst(R->getUpper() - R->getLower())});
  if (!G.isConst(Holds))
    Assumes.push_back({Holds, Guard});
}

int Extractor::definition(int LiveInId) {
  LiveIn &X = LiveIns[size_t(LiveInId)];
  if (X.Def < 0 && !X.PhiEntry) {
    Nodes N;
    const Value *V = X.V;
    unsigned C = X.Comp;
    if (outerOperand(V, N) && C < N.size())
      LiveIns[size_t(LiveInId)].Def = N[C];
  }
  return LiveIns[size_t(LiveInId)].Def;
}

bool Extractor::outerOperand(const Value *V, Nodes &N) {
  auto It = Outer.Map.find(V);
  if (It != Outer.Map.end()) {
    N = It->second;
    return true;
  }
  return outerValue(V, N);
}

} // namespace pare
