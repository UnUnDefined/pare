// Pare layer 2C: parsers. Two rewrites for loops that read one byte per turn, inside rustc's own LLVM.
//
//   PARE_PARSERS_PLAN=<file>    lower what the plan of tools/pare_opt_parsers asks for
//   PARE_PARSERS_SURVEY=<dir>   write what could be lowered, for the planner. Changes nothing
//   PARE_PARSERS_LOG=<file>     one JSON line for every entry that was lowered or skipped, and why
//
// Without the first two the plugin adds no pass at all. It shares its machinery with pare_x86_lower.cpp, which is included
// below, and its principle: no loop is replaced. A "fast forward" performs K turns at once and enters the untouched loop
// again with its phis moved on. Every way out of the loop and every odd turn stay with the original code.
//
// RUN. In one state of a parser most bytes do nothing but move on, or are copied to the output. The first 8 turns are copies in
// front of the loop, without a counter. Behind them, if at least 16 turns are left, stands a gate in front of the next turn:
//   1. The dry run: the next turn again, the same loads in the same order, without its stores. Wherever it would leave the
//      idle path the gate gives up. So nothing is read that the loop would not have read, and tables that exist only at run
//      time are asked about the state the parser is really in.
//   2. The state must stay what it is, and every counter tells how many turns are left before it matters.
//   3. The bytes that are idle in this state: a set known now, or built from the 256 entries of the loop's own table.
//   4. The scan. It finds K, the number of idle bytes from here on. It never asks a page that the loop would not touch.
//   5. If the loop copies: exactly K bytes, after a test that input and output do not overlap in a way that matters.
//
// BITS. A loop whose state is one to three bits, each of which moves by s' = (s & k(x)) ^ c(x), 64 bytes at a time with a
// carry-less product and one addition. See `bits` below.
//
// WHY IT MAY BE BELIEVED. A plan entry is only a hint. `Walk` executes one turn for each of the 256 bytes, `Model` derives
// from it what every turn of a run does, and anything not understood leaves the function alone.
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"
#define llvmGetPassPluginInfo pareX86LowerPluginInfo // the entry of the other plugin; this one has its own
#include "pare_x86_lower.cpp"
#undef llvmGetPassPluginInfo

#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/IR/ConstantRange.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/TargetParser/X86TargetParser.h"
#include <array>
#include <bitset>
#include <map>
#include <set>

// -- kernels in assembly ------------------------------------------------------------------------------------------

// The scan of pare_x86_lower.cpp with its loop on a cache line. In: rdi = the next byte, rsi = n >= 1 turns left. Out: rax =
// k <= n, and rdi[0 .. k) are all idle. Reads blocks of 32 bytes, each inside one page that holds a byte the loop reads.
static const char kRun[] = R"pare(
    mov ecx, edi
    and ecx, 4095
    cmp ecx, 4064
    ja 2f
    vmovdqu ymm0, ymmword ptr [rdi]
    @CLASS@
    jne 5f
    lea rcx, [rdi + 32]
    and rcx, -32
    jmp 3f
2:
    mov rcx, rdi
    and rcx, -32
    vmovdqa ymm0, ymmword ptr [rcx]
    @CLASS@
    shrx eax, eax, edi
    lea rcx, [rcx + 32]
    test eax, eax
    jne 5f
    .p2align 6
3:
    mov rdx, rcx
    sub rdx, rdi
    cmp rdx, rsi
    jae 6f
    vmovdqa ymm0, ymmword ptr [rcx]
    @CLASS@
    lea rcx, [rcx + 32]
    je 3b
    tzcnt eax, eax
    add rax, rdx
    jmp 7f
5:
    tzcnt eax, eax
7:
    cmp rax, rsi
    cmova rax, rsi
    jmp 8f
6:
    mov rax, rsi
8:
)pare";

// Stop: byte == ymm3[byte & 15]. Any set of stop bytes below 0x80 with different low halves.
static const char kClass_nib[] = R"pare(
    vpshufb ymm1, ymm3, ymm0
    vpcmpeqb ymm1, ymm1, ymm0
    vpmovmskb eax, ymm1
    test eax, eax
)pare";

// Copies rsi[0 .. rdx) to rdi, rdx >= 4. Every store lies inside rdi[0 .. rdx). Right if rdi - rsi is 0 or, unsigned, at
// least rdx: then no byte is overwritten before it was read. No label 0 or 1: LLVM takes 1b for a binary number.
static const char kCopy[] = R"pare(
    cmp rdx, 32
    jb 2f
    vmovdqu ymm1, ymmword ptr [rsi + rdx - 32]
    lea rcx, [rdx - 32]
    xor eax, eax
    .p2align 6
6:
    vmovdqu ymm0, ymmword ptr [rsi + rax]
    vmovdqu ymmword ptr [rdi + rax], ymm0
    add rax, 32
    cmp rax, rcx
    jb 6b
    vmovdqu ymmword ptr [rdi + rdx - 32], ymm1
    jmp 5f
2:
    cmp edx, 16
    jb 3f
    vmovdqu xmm0, xmmword ptr [rsi]
    vmovdqu xmm1, xmmword ptr [rsi + rdx - 16]
    vmovdqu xmmword ptr [rdi], xmm0
    vmovdqu xmmword ptr [rdi + rdx - 16], xmm1
    jmp 5f
3:
    cmp edx, 8
    jb 4f
    mov rax, qword ptr [rsi]
    mov rcx, qword ptr [rsi + rdx - 8]
    mov qword ptr [rdi], rax
    mov qword ptr [rdi + rdx - 8], rcx
    jmp 5f
4:
    mov eax, dword ptr [rsi]
    mov ecx, dword ptr [rsi + rdx - 4]
    mov dword ptr [rdi], eax
    mov dword ptr [rdi + rdx - 4], ecx
5:
)pare";
static constexpr int64_t kCopyMin = 4;

static const ScanClass kNib = {"nib", kClass_nib, 1, "~{ymm0},~{ymm1}"};

namespace {
namespace parsers {

const ScanClass *classNamed(StringRef Name) {
  if (Name == kNib.Name)
    return &kNib;
  const ScanClass *C = find_if(kClasses, [&](const ScanClass &X) { return Name == X.Name; });
  return C == std::end(kClasses) ? nullptr : C;
}

// The kernels that take part in a rewrite, by content. The kernels in LLVM IR are part of the plugin's source and are
// proved as compiled; their version stands here.
std::string digest() {
  std::string All = std::string(kRun) + kCopy + kClass_nib + "ir-1";
  for (const ScanClass &C : kClasses)
    All += std::string(C.Name) + ":" + C.Text;
  return sha256(All);
}

// May this function use these? -Ctarget-cpu=native writes down every feature, and then `has` knows. -Ctarget-cpu=x86-64-v3 writes
// down only the name of the processor. Whatever was taken away explicitly stays away.
bool supports(const Function &F, std::initializer_list<const char *> Features) {
  if (has(F, Features))
    return true;
  StringRef Cpu = F.getFnAttribute("target-cpu").getValueAsString();
  if (X86::parseArchX86(Cpu, /*Only64Bit=*/true) == X86::CK_None)
    return false;
  SmallVector<StringRef, 64> Said, Usual;
  X86::getFeaturesForCPU(Cpu, Usual);
  F.getFnAttribute("target-features").getValueAsString().split(Said, ',');
  return all_of(Features, [&](const char *X) { return is_contained(Usual, StringRef(X).drop_front()) || is_contained(Said, X); }) && none_of(Said, [&](StringRef X) {
    return X.consume_front("-") && (X.starts_with("sse") || X.starts_with("ssse") || X.starts_with("avx") || any_of(Features, [&](const char *Y) { return StringRef(Y).drop_front() == X; }));
  });
}

// -- one turn, for one value of the byte --------------------------------------------------------------------------

// What is known about a value: nothing, a linear form, that it is the bit P(A, B), or that all or any of some bits are set.
struct Know {
  enum { Nothing, Linear, Compare, All, Any } Kind = Nothing;
  Lin A{APInt(1, 0)}, B{APInt(1, 0)};
  CmpInst::Predicate P = CmpInst::ICMP_EQ;
  std::vector<Know> Of;

  static Know linear(Lin L) {
    Know K;
    K.Kind = Linear, K.A = std::move(L);
    return K;
  }
  static Know constant(APInt C) { return linear(Lin(std::move(C))); }
  static Know symbol(Value *V, unsigned W) {
    Lin L(APInt(W, 0));
    L.add(V, APInt(W, 1));
    return linear(std::move(L));
  }
  static Know compare(CmpInst::Predicate P, Lin A, Lin B) {
    Know K;
    K.Kind = Compare, K.P = P, K.A = std::move(A), K.B = std::move(B);
    return K;
  }
  bool isConst() const { return Kind == Linear && A.isConst(); }
  bool isTrue() const { return isConst() && A.C.isOne(); }
  bool isFalse() const { return isConst() && A.C.isZero(); }

  Know inverted() const {
    Know K = *this;
    if (Kind == Linear)
      K.A.C += 1; // one bit wide
    else if (Kind == Compare)
      K.P = CmpInst::getInversePredicate(P);
    else if (Kind != Nothing) {
      K.Kind = Kind == All ? Any : All;
      for (Know &X : K.Of)
        X = X.inverted();
    }
    return K;
  }

  static void text(const Lin &L, raw_ostream &OS) {
    OS << L.width() << ":";
    L.C.print(OS, false);
    SmallVector<std::pair<Value *, APInt>, 4> T(L.T.begin(), L.T.end());
    llvm::sort(T, [](auto &X, auto &Y) { return X.first < Y.first; });
    for (auto &[V, K] : T) {
      OS << "+" << static_cast<const void *>(V) << "*";
      K.print(OS, false);
    }
  }
  void text(raw_ostream &OS) const {
    OS << int(Kind) << "(";
    if (Kind == Linear || Kind == Compare)
      text(A, OS);
    if (Kind == Compare)
      OS << " " << int(P) << " ", text(B, OS);
    for (const Know &X : Of)
      X.text(OS);
    OS << ")";
  }
};

// Follows one turn with the byte that `Byte` loads set to X. Where neither the byte nor the end of the loop decides which way
// to go, `Take` says it: 0 and 1 for a condition, 0 for the default of a switch and i for its i-th case.
struct Walk {
  struct Read {
    LoadInst *I;
    Know At;
    bool ByByte;     // its address contains the byte
    unsigned Before; // the number of stores that precede it in the turn
  };
  struct Write {
    StoreInst *I;
    Know At, What;
  };
  using State = SmallDenseMap<const Value *, APInt, 4>;

  static constexpr const char *Leaves = "leaves the loop";
  std::string Why;  // what was not understood. Then nothing else may be used
  unsigned More = 0; // the number of ways at the first fork that `Take` does not cover
  SmallVector<BasicBlock *, 8> Blocks;
  SmallVector<Instruction *, 32> Code;
  std::vector<Read> Reads;
  std::vector<Write> Writes;
  std::vector<Know> Needs;                             // hold in every idle turn
  SmallVector<std::pair<SelectInst *, bool>, 2> Picks; // and these conditions are like this
  std::vector<std::pair<PHINode *, Know>> Next;
  MapVector<Instruction *, std::vector<Know>> Opaque; // a value that is its own symbol -> what it is computed from

  const unsigned X;

  // With `Fold` the entries of constant tables are constants, without it they are values that the program has to look up. That
  // is the better view of a table of classes if the class is what the state decides about.
  // `State` gives header phis a value.
  Walk(const Loop &L, LoadInst *Byte, unsigned X, ArrayRef<int> Take, bool Fold, const DataLayout &DL, const State *Given = nullptr)
      : X(X), L(L), Byte(Byte), Take(Take), Fold(Fold), DL(DL), Given(Given) {
    run();
  }

  Know get(Value *V) const {
    unsigned W = widthOf(V->getType());
    if (!W || isa<UndefValue>(V)) // and poison
      return {};
    if (auto *C = dyn_cast<ConstantInt>(V))
      return Know::constant(C->getValue());
    if (isa<ConstantPointerNull>(V))
      return Know::constant(APInt(64, 0));
    if (auto *C = dyn_cast<Constant>(V)) {
      if (!V->getType()->isPointerTy())
        return {};
      APInt Off(64, 0);
      Value *Base = C->stripAndAccumulateConstantOffsets(DL, Off, /*AllowNonInbounds=*/true);
      if (!isa<GlobalVariable>(Base))
        return {};
      Know K = Know::symbol(Base, 64);
      K.A.C = Off;
      return K;
    }
    auto *I = dyn_cast<Instruction>(V);
    if (I && L.contains(I) && !(isa<PHINode>(I) && I->getParent() == L.getHeader())) {
      auto It = Known.find(V);
      return It == Known.end() ? Know() : It->second;
    }
    if (Given)
      if (auto It = Given->find(V); It != Given->end())
        return Know::constant(It->second);
    if (V->getType()->isPointerTy()) { // two places in one object, computed in front of the loop: the same base
      APInt Off(64, 0);
      Value *Base = V->stripAndAccumulateConstantOffsets(DL, Off, /*AllowNonInbounds=*/true);
      if (Base != V && Base->getType() == V->getType() && !isa<Constant>(Base)) {
        Know K = Know::symbol(Base, 64);
        K.A.C = Off;
        return K;
      }
    }
    return Know::symbol(V, W);
  }

  // Everything an idle turn does except for the way it takes and what it needs.
  std::string effects() const {
    std::string S;
    raw_string_ostream OS(S);
    for (auto &[P, K] : Next)
      OS << "n", K.text(OS);
    for (const Write &W : Writes) {
      OS << "w", W.At.text(OS);
      if (W.What.isConst() && W.What.A.width() == 8 && W.What.A.C == X)
        OS << "x";
      else
        W.What.text(OS);
    }
    return S;
  }
  std::string way() const {
    std::string S;
    raw_string_ostream OS(S);
    for (BasicBlock *B : Blocks)
      OS << static_cast<const void *>(B) << ",";
    for (const Know &K : Needs)
      OS << "?", K.text(OS);
    for (const Read &R : Reads) {
      OS << "r" << static_cast<const void *>(R.I);
      Know At = R.At;
      if (R.ByByte && At.Kind == Know::Linear)
        At.A.C -= X;
      At.text(OS);
    }
    for (auto &[I, Of] : Opaque) {
      OS << "o" << static_cast<const void *>(I);
      for (const Know &K : Of)
        K.text(OS);
    }
    return S;
  }

private:
  const Loop &L;
  LoadInst *Byte;
  ArrayRef<int> Take;
  bool Fold;
  const DataLayout &DL;
  const State *Given;
  DenseMap<const Value *, Know> Known;
  SmallPtrSet<const Value *, 2> Born; // allocas that begin or end their life in the turn

  bool fail(const Twine &T) {
    if (Why.empty())
      Why = T.str();
    return false;
  }

  // Whether the byte takes part in an address.
  bool byByte(const Value *V, unsigned Depth = 0) const {
    if (V == Byte)
      return true;
    auto *I = dyn_cast<Instruction>(V);
    if (!I || Depth > 6 || !L.contains(I) || isa<PHINode, LoadInst>(I))
      return false;
    return any_of(I->operands(), [&](const Value *O) { return byByte(O, Depth + 1); });
  }

  std::optional<int> choose(unsigned Ways) {
    if (!Take.empty()) {
      int R = Take.front();
      Take = Take.drop_front();
      if (R >= 0 && unsigned(R) < Ways)
        return R;
      fail("no such way at a fork");
      return std::nullopt;
    }
    More = Ways;
    fail("a fork");
    return std::nullopt;
  }

  bool require(const Know &C, bool Is) {
    Know K = Is ? C : C.inverted();
    if (K.isConst())
      return K.isTrue() || fail("a condition that cannot hold");
    switch (K.Kind) {
    case Know::Linear: // one bit: it is 1
      Needs.push_back(Know::compare(CmpInst::ICMP_EQ, K.A, Lin(APInt(1, 1))));
      return true;
    case Know::Compare:
      Needs.push_back(K);
      return true;
    case Know::All:
      return all_of(K.Of, [&](const Know &X) { return require(X, true); });
    case Know::Any:
      return fail("a branch with more than one reason");
    case Know::Nothing:
      break;
    }
    return fail("a branch on something that is not known");
  }

  static Know join(decltype(Know::Kind) Kind, Know A, Know B) {
    if (A.Kind == Know::Nothing || B.Kind == Know::Nothing)
      return {};
    for (auto [X, Y] : {std::pair(&A, &B), std::pair(&B, &A)})
      if (X->isConst())
        return X->isTrue() == (Kind == Know::All) ? *Y : *X;
    Know K;
    K.Kind = Kind;
    for (Know *Y : {&A, &B})
      if (Y->Kind == Kind)
        K.Of.insert(K.Of.end(), Y->Of.begin(), Y->Of.end());
      else
        K.Of.push_back(*Y);
    return K;
  }

  Know compare(CmpInst::Predicate P, const Know &A, const Know &B) const {
    if (A.Kind != Know::Linear || B.Kind != Know::Linear)
      return {};
    if (A.isConst() && B.isConst())
      return Know::constant(APInt(1, ICmpInst::compare(A.A.C, B.A.C, P)));
    Lin D = A.A.minus(B.A);
    if (D.isConst() && ICmpInst::isEquality(P))
      return Know::constant(APInt(1, D.C.isZero() == (P == CmpInst::ICMP_EQ)));
    return Know::compare(P, A.A, B.A);
  }

  Know gep(GEPOperator &G) const {
    Know Base = get(G.getPointerOperand());
    SmallMapVector<Value *, APInt, 4> Var;
    APInt Off(64, 0);
    if (Base.Kind != Know::Linear || !G.collectOffset(DL, 64, Var, Off))
      return {};
    Base.A.C += Off;
    for (auto &[V, Scale] : Var) {
      Know X = get(V);
      if (X.Kind != Know::Linear || (X.A.width() != 64 && !X.isConst()))
        return {};
      Base.A.add(X.A.width() == 64 ? X.A : Lin(X.A.C.sextOrTrunc(64)), Scale);
    }
    return Base;
  }

  // A value that is a function of its operands but no linear form: a symbol of its own.
  Know opaque(Instruction &I) {
    std::vector<Know> Of;
    for (Value *V : I.operands())
      if (auto *F = dyn_cast<Function>(V); !F) {
        Of.push_back(get(V));
        if (Of.back().Kind == Know::Nothing)
          return {};
      }
    Opaque[&I] = std::move(Of);
    return Know::symbol(&I, widthOf(I.getType()));
  }

  Know eval(Instruction &I) {
    unsigned W = widthOf(I.getType());
    if (!W)
      return {};
    if (auto *G = dyn_cast<GEPOperator>(&I))
      return gep(*G);
    auto Op = [&](unsigned N) { return get(I.getOperand(N)); };
    if (auto *C = dyn_cast<ICmpInst>(&I)) {
      Know K = compare(C->getPredicate(), Op(0), Op(1));
      return K;
    }
    // With nothing but constants this is LLVM's own constant folder. Poison is not a constant.
    SmallVector<Constant *, 3> Ops;
    for (Value *V : I.operands()) {
      Know K = get(V);
      if (auto *C = dyn_cast<Function>(V))
        Ops.push_back(C);
      else if (K.isConst() && V->getType()->isIntegerTy())
        Ops.push_back(ConstantInt::get(V->getContext(), K.A.C));
      else
        break;
    }
    if (Ops.size() == I.getNumOperands()) {
      if (auto *C = dyn_cast_or_null<ConstantInt>(ConstantFoldInstOperands(&I, Ops, DL)))
        return Know::constant(C->getValue());
      return {};
    }
    switch (I.getOpcode()) {
    case Instruction::Or:
      if (W == 1)
        return join(Know::Any, Op(0), Op(1));
      if (!cast<PossiblyDisjointInst>(I).isDisjoint())
        return opaque(I);
      [[fallthrough]]; // without a common bit it is a sum
    case Instruction::Add:
    case Instruction::Sub: {
      Know A = Op(0), B = Op(1);
      if (A.Kind != Know::Linear || B.Kind != Know::Linear)
        return {};
      A.A.add(B.A, I.getOpcode() == Instruction::Sub ? APInt::getAllOnes(W) : APInt(W, 1));
      return A;
    }
    case Instruction::And:
      return W == 1 ? join(Know::All, Op(0), Op(1)) : opaque(I);
    case Instruction::Xor: {
      Know A = Op(0), B = Op(1);
      if (W == 1 && B.isConst())
        return B.isTrue() ? A.inverted() : A;
      return opaque(I);
    }
    case Instruction::Mul:
    case Instruction::Shl: {
      Know A = Op(0), B = Op(1);
      if (A.Kind != Know::Linear || !B.isConst() || (I.getOpcode() == Instruction::Shl && B.A.C.uge(W)))
        return opaque(I);
      Lin R(APInt(W, 0));
      R.add(A.A, I.getOpcode() == Instruction::Shl ? APInt(W, 1).shl(B.A.C) : B.A.C);
      return Know::linear(R);
    }
    case Instruction::Trunc: {
      Know A = Op(0);
      return A.Kind == Know::Linear ? Know::linear(A.A.trunc(W)) : Know();
    }
    case Instruction::PtrToInt:
      return W == 64 ? Op(0) : Know();
    case Instruction::Freeze: // of a value that is not poison it is the value; of poison it may be anything, so this too
      return Op(0);
    case Instruction::Select: {
      Know C = Op(0), A = Op(1), B = Op(2);
      if (C.isConst())
        return C.isTrue() ? A : B;
      if (W == 1 && B.isFalse())
        return join(Know::All, C, A);
      if (W == 1 && A.isTrue())
        return join(Know::Any, C, B);
      if (A.Kind == Know::Linear && B.Kind == Know::Linear && A.A == B.A)
        return A;
      if (C.Kind == Know::Nothing)
        return {};
      auto D = choose(2);
      if (!D || !require(C, *D))
        return {};
      Picks.push_back({cast<SelectInst>(&I), *D != 0});
      return *D ? A : B;
    }
    case Instruction::ZExt:
    case Instruction::SExt:
    case Instruction::LShr:
    case Instruction::AShr:
    case Instruction::UDiv:
    case Instruction::URem:
    case Instruction::Call: // `harmless`, and a function of its operands
      return opaque(I);
    default:
      return {};
    }
  }

  // A load that yields the same for the whole turn: the last store to the same address, a constant, or a symbol.
  Know load(LoadInst &I, const Know &At, bool ByByte) {
    unsigned W = widthOf(I.getType());
    if (!W || At.Kind != Know::Linear)
      return {};
    for (const Write &S : reverse(Writes))
      if (S.At.Kind == Know::Linear && S.At.A == At.A)
        return S.I->getValueOperand()->getType() == I.getType() ? S.What : Know();
    if (At.A.T.size() == 1 && At.A.T[0].second.isOne() && (Fold || !ByByte))
      if (auto *G = dyn_cast<GlobalVariable>(At.A.T[0].first); G && G->isConstant() && G->hasDefinitiveInitializer()) {
        if (auto *C = dyn_cast_or_null<ConstantInt>(ConstantFoldLoadFromConst(G->getInitializer(), I.getType(), At.A.C, DL)))
          return Know::constant(C->getValue());
        return {};
      }
    for (const Read &R : Reads) // the same address again, and no store to it in between
      if (R.I != &I && R.I->getType() == I.getType() && R.At.Kind == Know::Linear && R.At.A == At.A && R.I != Byte)
        if (auto It = Known.find(R.I); It != Known.end())
          return It->second;
    return Know::symbol(&I, W);
  }

  bool call(CallInst &C) {
    if (auto *I = dyn_cast<IntrinsicInst>(&C))
      switch (I->getIntrinsicID()) {
      case Intrinsic::lifetime_start:
      case Intrinsic::lifetime_end:
        Born.insert(getUnderlyingObject(I->getArgOperand(0)));
        return true;
      case Intrinsic::assume:
      case Intrinsic::experimental_noalias_scope_decl:
      case Intrinsic::donothing:
        return true;
      default:
        if (I->doesNotAccessMemory() && I->willReturn() && I->doesNotThrow() && !I->isConvergent()) {
          Known[I] = eval(*I);
          return true;
        }
      }
    return fail("a call");
  }

  bool run() {
    BasicBlock *H = L.getHeader(), *B = H, *From = nullptr;
    SmallPtrSet<BasicBlock *, 16> Seen;
    for (;;) {
      if (!Seen.insert(B).second)
        return fail("a turn passes a block twice");
      Blocks.push_back(B);
      for (Instruction &I : *B) {
        Code.push_back(&I);
        if (auto *P = dyn_cast<PHINode>(&I)) {
          if (B != H)
            Known[P] = get(P->getIncomingValueForBlock(From));
          continue;
        }
        if (I.isTerminator())
          break;
        if (auto *X = dyn_cast<LoadInst>(&I)) {
          if (!X->isSimple() || X->getPointerAddressSpace())
            return fail("a load that is atomic or volatile");
          Read R{X, get(X->getPointerOperand()), byByte(X->getPointerOperand()), unsigned(Writes.size())};
          Know V = X == Byte ? Know::constant(APInt(8, this->X)) : load(*X, R.At, R.ByByte);
          Reads.push_back(std::move(R));
          Known[X] = std::move(V);
        } else if (auto *X = dyn_cast<StoreInst>(&I)) {
          if (!X->isSimple() || X->getPointerAddressSpace())
            return fail("a store that is atomic or volatile");
          Writes.push_back({X, get(X->getPointerOperand()), get(X->getValueOperand())});
        } else if (auto *C = dyn_cast<CallInst>(&I)) {
          if (!call(*C))
            return false;
        } else if (I.mayReadOrWriteMemory() || I.mayThrow() || !I.willReturn())
          return fail("an instruction with side effects");
        else if (!I.getType()->isVoidTy()) {
          Known[&I] = eval(I);
          if (!Why.empty())
            return false;
        }
      }
      BasicBlock *To = nullptr;
      Instruction *T = B->getTerminator();
      if (auto *U = dyn_cast<UncondBrInst>(T))
        To = U->getSuccessor(0);
      else if (auto *C = dyn_cast<CondBrInst>(T)) {
        Know V = get(C->getCondition());
        BasicBlock *Yes = C->getSuccessor(0), *No = C->getSuccessor(1);
        bool Is;
        if (V.isConst())
          Is = V.isTrue();
        else if (V.Kind == Know::Nothing)
          return fail("a branch on something that is not known");
        else {
          if (L.contains(Yes) != L.contains(No))
            Is = L.contains(Yes);
          else if (auto D = choose(2))
            Is = *D != 0;
          else
            return false;
          if (!require(V, Is))
            return false;
        }
        To = Is ? Yes : No;
      } else if (auto *S = dyn_cast<SwitchInst>(T)) {
        Know V = get(S->getCondition());
        if (V.isConst())
          To = S->findCaseValue(ConstantInt::get(S->getContext(), V.A.C))->getCaseSuccessor();
        else if (V.Kind != Know::Linear || S->getNumCases() > 16)
          return fail("a branch on something that is not known");
        else {
          auto D = choose(S->getNumCases() + 1);
          if (!D)
            return false;
          int N = 0;
          for (auto &Case : S->cases())
            if (++N == *D || *D == 0) {
              if (!require(compare(*D ? CmpInst::ICMP_EQ : CmpInst::ICMP_NE, V, Know::constant(Case.getCaseValue()->getValue())), true))
                return false;
              if (*D)
                To = Case.getCaseSuccessor();
            }
          if (!*D)
            To = S->getDefaultDest();
        }
      } else
        return fail("an unusual end of a block");
      if (!L.contains(To))
        return fail(Leaves);
      From = B;
      if (To == H)
        break;
      B = To;
    }
    for (PHINode &P : H->phis())
      Next.push_back({&P, get(P.getIncomingValueForBlock(From))});
    if (any_of(Reads, [&](const Read &R) { return Born.count(getUnderlyingObject(R.I->getPointerOperand())); }) ||
        any_of(Writes, [&](const Write &R) { return Born.count(getUnderlyingObject(R.I->getPointerOperand())); }))
      return fail("memory that lives for a part of the turn");
    return true;
  }
};

// The turns t = 0, 1, ... for which P(A, B) is certain to hold, as `Bound` counts them.
std::optional<Bound> bound(const Know &K, function_ref<std::optional<APInt>(const Lin &)> step) {
  Exit E{CmpInst::getInversePredicate(K.P), K.A, K.B};
  auto DA = step(E.A), DB = step(E.B);
  if (!DA || !DB)
    return std::nullopt;
  if (DA->isZero() && DB->isZero())
    return Bound{Bound::Invariant, E, *DA};
  if (E.P == CmpInst::ICMP_EQ) { // A - B walks towards 0
    Lin D = E.A.minus(E.B), Zero(APInt(D.width(), 0));
    APInt Per = *DA - *DB;
    if (Per.isZero())
      return Bound{Bound::Invariant, E, Per};
    if (Per.isNegative())
      return Bound{Bound::Equal, Exit{E.P, D, Zero}, -Per};
    return Bound{Bound::Equal, Exit{E.P, Zero.minus(D), Zero}, Per};
  }
  if (!CmpInst::isUnsigned(E.P))
    return std::nullopt;
  if (DA->isZero()) {
    std::swap(E.A, E.B), std::swap(DA, DB);
    E.P = CmpInst::getSwappedPredicate(E.P);
  }
  if (!DB->isZero())
    return std::nullopt;
  bool Falls = DA->isNegative(), Below = E.P == CmpInst::ICMP_ULT || E.P == CmpInst::ICMP_ULE;
  if (Falls != Below)
    return std::nullopt;
  return Bound{Falls ? Bound::Down : Bound::Up, E, Falls ? -*DA : *DA, E.P == CmpInst::ICMP_ULT || E.P == CmpInst::ICMP_UGT};
}

// -- what all turns of a run have in common -----------------------------------------------------------------------

// Derived from the turn of one byte. It holds for every byte whose turn has the same `effects`, and if `Dry` the same `way`.
struct Model {
  struct Pair { // memory that must not overlap, to be tested by the program
    Lin A, B;
    uint64_t SizeA, SizeB; // 0: as many bytes as are skipped
    bool Forward;          // B is read at the pace at which A is written: 0 or at least K bytes ahead is enough
  };

  const Walk &W;
  Loop &L;
  std::string Why;
  Steps Moves;                                // every header phi
  std::vector<std::pair<Know, Value *>> Held; // a value of the dry run that must be equal to this symbol, so that it stays
  std::vector<Bound> Bounds;
  std::vector<const Walk::Read *> Tables; // indexed by the byte: they must give all bytes of the run the same value
  std::vector<const Walk::Write *> Cells; // the last store to each address that stays the same
  const Walk::Write *Out = nullptr;       // the store that copies
  const Walk::Read *In = nullptr;
  std::vector<Pair> Apart;
  bool Dry = false;

  Model(const Walk &W, Loop &L, LoadInst *Byte, BatchAAResults &AA, const DataLayout &DL) : W(W), L(L), Byte(Byte), AA(AA), DL(DL) { build(); }

  // How much a form changes per turn. Nothing if that is not the same every turn.
  std::optional<APInt> step(const Lin &X) {
    APInt R(X.width(), 0);
    for (auto &[V, K] : X.T) {
      auto S = symbol(V);
      if (!S || S->getBitWidth() < X.width())
        return std::nullopt;
      R += S->zextOrTrunc(X.width()) * K;
    }
    return R;
  }

  bool isUsed(const Value *V) const { return Used.count(V); }

private:
  LoadInst *Byte;
  BatchAAResults &AA;
  const DataLayout &DL;
  DenseMap<Value *, std::optional<APInt>> Step;
  DenseSet<const Value *> Used;

  bool fail(const Twine &T) {
    if (Why.empty())
      Why = T.str();
    return false;
  }

  bool still(const Know &K) {
    auto Zero = [&](const Lin &X) {
      auto S = step(X);
      return S && S->isZero();
    };
    switch (K.Kind) {
    case Know::Nothing:
      return false;
    case Know::Linear:
      return Zero(K.A);
    case Know::Compare:
      return Zero(K.A) && Zero(K.B);
    default:
      return all_of(K.Of, [&](const Know &X) { return still(X); });
    }
  }

  std::optional<APInt> symbol(Value *V) {
    unsigned W0 = widthOf(V->getType());
    auto *I = dyn_cast<Instruction>(V);
    if (!I || !L.contains(I))
      return APInt(W0, 0);
    if (auto It = Step.find(V); It != Step.end())
      return It->second;
    Step[V] = std::nullopt; // while it is computed, and for good if it is not understood
    std::optional<APInt> R;
    if (auto *X = dyn_cast<LoadInst>(I)) {
      auto Read = find_if(W.Reads, [&](const Walk::Read &R) { return R.I == X; });
      if (Read == W.Reads.end() || Read->At.Kind != Know::Linear)
        return std::nullopt;
      Lin At = Read->At.A;
      auto Walks = step(At);
      if (!Walks || !Walks->isZero())
        return std::nullopt;
      R = APInt(W0, 0);
      if (!Read->ByByte)
        for (const Walk::Write &S : W.Writes)
          if (S.At.Kind == Know::Linear && S.At.A == At) { // the last one counts
            R = std::nullopt;
            if (S.What.Kind != Know::Linear)
              continue;
            Lin D = S.What.A;
            if (D.width() != W0)
              continue;
            D.add(V, APInt::getAllOnes(W0));
            if (D.isConst())
              R = D.C;
            else if (auto Still = step(S.What.A); Still && Still->isZero())
              R = *Still, Held.push_back({S.What, V});
          }
    } else if (auto It = W.Opaque.find(I); It != W.Opaque.end()) {
      if (all_of(It->second, [&](const Know &K) { return still(K); }))
        R = APInt(W0, 0);
    }
    return Step[V] = R;
  }

  void use(const Lin &X) {
    for (auto &[V, K] : X.T) {
      auto *I = dyn_cast<Instruction>(V);
      if (!I || !L.contains(I) || !Used.insert(V).second || isa<PHINode>(I))
        continue;
      Dry = true;
      if (auto It = W.Opaque.find(I); It != W.Opaque.end())
        for (const Know &K : It->second)
          use(K);
      for (const Walk::Read &R : W.Reads)
        if (R.I == I)
          use(R.At);
    }
  }
  void use(const Know &K) {
    if (K.Kind == Know::Linear || K.Kind == Know::Compare)
      use(K.A);
    if (K.Kind == Know::Compare)
      use(K.B);
    for (const Know &X : K.Of)
      use(X);
  }

  std::optional<Bound> bound(const Know &K) {
    return parsers::bound(K, [&](const Lin &X) { return step(X); });
  }

  struct Area {
    Lin At;
    uint64_t Size; // 0: one byte per turn
    Value *Pointer;
  };

  // Known now, for any two turns of the run.
  bool apart(const Area &X, const Area &Y) {
    if (AA.isNoAlias(MemoryLocation::getBeforeOrAfter(X.Pointer), MemoryLocation::getBeforeOrAfter(Y.Pointer)))
      return true;
    if (!X.Size || !Y.Size)
      return false;
    Lin D = Y.At.minus(X.At); // must lie in [size of X, 2^64 - size of Y]
    ConstantRange R(D.C);
    for (auto &[V, K] : D.T) {
      if (V->getType()->isPointerTy())
        return false;
      ConstantRange One = ConstantRange::fromKnownBits(computeKnownBits(V, DL), /*IsSigned=*/false);
      if (One.getBitWidth() != 64)
        return false;
      R = R.add(One.multiply(ConstantRange(K)));
    }
    return ConstantRange(APInt(64, X.Size), APInt(64, 0) - Y.Size + 1).contains(R);
  }

  bool build() {
    for (auto &[P, K] : W.Next) {
      unsigned N = widthOf(P->getType());
      if (!N || K.Kind != Know::Linear)
        return fail("a value changes in a way that is not known");
      Lin D = K.A;
      D.add(P, APInt::getAllOnes(N));
      Step[P] = D.isConst() ? D.C : APInt(N, 0);
      Moves.push_back({P, *Step[P]});
      if (!D.isConst())
        Held.push_back({K, P});
    }
    for (size_t I = 0; I < Held.size(); ++I) // `step` may add to the list
      if (!still(Know(Held[I].first)))
        return fail("a value is neither a counter nor stays what it is");

    for (const Walk::Read &R : W.Reads)
      if (R.I == Byte)
        In = &R;
    if (!In || !isPlace(In->At))
      return fail("the address of the byte is not known");
    if (auto S = step(In->At.A); !S || !S->isOne())
      return fail("the loop does not walk forward byte by byte");
    use(In->At);

    for (const Know &K : W.Needs) {
      auto B = bound(K);
      if (!B)
        return fail("a condition that ends the run in a turn that cannot be computed");
      use(K);
      if (none_of(Bounds, [&](const Bound &X) { return X.E == B->E; }))
        Bounds.push_back(*B);
    }
    Dry |= !W.Picks.empty();
    for (auto &[P, K] : W.Next)
      use(K);

    for (const Walk::Write &S : W.Writes) {
      auto By = isPlace(S.At) ? step(S.At.A) : std::nullopt;
      Type *T = S.I->getValueOperand()->getType();
      if (!By)
        return fail("a store to an address that is not known");
      use(S.At);
      if (By->isZero()) {
        if (!widthOf(T) || widthOf(T) % 8 || S.What.Kind != Know::Linear || !step(S.What.A))
          return fail("a store of a value that is not known");
        use(S.What);
        erase_if(Cells, [&](const Walk::Write *X) { return X->At.A == S.At.A; });
        Cells.push_back(&S);
      } else if (By->isOne() && T->isIntegerTy(8) && S.What.isConst()) {
        if (Out)
          return fail("two stores that move");
        Out = &S;
      } else
        return fail("a store that is no copy of the byte");
    }

    for (const Walk::Read &R : W.Reads)
      if (Used.count(R.I) && R.ByByte) {
        if (!R.I->getType()->isIntegerTy(8))
          return fail("a table with entries of more than one byte");
        Tables.push_back(&R);
      }
    return memory();
  }

public:
  static bool isPlace(const Know &K) {
    Val V;
    if (K.Kind == Know::Linear)
      V = Val::linear(K.A);
    return isAddress(V);
  }

private:
  uint64_t sizeOf(Type *T) const { return DL.getTypeStoreSize(T).getFixedValue(); }

  bool memory() {
    auto Of = [&](const Walk::Read &R) -> Area {
      if (&R == In)
        return {R.At.A, 0, R.I->getPointerOperand()};
      Lin At = R.At.A;
      if (R.ByByte)
        At.C -= W.X;
      return {At, R.ByByte ? 256 : sizeOf(R.I->getType()), R.I->getPointerOperand()};
    };
    std::vector<Area> Stores;
    for (const Walk::Write &S : W.Writes)
      Stores.push_back({S.At.A, &S == Out ? 0 : sizeOf(S.I->getValueOperand()->getType()), S.I->getPointerOperand()});

    for (unsigned I = 0; I < Stores.size(); ++I) {
      for (unsigned J = 0; J < I; ++J) {
        if (Stores[I].At == Stores[J].At) {
          if (Stores[I].Size != Stores[J].Size)
            return fail("two stores of different sizes to one address");
          continue;
        }
        if (!apart(Stores[I], Stores[J]))
          Apart.push_back({Stores[I].At, Stores[J].At, Stores[I].Size, Stores[J].Size, false});
      }
      for (const Walk::Read &R : W.Reads) {
        if (&R != In && !Used.count(R.I))
          continue; // nobody looks at it
        Area A = Of(R);
        if (A.At == Stores[I].At && A.Size == Stores[I].Size && A.Size)
          continue; // `Walk` has passed the value on, and `symbol` from turn to turn
        if (apart(Stores[I], A))
          continue;
        if (I < R.Before && &R != In) // the dry run leaves the store out, and what it reads decides where it reads next
          return fail("a load that may see a store of the same turn");
        if (I < R.Before)
          return fail("the byte may be one that the same turn has written");
        Apart.push_back({Stores[I].At, A.At, Stores[I].Size, A.Size, &R == In && Stores[I].Size == 0});
      }
    }
    return true;
  }
};

// -- RUN ----------------------------------------------------------------------------------------------------------

using Bytes = std::bitset<256>;
using IR = IRBuilder<>;

bool skipsByte(StringRef Class, ArrayRef<std::string> T, unsigned B) {
  if (Class == kNib.Name)
    return (B < 128 ? uint8_t(T[0][B & 15]) : 0) != B;
  return skips(Class, T, B);
}

// The rows of class `full` for "not idle", where idle is: the entry of the table is `Want`, and `Never` does not have the byte.
// A row has one bit per high half for each low half; the first row is for bytes below 0x80. Both are in both lanes.
std::pair<Value *, Value *> rows(IR &B, Value *Table, Value *Want, const Bytes &Never) {
  auto *V32 = FixedVectorType::get(B.getInt8Ty(), 32);
  Value *All = B.CreateVectorSplat(32, Want), *Row[2];
  SmallVector<int, 32> Swap;
  for (int I = 0; I < 32; ++I)
    Swap.push_back(I ^ 16);
  for (unsigned Half = 0; Half < 2; ++Half) {
    Value *Sum = nullptr;
    for (unsigned J = 0; J < 4; ++J) {
      Value *Entries = B.CreateAlignedLoad(V32, B.CreateConstGEP1_64(B.getInt8Ty(), Table, 128 * Half + 32 * J), Align(1));
      SmallVector<uint8_t, 32> Bit;
      for (unsigned I = 0; I < 32; ++I)
        Bit.push_back(uint8_t(1 << (2 * J + (I >= 16))));
      Value *Stop = B.CreateAnd(B.CreateSExt(B.CreateICmpNE(Entries, All), V32), ConstantDataVector::get(B.getContext(), Bit));
      Sum = Sum ? B.CreateOr(Sum, Stop) : Stop;
    }
    Sum = B.CreateOr(Sum, B.CreateShuffleVector(Sum, Swap));
    SmallVector<uint8_t, 32> Fixed(32, 0);
    for (unsigned I = 0; I < 128; ++I)
      if (Never[128 * Half + I])
        Fixed[I & 15] |= uint8_t(1 << (I >> 4)), Fixed[16 + (I & 15)] |= uint8_t(1 << (I >> 4));
    Row[Half] = B.CreateOr(Sum, ConstantDataVector::get(B.getContext(), Fixed)); // folds away for zeros
  }
  return {Row[0], Row[1]};
}

CallInst *assembly(IR &B, StringRef Text, Type *Result, ArrayRef<Value *> Args, StringRef Constraints) {
  SmallVector<Type *, 8> Types;
  for (Value *V : Args)
    Types.push_back(V->getType());
  auto *T = FunctionType::get(Result, Types, false);
  // Marked as touching memory, so that nothing moves across it.
  CallInst *C = B.CreateCall(T, InlineAsm::get(T, Text, (Constraints + ",~{memory},~{dirflag},~{fpsr},~{flags}").str(), /*hasSideEffects=*/true, false, InlineAsm::AD_Intel), Args);
  C->setDoesNotThrow();
  C->addFnAttr(Attribute::WillReturn);
  return C;
}

// k: the first k <= Turns bytes at From are idle.
Value *findStop(IR &B, const ScanClass &C, ArrayRef<Value *> Tables, Value *From, Value *Turns) {
  std::string Text = kRun, Constraints = "={rax},{rdi},{rsi}";
  for (size_t At; (At = Text.find("@CLASS@")) != std::string::npos;)
    Text.replace(At, 7, C.Text);
  SmallVector<Value *, 8> Args{From, Turns};
  for (unsigned I = 0; I < Tables.size(); ++I) {
    Args.push_back(Tables[I]);
    Constraints += ",{ymm" + std::to_string(3 + I) + "}";
  }
  return assembly(B, Text, B.getInt64Ty(), Args, Constraints + ",~{rcx},~{rdx}," + C.Clobber);
}

void copyBytes(IR &B, Value *To, Value *From, Value *Count) {
  assembly(B, kCopy, B.getVoidTy(), {To, From, Count}, "{rdi},{rsi},{rdx},~{rax},~{rcx},~{ymm0},~{ymm1}");
}

Constant *lanes(IR &B, StringRef Row) {
  SmallVector<uint8_t, 32> V;
  for (unsigned I = 0; I < 32; ++I)
    V.push_back(uint8_t(Row[I & 15]));
  return ConstantDataVector::get(B.getContext(), V);
}

std::optional<SmallVector<int, 4>> numbers(StringRef S) {
  SmallVector<int, 4> R;
  SmallVector<StringRef, 4> Parts;
  if (!S.empty())
    S.split(Parts, ',');
  for (StringRef P : Parts) {
    int N;
    if (P.getAsInteger(10, N))
      return std::nullopt;
    R.push_back(N);
  }
  return R;
}

// The instructions of a turn that its way and its results depend on.
SmallPtrSet<Instruction *, 32> needed(const Walk &W, const Model &M, const Loop &L) {
  SmallPtrSet<Instruction *, 32> Need;
  SmallVector<Value *, 16> Todo;
  DenseMap<BasicBlock *, BasicBlock *> Before;
  for (unsigned I = 0; I < W.Blocks.size(); ++I) {
    if (I)
      Before[W.Blocks[I]] = W.Blocks[I - 1];
    Instruction *T = W.Blocks[I]->getTerminator();
    if (auto *C = dyn_cast<CondBrInst>(T))
      Todo.push_back(C->getCondition());
    else if (auto *S = dyn_cast<SwitchInst>(T))
      Todo.push_back(S->getCondition());
  }
  for (auto &[S, Is] : W.Picks)
    Todo.push_back(S->getCondition());
  for (Instruction *I : W.Code)
    if (M.isUsed(I))
      Todo.push_back(I);
  while (!Todo.empty()) {
    auto *I = dyn_cast<Instruction>(Todo.pop_back_val());
    if (!I || !L.contains(I) || !Need.insert(I).second)
      continue;
    if (auto *P = dyn_cast<PHINode>(I)) {
      if (P->getParent() != L.getHeader())
        Todo.push_back(P->getIncomingValueForBlock(Before.lookup(P->getParent())));
      continue;
    }
    if (isa<LoadInst>(I))
      for (const Walk::Read &R : W.Reads)
        if (R.I == I)
          for (unsigned J = R.Before; J-- > 0;)
            if (W.Writes[J].At.A == R.At.A) {
              Todo.push_back(W.Writes[J].I->getValueOperand());
              break;
            }
    append_range(Todo, I->operands());
  }
  return Need;
}

// The next turn along the way of `W`, without its stores. `B` stands in an open block and ends in one that is reached only if
// the turn goes that way. `Map` gets the values. Every load is one that the loop itself would do next.
void dryRun(IR &B, const Walk &W, const SmallPtrSetImpl<Instruction *> &Need, BasicBlock *Header, BasicBlock *No, DenseMap<Value *, Value *> &Map) {
  auto Now = [&](Value *V) {
    auto It = Map.find(V);
    return It == Map.end() ? V : It->second;
  };
  Function *F = B.GetInsertBlock()->getParent();
  for (unsigned N = 0; N < W.Blocks.size(); ++N) {
    BasicBlock *Old = W.Blocks[N], *From = !N ? nullptr : W.Blocks[N - 1], *To = N + 1 < W.Blocks.size() ? W.Blocks[N + 1] : Header;
    if (Old != Header) {
      SmallVector<std::pair<PHINode *, Value *>, 4> Values;
      for (PHINode &P : Old->phis())
        if (Need.count(&P))
          Values.push_back({&P, Now(P.getIncomingValueForBlock(From))});
      for (auto &[P, V] : Values)
        Map[P] = V;
    }
    for (Instruction &I : *Old) {
      if (isa<PHINode>(I) || I.isTerminator() || !Need.count(&I))
        continue;
      if (auto *X = dyn_cast<LoadInst>(&I)) {
        Value *Passed = nullptr;
        for (const Walk::Read &R : W.Reads)
          if (R.I == X)
            for (unsigned J = R.Before; J-- > 0 && !Passed;)
              if (W.Writes[J].At.A == R.At.A)
                Passed = W.Writes[J].I->getValueOperand();
        if (Passed) {
          Map[X] = Now(Passed);
          continue;
        }
      }
      Instruction *C = I.clone();
      for (Use &U : C->operands())
        U.set(Now(U.get()));
      C->setAAMetadata(AAMDNodes()); // promises about one turn of the loop
      B.Insert(C);
      Map[&I] = C;
    }
    Instruction *T = Old->getTerminator();
    if (isa<UncondBrInst>(T))
      continue;
    BasicBlock *Next = BasicBlock::Create(B.getContext(), "pare.dry", F, No);
    Instruction *C = T->clone();
    for (Use &U : C->operands())
      if (!isa<BasicBlock>(U.get()))
        U.set(Now(U.get()));
    for (unsigned I = 0; I < C->getNumSuccessors(); ++I)
      C->setSuccessor(I, T->getSuccessor(I) == To ? Next : No);
    C->setMetadata(LLVMContext::MD_loop, nullptr);
    C->setMetadata(LLVMContext::MD_prof, nullptr);
    B.Insert(C);
    B.SetInsertPoint(Next);
  }
}

// Where the kernels are asked. The first `Peel` turns are copies in front of the loop, in a straight line and without a counter:
// which turn it is is a constant there, so an input that ends in them needs no more instructions than before. Behind them
// stands the gate. Who comes out of it with a long run behind him comes back to it after `Again` more copies; everybody else
// goes on in the loop itself, which has not one instruction more than before.
// A turn that is too long to be copied gets no copies: the gate is asked once, in front of the loop.
struct Gate {
  Peeled Back; // the copies on the way back to the gate, or nothing
  Place P;
  IR B;
  BasicBlock *No;

  Gate(Loop &L, const DominatorTree &DT, const LoopInfo &LI, const DebugLoc &Where, unsigned Peel, unsigned Again)
      : Back(Peel ? copy(L, DT, LI, Peel, Again) : Peeled()), P(L, /*EveryTurn=*/false), B(P.Test->getContext()) {
    No = BasicBlock::Create(B.getContext(), "pare.no", P.Rest->getParent(), P.Rest);
    B.SetInsertPoint(P.Test->getTerminator());
    B.SetCurrentDebugLocation(Where);
  }

  // `End` stands after K turns that move the phis by `Moves`, or to `States`. On to the turn behind them.
  void leave(BasicBlock *End, Value *K, int64_t Long, const Steps &Moves, const DenseMap<PHINode *, Value *> &States = DenseMap<PHINode *, Value *>()) {
    B.SetInsertPoint(End);
    for (unsigned I = 0; I < P.Merged.size(); ++I) {
      auto [Phi, Merged] = P.Merged[I];
      Value *V = States.lookup(Phi);
      if (!V) {
        APInt By = find_if(Moves, [&, Phi = Phi](auto &X) { return X.first == Phi; })->second;
        V = P.At.lookup(Phi);
        if (!By.isZero()) {
          bool Ptr = Phi->getType()->isPointerTy();
          Value *D = B.CreateZExtOrTrunc(K, Ptr ? B.getInt64Ty() : Phi->getType());
          if (!By.isOne())
            D = B.CreateMul(D, ConstantInt::get(B.getContext(), By));
          V = Ptr ? B.CreateGEP(B.getInt8Ty(), V, D) : B.CreateAdd(V, D);
        }
      }
      Merged->addIncoming(V, End);
      if (Back.First)
        Back.Phis[I]->addIncoming(V, End);
    }
    if (Back.First)
      B.CreateCondBr(B.CreateICmpUGE(K, B.getInt64(Long)), Back.First, P.Rest);
    else
      B.CreateBr(P.Rest);
  }

  // The visit begins at `Fast`, if enough is left (`Due`). Whoever comes to `No` has changed nothing.
  void close(BasicBlock *Fast, Value *Due) {
    Instruction *Old = P.Test->getTerminator();
    B.SetInsertPoint(Old);
    B.CreateCondBr(Due, Fast, P.Rest);
    Old->eraseFromParent();
    for (auto &[Phi, Merged] : P.Merged)
      Merged->addIncoming(P.At.lookup(Phi), No);
    B.SetInsertPoint(No);
    B.CreateBr(P.Rest);
  }

  BasicBlock *block(const Twine &Name) { return BasicBlock::Create(B.getContext(), Name, P.Rest->getParent(), No); }

private:
  // From the way in through `Peel` copies to the gate, which is the new preheader. If `Again`, as many more copies lead to the
  // same gate. They have no way in yet: `leave` makes it.
  static Peeled copy(Loop &L, const DominatorTree &DT, const LoopInfo &LI, unsigned Peel, unsigned Again) {
    BasicBlock *First = peel(L, Peel, DT, LI).Gate;
    if (!Again)
      return Peeled();
    DominatorTree Now(*First->getParent());
    LoopInfo Loops(Now);
    Peeled R = peel(*Loops.getLoopFor(L.getHeader()), Again, Now, Loops);
    First->getTerminator()->replaceSuccessorWith(R.First, R.Gate);
    auto Mine = First->phis().begin();
    auto Theirs = R.Gate->phis().begin();
    for (PHINode *Q : R.Phis) {
      Q->removeIncomingValue(First, /*DeletePHIIfEmpty=*/false);
      (Theirs++)->addIncoming(&*Mine++, First);
    }
    return R;
  }
};

// The number of turns in front of the gate that are copies: as many as the plan says, or none if the loop cannot be copied so
// often. Asked before anything is changed.
constexpr unsigned kLongest = 96, kMostCopies = 32; // LLVM instructions in one turn, turns
unsigned copies(const Loop &L, int64_t Peel) {
  unsigned Size = 0;
  for (const BasicBlock *X : L.blocks())
    Size += X->size();
  std::string Why;
  return Size <= kLongest && canCopy(L, Why) ? unsigned(std::clamp<int64_t>(Peel, 0, kMostCopies)) : 0;
}
// Without copies more turns must be left before anything is asked, for the question comes in front of every short input.
int64_t fewest(const Entry &E, unsigned Peel) { return Peel ? E.Min : std::max<int64_t>(E.Min, E.num("alone", 48)); }

// One entry of the plan, checked: a way through the turn, the bytes that are idle on it, and what such a turn does.
struct Variant {
  struct Table {
    Lin Base, Offset;
    uint64_t Last; // the largest offset at which 256 bytes are there
    LoadInst *I;
  };
  const Entry &E;
  int64_t Long;
  bool ByTable = false;
  const ScanClass *Class = nullptr;
  SmallVector<std::string, 6> Rows;
  Bytes Idle;
  SmallVector<int, 4> Take;
  std::unique_ptr<Walk> W;
  std::unique_ptr<Model> M;
  std::vector<Table> Tables;
  SmallPtrSet<Instruction *, 32> Need;

  explicit Variant(const Entry &E) : E(E), Long(E.num("long", 16)) {}
  bool prepare(Site &S, LoadInst *Byte, AAResults &Aliases);
  void emit(Gate &G, BasicBlock *Fast, BasicBlock *No, BasicBlock *Header);
  Value *enough(Gate &G, const Loop &L);
  int64_t Fewest = 1; // turns that must be left
  bool GoesOn = false; // the loop may take another turn behind a run. A search does not: there is no second run to come back for
};

bool Variant::prepare(Site &S, LoadInst *Byte, AAResults &Aliases) {
  Function &F = S.F;
  Loop &L = S.L;
  const DataLayout &DL = F.getDataLayout();
  if (!supports(F, {"+avx2", "+bmi", "+bmi2"}))
    return S.no("the function is not compiled for AVX2 and BMI2");
  if (!Byte || !L.contains(Byte) || !Byte->getType()->isIntegerTy(8) || Byte->getPointerAddressSpace())
    return S.no("there is no load of one byte where the plan says");
  auto Ways = numbers(E.str("ways"));
  if (!Ways)
    return S.no("the ways are no numbers");
  Take = *Ways;
  bool Fold = E.num("fold", 1) != 0;
  if (Long < 1 || Long > 1 << 20)
    return S.no("a length that makes no sense");

  // The bytes that the kernel will skip, whatever the plan calls them.
  ByTable = E.str("class") == "rows";
  Class = classNamed(ByTable ? "full" : E.str("class"));
  if (!Class)
    return S.no("no such class of bytes");
  if (ByTable) {
    std::string Set;
    if (E.str("set").size() != 64 || !tryGetFromHex(E.str("set"), Set))
      return S.no("a set that is not 256 bits");
    for (unsigned B = 0; B < 256; ++B)
      Idle[B] = uint8_t(Set[B / 8]) >> (B % 8) & 1;
  } else {
    SmallVector<StringRef, 6> Hex;
    if (!E.str("tables").empty())
      E.str("tables").split(Hex, ',');
    for (StringRef X : Hex) {
      std::string Row;
      if (X.size() != 32 || !tryGetFromHex(X, Row))
        return S.no("a table that is not 16 bytes");
      Rows.push_back(Row);
    }
    if (Rows.size() != Class->Tables || (Class != &kNib && !wellFormed(Class->Name, Rows)))
      return S.no("the tables do not fit the class");
    for (unsigned B = 0; B < 256; ++B)
      Idle[B] = skipsByte(Class->Name, Rows, B);
  }
  if (Idle.none())
    return S.no("no byte is idle");

  unsigned First = 0;
  while (!Idle[First])
    ++First;
  W = std::make_unique<Walk>(L, Byte, First, Take, Fold, DL);
  if (!W->Why.empty())
    return S.no("byte " + Twine(First) + ": " + W->Why);
  BatchAAResults AA(Aliases);
  AA.enableCrossIterationMode();
  M = std::make_unique<Model>(*W, L, Byte, AA, DL);
  if (!M->Why.empty())
    return S.no(M->Why);
  std::string Effects = W->effects(), Way = W->way();
  for (unsigned B = First + 1; B < 256; ++B)
    if (Idle[B]) {
      Walk V(L, Byte, B, Take, Fold, DL);
      if (!V.Why.empty())
        return S.no("byte " + Twine(B) + ": " + V.Why);
      if (V.effects() != Effects)
        return S.no("byte " + Twine(B) + " does something else");
      if (V.way() == Way)
        continue;
      Model N(V, L, Byte, AA, DL);
      if (M->Dry || N.Dry || !N.Why.empty() || !M->Apart.empty() || !N.Apart.empty())
        return S.no("byte " + Twine(B) + " goes another way");
      for (const Bound &X : N.Bounds)
        if (none_of(M->Bounds, [&](const Bound &Y) { return X.E == Y.E; }))
          M->Bounds.push_back(X);
    }
  GoesOn = ByTable;
  for (unsigned B = 0; B < 256 && !GoesOn; ++B)
    GoesOn = !Idle[B] && Walk(L, Byte, B, Take, Fold, DL).Why != Walk::Leaves;
  if (M->Tables.empty() == ByTable)
    return S.no(ByTable ? "the loop has no table" : "the loop asks a table");

  for (const Walk::Read *R : M->Tables) {
    Lin Base = R->At.A, Offset(R->At.A.C - W->X);
    Value *Object = nullptr;
    for (auto &[V, K] : R->At.A.T)
      if (V->getType()->isPointerTy())
        Object = V;
      else
        Offset.add(V, K);
    Base.C -= W->X;
    bool Null = false;
    uint64_t Size = 0;
    if (Object && !(isa<Instruction>(Object) && L.contains(cast<Instruction>(Object)))) {
      // The table may be a part of a larger object. Whether that was freed since does not matter here: the turn that is about
      // to run reads the same table, so the program itself relies on it being alive.
      APInt Inside(64, 0);
      Size = Object->stripAndAccumulateConstantOffsets(DL, Inside, /*AllowNonInbounds=*/true)->getPointerDereferenceableBytes(DL, Null, nullptr);
      Size = Inside.ugt(Size) ? 0 : Size - Inside.getZExtValue();
    }
    if (Null || Size < 256 || (Offset.isConst() && Offset.C.ugt(Size - 256)))
      return S.no("the table is not known to have 256 bytes");
    Tables.push_back({Base, Offset, Size - 256, R->I});
  }
  for (const Walk::Write *X : M->Cells)
    if (X->I->getValueOperand()->getType()->isPointerTy() && !Model::isPlace(X->What))
      return S.no("a stored pointer that is not one pointer and an offset");
  Need = needed(*W, *M, L);
  return true;
}

// The first question at the gate: are there enough turns left? Only for the bounds that can be computed without a load.
Value *Variant::enough(Gate &G, const Loop &L) {
  auto Free = [&](const Lin &X) {
    return all_of(X.T, [&](auto &V) {
      auto *I = dyn_cast<Instruction>(V.first);
      return !I || !L.contains(I) || G.P.At.count(I);
    });
  };
  Emitter Now{G.B, G.P.At};
  Value *Ok = G.B.getTrue();
  for (const Bound &Y : M->Bounds)
    if (Y.Kind != Bound::Invariant && Free(Y.E.A) && Free(Y.E.B))
      Ok = G.B.CreateAnd(Ok, G.B.CreateICmpUGE(Y.emit(Now), G.B.getInt64(Fewest)));
  return Ok;
}

void Variant::emit(Gate &G, BasicBlock *Fast, BasicBlock *No, BasicBlock *Header) {
  IR &B = G.B;
  LLVMContext &X = B.getContext();
  Type *I64 = B.getInt64Ty();
  BasicBlock *Scan = G.block("pare.scan"), *End = G.block("pare.end");
  B.SetInsertPoint(Fast);
  DebugLoc Where = B.getCurrentDebugLocation();
  DenseMap<Value *, Value *> Map;
  for (auto &[Phi, Merged] : G.P.Merged)
    Map[Phi] = G.P.At.lookup(Phi);
  Now At = G.P.At;
  Value *Ok = nullptr;
  auto Must = [&](Value *V) { Ok = Ok ? B.CreateAnd(Ok, V) : V; };
  if (M->Dry) {
    dryRun(B, *W, Need, Header, No, Map);
    B.SetCurrentDebugLocation(Where);
    for (Instruction *I : W->Code)
      if (M->isUsed(I) && !isa<PHINode>(I))
        At[I] = Map.lookup(I);
  }
  Emitter Now{B, At};
  for (auto &[Pick, Is] : W->Picks) {
    auto It = Map.find(Pick->getCondition());
    Value *V = B.CreateFreeze(It == Map.end() ? Pick->getCondition() : It->second);
    Must(Is ? V : B.CreateNot(V));
  }
  for (auto &[K, V] : M->Held) {
    Value *Is = Now.value(V), *New = Now.integer(K.A);
    if (Is->getType()->isPointerTy())
      Is = B.CreatePtrToInt(Is, I64);
    Must(B.CreateICmpEQ(Is, New));
  }
  for (const Table &T : Tables)
    if (!T.Offset.isConst())
      Must(B.CreateICmpULE(Now.integer(T.Offset), B.getInt64(T.Last)));
  Value *Turns = nullptr;
  for (const Bound &Y : M->Bounds)
    if (!M->Dry || Y.Kind != Bound::Invariant) { // the dry run has seen those that do not change
      Value *V = Y.emit(Now);
      Turns = Turns ? B.CreateBinaryIntrinsic(Intrinsic::umin, Turns, V) : V;
    }
  if (!Turns)
    Turns = B.getInt64(INT64_MAX);
  Must(B.CreateICmpUGE(Turns, B.getInt64(Fewest)));
  B.CreateCondBr(Ok, Scan, No);

  B.SetInsertPoint(Scan);
  SmallVector<Value *, 6> Registers;
  if (ByTable) {
    Value *Low = nullptr, *High = nullptr;
    for (const Table &T : Tables) {
      auto [R0, R4] = rows(B, Now.pointer(T.Base), Now.value(T.I), Low ? Bytes() : ~Idle);
      Low = Low ? B.CreateOr(Low, R0) : R0, High = High ? B.CreateOr(High, R4) : R4;
    }
    std::string Bit;
    for (unsigned I = 0; I < 16; ++I)
      Bit.push_back(char(1 << (I & 7)));
    Registers = {Low, lanes(B, Bit), lanes(B, std::string(16, 15)), lanes(B, std::string(16, 0)), High, lanes(B, std::string(16, char(128)))};
  } else
    for (const std::string &R : Rows)
      Registers.push_back(lanes(B, R));
  Value *From = Now.pointer(M->In->At.A), *K = findStop(B, *Class, Registers, From, Turns);
  Value *Good = B.CreateICmpUGE(K, B.getInt64(M->Out ? kCopyMin : 1));
  for (const Model::Pair &Y : M->Apart) {
    Value *SizeA = Y.SizeA ? B.getInt64(Y.SizeA) : K, *SizeB = Y.SizeB ? B.getInt64(Y.SizeB) : K, *PA = Now.pointer(Y.A), *PB = Now.pointer(Y.B);
    if (Y.Forward) {
      Value *D = B.CreateSub(B.CreatePtrToInt(PA, I64), B.CreatePtrToInt(PB, I64));
      Good = B.CreateAnd(Good, B.CreateOr(B.CreateICmpEQ(D, B.getInt64(0)), B.CreateICmpUGE(D, K)));
    } else
      Good = B.CreateAnd(Good, apart(B, PA, SizeA, PB, SizeB));
  }
  B.CreateCondBr(Good, End, No);

  B.SetInsertPoint(End);
  if (M->Out)
    copyBytes(B, Now.pointer(M->Out->At.A), From, K);
  Value *Before = B.CreateSub(K, B.getInt64(1));
  for (const Walk::Write *Y : M->Cells) { // what the last of the K turns stores
    Type *T = Y->I->getValueOperand()->getType();
    APInt By = *M->step(Y->What.A);
    Value *V;
    if (T->isPointerTy()) {
      V = Now.pointer(Y->What.A);
      if (!By.isZero())
        V = B.CreateGEP(B.getInt8Ty(), V, B.CreateMul(Before, ConstantInt::get(X, By)));
    } else {
      V = Now.integer(Y->What.A);
      if (!By.isZero())
        V = B.CreateAdd(V, B.CreateMul(B.CreateZExtOrTrunc(Before, T), ConstantInt::get(X, By)));
    }
    B.CreateAlignedStore(V, Now.pointer(Y->At.A), Y->I->getAlign());
  }
  G.leave(End, K, Long, M->Moves);
}

// -- BITS ---------------------------------------------------------------------------------------------------------
//
// The state of the loop is one of a few values. The plan writes each of them as a row of one to three bits, the layers. In
// layer j a turn on byte x does s' = (s & k(x)) ^ c(x), where k and c may also depend on the bits of earlier layers from
// before the turn. For the 64 turns of a block, with K and C the bits of k and c and s the state in front of it:
//
//     P = clmul(C, ~0)    G = ~K & (P ^ C)    B = G | K    T, carry = G + B + s    S = P ^ ((T ^ G ^ B) >> 1 | carry << 63)
//
// Bit i of S is the state after turn i, and S << 1 | s has the states before each turn. If every k is 1 this is P ^ -s,
// and if no byte has k = c = 1 then P can be 0. `Leave` marks the turns that the original loop has to do itself.

struct Layer {
  Value *After, *Before; // 64 bits each
};

Layer layer(IR &B, Value *K, Value *C, Value *S, bool Toggles, bool NoToggles) {
  Type *I64 = B.getInt64Ty();
  Value *P = B.getInt64(0), *After;
  if (!NoToggles) {
    auto *V2 = FixedVectorType::get(I64, 2);
    Value *X = B.CreateInsertElement(Constant::getNullValue(V2), C, uint64_t(0));
    P = B.CreateExtractElement(x86(B, Intrinsic::x86_pclmulqdq, {X, Constant::getAllOnesValue(V2), B.getInt8(0)}), uint64_t(0));
  }
  if (Toggles)
    After = B.CreateXor(P, B.CreateNeg(S));
  else {
    Value *G = B.CreateAnd(B.CreateNot(K), B.CreateXor(P, C)), *W = B.CreateOr(G, K);
    Value *Sum = x86(B, Intrinsic::x86_addcarry_64, {B.CreateTrunc(S, B.getInt8Ty()), G, W}), *T = B.CreateExtractValue(Sum, 1), *Carry = B.CreateZExt(B.CreateExtractValue(Sum, 0), I64);
    After = B.CreateXor(P, B.CreateOr(B.CreateLShr(B.CreateXor(B.CreateXor(T, G), W), 1), B.CreateShl(Carry, 63)));
  }
  return {After, B.CreateOr(B.CreateShl(After, 1), S)};
}

// 64 bytes, and which of them are in a set, one bit each.
struct Block {
  IR &B;
  Value *Half[2];
  std::map<std::string, Value *> Known;

  Value *mask(const Bytes &Set) {
    if (Set.none() || Set.all())
      return B.getInt64(Set.all() ? ~uint64_t(0) : 0);
    std::string Name = Set.to_string();
    if (auto It = Known.find(Name); It != Known.end())
      return It->second;
    Value *R;
    if (Set.count() > 128)
      R = B.CreateNot(mask(~Set));
    else {
      Value *Low = half(Half[0], Set), *High = half(Half[1], Set);
      R = B.CreateOr(B.CreateZExt(Low, B.getInt64Ty()), B.CreateShl(B.CreateZExt(High, B.getInt64Ty()), 32));
    }
    return Known[Name] = R;
  }

private:
  Value *half(Value *V, const Bytes &Set) {
    Value *Is = nullptr;
    if (Set.count() <= 3) {
      for (unsigned X = 0; X < 256; ++X)
        if (Set[X]) {
          Value *E = B.CreateICmpEQ(V, B.CreateVectorSplat(32, B.getInt8(uint8_t(X))));
          Is = Is ? B.CreateOr(Is, E) : E;
        }
    } else { // rows by the low half of the byte with one bit per high half, as in the class `full`
      std::string Row[2] = {std::string(16, 0), std::string(16, 0)}, Bit;
      for (unsigned X = 0; X < 256; ++X)
        if (Set[X])
          Row[X >> 7][X & 15] = char(uint8_t(Row[X >> 7][X & 15]) | 1 << (X >> 4 & 7));
      for (unsigned I = 0; I < 16; ++I)
        Bit.push_back(char(1 << (I & 7)));
      auto Look = [&](StringRef T, Value *I) { return x86(B, Intrinsic::x86_avx2_pshuf_b, {lanes(B, T), I}); };
      Value *High = B.CreateAnd(B.CreateLShr(V, 4), B.CreateVectorSplat(32, B.getInt8(15)));
      Value *R = Row[0] == Row[1] ? Look(Row[0], B.CreateAnd(V, B.CreateVectorSplat(32, B.getInt8(15)))) : Look(Row[0], V);
      if (Row[0] != Row[1] && Row[1] != std::string(16, 0))
        R = B.CreateOr(R, Look(Row[1], B.CreateXor(V, B.CreateVectorSplat(32, B.getInt8(128)))));
      Is = B.CreateICmpNE(B.CreateAnd(R, Look(Bit, High)), Constant::getNullValue(V->getType()));
    }
    return B.CreateBitCast(Is, B.getInt32Ty());
  }
};

// Which bytes do what, for each row of bits. A row that no state has, and a turn that leaves, may do anything.
struct Law {
  unsigned Layers = 0;
  Bytes K[3][4], C[3][4];     // of layer j, by the bits of the layers before it
  Bytes Leave[8];             // by all bits
  std::vector<std::array<Bytes, 8>> Counts; // sets of turns to be counted, by all bits
};

struct Blocked { // what one block says
  SmallVector<Layer, 3> Layers;
  Value *Leave;
  SmallVector<Value *, 2> Counts;
};

Blocked block(Block &M, const Law &L, ArrayRef<Value *> State, Value *Pad) {
  IR &B = M.B;
  Blocked R;
  // Where the earlier bits have the value Row.
  auto Where = [&](unsigned Row, unsigned Bits, Value *V) -> Value * {
    for (unsigned J = 0; J < Bits; ++J) {
      if (auto *C = dyn_cast<ConstantInt>(V); C && C->isZero())
        return V;
      Value *Is = R.Layers[J].Before;
      V = B.CreateAnd(V, Row >> J & 1 ? Is : B.CreateNot(Is));
    }
    return V;
  };
  auto Pick = [&](const Bytes *Sets, unsigned Bits) {
    bool Same = all_of(seq(0u, 1u << Bits), [&](unsigned I) { return Sets[I] == Sets[0]; });
    if (Same)
      return M.mask(Sets[0]);
    Value *V = B.getInt64(0);
    for (unsigned I = 0; I < 1u << Bits; ++I)
      V = B.CreateOr(V, Where(I, Bits, M.mask(Sets[I])));
    return V;
  };
  for (unsigned J = 0; J < L.Layers; ++J) {
    bool Toggles = true, NoToggles = true;
    for (unsigned I = 0; I < 1u << J; ++I)
      Toggles &= L.K[J][I].all(), NoToggles &= (L.K[J][I] & L.C[J][I]).none();
    Value *K = B.CreateOr(Pick(L.K[J], J), Pad), *C = B.CreateAnd(Pick(L.C[J], J), B.CreateNot(Pad));
    R.Layers.push_back(layer(B, K, C, State[J], Toggles, NoToggles));
  }
  R.Leave = B.CreateAnd(Pick(L.Leave, L.Layers), B.CreateNot(Pad));
  for (const auto &Sets : L.Counts)
    R.Counts.push_back(B.CreateAnd(Pick(Sets.data(), L.Layers), B.CreateNot(Pad)));
  return R;
}

// 32 bytes of a block that lies inside one page. Some may lie outside of the object, which no load in IR may touch.
Value *alignedLoad(IR &B, Value *P) {
  return assembly(B, "vmovdqa $0, ymmword ptr [$1]", FixedVectorType::get(B.getInt8Ty(), 32), {P}, "=x,r");
}

bool bits(Site &S) {
  Function &F = S.F;
  Loop &L = S.L;
  const DataLayout &DL = F.getDataLayout();
  if (!supports(F, {"+avx2", "+bmi", "+bmi2", "+pclmul", "+popcnt"}))
    return S.no("the function is not compiled for AVX2, BMI2 and PCLMULQDQ");
  LoadInst *Byte = S.Loads.size() == 1 ? S.Loads[0] : nullptr;
  if (!Byte || !L.contains(Byte) || !Byte->getType()->isIntegerTy(8) || Byte->getPointerAddressSpace())
    return S.no("there is no load of one byte where the plan says");
  bool Fold = S.E.num("fold", 1) != 0;
  int64_t Peel = S.E.num("peel", 8), Long = S.E.num("long", 48);
  if (Long < 1 || Long > 1 << 20)
    return S.no("a length that makes no sense");

  auto Phis = numbers(S.E.str("phis")), Codes = numbers(S.E.str("codes"));
  SmallVector<StringRef, 8> Rows;
  S.E.str("states").split(Rows, ';');
  if (!Phis || !Codes || Phis->empty() || Phis->size() > 3 || Codes->size() != Rows.size() || Rows.size() < 2 || Rows.size() > 8)
    return S.no("the states are not understood");
  SmallVector<PHINode *, 3> State;
  for (int N : *Phis) {
    int I = 0;
    for (PHINode &P : L.getHeader()->phis())
      if (I++ == N && P.getType()->isIntegerTy() && widthOf(P.getType()) <= 64)
        State.push_back(&P);
  }
  if (State.size() != Phis->size() || SmallPtrSet<PHINode *, 3>(State.begin(), State.end()).size() != State.size())
    return S.no("there is no such state");
  Law Rule;
  Rule.Layers = unsigned(S.E.num("layers", 0));
  if (Rule.Layers < 1 || Rule.Layers > 3)
    return S.no("not one to three layers");
  std::vector<SmallVector<APInt, 3>> Values;
  for (unsigned I = 0; I < Rows.size(); ++I) {
    auto V = numbers(Rows[I]);
    if (!V || V->size() != State.size() || (*Codes)[I] < 0 || (*Codes)[I] >= 1 << Rule.Layers || count(*Codes, (*Codes)[I]) != 1)
      return S.no("the states are not understood");
    SmallVector<APInt, 3> Row;
    for (unsigned J = 0; J < State.size(); ++J) {
      if (unsigned Wide = widthOf(State[J]->getType()); Wide < 64 && uint64_t((*V)[J]) >> Wide)
        return S.no("a state that its variable cannot hold");
      Row.push_back(APInt(widthOf(State[J]->getType()), uint64_t((*V)[J]), /*isSigned=*/true, /*implicitTrunc=*/true));
    }
    if (is_contained(Values, Row))
      return S.no("the states are not understood");
    Values.push_back(std::move(Row));
  }

  // What each state does with each byte. What is not understood is left to the loop.
  struct Turn_ {
    bool Stays = false;
    unsigned To = 0;
    SmallVector<APInt, 8> Move; // of each header phi that is no state
  };
  std::vector<std::array<Turn_, 256>> Does(Values.size());
  std::vector<Know> Needs;
  StringSet<> SeenNeeds;
  std::optional<Lin> Address;
  SmallVector<PHINode *, 8> Others;
  for (PHINode &P : L.getHeader()->phis())
    if (!is_contained(State, &P))
      Others.push_back(&P);
  SmallVector<SmallVector<APInt, 2>, 8> Kinds(Others.size()); // the changes that were seen
  unsigned Good = 0;
  for (unsigned I = 0; I < Values.size(); ++I)
    for (unsigned X = 0; X < 256; ++X) {
      Walk::State Given;
      for (unsigned J = 0; J < State.size(); ++J)
        Given.insert({State[J], Values[I][J]});
      Walk W(L, Byte, X, {}, Fold, DL, &Given);
      if (!W.Why.empty() || !W.Writes.empty())
        continue;
      Turn_ T;
      SmallVector<APInt, 3> New;
      bool Ok = true;
      for (auto &[P, K] : W.Next) {
        if (is_contained(State, P)) {
          Ok &= K.isConst();
          continue;
        }
        if (K.Kind != Know::Linear) {
          Ok = false;
          break;
        }
        Lin D = K.A;
        D.add(P, APInt::getAllOnes(D.width()));
        Ok &= D.isConst();
        T.Move.push_back(D.C);
      }
      if (!Ok)
        continue;
      for (PHINode *P : State)
        New.push_back(find_if(W.Next, [&](auto &N) { return N.first == P; })->second.A.C);
      auto To = find(Values, New);
      if (To == Values.end())
        continue;
      // Conditions may ask counters and values from outside, nothing that the turn has read.
      auto Clean = [&](const Lin &A) {
        return all_of(A.T, [&](auto &V) {
          auto *Q = dyn_cast<Instruction>(V.first);
          return !Q || !L.contains(Q) || (isa<PHINode>(Q) && Q->getParent() == L.getHeader());
        });
      };
      if (!all_of(W.Needs, [&](const Know &K) { return Clean(K.A) && Clean(K.B); }))
        continue;
      const Know *At = nullptr;
      for (const Walk::Read &R : W.Reads)
        if (R.I == Byte)
          At = &R.At;
      Val Where;
      if (At && At->Kind == Know::Linear)
        Where = Val::linear(At->A);
      if (!isAddress(Where) || !Clean(At->A) || (Address && !(*Address == At->A)))
        continue;
      bool Few = true;
      for (unsigned J = 0; J < Others.size(); ++J)
        Few &= is_contained(Kinds[J], T.Move[J]) || Kinds[J].size() < 2;
      if (!Few)
        continue; // a third way to change a counter
      for (unsigned J = 0; J < Others.size(); ++J)
        if (!is_contained(Kinds[J], T.Move[J]))
          Kinds[J].push_back(T.Move[J]);
      Address = At->A;
      for (const Know &K : W.Needs) {
        std::string Text;
        raw_string_ostream OS(Text);
        K.text(OS);
        if (SeenNeeds.insert(Text).second)
          Needs.push_back(K);
      }
      T.Stays = true, T.To = unsigned(To - Values.begin());
      Does[I][X] = std::move(T);
      ++Good;
    }
  if (!Good)
    return S.no("no turn is understood");

  DenseMap<Value *, APInt> Step; // counters that change by the same in every turn
  for (unsigned J = 0; J < Others.size(); ++J)
    if (Kinds[J].size() == 1)
      Step.insert({Others[J], Kinds[J][0]});
  auto StepOf = [&](const Lin &X) -> std::optional<APInt> {
    APInt R(X.width(), 0);
    for (auto &[V, K] : X.T) {
      auto *I = dyn_cast<Instruction>(V);
      if (!I || !L.contains(I))
        continue;
      auto It = Step.find(V);
      if (It == Step.end() || It->second.getBitWidth() < X.width())
        return std::nullopt;
      R += It->second.zextOrTrunc(X.width()) * K;
    }
    return R;
  };
  if (auto By = StepOf(*Address); !By || !By->isOne())
    return S.no("the loop does not walk forward byte by byte");
  SmallVector<Bound, 4> Bounds;
  for (const Know &K : Needs) {
    auto X = bound(K, StepOf);
    if (!X)
      return S.no("a condition that ends the run in a turn that cannot be computed");
    Bounds.push_back(*X);
  }

  // The law of each layer. For a byte on which only one value of the bit is known to stay, the other one is free.
  for (unsigned J = 0; J < Rule.Layers; ++J)
    for (unsigned Row = 0; Row < 1u << J; ++Row)
      for (unsigned X = 0; X < 256; ++X) {
        std::optional<bool> New[2];
        for (unsigned I = 0; I < Values.size(); ++I) {
          unsigned Code = unsigned((*Codes)[I]);
          if ((Code & ((1u << J) - 1)) != Row || !Does[I][X].Stays)
            continue;
          bool To = unsigned((*Codes)[Does[I][X].To]) >> J & 1;
          auto &N = New[Code >> J & 1];
          if (N && *N != To)
            return S.no("a layer needs a bit that comes after it");
          N = To;
        }
        bool Zero = New[0] ? *New[0] : New[1] ? !*New[1] : false, One = New[1] ? *New[1] : !Zero;
        Rule.C[J][Row][X] = Zero, Rule.K[J][Row][X] = Zero != One;
      }
  for (unsigned Row = 0; Row < 8; ++Row)
    Rule.Leave[Row].reset();
  for (unsigned Row = 0; Row < 1u << Rule.Layers; ++Row) {
    int I = int(find(*Codes, int(Row)) - Codes->begin());
    for (unsigned X = 0; X < 256; ++X) // a row that no state has is never reached
      Rule.Leave[Row][X] = I < int(Codes->size()) && !Does[I][X].Stays;
  }
  SmallVector<unsigned, 2> Counted_;
  for (unsigned J = 0; J < Others.size(); ++J)
    if (Kinds[J].size() == 2) {
      std::array<Bytes, 8> Sets;
      if (!Kinds[J][0].isZero()) // count the turns that do something
        std::swap(Kinds[J][0], Kinds[J][1]);
      for (unsigned I = 0; I < Values.size(); ++I)
        for (unsigned X = 0; X < 256; ++X)
          Sets[(*Codes)[I]][X] = Does[I][X].Stays && Does[I][X].Move[J] == Kinds[J][1];
      Counted_.push_back(J), Rule.Counts.push_back(Sets);
    }
  if (Counted_.size() > 3)
    return S.no("more than three counters that depend on the byte");

  // From here on the function changes.
  LLVMContext &X = F.getContext();
  const unsigned Copies = copies(L, Peel);
  Gate G(L, S.DT, S.LI, Byte->getDebugLoc(), Copies, copies(L, S.E.num("again", 8)));
  IR &B = G.B;
  Type *I64 = B.getInt64Ty();
  BasicBlock *Fast = G.block("pare.gate"), *End_ = G.block("pare.end");
  B.SetInsertPoint(Fast);
  Emitter E{B, G.P.At};
  Value *Turns = nullptr, *Ok = nullptr;
  for (const Bound &Y : Bounds) {
    Value *V = Y.emit(E);
    Turns = Turns ? B.CreateBinaryIntrinsic(Intrinsic::umin, Turns, V) : V;
  }
  Turns = Turns ? B.CreateBinaryIntrinsic(Intrinsic::umin, Turns, B.getInt64(INT64_MAX)) : B.getInt64(INT64_MAX);
  Ok = B.CreateICmpUGE(Turns, B.getInt64(fewest(S.E, Copies)));
  SmallVector<Value *, 3> Bit(Rule.Layers, B.getInt64(0));
  Value *Any = nullptr;
  for (unsigned I = 0; I < Values.size(); ++I) {
    Value *Is = nullptr;
    for (unsigned J = 0; J < State.size(); ++J) {
      Value *Same = B.CreateICmpEQ(E.value(State[J]), ConstantInt::get(X, Values[I][J]));
      Is = Is ? B.CreateAnd(Is, Same) : Same;
    }
    Any = Any ? B.CreateOr(Any, Is) : Is;
    for (unsigned J = 0; J < Rule.Layers; ++J)
      if ((*Codes)[I] >> J & 1)
        Bit[J] = B.CreateOr(Bit[J], B.CreateZExt(Is, I64));
  }
  Value *From = E.pointer(*Address), *Number = B.CreatePtrToInt(From, I64), *Offset = B.CreateAnd(Number, 63), *Base = B.CreateGEP(B.getInt8Ty(), From, B.CreateNeg(Offset));
  BasicBlock *Enter = G.block("pare.enter"), *Body = G.block("pare.block"), *Next = G.block("pare.next"),
             *Stop = G.block("pare.stop");
  B.CreateCondBr(B.CreateAnd(Ok, Any), Enter, G.No);
  B.SetInsertPoint(Enter);
  Value *End = B.CreateAdd(Offset, Turns), *Pad0 = B.CreateNot(B.CreateShl(B.getInt64(~uint64_t(0)), Offset));
  B.CreateBr(Body);

  // `At` is the offset of the block from the first one, and End > At: the loop still reads a byte of this block.
  B.SetInsertPoint(Body);
  PHINode *At = B.CreatePHI(I64, 2), *Pad = B.CreatePHI(I64, 2);
  SmallVector<PHINode *, 3> Now, Sum;
  for (Value *V : Bit)
    Now.push_back(B.CreatePHI(I64, 2)), Now.back()->addIncoming(V, Enter);
  for (unsigned J = 0; J < Counted_.size(); ++J)
    Sum.push_back(B.CreatePHI(I64, 2)), Sum.back()->addIncoming(B.getInt64(0), Enter);
  At->addIncoming(B.getInt64(0), Enter), Pad->addIncoming(Pad0, Enter);
  Value *Here = B.CreateGEP(B.getInt8Ty(), Base, At);
  Block M{B, {alignedLoad(B, Here), alignedLoad(B, B.CreateConstGEP1_64(B.getInt8Ty(), Here, 32))}, {}};
  SmallVector<Value *, 3> In(Now.begin(), Now.end());
  Blocked R = block(M, Rule, In, Pad);
  Value *Left = B.CreateSub(End, At);
  Value *Past = B.CreateSelect(B.CreateICmpULT(Left, B.getInt64(64)), B.CreateShl(B.getInt64(~uint64_t(0)), B.CreateAnd(Left, 63)), B.getInt64(0));
  Value *Leave = B.CreateOr(R.Leave, Past), *Then = B.CreateAdd(At, B.getInt64(64));
  B.CreateCondBr(B.CreateICmpEQ(Leave, B.getInt64(0)), Next, Stop);

  B.SetInsertPoint(Next); // all 64 turns
  SmallVector<Value *, 3> After, Total;
  for (Layer &Y : R.Layers)
    After.push_back(B.CreateLShr(Y.After, 63));
  for (unsigned J = 0; J < Sum.size(); ++J)
    Total.push_back(B.CreateAdd(Sum[J], B.CreateUnaryIntrinsic(Intrinsic::ctpop, R.Counts[J])));
  BasicBlock *Whole = G.block("pare.whole"); // the turns end with the block
  auto *Back = B.CreateCondBr(B.CreateICmpULT(Then, End), Body, Whole);
  Back->setMetadata(LLVMContext::MD_loop, [&] {
    MDNode *Align = MDNode::get(X, {MDString::get(X, "llvm.loop.align"), ConstantAsMetadata::get(B.getInt32(64))});
    MDNode *Self = MDNode::getDistinct(X, {nullptr, Align});
    Self->replaceOperandWith(0, Self);
    return Self;
  }());
  At->addIncoming(Then, Next), Pad->addIncoming(B.getInt64(0), Next);
  for (unsigned J = 0; J < Now.size(); ++J)
    Now[J]->addIncoming(After[J], Next);
  for (unsigned J = 0; J < Sum.size(); ++J)
    Sum[J]->addIncoming(Total[J], Next);

  B.SetInsertPoint(Stop); // the turns in front of the first mark
  Value *Turn = B.CreateBinaryIntrinsic(Intrinsic::cttz, Leave, B.getTrue()), *Below = B.CreateNot(B.CreateShl(B.getInt64(~uint64_t(0)), Turn));
  SmallVector<Value *, 3> AtStop, TotalAtStop;
  for (Layer &Y : R.Layers)
    AtStop.push_back(B.CreateAnd(B.CreateLShr(Y.Before, Turn), 1));
  for (unsigned J = 0; J < Sum.size(); ++J)
    TotalAtStop.push_back(B.CreateAdd(Sum[J], B.CreateUnaryIntrinsic(Intrinsic::ctpop, B.CreateAnd(R.Counts[J], Below))));
  Value *Where = B.CreateAdd(At, Turn);
  B.CreateBr(End_);
  B.SetInsertPoint(Whole);
  B.CreateBr(End_);

  B.SetInsertPoint(End_);
  auto Both = [&](Value *S1, Value *S2) {
    PHINode *P = B.CreatePHI(S1->getType(), 2);
    P->addIncoming(S1, Stop), P->addIncoming(S2, Whole);
    return P;
  };
  Value *Reached = Both(Where, Then);
  SmallVector<Value *, 3> Last, Amount;
  for (unsigned J = 0; J < Now.size(); ++J)
    Last.push_back(Both(AtStop[J], After[J]));
  for (unsigned J = 0; J < Sum.size(); ++J)
    Amount.push_back(Both(TotalAtStop[J], Total[J]));
  Value *K = B.CreateSub(Reached, Offset), *Code = B.getInt64(0);
  DenseMap<PHINode *, Value *> States;
  for (unsigned J = 0; J < Last.size(); ++J)
    Code = B.CreateOr(Code, B.CreateShl(Last[J], J));
  for (unsigned J = 0; J < State.size(); ++J) {
    Value *V = ConstantInt::get(X, Values[0][J]);
    for (unsigned I = 1; I < Values.size(); ++I)
      V = B.CreateSelect(B.CreateICmpEQ(Code, B.getInt64(uint64_t((*Codes)[I]))), ConstantInt::get(X, Values[I][J]), V);
    States[State[J]] = V;
  }
  Steps Moves;
  for (unsigned J = 0; J < Others.size(); ++J)
    Moves.push_back({Others[J], Kinds[J].empty() ? APInt(widthOf(Others[J]->getType()), 0) : Kinds[J][0]});
  for (unsigned N = 0; N < Counted_.size(); ++N) {
    PHINode *P = Others[Counted_[N]];
    const APInt &Usual = Kinds[Counted_[N]][0], &Other = Kinds[Counted_[N]][1];
    bool Ptr = P->getType()->isPointerTy();
    Type *T = Ptr ? I64 : P->getType();
    Value *By = B.CreateAdd(B.CreateMul(B.CreateZExtOrTrunc(K, T), ConstantInt::get(X, Usual)), B.CreateMul(B.CreateZExtOrTrunc(Amount[N], T), ConstantInt::get(X, Other - Usual)));
    Value *Was = G.P.At.lookup(P);
    States[P] = Ptr ? B.CreateGEP(B.getInt8Ty(), Was, By) : B.CreateAdd(Was, By);
  }
  G.leave(End_, K, Long, Moves, States);
  G.close(Fast, B.getTrue());
  return true;
}

// -- the passes ---------------------------------------------------------------------------------------------------

struct Orders { // as `Plan`, for this plugin
  StringMap<std::vector<Entry>> By;
  std::string Why;

  static const Orders &get() {
    static Orders O(getenv("PARE_PARSERS_PLAN"));
    return O;
  }

private:
  explicit Orders(const char *Path) {
    Why = read(Path);
    if (Why.empty())
      return;
    By.clear();
    errs() << "pare_x86_parsers: " << Path << ": " << Why << "\n";
  }
  std::string read(const char *Path) {
    auto File = MemoryBuffer::getFile(Path);
    if (!File)
      return "the plan cannot be read";
    auto J = json::parse((*File)->getBuffer());
    if (!J) {
      consumeError(J.takeError());
      return "the plan is not JSON";
    }
    auto *O = J->getAsObject();
    auto *Entries = O ? O->getArray("entries") : nullptr;
    if (!Entries || O->getInteger("version").value_or(0) != 1)
      return "the plan has another format";
    if (O->getString("kernels").value_or("") != digest())
      return "the plan was made for other kernels than the ones in this plugin";
    std::string All = digest() + "\n";
    for (json::Value &V : *Entries) {
      auto *E = V.getAsObject();
      if (!E || sha256(canonical(*E)) != E->getString("digest").value_or(""))
        return "an entry was changed after it was proved";
      All += E->getString("digest")->str() + "\n";
      Entry X;
      X.J = *E;
      X.Function = X.str("function").str(), X.Hash = X.str("ir").str(), X.Kind = X.str("kind").str(), X.Region = X.str("region").str();
      X.Header = X.num("header", -1), X.Min = std::max<int64_t>(X.num("min", 1), 1);
      if (X.str("proof").empty())
        return "an entry has no proof";
      By[X.Function].push_back(std::move(X));
    }
    return sha256(All) == O->getString("digest").value_or("") ? "" : "the list of entries was changed";
  }
};

void said(const Module &M, const Entry &E, bool Done, StringRef Why) {
  const char *Path = getenv("PARE_PARSERS_LOG");
  if (!Path || !*Path)
    return;
  std::string S;
  raw_string_ostream(S) << json::Value(json::Object{{"module", M.getModuleIdentifier()}, {"function", E.Function}, {"region", E.Region}, {"kind", E.Kind}, {"action", Done ? "lowered" : "skipped"}, {"why", Why}}) << "\n";
  append(Path, S);
}

// Why this function must stay as it is.
StringRef forbidden(const Function &F) {
  for (auto A : {Attribute::Naked, Attribute::NoImplicitFloat, Attribute::SanitizeAddress, Attribute::SanitizeMemory, Attribute::SanitizeThread, Attribute::SanitizeHWAddress})
    if (F.hasFnAttribute(A))
      return "an attribute of the function forbids it";
  return F.hasOptNone() ? "an attribute of the function forbids it" : "";
}

bool unusual(const BasicBlock *H) {
  return H->isEHPad() || any_of(predecessors(H), [](const BasicBlock *P) { return !isa<UncondBrInst, CondBrInst, SwitchInst, InvokeInst>(P->getTerminator()); });
}

struct ParsersPass : PassInfoMixin<ParsersPass> {
  static bool isRequired() { return true; }

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &MAM) {
    const Orders &O = Orders::get();
    if (O.By.empty())
      return PreservedAnalyses::all();
    auto &FAM = MAM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
    std::optional<ModuleSlotTracker> MST;
    SmallVector<std::pair<Function *, const std::vector<Entry> *>> Todo;
    for (Function &F : M) {
      auto It = O.By.find(F.getName());
      if (F.isDeclaration() || It == O.By.end())
        continue;
      if (!MST)
        MST.emplace(&M);
      std::string Print = fingerprint(F, *MST);
      if (all_of(It->second, [&](const Entry &E) { return E.Hash == Print; }))
        Todo.push_back({&F, &It->second});
      else
        for (const Entry &E : It->second)
          said(M, E, false, "the function is not the one that was proved");
    }
    bool Changed = false;
    for (auto &[F, Entries] : Todo) {
      StringRef Not = forbidden(*F); // `Why` starts with it
      SmallVector<LowerPass::Spot> Spots;
      for (const Entry &E : *Entries)
        Spots.push_back(LowerPass::find(*F, E));
      std::vector<bool> Done(Spots.size());
      for (size_t I = 0; I < Spots.size(); ++I) {
        if (Done[I])
          continue;
        SmallVector<const LowerPass::Spot *, 4> Same; // several ways through the same loop share one gate
        SmallVector<std::string, 4> Why;
        for (size_t J = I; J < Spots.size(); ++J)
          if (Spots[J].Header == Spots[I].Header && Spots[J].E->Kind == Spots[I].E->Kind && Spots[J].Loads == Spots[I].Loads)
            Same.push_back(&Spots[J]), Why.push_back(Not.str()), Done[J] = true;
        bool Touched = Not.empty() && apply(*F, Same, FAM, Why);
        for (size_t J = 0; J < Same.size(); ++J)
          said(M, *Same[J]->E, Why[J].empty(), Why[J]);
        if (!Touched)
          continue;
        Changed = true;
        FAM.invalidate(*F, PreservedAnalyses::none());
        if (verifyFunction(*F, &errs()))
          report_fatal_error("pare_x86_parsers: broken IR in " + F->getName());
      }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }

  // Lowers those entries that hold, all at one loop. `Why` says for each what is wrong with it, or nothing.
  static bool apply(Function &F, ArrayRef<const LowerPass::Spot *> Same, FunctionAnalysisManager &FAM, MutableArrayRef<std::string> Why) {
    DominatorTree DT(F);
    LoopInfo LI(DT);
    BasicBlock *H = Same[0]->Header;
    Loop *L = H ? LI.getLoopFor(H) : nullptr;
    StringRef Bad = !L || L->getHeader() != H ? "no loop starts at this block" : unusual(H) ? "the loop is entered in an unusual way" : Same.size() > 4 ? "too many ways for one loop" : "";
    if (!Bad.empty()) {
      for (std::string &X : Why)
        X = Bad.str();
      return false;
    }
    if (Same[0]->E->Kind == "bits") {
      Site S{F, *L, *Same[0]->E, Same[0]->Loads, DT, LI, {}};
      bool Done = bits(S);
      for (size_t I = 0; I < Same.size(); ++I)
        Why[I] = I ? "another entry was there first" : Done ? "" : S.Why;
      return Done;
    }
    std::vector<std::unique_ptr<Variant>> Good;
    LoadInst *Byte = Same[0]->Loads.size() == 1 ? Same[0]->Loads[0] : nullptr;
    for (size_t I = 0; I < Same.size(); ++I) {
      Site S{F, *L, *Same[I]->E, Same[I]->Loads, DT, LI, {}};
      auto V = std::make_unique<Variant>(*Same[I]->E);
      if (S.E.Kind != "run")
        S.no("no such kind of rewrite");
      else if (V->prepare(S, Byte, FAM.getResult<AAManager>(F)))
        Good.push_back(std::move(V));
      Why[I] = S.Why;
    }
    if (Good.empty())
      return false;
    // From here on the function changes.
    int64_t Peel = kMostCopies;
    for (auto &V : Good)
      Peel = std::min(Peel, V->E.num("peel", 8));
    const unsigned Copies = copies(*L, Peel);
    const bool GoesOn = any_of(Good, [](auto &V) { return V->GoesOn; });
    Gate G(*L, DT, LI, Byte->getDebugLoc(), Copies, GoesOn ? copies(*L, Good[0]->E.num("again", 8)) : 0);
    Value *Due = nullptr;
    for (auto &V : Good) {
      V->Fewest = fewest(V->E, Copies);
      Value *Ok = V->enough(G, *L);
      Due = Due ? G.B.CreateOr(Due, Ok) : Ok;
    }
    SmallVector<BasicBlock *, 5> Begin;
    for (size_t I = 0; I < Good.size(); ++I)
      Begin.push_back(G.block("pare.gate"));
    Begin.push_back(G.No);
    for (size_t I = 0; I < Good.size(); ++I)
      Good[I]->emit(G, Begin[I], Begin[I + 1], H);
    G.close(Begin[0], Due);
    return true;
  }
};

// What the planner starts from: for every loop, byte and way through the turn, the largest set of bytes that do the same.
struct ParsersSurveyPass : PassInfoMixin<ParsersSurveyPass> {
  static bool isRequired() { return true; }

  static std::string spot(const Instruction *I, const DenseMap<const BasicBlock *, unsigned> &Number) {
    unsigned N = 0;
    for (const Instruction &X : *I->getParent())
      if (&X == I)
        break;
      else
        N += X.getOpcode() == I->getOpcode();
    return (Twine(Number.lookup(I->getParent())) + ":" + Twine(N)).str();
  }

  static void look(Loop &L, LoadInst *Byte, bool Fold, BatchAAResults &AA, const DataLayout &DL, const DenseMap<const BasicBlock *, unsigned> &Number, json::Array &Out, std::set<std::string> &Not) {
    StringSet<> Seen;
    unsigned Budget = 96;
    for (unsigned Probe : {unsigned('a'), unsigned('0'), unsigned(' '), 0xc3u}) {
      std::vector<SmallVector<int, 4>> Todo{{}};
      while (!Todo.empty() && Budget--) {
        SmallVector<int, 4> Take = Todo.back();
        Todo.pop_back();
        Walk W(L, Byte, Probe, Take, Fold, DL);
        if (W.More && Take.size() < 8) {
          for (unsigned I = W.More; I-- > 0;) {
            Todo.push_back(Take);
            Todo.back().push_back(int(I));
          }
          continue;
        }
        if (!W.Why.empty()) {
          Not.insert(W.Why);
          continue;
        }
        Model M(W, L, Byte, AA, DL);
        if (!M.Why.empty()) {
          Not.insert(M.Why);
          continue;
        }
        std::string Effects = W.effects(), Way = W.way(), Ways;
        for (int I : Take)
          Ways += (Ways.empty() ? "" : ",") + std::to_string(I);
        if (!Seen.insert(Ways + "|" + Effects + (M.Dry ? Way : "")).second)
          continue;
        std::string Set(32, 0);
        unsigned Count = 0;
        StringMap<bool> Fits; // another way with the same effects, by the rule of `Variant::prepare`
        Fits[Way] = true;
        for (unsigned B = 0; B < 256; ++B) {
          Walk V(L, Byte, B, Take, Fold, DL);
          if (!V.Why.empty() || V.effects() != Effects)
            continue;
          auto [It, New] = Fits.try_emplace(V.way(), false);
          if (New && !M.Dry && M.Apart.empty()) {
            Model N(V, L, Byte, AA, DL);
            It->second = N.Why.empty() && !N.Dry && N.Apart.empty();
          }
          if (It->second)
            Set[B / 8] = char(uint8_t(Set[B / 8]) | 1 << (B % 8)), ++Count;
        }
        json::Array Tables, Cells, Moves, Asks; // Asks: what a state must be, or not be. The program checks it in front of a run
        for (auto &[P, By] : M.Moves) {
          auto Ask = [&](const char *How, const APInt &V) { Asks.push_back(json::Array{int64_t(Moves.size()), How, toString(V, 10, /*Signed=*/false)}); };
          for (auto &[K, V] : M.Held)
            if (V == P && K.isConst())
              Ask("eq", K.A.C);
          for (const Know &K : W.Needs)
            if (K.Kind == Know::Compare && ICmpInst::isEquality(K.P)) {
              Lin D = K.A.minus(K.B);
              if (D.T.size() == 1 && D.T[0].first == P && D.width() == widthOf(P->getType()) && (D.T[0].second.isOne() || D.T[0].second.isAllOnes()))
                Ask(K.P == CmpInst::ICMP_EQ ? "eq" : "ne", D.T[0].second.isOne() ? -D.C : D.C);
            }
          Moves.push_back(By.getSignificantBits() <= 63 ? By.getSExtValue() : INT64_MIN);
        }
        for (const Walk::Read *R : M.Tables)
          Tables.push_back(spot(R->I, Number));
        for (const Walk::Write *X : M.Cells)
          Cells.push_back(spot(X->I, Number));
        Out.push_back(json::Object{{"header", Number.lookup(L.getHeader())}, {"loads", spot(Byte, Number)}, {"ways", Ways}, {"fold", Fold}, {"set", toHex(Set, true)}, {"bytes", Count}, {"dry", M.Dry},
                                   {"held", int64_t(M.Held.size())}, {"moves", std::move(Moves)}, {"asks", std::move(Asks)}, {"tables", std::move(Tables)}, {"cells", std::move(Cells)}, {"copies", M.Out ? spot(M.Out->I, Number) : ""}, {"guards", int64_t(M.Apart.size())}});
      }
    }
  }

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &MAM) {
    auto &FAM = MAM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
    json::Object Functions;
    ModuleSlotTracker MST(&M);
    for (Function &F : M) {
      if (F.isDeclaration() || !forbidden(F).empty())
        continue;
      DominatorTree DT(F);
      LoopInfo LI(DT);
      if (LI.empty())
        continue;
      DenseMap<const BasicBlock *, unsigned> Number;
      for (BasicBlock &B : F)
        Number.insert({&B, Number.size()});
      json::Array Loops;
      std::map<unsigned, std::set<std::string>> Not; // why ways through a loop were no use
      std::optional<BatchAAResults> AA;
      for (Loop *L : LI.getLoopsInPreorder()) {
        if (unusual(L->getHeader()))
          continue;
        for (BasicBlock *B : L->blocks())
          if (LI.getLoopFor(B) == L)
            for (Instruction &I : *B)
              if (auto *X = dyn_cast<LoadInst>(&I); X && X->getType()->isIntegerTy(8) && X->isSimple() && !X->getPointerAddressSpace() && !L->isLoopInvariant(X->getPointerOperand())) {
                if (!AA)
                  AA.emplace(FAM.getResult<AAManager>(F)), AA->enableCrossIterationMode();
                look(*L, X, true, *AA, M.getDataLayout(), Number, Loops, Not[Number.lookup(L->getHeader())]);
                look(*L, X, false, *AA, M.getDataLayout(), Number, Loops, Not[Number.lookup(L->getHeader())]);
              }
      }
      json::Object Refused;
      for (auto &[Header, Reasons] : Not)
        Refused[std::to_string(Header)] = json::Array(Reasons);
      if (!Not.empty())
        Functions[F.getName().str()] = json::Object{{"ir", fingerprint(F, MST)}, {"loops", std::move(Loops)}, {"refused", std::move(Refused)}};
    }
    json::Object O{{"module", M.getModuleIdentifier()}, {"kernels", digest()}, {"functions", std::move(Functions)}};
    std::string S;
    raw_string_ostream(S) << json::Value(std::move(O)) << "\n";
    std::string Path = std::string(getenv("PARE_PARSERS_SURVEY")) + "/" + sha256(M.getModuleIdentifier()).substr(0, 24) + ".json";
    std::error_code EC;
    raw_fd_ostream OS(Path, EC);
    if (EC)
      errs() << "pare_x86_parsers: " << Path << ": " << EC.message() << "\n";
    else
      OS << S;
    return PreservedAnalyses::all();
  }
};

// The kernels that are written in LLVM IR, as functions, to be compiled and proved.
struct ParsersKernelsPass : PassInfoMixin<ParsersKernelsPass> {
  static bool isRequired() { return true; }

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    IR B(M.getContext());
    { // void pare_rows(ptr table, i8 want, ptr out)
      Function *F = Function::Create(FunctionType::get(B.getVoidTy(), {B.getPtrTy(), B.getInt8Ty(), B.getPtrTy()}, false), GlobalValue::ExternalLinkage, "pare_rows", M);
      F->setDoesNotThrow();
      F->addParamAttr(2, Attribute::NoAlias);
      B.SetInsertPoint(BasicBlock::Create(M.getContext(), "", F));
      auto [Low, High] = rows(B, F->getArg(0), F->getArg(1), Bytes());
      B.CreateAlignedStore(Low, F->getArg(2), Align(1));
      B.CreateAlignedStore(High, B.CreateConstGEP1_64(B.getInt8Ty(), F->getArg(2), 32), Align(1));
      B.CreateRetVoid();
    }
    auto Of = [](StringRef S) {
      Bytes R;
      for (char C : S)
        R.set(uint8_t(C));
      return R;
    };
    const Bytes All = Bytes().set(), Quote = Of("\""), Slash = Of("\\");
    Law L;
    L.Layers = 1, L.K[0][0] = All, L.C[0][0] = Quote; // every quote toggles; commas are counted outside
    L.Counts = {{Of(","), Bytes()}};
    sample(M, "pare_bits_toggle", L);
    L = Law(), L.Layers = 1, L.K[0][0] = ~Of("#\n"), L.C[0][0] = Of("#"); // from # to the end of the line; all bytes in there
    L.Counts = {{Bytes(), All}};
    sample(M, "pare_bits_latch", L);
    L = Law(), L.Layers = 1, L.K[0][0] = Slash, L.C[0][0] = Slash; // is the next byte escaped
    L.Counts = {{Bytes(), Of("n")}};
    sample(M, "pare_bits_parity", L);
    L = Law(), L.Layers = 2, L.K[0][0] = Slash, L.C[0][0] = Slash; // the same, then the quotes that are not escaped
    L.K[1][0] = L.K[1][1] = All, L.C[1][0] = Quote;
    L.Leave[0] = L.Leave[1] = Slash;
    L.Counts = {{Of(","), Bytes(), Bytes(), Of("{}[]:,")}};
    sample(M, "pare_bits_two", L);
    L.Layers = 3; // and comments that start outside of quotes, with what they do left open for five kinds of bytes
    L.K[2][0] = ~Of("#\n"), L.K[2][1] = L.K[2][3] = All, L.K[2][2] = ~Of("\n\x80\xff"), L.C[2][0] = Of("#");
    L.Leave[4] = Of("\r"), L.Leave[5] = Bytes(), L.Leave[6] = L.Leave[7] = Of("abcdefghijklmnopqrstuvwxyz");
    L.Counts = {};
    sample(M, "pare_bits_three", L);
    return PreservedAnalyses::none();
  }

private:
  // void f(ptr bytes, ptr state, ptr out): `block` for one law. state: a word per layer, then the pad at 24. out: After and
  // Before of each layer, the marks, the turns to count.
  static void sample(Module &M, StringRef Name, const Law &L) {
    IR B(M.getContext());
    Function *F = Function::Create(FunctionType::get(B.getVoidTy(), {B.getPtrTy(), B.getPtrTy(), B.getPtrTy()}, false), GlobalValue::ExternalLinkage, Name, M);
    F->setDoesNotThrow();
    F->addParamAttr(2, Attribute::NoAlias);
    B.SetInsertPoint(BasicBlock::Create(M.getContext(), "", F));
    auto *V32 = FixedVectorType::get(B.getInt8Ty(), 32);
    auto At = [&](unsigned Arg, unsigned Offset) { return B.CreateConstGEP1_64(B.getInt8Ty(), F->getArg(Arg), Offset); };
    Block K{B, {B.CreateAlignedLoad(V32, At(0, 0), Align(1)), B.CreateAlignedLoad(V32, At(0, 32), Align(1))}, {}};
    SmallVector<Value *, 3> State;
    for (unsigned J = 0; J < L.Layers; ++J)
      State.push_back(B.CreateAlignedLoad(B.getInt64Ty(), At(1, 8 * J), Align(8)));
    Blocked R = block(K, L, State, B.CreateAlignedLoad(B.getInt64Ty(), At(1, 24), Align(8)));
    unsigned N = 0;
    auto Put = [&](Value *V) { B.CreateAlignedStore(V, At(2, 8 * N++), Align(8)); };
    for (const Layer &Y : R.Layers)
      Put(Y.After), Put(Y.Before);
    Put(R.Leave);
    for (Value *V : R.Counts)
      Put(V);
    B.CreateRetVoid();
  }
};

void addParsers(ModulePassManager &MPM) {
  if (wants("PARE_PARSERS_SURVEY"))
    MPM.addPass(ParsersSurveyPass());
  if (wants("PARE_PARSERS_PLAN"))
    MPM.addPass(ParsersPass());
}

} // namespace parsers
} // namespace

extern "C" LLVM_ATTRIBUTE_VISIBILITY_DEFAULT PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "pare_x86_parsers", LLVM_VERSION_STRING, [](PassBuilder &PB) {
            PB.registerPipelineParsingCallback([](StringRef Name, ModulePassManager &MPM, ArrayRef<PassBuilder::PipelineElement>) {
              if (Name == "pare-parsers-kernels")
                MPM.addPass(parsers::ParsersKernelsPass());
              else if (Name == "pare-x86-parsers")
                parsers::addParsers(MPM);
              else
                return false;
              return true;
            });
            if (!wants("PARE_PARSERS_SURVEY") && !wants("PARE_PARSERS_PLAN"))
              return;
            PB.registerOptimizerEarlyEPCallback([](ModulePassManager &MPM, OptimizationLevel L, ThinOrFullLTOPhase Phase) {
              if (L != OptimizationLevel::O0 && Phase != ThinOrFullLTOPhase::ThinLTOPreLink)
                parsers::addParsers(MPM);
            });
          }};
}
