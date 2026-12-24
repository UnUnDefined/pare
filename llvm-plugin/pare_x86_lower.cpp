// Pare layer 2B: replace turns of a scalar loop by proved x86-64 code, inside rustc's own LLVM.
//
//   PARE_X86_PLAN=<file>    lower what the plan of tools/pare_opt_x86/planner.py asks for
//   PARE_X86_SURVEY=<dir>   write one fingerprint per function, for the planner. Changes nothing
//   PARE_X86_LOG=<file>     one JSON line for every entry that was lowered or skipped, and why
//
// Without the first two the plugin adds no pass at all.
//
// THE REWRITE. No loop is ever replaced (the one exception, a single value, is the step of `crc32c`). In front of a loop, or of each of its turns, goes a test and a "fast forward":
// code that performs the next K turns of the loop at once and then enters the untouched loop with its phis moved on by
// K turns. Every way out of the loop, every value used after it and every odd turn stay with the original code. So the
// only claim to get right is: "these K turns happen, none of them leaves the loop, and this is what they do".
//
// PEELING. A search that ends after three bytes must not pay for a vector. With `peel` = P in a plan entry, P plain copies of
// a turn go in front of the test, so a search that ends within P turns runs the instructions of the original loop and no others.
//
// WHERE. In a normal build a module is rewritten where LLVM's OptimizerEarly extension point is. The pipeline of a fat LTO link
// has no such point; there functions are rewritten one at a time where the vectorizer starts, which is also where the contract
// plugin describes them. A survey says which of the two places a fingerprint is from, so that no proof is used for the other.
//
// WHY IT MAY BE BELIEVED. A plan entry is only a hint. Whatever it says is derived again here from the IR:
//   * `Walker` executes one turn with linear forms for the counters and constants for the bytes that matter. It must
//     understand every instruction on the way, else the loop is skipped.
//   * How many turns are left comes from the exits it saw, with unsigned arithmetic that is exact for all inputs.
//   * scan: all 256 bytes are tried, so the set of bytes with an idle turn is known, not believed.
//   * limbs, codecs and sums: what a turn computes is compared with the kernel on edge cases and random values. The
//     proof for all values is the planner's; it holds for this very function because the fingerprint must match.
// Anything unexpected leaves the function alone. A function that does not verify afterwards stops the compiler.
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsX86.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/ModuleSlotTracker.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/Verifier.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include "llvm/Transforms/Utils/ValueMapper.h"
#include <cstdlib>
#include <memory>
#include <optional>
#include <random>

using namespace llvm;

// -- kernels in assembly ------------------------------------------------------------------------------------------
//
// tools/pare_opt_x86/kernels.py reads these texts out of this file, assembles them and proves them. A plan carries the
// hash of all of them, so a kernel that was edited after its proof is refused.

// A search that skips turns. In: rdi = address of the byte that the next turn reads, rsi = n >= 1 turns left.
// Out: rax = k <= n, and the bytes rdi[0 .. k) are all idle. Reads whole blocks of 32 bytes, each inside one page that
// holds a byte the loop itself reads. LLVM IR has no load that may pass the end of an object, hence assembly.
// @CLASS@ turns the block in ymm0 into eax = the bytes that are not idle, one bit each, and ZF = there are none.
static const char kScan[] = R"pare(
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

// Rows of a table by the low half of a byte, one bit per high half. `low`: bytes from 0x80 on are idle and a set bit
// means stop; `high`: bytes from 0x80 on stop and a set bit means idle; `full`: any set, a set bit means stop.
static const char kClass_low[] = R"pare(
    vpsrlw ymm1, ymm0, 4
    vpshufb ymm2, ymm3, ymm0
    vpand ymm1, ymm1, ymm5
    vpshufb ymm1, ymm4, ymm1
    vpand ymm1, ymm1, ymm2
    vpcmpeqb ymm1, ymm1, ymm6
    vpmovmskb eax, ymm1
    xor eax, -1
)pare";
static const char kClass_high[] = R"pare(
    vpsrlw ymm1, ymm0, 4
    vpshufb ymm2, ymm3, ymm0
    vpand ymm1, ymm1, ymm5
    vpshufb ymm1, ymm4, ymm1
    vpand ymm1, ymm1, ymm2
    vpcmpeqb ymm1, ymm1, ymm6
    vpmovmskb eax, ymm1
    test eax, eax
)pare";
static const char kClass_full[] = R"pare(
    vpxor ymm1, ymm8, ymm0
    vpshufb ymm2, ymm3, ymm0
    vpshufb ymm1, ymm7, ymm1
    vpor ymm2, ymm2, ymm1
    vpsrlw ymm1, ymm0, 4
    vpand ymm1, ymm1, ymm5
    vpshufb ymm1, ymm4, ymm1
    vpand ymm1, ymm1, ymm2
    vpcmpeqb ymm1, ymm1, ymm6
    vpmovmskb eax, ymm1
    xor eax, -1
)pare";
// Up to three single bytes stop.
static const char kClass_eq1[] = R"pare(
    vpcmpeqb ymm1, ymm0, ymm3
    vpmovmskb eax, ymm1
    test eax, eax
)pare";
static const char kClass_eq2[] = R"pare(
    vpcmpeqb ymm1, ymm0, ymm3
    vpcmpeqb ymm2, ymm0, ymm4
    vpor ymm1, ymm1, ymm2
    vpmovmskb eax, ymm1
    test eax, eax
)pare";
static const char kClass_eq3[] = R"pare(
    vpcmpeqb ymm1, ymm0, ymm3
    vpcmpeqb ymm2, ymm0, ymm4
    vpor ymm1, ymm1, ymm2
    vpcmpeqb ymm2, ymm0, ymm5
    vpor ymm1, ymm1, ymm2
    vpmovmskb eax, ymm1
    test eax, eax
)pare";
// Idle: ymm3 <= byte <= ymm3 + ymm4, modulo 256.
static const char kClass_range[] = R"pare(
    vpsubb ymm1, ymm0, ymm3
    vpminub ymm2, ymm1, ymm4
    vpcmpeqb ymm1, ymm1, ymm2
    vpmovmskb eax, ymm1
    xor eax, -1
)pare";
// Bytes from 0x80 on stop.
static const char kClass_sign[] = R"pare(
    vpmovmskb eax, ymm0
    test eax, eax
)pare";

// acc[0..n) += b[0..n) * c + carry over 64-bit limbs, as a function: rdi = acc, rsi = b, rdx = c, rcx = n, r8 = carry,
// result = the carry. The text of `synth_adx_mul_acc(8)`. adcx and adox have no intrinsic.
static const char kMulAcc[] = R"pare(
    test rcx, rcx
    jne .Lnonempty
    mov rax, r8
    ret
.Lnonempty:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r15, r8
    mov rbx, rcx
    and ebx, 7
    shr rcx, 3
    xor r11d, r11d
    test rcx, rcx
    jz .Ltail_check
    .p2align 4
.Lloop:
    mulx r9, r8, [rsi]
    mulx r10, r12, [rsi + 8]
    adcx r8, r15
    adox r8, [rdi]
    mov [rdi], r8
    mulx r14, r13, [rsi + 16]
    adcx r12, r9
    adox r12, [rdi + 8]
    mov [rdi + 8], r12
    mulx r15, r9, [rsi + 24]
    adcx r13, r10
    adox r13, [rdi + 16]
    mov [rdi + 16], r13
    mulx r10, r8, [rsi + 32]
    adcx r9, r14
    adox r9, [rdi + 24]
    mov [rdi + 24], r9
    mulx r14, r12, [rsi + 40]
    adcx r8, r15
    adox r8, [rdi + 32]
    mov [rdi + 32], r8
    mulx r15, r13, [rsi + 48]
    adcx r12, r10
    adox r12, [rdi + 40]
    mov [rdi + 40], r12
    mulx r9, r10, [rsi + 56]
    adcx r13, r14
    adox r13, [rdi + 48]
    mov [rdi + 48], r13
    adcx r10, r15
    adox r10, [rdi + 56]
    mov [rdi + 56], r10
    mov r15, r9
    adcx r15, r11
    adox r15, r11
    lea rsi, [rsi + 64]
    lea rdi, [rdi + 64]
    dec rcx
    jne .Lloop
.Ltail_check:
    test rbx, rbx
    jz .Ldone
.Ltail:
    mulx r9, r8, [rsi]
    adcx r8, r15
    adox r8, [rdi]
    mov [rdi], r8
    mov r15, r9
    adcx r15, r11
    adox r15, r11
    lea rsi, [rsi + 8]
    lea rdi, [rdi + 8]
    dec rbx
    jne .Ltail
.Ldone:
    mov rax, r15
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
)pare";

struct ScanClass {
  const char *Name, *Text;
  unsigned Tables;     // vector registers from ymm3 on that it wants
  const char *Clobber; // vector registers it changes
};
static const ScanClass kClasses[] = {
    {"low", kClass_low, 4, "~{ymm0},~{ymm1},~{ymm2}"},   {"high", kClass_high, 4, "~{ymm0},~{ymm1},~{ymm2}"},
    {"full", kClass_full, 6, "~{ymm0},~{ymm1},~{ymm2}"}, {"eq1", kClass_eq1, 1, "~{ymm0},~{ymm1}"},
    {"eq2", kClass_eq2, 2, "~{ymm0},~{ymm1},~{ymm2}"},   {"eq3", kClass_eq3, 3, "~{ymm0},~{ymm1},~{ymm2}"},
    {"range", kClass_range, 2, "~{ymm0},~{ymm1},~{ymm2}"}, {"sign", kClass_sign, 0, "~{ymm0}"}};

namespace {

std::string sha256(StringRef Text) {
  SHA256 H;
  H.update(Text);
  auto D = H.final();
  return toHex(ArrayRef<uint8_t>(D.data(), D.size()), /*LowerCase=*/true);
}

// The kernels that take part in a rewrite, by content.
std::string kernelDigest() {
  std::string All = kScan;
  for (const ScanClass &C : kClasses)
    All += std::string(C.Name) + ":" + C.Text;
  All += kMulAcc;
  return sha256(All);
}

// -- a turn of a loop, executed -----------------------------------------------------------------------------------

// C + the sum of symbol * coefficient, modulo 2^width. Pointers count as 64-bit integers.
struct Lin {
  APInt C;
  SmallVector<std::pair<Value *, APInt>, 4> T;

  explicit Lin(APInt C) : C(std::move(C)) {}
  unsigned width() const { return C.getBitWidth(); }
  bool isConst() const { return T.empty(); }
  void add(Value *V, const APInt &K) {
    for (auto *It = T.begin(); It != T.end(); ++It)
      if (It->first == V) {
        It->second += K;
        if (It->second.isZero())
          T.erase(It);
        return;
      }
    if (!K.isZero())
      T.push_back({V, K});
  }
  void add(const Lin &O, const APInt &K) {
    C += O.C * K;
    for (auto &[V, X] : O.T)
      add(V, X * K);
  }
  Lin minus(const Lin &O) const {
    Lin R = *this;
    R.add(O, APInt::getAllOnes(width()));
    return R;
  }
  Lin trunc(unsigned W) const {
    Lin R(C.trunc(W));
    for (auto &[V, X] : T)
      R.add(V, X.trunc(W));
    return R;
  }
  bool operator==(const Lin &O) const {
    if (width() != O.width())
      return false;
    Lin D = minus(O);
    return D.isConst() && D.C.isZero();
  }
};

// What is known about a value: nothing, a linear form, or that it is the bit `P(L, R)`.
struct Val {
  enum { Unknown, Linear, Compare } Kind = Unknown;
  Lin L{APInt(1, 0)}, R{APInt(1, 0)};
  CmpInst::Predicate P = CmpInst::ICMP_EQ;

  static Val linear(Lin L) {
    Val V;
    V.Kind = Linear;
    V.L = std::move(L);
    return V;
  }
  static Val constant(APInt C) { return linear(Lin(std::move(C))); }
  bool isConst() const { return Kind == Linear && L.isConst(); }
};

struct Exit { // the loop is left when P(A, B)
  CmpInst::Predicate P;
  Lin A, B;
  bool operator==(const Exit &O) const { return P == O.P && A == O.A && B == O.B; }
};

struct Access {
  Instruction *I;
  Val Address, Value;
};

using Fixed = DenseMap<const Value *, APInt>;

unsigned widthOf(Type *T) {
  if (auto *I = dyn_cast<IntegerType>(T))
    return I->getBitWidth() <= 128 ? I->getBitWidth() : 0;
  if (auto *P = dyn_cast<PointerType>(T))
    return P->getAddressSpace() == 0 ? 64 : 0;
  return 0;
}

// Follows control through one turn. `Why` says what it did not understand; then nothing else may be used.
struct Turn {
  std::string Why;
  SmallVector<Exit, 4> Exits; // in the order of the program: tests on counters that did not leave
  SmallVector<Access, 4> Loads, Stores;
  SmallVector<std::pair<PHINode *, Val>, 8> Next;
  SmallVector<const Instruction *, 32> Path;
  BasicBlock *Left = nullptr; // a constant condition leaves the loop

  Turn(Loop &L, const Fixed &F, const DataLayout &DL) : L(L), F(F), DL(DL) { run(); }

private:
  Loop &L;
  const Fixed &F;
  const DataLayout &DL;
  DenseMap<const Value *, Val> Known;

  bool fail(const Twine &T) {
    Why = T.str();
    return false;
  }

  Val get(Value *V) {
    unsigned W = widthOf(V->getType());
    if (!W)
      return {};
    if (auto It = F.find(V); It != F.end())
      return Val::constant(It->second);
    if (auto *C = dyn_cast<ConstantInt>(V))
      return Val::constant(C->getValue());
    if (isa<ConstantPointerNull>(V))
      return Val::constant(APInt(64, 0));
    if (isa<UndefValue>(V)) // and poison
      return {};
    if (auto *C = dyn_cast<Constant>(V)) {
      if (!V->getType()->isPointerTy())
        return {};
      APInt Off(64, 0);
      Value *Base = C->stripAndAccumulateConstantOffsets(DL, Off, /*AllowNonInbounds=*/true);
      if (!isa<GlobalVariable>(Base))
        return {};
      Lin R(Off);
      R.add(Base, APInt(64, 1));
      return Val::linear(R);
    }
    auto *I = dyn_cast<Instruction>(V);
    if (I && L.contains(I) && !(isa<PHINode>(I) && I->getParent() == L.getHeader()))
      return Known.lookup(V); // unknown when the path did not pass it
    Lin R(APInt(W, 0));
    R.add(V, APInt(W, 1));
    return Val::linear(R);
  }

  Val compare(ICmpInst &I) {
    Val A = get(I.getOperand(0)), B = get(I.getOperand(1));
    if (A.Kind != Val::Linear || B.Kind != Val::Linear)
      return {};
    CmpInst::Predicate P = I.getPredicate();
    if (A.isConst() && B.isConst())
      return Val::constant(APInt(1, ICmpInst::compare(A.L.C, B.L.C, P)));
    Lin D = A.L.minus(B.L);
    if (D.isConst() && ICmpInst::isEquality(P))
      return Val::constant(APInt(1, D.C.isZero() == (P == CmpInst::ICMP_EQ)));
    Val R;
    R.Kind = Val::Compare;
    R.P = P, R.L = A.L, R.R = B.L;
    return R;
  }

  static Val inverted(Val V) {
    if (V.Kind == Val::Compare)
      V.P = CmpInst::getInversePredicate(V.P);
    else if (V.isConst())
      V.L.C.flipAllBits();
    else
      return {};
    return V;
  }

  Val gep(GEPOperator &G) {
    Val Base = get(G.getPointerOperand());
    if (Base.Kind != Val::Linear)
      return {};
    SmallMapVector<Value *, APInt, 4> Var;
    APInt Off(64, 0);
    if (!G.collectOffset(DL, 64, Var, Off))
      return {};
    Lin R = Base.L;
    R.C += Off;
    for (auto &[V, Scale] : Var) {
      Val X = get(V);
      if (X.Kind != Val::Linear || (X.L.width() != 64 && !X.isConst()))
        return {};
      R.add(X.L.width() == 64 ? X.L : Lin(X.L.C.sextOrTrunc(64)), Scale);
    }
    return Val::linear(R);
  }

  Val load(LoadInst &I, const Val &Address) {
    if (Address.Kind != Val::Linear || Address.L.T.size() != 1 || !Address.L.T[0].second.isOne())
      return {};
    auto *G = dyn_cast<GlobalVariable>(Address.L.T[0].first);
    if (!G || !G->isConstant() || !G->hasDefinitiveInitializer())
      return {};
    if (auto *C = dyn_cast_or_null<ConstantInt>(
            ConstantFoldLoadFromConst(G->getInitializer(), I.getType(), Address.L.C, DL)))
      return Val::constant(C->getValue());
    return {};
  }

  Val eval(Instruction &I) {
    unsigned W = widthOf(I.getType());
    if (!W)
      return {};
    if (auto *G = dyn_cast<GEPOperator>(&I))
      return gep(*G);
    if (auto *C = dyn_cast<ICmpInst>(&I))
      return compare(*C);
    // With nothing but constants this is LLVM's own constant folder. Poison is not a constant.
    SmallVector<Constant *, 3> Ops;
    for (Value *V : I.operands()) {
      Val X = get(V);
      if (auto *C = dyn_cast<Function>(V))
        Ops.push_back(C);
      else if (X.isConst() && V->getType()->isIntegerTy())
        Ops.push_back(ConstantInt::get(V->getContext(), X.L.C));
      else
        break;
    }
    if (Ops.size() == I.getNumOperands()) {
      if (auto *C = dyn_cast_or_null<ConstantInt>(ConstantFoldInstOperands(&I, Ops, DL)))
        return Val::constant(C->getValue());
      return {};
    }
    auto Op = [&](unsigned N) { return get(I.getOperand(N)); };
    APInt One(W, 1);
    if (I.isBitwiseLogicOp()) { // x | 0, x ^ 0 and x & -1 are x
      const APInt Neutral = I.getOpcode() == Instruction::And ? APInt::getAllOnes(W) : APInt::getZero(W);
      for (unsigned N : {0u, 1u})
        if (Val A = Op(N); A.isConst() && A.L.C == Neutral)
          return Op(1 - N);
    }
    if (I.getOpcode() == Instruction::Or && W == 1) {
      Val A = Op(0), B = Op(1);
      if (A.isConst())
        return A.L.C.isZero() ? B : A;
      return B.isConst() ? (B.L.C.isZero() ? A : B) : Val();
    }
    switch (I.getOpcode()) {
    case Instruction::Or: // without a common bit it is a sum
      if (!cast<PossiblyDisjointInst>(I).isDisjoint())
        return {};
      [[fallthrough]];
    case Instruction::Add:
    case Instruction::Sub: {
      Val A = Op(0), B = Op(1);
      if (A.Kind != Val::Linear || B.Kind != Val::Linear)
        return {};
      A.L.add(B.L, I.getOpcode() == Instruction::Sub ? APInt::getAllOnes(W) : One);
      return A;
    }
    case Instruction::And: {
      Val A = Op(0), B = Op(1);
      if (W > 1)
        return {};
      if (A.isConst())
        return A.L.C.isZero() ? A : B;
      return B.isConst() ? (B.L.C.isZero() ? B : A) : Val();
    }
    case Instruction::Xor: {
      Val A = Op(0), B = Op(1);
      if (W > 1 || !B.isConst())
        return {};
      return B.L.C.isZero() ? A : inverted(A);
    }
    case Instruction::Mul:
    case Instruction::Shl: {
      Val A = Op(0), B = Op(1);
      if (A.Kind != Val::Linear || !B.isConst() || (I.getOpcode() == Instruction::Shl && B.L.C.uge(W)))
        return {};
      Lin R(APInt(W, 0));
      R.add(A.L, I.getOpcode() == Instruction::Shl ? One.shl(B.L.C) : B.L.C);
      return Val::linear(R);
    }
    case Instruction::Trunc: {
      Val A = Op(0);
      return A.Kind == Val::Linear ? Val::linear(A.L.trunc(W)) : Val();
    }
    case Instruction::PtrToInt: {
      Val A = Op(0);
      return A.Kind == Val::Linear && W == 64 ? A : Val();
    }
    case Instruction::Select: {
      Val C = Op(0), A = Op(1), B = Op(2);
      if (C.isConst())
        return C.L.C.isZero() ? B : A;
      if (W == 1 && A.isConst() && B.isConst() && A.L.C != B.L.C)
        return A.L.C.isZero() ? inverted(C) : C;
      if (A.Kind == Val::Linear && B.Kind == Val::Linear && A.L == B.L)
        return A;
      return {};
    }
    case Instruction::Freeze: {
      Val A = Op(0);
      return A.isConst() || isGuaranteedNotToBePoison(I.getOperand(0)) ? A : Val();
    }
    default:
      return {};
    }
  }

  bool harmless(CallInst &C) {
    if (auto *I = dyn_cast<IntrinsicInst>(&C))
      switch (I->getIntrinsicID()) {
      case Intrinsic::assume:
      case Intrinsic::lifetime_start:
      case Intrinsic::lifetime_end:
      case Intrinsic::experimental_noalias_scope_decl:
      case Intrinsic::donothing:
        return true;
      default:
        return I->doesNotAccessMemory() && I->willReturn() && I->doesNotThrow() && !I->isConvergent();
      }
    return false;
  }

  bool run() {
    BasicBlock *H = L.getHeader(), *B = H, *From = nullptr;
    SmallPtrSet<BasicBlock *, 16> Seen;
    for (;;) {
      if (!Seen.insert(B).second)
        return fail("a turn passes a block twice");
      for (Instruction &I : *B) {
        Path.push_back(&I);
        if (auto *P = dyn_cast<PHINode>(&I)) {
          if (B != H)
            Known[P] = get(P->getIncomingValueForBlock(From));
          continue;
        }
        if (I.isTerminator())
          break;
        if (F.count(&I)) {
          if (auto *X = dyn_cast<LoadInst>(&I); X && !X->isSimple())
            return fail("a load that is atomic or volatile");
          else if (X)
            Loads.push_back({X, get(X->getPointerOperand()), Val::constant(F.lookup(&I))});
          else
            return fail("only loads can be fixed");
          continue;
        }
        if (auto *X = dyn_cast<LoadInst>(&I)) {
          if (!X->isSimple())
            return fail("a load that is atomic or volatile");
          Val A = get(X->getPointerOperand()), V = load(*X, A);
          if (!V.isConst()) {
            if (unsigned W = widthOf(X->getType())) { // some value, the same wherever this turn uses it
              V = Val::constant(APInt(W, 0));
              V.L.add(X, APInt(W, 1));
            }
            Loads.push_back({X, A, V});
          }
          Known[X] = V;
          continue;
        }
        if (auto *X = dyn_cast<StoreInst>(&I)) {
          if (!X->isSimple())
            return fail("a store that is atomic or volatile");
          Stores.push_back({X, get(X->getPointerOperand()), get(X->getValueOperand())});
          continue;
        }
        if (auto *C = dyn_cast<CallInst>(&I); C && !harmless(*C))
          return fail("a call");
        else if (!C && (I.mayReadOrWriteMemory() || I.mayThrow() || !I.willReturn()))
          return fail("an instruction with side effects");
        if (!I.getType()->isVoidTy())
          Known[&I] = eval(I);
      }
      BasicBlock *To = nullptr;
      Instruction *T = B->getTerminator();
      if (auto *U = dyn_cast<UncondBrInst>(T))
        To = U->getSuccessor(0);
      else if (auto *C = dyn_cast<CondBrInst>(T)) {
        Val V = get(C->getCondition());
        BasicBlock *Yes = C->getSuccessor(0), *No = C->getSuccessor(1);
        if (V.isConst())
          To = V.L.C.isZero() ? No : Yes;
        else if (V.Kind != Val::Compare)
          return fail("a branch on something that is not known");
        else if (L.contains(Yes) == L.contains(No))
          return fail("a counter decides between two ways through the loop");
        else {
          bool Leaves = L.contains(No);
          Exit E{Leaves ? V.P : CmpInst::getInversePredicate(V.P), V.L, V.R};
          Exits.push_back(E);
          To = Leaves ? No : Yes;
        }
      } else if (auto *S = dyn_cast<SwitchInst>(T)) {
        Val V = get(S->getCondition());
        if (!V.isConst())
          return fail("a switch on something that is not known");
        To = S->findCaseValue(ConstantInt::get(S->getContext(), V.L.C))->getCaseSuccessor();
      } else
        return fail("a terminator that is not a branch");
      From = B;
      if (!L.contains(To)) {
        Left = To;
        return true;
      }
      if (To == H)
        break;
      B = To;
    }
    for (PHINode &P : H->phis())
      Next.push_back({&P, get(P.getIncomingValueForBlock(From))});
    return true;
  }
};

// -- moving on ----------------------------------------------------------------------------------------------------

using Steps = SmallVector<std::pair<PHINode *, APInt>, 8>;

// The change of every header phi in one turn. Those in `State` are allowed to change in other ways.
bool steps(const Turn &T, Steps &Out, SmallVectorImpl<PHINode *> *State = nullptr) {
  for (auto &[P, V] : T.Next) {
    unsigned W = widthOf(P->getType());
    if (W && V.Kind == Val::Linear) {
      Lin D = V.L;
      D.add(P, APInt::getAllOnes(W));
      if (D.isConst()) {
        Out.push_back({P, D.C});
        continue;
      }
    }
    if (!State)
      return false;
    State->push_back(P);
  }
  return true;
}

// How much a linear form changes per turn; nothing if it contains a phi without a constant step.
std::optional<APInt> stepOf(const Lin &X, const Steps &S, const Loop &L) {
  APInt R(X.width(), 0);
  for (auto &[V, K] : X.T) {
    auto *I = dyn_cast<Instruction>(V);
    if (!I || !L.contains(I))
      continue; // the same in every turn
    auto *P = dyn_cast<PHINode>(I);
    if (!P || P->getParent() != L.getHeader())
      return std::nullopt; // something this turn has read
    const auto *It = find_if(S, [&](auto &Y) { return Y.first == P; });
    if (It == S.end())
      return std::nullopt;
    R += It->second.zextOrTrunc(X.width()) * K;
    if (It->second.getBitWidth() < X.width())
      return std::nullopt;
  }
  return R;
}

using Now = DenseMap<Value *, Value *>; // header phi -> its value where the new code stands

// Values are frozen before the new code computes with them. The loop may leave by its first exit before it ever looks at the
// operands of its second one; a test in front of the loop looks at all of them at once, and a branch on poison is undefined.
// Where the loop does look, frozen or not is the same.
struct Emitter {
  IRBuilder<> &B;
  const Now &At;
  mutable DenseMap<Value *, Value *> Frozen = DenseMap<Value *, Value *>();

  Value *value(Value *V) const {
    if (auto It = At.find(V); It != At.end())
      V = It->second;
    if (isGuaranteedNotToBeUndefOrPoison(V))
      return V;
    Value *&F = Frozen[V];
    return F ? F : F = B.CreateFreeze(V);
  }
  Value *integer(const Lin &X) const {
    unsigned W = X.width();
    Value *R = nullptr;
    auto Plus = [&](Value *V) { R = R ? B.CreateAdd(R, V) : V; };
    for (auto &[V, K] : X.T) {
      Value *Y = value(V);
      if (Y->getType()->isPointerTy())
        Y = B.CreatePtrToInt(Y, B.getInt64Ty());
      if (Y->getType()->getIntegerBitWidth() > W)
        Y = B.CreateTrunc(Y, B.getIntNTy(W));
      if (K.isAllOnes() && R) {
        R = B.CreateSub(R, Y);
        continue;
      }
      Plus(K.isOne() ? Y : B.CreateMul(Y, ConstantInt::get(B.getContext(), K)));
    }
    Constant *C = ConstantInt::get(B.getContext(), X.C);
    if (!R)
      return C;
    return X.C.isZero() ? R : B.CreateAdd(R, C);
  }
  // The pointer that this form describes: one pointer plus an integer.
  Value *pointer(const Lin &X) const {
    Lin Rest(X.C);
    Value *Base = nullptr;
    for (auto &[V, K] : X.T)
      if (V->getType()->isPointerTy() && K.isOne() && !Base)
        Base = V;
      else
        Rest.add(V, K);
    Value *I = integer(Rest);
    if (auto *C = dyn_cast<ConstantInt>(I); C && C->isZero())
      return value(Base);
    return B.CreateGEP(B.getInt8Ty(), value(Base), I);
  }
};

bool isAddress(const Val &V) {
  if (V.Kind != Val::Linear || V.L.width() != 64)
    return false;
  unsigned Pointers = 0;
  for (auto &[S, K] : V.L.T) {
    if (S->getType()->isPointerTy() && !K.isOne())
      return false;
    Pointers += S->getType()->isPointerTy();
  }
  return Pointers == 1;
}

// The number of turns t = 0, 1, ... for which an exit is certain not to be taken.
struct Bound {
  enum { Never, Invariant, Equal, Down, Up } Kind = Never;
  Exit E;
  APInt Step; // per turn, positive
  bool Strict = false;

  // Leaves when P(A, B). Only shapes whose count is exact without assuming that nothing wraps around.
  static std::optional<Bound> of(Exit E, const Steps &S, const Loop &L) {
    auto DA = stepOf(E.A, S, L), DB = stepOf(E.B, S, L);
    if (!DA || !DB)
      return std::nullopt;
    if (DA->isZero() && DB->isZero())
      return Bound{Invariant, E, *DA};
    if (E.P == CmpInst::ICMP_EQ) { // A - B walks towards 0 in steps of |d| from the side it is on
      Lin D = E.A.minus(E.B);
      APInt Step = *DA - *DB;
      if (Step.isZero())
        return Bound{Invariant, E, Step};
      if (Step.isNegative()) // the distance left is D itself
        return Bound{Equal, Exit{E.P, D, Lin(APInt(D.width(), 0))}, -Step};
      return Bound{Equal, Exit{E.P, Lin(APInt(D.width(), 0)).minus(D), Lin(APInt(D.width(), 0))}, Step};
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
    return Bound{Falls ? Down : Up, E, Falls ? -*DA : *DA, E.P == CmpInst::ICMP_ULT || E.P == CmpInst::ICMP_UGT};
  }

  Value *emit(const Emitter &M) const {
    IRBuilder<> &B = M.B;
    Type *I64 = B.getInt64Ty();
    if (Kind == Invariant)
      return B.CreateSelect(B.CreateICmp(E.P, M.integer(E.A), M.integer(E.B)), ConstantInt::get(I64, 0),
                            ConstantInt::get(I64, INT64_MAX));
    auto Over = [&](Value *X) -> Value * {
      return Step.isOne() ? X : B.CreateUDiv(X, ConstantInt::get(B.getContext(), Step));
    };
    Value *R, *A = M.integer(E.A);
    if (Kind == Equal)
      R = Over(A); // |d| * t = A is not reached by t < floor(A / |d|)
    else {
      // Down leaves when A < B (strict) or A <= B; stays for t with A - s*t >= B or > B. Up is the mirror image.
      Value *X = M.integer(E.B), *Room = Kind == Down ? B.CreateSub(A, X) : B.CreateSub(X, A);
      Value *Has = Kind == Down ? B.CreateICmp(Strict ? CmpInst::ICMP_UGE : CmpInst::ICMP_UGT, A, X)
                                : B.CreateICmp(Strict ? CmpInst::ICMP_ULE : CmpInst::ICMP_ULT, A, X);
      Constant *One = ConstantInt::get(A->getType(), 1);
      // Strict: turns with s*t <= Room. Otherwise s*t < Room, that is s*t <= Room - 1.
      Value *Last = Over(Strict ? Room : B.CreateSub(Room, One));
      // Last + 1 can only wrap to 0, which is a safe answer.
      R = B.CreateSelect(Has, B.CreateAdd(Last, One), ConstantInt::get(A->getType(), 0));
    }
    return R->getType()->getIntegerBitWidth() > 64
               ? B.CreateTrunc(B.CreateBinaryIntrinsic(Intrinsic::umin, R, ConstantInt::get(R->getType(), INT64_MAX)), I64)
               : B.CreateZExt(R, I64);
  }
};

struct Counted {
  SmallVector<Bound, 4> Bounds;
  std::string Why;

  bool add(const Turn &T, const Steps &S, const Loop &L) {
    for (const Exit &E : T.Exits) {
      if (any_of(Seen, [&](const Exit &X) { return X == E; }))
        continue;
      Seen.push_back(E);
      auto X = Bound::of(E, S, L);
      if (!X) {
        Why = "an exit whose turn cannot be computed";
        return false;
      }
      Bounds.push_back(*X);
    }
    return true;
  }
  Value *emit(const Emitter &M) const {
    Value *N = nullptr;
    for (const Bound &X : Bounds) {
      Value *V = X.emit(M);
      N = N ? M.B.CreateBinaryIntrinsic(Intrinsic::umin, N, V) : V;
    }
    return N ? N : ConstantInt::get(M.B.getInt64Ty(), INT64_MAX);
  }

private:
  SmallVector<Exit, 4> Seen;
};

// The place for new code, in front of the loop or of each turn, and the way back.
struct Place {
  Loop &L;
  BasicBlock *Test, *Rest;
  Now At;
  SmallVector<std::pair<PHINode *, PHINode *>, 8> Merged; // header phi -> its value from here on

  Place(Loop &L, bool EveryTurn) : L(L) {
    BasicBlock *H = L.getHeader();
    LLVMContext &C = H->getContext();
    if (EveryTurn) {
      Rest = H->splitBasicBlock(H->getFirstNonPHIIt(), "pare.rest");
      Test = H;
      for (PHINode &P : H->phis()) {
        auto *M = PHINode::Create(P.getType(), 2, "", Rest->getFirstNonPHIIt());
        P.replaceAllUsesWith(M);
        M->addIncoming(&P, H);
        Merged.push_back({&P, M});
        At[&P] = &P;
      }
      return;
    }
    Test = L.getLoopPreheader();
    if (!Test)
      Test = InsertPreheaderForLoop(&L, nullptr, nullptr, nullptr, /*PreserveLCSSA=*/false);
    Rest = BasicBlock::Create(C, "pare.rest", H->getParent(), H);
    IRBuilder<> B(Rest);
    B.SetCurrentDebugLocation(Test->getTerminator()->getDebugLoc());
    B.CreateBr(H);
    for (PHINode &P : H->phis()) {
      int I = P.getBasicBlockIndex(Test);
      auto *M = PHINode::Create(P.getType(), 2, "", Rest->getFirstNonPHIIt());
      M->addIncoming(P.getIncomingValue(I), Test);
      At[&P] = P.getIncomingValue(I);
      P.setIncomingValue(I, M);
      P.setIncomingBlock(I, Rest);
      Merged.push_back({&P, M});
    }
    Test->getTerminator()->replaceSuccessorWith(H, Rest);
  }

  // `Test` branches to `Fast` when `Ok`. `End` finishes `Turns` turns; `Now` has the phis that do not move in steps.
  // Returns the new values of the phis, in the order of `Merged`.
  SmallVector<Value *, 8> close(Value *Ok, BasicBlock *Fast, BasicBlock *End, Value *Turns, const Steps &S,
                                const DenseMap<PHINode *, Value *> &States = DenseMap<PHINode *, Value *>()) {
    SmallVector<Value *, 8> Moved;
    Instruction *Old = Test->getTerminator();
    IRBuilder<> B(Old);
    B.CreateCondBr(Ok, Fast, Rest);
    Old->eraseFromParent();
    B.SetInsertPoint(End);
    for (auto &[P, M] : Merged) {
      Value *V = States.lookup(P);
      if (!V) {
        APInt D = find_if(S, [&, P = P](auto &X) { return X.first == P; })->second;
        V = At[P];
        if (!D.isZero()) {
          bool Ptr = V->getType()->isPointerTy();
          Value *K = B.CreateZExtOrTrunc(Turns, Ptr ? B.getInt64Ty() : V->getType());
          Value *By = D.isOne() ? K : B.CreateMul(K, ConstantInt::get(B.getContext(), D));
          V = Ptr ? B.CreateGEP(B.getInt8Ty(), V, By) : B.CreateAdd(V, By);
        }
      }
      M->addIncoming(V, End);
      Moved.push_back(V);
    }
    B.CreateBr(Rest);
    return Moved;
  }
};

// Copies of a turn in front of the loop. Each leaves the way a turn does, or goes on to the next one; after the last one comes a
// block of its own (`Gate`), which is the new preheader. Nothing about the program changes: these are the first turns.
struct Peeled {
  BasicBlock *First = nullptr;        // the first copy
  SmallVector<PHINode *, 8> Phis;     // its phis, in the order of the header
  BasicBlock *Gate = nullptr;
};

// Can this loop be copied? Asked before anything is changed.
bool canCopy(const Loop &L, std::string &Why) {
  for (const BasicBlock *B : L.blocks()) {
    if (B->isEHPad() || B->hasAddressTaken() || !isa<UncondBrInst, CondBrInst, SwitchInst>(B->getTerminator())) {
      Why = "a block that cannot be copied";
      return false;
    }
    for (const Instruction &I : *B) {
      auto *C = dyn_cast<CallBase>(&I);
      if (I.getType()->isTokenTy() || isa<AllocaInst>(I) || (C && (C->cannotDuplicate() || C->isConvergent()))) {
        Why = "an instruction that cannot be copied";
        return false;
      }
    }
  }
  return true;
}

Peeled peel(Loop &L, unsigned Count, const DominatorTree &DT, const LoopInfo &LI) {
  formLCSSA(L, DT, &LI, nullptr); // from here on only phis of exit blocks see values of the loop
  BasicBlock *H = L.getHeader(), *Pre = L.getLoopPreheader();
  Function *F = H->getParent();
  if (!Pre)
    Pre = InsertPreheaderForLoop(&L, nullptr, nullptr, nullptr, /*PreserveLCSSA=*/true);
  const SmallVector<BasicBlock *, 8> Body(L.blocks());
  SmallVector<MDNode *, 4> Scopes;
  identifyNoAliasScopesToClone(Body, Scopes);
  struct Out { // an edge that leaves the loop, seen from a phi behind it
    PHINode *P;
    BasicBlock *From;
    Value *V;
  };
  SmallVector<Out, 8> Outs;
  SmallPtrSet<BasicBlock *, 4> Exits;
  for (BasicBlock *B : Body)
    for (BasicBlock *To : successors(B))
      if (!L.contains(To) && Exits.insert(To).second)
        for (PHINode &P : To->phis())
          for (unsigned I = 0; I < P.getNumIncomingValues(); ++I)
            if (L.contains(P.getIncomingBlock(I)))
              Outs.push_back({&P, P.getIncomingBlock(I), P.getIncomingValue(I)});

  Peeled R;
  R.Gate = BasicBlock::Create(F->getContext(), "pare.gate", F, H);
  std::unique_ptr<ValueToValueMapTy> Before;
  auto In = [](ValueToValueMapTy &Map, Value *V) -> Value * {
    auto It = Map.find(V);
    return It == Map.end() ? V : static_cast<Value *>(It->second);
  };
  // The edges from one turn to the next lead from the copies of the latches in `Map` to `To`.
  auto Next = [&](ValueToValueMapTy &Map, BasicBlock *To) {
    for (BasicBlock *B : Body)
      if (is_contained(successors(B), H))
        cast<BasicBlock>(In(Map, B))->getTerminator()->replaceSuccessorWith(cast<BasicBlock>(In(Map, H)), To);
  };
  auto Arrive = [&](PHINode &P, PHINode *Q, ValueToValueMapTy &Map) {
    for (unsigned I = 0; I < P.getNumIncomingValues(); ++I)
      if (L.contains(P.getIncomingBlock(I)))
        Q->addIncoming(In(Map, P.getIncomingValue(I)), cast<BasicBlock>(In(Map, P.getIncomingBlock(I))));
  };
  for (unsigned N = 0; N < Count; ++N) {
    auto Map = std::make_unique<ValueToValueMapTy>();
    SmallVector<BasicBlock *, 8> New;
    for (BasicBlock *B : Body) {
      BasicBlock *C = CloneBasicBlock(B, *Map, ".peel", F);
      (*Map)[B] = C;
      C->moveBefore(R.Gate);
      C->getTerminator()->setMetadata(LLVMContext::MD_loop, nullptr);
      New.push_back(C);
    }
    remapInstructionsInBlocks(New, *Map);
    cloneAndAdaptNoAliasScopes(Scopes, New, F->getContext(), "peel");
    for (PHINode &P : H->phis()) {
      auto *Q = cast<PHINode>(In(*Map, &P));
      while (Q->getNumIncomingValues())
        Q->removeIncomingValue(0u, /*DeletePHIIfEmpty=*/false);
      if (Before)
        Arrive(P, Q, *Before);
      else {
        Q->addIncoming(P.getIncomingValueForBlock(Pre), Pre);
        R.Phis.push_back(Q);
      }
    }
    auto *Head = cast<BasicBlock>(In(*Map, H));
    if (Before)
      Next(*Before, Head);
    else {
      R.First = Head;
      Pre->getTerminator()->replaceSuccessorWith(H, Head);
    }
    for (const Out &X : Outs)
      X.P->addIncoming(In(*Map, X.V), cast<BasicBlock>(In(*Map, X.From)));
    Before = std::move(Map);
  }
  Next(*Before, R.Gate);
  IRBuilder<> B(R.Gate);
  B.SetCurrentDebugLocation(Pre->getTerminator()->getDebugLoc());
  for (PHINode &P : H->phis()) {
    PHINode *G = B.CreatePHI(P.getType(), 2);
    Arrive(P, G, *Before);
    int I = P.getBasicBlockIndex(Pre);
    P.setIncomingValue(I, G);
    P.setIncomingBlock(I, R.Gate);
  }
  B.CreateBr(H);
  return R;
}

// -- the plan -----------------------------------------------------------------------------------------------------

struct Entry {
  json::Object J;
  std::string Function, Hash, Kind, Region;
  int64_t Header = -1, Min = 1;
  bool EveryTurn = false;

  StringRef str(StringRef K) const { return J.getString(K).value_or(""); }
  int64_t num(StringRef K, int64_t Else) const { return J.getInteger(K).value_or(Else); }
};

// "key=value" lines in the order of the keys, without the digest itself.
std::string canonical(const json::Object &O) {
  SmallVector<std::string> Lines;
  for (auto &[K, V] : O) {
    if (StringRef(K) == "digest")
      continue;
    std::string S = StringRef(K).str() + "=";
    if (auto X = V.getAsString())
      S += *X;
    else if (auto X = V.getAsInteger())
      S += std::to_string(*X);
    else
      S += "?";
    Lines.push_back(S + "\n");
  }
  llvm::sort(Lines);
  return join(Lines, "");
}

struct Plan {
  StringMap<std::vector<Entry>> By;
  std::string Why; // the whole plan is refused

  static const Plan &get() {
    static Plan P = [] {
      Plan P;
      P.read(getenv("PARE_X86_PLAN"));
      return P;
    }();
    return P;
  }

private:
  void read(const char *Path) {
    auto File = MemoryBuffer::getFile(Path);
    if (!File)
      return refuse("the plan cannot be read");
    auto J = json::parse((*File)->getBuffer());
    if (!J) {
      consumeError(J.takeError());
      return refuse("the plan is not JSON");
    }
    auto *O = J->getAsObject();
    auto *Entries = O ? O->getArray("entries") : nullptr;
    if (!Entries || O->getInteger("version").value_or(0) != 1)
      return refuse("the plan has another format");
    if (O->getString("kernels").value_or("") != kernelDigest())
      return refuse("the plan was made for other kernels than the ones in this plugin");
    std::string All = kernelDigest() + "\n";
    std::vector<Entry> Read;
    for (json::Value &V : *Entries) {
      auto *E = V.getAsObject();
      if (!E || sha256(canonical(*E)) != E->getString("digest").value_or(""))
        return refuse("an entry was changed after it was proved");
      All += E->getString("digest")->str() + "\n";
      Entry X;
      X.J = *E;
      X.Function = X.str("function").str(), X.Hash = X.str("ir").str(), X.Kind = X.str("kind").str();
      X.Region = X.str("region").str();
      X.Header = X.num("header", -1), X.Min = std::max<int64_t>(X.num("min", 1), 1);
      X.EveryTurn = X.num("every_turn", 0) != 0;
      if (X.str("proof").empty())
        return refuse("an entry has no proof");
      Read.push_back(std::move(X));
    }
    if (sha256(All) != O->getString("digest").value_or(""))
      return refuse("the list of entries was changed");
    for (Entry &X : Read)
      By[X.Function].push_back(X);
  }
  void refuse(const char *W) {
    Why = W;
    errs() << "pare_x86_lower: plan refused, nothing is changed: " << W << "\n";
  }
};

void append(const char *Path, const std::string &Line) {
  if (!Path)
    return;
  std::error_code EC;
  raw_fd_ostream OS(Path, EC, sys::fs::OF_Append);
  if (!EC) {
    OS.SetBufferSize(Line.size() + 1); // one write per line: several compilers share the file
    OS << Line;
  }
}

void report(const Module &M, const Entry &E, StringRef Action, StringRef Why) {
  json::Object O{{"module", M.getModuleIdentifier()}, {"function", E.Function}, {"region", E.Region},
                 {"kind", E.Kind}, {"action", Action}, {"why", Why}};
  std::string S;
  raw_string_ostream(S) << json::Value(std::move(O)) << "\n";
  append(getenv("PARE_X86_LOG"), S);
}

// `#12` and `!34` are numbers that LLVM hands out in the order in which it prints. What they stand for is hashed instead.
std::string withoutNumbers(StringRef S) {
  std::string R;
  bool Quoted = false; // names and data in quotes stay as they are; a quote inside them is written \22
  for (size_t I = 0; I < S.size(); ++I) {
    R += S[I];
    Quoted ^= S[I] == '"';
    if (!Quoted && (S[I] == '#' || S[I] == '!') && (I == 0 || S[I - 1] == ' ' || S[I - 1] == '('))
      while (I + 1 < S.size() && isDigit(S[I + 1]))
        ++I;
  }
  return R;
}

// Everything the planner's proof depends on: the text of the function, the attributes behind its #numbers, the
// metadata that carries promises, and the constants it can read.
void describe(const Metadata *M, raw_ostream &OS, unsigned Depth = 0) {
  if (auto *C = dyn_cast_or_null<ConstantAsMetadata>(M))
    C->getValue()->printAsOperand(OS);
  else if (auto *T = dyn_cast_or_null<MDString>(M))
    OS << '"' << T->getString() << '"';
  else if (auto *N = dyn_cast_or_null<MDNode>(M); N && Depth < 4) {
    OS << "(";
    for (const MDOperand &X : N->operands())
      if (X.get() != M) // scopes begin with a pointer to themselves
        describe(X, OS, Depth + 1);
    OS << ")";
  }
  OS << ",";
}

std::string fingerprint(Function &F, ModuleSlotTracker &MST) {
  std::string S;
  raw_string_ostream OS(S);
  MST.incorporateFunction(F);
  static_cast<Value &>(F).print(OS, MST);
  S = withoutNumbers(S);
  auto Attrs = [&](const AttributeList &A) {
    for (unsigned I : A.indexes())
      OS << I << ":" << A.getAsString(I) << "\n";
  };
  Attrs(F.getAttributes());
  SetVector<const GlobalVariable *> Globals;
  SmallVector<const Constant *> Work;
  for (Instruction &I : instructions(F)) {
    if (auto *C = dyn_cast<CallBase>(&I))
      Attrs(C->getAttributes());
    SmallVector<std::pair<unsigned, MDNode *>, 4> MD;
    I.getAllMetadataOtherThanDebugLoc(MD);
    for (auto &[K, N] : MD)
      if (K != LLVMContext::MD_loop && K != LLVMContext::MD_prof) {
        OS << K << "=";
        describe(N, OS);
        OS << "\n";
      }
    for (Value *V : I.operands())
      if (auto *C = dyn_cast<Constant>(V))
        Work.push_back(C);
  }
  SmallPtrSet<const Constant *, 16> Seen;
  while (!Work.empty()) {
    const Constant *C = Work.pop_back_val();
    if (!Seen.insert(C).second || isa<Function>(C))
      continue;
    if (auto *G = dyn_cast<GlobalVariable>(C)) {
      Globals.insert(G);
      continue; // what it points to is only read through its text
    }
    for (const Value *V : C->operand_values())
      if (auto *X = dyn_cast<Constant>(V))
        Work.push_back(X);
  }
  for (const GlobalVariable *G : Globals) {
    OS << G->getName() << G->isConstant() << G->hasDefinitiveInitializer();
    if (G->hasInitializer())
      G->getInitializer()->print(OS); // names what it points to, no more
    OS << "\n";
  }
  return sha256(S);
}

// What the function may use, by LLVM's own table, read the way its code generator reads it: first what `target-cpu` stands for,
// then `target-features` word by word. rustc writes only the name for -C target-cpu=x86-64-v3, and "+avx2,...,-avx2" for native
// with -avx2. The last word counts, and a feature that is taken away takes along what builds on it: without AVX there is no AVX2
// and no VPCLMULQDQ. If there is no such table, or a list that LLVM would not read, the answer is no.
bool has(const Function &F, std::initializer_list<const char *> Features) {
  const Triple &TT = F.getParent()->getTargetTriple();
  if (TT.getArch() != Triple::x86_64 || TT.isX32()) // the kernels have pointers of 64 bits
    return false;
  std::string Error;
  const Target *T = TargetRegistry::lookupTarget(TT, Error);
  if (!T)
    return false;
  std::unique_ptr<MCSubtargetInfo> Has(
      T->createMCSubtargetInfo(TT, F.getFnAttribute("target-cpu").getValueAsString(), F.getFnAttribute("target-features").getValueAsString()));
  return Has && Has->checkFeatures(join(Features.begin(), Features.end(), ","));
}

// -- scan ---------------------------------------------------------------------------------------------------------

struct Site {
  Function &F;
  Loop &L;
  const Entry &E;
  ArrayRef<LoadInst *> Loads; // the ones that the entry names by their places, or null
  const DominatorTree &DT;
  const LoopInfo &LI;
  std::string Why;
  bool no(const Twine &T) {
    Why = T.str();
    return false;
  }
};

// `Size` bytes from this address on may be read. It is one pointer that does not change in the loop. That its object may have
// been freed since the function began does not matter: the turns that are skipped read from it.
bool readable(const Lin &X, uint64_t Size, const Function &F) {
  bool Null = false;
  return X.T.size() == 1 && X.C.isZero() && !(isa<Instruction>(X.T[0].first) && isa<PHINode>(X.T[0].first)) &&
         X.T[0].first->getPointerDereferenceableBytes(F.getDataLayout(), Null, nullptr) >= Size && !Null;
}

// Do the 256 bytes at `Base` have the values that `Want` gives? Entries without a value may be anything.
Value *tableHolds(IRBuilder<> &B, Value *Base, function_ref<std::optional<uint8_t>(unsigned)> Want) {
  Value *Differs = nullptr;
  auto *V32 = FixedVectorType::get(B.getInt8Ty(), 32);
  for (unsigned J = 0; J < 256; J += 32) {
    SmallVector<uint8_t, 32> Value_, Mask;
    for (unsigned X = J; X < J + 32; ++X) {
      auto W = Want(X);
      Value_.push_back(W.value_or(0)), Mask.push_back(W ? 255 : 0);
    }
    if (all_of(Mask, [](uint8_t X) { return X == 0; }))
      continue;
    Value *X = B.CreateAlignedLoad(V32, B.CreateConstGEP1_64(B.getInt8Ty(), Base, J), Align(1));
    X = B.CreateXor(X, ConstantDataVector::get(B.getContext(), Value_)); // folds away for zeros
    X = B.CreateAnd(X, ConstantDataVector::get(B.getContext(), Mask));
    Differs = Differs ? B.CreateOr(Differs, X) : X;
  }
  auto *I256 = B.getIntNTy(256);
  return B.CreateICmpEQ(B.CreateBitCast(Differs, I256), ConstantInt::get(I256, 0));
}

// The class of a byte, as the kernel computes it: true if the kernel may skip it.
bool skips(StringRef Class, ArrayRef<std::string> T, unsigned B) {
  auto At = [&](unsigned I, unsigned J) { return uint8_t(T[I][J]); };
  if (Class == "low" || Class == "high" || Class == "full") {
    unsigned Row = B < 128 ? At(0, B & 15) : Class == "full" ? At(4, B & 15) : 0;
    bool Hit = Row & At(1, B >> 4);
    return Class == "high" ? Hit : !Hit;
  }
  if (Class == "range")
    return uint8_t(B - At(0, 0)) <= At(1, 0);
  if (Class == "sign")
    return B < 128;
  for (const std::string &X : T)
    if (uint8_t(X[0]) == B)
      return false;
  return true;
}

// Constant registers must hold what the text of the kernel takes for granted.
bool wellFormed(StringRef Class, ArrayRef<std::string> T) {
  auto All = [&](unsigned I, uint8_t B) { return all_of(T[I], [&](char C) { return uint8_t(C) == B; }); };
  if (Class == "low" || Class == "high")
    return All(2, 15) && All(3, 0);
  if (Class == "full")
    return All(2, 15) && All(3, 0) && All(5, 128);
  if (Class == "sign")
    return true;
  return all_of(T, [](const std::string &X) { return X.find_first_not_of(X[0]) == std::string::npos; });
}

bool scan(Site &S) {
  Function &F = S.F;
  Loop &L = S.L;
  if (!has(F, {"+avx2", "+bmi", "+bmi2"}))
    return S.no("the function is not compiled for AVX2 and BMI2");
  const ScanClass *C = find_if(kClasses, [&](const ScanClass &X) { return S.E.str("class") == X.Name; });
  if (C == std::end(kClasses))
    return S.no("no such class of bytes");
  SmallVector<std::string, 6> Tables;
  SmallVector<StringRef, 6> Hex;
  if (!S.E.str("tables").empty())
    S.E.str("tables").split(Hex, ',');
  for (StringRef X : Hex) {
    std::string Row;
    if (X.size() != 32 || !tryGetFromHex(X, Row))
      return S.no("a table that is not 16 bytes");
    Tables.push_back(Row);
  }
  if (Tables.size() != C->Tables || !wellFormed(C->Name, Tables))
    return S.no("the tables do not fit the class");

  // The byte, and if the plan names a second load: the entry of a table that this module does not define. Then the program
  // checks that the entries of all bytes to be skipped have the value that the plan expects.
  LoadInst *Load = S.Loads.empty() || S.Loads.size() > 2 ? nullptr : S.Loads[0], *Foreign = S.Loads.size() == 2 ? S.Loads[1] : nullptr;
  int64_t Expected = S.E.num("entry", 0);
  std::optional<Lin> Table;
  if (S.Loads.size() == 2 && (!Foreign || !L.contains(Foreign) || !Foreign->getType()->isIntegerTy(8) || Foreign == Load || Expected < 0 || Expected > 255))
    return S.no("there is no table entry of one byte where the plan says");
  if (!Load || !L.contains(Load) || !Load->getType()->isIntegerTy(8) || Load->getPointerAddressSpace())
    return S.no("there is no load of one byte where the plan says");

  Counted N;
  Steps First;
  std::optional<Lin> Address;
  unsigned Idle = 0;
  for (unsigned B = 0; B < 256; ++B) {
    if (!skips(C->Name, Tables, B))
      continue;
    Fixed Given;
    Given.insert({Load, APInt(8, B)});
    if (Foreign)
      Given.insert({Foreign, APInt(8, Expected)});
    Turn T(L, Given, F.getDataLayout());
    if (!T.Why.empty())
      return S.no("byte " + Twine(B) + ": " + T.Why);
    if (Foreign) {
      if (T.Loads.size() != 2 || T.Loads[1].I != Foreign || !isAddress(T.Loads[1].Address))
        return S.no("byte " + Twine(B) + " does not look into the table");
      Lin Base = T.Loads[1].Address.L;
      Base.C -= B;
      if (!Table)
        Table = Base;
      if (!(*Table == Base))
        return S.no("byte " + Twine(B) + " does not select its own entry of the table");
      T.Loads.pop_back();
    }
    if (T.Left)
      return S.no("byte " + Twine(B) + " leaves the loop");
    if (!T.Stores.empty())
      return S.no("byte " + Twine(B) + " writes");
    if (T.Loads.size() != 1 || T.Loads[0].I != Load || !isAddress(T.Loads[0].Address))
      return S.no("byte " + Twine(B) + " reads something else");
    Steps Mine;
    if (!steps(T, Mine))
      return S.no("byte " + Twine(B) + " changes a value that is not a counter");
    if (!Idle++) {
      First = Mine;
      Address = T.Loads[0].Address.L;
    } else if (!(*Address == T.Loads[0].Address.L) ||
               !std::equal(Mine.begin(), Mine.end(), First.begin(),
                           [](auto &X, auto &Y) { return X.first == Y.first && X.second == Y.second; }))
      return S.no("byte " + Twine(B) + " moves the counters differently");
    if (!N.add(T, Mine, L))
      return S.no(N.Why);
  }
  if (!Idle)
    return S.no("no byte is idle");
  auto Step = stepOf(*Address, First, L);
  if (!Step || !Step->isOne())
    return S.no("the loop does not walk forward byte by byte");
  if (Foreign && !readable(*Table, 256, F))
    return S.no("the table is not known to have 256 bytes");

  const int64_t Count = S.E.num("peel", 0);
  if (Count < 0 || Count > 64)
    return S.no("no such number of turns to peel");
  if (Count && !canCopy(L, S.Why))
    return false;

  LLVMContext &X = F.getContext();
  DebugLoc Where = Load->getDebugLoc();
  Peeled Front;
  if (Count)
    Front = peel(L, unsigned(Count), S.DT, S.LI);
  Place P(L, S.E.EveryTurn && !Count);
  IRBuilder<> B(P.Test->getTerminator());
  B.SetCurrentDebugLocation(Where);
  Emitter M{B, P.At};
  Value *Turns = N.emit(M), *Ok = B.CreateICmpUGE(Turns, B.getInt64(S.E.Min));
  BasicBlock *Fast = BasicBlock::Create(X, "pare.scan", &F, P.Rest), *First32 = Fast, *End = Fast;
  B.SetInsertPoint(Fast);
  if (Foreign) {
    First32 = BasicBlock::Create(X, "pare.table", &F, Fast), End = BasicBlock::Create(X, "pare.end", &F, P.Rest);
    B.SetInsertPoint(First32);
    Value *Good = tableHolds(B, M.pointer(*Table), [&](unsigned C) -> std::optional<uint8_t> {
      return skips(S.E.str("class"), Tables, C) ? std::optional<uint8_t>(Expected) : std::nullopt;
    });
    B.CreateCondBr(Good, Fast, End);
    B.SetInsertPoint(Fast);
  }
  std::string Text = kScan, Constraints = "={rax},{rdi},{rsi}";
  for (size_t At; (At = Text.find("@CLASS@")) != std::string::npos;)
    Text.replace(At, 7, C->Text);
  SmallVector<Value *, 8> Args{M.pointer(*Address), Turns};
  SmallVector<Type *, 8> Types{B.getPtrTy(), B.getInt64Ty()};
  auto *V32 = FixedVectorType::get(B.getInt8Ty(), 32);
  for (unsigned I = 0; I < Tables.size(); ++I) {
    SmallVector<Constant *, 32> Bytes;
    for (unsigned J = 0; J < 32; ++J)
      Bytes.push_back(B.getInt8(uint8_t(Tables[I][J & 15])));
    Args.push_back(ConstantVector::get(Bytes));
    Types.push_back(V32);
    Constraints += ",{ymm" + std::to_string(3 + I) + "}";
  }
  Constraints += std::string(",~{rcx},~{rdx},") + C->Clobber + ",~{dirflag},~{fpsr},~{flags}";
  auto *Type = FunctionType::get(B.getInt64Ty(), Types, false);
  CallInst *K = B.CreateCall(Type, InlineAsm::get(Type, Text, Constraints, /*hasSideEffects=*/false, false, InlineAsm::AD_Intel), Args);
  K->setOnlyReadsMemory();
  K->setDoesNotThrow();
  K->addFnAttr(Attribute::WillReturn);
  Value *Skipped = K;
  if (Foreign) {
    B.CreateBr(End);
    B.SetInsertPoint(End);
    PHINode *Both = B.CreatePHI(B.getInt64Ty(), 2);
    Both->addIncoming(B.getInt64(0), First32), Both->addIncoming(K, Fast);
    Skipped = Both;
  }
  SmallVector<Value *, 8> Moved = P.close(Ok, First32, End, Skipped, First);
  if (Count && S.E.EveryTurn) {
    // This loop goes on after a byte that matters, so there may be more to skip behind it. Back to the first copy, but only if
    // the kernel was worth its cost this time and enough is left for another go. A text full of such bytes stays scalar.
    Instruction *Old = End->getTerminator();
    IRBuilder<> A(Old);
    A.SetCurrentDebugLocation(Where);
    Value *Paid = A.CreateICmpUGE(Skipped, A.getInt64(S.E.num("paid", 16)));
    Value *More = A.CreateICmpUGE(A.CreateSub(Turns, Skipped), A.getInt64(S.E.Min + Count));
    A.CreateCondBr(A.CreateAnd(Paid, More), Front.First, P.Rest);
    Old->eraseFromParent();
    for (auto [Q, V] : zip_equal(Front.Phis, Moved))
      Q->addIncoming(V, End);
  }
  return true;
}

// -- limbs --------------------------------------------------------------------------------------------------------

APInt sample(std::mt19937_64 &R, unsigned W) {
  static const uint64_t Edge[] = {0, 1, 2, 0x7fffffffffffffff, 0x8000000000000000, 0xfffffffffffffffe, 0xffffffffffffffff};
  uint64_t V = R() % 4 ? R() : Edge[R() % std::size(Edge)];
  return APInt(64, V).zextOrTrunc(W);
}

FunctionCallee kernelFunction(Module &M, StringRef Name, const char *Text, FunctionType *T) {
  if (Function *F = M.getFunction(Name))
    return {T, F};
  std::string Asm = Text;
  // Local labels of one kernel must not meet those of another.
  for (size_t At = 0; (At = Asm.find(".L", At)) != std::string::npos; At += 2 + Name.size() + 1)
    Asm.replace(At, 2, (".L" + Name + "_").str());
  M.appendModuleInlineAsm((".text\n.p2align 5\n.type " + Name + ",@function\n" + Name + ":\n.intel_syntax noprefix" + Asm +
                           ".att_syntax\n.size " + Name + ",.-" + Name + "\n").str());
  Function *F = Function::Create(T, GlobalValue::ExternalLinkage, Name, M);
  F->setDSOLocal(true);
  F->setDoesNotThrow();
  F->setWillReturn();
  F->setOnlyAccessesArgMemory();
  F->addFnAttr(Attribute::NoCallback);
  F->addFnAttr(Attribute::NoFree);
  F->addFnAttr(Attribute::NoRecurse);
  return {T, F};
}

// [A, A + Size) and [B, B + Size') share no byte. Sizes are the bytes that the loop really touches, so nothing wraps.
Value *apart(IRBuilder<> &B, Value *A, Value *SizeA, Value *C, Value *SizeC) {
  Value *D = B.CreateSub(B.CreatePtrToInt(C, B.getInt64Ty()), B.CreatePtrToInt(A, B.getInt64Ty()));
  return B.CreateAnd(B.CreateICmpUGE(D, SizeA), B.CreateICmpUGE(B.CreateNeg(D), SizeC));
}

bool limbs(Site &S) {
  Function &F = S.F;
  Loop &L = S.L;
  if (!has(F, {"+adx", "+bmi2", "+64bit"}))
    return S.no("the function is not compiled for ADX and BMI2");
  const Fixed Nothing;
  Turn T(L, Nothing, F.getDataLayout());
  if (!T.Why.empty() || T.Left)
    return S.no("a turn: " + T.Why);
  Steps Mine;
  SmallVector<PHINode *, 2> State;
  steps(T, Mine, &State);
  if (State.size() != 1 || !State[0]->getType()->isIntegerTy(64))
    return S.no("not one carry of 64 bits");
  if (T.Loads.size() != 2 || T.Stores.size() != 1)
    return S.no("not two loads and one store");
  Access &St = T.Stores[0];
  for (Access *A : {&T.Loads[0], &T.Loads[1], &St}) {
    auto Step = isAddress(A->Address) ? stepOf(A->Address.L, Mine, L) : std::nullopt;
    if (!Step || *Step != 8)
      return S.no("an access that does not walk limb by limb");
  }
  if (!cast<StoreInst>(St.I)->getValueOperand()->getType()->isIntegerTy(64))
    return S.no("the store is not a limb");
  bool Swap = T.Loads[1].Address.L == St.Address.L;
  Access &Acc = T.Loads[Swap], &By = T.Loads[!Swap];
  if (!(Acc.Address.L == St.Address.L) || !Acc.I->getType()->isIntegerTy(64) || !By.I->getType()->isIntegerTy(64))
    return S.no("the loop does not update a number in place");
  Counted N;
  if (!N.add(T, Mine, L))
    return S.no(N.Why);
  if (N.Bounds.empty())
    return S.no("the loop has no counter");

  // The multiplier: the one value from outside that is neither part of an address nor of an exit test.
  SmallPtrSet<Value *, 8> Known;
  auto Note = [&](const Lin &X) {
    for (auto &[V, K] : X.T)
      Known.insert(V);
  };
  for (Access *A : {&T.Loads[0], &T.Loads[1], &St})
    Note(A->Address.L);
  for (const Exit &E : T.Exits)
    Note(E.A), Note(E.B);
  SetVector<Value *> Outside;
  for (const Instruction *I : T.Path)
    if (!isa<PHINode>(I))
      for (Value *V : I->operands())
        if (!isa<Constant>(V) && !isa<BasicBlock>(V) && !isa<MetadataAsValue>(V) && L.isLoopInvariant(V) && !Known.count(V))
          Outside.insert(V);
  if (Outside.size() != 1)
    return S.no("not one multiplier");
  Value *By64 = Outside[0], *Factor = By64;
  if (auto *Z = dyn_cast<ZExtInst>(By64); Z && Z->getType()->isIntegerTy(128))
    Factor = Z->getOperand(0);
  if (!Factor->getType()->isIntegerTy(64))
    return S.no("the multiplier is not a limb");

  std::mt19937_64 R(20261223);
  for (unsigned I = 0; I < 4000; ++I) {
    APInt A = sample(R, 64), X = sample(R, 64), C = sample(R, 64), Carry = sample(R, 64);
    Fixed Given;
    Given.insert({Acc.I, A});
    Given.insert({By.I, X});
    Given.insert({State[0], Carry});
    Given.insert({By64, C.zextOrTrunc(By64->getType()->getIntegerBitWidth())});
    Turn U(L, Given, F.getDataLayout());
    if (!U.Why.empty() || U.Left || U.Stores.size() != 1)
      return S.no("a turn with numbers: " + U.Why);
    APInt Sum = X.zext(128) * C.zext(128) + A.zext(128) + Carry.zext(128);
    const auto *Next = find_if(U.Next, [&](auto &Y) { return Y.first == State[0]; });
    if (!U.Stores[0].Value.isConst() || U.Stores[0].Value.L.C != Sum.trunc(64) || !Next->second.isConst() ||
        Next->second.L.C != Sum.lshr(64).trunc(64))
      return S.no("the loop does not compute acc + b * c + carry");
  }

  DebugLoc Where = St.I->getDebugLoc();
  Place P(L, false);
  IRBuilder<> B(P.Test->getTerminator());
  B.SetCurrentDebugLocation(Where);
  Emitter M{B, P.At};
  Value *Turns = N.emit(M), *Long = B.CreateICmpUGE(Turns, B.getInt64(S.E.Min));
  Value *A = M.pointer(Acc.Address.L), *X = M.pointer(By.Address.L), *Size = B.CreateShl(Turns, 3);
  Value *Ok = B.CreateAnd(Long, B.CreateOr(B.CreateICmpEQ(A, X), apart(B, A, Size, X, Size)));
  BasicBlock *Fast = BasicBlock::Create(F.getContext(), "pare.limbs", &F, P.Rest);
  B.SetInsertPoint(Fast);
  Type *I64 = B.getInt64Ty();
  auto *Type = FunctionType::get(I64, {B.getPtrTy(), B.getPtrTy(), I64, I64, I64}, false);
  CallInst *Carry = B.CreateCall(kernelFunction(*F.getParent(), "pare_x86_mul_acc", kMulAcc, Type),
                                 {A, X, Factor, Turns, P.At[State[0]]});
  DenseMap<PHINode *, Value *> States;
  States[State[0]] = Carry;
  P.close(Ok, Fast, Fast, Turns, Mine, States);
  return true;
}

// -- kernels in LLVM IR -------------------------------------------------------------------------------------------
//
// One block of turns each. `KernelsPass` puts every one of them into a function of its own; proofs.py compiles those
// and proves the machine code, for all inputs.

using IR = IRBuilder<>;

Constant *bytes(IR &B, ArrayRef<uint8_t> Row, unsigned Lanes = 2) {
  SmallVector<uint8_t, 32> All;
  for (unsigned I = 0; I < Lanes; ++I)
    All.append(Row.begin(), Row.end());
  return ConstantDataVector::get(B.getContext(), All);
}
Value *x86(IR &B, Intrinsic::ID I, ArrayRef<Value *> Args) { return B.CreateIntrinsic(I, {}, Args); }
Type *vec(IR &B, unsigned N, unsigned W) { return FixedVectorType::get(B.getIntNTy(W), N); }

// 32 hex digits to 16 bytes. `Bad` has a bit for every byte that is no digit.
struct HexBlock {
  Value *Out, *Bad;
};
HexBlock hexDecodeBlock(IR &B, Value *V) {
  uint8_t Rows[16] = {}, Bits[16] = {}, Add[16] = {};
  for (unsigned C = 0; C < 128; ++C)
    if (isHexDigit(C))
      Rows[C & 15] |= 1 << (C >> 4);
  for (unsigned H = 0; H < 8; ++H)
    Bits[H] = 1 << H;
  Add[4] = Add[6] = 9;
  Value *High = B.CreateLShr(V, B.CreateVectorSplat(32, B.getInt8(4)));
  Value *Row = x86(B, Intrinsic::x86_avx2_pshuf_b, {bytes(B, Rows), V}); // 0 for bytes from 0x80 on
  Value *Bit = x86(B, Intrinsic::x86_avx2_pshuf_b, {bytes(B, Bits), High});
  Value *Bad = B.CreateICmpEQ(B.CreateAnd(Row, Bit), Constant::getNullValue(V->getType()));
  Value *Digit = B.CreateAdd(B.CreateAnd(V, B.CreateVectorSplat(32, B.getInt8(15))),
                             x86(B, Intrinsic::x86_avx2_pshuf_b, {bytes(B, Add), High}));
  Value *Pairs = x86(B, Intrinsic::x86_avx2_pmadd_ub_sw, {Digit, bytes(B, {16, 1}, 16)});
  return {B.CreateTrunc(Pairs, vec(B, 16, 8)), B.CreateBitCast(Bad, B.getInt32Ty())};
}

// 16 bytes to 32 digits out of a table of 16.
Value *hexEncodeBlock(IR &B, Value *V, Value *Table) {
  Value *W = B.CreateZExt(V, vec(B, 16, 16));
  Value *Nibbles = B.CreateOr(B.CreateShl(W, B.CreateVectorSplat(16, B.getInt16(8))), B.CreateLShr(W, B.CreateVectorSplat(16, B.getInt16(4))));
  Nibbles = B.CreateAnd(B.CreateBitCast(Nibbles, vec(B, 32, 8)), B.CreateVectorSplat(32, B.getInt8(15)));
  SmallVector<int, 32> Twice;
  for (int I = 0; I < 32; ++I)
    Twice.push_back(I & 15);
  return x86(B, Intrinsic::x86_avx2_pshuf_b, {B.CreateShuffleVector(Table, Twice), Nibbles});
}

// Eight turns of a[j] += x[4 t + j], b[j] += a[j] over four lanes. The upper halves of A and S hold a second share of
// a[j] and b[j]; Later collects the sums of A that b still has to get 8 times.
struct SumBlock {
  Value *A, *S, *Later;
};
SumBlock adler4Block(IR &B, Value *V, SumBlock Now) {
  V = x86(B, Intrinsic::x86_avx2_pshuf_b, {V, bytes(B, {0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15})});
  SmallVector<uint8_t, 32> Weights;
  for (unsigned I = 0; I < 32; ++I)
    Weights.push_back((I < 16 ? 8 : 4) - I % 4); // byte I now belongs to turn (I < 16 ? 0 : 4) + I % 4
  Value *Ones = B.CreateVectorSplat(16, B.getInt16(1)), *One8 = B.CreateVectorSplat(32, B.getInt8(1));
  auto Sum = [&](Value *W) {
    return x86(B, Intrinsic::x86_avx2_pmadd_wd, {x86(B, Intrinsic::x86_avx2_pmadd_ub_sw, {V, W}), Ones});
  };
  return {B.CreateAdd(Now.A, Sum(One8)), B.CreateAdd(Now.S, Sum(ConstantDataVector::get(B.getContext(), Weights))),
          B.CreateAdd(Now.Later, Now.A)};
}

// Eight turns of the bitwise CRC-32C over one byte each.
Value *crc32cStep(IR &B, Value *Crc, Value *Byte) { return x86(B, Intrinsic::x86_sse42_crc32_32_8, {Crc, Byte}); }

Value *crc32cBlock(IR &B, Value *Crc, Value *Eight) {
  return B.CreateTrunc(x86(B, Intrinsic::x86_sse42_crc32_64_64, {B.CreateZExt(Crc, B.getInt64Ty()), Eight}), B.getInt32Ty());
}

// -- folding a CRC by carry-less multiplication --
//
// For any polynomial of 8 to 64 bits and both bit orders. A register of w bits is kept in one of 64: a CRC of w bits modulo P is
// one of 64 bits modulo P * x^(64 - w). So there is one kernel, and all of its constants are powers of x modulo that
// polynomial, computed here.
//
// Four lanes of 128 bits hold a message of 64 bytes whose CRC, from 0, is the CRC of everything read so far. A block of 64 more
// bytes D turns the message A into A * x^512 + D, and each half of a lane may be multiplied by x^k mod P in place of x^k. At the end
// the lanes are folded into one, and that is reduced after Barrett.
//
// `Msb`: the first bit of the message is the highest of a lane, so bytes are reversed when they are read. Otherwise the first bit
// is the lowest, a product of two reversed numbers comes out divided by x, and the constants make up for it.
struct CrcSpec {
  unsigned Width = 0;
  bool Lsb = false;
  uint64_t Poly = 0; // as the loop has it, without the leading term

  bool valid() const {
    return (Width == 8 || Width == 16 || Width == 32 || Width == 64) && Poly && (Width == 64 || Poly >> Width == 0);
  }
  uint64_t step(uint64_t State, uint8_t Byte) const { // one byte of the message, by definition
    const uint64_t Mask = Width == 64 ? ~uint64_t(0) : (uint64_t(1) << Width) - 1;
    State ^= Lsb ? uint64_t(Byte) : uint64_t(Byte) << (Width - 8);
    for (int I = 0; I < 8; ++I)
      State = Lsb ? State >> 1 ^ (State & 1 ? Poly : 0) : (State << 1 ^ (State >> (Width - 1) & 1 ? Poly : 0)) & Mask;
    return State;
  }
  uint64_t low() const { return Lsb ? reverseBits(Poly) : Poly << (64 - Width); } // P * x^(64 - w) without x^64, highest bit first
  uint64_t power(unsigned E) const { // x^E modulo that
    uint64_t R = 1;
    while (E--)
      R = R << 1 ^ (R >> 63 ? low() : 0);
    return R;
  }
  uint64_t factor(unsigned E) const { return Lsb ? reverseBits(power(E - 1)) : power(E); } // multiplies half a lane by x^E
  uint64_t quotient() const { // x^128 / P without x^64
    uint64_t Q = 0, R = low();
    for (int I = 0; I < 64; ++I) {
      Q = Q << 1 | R >> 63;
      R = R << 1 ^ (R >> 63 ? low() : 0);
    }
    return Q;
  }
};

struct CrcFold {
  IR &B;
  CrcSpec C;
  bool Wide; // two registers of 256 bits instead of four of 128
  using Lanes = SmallVector<Value *, 4>;

  unsigned registers() const { return Wide ? 2 : 4; }
  unsigned bytesEach() const { return Wide ? 32 : 16; }
  Type *lane(bool W) const { return vec(B, W ? 4 : 2, 64); }

  Constant *pair(uint64_t Low, uint64_t High, bool W) const {
    SmallVector<uint64_t, 4> K{Low, High};
    if (W)
      K.append({Low, High});
    return ConstantDataVector::get(B.getContext(), K);
  }
  Value *times(Value *X, Value *Y, unsigned Halves, bool W) const {
    return x86(B, W ? Intrinsic::x86_pclmulqdq_256 : Intrinsic::x86_pclmulqdq, {X, Y, B.getInt8(uint8_t(Halves))});
  }
  // The same lanes, `Bits` further to the front of the message.
  Value *ahead(Value *X, unsigned Bits, bool W) const {
    uint64_t First = C.factor(Bits + 64), Second = C.factor(Bits);
    Constant *K = C.Lsb ? pair(First, Second, W) : pair(Second, First, W);
    return B.CreateXor(times(X, K, 0x00, W), times(X, K, 0x11, W));
  }
  Value *half(Value *V, unsigned I) const { return B.CreateExtractElement(V, I); }

  Lanes read(function_ref<Value *(unsigned Offset, Type *)> Load) const {
    Lanes R;
    for (unsigned I = 0; I < registers(); ++I) {
      Value *V = Load(I * bytesEach(), vec(B, bytesEach(), 8));
      if (!C.Lsb) {
        SmallVector<int, 32> Turned;
        for (unsigned J = 0; J < bytesEach(); ++J)
          Turned.push_back(int(J ^ 15));
        V = B.CreateShuffleVector(V, Turned);
      }
      R.push_back(B.CreateBitCast(V, lane(Wide)));
    }
    return R;
  }
  // The first 64 bytes, with the checksum so far in front of them.
  Lanes start(Value *State, Lanes Data) const {
    Value *S = B.CreateZExt(State, B.getInt64Ty());
    if (!C.Lsb && C.Width < 64)
      S = B.CreateShl(S, 64 - C.Width);
    Data[0] = B.CreateXor(Data[0], B.CreateInsertElement(Constant::getNullValue(lane(Wide)), S, uint64_t(C.Lsb ? 0 : 1)));
    return Data;
  }
  Lanes block(Lanes Now, const Lanes &Data) const {
    for (unsigned I = 0; I < registers(); ++I)
      Now[I] = B.CreateXor(ahead(Now[I], 512, Wide), Data[I]);
    return Now;
  }
  Value *end(Lanes X) const {
    if (Wide) {
      Value *Y = B.CreateXor(ahead(X[0], 256, true), X[1]);
      X = {B.CreateShuffleVector(Y, ArrayRef<int>{0, 1}), B.CreateShuffleVector(Y, ArrayRef<int>{2, 3})};
    }
    Value *A = X[0];
    for (unsigned I = 1; I < X.size(); ++I)
      A = B.CreateXor(ahead(A, 128, false), X[I]);
    // 128 bits A stand for A * x^64 modulo P. The first half goes to where 128 bits are enough, then T = high * x^64 + low, and
    // high * x^64 is a multiple of P plus what this leaves: q = high * (x^128 / P) / x^64, and q * P is subtracted.
    Constant *Zero = Constant::getNullValue(lane(false));
    const uint64_t P0 = C.low(), Mu = C.quotient();
    if (C.Lsb) {
      Value *T = B.CreateXor(times(A, pair(C.factor(128), 0, false), 0x00, false), B.CreateShuffleVector(A, Zero, ArrayRef<int>{1, 2}));
      Constant *K = pair(reverseBits(Mu) << 1 | 1, reverseBits(P0) << 1 | 1, false); // the leading terms sit in bit 0
      Value *Q = times(T, K, 0x00, false), *Multiple = times(Q, K, 0x10, false);
      Value *R = B.CreateXor(T, Multiple);
      if (P0 & 1) // the last term of P does not fit into 64 bits
        R = B.CreateXor(R, B.CreateShuffleVector(Zero, Q, ArrayRef<int>{0, 2}));
      return B.CreateTrunc(half(R, 1), B.getIntNTy(C.Width));
    }
    Value *T = B.CreateXor(times(A, pair(0, C.factor(128), false), 0x11, false), B.CreateShuffleVector(Zero, A, ArrayRef<int>{0, 2}));
    Constant *K = pair(Mu, P0, false);
    Value *Q = B.CreateXor(T, times(T, K, 0x01, false));
    Value *R = half(B.CreateXor(T, times(Q, K, 0x11, false)), 0);
    return B.CreateTrunc(C.Width < 64 ? B.CreateLShr(R, 64 - C.Width) : R, B.getIntNTy(C.Width));
  }
};

// Reads 32 bytes of which some may lie behind the end of what the program may read. IR has no such load.
Value *looseLoad(IR &B, Value *P) {
  auto *T = FunctionType::get(vec(B, 32, 8), {B.getPtrTy()}, false);
  CallInst *C = B.CreateCall(T, InlineAsm::get(T, "vmovdqu $0, ymmword ptr [$1]", "=x,r,~{dirflag},~{fpsr},~{flags}", false, false, InlineAsm::AD_Intel), {P});
  C->setOnlyReadsMemory();
  C->setDoesNotThrow();
  C->addFnAttr(Attribute::WillReturn);
  return C;
}

// -- block loops --------------------------------------------------------------------------------------------------

// The part that the block kernels share: where the new code stands, how many turns there are, and a loop over blocks.
struct Blocks {
  Site &S;
  Place P;
  IR B;
  Emitter M;
  Value *Turns; // turns that no counter stops

  Blocks(Site &S, const Counted &N, DebugLoc Where)
      : S(S), P(S.L, false), B(P.Test->getTerminator()), M{B, P.At}, Turns(nullptr) {
    B.SetCurrentDebugLocation(Where);
    // The clamp keeps sizes from wrapping when data may end the loop earlier than its counter says.
    Turns = B.CreateBinaryIntrinsic(Intrinsic::umin, N.emit(M), B.getInt64(int64_t(1) << 56));
  }
  BasicBlock *block(const Twine &Name) { return BasicBlock::Create(B.getContext(), Name, &S.F, P.Rest); }
  Value *bytesOf(unsigned PerTurn) { return B.CreateMul(Turns, B.getInt64(PerTurn)); }
};

// Every value given to `Loads`, with random numbers for `State`; calls `Check` with the turn.
template <class Fn> bool trials(Site &S, ArrayRef<LoadInst *> Loads, ArrayRef<PHINode *> State, unsigned Count, Fn Check) {
  std::mt19937_64 R(20261223);
  for (unsigned I = 0; I < Count; ++I) {
    Fixed Given;
    SmallVector<APInt, 8> X, Y;
    for (unsigned J = 0; J < Loads.size(); ++J) {
      // All values of each load, first with each other one held at a digit, then all at random.
      uint64_t V = I < 256 * Loads.size() ? (I / 256 == J ? I % 256 : '0' + J) : R();
      X.push_back(APInt(64, V).trunc(Loads[J]->getType()->getIntegerBitWidth()));
      Given.insert({Loads[J], X.back()});
    }
    for (PHINode *P : State) {
      Y.push_back(sample(R, 64).trunc(P->getType()->getIntegerBitWidth()));
      Given.insert({P, Y.back()});
    }
    if (!Check(Turn(S.L, Given, S.F.getDataLayout()), X, Y))
      return false;
  }
  return true;
}

// What all turns must have in common: the counters, the exits and the addresses.
struct Common {
  Steps Moves;
  Counted Count;
  SmallVector<Lin, 8> At; // addresses of the loads, then of the stores

  bool take(Site &S, const Turn &T, ArrayRef<PHINode *> State) {
    if (!T.Why.empty())
      return S.no("a turn: " + T.Why);
    if (T.Left)
      return S.no("a turn leaves the loop");
    Steps Mine;
    SmallVector<PHINode *, 8> Other;
    steps(T, Mine, &Other);
    erase_if(Mine, [&](auto &X) { return is_contained(State, X.first); });
    if (!all_of(Other, [&](PHINode *P) { return is_contained(State, P); }))
      return S.no("a value that is neither a counter nor a sum");
    SmallVector<Lin, 8> Here;
    for (const auto *List : {&T.Loads, &T.Stores})
      for (const Access &A : *List) {
        if (!isAddress(A.Address))
          return S.no("an address that is not linear");
        Here.push_back(A.Address.L);
      }
    if (!Count.add(T, Mine, S.L))
      return S.no(Count.Why);
    if (First) {
      First = false;
      Moves = Mine, At = Here;
      return true;
    }
    if (Mine.size() != Moves.size() || Here.size() != At.size() ||
        !std::equal(Mine.begin(), Mine.end(), Moves.begin(), [](auto &X, auto &Y) { return X.first == Y.first && X.second == Y.second; }) ||
        !std::equal(Here.begin(), Here.end(), At.begin()))
      return S.no("turns that differ in more than their data");
    return true;
  }
  // Access I moves by `Step` bytes per turn.
  bool walks(unsigned I, uint64_t Step, const Loop &L) const {
    auto X = stepOf(At[I], Moves, L);
    return X && *X == Step;
  }
  // Access J lies `Off` bytes behind access I.
  bool behind(unsigned I, unsigned J, uint64_t Off) const {
    Lin D = At[J].minus(At[I]);
    return D.isConst() && D.C == Off;
  }

private:
  bool First = true;
};

bool theseLoads(Site &S, unsigned N) {
  if (S.Loads.size() != N)
    return S.no("another number of loads");
  for (LoadInst *I : S.Loads)
    if (!I || !S.L.contains(I) || !I->getType()->isIntegerTy(8) || I->getPointerAddressSpace())
      return S.no("there is no load of one byte where the plan says");
  return true;
}

int digit(uint64_t C) { return C < 128 && isHexDigit(char(C)) ? int(hexDigitValue(char(C))) : -1; }

// dst[i] = digit(src[2 i]) << 4 | digit(src[2 i + 1]), and a turn without two digits leaves the loop. The plan names the
// two loads of digits. If the table that maps them is not visible in this module it names the two table loads as well;
// then the program compares the 256 bytes of the table with the expected ones before it takes the fast path.
bool hexDecode(Site &S) {
  Function &F = S.F;
  if (!has(F, {"+avx2"}))
    return S.no("the function is not compiled for AVX2");
  bool Foreign = S.Loads.size() == 4;
  if (!theseLoads(S, Foreign ? 4 : 2))
    return false;
  Common C;
  std::optional<Lin> Table;
  std::mt19937_64 R(20261223);
  for (unsigned I = 0; I < 6144; ++I) {
    // Each side through all 256 values next to a digit, then pairs of digits and pairs of anything.
    static const char Digits[] = "0123456789abcdefABCDEF";
    unsigned X = I < 256 ? I : I < 4096 ? Digits[R() % 22] : R() % 256, Y = I >= 256 && I < 512 ? I - 256 : I < 4096 ? Digits[R() % 22] : R() % 256;
    int H = digit(X), L = digit(Y);
    Fixed Given;
    Given.insert({S.Loads[0], APInt(8, X)});
    Given.insert({S.Loads[1], APInt(8, Y)});
    if (Foreign) {
      Given.insert({S.Loads[2], APInt(8, uint8_t(H))});
      Given.insert({S.Loads[3], APInt(8, uint8_t(L))});
    }
    if (H < 0 || L < 0)
      continue; // the kernel stops in front of such a turn
    Turn T(S.L, Given, F.getDataLayout());
    if (Foreign && T.Why.empty()) { // the addresses of the table loads do depend on the data
      SmallVector<Access, 4> Rest;
      for (Access &A : T.Loads) {
        int Which = A.I == S.Loads[2] ? 0 : A.I == S.Loads[3] ? 1 : -1;
        if (Which < 0) {
          Rest.push_back(A);
          continue;
        }
        if (!isAddress(A.Address))
          return S.no("an address that is not linear");
        Lin Base = A.Address.L;
        Base.C -= Which ? Y : X;
        if (!Table)
          Table = Base;
        if (!(*Table == Base))
          return S.no("the digits do not select an entry of one table");
      }
      if (T.Loads.size() != 4 || Rest.size() != 2)
        return S.no("other accesses than two digits and two entries");
      T.Loads = Rest;
    }
    if (!C.take(S, T, {}))
      return false;
    if (T.Loads.size() != 2 || T.Stores.size() != 1 || T.Loads[0].I == T.Loads[1].I)
      return S.no("other accesses than two loads and one store");
    if (T.Loads[0].I != S.Loads[0])
      return S.no("the second digit is read first");
    const Val &V = T.Stores[0].Value;
    if (!V.isConst() || V.L.width() != 8 || V.L.C != uint64_t(H << 4 | L))
      return S.no("the loop does not decode hex digits");
  }
  if (C.At.size() != 3 || !C.behind(0, 1, 1) || !C.walks(0, 2, S.L) || !C.walks(2, 1, S.L))
    return S.no("the loop does not walk through its digits");
  if (Foreign && !readable(*Table, 256, F))
    return S.no("the table is not known to have 256 bytes");

  Blocks K(S, C.Count, S.Loads[0]->getDebugLoc());
  IR &B = K.B;
  Value *Src = K.M.pointer(C.At[0]), *Dst = K.M.pointer(C.At[2]);
  Value *Ok = B.CreateAnd(B.CreateICmpUGE(K.Turns, B.getInt64(std::max<int64_t>(S.E.Min, 16))),
                          // A block reads its 32 digits before it writes. The loop writes dst[t] before it reads src[2 t'] with
                          // t' > t, which is another byte whenever dst <= src.
                          B.CreateOr(B.CreateICmpULE(Dst, Src), apart(B, Src, K.bytesOf(2), Dst, K.Turns)));
  if (Foreign)
    Ok = B.CreateAnd(Ok, apart(B, K.M.pointer(*Table), B.getInt64(256), Dst, K.Turns));
  BasicBlock *Fast = K.block("pare.hex"), *Edge = K.block("pare.edge"), *Body = K.block("pare.block"), *Write = K.block("pare.write"), *End = K.block("pare.end");
  B.SetInsertPoint(Fast);
  Value *Count = B.CreateLShr(K.Turns, 4);
  BasicBlock *Head = K.block("pare.head");
  Head->moveBefore(Edge);
  if (Foreign) {
    Value *Good = tableHolds(B, K.M.pointer(*Table), [](unsigned X) { return std::optional<uint8_t>(uint8_t(digit(X))); });
    B.CreateCondBr(Good, Head, End);
  } else
    B.CreateBr(Head);
  B.SetInsertPoint(Head);
  PHINode *I = B.CreatePHI(B.getInt64Ty(), 2);
  I->addIncoming(B.getInt64(0), Fast);
  Value *From = B.CreateGEP(B.getInt8Ty(), Src, B.CreateShl(I, 5));
  Value *Low = B.CreateAnd(B.CreatePtrToInt(From, B.getInt64Ty()), 4095);
  // The first of the 32 digits is certainly read by the loop, so its page exists.
  B.CreateCondBr(B.CreateICmpUGT(Low, B.getInt64(4064)), Edge, Body);
  // The block reaches into the next page. The last 32 bytes of this page show whether the loop gets there: only if
  // all digits up to the end of the page are digits.
  B.SetInsertPoint(Edge);
  Value *Shift = B.CreateSub(Low, B.getInt64(4064));
  Value *Tail = looseLoad(B, B.CreateGEP(B.getInt8Ty(), From, B.CreateNeg(Shift)));
  Value *Wrong = B.CreateLShr(hexDecodeBlock(B, Tail).Bad, B.CreateTrunc(Shift, B.getInt32Ty()));
  B.CreateCondBr(B.CreateICmpEQ(Wrong, B.getInt32(0)), Body, End);
  B.SetInsertPoint(Body);
  HexBlock H = hexDecodeBlock(B, looseLoad(B, From));
  B.CreateCondBr(B.CreateICmpEQ(H.Bad, B.getInt32(0)), Write, End);
  B.SetInsertPoint(Write);
  B.CreateAlignedStore(H.Out, B.CreateGEP(B.getInt8Ty(), Dst, B.CreateShl(I, 4)), Align(1));
  Value *Next = B.CreateAdd(I, B.getInt64(1));
  I->addIncoming(Next, Write);
  B.CreateCondBr(B.CreateICmpULT(Next, Count), Head, End);
  B.SetInsertPoint(End);
  PHINode *Done = B.CreatePHI(B.getInt64Ty(), 4);
  if (Foreign)
    Done->addIncoming(B.getInt64(0), Fast);
  Done->addIncoming(I, Edge), Done->addIncoming(I, Body), Done->addIncoming(Next, Write);
  K.P.close(Ok, Fast, End, B.CreateShl(Done, 4), C.Moves);
  return true;
}

// dst[2 i] = table[src[i] >> 4], dst[2 i + 1] = table[src[i] & 15].
bool hexEncode(Site &S) {
  Function &F = S.F;
  if (!has(F, {"+avx2"}))
    return S.no("the function is not compiled for AVX2");
  if (!theseLoads(S, 1))
    return false;
  Steps Moves;
  Counted Count;
  std::optional<Lin> Src, Dst, Table;
  for (unsigned X = 0; X < 256; ++X) { // every byte there is
    Fixed Given;
    Given.insert({S.Loads[0], APInt(8, X)});
    Turn T(S.L, Given, F.getDataLayout());
    if (!T.Why.empty() || T.Left)
      return S.no("a turn: " + T.Why);
    Steps Mine;
    if (!steps(T, Mine))
      return S.no("a value that is not a counter");
    if (T.Loads.size() != 3 || T.Stores.size() != 2 || T.Loads[0].I != S.Loads[0])
      return S.no("other accesses than three loads and two stores");
    for (const auto *List : {&T.Loads, &T.Stores})
      for (const Access &A : *List)
        if (!isAddress(A.Address))
          return S.no("an address that is not linear");
    Lin High = T.Loads[1].Address.L, Low = T.Loads[2].Address.L;
    unsigned Hi = 1, Lo = 2;
    auto Holds = [&](unsigned Which, unsigned Store) { // the store writes exactly what the load has read
      const Val &V = T.Stores[Store].Value;
      return V.Kind == Val::Linear && V.L.C.isZero() && V.L.T.size() == 1 && V.L.T[0].first == T.Loads[Which].I && V.L.T[0].second.isOne() &&
             V.L.width() == 8;
    };
    if (!Holds(Hi, 0)) {
      std::swap(Hi, Lo);
      std::swap(High, Low);
    }
    if (!Holds(Hi, 0) || !Holds(Lo, 1))
      return S.no("the stores do not write what the tables give");
    High.C -= X >> 4, Low.C -= X & 15;
    Lin First = T.Stores[0].Address.L, Second = T.Stores[1].Address.L;
    Second.C -= 1;
    if (!(High == Low) || !(First == Second))
      return S.no("the loop does not look up two halves of a byte");
    if (!Src) {
      Moves = Mine, Src = T.Loads[0].Address.L, Dst = First, Table = High;
    } else if (!(*Src == T.Loads[0].Address.L) || !(*Dst == First) || !(*Table == High))
      return S.no("the addresses depend on the data");
    if (!Count.add(T, Mine, S.L))
      return S.no(Count.Why);
  }
  auto StepSrc = stepOf(*Src, Moves, S.L), StepDst = stepOf(*Dst, Moves, S.L), StepTable = stepOf(*Table, Moves, S.L);
  if (!StepSrc || !StepDst || !StepTable || *StepSrc != 1 || *StepDst != 2 || !StepTable->isZero())
    return S.no("the loop does not walk through its bytes");
  // All 16 entries are read at once, so they must be readable even if the data never asks for some of them.
  if (!readable(*Table, 16, F))
    return S.no("the table is not known to have 16 bytes");

  Blocks K(S, Count, S.Loads[0]->getDebugLoc());
  IR &B = K.B;
  Value *From = K.M.pointer(*Src), *To = K.M.pointer(*Dst), *Digits = K.M.pointer(*Table), *Size = K.bytesOf(2);
  Value *Ok = B.CreateAnd(B.CreateICmpUGE(K.Turns, B.getInt64(std::max<int64_t>(S.E.Min, 16))),
                          B.CreateAnd(apart(B, From, K.Turns, To, Size), apart(B, Digits, B.getInt64(16), To, Size)));
  BasicBlock *Fast = K.block("pare.hex"), *Body = K.block("pare.block"), *End = K.block("pare.end");
  B.SetInsertPoint(Fast);
  Value *Row = B.CreateAlignedLoad(vec(B, 16, 8), Digits, Align(1)), *Blocks = B.CreateLShr(K.Turns, 4);
  B.CreateBr(Body);
  B.SetInsertPoint(Body);
  PHINode *I = B.CreatePHI(B.getInt64Ty(), 2);
  I->addIncoming(B.getInt64(0), Fast);
  // No data ends this loop, so all K.Turns turns happen and every byte read here is read by the loop as well.
  Value *V = B.CreateAlignedLoad(vec(B, 16, 8), B.CreateGEP(B.getInt8Ty(), From, B.CreateShl(I, 4)), Align(1));
  B.CreateAlignedStore(hexEncodeBlock(B, V, Row), B.CreateGEP(B.getInt8Ty(), To, B.CreateShl(I, 5)), Align(1));
  Value *Next = B.CreateAdd(I, B.getInt64(1));
  I->addIncoming(Next, Body);
  B.CreateCondBr(B.CreateICmpULT(Next, Blocks), Body, End);
  B.SetInsertPoint(End);
  K.P.close(Ok, Fast, End, B.CreateShl(Blocks, 4), Moves);
  return true;
}

// a[j] += x[4 t + j], then b[j] += a[j], for j = 0 .. 3, all modulo 2^32.
bool adler4(Site &S) {
  Function &F = S.F;
  if (!has(F, {"+avx2"}))
    return S.no("the function is not compiled for AVX2");
  if (!theseLoads(S, 4))
    return false;
  const DataLayout &DL = F.getDataLayout();
  SmallVector<PHINode *, 8> State;
  for (PHINode &P : S.L.getHeader()->phis())
    if (P.getType()->isIntegerTy(32))
      State.push_back(&P);
  if (State.size() != 8)
    return S.no("not eight sums");
  // Which sum is which: a byte of 1 reaches a[j] and b[j]; from there a[j] reaches b[j], and b[j] only itself.
  auto After = [&](int Byte, int Phi, SmallVectorImpl<unsigned> &Ones) {
    Fixed Given;
    for (int J = 0; J < 4; ++J)
      Given.insert({S.Loads[J], APInt(8, J == Byte)});
    for (int J = 0; J < 8; ++J)
      Given.insert({State[J], APInt(32, J == Phi)});
    Turn T(S.L, Given, DL);
    if (!T.Why.empty() || T.Left)
      return false;
    for (unsigned J = 0; J < 8; ++J) {
      const auto *N = find_if(T.Next, [&](auto &X) { return X.first == State[J]; });
      if (!N->second.isConst())
        return false;
      if (N->second.L.C.isOne())
        Ones.push_back(J);
    }
    return true;
  };
  unsigned A[4], Sum[4];
  for (int J = 0; J < 4; ++J) {
    SmallVector<unsigned, 8> Both, From;
    if (!After(J, -1, Both) || Both.size() != 2 || !After(-1, Both[0], From))
      return S.no("the loop does not add up four lanes");
    bool FirstIsA = From.size() == 2;
    A[J] = Both[!FirstIsA], Sum[J] = Both[FirstIsA];
  }
  Common C;
  if (!trials(S, S.Loads, State, 4096, [&](const Turn &T, ArrayRef<APInt> X, ArrayRef<APInt> Y) {
        if (!C.take(S, T, State))
          return false;
        if (T.Loads.size() != 4 || !T.Stores.empty())
          return S.no("other accesses than four loads");
        for (unsigned J = 0; J < 4; ++J) {
          APInt NewA = Y[A[J]] + X[J].zext(32), NewB = Y[Sum[J]] + NewA;
          for (auto [P, V] : {std::pair(State[A[J]], NewA), std::pair(State[Sum[J]], NewB)}) {
            const auto *N = find_if(T.Next, [&, P = P](auto &Z) { return Z.first == P; });
            if (!N->second.isConst() || N->second.L.C != V)
              return S.no("the loop does not compute these sums");
          }
        }
        return true;
      }))
    return false;
  // The accesses of the turn are in the order of the program; the plan names them by lane.
  Fixed Zero;
  for (LoadInst *I : S.Loads)
    Zero.insert({I, APInt(8, 0)});
  Turn T(S.L, Zero, DL);
  SmallVector<Lin, 4> Lane;
  for (LoadInst *I : S.Loads)
    Lane.push_back(find_if(T.Loads, [&](auto &X) { return X.I == I; })->Address.L);
  for (unsigned J = 0; J < 4; ++J) {
    Lin D = Lane[J].minus(Lane[0]);
    if (!D.isConst() || D.C != J)
      return S.no("the lanes are not next to each other");
  }
  auto Step = stepOf(Lane[0], C.Moves, S.L);
  if (!Step || *Step != 4)
    return S.no("the loop does not walk by four bytes");

  Blocks K(S, C.Count, S.Loads[0]->getDebugLoc());
  IR &B = K.B;
  Value *From = K.M.pointer(Lane[0]), *Ok = B.CreateICmpUGE(K.Turns, B.getInt64(std::max<int64_t>(S.E.Min, 8)));
  BasicBlock *Fast = K.block("pare.sums"), *Body = K.block("pare.block"), *End = K.block("pare.end");
  B.SetInsertPoint(Fast);
  Type *V8 = vec(B, 8, 32);
  auto Pack = [&](unsigned *Which) {
    Value *V = Constant::getNullValue(V8);
    for (unsigned J = 0; J < 4; ++J)
      V = B.CreateInsertElement(V, K.P.At[State[Which[J]]], J);
    return V;
  };
  Value *Count = B.CreateLShr(K.Turns, 3), *A0 = Pack(A), *S0 = Pack(Sum);
  B.CreateBr(Body);
  B.SetInsertPoint(Body);
  PHINode *I = B.CreatePHI(B.getInt64Ty(), 2), *PA = B.CreatePHI(V8, 2), *PS = B.CreatePHI(V8, 2), *PL = B.CreatePHI(V8, 2);
  // Nothing but the counter ends this loop, so all of these bytes are read by the loop as well.
  Value *V = B.CreateAlignedLoad(vec(B, 32, 8), B.CreateGEP(B.getInt8Ty(), From, B.CreateShl(I, 5)), Align(1));
  SumBlock N = adler4Block(B, V, {PA, PS, PL});
  Value *Next = B.CreateAdd(I, B.getInt64(1));
  I->addIncoming(B.getInt64(0), Fast), I->addIncoming(Next, Body);
  PA->addIncoming(A0, Fast), PA->addIncoming(N.A, Body);
  PS->addIncoming(S0, Fast), PS->addIncoming(N.S, Body);
  PL->addIncoming(Constant::getNullValue(V8), Fast), PL->addIncoming(N.Later, Body);
  B.CreateCondBr(B.CreateICmpULT(Next, Count), Body, End);
  B.SetInsertPoint(End);
  Value *Sums = B.CreateAdd(N.S, B.CreateShl(N.Later, 3));
  auto Fold = [&](Value *X) {
    return B.CreateAdd(B.CreateShuffleVector(X, ArrayRef<int>{0, 1, 2, 3}), B.CreateShuffleVector(X, ArrayRef<int>{4, 5, 6, 7}));
  };
  Value *FA = Fold(N.A), *FS = Fold(Sums);
  DenseMap<PHINode *, Value *> States;
  for (unsigned J = 0; J < 4; ++J) {
    States[State[A[J]]] = B.CreateExtractElement(FA, J);
    States[State[Sum[J]]] = B.CreateExtractElement(FS, J);
  }
  K.P.close(Ok, Fast, End, B.CreateShl(Count, 3), C.Moves, States);
  return true;
}

uint32_t crc32cByte(uint32_t Crc, uint8_t X) {
  Crc ^= X;
  for (int I = 0; I < 8; ++I)
    Crc = Crc >> 1 ^ (Crc & 1 ? 0x82F63B78 : 0);
  return Crc;
}

// Whether V is computed from A, B and constant tables alone, and from both, wherever it is computed.
bool madeOf(Value *V, const Value *A, const Value *B, const Loop &L) {
  SmallPtrSet<const Value *, 16> Seen;
  SmallVector<Value *> Work{V};
  while (!Work.empty()) {
    Value *X = Work.pop_back_val();
    if (!Seen.insert(X).second || X == A || X == B || isa<Constant>(X))
      continue;
    auto *I = dyn_cast<Instruction>(X);
    if (!I || !L.contains(I) || !isa<BinaryOperator, CastInst, GetElementPtrInst, LoadInst>(I))
      return false;
    if (auto *Y = dyn_cast<LoadInst>(I)) {
      auto *G = dyn_cast<GlobalVariable>(getUnderlyingObject(Y->getPointerOperand()));
      if (!Y->isSimple() || !G || !G->isConstant() || !G->hasDefinitiveInitializer())
        return false;
    }
    append_range(Work, I->operands());
  }
  return Seen.contains(A) && Seen.contains(B);
}

// crc = one step of CRC-32C (reflected 0x82F63B78) per byte. With Blocks, eight bytes at a time in front of the loop; in
// the loop, one instruction for the step.
bool crc32c(Site &S, bool Blocks8) {
  Function &F = S.F;
  if (!has(F, {"+crc32", "+64bit"}))
    return S.no("the function is not compiled for the CRC32 instruction");
  if (!theseLoads(S, 1))
    return false;
  SmallVector<PHINode *, 1> State;
  for (PHINode &P : S.L.getHeader()->phis())
    if (P.getType()->isIntegerTy(32))
      State.push_back(&P);
  if (State.size() != 1)
    return S.no("not one checksum");
  Common C;
  if (!trials(S, S.Loads, State, 8192, [&](const Turn &T, ArrayRef<APInt> X, ArrayRef<APInt> Y) {
        if (!C.take(S, T, State))
          return false;
        if (T.Loads.size() != 1 || !T.Stores.empty())
          return S.no("other accesses than one load");
        const auto *N = find_if(T.Next, [&](auto &Z) { return Z.first == State[0]; });
        return (N->second.isConst() && N->second.L.C == crc32cByte(Y[0].getZExtValue(), X[0].getZExtValue())) || S.no("the loop does not compute CRC-32C");
      }))
    return false;
  if (!C.walks(0, 1, S.L))
    return S.no("the loop does not walk byte by byte");

  // The step is a function of the checksum and the byte and nothing else, so what was seen in turns that go on also
  // holds for the last one.
  BasicBlock *Latch = S.L.getLoopLatch();
  auto *Step = Latch ? dyn_cast<Instruction>(State[0]->getIncomingValueForBlock(Latch)) : nullptr;
  if (!Step || isa<PHINode>(Step) || !S.Loads[0]->getType()->isIntegerTy(8) || !madeOf(Step, State[0], S.Loads[0], S.L))
    return S.no("the new checksum is not one value made of the old one and the byte");
  auto Replace = [&] {
    IR At(Step);
    Step->replaceAllUsesWith(crc32cStep(At, State[0], S.Loads[0]));
    return true;
  };
  if (!Blocks8)
    return Replace();

  Blocks K(S, C.Count, S.Loads[0]->getDebugLoc());
  IR &B = K.B;
  Value *From = K.M.pointer(C.At[0]), *Ok = B.CreateICmpUGE(K.Turns, B.getInt64(std::max<int64_t>(S.E.Min, 8)));
  BasicBlock *Fast = K.block("pare.crc"), *Body = K.block("pare.block"), *End = K.block("pare.end");
  B.SetInsertPoint(Fast);
  Value *Count = B.CreateLShr(K.Turns, 3);
  B.CreateBr(Body);
  B.SetInsertPoint(Body);
  PHINode *I = B.CreatePHI(B.getInt64Ty(), 2), *Crc = B.CreatePHI(B.getInt32Ty(), 2);
  Value *V = B.CreateAlignedLoad(B.getInt64Ty(), B.CreateGEP(B.getInt8Ty(), From, B.CreateShl(I, 3)), Align(1));
  Value *New = crc32cBlock(B, Crc, V), *Next = B.CreateAdd(I, B.getInt64(1));
  I->addIncoming(B.getInt64(0), Fast), I->addIncoming(Next, Body);
  Crc->addIncoming(K.P.At[State[0]], Fast), Crc->addIncoming(New, Body);
  B.CreateCondBr(B.CreateICmpULT(Next, Count), Body, End);
  B.SetInsertPoint(End);
  DenseMap<PHINode *, Value *> States;
  States[State[0]] = New;
  K.P.close(Ok, Fast, End, B.CreateShl(Count, 3), C.Moves, States);
  return Replace();
}

// state = CRC(state, the next bytes), any polynomial. The plan names the loads of a turn in the order of the message.
bool crcFold(Site &S) {
  Function &F = S.F;
  if (!has(F, {"+pclmul", "+ssse3"}))
    return S.no("the function is not compiled for carry-less multiplication");
  CrcSpec C;
  C.Width = unsigned(S.E.num("width", 0));
  C.Lsb = S.E.str("order") == "lsb";
  if (S.E.str("poly").getAsInteger(16, C.Poly) || !C.valid() || (!C.Lsb && S.E.str("order") != "msb"))
    return S.no("no such CRC");
  if (S.Loads.empty() || S.Loads.size() > 16)
    return S.no("no loads, or too many");
  unsigned Bytes = 0; // of a turn
  SmallVector<unsigned, 16> Offset;
  for (LoadInst *I : S.Loads) {
    if (!I || !S.L.contains(I) || !I->getType()->isIntegerTy() || I->getPointerAddressSpace() || I->getType()->getIntegerBitWidth() % 8 ||
        I->getType()->getIntegerBitWidth() > 64)
      return S.no("there is no load of whole bytes where the plan says");
    Offset.push_back(Bytes);
    Bytes += I->getType()->getIntegerBitWidth() / 8;
  }
  if (Bytes > 64 || 64 % Bytes)
    return S.no("blocks do not end where turns do");

  // The checksum: the one phi of its width that is not a counter.
  SmallVector<PHINode *, 2> State;
  {
    const Fixed Nothing;
    Turn T(S.L, Nothing, F.getDataLayout());
    Steps Mine;
    if (!T.Why.empty())
      return S.no("a turn: " + T.Why);
    steps(T, Mine, &State);
  }
  if (State.size() != 1 || !State[0]->getType()->isIntegerTy(C.Width))
    return S.no("not one checksum");
  Common K0;
  if (!trials(S, S.Loads, State, 8192, [&](const Turn &T, ArrayRef<APInt> X, ArrayRef<APInt> Y) {
        if (!K0.take(S, T, State))
          return false;
        if (T.Loads.size() != S.Loads.size() || !T.Stores.empty())
          return S.no("other accesses than the message");
        uint64_t Want = Y[0].getZExtValue();
        for (const APInt &V : X)
          for (unsigned I = 0; I < V.getBitWidth(); I += 8)
            Want = C.step(Want, uint8_t(V.extractBitsAsZExtValue(8, I)));
        const auto *N = find_if(T.Next, [&](auto &Z) { return Z.first == State[0]; });
        return (N->second.isConst() && N->second.L.C == APInt(C.Width, Want)) || S.no("the loop does not compute this CRC");
      }))
    return false;
  // The accesses of a turn are in the order of the program, the plan has them in the order of the message.
  Fixed Zero;
  for (LoadInst *I : S.Loads)
    Zero.insert({I, APInt(I->getType()->getIntegerBitWidth(), 0)});
  Turn T(S.L, Zero, F.getDataLayout());
  std::optional<Lin> From;
  for (unsigned I = 0; I < S.Loads.size(); ++I) {
    const auto *A = find_if(T.Loads, [&](auto &X) { return X.I == S.Loads[I]; });
    if (A == T.Loads.end())
      return S.no("a load is missing");
    if (!From)
      From = A->Address.L;
    Lin D = A->Address.L.minus(*From);
    if (!D.isConst() || D.C != Offset[I])
      return S.no("the bytes of a turn are not next to each other");
  }
  auto Step = stepOf(*From, K0.Moves, S.L);
  if (!Step || *Step != Bytes)
    return S.no("the loop does not walk through its message");

  const bool Wide = has(F, {"+avx2", "+vpclmulqdq"});
  Blocks K(S, K0.Count, S.Loads[0]->getDebugLoc());
  IR &B = K.B;
  CrcFold X{B, C, Wide};
  const unsigned PerBlock = 64 / Bytes; // turns
  Value *Src = K.M.pointer(*From), *Ok = B.CreateICmpUGE(K.Turns, B.getInt64(std::max<int64_t>(S.E.Min, PerBlock)));
  BasicBlock *Fast = K.block("pare.crc"), *Head = K.block("pare.head"), *Body = K.block("pare.block"), *End = K.block("pare.end");
  // Nothing but the counter ends this loop, so all of these bytes are read by the loop as well. If they were never written, each look at
  // them may give another number, and both the loop and the kernel look more than once. The freeze takes one number for every byte, which
  // the loop is free to do as well. Each byte is read by one load only.
  auto Read = [&](Value *At) {
    return X.read([&](unsigned Off, Type *Ty) -> Value * {
      return B.CreateFreeze(B.CreateAlignedLoad(Ty, B.CreateConstGEP1_64(B.getInt8Ty(), At, Off), Align(1)));
    });
  };
  B.SetInsertPoint(Fast);
  Value *Count = B.CreateUDiv(K.Turns, B.getInt64(PerBlock));
  CrcFold::Lanes First = X.start(B.CreateFreeze(K.P.At[State[0]]), Read(Src));
  B.CreateBr(Head);
  B.SetInsertPoint(Head);
  PHINode *I = B.CreatePHI(B.getInt64Ty(), 2);
  CrcFold::Lanes Now;
  for (Value *V : First)
    Now.push_back(B.CreatePHI(V->getType(), 2));
  B.CreateCondBr(B.CreateICmpULT(I, Count), Body, End);
  B.SetInsertPoint(Body);
  CrcFold::Lanes New = X.block(Now, Read(B.CreateGEP(B.getInt8Ty(), Src, B.CreateShl(I, 6))));
  Value *Next = B.CreateAdd(I, B.getInt64(1));
  B.CreateBr(Head);
  I->addIncoming(B.getInt64(1), Fast), I->addIncoming(Next, Body);
  for (unsigned J = 0; J < Now.size(); ++J)
    cast<PHINode>(Now[J])->addIncoming(First[J], Fast), cast<PHINode>(Now[J])->addIncoming(New[J], Body);
  B.SetInsertPoint(End);
  DenseMap<PHINode *, Value *> States;
  States[State[0]] = X.end(Now);
  K.P.close(Ok, Fast, End, B.CreateMul(Count, B.getInt64(PerBlock)), K0.Moves, States);
  return true;
}

// Each block kernel as a function on memory: void kernel(ptr in, ptr out).
struct KernelsPass : PassInfoMixin<KernelsPass> {
  static bool isRequired() { return true; }

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    LLVMContext &X = M.getContext();
    IR B(X);
    auto Start = [&](const char *Name) {
      Function *F = Function::Create(FunctionType::get(B.getVoidTy(), {B.getPtrTy(), B.getPtrTy()}, false), GlobalValue::ExternalLinkage, Name, M);
      F->setDoesNotThrow();
      F->addParamAttr(1, Attribute::NoAlias);
      B.SetInsertPoint(BasicBlock::Create(X, "", F));
      return std::pair<Value *, Value *>(F->getArg(0), F->getArg(1));
    };
    auto Load = [&](Type *T, Value *P, unsigned Off) { return B.CreateAlignedLoad(T, B.CreateConstGEP1_64(B.getInt8Ty(), P, Off), Align(1)); };
    auto Store = [&](Value *V, Value *P, unsigned Off) { B.CreateAlignedStore(V, B.CreateConstGEP1_64(B.getInt8Ty(), P, Off), Align(1)); };
    {
      auto [In, Out] = Start("pare_hex_decode");
      HexBlock H = hexDecodeBlock(B, Load(vec(B, 32, 8), In, 0));
      Store(H.Out, Out, 0), Store(H.Bad, Out, 16);
      B.CreateRetVoid();
    }
    {
      auto [In, Out] = Start("pare_hex_encode");
      Store(hexEncodeBlock(B, Load(vec(B, 16, 8), In, 0), Load(vec(B, 16, 8), In, 16)), Out, 0);
      B.CreateRetVoid();
    }
    {
      auto [In, Out] = Start("pare_adler4");
      Type *V8 = vec(B, 8, 32);
      SumBlock N = adler4Block(B, Load(vec(B, 32, 8), In, 0), {Load(V8, In, 32), Load(V8, In, 64), Load(V8, In, 96)});
      Store(N.A, Out, 0), Store(N.S, Out, 32), Store(N.Later, Out, 64);
      B.CreateRetVoid();
    }
    {
      auto [In, Out] = Start("pare_crc32c");
      Store(crc32cBlock(B, Load(B.getInt32Ty(), In, 0), Load(B.getInt64Ty(), In, 4)), Out, 0);
      B.CreateRetVoid();
    }
    {
      auto [In, Out] = Start("pare_crc32c_byte");
      Store(crc32cStep(B, Load(B.getInt32Ty(), In, 0), Load(B.getInt8Ty(), In, 4)), Out, 0);
      B.CreateRetVoid();
    }
    // PARE_X86_KERNELS=width:lsb|msb:polynomial,... asks for the three parts of a fold as well, with both widths of registers.
    // Lanes are stored as they are; `end` and `start` read and write a checksum of `width` bits.
    SmallVector<StringRef, 8> Asked;
    StringRef(getenv("PARE_X86_KERNELS")).split(Asked, ',', -1, false);
    for (StringRef A : Asked) {
      SmallVector<StringRef, 3> Part;
      A.split(Part, ':');
      CrcSpec C;
      if (Part.size() != 3)
        continue;
      C.Lsb = Part[1] == "lsb";
      if (Part[0].getAsInteger(10, C.Width) || Part[2].getAsInteger(16, C.Poly) || !C.valid())
        report_fatal_error("pare_x86_lower: no such CRC: " + A);
      for (bool Wide : {false, true}) {
        CrcFold X{B, C, Wide};
        const std::string Name = ("_" + Twine(Wide ? 256 : 128) + "_" + Part[0] + Part[1] + "_" + Part[2]).str();
        Type *Word = B.getIntNTy(C.Width);
        auto Lanes = [&](Value *In) {
          CrcFold::Lanes R;
          for (unsigned I = 0; I < X.registers(); ++I)
            R.push_back(Load(X.lane(Wide), In, I * X.bytesEach()));
          return R;
        };
        auto Keep = [&](const CrcFold::Lanes &L, Value *Out) {
          for (unsigned I = 0; I < L.size(); ++I)
            Store(L[I], Out, I * X.bytesEach());
          B.CreateRetVoid();
        };
        {
          auto [In, Out] = Start(("pare_crc_start" + Name).c_str());
          Keep(X.start(Load(Word, In, 64), X.read([&, In = In](unsigned Off, Type *T) { return Load(T, In, Off); })), Out);
        }
        {
          auto [In, Out] = Start(("pare_crc_block" + Name).c_str());
          Keep(X.block(Lanes(In), X.read([&, In = In](unsigned Off, Type *T) { return Load(T, In, 64 + Off); })), Out);
        }
        {
          auto [In, Out] = Start(("pare_crc_end" + Name).c_str());
          Store(X.end(Lanes(In)), Out, 0);
          B.CreateRetVoid();
        }
      }
    }
    return PreservedAnalyses::none();
  }
};

// -- the pass -----------------------------------------------------------------------------------------------------

struct LowerPass : PassInfoMixin<LowerPass> {
  static bool isRequired() { return true; }

  struct Spot { // where an entry applies, found before the first rewrite changes any number
    const Entry *E = nullptr;
    BasicBlock *Header = nullptr;
    SmallVector<LoadInst *, 4> Loads; // null where there is none
  };

  static Spot find(Function &F, const Entry &E) {
    Spot S;
    S.E = &E;
    SmallVector<StringRef, 4> Names; // "block:n" is the n-th load of a block
    if (!E.str("loads").empty())
      E.str("loads").split(Names, ',');
    S.Loads.resize(Names.size());
    int64_t I = 0;
    for (BasicBlock &B : F) {
      if (I == E.Header)
        S.Header = &B;
      int64_t N = 0;
      for (Instruction &X : B)
        if (auto *Y = dyn_cast<LoadInst>(&X)) {
          for (unsigned J = 0; J < Names.size(); ++J)
            if (Names[J] == (Twine(I) + ":" + Twine(N)).str())
              S.Loads[J] = Y;
          ++N;
        }
      ++I;
    }
    return S;
  }

  static bool apply(Function &F, const Spot &Where, std::string &Why) {
    const Entry &E = *Where.E;
    BasicBlock *H = Where.Header;
    DominatorTree DT(F);
    LoopInfo LI(DT);
    Loop *L = H ? LI.getLoopFor(H) : nullptr;
    if (!L || L->getHeader() != H) {
      Why = "no loop starts at this block";
      return false;
    }
    if (H->isEHPad() || any_of(predecessors(H), [](BasicBlock *P) { return !isa<UncondBrInst, CondBrInst, SwitchInst, InvokeInst>(P->getTerminator()); })) {
      Why = "the loop is entered in an unusual way";
      return false;
    }
    Site S{F, *L, E, Where.Loads, DT, LI, {}};
    bool Done = E.Kind == "scan"         ? scan(S)
                : E.Kind == "limbs"      ? limbs(S)
                : E.Kind == "hex_decode" ? hexDecode(S)
                : E.Kind == "hex_encode" ? hexEncode(S)
                : E.Kind == "adler4"     ? adler4(S)
                : E.Kind == "crc_fold"   ? crcFold(S)
                : E.Kind == "crc32c"     ? crc32c(S, true)
                : E.Kind == "crc32c_step" ? crc32c(S, false)
                                         : S.no("no such kind of rewrite");
    Why = S.Why;
    return Done;
  }

  using Mine = SmallVector<const Entry *, 4>;

  // The entries for this function that were proved for this place in the pipeline. None if they do not fit; the report says so.
  static Mine mine(Function &F, StringRef Hook, ModuleSlotTracker &MST) {
    const Plan &P = Plan::get();
    auto It = P.By.find(F.getName());
    Mine R;
    if (F.isDeclaration() || It == P.By.end())
      return R;
    for (const Entry &E : It->second)
      if (E.str("hook") == Hook)
        R.push_back(&E);
    if (R.empty())
      return R;
    std::string Print = fingerprint(F, MST);
    if (all_of(R, [&](const Entry *E) { return E->Hash == Print; }))
      return R;
    for (const Entry *E : R)
      report(*F.getParent(), *E, "skipped", "the function is not the one that was proved");
    return {};
  }

  static bool lower(Function &F, const Mine &Entries) {
    const Module &M = *F.getParent();
    if (F.hasOptNone() || F.hasFnAttribute(Attribute::Naked) || F.hasFnAttribute(Attribute::NoImplicitFloat) ||
        F.hasFnAttribute(Attribute::SanitizeAddress) || F.hasFnAttribute(Attribute::SanitizeMemory) ||
        F.hasFnAttribute(Attribute::SanitizeThread) || F.hasFnAttribute(Attribute::SanitizeHWAddress)) {
      for (const Entry *E : Entries)
        report(M, *E, "skipped", "an attribute of the function forbids it");
      return false;
    }
    SmallVector<Spot> Spots;
    for (const Entry *E : Entries)
      Spots.push_back(find(F, *E));
    bool Touched = false;
    for (const Spot &X : Spots) {
      std::string Why;
      bool Done = apply(F, X, Why);
      report(M, *X.E, Done ? "lowered" : "skipped", Why);
      Touched |= Done;
    }
    if (Touched && verifyFunction(F, &errs()))
      report_fatal_error("pare_x86_lower: broken IR in " + F.getName());
    return Touched;
  }

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    if (Plan::get().By.empty())
      return PreservedAnalyses::all();
    // Fingerprints first: they contain numbers that a rewrite elsewhere in the module may shift.
    ModuleSlotTracker MST(&M);
    SmallVector<std::pair<Function *, Mine>> Todo;
    for (Function &F : M)
      if (Mine E = mine(F, "optimizer_early", MST); !E.empty())
        Todo.push_back({&F, std::move(E)});
    bool Changed = false;
    for (auto &[F, Entries] : Todo)
      Changed |= lower(*F, Entries);
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }

  // Under fat LTO. Of the other functions some have been worked on already and some have not, as they had been when this
  // function was surveyed.
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    if (!Plan::get().By.count(F.getName()))
      return PreservedAnalyses::all();
    ModuleSlotTracker MST(F.getParent());
    Mine E = mine(F, "vectorizer_start", MST);
    return !E.empty() && lower(F, E) ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// One file per module and place. The place is named as the contract plugin names it.
struct Survey {
  json::Object Functions, Tables, Holes;

  void add(Function &F, ModuleSlotTracker &MST) { Functions[F.getName().str()] = fingerprint(F, MST); }

  void tables(Module &M) { // what tables hold that other modules only declare: hints for the planner, checked by the program
    for (GlobalVariable &G : M.globals()) {
      if (!G.isConstant() || !G.hasDefinitiveInitializer() || G.hasLocalLinkage() || M.getDataLayout().getTypeAllocSize(G.getValueType()) != 256)
        continue;
      std::string Row;
      for (unsigned I = 0; I < 256; ++I)
        if (auto *C = dyn_cast_or_null<ConstantInt>(ConstantFoldLoadFromConst(G.getInitializer(), Type::getInt8Ty(M.getContext()), APInt(64, I), M.getDataLayout())))
          Row.push_back(char(C->getZExtValue()));
      if (Row.size() == 256)
        Tables[G.getName().str()] = toHex(Row, /*LowerCase=*/true);
    }
  }

  // Constants of which some bytes have no value here: padding, or the address of something. A contract leaves all of such a constant
  // out, and a table in a struct beside its parameters is one. The planner gets the bytes there are, and has to prove that a loop
  // reads no others.
  void holes(Module &M) {
    const DataLayout &DL = M.getDataLayout();
    Type *Byte = Type::getInt8Ty(M.getContext());
    for (GlobalVariable &G : M.globals()) {
      if (!G.isConstant() || !G.hasDefinitiveInitializer() || !G.hasName() || G.isThreadLocal() || G.isExternallyInitialized() ||
          isa<ConstantDataSequential, ConstantAggregateZero>(G.getInitializer()))
        continue;
      const uint64_t Size = DL.getTypeAllocSize(G.getValueType());
      if (Size < 256 || Size > 1 << 17)
        continue;
      std::string Bytes(Size, '\0');
      json::Array Without; // [from, to), one after the other
      uint64_t From = Size;
      for (uint64_t I = 0; I <= Size; ++I) {
        auto *C = I < Size ? dyn_cast_or_null<ConstantInt>(ConstantFoldLoadFromConst(G.getInitializer(), Byte, APInt(64, I), DL)) : nullptr;
        if (C)
          Bytes[I] = char(C->getZExtValue());
        if (!C && I < Size)
          From = std::min(From, I);
        else if (From < Size)
          Without.push_back(json::Array{int64_t(From), int64_t(I)}), From = Size;
      }
      if (!Without.empty())
        Holes[G.getName().str()] = json::Object{{"bytes", toHex(Bytes, /*LowerCase=*/true)}, {"without", std::move(Without)}};
    }
  }

  void write(const Module &M, StringRef Hook) {
    json::Object O{{"module", M.getModuleIdentifier()}, {"hook", Hook}, {"kernels", kernelDigest()}, {"functions", std::move(Functions)}, {"tables", std::move(Tables)}, {"holes", std::move(Holes)}};
    Functions = json::Object(), Tables = json::Object(), Holes = json::Object();
    std::string S;
    raw_string_ostream(S) << json::Value(std::move(O)) << "\n";
    std::string Path = std::string(getenv("PARE_X86_SURVEY")) + "/" + sha256((Hook + ":" + M.getModuleIdentifier()).str()).substr(0, 24) + ".json";
    std::error_code EC;
    raw_fd_ostream OS(Path, EC);
    if (EC)
      errs() << "pare_x86_lower: " << Path << ": " << EC.message() << "\n";
    else
      OS << S;
  }
};

struct SurveyPass : PassInfoMixin<SurveyPass> {
  static bool isRequired() { return true; }

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    Survey S;
    ModuleSlotTracker MST(&M);
    for (Function &F : M)
      if (!F.isDeclaration())
        S.add(F, MST);
    S.tables(M);
    S.holes(M);
    S.write(M, "optimizer_early");
    return PreservedAnalyses::all();
  }
};

// The same under fat LTO: functions as they pass by, and the file at the end.
struct LateSurveyPass : PassInfoMixin<LateSurveyPass> {
  std::shared_ptr<Survey> S;
  bool End;
  LateSurveyPass(std::shared_ptr<Survey> S, bool End) : S(std::move(S)), End(End) {}
  static bool isRequired() { return true; }

  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM) {
    if (AM.getResult<LoopAnalysis>(F).empty()) // nothing to plan in it
      return PreservedAnalyses::all();
    ModuleSlotTracker MST(F.getParent());
    S->add(F, MST);
    return PreservedAnalyses::all();
  }
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    if (End)
      S->write(M, "vectorizer_start");
    else
      S->tables(M), S->holes(M);
    return PreservedAnalyses::all();
  }
};

bool wants(const char *Name) {
  const char *V = getenv(Name);
  return V && *V;
}

void add(ModulePassManager &MPM, bool Rewrite) {
  if (wants("PARE_X86_SURVEY"))
    MPM.addPass(SurveyPass());
  if (Rewrite && wants("PARE_X86_PLAN"))
    MPM.addPass(LowerPass());
}

} // namespace

extern "C" LLVM_ATTRIBUTE_VISIBILITY_DEFAULT PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "pare_x86_lower", LLVM_VERSION_STRING, [](PassBuilder &PB) {
            if (wants("PARE_X86_KERNELS"))
              PB.registerPipelineParsingCallback([](StringRef Name, ModulePassManager &MPM, ArrayRef<PassBuilder::PipelineElement>) {
                if (Name == "pare-x86-kernels")
                  MPM.addPass(KernelsPass());
                return Name == "pare-x86-kernels";
              });
            if (!wants("PARE_X86_SURVEY") && !wants("PARE_X86_PLAN"))
              return;
            // The callbacks are asked while a pipeline is put together, in its order. A module that will be linked with full LTO
            // is surveyed before the link as well: the contract plugin describes it there too, and the planner has to
            // know that this was another place. It is not rewritten there, or the link would see functions nobody has proved.
            auto Early = std::make_shared<bool>(false);
            PB.registerOptimizerEarlyEPCallback([Early](ModulePassManager &MPM, OptimizationLevel L, ThinOrFullLTOPhase Phase) {
              if (L == OptimizationLevel::O0 || Phase == ThinOrFullLTOPhase::ThinLTOPreLink)
                return;
              *Early = true;
              add(MPM, /*Rewrite=*/Phase != ThinOrFullLTOPhase::FullLTOPreLink);
            });
            auto Late = std::make_shared<Survey>();
            PB.registerFullLinkTimeOptimizationEarlyEPCallback([Late](ModulePassManager &MPM, OptimizationLevel L) {
              if (L != OptimizationLevel::O0 && wants("PARE_X86_SURVEY"))
                MPM.addPass(LateSurveyPass(Late, false));
            });
            PB.registerVectorizerStartEPCallback([Early, Late](FunctionPassManager &FPM, OptimizationLevel L) {
              if (L == OptimizationLevel::O0 || std::exchange(*Early, false))
                return;
              if (wants("PARE_X86_SURVEY"))
                FPM.addPass(LateSurveyPass(Late, false));
              if (wants("PARE_X86_PLAN"))
                FPM.addPass(LowerPass());
            });
            PB.registerFullLinkTimeOptimizationLastEPCallback([Late](ModulePassManager &MPM, OptimizationLevel L) {
              if (L != OptimizationLevel::O0 && wants("PARE_X86_SURVEY"))
                MPM.addPass(LateSurveyPass(Late, true));
            });
            PB.registerPipelineParsingCallback([](StringRef Name, ModulePassManager &MPM, ArrayRef<PassBuilder::PipelineElement>) {
              if (Name != "pare-x86-lower")
                return false;
              add(MPM, true);
              return true;
            });
          }};
}
