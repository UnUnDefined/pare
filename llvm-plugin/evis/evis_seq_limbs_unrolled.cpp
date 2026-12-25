// evis_seq_limbs_unrolled.cpp - Engine B, kind seq_limbs ("unrolled": true):
// straight-line rows of N = 3..8 limbs of 64 bits, without a loop over the limbs:
//
//   multiply-accumulate   out[k] + 2^64 * c[k+1] = a[k] * m + acc[k] + c[k]     MULX + ADCX + ADOX, two carry chains
//   subtract              out[k] - 2^64 * c[k+1] = a[k] - b[k] - c[k]           SUB/SBB, one chain
//
// RECOGNITION. Works on single blocks, inside loops and in functions without any. A step is found from its product or its first
// subtraction, and its carry may be written in either of two ways:
//   * i128: the sum in 128 bits, `trunc` for the limb, `lshr 64` for the carry. A borrow is the sign of the difference:
//     `lshr 64`, `lshr 127`, `ashr 64..127`
//   * 64 bits: `s = a + b; c = s < a` or llvm.uadd.with.overflow, `d = a - b; c = a < b` or llvm.usub.with.overflow. That is what C code
//     without a type for carries does (bn_mul.h and mpi_core_sub of mbedtls)
// Steps are linked by their carry, and by the factor that they share. No name, no constant and no modulus is known here.
// Before anything is changed, every row is computed with edge cases (0, 1, UINT64_MAX, carries through all limbs) and 512 fixed
// pseudo-random inputs, from its own IR, and compared with the formulas above.
//
// LOWERING (needs Feat_ADX | Feat_BMI2 | Feat_64Bit):
//   * Multiply-accumulate in place (acc[] and a[] are loaded from two arrays, out[] is stored over acc[]): a call of the leaf kernel
//     evis_limbs_unrolled_u{3..8}_<hash>, behind (y == a || apart) where alias analysis cannot tell.
//   * Everything else: inline assembly in registers (`rowAsm`). The second operand is read from memory: from where the program itself
//     loads it, from a private constant if all limbs are constants, else from stack slots, each value stored once for all rows.
//     So 8 limbs need 11 registers and one or two for an address, and that is never too many, also with a frame pointer.
//   * Every input is read once, or frozen: a limb that is undef or poison is one number for the whole row.
//   * A borrow that the program uses as a mask stays a mask. It is never turned into a condition, which LLVM could make a branch of.
//
// FORMAL PROOF. tools/pare_opt_x86/limbs_unrolled.py has the same texts (kUnrolledMulAcc{3..8} byte for byte, `rowAsm` by its sha256,
// which the survey reports for each row), and limbs_unrolled_proofs.py proves their machine code with Bitwuzla and Z3.
#include "evis_seq.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/BasicAliasAnalysis.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/MemoryLocation.h"
#include "llvm/Analysis/ScopedNoAliasAA.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/Support/ModRef.h"
#include "llvm/Transforms/Utils/Local.h"

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <random>
#include <set>
#include <string>

#ifdef __SANITIZE_ADDRESS__ // g++ 13 + ASan flags IRBuilder internals as maybe-uninitialized
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

using namespace llvm;

namespace evis::seq {

// Exact assembly texts extracted and proved by tools/pare_opt_x86/limbs_unrolled.py.
// ABI: uint64_t f(uint64_t *y [rdi], const uint64_t *a [rsi], uint64_t m [rdx], uint64_t carry [rcx]) -> rax = carry_out.
// Uses ONLY System V scratch registers (rax, rcx, rdx, rsi, rdi, r8..r11): nothing is saved, for any N.
static const char kUnrolledMulAcc3[] = R"unrolled(
    xor r11d, r11d
    mulx r9, r8, [rsi]
    mulx r10, rax, [rsi + 8]
    adcx r8, rcx
    adox r8, [rdi]
    mov [rdi], r8
    mulx r8, rcx, [rsi + 16]
    adcx rax, r9
    adox rax, [rdi + 8]
    mov [rdi + 8], rax
    adcx rcx, r10
    adox rcx, [rdi + 16]
    mov [rdi + 16], rcx
    adcx r8, r11
    adox r8, r11
    mov rax, r8
    ret
)unrolled";

static const char kUnrolledMulAcc4[] = R"unrolled(
    xor r11d, r11d
    mulx r9, r8, [rsi]
    mulx r10, rax, [rsi + 8]
    adcx r8, rcx
    adox r8, [rdi]
    mov [rdi], r8
    mulx r8, rcx, [rsi + 16]
    adcx rax, r9
    adox rax, [rdi + 8]
    mov [rdi + 8], rax
    mulx rax, r9, [rsi + 24]
    adcx rcx, r10
    adox rcx, [rdi + 16]
    mov [rdi + 16], rcx
    adcx r9, r8
    adox r9, [rdi + 24]
    mov [rdi + 24], r9
    adcx rax, r11
    adox rax, r11
    ret
)unrolled";

static const char kUnrolledMulAcc5[] = R"unrolled(
    xor r11d, r11d
    mulx r9, r8, [rsi]
    mulx r10, rax, [rsi + 8]
    adcx r8, rcx
    adox r8, [rdi]
    mov [rdi], r8
    mulx r8, rcx, [rsi + 16]
    adcx rax, r9
    adox rax, [rdi + 8]
    mov [rdi + 8], rax
    mulx rax, r9, [rsi + 24]
    adcx rcx, r10
    adox rcx, [rdi + 16]
    mov [rdi + 16], rcx
    mulx rcx, r10, [rsi + 32]
    adcx r9, r8
    adox r9, [rdi + 24]
    mov [rdi + 24], r9
    adcx r10, rax
    adox r10, [rdi + 32]
    mov [rdi + 32], r10
    adcx rcx, r11
    adox rcx, r11
    mov rax, rcx
    ret
)unrolled";

static const char kUnrolledMulAcc6[] = R"unrolled(
    xor r11d, r11d
    mulx r9, r8, [rsi]
    mulx r10, rax, [rsi + 8]
    adcx r8, rcx
    adox r8, [rdi]
    mov [rdi], r8
    mulx r8, rcx, [rsi + 16]
    adcx rax, r9
    adox rax, [rdi + 8]
    mov [rdi + 8], rax
    mulx rax, r9, [rsi + 24]
    adcx rcx, r10
    adox rcx, [rdi + 16]
    mov [rdi + 16], rcx
    mulx rcx, r10, [rsi + 32]
    adcx r9, r8
    adox r9, [rdi + 24]
    mov [rdi + 24], r9
    mulx r9, r8, [rsi + 40]
    adcx r10, rax
    adox r10, [rdi + 32]
    mov [rdi + 32], r10
    adcx r8, rcx
    adox r8, [rdi + 40]
    mov [rdi + 40], r8
    adcx r9, r11
    adox r9, r11
    mov rax, r9
    ret
)unrolled";

static const char kUnrolledMulAcc7[] = R"unrolled(
    xor r11d, r11d
    mulx r9, r8, [rsi]
    mulx r10, rax, [rsi + 8]
    adcx r8, rcx
    adox r8, [rdi]
    mov [rdi], r8
    mulx r8, rcx, [rsi + 16]
    adcx rax, r9
    adox rax, [rdi + 8]
    mov [rdi + 8], rax
    mulx rax, r9, [rsi + 24]
    adcx rcx, r10
    adox rcx, [rdi + 16]
    mov [rdi + 16], rcx
    mulx rcx, r10, [rsi + 32]
    adcx r9, r8
    adox r9, [rdi + 24]
    mov [rdi + 24], r9
    mulx r9, r8, [rsi + 40]
    adcx r10, rax
    adox r10, [rdi + 32]
    mov [rdi + 32], r10
    mulx r10, rax, [rsi + 48]
    adcx r8, rcx
    adox r8, [rdi + 40]
    mov [rdi + 40], r8
    adcx rax, r9
    adox rax, [rdi + 48]
    mov [rdi + 48], rax
    adcx r10, r11
    adox r10, r11
    mov rax, r10
    ret
)unrolled";

static const char kUnrolledMulAcc8[] = R"unrolled(
    xor r11d, r11d
    mulx r9, r8, [rsi]
    mulx r10, rax, [rsi + 8]
    adcx r8, rcx
    adox r8, [rdi]
    mov [rdi], r8
    mulx r8, rcx, [rsi + 16]
    adcx rax, r9
    adox rax, [rdi + 8]
    mov [rdi + 8], rax
    mulx rax, r9, [rsi + 24]
    adcx rcx, r10
    adox rcx, [rdi + 16]
    mov [rdi + 16], rcx
    mulx rcx, r10, [rsi + 32]
    adcx r9, r8
    adox r9, [rdi + 24]
    mov [rdi + 24], r9
    mulx r9, r8, [rsi + 40]
    adcx r10, rax
    adox r10, [rdi + 32]
    mov [rdi + 32], r10
    mulx r10, rax, [rsi + 48]
    adcx r8, rcx
    adox r8, [rdi + 40]
    mov [rdi + 40], r8
    mulx r8, rcx, [rsi + 56]
    adcx rax, r9
    adox rax, [rdi + 48]
    mov [rdi + 48], rax
    adcx rcx, r10
    adox rcx, [rdi + 56]
    mov [rdi + 56], rcx
    adcx r8, r11
    adox r8, r11
    mov rax, r8
    ret
)unrolled";

namespace detail {
bool lowerUnrolledLimbs(LoopSite &S);
bool lowerUnrolledLimbsFunction(Function &F, const TargetFeatures &Features, AAResults *AA,
                                int64_t BlockIdx, unsigned RequestedLimbs, StringRef Mode, std::string &Why);
json::Array surveyUnrolledLimbs(Function &F);
void emitUnrolledLimbsKernels(Module &M);
} // namespace detail

namespace {

constexpr unsigned kMinLimbs = 3;
constexpr unsigned kMaxLimbs = 8;
constexpr unsigned kMaxRowsPerBlock = 256;
constexpr unsigned kMaxChain = 32;
constexpr unsigned kZeroRegister = 6; // rows of up to this many limbs keep a register that is zero
constexpr unsigned kRegisterLimbs = 5; // subtractions of up to this many limbs may take both numbers from registers

bool supportedWidth(unsigned N) { return N >= kMinLimbs && N <= kMaxLimbs; }

const char *kernelAsmFor(unsigned N) {
  switch (N) {
  case 3: return kUnrolledMulAcc3;
  case 4: return kUnrolledMulAcc4;
  case 5: return kUnrolledMulAcc5;
  case 6: return kUnrolledMulAcc6;
  case 7: return kUnrolledMulAcc7;
  case 8: return kUnrolledMulAcc8;
  default: return nullptr;
  }
}

Function *unrolledMulAccKernel(Module &M, unsigned N) {
  const char *Asm = kernelAsmFor(N);
  if (!Asm)
    return nullptr;
  Type *I64 = Type::getInt64Ty(M.getContext());
  Type *Ptr = PointerType::get(M.getContext(), 0);
  const std::string Name = "evis_limbs_unrolled_u" + std::to_string(N) + "_" + sha256Hex(Asm).substr(0, 16);
  Function *K = emitAsmKernelFunction(M, Name, Asm, FunctionType::get(I64, {Ptr, Ptr, I64, I64}, false));
  K->setOnlyAccessesArgMemory();
  return K;
}

// -- The sequences that work in registers -----------------------------------------------------------------------------

enum class RowOp { Mac, Sub };

struct RowShape {
  RowOp Op = RowOp::Mac;
  unsigned Limbs = 0;
  bool In = false;  // a carry or borrow comes in
  bool Out = false; // Sub: somebody asks for the borrow. Mac always has a carry
};

// Operands of `rowAsm`, in the order of the constraints:
//   Mac   out[0..N-1], carry, low, (zero if N <= 6) | acc[] in out[], (carry in), m in rdx, a[] in memory
//   Sub   out[0..N-1], (borrow if one goes in or out) | a[] in out[], (borrow in), b[] in memory or registers
// All outputs are early-clobber, so no two operands share a register unless they are tied.
unsigned rowOutputs(const RowShape &S) {
  if (S.Op == RowOp::Mac)
    return S.Limbs + (S.Limbs <= kZeroRegister ? 3 : 2);
  return S.Limbs + (S.In || S.Out ? 1 : 0);
}

unsigned firstSource(const RowShape &S) {
  return rowOutputs(S) + S.Limbs + (S.In ? 1 : 0) + (S.Op == RowOp::Mac ? 1 : 0);
}

std::string rowAsm(const RowShape &S) {
  const unsigned N = S.Limbs, Src = firstSource(S);
  auto Op = [](unsigned I) { return "$" + std::to_string(I); };
  std::string T;
  auto Line = [&](StringRef Name, const std::string &A, const std::string &B) { T += Name.str() + " " + A + ", " + B + "\n"; };
  if (S.Op == RowOp::Sub) {
    if (S.In)
      Line("add", Op(N), "-1"); // the carry flag is set unless the borrow is 0
    for (unsigned K = 0; K < N; ++K)
      Line(K || S.In ? "sbb" : "sub", Op(K), Op(Src + K));
    if (S.Out)
      Line("sbb", Op(N), Op(N)); // 0 or -1
    return T;
  }
  const std::string Carry = Op(N), Low = Op(N + 1), Zero = Op(N <= kZeroRegister ? N + 2 : N + 1);
  Line("xor", Zero, Zero); // both carry flags are clear
  for (unsigned K = 0; K < N; ++K) {
    if (K || S.In)
      Line("adcx", Op(K), Carry);
    T += "mulx " + Carry + ", " + Low + ", " + Op(Src + K) + "\n";
    Line("adox", Op(K), Low);
  }
  if (N > kZeroRegister)
    Line("mov", Zero, "0"); // leaves the flags alone
  Line("adcx", Carry, Zero);
  Line("adox", Carry, Zero);
  return T;
}

// -- Values of 64 bits, also inside of 128 ----------------------------------------------------------------------------

struct U64Ref {
  Value *Key = nullptr;    // the same for every way to write the same value
  Value *Narrow = nullptr; // an i64, if there is one, else trunc(Wide)
  Value *Wide = nullptr;   // an i128 whose upper half is zero
  uint64_t ConstVal = 0;
  bool IsConst = false;
  SmallVector<Value *, 3> Names; // from the outside to the inside, all the same number
  bool isZero() const { return IsConst && ConstVal == 0; }
};

const ConstantInt *constInt(const Value *V, unsigned Bits) {
  auto *C = dyn_cast<ConstantInt>(V);
  return C && C->getBitWidth() == Bits ? C : nullptr;
}

bool isMask64(const Value *V) {
  auto *C = constInt(V, 128);
  return C && C->getValue() == APInt(128, UINT64_MAX);
}

// The number of places of a shift to the right by a constant, else 0
unsigned shiftBy(const Value *V, Instruction::BinaryOps Which) {
  auto *BO = dyn_cast<BinaryOperator>(V);
  if (!BO || BO->getOpcode() != Which)
    return 0;
  auto *C = dyn_cast<ConstantInt>(BO->getOperand(1));
  return C && C->getValue().ult(C->getBitWidth()) ? unsigned(C->getZExtValue()) : 0;
}

bool isShortWide(const Value *V) {
  if (!V->getType()->isIntegerTy(128))
    return false;
  if (auto *BO = dyn_cast<BinaryOperator>(V); BO && BO->getOpcode() == Instruction::And)
    return isMask64(BO->getOperand(0)) || isMask64(BO->getOperand(1));
  return shiftBy(V, Instruction::LShr) == 64;
}

U64Ref constantRef(LLVMContext &Ctx, uint64_t C) {
  U64Ref R;
  R.IsConst = true;
  R.ConstVal = C;
  R.Key = R.Narrow = ConstantInt::get(Type::getInt64Ty(Ctx), C);
  return R;
}

// Constants that are no number (undef, poison, addresses) are refused here, and with them the row.
std::optional<U64Ref> matchU64(Value *V) {
  if (auto *C = dyn_cast<ConstantInt>(V)) {
    if (C->getValue().getActiveBits() > 64)
      return std::nullopt;
    return constantRef(V->getContext(), C->getZExtValue());
  }
  if (isa<Constant>(V))
    return std::nullopt;
  U64Ref R;
  if (V->getType()->isIntegerTy(64)) {
    R.Key = R.Narrow = V;
    R.Names.push_back(V);
    if (auto *T = dyn_cast<TruncInst>(V); T && isShortWide(T->getOperand(0))) {
      R.Key = R.Wide = T->getOperand(0);
      R.Names.push_back(R.Wide);
    }
    return R;
  }
  if (!V->getType()->isIntegerTy(128))
    return std::nullopt;
  if (auto *Z = dyn_cast<ZExtInst>(V)) {
    if (Z->getSrcTy()->isIntegerTy(64)) {
      auto In = matchU64(Z->getOperand(0));
      if (!In)
        return std::nullopt;
      In->Names.insert(In->Names.begin(), V);
      return In;
    }
    if (Z->getSrcTy()->getIntegerBitWidth() > 64)
      return std::nullopt;
  } else if (!isShortWide(V)) {
    return std::nullopt;
  }
  R.Key = R.Wide = V;
  R.Names.push_back(V);
  return R;
}

// Is the upper half zero, whatever the lower one is? Then `and` with this value does not look at the upper half of the other side.
bool upperHalfZero(const Value *V, unsigned Depth = 0) {
  if (auto *C = constInt(V, 128))
    return C->getValue().getActiveBits() <= 64;
  if (auto *Z = dyn_cast<ZExtInst>(V))
    return Z->getSrcTy()->getIntegerBitWidth() <= 64;
  if (shiftBy(V, Instruction::LShr) >= 64)
    return true;
  auto *BO = dyn_cast<BinaryOperator>(V);
  return BO && BO->getOpcode() == Instruction::And && Depth < 3 &&
         (upperHalfZero(BO->getOperand(0), Depth + 1) || upperHalfZero(BO->getOperand(1), Depth + 1));
}

// -- Steps and rows ---------------------------------------------------------------------------------------------------

// How a value of the program says what a step gives
enum class As {
  Low64,    // i64: the limb
  Low128,   // i128: the limb
  LowAnd,   // and(sum, x) with x < 2^64: only the limb is looked at. The instruction itself stays
  Carry64,  // i64: the carry of a multiply-accumulate step
  Carry128, // i128: the same
  Bit,      // any width: the borrow as 0 or 1
  Mask,     // any width: the borrow as 0 or -1
  Wide,     // i128: the borrow as 0 or 2^64 - 1
};

const char *asName(As How) { // limbs_unrolled_proofs.py: `written`
  static const char *const Names[] = {"low64", "low128", "low_and", "carry64", "carry128", "bit", "mask", "wide"};
  return Names[unsigned(How)];
}

struct Output {
  Instruction *V;
  As How;
};

struct LimbStep {
  RowOp Op = RowOp::Mac;
  U64Ref X, Y;                  // Mac: the factors. Sub: X - Y
  SmallVector<U64Ref, 2> Terms; // Mac: what is added to the product, at most two
  Value *In = nullptr;          // Sub: the borrow that comes in, as `InHow` says
  As InHow = As::Bit;
  Value *InKey = nullptr;    // what the step before calls its borrow, null if it comes from somewhere else
  Value *CarryKey = nullptr; // what this step calls its carry or borrow
  SmallVector<Output, 3> Lows, Carries;
  SmallSetVector<Instruction *, 16> Body; // what computes the step
  SmallSetVector<Instruction *, 4> Wrap;  // casts between it and its inputs that nobody else uses
  bool Split = false;                     // carries in 64 bits
  bool Native = false;                    // both borrows come from llvm.usub.with.overflow. LLVM makes `sbb` of that by itself
  bool has(Value *V) const {
    auto *I = dyn_cast<Instruction>(V);
    return I && (Body.contains(I) || Wrap.contains(I));
  }
};

struct LinearPtr {
  Value *Root = nullptr;
  Value *Index = nullptr; // optional scaled variable index (e.g. %j in gep [8 x i8], ptr %r, i64 %j)
  int64_t Scale = 0;      // byte stride of Index (0 when Index == nullptr)
  int64_t Offset = 0;     // constant byte offset
  bool sameBase(const LinearPtr &O) const {
    return Root == O.Root && Index == O.Index && Scale == O.Scale;
  }
};

struct ContigAccess {
  Value *Base = nullptr; // pointer to element 0 (i.e., BasePtr + BaseOff)
  LinearPtr BaseKey;
  SmallVector<Instruction *, kMaxLimbs> Insts;
  bool Valid = false;
};

struct RowLimb {
  LimbStep S;
  U64Ref A, B; // Mac: A * m + B. Sub: A - B
};

struct LimbRow {
  BasicBlock *BB = nullptr;
  RowOp Op = RowOp::Mac;
  U64Ref Mult, CarryIn; // Mac
  Value *BorrowIn = nullptr; // Sub
  As BorrowHow = As::Bit;
  SmallVector<RowLimb, kMaxLimbs> Limbs;
  ContigAccess Source;       // Mac: a[] is loaded from [Base + 8*k]. Sub: b[] is
  ContigAccess ContigAcc;    // Mac: acc[] is loaded from [Base + 8*k]
  ContigAccess ContigStores; // Mac: out[] is stored there
  bool IsMemoryRow = false;
  SmallSetVector<Instruction *, 32> Made; // what computes the row, and what reads its results out of 128 bits
  SmallPtrSet<const Instruction *, 32> Inside; // the same and the casts of its inputs
  Instruction *First = nullptr, *Last = nullptr;

  unsigned width() const { return Limbs.size(); }
  bool hasIn() const { return Op == RowOp::Mac ? !CarryIn.isZero() : BorrowIn != nullptr; }
  bool hasOut() const { return !Limbs.back().S.Carries.empty(); }
  const char *idiom() const { // adapters.py: what LLVM pays for it
    if (Op == RowOp::Sub && all_of(Limbs, [](const RowLimb &L) { return L.S.Native; }))
      return "overflow";
    return any_of(Limbs, [](const RowLimb &L) { return L.S.Split; }) ? "carry64" : "i128";
  }
  RowShape shape() const { return {Op, width(), hasIn(), hasOut()}; }
};

// -- Finding steps ----------------------------------------------------------------------------------------------------

class RowFinder {
public:
  explicit RowFinder(BasicBlock &BB) : BB(BB), DL(BB.getModule()->getDataLayout()) {}
  SmallVector<LimbRow, 8> run(unsigned OnlyWidth);

private:
  struct Arith { // L + R or L - R in 64 bits
    Instruction *I = nullptr;
    Value *L = nullptr, *R = nullptr;
    Instruction *Val = nullptr; // null if nobody looks at the result
    SmallVector<Instruction *, 2> Flags; // i1: whether it went over the end
    SmallVector<Instruction *, 3> Parts; // what else belongs to it
  };
  struct Borrow {
    Value *Key; // the difference in 128 bits, or an i1 or a number that is 0 or 1
    As How;
    bool Known; // it is the borrow of a step that was found
  };
  struct Leaf {
    Value *V;
    bool Neg;
  };

  BasicBlock &BB;
  const DataLayout &DL;
  SmallVector<LimbStep, 0> Steps;
  DenseSet<Value *> Differences; // 128 bits, in (-2^64, 2^64)
  DenseSet<Value *> Bits;        // 0 or 1, the borrow of a step in 64 bits
  DenseSet<Instruction *> Taken;

  Instruction *here(Value *V) const {
    auto *I = dyn_cast<Instruction>(V);
    return I && I->getParent() == &BB ? I : nullptr;
  }
  BinaryOperator *binary(Value *V, Instruction::BinaryOps Op, unsigned Bits) const {
    auto *BO = dyn_cast_or_null<BinaryOperator>(here(V));
    return BO && BO->getOpcode() == Op && BO->getType()->isIntegerTy(Bits) ? BO : nullptr;
  }
  static bool only(Value *V, function_ref<bool(User *)> Fits) { return all_of(V->users(), Fits); }

  std::optional<Borrow> borrowOf(Value *V, unsigned Depth = 0) const;
  void wrap(LimbStep &S, ArrayRef<Value *> Names) const;
  void wrapBorrow(LimbStep &S) const;
  bool readWide(Instruction *Root, LimbStep &S) const;
  std::optional<Arith> sum(Instruction *I) const;
  std::optional<Arith> difference(Instruction *I) const;
  bool splitCarry(LimbStep &S, unsigned Most) const;
  std::optional<LimbStep> product(BinaryOperator *Mul) const;
  void flatten(Instruction *Top, unsigned Most, SmallVectorImpl<Leaf> &Leaves, SmallVectorImpl<Instruction *> &Nodes) const;
  bool fromLeaves(ArrayRef<Leaf> Leaves, unsigned Width, LimbStep &S) const;
  std::optional<LimbStep> wideDifference(Instruction *Top) const;
  std::optional<LimbStep> lastDifference(Instruction *Top) const;
  std::optional<LimbStep> splitDifference(Instruction *I) const;
  void collect();
  void analyze(LimbRow &Row) const;
};

// What a value says about a borrow, through casts and shifts
std::optional<RowFinder::Borrow> RowFinder::borrowOf(Value *V, unsigned Depth) const {
  if (Bits.contains(V))
    return Borrow{V, As::Bit, true};
  auto *I = dyn_cast<Instruction>(V);
  if (!I || Depth > 6)
    return std::nullopt;
  const unsigned W = V->getType()->isIntegerTy() ? V->getType()->getIntegerBitWidth() : 0;
  if (!W)
    return std::nullopt;
  if (I->getNumOperands() && Differences.contains(I->getOperand(0))) {
    Value *D = I->getOperand(0);
    const unsigned Down = shiftBy(I, Instruction::LShr), Arithmetic = shiftBy(I, Instruction::AShr);
    if (Down == 64 || Down == 127)
      return Borrow{D, Down == 64 ? As::Wide : As::Bit, true};
    if (Arithmetic >= 64)
      return Borrow{D, As::Mask, true};
    if (auto *C = dyn_cast<ICmpInst>(I); C && C->getPredicate() == ICmpInst::ICMP_SLT && match(C->getOperand(1), PatternMatch::m_Zero()))
      return Borrow{D, As::Bit, true};
    return std::nullopt;
  }
  if (isa<ZExtInst>(I) || isa<SExtInst>(I) || isa<TruncInst>(I)) {
    Value *Src = I->getOperand(0);
    const unsigned From = Src->getType()->getIntegerBitWidth();
    auto B = borrowOf(Src, Depth + 1);
    if (!B) {
      if (From == 1 && !isa<TruncInst>(I)) // any bit will do as the borrow of the first step
        return Borrow{Src, isa<ZExtInst>(I) ? As::Bit : As::Mask, false};
      return std::nullopt;
    }
    if (isa<ZExtInst>(I)) {
      if (B->How == As::Mask && From == 64 && W == 128)
        return Borrow{B->Key, As::Wide, B->Known};
      return B->How == As::Bit ? B : std::nullopt;
    }
    if (isa<SExtInst>(I)) {
      if (From == 1)
        return Borrow{B->Key, As::Mask, B->Known};
      return B->How == As::Wide ? std::nullopt : B;
    }
    if (B->How == As::Wide)
      return W <= 64 ? std::optional(Borrow{B->Key, W == 1 ? As::Bit : As::Mask, B->Known}) : std::nullopt;
    if (W == 1)
      return Borrow{B->Key, As::Bit, B->Known};
    return B;
  }
  const unsigned Down = shiftBy(I, Instruction::LShr), Arithmetic = shiftBy(I, Instruction::AShr);
  if (Down || Arithmetic) {
    auto B = borrowOf(I->getOperand(0), Depth + 1);
    if (B && Arithmetic && B->How == As::Mask)
      return B;
    if (B && Down && ((B->How == As::Mask && Down == W - 1) || (B->How == As::Wide && Down == 63)))
      return Borrow{B->Key, As::Bit, B->Known};
    if (!B && (Down == W - 1 || Arithmetic == W - 1))
      return Borrow{V, Down ? As::Bit : As::Mask, false};
    return std::nullopt;
  }
  if (auto *BO = dyn_cast<BinaryOperator>(I); BO && BO->getOpcode() == Instruction::And && match(BO->getOperand(1), PatternMatch::m_One())) {
    if (auto B = borrowOf(BO->getOperand(0), Depth + 1))
      return Borrow{B->Key, As::Bit, B->Known};
    return Borrow{V, As::Bit, false};
  }
  return std::nullopt;
}

// Casts of an input that only this step uses. The input itself is not among them.
void RowFinder::wrap(LimbStep &S, ArrayRef<Value *> Names) const {
  for (Value *V : Names.drop_back(Names.empty() ? 0 : 1)) {
    Instruction *I = here(V);
    if (!I || !only(I, [&](User *U) { return S.has(U); }))
      return;
    S.Wrap.insert(I);
  }
}

void RowFinder::wrapBorrow(LimbStep &S) const {
  for (Value *V = S.In; V && S.InKey && V != S.InKey;) {
    Instruction *I = here(V);
    if (!I || !only(I, [&](User *U) { return S.has(U); }))
      return;
    S.Wrap.insert(I);
    V = I->getOperand(0);
  }
}

// Who looks at a sum or a difference of 128 bits, and at what of it?
bool RowFinder::readWide(Instruction *Root, LimbStep &S) const {
  Instruction *High = nullptr;
  for (User *U : Root->users()) {
    auto *I = dyn_cast<Instruction>(U);
    if (!I)
      return false;
    if (isa<TruncInst>(I) && I->getType()->isIntegerTy(64)) {
      S.Lows.push_back({I, As::Low64});
      continue;
    }
    if (auto *BO = dyn_cast<BinaryOperator>(I); BO && BO->getOpcode() == Instruction::And) {
      Value *O = BO->getOperand(BO->getOperand(0) == Root ? 1 : 0);
      if (O == Root || !upperHalfZero(O))
        return false;
      S.Lows.push_back({I, isMask64(O) ? As::Low128 : As::LowAnd});
      continue;
    }
    if (I->getOperand(0) != Root)
      return false;
    const unsigned Down = shiftBy(I, Instruction::LShr), Arithmetic = shiftBy(I, Instruction::AShr);
    if (S.Op == RowOp::Mac) {
      if (Down != 64 || High)
        return false;
      High = I;
      continue;
    }
    if (Down == 64 || Down == 127)
      S.Carries.push_back({I, Down == 64 ? As::Wide : As::Bit});
    else if (Arithmetic >= 64)
      S.Carries.push_back({I, As::Mask});
    else if (auto *C = dyn_cast<ICmpInst>(I); C && C->getPredicate() == ICmpInst::ICMP_SLT && match(C->getOperand(1), PatternMatch::m_Zero()))
      S.Carries.push_back({I, As::Bit});
    else
      return false;
  }
  if (High) {
    for (User *U : High->users())
      if (auto *T = dyn_cast<TruncInst>(U); T && T->getType()->isIntegerTy(64))
        S.Carries.push_back({T, As::Carry64});
    S.Carries.push_back({High, As::Carry128});
    S.CarryKey = High;
  }
  if (S.Op == RowOp::Sub)
    S.CarryKey = Root;
  return !S.Lows.empty() || !S.Carries.empty();
}

// The two results of llvm.u{add,sub}.with.overflow
static bool halves(WithOverflowInst *W, Instruction *&Val, SmallVectorImpl<Instruction *> &Flags) {
  for (User *U : W->users()) {
    auto *E = dyn_cast<ExtractValueInst>(U);
    if (!E || E->getNumIndices() != 1)
      return false;
    if (E->getIndices()[0] == 1)
      Flags.push_back(E);
    else if (Val)
      return false;
    else
      Val = E;
  }
  return true;
}

static bool compares(const User *U, ICmpInst::Predicate Less, const Value *A, const Value *B) { // A < B, either way round
  auto *C = dyn_cast<ICmpInst>(U);
  return C && ((C->getPredicate() == Less && C->getOperand(0) == A && C->getOperand(1) == B) ||
               (C->getPredicate() == ICmpInst::getSwappedPredicate(Less) && C->getOperand(0) == B && C->getOperand(1) == A));
}

std::optional<RowFinder::Arith> RowFinder::sum(Instruction *I) const {
  Arith A;
  A.I = I;
  if (auto *W = dyn_cast<WithOverflowInst>(I)) {
    if (W->getIntrinsicID() != Intrinsic::uadd_with_overflow || !W->getLHS()->getType()->isIntegerTy(64) || !halves(W, A.Val, A.Flags))
      return std::nullopt;
    A.L = W->getLHS(), A.R = W->getRHS();
    return A;
  }
  auto *BO = binary(I, Instruction::Add, 64);
  if (!BO)
    return std::nullopt;
  A.L = BO->getOperand(0), A.R = BO->getOperand(1), A.Val = BO;
  for (User *U : BO->users())
    if (compares(U, ICmpInst::ICMP_ULT, BO, A.L) || compares(U, ICmpInst::ICMP_ULT, BO, A.R))
      A.Flags.push_back(cast<Instruction>(U));
  return A;
}

std::optional<RowFinder::Arith> RowFinder::difference(Instruction *I) const {
  Arith A;
  A.I = I;
  if (auto *W = dyn_cast<WithOverflowInst>(I)) {
    if (W->getIntrinsicID() != Intrinsic::usub_with_overflow || !W->getLHS()->getType()->isIntegerTy(64) || !halves(W, A.Val, A.Flags))
      return std::nullopt;
    A.L = W->getLHS(), A.R = W->getRHS();
    return A;
  }
  auto *BO = dyn_cast<BinaryOperator>(I);
  if (!BO || !BO->getType()->isIntegerTy(64))
    return std::nullopt;
  A.L = BO->getOperand(0), A.R = BO->getOperand(1), A.Val = BO;
  Value *Bit = nullptr; // R is zext(Bit), or L + sext(Bit) stands for L - zext(Bit)
  if (BO->getOpcode() == Instruction::Add) {
    if (isa<SExtInst>(A.L))
      std::swap(A.L, A.R);
    auto *S = dyn_cast<SExtInst>(A.R);
    if (!S || !S->getSrcTy()->isIntegerTy(1))
      return std::nullopt;
    Bit = S->getOperand(0);
  } else if (BO->getOpcode() != Instruction::Sub) {
    return std::nullopt;
  } else if (auto *Z = dyn_cast<ZExtInst>(A.R); Z && Z->getSrcTy()->isIntegerTy(1)) {
    Bit = Z->getOperand(0);
  }
  auto Add = [&](User *U) {
    if (Instruction *F = here(U); F && !is_contained(A.Flags, F))
      A.Flags.push_back(F);
  };
  for (User *U : BO->users())
    if (compares(U, ICmpInst::ICMP_ULT, A.L, BO)) // the result is above what it was taken from
      Add(U);
  Value *Ask = isa<Constant>(A.R) ? A.L : A.R;
  if (!isa<Constant>(Ask))
    for (User *U : Ask->users())
      if (compares(U, ICmpInst::ICMP_ULT, A.L, A.R))
        Add(U);
  if (Bit && !isa<Constant>(Bit)) // L < zext(Bit) is L == 0 && Bit
    for (User *U : Bit->users())
      if (auto *And = dyn_cast<BinaryOperator>(U); And && And->getOpcode() == Instruction::And && here(And)) {
        auto *Zero = dyn_cast<ICmpInst>(And->getOperand(And->getOperand(0) == Bit ? 1 : 0));
        if (Zero && here(Zero) && Zero->hasOneUse() && Zero->getPredicate() == ICmpInst::ICMP_EQ && Zero->getOperand(0) == A.L && match(Zero->getOperand(1), PatternMatch::m_Zero())) {
          Add(And);
          A.Parts.push_back(Zero);
        }
      }
  return A;
}

// The rest of a step whose product was cut into two halves: up to `Most` additions to the lower half in 64 bits, each with a carry that goes to
// the upper half.
bool RowFinder::splitCarry(LimbStep &S, unsigned Most) const {
  if (S.Lows.size() != 1 || S.Lows[0].How != As::Low64 || S.Carries.size() != 2 || S.Carries[0].How != As::Carry64)
    return false;
  Instruction *Low = here(S.Lows[0].V), *High = here(S.Carries[0].V), *Shift = here(S.Carries[1].V);
  if (!Low || !High || !Shift || !Shift->hasOneUse())
    return false;
  SmallVector<Instruction *, 4> Pending; // carries that still have to be added to the upper half
  SmallVector<Instruction *, 16> Mine{Low, High, Shift};
  SmallVector<U64Ref, 2> Terms = S.Terms;
  auto Carry = [&](Instruction *Flag) {
    auto *Z = Flag->hasOneUse() ? dyn_cast_or_null<ZExtInst>(here(*Flag->user_begin())) : nullptr;
    if (!Z || !Z->getType()->isIntegerTy(64) || !Z->hasOneUse())
      return false;
    Mine.append({Flag, Z});
    Pending.push_back(Z);
    return true;
  };
  bool Closed = false; // nobody looks at the limb
  while (!Closed && Terms.size() < Most) {
    std::optional<Arith> Next;
    for (User *U : Low->users()) {
      Instruction *I = here(U);
      auto A = I ? sum(I) : std::nullopt;
      if (A && A->Flags.size() == 1 && A->L != A->R && !is_contained(Mine, I) && only(Low, [&](User *V) { return V == A->I || V == A->Flags[0] || is_contained(Mine, V); })) {
        Next = A;
        break;
      }
    }
    if (Next) {
      auto T = matchU64(Next->L == Low ? Next->R : Next->L);
      if (!T || !Carry(Next->Flags[0]))
        return false;
      Terms.push_back(*T);
      Mine.push_back(Next->I);
      if (Next->Val) {
        Mine.push_back(Next->Val);
        Low = Next->Val;
      } else {
        Closed = true;
      }
      continue;
    }
    // x + y overflows if x > ~y, and that is what remains if nobody looks at the sum
    SmallVector<User *, 2> Rest; // without the compare that gave the carry before this one
    copy_if(Low->users(), std::back_inserter(Rest), [&](User *U) { return !is_contained(Mine, U); });
    if (Rest.size() != 1)
      break;
    using namespace PatternMatch;
    Instruction *Test = here(Rest[0]), *Not = nullptr;
    Value *Other = nullptr;
    if (Test && match(Test, m_Not(m_Specific(Low))) && Test->hasOneUse()) {
      Not = Test;
      Test = here(*Not->user_begin());
      if (auto *C = dyn_cast_or_null<ICmpInst>(Test); C && compares(C, ICmpInst::ICMP_ULT, Not, C->getOperand(C->getOperand(0) == Not ? 1 : 0)))
        Other = C->getOperand(C->getOperand(0) == Not ? 1 : 0);
    } else if (auto *C = dyn_cast_or_null<ICmpInst>(Test)) {
      Value *N = C->getOperand(C->getOperand(0) == Low ? 1 : 0);
      if (compares(C, ICmpInst::ICMP_ULT, N, Low)) {
        if (auto *K = dyn_cast<ConstantInt>(N))
          Other = ConstantInt::get(N->getType(), ~K->getValue());
        else if (match(N, m_Not(m_Value(Other))))
          Not = here(N);
      }
    }
    auto T = Other ? matchU64(Other) : std::nullopt;
    if (!T || !Carry(Test))
      break;
    if (Not && Not->hasOneUse())
      Mine.push_back(Not);
    Terms.push_back(*T);
    Closed = true;
  }
  if (Pending.empty())
    return false;
  while (!Pending.empty()) {
    auto *Add = High->hasOneUse() ? binary(*High->user_begin(), Instruction::Add, 64) : nullptr;
    if (!Add)
      return false;
    Value *O = Add->getOperand(Add->getOperand(0) == High ? 1 : 0);
    if (auto *It = find(Pending, O); It != Pending.end()) {
      Pending.erase(It);
    } else {
      auto *Two = binary(O, Instruction::Add, 64);
      if (!Two || !Two->hasOneUse() || Pending.size() != 2 || !is_contained(Pending, Two->getOperand(0)) || !is_contained(Pending, Two->getOperand(1)) ||
          Two->getOperand(0) == Two->getOperand(1))
        return false;
      Mine.push_back(Two);
      Pending.clear();
    }
    Mine.push_back(Add);
    High = Add;
  }
  S.Terms = Terms;
  S.Body.insert(Mine.begin(), Mine.end());
  S.Lows.clear();
  if (!Closed && !only(Low, [&](User *U) { return S.has(U); }))
    S.Lows.push_back({Low, As::Low64});
  S.Carries.assign({Output{High, As::Carry64}});
  S.CarryKey = High;
  S.Split = true;
  return true;
}

// a * m, and what is added to it
std::optional<LimbStep> RowFinder::product(BinaryOperator *Mul) const {
  auto X = matchU64(Mul->getOperand(0)), Y = matchU64(Mul->getOperand(1));
  if (!X || !Y || (X->IsConst && Y->IsConst))
    return std::nullopt;
  LimbStep S;
  S.X = *X, S.Y = *Y;
  S.Body.insert(Mul);
  Instruction *Root = Mul;
  while (S.Terms.size() < 2 && Root->hasOneUse()) {
    auto *Add = binary(*Root->user_begin(), Instruction::Add, 128);
    if (!Add)
      break;
    Value *O = Add->getOperand(Add->getOperand(0) == Root ? 1 : 0);
    if (auto T = matchU64(O)) {
      S.Terms.push_back(*T);
    } else {
      auto *Two = binary(O, Instruction::Add, 128);
      auto L = Two && Two->hasOneUse() ? matchU64(Two->getOperand(0)) : std::nullopt, R = L ? matchU64(Two->getOperand(1)) : std::nullopt;
      if (!R || !S.Terms.empty())
        break;
      S.Terms.append({*L, *R});
      S.Body.insert(Two);
    }
    S.Body.insert(Add);
    Root = Add;
  }
  if (!readWide(Root, S))
    return std::nullopt;
  if (S.Terms.size() < 2)
    for (unsigned Most = 2; Most > S.Terms.size(); --Most) { // the second addition may already belong to the next row
      LimbStep T = S;
      if (splitCarry(T, Most)) {
        S = std::move(T);
        break;
      }
    }
  for (const U64Ref *R : {&S.X, &S.Y})
    wrap(S, R->Names);
  for (const U64Ref &R : S.Terms)
    wrap(S, R.Names);
  return S;
}

// The sum that ends at Top, with up to `Most` additions and subtractions in it
void RowFinder::flatten(Instruction *Top, unsigned Most, SmallVectorImpl<Leaf> &Leaves, SmallVectorImpl<Instruction *> &Nodes) const {
  SmallVector<Leaf, 8> Open{{Top, false}};
  for (size_t I = 0; I < Open.size(); ++I) {
    const Leaf X = Open[I];
    auto *BO = dyn_cast_or_null<BinaryOperator>(here(X.V));
    if (BO && Nodes.size() < Most && (BO == Top || BO->hasOneUse()) && (BO->getOpcode() == Instruction::Add || BO->getOpcode() == Instruction::Sub)) {
      Nodes.push_back(BO);
      Open.push_back({BO->getOperand(0), X.Neg});
      Open.push_back({BO->getOperand(1), X.Neg != (BO->getOpcode() == Instruction::Sub)});
    } else {
      Leaves.push_back(X);
    }
  }
}

// x - y - borrow, in any order and with any of them missing
bool RowFinder::fromLeaves(ArrayRef<Leaf> Leaves, unsigned Width, LimbStep &S) const {
  LLVMContext &Ctx = BB.getContext();
  APInt K(Width, 0);
  std::optional<U64Ref> X, Y;
  for (const Leaf &L : Leaves) {
    if (auto *C = dyn_cast<ConstantInt>(L.V)) {
      K = L.Neg ? K - C->getValue() : K + C->getValue();
      continue;
    }
    if (auto B = borrowOf(L.V); B && !S.In && (L.Neg ? B->How == As::Bit : B->How == As::Mask)) {
      S.In = L.V, S.InHow = B->How, S.InKey = B->Known ? B->Key : nullptr;
      continue;
    }
    auto U = matchU64(L.V);
    std::optional<U64Ref> &To = L.Neg ? Y : X;
    if (!U || To)
      return false;
    To = U;
  }
  if (!K.isZero()) {
    if (!X && K.getActiveBits() <= 64)
      X = constantRef(Ctx, K.getZExtValue());
    else if (!Y && (-K).getActiveBits() <= 64)
      Y = constantRef(Ctx, (-K).getZExtValue());
    else
      return false;
  }
  if (!Y && !S.In)
    return false;
  S.X = X ? *X : constantRef(Ctx, 0);
  S.Y = Y ? *Y : constantRef(Ctx, 0);
  return true;
}

std::optional<LimbStep> RowFinder::wideDifference(Instruction *Top) const {
  for (unsigned Most = 4; Most; --Most) {
    SmallVector<Leaf, 8> Leaves;
    SmallVector<Instruction *, 4> Nodes;
    flatten(Top, Most, Leaves, Nodes);
    LimbStep S;
    S.Op = RowOp::Sub;
    if (Nodes.size() < Most || !fromLeaves(Leaves, 128, S))
      continue;
    S.Body.insert(Nodes.begin(), Nodes.end());
    if (!readWide(Top, S))
      return std::nullopt;
    return S;
  }
  return std::nullopt;
}

// The last limb of a subtraction whose borrow nobody asks for: LLVM has made 64 bits of it.
std::optional<LimbStep> RowFinder::lastDifference(Instruction *Top) const {
  for (unsigned Most = 4; Most; --Most) {
    SmallVector<Leaf, 8> Leaves;
    SmallVector<Instruction *, 4> Nodes;
    flatten(Top, Most, Leaves, Nodes);
    LimbStep S;
    S.Op = RowOp::Sub;
    if (Nodes.size() < Most || !fromLeaves(Leaves, 64, S) || !S.InKey)
      continue;
    S.Body.insert(Nodes.begin(), Nodes.end());
    S.Lows.push_back({Top, As::Low64});
    return S;
  }
  return std::nullopt;
}

std::optional<LimbStep> RowFinder::splitDifference(Instruction *I) const {
  auto One = difference(I);
  if (!One || One->Flags.size() != 1)
    return std::nullopt;
  LimbStep S;
  S.Op = RowOp::Sub;
  S.Split = true;
  S.Body.insert(One->I);
  S.Body.insert(One->Parts.begin(), One->Parts.end());
  if (One->Val)
    S.Body.insert(One->Val);
  Instruction *Flag = One->Flags[0], *Val = One->Val;
  S.Body.insert(Flag);
  auto First = borrowOf(One->R);
  std::optional<Arith> Two;
  std::optional<Borrow> Second;
  if (Val)
    for (User *U : Val->users()) {
      Instruction *J = here(U);
      auto A = J ? difference(J) : std::nullopt;
      if (!A || A->L != Val || A->R == Val || A->Flags.size() != 1)
        continue;
      auto B = borrowOf(A->R);
      if (!(First && First->Known) && !(B && B->Known))
        continue; // the next subtraction has nothing to do with this one
      if (only(Val, [&](User *V) { return V == A->I || V == A->Flags[0] || V == Flag || is_contained(A->Parts, V); })) {
        Two = A, Second = B;
        break;
      }
    }
  auto Limb = matchU64(One->L);
  if (!Limb)
    return std::nullopt;
  S.X = *Limb;
  Value *Other = One->R;
  if (Two && First && First->Known) {
    S.In = One->R, S.InHow = First->How, S.InKey = First->Key, Other = Two->R;
  } else if (Two) {
    S.In = Two->R, S.InHow = Second->How, S.InKey = Second->Key;
  } else if (First && (First->Known || First->How == As::Mask)) {
    S.In = One->R, S.InHow = First->How, S.InKey = First->Known ? First->Key : nullptr, Other = nullptr;
  }
  auto Y = Other ? matchU64(Other) : std::optional(constantRef(BB.getContext(), 0));
  if (!Y)
    return std::nullopt;
  S.Y = *Y;
  Instruction *Out = Flag;
  S.Native = isa<WithOverflowInst>(One->I) && (!Two || isa<WithOverflowInst>(Two->I));
  if (Two) {
    Instruction *F1 = Flag, *F2 = Two->Flags[0];
    S.Body.insert(Two->I);
    S.Body.insert(Two->Parts.begin(), Two->Parts.end());
    if (Two->Val)
      S.Body.insert(Two->Val);
    S.Body.insert(F2);
    Val = Two->Val;
    if (!F1->hasOneUse() || !F2->hasOneUse())
      return std::nullopt;
    Instruction *Z1 = here(*F1->user_begin()), *Z2 = here(*F2->user_begin());
    if (Z1 && Z1 == Z2) { // one bit out of two
      using namespace PatternMatch;
      if (!match(Z1, m_c_Or(m_Specific(F1), m_Specific(F2))) && !match(Z1, m_c_LogicalOr(m_Specific(F1), m_Specific(F2))))
        return std::nullopt;
      Out = Z1;
    } else {
      S.Native = false;
      if (!isa_and_nonnull<ZExtInst>(Z1) || !isa_and_nonnull<ZExtInst>(Z2) || !Z1->hasOneUse() || !Z2->hasOneUse() || *Z1->user_begin() != *Z2->user_begin())
        return std::nullopt;
      auto *Both = dyn_cast_or_null<BinaryOperator>(here(*Z1->user_begin()));
      if (!Both || (Both->getOpcode() != Instruction::Add && Both->getOpcode() != Instruction::Or))
        return std::nullopt;
      S.Body.insert(Z1);
      S.Body.insert(Z2);
      Out = Both;
    }
    S.Body.insert(Out);
  }
  if (Val && !only(Val, [&](User *U) { return S.has(U); }))
    S.Lows.push_back({Val, As::Low64});
  S.Carries.push_back({Out, As::Bit});
  S.CarryKey = Out;
  return S;
}

void RowFinder::collect() {
  auto Top = [&](Instruction *I, unsigned W) { // not in the middle of a sum
    auto *U = I->hasOneUse() ? here(*I->user_begin()) : nullptr;
    return !U || !U->getType()->isIntegerTy(W) || (U->getOpcode() != Instruction::Add && U->getOpcode() != Instruction::Sub);
  };
  for (Instruction &I : BB) {
    if (Taken.contains(&I))
      continue;
    std::optional<LimbStep> S;
    const unsigned Op = I.getOpcode();
    if (I.getType()->isIntegerTy(128)) {
      if (Op == Instruction::Mul)
        S = product(cast<BinaryOperator>(&I));
      else if ((Op == Instruction::Add || Op == Instruction::Sub) && Top(&I, 128))
        S = wideDifference(&I);
    } else if (isa<WithOverflowInst>(&I) || (I.getType()->isIntegerTy(64) && (Op == Instruction::Add || Op == Instruction::Sub))) {
      S = splitDifference(&I);
      if (!S && !isa<WithOverflowInst>(&I) && Top(&I, 64))
        S = lastDifference(&I);
    }
    if (!S)
      continue;
    if (S->Op == RowOp::Sub) {
      wrap(*S, S->X.Names);
      wrap(*S, S->Y.Names);
      wrapBorrow(*S);
      if (S->CarryKey)
        (S->Split ? Bits : Differences).insert(S->CarryKey);
    }
    Taken.insert(S->Body.begin(), S->Body.end());
    Steps.push_back(std::move(*S));
  }
}

// -- Memory behind a row ----------------------------------------------------------------------------------------------

// Canonicalize a pointer (address space 0) into Root + Index * Scale + Offset,
// handling both pure constant offsets and un-CSE'd single-index GEPs with `(idx + C)` (common in Clang).
std::optional<LinearPtr> linearPtrOf(Value *Ptr, const DataLayout &DL) {
  if (!Ptr || !Ptr->getType()->isPointerTy() || Ptr->getType()->getPointerAddressSpace() != 0)
    return std::nullopt;
  APInt Off(64, 0);
  Value *Base = Ptr->stripAndAccumulateConstantOffsets(DL, Off, /*AllowNonInbounds=*/true);
  if (!Base)
    return std::nullopt;
  int64_t ConstOff = Off.getSExtValue();
  if (auto *GEP = dyn_cast<GetElementPtrInst>(Base); GEP && GEP->getNumIndices() == 1) {
    Type *ElemTy = GEP->getSourceElementType();
    if (ElemTy->isSized()) {
      const TypeSize TS = DL.getTypeAllocSize(ElemTy);
      if (!TS.isScalable()) {
        const int64_t Scale = int64_t(TS.getFixedValue());
        Value *Idx = GEP->getOperand(1);
        // Peel optional `add idx, C` or `or disjoint idx, C` into ConstOff += C * Scale (UBSan overflow-safe).
        auto *BO = dyn_cast<BinaryOperator>(Idx);
        const bool IsAddLike =
            BO && (BO->getOpcode() == Instruction::Add ||
                   (BO->getOpcode() == Instruction::Or && isa<PossiblyDisjointInst>(BO) &&
                    cast<PossiblyDisjointInst>(BO)->isDisjoint()));
        if (IsAddLike && Scale > 0 && Scale <= 4096) {
          auto PeelConst = [&](Value *MaybeC, Value *Other) {
            if (auto *CI = dyn_cast<ConstantInt>(MaybeC); CI && CI->getBitWidth() <= 64) {
              const int64_t C = CI->getSExtValue();
              if (C >= -1048576 && C <= 1048576) {
                const int64_t Delta = C * Scale;
                if ((Delta >= 0 && ConstOff <= INT64_MAX - Delta) || (Delta < 0 && ConstOff >= INT64_MIN - Delta)) {
                  ConstOff += Delta;
                  Idx = Other;
                  return true;
                }
              }
            }
            return false;
          };
          if (!PeelConst(BO->getOperand(1), BO->getOperand(0)))
            PeelConst(BO->getOperand(0), BO->getOperand(1));
        }
        APInt BaseOff(64, 0);
        Value *Root = GEP->getPointerOperand()->stripAndAccumulateConstantOffsets(DL, BaseOff, /*AllowNonInbounds=*/true);
        if (Root) {
          const int64_t BO = BaseOff.getSExtValue();
          if ((BO >= 0 && ConstOff <= INT64_MAX - BO) || (BO < 0 && ConstOff >= INT64_MIN - BO)) {
            ConstOff += BO;
            return LinearPtr{Root, Idx, Scale, ConstOff};
          }
        }
      }
    }
  }
  return LinearPtr{Base, nullptr, 0, ConstOff};
}

// Check if a set of N values are simple 64-bit loads from contiguous [Base + Off0 + 8*k].
ContigAccess detectContiguousLoads(ArrayRef<Value *> Vals, BasicBlock *BB, const DataLayout &DL) {
  ContigAccess R;
  if (Vals.empty())
    return R;
  LinearPtr Key0;
  for (unsigned K = 0; K < Vals.size(); ++K) {
    auto *LI = dyn_cast_or_null<LoadInst>(Vals[K]);
    if (!LI || !LI->isSimple() || !LI->getType()->isIntegerTy(64))
      return {};
    if (BB && LI->getParent() != BB)
      return {};
    auto LP = linearPtrOf(LI->getPointerOperand(), DL);
    if (!LP)
      return {};
    if (K == 0) {
      Key0 = *LP;
      R.Base = LI->getPointerOperand();
    } else {
      if (!LP->sameBase(Key0))
        return {};
      const int64_t Delta = int64_t(K) * 8;
      if (Key0.Offset > INT64_MAX - Delta || LP->Offset != Key0.Offset + Delta)
        return {};
    }
    R.Insts.push_back(LI);
  }
  R.BaseKey = Key0;
  R.Valid = true;
  return R;
}

// Is every limb of the result stored, and nothing else done with it, to contiguous [RootY + Off0 + 8*k]?
ContigAccess detectContiguousStores(const LimbRow &Row, const DataLayout &DL) {
  ContigAccess R;
  LinearPtr Key0;
  for (unsigned K = 0; K < Row.width(); ++K) {
    const LimbStep &S = Row.Limbs[K].S;
    if (S.Lows.size() != 1 || S.Lows[0].How != As::Low64)
      return {};
    StoreInst *SI = nullptr;
    for (User *U : S.Lows[0].V->users()) {
      if (Row.Inside.count(cast<Instruction>(U)))
        continue;
      if (SI || !isa<StoreInst>(U))
        return {};
      SI = cast<StoreInst>(U);
    }
    if (!SI || !SI->isSimple() || SI->getParent() != Row.BB || SI->getValueOperand() != S.Lows[0].V)
      return {};
    auto LP = linearPtrOf(SI->getPointerOperand(), DL);
    if (!LP)
      return {};
    if (K == 0) {
      Key0 = *LP;
      R.Base = SI->getPointerOperand();
    } else {
      if (!LP->sameBase(Key0))
        return {};
      const int64_t Delta = int64_t(K) * 8;
      if (Key0.Offset > INT64_MAX - Delta || LP->Offset != Key0.Offset + Delta)
        return {};
    }
    R.Insts.push_back(SI);
  }
  R.BaseKey = Key0;
  R.Valid = true;
  return R;
}

bool isHarmlessIntrinsic(const Instruction &I) {
  if (auto *II = dyn_cast<IntrinsicInst>(&I)) {
    switch (II->getIntrinsicID()) {
    case Intrinsic::assume:
    case Intrinsic::lifetime_start:
    case Intrinsic::lifetime_end:
    case Intrinsic::experimental_noalias_scope_decl:
    case Intrinsic::donothing:
    case Intrinsic::dbg_declare:
    case Intrinsic::dbg_value:
      return true;
    default:
      return II->doesNotAccessMemory() && II->willReturn() && II->doesNotThrow() && !II->isConvergent();
    }
  }
  return false;
}

DenseMap<const Instruction *, unsigned> indexBlock(BasicBlock &BB) {
  DenseMap<const Instruction *, unsigned> Ord;
  unsigned Idx = 0;
  for (const Instruction &I : BB)
    Ord[&I] = Idx++;
  return Ord;
}

bool mayChange(const Instruction &I, const LoadInst *LI, AAResults *AA) {
  return I.mayWriteToMemory() && (!AA || isModSet(AA->getModRefInfo(&I, MemoryLocation::get(LI))));
}

// Does the memory behind LI still hold what LI has read when the program gets to At? A load of the same block: nothing in between writes there. A load of
// another block may be much older, and stores behind At count as well if there is a loop around: nothing in the function may write there.
bool stillThere(const LoadInst *LI, const Instruction *At, AAResults *AA) {
  if (LI->getParent() == At->getParent()) {
    if (!LI->comesBefore(At))
      return true; // it will be moved in front of At, and `scheduleRow` has looked at that
    return none_of(make_range(std::next(LI->getIterator()), At->getIterator()), [&](const Instruction &I) { return mayChange(I, LI, AA); });
  }
  return none_of(instructions(*const_cast<Function *>(At->getFunction())), [&](const Instruction &I) { return mayChange(I, LI, AA); });
}

// What is known about the memory of a row, and from where to where it reaches in its block
void RowFinder::analyze(LimbRow &Row) const {
  for (const RowLimb &L : Row.Limbs) {
    Row.Made.insert(L.S.Body.begin(), L.S.Body.end());
    for (const Output &O : L.S.Lows)
      if (O.How != As::LowAnd)
        Row.Made.insert(O.V);
    for (const Output &O : L.S.Carries)
      Row.Made.insert(O.V);
    Row.Inside.insert(L.S.Wrap.begin(), L.S.Wrap.end());
  }
  Row.Inside.insert(Row.Made.begin(), Row.Made.end());

  SmallVector<Value *, kMaxLimbs> Src, Acc;
  for (const RowLimb &L : Row.Limbs) {
    Src.push_back(Row.Op == RowOp::Mac ? L.A.Narrow : L.B.Narrow);
    Acc.push_back(L.B.Narrow);
  }
  if (Row.Op == RowOp::Mac && !Row.CarryIn.isZero() && !Row.Limbs[0].B.isZero()) { // which of the two is the accumulator?
    SmallVector<Value *, kMaxLimbs> Other = Acc;
    Other[0] = Row.CarryIn.Narrow;
    if (!detectContiguousLoads(Acc, &BB, DL).Valid && detectContiguousLoads(Other, &BB, DL).Valid) {
      std::swap(Row.Limbs[0].B, Row.CarryIn);
      Acc = Other;
    }
  }
  Row.Source = detectContiguousLoads(Src, &BB, DL);
  if (!Row.Source.Valid)
    Row.Source = detectContiguousLoads(Src, /*BB=*/nullptr, DL); // some of them stand in an earlier block

  auto Ord = indexBlock(BB);
  auto Note = [&](Instruction *I) {
    if (I->getParent() != &BB)
      return;
    if (!Row.First || Ord.lookup(I) < Ord.lookup(Row.First))
      Row.First = I;
    if (!Row.Last || Ord.lookup(I) > Ord.lookup(Row.Last))
      Row.Last = I;
  };
  for (Instruction *I : Row.Made)
    Note(I);
  if (Row.Op != RowOp::Mac)
    return;

  Row.ContigAcc = detectContiguousLoads(Acc, &BB, DL);
  Row.ContigStores = detectContiguousStores(Row, DL);
  if (!Row.Source.Valid || !Row.ContigAcc.Valid || !Row.ContigStores.Valid || !Row.ContigAcc.BaseKey.sameBase(Row.ContigStores.BaseKey) ||
      Row.ContigAcc.BaseKey.Offset != Row.ContigStores.BaseKey.Offset)
    return;
  // In place: acc[] is loaded for this row alone, and nothing else touches memory from the first load to the last store.
  SmallPtrSet<const Instruction *, 32> Mine(Row.ContigStores.Insts.begin(), Row.ContigStores.Insts.end());
  Mine.insert(Row.ContigAcc.Insts.begin(), Row.ContigAcc.Insts.end());
  Mine.insert(Row.Source.Insts.begin(), Row.Source.Insts.end());
  for (const RowLimb &L : Row.Limbs)
    for (const U64Ref *R : {&L.A, &L.B})
      for (Value *V : R->Names)
        if (Instruction *I = here(V))
          Mine.insert(I);
  Instruction *First = Row.First, *Last = Row.Last;
  for (ArrayRef<Instruction *> Some : {ArrayRef<Instruction *>(Row.ContigStores.Insts), ArrayRef<Instruction *>(Row.ContigAcc.Insts), ArrayRef<Instruction *>(Row.Source.Insts)})
    for (Instruction *I : Some)
      Note(I);
  auto Clean = [&] {
    for (Instruction *LI : Row.ContigAcc.Insts)
      for (User *U : LI->users())
        if (auto *UI = cast<Instruction>(U); !Row.Inside.count(UI) && !(Mine.count(UI) && isa<ZExtInst>(UI) && only(UI, [&](User *V) { return Row.Inside.count(cast<Instruction>(V)); })))
          return false;
    for (const Instruction &I : make_range(Row.First->getIterator(), std::next(Row.Last->getIterator()))) {
      if (Mine.count(&I) || Row.Inside.count(&I) || isHarmlessIntrinsic(I))
        continue;
      if (I.mayWriteToMemory() || I.mayThrow() || !I.willReturn() || isa<CallBase>(&I))
        return false;
      if (auto *LI = dyn_cast<LoadInst>(&I); LI && !LI->isSimple())
        return false;
    }
    return true;
  };
  Row.IsMemoryRow = Clean();
  if (!Row.IsMemoryRow)
    Row.First = First, Row.Last = Last;
}

// How a chain is cut into rows. limbs_unrolled.py: `chunks`
SmallVector<unsigned, 8> chunks(unsigned Total) {
  SmallVector<unsigned, 8> Out;
  while (Total > kMaxLimbs) {
    const unsigned W = Total <= 12 ? 6 : 8;
    Out.push_back(W);
    Total -= W;
  }
  if (Total >= kMinLimbs)
    Out.push_back(Total);
  return Out;
}

SmallVector<LimbRow, 8> RowFinder::run(unsigned OnlyWidth) {
  collect();
  DenseMap<Value *, unsigned> MadeBy;
  for (unsigned I = 0; I < Steps.size(); ++I)
    if (Steps[I].CarryKey)
      MadeBy[Steps[I].CarryKey] = I;
  // The step that takes the carry, if nobody else does
  SmallVector<int, 64> Next(Steps.size(), -1);
  for (unsigned T = 0; T < Steps.size(); ++T) {
    const LimbStep &To = Steps[T];
    SmallVector<Value *, 2> Keys;
    if (To.Op == RowOp::Sub && To.InKey)
      Keys.push_back(To.InKey);
    for (const U64Ref &R : To.Terms)
      Keys.push_back(R.Key);
    for (Value *Key : Keys) {
      auto It = MadeBy.find(Key);
      if (It == MadeBy.end() || It->second == T || Steps[It->second].Op != To.Op)
        continue;
      if (all_of(Steps[It->second].Carries, [&](const Output &O) { return To.has(O.V) || only(O.V, [&](User *U) { return To.has(U); }); }))
        Next[It->second] = int(T);
    }
  }

  // LLVM may multiply the limbs in any order. So a step has its turn after every step whose carry it takes, and what is
  // left over by then starts a row
  SmallVector<unsigned, 64> Before(Steps.size(), 0), Order;
  for (int T : Next)
    if (T >= 0)
      ++Before[T];
  std::set<unsigned> Ready;
  for (unsigned T = 0; T < Steps.size(); ++T)
    if (!Before[T])
      Ready.insert(T);
  while (!Ready.empty()) {
    const unsigned T = *Ready.begin();
    Ready.erase(Ready.begin());
    Order.push_back(T);
    if (Next[T] >= 0 && !--Before[Next[T]])
      Ready.insert(unsigned(Next[T]));
  }

  SmallVector<LimbRow, 8> Out;
  SmallVector<bool, 64> Used(Steps.size(), false);
  for (unsigned Head : Order) {
    if (Used[Head])
      continue;
    auto Follow = [&](Value *Mult) {
      SmallVector<unsigned, kMaxChain> Chain{Head};
      for (int T = Next[Head]; T >= 0 && !Used[T] && Chain.size() < kMaxChain; T = Next[T]) {
        if (Mult && Steps[T].X.Key != Mult && Steps[T].Y.Key != Mult)
          break;
        Chain.push_back(unsigned(T));
      }
      return Chain;
    };
    const LimbStep &H = Steps[Head];
    Value *Mult = nullptr;
    SmallVector<unsigned, kMaxChain> Chain;
    if (H.Op == RowOp::Sub) {
      Chain = Follow(nullptr);
    } else {
      auto A = Follow(H.Y.Key), B = Follow(H.X.Key);
      Mult = B.size() > A.size() ? H.X.Key : H.Y.Key;
      Chain = B.size() > A.size() ? B : A;
    }
    if (Chain.size() < kMinLimbs)
      continue;
    for (unsigned I : Chain)
      Used[I] = true;

    unsigned Pos = 0;
    for (unsigned W : chunks(Chain.size())) {
      const unsigned Start = Pos;
      Pos += W;
      if (OnlyWidth && W != OnlyWidth)
        continue;
      LimbRow Row;
      Row.BB = &BB;
      Row.Op = H.Op;
      Row.CarryIn = constantRef(BB.getContext(), 0);
      bool Added = false; // is anything added to the products?
      for (unsigned K = 0; K < W; ++K) {
        LimbStep &S = Steps[Chain[Start + K]];
        RowLimb L;
        if (Row.Op == RowOp::Sub) {
          L.A = S.X, L.B = S.Y;
          if (K == 0)
            Row.BorrowIn = S.In, Row.BorrowHow = S.InHow;
        } else {
          const bool Swap = S.X.Key == Mult && S.Y.Key != Mult;
          L.A = Swap ? S.Y : S.X;
          if (K == 0)
            Row.Mult = Swap ? S.X : S.Y;
          U64Ref In = constantRef(BB.getContext(), 0), Acc = In;
          SmallVector<U64Ref, 2> Rest = S.Terms;
          if (Start + K > 0) {
            Value *Key = Steps[Chain[Start + K - 1]].CarryKey;
            auto *It = find_if(Rest, [&](const U64Ref &R) { return R.Key == Key; });
            if (It != Rest.end()) {
              In = *It;
              Rest.erase(It);
            }
          } else if (Rest.size() == 2) {
            In = Rest.pop_back_val();
          }
          if (!Rest.empty())
            Acc = Rest[0];
          if (K == 0)
            Row.CarryIn = In;
          Added |= !Acc.isZero() || (K == 0 && !In.isZero());
          L.B = Acc;
        }
        L.S = S;
        Row.Limbs.push_back(std::move(L));
      }
      if (Row.Op == RowOp::Mac && !Added)
        continue; // one carry chain is enough, and LLVM makes that by itself
      analyze(Row);
      // Whatever is computed on the way to the results may not be needed by anybody else
      SmallPtrSet<const Value *, 16> Results;
      for (const RowLimb &L : Row.Limbs)
        for (const Output &O : L.S.Lows)
          Results.insert(O.V);
      for (const Output &O : Row.Limbs.back().S.Carries)
        Results.insert(O.V);
      if (all_of(Row.Made, [&](Instruction *I) { return Results.contains(I) || only(I, [&](User *U) { return Row.Inside.count(cast<Instruction>(U)) || Results.contains(U); }); }))
        Out.push_back(std::move(Row));
    }
  }
  return Out;
}

// -- Concrete self-check (defense-in-depth before any IR rewrite) -----------------------------------------------------

using Environment = DenseMap<const Value *, APInt>;

// What an instruction of a row gives for the inputs in Env. Nothing if it depends on anything else
std::optional<APInt> evalConcrete(const Value *V, Environment &Env, unsigned Depth = 0) {
  if (auto It = Env.find(V); It != Env.end())
    return It->second;
  if (auto *C = dyn_cast<ConstantInt>(V))
    return C->getValue();
  auto *I = dyn_cast<Instruction>(V);
  if (!I || Depth > 24)
    return std::nullopt;
  auto At = [&](unsigned K) { return evalConcrete(I->getOperand(K), Env, Depth + 1); };
  auto Keep = [&](APInt R) {
    Env.insert({V, R});
    return std::optional(std::move(R));
  };
  if (auto *E = dyn_cast<ExtractValueInst>(I)) {
    auto *W = dyn_cast<WithOverflowInst>(E->getAggregateOperand());
    if (!W || E->getNumIndices() != 1 || W->isSigned())
      return std::nullopt;
    auto L = evalConcrete(W->getLHS(), Env, Depth + 1), R = evalConcrete(W->getRHS(), Env, Depth + 1);
    if (!L || !R || (W->getBinaryOp() != Instruction::Add && W->getBinaryOp() != Instruction::Sub))
      return std::nullopt;
    bool Over = false;
    APInt Val = W->getBinaryOp() == Instruction::Add ? L->uadd_ov(*R, Over) : L->usub_ov(*R, Over);
    return Keep(E->getIndices()[0] == 0 ? Val : APInt(1, Over));
  }
  if (!I->getType()->isIntegerTy())
    return std::nullopt;
  if (isa<ZExtInst>(I) || isa<SExtInst>(I) || isa<TruncInst>(I)) {
    auto X = At(0);
    if (!X)
      return std::nullopt;
    const unsigned W = I->getType()->getIntegerBitWidth();
    return Keep(isa<ZExtInst>(I) ? X->zext(W) : isa<SExtInst>(I) ? X->sext(W) : X->trunc(W));
  }
  if (!isa<BinaryOperator>(I) && !isa<ICmpInst>(I) && !isa<SelectInst>(I))
    return std::nullopt;
  auto L = At(0), R = At(1);
  if (!L || !R)
    return std::nullopt;
  if (isa<SelectInst>(I)) {
    auto Else = At(2);
    return Else && L->getBitWidth() == 1 ? Keep(L->isOne() ? *R : *Else) : std::nullopt;
  }
  if (auto *C = dyn_cast<ICmpInst>(I))
    return Keep(APInt(1, ICmpInst::compare(*L, *R, C->getPredicate())));
  switch (I->getOpcode()) {
  case Instruction::Add: return Keep(*L + *R);
  case Instruction::Sub: return Keep(*L - *R);
  case Instruction::Mul: return Keep(*L * *R);
  case Instruction::And: return Keep(*L & *R);
  case Instruction::Or: return Keep(*L | *R);
  case Instruction::Xor: return Keep(*L ^ *R);
  case Instruction::LShr: return R->ult(L->getBitWidth()) ? Keep(L->lshr(*R)) : std::nullopt;
  case Instruction::AShr: return R->ult(L->getBitWidth()) ? Keep(L->ashr(*R)) : std::nullopt;
  default: return std::nullopt;
  }
}

// How an output of `How` and this width writes down the limb or carry X. A borrow is 0 or 1 here
APInt written(As How, uint64_t X, unsigned W) {
  switch (How) {
  case As::Mask: return X ? APInt::getAllOnes(W) : APInt(W, 0);
  case As::Wide: return X ? APInt(W, UINT64_MAX) : APInt(W, 0);
  case As::Bit: return APInt(W, X & 1);
  default: return APInt(W, X);
  }
}

bool verifyRowConcrete(const LimbRow &Row) {
  const unsigned N = Row.width();
  if (!supportedWidth(N))
    return false;
  static const uint64_t Edges[] = {0ULL, 1ULL, 2ULL, 0x7fffffffffffffffULL, 0x8000000000000000ULL,
                                   0xfffffffffffffffeULL, 0xffffffffffffffffULL};
  std::mt19937_64 Rng(20261223ULL ^ (uint64_t(N) * 0x9e3779b97f4a7c15ULL));
  using Limbs = std::array<uint64_t, kMaxLimbs>;

  auto Trial = [&](uint64_t M, uint64_t In, const Limbs &AVals, const Limbs &BVals) -> bool {
    Environment Env;
    auto Bind = [&](const U64Ref &U, uint64_t X) {
      if (U.IsConst)
        return U.ConstVal;
      for (const Value *V : U.Names) // the same value may stand in more than one place (a square), and then it has one number
        if (auto It = Env.find(V); It != Env.end())
          X = It->second.extractBitsAsZExtValue(64, 0);
      for (const Value *V : U.Names)
        Env.insert({V, APInt(V->getType()->getIntegerBitWidth(), X)});
      return X;
    };
    Limbs A{}, B{};
    uint64_t C = 0;
    if (Row.Op == RowOp::Mac) {
      M = Bind(Row.Mult, M);
      C = Bind(Row.CarryIn, In);
    } else if (Row.BorrowIn) {
      C = In & 1;
      if (auto *K = dyn_cast<ConstantInt>(Row.BorrowIn))
        C = !K->isZero();
      else
        Env.insert({Row.BorrowIn, written(Row.BorrowHow, C, Row.BorrowIn->getType()->getIntegerBitWidth())});
    }
    for (unsigned K = 0; K < N; ++K) {
      A[K] = Bind(Row.Limbs[K].A, AVals[K]);
      B[K] = Bind(Row.Limbs[K].B, BVals[K]);
    }
    for (unsigned K = 0; K < N; ++K) {
      const APInt Full = Row.Op == RowOp::Mac ? APInt(128, A[K]) * APInt(128, M) + APInt(128, B[K]) + APInt(128, C) : APInt(128, A[K]) - APInt(128, B[K]) - APInt(128, C);
      const uint64_t Low = Full.trunc(64).getZExtValue(), High = Full.lshr(64).getZExtValue();
      C = Row.Op == RowOp::Mac ? High : High & 1;
      for (const auto &Some : {ArrayRef<Output>(Row.Limbs[K].S.Lows), ArrayRef<Output>(Row.Limbs[K].S.Carries)})
        for (const Output &O : Some) {
          if (O.How == As::LowAnd)
            continue; // `upperHalfZero` has seen that only the limb is looked at, which is checked below
          auto Got = evalConcrete(O.V, Env);
          const bool IsLow = O.How == As::Low64 || O.How == As::Low128;
          if (!Got || *Got != written(O.How, IsLow ? Low : C, Got->getBitWidth()))
            return false;
        }
      for (const Output &O : Row.Limbs[K].S.Lows)
        if (O.How == As::LowAnd) {
          auto *BO = cast<BinaryOperator>(O.V);
          auto Got = evalConcrete(BO->getOperand(Row.Made.contains(dyn_cast<Instruction>(BO->getOperand(0))) ? 0 : 1), Env);
          if (!Got || Got->getBitWidth() != 128 || Got->trunc(64) != APInt(64, Low))
            return false;
        }
    }
    return true;
  };

  for (uint64_t E : Edges) {
    Limbs A{}, B{};
    A.fill(E), B.fill(E);
    if (!Trial(E, E, A, B) || !Trial(E, 1, A, Limbs{}) || !Trial(E, 1, Limbs{}, B))
      return false;
  }
  {
    Limbs A{}, B{};
    for (unsigned K = 0; K < N; ++K) {
      A[K] = (K & 1) ? UINT64_MAX : 0ULL;
      B[K] = (K & 1) ? 0ULL : UINT64_MAX;
    }
    if (!Trial(UINT64_MAX, 1ULL, A, B) || !Trial(UINT64_MAX, 1ULL, B, A))
      return false;
  }
  auto Sample = [&]() -> uint64_t { return (Rng() & 3) ? Rng() : Edges[Rng() % std::size(Edges)]; };
  for (unsigned T = 0; T < 512; ++T) {
    Limbs A{}, B{};
    for (unsigned K = 0; K < N; ++K) {
      A[K] = Sample();
      B[K] = (Rng() & 7) ? Sample() : A[K]; // equal limbs hand a borrow on
    }
    const uint64_t M = Sample(), In = Sample();
    if (!Trial(M, In, A, B))
      return false;
  }
  return true;
}

// -- Putting the new code in ------------------------------------------------------------------------------------------

Value *materializeU64(IRBuilder<> &B, const U64Ref &U) { return U.Narrow ? U.Narrow : B.CreateTrunc(U.Wide, B.getInt64Ty()); }

// One number, also if the program has undef or poison here
Value *fixedNumber(IRBuilder<> &B, Value *V) {
  if (auto *E = dyn_cast<ExtractValueInst>(V))
    if (auto *C = dyn_cast<CallInst>(E->getAggregateOperand()); C && C->isInlineAsm())
      return V;
  return isGuaranteedNotToBeUndefOrPoison(V) ? V : B.CreateFreeze(V);
}

// X is the limb or the carry, and a mask of 0 or -1 for a borrow
Value *asOutput(IRBuilder<> &B, As How, Type *T, Value *X) {
  switch (How) {
  case As::Mask: return B.CreateSExtOrTrunc(X, T);
  case As::Bit: return T->isIntegerTy(1) ? B.CreateTrunc(X, T) : B.CreateZExtOrTrunc(B.CreateLShr(X, 63), T);
  default: return B.CreateZExtOrTrunc(X, T);
  }
}

// Everybody who asked for the results of the row gets the new ones. Then what is left without a reader goes away.
void replaceResults(const LimbRow &Row, IRBuilder<> &B, ArrayRef<Value *> Limbs, Value *Carry) {
  if (!Limbs.empty())
    for (unsigned K = 0; K < Row.width(); ++K)
      for (const Output &O : Row.Limbs[K].S.Lows) {
        if (O.How == As::LowAnd) {
          const unsigned Side = Row.Made.contains(dyn_cast<Instruction>(O.V->getOperand(0))) ? 0 : 1;
          O.V->setOperand(Side, B.CreateZExt(Limbs[K], O.V->getType()));
        } else {
          O.V->replaceAllUsesWith(asOutput(B, O.How, O.V->getType(), Limbs[K]));
        }
      }
  for (const Output &O : Row.Limbs.back().S.Carries)
    O.V->replaceAllUsesWith(asOutput(B, O.How, O.V->getType(), Carry));
  // Not before all of that: these handles go along when a value is replaced.
  SmallVector<WeakTrackingVH, 64> Dead;
  for (const RowLimb &L : Row.Limbs) {
    Dead.append(L.S.Wrap.begin(), L.S.Wrap.end());
    for (const U64Ref *R : {&L.A, &L.B})
      for (Value *V : R->Names)
        if (isa<Instruction>(V))
          Dead.push_back(V);
  }
  Dead.append(Row.Made.begin(), Row.Made.end());
  RecursivelyDeleteTriviallyDeadInstructionsPermissive(Dead);
}

// Values that rows read from the stack. Each is stored once, in front of the first row that wants it.
class StackSlots {
public:
  Value *of(IRBuilder<> &B, Value *V) {
    Instruction *At = &*B.GetInsertPoint();
    for (auto &[Of, Store] : Known)
      if (Of == V && Store) {
        auto *S = cast<StoreInst>(Store);
        if (S->getParent() != At->getParent() || S->comesBefore(At)) // blocks are only ever cut in two, and the first part comes first
          return S->getPointerOperand();
      }
    Function &F = *At->getFunction();
    IRBuilder<> EB(&F.getEntryBlock(), F.getEntryBlock().getFirstInsertionPt());
    AllocaInst *Slot = EB.CreateAlloca(B.getInt64Ty(), nullptr, "evis.limb");
    StoreInst *S = B.CreateAlignedStore(fixedNumber(B, V), Slot, Align(8));
    Known.push_back({WeakVH(V), WeakVH(S)});
    return Slot;
  }

private:
  SmallVector<std::pair<WeakVH, WeakVH>, 16> Known;
};

struct RowResult {
  SmallVector<Value *, kMaxLimbs> Limbs;
  Value *Carry = nullptr;
};

RowResult emitRow(IRBuilder<> &B, const RowShape &S, ArrayRef<Value *> Tied, Value *Mult, Value *In, ArrayRef<Value *> Src, bool Memory) {
  Type *I64 = B.getInt64Ty();
  const unsigned Outputs = rowOutputs(S);
  StructType *RetTy = StructType::get(B.getContext(), SmallVector<Type *, 12>(Outputs, I64));
  SmallVector<Type *, 20> ArgTys;
  SmallVector<Value *, 20> Args;
  std::string Constraints;
  auto Arg = [&](const std::string &How, Value *V) {
    Constraints += "," + How;
    ArgTys.push_back(V->getType());
    Args.push_back(V);
  };
  for (unsigned K = 0; K < Outputs; ++K)
    Constraints += K ? ",=&r" : "=&r";
  for (unsigned K = 0; K < S.Limbs; ++K)
    Arg(std::to_string(K), Tied[K]);
  if (S.In)
    Arg(std::to_string(S.Limbs), In);
  if (S.Op == RowOp::Mac)
    Arg("{rdx}", Mult);
  const unsigned FirstSrc = Args.size();
  for (Value *V : Src)
    Arg(Memory ? "*m" : "r", V);
  Constraints += ",~{cc},~{dirflag},~{fpsr},~{flags}";
  FunctionType *FT = FunctionType::get(RetTy, ArgTys, false);
  CallInst *Call = B.CreateCall(FT, InlineAsm::get(FT, rowAsm(S), Constraints, /*hasSideEffects=*/false, /*isAlignStack=*/false, InlineAsm::AD_Intel), Args);
  if (Memory)
    for (unsigned K = 0; K < Src.size(); ++K)
      Call->addParamAttr(FirstSrc + K, Attribute::get(B.getContext(), Attribute::ElementType, I64));
  Call->setMemoryEffects(Memory ? MemoryEffects::argMemOnly(ModRefInfo::Ref) : MemoryEffects::none());
  Call->setDoesNotThrow();
  Call->addFnAttr(Attribute::WillReturn);
  RowResult R;
  for (unsigned K = 0; K < S.Limbs; ++K)
    R.Limbs.push_back(B.CreateExtractValue(Call, K));
  if (S.Op == RowOp::Mac || S.Out)
    R.Carry = B.CreateExtractValue(Call, S.Limbs);
  return R;
}

enum class AliasKind { StaticSafe, NeedsGuard };

AliasKind checkAlias(const LimbRow &Row, AAResults *AA, bool SameBlock) {
  Value *PtrY = Row.ContigStores.Base, *PtrA = Row.Source.Base;
  if (SameBlock && PtrY == PtrA)
    return AliasKind::StaticSafe;
  const LocationSize Sz = LocationSize::precise(uint64_t(Row.width()) * 8);
  if (AA && AA->isNoAlias(MemoryLocation(PtrY, Sz), MemoryLocation(PtrA, Sz)))
    return AliasKind::StaticSafe;
  return AliasKind::NeedsGuard;
}

// The kernel in memory. It takes the place of everything from the first load to the last store, so all of that has to belong to the row, or be free to move.
struct MemoryPlan {
  AliasKind Alias = AliasKind::NeedsGuard;
  bool SameBlock = false;
  SmallVector<Instruction *, 16> Before; // goes in front of the row
};

bool planMemory(const LimbRow &Row, AAResults *AA, MemoryPlan &P, std::string &Why) {
  BasicBlock *BB = Row.BB;
  if (!BB->getModule()->getTargetTriple().isOSBinFormatELF()) {
    Why = "not an ELF target";
    return false;
  }
  P.SameBlock = all_of(Row.Source.Insts, [&](Instruction *LI) { return LI->getParent() == BB; });
  P.Alias = checkAlias(Row, AA, P.SameBlock);
  // The kernel reads a[] again. What was loaded in another block may have been written to since then, by this row in an earlier turn as well.
  for (Instruction *LI : Row.Source.Insts)
    if (LI->getParent() != BB && !stillThere(cast<LoadInst>(LI), Row.Last, AA)) {
      Why = "a[] was loaded in another block, and may have changed since";
      return false;
    }

  SmallPtrSet<const Instruction *, 32> Mine(Row.Inside.begin(), Row.Inside.end());
  for (const RowLimb &L : Row.Limbs)
    for (const U64Ref *R : {&L.A, &L.B})
      for (Value *V : R->Names)
        if (auto *I = dyn_cast<Instruction>(V); I && I->getParent() == BB)
          Mine.insert(I);
  Mine.insert(Row.ContigStores.Insts.begin(), Row.ContigStores.Insts.end());
  auto Ord = indexBlock(*BB);
  const unsigned FirstOrd = Ord.lookup(Row.First), LastOrd = Ord.lookup(Row.Last);
  for (Instruction &I : make_range(Row.First->getIterator(), std::next(Row.Last->getIterator()))) {
    if (Mine.count(&I))
      continue;
    if (I.mayReadOrWriteMemory() || I.mayThrow() || !I.willReturn()) {
      Why = "intervening memory/side-effect instruction inside unrolled limb row";
      return false;
    }
    if (any_of(I.operands(), [&](Value *Op) { auto *OpI = dyn_cast<Instruction>(Op); return OpI && Mine.count(OpI); })) {
      Why = "intervening instruction depends on unrolled limb row";
      return false;
    }
    P.Before.push_back(&I);
  }
  auto Available = [&](Value *V) {
    auto *I = dyn_cast<Instruction>(V);
    return !I || I->getParent() != BB || Ord.lookup(I) < FirstOrd || (Ord.lookup(I) <= LastOrd && is_contained(P.Before, I));
  };
  for (Value *V : {Row.ContigStores.Base, Row.Source.Base, Row.Mult.Narrow ? Row.Mult.Narrow : Row.Mult.Wide, Row.CarryIn.Narrow ? Row.CarryIn.Narrow : Row.CarryIn.Wide})
    if (!Available(V)) {
      Why = "row inputs do not dominate start of unrolled limb row";
      return false;
    }
  if (P.Alias == AliasKind::StaticSafe)
    return true;
  // Behind the guard there are two ways, and only the carry comes out of both.
  SmallPtrSet<const Instruction *, 4> Results;
  for (const Output &O : Row.Limbs.back().S.Carries)
    Results.insert(O.V);
  for (Instruction &I : make_range(Row.First->getIterator(), std::next(Row.Last->getIterator()))) {
    if (is_contained(P.Before, &I) || Results.count(&I))
      continue;
    for (const User *U : I.users()) {
      const auto *UI = cast<Instruction>(U);
      if (UI->getParent() != BB || Ord.lookup(UI) > LastOrd || is_contained(P.Before, UI)) {
        Why = "value inside guarded unrolled limb row escapes past row";
        return false;
      }
    }
  }
  return true;
}

// Gives the block in which the rest of the old one stands now, or null.
BasicBlock *lowerRowMemory(const LimbRow &Row, AAResults *AA, std::string &Why) {
  MemoryPlan P;
  if (!planMemory(Row, AA, P, Why))
    return nullptr;
  BasicBlock *BB = Row.BB;
  Function &F = *BB->getParent();
  for (Instruction *I : P.Before)
    I->moveBefore(Row.First->getIterator());
  const DebugLoc Where = Row.Last->getDebugLoc();
  Function *Kernel = unrolledMulAccKernel(*F.getParent(), Row.width());
  Value *PtrY = Row.ContigStores.Base, *PtrA = Row.Source.Base;
  auto Call = [&](IRBuilder<> &B) {
    return B.CreateCall(Kernel, {PtrY, PtrA, fixedNumber(B, materializeU64(B, Row.Mult)), fixedNumber(B, materializeU64(B, Row.CarryIn))});
  };
  if (P.Alias == AliasKind::StaticSafe) {
    IRBuilder<> B(&*std::next(Row.Last->getIterator())); // not at the last store: that one goes away before the results are in
    B.SetCurrentDebugLocation(Where);
    Value *Carry = Call(B);
    for (Instruction *SI : Row.ContigStores.Insts)
      SI->eraseFromParent();
    replaceResults(Row, B, /*Limbs=*/{}, Carry);
    return BB;
  }

  // Head -> (y == a || apart ? Fast : Slow) -> Merge
  BasicBlock *Slow = BB->splitBasicBlock(Row.First, "evis.limbs.slow");
  BasicBlock *Merge = Slow->splitBasicBlock(std::next(Row.Last->getIterator()), "evis.limbs.merge");
  BasicBlock *Fast = BasicBlock::Create(F.getContext(), "evis.limbs.fast", &F, Merge);
  Instruction *HeadBr = BB->getTerminator();
  IRBuilder<> HB(HeadBr);
  HB.SetCurrentDebugLocation(Where);
  Value *Bytes = HB.getInt64(uint64_t(Row.width()) * 8);
  Value *Apart = emitApart(HB, PtrY, Bytes, PtrA, Bytes);
  HB.CreateCondBr(P.SameBlock ? HB.CreateOr(HB.CreateICmpEQ(PtrY, PtrA), Apart) : Apart, Fast, Slow);
  HeadBr->eraseFromParent();
  IRBuilder<> FB(Fast);
  FB.SetCurrentDebugLocation(Where);
  Value *FastCarry = Call(FB);
  FB.CreateBr(Merge);

  auto Outside = [&](Use &U) { return cast<Instruction>(U.getUser())->getParent() != Slow; };
  const auto &Carries = Row.Limbs.back().S.Carries;
  if (any_of(Carries, [&](const Output &O) { return any_of(O.V->uses(), Outside); })) {
    IRBuilder<> SB(Slow->getTerminator());
    Value *SlowCarry = Carries[0].How == As::Carry64 ? static_cast<Value *>(Carries[0].V) : SB.CreateTrunc(Carries[0].V, SB.getInt64Ty());
    IRBuilder<> PB(&Merge->front());
    PB.SetCurrentDebugLocation(Where);
    PHINode *Carry = PB.CreatePHI(PB.getInt64Ty(), 2, "evis.limbs.carry");
    Carry->addIncoming(FastCarry, Fast);
    Carry->addIncoming(SlowCarry, Slow);
    IRBuilder<> MB(Merge, Merge->getFirstInsertionPt());
    MB.SetCurrentDebugLocation(Where);
    for (const Output &O : Carries) {
      Value *New = nullptr;
      for (Use &U : make_early_inc_range(O.V->uses()))
        if (U.getUser() != Carry && Outside(U))
          U.set(New ? New : New = asOutput(MB, O.How, O.V->getType(), Carry));
    }
  }
  return Merge;
}

// Where a row can stand in registers: in front of whoever reads its first result. Its inputs have to be there by then.
struct Schedule {
  Instruction *At = nullptr;
  SmallVector<Instruction *, 32> Hoist; // these go in front of At, in this order
};

bool scheduleRow(const LimbRow &Row, AAResults *AA, Schedule &P, std::string &Why) {
  BasicBlock *BB = Row.BB;
  const DataLayout &DL = BB->getModule()->getDataLayout();
  auto Ord = indexBlock(*BB);
  auto Reads = [&](Instruction *I) {
    if (I->getParent() == BB && !Row.Inside.count(I) && !isa<PHINode>(I) && (!P.At || Ord.lookup(I) < Ord.lookup(P.At)))
      P.At = I;
  };
  for (const RowLimb &L : Row.Limbs)
    for (const auto &Some : {ArrayRef<Output>(L.S.Lows), ArrayRef<Output>(L.S.Carries)})
      for (const Output &O : Some) {
        if (O.How == As::LowAnd)
          Reads(O.V);
        else
          for (User *U : O.V->users())
            Reads(cast<Instruction>(U));
      }
  if (!P.At)
    P.At = Row.Last;
  const unsigned AtOrd = Ord.lookup(P.At);

  SmallPtrSet<Instruction *, 32> Seen;
  std::function<bool(Value *)> Ready = [&](Value *V) -> bool {
    auto *I = dyn_cast<Instruction>(V);
    if (!I || I->getParent() != BB)
      return true;
    if (Row.Made.contains(I))
      return false; // the row waits for itself
    if (Ord.lookup(I) < AtOrd || Seen.count(I))
      return true;
    if (isa<PHINode>(I) || I->mayThrow() || !I->willReturn())
      return false;
    if (auto *LI = dyn_cast<LoadInst>(I)) {
      if (!LI->isSimple())
        return false;
      const auto Mine = linearPtrOf(LI->getPointerOperand(), DL);
      for (Instruction &J : make_range(P.At->getIterator(), LI->getIterator())) {
        if (!isGuaranteedToTransferExecutionToSuccessor(&J))
          return false; // the program may never get to this load
        if (!J.mayWriteToMemory())
          continue;
        auto *SI = dyn_cast<StoreInst>(&J);
        if (!SI || !SI->isSimple())
          return false;
        if (AA && AA->isNoAlias(MemoryLocation::get(LI), MemoryLocation::get(SI)))
          continue;
        const auto Theirs = linearPtrOf(SI->getPointerOperand(), DL);
        if (!Mine || !Theirs || !Mine->sameBase(*Theirs) || !LI->getType()->isIntegerTy(64) || !SI->getValueOperand()->getType()->isIntegerTy(64))
          return false;
        const int64_t Gap = Mine->Offset >= Theirs->Offset ? Mine->Offset - Theirs->Offset : Theirs->Offset - Mine->Offset;
        if (Gap < 8 || Gap > 4096)
          return false;
      }
    } else if (I->mayReadOrWriteMemory()) {
      return false;
    }
    if (!all_of(I->operands(), [&](Value *Op) { return Ready(Op); }))
      return false;
    Seen.insert(I);
    P.Hoist.push_back(I);
    return true;
  };
  SmallVector<Value *, 20> Inputs;
  bool Own = false; // the row waits for itself, maybe behind a cast
  auto Input = [&](const U64Ref &U) {
    Own |= any_of(U.Names, [&](Value *V) { return isa<Instruction>(V) && Row.Made.contains(cast<Instruction>(V)); });
    if (!U.IsConst)
      Inputs.push_back(U.Narrow ? U.Narrow : U.Wide);
  };
  if (Row.Op == RowOp::Mac) {
    Input(Row.Mult);
    Input(Row.CarryIn);
  } else if (Row.BorrowIn) {
    Inputs.push_back(Row.BorrowIn);
  }
  for (const RowLimb &L : Row.Limbs) {
    Input(L.A);
    Input(L.B);
  }
  if (Own || !all_of(Inputs, Ready)) {
    Why = "row inputs cannot be scheduled before earliest output user without aliasing";
    return false;
  }
  return true;
}

// Where the second operand is read from
enum class SourceKind { Constant, Loads, Slots, Registers };

SourceKind sourceOf(const LimbRow &Row, const Schedule &P, AAResults *AA) {
  auto Limb = [&](const RowLimb &L) -> const U64Ref & { return Row.Op == RowOp::Mac ? L.A : L.B; };
  if (all_of(Row.Limbs, [&](const RowLimb &L) { return Limb(L).IsConst; }))
    return SourceKind::Constant;
  if (Row.Source.Valid) {
    auto *Base = dyn_cast<Instruction>(Row.Source.Base);
    const bool There = !Base || Base->getParent() != Row.BB || Base->comesBefore(P.At) || is_contained(P.Hoist, Base);
    if (There && all_of(Row.Source.Insts, [&](Instruction *LI) { return stillThere(cast<LoadInst>(LI), P.At, AA); }))
      return SourceKind::Loads;
  }
  return Row.Op == RowOp::Sub && Row.width() <= kRegisterLimbs ? SourceKind::Registers : SourceKind::Slots;
}

Value *constantLimbs(Module &M, ArrayRef<uint64_t> Limbs) {
  std::string Name = "evis.limbs";
  for (uint64_t X : Limbs)
    Name += "." + utohexstr(X, /*LowerCase=*/true);
  Constant *Init = ConstantDataArray::get(M.getContext(), Limbs);
  GlobalVariable *G = M.getGlobalVariable(Name, /*AllowInternal=*/true);
  if (!G || !G->isConstant() || !G->hasInitializer() || G->getInitializer() != Init) {
    G = new GlobalVariable(M, Init->getType(), /*isConstant=*/true, GlobalValue::PrivateLinkage, Init, Name);
    G->setUnnamedAddr(GlobalValue::UnnamedAddr::Global);
    G->setAlignment(Align(16));
  }
  return G;
}

BasicBlock *lowerRowRegisters(const LimbRow &Row, AAResults *AA, StackSlots &Slots, std::string &Why) {
  Schedule P;
  if (!scheduleRow(Row, AA, P, Why))
    return nullptr;
  const SourceKind Kind = sourceOf(Row, P, AA);
  for (Instruction *I : P.Hoist)
    I->moveBefore(P.At->getIterator());
  IRBuilder<> B(P.At);
  B.SetCurrentDebugLocation(Row.Last->getDebugLoc() ? Row.Last->getDebugLoc() : P.At->getDebugLoc());

  SmallVector<Value *, kMaxLimbs> Tied, Src;
  SmallVector<uint64_t, kMaxLimbs> Constants;
  for (unsigned K = 0; K < Row.width(); ++K) {
    const RowLimb &L = Row.Limbs[K];
    const U64Ref &From = Row.Op == RowOp::Mac ? L.A : L.B;
    Tied.push_back(fixedNumber(B, materializeU64(B, Row.Op == RowOp::Mac ? L.B : L.A)));
    if (Kind == SourceKind::Constant)
      Constants.push_back(From.ConstVal);
    else if (Kind == SourceKind::Loads)
      Src.push_back(K ? B.CreatePtrAdd(Row.Source.Base, B.getInt64(8 * K)) : Row.Source.Base);
    else if (Kind == SourceKind::Slots)
      Src.push_back(Slots.of(B, materializeU64(B, From)));
    else
      Src.push_back(fixedNumber(B, materializeU64(B, From)));
  }
  if (Kind == SourceKind::Constant) {
    Value *G = constantLimbs(*Row.BB->getModule(), Constants);
    for (unsigned K = 0; K < Row.width(); ++K)
      Src.push_back(K ? B.CreatePtrAdd(G, B.getInt64(8 * K)) : G);
  }
  Value *Mult = nullptr, *In = nullptr;
  if (Row.Op == RowOp::Mac) {
    Mult = fixedNumber(B, materializeU64(B, Row.Mult));
    if (Row.hasIn())
      In = fixedNumber(B, materializeU64(B, Row.CarryIn));
  } else if (Row.BorrowIn) {
    In = Row.BorrowHow == As::Mask ? B.CreateSExtOrTrunc(Row.BorrowIn, B.getInt64Ty()) : B.CreateZExtOrTrunc(Row.BorrowIn, B.getInt64Ty());
    In = fixedNumber(B, In);
  }
  const RowResult R = emitRow(B, Row.shape(), Tied, Mult, In, Src, Kind != SourceKind::Registers);
  replaceResults(Row, B, R.Limbs, R.Carry);
  return Row.BB;
}

bool hasTheInstructions(const TargetFeatures &Features, std::string &Why) {
  if (Features.has(Feat_ADX | Feat_BMI2 | Feat_64Bit))
    return true;
  Why = "the function is not compiled for ADX and BMI2";
  return false;
}

bool lowerBlockUnrolledLimbs(BasicBlock *StartBB, const TargetFeatures &Features, AAResults *AA,
                             unsigned RequestedLimbs, StringRef Mode, std::string &Why) {
  if (!hasTheInstructions(Features, Why))
    return false;
  BasicBlock *CurBB = StartBB;
  StackSlots Slots;
  bool Any = false;
  std::string LastWhy;
  for (unsigned Iter = 0; Iter < kMaxRowsPerBlock; ++Iter) {
    BasicBlock *NextBB = nullptr;
    for (const LimbRow &Row : RowFinder(*CurBB).run(RequestedLimbs)) {
      if (!verifyRowConcrete(Row)) {
        LastWhy = "unrolled limb row failed concrete APInt(128) self-check";
        continue;
      }
      if (Row.IsMemoryRow && Mode != "ssa")
        NextBB = lowerRowMemory(Row, AA, LastWhy);
      if (!NextBB && Mode != "memory")
        NextBB = lowerRowRegisters(Row, AA, Slots, LastWhy);
      if (NextBB)
        break; // the block is another one now: look again
    }
    if (!NextBB)
      break;
    CurBB = NextBB;
    Any = true;
  }
  if (!Any)
    Why = LastWhy.empty() ? "no unrolled row of 3 to 8 limbs matched" : LastWhy;
  return Any;
}

// What alias analysis says about a function that nobody has analyzed yet
struct OwnAliasAnalysis {
  TargetLibraryInfoImpl Impl;
  TargetLibraryInfo TLI;
  AssumptionCache AC;
  DominatorTree DT;
  BasicAAResult Basic;
  ScopedNoAliasAAResult Scoped;
  AAResults AA;
  explicit OwnAliasAnalysis(Function &F)
      : Impl(F.getParent()->getTargetTriple()), TLI(Impl, &F), AC(F), DT(F), Basic(F.getParent()->getDataLayout(), F, TLI, AC, &DT), Scoped(), AA(TLI) {
    AA.addAAResult(Basic);
    AA.addAAResult(Scoped);
  }
};

} // namespace

namespace detail {

void emitUnrolledLimbsKernels(Module &M) {
  for (unsigned N = kMinLimbs; N <= kMaxLimbs; ++N)
    unrolledMulAccKernel(M, N);
}

// Where things stand, in the words of the contracts: the instructions of a function are counted through all blocks in their order, those of a loop through
// `Loop::blocks()`. limbs_unrolled.py: `Region` finds the node of the contract for each of them, and proves the row there.
class Places {
public:
  explicit Places(const Function &F) {
    int64_t Next = 0;
    for (const BasicBlock &BB : F) {
      Starts[&BB] = {int64_t(Starts.size()), Next};
      Next += int64_t(BB.size());
    }
  }
  int64_t block(const BasicBlock *BB) const { return Starts.lookup(BB).first; }
  int64_t inFunction(const BasicBlock *BB) const { return Starts.lookup(BB).second; }
  int64_t inLoop(const BasicBlock *BB, const Loop *L) { // -1 if it is not in there
    if (!L || !L->contains(BB))
      return -1;
    auto &Of = Inner[L];
    if (Of.empty()) {
      int64_t Next = 0;
      for (const BasicBlock *X : L->blocks()) {
        Of[X] = Next;
        Next += int64_t(X->size());
      }
    }
    return Of.lookup(BB);
  }
  int64_t inBlock(const Instruction *I) {
    auto &Of = Numbers[I->getParent()];
    if (Of.empty())
      for (const Instruction &X : *I->getParent())
        Of[&X] = unsigned(Of.size());
    return Of.lookup(I);
  }
  json::Value ref(const Value *V, const Loop *L) { // [block, place in it, place in the function, place in the loop or -1], or "a3" for an argument, or "c17" for a number
    if (auto *C = dyn_cast<ConstantInt>(V))
      return "c" + toString(C->getValue(), 10, /*Signed=*/false);
    if (auto *A = dyn_cast<Argument>(V))
      return "a" + std::to_string(A->getArgNo());
    auto *I = cast<Instruction>(V);
    const int64_t At = inBlock(I), Of = inLoop(I->getParent(), L);
    return json::Array{block(I->getParent()), At, inFunction(I->getParent()) + At, Of < 0 ? Of : Of + At};
  }
  json::Array ref(const U64Ref &U, const Loop *L) { // every way to write it, since a contract does not know them all
    json::Array Out;
    if (U.IsConst)
      Out.push_back(ref(U.Narrow, L));
    for (const Value *V : U.Names)
      Out.push_back(ref(V, L));
    return Out;
  }

private:
  DenseMap<const BasicBlock *, std::pair<int64_t, int64_t>> Starts;
  DenseMap<const Loop *, DenseMap<const BasicBlock *, int64_t>> Inner;
  DenseMap<const BasicBlock *, DenseMap<const Instruction *, unsigned>> Numbers;
};

// One line for each row, in the order of the blocks. `header`: the innermost loop around it. `why`: it was recognized, and would stay as it is.
// `kernel`: the sha256 of the assembly text, which the planner compares with the one that it has proved.
json::Array surveyUnrolledLimbs(Function &F) {
  json::Array Out;
  if (F.isDeclaration())
    return Out;
  std::optional<OwnAliasAnalysis> Own;
  std::optional<LoopInfo> Loops;
  std::optional<Places> At;
  for (BasicBlock &BB : F) {
    SmallSetVector<Value *, 16> Stored;
    for (const LimbRow &Row : RowFinder(BB).run(/*OnlyWidth=*/0)) {
      if (!verifyRowConcrete(Row))
        continue;
      if (!Own) {
        Own.emplace(F);
        Loops.emplace(Own->DT);
        At.emplace(F);
      }
      const Loop *L = Loops->getLoopFor(&BB);
      std::string Why;
      MemoryPlan InMemory;
      Schedule InRegisters;
      const bool Memory = Row.IsMemoryRow && planMemory(Row, &Own->AA, InMemory, Why);
      const bool Fits = Memory || scheduleRow(Row, &Own->AA, InRegisters, Why);
      const SourceKind Kind = Memory || !Fits ? SourceKind::Loads : sourceOf(Row, InRegisters, &Own->AA);
      const size_t Before = Stored.size();
      if (Kind == SourceKind::Slots)
        for (const RowLimb &X : Row.Limbs)
          Stored.insert(Row.Op == RowOp::Mac ? X.A.Key : X.B.Key);
      static const char *const From[] = {"constant", "loads", "slots", "registers"};
      const std::string Text = Memory ? std::string(kernelAsmFor(Row.width())) : rowAsm(Row.shape());
      json::Object Line{
          {"block", At->block(&BB)},
          {"header", L ? At->block(L->getHeader()) : -1},
          {"op", Row.Op == RowOp::Mac ? "mac" : "sub"},
          {"limbs", int64_t(Row.width())},
          {"mode", Memory ? "memory" : "ssa"},
          {"idiom", Row.idiom()},
          {"in", Row.hasIn()},
          {"out", Row.hasOut()},
          {"source", From[unsigned(Kind)]},
          {"slots", int64_t(Stored.size() - Before)},
          {"guard", Memory && InMemory.Alias == AliasKind::NeedsGuard},
          {"contiguous_a", Row.Source.Valid},
          {"contiguous_acc", Row.ContigAcc.Valid},
          {"contiguous_stores", Row.ContigStores.Valid},
          {"kernel", sha256Hex(Text)},
          {"starts", json::Array{At->inFunction(&BB), At->inLoop(&BB, L)}},
      };
      // What has to be proved of it: every limb with its inputs, the instructions that compute it (by their places in the block), and who tells its results in which way
      auto Outputs = [&](ArrayRef<Output> Some) {
        json::Array A;
        for (const Output &O : Some)
          A.push_back(json::Array{At->ref(O.V, L), O.V->getOpcodeName(), asName(O.How)}); // it may stand in another block
        return A;
      };
      json::Array Limbs;
      for (const RowLimb &X : Row.Limbs) {
        json::Array Body;
        for (const auto &Some : {X.S.Body.getArrayRef(), X.S.Wrap.getArrayRef()})
          for (const Instruction *I : Some)
            Body.push_back(json::Array{At->inBlock(I), I->getOpcodeName()});
        Limbs.push_back(json::Object{{"a", At->ref(X.A, L)}, {"b", At->ref(X.B, L)}, {"body", std::move(Body)}, {"lows", Outputs(X.S.Lows)}, {"carries", Outputs(X.S.Carries)}});
      }
      Line["steps"] = std::move(Limbs);
      if (Row.Op == RowOp::Mac) {
        Line["mult"] = At->ref(Row.Mult, L);
        Line["carry"] = At->ref(Row.CarryIn, L);
      } else if (Row.BorrowIn) {
        Line["carry"] = json::Array{At->ref(Row.BorrowIn, L)};
        Line["carry_as"] = asName(Row.BorrowHow);
      }
      if (!Fits)
        Line["why"] = Why;
      Out.push_back(std::move(Line));
    }
  }
  return Out;
}

bool lowerUnrolledLimbsFunction(Function &F, const TargetFeatures &Features, AAResults *AA,
                                int64_t BlockIdx, unsigned RequestedLimbs, StringRef Mode, std::string &Why) {
  if (!isFunctionEligible(F, /*AllowMinSize=*/true)) {
    Why = "an attribute of the function forbids it";
    return false;
  }
  if (!hasTheInstructions(Features, Why))
    return false;
  if (RequestedLimbs && !supportedWidth(RequestedLimbs)) {
    Why = "unsupported unrolled limb width (must be 3 to 8)";
    return false;
  }
  if (!Mode.empty() && Mode != "memory" && Mode != "ssa") {
    Why = "unknown unrolled limb mode: " + Mode.str();
    return false;
  }
  SmallVector<BasicBlock *, 16> Targets;
  int64_t Idx = 0;
  for (BasicBlock &BB : F) {
    if (BlockIdx < 0 || Idx == BlockIdx)
      Targets.push_back(&BB);
    ++Idx;
  }
  if (Targets.empty()) {
    Why = "block index out of range";
    return false;
  }
  bool Any = false;
  std::string LastWhy;
  for (BasicBlock *BB : Targets) {
    std::string LocalWhy;
    if (lowerBlockUnrolledLimbs(BB, Features, AA, RequestedLimbs, Mode, LocalWhy))
      Any = true;
    else if (LastWhy.empty() || StringRef(LastWhy).starts_with("no unrolled"))
      LastWhy = LocalWhy;
  }
  if (!Any)
    Why = LastWhy;
  return Any;
}

bool lowerUnrolledLimbs(LoopSite &S) {
  if (std::string Why; !hasTheInstructions(S.Features, Why))
    return S.fail(Why);
  const int64_t ReqLimbs = S.Entry ? S.Entry->paramInt("limbs", 0) : 0;
  if (ReqLimbs != 0 && (ReqLimbs < 0 || ReqLimbs > kMaxLimbs || !supportedWidth(unsigned(ReqLimbs))))
    return S.fail("unsupported unrolled limb width (must be 3 to 8)");
  const std::string Mode = S.Entry ? S.Entry->paramStr("mode", "") : "";
  if (!Mode.empty() && Mode != "memory" && Mode != "ssa")
    return S.fail("unknown unrolled limb mode: " + Mode);

  // Snapshot loop blocks and latch terminators before any CFG mutation.
  SmallVector<BasicBlock *, 16> Blocks(S.L.block_begin(), S.L.block_end());
  SmallVector<BasicBlock *, 4> LatchBBs;
  S.L.getLoopLatches(LatchBBs);
  SmallVector<Instruction *, 4> LatchTerms;
  for (BasicBlock *LB : LatchBBs)
    LatchTerms.push_back(LB->getTerminator());

  bool Any = false;
  std::string LastWhy;
  for (BasicBlock *BB : Blocks) {
    std::string LocalWhy;
    if (lowerBlockUnrolledLimbs(BB, S.Features, S.AA, unsigned(ReqLimbs), Mode, LocalWhy))
      Any = true;
    else if (LastWhy.empty() || StringRef(LastWhy).starts_with("no unrolled"))
      LastWhy = LocalWhy;
  }
  if (!Any)
    return S.fail(LastWhy);
  // Only mark the loop lowered AFTER at least one row actually lowered (zero IR/metadata mutation on failure).
  for (Instruction *LT : LatchTerms)
    LoopGuard::markLoweredLatch(*LT);
  return true;
}

} // namespace detail
} // namespace evis::seq
