// evis_seq_limbs_unrolled.cpp - Engine B, kind seq_limbs ("unrolled": true):
// straight-line fixed-width N-limb (N in {4, 6, 8}) schoolbook multiply-accumulate rows
// acc[0..N-1] += a[0..N-1] * m + carry_in lowered to dual-carry-chain MULX + ADCX + ADOX.
//
// RECOGNITION. Works on straight-line BasicBlocks both inside outer loops (e.g. num-bigint,
// libtommath, batched ECC loops) and in unrolled loop-free functions (e.g. p256 4x4, ark-ff
// 4x4/6x6). Matches N consecutive i128 carry-chain steps:
//   p_k   = mul i128 u64_ext(a_k), u64_ext(m)
//   s_k   = p_k + u64_ext(acc_k) + c_k         (any commutative/associative 1..3-term add tree)
//   out_k = trunc/and64(s_k)
//   c_{k+1} = lshr i128 s_k, 64
// Every recognized row is concretely self-checked over edge cases (0, 1, UINT64_MAX, full
// carry saturation across every limb) and 512 deterministic PRNG trials before any IR edit.
//
// LOWERING (guarded by Feat_ADX | Feat_BMI2 | Feat_64Bit):
//   * Memory-backed contiguous rows (y[0..N-1], a[0..N-1]): calls zero-spill scratch-register
//     COMDAT leaf kernel evis_limbs_unrolled_u{4,6,8}_<hash>, guarded by (y == a || apart)
//     whenever AliasAnalysis cannot statically prove noalias.
//   * Pure-SSA / hybrid rows:
//       - N = 4: register-allocated ADX/BMI2 InlineAsm (ptr_a or rm operands; zero spills).
//       - N = 6: register-allocated ADX/BMI2 InlineAsm via ptr_a (or entry-block stack copy).
//       - N = 8: stack-bridged call to zero-spill leaf kernel evis_limbs_unrolled_u8_<hash>
//         (guaranteed never to exhaust GPRs under -fno-omit-frame-pointer or ASan/UBSan).
//
// FORMAL PROOF. tools/pare_opt_x86/limbs_unrolled_proofs.py extracts kUnrolledMulAcc{4,6,8}
// from this file, verifies byte-for-byte agreement with its synthesized machine code, proves
// the single MULX + product-bound lemma, proves the 1-step split-carry lemmas, and proves
// every N in {4, 6, 8} kernel in both Bitwuzla and Z3 (unsat).
#include "evis_seq.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/MemoryLocation.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"

#include <array>
#include <cstdint>
#include <optional>
#include <random>
#include <string>

#ifdef __SANITIZE_ADDRESS__ // g++ 13 + ASan flags IRBuilder internals as maybe-uninitialized
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

using namespace llvm;

namespace evis::seq {

// Exact assembly texts extracted and proved by tools/pare_opt_x86/limbs_unrolled.py.
// ABI: uint64_t f(uint64_t *y [rdi], const uint64_t *a [rsi], uint64_t m [rdx], uint64_t carry [rcx]) -> rax = carry_out.
// Uses ONLY System V scratch registers (rax, rcx, rdx, rsi, rdi, r8..r11): zero callee-saved spills for N = 4, 6, 8!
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

constexpr unsigned kMaxLimbs = 8;
constexpr unsigned kMaxRowsPerBlock = 64;

const char *kernelAsmFor(unsigned N) {
  switch (N) {
  case 4: return kUnrolledMulAcc4;
  case 6: return kUnrolledMulAcc6;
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

// -- 64-bit-in-128-bit operand extraction -----------------------------------------------------------------------------

struct U64In128 {
  Value *Wide = nullptr;    // original i128 value
  Value *Narrow = nullptr;  // existing i64 value (if zext i64 -> i128 or constant), else nullptr (trunc Wide)
  uint64_t ConstVal = 0;
  bool IsConst = false;

  bool isZero() const { return IsConst && ConstVal == 0; }
};

bool isMask64(const Value *V) {
  auto *C = dyn_cast<ConstantInt>(V);
  return C && C->getBitWidth() == 128 && C->getValue() == APInt(128, UINT64_MAX);
}

bool isShift64(const Value *V) {
  auto *C = dyn_cast<ConstantInt>(V);
  return C && C->getBitWidth() == 128 && C->getValue() == 64;
}

std::optional<U64In128> matchU64In128(Value *V) {
  if (!V || !V->getType()->isIntegerTy(128))
    return std::nullopt;
  if (auto *C = dyn_cast<ConstantInt>(V)) {
    if (C->getValue().getActiveBits() <= 64) {
      U64In128 R;
      R.Wide = V;
      R.ConstVal = C->getZExtValue();
      R.IsConst = true;
      R.Narrow = ConstantInt::get(Type::getInt64Ty(V->getContext()), R.ConstVal);
      return R;
    }
    return std::nullopt;
  }
  if (auto *Z = dyn_cast<ZExtInst>(V)) {
    if (Z->getSrcTy()->isIntegerTy(64)) {
      U64In128 R;
      R.Wide = V;
      R.Narrow = Z->getOperand(0);
      return R;
    }
    return std::nullopt;
  }
  if (auto *BO = dyn_cast<BinaryOperator>(V)) {
    if (BO->getOpcode() == Instruction::And && (isMask64(BO->getOperand(0)) || isMask64(BO->getOperand(1)))) {
      U64In128 R;
      R.Wide = V;
      return R;
    }
    if (BO->getOpcode() == Instruction::LShr && isShift64(BO->getOperand(1))) {
      U64In128 R;
      R.Wide = V;
      return R;
    }
  }
  return std::nullopt;
}

// Canonical identity for comparing whether two i128 operands represent the same 64-bit multiplier.
Value *canonicalKey(const U64In128 &U) {
  return U.Narrow ? U.Narrow : U.Wide;
}

// Check if `V` is the carry-out of `PrevSum`: either `lshr i128 PrevSum, 64` or `zext(trunc(lshr PrevSum, 64))`.
bool isCarryFrom(Value *V, Instruction *PrevLShr) {
  if (!V || !PrevLShr)
    return false;
  if (V == PrevLShr)
    return true;
  if (auto *Z = dyn_cast<ZExtInst>(V)) {
    if (auto *T = dyn_cast<TruncInst>(Z->getOperand(0)))
      return T->getType()->isIntegerTy(64) && T->getOperand(0) == PrevLShr;
  }
  return false;
}

// -- MAC step & row representation ------------------------------------------------------------------------------------

struct MacStep {
  Instruction *Sum = nullptr;      // i128 result of this step
  Instruction *Mul = nullptr;      // i128 mul inside this step
  Instruction *InnerAdd = nullptr; // optional single-use intermediate add i128
  Instruction *CarryShr = nullptr; // lshr i128 Sum, 64 (required for k < N-1, optional/usual for k == N-1)
  Instruction *CarryWrap = nullptr;// optional zext(trunc(prevCarry)) feeding this step
  U64In128 A, Acc, Mult, Cin;      // Cin only populated for k == 0
  SmallVector<TruncInst *, 2> LowTruncs;
  SmallVector<BinaryOperator *, 2> LowMasks; // and i128 Sum, 0xFFFF_FFFF_FFFF_FFFF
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

struct UnrolledRow {
  BasicBlock *BB = nullptr;
  unsigned Width = 0; // 4, 6, or 8
  U64In128 Mult;
  U64In128 CarryIn;
  SmallVector<MacStep, kMaxLimbs> Steps;
  bool HasAccOrCarry = false;
  ContigAccess ContigA;      // all a[0..N-1] are loads from [PtrA + 8*k]
  ContigAccess ContigAcc;    // all acc[0..N-1] are loads from [PtrY + 8*k]
  ContigAccess ContigStores; // all out[0..N-1] are stored to [PtrY + 8*k]
  bool IsMemoryRow = false;  // ContigA && ContigAcc && ContigStores on same PtrY, clean side effects
  Instruction *FirstInst = nullptr;
  Instruction *LastInst = nullptr;
};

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

// Check if two 8-byte memory accesses are provably disjoint (either via AA or same linear pointer base with 8 <= |delta| <= 4096).
bool provablyNoAlias8(Value *P1, Value *P2, AAResults *AA, const DataLayout &DL) {
  if (AA && AA->isNoAlias(MemoryLocation(P1, LocationSize::precise(8)), MemoryLocation(P2, LocationSize::precise(8))))
    return true;
  auto L1 = linearPtrOf(P1, DL);
  auto L2 = linearPtrOf(P2, DL);
  if (L1 && L2 && L1->sameBase(*L2)) {
    const int64_t Diff = L1->Offset >= L2->Offset ? (L1->Offset - L2->Offset) : (L2->Offset - L1->Offset);
    return Diff >= 8 && Diff <= 4096;
  }
  return false;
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

// Check if every step's low 64-bit output is stored (and ONLY stored!) to contiguous [RootY + Off0 + 8*k].
ContigAccess detectContiguousStores(const UnrolledRow &Row, const DataLayout &DL) {
  ContigAccess R;
  LinearPtr Key0;
  for (unsigned K = 0; K < Row.Width; ++K) {
    const MacStep &St = Row.Steps[K];
    if (!St.LowMasks.empty() || St.LowTruncs.size() != 1)
      return {};
    TruncInst *Tr = St.LowTruncs[0];
    if (!Tr->hasOneUse())
      return {};
    auto *SI = dyn_cast<StoreInst>(*Tr->user_begin());
    if (!SI || !SI->isSimple() || SI->getParent() != Row.BB || SI->getValueOperand() != Tr)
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

// Inspect all users of `Sum`: every user must be trunc i64, and 0xFFFF_FFFF_FFFF_FFFF, or lshr 64.
bool classifySumUsers(Instruction *Sum, MacStep &Out) {
  if (!Sum || Sum->use_empty())
    return false;
  for (User *U : Sum->users()) {
    auto *UI = dyn_cast<Instruction>(U);
    if (!UI)
      return false;
    if (auto *Tr = dyn_cast<TruncInst>(UI)) {
      if (!Tr->getType()->isIntegerTy(64))
        return false;
      Out.LowTruncs.push_back(Tr);
    } else if (auto *BO = dyn_cast<BinaryOperator>(UI)) {
      if (BO->getOpcode() == Instruction::And && (isMask64(BO->getOperand(0)) || isMask64(BO->getOperand(1)))) {
        Out.LowMasks.push_back(BO);
      } else if (BO->getOpcode() == Instruction::LShr && BO->getOperand(0) == Sum && isShift64(BO->getOperand(1))) {
        if (Out.CarryShr && Out.CarryShr != BO)
          return false; // duplicate lshr
        Out.CarryShr = BO;
      } else {
        return false;
      }
    } else {
      return false;
    }
  }
  return true;
}

// Flatten a 1-, 2-, or 3-term i128 sum rooted at `Sum` in `BB`.
// Returns false if the tree does not have a single mul i128 leaf and 0..2 other leaves.
bool parseMacStep(Instruction *Sum, BasicBlock *BB, Instruction *PrevCarryShr,
                  const U64In128 *FixedMult, MacStep &Out) {
  if (!Sum || Sum->getParent() != BB || !Sum->getType()->isIntegerTy(128))
    return false;

  SmallVector<Value *, 3> Leaves;
  Instruction *InnerAdd = nullptr;
  if (auto *Add = dyn_cast<BinaryOperator>(Sum); Add && Add->getOpcode() == Instruction::Add) {
    Value *L = Add->getOperand(0), *R = Add->getOperand(1);
    auto isInnerAdd = [&](Value *V) -> BinaryOperator * {
      auto *B = dyn_cast<BinaryOperator>(V);
      if (B && B->getOpcode() == Instruction::Add && B->getParent() == BB && B->hasOneUse())
        return B;
      return nullptr;
    };
    BinaryOperator *LA = isInnerAdd(L);
    BinaryOperator *RA = isInnerAdd(R);
    if (LA && RA)
      return false; // 4+ terms not a single MAC step
    if (LA) {
      InnerAdd = LA;
      Leaves = {LA->getOperand(0), LA->getOperand(1), R};
    } else if (RA) {
      InnerAdd = RA;
      Leaves = {L, RA->getOperand(0), RA->getOperand(1)};
    } else {
      Leaves = {L, R};
    }
  } else if (auto *Mul = dyn_cast<BinaryOperator>(Sum); Mul && Mul->getOpcode() == Instruction::Mul) {
    Leaves = {Mul};
  } else {
    return false;
  }

  // Locate the single mul i128 leaf.
  BinaryOperator *Mul = nullptr;
  SmallVector<Value *, 2> Rest;
  for (Value *V : Leaves) {
    if (auto *M = dyn_cast<BinaryOperator>(V); M && M->getOpcode() == Instruction::Mul && M->getParent() == BB) {
      if (Mul)
        return false; // two muls in one step
      if (M != Sum && !M->hasOneUse())
        return false; // product escapes step
      Mul = M;
    } else {
      Rest.push_back(V);
    }
  }
  if (!Mul)
    return false;

  auto Op0 = matchU64In128(Mul->getOperand(0));
  auto Op1 = matchU64In128(Mul->getOperand(1));
  if (!Op0 || !Op1)
    return false;

  Out = MacStep{};
  Out.Sum = Sum;
  Out.Mul = Mul;
  Out.InnerAdd = InnerAdd;

  if (FixedMult) {
    Value *Key = canonicalKey(*FixedMult);
    if (canonicalKey(*Op1) == Key) {
      Out.A = *Op0;
      Out.Mult = *Op1;
    } else if (canonicalKey(*Op0) == Key) {
      Out.A = *Op1;
      Out.Mult = *Op0;
    } else {
      return false;
    }
  } else {
    // Provisional orientation; step 1 disambiguates which operand is shared M.
    Out.A = *Op0;
    Out.Mult = *Op1;
  }

  // Match remaining 0..2 additive terms (acc and carry).
  U64In128 Zero;
  Zero.IsConst = true;
  Zero.ConstVal = 0;
  Zero.Wide = ConstantInt::get(Type::getInt128Ty(BB->getContext()), 0);
  Zero.Narrow = ConstantInt::get(Type::getInt64Ty(BB->getContext()), 0);

  if (PrevCarryShr) {
    // Must find PrevCarryShr among Rest.
    Value *AccVal = nullptr;
    bool FoundCarry = false;
    for (Value *V : Rest) {
      if (!FoundCarry && isCarryFrom(V, PrevCarryShr)) {
        FoundCarry = true;
        if (V != PrevCarryShr)
          Out.CarryWrap = cast<Instruction>(V);
      } else {
        if (AccVal)
          return false;
        AccVal = V;
      }
    }
    if (!FoundCarry)
      return false;
    if (AccVal) {
      auto Acc = matchU64In128(AccVal);
      if (!Acc)
        return false;
      Out.Acc = *Acc;
    } else {
      Out.Acc = Zero;
    }
    Out.Cin = Zero;
  } else {
    // Step 0: 0, 1, or 2 remaining terms -> (acc, cin).
    if (Rest.empty()) {
      Out.Acc = Zero;
      Out.Cin = Zero;
    } else if (Rest.size() == 1) {
      auto U = matchU64In128(Rest[0]);
      if (!U)
        return false;
      Out.Acc = *U;
      Out.Cin = Zero;
    } else {
      auto U = matchU64In128(Rest[0]);
      auto V = matchU64In128(Rest[1]);
      if (!U || !V)
        return false;
      Out.Acc = *U;
      Out.Cin = *V;
    }
  }

  return classifySumUsers(Sum, Out);
}

// Find the unique consumer step of `CarryShr` in `BB`, if any.
// Checks that `CarryShr` has NO escaping uses outside that consumer step.
Instruction *findCarryConsumerStep(Instruction *CarryShr, BasicBlock *BB) {
  if (!CarryShr || CarryShr->getParent() != BB)
    return nullptr;
  Value *CarryVal = CarryShr;
  if (!CarryShr->hasOneUse())
    return nullptr;
  Instruction *UserI = dyn_cast<Instruction>(*CarryShr->user_begin());
  if (!UserI || UserI->getParent() != BB)
    return nullptr;
  // Unwrap optional zext(trunc(CarryShr to i64) to i128)
  if (auto *Tr = dyn_cast<TruncInst>(UserI); Tr && Tr->getType()->isIntegerTy(64) && Tr->hasOneUse()) {
    if (auto *Zx = dyn_cast<ZExtInst>(*Tr->user_begin()); Zx && Zx->getType()->isIntegerTy(128) && Zx->getParent() == BB && Zx->hasOneUse()) {
      CarryVal = Zx;
      UserI = dyn_cast<Instruction>(*Zx->user_begin());
      if (!UserI || UserI->getParent() != BB)
        return nullptr;
    }
  }
  (void)CarryVal;
  auto *Add1 = dyn_cast<BinaryOperator>(UserI);
  if (!Add1 || Add1->getOpcode() != Instruction::Add || !Add1->getType()->isIntegerTy(128))
    return nullptr;
  // Add1 could either be the step's top-level Sum or its single-use InnerAdd feeding Sum.
  if (Add1->hasOneUse()) {
    if (auto *Add2 = dyn_cast<BinaryOperator>(*Add1->user_begin());
        Add2 && Add2->getOpcode() == Instruction::Add && Add2->getParent() == BB && Add2->getType()->isIntegerTy(128)) {
      return Add2;
    }
  }
  return Add1;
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

// Compute instruction ordinal map within BB.
DenseMap<const Instruction *, unsigned> indexBlock(BasicBlock &BB) {
  DenseMap<const Instruction *, unsigned> Ord;
  unsigned Idx = 0;
  for (const Instruction &I : BB)
    Ord[&I] = Idx++;
  return Ord;
}

// Finalize contiguous memory metadata on a candidate row of width N in {4, 6, 8}.
void analyzeRowMemory(UnrolledRow &Row, const DataLayout &DL) {
  const unsigned N = Row.Width;
  // For step 0, if both Acc and Cin are non-zero, align Acc with the contiguous base of Acc[1..N-1] if applicable!
  if (N >= 2 && !Row.Steps[0].Cin.isZero() && !Row.Steps[0].Acc.isZero()) {
    SmallVector<Value *, kMaxLimbs> Try1, Try2;
    Try1.push_back(Row.Steps[0].Acc.Narrow);
    Try2.push_back(Row.Steps[0].Cin.Narrow);
    for (unsigned K = 1; K < N; ++K) {
      Try1.push_back(Row.Steps[K].Acc.Narrow);
      Try2.push_back(Row.Steps[K].Acc.Narrow);
    }
    if (!detectContiguousLoads(Try1, Row.BB, DL).Valid && detectContiguousLoads(Try2, Row.BB, DL).Valid) {
      std::swap(Row.Steps[0].Acc, Row.Steps[0].Cin);
      Row.CarryIn = Row.Steps[0].Cin;
    }
  }

  Row.HasAccOrCarry = !Row.CarryIn.isZero();
  SmallVector<Value *, kMaxLimbs> AVals, AccVals;
  for (unsigned K = 0; K < N; ++K) {
    if (!Row.Steps[K].Acc.isZero())
      Row.HasAccOrCarry = true;
    AVals.push_back(Row.Steps[K].A.Narrow);
    AccVals.push_back(Row.Steps[K].Acc.Narrow);
  }

  Row.ContigA = detectContiguousLoads(AVals, Row.BB, DL);
  // Also allow A loads that live in a dominating block (e.g. hoisted into preheader by LICM / Clang!)
  if (!Row.ContigA.Valid)
    Row.ContigA = detectContiguousLoads(AVals, /*BB=*/nullptr, DL);

  Row.ContigAcc = detectContiguousLoads(AccVals, Row.BB, DL);
  Row.ContigStores = detectContiguousStores(Row, DL);

  // Determine exact span [FirstInst, LastInst] in BB.
  auto Ord = indexBlock(*Row.BB);
  unsigned MinOrd = UINT_MAX, MaxOrd = 0;
  auto Note = [&](Instruction *I) {
    if (!I || I->getParent() != Row.BB)
      return;
    unsigned O = Ord.lookup(I);
    if (O < MinOrd) {
      MinOrd = O;
      Row.FirstInst = I;
    }
    if (O > MaxOrd) {
      MaxOrd = O;
      Row.LastInst = I;
    }
  };
  for (const MacStep &St : Row.Steps) {
    Note(St.Sum);
    Note(St.Mul);
    Note(St.InnerAdd);
    Note(St.CarryShr);
    Note(St.CarryWrap);
    for (TruncInst *Tr : St.LowTruncs) Note(Tr);
    for (BinaryOperator *M : St.LowMasks) Note(M);
  }
  if (Row.ContigStores.Valid) {
    for (Instruction *SI : Row.ContigStores.Insts) Note(SI);
  }

  // Check if this is a clean MemoryRow: ContigA (same BB or preheader) + ContigAcc (same BB) + ContigStores (same BB) on same [RootY + Off0].
  Row.IsMemoryRow = false;
  if (Row.ContigA.Valid && Row.ContigAcc.Valid && Row.ContigStores.Valid &&
      Row.ContigAcc.BaseKey.sameBase(Row.ContigStores.BaseKey) &&
      Row.ContigAcc.BaseKey.Offset == Row.ContigStores.BaseKey.Offset) {
    // Check that acc_k loads have no uses outside this row (so removing them is safe).
    SmallPtrSet<const Instruction *, 32> RowInternal;
    for (const MacStep &St : Row.Steps) {
      RowInternal.insert(St.Sum);
      RowInternal.insert(St.Mul);
      if (St.InnerAdd) RowInternal.insert(St.InnerAdd);
      if (auto *Z = dyn_cast_or_null<Instruction>(St.Acc.Wide)) RowInternal.insert(Z);
      if (auto *Z = dyn_cast_or_null<Instruction>(St.A.Wide)) RowInternal.insert(Z);
      if (St.CarryShr) RowInternal.insert(St.CarryShr);
      if (St.CarryWrap) RowInternal.insert(St.CarryWrap);
      for (TruncInst *Tr : St.LowTruncs) RowInternal.insert(Tr);
      for (BinaryOperator *Mk : St.LowMasks) RowInternal.insert(Mk);
    }
    if (Instruction *FinalShr = Row.Steps[Row.Width - 1].CarryShr) {
      for (User *U : FinalShr->users()) {
        if (auto *Tr = dyn_cast<TruncInst>(U); Tr && Tr->getType()->isIntegerTy(64) && Tr->getParent() == Row.BB)
          RowInternal.insert(Tr);
      }
    }
    for (Instruction *SI : Row.ContigStores.Insts) RowInternal.insert(SI);

    bool CleanAcc = true;
    for (Instruction *LI : Row.ContigAcc.Insts) {
      Note(LI);
      for (User *U : LI->users()) {
        auto *UI = dyn_cast<Instruction>(U);
        if (!UI || !RowInternal.count(UI)) {
          CleanAcc = false;
          break;
        }
      }
      if (!CleanAcc) break;
    }
    for (Instruction *LI : Row.ContigA.Insts) {
      if (LI->getParent() == Row.BB)
        Note(LI);
    }

    // Check no foreign memory-writing / throwing / volatile instructions inside [FirstInst .. LastInst].
    bool CleanSpan = CleanAcc && Row.FirstInst && Row.LastInst;
    if (CleanSpan) {
      SmallPtrSet<const Instruction *, 16> OwnStores(Row.ContigStores.Insts.begin(), Row.ContigStores.Insts.end());
      SmallPtrSet<const Instruction *, 16> OwnLoads;
      for (Instruction *I : Row.ContigAcc.Insts) OwnLoads.insert(I);
      for (Instruction *I : Row.ContigA.Insts) OwnLoads.insert(I);
      for (auto It = Row.FirstInst->getIterator(), End = std::next(Row.LastInst->getIterator()); It != End; ++It) {
        const Instruction &I = *It;
        if (OwnStores.count(&I) || OwnLoads.count(&I) || RowInternal.count(&I) || isHarmlessIntrinsic(I))
          continue;
        if (I.mayWriteToMemory() || I.mayThrow() || !I.willReturn() || isa<CallBase>(&I)) {
          CleanSpan = false;
          break;
        }
        if (auto *LI = dyn_cast<LoadInst>(&I); LI && !LI->isSimple()) {
          CleanSpan = false;
          break;
        }
      }
    }
    Row.IsMemoryRow = CleanSpan;
  }
}

// Discover all non-overlapping N-limb (N in {4, 6, 8}) unrolled MAC rows in `BB`.
SmallVector<UnrolledRow, 8> findUnrolledRows(BasicBlock &BB, unsigned OnlyWidth = 0) {
  SmallVector<UnrolledRow, 8> Out;
  const DataLayout &DL = BB.getModule()->getDataLayout();

  // Collect all candidate MAC step sums in BB and index carry links.
  DenseSet<Instruction *> Consumed;
  SmallVector<Instruction *, 32> CandidateStarts;
  DenseSet<Instruction *> HasPred;

  // First pass: find all lshr i128 X, 64 -> consumer step links inside BB.
  DenseMap<Instruction *, Instruction *> NextStepOf;
  for (Instruction &I : BB) {
    auto *BO = dyn_cast<BinaryOperator>(&I);
    if (!BO || BO->getOpcode() != Instruction::LShr || !BO->getType()->isIntegerTy(128) || !isShift64(BO->getOperand(1)))
      continue;
    auto *Prod = dyn_cast<Instruction>(BO->getOperand(0));
    if (!Prod || Prod->getParent() != &BB)
      continue;
    if (Instruction *Next = findCarryConsumerStep(BO, &BB)) {
      if (Next != Prod && !NextStepOf.count(Prod)) {
        NextStepOf[Prod] = Next;
        HasPred.insert(Next);
      }
    }
  }

  // Walk all chain heads (in program order) that have at least one successor.
  for (Instruction &I : BB) {
    if (!NextStepOf.count(&I) || HasPred.count(&I) || Consumed.count(&I))
      continue;
    // Collect maximal chain S_0, S_1, ...
    SmallVector<Instruction *, 16> Chain;
    SmallPtrSet<Instruction *, 16> Seen;
    for (Instruction *Cur = &I; Cur && Seen.insert(Cur).second; ) {
      Chain.push_back(Cur);
      auto It = NextStepOf.find(Cur);
      Cur = It != NextStepOf.end() ? It->second : nullptr;
      if (Chain.size() >= 32)
        break;
    }
    if (Chain.size() < 4)
      continue;

    // Parse step 0 and step 1 to identify the shared multiplier M.
    MacStep S0, S1a, S1b;
    if (!parseMacStep(Chain[0], &BB, /*PrevCarryShr=*/nullptr, /*FixedMult=*/nullptr, S0) || !S0.CarryShr)
      continue;

    U64In128 SharedMult;
    bool FoundMult = false;
    // Try both operands of S0.Mul as the shared multiplier.
    for (unsigned Cand = 0; Cand < 2; ++Cand) {
      U64In128 TryM = Cand == 0 ? S0.Mult : S0.A;
      if (parseMacStep(Chain[1], &BB, S0.CarryShr, &TryM, S1a)) {
        SharedMult = TryM;
        if (Cand == 1)
          std::swap(S0.A, S0.Mult);
        FoundMult = true;
        break;
      }
    }
    if (!FoundMult)
      continue;

    SmallVector<MacStep, 16> Parsed;
    Parsed.push_back(S0);
    Parsed.push_back(S1a);
    for (size_t K = 2; K < Chain.size(); ++K) {
      MacStep Sk;
      if (!Parsed.back().CarryShr || !parseMacStep(Chain[K], &BB, Parsed.back().CarryShr, &SharedMult, Sk))
        break;
      Parsed.push_back(Sk);
    }

    // Partition Parsed into valid chunk widths in {8, 6, 4} (exact match when size is 4, 6, or 8).
    auto EmitChunk = [&](size_t Start, unsigned W) -> bool {
      if (OnlyWidth && W != OnlyWidth)
        return false;
      if (W != 4 && W != 6 && W != 8)
        return false;
      UnrolledRow Row;
      Row.BB = &BB;
      Row.Width = W;
      Row.Mult = SharedMult;
      if (Start == 0) {
        Row.CarryIn = Parsed[0].Cin;
      } else {
        // Carry-in is previous chunk's CarryShr
        U64In128 C;
        C.Wide = Parsed[Start - 1].CarryShr;
        Row.CarryIn = C;
      }
      for (unsigned K = 0; K < W; ++K) {
        Row.Steps.push_back(Parsed[Start + K]);
        Consumed.insert(Parsed[Start + K].Sum);
      }
      analyzeRowMemory(Row, DL);
      if (!Row.HasAccOrCarry)
        return false; // single-carry pure multiply (acc=0, cin=0): LLVM's mulx+add+adc is already optimal
      Out.push_back(std::move(Row));
      return true;
    };

    const size_t Total = Parsed.size();
    if (Total == 4 || Total == 6 || Total == 8) {
      EmitChunk(0, unsigned(Total));
    } else if (Total > 8) {
      // Greedily decompose into {8, 6, 4} chunks when cleanly divisible (e.g. 12 = 6+6 or 8+4, 16 = 8+8).
      size_t Pos = 0;
      while (Pos < Total) {
        const size_t Rem = Total - Pos;
        unsigned W = 0;
        if (OnlyWidth && Rem >= OnlyWidth)
          W = OnlyWidth;
        else if (Rem == 12)
          W = 6;
        else if (Rem >= 8 && (Rem - 8 == 0 || Rem - 8 >= 4))
          W = 8;
        else if (Rem == 6)
          W = 6;
        else if (Rem >= 4)
          W = 4;
        else
          break;
        EmitChunk(Pos, W);
        Pos += W;
      }
    }
  }
  return Out;
}

// -- Concrete self-check (defense-in-depth before any IR rewrite) -----------------------------------------------------

APInt evalConcreteI128(const Value *V, const DenseMap<const Value *, APInt> &Env) {
  if (auto It = Env.find(V); It != Env.end())
    return It->second;
  if (auto *C = dyn_cast<ConstantInt>(V))
    return C->getValue();
  auto *I = dyn_cast<Instruction>(V);
  if (!I)
    return APInt(1, 0);
  if (auto *Z = dyn_cast<ZExtInst>(I)) {
    APInt X = evalConcreteI128(Z->getOperand(0), Env);
    return X.zext(I->getType()->getIntegerBitWidth());
  }
  if (auto *T = dyn_cast<TruncInst>(I)) {
    APInt X = evalConcreteI128(T->getOperand(0), Env);
    return X.trunc(I->getType()->getIntegerBitWidth());
  }
  if (auto *BO = dyn_cast<BinaryOperator>(I)) {
    APInt L = evalConcreteI128(BO->getOperand(0), Env);
    APInt R = evalConcreteI128(BO->getOperand(1), Env);
    switch (BO->getOpcode()) {
    case Instruction::Add: return L + R;
    case Instruction::Mul: return L * R;
    case Instruction::And: return L & R;
    case Instruction::LShr: return L.lshr(R);
    default: break;
    }
  }
  return APInt(1, 0);
}

bool verifyRowConcrete(const UnrolledRow &Row) {
  const unsigned N = Row.Width;
  if (N != 4 && N != 6 && N != 8)
    return false;
  if (Row.Steps.size() != N)
    return false;

  static const uint64_t Edges[] = {0ULL, 1ULL, 2ULL, 0x7fffffffffffffffULL, 0x8000000000000000ULL,
                                   0xfffffffffffffffeULL, 0xffffffffffffffffULL};
  std::mt19937_64 Rng(20261223ULL ^ (uint64_t(N) * 0x9e3779b97f4a7c15ULL));

  auto RunTrial = [&](uint64_t MVal, uint64_t CinVal, const std::array<uint64_t, kMaxLimbs> &AVals,
                      const std::array<uint64_t, kMaxLimbs> &AccVals) -> bool {
    DenseMap<const Value *, APInt> Env;
    auto Bind = [&](const U64In128 &U, uint64_t &Val) {
      if (U.IsConst) {
        Val = U.ConstVal;
        return;
      }
      Value *Key = canonicalKey(U);
      // If two operands share the exact same SSA value (e.g. squaring a * a or a_i == m), keep consistent value!
      if (auto It = Env.find(Key); It != Env.end()) {
        Val = It->second.getZExtValue();
      } else {
        Env[Key] = APInt(64, Val);
      }
      if (!U.Narrow) {
        // U.Wide is And(x, mask64) or LShr(x, 64)
        Env[U.Wide] = APInt(128, Val);
      }
    };

    Bind(Row.Mult, MVal);
    Bind(Row.CarryIn, CinVal);
    std::array<uint64_t, kMaxLimbs> A = AVals, Acc = AccVals;
    for (unsigned K = 0; K < N; ++K) {
      Bind(Row.Steps[K].A, A[K]);
      Bind(Row.Steps[K].Acc, Acc[K]);
    }

    APInt C(128, CinVal);
    APInt M128(128, MVal);
    for (unsigned K = 0; K < N; ++K) {
      const MacStep &St = Row.Steps[K];
      APInt GotSum = evalConcreteI128(St.Sum, Env);
      if (GotSum.getBitWidth() != 128)
        return false;
      APInt WantSum = APInt(128, A[K]) * M128 + APInt(128, Acc[K]) + C;
      if (GotSum != WantSum)
        return false;
      Env[St.Sum] = GotSum;
      for (TruncInst *Tr : St.LowTruncs) {
        APInt GotLo = evalConcreteI128(Tr, Env);
        if (GotLo.getBitWidth() != 64 || GotLo != WantSum.trunc(64))
          return false;
        Env[Tr] = GotLo;
      }
      for (BinaryOperator *Mk : St.LowMasks) {
        APInt GotMk = evalConcreteI128(Mk, Env);
        if (GotMk.getBitWidth() != 128 || GotMk != WantSum.trunc(64).zext(128))
          return false;
        Env[Mk] = GotMk;
      }
      C = WantSum.lshr(64);
      if (St.CarryShr) {
        APInt GotC = evalConcreteI128(St.CarryShr, Env);
        if (GotC.getBitWidth() != 128 || GotC != C)
          return false;
        Env[St.CarryShr] = GotC;
      }
    }
    return true;
  };

  // Structured edge cases (all-0, all-1, all-UINT64_MAX carry saturation, alternating 0/MAX)
  for (uint64_t E : Edges) {
    std::array<uint64_t, kMaxLimbs> A{}, Acc{};
    A.fill(E);
    Acc.fill(E);
    if (!RunTrial(E, E, A, Acc))
      return false;
  }
  {
    std::array<uint64_t, kMaxLimbs> A{}, Acc{};
    for (unsigned K = 0; K < N; ++K) {
      A[K] = (K & 1) ? UINT64_MAX : 0ULL;
      Acc[K] = (K & 1) ? 0ULL : UINT64_MAX;
    }
    if (!RunTrial(UINT64_MAX, 1ULL, A, Acc))
      return false;
  }
  // 512 deterministic PRNG trials (mixed random + edge values)
  auto Sample = [&]() -> uint64_t { return (Rng() & 3) ? Rng() : Edges[Rng() % std::size(Edges)]; };
  for (unsigned T = 0; T < 512; ++T) {
    std::array<uint64_t, kMaxLimbs> A{}, Acc{};
    for (unsigned K = 0; K < N; ++K) {
      A[K] = Sample();
      Acc[K] = Sample();
    }
    if (!RunTrial(Sample(), Sample(), A, Acc))
      return false;
  }
  return true;
}

// -- Helpers for IR materialization & cleanup -------------------------------------------------------------------------

Value *materializeU64(IRBuilder<> &B, const U64In128 &U) {
  if (U.Narrow)
    return U.Narrow;
  return B.CreateTrunc(U.Wide, B.getInt64Ty());
}

AllocaInst *createEntryAlloca(Function &F, Type *Ty, const Twine &Name) {
  IRBuilder<> EB(&F.getEntryBlock(), F.getEntryBlock().getFirstInsertionPt());
  return EB.CreateAlloca(Ty, nullptr, Name);
}

// Replace uses of `Row`'s outputs with `(Outs[0..N-1], CarryOut)` and erase now-dead row instructions.
void replaceRowOutputsAndClean(const UnrolledRow &Row, IRBuilder<> &B,
                               ArrayRef<Value *> Outs, Value *CarryOut, bool EraseStores) {
  const unsigned N = Row.Width;
  Type *I128 = B.getInt128Ty();
  SmallVector<Instruction *, 64> MaybeDead;

  if (EraseStores && Row.ContigStores.Valid) {
    for (Instruction *SI : Row.ContigStores.Insts)
      SI->eraseFromParent();
  }

  // Replace outputs (note: Outs may be empty for MemoryRow where kernel wrote directly to [PtrY + 8*k]).
  for (unsigned K = 0; K < N; ++K) {
    const MacStep &St = Row.Steps[K];
    if (!Outs.empty()) {
      for (TruncInst *Tr : St.LowTruncs) {
        Tr->replaceAllUsesWith(Outs[K]);
        MaybeDead.push_back(Tr);
      }
      if (!St.LowMasks.empty()) {
        Value *WideOut = B.CreateZExt(Outs[K], I128);
        for (BinaryOperator *Mk : St.LowMasks) {
          Mk->replaceAllUsesWith(WideOut);
          MaybeDead.push_back(Mk);
        }
      }
    } else {
      for (TruncInst *Tr : St.LowTruncs) MaybeDead.push_back(Tr);
      for (BinaryOperator *Mk : St.LowMasks) MaybeDead.push_back(Mk);
    }
  }

  // Replace final carry-out uses.
  if (Instruction *FinalShr = Row.Steps[N - 1].CarryShr) {
    SmallVector<TruncInst *, 2> FinalTruncs;
    SmallVector<Use *, 4> WideUses;
    for (Use &U : llvm::make_early_inc_range(FinalShr->uses())) {
      if (auto *Tr = dyn_cast<TruncInst>(U.getUser()); Tr && Tr->getType()->isIntegerTy(64))
        FinalTruncs.push_back(Tr);
      else
        WideUses.push_back(&U);
    }
    for (TruncInst *Tr : FinalTruncs) {
      Tr->replaceAllUsesWith(CarryOut);
      MaybeDead.push_back(Tr);
    }
    if (!WideUses.empty()) {
      Value *WideC = B.CreateZExt(CarryOut, I128);
      for (Use *U : WideUses)
        U->set(WideC);
    }
    MaybeDead.push_back(FinalShr);
  }

  // Collect dead arithmetic in reverse dependency order.
  for (int K = int(N) - 1; K >= 0; --K) {
    const MacStep &St = Row.Steps[K];
    if (St.CarryShr && K < int(N) - 1) MaybeDead.push_back(St.CarryShr);
    if (St.CarryWrap) MaybeDead.push_back(St.CarryWrap);
    MaybeDead.push_back(St.Sum);
    if (St.InnerAdd) MaybeDead.push_back(St.InnerAdd);
    MaybeDead.push_back(St.Mul);
    if (auto *I = dyn_cast_or_null<Instruction>(St.Acc.Wide)) MaybeDead.push_back(I);
    if (auto *I = dyn_cast_or_null<Instruction>(St.A.Wide)) MaybeDead.push_back(I);
  }
  if (EraseStores) {
    for (Instruction *LI : Row.ContigAcc.Insts) MaybeDead.push_back(LI);
    for (Instruction *LI : Row.ContigA.Insts) {
      if (LI->getParent() == Row.BB)
        MaybeDead.push_back(LI);
    }
  }

  // Iteratively erase any instruction whose uses are now empty (handles zext/trunc/gep cleanup safely).
  SmallPtrSet<Instruction *, 32> Seen;
  SmallVector<Instruction *, 64> Work;
  for (Instruction *I : MaybeDead)
    if (I && Seen.insert(I).second)
      Work.push_back(I);
  bool Progress = true;
  while (Progress) {
    Progress = false;
    for (size_t I = 0; I < Work.size(); ++I) {
      Instruction *Inst = Work[I];
      if (!Inst)
        continue;
      if (Inst->use_empty() && !Inst->mayHaveSideEffects()) {
        Inst->eraseFromParent();
        Work[I] = nullptr;
        Progress = true;
      }
    }
  }
}

// -- Emit Pure-SSA / Hybrid ADX+BMI2 lowering for a single row --------------------------------------------------------

// Build exact N-limb (N in {4, 6}) register-allocated ADX/BMI2 InlineAsm:
//   xor $zero, $zero
//   for k = 0..N-1:
//     adcx $out_k, $cout
//     mulx $cout, $lo, <a_k or qword ptr [$ptr_a + 8*k]>
//     adox $out_k, $lo
//   adcx $cout, $zero
//   adox $cout, $zero
std::pair<SmallVector<Value *, kMaxLimbs>, Value *>
emitSsaAdxInlineAsm(IRBuilder<> &B, unsigned N, ArrayRef<Value *> AccVals, Value *M, Value *CarryIn,
                    Value *PtrA, ArrayRef<Value *> AVals) {
  LLVMContext &Ctx = B.getContext();
  Type *I64 = B.getInt64Ty();
  const bool UsePtrA = (PtrA != nullptr);

  // Outputs: out[0..N-1] (0..N-1), cout (N), t_lo (N+1), t_zero (N+2) -> total N+3 outputs.
  SmallVector<Type *, 12> RetTys(N + 3, I64);
  StructType *RetTy = StructType::get(Ctx, RetTys);

  SmallVector<Type *, 16> ArgTys;
  SmallVector<Value *, 16> Args;
  std::string Constraints;
  for (unsigned K = 0; K < N + 3; ++K) {
    if (K > 0) Constraints += ",";
    Constraints += "=&r";
  }
  // Tied acc inputs 0..N-1
  for (unsigned K = 0; K < N; ++K) {
    Constraints += "," + std::to_string(K);
    ArgTys.push_back(I64);
    Args.push_back(AccVals[K]);
  }
  // Multiplier in {rdx}
  const unsigned MultOpIdx = N + 3 + N;
  (void)MultOpIdx;
  Constraints += ",{rdx}";
  ArgTys.push_back(I64);
  Args.push_back(M);

  const unsigned FirstAOpIdx = N + 3 + N + 1;
  if (UsePtrA) {
    Constraints += ",r";
    ArgTys.push_back(B.getPtrTy());
    Args.push_back(PtrA);
  } else {
    for (unsigned K = 0; K < N; ++K) {
      Constraints += ",rm";
      ArgTys.push_back(I64);
      Args.push_back(AVals[K]);
    }
  }
  // Tied carry_in -> cout (output index N)
  Constraints += "," + std::to_string(N);
  ArgTys.push_back(I64);
  Args.push_back(CarryIn);

  // Exact clobbers (include ~{memory} whenever reading qword ptr [$ptr_a + ...]).
  Constraints += ",~{cc},~{dirflag},~{fpsr},~{flags}";
  if (UsePtrA)
    Constraints += ",~{memory}";

  const std::string Cout = "$" + std::to_string(N);
  const std::string TLo = "$" + std::to_string(N + 1);
  const std::string TZero = "$" + std::to_string(N + 2);
  std::string Asm;
  Asm += "xor " + TZero + ", " + TZero + "\n";
  for (unsigned K = 0; K < N; ++K) {
    const std::string OutK = "$" + std::to_string(K);
    std::string SrcA;
    if (UsePtrA) {
      if (K == 0)
        SrcA = "qword ptr [$" + std::to_string(FirstAOpIdx) + "]";
      else
        SrcA = "qword ptr [$" + std::to_string(FirstAOpIdx) + " + " + std::to_string(8 * K) + "]";
    } else {
      SrcA = "$" + std::to_string(FirstAOpIdx + K);
    }
    Asm += "adcx " + OutK + ", " + Cout + "\n";
    Asm += "mulx " + Cout + ", " + TLo + ", " + SrcA + "\n";
    Asm += "adox " + OutK + ", " + TLo + "\n";
  }
  Asm += "adcx " + Cout + ", " + TZero + "\n";
  Asm += "adox " + Cout + ", " + TZero;

  FunctionType *FT = FunctionType::get(RetTy, ArgTys, false);
  InlineAsm *IA = InlineAsm::get(FT, Asm, Constraints, /*hasSideEffects=*/UsePtrA, /*isAlignStack=*/false, InlineAsm::AD_Intel);
  CallInst *Call = B.CreateCall(FT, IA, Args);
  if (UsePtrA) {
    Call->setOnlyReadsMemory();
    Call->setDoesNotThrow();
    Call->addFnAttr(Attribute::WillReturn);
  }

  SmallVector<Value *, kMaxLimbs> Outs;
  for (unsigned K = 0; K < N; ++K)
    Outs.push_back(B.CreateExtractValue(Call, K));
  Value *CarryOut = B.CreateExtractValue(Call, N);
  return {std::move(Outs), CarryOut};
}

// Stack-bridged lowering for N = 8 SSA rows (or fallback when high register pressure):
// stores acc[0..N-1] (and a[0..N-1] if non-contiguous) to entry-block stack buffers and
// calls the zero-spill proved COMDAT leaf kernel evis_limbs_unrolled_u{N}_<hash>.
std::pair<SmallVector<Value *, kMaxLimbs>, Value *>
emitStackBridgedKernel(IRBuilder<> &B, Function &F, unsigned N, ArrayRef<Value *> AccVals,
                       Value *M, Value *CarryIn, Value *PtrA, ArrayRef<Value *> AVals) {
  Type *I64 = B.getInt64Ty();
  ArrayType *BufTy = ArrayType::get(I64, N);
  AllocaInst *TmpY = createEntryAlloca(F, BufTy, "evis.limbs.y");
  for (unsigned K = 0; K < N; ++K) {
    Value *Slot = B.CreateConstInBoundsGEP2_64(BufTy, TmpY, 0, K);
    B.CreateAlignedStore(AccVals[K], Slot, Align(8));
  }
  Value *AArg = PtrA;
  if (!AArg) {
    AllocaInst *TmpA = createEntryAlloca(F, BufTy, "evis.limbs.a");
    for (unsigned K = 0; K < N; ++K) {
      Value *Slot = B.CreateConstInBoundsGEP2_64(BufTy, TmpA, 0, K);
      B.CreateAlignedStore(AVals[K], Slot, Align(8));
    }
    AArg = TmpA;
  }
  Function *K = unrolledMulAccKernel(*F.getParent(), N);
  Value *CarryOut = B.CreateCall(K, {TmpY, AArg, M, CarryIn});
  SmallVector<Value *, kMaxLimbs> Outs;
  for (unsigned KIdx = 0; KIdx < N; ++KIdx) {
    Value *Slot = B.CreateConstInBoundsGEP2_64(BufTy, TmpY, 0, KIdx);
    Outs.push_back(B.CreateAlignedLoad(I64, Slot, Align(8)));
  }
  return {std::move(Outs), CarryOut};
}

// Check if `A` and `Y` (each 8*N bytes) are statically known NoAlias or equal.
enum class AliasKind { StaticSafe, NeedsGuard };

AliasKind checkAlias(Value *PtrY, Value *PtrA, unsigned N, AAResults *AA, bool SameBlockA) {
  if (SameBlockA && PtrY == PtrA)
    return AliasKind::StaticSafe;
  if (AA) {
    const LocationSize Sz = LocationSize::precise(uint64_t(N) * 8);
    if (AA->isNoAlias(MemoryLocation(PtrY, Sz), MemoryLocation(PtrA, Sz)))
      return AliasKind::StaticSafe;
  }
  return AliasKind::NeedsGuard;
}

// Check if a MemoryRow can be split cleanly into Head -> (Fast | Slow) -> Merge for a runtime alias guard.
// Returns the new Merge block (where remaining rows continue) on success, or nullptr if lowering failed.
BasicBlock *lowerRowMemory(const UnrolledRow &Row, AAResults *AA, std::string &Why) {
  BasicBlock *BB = Row.BB;
  Function &F = *BB->getParent();
  Module &M = *F.getParent();
  if (!M.getTargetTriple().isOSBinFormatELF()) {
    Why = "not an ELF target";
    return nullptr;
  }
  const unsigned N = Row.Width;
  Value *PtrY = Row.ContigStores.Base;
  Value *PtrA = Row.ContigA.Base;
  const bool SameBlockA = all_of(Row.ContigA.Insts, [&](Instruction *LI) { return LI->getParent() == BB; });
  const AliasKind AK = checkAlias(PtrY, PtrA, N, AA, SameBlockA);

  // Collect every instruction in BB strictly inside [FirstInst .. LastInst] that is NOT part of the row.
  SmallPtrSet<const Instruction *, 32> RowInsts;
  for (const MacStep &St : Row.Steps) {
    RowInsts.insert(St.Sum);
    RowInsts.insert(St.Mul);
    if (St.InnerAdd) RowInsts.insert(St.InnerAdd);
    if (St.CarryShr) RowInsts.insert(St.CarryShr);
    if (St.CarryWrap) RowInsts.insert(St.CarryWrap);
    for (TruncInst *Tr : St.LowTruncs) RowInsts.insert(Tr);
    for (BinaryOperator *Mk : St.LowMasks) RowInsts.insert(Mk);
    if (auto *I = dyn_cast_or_null<Instruction>(St.Acc.Wide); I && I->getParent() == BB) RowInsts.insert(I);
    if (auto *I = dyn_cast_or_null<Instruction>(St.A.Wide); I && I->getParent() == BB) RowInsts.insert(I);
  }
  // Include i64 truncations of the final carry that live inside [FirstInst .. LastInst].
  if (Instruction *FinalShr = Row.Steps[N - 1].CarryShr) {
    for (User *U : FinalShr->users()) {
      if (auto *Tr = dyn_cast<TruncInst>(U); Tr && Tr->getType()->isIntegerTy(64) && Tr->getParent() == BB)
        RowInsts.insert(Tr);
    }
  }
  for (Instruction *LI : Row.ContigAcc.Insts) RowInsts.insert(LI);
  for (Instruction *LI : Row.ContigA.Insts) {
    if (LI->getParent() == BB)
      RowInsts.insert(LI);
  }
  for (Instruction *SI : Row.ContigStores.Insts) RowInsts.insert(SI);

  // Ensure PtrY, PtrA, Mult, CarryIn are available before FirstInst (or hoist pure GEPs before FirstInst).
  auto Ord = indexBlock(*BB);
  const unsigned FirstOrd = Ord.lookup(Row.FirstInst);
  const unsigned LastOrd = Ord.lookup(Row.LastInst);

  // Check if any foreign instruction in [FirstInst..LastInst] uses a value from RowInsts.
  SmallVector<Instruction *, 16> HoistBefore;
  for (auto It = Row.FirstInst->getIterator(), End = std::next(Row.LastInst->getIterator()); It != End; ++It) {
    Instruction *I = &*It;
    if (RowInsts.count(I))
      continue;
    if (I->mayReadOrWriteMemory() || I->mayThrow() || !I->willReturn()) {
      Why = "intervening memory/side-effect instruction inside unrolled limb row";
      return nullptr;
    }
    for (Value *Op : I->operands()) {
      if (auto *OpI = dyn_cast<Instruction>(Op); OpI && RowInsts.count(OpI)) {
        Why = "intervening instruction depends on unrolled limb row";
        return nullptr;
      }
    }
    HoistBefore.push_back(I);
  }

  // Verify M and CarryIn (and PtrY, PtrA) are defined outside BB, before FirstInst, or in HoistBefore.
  auto AvailableBeforeFirst = [&](Value *V) -> bool {
    auto *I = dyn_cast_or_null<Instruction>(V);
    if (!I || I->getParent() != BB)
      return true;
    const unsigned O = Ord.lookup(I);
    return O < FirstOrd || (O <= LastOrd && is_contained(HoistBefore, I));
  };
  Value *MultVal = Row.Mult.Narrow ? Row.Mult.Narrow : Row.Mult.Wide;
  Value *CinVal = Row.CarryIn.Narrow ? Row.CarryIn.Narrow : Row.CarryIn.Wide;
  if (!AvailableBeforeFirst(PtrY) || !AvailableBeforeFirst(PtrA) || !AvailableBeforeFirst(MultVal) || !AvailableBeforeFirst(CinVal)) {
    // Also allow pure single-use zext/trunc/gep feeding Mult/Cin if defined before FirstInst.
    Why = "row inputs do not dominate start of unrolled limb row";
    return nullptr;
  }

  // Verify no instruction in [FirstInst..LastInst] escapes past LastInst except FinalShr / its i64 truncs.
  // (Prevents broken SSA dominance across the Fast/Slow diamond if e.g. a_k loads are reused by a later row.)
  Instruction *FinalShr = Row.Steps[N - 1].CarryShr;
  SmallPtrSet<const Instruction *, 4> AllowedEscapes;
  if (FinalShr) {
    AllowedEscapes.insert(FinalShr);
    for (User *U : FinalShr->users()) {
      if (auto *Tr = dyn_cast<TruncInst>(U); Tr && Tr->getType()->isIntegerTy(64))
        AllowedEscapes.insert(Tr);
    }
  }
  if (AK == AliasKind::NeedsGuard) {
    for (auto It = Row.FirstInst->getIterator(), End = std::next(Row.LastInst->getIterator()); It != End; ++It) {
      const Instruction *I = &*It;
      if (is_contained(HoistBefore, I) || AllowedEscapes.count(I))
        continue;
      for (const User *U : I->users()) {
        const auto *UI = dyn_cast<Instruction>(U);
        if (!UI || UI->getParent() != BB || Ord.lookup(UI) > LastOrd || is_contained(HoistBefore, UI)) {
          Why = "value inside guarded unrolled limb row escapes past row";
          return nullptr;
        }
      }
    }
  }

  // Move any pure non-row instructions (e.g. GEPs for subsequent accesses) before FirstInst.
  for (Instruction *I : HoistBefore)
    I->moveBefore(Row.FirstInst->getIterator());

  DebugLoc Where = Row.LastInst->getDebugLoc();
  Function *Kernel = unrolledMulAccKernel(M, N);

  if (AK == AliasKind::StaticSafe) {
    IRBuilder<> B(Row.LastInst);
    B.SetCurrentDebugLocation(Where);
    Value *M64 = materializeU64(B, Row.Mult);
    Value *C64 = materializeU64(B, Row.CarryIn);
    CallInst *CarryOut = B.CreateCall(Kernel, {PtrY, PtrA, M64, C64});
    replaceRowOutputsAndClean(Row, B, /*Outs=*/{}, CarryOut, /*EraseStores=*/true);
    return BB;
  }

  // Dynamic alias guard: Head -> (Ok ? Fast : Slow) -> Merge.
  // Split Head right before FirstInst -> Slow; split Slow right after LastInst -> Merge.
  BasicBlock *Slow = BB->splitBasicBlock(Row.FirstInst, "evis.limbs.slow");
  BasicBlock *Merge = Slow->splitBasicBlock(std::next(Row.LastInst->getIterator()), "evis.limbs.merge");
  BasicBlock *Fast = BasicBlock::Create(F.getContext(), "evis.limbs.fast", &F, Merge);

  // Replace unconditional branch at end of Head (BB) with (PtrY == PtrA || apart(PtrY, 8*N, PtrA, 8*N)).
  Instruction *HeadBr = BB->getTerminator();
  IRBuilder<> HB(HeadBr);
  HB.SetCurrentDebugLocation(Where);
  Value *M64 = materializeU64(HB, Row.Mult);
  Value *C64 = materializeU64(HB, Row.CarryIn);
  Value *Bytes = HB.getInt64(uint64_t(N) * 8);
  Value *Apart = emitApart(HB, PtrY, Bytes, PtrA, Bytes);
  Value *Ok = SameBlockA ? HB.CreateOr(HB.CreateICmpEQ(PtrY, PtrA), Apart) : Apart;
  HB.CreateCondBr(Ok, Fast, Slow);
  HeadBr->eraseFromParent();

  // Fast block calls the zero-spill proved leaf kernel.
  IRBuilder<> FB(Fast);
  FB.SetCurrentDebugLocation(Where);
  Value *FastCarry = FB.CreateCall(Kernel, {PtrY, PtrA, M64, C64});
  FB.CreateBr(Merge);

  // Merge block: if FinalShr is used in Merge (or later), PHI-merge carry_out!
  if (Instruction *FinalShr = Row.Steps[N - 1].CarryShr) {
    SmallVector<TruncInst *, 2> SlowTruncs;
    SmallVector<Use *, 4> SlowWideUses;
    for (Use &U : FinalShr->uses()) {
      auto *UI = dyn_cast<Instruction>(U.getUser());
      if (auto *Tr = dyn_cast_or_null<TruncInst>(UI); Tr && Tr->getType()->isIntegerTy(64) && Tr->getParent() == Slow) {
        // Check if Tr itself is used outside Slow.
        bool UsedOutside = any_of(Tr->users(), [&](User *TU) {
          auto *TUI = dyn_cast<Instruction>(TU);
          return !TUI || TUI->getParent() != Slow;
        });
        if (UsedOutside)
          SlowTruncs.push_back(Tr);
      } else if (!UI || UI->getParent() != Slow) {
        SlowWideUses.push_back(&U);
      }
    }

    if (!SlowTruncs.empty() || !SlowWideUses.empty()) {
      IRBuilder<> MB(&Merge->front());
      MB.SetCurrentDebugLocation(Where);
      Value *SlowCarry64 = nullptr;
      if (!SlowTruncs.empty()) {
        SlowCarry64 = SlowTruncs[0];
      } else {
        IRBuilder<> SB(Slow->getTerminator());
        SlowCarry64 = SB.CreateTrunc(FinalShr, SB.getInt64Ty());
      }
      PHINode *CarryPhi = MB.CreatePHI(MB.getInt64Ty(), 2, "evis.limbs.carry");
      CarryPhi->addIncoming(FastCarry, Fast);
      CarryPhi->addIncoming(SlowCarry64, Slow);

      for (TruncInst *Tr : SlowTruncs) {
        for (Use &U : llvm::make_early_inc_range(Tr->uses())) {
          auto *UI = dyn_cast<Instruction>(U.getUser());
          if (UI == CarryPhi)
            continue;
          if (!UI || UI->getParent() != Slow)
            U.set(CarryPhi);
        }
      }
      if (!SlowWideUses.empty()) {
        // Insert zext after all PHIs in Merge.
        IRBuilder<> MZB(Merge, Merge->getFirstInsertionPt());
        Value *WidePhi = MZB.CreateZExt(CarryPhi, MZB.getInt128Ty());
        for (Use *U : SlowWideUses)
          U->set(WidePhi);
      }
    }
  }
  return Merge;
}

// Lower a Pure-SSA or Hybrid row (N in {4, 6, 8}) inside Row.BB.
// Handles both pure-SSA (all inputs dominate all output users) and hybrid rows where loads
// can be safely hoisted past the row's stores (statically alias-free via AA).
BasicBlock *lowerRowSSA(const UnrolledRow &Row, AAResults *AA, std::string &Why) {
  BasicBlock *BB = Row.BB;
  Function &F = *BB->getParent();
  const unsigned N = Row.Width;
  if (N == 8 && !F.getParent()->getTargetTriple().isOSBinFormatELF()) {
    Why = "8-limb SSA bridge requires ELF target";
    return nullptr;
  }

  // Collect all internal row instructions so we can distinguish external output users.
  SmallPtrSet<const Instruction *, 32> RowInternal;
  for (const MacStep &St : Row.Steps) {
    RowInternal.insert(St.Sum);
    RowInternal.insert(St.Mul);
    if (St.InnerAdd) RowInternal.insert(St.InnerAdd);
    if (St.CarryShr) RowInternal.insert(St.CarryShr);
    if (St.CarryWrap) RowInternal.insert(St.CarryWrap);
    for (TruncInst *Tr : St.LowTruncs) RowInternal.insert(Tr);
    for (BinaryOperator *Mk : St.LowMasks) RowInternal.insert(Mk);
    if (auto *I = dyn_cast_or_null<Instruction>(St.Acc.Wide); I && I->getParent() == BB && isa<ZExtInst>(I))
      RowInternal.insert(I);
    if (auto *I = dyn_cast_or_null<Instruction>(St.A.Wide); I && I->getParent() == BB && isa<ZExtInst>(I))
      RowInternal.insert(I);
  }

  auto Ord = indexBlock(*BB);

  // Find MinOutputUserOrd in BB (earliest instruction in BB consuming any row output).
  unsigned MinOutOrd = UINT_MAX;
  Instruction *MinOutInst = nullptr;
  auto NoteOutputUsers = [&](Value *V) {
    if (!V)
      return;
    for (User *U : V->users()) {
      auto *UI = dyn_cast<Instruction>(U);
      if (!UI || UI->getParent() != BB || RowInternal.count(UI) || isa<PHINode>(UI))
        continue;
      unsigned O = Ord.lookup(UI);
      if (O < MinOutOrd) {
        MinOutOrd = O;
        MinOutInst = UI;
      }
    }
  };
  for (unsigned K = 0; K < N; ++K) {
    for (TruncInst *Tr : Row.Steps[K].LowTruncs) NoteOutputUsers(Tr);
    for (BinaryOperator *Mk : Row.Steps[K].LowMasks) NoteOutputUsers(Mk);
  }
  if (Instruction *FinalShr = Row.Steps[N - 1].CarryShr) {
    for (User *U : FinalShr->users()) {
      auto *UI = dyn_cast<Instruction>(U);
      if (auto *Tr = dyn_cast_or_null<TruncInst>(UI); Tr && Tr->getType()->isIntegerTy(64))
        NoteOutputUsers(Tr);
      else if (UI && UI->getParent() == BB && !RowInternal.count(UI) && !isa<PHINode>(UI)) {
        unsigned O = Ord.lookup(UI);
        if (O < MinOutOrd) {
          MinOutOrd = O;
          MinOutInst = UI;
        }
      }
    }
  }
  if (!MinOutInst)
    MinOutInst = Row.LastInst ? Row.LastInst : BB->getTerminator();

  // Gather all required input values in BB.
  SmallVector<Value *, 20> RequiredInputs;
  auto AddInput = [&](const U64In128 &U) {
    if (U.IsConst)
      return;
    RequiredInputs.push_back(U.Narrow ? U.Narrow : U.Wide);
  };
  AddInput(Row.Mult);
  AddInput(Row.CarryIn);
  for (unsigned K = 0; K < N; ++K) {
    AddInput(Row.Steps[K].A);
    AddInput(Row.Steps[K].Acc);
  }

  // Determine which required inputs (and their pure address-computation chains) sit AFTER MinOutInst.
  SmallVector<Instruction *, 32> NeedHoist;
  SmallPtrSet<Instruction *, 32> HoistSet;
  const unsigned OutOrd = Ord.lookup(MinOutInst);

  std::function<bool(Instruction *)> CollectHoist = [&](Instruction *I) -> bool {
    if (!I || I->getParent() != BB)
      return true;
    if (Ord.lookup(I) < OutOrd)
      return true;
    if (HoistSet.count(I))
      return true;
    if (RowInternal.count(I))
      return false; // cyclic dependency on row output!
    if (isa<PHINode>(I))
      return false;
    if (auto *LI = dyn_cast<LoadInst>(I)) {
      if (!LI->isSimple())
        return false;
      // Verify LI does not alias ANY memory-writing instruction in [MinOutInst .. LI).
      const DataLayout &DL = F.getParent()->getDataLayout();
      for (auto It = MinOutInst->getIterator(), End = LI->getIterator(); It != End; ++It) {
        if (!It->mayWriteToMemory())
          continue;
        if (auto *SI = dyn_cast<StoreInst>(&*It); SI && LI->getType()->isIntegerTy(64) && SI->getValueOperand()->getType()->isIntegerTy(64)) {
          if (!provablyNoAlias8(LI->getPointerOperand(), SI->getPointerOperand(), AA, DL))
            return false;
        } else if (auto *SI = dyn_cast<StoreInst>(&*It); SI && AA) {
          if (!AA->isNoAlias(MemoryLocation::get(LI), MemoryLocation::get(SI)))
            return false;
        } else {
          return false;
        }
      }
    } else if (I->mayReadOrWriteMemory() || I->mayThrow() || !I->willReturn()) {
      return false;
    }
    for (Value *Op : I->operands()) {
      if (auto *OpI = dyn_cast<Instruction>(Op)) {
        if (!CollectHoist(OpI))
          return false;
      }
    }
    HoistSet.insert(I);
    NeedHoist.push_back(I);
    return true;
  };

  for (Value *V : RequiredInputs) {
    if (auto *I = dyn_cast<Instruction>(V)) {
      if (!CollectHoist(I)) {
        Why = "row inputs cannot be scheduled before earliest output user without aliasing";
        return nullptr;
      }
    }
  }

  // Hoist needed loads/GEPs (preserving topological order) right before MinOutInst.
  for (Instruction *I : NeedHoist)
    I->moveBefore(MinOutInst->getIterator());

  // Re-evaluate whether PtrA can be passed directly into mulx [PtrA + 8*k] (saves N-1 registers!).
  Value *PtrA = nullptr;
  if (Row.ContigA.Valid) {
    // Check that PtrA dominates MinOutInst AND no memory write between the a_k loads and MinOutInst aliases [PtrA, PtrA + 8*N).
    bool PtrASafe = true;
    auto OrdNow = indexBlock(*BB);
    const unsigned InsOrd = OrdNow.lookup(MinOutInst);
    if (auto *PtrAI = dyn_cast<Instruction>(Row.ContigA.Base); PtrAI && PtrAI->getParent() == BB && OrdNow.lookup(PtrAI) >= InsOrd)
      PtrASafe = false;
    if (PtrASafe) {
      const LocationSize ASz = LocationSize::precise(uint64_t(N) * 8);
      const MemoryLocation ALoc(Row.ContigA.Base, ASz);
      for (Instruction *LI : Row.ContigA.Insts) {
        if (LI->getParent() != BB) {
          // A load was hoisted to a dominating block (e.g. preheader); verify no store in BB before MinOutInst aliases PtrA.
          for (auto It = BB->begin(), End = MinOutInst->getIterator(); It != End; ++It) {
            if (!It->mayWriteToMemory()) continue;
            if (!AA || !isa<StoreInst>(&*It) || !AA->isNoAlias(ALoc, MemoryLocation::get(cast<StoreInst>(&*It)))) {
              PtrASafe = false;
              break;
            }
          }
          break;
        }
        for (auto It = std::next(LI->getIterator()), End = MinOutInst->getIterator(); It != End; ++It) {
          if (!It->mayWriteToMemory()) continue;
          if (!AA || !isa<StoreInst>(&*It) || !AA->isNoAlias(ALoc, MemoryLocation::get(cast<StoreInst>(&*It)))) {
            PtrASafe = false;
            break;
          }
        }
        if (!PtrASafe) break;
      }
    }
    if (PtrASafe)
      PtrA = Row.ContigA.Base;
  }

  IRBuilder<> B(MinOutInst);
  B.SetCurrentDebugLocation(Row.LastInst ? Row.LastInst->getDebugLoc() : MinOutInst->getDebugLoc());
  Value *M64 = materializeU64(B, Row.Mult);
  Value *C64 = materializeU64(B, Row.CarryIn);
  SmallVector<Value *, kMaxLimbs> AccVals, AVals;
  for (unsigned K = 0; K < N; ++K) {
    AccVals.push_back(materializeU64(B, Row.Steps[K].Acc));
    AVals.push_back(materializeU64(B, Row.Steps[K].A));
  }

  std::pair<SmallVector<Value *, kMaxLimbs>, Value *> Res;
  if (N == 4) {
    Res = emitSsaAdxInlineAsm(B, 4, AccVals, M64, C64, PtrA, AVals);
  } else if (N == 6) {
    Value *UsePtr = PtrA;
    if (!UsePtr) {
      ArrayType *BufTy = ArrayType::get(B.getInt64Ty(), 6);
      AllocaInst *TmpA = createEntryAlloca(F, BufTy, "evis.limbs.a6");
      for (unsigned K = 0; K < 6; ++K)
        B.CreateAlignedStore(AVals[K], B.CreateConstInBoundsGEP2_64(BufTy, TmpA, 0, K), Align(8));
      UsePtr = TmpA;
    }
    Res = emitSsaAdxInlineAsm(B, 6, AccVals, M64, C64, UsePtr, AVals);
  } else {
    // N == 8: stack-bridge into zero-spill leaf kernel evis_limbs_unrolled_u8.
    Res = emitStackBridgedKernel(B, F, 8, AccVals, M64, C64, PtrA, AVals);
  }

  replaceRowOutputsAndClean(Row, B, Res.first, Res.second, /*EraseStores=*/false);
  return BB;
}

bool lowerBlockUnrolledLimbs(BasicBlock *StartBB, const TargetFeatures &Features, AAResults *AA,
                             unsigned RequestedLimbs, StringRef Mode, std::string &Why) {
  if (!Features.has(Feat_ADX | Feat_BMI2 | Feat_64Bit)) {
    Why = "the function is not compiled for ADX and BMI2";
    return false;
  }
  BasicBlock *CurBB = StartBB;
  unsigned LoweredCount = 0;
  std::string LastWhy;
  for (unsigned Iter = 0; Iter < kMaxRowsPerBlock && CurBB; ++Iter) {
    auto Rows = findUnrolledRows(*CurBB, RequestedLimbs);
    if (Rows.empty())
      break;
    bool AnyInPass = false;
    for (const UnrolledRow &Row : Rows) {
      if (!verifyRowConcrete(Row)) {
        LastWhy = "unrolled limb row failed concrete APInt(128) self-check";
        continue;
      }
      BasicBlock *NextBB = nullptr;
      const bool WantMem = Mode == "memory" || (Mode.empty() && Row.IsMemoryRow);
      if (WantMem && Row.IsMemoryRow) {
        NextBB = lowerRowMemory(Row, AA, LastWhy);
      }
      if (!NextBB) {
        NextBB = lowerRowSSA(Row, AA, LastWhy);
      }
      if (NextBB) {
        CurBB = NextBB;
        ++LoweredCount;
        AnyInPass = true;
        break; // re-scan CurBB cleanly after IR mutation
      }
    }
    if (!AnyInPass)
      break;
  }
  if (!LoweredCount) {
    Why = LastWhy.empty() ? "no unrolled 4/6/8-limb multiply-accumulate row matched" : LastWhy;
    return false;
  }
  return true;
}

} // namespace

namespace detail {

void emitUnrolledLimbsKernels(Module &M) {
  for (unsigned N : {4u, 6u, 8u})
    unrolledMulAccKernel(M, N);
}

json::Array surveyUnrolledLimbs(Function &F) {
  json::Array Out;
  if (F.isDeclaration())
    return Out;
  int64_t BlockIdx = 0;
  for (BasicBlock &BB : F) {
    auto Rows = findUnrolledRows(BB, /*OnlyWidth=*/0);
    for (const UnrolledRow &Row : Rows) {
      if (!verifyRowConcrete(Row))
        continue;
      Out.push_back(json::Object{
          {"block", BlockIdx},
          {"limbs", int64_t(Row.Width)},
          {"mode", Row.IsMemoryRow ? "memory" : "ssa"},
          {"contiguous_a", Row.ContigA.Valid},
          {"contiguous_acc", Row.ContigAcc.Valid},
          {"contiguous_stores", Row.ContigStores.Valid},
      });
    }
    ++BlockIdx;
  }
  return Out;
}

bool lowerUnrolledLimbsFunction(Function &F, const TargetFeatures &Features, AAResults *AA,
                                int64_t BlockIdx, unsigned RequestedLimbs, StringRef Mode, std::string &Why) {
  if (!isFunctionEligible(F, /*AllowMinSize=*/true)) {
    Why = "an attribute of the function forbids it";
    return false;
  }
  if (!Features.has(Feat_ADX | Feat_BMI2 | Feat_64Bit)) {
    Why = "the function is not compiled for ADX and BMI2";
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
    else if (!LocalWhy.empty() && (LastWhy.empty() || LastWhy.rfind("no unrolled", 0) == 0))
      LastWhy = LocalWhy;
  }
  if (!Any)
    Why = LastWhy.empty() ? "no unrolled 4/6/8-limb row lowered" : LastWhy;
  return Any;
}

bool lowerUnrolledLimbs(LoopSite &S) {
  if (!S.Features.has(Feat_ADX | Feat_BMI2 | Feat_64Bit))
    return S.fail("the function is not compiled for ADX and BMI2");
  const int64_t ReqLimbs = S.Entry ? S.Entry->paramInt("limbs", 0) : 0;
  if (ReqLimbs != 0 && ReqLimbs != 4 && ReqLimbs != 6 && ReqLimbs != 8)
    return S.fail("unsupported unrolled limb width (must be 4, 6, or 8)");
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
    else if (!LocalWhy.empty() && (LastWhy.empty() || LastWhy.rfind("no unrolled", 0) == 0))
      LastWhy = LocalWhy;
  }
  if (!Any)
    return S.fail(LastWhy.empty() ? "no unrolled 4/6/8-limb multiply-accumulate row found in loop" : LastWhy);
  // Only mark the loop lowered AFTER at least one row actually lowered (zero IR/metadata mutation on failure).
  for (Instruction *LT : LatchTerms)
    LoopGuard::markLoweredLatch(*LT);
  return true;
}

} // namespace detail
} // namespace evis::seq
