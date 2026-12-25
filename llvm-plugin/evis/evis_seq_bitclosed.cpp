// evis_seq_bitclosed.cpp - Engine B, kind seq_bitclosed: formally verified closed-form bit-manipulation loops.
//
// Two general, mathematically closed-form bit-manipulation families (32-bit and 64-bit):
//
//   1. Select (requires +bmi2 +bmi, and +popcnt when a live-out counter requires popcount):
//        select_blsr_mask   Iterative lowest-set-bit clearing `x = x & (x - 1)` (or `x ^= x & -x`)
//                           for `r` steps -> `pdep(~0 << r, x)` (guarded `r < W`, else 0).
//                           Also matches bounded `for i in 0..B` loops (e.g., succinct select1/select0)
//                           and `while (r > 0 && x != 0)` loops.
//        select_bitscan     Bit-by-bit scan `for i in 0..B` counting matching bits until rank `r`
//                           -> `dep = (r < W) ? pdep(1 << r, x_eff) : 0; found = dep != 0; pos = tzcnt(dep)`.
//
//   2. Unary prefix (requires +lzcnt for leading, +bmi for trailing):
//        unary_{l1,l0,t1,t0}      Word-shifting unary prefix (`while ((w & top) && c < max_k) { c++; w <<= 1; }`
//                                 and trailing / zero-polarity variants) -> `lzcnt`/`tzcnt` + shift-by-width guard.
//        unary_idx_{l1,l0,t1,t0}  Indexed bit-cursor unary prefix (`w << (pos & (W-1))` with optional cold refill
//                                 diamond and EOF check, e.g., Rice/Golomb/Exp-Golomb bit-readers) -> `lzcnt`/`tzcnt`
//                                 fast path skipping all in-word bits in O(1), falling back to the untouched scalar
//                                 loop on refill/EOF boundary crossings.
//
// All loop-entry inputs are explicitly frozen (`freeze`) before multi-use closed-form evaluation (WD-01).
// The exact same IR builders emit both inline lowered code and the standalone kernel functions
// `evis_seq_bitclosed_*` verified via llc + iced-x86 + x86sem + x86-model + Bitwuzla + Z3 in
// `tools/pare_opt_x86/bitclosed_proofs.py`.

#include "evis_seq_bitclosed.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/CFG.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/LoopUtils.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#ifdef __SANITIZE_ADDRESS__
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

using namespace llvm;

namespace evis::seq {
namespace {

using IR = IRBuilder<>;

enum class Form : uint8_t {
  SelectBlsrMask = 0,
  SelectBitscan,
  UnaryL1,
  UnaryL0,
  UnaryT1,
  UnaryT0,
  UnaryIdxL1,
  UnaryIdxL0,
  UnaryIdxT1,
  UnaryIdxT0,
};

constexpr Form kForms[] = {
    Form::SelectBlsrMask, Form::SelectBitscan,
    Form::UnaryL1,        Form::UnaryL0,        Form::UnaryT1,    Form::UnaryT0,
    Form::UnaryIdxL1,     Form::UnaryIdxL0,     Form::UnaryIdxT1, Form::UnaryIdxT0,
};
constexpr unsigned kWidths[] = {32u, 64u};

constexpr const char *nameOf(Form F) {
  switch (F) {
  case Form::SelectBlsrMask: return "select_blsr_mask";
  case Form::SelectBitscan: return "select_bitscan";
  case Form::UnaryL1: return "unary_l1";
  case Form::UnaryL0: return "unary_l0";
  case Form::UnaryT1: return "unary_t1";
  case Form::UnaryT0: return "unary_t0";
  case Form::UnaryIdxL1: return "unary_idx_l1";
  case Form::UnaryIdxL0: return "unary_idx_l0";
  case Form::UnaryIdxT1: return "unary_idx_t1";
  case Form::UnaryIdxT0: return "unary_idx_t0";
  }
  return "";
}

std::optional<Form> parseForm(StringRef Name) {
  for (Form F : kForms)
    if (Name == nameOf(F))
      return F;
  return std::nullopt;
}

bool isSelectForm(Form F) { return F == Form::SelectBlsrMask || F == Form::SelectBitscan; }
bool isLeadingForm(Form F) {
  return F == Form::UnaryL1 || F == Form::UnaryL0 || F == Form::UnaryIdxL1 || F == Form::UnaryIdxL0;
}
bool isOnesForm(Form F) {
  return F == Form::UnaryL1 || F == Form::UnaryT1 || F == Form::UnaryIdxL1 || F == Form::UnaryIdxT1;
}
bool isUnaryIdxForm(Form F) {
  return F == Form::UnaryIdxL1 || F == Form::UnaryIdxL0 || F == Form::UnaryIdxT1 || F == Form::UnaryIdxT0;
}

std::string checkFeatures(Form F, const TargetFeatures &Features, bool NeedsPopcnt) {
  if (!Features.has(Feat_64Bit))
    return "the function is not compiled for x86-64";
  if (isSelectForm(F)) {
    if (!Features.has(Feat_BMI | Feat_BMI2))
      return "target lacks +bmi2/+bmi feature required for pdep/tzcnt select";
    if (NeedsPopcnt && !Features.has(Feat_POPCNT))
      return "target lacks +popcnt feature required for live-out rank counter";
    return "";
  }
  if (isLeadingForm(F)) {
    if (!Features.hasByName("lzcnt"))
      return "target lacks +lzcnt feature required for leading unary prefix";
    return "";
  }
  if (!Features.has(Feat_BMI))
    return "target lacks +bmi (tzcnt) feature required for trailing unary prefix";
  return "";
}

// -- shared kernel IR builders ----------------------------------------------------------------------------------------

Value *freezeIfNeeded(IR &B, Value *V) {
  if (!V || isa<Constant>(V) || isGuaranteedNotToBeUndefOrPoison(V))
    return V;
  return B.CreateFreeze(V);
}

// Closed form of r iterations of `x &= x - 1` on width W in {32, 64}:
//   (r < W) ? pdep(~0 << (r & (W - 1)), x) : 0
Value *emitSelectBlsrMask(IR &B, unsigned W, Value *X, Value *R64) {
  Type *Ty = B.getIntNTy(W);
  Value *RSafe = B.CreateTrunc(B.CreateAnd(R64, B.getInt64(W - 1)), Ty);
  Value *Src = B.CreateShl(ConstantInt::getAllOnesValue(Ty), RSafe);
  Value *Dep = B.CreateBinaryIntrinsic(Intrinsic::pdep, Src, X);
  Value *InRange = B.CreateICmpULT(R64, B.getInt64(W));
  return B.CreateSelect(InRange, Dep, ConstantInt::get(Ty, 0));
}

struct SelectBitscanOut {
  Value *Found; // i1: r < popcnt(x_eff)
  Value *Pos;   // iW: bit index 0..W-1 when Found, else W
  Value *Dep;   // iW: isolated r-th set bit when Found, else 0
};

// Closed form of bit-by-bit scan selecting the r-th set bit of XEff (width W in {32, 64}):
//   dep = (r < W) ? pdep(1 << (r & (W - 1)), XEff) : 0; found = dep != 0; pos = cttz(dep, false)
SelectBitscanOut emitSelectBitscan(IR &B, unsigned W, Value *XEff, Value *R64) {
  Type *Ty = B.getIntNTy(W);
  Value *RSafe = B.CreateTrunc(B.CreateAnd(R64, B.getInt64(W - 1)), Ty);
  Value *Bit = B.CreateShl(ConstantInt::get(Ty, 1), RSafe);
  Value *DepRaw = B.CreateBinaryIntrinsic(Intrinsic::pdep, Bit, XEff);
  Value *InRange = B.CreateICmpULT(R64, B.getInt64(W));
  Value *Dep = B.CreateSelect(InRange, DepRaw, ConstantInt::get(Ty, 0));
  Value *Found = B.CreateICmpNE(Dep, ConstantInt::get(Ty, 0));
  Value *Pos = B.CreateBinaryIntrinsic(Intrinsic::cttz, Dep, B.getFalse());
  return {Found, Pos, Dep};
}

struct UnaryShiftOut {
  Value *Step;    // i64: exact number of matching prefix bits shifted (<= Cap)
  Value *WordOut; // iW: exact residual word (0 when Step >= W, zero shift-by-width UB)
};

// Closed form of word-shifting unary prefix loop (leading/trailing, 1s/0s, width W in {32, 64}).
// For 0-polarity (`l0`/`t0`) without a `word != 0` guard, shifting `word == 0` stays `0` for all `Cap`
// turns, so `Step = (word == 0) ? Cap : min(run, Cap)`. With `HasZeroGuard`, `word == 0` stops at 0 turns.
UnaryShiftOut emitUnaryShift(IR &B, Form F, unsigned W, Value *Word, Value *Cap64, bool HasZeroGuard) {
  Type *Ty = B.getIntNTy(W);
  const bool Lead = isLeadingForm(F);
  const bool Ones = isOnesForm(F);
  Value *Target = Ones ? B.CreateNot(Word) : Word;
  Value *RunW = B.CreateBinaryIntrinsic(Lead ? Intrinsic::ctlz : Intrinsic::cttz, Target, B.getFalse());
  Value *Run64 = B.CreateZExt(RunW, B.getInt64Ty());
  Value *Step = nullptr;
  if (Ones) {
    Step = B.CreateBinaryIntrinsic(Intrinsic::umin, Run64, Cap64);
  } else {
    Value *IsZero = B.CreateICmpEQ(Word, ConstantInt::get(Ty, 0));
    if (HasZeroGuard) {
      Value *RunEff = B.CreateSelect(IsZero, B.getInt64(0), Run64);
      Step = B.CreateBinaryIntrinsic(Intrinsic::umin, RunEff, Cap64);
    } else {
      Step = B.CreateSelect(IsZero, Cap64, B.CreateBinaryIntrinsic(Intrinsic::umin, Run64, Cap64));
    }
  }
  Value *SSafe = B.CreateTrunc(B.CreateAnd(Step, B.getInt64(W - 1)), Ty);
  Value *Shifted = Lead ? B.CreateShl(Word, SSafe) : B.CreateLShr(Word, SSafe);
  Value *AllGone = B.CreateICmpUGE(Step, B.getInt64(W));
  Value *WordOut = B.CreateSelect(AllGone, ConstantInt::get(Ty, 0), Shifted);
  return {Step, WordOut};
}

struct UnaryIdxOut {
  Value *Status; // i64: 0 = fallback to scalar loop, 1 = terminated inside avail, 2 = hit cap inside avail
  Value *Delta;  // i64: number of matching prefix bits counted (run when Status==1, Cap when Status==2, 0 when Status==0)
};

// Closed form of indexed bit-cursor unary prefix loop (width W in {32, 64}).
// Requires Pos < W, Avail >= 1, Avail <= W - Pos, Cap >= 1; otherwise returns Status = 0 (fallback).
UnaryIdxOut emitUnaryIdx(IR &B, Form F, unsigned W, Value *Word, Value *Pos64, Value *Avail64, Value *Cap64) {
  Type *Ty = B.getIntNTy(W);
  const bool Lead = isLeadingForm(F);
  const bool Ones = isOnesForm(F);
  Value *PosOk = B.CreateICmpULT(Pos64, B.getInt64(W));
  Value *RemW = B.CreateSub(B.getInt64(W), Pos64);
  Value *AvailOk = B.CreateAnd(B.CreateICmpUGE(Avail64, B.getInt64(1)), B.CreateICmpULE(Avail64, RemW));
  Value *CapOk = B.CreateICmpUGE(Cap64, B.getInt64(1));
  Value *Valid = B.CreateAnd(PosOk, B.CreateAnd(AvailOk, CapOk));

  Value *PSafe = B.CreateTrunc(B.CreateAnd(Pos64, B.getInt64(W - 1)), Ty);
  Value *Aligned = Lead ? B.CreateShl(Word, PSafe) : B.CreateLShr(Word, PSafe);
  Value *Target = Ones ? B.CreateNot(Aligned) : Aligned;
  Value *RunW = B.CreateBinaryIntrinsic(Lead ? Intrinsic::ctlz : Intrinsic::cttz, Target, B.getFalse());
  Value *Run64 = B.CreateZExt(RunW, B.getInt64Ty());

  Value *Limit = B.CreateBinaryIntrinsic(Intrinsic::umin, Cap64, Avail64);
  Value *HitTerm = B.CreateAnd(Valid, B.CreateICmpULT(Run64, Limit));
  Value *HitCap = B.CreateAnd(Valid, B.CreateAnd(B.CreateICmpUGE(Run64, Cap64), B.CreateICmpULE(Cap64, Avail64)));

  Value *Status = B.CreateSelect(HitTerm, B.getInt64(1), B.CreateSelect(HitCap, B.getInt64(2), B.getInt64(0)));
  Value *Delta = B.CreateSelect(HitTerm, Run64, B.CreateSelect(HitCap, Cap64, B.getInt64(0)));
  return {Status, Delta};
}

// Standalone kernel functions for llc + iced-x86 + x86sem + Bitwuzla/Z3 proof.
//   select_blsr_mask:  i64 (i64 x, i64 r)
//   select_bitscan:    { i64, i64 } (i64 x, i64 r)       -> {found, pos}
//   unary_{l1..t0}:    { i64, i64 } (i64 word, i64 cap)  -> {step, word_out}
//   unary_idx_{l1..}:  { i64, i64 } (i64 word, i64 pos, i64 avail, i64 cap) -> {status, delta}
Function *kernelFunction(Module &M, Form F, unsigned W, const Twine &Name) {
  LLVMContext &X = M.getContext();
  Type *I64 = Type::getInt64Ty(X);
  Type *Ty = Type::getIntNTy(X, W);
  Type *Pair = StructType::get(I64, I64);
  FunctionType *FT = nullptr;
  if (F == Form::SelectBlsrMask)
    FT = FunctionType::get(I64, {I64, I64}, false);
  else if (isUnaryIdxForm(F))
    FT = FunctionType::get(Pair, {I64, I64, I64, I64}, false);
  else
    FT = FunctionType::get(Pair, {I64, I64}, false);

  Function *K = Function::Create(FT, GlobalValue::ExternalLinkage, Name, M);
  BasicBlock *Entry = BasicBlock::Create(X, "entry", K);
  IR B(Entry);
  Value *WArg = W == 64 ? static_cast<Value *>(K->getArg(0)) : static_cast<Value *>(B.CreateTrunc(K->getArg(0), Ty));

  if (F == Form::SelectBlsrMask) {
    Value *Res = emitSelectBlsrMask(B, W, WArg, K->getArg(1));
    B.CreateRet(W == 64 ? Res : B.CreateZExt(Res, I64));
  } else if (F == Form::SelectBitscan) {
    const SelectBitscanOut O = emitSelectBitscan(B, W, WArg, K->getArg(1));
    Value *Ret = PoisonValue::get(Pair);
    Ret = B.CreateInsertValue(Ret, B.CreateZExt(O.Found, I64), {0});
    Ret = B.CreateInsertValue(Ret, W == 64 ? O.Pos : B.CreateZExt(O.Pos, I64), {1});
    B.CreateRet(Ret);
  } else if (!isUnaryIdxForm(F)) {
    const UnaryShiftOut O = emitUnaryShift(B, F, W, WArg, K->getArg(1), /*HasZeroGuard=*/false);
    Value *Ret = PoisonValue::get(Pair);
    Ret = B.CreateInsertValue(Ret, O.Step, {0});
    Ret = B.CreateInsertValue(Ret, W == 64 ? O.WordOut : B.CreateZExt(O.WordOut, I64), {1});
    B.CreateRet(Ret);
  } else {
    const UnaryIdxOut O = emitUnaryIdx(B, F, W, WArg, K->getArg(1), K->getArg(2), K->getArg(3));
    Value *Ret = PoisonValue::get(Pair);
    Ret = B.CreateInsertValue(Ret, O.Status, {0});
    Ret = B.CreateInsertValue(Ret, O.Delta, {1});
    B.CreateRet(Ret);
  }
  return K;
}

size_t kernelIndex(Form F, unsigned W) { return size_t(F) * 2 + (W == 64 ? 1 : 0); }

const std::string &digestOf(Form F, unsigned W) {
  static const std::vector<std::string> All = [] {
    std::vector<std::string> Out(std::size(kForms) * 2);
    for (Form Each : kForms) {
      for (unsigned Width : kWidths) {
        LLVMContext X;
        Module Scratch("evis-bitclosed", X);
        std::string S;
        raw_string_ostream OS(S);
        kernelFunction(Scratch, Each, Width, "kernel")->print(OS);
        Out[kernelIndex(Each, Width)] = sha256Hex(S);
      }
    }
    return Out;
  }();
  return All[kernelIndex(F, W)];
}

// -- common loop-analysis helpers -------------------------------------------------------------------------------------

bool isHarmlessCall(const CallInst &C) {
  auto *I = dyn_cast<IntrinsicInst>(&C);
  if (!I)
    return false;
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
}

// Evaluates V when phi Q has value X (and V depends only on Q and constants).
std::optional<APInt> evalAt(const Value *V, const PHINode *Q, const APInt &X, unsigned Deep = 0) {
  if (V == Q)
    return X;
  if (auto *C = dyn_cast<ConstantInt>(V))
    return C->getValue();
  auto *I = dyn_cast<Instruction>(V);
  if (!I || Deep == 10 || !I->getType()->isIntegerTy())
    return std::nullopt;
  if (auto *C = dyn_cast<CastInst>(I)) {
    auto A = evalAt(C->getOperand(0), Q, X, Deep + 1);
    if (!A)
      return std::nullopt;
    const unsigned W = C->getType()->getIntegerBitWidth();
    switch (C->getOpcode()) {
    case Instruction::ZExt: return A->zext(W);
    case Instruction::SExt: return A->sext(W);
    case Instruction::Trunc: return A->trunc(W);
    default: return std::nullopt;
    }
  }
  if (auto *IC = dyn_cast<ICmpInst>(I)) {
    auto A = evalAt(IC->getOperand(0), Q, X, Deep + 1);
    auto B = evalAt(IC->getOperand(1), Q, X, Deep + 1);
    if (!A || !B)
      return std::nullopt;
    return APInt(1, ICmpInst::compare(*A, *B, IC->getPredicate()) ? 1 : 0);
  }
  if (!isa<BinaryOperator>(I))
    return std::nullopt;
  auto A = evalAt(I->getOperand(0), Q, X, Deep + 1);
  auto B = evalAt(I->getOperand(1), Q, X, Deep + 1);
  if (!A || !B)
    return std::nullopt;
  const unsigned W = A->getBitWidth();
  switch (I->getOpcode()) {
  case Instruction::Add: return *A + *B;
  case Instruction::Sub: return *A - *B;
  case Instruction::Mul: return *A * *B;
  case Instruction::And: return *A & *B;
  case Instruction::Or: return *A | *B;
  case Instruction::Xor: return *A ^ *B;
  case Instruction::Shl: return B->ult(W) ? std::optional<APInt>(A->shl(*B)) : std::nullopt;
  case Instruction::LShr: return B->ult(W) ? std::optional<APInt>(A->lshr(*B)) : std::nullopt;
  default: return std::nullopt;
  }
}

std::optional<Lin> linearInLoop(const Loop &L, const Value *V, unsigned Deep = 0) {
  const unsigned W = widthOf(V->getType());
  if (!W)
    return std::nullopt;
  if (auto *C = dyn_cast<ConstantInt>(V))
    return Lin(C->getValue());
  if (isa<Constant>(V) && !isa<GlobalVariable>(V))
    return std::nullopt;
  auto *I = dyn_cast<Instruction>(V);
  if (!I || !L.contains(I) || (isa<PHINode>(I) && I->getParent() == L.getHeader()))
    return Lin::of(const_cast<Value *>(V), W);
  if (Deep == 8)
    return std::nullopt;
  auto Op = [&](unsigned N) { return linearInLoop(L, I->getOperand(N), Deep + 1); };
  auto Sum = [&](const APInt &K) -> std::optional<Lin> {
    auto A = Op(0), B = Op(1);
    if (!A || !B)
      return std::nullopt;
    A->add(*B, K);
    return A;
  };
  switch (I->getOpcode()) {
  case Instruction::Add: return Sum(APInt(W, 1));
  case Instruction::Sub: return Sum(APInt::getAllOnes(W));
  case Instruction::Or: return cast<PossiblyDisjointInst>(I)->isDisjoint() ? Sum(APInt(W, 1)) : std::nullopt;
  case Instruction::PHI: return I->getNumOperands() == 1 ? Op(0) : std::nullopt;
  default: return std::nullopt;
  }
}

// Matches `X & (X - 1)`, `X ^ (X & -X)`, or `X & ~(X & -X)` in either operand order.
bool isBlsrOf(const Value *Next, const Value *X) {
  using namespace PatternMatch;
  if (!Next || !X || Next->getType() != X->getType())
    return false;
  const unsigned W = widthOf(X->getType());
  if (W != 32 && W != 64)
    return false;
  // Form 1: X & (X - 1) or X & (X + -1)
  if (match(Next, m_c_And(m_Specific(X), m_Add(m_Specific(X), m_AllOnes()))))
    return true;
  if (match(Next, m_c_And(m_Specific(X), m_Sub(m_Specific(X), m_One()))))
    return true;
  // Form 2: X ^ (X & (0 - X))
  auto LowBit = m_c_And(m_Specific(X), m_Sub(m_Zero(), m_Specific(X)));
  if (match(Next, m_c_Xor(m_Specific(X), LowBit)))
    return true;
  // Form 3: X & ~(X & (0 - X))
  if (match(Next, m_c_And(m_Specific(X), m_Not(LowBit))))
    return true;
  return false;
}

// Recognizes a single-bit test on Val (width 32 or 64) testing MSB (`Lead=true`) or LSB (`Lead=false`).
// Sets `TrueMeansOne = true` if Cond==true means the tested bit is 1, false if Cond==true means the bit is 0.
struct BitTestMatch {
  Value *Word = nullptr;
  bool Lead = true;
  bool TrueMeansOne = true;
};

std::optional<BitTestMatch> matchSingleBitTest(Value *Cond, unsigned Deep = 0) {
  using namespace PatternMatch;
  if (!Cond || !Cond->getType()->isIntegerTy(1) || Deep == 6)
    return std::nullopt;
  Value *A = nullptr;
  if (match(Cond, m_Not(m_Value(A)))) {
    if (auto M = matchSingleBitTest(A, Deep + 1)) {
      M->TrueMeansOne = !M->TrueMeansOne;
      return M;
    }
    return std::nullopt;
  }
  // trunc(W to i1) -> LSB == 1
  if (match(Cond, m_Trunc(m_Value(A)))) {
    const unsigned W = widthOf(A->getType());
    if (W == 32 || W == 64)
      return BitTestMatch{A, /*Lead=*/false, /*TrueMeansOne=*/true};
    // trunc(lshr(W, W-1) to i1) -> MSB == 1
    Value *X = nullptr;
    const APInt *Sh = nullptr;
    if (match(A, m_LShr(m_Value(X), m_APInt(Sh)))) {
      const unsigned XW = widthOf(X->getType());
      if ((XW == 32 || XW == 64) && Sh->getZExtValue() == XW - 1)
        return BitTestMatch{X, /*Lead=*/true, /*TrueMeansOne=*/true};
    }
    return std::nullopt;
  }
  auto *IC = dyn_cast<ICmpInst>(Cond);
  if (!IC)
    return std::nullopt;
  CmpInst::Predicate P = IC->getPredicate();
  Value *LHS = IC->getOperand(0), *RHS = IC->getOperand(1);
  if (isa<ConstantInt>(LHS) && !isa<ConstantInt>(RHS)) {
    std::swap(LHS, RHS);
    P = CmpInst::getSwappedPredicate(P);
  }
  auto *RC = dyn_cast<ConstantInt>(RHS);
  if (!RC)
    return std::nullopt;
  const unsigned LW = widthOf(LHS->getType());
  if (LW != 32 && LW != 64 && LW != 8 && LW != 16)
    return std::nullopt;

  // Signed sign-bit tests on 32/64-bit value:
  //   slt 0 / sle -1  => MSB == 1
  //   sgt -1 / sge 0  => MSB == 0
  if (LW == 32 || LW == 64) {
    if ((P == CmpInst::ICMP_SLT && RC->isZero()) || (P == CmpInst::ICMP_SLE && RC->isMinusOne()))
      return BitTestMatch{LHS, /*Lead=*/true, /*TrueMeansOne=*/true};
    if ((P == CmpInst::ICMP_SGT && RC->isMinusOne()) || (P == CmpInst::ICMP_SGE && RC->isZero()))
      return BitTestMatch{LHS, /*Lead=*/true, /*TrueMeansOne=*/false};
    // Unsigned >= top_bit / < top_bit
    const APInt TopBit = APInt::getSignMask(LW);
    if (P == CmpInst::ICMP_UGE && RC->getValue() == TopBit)
      return BitTestMatch{LHS, /*Lead=*/true, /*TrueMeansOne=*/true};
    if (P == CmpInst::ICMP_ULT && RC->getValue() == TopBit)
      return BitTestMatch{LHS, /*Lead=*/true, /*TrueMeansOne=*/false};
    if (P == CmpInst::ICMP_UGT && RC->getValue() == TopBit - 1)
      return BitTestMatch{LHS, /*Lead=*/true, /*TrueMeansOne=*/true};
    if (P == CmpInst::ICMP_ULE && RC->getValue() == TopBit - 1)
      return BitTestMatch{LHS, /*Lead=*/true, /*TrueMeansOne=*/false};
  }

  // (X & mask) == 0 / != 0 / == mask
  Value *X = nullptr;
  const APInt *Mask = nullptr;
  if (match(LHS, m_c_And(m_Value(X), m_APInt(Mask)))) {
    const unsigned XW = widthOf(X->getType());
    if (XW == 32 || XW == 64) {
      const bool IsLow = Mask->isOne();
      const bool IsHigh = *Mask == APInt::getSignMask(XW);
      if (IsLow || IsHigh) {
        if (P == CmpInst::ICMP_NE && RC->isZero())
          return BitTestMatch{X, IsHigh, /*TrueMeansOne=*/true};
        if (P == CmpInst::ICMP_EQ && RC->isZero())
          return BitTestMatch{X, IsHigh, /*TrueMeansOne=*/false};
        if (P == CmpInst::ICMP_EQ && RC->getValue() == *Mask)
          return BitTestMatch{X, IsHigh, /*TrueMeansOne=*/true};
        if (P == CmpInst::ICMP_NE && RC->getValue() == *Mask)
          return BitTestMatch{X, IsHigh, /*TrueMeansOne=*/false};
      }
    }
  }

  // (X >> (W - 1)) == 0 / != 0 / == 1
  const APInt *Sh = nullptr;
  Value *Unwrapped = LHS;
  while (match(Unwrapped, m_ZExt(m_Value(A))) || match(Unwrapped, m_Trunc(m_Value(A))))
    Unwrapped = A;
  if (match(Unwrapped, m_LShr(m_Value(X), m_APInt(Sh)))) {
    const unsigned XW = widthOf(X->getType());
    if ((XW == 32 || XW == 64) && Sh->getZExtValue() == XW - 1) {
      if ((P == CmpInst::ICMP_NE && RC->isZero()) || (P == CmpInst::ICMP_EQ && RC->isOne()))
        return BitTestMatch{X, /*Lead=*/true, /*TrueMeansOne=*/true};
      if ((P == CmpInst::ICMP_EQ && RC->isZero()) || (P == CmpInst::ICMP_NE && RC->isOne()))
        return BitTestMatch{X, /*Lead=*/true, /*TrueMeansOne=*/false};
    }
  }
  return std::nullopt;
}

// Strip zext/trunc/mask-by-(W-1) around a shift amount to recover the underlying index expression.
Value *stripShiftAmount(Value *V, unsigned W) {
  using namespace PatternMatch;
  for (unsigned Step = 0; Step < 6; ++Step) {
    Value *Inner = nullptr;
    const APInt *Mask = nullptr;
    if (match(V, m_ZExt(m_Value(Inner))) || match(V, m_Trunc(m_Value(Inner)))) {
      V = Inner;
      continue;
    }
    if (match(V, m_c_And(m_Value(Inner), m_APInt(Mask))) && Mask->getZExtValue() == W - 1) {
      V = Inner;
      continue;
    }
    break;
  }
  return V;
}

struct ExitCond {
  CmpInst::Predicate P = CmpInst::ICMP_EQ;
  Value *A = nullptr;
  Value *B = nullptr;
  BasicBlock *From = nullptr;
  BasicBlock *To = nullptr;
  unsigned Pos = 0;
  bool IsRawCond = false;
  Value *RawCond = nullptr;
  bool RawWhen = true;
};

// Decomposes a loop-exiting condition `Cond == When` into elementary exit clauses.
bool collectExitClauses(Value *Cond, bool When, const Instruction &Br, BasicBlock *To,
                        const Loop &L, const DenseMap<const Instruction *, unsigned> &PosMap,
                        SmallVectorImpl<ExitCond> &Out, unsigned Deep = 0) {
  using namespace PatternMatch;
  BasicBlock *From = const_cast<BasicBlock *>(Br.getParent());
  const unsigned At = PosMap.lookup(&Br);
  Value *A = nullptr, *B = nullptr;
  if (Deep == 8)
    return false;
  if (match(Cond, m_Not(m_Value(A))))
    return collectExitClauses(A, !When, Br, To, L, PosMap, Out, Deep + 1);
  if (When ? match(Cond, m_LogicalOr(m_Value(A), m_Value(B)))
           : match(Cond, m_LogicalAnd(m_Value(A), m_Value(B))))
    return collectExitClauses(A, When, Br, To, L, PosMap, Out, Deep + 1) &&
           collectExitClauses(B, When, Br, To, L, PosMap, Out, Deep + 1);
  if (auto *IC = dyn_cast<ICmpInst>(Cond); IC && L.contains(IC)) {
    Out.push_back({When ? IC->getPredicate() : IC->getInversePredicate(), IC->getOperand(0),
                   IC->getOperand(1), From, To, At, false, Cond, When});
    return true;
  }
  if (matchSingleBitTest(Cond)) {
    Out.push_back({CmpInst::ICMP_EQ, Cond, ConstantInt::getBool(Cond->getContext(), When),
                   From, To, At, true, Cond, When});
    return true;
  }
  if (L.isLoopInvariant(Cond)) {
    Out.push_back({CmpInst::ICMP_EQ, Cond, ConstantInt::getBool(Cond->getContext(), When),
                   From, To, At, false, Cond, When});
    return true;
  }
  return false;
}

// -- unified candidate description ------------------------------------------------------------------------------------

struct InvariantStore {
  StoreInst *I = nullptr;
  Value *Ptr = nullptr; // loop-invariant pointer
  Value *Val = nullptr; // value stored on the fast path (linear in PosPhi/CntPhi or invariant)
};

struct BitclosedMatch {
  Form Shape = Form::SelectBlsrMask;
  unsigned Width = 64;
  unsigned Size = 0; // non-PHI, non-debug instructions in loop
  bool Near = false; // recognizable bit-loop even if refused
  std::string Why;

  // Common loop state
  PHINode *WordPhi = nullptr;      // x (select_blsr) or shifting word (unary) or fixed word phi (unary_idx / bitscan)
  Value *WordInit = nullptr;       // invariant word (for select_bitscan without shifting phi)
  PHINode *RankOrCntPhi = nullptr; // r (select) or count (unary)
  PHINode *IdxOrPosPhi = nullptr;  // i (select_bitscan / select_blsr bound) or pos (unary_idx)
  Steps Moves;                     // linear header phis on the fast path

  // Select-specific parameters
  bool HasBound = false;
  uint64_t Bound = 0; // constant trip bound B (e.g., 64 in select1_raw or bitscan)
  bool HasZeroExit = false;
  bool RankAscending = false;    // true: cnt increments toward RankTarget; false: r decrements toward 0
  bool RankSignedNonNeg = false; // true: signed r > 0 guard (r <= 0 -> 0 turns)
  bool RankIsPostUpdate = false; // true: rotated do-while testing (r - 1) == 0 / (c + 1) == target
  Value *RankTarget = nullptr;   // invariant target when RankAscending or r == target
  bool BitscanWantOne = true;    // true: select1, false: select0
  bool BitscanShiftsWord = false;
  bool NeedsPopcnt = false;

  // Unary-specific parameters
  bool ConsumesTerm = false;   // true if terminating bit is consumed/shifted before exiting
  bool UnaryPostShift = false; // true if rotated do-while tests WNext = shift1(WPhi) after shifting
  bool HasZeroGuard = false;   // true if loop has explicit word != 0 exit
  bool HasCap = false;
  uint64_t ConstCap = 0;       // constant cap when cap is a constant (e.g., 9 in decode_rice_symbol)
  Value *CapLimit = nullptr;   // invariant cap target (for Cnt < CapLimit)
  bool CapIsRemDown = false;   // true if cap phi decrements toward 0
  bool CapIsPostUpdate = false; // true if cap test checks Cnt + 1 == Cap (like `q += 1; if q == 9`)

  // Unary-indexed refill / EOF parameters
  uint64_t RefillLimit = 0;     // fast path valid while pos < RefillLimit (e.g., 31 in BitCursor)
  bool HasEofShl3 = false;      // alac-style `(buf_len << 3) + zext(cur_len - pos) == 0`
  PHINode *BufLenPhi = nullptr; // buf_len (i64)
  PHINode *CurLenPhi = nullptr; // cur_len (i8..i64)
  bool HasEofLinear = false;    // simple `pos >= cur_len` or `rem == 0`
  Value *EofLimitVal = nullptr; // invariant or unchanged phi representing bit length
  BasicBlock *FastArmBB = nullptr;
  SmallVector<InvariantStore, 4> FastStores;

  // Exits: PrimaryExit = found_exit (select) or term_exit (unary); SecondaryExit = exhaust_exit (select) or cap_exit (unary)
  BasicBlock *PrimaryFrom = nullptr, *PrimaryTo = nullptr;
  BasicBlock *SecondaryFrom = nullptr, *SecondaryTo = nullptr;
  BasicBlock *ZeroFrom = nullptr, *ZeroTo = nullptr; // optional separate word==0 exit

  // Fast-path value map for unary_idx MergeBB phis (MergePhi -> FastArm incoming value)
  DenseMap<const Value *, Value *> FastIncoming;

  bool fail(const Twine &Reason) {
    if (Why.empty())
      Why = Reason.str();
    return false;
  }

  // Evaluate whether V is computable on exit given closed-form state.
  bool canResolveOnExit(const Value *V, const Loop &L, bool IsPrimary) const {
    if (!V || isa<Constant>(V) || L.isLoopInvariant(V))
      return true;
    // Unwrap MergeBB phi to its fast-arm incoming value for unary_idx
    if (auto It = FastIncoming.find(V); It != FastIncoming.end())
      return canResolveOnExit(It->second, L, IsPrimary);
    if (V == WordPhi)
      return true;
    if (auto *I = dyn_cast<Instruction>(V)) {
      if (Shape == Form::SelectBlsrMask && isBlsrOf(I, WordPhi))
        return true;
      if (!isSelectForm(Shape) && !isUnaryIdxForm(Shape) && WordPhi && L.getLoopLatch() &&
          V == WordPhi->getIncomingValueForBlock(L.getLoopLatch()))
        return true;
      if (auto *C = dyn_cast<CastInst>(I); C && (isa<ZExtInst>(C) || isa<SExtInst>(C) || isa<TruncInst>(C)))
        return canResolveOnExit(C->getOperand(0), L, IsPrimary);
    }
    if (auto X = linearInLoop(L, V); X && stepOf(*X, Moves, L))
      return true;
    // For SelectBitscan: rank/count phi on FoundExit (known = 0 or Target) or ExhaustExit (via popcnt)
    if (Shape == Form::SelectBitscan && V == RankOrCntPhi)
      return true;
    return false;
  }
};

unsigned countLoopInsts(const Loop &L) {
  unsigned N = 0;
  for (const BasicBlock *B : L.blocks())
    for (const Instruction &I : *B)
      N += !isa<PHINode>(I) && !I.isDebugOrPseudoInst();
  return N;
}

bool checkExitLiveOuts(BitclosedMatch &M, const Loop &L, BasicBlock *From, BasicBlock *To, bool IsPrimary) {
  if (!From || !To)
    return true;
  if (count(successors(From), To) != 1)
    return M.fail("multiple edges from exit block to target");
  for (const PHINode &P : To->phis()) {
    const int Idx = P.getBasicBlockIndex(From);
    if (Idx < 0)
      continue;
    Value *V = P.getIncomingValue(unsigned(Idx));
    if (!M.canResolveOnExit(V, L, IsPrimary))
      return M.fail("exit live-out value cannot be expressed in closed form");
  }
  // Check direct uses outside the loop (in case LCSSA has not been formed yet during survey).
  for (const BasicBlock *B : L.blocks()) {
    for (const Instruction &I : *B) {
      for (const User *U : I.users()) {
        auto *UI = dyn_cast<Instruction>(U);
        if (!UI || L.contains(UI))
          continue;
        if (auto *P = dyn_cast<PHINode>(UI)) {
          // Only check if this incoming edge is From -> To, or reaches via To
          bool FromThisExit = false;
          for (unsigned K = 0; K < P->getNumIncomingValues(); ++K) {
            if (P->getIncomingValue(K) != &I)
              continue;
            const BasicBlock *Inc = P->getIncomingBlock(K);
            if (Inc == From && P->getParent() == To)
              FromThisExit = true;
            else if (!L.contains(Inc))
              FromThisExit = true;
          }
          if (FromThisExit && !M.canResolveOnExit(&I, L, IsPrimary))
            return M.fail("direct live-out value cannot be expressed in closed form");
        } else {
          if (!M.canResolveOnExit(&I, L, IsPrimary))
            return M.fail("direct live-out value cannot be expressed in closed form");
        }
      }
    }
  }
  return true;
}

// -- Sub-matcher 1: Select BLSR (`x &= x - 1`) ------------------------------------------------------------------------

bool matchSelectBlsr(const Loop &L, BitclosedMatch &M) {
  BasicBlock *H = L.getHeader(), *Latch = L.getLoopLatch();
  if (!Latch)
    return false;

  // Walk single-path loop body; collect instructions & exits.
  DenseMap<const Instruction *, unsigned> PosMap;
  SmallVector<ExitCond, 6> Exits;
  BasicBlock *Cur = H;
  unsigned Visited = 0;
  bool HasSideEffect = false;
  do {
    if (++Visited > L.getNumBlocks())
      return false;
    for (Instruction &I : *Cur) {
      PosMap[&I] = unsigned(PosMap.size());
      if (auto *C = dyn_cast<CallInst>(&I)) {
        if (!isHarmlessCall(*C))
          HasSideEffect = true;
      } else if (!I.isTerminator() && (I.mayReadOrWriteMemory() || I.mayThrow() || !I.willReturn())) {
        HasSideEffect = true;
      }
    }
    Instruction *Term = Cur->getTerminator();
    if (auto *UB = dyn_cast<UncondBrInst>(Term)) {
      Cur = UB->getSuccessor(0);
    } else if (auto *CB = dyn_cast<CondBrInst>(Term)) {
      BasicBlock *T = CB->getSuccessor(0), *F = CB->getSuccessor(1);
      if (L.contains(T) == L.contains(F))
        return false; // internal diamond -> handled by bitscan / unary_idx
      const bool ExitWhen = L.contains(F);
      if (!collectExitClauses(CB->getCondition(), ExitWhen, *CB, ExitWhen ? T : F, L, PosMap, Exits))
        return M.fail("exit condition in bit-clearing loop is not understood");
      Cur = ExitWhen ? F : T;
    } else {
      return false;
    }
    if (!L.contains(Cur))
      return false;
  } while (Cur != H);

  if (Visited != L.getNumBlocks())
    return false;

  // Find BLSR state phi.
  PHINode *XPhi = nullptr;
  Value *XNext = nullptr;
  for (PHINode &P : H->phis()) {
    Value *Inc = P.getIncomingValueForBlock(Latch);
    if (isBlsrOf(Inc, &P)) {
      if (XPhi)
        return M.fail("multiple lowest-bit-clearing phis in one loop");
      XPhi = &P;
      XNext = Inc;
    }
  }
  if (!XPhi)
    return false;

  M.Near = true;
  M.Shape = Form::SelectBlsrMask;
  M.Width = XPhi->getType()->getIntegerBitWidth();
  M.WordPhi = XPhi;
  if (HasSideEffect)
    return M.fail("lowest-bit-clearing loop has memory or side-effecting instructions");

  // All other header phis must be constant-step linear counters.
  for (PHINode &P : H->phis()) {
    if (&P == XPhi)
      continue;
    auto Next = linearInLoop(L, P.getIncomingValueForBlock(Latch));
    if (!Next)
      return M.fail("non-linear header phi in lowest-bit-clearing loop");
    const Lin D = Next->minus(Lin::of(&P, Next->width()));
    if (!D.isConst())
      return M.fail("non-constant step header phi in lowest-bit-clearing loop");
    M.Moves.set(&P, D.C);
  }

  // Classify every exit clause: rank exit, optional trip-bound exit, optional x==0 exit.
  const ExitCond *RankExit = nullptr;
  const ExitCond *BoundExit = nullptr;
  const ExitCond *ZeroExit = nullptr;

  for (const ExitCond &E : Exits) {
    if (E.IsRawCond)
      return M.fail("unsupported raw bit exit in lowest-bit-clearing loop");
    CmpInst::Predicate P = E.P;
    Value *A = E.A, *B = E.B;
    if (L.isLoopInvariant(A) && !L.isLoopInvariant(B)) {
      std::swap(A, B);
      P = CmpInst::getSwappedPredicate(P);
    }
    // Check x == 0 exit.
    if ((A == XPhi || A == XNext) && isa<ConstantInt>(B) && cast<ConstantInt>(B)->isZero() && P == CmpInst::ICMP_EQ) {
      if (ZeroExit)
        return M.fail("multiple zero-word exits in lowest-bit-clearing loop");
      ZeroExit = &E;
      continue;
    }
    // Check linear counter exit.
    auto LA = linearInLoop(L, A), LB = linearInLoop(L, B);
    if (!LA || !LB)
      return M.fail("exit test in lowest-bit-clearing loop is not linear");
    auto DA = stepOf(*LA, M.Moves, L), DB = stepOf(*LB, M.Moves, L);
    if (!DA || !DB)
      return M.fail("exit test in lowest-bit-clearing loop has unknown step");
    const APInt Diff = *DA - *DB;
    if (!Diff.isOne() && !Diff.isAllOnes())
      return M.fail("exit counter does not step by +-1");

    // Identify which single phi drives this test.
    PHINode *Driver = nullptr;
    for (auto &[V, K] : LA->T) {
      if (auto *Phi = dyn_cast<PHINode>(V); Phi && Phi->getParent() == H) {
        if (Driver && Driver != Phi)
          return M.fail("exit test depends on multiple phis");
        Driver = Phi;
      }
    }
    if (!Driver || !L.isLoopInvariant(B))
      return M.fail("exit test is not a single counter against an invariant");

    const APInt *Step = M.Moves.find(Driver);
    if (!Step || (!Step->isOne() && !Step->isAllOnes()))
      return M.fail("counter phi does not step by +-1");

    // Distinguish constant trip-bound counter (e.g., `i` initialized to constant 0..B) from dynamic rank counter.
    BasicBlock *Pre = L.getLoopPreheader();
    Value *InitVal = Pre ? Driver->getIncomingValueForBlock(Pre) : nullptr;
    if (!InitVal) {
      for (unsigned K = 0; K < Driver->getNumIncomingValues(); ++K)
        if (!L.contains(Driver->getIncomingBlock(K)))
          InitVal = Driver->getIncomingValue(K);
    }
    auto *InitC = dyn_cast_or_null<ConstantInt>(InitVal);
    auto *BoundC = dyn_cast<ConstantInt>(B);

    // A trip-bound counter has BOTH constant init and constant bound (e.g. `for _ in 0..64`),
    // AND stands after the rank check (or is distinct from the rank phi).
    const bool LooksLikeFixedBound = InitC && BoundC && Step->isOne() && P == CmpInst::ICMP_EQ &&
                                     (LA->minus(Lin::of(Driver, LA->width())).isConst());
    if (LooksLikeFixedBound && !BoundExit) {
      const int64_t Offset = LA->minus(Lin::of(Driver, LA->width())).C.getSExtValue();
      const uint64_t Start = InitC->getZExtValue();
      const uint64_t End = BoundC->getZExtValue();
      if (Offset == 1 && End > Start && (End - Start) <= 1024) {
        // Post-increment test `(i + 1) == End` => executes `End - Start` turns before exiting.
        BoundExit = &E;
        M.HasBound = true;
        M.Bound = End - Start;
        M.IdxOrPosPhi = Driver;
        continue;
      }
    }

    if (RankExit)
      return M.fail("multiple rank exits in lowest-bit-clearing loop");

    // Validate rank exit semantics:
    //   Case 1 (pre-update): `r == 0` / `r <=s 0` with step -1, or `c == target` / `c >=u target` with step +1.
    //   Case 2 (rotated post-update do-while): `(r - 1) == 0` / `(r - 1) <=s 0` with step -1, or `(c + 1) == target` with step +1.
    const Lin DeltaFromPhi = LA->minus(Lin::of(Driver, LA->width()));
    if (!DeltaFromPhi.isConst())
      return M.fail("rank exit offset is not constant");
    const int64_t DeltaVal = DeltaFromPhi.C.getSExtValue();

    if (Step->isAllOnes()) {
      if (!BoundC || !BoundC->isZero())
        return M.fail("decrementing rank exit must compare against 0");
      if (DeltaVal == 0) {
        M.RankIsPostUpdate = false;
      } else if (DeltaVal == -1) {
        M.RankIsPostUpdate = true;
      } else {
        return M.fail("unsupported offset on decrementing rank exit");
      }
      if (P == CmpInst::ICMP_EQ) {
        M.RankAscending = false;
        M.RankSignedNonNeg = false;
      } else if (P == CmpInst::ICMP_SLE) {
        M.RankAscending = false;
        M.RankSignedNonNeg = true;
      } else {
        return M.fail("unsupported predicate on decrementing rank exit");
      }
    } else {
      if (DeltaVal == 0) {
        M.RankIsPostUpdate = false;
      } else if (DeltaVal == 1) {
        M.RankIsPostUpdate = true;
      } else {
        return M.fail("unsupported offset on ascending rank exit");
      }
      if (P != CmpInst::ICMP_EQ && P != CmpInst::ICMP_UGE)
        return M.fail("unsupported predicate on ascending rank exit");
      M.RankAscending = true;
      M.RankTarget = B;
    }
    M.RankOrCntPhi = Driver;
    RankExit = &E;
  }

  if (!RankExit)
    return M.fail("lowest-bit-clearing loop has no recognized rank exit");
  if (M.RankOrCntPhi->getType()->getIntegerBitWidth() > 64)
    return M.fail("rank counter wider than 64 bits");
  if (M.RankIsPostUpdate && BoundExit)
    return M.fail("rotated post-update select with separate fixed bound exit is not supported");
  if (ZeroExit && BoundExit)
    return M.fail("lowest-bit-clearing loop has both zero exit and fixed bound exit");

  M.PrimaryFrom = RankExit->From;
  M.PrimaryTo = RankExit->To;
  if (BoundExit) {
    M.SecondaryFrom = BoundExit->From;
    M.SecondaryTo = BoundExit->To;
  }
  if (ZeroExit) {
    M.HasZeroExit = true;
    M.HasZeroGuard = true;
    M.ZeroFrom = ZeroExit->From;
    M.ZeroTo = ZeroExit->To;
    const bool ZeroOnNext = (ZeroExit->A == XNext || ZeroExit->B == XNext);
    if (ZeroOnNext != M.RankIsPostUpdate)
      return M.fail("zero exit timing disagrees with rank exit timing");
    auto NeedsR = [&](BasicBlock *ExitBB, BasicBlock *FromBB) {
      for (const PHINode &P : ExitBB->phis()) {
        int Idx = P.getBasicBlockIndex(FromBB);
        if (Idx >= 0) {
          Value *V = P.getIncomingValue(unsigned(Idx));
          if (V != XPhi && V != XNext && !L.isLoopInvariant(V) && !isa<Constant>(V))
            return true;
        }
      }
      return false;
    };
    if (NeedsR(M.PrimaryTo, M.PrimaryFrom) || NeedsR(M.ZeroTo, M.ZeroFrom))
      M.NeedsPopcnt = true;
  }

  // Verify exit live-outs are resolvable.
  if (!checkExitLiveOuts(M, L, M.PrimaryFrom, M.PrimaryTo, /*IsPrimary=*/true))
    return false;
  if (BoundExit && !checkExitLiveOuts(M, L, M.SecondaryFrom, M.SecondaryTo, /*IsPrimary=*/false))
    return false;
  if (ZeroExit && !checkExitLiveOuts(M, L, M.ZeroFrom, M.ZeroTo, /*IsPrimary=*/true))
    return false;

  if (BoundExit && RankExit->Pos >= BoundExit->Pos)
    return M.fail("fixed bound exit precedes rank exit");

  if (!M.RankIsPostUpdate) {
    for (const PHINode &P : M.PrimaryTo->phis()) {
      int Idx = P.getBasicBlockIndex(M.PrimaryFrom);
      if (Idx >= 0 && P.getIncomingValue(unsigned(Idx)) == XNext)
        return M.fail("pre-update rank exit returns post-clear value");
    }
  }
  return true;
}

// -- Sub-matcher 2: Select Bitscan (`for i in 0..B { if (x >> i) & 1 { if r == 0 return i; r--; } }`) -----------------

bool matchSelectBitscan(const Loop &L, BitclosedMatch &M) {
  using namespace PatternMatch;
  BasicBlock *H = L.getHeader(), *Latch = L.getLoopLatch();
  if (!Latch || L.getNumBlocks() > 5)
    return false;

  // Zero memory / side effects allowed.
  for (const BasicBlock *B : L.blocks()) {
    for (const Instruction &I : *B) {
      if (auto *C = dyn_cast<CallInst>(&I)) {
        if (!isHarmlessCall(*C))
          return false;
      } else if (!I.isTerminator() && (I.mayReadOrWriteMemory() || I.mayThrow() || !I.willReturn())) {
        return false;
      }
    }
  }

  // Find bit-index phi `I` (starts at 0, steps +1 at latch, bounded by constant B <= 64).
  PHINode *IPhi = nullptr;
  Value *INext = nullptr;
  uint64_t Bound = 0;
  BasicBlock *ExhaustFrom = nullptr, *ExhaustTo = nullptr;

  auto *LatchBr = dyn_cast<CondBrInst>(Latch->getTerminator());
  if (!LatchBr)
    return false;
  BasicBlock *LT = LatchBr->getSuccessor(0), *LF = LatchBr->getSuccessor(1);
  if (LT != H && LF != H)
    return false;
  const bool ExhaustWhen = (LF == H);
  ExhaustFrom = Latch;
  ExhaustTo = ExhaustWhen ? LT : LF;
  if (L.contains(ExhaustTo))
    return false;

  auto *LatchCmp = dyn_cast<ICmpInst>(LatchBr->getCondition());
  if (!LatchCmp)
    return false;
  CmpInst::Predicate LP = ExhaustWhen ? LatchCmp->getPredicate() : LatchCmp->getInversePredicate();
  Value *LA = LatchCmp->getOperand(0), *LB = LatchCmp->getOperand(1);
  if (isa<ConstantInt>(LA) && !isa<ConstantInt>(LB)) {
    std::swap(LA, LB);
    LP = CmpInst::getSwappedPredicate(LP);
  }
  auto *BoundC = dyn_cast<ConstantInt>(LB);
  if (!BoundC || (LP != CmpInst::ICMP_EQ && LP != CmpInst::ICMP_UGE))
    return false;

  for (PHINode &P : H->phis()) {
    Value *Inc = P.getIncomingValueForBlock(Latch);
    if (match(Inc, m_c_Add(m_Specific(&P), m_One()))) {
      Value *Init = nullptr;
      for (unsigned K = 0; K < P.getNumIncomingValues(); ++K)
        if (!L.contains(P.getIncomingBlock(K)))
          Init = P.getIncomingValue(K);
      if (auto *IC = dyn_cast_or_null<ConstantInt>(Init); IC && IC->isZero()) {
        if (LA == Inc) {
          IPhi = &P;
          INext = Inc;
          Bound = BoundC->getZExtValue();
          break;
        }
        if (LA == &P && (LP == CmpInst::ICMP_UGE || LP == CmpInst::ICMP_EQ)) {
          // LLVM folded `(i + 1) < B` into `i < B - 1` (exit when `i >= B - 1`).
          IPhi = &P;
          INext = Inc;
          Bound = BoundC->getZExtValue() + 1;
          break;
        }
      }
    }
  }
  if (!IPhi || Bound == 0 || Bound > 64)
    return false;

  // Check if there is a shifting word phi `XCur = XCur >> 1` or an invariant word `X` indexed by `IPhi`.
  PHINode *ShiftPhi = nullptr;
  for (PHINode &P : H->phis()) {
    if (&P == IPhi)
      continue;
    const unsigned PW = widthOf(P.getType());
    if ((PW == 32 || PW == 64) && match(P.getIncomingValueForBlock(Latch), m_LShr(m_Specific(&P), m_One())))
      ShiftPhi = &P;
  }

  // Header must branch on bit test of `(X >> I) & 1` / `(X & (1 << I))` / `(XCur & 1)`.
  auto *HBr = dyn_cast<CondBrInst>(H->getTerminator());
  if (!HBr)
    return false;
  BasicBlock *HT = HBr->getSuccessor(0), *HF = HBr->getSuccessor(1);
  if (!L.contains(HT) || !L.contains(HF))
    return false; // must be internal diamond on bit test!

  Value *WordSrc = nullptr;
  unsigned Width = 0;
  bool WantOne = true;
  bool BitMatchOnTrue = true;

  auto MatchIndexedBit = [&](Value *Cond) -> bool {
    auto *IC = dyn_cast<ICmpInst>(Cond);
    Value *Expr = Cond;
    CmpInst::Predicate P = CmpInst::ICMP_NE;
    uint64_t CmpVal = 0;
    bool IsI1Trunc = false;
    if (IC) {
      P = IC->getPredicate();
      Expr = IC->getOperand(0);
      Value *RHS = IC->getOperand(1);
      if (isa<ConstantInt>(Expr) && !isa<ConstantInt>(RHS)) {
        std::swap(Expr, RHS);
        P = CmpInst::getSwappedPredicate(P);
      }
      auto *RC = dyn_cast<ConstantInt>(RHS);
      if (!RC || (P != CmpInst::ICMP_NE && P != CmpInst::ICMP_EQ))
        return false;
      CmpVal = RC->getZExtValue();
    } else if (match(Cond, m_Trunc(m_Value(Expr)))) {
      IsI1Trunc = true;
    } else {
      return false;
    }

    // Pattern A: ((X >> I) & 1) != 0 / == 0 / == 1, or trunc(X >> I to i1)
    Value *Base = nullptr, *Idx = nullptr;
    Value *Core = Expr;
    if (!IsI1Trunc) {
      Value *Inner = nullptr;
      if (match(Expr, m_c_And(m_Value(Inner), m_One())))
        Core = Inner;
    }
    if (match(Core, m_LShr(m_Value(Base), m_Value(Idx)))) {
      if (L.isLoopInvariant(Base) && stripShiftAmount(Idx, widthOf(Base->getType())) == IPhi) {
        Width = widthOf(Base->getType());
        if (Width == 32 || Width == 64) {
          WordSrc = Base;
          if (IsI1Trunc) {
            BitMatchOnTrue = true;
            WantOne = true;
          } else {
            const bool TrueIsOne = (P == CmpInst::ICMP_NE && CmpVal == 0) || (P == CmpInst::ICMP_EQ && CmpVal == 1);
            const bool TrueIsZero = (P == CmpInst::ICMP_EQ && CmpVal == 0) || (P == CmpInst::ICMP_NE && CmpVal == 1);
            if (!TrueIsOne && !TrueIsZero)
              return false;
            BitMatchOnTrue = TrueIsOne;
            WantOne = true;
          }
          return true;
        }
      }
    }
    // Pattern B: (X & (1 << I)) != 0 / == 0
    if (!IsI1Trunc && CmpVal == 0 &&
        match(Expr, m_c_And(m_Value(Base), m_Shl(m_One(), m_Value(Idx))))) {
      if (L.isLoopInvariant(Base) && stripShiftAmount(Idx, widthOf(Base->getType())) == IPhi) {
        Width = widthOf(Base->getType());
        if (Width == 32 || Width == 64) {
          WordSrc = Base;
          BitMatchOnTrue = (P == CmpInst::ICMP_NE);
          WantOne = true;
          return true;
        }
      }
    }
    // Pattern C: shifting word phi `(ShiftPhi & 1) != 0` or `trunc(ShiftPhi to i1)`
    if (ShiftPhi && Core == ShiftPhi) {
      Width = widthOf(ShiftPhi->getType());
      WordSrc = ShiftPhi;
      if (IsI1Trunc) {
        BitMatchOnTrue = true;
        WantOne = true;
      } else {
        const bool TrueIsOne = (P == CmpInst::ICMP_NE && CmpVal == 0) || (P == CmpInst::ICMP_EQ && CmpVal == 1);
        const bool TrueIsZero = (P == CmpInst::ICMP_EQ && CmpVal == 0) || (P == CmpInst::ICMP_NE && CmpVal == 1);
        if (!TrueIsOne && !TrueIsZero)
          return false;
        BitMatchOnTrue = TrueIsOne;
        WantOne = true;
      }
      return true;
    }
    return false;
  };

  if (!MatchIndexedBit(HBr->getCondition()))
    return false;

  // Determine which arm is the "hit" arm (has the early found exit) vs "miss" arm (goes directly to Latch).
  BasicBlock *ArmA = BitMatchOnTrue ? HT : HF; // bit == 1 arm
  BasicBlock *ArmB = BitMatchOnTrue ? HF : HT; // bit == 0 arm
  BasicBlock *HitBB = nullptr;
  if (ArmB == Latch && ArmA != Latch) {
    HitBB = ArmA;
    WantOne = true;
  } else if (ArmA == Latch && ArmB != Latch) {
    HitBB = ArmB;
    WantOne = false;
  } else {
    return false;
  }

  M.Near = true;
  M.Shape = Form::SelectBitscan;
  M.Width = Width;
  M.Bound = Bound;
  M.HasBound = true;
  M.IdxOrPosPhi = IPhi;
  M.BitscanWantOne = WantOne;
  M.BitscanShiftsWord = (ShiftPhi != nullptr);
  if (ShiftPhi)
    M.WordPhi = ShiftPhi;
  else
    M.WordInit = WordSrc;

  if (Bound > Width)
    return M.fail("bitscan bound exceeds word width");

  // HitBB must check `R == 0` (or `C == Target`) -> exit to FoundTo, else update R (in HitBB or a single continuation block) -> Latch.
  auto *HitBr = dyn_cast<CondBrInst>(HitBB->getTerminator());
  if (!HitBr)
    return M.fail("bitscan hit block does not end with conditional exit");
  BasicBlock *HitT = HitBr->getSuccessor(0), *HitF = HitBr->getSuccessor(1);
  if (L.contains(HitT) == L.contains(HitF))
    return M.fail("bitscan hit block does not exit the loop on rank match");
  const bool FoundWhen = L.contains(HitF);
  BasicBlock *FoundTo = FoundWhen ? HitT : HitF;
  BasicBlock *ContBB = FoundWhen ? HitF : HitT;

  // ContBB must be Latch or branch unconditionally to Latch.
  BasicBlock *LatchPredFromHit = nullptr;
  if (ContBB == Latch) {
    LatchPredFromHit = HitBB;
  } else {
    auto *UB = dyn_cast<UncondBrInst>(ContBB->getTerminator());
    if (!UB || UB->getSuccessor(0) != Latch)
      return M.fail("bitscan continuation block does not rejoin latch");
    LatchPredFromHit = ContBB;
  }
  if (L.getNumBlocks() != (ContBB == Latch ? 3u : 4u))
    return M.fail("bitscan loop has unexpected extra blocks");

  auto *HitCmp = dyn_cast<ICmpInst>(HitBr->getCondition());
  if (!HitCmp)
    return M.fail("bitscan rank check is not an integer compare");
  CmpInst::Predicate HP = FoundWhen ? HitCmp->getPredicate() : HitCmp->getInversePredicate();
  Value *HA = HitCmp->getOperand(0), *HB = HitCmp->getOperand(1);
  if (L.isLoopInvariant(HA) && !L.isLoopInvariant(HB)) {
    std::swap(HA, HB);
    HP = CmpInst::getSwappedPredicate(HP);
  }
  if (HP != CmpInst::ICMP_EQ || !L.isLoopInvariant(HB))
    return M.fail("bitscan rank check is not equality against an invariant");

  auto *RPhi = dyn_cast<PHINode>(HA);
  if (!RPhi || RPhi->getParent() != H || RPhi == IPhi || RPhi == ShiftPhi)
    return M.fail("bitscan rank check does not test a rank header phi");

  // Check RPhi's update at Latch: must be a Latch PHI selecting `RPhi` from MissBB (Header) and `RPhi - 1` (or `RPhi + 1`) from LatchPredFromHit.
  auto *RLatchPhi = dyn_cast<PHINode>(RPhi->getIncomingValueForBlock(Latch));
  if (!RLatchPhi || RLatchPhi->getParent() != Latch || RLatchPhi->getNumIncomingValues() != 2)
    return M.fail("bitscan rank phi is not merged cleanly at latch");
  if (RLatchPhi->getIncomingValueForBlock(H) != RPhi)
    return M.fail("bitscan rank phi changes on non-matching bit");
  Value *RHitNext = RLatchPhi->getIncomingValueForBlock(LatchPredFromHit);
  if (match(RHitNext, m_c_Add(m_Specific(RPhi), m_AllOnes())) || match(RHitNext, m_Sub(m_Specific(RPhi), m_One()))) {
    auto *ZeroC = dyn_cast<ConstantInt>(HB);
    if (!ZeroC || !ZeroC->isZero())
      return M.fail("decrementing bitscan rank must compare against 0");
    M.RankAscending = false;
  } else if (match(RHitNext, m_c_Add(m_Specific(RPhi), m_One()))) {
    M.RankAscending = true;
    M.RankTarget = HB;
  } else {
    return M.fail("bitscan rank phi does not step by +-1 on matching bit");
  }

  // Ensure no other unexpected header phis exist.
  for (PHINode &P : H->phis()) {
    if (&P != IPhi && &P != RPhi && &P != ShiftPhi)
      return M.fail("bitscan loop has extra unsupported header phi");
  }

  M.RankOrCntPhi = RPhi;
  M.Moves.set(IPhi, APInt(IPhi->getType()->getIntegerBitWidth(), 1));
  M.PrimaryFrom = HitBB;
  M.PrimaryTo = FoundTo;
  M.SecondaryFrom = ExhaustFrom;
  M.SecondaryTo = ExhaustTo;

  // Check if ExhaustTo uses RPhi / RLatchPhi (which requires popcnt).
  for (const PHINode &P : ExhaustTo->phis()) {
    int Idx = P.getBasicBlockIndex(ExhaustFrom);
    if (Idx >= 0) {
      Value *V = P.getIncomingValue(unsigned(Idx));
      if (V == RLatchPhi || V == RPhi)
        M.NeedsPopcnt = true;
      else if (V != IPhi && V != INext && V != ShiftPhi && !L.isLoopInvariant(V) && !isa<Constant>(V))
        return M.fail("bitscan exhaust exit has unsupported live-out");
    }
  }
  for (const PHINode &P : FoundTo->phis()) {
    int Idx = P.getBasicBlockIndex(HitBB);
    if (Idx >= 0) {
      Value *V = P.getIncomingValue(unsigned(Idx));
      if (!M.canResolveOnExit(V, L, /*IsPrimary=*/true))
        return M.fail("bitscan found exit has unsupported live-out");
    }
  }
  return true;
}

// -- Sub-matcher 3: Word-Shifting Unary Prefix (`while ((w & top) && cnt < max_k) { cnt++; w <<= 1; }`) ---------------

bool matchUnaryShift(const Loop &L, BitclosedMatch &M) {
  using namespace PatternMatch;
  BasicBlock *H = L.getHeader(), *Latch = L.getLoopLatch();
  if (!Latch)
    return false;

  DenseMap<const Instruction *, unsigned> PosMap;
  SmallVector<ExitCond, 6> Exits;
  BasicBlock *Cur = H;
  unsigned Visited = 0;
  bool HasSideEffect = false;
  do {
    if (++Visited > L.getNumBlocks())
      return false;
    for (Instruction &I : *Cur) {
      PosMap[&I] = unsigned(PosMap.size());
      if (auto *C = dyn_cast<CallInst>(&I)) {
        if (!isHarmlessCall(*C))
          HasSideEffect = true;
      } else if (!I.isTerminator() && (I.mayReadOrWriteMemory() || I.mayThrow() || !I.willReturn())) {
        HasSideEffect = true;
      }
    }
    Instruction *Term = Cur->getTerminator();
    if (auto *UB = dyn_cast<UncondBrInst>(Term)) {
      Cur = UB->getSuccessor(0);
    } else if (auto *CB = dyn_cast<CondBrInst>(Term)) {
      BasicBlock *T = CB->getSuccessor(0), *F = CB->getSuccessor(1);
      if (L.contains(T) == L.contains(F))
        return false;
      const bool ExitWhen = L.contains(F);
      if (!collectExitClauses(CB->getCondition(), ExitWhen, *CB, ExitWhen ? T : F, L, PosMap, Exits))
        return false;
      Cur = ExitWhen ? F : T;
    } else {
      return false;
    }
    if (!L.contains(Cur))
      return false;
  } while (Cur != H);
  if (Visited != L.getNumBlocks())
    return false;

  // Find a word phi shifting by constant 1 (`shl WPhi, 1` or `lshr WPhi, 1`).
  PHINode *WPhi = nullptr;
  Value *WNext = nullptr;
  bool IsLead = true;
  for (PHINode &P : H->phis()) {
    const unsigned PW = widthOf(P.getType());
    if (PW != 32 && PW != 64)
      continue;
    Value *Inc = P.getIncomingValueForBlock(Latch);
    if (match(Inc, m_Shl(m_Specific(&P), m_One()))) {
      if (WPhi)
        return M.fail("multiple shifting word phis in unary prefix loop");
      WPhi = &P;
      WNext = Inc;
      IsLead = true;
    } else if (match(Inc, m_LShr(m_Specific(&P), m_One()))) {
      if (WPhi)
        return M.fail("multiple shifting word phis in unary prefix loop");
      WPhi = &P;
      WNext = Inc;
      IsLead = false;
    }
  }
  if (!WPhi)
    return false;

  M.Near = true;
  M.Shape = IsLead ? Form::UnaryL1 : Form::UnaryT1;
  M.Width = WPhi->getType()->getIntegerBitWidth();
  M.WordPhi = WPhi;
  if (HasSideEffect)
    return M.fail("unary prefix loop has memory or side-effecting instructions");

  for (PHINode &P : H->phis()) {
    if (&P == WPhi)
      continue;
    auto Next = linearInLoop(L, P.getIncomingValueForBlock(Latch));
    if (!Next)
      return M.fail("non-linear header phi in unary prefix loop");
    const Lin D = Next->minus(Lin::of(&P, Next->width()));
    if (!D.isConst())
      return M.fail("non-constant step header phi in unary prefix loop");
    M.Moves.set(&P, D.C);
  }

  // Classify exits: bit-test exit (required), optional cap exit, optional word==0 exit.
  const ExitCond *BitExit = nullptr;
  const ExitCond *CapExit = nullptr;
  const ExitCond *ZeroExit = nullptr;
  bool MatchOnes = true;

  for (const ExitCond &E : Exits) {
    // Pattern 0: LLVM instcombine folds `w != 0 && (signed)w >= 0` into `w >s 0` (exit: `w <=s 0`)!
    if (!E.IsRawCond && IsLead) {
      CmpInst::Predicate P = E.P;
      Value *A = E.A, *B = E.B;
      if (isa<ConstantInt>(A) && !isa<ConstantInt>(B)) {
        std::swap(A, B);
        P = CmpInst::getSwappedPredicate(P);
      }
      if ((A == WPhi || A == WNext) && isa<ConstantInt>(B) && cast<ConstantInt>(B)->isZero() && P == CmpInst::ICMP_SLE) {
        if (BitExit)
          return M.fail("multiple bit-test exits in unary prefix loop");
        MatchOnes = false;
        M.HasZeroGuard = true;
        M.UnaryPostShift = (A == WNext);
        BitExit = &E;
        continue;
      }
    }
    // Pattern 1: LLVM instcombine folds `((w >> 1) & 1) == 0 / != 0` into `(w & 2) == 0 / != 0`!
    if (!E.IsRawCond && !IsLead) {
      CmpInst::Predicate P = E.P;
      Value *A = E.A, *B = E.B;
      if (isa<ConstantInt>(A) && !isa<ConstantInt>(B)) {
        std::swap(A, B);
        P = CmpInst::getSwappedPredicate(P);
      }
      const APInt *Mask2 = nullptr;
      auto *RC = dyn_cast<ConstantInt>(B);
      if (RC && match(A, m_c_And(m_Specific(WPhi), m_APInt(Mask2))) && *Mask2 == 2) {
        const bool ExitOnBit1 = (P == CmpInst::ICMP_NE && RC->isZero()) || (P == CmpInst::ICMP_EQ && RC->getValue() == 2);
        const bool ExitOnBit0 = (P == CmpInst::ICMP_EQ && RC->isZero()) || (P == CmpInst::ICMP_NE && RC->getValue() == 2);
        if (ExitOnBit1 || ExitOnBit0) {
          if (BitExit)
            return M.fail("multiple bit-test exits in unary prefix loop");
          MatchOnes = ExitOnBit0;
          M.UnaryPostShift = true;
          BitExit = &E;
          continue;
        }
      }
    }
    // Pattern 2: Standard single-bit test on WPhi or WNext.
    if (auto BT = matchSingleBitTest(E.RawCond)) {
      if (BT->Word == WPhi || BT->Word == WNext) {
        if (BT->Lead != IsLead)
          return M.fail("bit test end disagrees with shift direction");
        if (BitExit)
          return M.fail("multiple bit-test exits in unary prefix loop");
        const bool ExitMeansBitIsOne = (E.RawWhen == BT->TrueMeansOne);
        MatchOnes = !ExitMeansBitIsOne;
        BitExit = &E;
        M.UnaryPostShift = (BT->Word == WNext);
        continue;
      }
    }
    // Pattern 3: Explicit word == 0 exit (on WPhi or WNext).
    if (!E.IsRawCond) {
      CmpInst::Predicate P = E.P;
      Value *A = E.A, *B = E.B;
      if (L.isLoopInvariant(A) && !L.isLoopInvariant(B)) {
        std::swap(A, B);
        P = CmpInst::getSwappedPredicate(P);
      }
      if ((A == WPhi || A == WNext) && isa<ConstantInt>(B) && cast<ConstantInt>(B)->isZero() && P == CmpInst::ICMP_EQ) {
        ZeroExit = &E;
        M.HasZeroGuard = true;
        continue;
      }
      // Pattern 4: Linear counter cap exit.
      auto LA = linearInLoop(L, A), LB = linearInLoop(L, B);
      if (!LA || !LB)
        return M.fail("unrecognized non-linear exit in unary prefix loop");
      auto DA = stepOf(*LA, M.Moves, L), DB = stepOf(*LB, M.Moves, L);
      if (!DA || !DB || (!(*DA - *DB).isOne() && !(*DA - *DB).isAllOnes()))
        return M.fail("cap exit counter does not step by +-1");
      PHINode *Driver = nullptr;
      for (auto &[V, K] : LA->T) {
        if (auto *Phi = dyn_cast<PHINode>(V); Phi && Phi->getParent() == H) {
          if (Driver && Driver != Phi)
            return M.fail("cap exit depends on multiple phis");
          Driver = Phi;
        }
      }
      if (!Driver || !L.isLoopInvariant(B))
        return M.fail("cap exit is not a single counter against an invariant");
      if (CapExit)
        return M.fail("multiple cap exits in unary prefix loop");
      const APInt *Step = M.Moves.find(Driver);
      const Lin Off = LA->minus(Lin::of(Driver, LA->width()));
      if (!Step || !Off.isConst())
        return M.fail("cap exit offset is not constant");
      const int64_t Delta = Off.C.getSExtValue();
      if (Step->isOne()) {
        if (Delta == 0 && (P == CmpInst::ICMP_UGE || P == CmpInst::ICMP_EQ)) {
          M.CapIsPostUpdate = false;
          M.CapIsRemDown = false;
          M.CapLimit = B;
        } else if (Delta == 1 && (P == CmpInst::ICMP_EQ || P == CmpInst::ICMP_UGE)) {
          M.CapIsPostUpdate = true;
          M.CapIsRemDown = false;
          M.CapLimit = B;
        } else {
          return M.fail("unsupported ascending cap predicate in unary prefix loop");
        }
      } else if (Step->isAllOnes()) {
        auto *ZC = dyn_cast<ConstantInt>(B);
        if (!ZC || !ZC->isZero() || (P != CmpInst::ICMP_EQ && P != CmpInst::ICMP_SLE))
          return M.fail("unsupported decrementing cap predicate in unary prefix loop");
        if (Delta != 0 && Delta != -1)
          return M.fail("unsupported decrementing cap offset in unary prefix loop");
        M.CapIsRemDown = true;
        M.CapIsPostUpdate = (Delta == -1);
      } else {
        return M.fail("cap phi step is not +-1");
      }
      M.HasCap = true;
      M.RankOrCntPhi = Driver;
      CapExit = &E;
      continue;
    }
    return M.fail("unrecognized exit in unary prefix loop");
  }

  if (!BitExit)
    return M.fail("shifting word loop has no recognized leading/trailing bit-test exit");

  M.Shape = IsLead ? (MatchOnes ? Form::UnaryL1 : Form::UnaryL0) : (MatchOnes ? Form::UnaryT1 : Form::UnaryT0);
  if (!MatchOnes && !M.HasCap && !M.HasZeroGuard)
    return M.fail("uncapped zero-prefix loop without word != 0 guard can diverge on word == 0");
  if (M.UnaryPostShift && M.HasCap && !M.CapIsPostUpdate)
    return M.fail("mixed pre-update cap and post-shift bit test in unary loop");
  if (ZeroExit && ((ZeroExit->A == WNext || ZeroExit->B == WNext) != M.UnaryPostShift))
    return M.fail("zero exit timing disagrees with bit test timing in unary loop");

  // Pick a counter phi if not already chosen via CapExit.
  if (!M.RankOrCntPhi) {
    for (auto &[V, Step] : M.Moves) {
      if (auto *P = dyn_cast<PHINode>(V); P && (Step.isOne() || Step.isAllOnes())) {
        M.RankOrCntPhi = P;
        break;
      }
    }
  }
  if (M.HasCap && M.CapIsPostUpdate && CapExit->Pos < BitExit->Pos)
    return M.fail("post-update cap exit precedes bit test");
  if (ZeroExit && ZeroExit->To != BitExit->To)
    return M.fail("word == 0 exit goes to a different block than bit-test exit");

  M.PrimaryFrom = BitExit->From;
  M.PrimaryTo = BitExit->To;
  if (CapExit) {
    M.SecondaryFrom = CapExit->From;
    M.SecondaryTo = CapExit->To;
  }
  if (ZeroExit) {
    M.ZeroFrom = ZeroExit->From;
    M.ZeroTo = ZeroExit->To;
  }

  if (!checkExitLiveOuts(M, L, M.PrimaryFrom, M.PrimaryTo, /*IsPrimary=*/true))
    return false;
  if (CapExit && !checkExitLiveOuts(M, L, M.SecondaryFrom, M.SecondaryTo, /*IsPrimary=*/false))
    return false;
  for (BasicBlock *ExitBB : {M.PrimaryTo, M.SecondaryTo}) {
    if (!ExitBB)
      continue;
    BasicBlock *FromBB = (ExitBB == M.PrimaryTo) ? M.PrimaryFrom : M.SecondaryFrom;
    for (const PHINode &P : ExitBB->phis()) {
      int Idx = P.getBasicBlockIndex(FromBB);
      if (Idx < 0)
        continue;
      Value *V = P.getIncomingValue(unsigned(Idx));
      if (!M.UnaryPostShift && V == WNext && !M.CapIsPostUpdate)
        return M.fail("pre-shift unary exit uses post-shift word");
      if (M.UnaryPostShift && V == WPhi)
        return M.fail("post-shift unary exit uses pre-shift word");
    }
  }
  return true;
}

// -- Sub-matcher 4: Indexed Bit-Cursor Unary Prefix (`alac::dec::decode_rice_symbol` & general bit-readers) -----------

// Matches `(buf_len << 3) == (0 - zext(cur_len - pos))` or `(buf_len << 3) + zext(cur_len - pos) == 0`.
bool matchShl3EofCheck(Value *Cond, bool ExitWhenTrue, const Loop &L, PHINode *PosPhi,
                       PHINode *&BufLenOut, PHINode *&CurLenOut) {
  using namespace PatternMatch;
  auto *IC = dyn_cast<ICmpInst>(Cond);
  if (!IC)
    return false;
  CmpInst::Predicate P = ExitWhenTrue ? IC->getPredicate() : IC->getInversePredicate();
  if (P != CmpInst::ICMP_EQ)
    return false;
  Value *A = IC->getOperand(0), *B = IC->getOperand(1);
  auto MatchPair = [&](Value *ShlSide, Value *NegSide) -> bool {
    Value *BufLen = nullptr, *DiffExt = nullptr, *CurLen = nullptr;
    if (!match(ShlSide, m_Shl(m_Value(BufLen), m_SpecificInt(3))))
      return false;
    if (!match(NegSide, m_Sub(m_Zero(), m_ZExt(m_Sub(m_Value(CurLen), m_Specific(PosPhi)))))) {
      if (!match(NegSide, m_Sub(m_Zero(), m_Value(DiffExt))))
        return false;
      if (!match(DiffExt, m_ZExt(m_Sub(m_Value(CurLen), m_Specific(PosPhi)))))
        return false;
    }
    auto *BL = dyn_cast<PHINode>(BufLen);
    auto *CL = dyn_cast<PHINode>(CurLen);
    if (!BL || !CL || BL->getParent() != L.getHeader() || CL->getParent() != L.getHeader())
      return false;
    if (widthOf(BL->getType()) != 64 || widthOf(CL->getType()) > 64)
      return false;
    BufLenOut = BL;
    CurLenOut = CL;
    return true;
  };
  if (MatchPair(A, B) || MatchPair(B, A))
    return true;
  // Also match `((buf_len << 3) + zext(cur_len - pos)) == 0`
  if (auto *ZC = dyn_cast<ConstantInt>(B); ZC && ZC->isZero()) {
    Value *BufLen = nullptr, *CurLen = nullptr;
    if (match(A, m_c_Add(m_Shl(m_Value(BufLen), m_SpecificInt(3)),
                         m_ZExt(m_Sub(m_Value(CurLen), m_Specific(PosPhi)))))) {
      auto *BL = dyn_cast<PHINode>(BufLen);
      auto *CL = dyn_cast<PHINode>(CurLen);
      if (BL && CL && BL->getParent() == L.getHeader() && CL->getParent() == L.getHeader() &&
          widthOf(BL->getType()) == 64) {
        BufLenOut = BL;
        CurLenOut = CL;
        return true;
      }
    }
  }
  return false;
}

bool matchUnaryIdx(const Loop &L, BitclosedMatch &M) {
  using namespace PatternMatch;
  BasicBlock *H = L.getHeader(), *Latch = L.getLoopLatch();
  if (!Latch || L.getNumBlocks() > 24)
    return false;

  // Step 1: Locate the bit-test exit (`TermExit`) in some block `MergeBB` of L,
  // and trace its tested word back to `shl/lshr(WordPhi, PosPhi & (W-1))` along a pure fast arm.
  BasicBlock *MergeBB = nullptr, *TermTo = nullptr, *PostTermBB = nullptr;
  Value *TestedWord = nullptr;
  bool IsLead = true;
  bool MatchOnes = true;

  for (BasicBlock *BB : L.blocks()) {
    auto *CB = dyn_cast<CondBrInst>(BB->getTerminator());
    if (!CB)
      continue;
    BasicBlock *T = CB->getSuccessor(0), *F = CB->getSuccessor(1);
    if (L.contains(T) == L.contains(F))
      continue;
    const bool ExitWhen = L.contains(F);
    auto BT = matchSingleBitTest(CB->getCondition());
    if (!BT)
      continue;
    // Trace BT->Word: either directly `shl/lshr`, or a PHI in MergeBB with one incoming `shl/lshr(WordPhi, PosPhi)`.
    Value *Cand = BT->Word;
    if (auto *MP = dyn_cast<PHINode>(Cand); MP && MP->getParent() == BB && MP->getNumIncomingValues() == 2) {
      Value *V0 = MP->getIncomingValue(0), *V1 = MP->getIncomingValue(1);
      auto IsShiftOfPhi = [&](Value *V) {
        Value *W = nullptr, *S = nullptr;
        bool Matched = BT->Lead ? match(V, m_Shl(m_Value(W), m_Value(S)))
                                : match(V, m_LShr(m_Value(W), m_Value(S)));
        if (!Matched)
          return false;
        auto *WP = dyn_cast<PHINode>(W);
        auto *PP = dyn_cast<PHINode>(stripShiftAmount(S, widthOf(W->getType())));
        return WP && WP->getParent() == H && PP && PP->getParent() == H && WP != PP;
      };
      if (IsShiftOfPhi(V0) || IsShiftOfPhi(V1)) {
        MergeBB = BB;
        TermTo = ExitWhen ? T : F;
        PostTermBB = ExitWhen ? F : T;
        TestedWord = Cand;
        IsLead = BT->Lead;
        MatchOnes = !(ExitWhen == BT->TrueMeansOne);
        break;
      }
    } else {
      Value *W = nullptr, *S = nullptr;
      bool Matched = BT->Lead ? match(Cand, m_Shl(m_Value(W), m_Value(S)))
                              : match(Cand, m_LShr(m_Value(W), m_Value(S)));
      if (Matched) {
        auto *WP = dyn_cast<PHINode>(W);
        auto *PP = dyn_cast<PHINode>(stripShiftAmount(S, widthOf(W->getType())));
        if (WP && WP->getParent() == H && PP && PP->getParent() == H && WP != PP) {
          MergeBB = BB;
          TermTo = ExitWhen ? T : F;
          PostTermBB = ExitWhen ? F : T;
          TestedWord = Cand;
          IsLead = BT->Lead;
          MatchOnes = !(ExitWhen == BT->TrueMeansOne);
          break;
        }
      }
    }
  }
  if (!MergeBB)
    return false;

  // Step 2: Identify WordPhi, PosPhi, FastArmBB, and optional Refill diamond.
  PHINode *WordPhi = nullptr, *PosPhi = nullptr;
  BasicBlock *FastArmBB = nullptr;
  BasicBlock *SplitBB = nullptr;
  Value *WordShiftInst = TestedWord;

  if (auto *MP = dyn_cast<PHINode>(TestedWord); MP && MP->getParent() == MergeBB) {
    for (unsigned K = 0; K < MP->getNumIncomingValues(); ++K) {
      Value *V = MP->getIncomingValue(K);
      Value *W = nullptr, *S = nullptr;
      bool Matched = IsLead ? match(V, m_Shl(m_Value(W), m_Value(S)))
                            : match(V, m_LShr(m_Value(W), m_Value(S)));
      if (!Matched)
        continue;
      auto *WP = dyn_cast<PHINode>(W);
      auto *PP = dyn_cast<PHINode>(stripShiftAmount(S, widthOf(W->getType())));
      if (WP && WP->getParent() == H && PP && PP->getParent() == H && WP != PP) {
        WordPhi = WP;
        PosPhi = PP;
        FastArmBB = MP->getIncomingBlock(K);
        WordShiftInst = V;
        break;
      }
    }
  } else {
    Value *W = nullptr, *S = nullptr;
    (void)(IsLead ? match(TestedWord, m_Shl(m_Value(W), m_Value(S)))
                  : match(TestedWord, m_LShr(m_Value(W), m_Value(S))));
    WordPhi = cast<PHINode>(W);
    PosPhi = cast<PHINode>(stripShiftAmount(S, widthOf(W->getType())));
    // Even when LLVM sunk `shl/lshr(WordPhi, PosPhi)` into MergeBB, check whether MergeBB merges a refill diamond
    // (one predecessor is a single-predecessor FastArmBB whose incoming values keep WordPhi unchanged and set PosPhi+1).
    FastArmBB = MergeBB;
    if (pred_size(MergeBB) == 2) {
      for (PHINode &MP : MergeBB->phis()) {
        for (unsigned K = 0; K < MP.getNumIncomingValues(); ++K) {
          if (match(MP.getIncomingValue(K), m_c_Add(m_Specific(PosPhi), m_One()))) {
            BasicBlock *Cand = MP.getIncomingBlock(K);
            if (Cand && L.contains(Cand) && Cand->getSinglePredecessor() && L.contains(Cand->getSinglePredecessor())) {
              FastArmBB = Cand;
              break;
            }
          }
        }
        if (FastArmBB != MergeBB)
          break;
      }
    }
  }
  if (!WordPhi || !PosPhi)
    return false;

  const unsigned W = widthOf(WordPhi->getType());
  if (W != 32 && W != 64)
    return false;

  M.Near = true;
  M.Shape = IsLead ? (MatchOnes ? Form::UnaryIdxL1 : Form::UnaryIdxL0)
                   : (MatchOnes ? Form::UnaryIdxT1 : Form::UnaryIdxT0);
  M.Width = W;
  M.WordPhi = WordPhi;
  M.IdxOrPosPhi = PosPhi;
  M.FastArmBB = FastArmBB;

  // Record FastIncoming map for every PHI in MergeBB if MergeBB has a refill diamond.
  if (FastArmBB != MergeBB) {
    for (PHINode &P : MergeBB->phis()) {
      int Idx = P.getBasicBlockIndex(FastArmBB);
      if (Idx < 0)
        return M.fail("merge block phi missing fast-arm incoming edge");
      M.FastIncoming[&P] = P.getIncomingValue(unsigned(Idx));
    }
    SplitBB = FastArmBB->getSinglePredecessor();
    if (!SplitBB || !L.contains(SplitBB))
      return M.fail("fast arm has no single loop-internal predecessor");
    auto *SB = dyn_cast<CondBrInst>(SplitBB->getTerminator());
    if (!SB)
      return M.fail("refill split block does not end with conditional branch");
    const bool FastWhenTrue = (SB->getSuccessor(0) == FastArmBB);
    if (!FastWhenTrue && SB->getSuccessor(1) != FastArmBB)
      return M.fail("refill split does not target fast arm");
    // Evaluate SB->getCondition() over PosPhi = 0 .. W-1 to find exact RefillLimit!
    const unsigned PW = PosPhi->getType()->getIntegerBitWidth();
    uint64_t Limit = 0;
    for (uint64_t PVal = 0; PVal < W; ++PVal) {
      auto Res = evalAt(SB->getCondition(), PosPhi, APInt(PW, PVal));
      if (!Res)
        return M.fail("refill guard cannot be evaluated as a function of bit position");
      const bool TakesFast = (Res->getBoolValue() == FastWhenTrue);
      if (TakesFast) {
        if (Limit != PVal)
          return M.fail("refill guard fast region is not contiguous from 0");
        Limit = PVal + 1;
      }
    }
    if (Limit == 0)
      return M.fail("refill guard never allows fast path");
    M.RefillLimit = Limit;
  } else {
    SplitBB = MergeBB;
    M.RefillLimit = W;
  }

  // Step 3: Walk from Header to SplitBB to check optional EOF exit(s) and verify zero side effects along the fast path!
  SmallVector<BasicBlock *, 4> FastPathBlocks;
  BasicBlock *Cur = H;
  while (Cur != SplitBB) {
    FastPathBlocks.push_back(Cur);
    auto *CB = dyn_cast<CondBrInst>(Cur->getTerminator());
    if (CB) {
      BasicBlock *T = CB->getSuccessor(0), *F = CB->getSuccessor(1);
      if (L.contains(T) == L.contains(F))
        return M.fail("unsupported branch before refill split in unary bit-cursor loop");
      const bool ExitWhen = L.contains(F);
      PHINode *BL = nullptr, *CL = nullptr;
      if (matchShl3EofCheck(CB->getCondition(), ExitWhen, L, PosPhi, BL, CL)) {
        M.HasEofShl3 = true;
        M.BufLenPhi = BL;
        M.CurLenPhi = CL;
      } else if (auto *IC = dyn_cast<ICmpInst>(CB->getCondition())) {
        CmpInst::Predicate P = ExitWhen ? IC->getPredicate() : IC->getInversePredicate();
        Value *A = IC->getOperand(0), *B = IC->getOperand(1);
        if (L.isLoopInvariant(A) && !L.isLoopInvariant(B)) {
          std::swap(A, B);
          P = CmpInst::getSwappedPredicate(P);
        }
        if (A == PosPhi && P == CmpInst::ICMP_UGE && (L.isLoopInvariant(B) || isa<PHINode>(B))) {
          M.HasEofLinear = true;
          M.EofLimitVal = B;
        } else {
          return M.fail("unrecognized EOF exit condition before bit test");
        }
      } else {
        return M.fail("unrecognized non-compare exit before bit test");
      }
      Cur = ExitWhen ? F : T;
    } else if (auto *UB = dyn_cast<UncondBrInst>(Cur->getTerminator())) {
      Cur = UB->getSuccessor(0);
    } else {
      return M.fail("unexpected terminator before refill split");
    }
    if (FastPathBlocks.size() > 4)
      return M.fail("too many blocks before refill split");
  }
  FastPathBlocks.push_back(SplitBB);
  if (FastArmBB != MergeBB)
    FastPathBlocks.push_back(FastArmBB);
  FastPathBlocks.push_back(MergeBB);
  if (PostTermBB != Latch)
    return M.fail("post-bit-test block is not loop latch");
  FastPathBlocks.push_back(Latch);

  // Verify every block on the fast path has ZERO loads, ZERO harmful calls, and ONLY invariant-pointer stores.
  for (BasicBlock *BB : FastPathBlocks) {
    for (Instruction &I : *BB) {
      if (isa<PHINode>(I) || I.isTerminator() || I.isDebugOrPseudoInst())
        continue;
      if (auto *C = dyn_cast<CallInst>(&I)) {
        if (!isHarmlessCall(*C))
          return M.fail("fast path of unary bit-cursor loop contains a call");
      } else if (auto *SI = dyn_cast<StoreInst>(&I)) {
        if (!SI->isSimple() || SI->getPointerAddressSpace() != 0)
          return M.fail("fast path contains non-simple store");
        if (!L.isLoopInvariant(SI->getPointerOperand()))
          return M.fail("fast path stores to a moving address");
        Value *StoredVal = SI->getValueOperand();
        if (auto It = M.FastIncoming.find(StoredVal); It != M.FastIncoming.end())
          StoredVal = It->second;
        M.FastStores.push_back({SI, SI->getPointerOperand(), StoredVal});
      } else if (I.mayReadOrWriteMemory() || I.mayThrow() || !I.willReturn()) {
        return M.fail("fast path of unary bit-cursor loop reads memory or may throw");
      }
    }
  }

  // Step 4: Verify every header phi's fast-arm update.
  auto ResolveFast = [&](Value *V) -> Value * {
    if (auto It = M.FastIncoming.find(V); It != M.FastIncoming.end())
      return It->second;
    return V;
  };

  PHINode *CntPhi = nullptr;
  for (PHINode &P : H->phis()) {
    Value *LatchVal = ResolveFast(P.getIncomingValueForBlock(Latch));
    if (&P == PosPhi) {
      if (!match(LatchVal, m_c_Add(m_Specific(PosPhi), m_One())))
        return M.fail("bit position phi does not increment by +1 on fast path");
      M.Moves.set(PosPhi, APInt(PosPhi->getType()->getIntegerBitWidth(), 1));
    } else if (&P == WordPhi) {
      if (LatchVal != WordPhi)
        return M.fail("word phi changes on fast path");
      M.Moves.set(WordPhi, APInt(WordPhi->getType()->getIntegerBitWidth(), 0));
    } else if (LatchVal == &P) {
      // Unchanged on fast path (e.g., buf_ptr, buf_len, cur_len)!
      M.Moves.set(&P, APInt(widthOf(P.getType()), 0));
    } else if (match(LatchVal, m_c_Add(m_Specific(&P), m_One()))) {
      if (CntPhi)
        return M.fail("multiple incrementing counters on unary bit-cursor fast path");
      CntPhi = &P;
      M.Moves.set(&P, APInt(P.getType()->getIntegerBitWidth(), 1));
    } else {
      return M.fail("header phi has non-trivial update on fast path");
    }
  }
  if (!CntPhi)
    return M.fail("unary bit-cursor loop has no count phi");
  M.RankOrCntPhi = CntPhi;

  // Verify FastStores values are all linear in PosPhi / CntPhi / invariants.
  for (const InvariantStore &St : M.FastStores) {
    auto X = linearInLoop(L, St.Val);
    if (!X || !stepOf(*X, M.Moves, L))
      return M.fail("fast-path store writes a non-linear value");
  }

  // Check if PosPhi is already incremented before TermExit (ConsumesTerm = true if MergeBB updates/stores PosPhi + 1).
  M.ConsumesTerm = false;
  for (const InvariantStore &St : M.FastStores) {
    if (St.I->getParent() == MergeBB && match(St.Val, m_c_Add(m_Specific(PosPhi), m_One())))
      M.ConsumesTerm = true;
  }
  for (auto &[MP, FastV] : M.FastIncoming) {
    if (match(FastV, m_c_Add(m_Specific(PosPhi), m_One())))
      M.ConsumesTerm = true;
  }

  // Step 5: Verify LatchBB cap exit (`CntPhi + 1 == Cap` or `CntPhi >= Cap`).
  auto *LatchBr = dyn_cast<CondBrInst>(Latch->getTerminator());
  if (!LatchBr)
    return M.fail("unary bit-cursor latch does not end with conditional branch");
  BasicBlock *LT = LatchBr->getSuccessor(0), *LF = LatchBr->getSuccessor(1);
  if (LT != H && LF != H)
    return M.fail("unary bit-cursor latch does not branch back to header");
  const bool CapWhen = (LF == H);
  BasicBlock *CapTo = CapWhen ? LT : LF;
  if (L.contains(CapTo))
    return M.fail("unary bit-cursor latch exit stays inside loop");
  auto *LC = dyn_cast<ICmpInst>(LatchBr->getCondition());
  if (!LC)
    return M.fail("unary bit-cursor cap test is not an integer compare");
  CmpInst::Predicate CP = CapWhen ? LC->getPredicate() : LC->getInversePredicate();
  Value *CA = LC->getOperand(0), *CB = LC->getOperand(1);
  if (L.isLoopInvariant(CA) && !L.isLoopInvariant(CB)) {
    std::swap(CA, CB);
    CP = CmpInst::getSwappedPredicate(CP);
  }
  if ((CP != CmpInst::ICMP_EQ && CP != CmpInst::ICMP_UGE) || !L.isLoopInvariant(CB))
    return M.fail("unary bit-cursor cap test is not equality/uge against an invariant");
  if (match(CA, m_c_Add(m_Specific(CntPhi), m_One()))) {
    M.CapIsPostUpdate = true;
    M.HasCap = true;
    M.CapLimit = CB;
    if (auto *CC = dyn_cast<ConstantInt>(CB))
      M.ConstCap = CC->getZExtValue();
  } else if (CA == CntPhi) {
    M.CapIsPostUpdate = false;
    M.HasCap = true;
    M.CapLimit = CB;
    if (auto *CC = dyn_cast<ConstantInt>(CB))
      M.ConstCap = CC->getZExtValue();
  } else {
    return M.fail("unary bit-cursor cap test does not compare count phi");
  }

  // Verify `WordShiftInst` is in FastPathBlocks (not in RefillArm).
  if (auto *WI = dyn_cast<Instruction>(WordShiftInst); WI && !is_contained(FastPathBlocks, WI->getParent()))
    return M.fail("word shift is not on fast path");

  M.PrimaryFrom = MergeBB;
  M.PrimaryTo = TermTo;
  M.SecondaryFrom = Latch;
  M.SecondaryTo = CapTo;

  if (!checkExitLiveOuts(M, L, M.PrimaryFrom, M.PrimaryTo, /*IsPrimary=*/true))
    return false;
  if (!checkExitLiveOuts(M, L, M.SecondaryFrom, M.SecondaryTo, /*IsPrimary=*/false))
    return false;
  return true;
}

// Top-level matcher: tries all 4 general families on an innermost loop.
bool analyzeLoop(const Loop &L, BitclosedMatch &M) {
  if (!L.isInnermost() || !L.getLoopLatch() || !isStandardLoopEntry(L))
    return false;
  M.Size = countLoopInsts(L);
  if (M.Size == 0 || M.Size > 256)
    return false;

  // Try each family in order. Preserve `Near` + `Why` if any family saw a near candidate and refused it.
  BitclosedMatch Near;
  auto Try = [&](auto Fn) -> bool {
    BitclosedMatch Cand;
    Cand.Size = M.Size;
    if (Fn(L, Cand)) {
      M = std::move(Cand);
      return true;
    }
    if (Cand.Near && !Near.Near)
      Near = std::move(Cand);
    return false;
  };

  if (Try(matchSelectBlsr) || Try(matchSelectBitscan) || Try(matchUnaryShift) || Try(matchUnaryIdx))
    return true;
  if (Near.Near)
    M = std::move(Near);
  return false;
}

// -- lowering ---------------------------------------------------------------------------------------------------------

Value *castToType(IR &B, Value *V, Type *DstTy) {
  if (V->getType() == DstTy)
    return V;
  if (DstTy->isIntegerTy() && V->getType()->isIntegerTy())
    return B.CreateZExtOrTrunc(V, DstTy);
  report_fatal_error("evis: incompatible type conversion in seq_bitclosed");
}

bool lowerSelectBlsrImpl(LoopSite &S, const BitclosedMatch &M) {
  Function &F = S.F;
  formLCSSA(S.L, S.DT, &S.LI, nullptr);
  LoopGuard::markLoweredLoop(S.L, /*DisableVectorize=*/true, /*DisableUnroll=*/true, /*AlignBytes=*/0);
  LoopGuard::PreheaderFork P(S.L, /*EveryTurn=*/false);
  Instruction *OldTerm = P.Test->getTerminator();
  IR B(OldTerm);
  B.SetCurrentDebugLocation(M.WordPhi->getDebugLoc());
  LinearEmitter LE{B, P.At};

  Value *X0 = freezeIfNeeded(B, LE.value(M.WordPhi));
  Value *R0Raw = freezeIfNeeded(B, LE.value(M.RankOrCntPhi));

  // Compute 64-bit unsigned rank `R64` and `NoRun` (if signed r <= 0 or ascending target < r0).
  Value *R64 = nullptr;
  if (!M.RankAscending) {
    Value *RZero = ConstantInt::get(R0Raw->getType(), 0);
    Value *REff = M.RankSignedNonNeg ? B.CreateSelect(B.CreateICmpSLE(R0Raw, RZero), RZero, R0Raw) : R0Raw;
    R64 = B.CreateZExt(REff, B.getInt64Ty());
  } else {
    Value *Tgt = freezeIfNeeded(B, LE.value(M.RankTarget));
    Value *TgtW = castToType(B, Tgt, R0Raw->getType());
    Value *Done0 = B.CreateICmpUGE(R0Raw, TgtW);
    Value *Diff = B.CreateSub(TgtW, R0Raw);
    R64 = B.CreateZExt(B.CreateSelect(Done0, ConstantInt::get(R0Raw->getType(), 0), Diff), B.getInt64Ty());
  }

  auto ResolveVal = [&](Value *V, Value *XOut, Value *Turns64) -> Value * {
    if (V == M.WordPhi)
      return XOut;
    if (S.L.isLoopInvariant(V) || isa<Constant>(V))
      return V;
    if (auto *C = dyn_cast<CastInst>(V); C && C->getOperand(0) == M.WordPhi)
      return B.CreateCast(C->getOpcode(), XOut, C->getType());
    const Lin X = *linearInLoop(S.L, V);
    return LE.moved(X, *stepOf(X, M.Moves, S.L), Turns64, V->getType());
  };

  if (M.HasBound) {
    // Bounded loop (`for i in 0..B`): if R64 < B -> PrimaryTo (found), else -> SecondaryTo (exhausted).
    BasicBlock *FastFound = BasicBlock::Create(F.getContext(), "evis.bitclosed.found", &F, P.Rest);
    BasicBlock *FastExhaust = BasicBlock::Create(F.getContext(), "evis.bitclosed.exhaust", &F, P.Rest);
    Value *InBound = B.CreateICmpULT(R64, B.getInt64(M.Bound));
    B.CreateCondBr(InBound, FastFound, FastExhaust);
    OldTerm->eraseFromParent();
    P.Rest->removePredecessor(P.Test);

    B.SetInsertPoint(FastFound);
    LE.Frozen.clear();
    Value *XFound = emitSelectBlsrMask(B, M.Width, X0, R64);
    for (PHINode &Phi : M.PrimaryTo->phis()) {
      Value *Orig = Phi.getIncomingValueForBlock(M.PrimaryFrom);
      Phi.addIncoming(ResolveVal(Orig, XFound, R64), FastFound);
    }
    B.CreateBr(M.PrimaryTo);

    B.SetInsertPoint(FastExhaust);
    LE.Frozen.clear();
    Value *XExhaust = M.Bound < M.Width ? emitSelectBlsrMask(B, M.Width, X0, B.getInt64(M.Bound))
                                        : ConstantInt::get(X0->getType(), 0);
    Value *XLastPre = M.Bound - 1 < M.Width ? emitSelectBlsrMask(B, M.Width, X0, B.getInt64(M.Bound - 1))
                                            : ConstantInt::get(X0->getType(), 0);
    Value *TurnsLast = B.getInt64(M.Bound - 1);
    Value *XLatch = M.WordPhi->getIncomingValueForBlock(S.L.getLoopLatch());
    for (PHINode &Phi : M.SecondaryTo->phis()) {
      Value *Orig = Phi.getIncomingValueForBlock(M.SecondaryFrom);
      Value *Val = (Orig == XLatch) ? XExhaust : ResolveVal(Orig, XLastPre, TurnsLast);
      Phi.addIncoming(Val, FastExhaust);
    }
    B.CreateBr(M.SecondaryTo);
    return true;
  }

  // Unbounded `while (r > 0)` or `while (r > 0 && x != 0)` loop (pre-update or rotated post-update).
  BasicBlock *Fast = BasicBlock::Create(F.getContext(), "evis.bitclosed.select", &F, P.Rest);
  if (M.RankIsPostUpdate) {
    Value *GuardOk = B.CreateICmpUGT(R64, B.getInt64(0));
    B.CreateCondBr(GuardOk, Fast, P.Rest);
    OldTerm->eraseFromParent();
  } else {
    B.CreateBr(Fast);
    OldTerm->eraseFromParent();
    P.Rest->removePredecessor(P.Test);
  }

  B.SetInsertPoint(Fast);
  Value *XLatch = M.WordPhi->getIncomingValueForBlock(S.L.getLoopLatch());
  Value *XOut = emitSelectBlsrMask(B, M.Width, X0, R64);
  Value *XPre = M.RankIsPostUpdate ? emitSelectBlsrMask(B, M.Width, X0, B.CreateSub(R64, B.getInt64(1))) : XOut;
  Value *Turns = M.RankIsPostUpdate ? B.CreateSub(R64, B.getInt64(1)) : R64;
  if (M.HasZeroExit && M.NeedsPopcnt) {
    Value *Pop = B.CreateZExt(B.CreateUnaryIntrinsic(Intrinsic::ctpop, X0), B.getInt64Ty());
    Value *MinRP = B.CreateBinaryIntrinsic(Intrinsic::umin, R64, Pop);
    if (M.RankIsPostUpdate) {
      Value *Tot = B.CreateBinaryIntrinsic(Intrinsic::umax, MinRP, B.getInt64(1));
      Turns = B.CreateSub(Tot, B.getInt64(1));
    } else {
      Turns = MinRP;
    }
  }
  auto ResolveExit = [&](Value *Orig, Value *XPreV, Value *XPostV, Value *TurnsV) -> Value * {
    if (Orig == XLatch)
      return XPostV;
    return ResolveVal(Orig, XPreV, TurnsV);
  };
  if (M.HasZeroExit && M.ZeroTo != M.PrimaryTo) {
    Value *Pop = B.CreateZExt(B.CreateUnaryIntrinsic(Intrinsic::ctpop, X0), B.getInt64Ty());
    Value *HitZero = M.RankIsPostUpdate ? B.CreateICmpUGE(R64, Pop) : B.CreateICmpUGT(R64, Pop);
    BasicBlock *ToRank = BasicBlock::Create(F.getContext(), "evis.bitclosed.rank", &F, P.Rest);
    BasicBlock *ToZero = BasicBlock::Create(F.getContext(), "evis.bitclosed.zero", &F, P.Rest);
    B.CreateCondBr(HitZero, ToZero, ToRank);

    B.SetInsertPoint(ToRank);
    LE.Frozen.clear();
    Value *RankTurns = M.RankIsPostUpdate ? B.CreateSub(R64, B.getInt64(1)) : R64;
    for (PHINode &Phi : M.PrimaryTo->phis())
      Phi.addIncoming(ResolveExit(Phi.getIncomingValueForBlock(M.PrimaryFrom), XPre, XOut, RankTurns), ToRank);
    B.CreateBr(M.PrimaryTo);

    B.SetInsertPoint(ToZero);
    LE.Frozen.clear();
    Value *ZeroTurns = M.RankIsPostUpdate
                           ? B.CreateSub(B.CreateBinaryIntrinsic(Intrinsic::umax, Pop, B.getInt64(1)), B.getInt64(1))
                           : Pop;
    Value *ZeroW = ConstantInt::get(X0->getType(), 0);
    Value *ZeroPre = M.RankIsPostUpdate ? emitSelectBlsrMask(B, M.Width, X0, ZeroTurns) : ZeroW;
    for (PHINode &Phi : M.ZeroTo->phis())
      Phi.addIncoming(ResolveExit(Phi.getIncomingValueForBlock(M.ZeroFrom), ZeroPre, ZeroW, ZeroTurns), ToZero);
    B.CreateBr(M.ZeroTo);
  } else {
    for (PHINode &Phi : M.PrimaryTo->phis())
      Phi.addIncoming(ResolveExit(Phi.getIncomingValueForBlock(M.PrimaryFrom), XPre, XOut, Turns), Fast);
    B.CreateBr(M.PrimaryTo);
  }
  return true;
}

bool lowerSelectBitscanImpl(LoopSite &S, const BitclosedMatch &M) {
  Function &F = S.F;
  formLCSSA(S.L, S.DT, &S.LI, nullptr);
  LoopGuard::markLoweredLoop(S.L, /*DisableVectorize=*/true, /*DisableUnroll=*/true, /*AlignBytes=*/0);
  LoopGuard::PreheaderFork P(S.L, /*EveryTurn=*/false);
  Instruction *OldTerm = P.Test->getTerminator();
  IR B(OldTerm);
  B.SetCurrentDebugLocation(M.IdxOrPosPhi->getDebugLoc());
  LinearEmitter LE{B, P.At};

  Value *X0 = freezeIfNeeded(B, M.BitscanShiftsWord ? LE.value(M.WordPhi) : LE.value(M.WordInit));
  Value *XEff = M.BitscanWantOne ? X0 : B.CreateNot(X0);
  if (M.Bound < M.Width) {
    const uint64_t Mask = (uint64_t(1) << M.Bound) - 1;
    XEff = B.CreateAnd(XEff, ConstantInt::get(XEff->getType(), Mask));
  }

  Value *R0Raw = freezeIfNeeded(B, LE.value(M.RankOrCntPhi));
  Value *R64 = nullptr;
  Value *RankValid = B.getTrue();
  if (!M.RankAscending) {
    R64 = B.CreateZExt(R0Raw, B.getInt64Ty());
  } else {
    Value *Tgt = freezeIfNeeded(B, LE.value(M.RankTarget));
    Value *TgtW = castToType(B, Tgt, R0Raw->getType());
    RankValid = B.CreateICmpULE(R0Raw, TgtW);
    R64 = B.CreateZExt(B.CreateSub(TgtW, R0Raw), B.getInt64Ty());
  }

  const SelectBitscanOut Res = emitSelectBitscan(B, M.Width, XEff, R64);
  Value *Found = B.CreateAnd(RankValid, Res.Found);

  BasicBlock *FastFound = BasicBlock::Create(F.getContext(), "evis.bitscan.found", &F, P.Rest);
  BasicBlock *FastExhaust = BasicBlock::Create(F.getContext(), "evis.bitscan.exhaust", &F, P.Rest);
  B.CreateCondBr(Found, FastFound, FastExhaust);
  OldTerm->eraseFromParent();
  P.Rest->removePredecessor(P.Test);

  // Found path: i = Res.Pos, r = 0 (or Target), x_shift = X0 >> Res.Pos.
  B.SetInsertPoint(FastFound);
  LE.Frozen.clear();
  Value *Pos64 = B.CreateZExt(Res.Pos, B.getInt64Ty());
  Value *XAtPos = M.BitscanShiftsWord ? B.CreateLShr(X0, B.CreateAnd(Res.Pos, ConstantInt::get(X0->getType(), M.Width - 1))) : X0;
  for (PHINode &Phi : M.PrimaryTo->phis()) {
    Value *Orig = Phi.getIncomingValueForBlock(M.PrimaryFrom);
    Value *Val = nullptr;
    if (Orig == M.IdxOrPosPhi)
      Val = castToType(B, Pos64, Orig->getType());
    else if (Orig == M.RankOrCntPhi)
      Val = M.RankAscending ? castToType(B, freezeIfNeeded(B, LE.value(M.RankTarget)), Orig->getType())
                            : ConstantInt::get(Orig->getType(), 0);
    else if (M.BitscanShiftsWord && Orig == M.WordPhi)
      Val = XAtPos;
    else if (S.L.isLoopInvariant(Orig) || isa<Constant>(Orig))
      Val = Orig;
    else if (auto *C = dyn_cast<CastInst>(Orig); C && C->getOperand(0) == M.IdxOrPosPhi)
      Val = B.CreateCast(C->getOpcode(), castToType(B, Pos64, M.IdxOrPosPhi->getType()), C->getType());
    else {
      const Lin X = *linearInLoop(S.L, Orig);
      Val = LE.moved(X, *stepOf(X, M.Moves, S.L), Pos64, Orig->getType());
    }
    Phi.addIncoming(Val, FastFound);
  }
  B.CreateBr(M.PrimaryTo);

  // Exhaust path: i = Bound, r = R0 - popcnt(XEff) (or R0 + popcnt(XEff)), x_shift = (Bound==W ? 0 : X0 >> Bound).
  B.SetInsertPoint(FastExhaust);
  Value *PopW = M.NeedsPopcnt ? static_cast<Value *>(B.CreateUnaryIntrinsic(Intrinsic::ctpop, XEff)) : nullptr;
  Value *XEnd = M.Bound == M.Width ? ConstantInt::get(X0->getType(), 0)
                                   : B.CreateLShr(X0, ConstantInt::get(X0->getType(), M.Bound));
  for (PHINode &Phi : M.SecondaryTo->phis()) {
    Value *Orig = Phi.getIncomingValueForBlock(M.SecondaryFrom);
    Value *Val = nullptr;
    if (S.L.isLoopInvariant(Orig) || isa<Constant>(Orig))
      Val = Orig;
    else if (Orig == M.IdxOrPosPhi)
      Val = ConstantInt::get(Orig->getType(), M.Bound - 1);
    else if (Orig == M.IdxOrPosPhi->getIncomingValueForBlock(S.L.getLoopLatch()))
      Val = ConstantInt::get(Orig->getType(), M.Bound);
    else if (M.BitscanShiftsWord && Orig == M.WordPhi)
      Val = XEnd;
    else if (Orig == M.RankOrCntPhi || Orig == M.RankOrCntPhi->getIncomingValueForBlock(S.L.getLoopLatch())) {
      Value *PopR = castToType(B, PopW, R0Raw->getType());
      Val = M.RankAscending ? B.CreateAdd(R0Raw, PopR) : B.CreateSub(R0Raw, PopR);
    } else {
      report_fatal_error("evis: unresolved exhaust live-out in select_bitscan");
    }
    Phi.addIncoming(Val, FastExhaust);
  }
  B.CreateBr(M.SecondaryTo);
  return true;
}

bool lowerUnaryShiftImpl(LoopSite &S, const BitclosedMatch &M) {
  Function &F = S.F;
  formLCSSA(S.L, S.DT, &S.LI, nullptr);
  LoopGuard::markLoweredLoop(S.L, /*DisableVectorize=*/true, /*DisableUnroll=*/true, /*AlignBytes=*/0);
  LoopGuard::PreheaderFork P(S.L, /*EveryTurn=*/false);
  Instruction *OldTerm = P.Test->getTerminator();
  IR B(OldTerm);
  B.SetCurrentDebugLocation(M.WordPhi->getDebugLoc());
  LinearEmitter LE{B, P.At};

  Value *W0 = freezeIfNeeded(B, LE.value(M.WordPhi));
  Value *Cap64 = B.getInt64(M.Width);
  Value *GuardOk = B.getTrue();

  if (M.HasCap) {
    Value *C0 = freezeIfNeeded(B, LE.value(M.RankOrCntPhi));
    if (M.CapIsRemDown) {
      Value *Zero = ConstantInt::get(C0->getType(), 0);
      Value *NonNeg = B.CreateICmpSGE(C0, Zero);
      Value *Rem = B.CreateSelect(NonNeg, C0, Zero);
      Cap64 = B.CreateZExt(Rem, B.getInt64Ty());
      if (M.CapIsPostUpdate)
        GuardOk = B.CreateICmpUGT(Cap64, B.getInt64(0));
    } else {
      Value *Lim = castToType(B, freezeIfNeeded(B, LE.value(M.CapLimit)), C0->getType());
      Value *Below = M.CapIsPostUpdate ? B.CreateICmpULT(C0, Lim) : B.CreateICmpULE(C0, Lim);
      GuardOk = M.CapIsPostUpdate ? Below : B.getTrue();
      Value *Diff = B.CreateSelect(B.CreateICmpULT(C0, Lim), B.CreateSub(Lim, C0), ConstantInt::get(C0->getType(), 0));
      Cap64 = B.CreateZExt(Diff, B.getInt64Ty());
    }
  }

  BasicBlock *Fast = BasicBlock::Create(F.getContext(), "evis.bitclosed.unary", &F, P.Rest);
  B.CreateCondBr(GuardOk, Fast, P.Rest);
  OldTerm->eraseFromParent();

  B.SetInsertPoint(Fast);
  Value *WRun = M.UnaryPostShift
                    ? (isLeadingForm(M.Shape) ? B.CreateShl(W0, ConstantInt::get(W0->getType(), 1))
                                              : B.CreateLShr(W0, ConstantInt::get(W0->getType(), 1)))
                    : W0;
  Value *CapRun = (M.UnaryPostShift && M.HasCap) ? B.CreateSub(Cap64, B.getInt64(1)) : Cap64;
  const UnaryShiftOut Res = emitUnaryShift(B, M.Shape, M.Width, WRun, CapRun, M.HasZeroGuard);

  Value *WLatch = M.WordPhi->getIncomingValueForBlock(S.L.getLoopLatch());
  auto ResolveVal = [&](Value *V, Value *WOut, Value *Steps64) -> Value * {
    if (V == M.WordPhi || V == WLatch)
      return WOut;
    if (S.L.isLoopInvariant(V) || isa<Constant>(V))
      return V;
    const Lin X = *linearInLoop(S.L, V);
    return LE.moved(X, *stepOf(X, M.Moves, S.L), Steps64, V->getType());
  };

  if (M.HasCap && M.SecondaryTo && M.SecondaryTo != M.PrimaryTo) {
    // Dual exits: check whether we exited via cap (Step == CapRun and next bit would still match / CapIsPostUpdate).
    Value *Target = isOnesForm(M.Shape) ? B.CreateNot(WRun) : WRun;
    Value *Run64 = B.CreateZExt(
        B.CreateBinaryIntrinsic(isLeadingForm(M.Shape) ? Intrinsic::ctlz : Intrinsic::cttz, Target, B.getFalse()),
        B.getInt64Ty());
    Value *IsZero = B.CreateICmpEQ(WRun, ConstantInt::get(WRun->getType(), 0));
    Value *HitCap = nullptr;
    if (isOnesForm(M.Shape))
      HitCap = B.CreateICmpUGE(Run64, CapRun);
    else if (M.HasZeroGuard)
      HitCap = B.CreateAnd(B.CreateNot(IsZero), B.CreateICmpUGE(Run64, CapRun));
    else
      HitCap = B.CreateOr(IsZero, B.CreateICmpUGE(Run64, CapRun));
    if (!M.CapIsPostUpdate)
      HitCap = B.CreateOr(B.CreateICmpEQ(CapRun, B.getInt64(0)), HitCap);

    BasicBlock *ToTerm = BasicBlock::Create(F.getContext(), "evis.unary.term", &F, P.Rest);
    BasicBlock *ToCap = BasicBlock::Create(F.getContext(), "evis.unary.cap", &F, P.Rest);
    B.CreateCondBr(HitCap, ToCap, ToTerm);

    B.SetInsertPoint(ToTerm);
    LE.Frozen.clear();
    for (PHINode &Phi : M.PrimaryTo->phis())
      Phi.addIncoming(ResolveVal(Phi.getIncomingValueForBlock(M.PrimaryFrom), Res.WordOut, Res.Step), ToTerm);
    B.CreateBr(M.PrimaryTo);

    B.SetInsertPoint(ToCap);
    LE.Frozen.clear();
    // On post-update cap (`cnt + 1 == cap`), the exiting turn ran at `t = cap - 1`, so `cnt_next = cap`, `cnt = cap - 1`.
    Value *CapTurns = M.UnaryPostShift ? CapRun : (M.CapIsPostUpdate ? B.CreateSub(Cap64, B.getInt64(1)) : Cap64);
    for (PHINode &Phi : M.SecondaryTo->phis()) {
      Value *Orig = Phi.getIncomingValueForBlock(M.SecondaryFrom);
      Phi.addIncoming(ResolveVal(Orig, Res.WordOut, CapTurns), ToCap);
    }
    B.CreateBr(M.SecondaryTo);
  } else {
    for (PHINode &Phi : M.PrimaryTo->phis())
      Phi.addIncoming(ResolveVal(Phi.getIncomingValueForBlock(M.PrimaryFrom), Res.WordOut, Res.Step), Fast);
    B.CreateBr(M.PrimaryTo);
  }
  return true;
}

bool lowerUnaryIdxImpl(LoopSite &S, const BitclosedMatch &M) {
  Function &F = S.F;
  formLCSSA(S.L, S.DT, &S.LI, nullptr);
  LoopGuard::markLoweredLoop(S.L, /*DisableVectorize=*/true, /*DisableUnroll=*/true, /*AlignBytes=*/0);
  LoopGuard::PreheaderFork P(S.L, /*EveryTurn=*/false);
  Instruction *OldTerm = P.Test->getTerminator();
  IR B(OldTerm);
  B.SetCurrentDebugLocation(M.WordPhi->getDebugLoc());
  LinearEmitter LE{B, P.At};

  Value *W0 = freezeIfNeeded(B, LE.value(M.WordPhi));
  Value *Pos0Raw = freezeIfNeeded(B, LE.value(M.IdxOrPosPhi));
  Value *Pos64 = B.CreateZExt(Pos0Raw, B.getInt64Ty());
  Value *Cnt0Raw = freezeIfNeeded(B, LE.value(M.RankOrCntPhi));
  Value *LimRaw = castToType(B, freezeIfNeeded(B, LE.value(M.CapLimit)), Cnt0Raw->getType());

  // Compute remaining cap (`Cap64 = Lim - Cnt0` when `Cnt0 < Lim`, else `0` -> Status = 0 fallback).
  Value *CntLtLim = B.CreateICmpULT(Cnt0Raw, LimRaw);
  Value *Cap64 = B.CreateSelect(CntLtLim, B.CreateZExt(B.CreateSub(LimRaw, Cnt0Raw), B.getInt64Ty()), B.getInt64(0));

  // Compute guaranteed no-refill / no-EOF available bits `Avail64`.
  Value *Limit64 = B.getInt64(M.RefillLimit);
  Value *ExtraOk = B.getTrue();
  if (M.HasEofShl3) {
    Value *BufLen = freezeIfNeeded(B, LE.value(M.BufLenPhi));
    Value *CurLen = B.CreateZExt(freezeIfNeeded(B, LE.value(M.CurLenPhi)), B.getInt64Ty());
    // Sound guard: cur_len <= W AND buf_len < (1 << 60) => (buf_len << 3) + (cur_len - pos_t) never wraps to 0!
    ExtraOk = B.CreateAnd(B.CreateICmpULE(CurLen, B.getInt64(M.Width)),
                          B.CreateICmpULT(BufLen, B.getInt64(1ull << 60)));
    Limit64 = B.CreateBinaryIntrinsic(Intrinsic::umin, Limit64, CurLen);
  } else if (M.HasEofLinear) {
    Value *EofLim = B.CreateZExt(freezeIfNeeded(B, LE.value(M.EofLimitVal)), B.getInt64Ty());
    Limit64 = B.CreateBinaryIntrinsic(Intrinsic::umin, Limit64, EofLim);
  }
  Value *PosLtLim = B.CreateAnd(ExtraOk, B.CreateICmpULT(Pos64, Limit64));
  Value *Avail64 = B.CreateSelect(PosLtLim, B.CreateSub(Limit64, Pos64), B.getInt64(0));

  const UnaryIdxOut Res = emitUnaryIdx(B, M.Shape, M.Width, W0, Pos64, Avail64, Cap64);

  BasicBlock *FastTerm = BasicBlock::Create(F.getContext(), "evis.unary_idx.term", &F, P.Rest);
  BasicBlock *FastCapOrFallback = BasicBlock::Create(F.getContext(), "evis.unary_idx.capchk", &F, P.Rest);
  BasicBlock *FastCap = BasicBlock::Create(F.getContext(), "evis.unary_idx.cap", &F, P.Rest);

  B.CreateCondBr(B.CreateICmpEQ(Res.Status, B.getInt64(1)), FastTerm, FastCapOrFallback);
  OldTerm->eraseFromParent();

  B.SetInsertPoint(FastCapOrFallback);
  B.CreateCondBr(B.CreateICmpEQ(Res.Status, B.getInt64(2)), FastCap, P.Rest);
  P.Rest->replacePhiUsesWith(P.Test, FastCapOrFallback);

  // Helper to resolve any value on the fast exit after `Turns64` full turns completed before the exiting turn.
  // For MergeBB phis, unwrap through M.FastIncoming first!
  auto ResolveIdx = [&](Value *V, Value *Turns64) -> Value * {
    if (auto It = M.FastIncoming.find(V); It != M.FastIncoming.end())
      V = It->second;
    if (V == M.WordPhi)
      return W0;
    if (S.L.isLoopInvariant(V) || isa<Constant>(V))
      return V;
    const Lin X = *linearInLoop(S.L, V);
    return LE.moved(X, *stepOf(X, M.Moves, S.L), Turns64, V->getType());
  };

  // Case 1 (Status == 1): terminating bit found at turn `t = Delta` (`Delta` matching bits followed by terminating bit).
  // After `Delta` prior turns, the exiting turn runs with `pos = pos0 + Delta`, `cnt = cnt0 + Delta`,
  // and `pos + 1 = pos0 + Delta + 1` (if ConsumesTerm).
  B.SetInsertPoint(FastTerm);
  LE.Frozen.clear();
  for (const InvariantStore &St : M.FastStores)
    B.CreateAlignedStore(ResolveIdx(St.Val, Res.Delta), LE.value(St.Ptr), St.I->getAlign());
  for (PHINode &Phi : M.PrimaryTo->phis()) {
    Value *Orig = Phi.getIncomingValueForBlock(M.PrimaryFrom);
    Phi.addIncoming(ResolveIdx(Orig, Res.Delta), FastTerm);
  }
  B.CreateBr(M.PrimaryTo);

  // Case 2 (Status == 2): cap reached after `Cap64` matching bits (`t = Cap64 - 1` for post-update `cnt + 1 == cap`).
  B.SetInsertPoint(FastCap);
  LE.Frozen.clear();
  Value *LastTurn = M.CapIsPostUpdate ? B.CreateSub(Cap64, B.getInt64(1)) : Cap64;
  for (const InvariantStore &St : M.FastStores)
    B.CreateAlignedStore(ResolveIdx(St.Val, LastTurn), LE.value(St.Ptr), St.I->getAlign());
  for (PHINode &Phi : M.SecondaryTo->phis()) {
    Value *Orig = Phi.getIncomingValueForBlock(M.SecondaryFrom);
    Phi.addIncoming(ResolveIdx(Orig, LastTurn), FastCap);
  }
  B.CreateBr(M.SecondaryTo);
  return true;
}

} // namespace

namespace detail {

void surveyBitclosed(Function &F, StringRef Print, StringRef OutDir) {
  if (OutDir.empty() || F.isDeclaration() || !isFunctionEligible(F, /*AllowMinSize=*/true))
    return;
  DominatorTree DT(F);
  const LoopInfo LI(DT);
  const TargetFeatures &Features = TargetFeatures::of(F);
  for (Loop *L : LI.getLoopsInPreorder()) {
    if (!L->isInnermost() || !isStandardLoopEntry(*L))
      continue;
    BitclosedMatch M;
    const bool Matched = analyzeLoop(*L, M);
    if (!Matched && !M.Near)
      continue;
    std::string FeatWhy;
    if (Matched)
      FeatWhy = checkFeatures(M.Shape, Features, M.NeedsPopcnt);
    const std::string Why = !Matched ? M.Why : FeatWhy;
    json::Object Row{
        {"module", F.getParent()->getModuleIdentifier()},
        {"function", F.getName()},
        {"ir", Print},
        {"header", int64_t(std::distance(F.begin(), L->getHeader()->getIterator()))},
        {"form", nameOf(M.Shape)},
        {"width", int64_t(M.Width)},
        {"kernel", Matched ? digestOf(M.Shape, M.Width) : std::string()},
        {"has_bound", M.HasBound},
        {"bound", int64_t(M.Bound)},
        {"consumes_term", M.ConsumesTerm},
        {"zero_guard", M.HasZeroGuard},
        {"needs_popcnt", M.NeedsPopcnt},
        {"stores", int64_t(M.FastStores.size())},
        {"size", int64_t(M.Size)},
        {"refill_limit", int64_t(M.RefillLimit)},
        {"cap", int64_t(M.ConstCap)},
        {"features_ok", FeatWhy.empty()},
        {"why", Why},
    };
    std::string S;
    raw_string_ostream(S) << json::Value(std::move(Row));
    JsonLog::append((OutDir + "/bitclosed.jsonl").str(), S);
  }
}

bool lowerBitclosed(LoopSite &S) {
  Function &F = S.F;
  if (!S.Features.has(Feat_64Bit))
    return S.fail("the function is not compiled for x86-64");
  if (F.hasOptSize())
    return S.fail("the function is to be small");
  BitclosedMatch M;
  if (!analyzeLoop(S.L, M))
    return S.fail(M.Why.empty() ? "loop does not match a closed-form bit-manipulation pattern" : M.Why);

  const std::string FeatWhy = checkFeatures(M.Shape, S.Features, M.NeedsPopcnt);
  if (!FeatWhy.empty())
    return S.fail(FeatWhy);

  if (S.Entry) {
    if (S.Entry->paramStr("form") != nameOf(M.Shape) ||
        S.Entry->paramInt("width", 0) != int64_t(M.Width))
      return S.fail("the plan is about another closed-form bit-manipulation shape");
    if (S.Entry->paramStr("kernel") != digestOf(M.Shape, M.Width))
      return S.fail("the kernel is not the one that was proved");
  }

  bool Done = false;
  switch (M.Shape) {
  case Form::SelectBlsrMask: Done = lowerSelectBlsrImpl(S, M); break;
  case Form::SelectBitscan: Done = lowerSelectBitscanImpl(S, M); break;
  case Form::UnaryL1:
  case Form::UnaryL0:
  case Form::UnaryT1:
  case Form::UnaryT0: Done = lowerUnaryShiftImpl(S, M); break;
  case Form::UnaryIdxL1:
  case Form::UnaryIdxL0:
  case Form::UnaryIdxT1:
  case Form::UnaryIdxT0: Done = lowerUnaryIdxImpl(S, M); break;
  }
  if (Done && verifyFunction(F, &errs()))
    report_fatal_error("evis: broken IR in " + F.getName() + " after seq_bitclosed");
  return Done;
}

void emitBitclosedKernels(Module &M) {
  for (Form F : kForms) {
    for (unsigned W : kWidths) {
      const std::string &Digest = digestOf(F, W);
      const std::string Name =
          (Twine("evis_seq_bitclosed_") + nameOf(F) + "_w" + Twine(W) + "_" + Digest.substr(0, 16)).str();
      kernelFunction(M, F, W, Name)->addFnAttr("evis-kernel", Digest);
    }
  }
}

} // namespace detail

void surveyBitclosedFunction(Function &F, StringRef Print, StringRef OutDir) {
  detail::surveyBitclosed(F, Print, OutDir);
}

bool lowerBitclosedLoop(LoopSite &S) { return detail::lowerBitclosed(S); }

void emitBitclosedKernels(Module &M) { detail::emitBitclosedKernels(M); }

const char *badBitclosedParams(const json::Object &P) {
  const StringRef FormName = P.getString("form").value_or("");
  if (!parseForm(FormName))
    return "params: no such closed-form bit-manipulation form";
  const auto Width = P.getInteger("width");
  if (!Width || (*Width != 32 && *Width != 64))
    return "params: width is not 32 or 64";
  const auto Kernel = P.getString("kernel");
  if (!Kernel || Kernel->size() != 64 ||
      !all_of(*Kernel, [](char C) { return isDigit(C) || (C >= 'a' && C <= 'f'); }))
    return "params: kernel hash is missing or malformed";
  return nullptr;
}

} // namespace evis::seq
