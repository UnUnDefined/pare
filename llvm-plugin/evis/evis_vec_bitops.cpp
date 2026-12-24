// evis_vec_bitops.cpp - Engine A, single operations that evis_vec_symbolic.cpp has no form for: bits in reverse order, zeros at either end of a
// number, sums and differences that saturate, and division by a constant. Lane by lane, whole numbers only, AVX2 and nothing newer.
//
//   surveyBitopsOp   is this instruction one of them? If not, or if it may not be done in every turn, `Why` says so. Changes nothing
//   emitBitopsOp     the same for numbers or for vectors of any length. A vector gets the code below, a single number LLVM's own instruction
//   bitopsSamples    one function for each operation that the module asks for, to be compiled and proved
//
// EXACT. Each result is that of the instruction for every input for which that has one. Where it has none (a zero with `is_zero_poison`, a flag
// `exact` that does not hold) there is some number here, and no trap: nothing here divides. Most operations look at their operand twice, and an
// undefined value may be another number each time. So operands are frozen first, which costs no instruction.
//
// WHY IT MAY BE BELIEVED. The multipliers come from LLVM's generator, and nobody trusts it: tools/pare_opt_x86_ext/bitops_proofs.py proves with two
// solvers, for each width and divisor by itself, that the machine code made of this file does for all 2^W inputs what the instruction means.
#include "evis_vec.h"

#include "llvm/IR/Constants.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsX86.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/DivisionByConstantInfo.h"

#include <optional>

using namespace llvm;

namespace evis::vec::detail {

// These two, and the functions that are not static, are repeated word for word where they are used: evis_vec.h is frozen.
enum class BitopKind : uint8_t { BitReverse, Ctlz, Cttz, UAddSat, USubSat, SAddSat, SSubSat, UDiv, URem, SDiv, SRem };
struct BitopsOp {
  BitopKind Kind;
  unsigned Width;
  APInt Divisor; // of the last four. For the others 0
};
std::optional<BitopsOp> surveyBitopsOp(const Instruction &I, std::string &Why);
Value *emitBitopsOp(IRBuilder<> &B, const BitopsOp &Op, Value *X, Value *Y);
unsigned bitopsSamples(Module &M);

namespace {

using IR = IRBuilder<>;

constexpr const char *Names[] = {"bitreverse", "ctlz", "cttz", "uadd_sat", "usub_sat", "sadd_sat", "ssub_sat", "udiv", "urem", "sdiv", "srem"};

bool divides(BitopKind K) { return K >= BitopKind::UDiv; }
bool pairs(BitopKind K) { return K >= BitopKind::UAddSat && K <= BitopKind::SSubSat; }
bool isWidth(unsigned W) { return W == 8 || W == 16 || W == 32 || W == 64; }

unsigned lanes(Value *V) { return cast<FixedVectorType>(V->getType())->getNumElements(); }
Type *vec(IR &B, unsigned Lanes, unsigned W) { return FixedVectorType::get(B.getIntNTy(W), Lanes); }
Constant *all(Value *Like, uint64_t C) { return ConstantInt::get(Like->getType(), C); }
Constant *all(Value *Like, const APInt &C) { return ConstantInt::get(Like->getType(), C); }

// May this be done, and is there code for it?
const char *refusal(const BitopsOp &Op) {
  if (!isWidth(Op.Width))
    return "a number of an odd size";
  if (!divides(Op.Kind))
    return nullptr;
  if (Op.Width == 64)
    return "a division of 64 bits";
  if (Op.Divisor.getBitWidth() != Op.Width)
    return "a divisor of another size than the number";
  if (Op.Divisor.isZero())
    return "a division by zero";
  if (Op.Kind >= BitopKind::SDiv && Op.Divisor.isAllOnes())
    return "a signed division by -1"; // it has no value for the least number, and nobody here has a proof that this is not there
  return nullptr;
}

// -- bytes ------------------------------------------------------------------------------------------------------------------

// There are instructions for 128 and for 256 bits. This does something to a vector of any length in pieces of such a size.
Value *inPieces(IR &B, Value *V, function_ref<Value *(Value *, bool Wide)> Do) {
  const unsigned Count = lanes(V), W = V->getType()->getScalarSizeInBits(), Size = (Count * W > 128 ? 256 : 128) / W;
  if (Count == Size)
    return Do(V, Size * W == 256);
  auto Cut = [&](Value *From, unsigned At, unsigned N) { // N lanes. Those behind the end are never looked at
    SmallVector<int, 32> Mask;
    for (unsigned I = At; I < At + N; ++I)
      Mask.push_back(I < lanes(From) ? int(I) : -1);
    return B.CreateShuffleVector(From, Mask);
  };
  SmallVector<Value *, 8> Parts;
  for (unsigned At = 0; At < Count; At += Size)
    Parts.push_back(Do(B.CreateFreeze(Cut(V, At, Size)), Size * W == 256));
  Value *R = Parts.size() == 1 ? Parts[0] : concatenateVectors(B, Parts);
  return lanes(R) == Count ? R : Cut(R, 0, Count);
}

// vpshufb: entry `At` % 16 of a table of 16 bytes, 0 where the highest bit of the byte is set.
Value *lookup(IR &B, ArrayRef<uint8_t> Table, Value *At) {
  return inPieces(B, At, [&](Value *V, bool Wide) -> Value * {
    SmallVector<Constant *, 32> Row;
    for (unsigned I = 0; I < lanes(V); ++I)
      Row.push_back(B.getInt8(Table[I % 16]));
    return B.CreateIntrinsic(Wide ? Intrinsic::x86_avx2_pshuf_b : Intrinsic::x86_ssse3_pshuf_b_128, {}, {ConstantVector::get(Row), V});
  });
}

struct Nibbles {
  Value *Low, *High;
};
// Both halves of every byte. AVX2 shifts no bytes, so larger numbers are shifted and what comes in from beside is cut off.
Nibbles nibbles(IR &B, Value *Bytes) {
  Value *V = Bytes;
  const unsigned N = lanes(Bytes);
  if (N % 2 == 0)
    V = B.CreateBitCast(V, vec(B, N / 2, 16));
  Value *High = B.CreateBitCast(B.CreateLShr(V, all(V, 4)), Bytes->getType());
  return {B.CreateAnd(Bytes, all(Bytes, 15)), B.CreateAnd(High, all(Bytes, 15))};
}

Value *reversed(IR &B, Value *X, unsigned W) {
  const unsigned Count = lanes(X) * W / 8, Size = W / 8;
  uint8_t Low[16], High[16];
  for (unsigned I = 0; I < 16; ++I)
    Low[I] = (I & 1) << 3 | (I & 2) << 1 | (I & 4) >> 1 | I >> 3, High[I] = Low[I] << 4;
  Value *Bytes = B.CreateBitCast(X, vec(B, Count, 8));
  if (Size > 1) {
    SmallVector<int, 64> Mask;
    for (unsigned I = 0; I < Count; ++I)
      Mask.push_back(I / Size * Size + Size - 1 - I % Size);
    Bytes = B.CreateShuffleVector(Bytes, Mask);
  }
  const Nibbles N = nibbles(B, Bytes);
  return B.CreateBitCast(B.CreateOr(lookup(B, High, N.Low), lookup(B, Low, N.High)), X->getType());
}

// How many zeros are in front of the first one, seen from the top (`Leading`) or from the bottom; W if there is no one. Each half byte says where its
// first one would be the first of the whole number, or W if it has none. The least of these is the answer. It is found by halves: a shift brings the
// upper half of the bytes on top of the lower one and zeros on top of the upper one, so that in the end one byte is left and zeros above it.
Value *zeros(IR &B, Value *X, unsigned W, bool Leading) {
  uint8_t Near[16], Far[16];
  for (unsigned I = 0; I < 16; ++I) {
    const unsigned First = Leading ? countl_zero(uint8_t(I)) - 4 : countr_zero(uint8_t(I));
    Near[I] = I ? First : W, Far[I] = I ? First + 4 : W;
  }
  const unsigned Count = lanes(X) * W / 8, Size = W / 8;
  const Nibbles N = nibbles(B, B.CreateBitCast(X, vec(B, Count, 8)));
  Value *R = B.CreateBinaryIntrinsic(Intrinsic::umin, lookup(B, Near, Leading ? N.High : N.Low), lookup(B, Far, Leading ? N.Low : N.High));
  if (Size > 1) {
    SmallVector<Constant *, 64> Before; // the bits that are looked at before those of this byte
    for (unsigned I = 0; I < Count; ++I)
      Before.push_back(B.getInt8(8 * (Leading ? Size - 1 - I % Size : I % Size)));
    R = B.CreateAdd(R, ConstantVector::get(Before));
  }
  for (unsigned Half = W / 2; Half >= 8; Half /= 2) {
    Value *Whole = B.CreateBitCast(R, X->getType());
    R = B.CreateBinaryIntrinsic(Intrinsic::umin, R, B.CreateBitCast(B.CreateLShr(Whole, all(Whole, Half)), R->getType()));
  }
  return B.CreateBitCast(R, X->getType());
}

// -- saturation ---------------------------------------------------------------------------------------------------------------

Value *saturated(IR &B, BitopKind K, unsigned W, Value *X, Value *Y) {
  if (W <= 16) { // one instruction
    const Intrinsic::ID Id = K == BitopKind::UAddSat ? Intrinsic::uadd_sat : K == BitopKind::USubSat ? Intrinsic::usub_sat : K == BitopKind::SAddSat ? Intrinsic::sadd_sat : Intrinsic::ssub_sat;
    return B.CreateBinaryIntrinsic(Id, X, Y);
  }
  if (K == BitopKind::UAddSat) // as much of X as there is room for above Y
    return B.CreateAdd(B.CreateBinaryIntrinsic(Intrinsic::umin, X, B.CreateNot(Y)), Y);
  if (K == BitopKind::USubSat)
    return B.CreateSub(B.CreateBinaryIntrinsic(Intrinsic::umax, X, Y), Y);
  // With a sign. The sum is less than X exactly if Y is below zero, and the difference is below zero exactly if X is less than Y, unless the result
  // did not fit. Then it has the wrong sign, and the end on the other side is meant.
  const bool Add = K == BitopKind::SAddSat;
  Value *R = Add ? B.CreateAdd(X, Y) : B.CreateSub(X, Y);
  Value *Less = B.CreateSExt(Add ? B.CreateICmpSLT(R, X) : B.CreateICmpSLT(X, Y), X->getType()), *Over = B.CreateXor(Less, Add ? Y : R);
  Value *End = B.CreateXor(B.CreateAShr(R, all(R, W - 1)), all(R, APInt::getSignedMinValue(W)));
  return B.CreateSelect(B.CreateICmpSLT(Over, all(Over, 0)), End, R);
}

// -- division by a constant -----------------------------------------------------------------------------------------------------

// The upper half of the products of all lanes with one number.
Value *upperHalf(IR &B, Value *X, const APInt &K, bool Signed) {
  const unsigned W = K.getBitWidth(), N = lanes(X);
  if (W == 32 && N % 2 == 0) { // vpmuludq and vpmuldq multiply every other lane: once those with an even number, once the others
    Type *Wide = vec(B, N / 2, 64);
    Value *V = B.CreateBitCast(X, Wide), *Up = all(V, 32), *By = all(V, Signed ? K.sext(64) : K.zext(64));
    Value *Even = Signed ? B.CreateAShr(B.CreateShl(V, Up), Up) : B.CreateAnd(V, all(V, 0xFFFFFFFFu));
    Value *Odd = Signed ? B.CreateAShr(V, Up) : B.CreateLShr(V, Up);
    Value *Low = B.CreateBitCast(B.CreateLShr(B.CreateMul(Even, By), Up), X->getType()), *High = B.CreateBitCast(B.CreateMul(Odd, By), X->getType());
    SmallVector<int, 32> Mask;
    for (unsigned I = 0; I < N; ++I)
      Mask.push_back(I % 2 ? N + I : I);
    return B.CreateShuffleVector(Low, High, Mask);
  }
  if (W == 16) // written as a product of 32 bits, LLVM would merge it with the next shift and not find vpmulhw any more
    return inPieces(B, X, [&](Value *V, bool Wide) -> Value * {
      const Intrinsic::ID Id = Signed ? (Wide ? Intrinsic::x86_avx2_pmulh_w : Intrinsic::x86_sse2_pmulh_w) : (Wide ? Intrinsic::x86_avx2_pmulhu_w : Intrinsic::x86_sse2_pmulhu_w);
      return B.CreateIntrinsic(Id, {}, {V, all(V, K)});
    });
  Type *Wide = vec(B, N, 2 * W);
  Value *V = Signed ? B.CreateSExt(X, Wide) : B.CreateZExt(X, Wide);
  return B.CreateTrunc(B.CreateLShr(B.CreateMul(V, all(V, Signed ? K.sext(2 * W) : K.zext(2 * W))), all(V, W)), X->getType());
}

// 1 for the lanes below zero, else 0
Value *negative(IR &B, Value *X, unsigned W) { return B.CreateLShr(X, all(X, W - 1)); }

// X / D for a D that is no power of two, by Granlund and Montgomery: X times a little more than 2^(W + s) / D.
Value *quotient(IR &B, Value *X, const APInt &D, bool Signed) {
  const unsigned W = D.getBitWidth();
  if (!Signed) {
    const auto M = UnsignedDivisionByConstantInfo::get(D);
    if (M.PreShift)
      X = B.CreateLShr(X, all(X, M.PreShift));
    Value *Q = upperHalf(B, X, M.Magic, false);
    if (M.IsAdd) // the multiplier has one bit more than fits
      Q = B.CreateAdd(B.CreateLShr(B.CreateSub(X, Q), all(X, 1)), Q);
    return M.PostShift ? B.CreateLShr(Q, all(Q, M.PostShift)) : Q;
  }
  const auto M = SignedDivisionByConstantInfo::get(D);
  Value *Q = upperHalf(B, X, M.Magic, true);
  if (D.isStrictlyPositive() && M.Magic.isNegative())
    Q = B.CreateAdd(Q, X);
  if (D.isNegative() && M.Magic.isStrictlyPositive())
    Q = B.CreateSub(Q, X);
  if (M.ShiftAmount)
    Q = B.CreateAShr(Q, all(Q, M.ShiftAmount));
  return B.CreateAdd(Q, negative(B, Q, W)); // rounded down so far, now towards zero
}

// The same for bytes that stand in words, with their sign or with zeros above them. There is so much room that ceil(2^16 / |D|) is always enough.
Value *quotientOfByte(IR &B, Value *X, const APInt &D, bool Signed) {
  const APInt Size = Signed ? D.sext(17).abs() : D.zext(17);
  Value *Q = upperHalf(B, X, APIntOps::RoundingUDiv(APInt(17, 1 << 16), Size, APInt::Rounding::UP).trunc(16), Signed);
  if (!Signed)
    return Q;
  Q = B.CreateAdd(Q, negative(B, X, 16));
  return D.isNegative() ? B.CreateNeg(Q) : Q;
}

// Every other byte in a word of its own, worked on there, and put together again. Without a sign the results are bytes, too.
Value *inWords(IR &B, Value *X, bool Signed, function_ref<Value *(Value *)> Do) {
  Value *V = B.CreateBitCast(X, vec(B, lanes(X) / 2, 16)), *Up = all(V, 8), *Low = all(V, 255);
  Value *Even = Do(Signed ? B.CreateAShr(B.CreateShl(V, Up), Up) : B.CreateAnd(V, Low));
  Value *Odd = Do(Signed ? B.CreateAShr(V, Up) : B.CreateLShr(V, Up));
  return B.CreateBitCast(B.CreateOr(Signed ? B.CreateAnd(Even, Low) : Even, B.CreateShl(Odd, Up)), X->getType());
}

Value *divided(IR &B, const BitopsOp &Op, Value *X) {
  const unsigned W = Op.Width;
  const bool Signed = Op.Kind >= BitopKind::SDiv, Rest = Op.Kind == BitopKind::URem || Op.Kind == BitopKind::SRem;
  const APInt D = Signed && Rest ? Op.Divisor.abs() : Op.Divisor; // a rest has the sign of X, whatever that of the divisor is
  if (D.isOne())
    return Rest ? all(X, 0) : X;
  if (!Signed && D.isPowerOf2())
    return Rest ? B.CreateAnd(X, all(X, D - 1)) : B.CreateLShr(X, all(X, D.logBase2()));
  if (Signed && D.abs().isPowerOf2()) { // the least number is one, too: its absolute value is itself
    const unsigned K = D.abs().logBase2();
    Value *Up = B.CreateAdd(X, B.CreateLShr(B.CreateAShr(X, all(X, W - 1)), all(X, W - K))); // numbers below zero are rounded up
    if (Rest)
      return B.CreateSub(X, B.CreateAnd(Up, all(X, APInt::getHighBitsSet(W, W - K))));
    Value *Q = B.CreateAShr(Up, all(X, K));
    return D.isNegative() ? B.CreateNeg(Q) : Q;
  }
  if (W == 8 && lanes(X) % 2 == 0)
    return inWords(B, X, Signed, [&](Value *V) {
      Value *Q = quotientOfByte(B, V, D, Signed);
      return Rest ? B.CreateSub(V, B.CreateMul(Q, all(V, Signed ? D.sext(16) : D.zext(16)))) : Q;
    });
  Value *Q = quotient(B, X, D, Signed);
  return Rest ? B.CreateSub(X, B.CreateMul(Q, all(X, D))) : Q;
}

// What LLVM has for a single number. The caller stands in front of the loop, once.
Value *single(IR &B, const BitopsOp &Op, Value *X, Value *Y) {
  switch (Op.Kind) {
  case BitopKind::BitReverse: return B.CreateUnaryIntrinsic(Intrinsic::bitreverse, X);
  case BitopKind::Ctlz: return B.CreateBinaryIntrinsic(Intrinsic::ctlz, X, B.getFalse());
  case BitopKind::Cttz: return B.CreateBinaryIntrinsic(Intrinsic::cttz, X, B.getFalse());
  case BitopKind::UAddSat: return B.CreateBinaryIntrinsic(Intrinsic::uadd_sat, X, Y);
  case BitopKind::USubSat: return B.CreateBinaryIntrinsic(Intrinsic::usub_sat, X, Y);
  case BitopKind::SAddSat: return B.CreateBinaryIntrinsic(Intrinsic::sadd_sat, X, Y);
  case BitopKind::SSubSat: return B.CreateBinaryIntrinsic(Intrinsic::ssub_sat, X, Y);
  case BitopKind::UDiv: return B.CreateUDiv(X, all(X, Op.Divisor));
  case BitopKind::URem: return B.CreateURem(X, all(X, Op.Divisor));
  case BitopKind::SDiv: return B.CreateSDiv(X, all(X, Op.Divisor));
  case BitopKind::SRem: return B.CreateSRem(X, all(X, Op.Divisor));
  }
  return nullptr;
}

} // namespace

std::optional<BitopsOp> surveyBitopsOp(const Instruction &I, std::string &Why) {
  auto No = [&](const Twine &X) {
    Why = X.str();
    return std::nullopt;
  };
  if (!I.getType()->isIntegerTy())
    return No("not an operation on a whole number");
  BitopsOp Op{BitopKind::BitReverse, I.getType()->getIntegerBitWidth(), APInt(I.getType()->getIntegerBitWidth(), 0)};
  if (auto *C = dyn_cast<IntrinsicInst>(&I)) {
    switch (C->getIntrinsicID()) {
    case Intrinsic::bitreverse: Op.Kind = BitopKind::BitReverse; break;
    case Intrinsic::ctlz: Op.Kind = BitopKind::Ctlz; break;
    case Intrinsic::cttz: Op.Kind = BitopKind::Cttz; break;
    case Intrinsic::uadd_sat: Op.Kind = BitopKind::UAddSat; break;
    case Intrinsic::usub_sat: Op.Kind = BitopKind::USubSat; break;
    case Intrinsic::sadd_sat: Op.Kind = BitopKind::SAddSat; break;
    case Intrinsic::ssub_sat: Op.Kind = BitopKind::SSubSat; break;
    default: return No("another operation");
    }
  } else {
    switch (I.getOpcode()) {
    case Instruction::UDiv: Op.Kind = BitopKind::UDiv; break;
    case Instruction::URem: Op.Kind = BitopKind::URem; break;
    case Instruction::SDiv: Op.Kind = BitopKind::SDiv; break;
    case Instruction::SRem: Op.Kind = BitopKind::SRem; break;
    default: return No("another operation");
    }
    auto *D = dyn_cast<ConstantInt>(I.getOperand(1));
    if (!D)
      return No("a division by something that is not a constant");
    Op.Divisor = D->getValue();
  }
  if (const char *X = refusal(Op))
    return No(X);
  return Op;
}

Value *emitBitopsOp(IRBuilder<> &B, const BitopsOp &Op, Value *X, Value *Y) {
  if (refusal(Op) || !X || pairs(Op.Kind) != (Y != nullptr) || !X->getType()->isIntOrIntVectorTy() || isa<ScalableVectorType>(X->getType()) ||
      X->getType()->getScalarSizeInBits() != Op.Width || (Y && Y->getType() != X->getType()))
    return nullptr;
  X = B.CreateFreeze(X);
  Y = Y ? B.CreateFreeze(Y) : nullptr;
  if (!isa<FixedVectorType>(X->getType()))
    return single(B, Op, X, Y);
  switch (Op.Kind) {
  case BitopKind::BitReverse: return reversed(B, X, Op.Width);
  case BitopKind::Ctlz: return zeros(B, X, Op.Width, /*Leading=*/true);
  case BitopKind::Cttz: return zeros(B, X, Op.Width, /*Leading=*/false);
  case BitopKind::UAddSat:
  case BitopKind::USubSat:
  case BitopKind::SAddSat:
  case BitopKind::SSubSat: return saturated(B, Op.Kind, Op.Width, X, Y);
  default: return divided(B, Op, X);
  }
}

// `!evis.bitops = !{!0, ..}` with `!0 = !{!"udiv", i64 32, i64 8, i64 57, !"x86-64-v3"}`: operation, bits, lanes, divisor, processor. For each of them
//   void evis_bitop_udiv_32_8_57(ptr x, ptr y, ptr out)      a divisor below zero is written with an m in front
// which loads one or two vectors, does the operation and stores the result. Returns how many there are; for one that is refused it says why.
unsigned bitopsSamples(Module &M) {
  const NamedMDNode *List = M.getNamedMetadata("evis.bitops");
  unsigned Made = 0;
  for (unsigned N = 0; List && N < List->getNumOperands(); ++N) {
    const MDNode *One = List->getOperand(N);
    auto Text = [&](unsigned I) { auto *S = I < One->getNumOperands() ? dyn_cast<MDString>(One->getOperand(I)) : nullptr; return S ? S->getString() : StringRef(); };
    auto Number = [&](unsigned I) { auto *C = I < One->getNumOperands() ? mdconst::dyn_extract<ConstantInt>(One->getOperand(I)) : nullptr; return C && C->getBitWidth() == 64 ? C->getSExtValue() : int64_t(0); };
    const auto *Name = find(Names, Text(0));
    const int64_t W = Number(1), Lanes = Number(2), D = Number(3);
    if (Name == std::end(Names) || W < 1 || W > 64 || Lanes < 1 || Lanes > 64) {
      errs() << "evis vec: no such operation: " << Text(0) << "\n";
      continue;
    }
    const BitopKind Kind = BitopKind(Name - std::begin(Names));
    if (divides(Kind) && !(Kind >= BitopKind::SDiv ? isIntN(unsigned(W), D) : D >= 0 && isUIntN(unsigned(W), uint64_t(D)))) {
      errs() << "evis vec: " << Text(0) << ": the divisor " << D << " does not fit into " << W << " bits\n"; // cut off it would be another one
      continue;
    }
    const BitopsOp Op{Kind, unsigned(W), divides(Kind) ? APInt(64, uint64_t(D), true).trunc(unsigned(W)) : APInt(unsigned(W), 0)};
    if (const char *Why = refusal(Op)) {
      errs() << "evis vec: " << Text(0) << ": " << Why << "\n";
      continue;
    }
    LLVMContext &C = M.getContext();
    Type *Ptr = PointerType::get(C, 0);
    std::string Label = (Twine("evis_bitop_") + *Name + "_" + Twine(W) + "_" + Twine(Lanes)).str();
    if (divides(Kind))
      Label += (Twine("_") + (D < 0 ? "m" : "") + Twine(D < 0 ? 0 - uint64_t(D) : uint64_t(D))).str();
    Function *F = Function::Create(FunctionType::get(Type::getVoidTy(C), {Ptr, Ptr, Ptr}, false), GlobalValue::ExternalLinkage, Label, M);
    F->setDoesNotThrow();
    F->addFnAttr("target-cpu", Text(4).empty() ? StringRef("x86-64-v3") : Text(4));
    F->addParamAttr(2, Attribute::NoAlias);
    IR B(BasicBlock::Create(C, "", F));
    Type *V = vec(B, unsigned(Lanes), unsigned(W));
    Value *X = B.CreateAlignedLoad(V, F->getArg(0), Align(1)), *Y = pairs(Kind) ? B.CreateAlignedLoad(V, F->getArg(1), Align(1)) : nullptr;
    B.CreateAlignedStore(emitBitopsOp(B, Op, X, Y), F->getArg(2), Align(1));
    B.CreateRetVoid();
    ++Made;
  }
  return Made;
}

} // namespace evis::vec::detail
