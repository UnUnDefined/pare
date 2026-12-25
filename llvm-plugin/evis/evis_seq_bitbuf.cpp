// evis_seq_bitbuf.cpp - Engine B, kind seq_bitbuf_refill: a bit buffer of 64 bits that is filled up byte by byte.
//
// THE SHAPE. An innermost loop with one way through it. A turn reads the next byte and puts it into the buffer, and the loop ends when there are enough bits or
// no bytes. Four forms, where `n` is the number of bits so far:
//
//   msb       buf = buf << 8 | byte               the newest byte is the lowest one
//   msb_top   buf = buf | byte << (56 - n)        the bits stand at the top, the next byte goes below them
//   lsb       buf = buf | byte << n               the bits stand at the bottom, the next byte goes above them
//   msb_skew  buf = buf << 8 | (b0 << s | b1 >> (8 - s))    as msb, for a stream that is not at the beginning of a byte: b0 and b1 are neighbours
//
// Everything else that a turn does has to be counting: phis that move by a constant, and stores of such counters, or of the buffer, to places that do not
// move (the reader struct). A test on a byte, a call, a load of something else, a second way through the turn: no.
//
// HOW MANY TURNS. The tests on the count come in many spellings (n + 8 < t, n <= 56, 49 > n, left - 8 >= 8, signed or not, 8 to 64 bits wide). They are not
// matched. `Count` runs the test itself for every count and every target that the fast way accepts, and keeps a formula only if it is right for each of them:
// turns = ceil((T - N) / 8), with N and T a constant, or one value plus a constant.
//
// THE REWRITE. The loop stays as it is. In front of it goes a test: N < T <= 64, eight bytes left by the loop's own test of its input, all eight in the page of
// the first one, and no byte of the reader struct among them. Then one load of eight bytes does all turns, and the way goes straight to where the loop goes
// when it has enough bits. Everybody else goes through the old loop.
//
// The page is asked for because a counter proves nothing about memory: the loop may stop after two bytes, and nobody has said that there are eight. A read of
// eight bytes within one page faults only if the first one does, and the loop reads that one.
//
// THE KERNEL is `refill` and `mayRefill`, in LLVM IR. The same two functions build what is put into a program and the functions `evis_seq_bitbuf_*` that
// tools/pare_opt_x86/bitbuf_proofs.py compiles and proves. No shift in it can reach 64: all of them are by (T - N - 1) & 56, by 56 minus that, or by N < 64.
#include "evis_seq.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/BasicAliasAnalysis.h"
#include "llvm/Analysis/CFG.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/LoopUtils.h"

#ifdef __SANITIZE_ADDRESS__ // see evis_seq_lower.cpp
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

using namespace llvm;

namespace evis::seq {

namespace detail {
void surveyBitbuf(Function &F, StringRef Print, StringRef OutDir); // appends lines to <OutDir>/bitbuf.jsonl
bool lowerBitbuf(LoopSite &S);
void emitBitbufKernels(Module &M);
} // namespace detail

namespace {

using IR = IRBuilder<>;

constexpr uint64_t Window = 8;    // bytes read at once
constexpr uint64_t PageBytes = 4096;
constexpr unsigned MostTurns = 8; // that one read can do
constexpr uint64_t MinBytes = 3;  // runtime threshold: 1-2 byte refills stay on the scalar path
constexpr uint64_t MinBitsNeed = 8 * (MinBytes - 1) + 1; // 17 bits -> ceil((T - N) / 8) >= 3 bytes

enum class Form : uint8_t { Msb, MsbTop, Lsb, MsbSkew };
constexpr Form kForms[] = {Form::Msb, Form::MsbTop, Form::Lsb, Form::MsbSkew};

constexpr const char *nameOf(Form F) { return F == Form::Msb ? "msb" : F == Form::MsbTop ? "msb_top" : F == Form::Lsb ? "lsb" : "msb_skew"; }
// The largest target. `56 - n` has no meaning for more than 56 bits in the buffer.
constexpr uint64_t mostBits(Form F) { return F == Form::MsbTop ? 57 : 64; }
// With a skew the last byte of the eight has no neighbour.
constexpr unsigned mostTurns(Form F) { return F == Form::MsbSkew ? MostTurns - 1 : MostTurns; }

// -- the kernel -------------------------------------------------------------------------------------------------------

// Eight bytes, of which the program may not own all. For LLVM such a load would be undefined behaviour, so it is one instruction of assembly that reads something
// through its operand. It writes nothing and touches nothing else.
Value *readWindow(IR &B, Value *In) {
  Type *I64 = B.getInt64Ty();
  auto *T = FunctionType::get(I64, {In->getType()}, false);
  CallInst *C = B.CreateCall(T, InlineAsm::get(T, "mov $0, $1", "=r,*m,~{dirflag},~{fpsr},~{flags}", /*hasSideEffects=*/false, false, InlineAsm::AD_Intel), {In});
  C->addParamAttr(0, Attribute::get(B.getContext(), Attribute::ElementType, I64));
  C->setMemoryEffects(MemoryEffects::argMemOnly(ModRefInfo::Ref));
  C->setDoesNotThrow();
  C->addFnAttr(Attribute::WillReturn);
  return C;
}

struct Refilled {
  Value *Buf, *Bits, *Before; // Before: turns in front of the last one
};

// N < T <= mostBits. All numbers have 64 bits.
Refilled refill(IR &B, Form F, Value *In, Value *Buf, Value *N, Value *T, Value *Skew) {
  Value *W = readWindow(B, In);
  if (F != Form::Lsb)
    W = B.CreateUnaryIntrinsic(Intrinsic::bswap, W);
  if (F == Form::MsbSkew)
    W = B.CreateShl(W, Skew);
  Value *Last = B.CreateAnd(B.CreateAdd(B.CreateSub(T, N), B.getInt64(~0ull)), B.getInt64(56)); // bits in front of the last byte
  Value *Unused = B.CreateXor(Last, B.getInt64(56));                                            // bits of the window behind it
  Value *All = B.getInt64(~0ull), *R = nullptr;
  switch (F) {
  case Form::Msb:
  case Form::MsbSkew:
    R = B.CreateOr(B.CreateShl(B.CreateShl(Buf, Last), B.getInt64(8)), B.CreateLShr(W, Unused));
    break;
  case Form::MsbTop:
    R = B.CreateOr(Buf, B.CreateLShr(B.CreateAnd(W, B.CreateShl(All, Unused)), N));
    break;
  case Form::Lsb:
    R = B.CreateOr(Buf, B.CreateShl(B.CreateAnd(W, B.CreateLShr(All, Unused)), N));
    break;
  }
  return {R, B.CreateAdd(Last, B.getInt64(8)), B.CreateLShr(Last, B.getInt64(3))};
}

// `Left` counts bytes, or turns that are certain to have one, and has to be at least `Least`.
// Requires `ceil((T - N) / 8) >= MinBytes` (i.e. `N < T <= mostBits(F)` and `T - N >= MinBitsNeed`)
// so 1-2 byte refills stay on the fast scalar path.
Value *mayRefill(IR &B, Form F, Value *In, Value *Left, uint64_t Least, Value *N, Value *T, Value *Skew) {
  Value *Rem = B.CreateSub(T, B.getInt64(MinBitsNeed));
  Value *Ok = B.CreateAnd(B.CreateICmpULE(Rem, B.getInt64(mostBits(F) - MinBitsNeed)), B.CreateICmpULE(N, Rem));
  if (F == Form::MsbSkew) {
    Ok = B.CreateAnd(Ok, B.CreateICmpULE(B.CreateSub(T, N), B.getInt64(8 * mostTurns(F))));
    Ok = B.CreateAnd(Ok, B.CreateICmpULT(B.CreateSub(Skew, B.getInt64(1)), B.getInt64(7)));
  }
  Ok = B.CreateAnd(Ok, B.CreateICmpUGE(Left, B.getInt64(Least)));
  Value *InPage = B.CreateAnd(B.CreatePtrToInt(In, B.getInt64Ty()), B.getInt64(PageBytes - 1));
  return B.CreateAnd(Ok, B.CreateICmpULE(InPage, B.getInt64(PageBytes - Window)));
}

// The kernel as a function, to be compiled and proved. It returns the number of turns, 0 if it has done nothing.
//   plain   i64 (ptr in, i64 left, i64 buf, i64 n, i64 target, ptr out)       out: buffer, count, place in the input
//   cell    i64 (ptr in, i64 left, ptr state, i64 n, i64 target, i64 skew)    the buffer stands in state, and so do the results. Asks whether state is apart
Function *kernelFunction(Module &M, Form F, bool Cell, const Twine &Name) {
  LLVMContext &X = M.getContext();
  Type *I64 = Type::getInt64Ty(X), *Ptr = PointerType::get(X, 0);
  Type *Args[] = {Ptr, I64, Cell ? Ptr : I64, I64, I64, Cell ? I64 : Ptr};
  Function *K = Function::Create(FunctionType::get(I64, Args, false), GlobalValue::ExternalLinkage, Name, M);
  Value *In = K->getArg(0), *Left = K->getArg(1), *N = K->getArg(3), *T = K->getArg(4), *Skew = Cell ? K->getArg(5) : nullptr, *Out = K->getArg(Cell ? 2 : 5);
  BasicBlock *Test = BasicBlock::Create(X, "test", K), *Fast = BasicBlock::Create(X, "fast", K), *No = BasicBlock::Create(X, "no", K);
  IR B(Test);
  Value *Ok = mayRefill(B, F, In, Left, Window, N, T, Skew);
  if (Cell)
    Ok = B.CreateAnd(Ok, emitApart(B, In, B.getInt64(Window), Out, B.getInt64(24)));
  B.CreateCondBr(Ok, Fast, No);
  B.SetInsertPoint(No);
  B.CreateRet(B.getInt64(0));
  B.SetInsertPoint(Fast);
  auto At = [&](uint64_t I) { return B.CreateConstGEP1_64(B.getInt8Ty(), Out, 8 * I); };
  const Refilled R = refill(B, F, In, Cell ? static_cast<Value *>(B.CreateAlignedLoad(I64, Out, Align(8))) : K->getArg(2), N, T, Skew);
  Value *Turns = B.CreateAdd(R.Before, B.getInt64(1));
  B.CreateAlignedStore(R.Buf, Out, Align(8));
  B.CreateAlignedStore(B.CreateAdd(N, R.Bits), At(1), Align(8));
  B.CreateAlignedStore(B.CreateGEP(B.getInt8Ty(), In, Turns), At(2), Align(8));
  B.CreateRet(Turns);
  return K;
}

// Which functions there are for a form. The skewed one has no register left for a buffer.
SmallVector<bool, 2> variants(Form F) { return F == Form::MsbSkew ? SmallVector<bool, 2>{true} : SmallVector<bool, 2>{false, true}; }

// The text of all of them. A plan has its hash, so a plan that was made for another kernel changes nothing. In a context of its own, since that of a compiler
// may throw the names of values away.
const std::string &digestOf(Form F) {
  static const std::vector<std::string> All = [] {
    std::vector<std::string> Out;
    for (Form Each : kForms) {
      LLVMContext X;
      Module Scratch("evis-bitbuf", X);
      std::string S;
      raw_string_ostream OS(S);
      for (bool Cell : variants(Each))
        kernelFunction(Scratch, Each, Cell, Cell ? "cell" : "plain")->print(OS);
      Out.push_back(sha256Hex(S));
    }
    return Out;
  }();
  return All[size_t(F)];
}

// -- one turn ---------------------------------------------------------------------------------------------------------

// The value of V in a turn in which the phi Q is X. Only if V is made of Q and of constants.
std::optional<APInt> valueAt(const Value *V, const PHINode *Q, const APInt &X, unsigned Deep = 0) {
  if (V == Q)
    return X;
  if (auto *C = dyn_cast<ConstantInt>(V))
    return C->getValue();
  auto *I = dyn_cast<Instruction>(V);
  if (!I || Deep == 8 || !I->getType()->isIntegerTy())
    return std::nullopt;
  if (auto *C = dyn_cast<CastInst>(I)) {
    auto A = valueAt(C->getOperand(0), Q, X, Deep + 1);
    const unsigned W = C->getType()->getIntegerBitWidth();
    switch (C->getOpcode()) {
    case Instruction::ZExt: return A ? std::optional<APInt>(A->zext(W)) : std::nullopt;
    case Instruction::SExt: return A ? std::optional<APInt>(A->sext(W)) : std::nullopt;
    case Instruction::Trunc: return A ? std::optional<APInt>(A->trunc(W)) : std::nullopt;
    default: return std::nullopt;
    }
  }
  if (!isa<BinaryOperator>(I))
    return std::nullopt;
  auto A = valueAt(I->getOperand(0), Q, X, Deep + 1), B = valueAt(I->getOperand(1), Q, X, Deep + 1);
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

// The only phi of the header that V is made of, besides constants
PHINode *onlyPhi(const Value *V, const Loop &L, unsigned Deep = 0) {
  if (auto *P = dyn_cast<PHINode>(V))
    return P->getParent() == L.getHeader() && P->getType()->isIntegerTy() ? const_cast<PHINode *>(P) : nullptr;
  auto *I = dyn_cast<Instruction>(V);
  if (!I || Deep == 8 || !L.contains(I) || !(isa<BinaryOperator>(I) || isa<CastInst>(I)))
    return nullptr;
  PHINode *Found = nullptr;
  for (const Value *X : I->operands()) {
    if (isa<ConstantInt>(X))
      continue;
    PHINode *P = onlyPhi(X, L, Deep + 1);
    if (!P || (Found && Found != P))
      return nullptr;
    Found = P;
  }
  return Found;
}

// zext(V) + C, or C - zext(V), or C. In 64 bits
struct Word {
  Value *V = nullptr;
  int64_t C = 0;
  bool Minus = false;

  Value *emit(const LinearEmitter &M) const {
    Value *K = M.B.getInt64(uint64_t(C));
    if (!V)
      return K;
    Value *X = M.B.CreateZExt(M.value(V), M.B.getInt64Ty());
    return Minus ? M.B.CreateSub(K, X) : C ? M.B.CreateAdd(X, K) : X;
  }
};

// "The loop ends behind this turn when P(A, B)", where A is made of the phi Q and B does not change, and how many turns that are.
struct Count {
  CmpInst::Predicate P = CmpInst::ICMP_EQ;
  const Value *A = nullptr;
  Value *B = nullptr;
  PHINode *Q = nullptr;
  APInt Step = APInt(1, 0); // of Q, 8 or -8

  Word N, T;
  const char *Target = ""; // "fixed", "value" or "left": what T is made of. "left": nothing counts the bits, T is what is missing, and N is 0

  // Turns that begin with X in Q, at most MostTurns + 1. Nothing if A cannot be computed.
  std::optional<unsigned> turns(APInt X, const APInt &V) const {
    for (unsigned K = 1; K <= MostTurns; ++K, X += Step) {
      auto Now = valueAt(A, Q, X);
      if (!Now)
        return std::nullopt;
      if (ICmpInst::compare(*Now, V, P))
        return K;
    }
    return MostTurns + 1;
  }

  static unsigned ceil8(uint64_t X) { return unsigned((X + 7) / 8); }

  // What Q is when there are Bits bits in the buffer
  APInt phiAt(uint64_t Bits) const {
    const APInt X(64, (N.Minus ? uint64_t(N.C) - Bits : Bits - uint64_t(N.C)));
    return X.trunc(Q->getType()->getIntegerBitWidth());
  }

  // The largest target up to Most for which the formula is right if B is V. 0: there is none
  uint64_t targetFor(const APInt &V, uint64_t Most) const {
    SmallVector<unsigned, 64> K;
    for (uint64_t Bits = 0; Bits < Most; ++Bits) {
      auto X = turns(phiAt(Bits), V);
      if (!X)
        return 0;
      K.push_back(*X);
    }
    for (uint64_t Want = Most; Want; --Want)
      if (all_of(llvm::seq<uint64_t>(0, Want), [&](uint64_t Bits) { return K[Bits] == ceil8(Want - Bits); }))
        return Want;
    return 0;
  }

  // Whether the formula is right for T = zext(B) + C, for every T up to Most and every N below it
  bool holds(uint64_t Most, int64_t C) const {
    const unsigned W = B->getType()->getIntegerBitWidth();
    for (uint64_t Want = 1; Want <= Most; ++Want) {
      const uint64_t V = Want - uint64_t(C);
      if (W < 64 && V >> W) // T cannot be this number
        continue;
      for (uint64_t Bits = 0; Bits < Want; ++Bits)
        if (turns(phiAt(Bits), APInt(64, V).trunc(W)) != ceil8(Want - Bits))
          return false;
    }
    return true;
  }

  // N is known. Finds T.
  bool solve(uint64_t Most) {
    if (auto *C = dyn_cast<ConstantInt>(B)) {
      const uint64_t Want = targetFor(C->getValue(), Most);
      T = {nullptr, int64_t(Want), false}, Target = "fixed";
      return Want != 0;
    }
    if (!Step.isStrictlyPositive())
      return false;
    constexpr uint64_t Probe = 40;
    const uint64_t Want = targetFor(APInt(64, Probe).trunc(B->getType()->getIntegerBitWidth()), Most);
    const int64_t C = int64_t(Want) - int64_t(Probe);
    T = {B, C, false}, Target = "value";
    return Want && holds(Most, C);
  }

  // Nothing counts the bits, and Q falls: what is missing is all that matters.
  bool solveLeft(uint64_t Most) {
    auto *C = dyn_cast<ConstantInt>(B);
    const unsigned W = Q->getType()->getIntegerBitWidth();
    if (!C || !Step.isNegative())
      return false;
    for (uint64_t X = 0; X < 256; ++X) { // the first number from which it takes a second turn stands for T = 9
      auto K = turns(APInt(64, X).trunc(W), C->getValue());
      if (!K)
        return false;
      if (*K != 2)
        continue;
      const int64_t Off = 9 - int64_t(X);
      for (uint64_t Want = 1; Want <= Most; ++Want) {
        const uint64_t V = Want - uint64_t(Off);
        if ((W >= 64 || !(V >> W)) && turns(APInt(64, V).trunc(W), C->getValue()) != ceil8(Want))
          return false;
      }
      N = {}, T = {Q, Off, false}, Target = "left";
      return true;
    }
    return false;
  }
};

struct Put { // a store in every turn
  StoreInst *I;
  Lin To;
  bool Buffer;          // the buffer after this turn
  Lin V = Lin(APInt(1, 0)); // else a counter
};

struct Turn {
  Form Shape = Form::Msb;
  SmallVector<LoadInst *, 2> Bytes;
  Lin At = Lin(APInt(64, 0)); // the first byte of a turn
  Value *Old = nullptr;       // the buffer before a turn: a phi, or a load from `Cell`
  Value *New = nullptr;       // and after it
  LoadInst *Cell = nullptr;
  Value *SkewUp = nullptr, *SkewDown = nullptr;
  Steps Moves;
  SmallVector<Put, 4> Puts;
  Count Bits;
  Counted Input;        // turns that do not end by a test of the input, or of something that does not change
  unsigned Extra = 0;   // bytes that are there besides one for each of these turns
  bool Strict = false;  // the last turn has to pass the tests of the input as well
  BasicBlock *From = nullptr, *Out = nullptr; // the way out with enough bits
  bool Near = false;    // it does fill up a buffer, whatever else it does
  unsigned Size = 0;    // instructions of a turn
  SmallVector<const Instruction *, 4> Elsewhere; // used after the loop, neither a counter nor the buffer, but only where another way out leads
  std::string Why;

  bool fail(const Twine &X) {
    if (Why.empty())
      Why = X.str();
    return false;
  }

  bool find(const Loop &Loop, const DataLayout &Layout, const DominatorTree &Tree) {
    L = &Loop, DL = &Layout, DT = &Tree;
    if (!L->isInnermost() || !L->getLoopLatch())
      return fail("not a loop with one way back and none inside");
    return walk() && phis() && buffer() && address() && tests() && stores() && results();
  }

  // Turns that have to pass the tests of the input, for `Most` turns at once and at least `Min` bytes
  uint64_t least(uint64_t Min) const {
    const uint64_t Turns = mostTurns(Shape) - (Strict ? 0 : 1);
    return std::max(Turns, std::max(Window, Min) - Extra);
  }

  // The value of a counter, or of something that does not change, after so many more turns
  std::optional<Lin> linear(const Value *V, unsigned Deep = 0) const {
    const unsigned W = widthOf(V->getType());
    if (!W)
      return std::nullopt;
    if (auto *C = dyn_cast<ConstantInt>(V))
      return Lin(C->getValue());
    if (isa<Constant>(V) && !isa<GlobalVariable>(V))
      return std::nullopt;
    auto *I = dyn_cast<Instruction>(V);
    if (!I || !L->contains(I) || (isa<PHINode>(I) && I->getParent() == L->getHeader()))
      return Lin::of(const_cast<Value *>(V), W);
    if (Deep == 8)
      return std::nullopt;
    auto Op = [&](unsigned N) { return linear(I->getOperand(N), Deep + 1); };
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
    case Instruction::PtrToInt: return W == 64 ? Op(0) : std::nullopt;
    case Instruction::PHI: return I->getNumOperands() == 1 ? Op(0) : std::nullopt;
    case Instruction::GetElementPtr: {
      auto *G = cast<GEPOperator>(I);
      auto R = Op(0);
      SmallMapVector<Value *, APInt, 4> Var;
      APInt Off(64, 0);
      if (!R || !G->collectOffset(*DL, 64, Var, Off))
        return std::nullopt;
      R->C += Off;
      for (auto &[X, Scale] : Var) {
        auto Y = linear(X, Deep + 1);
        if (!Y || Y->width() != 64)
          return std::nullopt;
        R->add(*Y, Scale);
      }
      return R;
    }
    default: return std::nullopt;
    }
  }

  // An address, counted from the object that it is in as far as LLVM shows it: two fields of a struct are then a constant apart
  std::optional<Lin> place(const Value *Ptr) const {
    auto A = linear(Ptr);
    if (!A || !LinearEmitter::isAddress(*A))
      return std::nullopt;
    Lin R(A->C);
    for (auto &[V, K] : A->T) {
      const Value *Base = V;
      if (V->getType()->isPointerTy() && L->isLoopInvariant(V)) {
        APInt Off(64, 0);
        Base = V->stripAndAccumulateConstantOffsets(*DL, Off, /*AllowNonInbounds=*/true);
        if (Base->getType()->isPointerTy() && !Base->getType()->getPointerAddressSpace() && !isa<ConstantData>(Base))
          R.C += Off;
        else
          Base = V;
      }
      R.add(const_cast<Value *>(Base), K);
    }
    return R;
  }
  bool samePlace(const Value *A, const Value *B) const {
    auto X = place(A), Y = place(B);
    return X && Y && *X == *Y;
  }

private:
  struct Test { // the turn leaves when P(A, B)
    CmpInst::Predicate P;
    Value *A, *B;
    unsigned Pos;
    BasicBlock *From, *To;
  };
  const Loop *L = nullptr;
  const DataLayout *DL = nullptr;
  const DominatorTree *DT = nullptr;
  DenseMap<const Instruction *, unsigned> Pos; // in the order in which a turn runs
  SmallVector<LoadInst *, 4> Loads;
  SmallVector<StoreInst *, 4> Stores;
  SmallVector<Test, 4> Tests;

  static bool harmless(const CallInst &C) {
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

  // The loop is left if C is `When`. LLVM likes to make one branch of two tests: each of them is one here
  bool leaves(Value *C, bool When, const Instruction &Br, BasicBlock *To, unsigned Deep = 0) {
    using namespace PatternMatch;
    Value *A, *B;
    BasicBlock *From = const_cast<BasicBlock *>(Br.getParent());
    if (auto *I = dyn_cast<ICmpInst>(C); I && L->contains(I)) {
      Tests.push_back({When ? I->getPredicate() : I->getInversePredicate(), I->getOperand(0), I->getOperand(1), Pos.lookup(&Br), From, To});
      return true;
    }
    if (L->isLoopInvariant(C)) {
      Tests.push_back({CmpInst::ICMP_EQ, C, ConstantInt::getBool(C->getContext(), When), Pos.lookup(&Br), From, To});
      return true;
    }
    if (Deep == 8)
      return false;
    if (match(C, m_Not(m_Value(A))))
      return leaves(A, !When, Br, To, Deep + 1);
    if (When ? match(C, m_LogicalOr(m_Value(A), m_Value(B))) : match(C, m_LogicalAnd(m_Value(A), m_Value(B))))
      return leaves(A, When, Br, To, Deep + 1) && leaves(B, When, Br, To, Deep + 1);
    return false;
  }

  BasicBlock *after(BasicBlock &B) {
    Instruction *T = B.getTerminator();
    if (auto *U = dyn_cast<UncondBrInst>(T))
      return U->getSuccessor(0);
    if (auto *C = dyn_cast<CondBrInst>(T)) {
      BasicBlock *Yes = C->getSuccessor(0), *No = C->getSuccessor(1);
      if (L->contains(Yes) == L->contains(No))
        return fail("there are two ways through a turn"), nullptr;
      const bool When = L->contains(No);
      if (!leaves(C->getCondition(), When, *C, When ? Yes : No))
        return fail("a test that is not understood"), nullptr;
      return When ? No : Yes;
    }
    auto *S = dyn_cast<SwitchInst>(T); // what is left of a branch on something that does not change
    if (!S || !L->isLoopInvariant(S->getCondition()) || !L->contains(S->getDefaultDest()) || any_of(S->cases(), [&](auto &C) { return L->contains(C.getCaseSuccessor()); }))
      return fail("the way through a turn is not understood"), nullptr;
    for (auto &C : S->cases())
      Tests.push_back({CmpInst::ICMP_EQ, S->getCondition(), C.getCaseValue(), Pos.lookup(S), &B, C.getCaseSuccessor()});
    return S->getDefaultDest();
  }

  bool walk() {
    BasicBlock *H = L->getHeader(), *B = H;
    unsigned Blocks = 0;
    do {
      if (++Blocks > L->getNumBlocks())
        return fail("a turn does not end");
      for (Instruction &I : *B) {
        Pos.insert({&I, unsigned(Pos.size())});
        Size += !isa<PHINode>(I) && !I.isDebugOrPseudoInst();
        if (auto *X = dyn_cast<LoadInst>(&I))
          Loads.push_back(X);
        else if (auto *X = dyn_cast<StoreInst>(&I))
          Stores.push_back(X);
        else if (auto *C = dyn_cast<CallInst>(&I); C ? !harmless(*C) : !I.isTerminator() && (I.mayReadOrWriteMemory() || I.mayThrow() || !I.willReturn()))
          Why = "an instruction with side effects"; // whether this is a buffer at all is for `buffer` to say
      }
      B = after(*B);
      if (!B)
        break;
      if (!L->contains(B))
        return fail("a turn that leaves");
    } while (B != H);
    if (!Why.empty()) { // still worth a line in the survey if it fills up a buffer
      const std::string First = Why;
      Near = buffer();
      Why = First;
      return false;
    }
    return true;
  }

  bool phis() {
    for (PHINode &P : L->getHeader()->phis()) {
      auto Next = linear(P.getIncomingValueForBlock(L->getLoopLatch()));
      if (!Next)
        continue; // the buffer, or `results` says no
      const Lin D = Next->minus(Lin::of(&P, Next->width()));
      if (D.isConst())
        Moves.set(&P, D.C);
    }
    return true;
  }

  bool isByte(Value *V, SmallVectorImpl<LoadInst *> &From) {
    using namespace PatternMatch;
    Value *X = V;
    while (match(X, m_ZExt(m_Value(X))))
      ;
    if (auto *I = dyn_cast<LoadInst>(X); I && I->getType()->isIntegerTy(8) && L->contains(I)) {
      From.assign({I});
      return true;
    }
    Value *A, *B, *Up, *Down;
    if (!X->getType()->isIntegerTy(8) || !match(X, m_c_Or(m_Shl(m_Value(A), m_Value(Up)), m_LShr(m_Value(B), m_Value(Down)))))
      return false;
    auto *P = dyn_cast<LoadInst>(A), *Q = dyn_cast<LoadInst>(B);
    if (!P || !Q || P == Q || !L->contains(P) || !L->contains(Q) || !L->isLoopInvariant(Up) || !L->isLoopInvariant(Down))
      return false;
    From.assign({P, Q});
    SkewUp = Up, SkewDown = Down;
    return true;
  }

  // New = Old and the byte, in one of the forms. `Shift` is what the byte is shifted by, if that is not nothing.
  bool fills(Value *Now, Value *&Shift, bool &Down) {
    using namespace PatternMatch;
    auto *I = dyn_cast<Instruction>(Now);
    if (!I || !I->getType()->isIntegerTy(64) || !L->contains(I) || I->getOpcode() != Instruction::Or)
      return false;
    for (unsigned Side : {0u, 1u}) {
      Value *Was = I->getOperand(Side), *Byte = I->getOperand(1 - Side), *X;
      Shift = nullptr, Down = false;
      SkewUp = SkewDown = nullptr;
      if (match(Was, m_Shl(m_Value(X), m_SpecificInt(8))) && isBuffer(X) && isByte(Byte, Bytes)) {
        Old = X;
        return true;
      }
      if (!isBuffer(Was))
        continue;
      if (match(Byte, m_LShr(m_Shl(m_Value(X), m_SpecificInt(56)), m_Value(Shift))))
        Down = true;
      else if (!match(Byte, m_Shl(m_Value(X), m_Value(Shift))))
        continue;
      if (!isByte(X, Bytes) || SkewUp)
        continue;
      Old = Was;
      return true;
    }
    return false;
  }

  // A phi of the header, or something that is read from a place that does not move
  bool isBuffer(Value *V) const {
    if (auto *P = dyn_cast<PHINode>(V))
      return P->getParent() == L->getHeader();
    auto *I = dyn_cast<LoadInst>(V);
    return I && L->contains(I) && I->getType()->isIntegerTy(64) && L->isLoopInvariant(I->getPointerOperand());
  }

  bool buffer() {
    Value *Shift = nullptr;
    bool Down = false;
    for (PHINode &P : L->getHeader()->phis())
      if (Value *V = P.getIncomingValueForBlock(L->getLoopLatch()); fills(V, Shift, Down) && Old == &P) {
        New = V;
        break;
      }
    if (!New)
      for (StoreInst *I : Stores)
        if (fills(I->getValueOperand(), Shift, Down))
          if (auto *X = dyn_cast<LoadInst>(Old); X && samePlace(X->getPointerOperand(), I->getPointerOperand())) {
            New = I->getValueOperand(), Cell = X;
            if (Pos.lookup(X) > Pos.lookup(I))
              return fail("the buffer is read after it was written");
            break;
          }
    if (!New)
      return fail("no buffer of 64 bits that is filled up byte by byte");
    Near = true;
    Shape = SkewUp ? Form::MsbSkew : !Shift ? Form::Msb : Form::Lsb;
    ByteShift = Shift, ShiftsDown = Down;
    return true;
  }
  Value *ByteShift = nullptr;
  bool ShiftsDown = false; // byte << 56 >> n, which is byte << (56 - n)

  bool address() {
    for (LoadInst *I : Loads) {
      if (I == Cell || is_contained(Bytes, I))
        continue;
      return fail(I->getType()->isIntegerTy(8) ? "a turn reads another byte" : "a turn reads something besides the byte");
    }
    for (LoadInst *I : Bytes)
      if (!I->isSimple() || I->getPointerAddressSpace())
        return fail("a byte that is not simply read");
    if (Cell && (!Cell->isSimple() || Cell->getPointerAddressSpace()))
      return fail("a buffer that is not simply read");
    auto A = linear(Bytes[0]->getPointerOperand());
    if (!A || !LinearEmitter::isAddress(*A))
      return fail("the place of the byte is not understood");
    if (auto By = stepOf(*A, Moves, *L); !By || !By->isOne())
      return fail("the bytes are not read one after the other");
    At = *A;
    if (Bytes.size() == 2) {
      auto Y = linear(Bytes[1]->getPointerOperand());
      if (!Y || !Y->minus(At).isConst() || !Y->minus(At).C.isOne())
        return fail("the second byte is not the next one");
    }
    return true;
  }

  // Which test counts the bits, and what it says
  bool tests() {
    const Test *Enough = nullptr;
    for (const Test &T : Tests)
      for (bool Swap : {false, true}) {
        Value *A = Swap ? T.B : T.A, *B = Swap ? T.A : T.B;
        PHINode *Q = isa<Constant>(A) ? nullptr : onlyPhi(A, *L);
        const APInt *By = Q ? Moves.find(Q) : nullptr;
        if (!By || !L->isLoopInvariant(B) || !B->getType()->isIntegerTy() || (*By != 8 && -*By != 8))
          continue;
        if (Enough)
          return fail("two tests of the number of bits");
        Enough = &T;
        Bits.P = Swap ? CmpInst::getSwappedPredicate(T.P) : T.P;
        Bits.A = A, Bits.B = B, Bits.Q = Q, Bits.Step = *By;
      }
    if (!Enough)
      return fail("nothing says when there are enough bits");
    if (Bits.B->getType()->getIntegerBitWidth() > 64 || Bits.Q->getType()->getIntegerBitWidth() > 64 || Bits.B->getType()->getIntegerBitWidth() < 8 || Bits.Q->getType()->getIntegerBitWidth() < 8)
      return fail("a count of an unusual size");
    From = Enough->From, Out = Enough->To;
    auto Late = [&](const Instruction *I) { return Pos.lookup(I) > Enough->Pos; };
    if (any_of(Loads, Late) || any_of(Stores, Late))
      return fail("the count is tested before the turn is done");
    if (count(successors(From), Out) != 1)
      return fail("two ways to the same place");

    SmallVector<Exit, 4> Others;
    unsigned LastByte = 0;
    for (LoadInst *I : Bytes)
      LastByte = std::max(LastByte, Pos.lookup(I));
    bool Moving = false, Behind = true;
    for (const Test &T : Tests) {
      if (&T == Enough)
        continue;
      auto A = linear(T.A), B = linear(T.B);
      auto DA = A ? stepOf(*A, Moves, *L) : std::nullopt, DB = B ? stepOf(*B, Moves, *L) : std::nullopt;
      if (!DA || !DB)
        return fail("something else than counters decides whether the loop ends");
      const APInt D = *DA - *DB;
      if (!D.isZero() && !D.isOne() && !D.isAllOnes())
        return fail("a test that does not move byte by byte");
      Others.push_back({T.P, *A, *B});
      if (!D.isZero())
        Moving = true, Behind &= T.Pos > LastByte;
      Strict |= T.Pos < Enough->Pos;
    }
    if (!Moving)
      return fail("nothing says where the input ends");
    if (!Input.add(Others, Moves, *L))
      return fail(Input.Why);
    // Turn t reads byte t, and byte t + 1 if there is a skew. A test that stands behind the byte lets the turn after the last one that it lets pass read one more.
    Extra = (Behind ? 1 : 0) + (Shape == Form::MsbSkew ? 1 : 0);
    return target();
  }

  // The shift says what the number of bits is, and the test how many are wanted.
  bool target() {
    const bool Rises = Bits.Step.isStrictlyPositive();
    if (!ByteShift) {
      Bits.N = {Bits.Q, 0, false};
      const uint64_t Most = mostBits(Shape);
      if (!(Rises ? Bits.solve(Most) : Bits.solveLeft(Most)))
        return fail("the number of turns is not understood");
    } else {
      if (onlyPhi(ByteShift, *L) != Bits.Q)
        return fail("the byte is not shifted by the number of bits");
      const unsigned Up = ShiftsDown ? 0 : 56; // the form at the top shifts by Up - n, or down by n
      bool Found = false, Fits = false, Once = false;
      for (Form F : {Form::Lsb, Form::MsbTop}) {
        if (Found || (F == Form::Lsb && ShiftsDown))
          continue;
        for (int64_t I = 0; I <= 256 && !Found; ++I) {
          Bits.N = {Bits.Q, I & 1 ? -(I + 1) / 2 : I / 2, !Rises};
          auto Right = [&](uint64_t N) {
            auto X = valueAt(ByteShift, Bits.Q, Bits.phiAt(N));
            return X && X->getActiveBits() <= 64 && X->getZExtValue() == (F == Form::Lsb || ShiftsDown ? N : Up - N);
          };
          if (!all_of(llvm::seq<uint64_t>(0, F == Form::Lsb ? 64 : 57), Right))
            continue;
          Fits = true;
          const bool Solved = Bits.solve(mostBits(F));
          Found = Solved && (Bits.T.V || Bits.T.C > 8); // a shift modulo 64 fits several formulas, and by some of them the loop ends at once
          Once |= Solved && !Found;
          Shape = F;
        }
      }
      if (!Found)
        return fail(Once ? "there is never more than one turn" : Fits ? "the number of turns is not understood" : "the byte is not shifted by the number of bits");
    }
    if (!Bits.T.V && Bits.T.C <= 8)
      return fail("there is never more than one turn");
    return true;
  }

  bool stores() {
    for (StoreInst *I : Stores) {
      if (!I->isSimple() || I->getPointerAddressSpace())
        return fail("a store that is not a simple one");
      auto To = place(I->getPointerOperand());
      auto By = To ? stepOf(*To, Moves, *L) : std::nullopt;
      if (!By || !By->isZero())
        return fail("a store to a place that moves");
      Put P{I, *To, I->getValueOperand() == New};
      if (!P.Buffer) {
        auto V = linear(I->getValueOperand());
        if (!V || !stepOf(*V, Moves, *L) || (I->getValueOperand()->getType()->isPointerTy() && !LinearEmitter::isAddress(*V)))
          return fail("a store of something that is neither a counter nor the buffer");
        P.V = *V;
      }
      for (const Put &O : Puts)
        if (const Lin D = P.To.minus(O.To); D.isConst()) { // `lowerBitbuf` asks about the others
          const int64_t Gap = D.C.getSExtValue(), Mine = int64_t(sizeOf(P)), Other = int64_t(sizeOf(O));
          if (Gap < Other && -Gap < Mine)
            return fail("two stores to the same place");
        }
      Puts.push_back(std::move(P));
    }
    if (Cell && none_of(Puts, [&](const Put &P) { return P.Buffer && samePlace(P.I->getPointerOperand(), Cell->getPointerOperand()); }))
      return fail("the buffer is not written back");
    return true;
  }

public:
  uint64_t sizeOf(const Put &P) const { return DL->getTypeStoreSize(P.I->getValueOperand()->getType()).getFixedValue(); }

  // Whether V can be said where the loop ends
  bool known(Value *V) const {
    if (V == New || L->isLoopInvariant(V))
      return true;
    auto X = linear(V);
    return X && stepOf(*X, Moves, *L) && (!V->getType()->isPointerTy() || LinearEmitter::isAddress(*X));
  }

private:
  // Whether I gets to its user Y, which stands outside, by the way out with enough bits, and not by another one
  bool usedBehind(const Instruction &I, const Instruction &Y) const {
    SmallPtrSet<BasicBlock *, 1> Again{L->getHeader()}; // there everything begins anew
    auto Reaches = [&](const BasicBlock *B) { return isPotentiallyReachable(Out, B, &Again, DT); };
    auto *P = dyn_cast<PHINode>(&Y);
    if (!P)
      return Reaches(Y.getParent());
    for (unsigned N = 0; N < P->getNumIncomingValues(); ++N)
      if (const BasicBlock *B = P->getIncomingBlock(N); P->getIncomingValue(N) == &I && (L->contains(B) ? B == From && P->getParent() == Out : Reaches(B)))
        return true;
    return false;
  }

  bool results() {
    for (PHINode &P : L->getHeader()->phis())
      if (&P != Old && !Moves.find(&P))
        return fail("a value that is neither a counter nor the buffer");
    for (BasicBlock *B : L->blocks())
      for (Instruction &I : *B)
        for (User *U : I.users()) {
          auto *Y = cast<Instruction>(U);
          if (L->contains(Y))
            continue;
          if (known(&I))
            continue;
          if (usedBehind(I, *Y))
            return fail("something is used after the loop that is neither a counter nor the buffer");
          // What a phi gets on the way out of the loop a contract lists for that way. Everything else is for `bitbuf_planner.differs` to compare
          auto *P = dyn_cast<PHINode>(Y);
          const bool Direct = !P || any_of(llvm::seq<unsigned>(0, P->getNumIncomingValues()), [&](unsigned K) { return P->getIncomingValue(K) == &I && !L->contains(P->getIncomingBlock(K)); });
          if (Direct && !is_contained(Elsewhere, &I))
            Elsewhere.push_back(&I);
        }
    return true;
  }
};

// Bytes [Low, Low + Size) of the reader, relative to one place in it
struct Area {
  Lin Low;
  uint64_t Size;
  Value *Base;
  bool Apart; // from the input, as LLVM knows
};

Value *baseOf(const Lin &A) {
  for (auto &[V, C] : A.T)
    if (V->getType()->isPointerTy())
      return V;
  return nullptr;
}

// Everything that is stored, one area for all stores that are a constant apart. False if two areas may be one.
bool areas(const Turn &T, AAResults *AA, SmallVectorImpl<Area> &Out) {
  for (const Put &P : T.Puts) {
    const uint64_t Size = T.sizeOf(P);
    auto *It = find_if(Out, [&](const Area &A) {
      const Lin D = P.To.minus(A.Low);
      return D.isConst() && D.C.abs().ule(4096);
    });
    if (It == Out.end()) {
      Out.push_back({P.To, Size, baseOf(P.To), false});
      continue;
    }
    const int64_t D = P.To.minus(It->Low).C.getSExtValue();
    const int64_t Low = std::min<int64_t>(D, 0), High = std::max<int64_t>(D + int64_t(Size), int64_t(It->Size));
    It->Low.C += APInt(64, uint64_t(Low));
    It->Size = uint64_t(High - Low);
  }
  auto No = [&](Value *A, Value *B) { return AA && A && B && AA->isNoAlias(MemoryLocation::getBeforeOrAfter(A), MemoryLocation::getBeforeOrAfter(B)); };
  for (Area &A : Out)
    A.Apart = No(baseOf(T.At), A.Base);
  for (size_t I = 0; I < Out.size(); ++I)
    for (size_t J = 0; J < I; ++J)
      if (!No(Out[I].Base, Out[J].Base))
        return false;
  return true;
}

std::string spot(const Function &F, const Instruction &I) {
  const auto Before = make_range(I.getParent()->begin(), I.getIterator());
  return (Twine(std::distance(F.begin(), I.getParent()->getIterator())) + ":" + Twine(count_if(Before, [&](const Instruction &X) { return X.getOpcode() == I.getOpcode(); }))).str();
}

} // namespace

namespace detail {

// {"module", "function", "ir", "header", "form", "loads", "goal", "offset", "kernel", "cell", "stores", "size", "checks", "strict", "elsewhere"} for every loop that `lowerBitbuf` would take, and
// {.., "why"} for one that fills up such a buffer and is not taken
void surveyBitbuf(Function &F, StringRef Print, StringRef OutDir) {
  if (OutDir.empty() || F.isDeclaration() || !isFunctionEligible(F, /*AllowMinSize=*/true))
    return;
  DominatorTree DT(F);
  const LoopInfo LI(DT);
  // What LLVM can say at least about two places. `lowerBitbuf` gets all of its analyses
  AssumptionCache AC(F);
  const TargetLibraryInfoImpl Library(F.getParent()->getTargetTriple());
  TargetLibraryInfo TLI(Library);
  BasicAAResult Basic(F.getDataLayout(), F, TLI, AC, &DT);
  AAResults AA(TLI);
  AA.addAAResult(Basic);
  for (Loop *L : LI.getLoopsInPreorder()) {
    if (!L->isInnermost() || !isStandardLoopEntry(*L))
      continue;
    Turn T;
    const bool Fine = T.find(*L, F.getDataLayout(), DT);
    if (!Fine && !T.Near)
      continue;
    json::Object Row{{"module", F.getParent()->getModuleIdentifier()}, {"function", F.getName()}, {"ir", Print}, {"header", int64_t(std::distance(F.begin(), L->getHeader()->getIterator()))}};
    if (Fine) {
      json::Array Loads;
      for (const LoadInst *I : T.Bytes)
        Loads.push_back(spot(F, *I));
      Row["form"] = nameOf(T.Shape), Row["loads"] = std::move(Loads), Row["goal"] = T.Bits.Target, Row["offset"] = T.Bits.T.C;
      Row["kernel"] = digestOf(T.Shape), Row["cell"] = T.Cell != nullptr, Row["stores"] = int64_t(T.Puts.size()), Row["size"] = int64_t(T.Size);
      SmallVector<Area, 2> Reader;
      areas(T, &AA, Reader);
      Row["checks"] = int64_t(count_if(Reader, [](const Area &A) { return !A.Apart; }));
      Row["strict"] = T.Strict;
      json::Array Elsewhere;
      for (const Instruction *I : T.Elsewhere)
        Elsewhere.push_back(json::Array{int64_t(std::distance(std::as_const(F).begin(), I->getParent()->getIterator())), int64_t(std::distance(I->getParent()->begin(), I->getIterator()))});
      Row["elsewhere"] = std::move(Elsewhere);
      Row["why"] = "";
    } else {
      Row["why"] = T.Why;
    }
    std::string S;
    raw_string_ostream(S) << json::Value(std::move(Row));
    JsonLog::append((OutDir + "/bitbuf.jsonl").str(), S);
  }
}

bool lowerBitbuf(LoopSite &S) {
  Function &F = S.F;
  if (!S.Features.has(Feat_64Bit))
    return S.fail("the function is not compiled for x86-64");
  if (F.hasOptSize())
    return S.fail("the function is to be small");
  Turn T;
  if (!T.find(S.L, S.DL, S.DT))
    return S.fail(T.Why);
  if (!equal(S.Loads, T.Bytes))
    return S.fail("the byte is not read where the plan says");
  if (S.Entry->paramStr("form") != nameOf(T.Shape) || S.Entry->paramStr("goal") != T.Bits.Target || S.Entry->paramInt("offset", INT64_MIN) != T.Bits.T.C)
    return S.fail("the plan is about another way to fill up a buffer");
  if (S.Entry->paramStr("kernel") != digestOf(T.Shape))
    return S.fail("the kernel is not the one that was proved");
  SmallVector<Area, 2> Reader;
  if (!areas(T, S.AA, Reader))
    return S.fail("two stores that may go to the same place");

  // From here on the function changes. Behind the loop only phis see its values, so that there can be another way to them.
  formLCSSA(S.L, S.DT, &S.LI, nullptr);
  LoopGuard::markLoweredLoop(S.L, /*DisableVectorize=*/true, /*DisableUnroll=*/true, /*AlignBytes=*/0);
  LoopGuard::PreheaderFork P(S.L, /*EveryTurn=*/false);
  Instruction *Old = P.Test->getTerminator();
  IR B(Old);
  B.SetCurrentDebugLocation(T.Bytes[0]->getDebugLoc());
  // Everything is frozen first. What the first turn does not look at may be poison, and then the number of bytes left is any number: but the first turn looks at all
  // of it unless it is the last one, and for one turn it does not matter how many are left. The window is in the page of a byte that is read in any case.
  LinearEmitter M{B, P.At};
  Value *In = M.pointer(T.At), *N = T.Bits.N.emit(M), *Target = T.Bits.T.emit(M), *Skew = nullptr;
  Value *Left = B.CreateFreeze(T.Input.emit(M));
  if (T.SkewUp)
    Skew = B.CreateZExt(M.value(T.SkewUp), B.getInt64Ty());
  Value *Ok = mayRefill(B, T.Shape, In, Left, T.least(uint64_t(S.Entry->min())), N, Target, Skew);
  if (T.SkewDown)
    Ok = B.CreateAnd(Ok, B.CreateICmpEQ(B.CreateAdd(Skew, B.CreateZExt(M.value(T.SkewDown), B.getInt64Ty())), B.getInt64(8)));
  for (const Area &A : Reader)
    if (!A.Apart)
      Ok = B.CreateAnd(Ok, emitApart(B, In, B.getInt64(Window), M.pointer(A.Low), B.getInt64(A.Size)));

  BasicBlock *Fast = BasicBlock::Create(F.getContext(), "evis.refill", &F, P.Rest);
  B.CreateCondBr(Ok, Fast, P.Rest);
  Old->eraseFromParent();
  B.SetInsertPoint(Fast);
  Value *Was = T.Cell ? static_cast<Value *>(B.CreateAlignedLoad(B.getInt64Ty(), M.pointer(*T.place(T.Cell->getPointerOperand())), T.Cell->getAlign())) : M.value(T.Old);
  const Refilled R = refill(B, T.Shape, In, Was, N, Target, Skew);
  // What V is at the end of the last turn. The counters of that turn have moved as often as there were turns in front of it.
  auto Behind = [&](Value *V) -> Value * {
    if (V == T.New)
      return R.Buf;
    if (S.L.isLoopInvariant(V))
      return V;
    if (!T.known(V))
      report_fatal_error("evis: a value behind a bit buffer that `results` has not seen");
    const Lin X = *T.linear(V);
    return M.moved(X, *stepOf(X, T.Moves, S.L), R.Before, V->getType());
  };
  for (const Put &X : T.Puts)
    B.CreateAlignedStore(Behind(X.I->getValueOperand()), M.pointer(X.To), X.I->getAlign());
  for (PHINode &X : T.Out->phis())
    X.addIncoming(Behind(X.getIncomingValueForBlock(T.From)), Fast);
  B.CreateBr(T.Out);
  return true;
}

void emitBitbufKernels(Module &M) {
  for (Form F : kForms) {
    const std::string &Digest = digestOf(F);
    for (bool Cell : variants(F))
      kernelFunction(M, F, Cell, Twine("evis_seq_bitbuf_") + nameOf(F) + (Cell ? "_cell_" : "_plain_") + Digest.substr(0, 16))->addFnAttr("evis-kernel", Digest);
  }
}

} // namespace detail
} // namespace evis::seq
