// evis_vec_lower.cpp - Engine A: a turn that evis_vec_walker.cpp has read as code, W turns at once, in the five phases that evis_vec_ir.h lists.
//
//   evis.count   Count    how many turns all guards allow that no data has a part in, less those that a turn looks ahead, less one: the last one always stays with
//                         the loop. Too few, and the loop stays as it is
//   evis.apart            is what is written apart from everything else?
//   evis.fast    Ask      loads that every turn does in any case, W turns of them, unless they reach into a page that the first of these turns does not touch
//   evis.ask              the guards about data, all at once. One that fails leads to evis.leave with everything as it was when the block began
//   evis.act     Compute  all other loads and values
//                Commit   stores. What only some turns write goes to the cursor, side by side
//                Fold     sums, cursors, and the next block
//   evis.leave            nothing was done in this block. The loop goes on at turn K
//   evis.end              the state after so many turns, as the loop would have left it
//
// FOUR RULES that tools/test_evis_vec_walker.py looks for in the code: nothing is stored and nothing but the loads of Ask is loaded in front of the branch behind Ask; evis.leave
// gets the values that the block began with; every load has one user, its `freeze` (tables of this file aside); the number of turns is at most 2^56, 2^50 with long steps.
//
// LOADS OF ASK are assembly. LLVM IR has no load that may go beyond the end of an object, and LLVM must neither move them in front of the stores of the block before nor take
// something from behind the branch for them. They come as they are, and are used again behind the branch: asking memory twice could give two answers for bytes that were never written.
//
// WHETHER IT PAYS (`Backoff`). A block that puts side by side what it keeps costs the same whatever it keeps. The loop is slow where the processor guesses wrong, and fast where nearly
// every turn, or nearly none, keeps something. So each block earns what the rarer of the two outcomes says and pays a fixed price. The same account pays for coming back
// from the loop to the test, which may be in vain. With less than nothing on it the program goes on in the loop as it was. This is about time only: every block may be the last.
#include "evis_vec_ir.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/VectorUtils.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsX86.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include "llvm/Transforms/Utils/SSAUpdater.h"
#include "llvm/Transforms/Utils/ValueMapper.h"

#include <functional>
#include <numeric>

using namespace llvm;

namespace evis::vec::ir {

// -- shared: the same text stands in evis_vec_walker.cpp and evis_vec_lower.cpp, and tools/test_evis_vec_walker.py compares the two -------------

// A TurnPlan and what a block needs besides. Formulas belong to the `Terms` that the turn was read with.
struct WholeTurn : TurnPlan {
  struct Slot { // a phi of the header, or some bytes at a fixed address that a turn reads before it writes them
    PHINode *P = nullptr;
    N At = nullptr;
    unsigned Bytes = 0;
    N Symbol = nullptr, First = nullptr; // before it is explained; its value in front of the loop
    N Form = nullptr, Now = nullptr;     // at the beginning of turn t, and at its end. A cursor and a sum stay symbols
    int Cursor = -1, Fold = -1;          // which one of these it is
  };
  struct Cell { // bytes at a fixed address that turns write, with what they hold afterwards
    N Root;
    int64_t Off;
    N Val;
    int Mask; // -1: every turn writes them. Else those of Masks[Mask], and Val is about Kept(Mask), how many of them there were
  };
  struct Block { // bytes that do not move
    N Root;
    int64_t Lo, Hi;
    bool Written;
  };
  struct Look { // one entry of a table: `Bytes` at Root + Scale * Index, where data says what the index is. Only turns that take place look there
    N Load, Root;
    int64_t Scale;
    N Index;
    unsigned Bytes;
    N Bound; // the index is less than this number, which does not change; or null
  };
  struct Pair {
    unsigned A, B; // areas: streams, then blocks, then scratch
    bool Ask;      // when the program runs. Else the compiler knows that they are apart
  };
  SmallVector<Slot, 16> Slots;
  SmallVector<Cell, 8> Kept;
  SmallVector<Guard, 8> Once, Count, Stop;
  SmallVector<Fence, 4> Fences;    // fixed addresses that may only be read in front of the loop if something holds
  SmallVector<Block, 4> Blocks, Scratch; // Scratch: stack slots that live no longer than a turn
  SmallVector<Look, 4> Looks;
  SmallVector<Pair, 16> Apart, Beside, Inside; // Beside: A is one of Looks. Inside: a filter in place, B is where it writes. It has to begin at A or before
  SmallVector<N, 2> Masks;             // of the cursors, each one once
  SmallVector<int, 6> MaskOf;          // stream -> which of Masks moves it, or -1: the turn does
  SmallVector<unsigned, 2> SlotOf, MaskOfCursor; // cursor -> slot, and which of Masks
  DenseMap<N, std::pair<unsigned, int64_t>> Where; // load -> stream and offset
  SmallSetVector<N, 8> First;                      // the loads of the phase Ask
  SmallVector<unsigned, 4> Sizes;                  // bits of everything that the loop reads in one piece
  SmallVector<BasicBlock *, 4> Rejoin;             // cold blocks that come back into the loop
  DenseMap<N, unsigned> Listed;                    // the numbers of the formulas in Text
  SmallVector<N, 64> Order;
  SmallVector<std::pair<Value *, N>, 8> Outer;     // values from outside that the loop uses, and what they are in terms of the symbols
  bool Rooms = false; // a cursor says how many turns there are: when they are over there may be room for more
  bool Again = false; // the first values are symbols, so the program may come back to the fast loop
  unsigned Executed = 0, Avoided = 0;
  bool Usual = false; // data may also end the turns in a way that is no error

  static N kept(Terms &T, int Mask) { return T.make(Op::Kept, 64, {}, APInt(32, uint64_t(Mask))); }
  // Is there one place behind a turn from which the program can go back to the test?
  static bool canReturn(const Loop &L) {
    const BasicBlock *Latch = L.getLoopLatch();
    return Latch && !isa<InvokeInst>(Latch->getTerminator()) && count(successors(Latch), L.getHeader()) == 1;
  }
};
constexpr int64_t kLongestStep = 4096;

std::unique_ptr<WholeTurn> readTurn(Terms &T, LoopSite &S); // evis_vec_walker.cpp. Null: S.Why
bool lowerWhole(LoopSite &S, const LoweringEntry &E, Terms &T, const WholeTurn &P); // evis_vec_lower.cpp, like the next ones
json::Value sampleBlock(Module &K, const Function &Like, Terms &T, const WholeTurn &P, unsigned W, const std::string &Name); // an object, or a string: why not
json::Value sampleEntrance(Module &K, Terms &T, const WholeTurn &P, unsigned W, const std::string &Name);
json::Value samplePaging(Module &K, const WholeTurn &P, unsigned W, const std::string &Name); // null if no block looks at a page before it knows
json::Value sampleFold(Module &K, const Function &Like, const WholeTurn &P, unsigned W, const std::string &Name); // null if there are no sums
json::Value sampleUnits(Module &K, const Function &Like, const WholeTurn &P, unsigned W);
json::Value sampleDone(Module &K, Terms &T, const WholeTurn &P, const std::string &Name);
bool processorFits(const TargetFeatures &Has, const WholeTurn &P);

// -- shared: the end --------------------------------------------------------------------------------------------------------------------------

namespace {

Value *bytesAt(IR &B, Value *P, Value *Off) { return B.CreateGEP(B.getInt8Ty(), P, Off); }
Value *bytesAt(IR &B, Value *P, int64_t Off) { return Off ? bytesAt(B, P, B.getInt64(uint64_t(Off))) : P; }

// -- what a filter keeps, side by side: the pieces of evis_vec_dynout.cpp, which are proved there for all 256 masks -------------------

// A table that every function of a module shares, also with evis_vec_dynout.cpp.
GlobalVariable *table(Module &M, StringRef Name, Constant *C) {
  if (GlobalVariable *G = M.getGlobalVariable(Name, /*AllowInternal=*/true))
    return G;
  auto *G = new GlobalVariable(M, C->getType(), /*isConstant=*/true, GlobalValue::PrivateLinkage, C, Name);
  G->setUnnamedAddr(GlobalValue::UnnamedAddr::Global);
  G->setAlignment(Align(64));
  return G;
}

// 256 rows of 8 elements: row m names the elements that m keeps, from the lowest bit on. For elements of 1 and 2 bytes the rows are operands of vpshufb, with zeros
// (0x80) behind the last one that is kept, for 4 bytes of vpermd. 2, 4 and 8 KiB, so that a table fits into the first cache.
GlobalVariable *rows(Module &M, unsigned E) {
  LLVMContext &C = M.getContext();
  SmallVector<uint8_t, 0> Bytes;
  SmallVector<uint32_t, 0> Dwords;
  for (unsigned Mask = 0; Mask < 256; ++Mask) {
    unsigned Kept = 0;
    for (unsigned I = 0; I < 8; ++I)
      if (Mask >> I & 1) {
        for (unsigned J = 0; J < E && E < 4; ++J)
          Bytes.push_back(uint8_t(I * E + J));
        if (E == 4)
          Dwords.push_back(I);
        ++Kept;
      }
    if (E == 4)
      Dwords.append(8 - Kept, 0);
    else
      Bytes.append((8 - Kept) * E, 0x80);
  }
  return table(M, ("evis.compact." + Twine(E)).str(), E == 4 ? ConstantDataArray::get(C, Dwords) : ConstantDataArray::get(C, Bytes));
}

// Eight elements of anything and then the numbers from 0 on. A row that begins at element n moves the first n elements of a vector of eight to its end.
GlobalVariable *stairs(Module &M, unsigned E) {
  LLVMContext &C = M.getContext();
  if (E == 4)
    return table(M, "evis.stairs.4", ConstantDataArray::get(C, ArrayRef<uint32_t>{0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7}));
  SmallVector<uint8_t, 32> Bytes(16, 0x80);
  for (unsigned I = 0; I < 16; ++I)
    Bytes.push_back(uint8_t(I));
  return table(M, "evis.stairs.1", ConstantDataArray::get(C, Bytes));
}

Value *shuffled(IR &B, unsigned E, Value *V, Value *Row) {
  return E == 4 ? B.CreateIntrinsic(Intrinsic::x86_avx2_permd, {V, Row}) : B.CreateIntrinsic(Intrinsic::x86_ssse3_pshuf_b_128, {V, Row});
}

// Where stores go that must have no effect: 16 bytes of the stack. LLVM would see that nobody reads them, and make a branch around each store that may go there,
// so the address passes through an empty piece of assembly.
Value *aside(IR &B) {
  IR Entry(&*B.GetInsertBlock()->getParent()->getEntryBlock().getFirstNonPHIOrDbgOrAlloca());
  AllocaInst *A = Entry.CreateAlloca(FixedVectorType::get(B.getInt8Ty(), 16), nullptr, "evis.aside");
  A->setAlignment(Align(16));
  return B.CreateCall(InlineAsm::get(FunctionType::get(B.getPtrTy(), {B.getPtrTy()}, false), "", "=r,0", /*hasSideEffects=*/false), {A});
}

// The first Count elements of V go to To, and no other byte there is written. Count <= 8. V has 16 bytes for E = 1 and 2, and 32 for E = 4. Always four stores, and
// no branch, which would be mispredicted all the time: four elements from the front and the last four, if there are four; two from the front, if
// there are two; the last one, if there is one. A store that is not wanted goes to Aside, 16 bytes of the stack.
void exactWrite(IR &B, Value *V, Value *Count, unsigned E, Value *To, Value *Aside) {
  Module &M = *B.GetInsertBlock()->getModule();
  Type *I8 = B.getInt8Ty(), *I64 = B.getInt64Ty();
  auto Part = [&](Value *X, unsigned N, unsigned At) -> Value * { // N elements of the eight in X, from element At on
    if (N * E == 16)
      return B.CreateShuffleVector(X, {int(At), int(At + 1), int(At + 2), int(At + 3)});
    Type *Ty = B.getIntNTy(8 * E * N);
    if (X->getType() == I64)
      return B.CreateTrunc(B.CreateLShr(X, uint64_t(8 * E * At)), Ty);
    const unsigned All = unsigned(X->getType()->getPrimitiveSizeInBits());
    return B.CreateExtractElement(B.CreateBitCast(X, FixedVectorType::get(Ty, All / (8 * E * N))), uint64_t(At / N));
  };
  Value *Size = B.CreateMul(Count, B.getInt64(E)), *Back; // the last `Count` elements of Back are the first ones of V
  if (E == 1) {
    V = Part(B.CreateBitCast(V, FixedVectorType::get(I64, 2)), 8, 0); // eight bytes hold all there is
    Back = B.CreateShl(V, B.CreateAnd(B.CreateNeg(B.CreateShl(Count, uint64_t(3))), B.getInt64(63)));
  } else {
    Type *Ty = E == 4 ? FixedVectorType::get(B.getInt32Ty(), 8) : FixedVectorType::get(I8, 16);
    Back = shuffled(B, E, V, B.CreateAlignedLoad(Ty, bytesAt(B, stairs(M, E), Size), Align(1)));
  }
  auto If = [&](unsigned Least, Value *At) {
    Value *P = B.CreateSelect(B.CreateICmpUGE(Count, B.getInt64(Least)), At, Aside);
    if (auto *I = dyn_cast<SelectInst>(P)) // so that LLVM does not make a branch of it
      I->setMetadata(LLVMContext::MD_unpredictable, MDNode::get(B.getContext(), {}));
    return P;
  };
  auto Behind = [&](unsigned N) { return bytesAt(B, To, B.CreateSub(Size, B.getInt64(N * E))); };
  B.CreateAlignedStore(Part(V, 4, 0), If(4, To), Align(1));
  B.CreateAlignedStore(Part(Back, 4, 4), If(4, Behind(4)), Align(1));
  B.CreateAlignedStore(Part(V, 2, 0), If(2, To), Align(1));
  B.CreateAlignedStore(Part(Back, 1, 7), If(1, Behind(1)), Align(1));
}

// Eight elements of V, number Half of its halves: the ones that the 8 bits of Mine (64 bits, the others are 0) keep go to To, side by side. Returns how many.
Value *compactEight(IR &B, Value *V, Value *Mine, unsigned E, unsigned Half, Value *To, Value *Aside) {
  Module &M = *B.GetInsertBlock()->getModule();
  Value *Count = B.CreateUnaryIntrinsic(Intrinsic::ctpop, Mine);
  Value *Row = bytesAt(B, rows(M, E), B.CreateShl(Mine, uint64_t(E == 1 ? 3 : E == 2 ? 4 : 5)));
  auto *Sixteen = FixedVectorType::get(B.getInt8Ty(), 16);
  if (cast<FixedVectorType>(V->getType())->getNumElements() > 8) {
    SmallVector<int, 8> Lanes(8);
    std::iota(Lanes.begin(), Lanes.end(), int(8 * Half));
    V = B.CreateShuffleVector(V, Lanes);
  }
  if (E == 4)
    V = shuffled(B, E, V, B.CreateAlignedLoad(FixedVectorType::get(B.getInt32Ty(), 8), Row, Align(32)));
  else if (E == 2)
    V = shuffled(B, E, B.CreateBitCast(V, Sixteen), B.CreateAlignedLoad(Sixteen, Row, Align(16)));
  else {
    SmallVector<int, 16> Wide;
    for (int I = 0; I < 16; ++I)
      Wide.push_back(I < 8 ? I : -1);
    V = shuffled(B, E, B.CreateShuffleVector(V, Wide), B.CreateShuffleVector(B.CreateAlignedLoad(FixedVectorType::get(B.getInt8Ty(), 8), Row, Align(8)), Wide));
  }
  exactWrite(B, V, Count, E, To, Aside);
  return Count;
}

// -- sums ---------------------------------------------------------------------------------------------------------------------------------

APInt neutral(ReduceOp K, unsigned W) { return K == ReduceOp::FAddReassoc ? APInt::getSignMask(W) : identity(K, W); } // -0.0 changes nothing, and 0.0 does
Type *realsLike(IR &B, Type *Ty) {
  Type *One = Ty->getScalarSizeInBits() == 32 ? B.getFloatTy() : B.getDoubleTy();
  return Ty->isVectorTy() ? FixedVectorType::get(One, cast<FixedVectorType>(Ty)->getNumElements()) : One;
}
Value *anyOrder(Value *V) { // the program allows it, or there would be no such sum
  if (auto *I = dyn_cast<Instruction>(V))
    I->setHasAllowReassoc(true);
  return V;
}
// Numbers and vectors of numbers, floating-point ones as their bits.
Value *combine(IR &B, ReduceOp K, Value *X, Value *Y) {
  if (K != ReduceOp::FAddReassoc)
    return emitScalarOp(B, K, X, Y);
  Type *Ty = realsLike(B, X->getType());
  return B.CreateBitCast(anyOrder(B.CreateFAdd(B.CreateBitCast(X, Ty), B.CreateBitCast(Y, Ty))), X->getType());
}
Value *foldAll(IR &B, ReduceOp K, Value *Lanes, Value *Init) {
  if (K != ReduceOp::FAddReassoc)
    return emitFold(B, K, Lanes, Init);
  return B.CreateBitCast(anyOrder(B.CreateFAddReduce(B.CreateBitCast(Init, realsLike(B, Init->getType())), B.CreateBitCast(Lanes, realsLike(B, Lanes->getType())))), Init->getType());
}

// Sums in the order of the loop: Acc = ((Acc op lane 0) op lane 1) .. , each step as the program does it. `llvm.vector.reduce.fadd` without a flag says just that, and Reassociate does not
// change the places of its two numbers, as it does with `fadd`: of two NaNs the processor hands on the first one. The code generator may still change them, here as in the loop of the
// program. A sample in which it did is not proved.
struct OrderedSum {
  ReduceOp K;
  Value *Acc, *Lanes, *Mask; // Mask, or null: a turn that does not count leaves Acc as it is

  bool whole() const { return K != FSubOrdered && !Mask; } // one instruction of LLVM does all lanes
  Value *steps(IR &B, Value *Of) const { return K == FMulOrdered ? B.CreateFMulReduce(Acc, Of) : B.CreateFAddReduce(Acc, Of); }
  void step(IR &B, unsigned I) {
    Value *Next = K == FSubOrdered ? B.CreateFSub(Acc, B.CreateExtractElement(Lanes, I)) : steps(B, B.CreateShuffleVector(Lanes, ArrayRef<int>{int(I)}));
    if (Mask) { // Chosen in a vector register: between two numbers LLVM makes a jump. To add -0.0 in such a turn would be cheaper, but makes a quiet NaN of a signaling one
      const unsigned Size = Acc->getType()->getPrimitiveSizeInBits(), Many = 128 / Size; // of one register
      SmallVector<int, 4> Mine(Many, PoisonMaskElem);
      Mine[0] = int(I);
      auto InFront = [&](Value *X) { return B.CreateInsertElement(PoisonValue::get(FixedVectorType::get(Acc->getType(), Many)), X, uint64_t(0)); };
      Next = B.CreateExtractElement(B.CreateIntrinsic(Size == 32 ? Intrinsic::x86_sse41_blendvps : Intrinsic::x86_sse41_blendvpd, ArrayRef<Type *>(), {InFront(Acc), InFront(Next), B.CreateShuffleVector(Mask, Mine)}), uint64_t(0));
    }
    Acc = Next;
  }
};

// All sums of a block that keep their order. Several of them go lane by lane, so that a lane which more than one needs is not kept in a register until the last sum gets there.
void inOrder(IR &B, MutableArrayRef<OrderedSum> Sums, unsigned W) {
  for (OrderedSum &X : Sums) {
    X.Lanes = B.CreateBitCast(X.Lanes, realsLike(B, X.Lanes->getType()));
    if (X.Mask)
      X.Mask = B.CreateBitCast(B.CreateSExt(X.Mask, vec(B, W, X.Acc->getType()->getPrimitiveSizeInBits())), X.Lanes->getType());
  }
  if (Sums.size() == 1 && Sums[0].whole()) {
    Sums[0].Acc = Sums[0].steps(B, Sums[0].Lanes);
    return;
  }
  for (unsigned I = 0; I < W; ++I)
    for (OrderedSum &X : Sums)
      X.step(B, I);
}

// -- a block --------------------------------------------------------------------------------------------------------------------------------

struct Carry { // from block to block: the sums, W lanes of each or, with `StrictOrder`, one number, and for each of the masks how many turns have kept something
  SmallVector<Value *, 4> Acc;
  SmallVector<Value *, 2> Kept;
};

// Why there is no block of W turns, or null.
const char *refusal(const WholeTurn &P, unsigned W) {
  if (!P.Masks.empty() && W < 8)
    return "a filter with fewer than eight lanes";
  for (const StorePlan &X : P.SideEffects)
    if (X.Cursor >= 0 && X.Val->W != 8 && X.Val->W != 16 && X.Val->W != 32)
      return "a filter of elements of another size than 1, 2 or 4 bytes";
  unsigned Ordered = 0;
  for (const ReductionPlan &X : P.Folds) {
    if (X.Width != 8 && X.Width != 16 && X.Width != 32 && X.Width != 64)
      return "a sum of an odd width";
    if (X.Width * W > 1024)
      return "a sum that is too wide for so many lanes";
    if (X.StrictOrder) // the steps in order take as long for any number of lanes
      Ordered = std::max(Ordered, X.Width * W);
  }
  if (Ordered && Ordered < 256)
    return "a sum in the order of the loop, and lanes that do not fill a register";
  if (Ordered > 512)
    return "a sum in the order of the loop, which gains nothing from so many lanes";
  for (const StreamPlan &X : P.Streams)
    if (X.Page) {
      PageBounds Block = *X.Page;
      Block.High += int64_t(W - 1) * X.Stride;
      if (!Block.safe())
        return "a block that looks too far ahead";
    }
  return nullptr;
}

// `ask`, then a branch, then `act`. `Setup` stands in front of the fast loop, `B` in it.
struct Lanes {
  IR &Setup, &B;
  Terms &T;
  const WholeTurn &P;
  unsigned W;
  using ByNode = std::function<Value *(N)>;
  using ByNumber = std::function<Value *(unsigned)>;
  ByNode Fixed;           // a number that does not change, made in front of the loop
  ByNumber Stream, Table; // the address of byte 0 of a stream at the first of these turns, or where a cursor has begun; that of one of `Looks` for index 0
  Value *Time;            // the first of these turns
  Value *Aside = nullptr; // see `exactWrite`
  Value *Vals = nullptr, *Words = nullptr; // only in `sampleBlock`: where the elements for the cursors go, all of them, and the bits that say which ones are kept
  bool Acting = false;    // the phase Ask is over
  std::string Why;
  DenseMap<N, Value *> Memo;
  DenseMap<unsigned, Value *> Peeked; // all bytes of a stream, where guards look at pieces of elements

  Lanes(IR &Setup, IR &B, Terms &T, const WholeTurn &P, unsigned W, ByNode Fixed, ByNumber Stream, ByNumber Table, Value *Time)
      : Setup(Setup), B(B), T(T), P(P), W(W), Fixed(std::move(Fixed)), Stream(std::move(Stream)), Table(std::move(Table)), Time(Time) {}

  Value *no(const Twine &X) {
    if (Why.empty())
      Why = X.str();
    return nullptr;
  }

  // Bytes that may lie behind the end of an object, though never in a page without any byte that the loop reads. That it reads memory is not enough: only what has an
  // effect stays behind every store and test that it stands behind.
  Value *peek(Value *At, unsigned Size) {
    if (Size > 32) {
      SmallVector<Value *, 8> Parts;
      for (unsigned I = 0; I < Size; I += 32)
        Parts.push_back(peek(bytesAt(B, At, I), 32));
      return concatenateVectors(B, Parts);
    }
    const char *Text = Size == 32 ? "vmovdqu $0, ymmword ptr $1" : Size == 16 ? "vmovdqu $0, xmmword ptr $1" : Size == 8 ? "vmovq $0, qword ptr $1" : "vmovd $0, dword ptr $1";
    Type *Result = vec(B, std::max(Size, 16u), 8), *Read = vec(B, Size, 8);
    auto *Ty = FunctionType::get(Result, {B.getPtrTy()}, false);
    CallInst *C = B.CreateCall(Ty, InlineAsm::get(Ty, Text, "=x,*m,~{memory},~{dirflag},~{fpsr},~{flags}", /*hasSideEffects=*/true, false, InlineAsm::AD_Intel), {At});
    C->addParamAttr(0, Attribute::get(B.getContext(), Attribute::ElementType, Read));
    C->setDoesNotThrow();
    C->addFnAttr(Attribute::WillReturn);
    Value *V = B.CreateFreeze(C); // LLVM promises nothing about what assembly returns
    return Size >= 16 ? V : B.CreateShuffleVector(V, to_vector(seq<int>(0, Size)));
  }
  // Does the program read this number in one piece? If not, a part of it may be poison, and in a larger number that would spoil the bytes beside it.
  bool whole(N X) const {
    return X->W == 8 || all_of(P.Sizes, [&](unsigned Size) { return Size >= X->W; });
  }
  // A number of a turn that takes place, as the program loads it. Bytes that were never written may be another number each time LLVM looks at the load, or
  // poison, and the proofs take what is loaded for one number. So every load is frozen, also one that is used once: the instructions are the same.
  Value *number(N X, Value *At) {
    if (whole(X))
      return B.CreateFreeze(B.CreateAlignedLoad(B.getIntNTy(X->W), At, Align(1)));
    return B.CreateBitCast(B.CreateFreeze(B.CreateAlignedLoad(vec(B, X->W / 8, 8), At, Align(1))), B.getIntNTy(X->W));
  }
  // The same number of each turn.
  Value *load(N X) {
    if (X->A[0]->Data) {
      if (!Acting)
        return no("a table in the phase Ask");
      const auto *It = find_if(P.Looks, [&](const WholeTurn::Look &Y) { return Y.Load == X; });
      Value *Index = get(It->Index), *V = PoisonValue::get(vec(B, W, X->W));
      if (!Index)
        return nullptr;
      for (unsigned Lane = 0; Lane < W; ++Lane) {
        Value *Far = B.CreateZExtOrTrunc(B.CreateExtractElement(Index, Lane), B.getInt64Ty());
        if (It->Scale != 1)
          Far = B.CreateMul(Far, B.getInt64(uint64_t(It->Scale)));
        V = B.CreateInsertElement(V, number(X, bytesAt(B, Table(unsigned(It - P.Looks.begin())), Far)), Lane);
      }
      return V;
    }
    const auto [I, Off] = P.Where.lookup(X);
    const int64_t Step = P.Streams[I].Stride, Size = X->W / 8;
    if (P.First.contains(X) && !Acting) { // `Reader::phases`: whole elements, or pieces of one that leave nothing out
      if (Size == Step)
        return B.CreateBitCast(peek(bytesAt(B, Stream(I), Off), W * unsigned(Size)), vec(B, W, X->W));
      const int64_t Low = P.Streams[I].Page->Low;
      Value *&All = Peeked[I];
      if (!All)
        All = peek(bytesAt(B, Stream(I), Low), W * unsigned(Step));
      SmallVector<int, 64> Bytes;
      for (unsigned Lane = 0; Lane < W; ++Lane)
        for (int64_t J = 0; J < Size; ++J)
          Bytes.push_back(int(int64_t(Lane) * Step + Off - Low + J));
      return B.CreateBitCast(B.CreateShuffleVector(All, Bytes), vec(B, W, X->W));
    }
    if (!Acting)
      return no("a load of the phase Compute in the phase Ask");
    if (std::abs(Step) == Size) {
      Value *V = B.CreateAlignedLoad(vec(B, W * unsigned(Size), 8), bytesAt(B, Stream(I), Step > 0 ? Off : Off + (W - 1) * Step), Align(1));
      V = B.CreateBitCast(B.CreateFreeze(V), vec(B, W, X->W));
      return Step > 0 ? V : B.CreateVectorReverse(V);
    }
    Value *V = PoisonValue::get(vec(B, W, X->W));
    for (unsigned Lane = 0; Lane < W; ++Lane)
      V = B.CreateInsertElement(V, number(X, bytesAt(B, Stream(I), Off + int64_t(Lane) * Step)), Lane);
    return V;
  }

  // A piece of a number that no lane fits is kept in the next larger lane, with zeros on top.
  static unsigned lane(unsigned W) { return W == 1 ? 1 : std::max(8u, unsigned(PowerOf2Ceil(W))); }
  static bool odd(N X) { return lane(X->W) != X->W; }
  Value *piece(N X) {
    const unsigned R = lane(X->W);
    auto Num = [&](const APInt &C) { return ConstantInt::get(vec(B, W, C.getBitWidth()), C); };
    auto To = [&](Value *V, unsigned Size) { return B.CreateZExtOrTrunc(V, vec(B, W, Size)); };
    auto Cut = [&](Value *V) { return odd(X) ? B.CreateAnd(V, Num(APInt::getLowBitsSet(R, X->W))) : V; };
    SmallVector<Value *, 8> A;
    for (N Y : X->A) {
      A.push_back(get(Y));
      if (!A.back())
        return nullptr;
    }
    switch (X->K) {
    case Op::And: return B.CreateAnd(A[0], A[1]);
    case Op::Or: return B.CreateOr(A[0], A[1]);
    case Op::Xor: return B.CreateXor(A[0], A[1]);
    case Op::Not: return Cut(B.CreateNot(A[0]));
    case Op::ZExt: return To(A[0], R);
    case Op::Ext: {
      const unsigned Size = lane(X->A[0]->W);
      return Cut(To(X->C[0].isZero() ? A[0] : B.CreateLShr(A[0], Num(APInt(Size, X->C[0].getZExtValue()))), R));
    }
    case Op::Concat: {
      Value *S = To(A[0], R);
      for (unsigned I = 1, At = X->A[0]->W; I < A.size(); At += X->A[I++]->W)
        S = B.CreateOr(S, B.CreateShl(To(A[I], R), Num(APInt(R, At))));
      return S;
    }
    case Op::Select: return B.CreateSelect(A[0], A[1], A[2]);
    case Op::Eq: return B.CreateICmpEQ(A[0], A[1]);
    case Op::ULt: return B.CreateICmpULT(A[0], A[1]);
    default: return no("numbers of an odd width");
    }
  }
  Value *splat(Value *V) { return Setup.CreateVectorSplat(W, V); }
  Value *get(N X) {
    if (Value *V = Memo.lookup(X))
      return V;
    Value *V = nullptr;
    if (X->isConst())
      V = ConstantInt::get(vec(B, W, lane(X->W)), X->C[0].zext(lane(X->W)));
    else if (X->fixed())
      V = splat(Setup.CreateZExt(Fixed(X), Setup.getIntNTy(lane(X->W))));
    else if (X->K == Op::Turn && !odd(X)) {
      SmallVector<Constant *, 32> C;
      for (unsigned I = 0; I < W; ++I)
        C.push_back(ConstantInt::get(B.getContext(), APInt(X->W, I, false, /*implicitTrunc=*/true)));
      V = B.CreateAdd(B.CreateVectorSplat(W, B.CreateTrunc(Time, B.getIntNTy(X->W))), ConstantVector::get(C));
    } else if (X->K == Op::Load)
      V = odd(X) ? nullptr : load(X);
    else if (odd(X) || any_of(X->A, odd)) {
      if (!(V = piece(X)))
        return nullptr;
    } else if (X->K == Op::ULt && X->A[0]->K == Op::ZExt && X->A[1]->fixed() && !odd(X->A[0]->A[0])) {
      // A small number x is less than n if x <= min(n - 1, the largest one of its size) and n is not 0. That needs no wide lanes.
      N Small = X->A[0]->A[0];
      Value *I = get(Small);
      if (!I)
        return nullptr;
      Value *End = Fixed(X->A[1]), *Most = Setup.CreateSub(End, ConstantInt::get(End->getType(), 1));
      Most = Setup.CreateTrunc(Setup.CreateBinaryIntrinsic(Intrinsic::umin, Most, ConstantInt::get(End->getType(), APInt::getLowBitsSet(X->A[1]->W, Small->W))), Setup.getIntNTy(Small->W));
      V = B.CreateAnd(B.CreateICmpULE(I, splat(Most)), splat(Setup.CreateICmpNE(End, ConstantInt::get(End->getType(), 0))));
    } else {
      for (N Y : X->A)
        if (!get(Y))
          return nullptr;
      V = Maker{B, W, T.D}(X, [&](N Y) { return get(Y); });
    }
    if (!V)
      return no("a value that has no form in lanes");
    return Memo[X] = V;
  }

  // ASK: does one of these turns leave the loop because of data? Null if there is nothing to ask, or `Why`.
  Value *ask() {
    Value *Any = nullptr;
    for (const Guard &G : P.Stop) {
      Value *V = get(G.X);
      if (!V)
        return nullptr;
      // Behind a turn that leaves there may be anything, also a shift by too much. It must not spoil what is known about the others.
      V = B.CreateFreeze(G.Is ? B.CreateNot(V) : V);
      Any = Any ? B.CreateOr(Any, V) : V;
    }
    return Any ? B.CreateICmpNE(B.CreateBitCast(Any, B.getIntNTy(W)), B.getIntN(W, 0)) : nullptr;
  }
  // Are these bits made of numbers of 32 bits and more? Then those of eight lanes are in one register.
  static bool wide(N M) { return any_of(M->A, [](N Y) { return Y->W == 1 ? wide(Y) : Y->W >= 32; }); }
  Value *bitsOf(Value *V) { return B.CreateZExt(B.CreateFreeze(B.CreateBitCast(V, B.getIntNTy(cast<FixedVectorType>(V->getType())->getNumElements()))), B.getInt64Ty()); }
  // The bits of a mask, 8 for each group of eight lanes.
  SmallVector<Value *, 4> eights(N M) {
    SmallVector<Value *, 4> R;
    Value *V = get(M), *All = !V || wide(M) ? nullptr : bitsOf(V);
    for (unsigned I = 0; V && I < W / 8; ++I)
      R.push_back(All ? B.CreateAnd(I ? B.CreateLShr(All, uint64_t(8 * I)) : All, B.getInt64(255)) : bitsOf(W == 8 ? V : B.CreateShuffleVector(V, to_vector(seq<int>(int(8 * I), int(8 * I + 8))))));
    return R;
  }
  // How many of these turns hold.
  Value *count(N M) {
    Value *V = get(M), *Sum = nullptr;
    if (V && !wide(M))
      return B.CreateUnaryIntrinsic(Intrinsic::ctpop, bitsOf(V));
    for (Value *X : eights(M)) {
      Value *Mine = B.CreateUnaryIntrinsic(Intrinsic::ctpop, X);
      Sum = Sum ? B.CreateAdd(Sum, Mine) : Mine;
    }
    return Sum;
  }
  // COMPUTE, COMMIT, FOLD, for turns that all take place. False: `Why`.
  bool act(const Carry &In, Carry &Out) {
    Acting = true;
    SmallVector<Value *, 8> Values, Each, Counts;
    SmallVector<SmallVector<Value *, 4>, 2> Bits;
    for (const StorePlan &X : P.SideEffects)
      Values.push_back(get(X.Val));
    for (unsigned M = 0; M < P.Masks.size(); ++M) {
      const bool Stores = Words || any_of(P.SideEffects, [&](const StorePlan &X) { return X.Cursor >= 0 && P.MaskOfCursor[unsigned(X.Cursor)] == M; });
      Bits.push_back(Stores ? eights(P.Masks[M]) : SmallVector<Value *, 4>{count(P.Masks[M])});
    }
    for (const ReductionPlan &X : P.Folds) {
      Value *V = get(X.Lane), *M = X.Mask ? get(X.Mask) : nullptr;
      Counts.push_back(M);
      if (V && M && !X.StrictOrder)
        V = B.CreateSelect(M, V, ConstantInt::get(V->getType(), neutral(X.Op, X.Width)));
      Each.push_back(X.Mask && !M ? nullptr : V);
    }
    if (!Why.empty() || is_contained(Values, nullptr) || any_of(Bits, [](const auto &X) { return X.empty() || !X[0]; }) || is_contained(Each, nullptr))
      return no("a value that has no form in lanes") != nullptr;

    Out.Kept.assign(P.Masks.size(), nullptr);
    int64_t Behind = 0;
    for (auto [X, V] : zip_equal(P.SideEffects, Values)) {
      const int64_t Step = P.Streams[X.Stream].Stride;
      if (X.Cursor >= 0 && Vals) { // `compactEight` is proved by itself
        B.CreateAlignedStore(V, bytesAt(B, Vals, Behind), Align(1));
        Behind += int64_t(alignTo(W * X.Val->W / 8, 32));
      } else if (X.Cursor >= 0) {
        const unsigned M = P.MaskOfCursor[unsigned(X.Cursor)];
        Value *Now = In.Kept[M];
        for (unsigned Half = 0; Half < W / 8; ++Half) {
          Value *To = bytesAt(B, bytesAt(B, Stream(X.Stream), X.Off), B.CreateMul(Now, B.getInt64(uint64_t(Step))));
          Now = B.CreateAdd(Now, compactEight(B, V, Bits[M][Half], X.Val->W / 8, Half, To, Aside));
        }
        Out.Kept[M] = Now;
      } else if (std::abs(Step) == X.Val->W / 8)
        B.CreateAlignedStore(Step > 0 ? V : B.CreateVectorReverse(V), bytesAt(B, Stream(X.Stream), Step > 0 ? X.Off : X.Off + (W - 1) * Step), Align(1));
      else
        for (unsigned Lane = 0; Lane < W; ++Lane) // what lies between may belong to another thread, so no vector is stored
          B.CreateAlignedStore(B.CreateExtractElement(V, Lane), bytesAt(B, Stream(X.Stream), X.Off + int64_t(Lane) * Step), Align(1));
    }
    for (unsigned M = 0; M < P.Masks.size(); ++M)
      if (Words) {
        Value *Word = B.getInt64(0), *Now = In.Kept[M];
        for (unsigned Half = 0; Half < W / 8; ++Half) {
          Word = B.CreateOr(Word, B.CreateShl(Bits[M][Half], uint64_t(8 * Half)));
          Now = B.CreateAdd(Now, B.CreateUnaryIntrinsic(Intrinsic::ctpop, Bits[M][Half]));
        }
        B.CreateAlignedStore(Word, bytesAt(B, Words, int64_t(8 * M)), Align(1));
        Out.Kept[M] = Now;
      } else if (!Out.Kept[M]) // nothing is stored there, but the cursor moves
        Out.Kept[M] = B.CreateAdd(In.Kept[M], Bits[M][0]);

    SmallVector<OrderedSum, 4> Sums;
    for (unsigned I = 0; I < P.Folds.size(); ++I)
      if (P.Folds[I].StrictOrder)
        Sums.push_back({P.Folds[I].Op, In.Acc[I], Each[I], Counts[I]});
    inOrder(B, Sums, W);
    const OrderedSum *Done = Sums.begin();
    for (unsigned I = 0; I < P.Folds.size(); ++I)
      Out.Acc.push_back(P.Folds[I].StrictOrder ? (Done++)->Acc : combine(B, P.Folds[I].Op, In.Acc[I], Each[I]));
    return true;
  }
};

// The page of every byte that the phase Ask looks at: for each stream the last byte that the first turn reads in any case, and the last one that the
// block reads. If these two are in one page then all bytes are in a page that the loop itself touches (`PageBounds::safe`).
struct Page {
  IR &B;
  const WholeTurn &P;
  unsigned W;
  struct Ends {
    Value *Sure, *Far;
    uint64_t Stride;
  };

  SmallVector<Ends, 4> ends(function_ref<Value *(unsigned)> Start) const { // the address of byte 0 of a stream at the first turn of the block
    SmallVector<Ends, 4> R;
    for (unsigned I = 0; I < P.Streams.size(); ++I)
      if (const auto &A = P.Streams[I].Page) {
        Value *At = Start(I);
        const int64_t Stride = P.Streams[I].Stride;
        R.push_back({B.CreateAdd(At, B.getInt64(uint64_t(A->Sure))), B.CreateAdd(At, B.getInt64(uint64_t(A->High - 1 + int64_t(W - 1) * Stride))), uint64_t(Stride)});
      }
    return R;
  }
  Value *near(ArrayRef<Ends> E) const {
    Value *Any = nullptr;
    for (const Ends &X : E) {
      Value *Y = B.CreateXor(X.Sure, X.Far);
      Any = Any ? B.CreateOr(Any, Y) : Y;
    }
    return B.CreateICmpULT(Any, B.getInt64(4096));
  }
  // So many turns earlier nothing would reach into the next page.
  Value *back(ArrayRef<Ends> E) const {
    Value *Most = B.getInt64(0);
    for (const Ends &X : E) {
      Value *Over = B.CreateLShr(B.CreateAnd(X.Far, B.getInt64(4095)), B.getInt64(Log2_64(X.Stride)));
      Value *Mine = B.CreateSelect(B.CreateICmpULT(B.CreateXor(X.Sure, X.Far), B.getInt64(4096)), B.getInt64(0), B.CreateAdd(Over, B.getInt64(1)));
      Most = B.CreateBinaryIntrinsic(Intrinsic::umax, Most, Mine);
    }
    return Most;
  }
  // Are these turns there, fewer than a block, and is all well then?
  Value *fine(ArrayRef<Ends> E, Value *Done, Value *By) const {
    SmallVector<Ends, 4> Then;
    for (const Ends &X : E) {
      Value *Back = B.CreateMul(By, B.getInt64(X.Stride));
      Then.push_back({B.CreateSub(X.Sure, Back), B.CreateSub(X.Far, Back), X.Stride});
    }
    return B.CreateAnd(B.CreateAnd(B.CreateICmpUGE(Done, By), B.CreateICmpULT(By, B.getInt64(W))), near(Then));
  }
  // So many turns later the first turn reads something of the next page in any case. At least 1.
  Value *ahead(ArrayRef<Ends> E) const {
    Value *Most = B.getInt64(1);
    for (const Ends &X : E) {
      Value *Left = B.CreateLShr(B.CreateAnd(B.CreateNot(X.Sure), B.getInt64(4095)), B.getInt64(Log2_64(X.Stride)));
      Value *Mine = B.CreateSelect(B.CreateICmpULT(B.CreateXor(X.Sure, X.Far), B.getInt64(4096)), B.getInt64(0), B.CreateAdd(Left, B.getInt64(1)));
      Most = B.CreateBinaryIntrinsic(Intrinsic::umax, Most, Mine);
    }
    return Most;
  }
};

// -- in front of the loop -----------------------------------------------------------------------------------------------------------------

// COUNT: the turns that all counting conditions allow. The clamp keeps sizes from wrapping: all steps together are less than 2^63 bytes. The last turn stays with the
// loop, and so do those before it that look at what only later ones read for certain.
Value *turnsOf(IR &B, const WholeTurn &P, Scalars &At) {
  const bool Long = any_of(P.Streams, [](const StreamPlan &X) { return std::abs(X.Stride) > 64; });
  static_assert(kLongestStep <= 1 << 12);
  Value *Turns = B.getInt64(uint64_t(1) << (Long ? 50 : 56));
  for (const Guard &G : P.Count)
    Turns = B.CreateBinaryIntrinsic(Intrinsic::umin, Turns, turnsUntil(B, At, G));
  return B.CreateBinaryIntrinsic(Intrinsic::usub_sat, Turns, B.getInt64(P.Lookahead + 1));
}
// May there be `Least` turns? One difference and one comparison for each bound of the loop, as the program has it: a loop that is too short goes on before anything is computed for a block.
// Where this says no, one of the numbers that `turnsOf` takes the smallest of is too small. Where it says yes nothing is known yet, and `turnsOf` has the last word. Null: nothing to ask.
// `Again`: the program may come back after an unusual turn, and whoever is sent away here does not. An unusual turn may make room: a `Vec` that is full gets a new place and more of it. So this is
// not asked about memory, a cursor, or a number that only such turns change. It is about time and nothing else: the loop is right without a block.
Value *longEnough(IR &B, const WholeTurn &P, Scalars &At, uint64_t Least, bool Again) {
  auto Final = [&](N X) {
    SmallPtrSet<N, 16> Seen;
    for (SmallVector<N, 16> Todo{X}; !Todo.empty();) {
      N Y = Todo.pop_back_val();
      if (!Seen.insert(Y).second)
        continue;
      if (Y->K == Op::Init || Y->K == Op::Load || (Y->K == Op::Sym && any_of(P.Slots, [&](const WholeTurn::Slot &S) { return S.P && S.P == Y->V && (S.Cursor >= 0 || S.Now == S.Form); })))
        return false;
      append_range(Todo, Y->A);
    }
    return true;
  };
  Formulas &T = At.T;
  const unsigned __int128 Need = static_cast<unsigned __int128>(Least) + P.Lookahead + 1; // of what `turnsUntil` counts
  Value *Ok = nullptr;
  for (const Guard &G : P.Count) {
    if (G.Kind != Guard::Fact)
      continue; // a number that wraps around some day
    const bool Equal = G.X->K == Op::Eq;
    N X = G.X->A[0], Y = Equal ? T.num(X->W, 0) : G.X->A[1];
    if (G.X->K == Op::SLt) { // as unsigned numbers with another zero
      N Zero = T.num(APInt::getSignMask(X->W));
      X = T.add(X, Zero), Y = T.add(Y, Zero);
    }
    const auto [A, DA] = *T.moves(X);
    const auto [C, DC] = *T.moves(Y);
    const bool Up = DA.isZero() ? DC.isNegative() : !DA.isNegative(); // A comes closer to C from below
    const APInt &D = DA.isZero() ? DC : DA;
    if (D.isZero() || (!Equal && Up != G.Is))
      continue; // it runs to the end of all numbers of this width
    // Between the two there are so many steps, and behind the last one of `A < C` at least 1 is left.
    const unsigned __int128 Far = (Equal ? Need : Need - 1) * D.abs().getZExtValue() + (!Equal && G.Is);
    N Span = Up ? T.sub(C, A) : T.sub(A, C);
    if (Span->isConst() || Far >> X->W || (Again && !Final(Span)))
      continue;
    Value *Is = B.CreateICmpUGE(At(Span), ConstantInt::get(B.getContext(), APInt(X->W, uint64_t(Far))));
    Ok = Ok ? B.CreateAnd(Ok, Is) : Is;
  }
  return Ok;
}
// Is it worth it to clear the upper halves of the ymm registers as soon as the vectors are done? Without that LLVM does it in front of every call and return that this loop can get to, also for a
// program that never came to a block. Nobody can see here whether a block fills them: LLVM takes ymm registers for vectors of 64 bits, too, vpmovzxbw for one.
// Around a loop without calls there is only the return, and constants of a block that LLVM has moved out there would have to be loaded again each time.
bool clearsEarly(const Loop &L) {
  const Loop *Out = L.getOutermostLoop();
  return Out == &L || any_of(Out->blocks(), [&](const BasicBlock *X) { return !L.contains(X) && any_of(*X, [](const Instruction &I) { return isa<CallBase>(I) && !isa<IntrinsicInst>(I); }); });
}
constexpr int64_t kMostEntries = int64_t(1) << 40; // of a table whose place is asked for

// Everything that has to be true once, for `Turns` >= 1 turns. A cursor moves by one element per turn at most, so its area is that of a stream.
Value *conditions(IR &B, const WholeTurn &P, Scalars &At, Value *Turns) {
  Value *Ok = B.getTrue();
  for (const Guard &G : P.Once) {
    Value *V = At(G.X);
    Ok = B.CreateAnd(Ok, G.Is ? V : B.CreateNot(V));
  }
  // The bytes of each area that these turns touch.
  SmallVector<std::pair<Value *, Value *>, 12> Areas;
  Value *Before = B.CreateSub(Turns, B.getInt64(1));
  for (const StreamPlan &X : P.Streams) {
    Value *Far = B.CreateMul(Before, B.getInt64(uint64_t(std::abs(X.Stride)))), *From = B.CreateAdd(At(X.Root), B.getInt64(uint64_t(X.Lo)));
    Areas.push_back({X.Stride > 0 ? From : B.CreateSub(From, Far), B.CreateAdd(Far, B.getInt64(uint64_t(X.Hi - X.Lo)))});
  }
  for (const auto *List : {&P.Blocks, &P.Scratch})
    for (const auto &X : *List)
      Areas.push_back({B.CreateAdd(At(X.Root), B.getInt64(uint64_t(X.Lo))), B.getInt64(uint64_t(X.Hi - X.Lo))});
  auto Clear = [&](const WholeTurn::Pair &X) { return emitApart(B, Areas[X.A].first, Areas[X.A].second, Areas[X.B].first, Areas[X.B].second); };
  for (const auto &X : P.Apart)
    if (X.Ask)
      Ok = B.CreateAnd(Ok, Clear(X));
  // A filter that writes into what it reads: turn t has written less than its step times t bytes, exactly, and what it reads lies behind them if the output does not begin behind the input.
  for (const auto &X : P.Inside)
    Ok = B.CreateAnd(Ok, B.CreateOr(Clear(X), B.CreateICmpULE(B.CreateSub(Areas[X.A].first, Areas[X.B].first), B.getInt64(uint64_t(1) << 62))));
  for (const auto &X : P.Beside)
    if (X.Ask) {
      const auto &Y = P.Looks[X.A];
      Value *Count = B.CreateZExt(At(Y.Bound), B.getInt64Ty());
      Ok = B.CreateAnd(Ok, B.CreateICmpULE(Count, B.getInt64(uint64_t(kMostEntries))));
      Ok = B.CreateAnd(Ok, emitApart(B, At(Y.Root), B.CreateAdd(B.CreateMul(Count, B.getInt64(uint64_t(Y.Scale))), B.getInt64(Y.Bytes)), Areas[X.B].first, Areas[X.B].second));
    }
  return Ok;
}

} // namespace

bool processorFits(const TargetFeatures &Has, const WholeTurn &P) { return Has.has(P.Masks.empty() ? Feat_AVX2 : Feat_AVX2 | Feat_POPCNT); }

// -- blocks in functions of their own, to be compiled and proved ----------------------------------------------------------------------------
//
// tools/pare_opt_x86_ext/walker_proofs.py proves all of them, and says the same about their arguments as this:
//
//   i32 pare_walker_<x>_<W>(ptr, ..)               a block. "args" names the pointers, each of them there only if there is something behind it:
//       numbers                                    what does not change and the number of the first turn (-1 in "numbers"), 8 bytes each
//       acc_in, acc_out                            the sums, W lanes of each, every one from a multiple of 32 bytes on
//       kept_in, kept_out                          8 bytes for each different mask, in the order of the cursors: how many turns have kept something since the fast loop began
//       vals, masks                                for each store at a cursor all W elements, from a multiple of 32 bytes on; for each different mask 8 bytes, one bit for each turn
//       stream<k>, table<k>                        byte 0 of stream k at the first of these turns, if no cursor writes there; index 0 of table k
//     Returns 1 behind the phase Ask if a turn would leave because of data. Then no byte of any stream was written, and acc_out and kept_out are what came in. Else 0, behind the phase Fold.
//   void pare_walker_fold_<x>_<W>(ptr acc_in, ptr init_in, ptr scalar_out)      all lanes of each sum and its first value into one number
//   i64 pare_walker_compact_<size>_<half>_<cpu>(ptr vals, ptr out, i64 mask)    `compactEight`, for one half of `vals` and of the bits of `mask`
//   i64 pare_walker_enter_<x>_<W>, _page_<x>_<W>, _done_<x>_<W>_<phi>(ptr numbers)      these have no branches: they are read and not run
//   i64 pare_walker_done_<x>_<W>_cell<i>(ptr numbers)      the same for entry i of "kept", which goes back into memory

namespace {

Function *sample(Module &K, const Function &Like, Type *Result, ArrayRef<Type *> Types, const std::string &Name) {
  Function *F = Function::Create(FunctionType::get(Result, Types, false), GlobalValue::ExternalLinkage, Name, K);
  F->setDoesNotThrow();
  for (const char *X : {"target-cpu", "target-features"})
    if (Like.hasFnAttribute(X)) // -Ctarget-cpu=x86-64-v3 sets the first one alone
      F->addFnAttr(Like.getFnAttribute(X));
  BasicBlock::Create(K.getContext(), "", F);
  return F;
}
int64_t whole32(uint64_t Bytes) { return int64_t(alignTo(Bytes, 32)); }
Type *carried(IR &B, const ReductionPlan &X, unsigned W) { return X.StrictOrder ? realsLike(B, B.getIntNTy(X.Width)) : vec(B, W, X.Width); } // from block to block
int64_t spanOf(const ReductionPlan &X, unsigned W) { return whole32((X.StrictOrder ? 1 : W) * X.Width / 8); } // of `carried` in the memory of a sample

} // namespace

json::Value sampleBlock(Module &K, const Function &Like, Terms &T, const WholeTurn &P, unsigned W, const std::string &Name) {
  if (const char *No = refusal(P, W))
    return No;
  LLVMContext &C = K.getContext();
  SmallVector<std::string, 12> Args{"numbers"};
  if (!P.Folds.empty())
    Args.append({"acc_in", "acc_out"});
  if (!P.Masks.empty())
    Args.append({"kept_in", "kept_out"});
  if (any_of(P.SideEffects, [](const StorePlan &X) { return X.Cursor >= 0; }))
    Args.push_back("vals");
  if (!P.Masks.empty())
    Args.push_back("masks");
  const unsigned Ours = Args.size(); // the others are memory of the program
  for (unsigned I = 0; I < P.Streams.size(); ++I)
    if (P.MaskOf[I] < 0)
      Args.push_back("stream" + std::to_string(I));
  for (unsigned I = 0; I < P.Looks.size(); ++I)
    Args.push_back("table" + std::to_string(I));
  Function *F = sample(K, Like, Type::getInt32Ty(C), SmallVector<Type *, 12>(Args.size(), PointerType::get(C, 0)), Name);
  auto Arg = [&](const std::string &X) -> Value * {
    const auto *It = find(Args, X);
    return It == Args.end() ? nullptr : F->getArg(unsigned(It - Args.begin()));
  };
  if (P.Inside.empty())
    for (unsigned I = Ours; I < Args.size(); ++I)
      F->addParamAttr(I, Attribute::NoAlias); // the program has made sure of it
  BasicBlock *First = BasicBlock::Create(C, "ask", F);
  IR Setup(&F->getEntryBlock()), B(First);
  Setup.SetInsertPoint(Setup.CreateBr(First));
  SmallVector<N, 8> Numbers;
  DenseMap<N, Value *> Got;
  auto Number = [&](N X) {
    Value *&V = Got[X];
    if (!V) {
      V = Setup.CreateAlignedLoad(Setup.getIntNTy(std::max(X->W, 8u)), bytesAt(Setup, Arg("numbers"), int64_t(8 * Numbers.size())), Align(1));
      V = Setup.CreateTrunc(V, Setup.getIntNTy(X->W));
      Numbers.push_back(X);
    }
    return V;
  };
  Carry In, Out;
  SmallVector<int64_t, 4> At;
  int64_t Size = 0;
  for (const ReductionPlan &X : P.Folds) {
    At.push_back(Size);
    In.Acc.push_back(Setup.CreateAlignedLoad(carried(Setup, X, W), bytesAt(Setup, Arg("acc_in"), Size), Align(1)));
    // In the loop this number is in a register. Here LLVM would add it straight from memory, and changes the places of the two numbers for that. So somebody else has to need it too.
    if (X.StrictOrder)
      Setup.CreateAlignedStore(In.Acc.back(), bytesAt(Setup, Arg("acc_out"), Size), Align(1), /*isVolatile=*/true);
    Size += spanOf(X, W);
  }
  for (unsigned I = 0; I < P.Masks.size(); ++I)
    In.Kept.push_back(Setup.CreateAlignedLoad(Setup.getInt64Ty(), bytesAt(Setup, Arg("kept_in"), 8 * I), Align(1)));
  auto Return = [&](const Carry &Is, unsigned Code) {
    for (auto [V, To] : zip_equal(Is.Acc, At))
      B.CreateAlignedStore(V, bytesAt(B, Arg("acc_out"), To), Align(1));
    for (unsigned I = 0; I < Is.Kept.size(); ++I)
      B.CreateAlignedStore(Is.Kept[I], bytesAt(B, Arg("kept_out"), 8 * I), Align(1));
    B.CreateRet(B.getInt32(Code));
  };
  Lanes Do(Setup, B, T, P, W, Number, [&](unsigned I) { return Arg("stream" + std::to_string(I)); }, [&](unsigned I) { return Arg("table" + std::to_string(I)); }, Number(T.turn()));
  Do.Vals = Arg("vals"), Do.Words = Arg("masks");
  if (Value *Stop = Do.ask()) {
    BasicBlock *Go = BasicBlock::Create(C, "act", F), *Leave = BasicBlock::Create(C, "leave", F);
    B.CreateCondBr(Stop, Leave, Go);
    B.SetInsertPoint(Leave);
    Return(In, 1);
    B.SetInsertPoint(Go);
  }
  if (!Do.Why.empty() || !Do.act(In, Out)) {
    F->eraseFromParent();
    return Do.Why;
  }
  Return(Out, 0);
  json::Array Nums, Asks; // as in the text of the turn
  for (N X : Numbers)
    Nums.push_back(X->K == Op::Turn ? -1 : int64_t(P.Listed.lookup(X)));
  for (const StreamPlan &X : P.Streams)
    if (X.Page)
      Asks.push_back(json::Array{int64_t(X.Page->Stream), X.Page->Low, X.Page->High + int64_t(W - 1) * X.Stride});
  return json::Object{{"name", Name}, {"lanes", int64_t(W)}, {"numbers", std::move(Nums)}, {"args", json::Array(Args)}, {"asks", std::move(Asks)}};
}

// Behind the fast loop: the lanes of every sum, and what it began with, are one number. One in the order of the loop is that number already, and began with it.
json::Value sampleFold(Module &K, const Function &Like, const WholeTurn &P, unsigned W, const std::string &Name) {
  if (P.Folds.empty())
    return nullptr;
  LLVMContext &C = K.getContext();
  Type *Ptr = PointerType::get(C, 0);
  Function *F = sample(K, Like, Type::getVoidTy(C), {Ptr, Ptr, Ptr}, Name);
  F->addParamAttr(2, Attribute::NoAlias);
  IR B(&F->getEntryBlock());
  int64_t At = 0;
  for (unsigned I = 0; I < P.Folds.size(); ++I) {
    const ReductionPlan &X = P.Folds[I];
    Value *Acc = B.CreateAlignedLoad(carried(B, X, W), bytesAt(B, F->getArg(0), At), Align(1));
    if (!X.StrictOrder)
      Acc = foldAll(B, X.Op, Acc, B.CreateAlignedLoad(B.getIntNTy(X.Width), bytesAt(B, F->getArg(1), int64_t(8 * I)), Align(1)));
    B.CreateAlignedStore(Acc, bytesAt(B, F->getArg(2), int64_t(8 * I)), Align(1));
    At += spanOf(X, W);
  }
  B.CreateRetVoid();
  return Name;
}

// `compactEight` for each size of elements that a cursor writes and each eight of the turns. These do not depend on the turn, so all turns of a module share them.
json::Value sampleUnits(Module &K, const Function &Like, const WholeTurn &P, unsigned W) {
  SmallVector<unsigned, 2> Sizes;
  for (const StorePlan &X : P.SideEffects)
    if (X.Cursor >= 0 && !is_contained(Sizes, X.Val->W / 8))
      Sizes.push_back(X.Val->W / 8);
  std::string Cpu;
  for (const char *X : {"target-cpu", "target-features"})
    Cpu += Like.getFnAttribute(X).getValueAsString().str() + "\n";
  Cpu = sha256Hex(Cpu).substr(0, 8);
  json::Array R;
  for (unsigned E : Sizes)
    for (unsigned Half = 0; Half < W / 8; ++Half) {
      const std::string Name = (Twine("pare_walker_compact_") + Twine(E) + "_" + Twine(Half) + "_" + Cpu).str();
      R.push_back(Name);
      if (K.getFunction(Name))
        continue;
      Type *Ptr = PointerType::get(K.getContext(), 0), *I64 = Type::getInt64Ty(K.getContext());
      Function *F = sample(K, Like, I64, {Ptr, Ptr, I64}, Name);
      IR B(&F->getEntryBlock());
      // Volatile: this load stands for a register of the fast loop, and LLVM would take it apart.
      const unsigned Of = unsigned(PowerOf2Ceil(std::max(E == 1 ? 16u : 8u, 8 * (Half + 1))));
      Value *V = B.CreateAlignedLoad(vec(B, Of, 8 * E), F->getArg(0), Align(1), /*isVolatile=*/true);
      Value *Mine = B.CreateAnd(Half ? B.CreateLShr(F->getArg(2), uint64_t(8 * Half)) : F->getArg(2), B.getInt64(255));
      B.CreateRet(compactEight(B, V, Mine, E, Half, F->getArg(1), aside(B)));
    }
  return R;
}

// Where a cursor stands that began at First, an address or 64 bits, once so many turns have moved it.
static Value *movedOn(IR &B, Value *First, Value *Kept, int64_t Unit) {
  Value *By = B.CreateMul(Kept, B.getInt64(uint64_t(Unit)));
  return First->getType()->isPointerTy() ? bytesAt(B, First, By) : B.CreateAdd(First, By);
}

// A function without branches that returns an i64, to be read and proved. Its arguments are 8 bytes each behind one pointer.
template <class Make> static json::Value reading(Module &K, const std::string &Name, Make &&Of) {
  LLVMContext &C = K.getContext();
  Function *F = Function::Create(FunctionType::get(Type::getInt64Ty(C), {PointerType::get(C, 0)}, false), GlobalValue::ExternalLinkage, Name, K);
  IR B(BasicBlock::Create(C, "", F));
  Instruction *End = B.CreateRet(B.getInt64(0));
  B.SetInsertPoint(End);
  json::Array Nums;
  auto Number = [&](json::Value What) {
    Value *V = B.CreateAlignedLoad(B.getInt64Ty(), bytesAt(B, F->getArg(0), int64_t(8 * Nums.size())), Align(1));
    Nums.push_back(std::move(What));
    return V;
  };
  Value *R = Of(B, End, Number);
  End->eraseFromParent();
  B.SetInsertPoint(&F->getEntryBlock());
  B.CreateRet(R);
  return json::Object{{"name", Name}, {"numbers", std::move(Nums)}};
}
// How many turns the program lets the fast loop have, 0 if it does not enter it.
json::Value sampleEntrance(Module &K, Terms &T, const WholeTurn &P, unsigned W, const std::string &Name) {
  return reading(K, Name, [&](IR &B, Instruction *End, auto Number) {
    Outside None(End);
    Scalars At{B, T, None, nullptr};
    for (N X : P.Order)
      if (X->K == Op::Sym || X->K == Op::Init)
        At.Memo[X] = B.CreateTrunc(Number(int64_t(P.Listed.lookup(X))), B.getIntNTy(X->W));
    Value *Turns = turnsOf(B, P, At);
    Value *Ok = B.CreateAnd(B.CreateICmpUGE(Turns, B.getInt64(W)), conditions(B, P, At, Turns));
    return B.CreateSelect(Ok, Turns, B.getInt64(0));
  });
}
// By how many turns a block moves back, W if the program leaves the fast loop instead. Of the number of turns done (-1), and the address of byte 0 at
// the next turn for each stream that is asked. A turn that must not be done twice never moves back.
json::Value samplePaging(Module &K, const WholeTurn &P, unsigned W, const std::string &Name) {
  if (P.Stop.empty())
    return nullptr;
  return reading(K, Name, [&](IR &B, Instruction *, auto Number) {
    const Page X{B, P, W};
    Value *Done = Number(-1);
    const auto E = X.ends([&](unsigned I) { return Number(int64_t(I)); });
    if (P.Rewind == TurnPlan::None)
      return B.CreateSelect(X.near(E), B.getInt64(0), B.getInt64(W));
    Value *By = X.back(E);
    return B.CreateSelect(X.near(E), B.getInt64(0), B.CreateSelect(X.fine(E, Done, By), By, B.getInt64(W)));
  });
}
// What the program goes on with behind `Done` turns, as `lowerWhole` calculates it in evis.end: a row for each phi that is no sum, {"phi", "name", "numbers"}, and one for each number that goes
// back into memory, {"cell", ..}, its place in "kept". Among the numbers {"first": c} is what cursor c began with, {"kept": m} how many turns have kept something by mask m. What the last turn has
// loaded gets no row: behind the loop it is read again, and nothing here says that it is still the same. So nobody can prove such a turn.
json::Value sampleDone(Module &K, Terms &T, const WholeTurn &P, const std::string &Name) {
  json::Array Rows;
  auto Add = [&](const char *What, int64_t Which, json::Value Row) {
    (*Row.getAsObject())[What] = Which;
    Rows.push_back(std::move(Row));
  };
  auto Formula = [&](const char *What, int64_t Which, const std::string &End, N X) {
    if (X->Data)
      return;
    Add(What, Which, reading(K, Name + "_" + End, [&](IR &B, Instruction *Last, auto Number) {
      Outside None(Last);
      Scalars Fin{B, T, None, X->Turns ? B.CreateSub(Number(-1), B.getInt64(1)) : nullptr};
      SmallVector<N, 8> Todo{X};
      SmallPtrSet<N, 16> Seen;
      while (!Todo.empty()) {
        N Y = Todo.pop_back_val();
        if (!Seen.insert(Y).second)
          continue;
        if (Y->K == Op::Kept)
          Fin.Memo[Y] = Number(json::Object{{"kept", int64_t(Y->C[0].getZExtValue())}});
        else if (Y->K == Op::Sym || Y->K == Op::Init)
          Fin.Memo[Y] = B.CreateTrunc(Number(int64_t(P.Listed.lookup(Y))), B.getIntNTy(Y->W));
        else
          append_range(Todo, Y->A);
      }
      return B.CreateZExt(Fin(X), B.getInt64Ty());
    }));
  };
  for (const auto &S : P.Slots) {
    if (!S.P || S.Fold >= 0)
      continue;
    const int64_t Phi = std::distance(S.P->getParent()->begin(), S.P->getIterator());
    if (S.Cursor < 0)
      Formula("phi", Phi, std::to_string(Phi), S.Now);
    else
      Add("phi", Phi, reading(K, Name + "_" + std::to_string(Phi), [&](IR &B, Instruction *, auto Number) {
        Value *First = Number(json::Object{{"first", int64_t(S.Cursor)}});
        return movedOn(B, First, Number(json::Object{{"kept", int64_t(P.MaskOfCursor[unsigned(S.Cursor)])}}), P.Cursors[unsigned(S.Cursor)].Unit);
      }));
  }
  for (unsigned I = 0; I < P.Kept.size(); ++I)
    Formula("cell", I, "cell" + std::to_string(I), P.Kept[I].Val);
  return Rows;
}

namespace {

// -- the program --------------------------------------------------------------------------------------------------------------------------------

// Does it pay? One account for all, in units of 1/40 ns. docs/wave_h2a_walker_report.md has the measurements behind these prices: loops from LLVM alone against blocks of 8, 16 and 32 lanes,
// with 0 to 100 percent kept. Inside of the fast loop nothing limits what is saved up. So a filter whose data changes may lose for a while what it has earned before, and never more.
// It is settled every `Round` turns: doing it for each block would cost a fifth of the whole loop.
struct Backoff {
  static constexpr int64_t First = 1024, Most = 1024; // Most: what can be taken along from one visit of the fast loop to the next
  static constexpr unsigned Trial = 64, Least = 8;    // a filter that nobody comes back to: so many turns are looked at first, and one in 8 has to be on the rarer side
  static constexpr int64_t Question = 96;             // for coming to the test, whatever it says
  static constexpr int64_t Turn = 4;                  // what a turn earns in a loop that is no filter
  static constexpr unsigned Round = 64;               // a multiple of all numbers of lanes
  static constexpr int64_t Rare = 128;                // a filter: what a turn earns that is on the rarer side of its round. Here the processor guesses wrong
  // What each lane costs. With one way out LLVM unrolls the loop, and where the processor always guesses right that is faster than a block: a filter has to keep, or leave out, one element in 13.
  // With several ways out LLVM does not unroll, and a block is faster in any case.
  static constexpr int64_t Lane = 10, Slow = -2;

  static Value *asked(IR &B, Value *Credit) { return B.CreateSub(Credit, B.getInt64(Question)); }
  static Value *most(IR &B, Value *Credit) { return B.CreateBinaryIntrinsic(Intrinsic::smin, Credit, B.getInt64(Most)); }
  static Value *turns(IR &B, Value *Credit, Value *Done) { return most(B, B.CreateAdd(Credit, B.CreateMul(B.CreateBinaryIntrinsic(Intrinsic::umin, Done, B.getInt64(Most)), B.getInt64(Turn)))); }
  static Value *filtered(IR &B, Value *Credit, Value *Kept, Value *Of, int64_t Price) { // so many of so many turns have kept something
    Value *Fewer = B.CreateBinaryIntrinsic(Intrinsic::umin, Kept, B.CreateSub(Of, Kept));
    return B.CreateAdd(Credit, B.CreateSub(B.CreateMul(Fewer, B.getInt64(Rare)), B.CreateMul(Of, B.getInt64(uint64_t(Price)))));
  }
  static Value *pays(IR &B, Value *Kept, unsigned Of) {
    return B.CreateICmpUGE(B.CreateMul(B.CreateBinaryIntrinsic(Intrinsic::umin, Kept, B.CreateSub(B.getInt64(Of), Kept)), B.getInt64(Least)), B.getInt64(Of));
  }
  static Value *broke(IR &B, Value *Credit) { return B.CreateICmpSLT(Credit, B.getInt64(0)); }
};

// May a loop be there twice? As `LoopGuard::canPeelLoop` says, but a call that may unwind is no obstacle: that of the copy is one more way to the same landing pad. Most loops with a
// `Vec::push` have one.
bool copyable(const Loop &L) {
  return all_of(L.blocks(), [](const BasicBlock *B) {
    const Instruction *End = B->getTerminator();
    if (B->isEHPad() || B->hasAddressTaken() || !isa<UncondBrInst, CondBrInst, SwitchInst, InvokeInst>(End) || (isa<InvokeInst>(End) && !isa<LandingPadInst>(cast<InvokeInst>(End)->getUnwindDest()->getFirstNonPHIIt())))
      return false;
    return none_of(*B, [](const Instruction &I) {
      auto *C = dyn_cast<CallBase>(&I);
      return I.getType()->isTokenTy() || isa<AllocaInst>(I) || (C && (C->cannotDuplicate() || C->isConvergent()));
    });
  });
}

// A copy of a loop as it is, for whoever has done some of its turns elsewhere. Afterwards every value that is used behind the loop goes through a phi.
class Untouched {
  SmallVector<std::pair<PHINode *, PHINode *>, 8> Begin; // header phi -> its value where the copy begins

public:
  BasicBlock *Entry; // goes to the copy

  explicit Untouched(LoopSite &Site) {
    Loop &L = Site.L;
    formLCSSA(L, Site.DT, &Site.LI, nullptr);
    BasicBlock *H = L.getHeader(), *Pre = L.getLoopPredecessor();
    Function *F = H->getParent();
    LLVMContext &C = F->getContext();
    const SmallVector<BasicBlock *, 16> Body(L.blocks());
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
    Entry = BasicBlock::Create(C, "evis.untouched", F);
    ValueToValueMapTy Map;
    SmallVector<BasicBlock *, 16> New;
    for (BasicBlock *B : Body)
      New.push_back(cast<BasicBlock>(Map[B] = CloneBasicBlock(B, Map, ".untouched", F)));
    remapInstructionsInBlocks(New, Map);
    cloneAndAdaptNoAliasScopes(Scopes, New, C, "untouched");
    auto In = [&](Value *V) -> Value * {
      auto It = Map.find(V);
      return It == Map.end() ? V : static_cast<Value *>(It->second);
    };
    for (const Out &X : Outs)
      X.P->addIncoming(In(X.V), cast<BasicBlock>(In(X.From)));
    IR B(Entry);
    B.SetCurrentDebugLocation(Pre->getTerminator()->getDebugLoc());
    for (PHINode &P : H->phis()) {
      auto *Q = cast<PHINode>(In(&P));
      const unsigned I = unsigned(Q->getBasicBlockIndex(Pre));
      PHINode *M = B.CreatePHI(P.getType(), 3);
      Q->setIncomingValue(I, M), Q->setIncomingBlock(I, Entry);
      Begin.push_back({&P, M});
    }
    B.CreateBr(cast<BasicBlock>(In(H)));
    LoopGuard::markLoweredLatch(*cast<BasicBlock>(In(L.getLoopLatch()))->getTerminator(), /*DisableVectorize=*/false, /*DisableUnroll=*/false, /*AlignBytes=*/0);
  }

  // `From` goes to Entry, and the phis of the loop have these values there.
  void enter(BasicBlock *From, const Now &At) {
    for (auto &[P, M] : Begin)
      M->addIncoming(At.lookup(P), From);
  }
};

// The way back to the test. The original loop L gets a block in front of it (Top), and its latch gets one behind it (Turn) that goes to Top instead of
// the header if this turn went through a cold block that returns, or if as many turns are over as somebody asked for.
struct Reentry {
  BasicBlock *Top = nullptr, *Turn = nullptr, *H = nullptr, *Latch = nullptr;
  PHINode *Credit = nullptr;
  Value *Was = nullptr;

  void open(const WholeTurn &P, Loop &L, BasicBlock *Before, const DebugLoc &Loc) {
    H = L.getHeader(), Latch = L.getLoopLatch();
    LLVMContext &C = H->getContext();
    Type *Bit = Type::getInt1Ty(C);
    SSAUpdater Cold;
    Cold.Initialize(Bit, "evis.cold");
    Cold.AddAvailableValue(H, ConstantInt::getFalse(C));
    for (BasicBlock *B : P.Rejoin)
      Cold.AddAvailableValue(B, ConstantInt::getTrue(C));
    Was = Cold.GetValueAtEndOfBlock(Latch);
    Top = BasicBlock::Create(C, "evis.top", H->getParent(), H);
    Turn = BasicBlock::Create(C, "evis.turn", H->getParent(), Latch->getNextNode());
    IR B(Top);
    B.SetCurrentDebugLocation(Loc);
    Credit = B.CreatePHI(B.getInt64Ty(), 2, "evis.credit");
    Credit->addIncoming(B.getInt64(Backoff::First), Before);
    for (PHINode &X : H->phis()) {
      PHINode *Q = B.CreatePHI(X.getType(), 2);
      Q->addIncoming(X.getIncomingValueForBlock(Before), Before), Q->addIncoming(X.getIncomingValueForBlock(Latch), Turn);
      X.setIncomingValueForBlock(Before, Q);
    }
    H->replacePhiUsesWith(Before, Top), H->replacePhiUsesWith(Latch, Turn);
    B.CreateBr(H);
    Before->getTerminator()->replaceSuccessorWith(H, Top), Latch->getTerminator()->replaceSuccessorWith(H, Turn);
  }
  // `Wait`: so many turns, and the program comes back; 0: not for that reason. Both numbers are phis of the block Rest, which leads to the loop. `Other`: there is a copy for
  // whoever has no credit left. Without one nobody comes back who has none.
  void close(BasicBlock *Rest, Value *Wait, Value *Owed, bool Other, const DebugLoc &Loc) {
    IR B(Turn);
    B.SetCurrentDebugLocation(Loc);
    PHINode *Left = PHINode::Create(B.getInt64Ty(), 2, "evis.wait", H->begin());
    Value *Next = B.CreateSub(Left, B.getInt64(1)), *Due = B.CreateOr(Was, B.CreateICmpEQ(Next, B.getInt64(0)));
    Left->addIncoming(Wait, Rest), Left->addIncoming(Next, Turn);
    if (!Other)
      Due = B.CreateAnd(Due, B.CreateNot(Backoff::broke(B, Owed)));
    Instruction *Go = B.CreateCondBr(Due, Top, H, MDBuilder(B.getContext()).createUnlikelyBranchWeights());
    Go->setMetadata(LLVMContext::MD_loop, Latch->getTerminator()->getMetadata(LLVMContext::MD_loop)); // what is known about the loop stands at its latch
    Latch->getTerminator()->setMetadata(LLVMContext::MD_loop, nullptr);
    Credit->addIncoming(Owed, Turn);
  }
};

} // namespace

// Put the fast loop in front of the loop. Nothing is changed if there is no such block.
bool lowerWhole(LoopSite &Site, const LoweringEntry &E, Terms &T, const WholeTurn &P) {
  Function &F = Site.F;
  Loop &L = Site.L;
  LLVMContext &C = F.getContext();
  const unsigned W = unsigned(E.paramInt("lanes"));
  {
    Module Scratch("scratch", C); // nothing may be half done in the real function
    Scratch.setDataLayout(F.getParent()->getDataLayout());
    if (const json::Value Try = sampleBlock(Scratch, F, T, P, W, "f"); !Try.getAsObject())
      return Site.fail(Try.getAsString().value_or("no block"));
  }
  const uint64_t Least = uint64_t(std::max<int64_t>(E.min(), W));
  const bool Again = P.Again && E.paramInt("again", 1) != 0, Filters = !P.Masks.empty(), Rewinds = P.Rewind == TurnPlan::Idempotent;

  const int64_t Price = L.getExitingBlock() ? Backoff::Lane : Backoff::Slow;
  // A filter that does not pay goes on without the fast loop, perhaps for a long time. Then it is worth a loop of its own: see below what is said in front of it.
  std::unique_ptr<Untouched> Plain;
  if ((Again || Filters) && copyable(L))
    Plain = std::make_unique<Untouched>(Site);
  BasicBlock *H = L.getHeader(), *Before = L.getLoopPreheader();
  if (!Before)
    Before = SplitEdge(L.getLoopPredecessor(), H);
  const DebugLoc Loc = Before->getTerminator()->getDebugLoc();
  // The rest of the turns stay with this loop, and LLVM may do with it what it likes. Only nobody should lower it for a second time.
  LoopGuard::markLoweredLoop(L, /*DisableVectorize=*/false, /*DisableUnroll=*/false, /*AlignBytes=*/0);
  const bool Early = clearsEarly(L);
  MapVector<BasicBlock *, SmallVector<BasicBlock *, 4>> Exits; // where the loop goes when it ends -> from which of its blocks
  for (BasicBlock *X : L.blocks())
    for (BasicBlock *To : successors(X))
      if (!L.contains(To) && !To->isEHPad() && !is_contained(Exits[To], X))
        Exits[To].push_back(X);
  Now First; // a phi of the header -> what it begins with when the program comes here
  for (PHINode &X : H->phis())
    First[&X] = X.getIncomingValueForBlock(Before);
  Reentry Way;
  BasicBlock *Test = Before;
  if (Again)
    Way.open(P, L, Before, Loc), Test = Way.Top;

  Instruction *Old = Test->getTerminator();
  auto New = [&](const char *Name) { return BasicBlock::Create(C, Name, &F, H); };
  BasicBlock *Short = New("evis.short"), *Count = New("evis.count"), *Apart = New("evis.apart"), *Enter = New("evis.enter"), *Fast = New("evis.fast"), *End = New("evis.end"), *Rest = New("evis.rest");
  Type *I64 = Type::getInt64Ty(C);
  SmallVector<std::pair<PHINode *, PHINode *>, 8> Merged;
  IR R(Rest);
  R.SetCurrentDebugLocation(Loc);
  Now Begins; // a phi of the header -> what it begins with this time
  for (PHINode &X : H->phis()) {
    Merged.push_back({&X, R.CreatePHI(X.getType(), 4)});
    Begins[&X] = X.getIncomingValueForBlock(Test);
  }
  PHINode *Wait = Again ? R.CreatePHI(I64, 4) : nullptr, *Owed = Again ? R.CreatePHI(I64, 4) : nullptr;
  R.CreateBr(H);
  auto Skip = [&](BasicBlock *From, Value *Turns, Value *Credit) { // to the loop, and nothing has changed
    for (auto &[X, M] : Merged)
      M->addIncoming(Begins[X], From);
    if (Again)
      Wait->addIncoming(Turns, From), Owed->addIncoming(Credit, From);
  };

  IR B(Old);
  B.SetCurrentDebugLocation(Loc);
  Value *Zero = B.getInt64(0);
  // The first question, for what the program has when it comes here or, `Outer`, before anything that comes back. LLVM moves the constants of a block out of the cycle that `Reentry` makes. So a loop
  // that is too short has to leave in front of that, and for the copy that nobody comes back from.
  const bool Outer = Again && Plain;
  {
    IR Q(Short);
    Q.SetCurrentDebugLocation(Loc);
    auto *Front = cast<Instruction>(Q.CreateFreeze(PoisonValue::get(Type::getInt1Ty(C))));
    Outside Raw(Front, nullptr, Outer ? &First : &Begins);
    Raw.Fences = P.Fences;
    Raw.B.SetCurrentDebugLocation(Loc);
    Scalars There{Q, T, Raw, nullptr};
    Value *Long = longEnough(Q, P, There, Least, Again);
    BasicBlock *On = Outer ? Way.Top : Count;
    if (!Long)
      Q.CreateBr(On);
    else {
      Q.CreateCondBr(Long, On, Outer ? Plain->Entry : Rest);
      if (Outer)
        Plain->enter(Short, First);
      else
        Skip(Short, Zero, Q.getInt64(uint64_t(-1))); // there will not be more turns than now, so nobody has to come back
    }
    Front->eraseFromParent();
  }
  if (Outer) {
    Before->getTerminator()->replaceSuccessorWith(Way.Top, Short);
    Way.Top->replacePhiUsesWith(Before, Short);
    Short->moveBefore(Way.Top);
    B.CreateCondBr(Backoff::broke(B, Way.Credit), Plain->Entry, Count);
    Plain->enter(Test, Begins);
  } else
    B.CreateBr(Short);
  B.SetInsertPoint(Count);
  Value *Credit = Again ? Backoff::asked(B, Way.Credit) : B.getInt64(Backoff::First);
  // Values from outside go in front of everything that uses them.
  auto *Mark = cast<Instruction>(B.CreateFreeze(PoisonValue::get(Type::getInt1Ty(C))));
  Outside Out(Mark, nullptr, &Begins);
  Out.Fences = P.Fences;
  Out.B.SetCurrentDebugLocation(Loc);
  Scalars At{B, T, Out, nullptr};
  Value *Turns = turnsOf(B, P, At);
  B.CreateCondBr(B.CreateICmpUGE(Turns, B.getInt64(Least)), Apart, Rest);
  Skip(Count, Zero, Credit);
  B.SetInsertPoint(Apart);
  Scalars Here{B, T, Out, nullptr};
  B.CreateCondBr(conditions(B, P, Here, Turns), Enter, Rest);
  Skip(Apart, Zero, Credit);

  B.SetInsertPoint(Enter);
  Scalars Fix{B, T, Out, nullptr};
  Value *Limit = B.CreateSub(Turns, B.getInt64(W));
  SmallVector<Value *, 8> Base, Tables;
  for (const StreamPlan &X : P.Streams)
    Base.push_back(Fix.ptr(X.Root));
  for (const auto &X : P.Looks)
    Tables.push_back(Fix.ptr(X.Root));
  Value *Aside = Filters ? aside(B) : nullptr;
  SmallVector<BasicBlock *, 2> Gone; // from here the program goes to Rest although a block has begun
  auto Number = [&](N X) { return Fix(X); };
  auto Of = [&](unsigned I) { return Tables[I]; };
  if (Plain && !Again && P.Stop.empty()) {
    // Whoever leaves the fast loop goes on in a copy that begins at any turn, and LLVM makes no such good code of that as of a loop that begins at the first one. So a filter shows in front of it
    // that it pays. All these turns take place, and nothing is stored. A filter that writes into what it reads may see other elements there than later: this is only about time.
    BasicBlock *Trial = New("evis.trial");
    Trial->moveBefore(Fast);
    B.SetInsertPoint(B.CreateBr(Trial));
    IR Before(Enter->getTerminator()), Try(Trial);
    Before.SetCurrentDebugLocation(Loc), Try.SetCurrentDebugLocation(Loc);
    const unsigned Turns = W * std::max(1u, unsigned(std::min<uint64_t>(Backoff::Trial, Least)) / W);
    Value *Kept = Try.getInt64(0);
    for (unsigned T0 = 0; T0 < Turns; T0 += W) {
      Lanes Some(Before, Try, T, P, W, Number, [&](unsigned I) { return bytesAt(Try, Base[I], int64_t(T0) * P.Streams[I].Stride); }, Of, Try.getInt64(T0));
      Some.Acting = true;
      Value *Mine = Some.count(P.Masks.front());
      if (!Mine)
        report_fatal_error("evis vec: a block that was possible is not");
      Kept = Try.CreateAdd(Kept, Mine);
    }
    Try.CreateCondBr(Backoff::pays(Try, Kept, Turns), Fast, Rest);
    Skip(Trial, Zero, Credit);
    Gone.push_back(Trial);
    Enter = Trial;
  } else
    B.SetInsertPoint(B.CreateBr(Fast));
  IR Setup(Enter->getTerminator()), V(Fast);
  Setup.SetCurrentDebugLocation(Loc), V.SetCurrentDebugLocation(Loc);

  // The four phis of the fast loop. What a block that is given up leaves behind is these, as they are.
  PHINode *K = V.CreatePHI(I64, 2, "evis.k"), *Balance = nullptr, *Settled = nullptr; // Settled: what was kept when the account was settled
  K->addIncoming(Zero, Enter);
  Carry In, Next;
  for (unsigned I = 0; I < P.Folds.size(); ++I) {
    const ReductionPlan &X = P.Folds[I];
    PHINode *Q = V.CreatePHI(carried(V, X, W), 2, "evis.acc");
    if (X.StrictOrder) // goes on where the program is
      Q->addIncoming(Setup.CreateBitCast(Fix(find_if(P.Slots, [&](const WholeTurn::Slot &Y) { return Y.Fold == int(I); })->First), Q->getType()), Enter);
    else
      Q->addIncoming(ConstantInt::get(Q->getType(), neutral(X.Op, X.Width)), Enter);
    In.Acc.push_back(Q);
  }
  for (unsigned I = 0; I < P.Masks.size(); ++I) {
    PHINode *Q = V.CreatePHI(I64, 2, "evis.kept");
    Q->addIncoming(Zero, Enter);
    In.Kept.push_back(Q);
  }
  if (Filters) {
    Balance = V.CreatePHI(I64, 2, "evis.balance"), Settled = V.CreatePHI(I64, 2, "evis.settled");
    Balance->addIncoming(Credit, Enter), Settled->addIncoming(Zero, Enter);
  }

  Value *Time = K;
  auto Place = [&](unsigned I, Value *When) { return P.MaskOf[I] >= 0 ? Base[I] : bytesAt(V, Base[I], V.CreateMul(When, V.getInt64(uint64_t(P.Streams[I].Stride)))); };
  MDNode *Rare = MDBuilder(C).createUnlikelyBranchWeights(), *Often = MDBuilder(C).createLikelyBranchWeights();
  BasicBlock *Leave = nullptr;
  PHINode *Later = nullptr; // so many turns until this block may come: what `Reentry` waits for
  auto Inner = [&](const char *Name) {
    BasicBlock *X = New(Name);
    X->moveBefore(Leave ? Leave : End);
    return X;
  };
  if (!P.Stop.empty()) {
    Leave = Inner("evis.leave");
    IR Q(Leave);
    Q.SetCurrentDebugLocation(Loc);
    Later = Q.CreatePHI(I64, 2);
    Q.CreateCondBr(Q.CreateICmpEQ(K, Zero), Rest, End);
    Skip(Leave, Later, Filters ? static_cast<Value *>(Balance) : Credit);
    Gone.push_back(Leave);

    BasicBlock *Page0 = Inner(Rewinds ? "evis.back" : "evis.page"), *Ask = Inner("evis.ask");
    const Page X{V, P, W};
    const auto Ends = X.ends([&](unsigned I) { return V.CreatePtrToInt(Place(I, K), I64); });
    V.CreateCondBr(X.near(Ends), Ask, Page0, Often);
    V.SetInsertPoint(Page0);
    if (Rewinds) { // none of these turns minds being done twice
      Value *By = X.back(Ends), *Fine = X.fine(Ends, K, By), *Earlier = V.CreateSub(K, By);
      Later->addIncoming(X.ahead(Ends), Page0);
      V.CreateCondBr(Fine, Ask, Leave);
      V.SetInsertPoint(Ask);
      PHINode *From = V.CreatePHI(I64, 2);
      From->addIncoming(K, Fast), From->addIncoming(Earlier, Page0);
      Time = From;
    } else {
      Later->addIncoming(X.ahead(Ends), Page0);
      V.CreateBr(Leave);
      V.SetInsertPoint(Ask);
    }
  }
  Lanes Do(Setup, V, T, P, W, Number, [&](unsigned I) { return Place(I, Time); }, Of, Time);
  Do.Aside = Aside;
  if (Value *Stop = Do.ask()) {
    BasicBlock *Act = Inner("evis.act");
    V.CreateCondBr(Stop, Leave, Act, Rare);
    Later->addIncoming(Zero, V.GetInsertBlock());
    V.SetInsertPoint(Act);
  }
  if (!Do.Why.empty() || !Do.act(In, Next))
    report_fatal_error("evis vec: a block that was possible is not");
  Value *Then = V.CreateAdd(Time, V.getInt64(W)), *Paid = Balance, *Since = Settled;
  BasicBlock *Broke = nullptr; // leaves the loop because it does not pay
  if (Filters) {
    BasicBlock *Block = V.GetInsertBlock(), *Pay = Inner("evis.pay"), *Go = Inner("evis.next");
    V.CreateCondBr(V.CreateICmpEQ(V.CreateAnd(Then, V.getInt64(Backoff::Round - 1)), Zero), Pay, Go);
    V.SetInsertPoint(Pay);
    Value *Now = Backoff::filtered(V, Balance, V.CreateSub(Next.Kept[0], Settled), V.getInt64(Backoff::Round), Price);
    V.CreateCondBr(Backoff::broke(V, Now), End, Go, Rare);
    V.SetInsertPoint(Go);
    PHINode *Sum = V.CreatePHI(I64, 2), *From = V.CreatePHI(I64, 2);
    Sum->addIncoming(Balance, Block), Sum->addIncoming(Now, Pay), From->addIncoming(Settled, Block), From->addIncoming(Next.Kept[0], Pay);
    Balance->addIncoming(Sum, Go), Settled->addIncoming(From, Go);
    Paid = Sum, Since = From, Broke = Pay;
  }
  BasicBlock *Last = V.GetInsertBlock();
  Value *On = V.CreateICmpULE(Then, Limit);
  K->addIncoming(Then, Last);
  for (auto [Q, X] : zip_equal(In.Acc, Next.Acc))
    cast<PHINode>(Q)->addIncoming(X, Last);
  for (auto [Q, X] : zip_equal(In.Kept, Next.Kept))
    cast<PHINode>(Q)->addIncoming(X, Last);
  Instruction *Latch = V.CreateCondBr(On, Fast, End);
  LoopGuard::markLoweredLatch(*Latch, /*DisableVectorize=*/true, /*DisableUnroll=*/true, /*AlignBytes=*/Filters ? 32 : 64); // these are vectors already

  // The state after `Done` >= 1 turns is what turn Done - 1 leaves behind.
  B.SetInsertPoint(End);
  auto After = [&](Value *Behind, Value *Unchanged) -> Value * { // a value of the fast loop: behind a whole block, or as it was when the block began
    PHINode *Q = B.CreatePHI(Behind->getType(), 3);
    Q->addIncoming(Behind, Last);
    if (Broke) // the account does not matter there any more, only that there is nothing on it
      Q->addIncoming(Behind == Paid ? B.getInt64(uint64_t(-1)) : Behind == Since ? Zero : Behind, Broke);
    if (Leave)
      Q->addIncoming(Unchanged, Leave);
    return Q;
  };
  Value *Done = After(Then, K), *Until = After(B.getInt64(P.Rooms ? 1 : 0), Later ? static_cast<Value *>(Later) : Zero);
  Carry Final;
  for (auto [X, Y] : zip_equal(Next.Acc, In.Acc))
    Final.Acc.push_back(After(X, Y));
  for (auto [X, Y] : zip_equal(Next.Kept, In.Kept))
    Final.Kept.push_back(After(X, Y));
  Value *Left = Filters ? After(Paid, Balance) : Backoff::turns(B, Credit, Done);
  if (Filters && Again) { // the turns of the last round, which was no whole one
    Value *From = After(Since, Settled), *Is = Backoff::filtered(B, Left, B.CreateSub(Final.Kept[0], From), B.CreateAnd(Done, B.getInt64(Backoff::Round - 1)), Price);
    Left = B.CreateSelect(Backoff::broke(B, Left), Left, Backoff::most(B, Is));
  }
  Scalars Fin{B, T, Out, B.CreateSub(Done, B.getInt64(1))};
  for (unsigned I = 0; I < P.Masks.size(); ++I)
    Fin.Memo[WholeTurn::kept(T, int(I))] = Final.Kept[I];
  struct Put {
    Value *V, *To;
    int Mask;
  };
  SmallVector<Put, 16> Stores;
  for (const auto &X : P.Kept) {
    N Place = T.plus(X.Root, X.Off);
    if (X.Val->K == Op::Init && X.Val->A[0] == Place)
      continue; // as it was
    Stores.push_back({Scalars::isPointer(X.Val) ? Fin.ptr(X.Val) : Fin(X.Val), Fin.ptr(Place), X.Mask});
  }
  Now Ends;
  for (auto &[X, M] : Merged) {
    const auto &S = *find_if(P.Slots, [&, X = X](const WholeTurn::Slot &Y) { return Y.P == X; });
    Type *Ty = X->getType();
    Value *Is;
    if (S.Cursor >= 0) {
      Value *Kept = Final.Kept[P.MaskOfCursor[unsigned(S.Cursor)]];
      const int64_t Unit = P.Cursors[unsigned(S.Cursor)].Unit;
      Is = Ty->isPointerTy() ? movedOn(B, Fin.ptr(S.First), Kept, Unit) : B.CreateTrunc(movedOn(B, B.CreateZExt(Fin(S.First), I64), Kept, Unit), Ty);
    } else if (S.Fold >= 0 && P.Folds[unsigned(S.Fold)].StrictOrder)
      Is = Final.Acc[unsigned(S.Fold)];
    else if (S.Fold >= 0)
      Is = foldAll(B, P.Folds[unsigned(S.Fold)].Op, Final.Acc[unsigned(S.Fold)], Fin(S.First));
    else
      Is = Ty->isPointerTy() ? Fin.ptr(S.Now) : Fin(S.Now);
    Ends[X] = Ty->isFloatingPointTy() ? B.CreateBitCast(Is, Ty) : Is;
  }
  for (const Put &X : Stores)
    if (X.Mask < 0)
      B.CreateAlignedStore(X.V, X.To, Align(1));
  // Whoever may have filled the upper halves of the registers clears them. Else LLVM does it in front of the return, which the way without a block shares: then a loop of three turns pays for a block that
  // never ran. What LLVM wants in front of calls and returns it still finds out for itself.
  auto Clear = [](IR &At) { At.CreateIntrinsic(Intrinsic::x86_avx_vzeroupper, ArrayRef<Type *>(), ArrayRef<Value *>()); };
  auto ClearBetween = [&](BasicBlock *X, BasicBlock *To) {
    BasicBlock *Clean = BasicBlock::Create(C, "evis.clean", &F, To);
    X->getTerminator()->replaceSuccessorWith(To, Clean);
    To->replacePhiUsesWith(X, Clean);
    IR Q(Clean);
    Q.SetCurrentDebugLocation(Loc);
    Clear(Q);
    Q.CreateBr(To);
  };
  if (Early && !Again) { // here, behind the last use of any of them
    Clear(B);
    for (BasicBlock *X : Gone)
      ClearBetween(X, Rest);
  }
  for (int I = 0; I < int(P.Masks.size()); ++I) { // what only turns that keep something write, if there was one
    if (none_of(Stores, [&](const Put &X) { return X.Mask == I; }))
      continue;
    BasicBlock *Some = New("evis.put"), *Behind = New("evis.done");
    Some->moveBefore(Rest), Behind->moveBefore(Rest);
    B.CreateCondBr(B.CreateICmpNE(Final.Kept[unsigned(I)], Zero), Some, Behind);
    B.SetInsertPoint(Some);
    for (const Put &X : Stores)
      if (X.Mask == I)
        B.CreateAlignedStore(X.V, X.To, Align(1));
    B.CreateBr(Behind);
    B.SetInsertPoint(Behind);
  }
  BasicBlock *Finish = B.GetInsertBlock();
  if (Plain && Filters) {
    // No condition ends turn `Done`: `turnsOf` has left out at least that one and the last one. Without being told, LLVM does not know that the loop has a turn left, finds it too expensive to
    // count them, and does not unroll.
    Scalars On{B, T, Out, Done};
    for (const Guard &G : P.Count)
      if (G.Kind == Guard::Fact)
        B.CreateAssumption(G.Is ? On(G.X) : B.CreateNot(On(G.X)));
    if (Again)
      B.CreateCondBr(Backoff::broke(B, Left), Plain->Entry, Rest);
    else
      B.CreateBr(Plain->Entry);
    Plain->enter(Finish, Ends);
  } else
    B.CreateBr(Rest);
  if (Again || !Plain) {
    for (auto &[X, M] : Merged)
      M->addIncoming(Ends[X], Finish);
    if (Again)
      Wait->addIncoming(Until, Finish), Owed->addIncoming(Left, Finish);
  }
  for (auto &[X, M] : Merged) {
    const int I = X->getBasicBlockIndex(Test);
    X->setIncomingValue(I, M), X->setIncomingBlock(I, Rest);
  }
  Old->eraseFromParent();
  Mark->eraseFromParent();
  if (Again)
    Way.close(Rest, Wait, Owed, Plain != nullptr, Loc);
  if (Early && Outer) { // whoever comes back needs the constants again. So this is done where the program leaves for good: a loop that was too short goes on in the copy and never gets here
    ClearBetween(Test, Plain->Entry);
    if (is_contained(successors(Finish), Plain->Entry))
      ClearBetween(Finish, Plain->Entry);
    for (auto &[To, From] : Exits) {
      IR Q(&*SplitBlockPredecessors(To, From, ".evis.clean", static_cast<DominatorTree *>(nullptr))->getFirstInsertionPt());
      Q.SetCurrentDebugLocation(Loc);
      Clear(Q);
    }
  }
  return true;
}

// A TurnPlan alone does not say what the state behind the loop is. So the turn is read once more, and has to be the same one.
bool lowerTurn(LoopSite &S, const LoweringEntry &E, Terms &, const TurnPlan &P) {
  Terms T{Dialect::Walker};
  const auto Whole = readTurn(T, S);
  if (!Whole)
    return false;
  if (Whole->Turn != P.Turn)
    return S.fail("the turn is not the one that was proved");
  return lowerWhole(S, E, T, *Whole);
}

} // namespace evis::vec::ir
