// evis_vec_walker.cpp - Engine A: one walker for loops that need several of the others at once, like a filter that may panic and adds up what it keeps.
//
// WHAT IT DOES. As in evis_vec_symbolic.cpp and evis_vec_coldexit.cpp one turn is executed on symbols, once, and everything that the others do by themselves is
// understood on the way: guards that lead somewhere cold, a choice that data makes, small functions, stack slots that live for a turn, sums, and
// cursors, which are numbers that only some turns move. evis_vec_lower.cpp makes a block of it, in the five phases that evis_vec_ir.h lists.
//
// WAYS OUT. `stays` is the one question at every branch: is this block a part of the loop, and is it not cold? A block that does not stay is never entered. The
// condition that keeps the turn away from it becomes a guard, whatever is in there, a panic, a vector that grows or a call of anything. If no data has a part in the
// guard, it says how many turns there are (Count). Else the block asks for all of its turns before it does anything (Ask).
//
// CURSORS. `if x < k { out[len] = x; len += 1 }`: nobody knows where turn t writes, but it is at most t elements behind the beginning. So a carried value that goes
// up by the same step in some turns stays a symbol while the turn is executed, and is counted as if every turn moved it wherever it says how far one can go:
// `len == cap` leaves at least `cap - len` turns. What only those turns write, a store at the cursor or the length of the vector, has the condition with it.
//
// WHAT GOES TOGETHER. `Reader::matrix` has the rules that say no, with the texts of tools/fixtures/walker_turns.json.
//
// WHAT A TURN BEGINS WITH. Where the program comes back to the fast loop, behind a cold path that returns or a page that a block must not touch, it
// begins with whatever the carried values are then. So their first values are symbols, and one proof is about every time. In all other loops they are what the program has.
//
// WHY IT MAY BE BELIEVED. A plan entry is a hint: the turn is derived again here and has to have the hash of the turn that was proved. Its text is the wire format of version 2.
// Beyond the fixture it has: a cursor that is no phi but a number in memory has "at" and "bytes" in place of "phi"; an entry of "kept" with a "cursor" is only written
// if that cursor has moved, and what it says is about the number of turns that moved it ("kept"), the last one included.
#include "evis_vec_ir.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/Loads.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Scalar/LoopPassManager.h"
#include "llvm/Transforms/Scalar/LoopRotation.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include "llvm/Transforms/Vectorize/LoopVectorize.h"

#include <functional>

using namespace llvm;

namespace evis::vec::detail {
// An address that the program writes down as a number. In evis_vec_symbolic.cpp.
std::optional<APInt> constantAddress(const Value *V, const DataLayout &DL);
} // namespace evis::vec::detail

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

using Slot = WholeTurn::Slot;

// Does the program never do anything ordinary again once it is in B? All ways from there end it, or unwind.
bool isDeadEnd(BasicBlock *B, Loop &L) {
  SmallSetVector<BasicBlock *, 16> Todo;
  Todo.insert(B);
  for (unsigned I = 0; I < Todo.size(); ++I) {
    BasicBlock *X = Todo[I];
    if (X == L.getHeader() || isa<ReturnInst>(X->getTerminator()) || Todo.size() > 64)
      return false;
    if (any_of(*X, [](Instruction &C) { return isa<CallBase>(C) && cast<CallBase>(C).doesNotReturn(); }))
      continue;
    if (auto *C = dyn_cast<InvokeInst>(X->getTerminator()))
      Todo.insert(C->getNormalDest());
    else
      Todo.insert(succ_begin(X), succ_end(X));
  }
  return true;
}

// The cold block that every way from B leads to, or null.
BasicBlock *coldFrom(BasicBlock *B, Loop &L) {
  for (unsigned I = 0; B && B != L.getHeader() && I < 8; ++I, B = B->getUniqueSuccessor())
    if (detail::isColdBailoutBlock(B, L))
      return B;
  return nullptr;
}

unsigned bits(Type *Ty) {
  if (Ty->isPointerTy())
    return Ty->getPointerAddressSpace() ? 0 : 64;
  if (Ty->isIntegerTy())
    return Ty->getIntegerBitWidth() <= 64 ? Ty->getIntegerBitWidth() : 0;
  return Ty->isFloatTy() ? 32 : Ty->isDoubleTy() ? 64 : 0;
}

// -- one turn, executed -------------------------------------------------------------------------------------------------------

struct Cell { // of memory at a fixed address
  N Root;
  int64_t Off;
  unsigned Bytes;
  N Val;
  bool Written;
  N If = nullptr;    // only turns in which this holds write it; null: all of them
  bool Known = true; // Val is right in the others as well: what was there before
};

struct Write { // to memory that moves with the turn or with a cursor, one byte
  N At, Val;
  N Base; // the address without its constant part
  int64_t Off;
  N Word; // the number that it is byte `Byte` of
  unsigned Byte;
  N If = nullptr; // as in `Cell`
};

// What a turn has done to memory so far. Where data chooses between two ways, each of them goes on from a copy.
struct Doings {
  SmallVector<Cell, 32> Cells;
  SmallPtrSet<N, 4> Dead;    // stack slots whose content is undefined now
  SmallVector<Cell, 8> Gone; // what such slots held within the turn
  SmallVector<Write, 16> Writes;
};

struct Asked { // a guard, and what the turn would do without it
  Guard G;
  BasicBlock *Cold = nullptr;
  bool Returns = false;
};

struct Walker : Doings {
  Terms &T;
  Function &F;
  Loop &L;
  const DataLayout &DL;
  const bool Symbols; // carried values begin as symbols
  std::string Why;

  SmallVector<Slot, 16> Slots;
  enum How : uint8_t { Unknown, Same, Counts, Last, Moves, Adds };
  SmallVector<How, 16> Is;     // for each of `Slots`
  SmallVector<CursorPlan, 2> Cursors;
  SmallVector<ReductionPlan, 4> Folds;
  SmallVector<unsigned, 2> CursorSlot;

  DenseMap<Value *, N> Env;
  MapVector<Value *, N> Outer; // values from outside
  DenseMap<Value *, std::pair<N, N>> Pairs; // a result and whether it wrapped
  SmallVector<Asked, 16> Guards;
  Facts Known;
  // On one of two ways that data chose between: when a turn comes here, what is true then, and which loads this way has done.
  N Path = nullptr;
  Facts Here;
  DenseMap<N, N> KnownMemo; // valid until Known or Here changes
  SmallPtrSet<N, 16> *Sure = &Real;
  unsigned Forks = 0;
  DenseMap<BasicBlock *, BasicBlock *> After; // see `join`
  bool Tangled = false;
  SmallPtrSet<const void *, 16> Looked; // carried values that a turn uses
  SmallPtrSet<N, 16> Real, Early;       // loads that every turn does; those that it does before data can end the loop
  struct Piece {
    N Base;
    int64_t Off;
    unsigned Bytes;
  };
  SmallVector<Piece, 8> Numbers, Pointers; // memory that a turn writes numbers to, and memory that it reads pointers from
  DenseMap<N, std::pair<unsigned, unsigned>> Fetched; // fixed address -> how many guards came before the turn first read it, and bytes
  DenseMap<BasicBlock *, BasicBlock *> Colds;         // see `coldFrom`
  SmallPtrSet<N, 4> Ordered;     // sums of floating-point numbers whose order counts
  BasicBlock *Leads = nullptr;   // where the turn would go if the guard that is being asked for did not hold
  bool Rereads = false;          // it loads something after it has stored something
  unsigned Executed = 0, Work = 0; // instructions of this turn, and of all that were tried
  unsigned Avoided = 0;            // cold paths that a guard keeps the turn from
  bool Usual = false;
  bool Undecided = false; // failed only because of the way that was taken

  // Where a turn may go on in two ways: the instruction and how often it was met -> the way.
  SmallVector<std::pair<std::pair<const Instruction *, unsigned>, unsigned>, 8> Ways;
  DenseMap<const Instruction *, unsigned> Met;

  SmallSetVector<const Function *, 2> Callees; // that this turn goes through in place of calls

  Walker(Terms &T, Function &F, Loop &L, bool Symbols) : T(T), F(F), L(L), DL(F.getDataLayout()), Symbols(Symbols) {
    for (PHINode &P : L.getHeader()->phis()) {
      Slot S;
      S.P = &P;
      Slots.push_back(S);
      Is.push_back(Unknown);
    }
  }

  bool no(const Twine &X) {
    if (Why.empty())
      Why = X.str();
    return false;
  }
  N fail(const Twine &X) {
    no(X);
    return nullptr;
  }
  BasicBlock *cold(BasicBlock *B) {
    auto [It, New] = Colds.insert({B, nullptr});
    if (New)
      It->second = coldFrom(B, L);
    return It->second;
  }
  bool stays(BasicBlock *B) { return L.contains(B) && !cold(B); }

  // A value from outside of the loop.
  N outer(Value *V) {
    const unsigned W = bits(V->getType());
    if (!W)
      return fail("a value of a type that is not handled");
    if (auto *C = dyn_cast<ConstantInt>(V))
      return T.num(C->getValue());
    if (auto *C = dyn_cast<ConstantFP>(V))
      return T.num(C->getValueAPF().bitcastToAPInt());
    if (auto A = detail::constantAddress(V, DL))
      return T.num(*A);
    if (V->getType()->isPointerTy()) {
      APInt Off(DL.getIndexTypeSizeInBits(V->getType()), 0);
      Value *Base = V->stripAndAccumulateConstantOffsets(DL, Off, /*AllowNonInbounds=*/true);
      return Outer[V] = T.add(T.make(Op::Sym, 64, {}, {}, Base), T.num(Off.sextOrTrunc(64)));
    }
    return Outer[V] = T.make(Op::Sym, W, {}, {}, V);
  }
  N value(Value *V) {
    if (auto It = Env.find(V); It != Env.end()) {
      Looked.insert(V);
      return It->second;
    }
    if (auto *I = dyn_cast<Instruction>(V); I && L.contains(I))
      return fail("a value that was not computed on this way");
    if (isa<UndefValue>(V))
      return fail("an undefined value");
    return Env[V] = outer(V);
  }

  // -- facts

  N known(N X) {
    if (X->W != 1 || X->isConst() || (Known.empty() && Here.empty()))
      return X;
    if (auto It = KnownMemo.find(X); It != KnownMemo.end())
      return It->second;
    for (const Facts *Of : {&Known, &Here})
      if (auto It = Of->find(X); It != Of->end())
        return KnownMemo[X] = T.bit(It->second);
    N R = X;
    if (X->K == Op::Not)
      R = T.notOf(known(X->A[0]));
    else if (X->K == Op::And || X->K == Op::Or || X->K == Op::Xor)
      R = T.both(X->K, known(X->A[0]), known(X->A[1]));
    else if (X->K == Op::Select)
      R = T.select(known(X->A[0]), known(X->A[1]), known(X->A[2]));
    return KnownMemo[X] = R;
  }
  void ask(Guard::KindT K, N X, bool Is) {
    BasicBlock *Cold = Leads ? cold(Leads) : nullptr;
    Guards.push_back({{K, X, Is}, Cold, Cold && L.contains(Cold) && none_of(*Cold, [](Instruction &I) { auto *C = dyn_cast<CallBase>(&I); return C && C->doesNotReturn(); })});
  }
  bool require(N X, bool Is) {
    SmallDenseSet<std::pair<N, unsigned>, 8> Seen;
    return require(X, Is, Seen);
  }
  bool require(N X, bool Is, SmallDenseSet<std::pair<N, unsigned>, 8> &Seen) {
    if (!X)
      return false;
    if (!Seen.insert({X, Is}).second)
      return true;
    X = known(X);
    if (X->isConst()) {
      if (X->isConst(Is))
        return true;
      Undecided = true;
      return no("this way is never taken");
    }
    if (X->K == Op::Not)
      return require(X->A[0], !Is, Seen);
    if ((X->K == Op::And && Is) || (X->K == Op::Or && !Is))
      return require(X->A[0], Is, Seen) && require(X->A[1], Is, Seen);
    if (X->K == Op::Select) // `a && b` and `a || b` of the program: if one arm is the other outcome, it was not taken
      for (unsigned Arm : {1u, 2u})
        if (X->A[Arm]->isConst(!Is))
          return require(X->A[0], Arm == 2, Seen) && require(X->A[3 - Arm], Is, Seen);
    if (X->K == Op::And || X->K == Op::Or) { // one of the two is enough: a counter rather than a flag, a flag rather than data
      N A = X->A[0], B = X->A[1];
      auto Rank = [](N Y) { return Y->Data ? 2 : Y->fixed() ? 1 : 0; };
      if (Rank(B) < Rank(A))
        std::swap(A, B);
      if (Rank(A) < 2)
        return require(A, Is, Seen);
    }
    if (Path && X->Data) { // the loop only ends here for a turn that comes this way
      Here[X] = Is;
      KnownMemo.clear();
      X = T.both(Op::And, Path, Is ? T.notOf(X) : X), Is = false;
      if (X->isConst())
        return X->isConst(0) || no("this way is never taken");
      if (X->K == Op::Not)
        X = X->A[0], Is = true;
    }
    // Anything else is asked of every turn, whichever way it goes. That is more than needed.
    Known[X] = Is;
    KnownMemo.clear();
    ask(Guard::Fact, X, Is);
    return true;
  }
  // The same for a branch that does not go to `Other`.
  bool avoid(BasicBlock *Other, N X, bool Is) {
    BasicBlock *Before = Leads;
    Leads = Other;
    const bool Done = require(X, Is);
    Leads = Before;
    if (Done)
      passed(Other, X);
    return Done;
  }
  void passed(BasicBlock *Other, N Because) {
    if (stays(Other))
      return;
    Avoided += cold(Other) != nullptr;
    Usual |= Because->Data && !isDeadEnd(Other, L);
  }
  void learn(N X, bool Is) {
    SmallDenseSet<std::pair<N, unsigned>, 8> Seen;
    learn(X, Is, Seen);
    KnownMemo.clear();
  }
  void learn(N X, bool Is, SmallDenseSet<std::pair<N, unsigned>, 8> &Seen) {
    if (!Seen.insert({X, Is}).second)
      return;
    if (X->K == Op::Not)
      return learn(X->A[0], !Is, Seen);
    Here[X] = Is;
    if ((X->K == Op::And && Is) || (X->K == Op::Or && !Is))
      learn(X->A[0], Is, Seen), learn(X->A[1], Is, Seen);
  }
  // Which of two ways? 0 comes first.
  unsigned way(const Instruction *I) {
    std::pair<const Instruction *, unsigned> Key{I, Met[I]++};
    for (auto &[K, W] : Ways)
      if (K == Key)
        return W;
    Ways.push_back({Key, 0});
    return 0;
  }
  // A condition that no data decides: assume that it holds, or that it does not.
  std::optional<bool> decide(const Instruction *I, N C, bool First) {
    C = known(C);
    if (C->isConst())
      return C->isConst(1);
    const bool Is = way(I) ? !First : First;
    if (!require(C, Is))
      return std::nullopt;
    return Is;
  }

  // -- numbers that count

  N wider(N X, unsigned W, bool Signed) {
    if (!X)
      return nullptr;
    if (X->Turns && !X->Data && !X->Open && X->W > 1)
      if (auto M = T.moves(X); M && !M->second.isZero()) {
        const Guard G{Signed ? Guard::Signed : Guard::Unsigned, X, true};
        if (none_of(Guards, [&](const Asked &H) { return H.G == G; }))
          Guards.push_back({G});
        N Base = Signed ? T.sext(M->first, W) : T.zext(M->first, W);
        return T.add(Base, T.times(T.turn(W), M->second.sext(W)));
      }
    return Signed ? T.sext(X, W) : T.zext(X, W);
  }

  // -- memory

  N begin(unsigned I) const { return Is[I] == Unknown ? Slots[I].Symbol : Slots[I].Form; }
  std::optional<unsigned> slotAt(N At, unsigned Bytes) const {
    for (unsigned I = 0; I < Slots.size(); ++I)
      if (!Slots[I].P && Slots[I].At == At && Slots[I].Bytes == Bytes)
        return I;
    return std::nullopt;
  }
  N carried(N Root, int64_t Off, unsigned Bytes) {
    N At = T.plus(Root, Off);
    if (auto I = slotAt(At, Bytes))
      return begin(*I);
    Slot S;
    S.At = At, S.Bytes = Bytes;
    S.Symbol = T.make(Op::Start, 8 * Bytes, {}, APInt(32, Slots.size()));
    S.First = T.memory(Op::Init, At, Bytes);
    Slots.push_back(S);
    Is.push_back(Unknown);
    return S.Symbol;
  }
  static bool farOffset(int64_t Off) { return Off < -(int64_t(1) << 56) || Off > (int64_t(1) << 56); }
  bool certain(N If) { return !If || known(If)->isConst(1); }
  N readCell(N At, unsigned Bytes) {
    auto [Root, Off] = T.split(At);
    if (farOffset(Off))
      return fail("an address offset that is too large");
    SmallVector<N, 8> Parts;
    bool Missing = false, Found = false;
    for (unsigned K = 0; K < Bytes;) {
      const int64_t I = Off + int64_t(K);
      Cell *C = find_if(Cells, [&, R = Root](Cell &C) { return C.Root == R && C.Off <= I && I < C.Off + int64_t(C.Bytes); });
      if (C == Cells.end()) {
        Missing = true, ++K;
        continue;
      }
      if (!C->Known && !certain(C->If))
        return fail("reads what only some turns have written");
      Found = true;
      const unsigned Lo = unsigned(I - C->Off), Len = std::min(C->Bytes - Lo, Bytes - K);
      Parts.push_back(T.ext(C->Val, 8 * Lo, 8 * Len));
      K += Len;
    }
    if (Missing && Found)
      return fail("memory that is only partly known");
    if (Missing) {
      if (Dead.contains(Root))
        return fail("reads a stack slot before it is written");
      N V = carried(Root, Off, Bytes);
      Cells.push_back({Root, Off, Bytes, V, false});
      return V;
    }
    return T.concat(Parts);
  }
  bool writeCell(N At, N Val) {
    auto [Root, Off] = T.split(At);
    if (farOffset(Off))
      return no("an address offset that is too large");
    const unsigned Bytes = Val->W / 8;
    SmallVector<Cell, 8> Pieces;
    erase_if(Cells, [&, R = Root, O = Off](Cell &C) {
      if (C.Root != R || C.Off + int64_t(C.Bytes) <= O || O + int64_t(Bytes) <= C.Off)
        return false;
      if (C.Off != O || C.Bytes != Bytes)
        for (int64_t I = C.Off; I < C.Off + int64_t(C.Bytes); ++I)
          if (I < O || I >= O + int64_t(Bytes))
            Pieces.push_back({R, I, 1, T.ext(C.Val, 8 * (I - C.Off), 8), C.Written, C.If, C.Known});
      return true;
    });
    append_range(Cells, Pieces);
    Cells.push_back({Root, Off, Bytes, Val, true});
    return true;
  }
  N read(N At, unsigned Bytes) {
    if (!At)
      return nullptr;
    if (At->fixed()) {
      if (!Path) // else perhaps no turn reads it
        Fetched.try_emplace(At, Guards.size(), Bytes);
      return readCell(At, Bytes);
    }
    SmallVector<N, 8> Parts(Bytes, nullptr);
    unsigned Mine = 0;
    auto [Base, Off] = T.split(At);
    for (Write &W : Writes)
      if (const uint64_t D = uint64_t(W.Off) - uint64_t(Off); W.Base == Base && D < Bytes) {
        if (!certain(W.If))
          return fail("reads what only some turns have written");
        Mine += !Parts[D], Parts[D] = W.Val;
      }
    if (Mine)
      return Mine == Bytes ? T.concat(Parts) : fail("reads back only a part of what it wrote");
    N R = T.memory(Op::Load, At, Bytes);
    Rereads |= !Writes.empty();
    Sure->insert(R);
    if (!Path && none_of(Guards, [](const Asked &G) { return G.G.X->Data; }))
      Early.insert(R);
    return R;
  }
  bool write(N At, N Val) {
    if (!At || !Val)
      return false;
    if (At->fixed())
      return writeCell(At, Val);
    if (At->Data)
      return no("data decides where the loop writes");
    auto [Base, Off] = T.split(At);
    for (unsigned I = 0; I < Val->W / 8; ++I) {
      N A = T.plus(At, I), V = T.ext(Val, 8 * I, 8);
      auto *Old = find_if(Writes, [&](Write &W) { return W.At == A; });
      if (Old != Writes.end())
        Old->Val = V, Old->Word = Val, Old->Byte = I, Old->If = nullptr;
      else
        Writes.push_back({A, V, Base, int64_t(uint64_t(Off) + I), Val, I});
      if (Writes.size() > 64)
        return no("a turn writes more than 64 bytes");
    }
    return true;
  }

  // -- instructions

  using Phis = SmallVector<std::pair<PHINode *, N>, 8>;

  N compare(CmpInst::Predicate P, N X, N Y) {
    switch (P) {
    case CmpInst::ICMP_EQ: return T.eq(X, Y);
    case CmpInst::ICMP_NE: return T.notOf(T.eq(X, Y));
    case CmpInst::ICMP_ULT: return T.ult(X, Y);
    case CmpInst::ICMP_UGE: return T.notOf(T.ult(X, Y));
    case CmpInst::ICMP_UGT: return T.ult(Y, X);
    case CmpInst::ICMP_ULE: return T.notOf(T.ult(Y, X));
    case CmpInst::ICMP_SLT: return T.slt(X, Y);
    case CmpInst::ICMP_SGE: return T.notOf(T.slt(X, Y));
    case CmpInst::ICMP_SGT: return T.slt(Y, X);
    default: return T.notOf(T.slt(Y, X));
    }
  }
  N extremum(const Instruction *I, Op K, N X, N Y) {
    N R = T.order(K, X, Y);
    if (R->Data || R->isConst() || (R->K != Op::UMin && R->K != Op::UMax && R->K != Op::SMin && R->K != Op::SMax))
      return R;
    // The order of the instruction, not the one in which terms are sorted: a way has to mean the same in every round.
    if (!(R->A[0] == X && R->A[1] == Y) && !(R->A[0] == Y && R->A[1] == X))
      X = R->A[0], Y = R->A[1];
    if (X->isConst())
      std::swap(X, Y); // a constant comes second, and is tried first
    const bool Signed = R->K == Op::SMin || R->K == Op::SMax, Min = R->K == Op::UMin || R->K == Op::SMin;
    N Less = Signed ? T.slt(X, Y) : T.ult(X, Y);
    auto D = decide(I, Less, !Min); // X < Y: the minimum is X. First try the other way
    return D ? (*D == Min ? X : Y) : nullptr;
  }
  void piece(SmallVectorImpl<Piece> &To, N At, unsigned Bytes) {
    auto [Base, Off] = T.split(At);
    To.push_back({Base, Off, Bytes});
  }
  // `baseOf` takes the object that an address belongs to from the one pointer in its formula, and asks LLVM about that one. So a pointer may only get
  // into the formula of an address as its base. For the same reason `inttoptr` is refused, and a pointer that a turn has written as a number.
  N gep(GEPOperator *G) {
    N R = value(G->getPointerOperand());
    SmallMapVector<Value *, APInt, 4> Var;
    APInt Off(64, 0);
    if (!R || !G->getType()->isPointerTy() || !G->collectOffset(DL, 64, Var, Off))
      return fail("an address of another kind");
    const N From = R;
    R = T.add(R, T.num(Off));
    for (auto &[V, K] : Var) {
      N X = value(V);
      if (!X)
        return nullptr;
      if (const char *No = PointerGuard::refuseIndex(X))
        return fail(No);
      X = X->W > 64 ? T.ext(X, 0, 64) : wider(X, 64, /*Signed=*/true);
      R = T.add(R, T.times(X, K));
    }
    if (const char *No = PointerGuard::refuseSum(From, R))
      return fail(No);
    return R;
  }
  // The result, and one bit that says whether it is not the true one.
  std::pair<N, N> checked(Intrinsic::ID Id, N X, N Y) {
    const unsigned W = X->W;
    N Zero = T.num(W, 0);
    auto Differ = [&](N A, N B) { return T.both(Op::Xor, A, B); };
    switch (Id) {
    case Intrinsic::uadd_with_overflow: {
      N S = T.add(X, Y);
      if (X->Data || Y->Data)
        return {S, T.ult(S, X)};
      return {S, Y->Turns ? T.ult(T.sub(T.num(APInt::getAllOnes(W)), X), Y) : T.ult(T.sub(T.num(APInt::getAllOnes(W)), Y), X)}; // for `countable`
    }
    case Intrinsic::usub_with_overflow: return {T.sub(X, Y), T.ult(X, Y)};
    case Intrinsic::sadd_with_overflow: {
      N S = T.add(X, Y);
      return {S, T.slt(T.both(Op::And, Differ(X, S), Differ(Y, S)), Zero)};
    }
    case Intrinsic::ssub_with_overflow: {
      N S = T.sub(X, Y);
      return {S, T.slt(T.both(Op::And, Differ(X, Y), Differ(X, S)), Zero)};
    }
    case Intrinsic::umul_with_overflow:
    case Intrinsic::smul_with_overflow: {
      if (W > 32)
        break;
      const bool Signed = Id == Intrinsic::smul_with_overflow;
      N P = Signed ? T.mul(T.sext(X, 2 * W), T.sext(Y, 2 * W)) : T.mul(T.zext(X, 2 * W), T.zext(Y, 2 * W)), S = T.ext(P, 0, W);
      return {S, T.notOf(T.eq(P, Signed ? T.sext(S, 2 * W) : T.zext(S, 2 * W)))};
    }
    default: break;
    }
    return {fail("a checked operation of another kind"), nullptr};
  }
  N bitop(const Instruction &I, N X, N Y) { // see evis_vec_bitops.cpp. None of them can trap, so they may stand on a way that a turn does not take
    std::string No;
    auto O = detail::surveyBitopsOp(I, No);
    if (!O)
      return fail(No);
    const Op K = ir::bitop(O->Kind);
    if (O->Kind >= detail::BitopKind::UDiv)
      return T.make(K, O->Width, {X}, O->Divisor);
    return O->Kind >= detail::BitopKind::UAddSat ? T.make(K, O->Width, {X, Y}) : T.make(K, O->Width, {X});
  }
  // A function in place of its call: evis_vec_callee_inline.cpp goes through it, and whatever it comes across is done here.
  struct Lent final : detail::TurnHost {
    Walker &W;
    explicit Lent(Walker &W) : W(W) {}
    static N of(Term X) { return static_cast<N>(X); }
    static Ends plain(const Phis &P) { return Ends(P.begin(), P.end()); }
    bool no(const Twine &X) override { return W.no(X); }
    Term value(Value *V) override { return W.value(V); }
    bool bound(const Value *V) const override { return W.Env.contains(const_cast<Value *>(V)); }
    void bind(Value *V, Term X) override {
      if (X)
        W.Env[V] = of(X);
      else
        W.Env.erase(V);
    }
    bool step(Instruction &I) override { return W.step(I); }
    bool arrive(BasicBlock *B, BasicBlock *From, Ends &Now) override {
      Phis P;
      const bool Done = W.arrive(B, From, P);
      Now = plain(P);
      return Done;
    }
    Term known(Term X) override { return W.known(of(X)); }
    const APInt *number(Term X) const override { return of(X)->isConst() ? &of(X)->C[0] : nullptr; }
    bool data(Term X) const override { return of(X)->Data; }
    Term is(Term X, const APInt &K) override { return W.T.eq(of(X), W.T.num(K)); }
    Term either(Term X, Term Y) override { return W.T.both(Op::Or, of(X), of(Y)); }
    std::optional<bool> decide(const Instruction *I, Term X) override { return W.decide(I, of(X), true); }
    bool fork(Term X, function_ref<bool(Ends &)> Yes, function_ref<bool(Ends &)> No, Ends &Last) override {
      auto Walk = [](function_ref<bool(Ends &)> Go, Phis &P) {
        Ends E;
        if (!Go(E))
          return false;
        for (auto &[Phi, V] : E)
          P.push_back({Phi, of(V)});
        return true;
      };
      Phis P;
      const bool Done = W.fork(of(X), [&](Phis &Q) { return Walk(Yes, Q); }, [&](Phis &Q) { return Walk(No, Q); }, P);
      Last = plain(P);
      return Done;
    }
  };
  bool step(Instruction &I) {
    if (++Executed > 2000 || ++Work > 40000)
      return no("a turn is too long");
    if (I.isTerminator() || isa<PHINode>(I) || I.isDebugOrPseudoInst())
      return true;
    bool Ok = false;
    N X = compute(I, Ok);
    if (X)
      Env[&I] = X;
    return X || Ok || no(Twine("an instruction: ") + I.getOpcodeName());
  }
  N call(CallBase &C, bool &Ok) {
    auto *I = dyn_cast<IntrinsicInst>(&C);
    if (!I) {
      Lent Me(*this);
      N R = nullptr;
      Ok = CalleeInliner::call(C, Me, R);
      if (!Ok)
        return nullptr;
      Callees.insert(C.getCalledFunction());
      return R; // null if it returns nothing
    }
    auto Arg = [&](unsigned K) { return value(I->getArgOperand(K)); };
    switch (I->getIntrinsicID()) {
    case Intrinsic::assume: // a promise of the program is no fact here
    case Intrinsic::experimental_noalias_scope_decl:
    case Intrinsic::sideeffect: Ok = true; return nullptr;
    case Intrinsic::lifetime_start:
    case Intrinsic::lifetime_end: {
      N At = value(I->getArgOperand(I->arg_size() - 1));
      if (!At || At->K != Op::Sym)
        return fail("the lifetime of something unusual");
      erase_if(Cells, [&](Cell &X) {
        if (X.Root == At)
          Gone.push_back(X);
        return X.Root == At;
      });
      Dead.insert(At);
      Ok = true;
      return nullptr;
    }
    case Intrinsic::memcpy:
    case Intrinsic::memmove: {
      N To = Arg(0), From = Arg(1), Len = Arg(2);
      if (!To || !From || !Len || !Len->isConst() || Len->C[0].ugt(64) || cast<MemIntrinsic>(I)->isVolatile())
        return fail("copies a block whose size is not known or large");
      SmallVector<N, 16> Bytes;
      const unsigned Size = Len->C[0].getZExtValue();
      for (unsigned K = 0; K < Size;) { // whole words where the source has them
        N V = nullptr;
        if (From->fixed()) {
          auto [Root, Off] = T.split(T.plus(From, K));
          for (Cell &X : Cells)
            if (X.Root == Root && X.Off == Off && K + X.Bytes <= Size && (X.Known || certain(X.If)))
              V = X.Val;
        }
        if (!V)
          V = read(T.plus(From, K), 1);
        if (!V)
          return nullptr;
        Bytes.push_back(V);
        K += V->W / 8;
      }
      unsigned K = 0;
      for (N V : Bytes) {
        if (!write(T.plus(To, K), V))
          return nullptr;
        K += V->W / 8;
      }
      piece(Numbers, To, Size);
      Ok = true;
      return nullptr;
    }
    case Intrinsic::memset: {
      N To = Arg(0), With = Arg(1), Len = Arg(2);
      if (!To || !With || !Len || !Len->isConst() || Len->C[0].ugt(64) || cast<MemIntrinsic>(I)->isVolatile())
        return fail("fills a block whose size is not known or large");
      const unsigned Size = Len->C[0].getZExtValue();
      for (unsigned K = 0; K < Size; ++K)
        if (!write(T.plus(To, K), With))
          return nullptr;
      piece(Numbers, To, Size);
      Ok = true;
      return nullptr;
    }
    default: break;
    }
    N X = I->arg_size() ? Arg(0) : nullptr, Y = I->arg_size() > 1 ? Arg(1) : nullptr;
    if (isa<WithOverflowInst>(I)) {
      if (!X || !Y)
        return nullptr;
      const auto R = checked(I->getIntrinsicID(), X, Y);
      if (R.first)
        Pairs[I] = R, Ok = true;
      return nullptr;
    }
    const unsigned W = bits(I->getType());
    if (!X || !W)
      return fail("a call of " + Intrinsic::getBaseName(I->getIntrinsicID()));
    const bool Fp = I->getType()->isFloatTy() || I->getType()->isDoubleTy();
    switch (I->getIntrinsicID()) {
    case Intrinsic::umin: return Y ? extremum(I, Op::UMin, X, Y) : nullptr;
    case Intrinsic::umax: return Y ? extremum(I, Op::UMax, X, Y) : nullptr;
    case Intrinsic::smin: return Y ? extremum(I, Op::SMin, X, Y) : nullptr;
    case Intrinsic::smax: return Y ? extremum(I, Op::SMax, X, Y) : nullptr;
    case Intrinsic::usub_sat:
    case Intrinsic::uadd_sat:
    case Intrinsic::sadd_sat:
    case Intrinsic::ssub_sat: return Y ? bitop(*I, X, Y) : nullptr;
    case Intrinsic::bitreverse:
    case Intrinsic::ctlz:
    case Intrinsic::cttz: return bitop(*I, X, nullptr);
    case Intrinsic::abs: return X->Data ? T.order(Op::SMax, X, T.sub(T.num(W, 0), X)) : fail("a count without its sign");
    case Intrinsic::bswap: {
      SmallVector<N, 8> P;
      for (unsigned K = W; K; K -= 8)
        P.push_back(T.ext(X, K - 8, 8));
      return T.concat(P);
    }
    case Intrinsic::fshl:
    case Intrinsic::fshr: {
      N By = Arg(2);
      if (!Y || !By || !By->isConst())
        return fail("a rotation by a variable");
      unsigned S = By->C[0].urem(W);
      if (I->getIntrinsicID() == Intrinsic::fshr)
        S = (W - S) % W;
      if (!S)
        return I->getIntrinsicID() == Intrinsic::fshl ? X : Y;
      return T.both(Op::Or, T.shl(X, T.num(W, S)), T.lshr(Y, T.num(W, W - S)));
    }
    case Intrinsic::fabs: return Fp ? T.both(Op::And, X, T.num(APInt::getSignedMaxValue(W))) : nullptr;
    case Intrinsic::copysign:
      return Fp && Y ? T.both(Op::Or, T.both(Op::And, X, T.num(APInt::getSignedMaxValue(W))), T.both(Op::And, Y, T.num(APInt::getSignMask(W)))) : nullptr;
    case Intrinsic::sqrt: return Fp ? T.make(Op::FSqrt, W, {X}) : nullptr;
    case Intrinsic::fmuladd: // LLVM leaves open whether this rounds once or twice. With FMA the code generator rounds once, and then the lanes do the same
    case Intrinsic::fma: {
      // Without FMA the code generator rounds a fmuladd twice, and each lane of a fma would be a call of a library.
      if (!TargetFeatures::of(F).has(Feat_FMA) || !TargetFeatures::of(*I->getFunction()).has(Feat_FMA))
        return fail("a call of " + Intrinsic::getBaseName(I->getIntrinsicID()) + ", and a processor without FMA");
      N Z = Arg(2);
      return Fp && Y && Z ? T.make(Op::FMA, W, {X, Y, Z}) : nullptr;
    }
    default: return fail("a call of " + Intrinsic::getBaseName(I->getIntrinsicID()));
    }
  }
  N compute(Instruction &I, bool &Ok) {
    if (auto *X = dyn_cast<LoadInst>(&I)) {
      const unsigned W = bits(X->getType()), Bytes = W ? (W + 7) / 8 : 0;
      if (!W || !X->isSimple())
        return fail("a load of an unusual kind");
      N At = value(X->getPointerOperand()), V = read(At, Bytes);
      if (V && X->getType()->isPointerTy())
        piece(Pointers, At, Bytes);
      return V ? T.ext(V, 0, W) : nullptr;
    }
    if (auto *X = dyn_cast<StoreInst>(&I)) {
      const unsigned W = bits(X->getValueOperand()->getType());
      if (!W || !X->isSimple())
        return fail("a store of an unusual kind");
      N V = value(X->getValueOperand()), At = value(X->getPointerOperand());
      Ok = V && write(At, T.zext(V, alignTo(W, 8)));
      if (Ok && !X->getValueOperand()->getType()->isPointerTy())
        piece(Numbers, At, alignTo(W, 8) / 8);
      return nullptr;
    }
    if (auto *X = dyn_cast<GEPOperator>(&I))
      return gep(X);
    if (auto *X = dyn_cast<CallBase>(&I))
      return call(*X, Ok);
    if (auto *X = dyn_cast<ExtractValueInst>(&I)) {
      auto It = Pairs.find(X->getAggregateOperand());
      if (It == Pairs.end() || X->getNumIndices() != 1)
        return fail("a part of something else than a checked operation");
      return X->getIndices()[0] ? It->second.second : It->second.first;
    }
    const unsigned W = bits(I.getType());
    if (!W)
      return fail(Twine("an instruction of another type: ") + I.getOpcodeName());
    if (isa<FreezeInst>(I)) { // every load of the new code is frozen
      N X = value(I.getOperand(0));
      return X && X->Shifts ? fail("a freeze of a shift that may have no value") : X;
    }
    if (auto *X = dyn_cast<SelectInst>(&I)) {
      N C = value(X->getCondition());
      if (!C)
        return nullptr;
      C = known(C);
      if (!C->Data) {
        auto D = decide(&I, C, true);
        return D ? value(*D ? X->getTrueValue() : X->getFalseValue()) : nullptr;
      }
      N A = value(X->getTrueValue()), B = value(X->getFalseValue());
      return A && B ? T.select(C, A, B) : nullptr;
    }
    N X = value(I.getOperand(0)), Y = I.getNumOperands() > 1 ? value(I.getOperand(1)) : nullptr;
    if (!X || (I.getNumOperands() > 1 && !Y) || I.getNumOperands() > 2)
      return fail(Twine("an instruction: ") + I.getOpcodeName());
    if (Path && I.isShift() && T.top(Y).uge(W)) {
      // A shift by too much has no value. On this way that does not happen, but a block shifts in every turn: there it has to give
      // some number, or it would spoil the choice behind it.
      if (Y->isConst() || !isPowerOf2_32(W))
        return fail("a shift by too much on one of two ways");
      Y = T.both(Op::And, Y, T.num(W, W - 1));
    }
    if (auto *C = dyn_cast<ICmpInst>(&I))
      return compare(C->getPredicate(), X, Y);
    if (auto *C = dyn_cast<FCmpInst>(&I))
      return T.make(Op::FCmp, 1, {X, Y}, APInt(32, unsigned(C->getPredicate())));
    switch (I.getOpcode()) {
    case Instruction::Add: return T.add(X, Y);
    case Instruction::Sub: return T.sub(X, Y);
    case Instruction::Mul: return T.mul(X, Y);
    case Instruction::And: return T.both(Op::And, X, Y);
    case Instruction::Or:
      // For a counter whose low bits are free an `or` is an `add`.
      if (cast<PossiblyDisjointInst>(&I)->isDisjoint() && !X->Data && !Y->Data && W > 1)
        return T.add(X, Y);
      return T.both(Op::Or, X, Y);
    case Instruction::Xor:
      // ~x is -1 - x, and as such a counter that goes down.
      if (Y->isConst() && Y->C[0].isAllOnes() && !X->Data && W > 1)
        return T.sub(Y, X);
      return T.both(Op::Xor, X, Y);
    case Instruction::UDiv:
    case Instruction::URem:
    case Instruction::SDiv:
    case Instruction::SRem: return bitop(I, X, Y);
    case Instruction::Shl: return T.shl(X, Y);
    case Instruction::LShr: return T.lshr(X, Y);
    case Instruction::AShr: return T.ashr(X, Y);
    case Instruction::ZExt: return wider(X, W, false);
    case Instruction::SExt: return wider(X, W, true);
    case Instruction::Trunc: return T.ext(X, 0, W);
    case Instruction::IntToPtr: return fail(PointerGuard::refuse(T.D, I));
    case Instruction::PtrToInt:
    case Instruction::PtrToAddr:
    case Instruction::BitCast: return X->W == W ? X : fail("a pointer of another size");
    case Instruction::FAdd: {
      N R = T.make(Op::FAdd, W, {X, Y});
      if (!I.hasAllowReassoc())
        Ordered.insert(R);
      return R;
    }
    case Instruction::FSub: return T.make(Op::FSub, W, {X, Y});
    case Instruction::FMul: return T.make(Op::FMul, W, {X, Y});
    case Instruction::FDiv: return T.make(Op::FDiv, W, {X, Y});
    case Instruction::FNeg: return T.both(Op::Xor, X, T.num(APInt::getSignMask(W)));
    case Instruction::FPExt: return T.make(Op::FPExt, W, {X});
    case Instruction::FPTrunc: return T.make(Op::FPTrunc, W, {X});
    case Instruction::SIToFP: return X->W >= 8 && X->W <= 32 ? T.make(Op::SIToFP, W, {X->W < 32 ? T.sext(X, 32) : X}) : fail("a conversion");
    case Instruction::UIToFP: return X->W >= 8 && X->W < 32 ? T.make(Op::SIToFP, W, {T.zext(X, 32)}) : fail("a conversion");
    default: return fail(Twine("an instruction: ") + I.getOpcodeName());
    }
  }

  // -- ways that data chooses

  // The first block that every way from B to the end of the turn goes through; the header stands for that end. Ways out of the loop and cold ones
  // do not count. Null if there is a loop inside.
  BasicBlock *join(BasicBlock *B) {
    if (Tangled)
      return nullptr;
    if (After.empty()) {
      BasicBlock *H = L.getHeader();
      DenseMap<BasicBlock *, unsigned> Rank; // smaller for what comes later
      Rank[H] = 0;
      SmallPtrSet<BasicBlock *, 16> Open;
      Open.insert(H);
      SmallVector<std::pair<BasicBlock *, unsigned>, 16> Stack{{H, 0}};
      while (!Stack.empty()) {
        BasicBlock *X = Stack.back().first;
        Instruction *E = X->getTerminator();
        if (Stack.back().second < E->getNumSuccessors()) {
          BasicBlock *Y = E->getSuccessor(Stack.back().second++);
          if (Y == H || !stays(Y) || Rank.contains(Y))
            continue;
          if (!Open.insert(Y).second) { // a circle that LLVM does not call a loop
            After.clear(), Tangled = true;
            return nullptr;
          }
          Stack.push_back({Y, 0});
          continue;
        }
        BasicBlock *R = nullptr;
        for (BasicBlock *Y : successors(X)) {
          if (!stays(Y) || (Y != H && !After.lookup(Y)))
            continue;
          if (!R)
            R = Y;
          while (R != Y) {
            BasicBlock *&Later = Rank.lookup(R) > Rank.lookup(Y) ? R : Y;
            BasicBlock *Next = After.lookup(Later);
            if (!Next) {
              After.clear(), Tangled = true;
              return nullptr;
            }
            Later = Next;
          }
        }
        After[X] = R;
        if (X != H) {
          const unsigned Next = Rank.size();
          Rank[X] = Next;
        }
        Stack.pop_back();
      }
    }
    return After.lookup(B);
  }

  // LLVM moves the last thing that both ways do behind the place where they meet. A store there has an address that depends on the
  // way; then both ways go on by themselves to the end.
  bool steers(BasicBlock *B) {
    SmallVector<Instruction *, 16> Open;
    SmallPtrSet<Instruction *, 16> Seen;
    for (PHINode &P : B->phis())
      if (!P.hasConstantOrUndefValue())
        Open.push_back(&P);
    while (!Open.empty()) {
      Instruction *I = Open.pop_back_val();
      for (User *U : I->users()) {
        auto *J = cast<Instruction>(U);
        if (auto *St = dyn_cast<StoreInst>(J); St && St->getPointerOperand() == I && L.contains(St))
          return true;
        if (isa<GetElementPtrInst, CastInst, BinaryOperator>(J) && L.contains(J) && Seen.insert(J).second)
          Open.push_back(J);
      }
    }
    return false;
  }

  // What two ways left behind, chosen by X. A place that only one of them writes keeps the condition with it: no block may write it in the other turns, not even
  // what is there already, because another thread may use it, or it may be constant.
  bool merge(N X, const Doings &A, const Doings &B) {
    Doings R;
    for (const Doings *D : {&A, &B}) {
      R.Dead.insert(D->Dead.begin(), D->Dead.end());
      append_range(R.Gone, D->Gone);
    }
    auto When = [&](N InA, N InB) -> N { // null for all turns
      N C = T.select(X, InA, InB);
      return C->isConst(1) ? nullptr : C;
    };
    auto Does = [&](bool Written, N If) { return !Written ? T.bit(false) : If ? If : T.bit(true); };
    auto Near = [](const Doings &D, const Cell &C) {
      auto *I = find_if(D.Cells, [&](const Cell &Y) { return Y.Root == C.Root && Y.Off < C.Off + C.Bytes && C.Off < Y.Off + Y.Bytes; });
      return I == D.Cells.end() ? nullptr : I;
    };
    for (const bool InB : {false, true})
      for (const Cell &C : InB ? B.Cells : A.Cells) {
        const Cell *D = Near(InB ? A : B, C);
        if (D && InB)
          continue; // it was dealt with
        if (D && (D->Off != C.Off || D->Bytes != C.Bytes))
          return no("two ways use some state in different pieces");
        N Val = C.Val, Other = D && D->Known ? D->Val : nullptr;
        bool Is = C.Known;
        if (!D && C.Written) // the other way has not looked at it. If anybody has, then it is what the turn began with
          if (auto I = slotAt(T.plus(C.Root, C.Off), C.Bytes); I && !Dead.contains(C.Root))
            Other = begin(*I);
        const bool Written = C.Written || (D && D->Written);
        if (Other && Is)
          Val = InB ? T.select(X, Other, Val) : T.select(X, Val, Other);
        else if (D && D->Written && C.Written)
          Val = T.select(X, C.Val, D->Val), Is = false; // each one is right where its way wrote it
        else if (Written)
          Is = false, Val = C.Written ? C.Val : D->Val;
        N If = nullptr;
        if (Written) {
          N Mine = Does(C.Written, C.If), Theirs = D ? Does(D->Written, D->If) : T.bit(false);
          If = InB ? When(Theirs, Mine) : When(Mine, Theirs);
        }
        R.Cells.push_back({C.Root, C.Off, C.Bytes, Val, Written, If, Is || !If});
      }
    for (const bool InB : {false, true})
      for (const Write &P : InB ? B.Writes : A.Writes) {
        const auto &Rest = InB ? A.Writes : B.Writes;
        auto *Q = find_if(Rest, [&](const Write &Y) { return Y.At == P.At; });
        if (Q != Rest.end() && InB)
          continue;
        Write Both = P;
        if (Q == Rest.end())
          Both.If = InB ? When(T.bit(false), Does(true, P.If)) : When(Does(true, P.If), T.bit(false));
        else {
          Both.If = When(Does(true, P.If), Does(true, Q->If));
          Both.Val = T.select(X, P.Val, Q->Val);
          if (P.Byte == Q->Byte && P.Word->W == Q->Word->W)
            Both.Word = T.select(X, P.Word, Q->Word);
          else
            Both.Word = Both.Val, Both.Byte = 0;
        }
        R.Writes.push_back(Both);
      }
    static_cast<Doings &>(*this) = std::move(R);
    return true;
  }

  // Both ways, one after the other, and then the choice between them. A turn does one of the two: half of the instructions count.
  bool fork(N X, function_ref<bool(Phis &)> Yes, function_ref<bool(Phis &)> No, Phis &Last) {
    if (++Forks > 32)
      return no("data decides too often");
    const Doings Before = *this;
    const Facts Outer = Here;
    const N Come = Path;
    SmallPtrSet<N, 16> *Certain = Sure, Loads[2];
    const unsigned Start = Executed;
    unsigned Steps = 0;
    Doings Left[2];
    Phis Got[2];
    for (unsigned I : {0u, 1u}) {
      N C = I ? T.notOf(X) : X;
      static_cast<Doings &>(*this) = Before;
      Here = Outer, Path = Come ? T.both(Op::And, Come, C) : C, Sure = &Loads[I], Executed = Start;
      KnownMemo.clear();
      learn(X, !I);
      if (!(I ? No : Yes)(Got[I]))
        return false;
      Left[I] = *this, Steps += Executed - Start;
    }
    Here = Outer, Path = Come, Sure = Certain, Executed = Start + Steps / 2;
    KnownMemo.clear();
    for (N Load : Loads[0])
      if (Loads[1].contains(Load))
        Sure->insert(Load);
    Last.clear();
    for (unsigned I = 0; I < Got[0].size(); ++I)
      Last.push_back({Got[0][I].first, T.select(X, Got[0][I].second, Got[1][I].second)});
    return merge(X, Left[0], Left[1]);
  }

  bool arrive(BasicBlock *B, BasicBlock *Prev, Phis &Now) {
    Now.clear();
    for (PHINode &P : B->phis()) {
      Value *V = P.getIncomingValueForBlock(Prev);
      const unsigned W = bits(P.getType());
      if (!W) {
        if (isa<UndefValue>(V))
          continue;
        return no("a value of a type that is not handled");
      }
      N X = isa<UndefValue>(V) ? T.make(Op::Sym, W, {}, {}, V) : value(V);
      if (!X)
        return false;
      Now.push_back({&P, X});
    }
    return true;
  }

  // One of several blocks behind From, each with its condition; the last one is what is left.
  bool pick(ArrayRef<std::pair<BasicBlock *, N>> Ways, BasicBlock *From, BasicBlock *Join, Phis &Last) {
    auto Go = [&](Phis &P) { return walk(Ways[0].first, From, Join, P); };
    auto Other = [&](Phis &P) { return pick(Ways.drop_front(), From, Join, P); };
    if (Ways.size() == 1)
      return Go(Last);
    N X = known(Ways[0].second);
    if (X->isConst())
      return X->isConst(1) ? Go(Last) : Other(Last);
    return fork(X, Go, Other, Last);
  }

  // Where a turn goes from the end of B: one block, or several between which data decides.
  bool next(BasicBlock *B, BasicBlock *&Next, SmallVectorImpl<std::pair<BasicBlock *, N>> &Ways) {
    Instruction *E = B->getTerminator();
    if (isa<UncondBrInst>(E)) {
      Next = E->getSuccessor(0);
      return true;
    }
    if (auto *C = dyn_cast<CondBrInst>(E)) {
      N X = value(C->getCondition());
      if (!X)
        return false;
      X = known(X);
      BasicBlock *Yes = E->getSuccessor(0), *No = E->getSuccessor(1);
      const bool InYes = stays(Yes), InNo = stays(No);
      if (X->isConst()) {
        Next = X->isConst(1) ? Yes : No;
        passed(X->isConst(1) ? No : Yes, X);
      } else if (InYes != InNo) {
        Next = InYes ? Yes : No;
        return avoid(InYes ? No : Yes, X, InYes);
      } else if (!InYes)
        return no("a turn that always leaves");
      else if (X->Data)
        Ways.assign({{Yes, X}, {No, nullptr}});
      else {
        auto D = decide(E, X, true);
        if (!D)
          return false;
        Next = *D ? Yes : No;
      }
      return true;
    }
    if (auto *C = dyn_cast<SwitchInst>(E)) {
      N X = value(C->getCondition());
      if (!X)
        return false;
      if (X->isConst()) {
        Next = C->findCaseValue(ConstantInt::get(E->getContext(), X->C[0]))->getCaseSuccessor();
        return true;
      }
      if (C->getNumCases() > 16)
        return no("a large switch");
      MapVector<BasicBlock *, N> To;
      for (auto &Case : C->cases()) {
        N Is = T.eq(X, T.num(Case.getCaseValue()->getValue()));
        N &Any = To[Case.getCaseSuccessor()];
        Any = Any ? T.both(Op::Or, Any, Is) : Is;
      }
      N Rest = T.bit(true); // none of the cases
      for (auto &[Block, Is] : To)
        Rest = T.both(Op::And, Rest, T.notOf(Is));
      BasicBlock *Default = C->getDefaultDest();
      const bool Stays = stays(Default), Nobody = isa<UnreachableInst>(Default->getFirstNonPHIOrDbg());
      SmallSetVector<BasicBlock *, 4> On;
      for (BasicBlock *Y : successors(B))
        if (stays(Y))
          On.insert(Y);
      if (!X->Data && On.size() != 1)
        return no("a switch that data does not decide");
      if (!Stays && !Nobody && !avoid(Default, Rest, false))
        return false;
      for (auto &[Block, Is] : To)
        if (!stays(Block)) {
          if (!avoid(Block, Is, false))
            return false;
        } else if (Block != Default)
          Ways.push_back({Block, Is});
      if (Stays)
        Ways.push_back({Default, nullptr});
      if (Ways.empty())
        return no("a turn that always leaves");
      if (Ways.size() == 1)
        Next = Ways[0].first, Ways.clear();
      return true;
    }
    return no(Twine("ends a block: ") + E->getOpcodeName());
  }

  // From B, where the turn comes from Prev, to the beginning of Join. `Last`: the phis of Join.
  bool walk(BasicBlock *B, BasicBlock *Prev, BasicBlock *Join, Phis &Last) {
    Phis Now;
    if (Prev && !arrive(B, Prev, Now))
      return false;
    for (bool Began = Prev;; Began = true) {
      if (Began && B == Join) {
        Last = std::move(Now);
        return true;
      }
      if (Began && B == L.getHeader())
        return no("a turn that ends on one of two ways");
      for (auto &[P, X] : Now)
        Env[P] = X;
      for (Instruction &I : *B)
        if (!isa<PHINode>(I) && !I.isTerminator() && !I.isDebugOrPseudoInst() && !step(I))
          return false;
      if (++Executed > 2000 || ++Work > 40000)
        return no("a turn is too long");
      BasicBlock *Next = nullptr;
      SmallVector<std::pair<BasicBlock *, N>, 4> Ways;
      if (!next(B, Next, Ways))
        return false;
      if (!Ways.empty()) {
        BasicBlock *To = join(B);
        if (!To)
          return no("data decides between two ways through a loop with a loop inside");
        if (To != Join && steers(To))
          return pick(Ways, B, Join, Last);
        if (!pick(Ways, B, To, Now))
          return false;
        B = To;
        continue;
      }
      if (!stays(Next)) {
        Undecided = true;
        return no("this way leaves the loop");
      }
      if (!arrive(Next, B, Now))
        return false;
      B = Next;
    }
  }

  // One turn along the chosen way, from the present forms of the slots.
  bool run() {
    static_cast<Doings &>(*this) = Doings();
    Env.clear(), Pairs.clear(), Guards.clear(), Known.clear(), KnownMemo.clear(), Met.clear(), Looked.clear(), Real.clear(), Early.clear(), Fetched.clear(), Callees.clear();
    Numbers.clear(), Pointers.clear(), Ordered.clear();
    Path = nullptr, Here.clear(), Sure = &Real, Forks = 0, Leads = nullptr, Rereads = false;
    Why.clear(), Undecided = Usual = false, Executed = Avoided = 0;
    for (unsigned I = 0; I < Slots.size(); ++I) {
      Slot &S = Slots[I];
      if (!S.P)
        continue;
      if (!S.First) {
        const unsigned W = bits(S.P->getType());
        if (!W)
          return no("a carried value of a type that is not handled");
        Value *V = S.P->getIncomingValueForBlock(L.getLoopPredecessor());
        S.First = Symbols ? T.make(Op::Sym, W, {}, {}, S.P) : isa<UndefValue>(V) ? T.make(Op::Sym, W, {}, {}, V) : outer(V);
        S.Symbol = T.make(Op::Start, W, {}, APInt(32, I));
      }
      Env[S.P] = begin(I);
    }
    Phis Last;
    if (!walk(L.getHeader(), nullptr, L.getHeader(), Last))
      return false;
    for (auto &[P, X] : Last)
      find_if(Slots, [&, P = P](Slot &S) { return S.P == P; })->Now = X;
    for (Slot &S : Slots)
      if (!S.P) {
        S.Now = readCell(S.At, S.Bytes);
        if (!S.Now)
          return false;
      }
    for (const Piece &X : Pointers)
      if (any_of(Numbers, [&](const Piece &Y) { return X.Base == Y.Base && (uint64_t(X.Off) - uint64_t(Y.Off) < Y.Bytes || uint64_t(Y.Off) - uint64_t(X.Off) < X.Bytes); }))
        return no("a pointer that was written as a number");
    return true;
  }

  // -- carried values that only some turns change

  // In which turns X is S + Unit, if it is S in the others. Null: it is something else. Unit is 0 until one of them has been seen.
  N moved(N X, N S, APInt &Unit) {
    DenseMap<N, N> Memo;
    auto Step = [&](const APInt &By) {
      if (Unit.isZero())
        Unit = By;
      return Unit == By;
    };
    auto Moved = [&](auto &&Self, N X) -> N {
      if (X == S)
        return T.bit(false);
      if (auto It = Memo.find(X); It != Memo.end())
        return It->second;
      const Lin D = T.lin(T.sub(X, S));
      if (D.T.empty())
        return Memo[X] = Step(D.C) ? T.bit(true) : nullptr;
      if (D.C.isZero() && D.T.size() == 1 && D.T[0].first->K == Op::ZExt && D.T[0].first->A[0]->W == 1 && !D.T[0].first->Open) // len += c as usize
        return Memo[X] = Step(D.T[0].second) ? D.T[0].first->A[0] : nullptr;
      if (X->K != Op::Select || X->A[0]->Open)
        return Memo[X] = nullptr;
      N Yes = Self(Self, X->A[1]), No = Yes ? Self(Self, X->A[2]) : nullptr;
      return Memo[X] = Yes && No ? T.select(X->A[0], Yes, No) : nullptr;
    };
    return Moved(Moved, X);
  }

  struct Part {
    N Lane = nullptr, Mask = nullptr; // no Lane: the carried value as it is. No Mask: in all turns
  };
  N fold(ReduceOp K, N X, N Y) {
    switch (K) {
    case ReduceOp::Add: return T.add(X, Y);
    case ReduceOp::Xor: return T.both(Op::Xor, X, Y);
    case ReduceOp::Or: return T.both(Op::Or, X, Y);
    case ReduceOp::And: return T.both(Op::And, X, Y);
    case ReduceOp::UMin: return T.order(Op::UMin, X, Y);
    case ReduceOp::UMax: return T.order(Op::UMax, X, Y);
    case ReduceOp::SMin: return T.order(Op::SMin, X, Y);
    case ReduceOp::SMax: return T.order(Op::SMax, X, Y);
    case ReduceOp::FAddReassoc: return T.make(Op::FAdd, X->W, {X, Y});
    case ReduceOp::None: break;
    }
    return nullptr;
  }
  // Is X = A op Lane for floating-point numbers, in the turns of Mask and A in the others? Then the turns can be added up in the order of the loop. A turn may do only one such step, or
  // the same one on both sides of a choice: nothing is regrouped here. A has to stand in front. That is where LLVM's Reassociate puts it, and which one of two NaNs comes out depends on it.
  std::optional<Part> inOrder(N X, N A, Op K) {
    if (X == A)
      return Part();
    if (!X->Open)
      return std::nullopt;
    if (X->K == K)
      return X->A[0] == A && !X->A[1]->Open ? std::optional(Part{X->A[1]}) : std::nullopt;
    if (X->K != Op::Select || X->A[0]->Open)
      return std::nullopt;
    const auto P = inOrder(X->A[1], A, K), Q = P ? inOrder(X->A[2], A, K) : std::nullopt;
    if (!P || !Q)
      return std::nullopt;
    auto When = [&](const Part &Y) { return !Y.Lane ? T.bit(false) : Y.Mask ? Y.Mask : T.bit(true); };
    N C = X->A[0], Mask = T.select(C, When(*P), When(*Q));
    return Part{!P->Lane ? Q->Lane : !Q->Lane ? P->Lane : T.select(C, P->Lane, Q->Lane), Mask->isConst(1) ? nullptr : Mask};
  }
  static APInt neutral(ReduceOp K, unsigned W) { return K == ReduceOp::FAddReassoc ? APInt::getSignMask(W) : identity(K, W); }
  // Is X = K(A, Lane), in the turns of Mask and A in the others, for a Lane that knows nothing of any carried value?
  std::optional<Part> peel(N X, N A, ReduceOp K) {
    DenseMap<N, std::optional<Part>> Memo;
    auto Peel = [&](auto &&Self, N X) -> std::optional<Part> {
      if (X == A)
        return Part();
      if (!X->Open)
        return std::nullopt;
      if (auto It = Memo.find(X); It != Memo.end())
        return It->second;
      auto Keep = [&](std::optional<Part> R) {
        Memo[X] = R;
        return R;
      };
      if (X->K == Op::Select) {
        N C = X->A[0];
        if (C->Open)
          return Keep(std::nullopt);
        auto P = Self(Self, X->A[1]), Q = P ? Self(Self, X->A[2]) : std::nullopt;
        if (!P || !Q)
          return Keep(std::nullopt);
        auto When = [&](const Part &Y) { return !Y.Lane ? T.bit(false) : Y.Mask ? Y.Mask : T.bit(true); };
        N Mask = T.select(C, When(*P), When(*Q));
        if (Mask->isConst(1))
          Mask = nullptr;
        return Keep(Part{!P->Lane ? Q->Lane : !Q->Lane ? P->Lane : T.select(C, P->Lane, Q->Lane), Mask});
      }
      N In = nullptr, Rest = nullptr; // the part with A, and everything else
      if (K == ReduceOp::Add) {
        Lin R(APInt(X->W, 0));
        const Lin All = T.lin(X);
        R.C = All.C;
        for (auto &[Y, By] : All.T) {
          if (!Y->Open) {
            R.add(Y, By);
            continue;
          }
          if (In || !By.isOne())
            return Keep(std::nullopt);
          In = Y;
        }
        Rest = T.sum(std::move(R));
      } else {
        static const std::map<ReduceOp, Op> Kinds{{ReduceOp::Xor, Op::Xor}, {ReduceOp::Or, Op::Or}, {ReduceOp::And, Op::And}, {ReduceOp::UMin, Op::UMin},
                                                  {ReduceOp::UMax, Op::UMax}, {ReduceOp::SMin, Op::SMin}, {ReduceOp::SMax, Op::SMax}, {ReduceOp::FAddReassoc, Op::FAdd}};
        if (X->K != Kinds.at(K) || X->A[0]->Open == X->A[1]->Open || Ordered.contains(X))
          return Keep(std::nullopt);
        In = X->A[X->A[0]->Open ? 0 : 1], Rest = X->A[X->A[0]->Open ? 1 : 0];
      }
      if (!In || In == X)
        return Keep(std::nullopt);
      auto P = Self(Self, In);
      if (!P)
        return Keep(std::nullopt);
      if (!P->Lane)
        return Keep(Part{Rest});
      return Keep(Part{fold(K, P->Mask ? T.select(P->Mask, P->Lane, T.num(neutral(K, X->W))) : P->Lane, Rest)});
    };
    return Peel(Peel, X);
  }
  static void starts(N X, SmallPtrSetImpl<N> &To, SmallPtrSetImpl<N> &Seen) {
    if (!X || !X->Open || !Seen.insert(X).second)
      return;
    if (X->K == Op::Start)
      To.insert(X);
    for (N Y : X->A)
      starts(Y, To, Seen);
  }
  // What is neither a counter nor the last one of something. Something that says where the loop writes, or how far it can go, has to be a cursor; else it may be a sum.
  bool settle() {
    SmallPtrSet<N, 8> Stands, Seen;
    for (const Write &W : Writes)
      starts(W.At, Stands, Seen);
    for (const Asked &G : Guards)
      starts(G.G.X, Stands, Seen);
    for (const Cell &C : Cells)
      if (C.Written)
        starts(C.Val, Stands, Seen);
    for (unsigned I = 0; I < Slots.size(); ++I) {
      Slot &S = Slots[I];
      if (Is[I] != Unknown)
        continue;
      const unsigned W = S.Now->W;
      if (Stands.contains(S.Symbol)) {
        APInt Unit(W, 0);
        N Mask = moved(S.Now, S.Symbol, Unit);
        if (!Mask || Mask->Open || Mask->isConst() || Unit.isZero())
          return no(S.P ? "a carried value that says where the loop writes or ends, and does not go up by the same step each time" : "a number in memory that depends on the turns before");
        if (!Unit.isStrictlyPositive() || Unit.ugt(uint64_t(kLongestStep)))
          return no("a cursor that goes back, or in long steps");
        CursorPlan C;
        C.Phi = S.P, C.Unit = Unit.getSExtValue(), C.Mask = Mask;
        S.Cursor = int(Cursors.size()), CursorSlot.push_back(I), Is[I] = Moves;
        Cursors.push_back(C);
      } else {
        std::optional<Part> Found;
        ReductionPlan R;
        R.Phi = S.P, R.Width = W;
        if (S.P && !S.P->getType()->isPointerTy() && W > 1)
          for (ReduceOp K : {ReduceOp::Add, ReduceOp::Xor, ReduceOp::Or, ReduceOp::And, ReduceOp::UMin, ReduceOp::UMax, ReduceOp::SMin, ReduceOp::SMax, ReduceOp::FAddReassoc}) {
            if ((K == ReduceOp::FAddReassoc) != S.P->getType()->isFloatingPointTy())
              continue;
            Found = peel(S.Now, S.Symbol, K), R.Op = K;
            if (Found)
              break;
          }
        if (!Found && S.P && S.P->getType()->isFloatingPointTy() && (W == 32 || W == 64))
          for (auto [K, By] : {std::pair{FAddOrdered, Op::FAdd}, {FSubOrdered, Op::FSub}, {FMulOrdered, Op::FMul}})
            if (auto Y = inOrder(S.Now, S.Symbol, By); Y && Y->Lane) {
              Found = Y, R.Op = K, R.StrictOrder = true;
              break;
            }
        if (!Found) {
          SmallVector<N, 8> Todo{S.Now};
          SmallPtrSet<N, 8> Been;
          while (!Todo.empty())
            if (N X = Todo.pop_back_val(); X->Open && Been.insert(X).second) {
              if (Ordered.contains(X))
                return no("a sum of floating-point numbers, whose order decides how it is rounded");
              append_range(Todo, X->A);
            }
          return no("a carried value that is neither a counter nor a cursor nor a sum");
        }
        R.Lane = Found->Lane, R.Mask = Found->Mask;
        S.Fold = int(Folds.size()), Is[I] = Adds;
        Folds.push_back(R);
      }
      S.Form = S.Symbol;
    }
    return true;
  }

  // The forms of all carried values: each one is tried and then checked by another turn that begins with it.
  bool explain() {
    for (unsigned I = 0; I < Slots.size(); ++I)
      Is[I] = Unknown, Slots[I].Form = nullptr, Slots[I].Cursor = Slots[I].Fold = -1;
    Cursors.clear(), Folds.clear(), CursorSlot.clear();
    for (unsigned Round = 0; Round < 8; ++Round) {
      if (!run())
        return false;
      bool Changed = false, Left = false;
      for (unsigned I = 0; I < Slots.size(); ++I) {
        Slot &S = Slots[I];
        if (Is[I] == Unknown) {
          const Lin D = T.lin(T.sub(S.Now, S.Symbol));
          if (D.T.empty() && D.C.isZero())
            Is[I] = Same, S.Form = S.First;
          else if (D.T.empty())
            Is[I] = Counts, S.Form = T.add(S.First, T.times(T.turn(S.Now->W), D.C));
          else if (!S.Now->Open)
            Is[I] = Last, S.Form = T.later(S.Now, -1);
          else {
            Left = true;
            continue;
          }
          Changed = true;
        } else if (Is[I] == Last) {
          if (S.Now->Open)
            return no("a carried value depends on another one");
          if (N X = T.later(S.Now, -1); X != S.Form)
            S.Form = X, Changed = true;
        } else if (S.Now != (Is[I] == Same ? S.Form : T.later(S.Form, 1)))
          return no("a carried value does not do what it seemed to do");
      }
      if (Changed)
        continue;
      if (Left && !settle())
        return false;
      // The first turn begins with something from outside. That it is what a turn before would have left is nothing one could ask for.
      for (unsigned I = 0; I < Slots.size(); ++I)
        if (Is[I] == Last && (!Slots[I].P || Looked.contains(Slots[I].P)))
          return no("a turn uses what the turn before has left");
      return true;
    }
    return no("the carried values are not explained");
  }
};

// -- the turn, summed up --------------------------------------------------------------------------------------------------------

// The two nested or neighbouring elements [A, A + N) and [B, B + M) of a stream: does a turn read some of what an earlier one wrote?
bool readsBack(int64_t Write, int64_t WBytes, int64_t Read, int64_t RBytes, int64_t Step) {
  const int64_t Gap = int64_t(uint64_t(Write) - uint64_t(Read)), Width = std::abs(Step);
  if (Gap > (int64_t(1) << 40) || Gap < -(int64_t(1) << 40))
    return true; // nobody has such records, and the numbers below stay small
  const int64_t From = Step > 0 ? Gap - RBytes : -Gap - WBytes, To = Step > 0 ? Gap + WBytes : RBytes - Gap;
  const int64_t D = From < Width ? 1 : From / Width + 1; // the first turn after `From`
  return D * Width < To;
}

struct Reader {
  Walker &W;
  Terms &T;
  LoopSite &Site;
  WholeTurn P;
  std::string Why;

  Reader(Walker &W, LoopSite &Site) : W(W), T(W.T), Site(Site) {}

  bool no(const Twine &X) {
    if (Why.empty())
      Why = X.str();
    return false;
  }

  // Root, stride and offset of an address that moves with the turn.
  std::optional<std::tuple<N, int64_t, int64_t>> place(N At) {
    auto M = T.moves(At);
    if (!M || M->second.isZero() || M->second.getSignificantBits() > 16)
      return std::nullopt;
    auto [Root, Off] = T.split(M->first);
    if (Walker::farOffset(Off))
      return std::nullopt;
    return std::tuple{Root, M->second.getSExtValue(), Off};
  }
  // X with something in place of every cursor. `Mask`: all of them have to go up in the same turns, and here is which one of P.Masks says when.
  std::optional<N> withCursors(N X, function_ref<N(const Slot &)> To, int &Mask) {
    SmallPtrSet<N, 4> Stands, Seen;
    Walker::starts(X, Stands, Seen);
    Mask = -1;
    DenseMap<N, N> Memo;
    for (N Y : Stands) {
      const Slot &S = W.Slots[Y->C[0].getZExtValue()];
      if (S.Cursor < 0)
        return std::nullopt;
      const int Mine = int(P.MaskOfCursor[unsigned(S.Cursor)]);
      if (Mask >= 0 && Mask != Mine)
        return std::nullopt;
      Mask = Mine, Memo[Y] = To(S);
    }
    return T.replace(X, [](N) { return nullptr; }, Memo);
  }
  unsigned stream(N Root, int64_t Stride, int Mask) {
    for (unsigned I = 0; I < P.Streams.size(); ++I)
      if (P.Streams[I].Root == Root && P.Streams[I].Stride == Stride && P.MaskOf[I] == Mask)
        return I;
    StreamPlan S;
    S.Root = Root, S.Stride = Stride, S.Lo = INT64_MAX, S.Hi = INT64_MIN;
    P.Streams.push_back(S);
    P.MaskOf.push_back(Mask);
    return P.Streams.size() - 1;
  }
  void cover(unsigned I, int64_t From, int64_t To) { P.Streams[I].Lo = std::min(P.Streams[I].Lo, From), P.Streams[I].Hi = std::max(P.Streams[I].Hi, To); }
  static void block(SmallVectorImpl<WholeTurn::Block> &Blocks, N Root, int64_t Lo, int64_t Hi, bool Written) {
    for (auto &B : Blocks)
      if (B.Root == Root) {
        B.Lo = std::min(B.Lo, Lo), B.Hi = std::max(B.Hi, Hi), B.Written |= Written;
        return;
      }
    Blocks.push_back({Root, Lo, Hi, Written});
  }
  static N bare(N X) { return X->K == Op::ZExt ? X->A[0] : X; }

  // What X is made of. `Asking`: X decides whether the loop goes on, so this belongs to the phase Ask.
  bool visit(N X, bool Asking, SmallPtrSetImpl<N> &Seen) {
    if (!Seen.insert(X).second || X->K == Op::Init)
      return true;
    if (X->K == Op::Start)
      return no(Asking ? "a guard about data that looks at a carried value" : "a turn that computes with how far it has come: a cursor or a sum");
    if (X->K != Op::Load)
      return all_of(X->A, [&](N Y) { return visit(Y, Asking, Seen); });
    N At = X->A[0];
    if (At->Open)
      return no("reads at a place that depends on what the turns before have kept");
    // Does one of these loads read all of it?
    const bool Real = any_of(W.Real, [&](N Y) {
      auto D = T.distance(Y->A[0], At);
      return D && *D >= 0 && uint64_t(*D) + X->W / 8 <= Y->W / 8;
    });
    if (!At->Data) {
      auto Q = place(At);
      if (!Q)
        return no("an address that does not move in steps");
      auto [Root, Stride, Off] = *Q;
      const unsigned S = stream(Root, Stride, -1);
      P.Streams[S].Reads = true, cover(S, Off, Off + X->W / 8);
      P.Where[X] = {S, Off};
      if (Asking)
        P.First.insert(X);
      if (Real)
        return true;
      // Only some turns load it, or it is a value that the turn before has loaded. Those bytes may be read if one of the next turns reads them anyway: the nearest one, `Ahead`.
      constexpr int64_t None = 4;
      int64_t Ahead = None;
      for (N Y : W.Real)
        if (auto R = Y->A[0]->Data ? std::nullopt : place(Y->A[0]); R && std::get<0>(*R) == Root && std::get<1>(*R) == Stride)
          for (int64_t D = 0; D < Ahead; ++D)
            if (const int64_t From = Off - D * Stride - std::get<2>(*R); From >= 0 && From + X->W / 8 <= Y->W / 8)
              Ahead = D;
      if (Ahead == None)
        return no("a value that only some turns load");
      if (Asking || !P.Stop.empty())
        return no("data can end the loop before the turn that reads what this one looks at");
      P.Lookahead = std::max(P.Lookahead, unsigned(Ahead));
      return true;
    }
    if (Asking)
      return no("a guard needs a table, and nothing is looked up before the guards are known");
    if (!Real)
      return no("a table that only some turns look at");
    Lin A = T.lin(At), Base(A.C);
    WholeTurn::Look R{X, nullptr, 0, nullptr, X->W / 8, nullptr};
    for (auto &[Y, K] : A.T) {
      if (Y->fixed())
        Base.add(Y, K);
      else if (R.Index || !Y->Data || K.isNonPositive() || K.ugt(uint64_t(kLongestStep)))
        return no("an address that is not a table and one index");
      else
        R.Index = Y, R.Scale = K.getSExtValue();
    }
    R.Root = T.sum(Base);
    if (!R.Index || PointerGuard::refuseIndex(R.Index) || R.Root->isConst())
      return no("data decides between two pointers");
    for (const Asked &G : W.Guards)
      if (G.G.Kind == Guard::Fact && G.G.Is && G.G.X->K == Op::ULt && G.G.X->A[1]->fixed() && bare(G.G.X->A[0]) == bare(R.Index))
        R.Bound = G.G.X->A[1];
    if (!R.Bound)
      if (const APInt Top = T.top(R.Index); Top.ult(1 << 16))
        R.Bound = T.num(64, Top.getZExtValue() + 1);
    P.Looks.push_back(R);
    return visit(R.Index, false, Seen);
  }

  bool countable(const Guard &G) {
    N X = G.X;
    if (X->K == Op::Eq)
      return !G.Is && T.moves(X->A[0]) && X->A[1]->isConst(0);
    if (X->K != Op::ULt && X->K != Op::SLt)
      return false;
    auto A = T.moves(X->A[0]), B = T.moves(X->A[1]);
    return A && B && (A->second.isZero() || B->second.isZero());
  }
  // When each guard is asked. One that looks at a cursor is asked as if every turn moved it: after t turns it has moved t times at most, and the
  // condition was asked for all numbers up to t.
  bool guards() {
    for (const Asked &A : W.Guards) {
      Guard G = A.G;
      if (G.X->Data && G.X->Open)
        return no("a guard about data that looks at a carried value");
      if (G.X->Open) {
        if (G.X->Turns)
          return no("a guard that looks at a cursor and at the turn");
        int Mask;
        auto X = withCursors(G.X, [&](const Slot &S) { return T.add(S.First, T.times(T.turn(S.Now->W), APInt(S.Now->W, uint64_t(P.Cursors[unsigned(S.Cursor)].Unit)))); }, Mask);
        if (!X)
          return no("a guard that looks at a sum, or at several cursors");
        G.X = *X;
        if (G.X->isConst()) {
          if (G.X->isConst(G.Is))
            continue;
          return no("a guard that never holds");
        }
        P.Rooms = true;
      }
      const bool Data = G.Kind == Guard::Fact && G.X->Data;
      (Data ? P.Stop : G.X->Turns ? P.Count : P.Once).push_back(G);
      P.Guards.push_back({G, Data ? BailoutGuard::Ask : BailoutGuard::Count, A.Cold, A.Returns});
      if (!Data && G.X->Turns && G.Kind == Guard::Fact && !countable(G))
        return no("an exit whose turn cannot be computed");
    }
    return true;
  }

  struct Out { // a number that a turn writes, before it is known which stream that is
    N Root;
    int64_t Stride, Off;
    int Mask;
    N Val;
    int Cursor = -1;
  };
  SmallVector<Out, 8> Outs;
  // What a turn writes, in numbers that are as large as those of the program, but never put together from two that it writes one by one with a gap.
  bool written() {
    struct Byte {
      const Write *From;
      int Cursor;
    };
    MapVector<std::tuple<N, int64_t, int>, std::map<int64_t, Byte>> From;
    for (const Write &X : W.Writes) {
      int Mask = -1, Cursor = -1;
      N At = X.At, Moved = X.At;
      if (At->Open) {
        SmallPtrSet<N, 4> Stands, Seen;
        Walker::starts(At, Stands, Seen);
        for (unsigned I = 0; I < W.Slots.size() && Cursor < 0; ++I)
          if (Stands.contains(W.Slots[I].Symbol))
            Cursor = W.Slots[I].Cursor;
        auto Begin = withCursors(At, [&](const Slot &S) { return S.First; }, Mask);
        auto Next = withCursors(At, [&](const Slot &S) { return T.plus(S.First, P.Cursors[unsigned(S.Cursor)].Unit); }, Mask);
        if (!Begin || !Next || Mask < 0)
          return no("writes where a sum says, or several cursors at once");
        auto Step = T.distance(*Begin, *Next);
        if (!(*Begin)->fixed() || !Step || *Step <= 0 || *Step > kLongestStep)
          return no("writes at a cursor in another way than one element behind the other");
        if (X.If != P.Masks[unsigned(Mask)])
          return no("writes at a cursor in other turns than those that move it");
        auto [Root, Off] = T.split(*Begin);
        if (Walker::farOffset(Off))
          return no("an address offset that is too large");
        From[{Root, *Step, Mask}][Off] = {&X, Cursor};
        continue;
      }
      if (X.If)
        return no("only one of two ways writes");
      auto Q = place(Moved);
      if (!Q)
        return no("writes to an address that does not move in steps");
      From[{std::get<0>(*Q), std::get<1>(*Q), -1}][std::get<2>(*Q)] = {&X, -1};
    }
    for (auto &[Of, Bytes] : From) {
      const auto [Root, Stride, Mask] = Of;
      const unsigned Before = Outs.size();
      for (auto I = Bytes.begin(); I != Bytes.end();) {
        const int64_t Off = I->first;
        const Write *Low = I->second.From;
        Out O{Root, Stride, Off, Mask, Low->Val, I->second.Cursor};
        unsigned Size = 1;
        for (unsigned Try : {8u, 4u, 2u}) {
          SmallVector<N, 8> Parts;
          bool Whole = true; // the program wrote these bytes in one piece
          for (unsigned K = 0; K < Try; ++K)
            if (auto It = Bytes.find(Off + K); It != Bytes.end())
              Parts.push_back(It->second.From->Val), Whole &= It->second.From->Word == Low->Word && It->second.From->Byte == K;
          if (Parts.size() != Try)
            continue;
          N V = Whole && Low->Word->W == 8 * Try ? Low->Word : T.concat(Parts);
          if (V->K == Op::Concat && V != Low->Word)
            continue;
          O.Val = V, Size = Try;
          break;
        }
        Outs.push_back(O);
        std::advance(I, Size);
      }
      if (Outs.size() > 16)
        return no("writes too many numbers in a turn");
      if (Outs.size() - Before > 1 && !P.Stop.empty())
        return no("a turn that stores several elements, and a cold way out");
      if (Mask >= 0 && (Outs.size() - Before > 1 || Outs.back().Val->W / 8 != Stride))
        return no("a turn that keeps several elements, or one with a gap behind it");
      if (Mask < 0) // turns must not write over each other
        for (unsigned I = Before; I < Outs.size(); ++I)
          for (unsigned J = Before; J < Outs.size(); ++J)
            if (readsBack(Outs[I].Off, Outs[I].Val->W / 8, Outs[J].Off, Outs[J].Val->W / 8, Stride))
              return no("writes further than a step");
    }
    return true;
  }

  bool state() {
    // Cells that a turn writes. One that only some turns write has to belong to a cursor: then the last one of these turns is known by how many there were.
    for (const Cell &C : W.Cells) {
      block(P.Blocks, C.Root, C.Off, C.Off + C.Bytes, C.Written);
      if (!C.Written)
        continue;
      if (!C.If) {
        if (C.Val->Open)
          return no("a number in memory that depends on the turns before");
        P.Kept.push_back({C.Root, C.Off, C.Val, -1});
        continue;
      }
      const int Of = int(find(P.Masks, C.If) - P.Masks.begin());
      if (Of == int(P.Masks.size()))
        return no("only one of two ways changes some state");
      N Val = C.Val; // in a turn that writes it
      while (Val->K == Op::Select && Val->A[0] == C.If)
        Val = Val->A[1];
      SmallPtrSet<N, 4> Stands, Seen;
      Walker::starts(Val, Stands, Seen);
      int Mask = -1;
      N Count = WholeTurn::kept(T, Of);
      auto X = withCursors(Val, [&](const Slot &S) {
        const int64_t Unit = P.Cursors[unsigned(S.Cursor)].Unit;
        return T.add(T.plus(S.First, -Unit), T.times(T.ext(Count, 0, S.Now->W), APInt(S.Now->W, uint64_t(Unit))));
      }, Mask);
      if (!X || (Mask >= 0 && Mask != Of) || (*X)->Turns || (*X)->Data || (*X)->Open)
        return no("only one of two ways changes some state");
      P.Kept.push_back({C.Root, C.Off, *X, Of});
    }
    for (const Cell &C : W.Gone)
      block(P.Scratch, C.Root, C.Off, C.Off + C.Bytes, true);
    return true;
  }

  bool reads() {
    SmallPtrSet<N, 32> Asked, Seen, Last;
    for (const Guard &G : P.Stop)
      if (!visit(G.X, true, Asked))
        return false;
    for (N M : P.Masks)
      if (!visit(M, false, Seen))
        return false;
    for (const Out &O : Outs)
      if (!visit(O.Val, false, Seen))
        return false;
    for (const ReductionPlan &R : P.Folds)
      if (!visit(R.Lane, false, Seen) || (R.Mask && !visit(R.Mask, false, Seen)))
        return false;
    // What is put right after the last fast turn is computed from what that turn has read, after it has written.
    for (const Slot &S : W.Slots)
      if (S.P && S.Cursor < 0 && S.Fold < 0 && !visit(S.Now, false, Last))
        return false;
    for (const auto &C : P.Kept)
      if (C.Mask < 0 && !visit(C.Val, false, Last))
        return false;
    for (const Out &O : Outs) {
      const unsigned S = stream(O.Root, O.Stride, O.Mask);
      P.Streams[S].Writes = true, cover(S, O.Off, O.Off + O.Val->W / 8);
      P.SideEffects.push_back({S, O.Off, O.Val, O.Cursor});
    }
    for (N Y : Last)
      if (auto It = P.Where.find(Y); It != P.Where.end() && P.Streams[It->second.first].Writes)
        return no("a carried value was read from what the loop writes");
    for (auto &[X, At] : P.Where)
      for (const StorePlan &O : P.SideEffects)
        if (O.Stream == At.first && readsBack(O.Off, O.Val->W / 8, At.second, X->W / 8, P.Streams[O.Stream].Stride))
          return no("reads what an earlier turn wrote");
    if (any_of(P.Streams, [](const StreamPlan &X) { return std::abs(X.Stride) > kLongestStep; }))
      return no("steps that are too long");
    if (P.Streams.size() + P.Looks.size() > 6 || P.Blocks.size() + P.Scratch.size() > 8)
      return no("too much memory of different kinds");
    return true;
  }

  // What does not go together. The order of these rules says which text a loop gets.
  bool matrix() {
    if (P.Folds.size() > 4)
      return no("too many sums");
    // Numbers that are loaded and added up in the order of the loop, and nothing else: there is no work that lanes could share.
    if (!P.Folds.empty() && P.SideEffects.empty() && P.Cursors.empty() && P.Stop.empty() && all_of(P.Folds, [](const ReductionPlan &R) { return R.StrictOrder && !R.Mask && R.Lane->K == Op::Load; }))
      return no("a sum of floating-point numbers, whose order decides how it is rounded");
    if (P.Masks.size() > 2)
      return no("more than two cursors that go up in different turns");
    if (P.Cursors.size() > 1 && any_of(P.Folds, [](const ReductionPlan &R) { return R.Mask != nullptr; }))
      return no("several cursors, and a number that only some turns change");
    if (P.HasFreeze && any_of(P.Values, [](N X) { return X->Shifts; }))
      return no("a freeze of a shift that may have no value");
    return true;
  }

  // What the phase Ask may look at.
  bool phases() {
    if (P.Stop.empty())
      return true;
    MapVector<unsigned, PageBounds> Pages;
    for (N X : P.First) {
      const auto [S, Off] = P.Where.lookup(X);
      auto [It, New] = Pages.insert({S, PageBounds{S, INT64_MAX, INT64_MAX, INT64_MIN, INT64_MIN}});
      It->second.Low = std::min(It->second.Low, Off), It->second.High = std::max(It->second.High, Off + X->W / 8);
    }
    for (auto &[S, A] : Pages) {
      // All bytes of a block are looked at. So a turn has to look at whole elements, or at pieces of one that leave nothing out.
      const int64_t Step = P.Streams[S].Stride;
      bool Whole = Step > 0;
      SmallBitVector Seen(Step > 0 ? unsigned(Step) : 1);
      for (N X : P.First)
        if (const auto [I, Off] = P.Where.lookup(X); I == S) {
          Whole &= X->W / 8 == Step;
          if (A.High - A.Low == Step)
            Seen.set(unsigned(Off - A.Low), unsigned(Off - A.Low + X->W / 8));
        }
      if (!Whole && !(Step > 0 && isPowerOf2_64(uint64_t(Step)) && A.High - A.Low == Step && Seen.all()))
        return no("a guard reads elements with gaps, and a block may touch a page that no turn reads");
      for (N X : W.Early) // loads of the program, which may be larger than what is asked about
        if (auto Q = X->A[0]->Data ? std::nullopt : place(X->A[0]); Q && std::get<0>(*Q) == P.Streams[S].Root && std::get<1>(*Q) == P.Streams[S].Stride) {
          const int64_t From = std::get<2>(*Q), To = From + X->W / 8 - 1;
          A.FirstMin = std::min(A.FirstMin, From);
          if (To < A.High)
            A.Sure = std::max(A.Sure, To);
        }
      if (!A.safe())
        return no("data can end the loop and it is not clear what may be read");
      P.Streams[S].InAsk = true, P.Streams[S].Page = A;
    }
    const bool Changes = any_of(P.Streams, [](const StreamPlan &X) { return X.Reads && X.Writes; });
    P.Rewind = P.Folds.empty() && P.Cursors.empty() && !Changes ? TurnPlan::Idempotent : TurnPlan::None;
    return true;
  }

  static bool strangers(N X, N Y, AAResults &AA) {
    Value *A = baseOf(X), *B = baseOf(Y);
    return A && B && AA.isNoAlias(MemoryLocation::getBeforeOrAfter(A), MemoryLocation::getBeforeOrAfter(B));
  }
  // Memory that is written must be apart from everything else, and what is read in front of the loop must be there.
  bool areas() {
    AAResults &AA = *Site.AA;
    // A filter may write into what it reads if it begins to write where it begins to read, or before: what turn t has written lies in front of everything that turn t reads.
    auto Inside = [&](unsigned I, unsigned J) {
      if (I >= P.Streams.size() || J >= P.Streams.size())
        return false;
      if (P.MaskOf[I] >= 0)
        std::swap(I, J);
      const StreamPlan &From = P.Streams[I], &To = P.Streams[J];
      return P.MaskOf[I] < 0 && P.MaskOf[J] >= 0 && From.Reads && !From.Writes && From.Stride >= To.Stride && !W.Rereads && T.base(From.Root) && T.base(From.Root) == T.base(To.Root);
    };
    SmallVector<std::pair<N, bool>, 12> Areas;
    for (const StreamPlan &S : P.Streams)
      Areas.push_back({S.Root, S.Writes});
    for (const auto &B : P.Blocks)
      Areas.push_back({B.Root, B.Written});
    for (const auto &B : P.Scratch) // nobody sees what a turn leaves there. But nothing else may lie there
      Areas.push_back({B.Root, true});
    for (unsigned I = 0; I < Areas.size(); ++I)
      for (unsigned J = I + 1; J < Areas.size(); ++J) {
        if (!Areas[I].second && !Areas[J].second)
          continue;
        if (Inside(I, J)) {
          if (!P.Stop.empty())
            return no("a filter in place, and a block that would begin at an earlier turn");
          for (const StorePlan &O : P.SideEffects)
            if (O.Cursor >= 0 && (O.Stream == I || O.Stream == J))
              P.Cursors[unsigned(O.Cursor)].InPlace = true;
          P.Inside.push_back(P.MaskOf[I] < 0 ? WholeTurn::Pair{I, J, true} : WholeTurn::Pair{J, I, true});
          continue;
        }
        P.Apart.push_back({I, J, !strangers(Areas[I].first, Areas[J].first, AA)});
      }
    for (unsigned I = 0; I < P.Looks.size(); ++I)
      for (unsigned J = 0; J < Areas.size(); ++J)
        if (Areas[J].second) {
          const bool Ask = !strangers(P.Looks[I].Root, Areas[J].first, AA);
          if (Ask && !P.Looks[I].Bound)
            return no("a table without an end, and perhaps the loop writes to it");
          P.Beside.push_back({I, J, Ask});
        }
    // Fixed addresses are read in front of the loop, before it is known that the loop reads them.
    for (const auto &B : P.Blocks)
      if (!readable(B) && !fetched(B))
        return no("state at an address that may not be read before the loop");
    return true;
  }
  bool readable(const WholeTurn::Block &B) {
    const Lin X = T.lin(B.Root);
    if (X.T.size() != 1 || X.T[0].first->K != Op::Sym || !X.T[0].second.isOne() || !X.T[0].first->V->getType()->isPointerTy() || isa<PHINode>(X.T[0].first->V))
      return false;
    int64_t Lo, Hi;
    if (X.C.getSignificantBits() > 48 || __builtin_add_overflow(B.Lo, X.C.getSExtValue(), &Lo) || __builtin_add_overflow(B.Hi, X.C.getSExtValue(), &Hi))
      return false;
    return Lo >= 0 && isDereferenceablePointer(X.T[0].first->V, APInt(64, Hi), SimplifyQuery(Site.DL, &Site.DT, nullptr, Site.L.getLoopPredecessor()->getTerminator()));
  }
  // The first turn reads all of this block that is looked at in front of the loop, if what it tests on the way there comes out as in the
  // other turns. `Fences` says what that is: the read in front of the loop asks for it first.
  bool fetched(const WholeTurn::Block &B) {
    for (const Slot &S : W.Slots) {
      if (S.P)
        continue;
      auto [Root, Off] = T.split(S.At);
      if (Root != B.Root || Off + int64_t(S.Bytes) <= B.Lo || B.Hi <= Off)
        continue;
      auto It = W.Fetched.find(S.At);
      if (It == W.Fetched.end() || It->second.second < S.Bytes)
        return false;
      N All = T.bit(true);
      for (const Asked &G : ArrayRef(W.Guards).take_front(It->second.first))
        if (G.G.Kind == Guard::Fact) {
          if (G.G.X->Data)
            return false;
          DenseMap<N, N> Memo;
          N X = T.replace(G.G.X, [&](N Y) -> N { return Y->K == Op::Turn ? T.num(Y->W, 0) : Y->K == Op::Start ? W.Slots[Y->C[0].getZExtValue()].First : nullptr; }, Memo);
          All = T.both(Op::And, All, G.G.Is ? X : T.notOf(X));
        }
      if (All->isConst(0))
        return false;
      if (!All->isConst())
        P.Fences.push_back({Root, Off, Off + int64_t(S.Bytes), All});
    }
    return true;
  }

  bool read() {
    Loop &L = W.L;
    P.Slots.assign(W.Slots.begin(), W.Slots.end()), P.Cursors = W.Cursors, P.Folds = W.Folds;
    P.Executed = W.Executed, P.Avoided = W.Avoided, P.Usual = W.Usual;
    P.SlotOf.assign(W.CursorSlot.begin(), W.CursorSlot.end()), P.Outer.assign(W.Outer.begin(), W.Outer.end());
    for (const CursorPlan &C : P.Cursors) {
      if (!is_contained(P.Masks, C.Mask))
        P.Masks.push_back(C.Mask);
      P.MaskOfCursor.push_back(unsigned(find(P.Masks, C.Mask) - P.Masks.begin()));
    }
    for (BasicBlock *B : L.blocks()) {
      if (detail::isColdBailoutBlock(B, L) && none_of(*B, [](Instruction &I) { auto *C = dyn_cast<CallBase>(&I); return C && C->doesNotReturn(); }))
        P.Rejoin.push_back(B);
      for (Instruction &I : *B) {
        P.HasFreeze |= isa<FreezeInst>(I);
        if (I.mayReadFromMemory()) {
          if (auto *LI = dyn_cast<LoadInst>(&I)) {
            const TypeSize TS = Site.DL.getTypeSizeInBits(LI->getType());
            P.Sizes.push_back(TS.isFixed() ? TS.getFixedValue() : 8);
          } else
            P.Sizes.push_back(8);
        }
      }
    }
    if (!guards() || !written() || !state())
      return false;
    if (Outs.empty() && P.Folds.empty())
      return no("writes nothing");
    for (const Guard &G : P.Stop)
      P.Values.push_back(G.X);
    append_range(P.Values, P.Masks);
    for (const Out &O : Outs)
      P.Values.push_back(O.Val);
    for (const ReductionPlan &R : P.Folds) {
      P.Values.push_back(R.Lane);
      if (R.Mask)
        P.Values.push_back(R.Mask);
    }
    if (!matrix() || !reads() || !phases() || !areas())
      return false;
    std::unique_ptr<FunctionFingerprint> Prints; // what a function promises, `nsw` or an `assume`, shows in no formula. So its fingerprint is a part of the turn
    for (const Function *H : W.Callees) {
      if (!Prints)
        Prints = std::make_unique<FunctionFingerprint>(*W.F.getParent());
      P.Callees.push_back({H->getName().str(), Prints->own(*H)});
    }
    raw_string_ostream(P.Text) << json::Value(describe(nullptr, &P));
    P.Turn = sha256Hex(P.Text);
    return true;
  }

  // The turn as numbered formulas, and everything else in terms of these numbers. `Names` says what the symbols are; without it they are only told apart.
  json::Object describe(function_ref<json::Value(const Value *)> Names, WholeTurn *Keep = nullptr) const {
    return describe(P, T, Names, Keep);
  }
  static json::Object describe(const WholeTurn &P, const Terms &T, function_ref<json::Value(const Value *)> Names, WholeTurn *Keep) {
    DenseMap<N, unsigned> Has;
    SmallVector<N, 64> Li;
    std::function<unsigned(N)> Of = [&](N X) -> unsigned {
      if (auto It = Has.find(X); It != Has.end())
        return It->second;
      for (N Y : X->A)
        Of(Y);
      Li.push_back(X);
      return Has[X] = Li.size() - 1;
    };
    auto Num = [&](N X) { return int64_t(Of(X)); };
    auto Whose = [&](json::Object &X, const Slot &S) {
      if (S.P)
        X["phi"] = int64_t(std::distance(S.P->getParent()->begin(), S.P->getIterator()));
      else
        X["at"] = Num(S.At), X["bytes"] = int64_t(S.Bytes);
    };
    auto GuardsOf = [&](ArrayRef<Guard> List) {
      json::Array R;
      for (const Guard &G : List)
        R.push_back(json::Object{{"kind", G.Kind == Guard::Fact ? "fact" : G.Kind == Guard::Unsigned ? "unsigned" : "signed"}, {"node", Num(G.X)}, {"is", G.Is}});
      return R;
    };
    auto PairsOf = [&](ArrayRef<WholeTurn::Pair> List) {
      json::Array R;
      for (const auto &X : List)
        R.push_back(json::Array{int64_t(X.A), int64_t(X.B), X.Ask});
      return R;
    };
    json::Object O{{"v", 2}};
    json::Array SlotsJ, StreamsJ, BlocksJ, ScratchJ, OutsJ, KeptJ, LooksJ, FirstJ, AsksJ, FoldsJ, CursorsJ, CalleesJ;
    O["count"] = GuardsOf(P.Count);
    for (const StreamPlan &S : P.Streams)
      StreamsJ.push_back(json::Object{{"root", Num(S.Root)}, {"stride", S.Stride}, {"lo", S.Lo}, {"hi", S.Hi}, {"reads", S.Reads}, {"writes", S.Writes}});
    O["once"] = GuardsOf(P.Once), O["stop"] = GuardsOf(P.Stop);
    for (const Slot &S : P.Slots)
      if (S.Cursor < 0 && S.Fold < 0) {
        json::Object X{{"first", Num(S.First)}, {"form", Num(S.Form)}, {"now", Num(S.Now)}};
        Whose(X, S);
        SlotsJ.push_back(std::move(X));
      }
    for (unsigned I = 0; I < P.Cursors.size(); ++I) {
      const CursorPlan &C = P.Cursors[I];
      json::Object X{{"unit", C.Unit}, {"mask", Num(C.Mask)}, {"fresh", C.Fresh}, {"in_place", C.InPlace}};
      Whose(X, P.Slots[P.SlotOf[I]]);
      CursorsJ.push_back(std::move(X));
    }
    for (const Slot &S : P.Slots)
      if (S.Fold >= 0) {
        const ReductionPlan &R = P.Folds[unsigned(S.Fold)];
        json::Object X{{"op", name(R.Op)}, {"width", int64_t(R.Width)}, {"node", Num(R.Lane)}, {"mask", R.Mask ? json::Value(Num(R.Mask)) : json::Value(nullptr)}};
        if (R.StrictOrder) // only there, so that no other turn has another text than before
          X["strict_order"] = true;
        Whose(X, S);
        FoldsJ.push_back(std::move(X));
      }
    for (const auto &B : P.Blocks)
      BlocksJ.push_back(json::Object{{"root", Num(B.Root)}, {"lo", B.Lo}, {"hi", B.Hi}, {"writes", B.Written}});
    for (const auto &B : P.Scratch)
      ScratchJ.push_back(json::Object{{"root", Num(B.Root)}, {"lo", B.Lo}, {"hi", B.Hi}});
    for (unsigned I = 0; I < P.SideEffects.size(); ++I) {
      const StorePlan &X = P.SideEffects[I];
      if (!I || X.Stream != P.SideEffects[I - 1].Stream) {
        json::Object Y{{"stream", int64_t(X.Stream)}, {"elements", json::Array()}};
        if (X.Cursor >= 0)
          Y["cursor"] = X.Cursor;
        OutsJ.push_back(std::move(Y));
      }
      OutsJ.back().getAsObject()->getArray("elements")->push_back(json::Array{X.Off, Num(X.Val)});
    }
    for (const auto &C : P.Kept) {
      json::Object X{{"root", Num(C.Root)}, {"off", C.Off}, {"now", Num(C.Val)}};
      if (C.Mask >= 0)
        X["cursor"] = int64_t(find(P.MaskOfCursor, unsigned(C.Mask)) - P.MaskOfCursor.begin());
      KeptJ.push_back(std::move(X));
    }
    for (const auto &X : P.Looks)
      LooksJ.push_back(json::Object{{"load", Num(X.Load)}, {"root", Num(X.Root)}, {"scale", X.Scale}, {"index", Num(X.Index)}, {"bytes", int64_t(X.Bytes)}, {"bound", X.Bound ? json::Value(Num(X.Bound)) : json::Value(nullptr)}});
    for (N X : P.First)
      FirstJ.push_back(Num(X));
    for (const StreamPlan &S : P.Streams)
      if (S.Page)
        AsksJ.push_back(json::Object{{"stream", int64_t(S.Page->Stream)}, {"low", S.Page->Low}, {"first_min", S.Page->FirstMin}, {"sure", S.Page->Sure}, {"high", S.Page->High}});
    for (const CalleePlan &X : P.Callees)
      CalleesJ.push_back(json::Object{{"function", X.Function}, {"fingerprint", X.Fingerprint}});
    O["slots"] = std::move(SlotsJ), O["streams"] = std::move(StreamsJ), O["blocks"] = std::move(BlocksJ), O["scratch"] = std::move(ScratchJ), O["outs"] = std::move(OutsJ);
    O["kept"] = std::move(KeptJ), O["apart"] = PairsOf(P.Apart), O["beside"] = PairsOf(P.Beside), O["looks"] = std::move(LooksJ), O["first"] = std::move(FirstJ);
    O["asks"] = std::move(AsksJ), O["folds"] = std::move(FoldsJ), O["cursors"] = std::move(CursorsJ), O["callees"] = std::move(CalleesJ);
    O["lookahead"] = int64_t(P.Lookahead), O["rewind"] = P.Rewind == TurnPlan::Idempotent ? "idempotent" : "none", O["freeze"] = P.HasFreeze;
    O["late"] = json::Array(), O["tables"] = json::Array(), O["paged"] = nullptr, O["copy"] = false; // turns of other kinds have these, and turns.py reads all of them
    if (Names) { // for whoever reads the loop on his own. These nodes come behind all others, so the numbers in the text stay what they are
      json::Array Live;
      for (auto &[V, X] : P.Outer)
        Live.push_back(json::Object{{"what", Names(V)}, {"node", Num(X)}});
      O["live"] = std::move(Live);
    }
    json::Array Nodes;
    unsigned Syms = 0;
    for (N X : Li) {
      json::Array A, C;
      for (N Y : X->A)
        A.push_back(int64_t(Has[Y]));
      for (const APInt &Y : X->C)
        C.push_back(toString(Y, 10, false));
      json::Object E{{"op", opName(X->K, T.D)}, {"w", int64_t(X->W)}, {"a", std::move(A)}, {"c", std::move(C)}};
      if (X->K == Op::Sym)
        E["of"] = Names ? Names(X->V) : json::Value(int64_t(Syms++));
      Nodes.push_back(std::move(E));
    }
    O["nodes"] = std::move(Nodes);
    if (Keep)
      Keep->Listed = Has, Keep->Order = Li;
    return O;
  }
};

// All ways through a turn. The one that reads from most places that move is taken, and of those the shortest, as in evis_vec_symbolic.cpp.
std::unique_ptr<WholeTurn> best(Terms &T, LoopSite &S, bool Symbols, std::string &Why) {
  Walker W(T, S.F, S.L, Symbols);
  std::unique_ptr<WholeTurn> Best;
  auto Rank = [](const WholeTurn &X) { return std::pair{-count_if(X.Streams, [](const StreamPlan &Y) { return Y.Reads; }), long(X.Executed)}; };
  for (unsigned Try = 0; Try < 64; ++Try) {
    if (W.explain()) {
      Reader R(W, S);
      if (!R.read()) {
        if (Why.empty())
          Why = R.Why;
      } else if (!Best || Rank(R.P) < Rank(*Best))
        Best = std::make_unique<WholeTurn>(std::move(R.P));
    } else if (!W.Undecided && Why.empty())
      Why = W.Why;
    while (!W.Ways.empty() && W.Ways.back().second)
      W.Ways.pop_back();
    if (W.Ways.empty())
      break;
    W.Ways.back().second = 1;
  }
  if (!Best && Why.empty())
    Why = "no way through a turn can be repeated";
  return Best;
}

} // namespace

std::unique_ptr<WholeTurn> readTurn(Terms &T, LoopSite &S) {
  Loop &L = S.L;
  auto No = [&](const Twine &Why) {
    S.fail(Why);
    return nullptr;
  };
  unsigned Size = 0;
  for (BasicBlock *B : L.blocks())
    Size += B->size();
  if (Size > 1500)
    return No("a large loop");
  if (!L.isInnermost())
    return No("a loop with a loop inside");
  if (!L.getLoopPredecessor())
    return No("more than one way into the loop");
  if (Instruction *E = L.getLoopPredecessor()->getTerminator(); !isa<UncondBrInst>(E) && !(isa<CondBrInst>(E) && E->getSuccessor(0) != E->getSuccessor(1)))
    return No("the way into the loop is not a branch");
  if (!S.AA)
    return No("nobody can say which pointers are apart");
  std::string Why;
  auto P = best(T, S, /*Symbols=*/false, Why);
  if (!P)
    return No(Why);
  // Would the program come back to the fast loop? Behind a cold path that returns; behind a page that a block must not touch, unless it can begin a few turns earlier; and when
  // cursors have moved less than they might have.
  if (WholeTurn::canReturn(L) && (!P->Rejoin.empty() || P->Rooms || (!P->Stop.empty() && P->Rewind == TurnPlan::None)))
    if (auto Q = best(T, S, /*Symbols=*/true, Why)) {
      Q->Again = true;
      return Q;
    }
  return P;
}

} // namespace evis::vec::ir

namespace evis::vec {

using namespace ir;

// -- the interface of evis_vec_ir.h ---------------------------------------------------------------------------------------------------

struct LoopWalker::State {
  LoopSite &Site;
  Terms T{Dialect::Walker};
  explicit State(LoopSite &Site) : Site(Site) {}
};

LoopWalker::LoopWalker(LoopSite &Site) : S(std::make_unique<State>(Site)) {}
LoopWalker::~LoopWalker() = default;
Terms &LoopWalker::terms() { return S->T; }
std::unique_ptr<TurnPlan> LoopWalker::walk() {
  const auto P = readTurn(S->T, S->Site);
  return P ? std::make_unique<TurnPlan>(static_cast<const TurnPlan &>(*P)) : nullptr;
}

namespace detail {

namespace {

bool allowed(const Function &F) { return isFunctionEligible(F, /*AllowMinSize=*/false, /*AllowStrictFP=*/false); }

// Which loops does LLVM turn into vectors itself? Asked on a copy, with the passes that come before its vectorizer.
SmallPtrSet<BasicBlock *, 8> vectorized(Function &F, ArrayRef<BasicBlock *> Headers, FunctionAnalysisManager &FAM) {
  SmallPtrSet<BasicBlock *, 8> R;
  CloneRehearsal Copy(F, &FAM);
  Function &G = Copy.fn();
  {
    auto &LI = FAM.getResult<LoopAnalysis>(G);
    for (unsigned I = 0; I < Headers.size(); ++I)
      if (Loop *L = LI.getLoopFor(cast<BasicBlock>(Copy.VMap[Headers[I]])))
        addStringMetadataToLoop(L, ("evis.loop." + Twine(I)).str().c_str());
  }
  FunctionPassManager FPM;
  FPM.addPass(createFunctionToLoopPassAdaptor(LoopRotatePass()));
  FPM.addPass(LoopVectorizePass());
  FPM.run(G, FAM);
  FAM.invalidate(G, PreservedAnalyses::none());
  for (Loop *L : FAM.getResult<LoopAnalysis>(G).getLoopsInPreorder())
    if (getBooleanLoopAttribute(L, "llvm.loop.isvectorized"))
      for (unsigned I = 0; I < Headers.size(); ++I)
        if (findOptionMDForLoop(L, ("evis.loop." + Twine(I)).str()))
          R.insert(Headers[I]);
  return R;
}

void look(SurveyFile &X, Function &F, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP) {
  X.Functions[F.getName().str()] = FP.own(F);
  const TargetFeatures &Has = TargetFeatures::of(F);
  if (!allowed(F) || !Has.has(Feat_AVX2))
    return;
  auto &LI = FAM.getResult<LoopAnalysis>(F);
  auto &DT = FAM.getResult<DominatorTreeAnalysis>(F);
  auto &AA = FAM.getResult<AAManager>(F);
  DenseMap<const BasicBlock *, int64_t> Number;
  for (BasicBlock &B : F)
    Number.try_emplace(&B, int64_t(Number.size()));
  auto Place = [&](const Instruction *I) { return json::Array{Number.lookup(I->getParent()), int64_t(std::distance(I->getParent()->begin(), I->getIterator()))}; };
  auto Names = [&](const Value *V) -> json::Value {
    if (auto *P = dyn_cast<PHINode>(V); P && LI.isLoopHeader(P->getParent()) && LI.getLoopFor(P->getParent())->isInnermost())
      return json::Object{{"begins", Place(P)}};
    if (auto *A = dyn_cast<Argument>(V))
      return json::Object{{"arg", int64_t(A->getArgNo())}};
    if (auto *I = dyn_cast<Instruction>(V))
      return json::Object{{"at", Place(I)}};
    if (auto *G = dyn_cast<GlobalValue>(V))
      return json::Object{{"global", G->getName()}};
    return json::Object{{"other", isa<UndefValue>(V) ? "undef" : "constant"}};
  };
  SmallVector<std::pair<BasicBlock *, json::Object>, 4> Mine;
  for (Loop *L : LI.getLoopsInPreorder()) {
    if (!L->isInnermost() || LoopGuard::isLowered(*L))
      continue;
    LoopSite Site(F, *L, DT, LI, Has, &AA);
    Terms T{Dialect::Walker};
    json::Object O{{"function", F.getName()}, {"header", Number.lookup(L->getHeader())}, {"innermost", true}};
    if (DebugLoc D = L->getStartLoc())
      O["source"] = (Twine(D->getFilename()) + ":" + Twine(D->getLine())).str();
    auto P = readTurn(T, Site);
    if (P && !processorFits(Has, *P)) {
      Site.fail("the processor lacks what this needs");
      P = nullptr;
    }
    if (!P) {
      O["why"] = Site.Why;
      (Site.Why == "writes nothing" ? X.Refused : X.Loops).push_back(std::move(O));
      continue;
    }
    if (!X.Turns.get(P->Turn)) { // many functions share a turn
      json::Array Ks;
      for (unsigned W : {4u, 8u, 16u, 32u}) {
        const std::string End = P->Turn.substr(0, 24) + "_" + std::to_string(W);
        json::Value Block = sampleBlock(X.K, F, T, *P, W, "pare_walker_" + End);
        if (json::Object *Y = Block.getAsObject()) {
          (*Y)["enter"] = sampleEntrance(X.K, T, *P, W, "pare_walker_enter_" + End), (*Y)["page"] = samplePaging(X.K, *P, W, "pare_walker_page_" + End);
          (*Y)["fold"] = sampleFold(X.K, F, *P, W, "pare_walker_fold_" + End), (*Y)["units"] = sampleUnits(X.K, F, *P, W), (*Y)["done"] = sampleDone(X.K, T, *P, "pare_walker_done_" + End);
        }
        Ks.push_back(std::move(Block));
      }
      X.Turns[P->Turn] = json::Object{{"blocks", std::move(Ks)}, {"text", P->Text}};
    }
    json::Array Parts; // what comes together here, for whoever reads this
    for (auto &[Name, Is] : std::initializer_list<std::pair<const char *, bool>>{{"coldexit", !P->Stop.empty() || P->Avoided}, {"dynout", !P->Cursors.empty()}, {"reduce", !P->Folds.empty()}, {"callee_inline", !P->Callees.empty()}})
      if (Is)
        Parts.push_back(Name);
    O["turn"] = P->Turn, O["steps"] = int64_t(P->Executed), O["avoided"] = int64_t(P->Avoided), O["again"] = P->Again, O["usual"] = P->Usual, O["parts"] = std::move(Parts);
    O["about"] = Reader::describe(*P, T, Names, nullptr);
    Mine.push_back({L->getHeader(), std::move(O)});
  }
  if (Mine.empty())
    return;
  SmallVector<BasicBlock *> Headers(make_first_range(Mine));
  auto Theirs = vectorized(F, Headers, FAM);
  for (auto &[H, O] : Mine) {
    O["vectorized"] = Theirs.contains(H);
    X.Loops.push_back(std::move(O));
  }
}

} // namespace

// -- what the glue calls --------------------------------------------------------------------------------------------------------------

// Into <OutDir>/walker, see `SurveyFile`. Changes nothing.
void surveyWalker(Module &M, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, StringRef Hook, StringRef OutDir) {
  AnalysisCacheGuard Clean(M, FAM);
  SurveyFile X("evis-vec-walker", M);
  for (Function *F : defined(M))
    look(X, *F, FAM, FP);
  X.write(Hook, OutDir, "walker");
}

void surveyWalkerFunction(Function &F, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, StringRef Hook, StringRef OutDir) {
  if (F.isDeclaration())
    return;
  AnalysisCacheGuard Clean(F, FAM);
  SurveyFile X("evis-vec-walker", *F.getParent());
  look(X, F, FAM, FP);
  X.write(Hook, OutDir, "walker", &F);
}

// What is known about a loop before other loops of the function are lowered. After each of them LLVM forgets all its Loops, and with them everything that a turn points
// to. So this keeps the header and nothing else.
struct PreparedWalker {
  BasicBlock *Header = nullptr;
};

// Null, and S.Why, if the loop is not the one that was proved.
static std::unique_ptr<WholeTurn> recognize(Terms &T, LoopSite &S, const LoweringEntry &E) {
  auto No = [&](const char *Why) {
    S.fail(Why);
    return nullptr;
  };
  const int64_t Lanes = E.paramInt("lanes");
  if (E.Kind != "vec_lanes" || E.paramInt("walker") != 2)
    return No("no entry for the walker, or one of another version");
  if (Lanes < 4 || Lanes > 32 || !isPowerOf2_64(uint64_t(Lanes)))
    return No("no such number of lanes");
  if (!allowed(S.F))
    return No("an attribute of the function forbids it");
  if (!S.Features.has(Feat_AVX2))
    return No("the processor lacks AVX2");
  if (LoopGuard::isLowered(S.L))
    return No("this loop has been lowered already");
  auto P = readTurn(T, S);
  if (!P)
    return nullptr;
  if (P->Turn != E.paramStr("turn_sha256"))
    return No("the turn is not the one that was proved");
  if (!processorFits(S.Features, *P))
    return No("the processor lacks what this needs");
  return P;
}

std::shared_ptr<PreparedWalker> prepareWalker(LoopSite &S, const LoweringEntry &E) {
  Terms T{Dialect::Walker};
  if (!recognize(T, S, E))
    return nullptr;
  return std::make_shared<PreparedWalker>(PreparedWalker{S.L.getHeader()});
}

// `Known` says that the loop was the right one before other loops of the function were lowered. The turn is derived again all the same, since it consists of
// values, and some of them may be others by now: if that changes the turn, the loop stays as it is.
bool lowerWalker(LoopSite &S, const LoweringEntry &E, const PreparedWalker *Known) {
  if (Known && Known->Header != S.L.getHeader())
    return S.fail("this was prepared for another loop");
  Terms T{Dialect::Walker};
  const auto P = recognize(T, S, E);
  return P && lowerWhole(S, E, T, *P);
}

} // namespace detail

} // namespace evis::vec
