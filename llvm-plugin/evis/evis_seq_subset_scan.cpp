// evis_seq_subset_scan.cpp - Engine B: seq_subset_scan, runs of bytes on which a turn only counts, in loops that do more on all others.
//
// THE LOOP. It reads a byte b per turn. For b in S the turn moves every carried value by a constant, the address by one, and at most copies b, as a byte or
// widened to 32 bits. For all other bytes it may do anything: decode a sequence of two to four bytes and move on by that many, call, load more, leave.
// Loops over the characters of a UTF-8 string look like that. seq_scan wants a loop whose address moves by one in every turn, and leaves these alone.
//
// THE REWRITE. In front of the loop, once:
//     turns = how many turns no counter ends          (evis::Bound: exact for all inputs)
//     if (turns >= min) {                             first of all, so a short input runs these few instructions and then the loop as it was
//       k = how many of the next `turns` bytes are in S, before the first that is not
//       copy those k bytes, if the loop does, if source and target are apart, and if k is at least 4. Else k = 0
//       every carried value moves on by k turns
//     }
// and then the untouched loop, at the first byte that is not in S. All that stands behind the test is a cold function of its own.
//
// PEEL. Where data can end the loop, `turns` says nothing about how long the text is. There the plan asks for some turns as they were in front of all that:
// copies of the loop's own turn, so a text that ends within them pays nothing. What a copy does is not known here. A turn on a byte that is not in S may move
// on by two, three or four, and may leave. So nothing that was known in front of the copies is used behind them: `turns`, and every value that moves,
// is computed again from what the last copy hands on.
//
// WHY IT MAY BE BELIEVED. The plan is a hint. The turn is executed here once for each of the 256 bytes, on linear forms, and whatever a turn does that is not
// understood keeps its byte out of S. The set, the tables and the way of copying in the plan have to be the ones found here.
// The planner has proved the same about the contract of layer 1, and the machine code of the kernels: tools/pare_opt_parsers/subset_scan_proofs.py.
//
// POISON. Carried values move by add and getelementptr without nuw, nsw and inbounds. What the test in front looks at earlier than the loop is frozen.
#include "evis_seq_byterun.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <bitset>
#include <memory>

#ifdef __SANITIZE_ADDRESS__ // with ASan, g++ 13 takes an IRBuilder in its own constructor for uninitialized
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

using namespace llvm;

namespace evis::seq {

// Between the files of this engine, beside evis_seq_byterun.h. evis_seq.h is all that the others see.
namespace detail {
void surveySubsetScan(Function &F, StringRef Print, StringRef OutDir);
bool lowerSubsetScan(LoopSite &S);
void emitSubsetWidenKernel(Module &M);
} // namespace detail
using namespace detail;

namespace {

using Bytes = ByteSet;
using IR = IRBuilder<>;

constexpr const char *nameOf(CopyMode M) { return M == CopyMode::Widen1to4 ? "widen1to4" : M == CopyMode::Copy1 ? "copy1" : "none"; }

constexpr int64_t kMostPeeled = 64;            // turns in front of the search
constexpr uint64_t kMostCopied = 1024;         // and LLVM instructions in all of them together

// -- one turn, for one value of the byte ------------------------------------------------------------------------------

// Nothing, a linear form, or the bit `P(L, *R)`. Most have no R, and there are thousands of them in one probe.
struct Val {
  enum KindT : uint8_t { Unknown, Linear, Compare } Kind = Unknown;
  CmpInst::Predicate P = CmpInst::ICMP_EQ;
  Lin L{APInt(1, 0)};
  std::shared_ptr<const Lin> R;

  static Val linear(Lin X) {
    Val V;
    V.Kind = Linear;
    V.L = std::move(X);
    return V;
  }
  static Val constant(APInt C) { return linear(Lin(std::move(C))); }
  bool isConst() const { return Kind == Linear && L.isConst(); }
};

// What a turn does on one byte. Two bytes belong together if `sameAs` says so.
struct Outcome {
  std::string Why;                    // not empty: more than counting and copying
  SmallVector<APInt, 8> By;           // by header phi
  SmallVector<Exit, 4> Exits;         // tests on counters that did not leave
  const StoreInst *Copy = nullptr;    // the only store, of this very byte
  Lin To{APInt(64, 0)};               // where
  CopyMode Mode = CopyMode::None;
  bool Variable = false;              // the turn goes on, and the address moves by another constant than one
  bool Leaves = false;                // the byte, and no counter, ends the loop, or may do so
  bool Ends = false;                  // it does. Else the turn gets to the latch, or to a block from which it may: every block of a loop has a way there

  bool sameAs(const Outcome &O) const {
    return Mode == O.Mode && By == O.By && (Mode == CopyMode::None || To == O.To) && Exits.size() == O.Exits.size() && all_of(Exits, [&](const Exit &E) { return is_contained(O.Exits, E); }) &&
           all_of(O.Exits, [&](const Exit &E) { return is_contained(Exits, E); });
  }
};

// Bytes with the same outcome.
struct Subset {
  Outcome Does;
  Bytes Set;
};

// The turns of one loop on all values of one byte that it loads. What does not depend on the byte is computed once.
class Probe {
public:
  std::string Why;               // nothing to be had from this loop and byte
  std::vector<Subset> Groups;    // the largest first
  Lin Address{APInt(64, 0)};     // of the byte
  SmallVector<PHINode *, 8> Phis;
  bool VariableStride = false;   // some byte not in Groups[0] moves the address by another constant than one
  unsigned Leaving = 0;          // bytes that end the loop, or may do so, by themselves. What that means for the cost is up to the planner
  bool GoesOn = false;           // behind some byte not in Groups[0] the loop may make another turn. If not it is a search, and there is nothing to come back for

  Probe(Loop &L, const LoopInfo &LI, LoadInst *Byte, const DataLayout &DL) : L(L), LI(LI), Byte(Byte), DL(DL) { run(); }

private:
  Loop &L;
  const LoopInfo &LI;
  LoadInst *Byte;
  const DataLayout &DL;

  struct Block {
    bool Done = false;                 // the values that do not depend on the byte are there
    SmallVector<Instruction *, 8> Own; // the others, and whatever touches memory or calls, in order. No phis
  };
  DenseMap<const BasicBlock *, Block> Blocks;
  SmallPtrSet<const Value *, 32> Depends;    // on the byte, on another load or on the way through the turn
  DenseMap<const Value *, Val> Shared, Mine; // Mine is for the byte B
  unsigned B = 0;

  static constexpr unsigned kLongest = 4096; // instructions in a loop. Beyond that a turn is no matter of a few cycles

  Val get(Value *V) const {
    const unsigned W = widthOf(V->getType());
    if (!W)
      return {};
    if (V == Byte)
      return Val::constant(APInt(8, B));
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
      return Val::linear(std::move(R));
    }
    if (auto *I = dyn_cast<Instruction>(V); I && L.contains(I) && !(isa<PHINode>(I) && I->getParent() == L.getHeader())) {
      const auto &Known = Depends.contains(I) ? Mine : Shared;
      auto It = Known.find(I);
      return It == Known.end() ? Val() : It->second; // nothing if the turn did not pass it
    }
    return Val::linear(Lin::of(V, W));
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

  Val compare(const ICmpInst &I) const {
    Val X = get(I.getOperand(0)), Y = get(I.getOperand(1));
    if (X.Kind != Val::Linear || Y.Kind != Val::Linear)
      return {};
    const CmpInst::Predicate P = I.getPredicate();
    if (X.isConst() && Y.isConst())
      return Val::constant(APInt(1, ICmpInst::compare(X.L.C, Y.L.C, P)));
    if (ICmpInst::isEquality(P))
      if (const Lin D = X.L.minus(Y.L); D.isConst())
        return Val::constant(APInt(1, D.C.isZero() == (P == CmpInst::ICMP_EQ)));
    Val R;
    R.Kind = Val::Compare, R.P = P, R.L = std::move(X.L), R.R = std::make_shared<const Lin>(std::move(Y.L));
    return R;
  }

  Val gep(const GEPOperator &G) const {
    Val Base = get(const_cast<Value *>(G.getPointerOperand()));
    if (Base.Kind != Val::Linear || Base.L.width() != 64)
      return {};
    SmallMapVector<Value *, APInt, 4> Var;
    APInt Off(64, 0);
    if (!G.collectOffset(DL, 64, Var, Off))
      return {};
    Lin R = std::move(Base.L);
    R.C += Off;
    for (auto &[V, Scale] : Var) {
      const Val X = get(V);
      if (X.Kind != Val::Linear || (X.L.width() != 64 && !X.isConst()))
        return {};
      R.add(X.L.width() == 64 ? X.L : Lin(X.L.C.sextOrTrunc(64)), Scale);
    }
    return Val::linear(std::move(R));
  }

  // An entry of a constant table.
  Val entry(const LoadInst &I, const Val &At) const {
    if (At.Kind != Val::Linear || At.L.T.size() != 1 || !At.L.T[0].second.isOne())
      return {};
    auto *G = dyn_cast<GlobalVariable>(At.L.T[0].first);
    if (!G || !G->isConstant() || !G->hasDefinitiveInitializer())
      return {};
    // The folder looks at bytes behind the end as well, and says poison. A turn that reads there has no meaning, and nothing is claimed about it.
    if (auto *C = dyn_cast_or_null<ConstantInt>(ConstantFoldLoadFromConst(G->getInitializer(), I.getType(), At.L.C, DL)))
      return Val::constant(C->getValue());
    return {};
  }

  Val eval(Instruction &I) const {
    const unsigned W = widthOf(I.getType());
    if (!W)
      return {};
    if (auto *G = dyn_cast<GEPOperator>(&I))
      return gep(*G);
    if (auto *C = dyn_cast<ICmpInst>(&I))
      return compare(*C);
    // With nothing but numbers this is LLVM's own constant folder. Poison is not a number.
    SmallVector<Constant *, 3> Ops;
    for (Value *V : I.operands()) {
      if (auto *C = dyn_cast<Function>(V)) {
        Ops.push_back(C);
        continue;
      }
      if (!V->getType()->isIntegerTy())
        break;
      const Val X = get(V);
      if (!X.isConst())
        break;
      Ops.push_back(ConstantInt::get(V->getContext(), X.L.C));
    }
    if (Ops.size() == I.getNumOperands()) {
      if (auto *C = dyn_cast_or_null<ConstantInt>(ConstantFoldInstOperands(&I, Ops, DL)))
        return Val::constant(C->getValue());
      return {};
    }
    auto Op = [&](unsigned N) { return get(I.getOperand(N)); };
    if (I.isBitwiseLogicOp()) { // x | 0, x ^ 0 and x & -1 are x
      const APInt Neutral = I.getOpcode() == Instruction::And ? APInt::getAllOnes(W) : APInt::getZero(W);
      for (unsigned N : {0u, 1u})
        if (const Val A = Op(N); A.isConst() && A.L.C == Neutral)
          return Op(1 - N);
    }
    switch (I.getOpcode()) {
    case Instruction::Or: {
      Val A = Op(0), C = Op(1);
      if (W == 1) // true with anything
        return A.isConst() && A.L.C.isOne() ? A : C.isConst() && C.L.C.isOne() ? C : Val();
      if (!cast<PossiblyDisjointInst>(I).isDisjoint() || A.Kind != Val::Linear || C.Kind != Val::Linear)
        return {};
      A.L.add(C.L, APInt(W, 1)); // without a common bit it is a sum
      return A;
    }
    case Instruction::Add:
    case Instruction::Sub: {
      Val A = Op(0);
      const Val C = Op(1);
      if (A.Kind != Val::Linear || C.Kind != Val::Linear)
        return {};
      A.L.add(C.L, I.getOpcode() == Instruction::Sub ? APInt::getAllOnes(W) : APInt(W, 1));
      return A;
    }
    case Instruction::And: {
      const Val A = Op(0), C = Op(1);
      for (const Val *X : {&A, &C}) // zero with anything
        if (X->isConst() && X->L.C.isZero())
          return *X;
      return {};
    }
    case Instruction::Xor: {
      const Val A = Op(0), C = Op(1);
      if (W != 1)
        return {};
      return C.isConst() ? inverted(A) : A.isConst() ? inverted(C) : Val(); // with zero was above
    }
    case Instruction::Mul:
    case Instruction::Shl: {
      const Val A = Op(0), C = Op(1);
      const bool Shift = I.getOpcode() == Instruction::Shl;
      if (A.Kind != Val::Linear || !C.isConst() || (Shift && C.L.C.uge(W)))
        return {};
      Lin R(APInt(W, 0));
      R.add(A.L, Shift ? APInt(W, 1).shl(C.L.C) : C.L.C);
      return Val::linear(std::move(R));
    }
    case Instruction::Trunc: {
      const Val A = Op(0);
      return A.Kind == Val::Linear ? Val::linear(A.L.trunc(W)) : Val();
    }
    case Instruction::PtrToInt: {
      Val A = Op(0);
      return A.Kind == Val::Linear && W == 64 ? A : Val();
    }
    case Instruction::Select: {
      const Val C = Op(0), A = Op(1), D = Op(2);
      if (C.isConst())
        return C.L.C.isZero() ? D : A;
      if (W == 1 && A.isConst() && D.isConst() && A.L.C != D.L.C)
        return A.L.C.isZero() ? inverted(C) : C;
      return A.Kind == Val::Linear && D.Kind == Val::Linear && A.L == D.L ? A : Val();
    }
    case Instruction::Freeze: {
      Val A = Op(0);
      return A.isConst() || isGuaranteedNotToBePoison(I.getOperand(0)) ? A : Val();
    }
    default:
      return {};
    }
  }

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

  // What has to be looked at again for every byte.
  void prepare() {
    SmallVector<const Instruction *, 32> Todo;
    auto Add = [&](const Instruction *I) {
      if (Depends.insert(I).second)
        Todo.push_back(I);
    };
    for (BasicBlock *X : L.blocks()) // the way decides what a phi is, and a load may give anything
      for (Instruction &I : *X)
        if (isa<LoadInst>(I) || (isa<PHINode>(I) && X != L.getHeader()))
          Add(&I);
    while (!Todo.empty())
      for (const User *U : Todo.pop_back_val()->users())
        if (auto *I = dyn_cast<Instruction>(U); I && L.contains(I) && !(isa<PHINode>(I) && I->getParent() == L.getHeader()))
          Add(I);
    for (BasicBlock *X : L.blocks()) {
      Block &Y = Blocks[X];
      for (Instruction &I : *X)
        // Every call and every alloca is looked at in every turn, whatever it says about memory: a `convergent` one may not be made less often, and nothing
        // else here would see it.
        if (!isa<PHINode>(I) && !I.isTerminator() &&
            (Depends.contains(&I) || isa<CallBase>(I) || isa<AllocaInst>(I) || I.mayReadOrWriteMemory() || I.mayThrow() || !I.willReturn()))
          Y.Own.push_back(&I);
    }
  }

  // A load that is not the byte: an entry of a constant table, or something that nobody knows.
  bool load(LoadInst &I, Outcome &O) {
    if (!I.isSimple()) {
      O.Why = "a load that is atomic or volatile";
      return false;
    }
    Val V = entry(I, get(I.getPointerOperand()));
    if (!V.isConst())
      O.Why = "the turn loads something else"; // it may still be seen how far the turn moves on
    Mine.try_emplace(&I, std::move(V));
    return true;
  }

  // The copy, or a store that is none.
  void store(const StoreInst &I, Outcome &O) {
    const Val To = get(const_cast<Value *>(I.getPointerOperand())), V = get(const_cast<Value *>(I.getValueOperand()));
    const unsigned W = widthOf(I.getValueOperand()->getType());
    if (!I.isSimple() || I.getPointerAddressSpace() || To.Kind != Val::Linear || To.L.width() != 64 || !V.isConst() || V.L.C != B || (W != 8 && W != 32) || O.Copy) {
      if (O.Why.empty())
        O.Why = "the turn stores something else than the byte";
      return;
    }
    O.Copy = &I, O.To = To.L, O.Mode = W == 8 ? CopyMode::Copy1 : CopyMode::Widen1to4;
  }

  // Follows one turn. False if it cannot be followed to its end.
  bool follow(Outcome &O) {
    BasicBlock *H = L.getHeader(), *X = H, *From = nullptr;
    SmallPtrSet<const BasicBlock *, 16> Seen;
    bool Read = false;
    auto Stop = [&](const char *T) {
      if (O.Why.empty())
        O.Why = T;
      return false;
    };
    Mine.clear();
    for (;;) {
      if (!Seen.insert(X).second || LI.getLoopFor(X) != &L)
        return Stop("a loop inside");
      if (X != H)
        for (PHINode &P : X->phis())
          Mine.try_emplace(&P, get(P.getIncomingValueForBlock(From))); // no phi of this block can be meant: that would be a loop
      Block &Y = Blocks[X];
      if (!Y.Done) {
        for (Instruction &I : *X)
          if (!isa<PHINode>(I) && !I.isTerminator() && !I.getType()->isVoidTy() && !Depends.contains(&I))
            Shared.try_emplace(&I, eval(I));
        Y.Done = true;
      }
      for (Instruction *I : Y.Own) {
        if (I == Byte) {
          Read = true;
          continue;
        }
        if (auto *Z = dyn_cast<LoadInst>(I)) {
          if (!load(*Z, O))
            return false;
          continue;
        }
        if (auto *Z = dyn_cast<StoreInst>(I)) {
          store(*Z, O);
          continue;
        }
        if (auto *C = dyn_cast<CallInst>(I)) {
          if (!harmless(*C))
            return Stop("a call");
        } else if (isa<AllocaInst>(I) || I->mayReadOrWriteMemory() || I->mayThrow() || !I->willReturn()) {
          return Stop("an instruction with side effects");
        }
        if (!I->getType()->isVoidTy() && Depends.contains(I))
          Mine.try_emplace(I, eval(*I));
      }
      BasicBlock *To = nullptr;
      Instruction *T = X->getTerminator();
      if (auto *U = dyn_cast<UncondBrInst>(T)) {
        To = U->getSuccessor(0);
      } else if (auto *C = dyn_cast<CondBrInst>(T)) {
        BasicBlock *Yes = C->getSuccessor(0), *No = C->getSuccessor(1);
        const Val V = get(C->getCondition());
        if (V.isConst()) {
          To = V.L.C.isZero() ? No : Yes;
        } else if (Yes == No) {
          To = Yes;
        } else if (V.Kind != Val::Compare) {
          O.Leaves = L.contains(Yes) != L.contains(No);
          return Stop("a branch on something that is not known");
        } else if (L.contains(Yes) == L.contains(No)) {
          return Stop("a counter decides between two ways through the loop");
        } else {
          const bool Leaves = L.contains(No);
          O.Exits.push_back(Exit{Leaves ? V.P : CmpInst::getInversePredicate(V.P), V.L, *V.R});
          To = Leaves ? No : Yes;
        }
      } else if (auto *S = dyn_cast<SwitchInst>(T)) {
        const Val V = get(S->getCondition());
        if (!V.isConst()) {
          O.Leaves = any_of(successors(S), [&](const BasicBlock *Y) { return !L.contains(Y); });
          return Stop("a switch on something that is not known");
        }
        To = S->findCaseValue(ConstantInt::get(S->getContext(), V.L.C))->getCaseSuccessor();
      } else {
        return Stop("a terminator that is not a branch");
      }
      From = X;
      if (!L.contains(To)) {
        O.Leaves = O.Ends = true;
        return Stop("the loop ends");
      }
      if (To == H)
        break;
      X = To;
    }
    if (!Read)
      return Stop("the byte is not read in every turn");
    for (PHINode *P : Phis) {
      const unsigned W = widthOf(P->getType());
      const Val V = W ? get(P->getIncomingValueForBlock(From)) : Val();
      Lin D(APInt(std::max(W, 1u), 0));
      if (V.Kind == Val::Linear)
        D = V.L.minus(Lin::of(P, W));
      if (V.Kind != Val::Linear || !D.isConst()) {
        O.By.clear();
        return Stop("a carried value changes otherwise than by a constant");
      }
      O.By.push_back(D.C);
    }
    return true;
  }

  // How the address moves if the phis move by By. Nothing if it is made of something else.
  std::optional<APInt> moves(const Lin &X, ArrayRef<APInt> By) const {
    Steps S;
    for (auto [P, D] : zip_equal(Phis, By))
      S.set(P, D);
    return stepOf(X, S, L);
  }

  void run() {
    unsigned Size = 0;
    for (BasicBlock *X : L.blocks())
      Size += unsigned(X->size());
    if (Size > kLongest) {
      Why = "a very long loop";
      return;
    }
    for (PHINode &P : L.getHeader()->phis())
      Phis.push_back(&P);
    prepare();
    if (auto *P = dyn_cast<Instruction>(Byte->getPointerOperand()); P && L.contains(P) && Depends.contains(P)) {
      Why = "the address of the byte depends on what the turn has loaded, or on its way";
      return;
    }
    std::string First; // why a byte does not count, for a loop in which none does
    bool Placed = false;
    std::vector<Subset> Out;
    std::array<bool, 256> Other{}, Ends{};
    for (B = 0; B < 256; ++B) {
      Outcome O;
      const bool Whole = follow(O);
      if (O.Why == "the byte is not read in every turn") { // the way to a load does not depend on it, so this is so for all of them
        Why = O.Why;
        return;
      }
      if (!Placed) { // the first turn has passed all in front of the byte
        const Val A = get(Byte->getPointerOperand());
        if (A.Kind != Val::Linear || !LinearEmitter::isAddress(A.L)) {
          Why = "the address of the byte is no linear form";
          return;
        }
        Address = A.L, Placed = true;
      }
      Leaving += O.Leaves, Ends[B] = O.Ends;
      if (!Whole) {
        if (First.empty())
          First = O.Why;
        continue;
      }
      const std::optional<APInt> By = moves(Address, O.By);
      Other[B] = By && !By->isOne();
      if (O.Why.empty() && (!By || !By->isOne()))
        O.Why = "the address does not move by one";
      if (O.Why.empty() && O.Mode != CopyMode::None) {
        const std::optional<APInt> D = moves(O.To, O.By);
        if (!LinearEmitter::isAddress(O.To) || !D || *D != (O.Mode == CopyMode::Copy1 ? 1u : 4u))
          O.Why = "the copies do not stand one behind the other";
      }
      if (!O.Why.empty()) {
        if (First.empty())
          First = O.Why;
        continue;
      }
      auto It = find_if(Out, [&](const Subset &S) { return S.Does.sameAs(O); });
      if (It == Out.end()) {
        Out.push_back({std::move(O), {}});
        It = std::prev(Out.end());
      }
      It->Set.set(B);
    }
    if (Out.empty()) {
      Why = First.empty() ? "no turn could be followed" : "no byte lets a turn do nothing but count: " + First;
      return;
    }
    stable_sort(Out, [](const Subset &X, const Subset &Y) { return X.Set.count() > Y.Set.count(); });
    if (Out[0].Set.all()) {
      Why = "no byte matters";
      return;
    }
    for (unsigned I = 0; I < 256; ++I)
      VariableStride |= Other[I] && !Out[0].Set[I], GoesOn |= !Ends[I] && !Out[0].Set[I];
    Groups = std::move(Out);
  }
};

std::string packed(const Bytes &S) {
  std::string R(32, 0);
  for (unsigned I = 0; I < 256; ++I)
    if (S[I])
      R[I / 8] = char(uint8_t(R[I / 8]) | 1u << (I % 8));
  return R;
}

Steps stepsOf(const Probe &P, const Subset &S) {
  Steps R;
  for (auto [Phi, D] : zip_equal(P.Phis, S.Does.By))
    R.set(Phi, D);
  return R;
}

// Is this never an entry of a constant table, whatever the byte is? See `entry`. A turn that passes such a load does more than count, unless that is the byte.
bool readsAnything(const LoadInst &I, const Loop &L) {
  const Value *P = getUnderlyingObject(I.getPointerOperand());
  if (auto *G = dyn_cast<GlobalVariable>(P))
    return !G->isConstant();
  if (auto *D = dyn_cast<Instruction>(P))
    return !L.contains(D) || isa<LoadInst, AllocaInst>(D) || (isa<PHINode>(D) && D->getParent() == L.getHeader());
  return isa<Argument>(P);
}

// How many turns the counters leave. Nothing is said if none of them ends the loop: then its length cannot be asked before the first byte is looked at.
bool count(const Probe &P, const Subset &S, const Loop &L, Counted &C, std::string &Why) {
  if (!C.add(S.Does.Exits, stepsOf(P, S), L)) {
    Why = C.Why;
    return false;
  }
  if (all_of(C.Bounds, [](const Bound &X) { return X.Kind == Bound::Never || X.Kind == Bound::Invariant; })) {
    Why = "no counter ends the loop, so nobody knows in front of it whether it is short";
    return false;
  }
  return true;
}

} // namespace

// -- the survey -------------------------------------------------------------------------------------------------------

namespace detail {

// One line for each byte of each loop that has such a set, to <OutDir>/subset_scan.jsonl. `Print` is the fingerprint of F. Changes nothing, and asks no analysis
// manager for anything, so that it leaves no trace in the cache.
void surveySubsetScan(Function &F, StringRef Print, StringRef OutDir) {
  if (OutDir.empty() || F.isDeclaration() || !isFunctionEligible(F, /*AllowMinSize=*/true))
    return;
  DominatorTree DT(F);
  const LoopInfo LI(DT);
  if (LI.empty())
    return;
  DenseMap<const BasicBlock *, unsigned> Number;
  for (const BasicBlock &B : F)
    Number.insert({&B, unsigned(Number.size())});
  auto Spot = [&](const Instruction *I) {
    const auto Before = make_range(I->getParent()->begin(), I->getIterator());
    return (Twine(Number.lookup(I->getParent())) + ":" + Twine(count_if(Before, [&](const Instruction &X) { return X.getOpcode() == I->getOpcode(); }))).str();
  };
  const DataLayout &DL = F.getDataLayout();
  for (Loop *L : LI.getLoopsInPreorder()) {
    if (!isStandardLoopEntry(*L))
      continue;
    SmallVector<BasicBlock *, 4> Latches;
    L->getLoopLatches(Latches);
    SmallVector<LoadInst *, 16> Always; // read in every turn
    for (BasicBlock *B : L->blocks())
      if (LI.getLoopFor(B) == L && all_of(Latches, [&](BasicBlock *X) { return DT.dominates(B, X); }))
        for (Instruction &I : *B)
          if (auto *X = dyn_cast<LoadInst>(&I))
            Always.push_back(X);
    // Each byte is tried with 256 values on the whole turn. For an unrolled loop with hundreds of loads that takes minutes, and then the other loads were in the way.
    const auto Anything = count_if(Always, [&](const LoadInst *X) { return readsAnything(*X, *L); });
    if (Anything < 2)
      for (LoadInst *X : Always) {
        if (!X->getType()->isIntegerTy(8) || !X->isSimple() || X->getPointerAddressSpace() || L->isLoopInvariant(X->getPointerOperand()) || (Anything && !readsAnything(*X, *L)))
          continue;
        const Probe P(*L, LI, X, DL);
        if (!P.Why.empty())
          continue;
        const Subset &S = P.Groups[0];
        Counted C;
        std::string Why;
        if (!count(P, S, *L, C, Why))
          continue;
        json::Array Moves;
        for (const APInt &D : S.Does.By)
          Moves.push_back(toString(D, 10, /*Signed=*/true));
        JsonLog::write((OutDir + "/subset_scan.jsonl").str(),
                       json::Object{{"schema", "pare.subset_scan_survey.v1"},
                                    {"module", F.getParent()->getModuleIdentifier()},
                                    {"function", F.getName()},
                                    {"ir", Print},
                                    {"header", int64_t(Number.lookup(L->getHeader()))},
                                    {"loads", Spot(X)},
                                    {"set", toHex(packed(S.Set), /*LowerCase=*/true)},
                                    {"bytes", int64_t(S.Set.count())},
                                    {"groups", int64_t(P.Groups.size())},
                                    {"second", int64_t(P.Groups.size() > 1 ? P.Groups[1].Set.count() : 0)},
                                    {"moves", std::move(Moves)},
                                    {"copy_mode", nameOf(S.Does.Mode)},
                                    {"copies", S.Does.Copy ? Spot(S.Does.Copy) : ""},
                                    {"has_variable_stride_complement", P.VariableStride},
                                    {"leaves", int64_t(P.Leaving)},
                                    {"goes_on", P.GoesOn},
                                    {"size", int64_t(turnSize(*L))},
                                    {"copyable", LoopGuard::canPeelLoop(*L, Why)},
                                    {"bounds", int64_t(C.Bounds.size())}});
      }
  }
}

// -- the rewrite ------------------------------------------------------------------------------------------------------

bool lowerSubsetScan(LoopSite &S) {
  const LoweringEntry &E = *S.Entry;
  if (!S.Features.has(Feat_64Bit | Feat_AVX2 | Feat_BMI | Feat_BMI2))
    return S.fail("the function may not use AVX2, BMI and BMI2");
  if (!S.F.getParent()->getTargetTriple().isOSBinFormatELF())
    return S.fail("the kernels are for ELF");
  if (S.Loads.size() != 1 || !S.Loads[0])
    return S.fail("not the one load that the plan names");
  LoadInst *Byte = S.Loads[0];
  if (S.LI.getLoopFor(Byte->getParent()) != &S.L || !Byte->getType()->isIntegerTy(8) || !Byte->isSimple() || Byte->getPointerAddressSpace())
    return S.fail("the load is no plain byte of this very loop");

  // What the loop does, found again.
  const Probe P(S.L, S.LI, Byte, S.DL);
  if (!P.Why.empty())
    return S.fail(P.Why);
  const Subset &Run = P.Groups[0];
  const CopyMode Mode = Run.Does.Mode;
  if (toHex(packed(Run.Set), /*LowerCase=*/true) != E.paramStr("set"))
    return S.fail("the plan is about another set of bytes");
  if (E.paramStr("copy", "none") != nameOf(Mode))
    return S.fail("the plan copies in another way");
  Counted C;
  if (std::string Why; !count(P, Run, S.L, C, Why))
    return S.fail(Why);

  // What the plan wants to look with. The tables have to skip exactly this set.
  ByteRunSpec R;
  if (std::string Why; !readClass(E, R, Why))
    return S.fail(StringRef(Why).starts_with("a table") ? Why : "no such class of bytes, or other tables than it needs");
  if (R.Set != Run.Set)
    return S.fail("the tables are for another set of bytes");
  if (std::string Why; !readCredit(E, R, Why))
    return S.fail(Why);
  R.GoesOn = P.GoesOn;
  const bool Credit = R.HasCredit && R.GoesOn;
  const int64_t Count = E.paramInt("peel", 0), Again = Credit ? E.paramInt("again", 8) : 0;
  if (Count < 0 || Count > kMostPeeled || Again < Credit || Again > kMostPeeled)
    return S.fail("no such number of turns to peel");
  if (const int64_t Copies = Count + Again + (Credit && !Count); Copies && uint64_t(Copies) * turnSize(S.L) > kMostCopied)
    return S.fail("a turn is too long to be copied so often");
  else if (Copies && !LoopGuard::canPeelLoop(S.L, S.Why))
    return false;
  if (Mode == CopyMode::Widen1to4) {
    Function *Widen = widenKernel(*S.F.getParent());
    if (E.paramStr("widen") != Widen->getName()) {
      if (Widen->use_empty())
        Widen->eraseFromParent();
      return S.fail("the plan was proved for another kernel that widens");
    }
  }

  // From here on the function changes.
  LoopGuard::markLoweredLoop(S.L, /*DisableVectorize=*/true, /*DisableUnroll=*/false, /*AlignBytes=*/0); // now, while the LoopInfo still knows the loop
  R.Moves = stepsOf(P, Run);
  R.Copy = Mode;
  R.Entry = Count ? EntryOrder::PeelFirst : EntryOrder::LengthFirst;
  R.Place = E.paramBool("outline", true) ? Placement::RegionFar : Placement::KernelFar;
  R.Reenter = Credit ? ReenterMode::Credit : ReenterMode::Never;
  R.PeelTurns = unsigned(Count), R.AgainTurns = unsigned(Again);
  R.MinTurns = E.min();
  emitByteRun(R, {S.L, S.DT, S.LI, Byte->getDebugLoc(), C, P.Address, Mode != CopyMode::None ? &Run.Does.To : nullptr});
  return true;
}

// The kernel in LLVM IR, to be compiled and proved.
void emitSubsetWidenKernel(Module &M) { widenKernel(M); }

} // namespace detail
} // namespace evis::seq
