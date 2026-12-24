// evis_vec_ir.h - Engine A: what its files know about formulas. Private to evis_vec*.cpp; evis_vec.h is what everybody else sees, and that one is frozen.
//
// A file of Engine A executes one turn of a loop on symbols. Every value becomes a formula (`Node`), every condition a `Guard`. The turn is written down as
// text, its hash is what a plan names, and the same formulas become code again: one number at a time in front of a loop (`Scalars`), W at a time in the block.
//
// TWO FAMILIES OF RULES. Formulas are made smaller while they are made, and how is a part of the hash. evis_vec_symbolic.cpp and evis_vec_coldexit.cpp use
// `Terms`, which knows ranges, puts bytes together and takes them apart. evis_vec_reduce.cpp and evis_vec_dynout.cpp use `LeanTerms`, which does little. What
// both do in the same way is in `Formulas`. Nothing here is trusted: the planner proves the turn that comes out, not the rules.
//
// ORDER MATTERS. Nodes are numbered as they are made, and operands are sorted by number. Two calls that change places can change the text of a turn, and
// then no plan knows it any more. tools/test_evis_h1_ir_parity.py watches that.
#ifndef EVIS_VEC_IR_H
#define EVIS_VEC_IR_H

#include "evis_vec.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/IRBuilder.h"

#include <map>
#include <memory>
#include <optional>

namespace evis::vec::detail {

llvm::Function *copyKernel(llvm::Module &M);                  // evis_vec_symbolic.cpp: (dst, distance, length), right if the source does not begin inside of dst[1 .. length)
bool isColdBailoutBlock(llvm::BasicBlock *B, llvm::Loop &L); // evis_vec_coldexit.cpp: does a turn that comes here end in a panic or the like?

} // namespace evis::vec::detail

// The files of Engine A say `using namespace ir` inside of evis::vec. Then ir::Lin hides evis::Lin.
namespace evis::vec::ir {

using namespace llvm; // seen by nobody but these files
using IR = IRBuilder<>;

// -- formulas ---------------------------------------------------------------------------------------------------------------

// All values are bit vectors of at most 64 bits, floats and pointers too. The names, `opName`, are those that tools/pare_opt_x86_ext/turns.py reads.
enum class Op : uint8_t {
  Const, Sym, Init, Start, // a number; a value from before the loop; memory before the loop; a carried value that nobody has explained yet
  Carried,                 // the same for `LeanTerms`: phi number C[0] of the header
  Kept,                    // DynOut: how far the cursors have moved
  Turn,                    // the number of the turn
  Sum,                     // C[0] + the sum of A[i] * C[i + 1]
  Mul, And, Or, Xor, Not, Shl, LShr, AShr, ZExt, SExt,
  Ext,    // W bits of A[0] from bit C[0] on
  Concat, // lowest first
  Load,   // memory at A[0], which moves with the turn or depends on data
  Eq, ULt, SLt, Select, UMin, UMax, SMin, SMax,
  FAdd, FSub, FMul, FDiv, FSqrt, FMA, FPExt, FPTrunc, SIToFP, UIToFP, FCmp,
  BitReverse, Ctlz, Cttz, UAddSat, USubSat, SAddSat, SSubSat, UDiv, URem, SDiv, SRem // last, and in the order of BitopKind. C[0] is the divisor
};
constexpr Op bitop(detail::BitopKind K) { return Op(unsigned(Op::BitReverse) + unsigned(K)); }
static_assert(bitop(detail::BitopKind::Ctlz) == Op::Ctlz && bitop(detail::BitopKind::Cttz) == Op::Cttz && bitop(detail::BitopKind::UAddSat) == Op::UAddSat &&
              bitop(detail::BitopKind::USubSat) == Op::USubSat && bitop(detail::BitopKind::SAddSat) == Op::SAddSat && bitop(detail::BitopKind::SSubSat) == Op::SSubSat &&
              bitop(detail::BitopKind::UDiv) == Op::UDiv && bitop(detail::BitopKind::URem) == Op::URem && bitop(detail::BitopKind::SDiv) == Op::SDiv &&
              bitop(detail::BitopKind::SRem) == Op::SRem);

enum class Dialect : uint8_t { Lanes, ColdExit, Reduce, DynOut }; // whose formulas these are
constexpr bool lean(Dialect D) { return D == Dialect::Reduce || D == Dialect::DynOut; }
const char *opName(Op K, Dialect D);

struct Node {
  Op K;
  unsigned W, Id;
  SmallVector<const Node *, 3> A;
  SmallVector<APInt, 2> C;
  Value *V = nullptr;
  // What it depends on: the turn number; what a turn loads; a `Start`; how far the cursors are; a shift by a number that may be too large, and then it has
  // no value: a freeze of it would give one that no formula knows; which of the `Carried`, a bit for each.
  bool Turns = false, Data = false, Open = false, Keeps = false, Shifts = false;
  uint32_t Uses = 0;
  bool isConst() const { return K == Op::Const; }
  bool isConst(uint64_t X) const { return K == Op::Const && C[0] == X; }
  bool fixed() const { return !Turns && !Data && !Open && !Keeps && !Uses; }
};
using N = const Node *;
using Facts = DenseMap<N, bool>;

struct Lin { // C + the sum of K * X for all (X, K) in T
  APInt C;
  SmallVector<std::pair<N, APInt>, 4> T;
  explicit Lin(APInt C) : C(std::move(C)) {}
  void add(N X, const APInt &K);
  void add(const Lin &X, const APInt &K);
};

struct Guard {
  enum KindT : uint8_t { Fact, Unsigned, Signed } Kind; // X is `Is`; or: X, a count of fewer than 64 bits, does not wrap around as such a number
  N X;
  bool Is;
  bool operator==(const Guard &G) const { return Kind == G.Kind && X == G.X && Is == G.Is; }
};

struct Fence { // the bytes [Root + Lo, Root + Hi), which a turn only reads if `If` holds
  N Root;
  int64_t Lo, Hi;
  N If;
};

// Data can end the loop, and a block looks at the bytes [Low, High) of one stream before it knows. What a turn reads before any test, FirstMin and Sure
// are the lowest and the highest of these bytes, is there for certain. Whatever lies in a page with one of them may be looked at.
struct PageBounds {
  unsigned Stream = 0;
  int64_t Low = 0, FirstMin = 0, Sure = 0, High = 0;
  bool safe() const { return FirstMin <= Low && Low <= Sure && Sure < High && High - Low <= 2048; }
};

// The pointer that an address is based on, or null. AliasAnalysis is asked about it, and what is written in front of the loop takes its place. So it must
// be the one that the program goes through: a formula only knows addresses. Every walker therefore refuses the steps at which the two could part: `PointerGuard`.
Value *baseOf(N X);

struct PointerGuard { // why not, or null
  static const char *refuse(Dialect D, const Instruction &I); // inttoptr: it can point into anything whose address is known
  // p + (q as usize - p as usize) is the address of q, but it is a pointer into what p points into. `Then` is the address with the index added to it.
  static const char *refuseSum(N Address, N Then);
  static const char *refuseIndex(N Index); // stricter: no pointer may have anything to do with an index
};

// Formulas, each of them stored once.
class Formulas {
  std::map<std::string, std::unique_ptr<Node>> All;

public:
  const Dialect D;
  bool Numbers = false; // a pointer becomes a number in this loop. q + (p - q) is p as a formula, but memory of q: no address says any more what it is based on

  explicit Formulas(Dialect D) : D(D) {}
  virtual ~Formulas() = default;

  N make(Op K, unsigned W, ArrayRef<N> A, ArrayRef<APInt> C = {}, Value *V = nullptr);
  N num(const APInt &X) { return make(Op::Const, X.getBitWidth(), {}, X); }
  N num(unsigned W, uint64_t X) { return num(APInt(W, X)); }
  N bit(bool X) { return num(1, X); }
  N turn(unsigned W = 64) { return make(Op::Turn, W, {}); }

  virtual Lin lin(N X) = 0;
  virtual N sum(Lin X) = 0;
  N add(N X, N Y);
  N sub(N X, N Y);
  N plus(N X, int64_t K);
  N times(N X, const APInt &K);
  N mul(N X, N Y);
  N notOf(N X);
  N zext(N X, unsigned W);

  std::optional<std::pair<N, APInt>> moves(N X);   // the part of X that does not move, and by how much X moves per turn
  std::optional<int64_t> distance(N X, N Y);       // the number of bytes from X to Y if that does not depend on anything
  SmallVector<Value *, 16> values() const;         // all that the formulas name
  Value *base(N X) const { return Numbers ? nullptr : baseOf(X); }

protected:
  Lin parts(N X) const; // of a `Sum`, or X itself
  N made(Lin X);        // a `Sum`, or less where that is enough
};

class Terms final : public Formulas { // Lanes, ColdExit
  DenseMap<N, APInt> Tops;

public:
  explicit Terms(Dialect D) : Formulas(D) {}

  APInt top(N X, const Facts *Given = nullptr); // an upper bound, as an unsigned number. With `Given`, for turns in which these facts hold
  bool positive(N X) { return !top(X).isNegative(); }
  Lin lin(N X) override;
  N sum(Lin X) override;
  N both(Op K, N X, N Y); // and, or, xor
  N shl(N X, N By);
  N lshr(N X, N By);
  N ashr(N X, N By);
  N sext(N X, unsigned W);
  N memory(Op K, N At, unsigned Bytes) { return make(K, 8 * Bytes, {At}); }
  N ext(N X, unsigned Lo, unsigned W);
  N concat(ArrayRef<N> Parts);
  N eq(N X, N Y);
  N ult(N X, N Y);
  N slt(N X, N Y);
  N select(N C, N X, N Y);
  N order(Op K, N X, N Y); // the four minima and maxima

  N again(N X, ArrayRef<N> A); // the same formula over other arguments
  N replace(N X, function_ref<N(N)> Leaf, DenseMap<N, N> &Memo);
  N later(N X, int64_t By);             // what X is `By` turns later
  std::pair<N, int64_t> split(N At);    // a fixed address, as one that memory is sorted by and an offset
};

class LeanTerms final : public Formulas { // Reduce, DynOut
public:
  explicit LeanTerms(Dialect D) : Formulas(D) {}

  Lin lin(N X) override { return parts(X); }
  N sum(Lin X) override { return made(std::move(X)); }
  N both(Op K, N X, N Y);   // and, or, xor
  N shift(Op K, N X, N By); // null: by so much that there is no value
  N sext(N X, unsigned W);
  N low(N X, unsigned W); // the W lowest bits
  N eq(N X, N Y);
  N ult(N X, N Y);
  N slt(N X, N Y);
  N select(N C, N X, N Y);
  N land(N X, N Y) { return select(X, Y, bit(false)); }
  N either(N X, N Y) { return select(X, bit(true), Y); }
  N order(Op K, N X, N Y); // the four minima and maxima

  N reduce(ReduceOp K, N X, N Y);
  // Is X = K(A, R) for an R that knows nothing of the carried value A? Then R; for A itself the number that changes nothing. On a way that leaves A alone
  // a turn contributes that number as well: select(C, K(A, R), A) is K(A, select(C, R, identity)).
  N peel(N X, N A, ReduceOp K);

  N with(N X, DenseMap<N, N> &To); // X with other nodes in place of some. All rules are applied again, so that what gets simpler does
  N clock(N X);                    // with turns in place of what was kept: as if every turn kept something

private:
  N again(N X, ArrayRef<N> A);
};

const char *name(ReduceOp Op);
APInt identity(ReduceOp Op, unsigned W); // the number that changes nothing
// Op of two numbers or of two vectors. A sum gets no flags: what did not wrap in the order of the loop may do so in another one.
Value *emitScalarOp(IR &B, ReduceOp Op, Value *X, Value *Y);
Value *emitFold(IR &B, ReduceOp Op, Value *Lanes, Value *Init); // all lanes, and what the loop begins with

// -- formulas as code -------------------------------------------------------------------------------------------------------

Type *vec(IR &B, unsigned Lanes, unsigned W);

// The operations that numbers and vectors of numbers share. `Lanes` = 0: plain numbers.
struct Maker {
  IR &B;
  unsigned Lanes;
  Dialect D;
  Type *ints(unsigned W) const { return Lanes ? vec(B, Lanes, W) : B.getIntNTy(W); }
  Type *reals(unsigned W) const;
  Value *constant(const APInt &C) const { return ConstantInt::get(ints(C.getBitWidth()), C); }
  Value *operator()(N X, function_ref<Value *(N)> Get) const;
};

// A `freeze` of lanes that were loaded one by one, at least 32 bits together. LLVM would move an ordinary one in front of each load, and what is frozen is read
// into a register first, which takes twice the work of putting it in its lane from memory. Two things keep it here, and neither is an instruction: InstCombine
// does not go over a shuffle that leaves lanes open, and the code generator does not go over an arithmetic fence.
Value *freezeLanes(IR &B, Value *Lanes);

// What comes from outside is frozen: the new code looks at values that the loop might have left alone, and a branch on poison is undefined. Where the loop
// does look, frozen or not is the same.
struct Outside {
  IR B;                                  // in front of everything else
  std::optional<IR> Here;                // where what `At` says is frozen. Without it that is done in front as well
  const Now *At = nullptr;               // a value as it was when the loop was understood, or a phi of the header -> what stands for it now
  ArrayRef<Fence> Fences;                // memory in front of the loop that may not be read just like that. See `Summary` in evis_vec_symbolic.cpp
  DenseMap<Value *, Value *> Frozen;
  DenseMap<N, Value *> Loaded;

  explicit Outside(Instruction *Where, Instruction *There = nullptr, const Now *At = nullptr) : B(Where), At(At) {
    if (There)
      Here.emplace(There);
  }
  Value *get(Value *V);
};

// Plain numbers at one turn.
struct Scalars {
  IR &B;
  Formulas &T;
  Outside &Out;
  Value *Time = nullptr; // the turn, or null where nothing depends on it
  DenseMap<N, Value *> Memo = DenseMap<N, Value *>();

  static bool isPointer(N X) { return X->W == 64 && baseOf(X); } // one pointer from outside and a number
  Value *ptr(N X);
  Value *operator()(N X);
};

// How many turns pass before a guard fails, at least. Exact as long as nothing wraps around, and never too many.
Value *turnsUntil(IR &B, Scalars &At, const Guard &G);

} // namespace evis::vec::ir

#endif // EVIS_VEC_IR_H
