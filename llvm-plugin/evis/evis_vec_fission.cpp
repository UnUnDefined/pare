// evis_vec_fission.cpp - Engine A: ordered recurrences. A turn needs what the turn before it left behind, so turns stay in their order, one after the other.
// But inside of a turn most of the work is the same operation on numbers that do not depend on each other, and only a chain of cheap ones has an order:
//
//   for (i = 7; i >= 0; i--) { s = sat(s - round(r[i] * v[i])); v[i + 1] = sat(v[i] + round(r[i] * s)); }  v[0] = out[t] = s;
//
// becomes: eight products at once, eight differences one after the other, eight products, eight sums. The state, v, is in a register from turn to turn.
//
//   Turn       executes a turn on symbols. Memory at an address that does not move is a cell. One that moves by the same number of bytes in each turn is a stream.
//   Lanes      finds the operations: a value of 16 bits is what some operation on at most two others makes of them. Which one is not read off the instructions
//              but tried out on numbers, so it does not matter how the program spells a rounded product or a saturated sum.
//   Schedule   packs of the same operation, and chains, in an order in which everything is there before it is used.
//   Emit       the same code in front of the loop and in a sample function, which is what gets proved.
//
// NOTHING HERE IS TRUSTED. fission_proofs.py proves the lanes from the contract of Layer 1, and the machine code of the sample from the lanes. What was tried out
// on numbers only says what to prove.
//
// WHAT IS ASKED BEFORE THE FAST LOOP. First the number of turns alone. Then: cells and streams are apart where one of them is written, unless LLVM knows; and
// no coefficient is -32768 where the program saturates -32768 * -32768 to 32767, for `vpmulhrsw` gives -32768. If one is, the loop runs as it was.
//
// evis_vec_fission.h declares what evis_vec.cpp calls. It is not included here before build_evis.sh lists it, for that does not build a file with a header it does not
// know. The merge does both: docs/w4_fission_report.md.
#include "evis_vec_fission.h"
#include "evis_vec_ir.h"

#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/LoopIterator.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/ConstantRange.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsX86.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"

using namespace llvm;

namespace evis::vec::detail {
namespace {

using IR = IRBuilder<>;
constexpr unsigned kBits = 128;                       // of a vector
constexpr int64_t kFarthest = 4096;                   // bytes between the first and the last cell of an area
constexpr unsigned kMostNodes = 20000, kMostCuts = 12, kMostObjects = 5;
constexpr uint64_t kMostTurns = uint64_t(1) << 48;    // so that no size wraps around

uint64_t ones(unsigned W) { return W >= 64 ? ~uint64_t(0) : (uint64_t(1) << W) - 1; }
int64_t asSigned(uint64_t X, unsigned W) { return SignExtend64(X & ones(W), W); }

// -- formulas ------------------------------------------------------------------------------------------------------------------

enum class Fn : uint8_t { // Cell to Fix are leaves
  Const, Cell, In, Phi, Fix, Add, Sub, Mul, And, Or, Xor, Shl, LShr, AShr, ZExt, SExt, Trunc, Eq, ULt, SLt, Select, SMin, SMax, UMin, UMax, SAdd, SSub, UAdd, USub, Concat
};

struct Node {
  Fn K;
  unsigned W, Id;
  SmallVector<const Node *, 3> A;
  uint64_t C;    // the number; of a leaf: which one
  int64_t Off;   // Cell, In: byte
  ConstantRange R;
  bool leaf() const { return K >= Fn::Cell && K <= Fn::Fix; }
};
using N = const Node *;

uint64_t compute(N X, ArrayRef<uint64_t> A) {
  const unsigned W = X->W, V = X->A.empty() ? W : X->A[0]->W;
  auto S = [&](unsigned I) { return asSigned(A[I], X->A[I]->W); };
  auto Clamp = [&](__int128 Y, bool Signed) {
    const __int128 Low = Signed ? -(__int128(1) << (W - 1)) : 0, Top = Signed ? (__int128(1) << (W - 1)) - 1 : (__int128(1) << W) - 1;
    return uint64_t(Y < Low ? Low : Y > Top ? Top : Y);
  };
  uint64_t R = 0;
  switch (X->K) {
  case Fn::Const: R = X->C; break;
  case Fn::Add: R = A[0] + A[1]; break;
  case Fn::Sub: R = A[0] - A[1]; break;
  case Fn::Mul: R = A[0] * A[1]; break;
  case Fn::And: R = A[0] & A[1]; break;
  case Fn::Or: R = A[0] | A[1]; break;
  case Fn::Xor: R = A[0] ^ A[1]; break;
  case Fn::Shl: R = A[1] < W ? A[0] << A[1] : 0; break;
  case Fn::LShr: R = A[1] < W ? A[0] >> A[1] : 0; break;
  case Fn::AShr: R = uint64_t(S(0) >> std::min<uint64_t>(A[1], W - 1)); break;
  case Fn::ZExt: case Fn::Trunc: R = A[0]; break;
  case Fn::SExt: R = uint64_t(S(0)); break;
  case Fn::Eq: R = A[0] == A[1]; break;
  case Fn::ULt: R = A[0] < A[1]; break;
  case Fn::SLt: R = S(0) < S(1); break;
  case Fn::Select: R = A[0] ? A[1] : A[2]; break;
  case Fn::SMin: R = S(0) < S(1) ? A[0] : A[1]; break;
  case Fn::SMax: R = S(0) < S(1) ? A[1] : A[0]; break;
  case Fn::UMin: R = std::min(A[0], A[1]); break;
  case Fn::UMax: R = std::max(A[0], A[1]); break;
  case Fn::SAdd: R = Clamp(__int128(S(0)) + S(1), true); break;
  case Fn::SSub: R = Clamp(__int128(S(0)) - S(1), true); break;
  case Fn::UAdd: R = Clamp(__int128(A[0]) + A[1], false); break;
  case Fn::USub: R = Clamp(__int128(A[0]) - A[1], false); break;
  case Fn::Concat:
    for (unsigned I = 0; I < A.size(); ++I)
      R |= A[I] << (I * V);
    break;
  case Fn::Cell: case Fn::In: case Fn::Phi: case Fn::Fix: llvm_unreachable("a leaf has the value that it is given");
  }
  return R & ones(W);
}

ConstantRange rangeOf(Fn K, unsigned W, ArrayRef<N> A) {
  auto R = [&](unsigned I) -> const ConstantRange & { return A[I]->R; };
  switch (K) {
  case Fn::Add: return R(0).add(R(1));
  case Fn::Sub: return R(0).sub(R(1));
  case Fn::Mul: return R(0).multiply(R(1));
  case Fn::And: return R(0).binaryAnd(R(1));
  case Fn::Shl: return R(0).shl(R(1));
  case Fn::LShr: return R(0).lshr(R(1));
  case Fn::AShr: return R(0).ashr(R(1));
  case Fn::ZExt: return R(0).zeroExtend(W);
  case Fn::SExt: return R(0).signExtend(W);
  case Fn::Trunc: return R(0).truncate(W);
  case Fn::Select: return R(1).unionWith(R(2));
  case Fn::SMin: return R(0).smin(R(1));
  case Fn::SMax: return R(0).smax(R(1));
  case Fn::UMin: return R(0).umin(R(1));
  case Fn::UMax: return R(0).umax(R(1));
  default: return ConstantRange::getFull(W);
  }
}

class Formulas {
  std::vector<std::unique_ptr<Node>> All;
  std::map<std::tuple<Fn, unsigned, uint64_t, int64_t, SmallVector<unsigned, 3>>, N> Known;

public:
  bool full() const { return All.size() > kMostNodes; }
  N make(Fn K, unsigned W, ArrayRef<N> A, uint64_t C = 0, int64_t Off = 0) {
    SmallVector<unsigned, 3> Ids;
    for (N X : A)
      Ids.push_back(X->Id);
    N &Slot = Known[{K, W, C, Off, Ids}];
    if (Slot)
      return Slot;
    ConstantRange R = K == Fn::Const ? ConstantRange(APInt(W, C)) : rangeOf(K, W, A);
    All.push_back(std::unique_ptr<Node>(new Node{K, W, unsigned(All.size()), SmallVector<N, 3>(A.begin(), A.end()), C, Off, std::move(R)}));
    N X = Slot = All.back().get();
    if (K != Fn::Const && !X->leaf() && all_of(A, [](N Y) { return Y->K == Fn::Const; })) {
      SmallVector<uint64_t, 4> V;
      for (N Y : A)
        V.push_back(Y->C);
      N Folded = num(W, compute(X, V)); // may move `Slot`
      return Known[{K, W, C, Off, Ids}] = Folded;
    }
    return X;
  }
  N num(unsigned W, uint64_t C) { return make(Fn::Const, W, {}, C & ones(W)); }
  N bit(bool X) { return num(1, X); }
  static bool is(N X, uint64_t C) { return X->K == Fn::Const && X->C == (C & ones(X->W)); }
  N both(N X, N Y) { return is(X, 1) || X == Y ? Y : is(Y, 1) ? X : is(X, 0) || is(Y, 0) ? bit(false) : make(Fn::And, 1, {X, Y}); }
  N either(N X, N Y) {
    if (is(X, 0) || X == Y)
      return Y;
    if (is(Y, 0))
      return X;
    return is(X, 1) || is(Y, 1) || X == invert(Y) ? bit(true) : make(Fn::Or, 1, {X, Y});
  }
  N invert(N X) { return X->K == Fn::Xor && X->W == 1 && is(X->A[1], 1) ? X->A[0] : make(Fn::Xor, 1, {X, bit(true)}); }
  N select(N C, N X, N Y) { return X == Y || is(C, 1) ? X : is(C, 0) ? Y : make(Fn::Select, X->W, {C, X, Y}); }
  N cast(Fn K, unsigned W, N X) {
    if (X->W == W)
      return X;
    if (K == Fn::Trunc && (X->K == Fn::SExt || X->K == Fn::ZExt) && X->A[0]->W >= W)
      return cast(Fn::Trunc, W, X->A[0]);
    return make(K, W, {X});
  }
  N part(N X, unsigned Lo, unsigned W) { // W bits from bit Lo on
    if (X->K == Fn::Concat && X->A[0]->W == W && Lo % W == 0)
      return X->A[Lo / W];
    return cast(Fn::Trunc, W, Lo ? make(Fn::LShr, X->W, {X, num(X->W, Lo)}) : X);
  }
};

// -- lanes ---------------------------------------------------------------------------------------------------------------------

// What a vector does to each of its lanes. Fission::Names has the names that fission_proofs.py knows them by, in the same order.
enum class Lane : uint8_t { Add, Sub, SAdd, SSub, UAdd, USub, Or, Xor, And, Mul, SMin, SMax, UMin, UMax, MulR, MulRSat, MulQ, MulHS, MulHU, Shl, LShr, AShr };
constexpr const char *kNames[] = {"add",  "sub",  "sadds", "ssubs", "uadds", "usubs",     "or",   "xor",   "and",   "mul", "smin",
                                  "smax", "umin", "umax",  "mulrs", "mulrs_sat", "mulq", "mulhs", "mulhu", "shl", "lshr", "ashr"};
constexpr unsigned kLaneOps = unsigned(Lane::AShr) + 1;
static_assert(std::size(kNames) == kLaneOps);
// x op 0 is x. Only these can stand in a chain: a lane that a link does not concern takes 0.
bool links(Lane K) { return K <= Lane::Xor; }
bool swaps(Lane K) { return K != Lane::Sub && K != Lane::SSub && K != Lane::USub && K < Lane::Shl; }
bool wordsOnly(Lane K) { return K >= Lane::MulR && K <= Lane::MulHU; }

uint64_t compute(Lane K, unsigned W, uint64_t X, uint64_t Y) {
  const __int128 A = asSigned(X, W), B = asSigned(Y, W), Low = -(__int128(1) << (W - 1)), Top = -Low - 1, All = (__int128(1) << W) - 1;
  auto Clamp = [](__int128 V, __int128 L, __int128 H) { return uint64_t(V < L ? L : V > H ? H : V); };
  uint64_t R = 0;
  switch (K) {
  case Lane::Add: R = X + Y; break;
  case Lane::Sub: R = X - Y; break;
  case Lane::SAdd: R = Clamp(A + B, Low, Top); break;
  case Lane::SSub: R = Clamp(A - B, Low, Top); break;
  case Lane::UAdd: R = Clamp(__int128(X) + Y, 0, All); break;
  case Lane::USub: R = Clamp(__int128(X) - Y, 0, All); break;
  case Lane::Or: R = X | Y; break;
  case Lane::Xor: R = X ^ Y; break;
  case Lane::And: R = X & Y; break;
  case Lane::Mul: R = X * Y; break;
  case Lane::SMin: R = A < B ? X : Y; break;
  case Lane::SMax: R = A < B ? Y : X; break;
  case Lane::UMin: R = std::min(X, Y); break;
  case Lane::UMax: R = std::max(X, Y); break;
  case Lane::MulR: R = uint64_t((A * B + 16384) >> 15); break;                    // vpmulhrsw: -32768 * -32768 is -32768
  case Lane::MulRSat: R = Clamp((A * B + 16384) >> 15, Low, Top); break;          // here it is 32767
  case Lane::MulQ: R = uint64_t((A * B) >> 15); break;
  case Lane::MulHS: R = uint64_t((A * B) >> 16); break;
  case Lane::MulHU: R = uint64_t((__int128(X) * Y) >> 16); break;
  case Lane::Shl: R = Y < W ? X << Y : 0; break;
  case Lane::LShr: R = Y < W ? X >> Y : 0; break;
  case Lane::AShr: R = uint64_t(asSigned(X, W) >> std::min<uint64_t>(Y, W - 1)); break;
  }
  return R & ones(W);
}

struct LaneNode {
  Fn T;                  // a leaf, a number, or Fn::Add for all operations
  Lane K = Lane::Add;
  int A = -1, B = -1;
  uint64_t C = 0;
  int64_t Off = 0;
  bool op() const { return T == Fn::Add; }
};

// -- what the program names ------------------------------------------------------------------------------------------------------

struct Affine { // C + the sum of K * symbol, modulo 2^W
  struct Term {
    unsigned Sym;
    uint8_t Ext; // 0: as it is, 1: zero-extended, 2: sign-extended
    uint64_t K;
    bool operator==(const Term &X) const { return Sym == X.Sym && Ext == X.Ext && K == X.K; }
  };
  unsigned W = 64;
  uint64_t C = 0;
  SmallVector<Term, 3> T;
};

struct Object { // an area of cells, or a stream
  Affine Root;  // without its number
  bool Stream = false;
  int64_t Stride = 0, Lo = INT64_MAX, Hi = INT64_MIN;
  bool Reads = false, Writes = false;
  SmallVector<Value *, 8> Ptrs;
};

struct Trip { // the turn that leaves is the first one with X0 + k * Step at the limit: equal to it, or not below it any more (above it, if Step is -1)
  enum KindT : uint8_t { Equal, Unsigned, Signed } Kind = Equal;
  Affine X0, Limit;
  int64_t Step = 0;
};

struct Link {
  Lane K;
  int P, To; // To = K(the one before, P)
};
struct Step {
  enum KindT : uint8_t { Pack, Ladder, Last } Kind = Pack;
  Lane K = Lane::Add;               // Pack
  SmallVector<int, 8> Nodes, A, B;  // by lane, -1: nothing. Ladder: Nodes says where each value of the chain ends up
  int First = -1;                   // Ladder, Last
  SmallVector<Link, 8> Links;
  bool Mend = false;                // Pack of MulRSat: no operand is known before the loop, so -32768 * -32768 is mended in each turn
};
struct Leave { // a value of the last turn
  PHINode *P = nullptr;       // of the exit block. None yet if the value is used far behind the loop
  Value *V = nullptr;         // what the loop makes
  Value *Same = nullptr;      // from outside
  int Node = -1;              // or a lane, sign-extended to the type of V
  bool Counts = false;        // or this in the last turn
  Affine At;
  uint64_t Step = 0;
};

} // namespace

struct PreparedFission {
  BasicBlock *Header = nullptr, *Latch = nullptr, *Exit = nullptr;
  unsigned LW = 16;
  std::string Text, Turn; // JSON, and its hash, which a plan names
  Formulas T;
  std::vector<LaneNode> P;
  MapVector<Value *, unsigned> Syms;
  SmallVector<Object, 6> Objects;
  Trip Turns;
  SmallVector<PHINode *, 8> Phis;              // carried in a register by the program, those that count
  SmallVector<int, 8> PhiNext;                 // lanes
  std::map<std::pair<unsigned, int64_t>, int> Cells; // what a turn leaves in the cells that it writes
  std::set<std::pair<unsigned, int64_t>> Touched;    // all cells that a turn looks at or writes
  struct OutT { unsigned Object; int64_t Off; int Node; };
  SmallVector<OutT, 4> Outs;                   // in the order of the program
  struct Pair { unsigned A, B; bool Ask; };
  SmallVector<Pair, 8> Apart;
  SmallVector<int, 8> NotLeast;                // coefficients that must not be -32768
  SmallVector<SmallVector<int, 8>, 2> State;   // registers from turn to turn: the leaf in each lane, or -1
  SmallVector<Step, 8> Steps;
  SmallVector<Leave, 4> Leaves;
  unsigned Count = 0;                          // steps of the turn, see Walk::price

  unsigned lanes() const { return kBits / LW; }
  unsigned unit() const { return LW / 8; }
  bool understand(LoopSite &S);
  json::Object about(function_ref<json::Value(const Value *)> Names) const;

  bool changes(const LaneNode &X) const { return X.T == Fn::Phi || (X.T == Fn::Cell && Cells.count({unsigned(X.C), X.Off})); }
  bool fixed(int I) const { return !P[I].op() && P[I].T != Fn::In && !changes(P[I]); }
  int after(int Leaf) const { return P[Leaf].T == Fn::Phi ? PhiNext[P[Leaf].C] : Cells.at({unsigned(P[Leaf].C), P[Leaf].Off}); }

private:
  friend struct Walk;
  friend struct Mapper;
  friend struct Scheduler;
  void write();
};

// -- one turn on symbols ---------------------------------------------------------------------------------------------------------

struct Walk {
  PreparedFission &R;
  LoopSite &S;
  ScalarEvolution &SE;
  Formulas &T;
  Loop &L;
  BasicBlock *Latch;
  DenseMap<Value *, N> Env;
  DenseMap<BasicBlock *, N> Reach;
  DenseMap<PHINode *, unsigned> PhiAt;
  std::map<std::pair<unsigned, int64_t>, N> Now; // cells that the turn has written so far
  struct Store { unsigned Object; int64_t Off; N Val; };
  SmallVector<Store, 4> Outs;
  bool Written = false; // a stream

  Walk(PreparedFission &R, LoopSite &S, ScalarEvolution &SE) : R(R), S(S), SE(SE), T(R.T), L(S.L), Latch(S.L.getLoopLatch()) {}
  bool no(const Twine &Why) { return S.fail(Why); }

  unsigned symbol(Value *V) { return R.Syms.insert({V, unsigned(R.Syms.size())}).first->second; }

  bool affine(const SCEV *X, uint64_t K, Affine &Out) {
    if (auto *C = dyn_cast<SCEVConstant>(X)) {
      Out.C += K * uint64_t(C->getAPInt().getSExtValue());
      return true;
    }
    if (auto *A = dyn_cast<SCEVAddExpr>(X))
      return all_of(A->operands(), [&](const SCEV *Y) { return affine(Y, K, Out); });
    if (auto *M = dyn_cast<SCEVMulExpr>(X); M && M->getNumOperands() == 2 && isa<SCEVConstant>(M->getOperand(0)))
      return affine(M->getOperand(1), K * uint64_t(cast<SCEVConstant>(M->getOperand(0))->getAPInt().getSExtValue()), Out);
    uint8_t Ext = 0;
    if (isa<SCEVZeroExtendExpr, SCEVSignExtendExpr>(X))
      Ext = isa<SCEVZeroExtendExpr>(X) ? 1 : 2, X = cast<SCEVCastExpr>(X)->getOperand();
    else if (isa<SCEVPtrToIntExpr>(X))
      X = cast<SCEVCastExpr>(X)->getOperand();
    auto *U = dyn_cast<SCEVUnknown>(X);
    if (!U || isa<Constant>(U->getValue()) || !SE.isLoopInvariant(U, &L))
      return false;
    Type *Ty = U->getValue()->getType();
    if (!(Ty->isPointerTy() ? Ty->getPointerAddressSpace() == 0 : Ty->isIntegerTy() && Ty->getIntegerBitWidth() <= 64))
      return false;
    const unsigned Sym = symbol(U->getValue());
    for (auto *It = Out.T.begin(); It != Out.T.end(); ++It)
      if (It->Sym == Sym && It->Ext == Ext) {
        if (!(It->K += K))
          Out.T.erase(It);
        return true;
      }
    Out.T.push_back({Sym, Ext, K});
    return true;
  }
  bool affineOf(const SCEV *X, unsigned W, Affine &Out) {
    Out = Affine();
    Out.W = W;
    if (!affine(X, 1, Out))
      return false;
    Out.C &= ones(W);
    for (Affine::Term &Y : Out.T)
      Y.K &= ones(W);
    llvm::sort(Out.T, [](const Affine::Term &X, const Affine::Term &Y) { return std::tie(X.Sym, X.Ext) < std::tie(Y.Sym, Y.Ext); });
    return true;
  }
  // X = Start + k * Step in turn k. Step is 0 if it does not move.
  bool moving(const SCEV *X, unsigned W, Affine &Start, int64_t &Step) {
    Step = 0;
    if (auto *A = dyn_cast<SCEVAddRecExpr>(X)) {
      auto *By = dyn_cast<SCEVConstant>(A->getStepRecurrence(SE));
      if (A->getLoop() != &L || !A->isAffine() || !By)
        return false;
      Step = By->getAPInt().getSExtValue();
      X = A->getStart();
    }
    return SE.isLoopInvariant(X, &L) && affineOf(X, W, Start);
  }

  // The object that this address belongs to, and the byte.
  std::optional<std::pair<unsigned, int64_t>> place(Value *Ptr, unsigned Bytes, bool Write) {
    Affine At;
    int64_t Stride;
    auto No = [&](const char *Why) {
      no(Why);
      return std::nullopt;
    };
    if (Ptr->getType()->getPointerAddressSpace() || !moving(SE.getSCEV(Ptr), 64, At, Stride) || At.T.empty())
      return No("an address that neither stays nor moves evenly");
    const int64_t Off = int64_t(At.C);
    At.C = 0;
    if (std::abs(Off) > kFarthest || std::abs(Stride) > kFarthest)
      return No("an address too far from its base");
    unsigned I = 0;
    for (; I < R.Objects.size(); ++I)
      if (R.Objects[I].Root.T == At.T && R.Objects[I].Stride == Stride)
        break;
    if (I == R.Objects.size()) {
      if (I == kMostObjects)
        return No("too many areas of memory");
      R.Objects.push_back({});
      R.Objects[I].Root = At, R.Objects[I].Stream = Stride != 0, R.Objects[I].Stride = Stride;
    }
    Object &O = R.Objects[I];
    O.Lo = std::min(O.Lo, Off), O.Hi = std::max(O.Hi, Off + int64_t(Bytes));
    (Write ? O.Writes : O.Reads) = true;
    if (!is_contained(O.Ptrs, Ptr))
      O.Ptrs.push_back(Ptr);
    return std::pair(I, Off);
  }
  N cell(unsigned Object, int64_t Off) {
    R.Touched.insert({Object, Off});
    if (auto It = Now.find({Object, Off}); It != Now.end())
      return It->second;
    return T.make(Fn::Cell, R.LW, {}, Object, Off);
  }
  bool certain(BasicBlock *B) { return S.DT.dominates(B, Latch); }

  N outer(Value *V, unsigned Depth = 0) {
    if (auto *C = dyn_cast<ConstantInt>(V))
      return C->getBitWidth() <= 64 ? T.num(C->getBitWidth(), C->getZExtValue()) : nullptr;
    if (!V->getType()->isIntegerTy() || V->getType()->getIntegerBitWidth() > 64 || isa<Constant>(V))
      return nullptr;
    const unsigned W = V->getType()->getIntegerBitWidth();
    if (auto *X = dyn_cast<SExtInst>(V); X && isa<Instruction>(X->getOperand(0)) && X->getOperand(0)->getType()->isIntegerTy(R.LW)) // a contract knows this number and not what it was made of
      return T.make(Fn::SExt, W, {T.make(Fn::Fix, R.LW, {}, symbol(V))});
    if (auto *I = dyn_cast<Instruction>(V); I && W != R.LW && Depth < 8 && isa<CastInst, BinaryOperator, ICmpInst, SelectInst>(I)) // LLVM has moved it out of the loop
      if (N X = apply(*I, [&](Value *Y) { return outer(Y, Depth + 1); }))
        return X;
    return T.make(Fn::Fix, W, {}, symbol(V));
  }
  // A carried number of a lane's width, or a wider register that never has more in it than such a number and its sign: LLVM keeps a cell like that if it
  // knows that nobody else writes it. fission_proofs.py proves both ends of it.
  bool narrow(const PHINode &P) {
    const unsigned W = P.getType()->isIntegerTy() ? P.getType()->getIntegerBitWidth() : 0;
    return W == R.LW || (W > R.LW && W <= 64 && all_of(P.incoming_values(), [&](Value *X) { return ComputeNumSignBits(X, S.F.getDataLayout()) > W - R.LW; }));
  }
  N value(Value *V) {
    if (auto It = Env.find(V); It != Env.end())
      return It->second;
    if (auto *I = dyn_cast<Instruction>(V); I && L.contains(I)) {
      auto *P = dyn_cast<PHINode>(I);
      if (!P || P->getParent() != L.getHeader() || !narrow(*P))
        return nullptr;
      auto [It, New] = PhiAt.insert({P, unsigned(R.Phis.size())});
      if (New)
        R.Phis.push_back(P);
      N X = T.make(Fn::Phi, R.LW, {}, It->second);
      return Env[V] = P->getType()->isIntegerTy(R.LW) ? X : T.make(Fn::SExt, P->getType()->getIntegerBitWidth(), {X});
    }
    return Env[V] = outer(V);
  }

  N apply(Instruction &I, function_ref<N(Value *)> Get) {
    Type *Ty = I.getType();
    if (!Ty->isIntegerTy() || Ty->getIntegerBitWidth() > 64)
      return nullptr;
    const unsigned W = Ty->getIntegerBitWidth();
    SmallVector<N, 3> A;
    auto Args = [&](unsigned Count) {
      for (unsigned K = 0; K < Count; ++K) {
        Type *At = I.getOperand(K)->getType();
        N X = At->isIntegerTy() && At->getIntegerBitWidth() <= 64 ? Get(I.getOperand(K)) : nullptr;
        if (!X)
          return false;
        A.push_back(X);
      }
      return true;
    };
    if (auto *B = dyn_cast<BinaryOperator>(&I)) {
      static const std::pair<unsigned, Fn> Known[] = {{Instruction::Add, Fn::Add}, {Instruction::Sub, Fn::Sub}, {Instruction::Mul, Fn::Mul}, {Instruction::And, Fn::And}, {Instruction::Or, Fn::Or},
                                                      {Instruction::Xor, Fn::Xor}, {Instruction::Shl, Fn::Shl}, {Instruction::LShr, Fn::LShr}, {Instruction::AShr, Fn::AShr}};
      for (auto [Code, K] : Known)
        if (B->getOpcode() == Code)
          return Args(2) ? (W == 1 && K == Fn::And ? T.both(A[0], A[1]) : W == 1 && K == Fn::Or ? T.either(A[0], A[1]) : T.make(K, W, A)) : nullptr;
      return nullptr;
    }
    if (isa<SExtInst, ZExtInst, TruncInst>(I))
      return Args(1) ? T.cast(isa<SExtInst>(I) ? Fn::SExt : isa<ZExtInst>(I) ? Fn::ZExt : Fn::Trunc, W, A[0]) : nullptr;
    if (isa<FreezeInst>(I)) // every number that comes in is frozen
      return Args(1) ? A[0] : nullptr;
    if (isa<SelectInst>(I))
      return Args(3) ? T.select(A[0], A[1], A[2]) : nullptr;
    if (auto *C = dyn_cast<ICmpInst>(&I)) {
      if (!Args(2))
        return nullptr;
      switch (C->getPredicate()) {
      case ICmpInst::ICMP_EQ: return T.make(Fn::Eq, 1, A);
      case ICmpInst::ICMP_NE: return T.invert(T.make(Fn::Eq, 1, A));
      case ICmpInst::ICMP_ULT: return T.make(Fn::ULt, 1, A);
      case ICmpInst::ICMP_SLT: return T.make(Fn::SLt, 1, A);
      case ICmpInst::ICMP_UGT: return T.make(Fn::ULt, 1, {A[1], A[0]});
      case ICmpInst::ICMP_SGT: return T.make(Fn::SLt, 1, {A[1], A[0]});
      case ICmpInst::ICMP_UGE: return T.invert(T.make(Fn::ULt, 1, A));
      case ICmpInst::ICMP_SGE: return T.invert(T.make(Fn::SLt, 1, A));
      case ICmpInst::ICMP_ULE: return T.invert(T.make(Fn::ULt, 1, {A[1], A[0]}));
      case ICmpInst::ICMP_SLE: return T.invert(T.make(Fn::SLt, 1, {A[1], A[0]}));
      default: return nullptr;
      }
    }
    if (auto *C = dyn_cast<IntrinsicInst>(&I)) {
      static const std::pair<unsigned, Fn> Known[] = {{Intrinsic::smin, Fn::SMin}, {Intrinsic::smax, Fn::SMax}, {Intrinsic::umin, Fn::UMin}, {Intrinsic::umax, Fn::UMax},
                                                      {Intrinsic::sadd_sat, Fn::SAdd}, {Intrinsic::ssub_sat, Fn::SSub}, {Intrinsic::uadd_sat, Fn::UAdd}, {Intrinsic::usub_sat, Fn::USub}};
      for (auto [Id, K] : Known)
        if (C->getIntrinsicID() == Id)
          return Args(2) ? T.make(K, W, A) : nullptr;
    }
    return nullptr;
  }

  N edge(BasicBlock *From, BasicBlock *To) {
    N Here = Reach.lookup(From);
    if (Here && isa<UncondBrInst>(From->getTerminator()))
      return Here;
    auto *B = dyn_cast<CondBrInst>(From->getTerminator());
    if (!B || !Here)
      return no("a turn with a switch or the like"), nullptr;
    if (B->getSuccessor(0) == B->getSuccessor(1))
      return Here;
    N C = value(B->getCondition());
    if (!C)
      return no("a branch on something that is not understood"), nullptr;
    return T.both(Here, B->getSuccessor(0) == To ? C : T.invert(C));
  }

  bool load(LoadInst &I) {
    Type *Ty = I.getType();
    if (!I.isSimple())
      return no("a volatile or atomic access");
    if (!certain(I.getParent()))
      return no("a load that only some turns do");
    const unsigned W = Ty->isIntegerTy() ? Ty->getIntegerBitWidth() : 0;
    if (!W || W > 64 || W % R.LW)
      return no("a load of another width");
    auto At = place(I.getPointerOperand(), W / 8, false);
    if (!At)
      return false;
    SmallVector<N, 4> Parts;
    for (unsigned K = 0; K < W / R.LW; ++K) {
      const int64_t Off = At->second + K * R.unit();
      if (R.Objects[At->first].Stream) {
        if (Written)
          return no("a turn reads a stream after it has written one");
        Parts.push_back(T.make(Fn::In, R.LW, {}, At->first, Off));
      } else
        Parts.push_back(cell(At->first, Off));
    }
    Env[&I] = Parts.size() == 1 ? Parts[0] : T.make(Fn::Concat, W, Parts);
    return true;
  }
  bool put(unsigned Object, int64_t Off, N X) {
    if (R.Objects[Object].Stream) {
      Written = true;
      if (any_of(Outs, [&](const Store &Y) { return Y.Object == Object && Y.Off == Off; }))
        return no("a turn writes the same place of a stream twice");
      Outs.push_back({Object, Off, X});
    } else
      R.Touched.insert({Object, Off}), Now[{Object, Off}] = X;
    return true;
  }
  bool store(StoreInst &I) {
    Type *Ty = I.getValueOperand()->getType();
    if (!I.isSimple())
      return no("a volatile or atomic access");
    if (!certain(I.getParent()))
      return no("a store that only some turns do");
    const unsigned W = Ty->isIntegerTy() ? Ty->getIntegerBitWidth() : 0;
    if (!W || W > 64 || W % R.LW)
      return no("a store of another width");
    N X = value(I.getValueOperand());
    if (!X)
      return no("a stored value that is not understood");
    auto At = place(I.getPointerOperand(), W / 8, true);
    if (!At)
      return false;
    for (unsigned K = 0; K < W / R.LW; ++K)
      if (!put(At->first, At->second + K * R.unit(), T.part(X, K * R.LW, R.LW)))
        return false;
    return true;
  }
  bool move(MemTransferInst &I) { // the program shifts its state
    auto *Len = dyn_cast<ConstantInt>(I.getLength());
    if (I.isVolatile() || !certain(I.getParent()) || !Len || Len->getValue().ugt(256) || Len->getZExtValue() % R.unit())
      return no("a block of memory that is not moved in whole cells");
    const unsigned Bytes = unsigned(Len->getZExtValue());
    if (!Bytes)
      return true;
    auto From = place(I.getSource(), Bytes, false), To = From ? place(I.getDest(), Bytes, true) : std::nullopt;
    if (!To)
      return false;
    if (R.Objects[From->first].Stream || R.Objects[To->first].Stream)
      return no("a block of a stream is moved");
    SmallVector<N, 16> Got;
    for (unsigned K = 0; K < Bytes; K += R.unit())
      Got.push_back(cell(From->first, From->second + K));
    for (auto [K, X] : enumerate(Got))
      put(To->first, To->second + int64_t(K) * R.unit(), X);
    return true;
  }

  bool phi(PHINode &P) {
    if (!P.getType()->isIntegerTy() || P.getType()->getIntegerBitWidth() > 64)
      return true; // asked for the reason if somebody needs it
    N X = nullptr;
    for (unsigned K = P.getNumIncomingValues(); K--;) {
      N Y = value(P.getIncomingValue(K)), C = edge(P.getIncomingBlock(K), P.getParent());
      if (!C)
        return false;
      if (!Y)
        return true;
      X = X ? T.select(C, Y, X) : Y;
    }
    Env[&P] = X;
    return true;
  }

  // Steps of the processor. It has no instruction for the smaller one of two numbers, that is a comparison and a move, and none for one sum that saturates.
  static unsigned price(const Instruction &I) {
    auto *C = dyn_cast<IntrinsicInst>(&I);
    if (!C || !C->getType()->isIntegerTy())
      return 1;
    return isa<MinMaxIntrinsic>(C) ? 2 : isa<SaturatingInst>(C) ? 4 : 1;
  }
  bool run() {
    LoopBlocksRPO Order(&L);
    Order.perform(&S.LI);
    for (BasicBlock *B : Order) {
      if (B == L.getHeader())
        Reach[B] = T.bit(true);
      else {
        N X = T.bit(false);
        for (BasicBlock *Q : predecessors(B)) {
          N Y = edge(Q, B);
          if (!Y)
            return false;
          X = T.either(X, Y);
        }
        Reach[B] = X;
      }
      for (Instruction &I : *B) {
        if (T.full())
          return no("a turn that is too long");
        if (I.isDebugOrPseudoInst() || I.isTerminator())
          continue;
        R.Count += price(I);
        if (auto *P = dyn_cast<PHINode>(&I)) {
          if (B != L.getHeader() && !phi(*P))
            return false;
        } else if (auto *X = dyn_cast<LoadInst>(&I)) {
          if (!load(*X))
            return false;
        } else if (auto *X = dyn_cast<StoreInst>(&I)) {
          if (!store(*X))
            return false;
        } else if (auto *X = dyn_cast<MemTransferInst>(&I)) {
          if (!move(*X))
            return false;
        } else if (auto *X = dyn_cast<IntrinsicInst>(&I); X && (X->isAssumeLikeIntrinsic() || X->getIntrinsicID() == Intrinsic::experimental_noalias_scope_decl)) {
          continue;
        } else if (I.mayReadOrWriteMemory() || !isGuaranteedToTransferExecutionToSuccessor(&I))
          return no("a turn does more than calculate, load and store");
        else if (N X = apply(I, [&](Value *V) { return value(V); }))
          Env[&I] = X;
      }
    }
    return true;
  }

  bool trip() {
    auto *B = dyn_cast<CondBrInst>(Latch->getTerminator());
    auto *C = B ? dyn_cast<ICmpInst>(B->getCondition()) : nullptr;
    if (!C)
      return no("the loop does not end by a comparison");
    CmpInst::Predicate On = B->getSuccessor(0) == L.getHeader() ? C->getPredicate() : C->getInversePredicate(); // it goes on as long as this holds
    const SCEV *X = SE.getSCEV(C->getOperand(0)), *Y = SE.getSCEV(C->getOperand(1));
    if (!isa<SCEVAddRecExpr>(X))
      std::swap(X, Y), On = CmpInst::getSwappedPredicate(On);
    Type *Ty = C->getOperand(0)->getType();
    if (!Ty->isIntOrPtrTy() || SE.getTypeSizeInBits(Ty) > 64)
      return no("the loop does not count");
    const unsigned W = unsigned(SE.getTypeSizeInBits(Ty));
    int64_t None;
    if (!isa<SCEVAddRecExpr>(X) || !moving(X, W, R.Turns.X0, R.Turns.Step) || !R.Turns.Step)
      return no("the loop does not count");
    if (!moving(Y, W, R.Turns.Limit, None) || None) { // the smaller one of two lengths and the like: any number that stays the same will do
      Value *V = C->getOperand(SE.getSCEV(C->getOperand(0)) == Y ? 0 : 1);
      if (!L.isLoopInvariant(V) || isa<Constant>(V) || !V->getType()->isIntegerTy())
        return no("the loop does not end at a number that stays the same");
      R.Turns.Limit = Affine();
      R.Turns.Limit.W = W, R.Turns.Limit.T.push_back({symbol(V), 0, 1});
    }
    const int64_t Step = R.Turns.Step;
    if (On == CmpInst::ICMP_NE && isPowerOf2_64(uint64_t(std::abs(Step))) && std::abs(Step) <= 256)
      R.Turns.Kind = Trip::Equal;
    else if ((On == CmpInst::ICMP_ULT && Step == 1) || (On == CmpInst::ICMP_UGT && Step == -1))
      R.Turns.Kind = Trip::Unsigned;
    else if ((On == CmpInst::ICMP_SLT && Step == 1) || (On == CmpInst::ICMP_SGT && Step == -1))
      R.Turns.Kind = Trip::Signed;
    else
      return no("the loop counts in a way that is not handled");
    return true;
  }
};

// -- which operations these are ----------------------------------------------------------------------------------------------------

struct Mapper {
  PreparedFission &R;
  const unsigned W;
  using Cut = SmallVector<N, 2>; // sorted by number
  DenseMap<N, SmallVector<Cut, 4>> Inside;
  DenseMap<N, int> Known;
  SmallVector<uint64_t, 16> Edges;
  SmallVector<std::pair<uint64_t, uint64_t>, 256> Tries;

  explicit Mapper(PreparedFission &R) : R(R), W(R.LW) {
    const uint64_t Low = uint64_t(1) << (W - 1);
    Edges = {Low, Low + 1, Low - 1, Low - 2, 0, 1, ones(W), Low >> 1, (ones(W) ^ (Low >> 1)) + 1, 3, ones(W) - 2, 181, 12345};
    for (uint64_t X : Edges)
      for (uint64_t Y : Edges)
        Tries.push_back({X, Y});
    std::mt19937_64 Rng(4);
    for (unsigned I = 0; I < 96; ++I)
      Tries.push_back({Rng() & ones(W), (Rng() >> (I % 3 * 4)) & ones(W)});
  }

  // Is X, as a signed number, one that fits into a lane?
  bool fits(N X) const { return X->W == W || (X->W > W && X->R.getSignedMin().sge(asSigned(uint64_t(1) << (W - 1), W)) && X->R.getSignedMax().sle(int64_t(ones(W - 1)))); }
  N core(N X) const { // the same lane, without what only makes it wider or narrower
    while ((X->K == Fn::SExt || X->K == Fn::Trunc) && fits(X) && X->A[0]->W >= W && fits(X->A[0]))
      X = X->A[0];
    return X;
  }

  static bool join(Cut &To, const Cut &From) {
    for (N X : From)
      if (!is_contained(To, X))
        To.push_back(X);
    llvm::sort(To, [](N X, N Y) { return X->Id < Y->Id; });
    return To.size() <= 2;
  }
  SmallVector<Cut, 4> cuts(N X) { // sets of at most two lanes that decide X
    X = core(X);
    if (X->K == Fn::Const)
      return {Cut()};
    SmallVector<Cut, 4> Out;
    if (fits(X))
      Out.push_back({X});
    append_range(Out, inside(X));
    return Out;
  }
  const SmallVector<Cut, 4> &inside(N X) {
    if (auto It = Inside.find(X); It != Inside.end())
      return It->second;
    SmallVector<Cut, 4> Out;
    if (!X->leaf()) {
      Out.push_back({});
      for (N Y : X->A) {
        SmallVector<Cut, 4> Next, Theirs = cuts(Y);
        for (const Cut &A : Out)
          for (const Cut &B : Theirs)
            if (Cut C = A; join(C, B) && !is_contained(Next, C) && Next.size() < kMostCuts)
              Next.push_back(C);
        Out = std::move(Next);
      }
    }
    return Inside[X] = std::move(Out);
  }

  struct Cone { // X as a function of the lanes of a cut
    N X;
    const Cut &C;
    SmallVector<N, 32> Order;
    DenseMap<N, unsigned> At;
    SmallVector<uint64_t, 32> V;
    Cone(N X, const Cut &C) : X(X), C(C) {
      SmallVector<std::pair<N, unsigned>, 32> Stack{{X, 0}};
      for (N Y : C)
        At[Y] = Order.size(), Order.push_back(Y);
      while (!Stack.empty()) {
        auto &[Y, I] = Stack.back();
        if (At.count(Y)) {
          Stack.pop_back();
        } else if (I < Y->A.size()) {
          N Z = Y->A[I++];
          Stack.push_back({Z, 0});
        } else {
          At[Y] = Order.size(), Order.push_back(Y);
          Stack.pop_back();
        }
      }
      V.resize(Order.size());
    }
    uint64_t operator()(uint64_t A, uint64_t B, unsigned W) {
      SmallVector<uint64_t, 4> Args;
      for (auto [I, Y] : enumerate(Order)) {
        if (I < C.size()) {
          V[I] = uint64_t(asSigned(I ? B : A, W)) & ones(Y->W);
          continue;
        }
        Args.clear();
        for (N Z : Y->A)
          Args.push_back(V[At.lookup(Z)]);
        V[I] = compute(Y, Args);
      }
      return V[At.lookup(X)] & ones(W);
    }
  };

  int add(LaneNode X) {
    if (X.op() && swaps(X.K) && X.A > X.B)
      std::swap(X.A, X.B);
    for (int I = 0; I < int(R.P.size()); ++I)
      if (const LaneNode &Y = R.P[I]; X.op() && Y.op() && Y.K == X.K && Y.A == X.A && Y.B == X.B)
        return I;
    R.P.push_back(X);
    return int(R.P.size()) - 1;
  }
  int number(uint64_t C) { return lane(R.T.num(W, C)); }

  bool same(N X, const Cut &C) { // a sum that begins with 0, a number that is cut off and was never too large
    Cone F(X, C);
    return all_of(F.Order, [&](N Y) { return !Y->leaf() || is_contained(C, Y) || Y->K == Fn::Const; }) && all_of(Tries, [&](auto &T) { return F(T.first, 0, W) == T.first; });
  }
  std::optional<LaneNode> match(N X, const Cut &C) {
    Cone F(X, C);
    for (N Y : F.Order)
      if (Y->leaf() && !is_contained(C, Y))
        return std::nullopt; // a value from outside that is no lane
    SmallVector<uint64_t, 256> Want;
    for (auto [A, B] : Tries)
      Want.push_back(F(A, B, W));
    auto Is = [&](auto G) { return all_of_zip(Tries, Want, [&](auto &T, uint64_t Y) { return G(T.first, T.second) == Y; }); };
    auto Usable = [&](unsigned I) { return W == 16 || !wordsOnly(Lane(I)); };
    LaneNode Out{Fn::Add, Lane::Add};
    if (C.size() == 2) {
      for (unsigned I = 0; I < unsigned(Lane::Shl); ++I)
        for (bool Back : {false, true}) {
          const Lane K = Lane(I);
          if (!Usable(I) || (Back && swaps(K)) || !Is([&](uint64_t A, uint64_t B) { return Back ? compute(K, W, B, A) : compute(K, W, A, B); }))
            continue;
          const int A = lane(C[Back]), B = lane(C[!Back]);
          Out.K = K, Out.A = A, Out.B = B;
          return A < 0 || B < 0 ? std::nullopt : std::optional(Out);
        }
      return std::nullopt;
    }
    if (C.size() != 1)
      return std::nullopt;
    const uint64_t Low = uint64_t(1) << (W - 1), Zero = F(0, 0, W), Least = F(Low, 0, W);
    SmallVector<uint64_t, 48> Numbers{Zero, 0 - Zero, F(1, 0, W), F(ones(W), 0, W), 0 - Least, Least, F(Low - 1, 0, W), 0 - 2 * Least, 0 - 2 * Least - 1, 1 - 2 * Least};
    for (unsigned I = 0; I < kLaneOps; ++I) {
      const Lane K = Lane(I);
      if (!Usable(I))
        continue;
      if (K >= Lane::MulR && K <= Lane::MulQ && Is([&](uint64_t A, uint64_t) { return compute(K, W, A, A); })) {
        Out.K = K, Out.A = Out.B = lane(C[0]);
        return Out.A < 0 ? std::nullopt : std::optional(Out);
      }
      SmallVector<uint64_t, 48> Of(Numbers);
      if (K >= Lane::Shl) {
        Of.clear();
        for (unsigned By = 1; By < W; ++By)
          Of.push_back(By);
      }
      for (uint64_t Y : Of)
        for (bool Back : {false, true}) {
          Y &= ones(W);
          if ((Back && (swaps(K) || K >= Lane::Shl)) || !Is([&](uint64_t A, uint64_t) { return Back ? compute(K, W, Y, A) : compute(K, W, A, Y); }))
            continue;
          const int A = lane(C[0]), B = number(Y);
          Out.K = K, Out.A = Back ? B : A, Out.B = Back ? A : B;
          return A < 0 ? std::nullopt : std::optional(Out);
        }
    }
    return std::nullopt;
  }
  template <typename A, typename B, typename F> static bool all_of_zip(const A &X, const B &Y, F Ok) {
    for (size_t I = 0; I < X.size(); ++I)
      if (!Ok(X[I], Y[I]))
        return false;
    return true;
  }

  int lane(N X) { // its number in R.P, or -1
    X = core(X);
    if (auto It = Known.find(X); It != Known.end())
      return It->second;
    int I = -1;
    if (!fits(X))
      return Known[X] = -1;
    if (X->K == Fn::Const)
      I = add({Fn::Const, Lane::Add, -1, -1, X->C & ones(W)});
    else if (X->leaf())
      I = X->W == W ? add({X->K, Lane::Add, -1, -1, X->C, X->Off}) : -1;
    else {
      SmallVector<std::pair<size_t, const Cut *>, kMostCuts> By; // the largest formulas first
      const SmallVector<Cut, 4> Mine = inside(X);
      for (const Cut &C : Mine)
        By.push_back({Cone(X, C).Order.size(), &C});
      llvm::stable_sort(By, [](auto &X, auto &Y) { return X.first > Y.first; });
      for (auto &[Size, C] : By)
        if (C->size() == 1 && same(X, *C)) {
          I = lane((*C)[0]);
          break;
        } else if (auto Found = match(X, *C)) {
          I = add(*Found);
          break;
        }
    }
    return Known[X] = I;
  }
};

// -- packs and chains --------------------------------------------------------------------------------------------------------------

struct Scheduler {
  PreparedFission &R;
  const unsigned L;
  std::vector<LaneNode> &P;
  SmallVector<bool, 64> Ready, Needed;
  SmallVector<int, 64> Next, Before; // in a chain
  std::vector<SmallVector<int, 4>> Users;
  DenseMap<int, std::pair<int, int>> At; // where a value is: which vector, which lane. State registers have the numbers -1, -2, ..
  int Vectors = 0;

  explicit Scheduler(PreparedFission &R) : R(R), L(R.lanes()), P(R.P) {}

  void need(int I) {
    SmallVector<int, 32> Stack{I};
    while (!Stack.empty()) {
      const int J = Stack.pop_back_val();
      if (Needed[J])
        continue;
      Needed[J] = true;
      if (P[J].op())
        Stack.push_back(P[J].A), Stack.push_back(P[J].B);
      else if (R.changes(P[J]))
        Stack.push_back(R.after(J));
    }
  }
  bool below(int Root, int What) const { // does Root need What in the same turn?
    SmallVector<int, 32> Stack{Root};
    SmallDenseSet<int, 32> Seen;
    while (!Stack.empty()) {
      const int J = Stack.pop_back_val();
      if (J == What)
        return true;
      if (J > What && P[J].op() && Seen.insert(J).second) // operands have smaller numbers
        Stack.push_back(P[J].A), Stack.push_back(P[J].B);
    }
    return false;
  }
  unsigned depth(int I) const { return Before[I] < 0 ? 0 : 1 + depth(Before[I]); }

  void chains() {
    for (int I = 0; I < int(P.size()); ++I) {
      if (!Needed[I] || !P[I].op() || !links(P[I].K))
        continue;
      int Best = -1;
      for (bool Second : {false, true}) {
        const int X = Second ? P[I].B : P[I].A, Y = Second ? P[I].A : P[I].B;
        if ((Second && !swaps(P[I].K)) || !P[X].op() || !links(P[X].K) || Next[X] >= 0 || X == Y || below(Y, X))
          continue;
        if (Best < 0 || depth(X) > depth(Best))
          Best = X;
      }
      if (Best >= 0)
        Next[Best] = I, Before[I] = Best;
    }
  }

  std::optional<std::tuple<int, int64_t, int>> spot(int I) const { // to put packs in an order in which their operands are already
    if (auto It = At.find(I); It != At.end())
      return std::tuple(It->second.first, int64_t(0), It->second.second);
    if (P[I].T == Fn::Cell)
      return std::tuple(1 << 20 | int(P[I].C), P[I].Off, 0);
    return std::nullopt;
  }
  void order(SmallVectorImpl<int> &Pack) {
    for (bool Second : {false, true}) {
      SmallVector<std::pair<std::tuple<int, int64_t, int>, int>, 8> Keys;
      for (int I : Pack)
        if (auto X = spot(Second ? P[I].B : P[I].A))
          Keys.push_back({*X, I});
      if (Keys.size() != Pack.size() || any_of(Keys, [&](auto &X) { return std::get<0>(X.first) != std::get<0>(Keys[0].first); }))
        continue;
      llvm::sort(Keys);
      for (auto [I, X] : enumerate(Keys))
        Pack[I] = X.second;
      return;
    }
  }
  void state(ArrayRef<int> Want) { // leaves that change get their lanes from whoever asks first
    SmallVector<int, 8> Mine(L, -1);
    bool Any = false;
    for (auto [I, X] : enumerate(Want))
      if (X >= 0 && !P[X].op() && R.changes(P[X]) && !At.count(X) && !is_contained(Mine, X))
        Mine[I] = X, Any = true;
    if (!Any)
      return;
    R.State.push_back(Mine);
    for (auto [I, X] : enumerate(Mine))
      if (X >= 0)
        At[X] = {-int(R.State.size()), int(I)};
  }
  void done(Step S) {
    ++Vectors;
    for (auto [I, X] : enumerate(S.Nodes))
      if (X >= 0)
        Ready[X] = true, At[X] = {Vectors, int(I)};
    R.Steps.push_back(std::move(S));
  }

  bool packs() {
    MapVector<unsigned, SmallVector<int, 16>> By;
    for (int I = 0; I < int(P.size()); ++I)
      if (Needed[I] && P[I].op() && !Ready[I] && Next[I] < 0 && Before[I] < 0 && Ready[P[I].A] && Ready[P[I].B])
        By[unsigned(P[I].K)].push_back(I);
    for (auto &[K, All] : By) {
      order(All);
      for (size_t From = 0; From < All.size(); From += L) {
        ArrayRef<int> Pack = ArrayRef(All).slice(From, std::min<size_t>(L, All.size() - From));
        Step S;
        S.K = Lane(K);
        for (SmallVector<int, 8> *X : {&S.Nodes, &S.A, &S.B})
          X->assign(L, -1);
        for (auto [I, X] : enumerate(Pack))
          S.Nodes[I] = X, S.A[I] = P[X].A, S.B[I] = P[X].B;
        if (S.K == Lane::MulRSat)
          for (int X : Pack) {
            const bool A = R.fixed(P[X].A), B = R.fixed(P[X].B);
            if (!A && !B)
              S.Mend = true;
            else if (const int F = B ? P[X].B : P[X].A; P[F].T != Fn::Const || P[F].C == uint64_t(1) << (R.LW - 1))
              if (!is_contained(R.NotLeast, F))
                R.NotLeast.push_back(F);
          }
        state(S.A), state(S.B);
        done(std::move(S));
      }
    }
    return !By.empty();
  }
  bool chain() {
    for (int I = 0; I < int(P.size()); ++I) {
      if (!Needed[I] || Ready[I] || (Next[I] < 0 && Before[I] < 0) || (Before[I] >= 0 && !Ready[Before[I]]))
        continue;
      // The first one that is missing. What it begins with is the one before it, or its own first operand
      Step S;
      S.Kind = Step::Last;
      auto Other = [&](int X) { return P[X].A == Before[X] ? P[X].B : P[X].A; };
      S.First = Before[I] >= 0 ? Before[I] : P[I].A;
      if (!Ready[S.First])
        continue;
      for (int X = I; X >= 0 && S.Links.size() < L; X = Next[X]) {
        const int Y = X == I && Before[I] < 0 ? P[I].B : Other(X);
        if (!Ready[Y])
          break;
        S.Links.push_back({P[X].K, Y, X});
      }
      if (S.Links.empty())
        continue;
      for (const Link &X : drop_end(S.Links)) // does anybody but the next link want it?
        if (Users[X.To].size() > 1)
          S.Kind = Step::Ladder;
      S.Nodes.assign(L, -1);
      SmallVector<int, 8> Lane;
      for (const Link &X : S.Links) { // where its operand is, if these are all in one vector
        auto It = At.find(X.P);
        if (It != At.end() && It->second.first == At.find(S.Links[0].P)->second.first && !is_contained(Lane, It->second.second))
          Lane.push_back(It->second.second);
        else
          break;
      }
      if (S.Kind == Step::Last)
        S.Nodes[0] = S.Links.back().To;
      else
        for (auto [K, X] : enumerate(S.Links))
          S.Nodes[Lane.size() == S.Links.size() ? Lane[K] : int(K)] = X.To;
      for (const Link &X : S.Links)
        Ready[X.To] = true;
      SmallVector<int, 8> First(L, -1);
      First[0] = S.First;
      state(First);
      for (const Link &X : S.Links)
        First[0] = X.P, state(First);
      done(std::move(S));
      return true;
    }
    return false;
  }

  bool run(LoopSite &Site) {
    const size_t Size = P.size();
    Ready.assign(Size, false), Needed.assign(Size, false), Next.assign(Size, -1), Before.assign(Size, -1), Users.resize(Size);
    for (auto &[At, X] : R.Cells)
      need(X);
    for (int X : R.PhiNext)
      need(X);
    for (auto &X : R.Outs)
      need(X.Node);
    for (Leave &X : R.Leaves)
      if (X.Node >= 0)
        need(X.Node);
    for (int I = 0; I < int(Size); ++I)
      if (!P[I].op())
        Ready[I] = true;
      else if (Needed[I])
        for (int X : {P[I].A, P[I].B})
          Users[X].push_back(I);
    auto Wanted = [&](int X) { Users[X].append({-1, -1}); }; // somebody outside of the turn
    for (auto &[At, X] : R.Cells)
      Wanted(X);
    for (int X : R.PhiNext)
      Wanted(X);
    for (auto &X : R.Outs)
      Wanted(X.Node);
    for (Leave &X : R.Leaves)
      if (X.Node >= 0)
        Wanted(X.Node);
    chains();
    while (packs() || chain())
      ;
    for (int I = 0; I < int(Size); ++I)
      if (Needed[I] && !Ready[I])
        return Site.fail("operations in a circle"); // cannot be: every operand has a smaller number
    SmallVector<int, 8> Rest;
    auto Put = [&] {
      Rest.resize(L, -1);
      state(Rest);
      Rest.clear();
    };
    for (int I = 0; I < int(Size); ++I)
      if (Needed[I] && !P[I].op() && R.changes(P[I]) && !At.count(I)) { // only moved
        Rest.push_back(I);
        if (Rest.size() == L)
          Put();
      }
    if (!Rest.empty())
      Put();
    size_t Longest = 0, Widest = 0;
    for (const Step &X : R.Steps)
      (X.Kind == Step::Pack ? Widest : Longest) = std::max<size_t>(X.Kind == Step::Pack ? Widest : Longest, X.Kind == Step::Pack ? count_if(X.Nodes, [](int I) { return I >= 0; }) : X.Links.size());
    if (Longest < 2)
      return Site.fail("no chain");
    if (Widest * 2 < L)
      return Site.fail("a chain, and nothing beside it that lanes could do");
    return true;
  }
};

// -- all of it ----------------------------------------------------------------------------------------------------------------------

namespace {
bool shape(LoopSite &S, BasicBlock *&Exit) {
  Loop &L = S.L;
  if (!L.isInnermost() || !L.getLoopPreheader() || !L.getLoopLatch() || L.getExitingBlock() != L.getLoopLatch() || !(Exit = L.getExitBlock()))
    return S.fail("a loop of another shape");
  if (!isStandardLoopEntry(L) || Exit->isEHPad())
    return S.fail("a loop that is entered or left by unwinding");
  return true;
}
bool isBehind(const Loop &L, const BasicBlock *Exit, const User *U) { // and not in a phi right behind the loop
  auto *J = cast<Instruction>(U);
  return !L.contains(J) && !(isa<PHINode>(J) && J->getParent() == Exit);
}

struct OwnSE { // if nobody else has one
  TargetLibraryInfoImpl Impl;
  TargetLibraryInfo TLI;
  AssumptionCache AC;
  ScalarEvolution SE;
  explicit OwnSE(LoopSite &S) : Impl(S.F.getParent()->getTargetTriple()), TLI(Impl), AC(S.F), SE(S.F, TLI, AC, S.DT, S.LI) {}
};
} // namespace

bool PreparedFission::understand(LoopSite &S) {
  if (!shape(S, Exit))
    return false;
  Header = S.L.getHeader(), Latch = S.L.getLoopLatch();
  std::optional<OwnSE> Mine;
  if (!S.SE)
    Mine.emplace(S);
  ScalarEvolution &SE = S.SE ? *S.SE : Mine->SE;
  // The width of a lane is that of what the turn stores.
  LW = 0;
  for (BasicBlock *B : S.L.blocks())
    for (Instruction &I : *B)
      if (auto *X = dyn_cast<StoreInst>(&I); X && X->getValueOperand()->getType()->isIntegerTy())
        if (const unsigned W = X->getValueOperand()->getType()->getIntegerBitWidth(); (W == 16 || W == 32) && (!LW || W < LW))
          LW = W;
  if (!LW)
    return S.fail("no numbers of 16 or 32 bits");

  Walk W(*this, S, SE);
  if (!W.run() || !W.trip())
    return false;
  // Phis whose next value needs other phis, until there are no more
  SmallVector<N, 8> Next;
  SmallVector<std::pair<Leave, N>, 4> Gone;
  SmallVector<std::pair<PHINode *, Value *>, 4> Wanted;
  for (PHINode &X : Exit->phis())
    Wanted.push_back({&X, X.getIncomingValueForBlock(Latch)});
  for (BasicBlock *B : S.L.blocks())
    for (Instruction &X : *B)
      if (any_of(X.users(), [&](User *U) { return isBehind(S.L, Exit, U); })) {
        if (Exit->getSinglePredecessor() != Latch)
          return S.fail("a value of the loop is used far behind it, and other ways lead there");
        Wanted.push_back({nullptr, &X}); // it gets a phi when the loop is lowered
      }
  for (auto [P, V] : Wanted) {
    Leave Y;
    Y.P = P, Y.V = V;
    N Of = nullptr;
    if (auto *I = dyn_cast<Instruction>(V); !I || !S.L.contains(I))
      Y.Same = V;
    else if (int64_t By; SE.isSCEVable(V->getType()) && isa<SCEVAddRecExpr>(SE.getSCEV(V)) && W.moving(SE.getSCEV(V), unsigned(SE.getTypeSizeInBits(V->getType())), Y.At, By))
      Y.Counts = true, Y.Step = uint64_t(By);
    else if (!(Of = W.value(V)))
      return S.fail("a value that is wanted behind the loop is not understood");
    Gone.push_back({Y, Of});
  }
  for (size_t I = 0; I < Phis.size(); ++I) {
    N X = W.value(Phis[I]->getIncomingValueForBlock(Latch));
    if (!X)
      return S.fail("a carried value that is not understood");
    Next.push_back(W.T.part(X, 0, LW));
  }
  auto Overlap = [&](auto &Places) { // the same byte in two lanes
    for (auto It = Places.begin(); It != Places.end(); ++It)
      if (auto J = std::next(It); J != Places.end() && J->first == It->first && J->second < It->second + int64_t(unit()))
        return true;
    return false;
  };
  std::set<std::pair<unsigned, int64_t>> Written;
  for (const Walk::Store &X : W.Outs)
    Written.insert({X.Object, X.Off});
  if (Overlap(Touched) || Overlap(Written))
    return S.fail("numbers that overlap in memory");
  for (const Object &O : Objects)
    if (O.Hi - O.Lo > kFarthest || (O.Stream && O.Writes && O.Hi - O.Lo > std::abs(O.Stride)))
      return S.fail("the turns of a stream overlap");

  Mapper M(*this);
  auto Lane = [&](N X, int &Out) { return (Out = M.lane(X)) >= 0 || S.fail("a value that no operation on two lanes makes"); };
  int I;
  for (auto &[At, X] : W.Now) {
    if (!Lane(X, I))
      return false;
    Cells[At] = I;
  }
  for (N X : Next) {
    if (!Lane(X, I))
      return false;
    PhiNext.push_back(I);
  }
  for (const Walk::Store &X : W.Outs) {
    if (!Lane(X.Val, I))
      return false;
    Outs.push_back({X.Object, X.Off, I});
  }
  for (auto &[X, Of] : Gone) {
    if (Of && !Lane(Of, X.Node))
      return false;
    Leaves.push_back(X);
  }
  if (Cells.empty() && PhiNext.empty())
    return S.fail("no turn needs the one before it");

  Scheduler Sched(*this);
  if (!Sched.run(S))
    return false;

  for (unsigned A = 0; A < Objects.size(); ++A)
    for (unsigned B = A + 1; B < Objects.size(); ++B) {
      const Object &X = Objects[A], &Y = Objects[B];
      if (!X.Writes && !Y.Writes)
        continue;
      // Turns stay in their order, and a turn reads all streams before it writes one. So nobody asks about a stream that is read and one that is written.
      if (X.Stream && Y.Stream && X.Writes != Y.Writes && !(X.Writes && X.Reads) && !(Y.Writes && Y.Reads))
        continue;
      bool Known = S.AA != nullptr;
      for (Value *Q : X.Ptrs)
        for (Value *V : Y.Ptrs)
          Known = Known && S.AA->isNoAlias(MemoryLocation::getBeforeOrAfter(Q), MemoryLocation::getBeforeOrAfter(V));
      Apart.push_back({A, B, !Known});
    }
  write();
  return true;
}

// -- in words ------------------------------------------------------------------------------------------------------------------------

namespace {
json::Value said(const Affine &X) {
  json::Array T;
  for (const Affine::Term &Y : X.T)
    T.push_back(json::Array{int64_t(Y.Sym), int64_t(Y.Ext), std::to_string(Y.K)});
  return json::Object{{"w", int64_t(X.W)}, {"c", std::to_string(X.C)}, {"terms", std::move(T)}};
}
json::Array said(ArrayRef<int> X) {
  json::Array R;
  for (int I : X)
    R.push_back(int64_t(I));
  return R;
}
} // namespace

void PreparedFission::write() {
  json::Array Symbols, Areas, Nodes, After, PhisAfter, Written, Pairs, Order, Registers, Gone;
  for (auto &[V, I] : Syms)
    Symbols.push_back(int64_t(V->getType()->isPointerTy() ? 64 : V->getType()->getIntegerBitWidth()));
  for (const Object &O : Objects)
    Areas.push_back(json::Object{{"root", said(O.Root)}, {"stream", O.Stream}, {"stride", O.Stride}, {"lo", O.Lo}, {"hi", O.Hi}, {"reads", O.Reads}, {"writes", O.Writes}});
  for (const LaneNode &X : P)
    if (X.op())
      Nodes.push_back(json::Object{{"op", kNames[unsigned(X.K)]}, {"a", json::Array{int64_t(X.A), int64_t(X.B)}}});
    else if (X.T == Fn::Const)
      Nodes.push_back(json::Object{{"op", "const"}, {"v", int64_t(X.C)}});
    else if (X.T == Fn::Cell || X.T == Fn::In)
      Nodes.push_back(json::Object{{"op", X.T == Fn::Cell ? "cell" : "in"}, {"object", int64_t(X.C)}, {"off", X.Off}});
    else
      Nodes.push_back(json::Object{{"op", X.T == Fn::Phi ? "phi" : "sym"}, {"n", int64_t(X.C)}});
  for (auto &[At, X] : Cells)
    After.push_back(json::Array{int64_t(At.first), At.second, int64_t(X)});
  for (const OutT &X : Outs)
    Written.push_back(json::Array{int64_t(X.Object), X.Off, int64_t(X.Node)});
  for (const Pair &X : Apart)
    Pairs.push_back(json::Array{int64_t(X.A), int64_t(X.B), X.Ask});
  for (const auto &X : State)
    Registers.push_back(said(X));
  for (const Step &X : Steps) {
    json::Object O{{"kind", X.Kind == Step::Pack ? "pack" : X.Kind == Step::Ladder ? "ladder" : "last"}, {"nodes", said(X.Nodes)}};
    if (X.Kind == Step::Pack)
      O["op"] = kNames[unsigned(X.K)], O["a"] = said(X.A), O["b"] = said(X.B), O["mend"] = X.Mend;
    else {
      json::Array Ls;
      for (const Link &Y : X.Links)
        Ls.push_back(json::Array{kNames[unsigned(Y.K)], int64_t(Y.P), int64_t(Y.To)});
      O["first"] = int64_t(X.First), O["links"] = std::move(Ls);
    }
    Order.push_back(std::move(O));
  }
  for (const Leave &X : Leaves) {
    json::Object O{{"w", X.V->getType()->isIntegerTy() ? int64_t(X.V->getType()->getIntegerBitWidth()) : 64}, {"kind", X.Same ? "same" : X.Counts ? "counts" : "lane"}};
    if (X.Counts)
      O["at"] = said(X.At), O["step"] = int64_t(X.Step);
    else if (!X.Same)
      O["node"] = int64_t(X.Node);
    Gone.push_back(std::move(O));
  }
  static const char *const Kinds[] = {"equal", "unsigned", "signed"};
  json::Object O{{"fission", 1}, {"w", int64_t(LW)}, {"lanes", int64_t(lanes())}, {"syms", std::move(Symbols)}, {"objects", std::move(Areas)}, {"nodes", std::move(Nodes)}, {"cells", std::move(After)},
                 {"phis", said(PhiNext)}, {"outs", std::move(Written)}, {"apart", std::move(Pairs)}, {"not_least", said(NotLeast)}, {"state", std::move(Registers)}, {"steps", std::move(Order)}, {"leaves", std::move(Gone)},
                 {"trip", json::Object{{"kind", Kinds[Turns.Kind]}, {"x0", said(Turns.X0)}, {"limit", said(Turns.Limit)}, {"step", Turns.Step}}}};
  raw_string_ostream(Text) << json::Value(std::move(O));
  Turn = sha256Hex(Text);
}

// Which values of the program the symbols and phis are. Not in the text: that a loop stands somewhere else does not make it another one.
json::Object PreparedFission::about(function_ref<json::Value(const Value *)> Names) const {
  json::Array S, Ps, Ls;
  for (auto &[V, I] : Syms)
    S.push_back(Names(V));
  for (PHINode *X : Phis)
    Ps.push_back(Names(X));
  for (const Leave &X : Leaves)
    Ls.push_back(X.Same ? json::Value(nullptr) : Names(X.V));
  return json::Object{{"syms", std::move(S)}, {"phis", std::move(Ps)}, {"leaves", std::move(Ls)}};
}

// -- code --------------------------------------------------------------------------------------------------------------------------------

namespace {

struct Emit {
  PreparedFission &S;
  IR &Before, &Turn;                             // in front of the first turn, and in one
  function_ref<Value *(unsigned)> Base;          // byte 0 of an object. Of a stream: in this turn
  function_ref<Value *(unsigned)> Symbol;        // frozen
  function_ref<Value *(unsigned)> PhiStart;      // frozen
  const unsigned L = S.lanes();
  Type *const Word = Turn.getIntNTy(S.LW);
  FixedVectorType *const Vec = FixedVectorType::get(Word, L);

  SmallVector<std::pair<SmallVector<int, 8>, Value *>, 16> Vectors = {}; // the nodes in the lanes of each
  DenseMap<int, Value *> Loaded{};                                       // Fn::In
  std::map<SmallVector<int, 8>, Value *> Kept = {};                      // vectors that never change

  Value *at(IR &B, unsigned Object, int64_t Off) { return Off ? B.CreateGEP(B.getInt8Ty(), Base(Object), B.getInt64(uint64_t(Off))) : Base(Object); }
  Constant *number(uint64_t C) const { return ConstantInt::get(Word, C); }

  Value *early(int I) { // a leaf, before the first turn
    const LaneNode &X = S.P[I];
    if (X.T == Fn::Const)
      return number(X.C);
    if (X.T == Fn::Fix) // of a wider one that is this lane with its sign, the low bits
      return Before.CreateTrunc(Symbol(unsigned(X.C)), Word);
    if (X.T == Fn::Phi)
      return PhiStart(unsigned(X.C));
    return Before.CreateFreeze(Before.CreateAlignedLoad(Word, at(Before, unsigned(X.C), X.Off), Align(1)));
  }
  Value *early(ArrayRef<int> Want) {
    SmallVector<int, 8> Key(Want);
    if (Value *V = Kept[Key])
      return V;
    bool Row = true; // cells that lie side by side, and each of them is one that a turn looks at
    for (auto [I, X] : enumerate(Want))
      Row = Row && X >= 0 && S.P[X].T == Fn::Cell && S.P[X].C == S.P[Want[0]].C && S.P[X].Off == S.P[Want[0]].Off + int64_t(I) * S.unit();
    Value *V;
    if (Row)
      V = Before.CreateFreeze(Before.CreateAlignedLoad(Vec, at(Before, unsigned(S.P[Want[0]].C), S.P[Want[0]].Off), Align(1)));
    else {
      SmallVector<Constant *, 8> Known;
      for (int X : Want)
        Known.push_back(X >= 0 && S.P[X].T == Fn::Const ? number(S.P[X].C) : number(0));
      V = ConstantVector::get(Known);
      for (auto [I, X] : enumerate(Want))
        if (X >= 0 && S.P[X].T != Fn::Const)
          V = Before.CreateInsertElement(V, early(X), uint64_t(I));
    }
    return Kept[Key] = V;
  }

  // These nodes, one in each lane. -1: whatever comes.
  Value *gather(IR &B, ArrayRef<int> Want) {
    SmallVector<int, 8> Left(Want);
    SmallVector<int, 8> Fixed(L, -1);
    bool Any = false;
    for (auto [I, X] : enumerate(Left))
      if (X >= 0 && S.fixed(X))
        Fixed[I] = X, X = -1, Any = true;
    SmallVector<std::pair<Value *, SmallVector<int, 8>>, 4> From; // a vector, and which of its lanes goes where
    if (Any) {
      SmallVector<int, 8> Mask(L, -1);
      for (unsigned I = 0; I < L; ++I)
        Mask[I] = Fixed[I] >= 0 ? int(I) : -1;
      From.push_back({early(Fixed), Mask});
    }
    while (true) {
      size_t Most = 0, Which = 0;
      for (auto [K, V] : enumerate(Vectors)) {
        const size_t Has = count_if(Left, [&](int X) { return X >= 0 && is_contained(V.first, X); });
        if (Has > Most)
          Most = Has, Which = K;
      }
      if (!Most)
        break;
      SmallVector<int, 8> Mask(L, -1);
      for (auto [I, X] : enumerate(Left))
        if (auto *It = X >= 0 ? find(Vectors[Which].first, X) : Vectors[Which].first.end(); It != Vectors[Which].first.end())
          Mask[I] = int(It - Vectors[Which].first.begin()), X = -1;
      From.push_back({Vectors[Which].second, Mask});
    }
    Value *V = nullptr;
    SmallVector<bool, 8> Has(L, false);
    auto Same = [&](ArrayRef<int> M) { return all_of(enumerate(M), [](auto X) { return X.value() < 0 || X.value() == int(X.index()); }); };
    for (size_t K = 0; K < From.size(); ++K) {
      auto &[X, M] = From[K];
      if (!V && K + 1 < From.size()) { // the first two at once
        auto &[Y, O] = From[++K];
        SmallVector<int, 8> Both(M);
        for (unsigned I = 0; I < L; ++I)
          Both[I] = O[I] >= 0 ? O[I] + int(L) : M[I], Has[I] = Both[I] >= 0;
        V = B.CreateShuffleVector(X, Y, Both);
      } else if (!V)
        V = Same(M) ? X : B.CreateShuffleVector(X, M);
      else {
        SmallVector<int, 8> Both(L, -1);
        for (unsigned I = 0; I < L; ++I)
          Both[I] = M[I] >= 0 ? M[I] + int(L) : Has[I] ? int(I) : -1;
        V = B.CreateShuffleVector(V, X, Both);
      }
      for (unsigned I = 0; I < L; ++I)
        Has[I] = Has[I] || M[I] >= 0;
    }
    for (auto [I, X] : enumerate(Left))
      if (X >= 0) {
        assert(Loaded.count(X) && "a value that nobody has made");
        V = B.CreateInsertElement(V ? V : static_cast<Value *>(PoisonValue::get(Vec)), Loaded.lookup(X), uint64_t(I));
      }
    return V ? V : static_cast<Value *>(PoisonValue::get(Vec));
  }
  Value *scalar(IR &B, int I) {
    if (Value *V = Loaded.lookup(I))
      return V;
    if (S.fixed(I))
      return early(I);
    for (auto &[Nodes, V] : Vectors)
      if (auto *It = find(Nodes, I); It != Nodes.end())
        return B.CreateExtractElement(V, uint64_t(It - Nodes.begin()));
    llvm_unreachable("a value that nobody has made");
  }

  Value *apply(IR &B, Lane K, Value *X, Value *Y, bool Mend = false) {
    auto Call = [&](Intrinsic::ID Id) { return B.CreateBinaryIntrinsic(Id, X, Y); };
    auto High = [&](bool Signed) -> Value * { // by its name: written as a wide product, LLVM would join it with the shifts of MulQ and make 256 bits of it
      return B.CreateIntrinsic(Signed ? Intrinsic::x86_sse2_pmulh_w : Intrinsic::x86_sse2_pmulhu_w, ArrayRef<Value *>{X, Y});
    };
    switch (K) {
    case Lane::Add: return B.CreateAdd(X, Y);
    case Lane::Sub: return B.CreateSub(X, Y);
    case Lane::SAdd: return Call(Intrinsic::sadd_sat);
    case Lane::SSub: return Call(Intrinsic::ssub_sat);
    case Lane::UAdd: return Call(Intrinsic::uadd_sat);
    case Lane::USub: return Call(Intrinsic::usub_sat);
    case Lane::Or: return B.CreateOr(X, Y);
    case Lane::Xor: return B.CreateXor(X, Y);
    case Lane::And: return B.CreateAnd(X, Y);
    case Lane::Mul: return B.CreateMul(X, Y);
    case Lane::SMin: return Call(Intrinsic::smin);
    case Lane::SMax: return Call(Intrinsic::smax);
    case Lane::UMin: return Call(Intrinsic::umin);
    case Lane::UMax: return Call(Intrinsic::umax);
    case Lane::MulR: case Lane::MulRSat: {
      Value *V = B.CreateIntrinsic(Intrinsic::x86_ssse3_pmul_hr_sw_128, ArrayRef<Value *>{X, Y});
      if (Mend) // only -32768 * -32768 gives -32768
        V = B.CreateXor(V, B.CreateSExt(B.CreateICmpEQ(V, ConstantVector::getSplat(ElementCount::getFixed(L), number(0x8000))), Vec));
      return V;
    }
    case Lane::MulQ: return B.CreateOr(B.CreateShl(High(true), 1), B.CreateLShr(B.CreateMul(X, Y), 15));
    case Lane::MulHS: return High(true);
    case Lane::MulHU: return High(false);
    case Lane::Shl: return B.CreateShl(X, Y);
    case Lane::LShr: return B.CreateLShr(X, Y);
    case Lane::AShr: return B.CreateAShr(X, Y);
    }
    llvm_unreachable("an operation without code");
  }

  // One node in some lanes and 0 in the others.
  Value *spread(IR &B, int I, ArrayRef<bool> In) {
    SmallVector<int, 8> Want(L, -1), Mask(L);
    for (unsigned K = 0; K < L; ++K)
      Want[K] = In[K] ? I : -1, Mask[K] = In[K] ? int(K) : int(L + K);
    if (S.fixed(I)) {
      Value *V = gather(B, Want);
      return all_of(In, [](bool X) { return X; }) ? V : Before.CreateShuffleVector(V, Constant::getNullValue(Vec), Mask);
    }
    for (auto &[Nodes, V] : Vectors)
      if (auto *It = find(Nodes, I); It != Nodes.end()) {
        for (unsigned K = 0; K < L; ++K)
          Mask[K] = In[K] ? int(It - Nodes.begin()) : int(L + K);
        return B.CreateShuffleVector(V, Constant::getNullValue(Vec), Mask);
      }
    Value *V = B.CreateVectorSplat(L, Loaded.lookup(I));
    return all_of(In, [](bool X) { return X; }) ? V : B.CreateShuffleVector(V, Constant::getNullValue(Vec), Mask);
  }

  void begin(ArrayRef<Value *> Registers) { // what the turn begins with
    for (auto [Nodes, V] : zip_equal(S.State, Registers))
      Vectors.push_back({Nodes, V});
  }
  void turn() {
    for (auto [I, X] : enumerate(S.P))
      if (X.T == Fn::In)
        Loaded[int(I)] = Turn.CreateFreeze(Turn.CreateAlignedLoad(Word, at(Turn, unsigned(X.C), X.Off), Align(1)));
    for (const Step &X : S.Steps) {
      Value *V;
      if (X.Kind == Step::Pack)
        V = apply(Turn, X.K, gather(Turn, X.A), gather(Turn, X.B), X.Mend);
      else {
        const bool All = X.Kind == Step::Ladder;
        SmallVector<bool, 8> In(L, false);
        for (unsigned I = 0; I < L; ++I)
          In[I] = All ? X.Nodes[I] >= 0 : I == 0;
        SmallVector<int, 8> One(L, -1);
        One[0] = X.First;
        V = All ? spread(Turn, X.First, In) : gather(Turn, One);
        for (const Link &Y : X.Links) {
          One[0] = Y.P;
          V = apply(Turn, Y.K, V, All ? spread(Turn, Y.P, In) : gather(Turn, One)); // the lanes that have their value take 0 from here on
          if (All)
            In[size_t(find(X.Nodes, Y.To) - X.Nodes.begin())] = false;
        }
      }
      Vectors.push_back({X.Nodes, V});
    }
    for (const PreparedFission::OutT &X : S.Outs)
      Turn.CreateAlignedStore(scalar(Turn, X.Node), at(Turn, X.Object, X.Off), Align(1));
  }
  SmallVector<Value *, 2> next() { // the registers of the next turn
    SmallVector<Value *, 2> R;
    for (const auto &X : S.State) {
      SmallVector<int, 8> Want(L, -1);
      for (unsigned I = 0; I < L; ++I)
        if (X[I] >= 0)
          Want[I] = S.after(X[I]);
      R.push_back(gather(Turn, Want));
    }
    return R;
  }
  // Behind the last turn. From here on what the next turn would begin with comes first, so that a proof about these stores is one about the registers too.
  void end(ArrayRef<Value *> Registers) {
    SmallVector<std::pair<SmallVector<int, 8>, Value *>, 16> Now;
    for (auto [Nodes, V] : zip_equal(S.State, Registers)) {
      SmallVector<int, 8> Has;
      for (int X : Nodes)
        Has.push_back(X >= 0 ? S.after(X) : -1);
      Now.push_back({Has, V});
    }
    const size_t Old = S.State.size();
    append_range(Now, ArrayRef(Vectors).drop_front(Old));
    for (auto [Nodes, V] : ArrayRef(Vectors).take_front(Old)) { // what the last turn began with, only for a cell that is written and never read: nothing else has its number
      SmallVector<int, 8> Rest(Nodes);
      for (int &X : Rest)
        if (any_of(Now, [&](auto &Y) { return is_contained(Y.first, X); }))
          X = -1;
      Now.push_back({Rest, V});
    }
    Vectors = std::move(Now);
  }
  void commit(IR &B) {
    for (auto It = S.Cells.begin(); It != S.Cells.end();) {
      SmallVector<int, 8> Row;
      const auto First = It->first;
      for (auto J = It; J != S.Cells.end() && Row.size() < L && J->first.first == First.first && J->first.second == First.second + int64_t(Row.size()) * S.unit(); ++J)
        Row.push_back(J->second);
      if (Row.size() == L)
        B.CreateAlignedStore(gather(B, Row), at(B, First.first, First.second), Align(1)), std::advance(It, L);
      else
        B.CreateAlignedStore(scalar(B, It->second), at(B, First.first, First.second), Align(1)), ++It;
    }
  }
};

// -- before the loop ----------------------------------------------------------------------------------------------------------------------

struct Entrance { // `Symbol` gives frozen values, pointers as numbers
  PreparedFission &S;
  function_ref<Value *(IR &, unsigned)> Symbol;

  Value *affine(IR &B, const Affine &X) {
    Type *Ty = B.getIntNTy(X.W);
    Value *R = nullptr;
    for (const Affine::Term &Y : X.T) {
      Value *V = Symbol(B, Y.Sym);
      V = Y.Ext == 2 ? B.CreateSExtOrTrunc(V, Ty) : B.CreateZExtOrTrunc(V, Ty);
      if (Y.K != 1)
        V = B.CreateMul(V, ConstantInt::get(Ty, Y.K));
      R = R ? B.CreateAdd(R, V) : V;
    }
    return !R ? ConstantInt::get(Ty, X.C) : X.C ? B.CreateAdd(R, ConstantInt::get(Ty, X.C)) : R;
  }
  // How often the loop runs once it is entered. `Ok` stays null if every start is fine.
  Value *turns(IR &B, Value *&Ok) {
    const Trip &T = S.Turns;
    Value *X = affine(B, T.X0), *Y = affine(B, T.Limit);
    if (T.Step < 0)
      std::swap(X, Y);
    Value *D = B.CreateSub(Y, X);
    if (T.Kind == Trip::Equal) {
      if (const uint64_t By = uint64_t(std::abs(T.Step)); By > 1) {
        Ok = B.CreateICmpEQ(B.CreateAnd(D, ConstantInt::get(D->getType(), By - 1)), ConstantInt::get(D->getType(), 0));
        D = B.CreateLShr(D, ConstantInt::get(D->getType(), Log2_64(By)));
      }
    } else
      D = B.CreateSelect(T.Kind == Trip::Unsigned ? B.CreateICmpULT(X, Y) : B.CreateICmpSLT(X, Y), D, ConstantInt::get(D->getType(), 0));
    return B.CreateAdd(B.CreateZExt(D, B.getInt64Ty()), B.getInt64(1));
  }
  // Are there enough of them, and not so many that a size wraps around?
  Value *enough(IR &B, Value *Turns, Value *Ok, int64_t Least) {
    Value *R = B.CreateICmpULT(B.CreateSub(Turns, B.getInt64(uint64_t(Least))), B.getInt64(kMostTurns - uint64_t(Least)));
    return Ok ? B.CreateAnd(R, Ok) : R;
  }
  Value *apart(IR &B, Value *Turns) {
    Value *Ok = B.getTrue(), *Before = nullptr;
    SmallVector<std::pair<Value *, Value *>, 6> Areas(S.Objects.size()); // the bytes that all turns touch
    auto Area = [&](unsigned I) {
      if (!Areas[I].first) {
        const Object &O = S.Objects[I];
        Value *From = B.CreateAdd(affine(B, O.Root), B.getInt64(uint64_t(O.Lo))), *Size = B.getInt64(uint64_t(O.Hi - O.Lo));
        if (O.Stream) {
          if (!Before)
            Before = B.CreateSub(Turns, B.getInt64(1));
          Value *Far = B.CreateMul(Before, B.getInt64(uint64_t(std::abs(O.Stride))));
          From = O.Stride > 0 ? From : B.CreateSub(From, Far), Size = B.CreateAdd(Size, Far);
        }
        Areas[I] = {From, Size};
      }
      return Areas[I];
    };
    for (const PreparedFission::Pair &X : S.Apart)
      if (X.Ask) {
        auto [P, N] = Area(X.A);
        auto [Q, M] = Area(X.B);
        Ok = B.CreateAnd(Ok, emitApart(B, P, N, Q, M));
      }
    return Ok;
  }
  Value *noLeast(IR &B, Emit &E) { // no coefficient is -32768
    Value *Ok = B.getTrue();
    for (size_t I = 0; I < S.NotLeast.size(); I += E.L) {
      SmallVector<int, 8> Want(E.L, -1);
      for (size_t K = I; K < std::min(S.NotLeast.size(), I + E.L); ++K)
        Want[K - I] = S.NotLeast[K];
      llvm::sort(Want, [&](int X, int Y) { return X >= 0 && (Y < 0 || std::tie(S.P[X].C, S.P[X].Off) < std::tie(S.P[Y].C, S.P[Y].Off)); });
      Value *Bad = B.CreateICmpEQ(E.early(Want), ConstantVector::getSplat(ElementCount::getFixed(E.L), E.number(uint64_t(1) << (S.LW - 1))));
      Ok = B.CreateAnd(Ok, B.CreateICmpEQ(B.CreateBitCast(Bad, B.getIntNTy(E.L)), ConstantInt::get(B.getIntNTy(E.L), 0)));
    }
    return Ok;
  }
};

void lower(PreparedFission &S, LoopSite &Site, int64_t Least) {
  Function &F = Site.F;
  LLVMContext &C = F.getContext();
  Loop &L = Site.L;
  BasicBlock *Pre = L.getLoopPreheader(), *Latch = L.getLoopLatch();
  const DebugLoc Loc = Pre->getTerminator()->getDebugLoc();
  BasicBlock *Rest = Pre->splitBasicBlock(Pre->getTerminator(), "evis.rest"); // the new preheader
  auto New = [&](const char *Name) { return BasicBlock::Create(C, Name, &F, Rest); };
  BasicBlock *Ask = New("evis.ask"), *Enter = New("evis.enter"), *Fast = New("evis.fission"), *End = New("evis.end");
  Instruction *Old = Pre->getTerminator();
  IR Test(Old), A(Ask), B(Enter), V(Fast), Z(End);
  for (IR *X : {&Test, &A, &B, &V, &Z})
    X->SetCurrentDebugLocation(Loc);

  SmallVector<Value *, 16> Frozen, Numbers; // LLVM drops those that nobody uses
  for (auto &[X, I] : S.Syms) {
    Frozen.push_back(isGuaranteedNotToBeUndefOrPoison(X) ? X : Test.CreateFreeze(X, "evis.is"));
    Numbers.push_back(X->getType()->isPointerTy() ? Test.CreatePtrToInt(Frozen.back(), Test.getInt64Ty()) : Frozen.back());
  }
  auto Number = [&](IR &, unsigned I) { return Numbers[I]; };
  Entrance In{S, Number};
  Value *Fine = nullptr, *Turns = In.turns(Test, Fine);
  Test.CreateCondBr(In.enough(Test, Turns, Fine, Least), Ask, Rest);
  Old->eraseFromParent();

  // Everything that the turns begin with is read in evis.ask, where the coefficients are looked at anyway.
  PHINode *K = V.CreatePHI(V.getInt64Ty(), 2, "evis.turn");
  K->addIncoming(V.getInt64(0), Enter);
  SmallVector<Value *, 6> Roots, Here(S.Objects.size());
  for (const Object &O : S.Objects) { // a pointer of the program with a number added to it
    Value *P = nullptr;
    Affine Rest_ = O.Root;
    for (auto *It = Rest_.T.begin(); It != Rest_.T.end(); ++It)
      if (It->K == 1 && !It->Ext && Frozen[It->Sym]->getType()->isPointerTy()) {
        P = Frozen[It->Sym];
        Rest_.T.erase(It);
        break;
      }
    assert(P && "understand() has asked for one");
    Roots.push_back(Rest_.T.empty() ? P : A.CreateGEP(A.getInt8Ty(), P, In.affine(A, Rest_)));
  }
  bool Inside = false;
  auto Base = [&](unsigned I) -> Value * {
    if (!S.Objects[I].Stream || !Inside)
      return Roots[I];
    if (!Here[I])
      Here[I] = V.CreateGEP(V.getInt8Ty(), Roots[I], V.CreateMul(K, V.getInt64(uint64_t(S.Objects[I].Stride))));
    return Here[I];
  };
  auto Symbol = [&](unsigned I) { return Frozen[I]; };
  auto Start = [&](unsigned I) { return A.CreateTrunc(A.CreateFreeze(S.Phis[I]->getIncomingValueForBlock(Rest)), A.getIntNTy(S.LW)); };
  Emit E{S, A, V, Base, Symbol, Start};
  Value *Ok = A.CreateAnd(In.apart(A, Turns), In.noLeast(A, E));
  Instruction *Gate = A.CreateCondBr(Ok, Enter, Rest);
  A.SetInsertPoint(Gate);
  Instruction *Go = B.CreateBr(Fast);
  B.SetInsertPoint(Go);

  SmallVector<Value *, 2> Registers;
  for (const auto &X : S.State) {
    PHINode *P = V.CreatePHI(E.Vec, 2, "evis.state");
    P->addIncoming(E.early(X), Enter);
    Registers.push_back(P);
  }
  Inside = true;
  E.begin(Registers);
  E.turn();
  auto After = E.next();
  Inside = false;
  for (auto [P, X] : zip_equal(Registers, After))
    cast<PHINode>(P)->addIncoming(X, Fast);
  Value *Next = V.CreateAdd(K, V.getInt64(1));
  K->addIncoming(Next, Fast);
  Instruction *Back = V.CreateCondBr(V.CreateICmpEQ(Next, Turns), End, Fast);
  LoopGuard::markLoweredLatch(*Back, /*DisableVectorize=*/true, /*DisableUnroll=*/true);

  auto Behind = [&](Value *X) -> Value * { // LCSSA
    if (auto *I = dyn_cast<Instruction>(X); !I || I->getParent() != Fast)
      return X;
    PHINode *Y = PHINode::Create(X->getType(), 1, "", End->begin());
    Y->addIncoming(X, Fast);
    return Y;
  };
  E.end(After);
  for (auto &X : E.Vectors)
    X.second = Behind(X.second);
  for (auto &X : E.Loaded)
    X.second = Behind(X.second);
  E.commit(Z);
  SmallVector<Value *, 4> Gone;
  for (const Leave &X : S.Leaves) {
    Value *Y = X.Same;
    if (X.Counts) {
      Type *Ty = Z.getIntNTy(X.At.W);
      Y = Z.CreateAdd(In.affine(Z, X.At), Z.CreateMul(Z.CreateTrunc(Z.CreateSub(Turns, Z.getInt64(1)), Ty), ConstantInt::get(Ty, X.Step, /*IsSigned=*/true, /*ImplicitTrunc=*/true)));
    } else if (!Y)
      Y = Z.CreateSExt(E.scalar(Z, X.Node), X.V->getType());
    Gone.push_back(Y);
  }
  // What is used far behind gets a phi right behind the loop, where there was only one way to until now.
  for (Leave &X : S.Leaves)
    if (!X.P) {
      X.P = PHINode::Create(X.V->getType(), 2, "", S.Exit->begin());
      X.V->replaceUsesWithIf(X.P, [&](Use &U) { return isBehind(L, S.Exit, U.getUser()); });
      X.P->addIncoming(X.V, Latch);
    }
  Z.CreateBr(S.Exit);
  SplitBlockPredecessors(S.Exit, {Latch}, ".evis.loopexit", static_cast<DominatorTree *>(nullptr), nullptr, nullptr, /*PreserveLCSSA=*/true);
  for (auto [X, Y] : zip_equal(S.Leaves, Gone))
    X.P->addIncoming(Y, End);
  // The loop itself only gets short runs, and those that overlap or have such a coefficient. It is not worth more code.
  LoopGuard::markLoweredLoop(L, /*DisableVectorize=*/true, /*DisableUnroll=*/true, /*AlignBytes=*/0);
}

// -- to be proved -----------------------------------------------------------------------------------------------------------------------------

Function *sample(Module &K, const Function &Like, Type *Result, unsigned Args, const Twine &Name) {
  LLVMContext &C = K.getContext();
  SmallVector<Type *, 6> Types(Args, PointerType::get(C, 0));
  Function *F = Function::Create(FunctionType::get(Result, Types, false), GlobalValue::ExternalLinkage, Name, K);
  F->setDoesNotThrow();
  for (const char *X : {"target-cpu", "target-features"})
    if (Like.hasFnAttribute(X))
      F->addFnAttr(Like.getFnAttribute(X));
  BasicBlock::Create(C, "", F);
  return F;
}

// Two functions. `numbers` has 8 bytes for each symbol, then for the start of each phi, then room for what a turn makes of each phi.
//   void pare_fission_<turn>_turn(ptr numbers, ptr object0, ..)   what stands in front of the first turn, one turn, and what stands behind the last one
//   i64 pare_fission_<turn>_enter(ptr numbers)                    how many turns the fast loop does, 0: none
json::Value samples(Module &K, const Function &Like, PreparedFission &S, StringRef For) {
  const std::string Name = "pare_fission_" + S.Turn.substr(0, 24) + For.str();
  Type *Word = Type::getIntNTy(K.getContext(), S.LW);
  auto Field = [](IR &B, Value *P, size_t I) { return B.CreateGEP(B.getInt8Ty(), P, B.getInt64(8 * I)); };
  auto Read = [&](IR &B, Value *P, size_t I, Type *Ty) { return B.CreateFreeze(B.CreateAlignedLoad(Ty, Field(B, P, I), Align(1))); };

  Function *F = sample(K, Like, Type::getVoidTy(K.getContext()), 1 + unsigned(S.Objects.size()), Name + "_turn");
  for (unsigned I = 0; I < F->arg_size(); ++I) { // the program has made sure of it, but for two streams that nobody asks about
    const bool Asked = I == 0 || none_of(enumerate(S.Objects), [&](auto X) {
      return X.index() != I - 1 && X.value().Stream && S.Objects[I - 1].Stream && (X.value().Writes || S.Objects[I - 1].Writes) &&
             none_of(S.Apart, [&](const PreparedFission::Pair &P) { return std::minmax(P.A, P.B) == std::minmax(unsigned(X.index()), I - 1); });
    });
    if (Asked)
      F->addParamAttr(I, Attribute::NoAlias);
  }
  IR A(&F->getEntryBlock());
  DenseMap<unsigned, Value *> Got;
  auto Base = [&](unsigned I) -> Value * { return F->getArg(1 + I); };
  auto Symbol = [&](unsigned I) {
    Value *&V = Got[I];
    return V ? V : V = Read(A, F->getArg(0), I, S.Syms.begin()[I].first->getType());
  };
  auto Start = [&](unsigned I) { return Read(A, F->getArg(0), S.Syms.size() + I, Word); };
  Emit E{S, A, A, Base, Symbol, Start};
  SmallVector<Value *, 2> Registers;
  for (const auto &X : S.State)
    Registers.push_back(E.early(X));
  E.begin(Registers);
  E.turn();
  E.end(E.next());
  E.commit(A);
  for (auto [I, X] : enumerate(S.PhiNext))
    A.CreateAlignedStore(E.scalar(A, X), Field(A, F->getArg(0), S.Syms.size() + S.PhiNext.size() + I), Align(1));
  A.CreateRetVoid();

  Function *G = sample(K, Like, Type::getInt64Ty(K.getContext()), 1, Name + "_enter");
  IR B(&G->getEntryBlock());
  DenseMap<unsigned, Value *> Mine;
  auto Raw = [&](unsigned I) {
    Value *&V = Mine[I];
    return V ? V : V = Read(B, G->getArg(0), I, S.Syms.begin()[I].first->getType());
  };
  auto Number = [&](IR &, unsigned I) {
    Value *V = Raw(I);
    return V->getType()->isPointerTy() ? B.CreatePtrToInt(V, B.getInt64Ty()) : V;
  };
  Entrance In{S, Number};
  auto Area = [&](unsigned I) -> Value * { return B.CreateIntToPtr(In.affine(B, S.Objects[I].Root), B.getPtrTy()); };
  auto First = [&](unsigned I) { return Read(B, G->getArg(0), S.Syms.size() + I, Word); };
  Emit Look{S, B, B, Area, Raw, First};
  Value *Fine = nullptr, *Turns = In.turns(B, Fine), *Ok = In.enough(B, Turns, Fine, 1);
  Ok = B.CreateAnd(Ok, B.CreateAnd(In.apart(B, Turns), In.noLeast(B, Look)));
  B.CreateRet(B.CreateSelect(Ok, Turns, B.getInt64(0)));
  return json::Object{{"turn", Name + "_turn"}, {"enter", Name + "_enter"}, {"lanes", int64_t(S.lanes())}};
}

bool allowed(LoopSite &S) {
  if (!isFunctionEligible(S.F, /*AllowMinSize=*/false, /*AllowStrictFP=*/false))
    return S.fail("an attribute of the function forbids it");
  if (!S.Features.has(Feat_AVX2 | Feat_SSSE3))
    return S.fail("the processor lacks AVX2");
  if (LoopGuard::isLowered(S.L))
    return S.fail("this loop has been lowered already");
  return true;
}

// Each root has to be a pointer of the program with a number added to it, for a pointer that is made of numbers can point into anything.
bool rooted(PreparedFission &S, LoopSite &Site) {
  for (const Object &O : S.Objects)
    if (count_if(O.Root.T, [&](const Affine::Term &X) { return S.Syms.begin()[X.Sym].first->getType()->isPointerTy(); }) != 1 ||
        none_of(O.Root.T, [&](const Affine::Term &X) { return X.K == 1 && !X.Ext && S.Syms.begin()[X.Sym].first->getType()->isPointerTy(); }))
      return Site.fail("an address that is not made of one pointer");
  for (const Leave &X : S.Leaves)
    if (X.Counts && !X.V->getType()->isIntegerTy())
      return Site.fail("a pointer that moves is wanted behind the loop");
  return true;
}

struct Survey : ir::SurveyFile {
  using SurveyFile::SurveyFile;
  StringMap<SmallVector<std::string, 1>> Compiled; // turn -> for which processors there are samples of it
};

void look(Survey &X, Function &F, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP) {
  X.Functions[F.getName().str()] = FP.own(F);
  const TargetFeatures &Has = TargetFeatures::of(F);
  auto &LI = FAM.getResult<LoopAnalysis>(F);
  if (LI.empty())
    return;
  auto &DT = FAM.getResult<DominatorTreeAnalysis>(F);
  auto &AA = FAM.getResult<AAManager>(F);
  auto &SE = FAM.getResult<ScalarEvolutionAnalysis>(F);
  DenseMap<const BasicBlock *, int64_t> Number;
  for (BasicBlock &B : F)
    Number.try_emplace(&B, int64_t(Number.size()));
  auto Names = [&](const Value *V) -> json::Value {
    if (auto *A = dyn_cast<Argument>(V))
      return json::Object{{"arg", int64_t(A->getArgNo())}};
    if (auto *I = dyn_cast<Instruction>(V))
      return json::Object{{"at", json::Array{Number.lookup(I->getParent()), int64_t(std::distance(I->getParent()->begin(), I->getIterator()))}}};
    if (auto *G = dyn_cast<GlobalValue>(V))
      return json::Object{{"global", G->getName()}};
    return json::Object{{"other", "constant"}};
  };
  const std::string Processor = Has.Cpu + " " + join(Has.Enabled, ",");
  for (Loop *L : LI.getLoopsInPreorder()) {
    if (!L->isInnermost())
      continue;
    LoopSite Site(F, *L, DT, LI, Has, &AA, &SE);
    PreparedFission S;
    json::Object O{{"function", F.getName()}, {"header", Number.lookup(L->getHeader())}, {"innermost", true}};
    if (DebugLoc D = L->getStartLoc())
      O["source"] = (Twine(D->getFilename()) + ":" + Twine(D->getLine())).str();
    if (!allowed(Site) || !S.understand(Site) || !rooted(S, Site)) {
      O["why"] = Site.Why;
      X.Refused.push_back(std::move(O));
      continue;
    }
    auto &Known = X.Compiled[S.Turn];
    auto *Mine = find(Known, Processor);
    const size_t At = size_t(Mine - Known.begin());
    const std::string For = At ? "_p" + std::to_string(At) : "", Samples = S.Turn + For;
    if (Mine == Known.end()) {
      Known.push_back(Processor);
      X.Turns[Samples] = json::Object{{"text", S.Text}, {"samples", samples(X.K, F, S, For)}};
    }
    if (!For.empty())
      O["samples"] = Samples;
    O["about"] = S.about(Names), O["turn"] = S.Turn, O["steps"] = int64_t(S.Count);
    X.Loops.push_back(std::move(O));
  }
}

} // namespace

// -- for evis_vec.cpp ------------------------------------------------------------------------------------------------------------------------------

void surveyFission(Module &M, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, StringRef Hook, StringRef OutDir) {
  AnalysisCacheGuard Clean(M, FAM);
  Survey X("evis-vec-fission", M);
  for (Function *F : ir::defined(M))
    look(X, *F, FAM, FP);
  if (X.Loops.empty() && !X.Refused.empty()) // nothing to plan, but somebody may want to know why
    X.Loops = std::move(X.Refused), X.Refused = json::Array();
  X.write(Hook, OutDir, "fission");
}

void surveyFissionFunction(Function &F, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, StringRef Hook, StringRef OutDir) {
  if (F.isDeclaration())
    return;
  AnalysisCacheGuard Clean(F, FAM);
  Survey X("evis-vec-fission", *F.getParent());
  look(X, F, FAM, FP);
  X.write(Hook, OutDir, "fission", &F);
}

std::shared_ptr<PreparedFission> prepareFission(LoopSite &S, const LoweringEntry &E) {
  auto No = [&](const char *Why) {
    S.fail(Why);
    return nullptr;
  };
  if (E.Kind != "vec_lanes" || E.paramInt("fission") != 1)
    return No("no entry for a fission");
  if (!allowed(S))
    return nullptr;
  if (!S.AA)
    return No("nobody can say which pointers are apart");
  auto R = std::make_shared<PreparedFission>();
  if (!R->understand(S) || !rooted(*R, S))
    return nullptr;
  if (R->Turn != E.paramStr("turn_sha256"))
    return No("the turn is not the one that was proved");
  if (E.paramInt("lanes") != int64_t(R->lanes()))
    return No("no such number of lanes");
  if (E.paramInt("min") < 1)
    return No("a plan without a shortest run");
  if (E.min() >= int64_t(kMostTurns))
    return No("a run that is never long enough");
  return R;
}

bool lowerFission(LoopSite &S, const LoweringEntry &E, const PreparedFission *Known) {
  if (Known && Known->Header != S.L.getHeader())
    return S.fail("this was prepared for another loop");
  auto R = prepareFission(S, E);
  if (!R)
    return false;
  lower(*R, S, E.min());
  return true;
}

} // namespace evis::vec::detail
