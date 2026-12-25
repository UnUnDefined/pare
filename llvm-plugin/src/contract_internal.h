// contract_internal.h - what the modules of the contract plugin share. See ../evis/evis_contract.cpp for what it does and
// how it is switched on. Everything is hidden inside the shared object (-fvisibility=hidden).
#pragma once

#include "json_writer.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/BasicAliasAnalysis.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/MemorySSA.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/Passes/OptimizationLevel.h"
#include "llvm/Support/raw_ostream.h"

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace pare {

using namespace llvm;

constexpr unsigned MaxInstructions = 4096; // per region, not counting loops nested in it
constexpr unsigned MaxNodes = 30000;
constexpr unsigned MaxInnerTrip = 64;
constexpr unsigned MaxPairs = 4096;
constexpr unsigned MaxExpand = 64;  // bytes of a memcpy, memset or bcmp written out as single accesses
constexpr unsigned MaxBits = 256;   // widest value, the same limit as in schema.py
constexpr unsigned MaxLaneBits = 512; // all lanes of a vector together. One that touches memory is a single value: MaxBits
constexpr unsigned MinBlock = 8;    // instructions of a segment that is worth a region, unless PARE_CONTRACT_BLOCKS_MIN says otherwise
constexpr unsigned MaxInline = 160; // instructions of a called function that is written out, with all it calls
constexpr unsigned MaxInlineTotal = 2048; // and of all of them in one region
constexpr unsigned MaxCallDepth = 32;     // functions summarized while another one waits for it

// -- output (sink.cpp) ------------------------------------------------------------------------

struct Sink {
  std::mutex Lock;
  std::string Buffer, Dir;
  int Fd = -1;
  bool WriteFailed = false;
  bool FunctionMode = false;
  bool Locs = false;
  bool Calls = false;
  bool Undef = false, Float = false, Blocks = false;
  unsigned BlockSize = MinBlock;
  unsigned Acyclic = 0;
  StringSet<> Hot;
  // Also print each SCEV. For people only, and slow: every print numbers the whole module again.
  bool Text = false;
  std::string Module; // the first one seen, names the crate
  std::atomic<uint64_t> Functions{0}, Skipped{0}, WithLoops{0}, Loops{0}, Innermost{0}, Complete{0};
  std::atomic<uint64_t> AcyclicSeen{0}, AcyclicComplete{0};
  // Only with PARE_CONTRACT_CALLS. "Guarded" regions are never part of the complete ones.
  std::atomic<uint64_t> Guarded{0}, AcyclicGuarded{0}, Whole{0}, WholeComplete{0}, WholeGuarded{0}, OnDemand{0};
  std::atomic<uint64_t> BlocksSeen{0}, BlocksComplete{0}; // only with PARE_CONTRACT_BLOCKS

  Sink();
  bool enabled() const { return !Dir.empty(); }
  bool wantsAcyclic(const Function &F) const {
    return FunctionMode || Hot.contains(F.getName()) || (Acyclic && F.getInstructionCount() <= Acyclic);
  }

  void flushLocked();
  void line(StringRef S);
  ~Sink();
};
Sink &sink();

// -- terms (terms.cpp) ------------------------------------------------------------------------

enum Flag : unsigned {
  NUW = 1, NSW = 2, Exact = 4, Disjoint = 8, NNeg = 16, SameSign = 32, InBounds = 64,
  // Fast-math flags. With the first two a NaN or an infinity, as operand or result, makes the result poison. The
  // others allow other results than the exact one.
  NNaN = 128, NInf = 256, NSZ = 512, ARcp = 1024, Contract = 2048, AFn = 4096, Reassoc = 8192,
  Ieee = 16384, // the operands and the result are floating-point numbers. No flag of LLVM, set on each such term
  // ctlz, cttz and abs whose second operand says that 0, or the lowest number, gives poison. Not written out: see Extractor::spellOut.
  Partial = 1u << 16
};
constexpr unsigned Poisons = NUW | NSW | Exact | Disjoint | NNeg | SameSign | InBounds | NNaN | NInf;
unsigned fastMath(const Value &V);
unsigned wrapFlags(const Value &V);
bool wellDefined(const Value *V);

// The name of an operator, compared and hashed as one number: its first eight characters. All names in OPS, IEEE and LEAVES
// of schema.py differ in those.
class OpName {
  uint64_t Key = 0;
  const char *Text = "";
  template <size_t N, size_t... I> static constexpr uint64_t pack(const char (&S)[N], std::index_sequence<I...>) {
    return ((I + 1 < N ? uint64_t(uint8_t(S[I + 1 < N ? I : 0])) << (8 * I) : 0) | ...);
  }

public:
  template <size_t N> constexpr OpName(const char (&S)[N]) : Key(pack(S, std::make_index_sequence<8>())), Text(S) {}
  template <typename T, std::enable_if_t<std::is_same_v<T, const char *>, int> = 0> OpName(const T &S) : Text(S) {
    for (unsigned I = 0; I < 8 && S[I]; ++I)
      Key |= uint64_t(uint8_t(S[I])) << (8 * I);
  }
  const char *text() const { return Text; }
  // The name written at To, where 24 characters are free. Where it ends.
  char *write(char *To) const {
    std::memcpy(To, &Key, 8);
    if (!(Key >> 56))
      return To + (64 - countl_zero(Key) + 7) / 8;
    return stpcpy(To + 8, Text + 8);
  }
  uint64_t key() const { return Key; }
  friend bool operator==(const OpName &A, const OpName &B) { return A.Key == B.Key; }
  friend bool operator!=(const OpName &A, const OpName &B) { return A.Key != B.Key; }
};

// The operands of a term, at most three.
class Operands {
  int X[3] = {0, 0, 0};
  unsigned Count = 0;

public:
  Operands() = default;
  Operands(ArrayRef<int> A) : Count(unsigned(A.size())) {
    if (A.size() > 3)
      report_fatal_error("pare_contract: a term with more than three operands");
    std::copy(A.begin(), A.end(), X);
  }
  const int *begin() const { return X; }
  const int *end() const { return X + Count; }
  int *begin() { return X; }
  int *end() { return X + Count; }
  size_t size() const { return Count; }
  bool empty() const { return !Count; }
  int operator[](size_t I) const { return X[I]; }
  int &operator[](size_t I) { return X[I]; }
  operator ArrayRef<int>() const { return {X, Count}; }
  bool operator==(const Operands &O) const { return Count == O.Count && X[0] == O.X[0] && X[1] == O.X[1] && X[2] == O.X[2]; }
};

struct Node {
  OpName Op;
  unsigned W;
  Operands A;
  unsigned Flags = 0;
  int Aux = -1;
  bool Inv = true;    // does not depend on the iteration (no phi, load or counter below it)
  bool Undef = false; // is an undefined value, or one is below it
  bool Loose = false; // may be undef or poison as far as its own operators and leaves say
  APInt V = APInt(1, 0);
};

class Graph {
public:
  std::vector<Node> N;

  Graph() {
    N.reserve(128);
    Hash.reserve(128);
  }

  const Node &operator[](int I) const { return N[size_t(I)]; }
  bool full() const { return N.size() > MaxNodes; }

  // Forget every node made after the graph had M nodes.
  void rollback(size_t M) {
    if (True >= int(M))
      True = -1;
    if (False >= int(M))
      False = -1;
    for (; N.size() > M; N.pop_back(), Hash.pop_back()) // the last one made is in nobody's way in the table
      Table[slot(N.back(), Hash.back())] = -1;
  }

  int cst(const APInt &V) { return intern({"const", V.getBitWidth(), {}, 0, -1, true, false, false, V}); }
  int cst(unsigned W, uint64_t V) { return cst(APInt(W, V, false, true)); }
  // Solid: whoever asks knows that the value is neither undef nor poison. The same leaf is always made with the same answer.
  int leaf(OpName Op, unsigned W, int Aux, bool Inv, bool Solid = false) {
    return intern({Op, W, {}, 0, Aux, Inv, Op == "undef", !Solid && Op != "global" && Op != "iter" && Op != "exit" && Op != "call_exit"});
  }
  bool isConst(int I) const { return (*this)[I].Op == "const"; }
  bool isTrue(int I) const { return isConst(I) && (*this)[I].W == 1 && (*this)[I].V.isOne(); }
  bool isFalse(int I) const { return isConst(I) && (*this)[I].W == 1 && (*this)[I].V.isZero(); }

  int mk(OpName Op, unsigned W, ArrayRef<int> A, unsigned Flags = 0, int Aux = -1) {
    if (int F = fold(Op, W, A, Flags); F >= 0)
      return F;
    Node X{Op, W, A, Flags, Aux};
    X.Loose = (Flags & (Poisons | Partial)) || Op == "shl" || Op == "lshr" || Op == "ashr" || Op == "ushl_sat" || Op == "sshl_sat";
    for (int I : A) {
      X.Inv &= (*this)[I].Inv;
      X.Undef |= (*this)[I].Undef;
      X.Loose |= (*this)[I].Loose;
    }
    return intern(std::move(X));
  }
  // Do numbers as operands break one of these flags? Then the result is poison, and no number.
  bool broken(OpName Op, unsigned W, ArrayRef<int> A, unsigned Flags) const;

  int tru() { return True >= 0 ? True : True = cst(1, 1); }
  int fls() { return False >= 0 ? False : False = cst(1, 0); }
  int lnot(int A) { return mk("not", 1, {A}); }
  int ite(int C, int A, int B, unsigned Flags = 0) { return mk("ite", (*this)[A].W, {C, A, B}, Flags); }

  // Conditions under which a place in the program is reached. They are not values: somebody has branched on each part, so it is neither undef
  // nor poison wherever the parts before it hold, and where they do not nobody has looked at it. As values `and` and `or` look at both
  // sides, see `fold`. So a part with an undefined value in it goes under an `ite`, which says what is looked at when.
  int land(int A, int B);
  int lor(SmallVector<int, 4> L);
  // A value that is branched on, as such a condition.
  int path(int N) {
    unsigned Budget = 64;
    return path(N, Budget);
  }
  // A where C holds and B elsewhere, for such a C.
  int choose(int C, int A, int B, unsigned Flags = 0) { return A == B ? A : ite(C, A, B, Flags); }
  // Is N both of P and Q? As `and`, or as what `land` makes.
  bool both(int N, int &P, int &Q) const {
    const Node &X = (*this)[N];
    if (X.Op != "and" && !(X.Op == "ite" && X.W == 1 && isFalse(X.A[2])))
      return false;
    P = X.A[0], Q = X.A[1];
    return true;
  }
  // Is it one of P and Q? As `or`, or as what `lor` makes.
  bool either(int N, int &P, int &Q) const {
    const Node &X = (*this)[N];
    if (X.Op == "ite" && X.W == 1 && isTrue(X.A[1]))
      return P = X.A[0], Q = X.A[2], true;
    return X.Op == "or" && (P = X.A[0], Q = X.A[1], true);
  }

private:
  int path(int N, unsigned &Budget);
  bool complement(int A, int B) const {
    auto Neg = [&](int X, int Y) { return (*this)[X].Op == "not" && (*this)[X].A[0] == Y; };
    return Neg(A, B) || Neg(B, A);
  }
  int merge(int A, int B);

  int fold(OpName Op, unsigned W, ArrayRef<int> A, unsigned Flags);

  // Where each term is: open addressing, a power of two of places, -1 where there is none.
  std::vector<int> Table = std::vector<int>(256, -1);

  std::vector<uint32_t> Hash; // of each term
  int True = -1, False = -1;  // once they are there

  static uint32_t hash(const Node &X) {
    uint64_t H = X.Op.key() ^ (uint64_t(X.W) << 32 | unsigned(X.Aux));
    for (uint64_t V : {uint64_t(unsigned(X.A[0])) << 32 | unsigned(X.A[1]), uint64_t(unsigned(X.A[2])) << 32 | X.Flags})
      H = (H ^ H >> 29) * 0x9e3779b97f4a7c15u + V;
    if (X.Op == "const")
      for (unsigned I = 0; I < X.V.getNumWords(); ++I)
        H = (H ^ H >> 29) * 0x9e3779b97f4a7c15u + X.V.getRawData()[I];
    H = (H ^ H >> 32) * 0xd6e8feb86659fd93u;
    return uint32_t(H ^ H >> 32);
  }
  // The place of a term like X, or the free one where it belongs.
  size_t slot(const Node &X, uint32_t H) const {
    const size_t Mask = Table.size() - 1;
    for (size_t I = H & Mask;; I = (I + 1) & Mask) {
      const int K = Table[I];
      if (K < 0)
        return I;
      if (Hash[size_t(K)] != H)
        continue;
      const Node &Y = N[size_t(K)];
      if (Y.Op == X.Op && Y.W == X.W && Y.Flags == X.Flags && Y.Aux == X.Aux && Y.A == X.A && (X.Op != "const" || Y.V == X.V))
        return I;
    }
  }
  int intern(Node &&X) {
    const uint32_t H = hash(X);
    size_t At = slot(X, H);
    if (Table[At] >= 0)
      return Table[At];
    if (N.size() * 2 >= Table.size()) { // the terms go in again in the order they were made, which `rollback` relies on
      Table.assign(Table.size() * 4, -1);
      const size_t Mask = Table.size() - 1;
      auto Free = [&](uint32_t H) {
        size_t I = H & Mask;
        while (Table[I] >= 0)
          I = (I + 1) & Mask;
        return I;
      };
      for (size_t I = 0; I < N.size(); ++I)
        Table[Free(Hash[I])] = int(I);
      At = Free(H);
    }
    Hash.push_back(H);
    N.push_back(std::move(X));
    return Table[At] = int(N.size()) - 1;
  }
};

struct GlobalInfo {
  const GlobalValue *G;
  bool Variable = false, Constant = false, Interposable = false, Definitive = false, ExternInit = false;
  bool ThreadLocal = false, Immutable = false, HasBytes = false;
  uint64_t Size = 0;
  std::string Bytes;
  std::string Json; // this as JSON
};

// Returns false for undef, poison, padding we do not know, and relocated pointers.
bool constantBytes(const Constant *C, const DataLayout &DL, std::string &Out, uint64_t At, uint64_t End);

// -- what can be modelled (classify.cpp) ------------------------------------------------------

// Target features as the code generator resolves them, implied features included.
struct TargetInfo {
  std::string Cpu, Attr;
  std::vector<std::string> Enabled;
  std::string Json; // this as JSON
};
const TargetInfo &targetInfo(const Function &F);

struct Reason {
  const char *Code = nullptr;
  std::string Detail;
};
bool ieee(const Type *T);
bool laneable(const Type *T);
bool vectorish(const Type *T);
bool tooWideForMemory(const Type *T);
const char *ieeeIntrinsic(Intrinsic::ID ID);
const char *ieeeOpcode(unsigned Opcode);
bool plainIeee(const Instruction &I);
bool vectorIntrinsic(Intrinsic::ID ID);
bool vectorLoad(Intrinsic::ID ID);
std::optional<LibFunc> memoryLibcall(const CallBase &C, const TargetLibraryInfo &TLI);
bool manifest(const CallBase &C);
Reason classifyCall(const CallBase &C, const TargetLibraryInfo &TLI);
Reason classify(const Instruction &I, const TargetLibraryInfo &TLI);

// -- the parts of a contract ------------------------------------------------------------------

using Nodes = SmallVector<int, 2>;

// One address, and what is known about where it goes.
struct Stream {
  const Value *Ptr = nullptr; // null if no single LLVM pointer stands for it
  uint64_t PtrOffset = 0;     // Addr is Ptr plus this many bytes
  int Addr = -1;
  uint64_t Bytes = 0;            // 0 if the length is a value (Effect::Len)
  const Value *Object = nullptr; // underlying object, only if it does not change in the region
  int ObjectOffset = -1;         // address minus object, when every step is a GEP
  int Global = -1;
  // affine | invariant | lut | bounded_object | bounded_range | bounded_symbolic: where all accesses
  // of the region lie, checked by verify.check_self (bounded_object: undefined behaviour otherwise).
  // monotonic_cursor | in_object | opaque_addr: where they lie is not known.
  const char *Kind = "opaque_addr";
  int Base = -1, Start = -1, Stride = -1, Lo = -1, Hi = -1;
  int Index = -1, Bound = -1, Cursor = -1;
  uint64_t Scale = 0, Advance = 0;
  bool Inclusive = false;
  uint64_t RangeLo = 0, RangeHi = 0;
  const char *Source = "";
  std::string Text;
};

// load | store | bulk_copy_disjoint | bulk_copy_overlap | bulk_fill | mem_compare | mem_find | loop_call
struct Effect : Stream {
  const char *Op = "load";
  bool Store = false; // writes memory
  const Instruction *I = nullptr;
  int Inst = -1, Block = -1, Ord = -1, Guard = -1, Val = -1, Len = -1;
  int Result = -1; // mem_compare, mem_find
  uint64_t Align = 1, SourceAlign = 1;
  bool ScopedNoAlias = false, InnerCopy = false, Nontemporal = false;
  Stream Source2; // what a copy reads, or the right side of a comparison
  bool Two = false;
  bool Signed = false; // mem_compare: the sign of the result is the order, not only zero or not
  int Call = -1;
};

struct ExitEdge {
  const BasicBlock *From, *To; // To is null for a return
  int Cond, Ord;
  Nodes Values; // of a return
  // The call in this function that does not come back, if that is the way out. To is null then.
  const CallBase *Thrown = nullptr;
  std::string Callee = {}; // what the panic path ends in
  bool Acts = false;       // may do something visible before it gets there
  const Instruction *Stop = nullptr; // of a piece of code between loops: it ends before this instruction
  int Goes = -1;                     // and where it goes on, a number in Extractor::Ways
  SmallVector<int, 4> Absent = {};   // the values that do not exist or that nobody needs on this way out
};

// The code around and between loops, PARE_CONTRACT_BLOCKS=1. A segment has one entry, the first instruction of its
// first piece, no loop, and runs at most once each time it is entered. It ends where a loop begins, where paths from
// elsewhere join, and before an instruction that has no terms.
struct Piece {
  const BasicBlock *B;
  const Instruction *First, *Stop; // up to Stop, or if that is null the rest of the block
};
struct Segment {
  std::vector<Piece> Pieces; // in reverse post-order
  DenseMap<const BasicBlock *, unsigned> At; // number of its piece
  const Loop *Around = nullptr;
  unsigned Size = 0;
  bool AfterLoop = false, BeforeLoop = false;
};

struct Phi {
  const PHINode *P;
  unsigned Comp;
  int Node = -1, Init = -1, Next = -1;
  int Start = -1, Step = -1;
  const char *Source = nullptr;
  bool NUW = false, NSW = false;
};

struct LiveIn {
  const Value *V;
  unsigned Comp;
  int Node = -1, Def = -1;
  bool PhiEntry = false; // value a header phi has on entry when there are several entry edges
};

// What an enclosing loop needs to know about a loop inside it: enough to stand in for running it.
struct ChildInfo {
  std::string Id;
  bool Complete = false, Bounded = false;
  std::vector<LiveIn> Ins;
  std::vector<ExitEdge> Exits;
  std::vector<std::pair<const Instruction *, Nodes>> Outs; // values used after it, with the child's nodes
  struct Access {
    const Value *Ptr; // null: anywhere
    bool Reads, Writes;
  };
  std::vector<Access> Memory;
};
using ChildMap = DenseMap<const Loop *, ChildInfo>;

// What is known about a function of this module, filled in when a caller first asks.
struct Callee {
  const Function *Fn = nullptr;
  int Scc = -1; // two functions that can call each other have the same number
  unsigned Version = 0;
  enum State { Open, No, Yes };

  // Written out in place of the call: no loop, small, every instruction can be modelled.
  State Small = Open;
  unsigned Own = 0, Weight = 0; // instructions outside panic paths, alone and with all it calls
  bool Allocas = false, Panics = false;
  std::vector<const BasicBlock *> Order; // reverse post-order
  SmallPtrSet<const BasicBlock *, 8> Reached, Cold;

  // One step: there is a complete contract of the whole function, `Id`.
  State Step = Open;
  std::string Id, Why;
  Json Line;
  bool Bounded = false, CanPanic = false, PanicActs = false, Emitted = false;
  std::string PanicCallee;
  std::vector<unsigned> Returns;             // widths
  std::vector<ChildInfo::Access> Memory;     // in terms of its arguments and of globals
  std::vector<Callee *> Uses;                // functions its contract refers to
  std::atomic<uint64_t> *Seen = nullptr, *Kept = nullptr; // counters to raise when the line is written
  bool Asked = false;                        // a region of its own accord, not only for a caller
  ChildMap Loops;
};

// One execution of a child loop inside an iteration of its parent, or of a called function.
struct LoopCall {
  const ChildInfo *Child = nullptr;
  Callee *Fn = nullptr; // instead of Child
  Nodes Args, Selectors, Conds;
  std::vector<std::pair<int, int>> Outs; // node here, node in the child
  Nodes Returns;                         // of a function
  std::vector<const Value *> Reads, Writes; // underlying objects, null if unknown
  std::vector<const Value *> ArgObjects;    // of a function: what each argument points into, null if unknown
};

struct OuterEffect {
  const char *Kind; // load | store | call
  const Instruction *I;
  int Guard, Addr = -1, Val = -1, Ord = 0;
  uint64_t Bytes = 0;
  const Value *Object = nullptr;
  int ObjectOffset = -1;
};

struct Env {
  bool Loop;
  DenseMap<const Value *, Nodes> Map;
  explicit Env(bool L) : Loop(L) {}
};

// -- calls (callgraph.cpp) --------------------------------------------------------------------

void findCold(const Function &F, SmallPtrSetImpl<const BasicBlock *> &Cold);
bool ordinary(const CallBase &C, const TargetLibraryInfo &TLI);

// The analyses this plugin asks for, directly or through another one. Some passes behave differently when
// one of them happens to be cached, so what was not there before is taken away again.
template <typename... As> struct Caches {
  static unsigned of(Function &F, FunctionAnalysisManager &AM) {
    unsigned Bits = 0, I = 0;
    ((Bits |= unsigned(AM.getCachedResult<As>(F) != nullptr) << I++), ...);
    return Bits;
  }
  static void restore(Function &F, FunctionAnalysisManager &AM, unsigned Before) {
    PreservedAnalyses PA = PreservedAnalyses::all();
    unsigned I = 0;
    bool Any = false;
    auto One = [&](bool Now, auto Abandon) {
      if (!(Before >> I++ & 1) && Now) {
        Abandon();
        Any = true;
      }
    };
    (One(AM.getCachedResult<As>(F) != nullptr, [&] { PA.abandon<As>(); }), ...);
    if (Any)
      AM.invalidate(F, PA);
  }
};
using Used = Caches<DominatorTreeAnalysis, LoopAnalysis, ScalarEvolutionAnalysis, MemorySSAAnalysis, AAManager, AssumptionAnalysis, BasicAA>;

// -- what regions have in common (shared.cpp) -------------------------------------------------

// A function can have hundreds of regions. This is worked out for the first of them.
struct FunctionInfo {
  DenseMap<const BasicBlock *, int> BlockId;
  SmallPtrSet<const BasicBlock *, 8> Cold; // blocks that can only end in a panic
  std::string Names;                       // of the module and the function, as members of a JSON object
  const TargetInfo &Target;

  explicit FunctionInfo(const Function &F);
  // The blocks that can run once B does, B included, or once B is over. By BasicBlock::getNumber().
  const BitVector &from(const BasicBlock *B) { return reach(*B, true); }
  const BitVector &after(const BasicBlock *B) { return reach(*B, false); }

private:
  // By block number. Sets nobody asked for yet are empty; `Next` is where the successors stand in `Edges`.
  std::vector<BitVector> From, After;
  std::vector<std::pair<unsigned, unsigned>> Next;
  std::vector<unsigned> Edges;
  const BitVector &reach(const BasicBlock &B, bool Itself);
};

// Valid only as long as no other pass runs.
class Shared {
public:
  FunctionInfo &of(const Function &F) {
    auto &X = Functions[&F];
    if (!X)
      X = std::make_unique<FunctionInfo>(F);
    return *X;
  }
  const GlobalInfo &of(const GlobalValue *GV, const DataLayout &DL) {
    auto &X = Globals[GV];
    if (!X)
      X = std::make_unique<GlobalInfo>(describe(GV, DL));
    return *X;
  }
  void clear() {
    Functions.clear();
    Globals.clear();
  }

private:
  DenseMap<const Function *, std::unique_ptr<FunctionInfo>> Functions;
  DenseMap<const GlobalValue *, std::unique_ptr<GlobalInfo>> Globals;
  static GlobalInfo describe(const GlobalValue *GV, const DataLayout &DL);
};

// The functions of a module that have a body, callees before callers, and what is known about each.
class CallGraphInfo {
public:
  std::vector<Callee *> Order;
  std::vector<std::pair<Function *, unsigned>> Touched; // analysed for a caller, and what was cached before
  bool AtOnce = false;                                  // no function changes while this is in use
  Shared Common;

  CallGraphInfo(Module &M, FunctionAnalysisManager &FAM, OptimizationLevel Level) : FAM(FAM), Level(Level) {
    for (Function &F : M)
      if (!F.isDeclaration()) {
        All.push_back(std::make_unique<Callee>());
        All.back()->Fn = &F;
        All.back()->Id = (F.getName() + "#fn").str();
        Of[&F] = All.back().get();
      }
    components();
  }
  Callee *of(const Function *F) const { return Of.lookup(F); }

  void refresh(const Function *F);

  Reason judge(const CallBase &C, const TargetLibraryInfo &TLI, Callee *&X) const;

  bool small(Callee &X);

  // Is there a complete contract of the whole function? Makes it if needed. Defined after Extractor.
  bool step(Callee &X);
  // Writes the contract of X, and of the functions that one refers to.
  void emit(Callee &X);

private:
  FunctionAnalysisManager &FAM;
  OptimizationLevel Level;
  std::vector<std::unique_ptr<Callee>> All;
  DenseMap<const Function *, Callee *> Of;
  unsigned Depth = 0;

  void components();
};

// -- one region -------------------------------------------------------------------------------

class Extractor {
public:
  Extractor(Function &F, Loop *L, FunctionAnalysisManager &AM, LoopInfo &LI, const ChildMap &Children, Shared &Common, CallGraphInfo *Ctx = nullptr)
      : F(F), L(L), AM(AM), LI(LI), Children(Children), DL(F.getDataLayout()), TLI(AM.getResult<TargetLibraryAnalysis>(F)),
        Common(Common), Info(Common.of(F)), Ctx(Ctx), BlockId(Info.BlockId), Cold(Info.Cold) {}

  Function &F;
  Loop *L; // null for a whole function
  const Segment *Seg = nullptr; // if set, L is null and only this part of the function is the region
  FunctionAnalysisManager &AM;
  LoopInfo &LI;
  const ChildMap &Children;
  const DataLayout &DL;
  const TargetLibraryInfo &TLI;
  Shared &Common;
  FunctionInfo &Info;
  CallGraphInfo *Ctx; // null: every call is one too many
  const DenseMap<const BasicBlock *, int> &BlockId;
  const SmallPtrSet<const BasicBlock *, 8> &Cold; // blocks that can only end in a panic
  ScalarEvolution *SE = nullptr;

  Graph G;
  Env Body{true}, Outer{false};
  DenseMap<const Instruction *, int> InstId;
  std::vector<const Instruction *> Insts;
  std::vector<const char *> Role;
  std::vector<Nodes> RoleNodes;
  std::vector<std::pair<int, Reason>> Unaccounted;
  std::vector<Effect> Effects;
  std::vector<ExitEdge> Exits;
  std::vector<Phi> Phis;
  std::vector<LiveIn> LiveIns;
  std::vector<const GlobalInfo *> Globals;
  std::vector<std::pair<int, int>> Assumes, Facts;
  std::vector<std::pair<int, int>> Uses; // (term, guard): undefined behaviour if poison under guard
  std::vector<LoopCall> Calls;
  int CallLeaves = 0;
  DenseSet<int> Pointers; // terms that are the value of an LLVM pointer
  DenseSet<int> Barrier;  // results of target intrinsics, poison rules do not pass through them
  std::vector<int> EntryConds;
  std::vector<std::pair<const char *, const Value *>> Opaque;
  std::vector<std::pair<const BasicBlock *, unsigned>> Inlined;
  struct Counted {
    const BasicBlock *B;
    int Count;
    bool Exact; // the block leaves in iteration Count and not before; otherwise no later than Count
    const char *Source;
    int Requires = -1; // the count holds only if this is true on entry
  };
  std::vector<Counted> CountedExits;
  struct Dep {
    const Value *A, *B;
    const char *Relation;
    SmallVector<int, 4> EA, EB;
    bool Scoped;
  };
  std::vector<Dep> Deps;
  int Backedge = -1, Btc = -1, SymMax = -1;
  bool Bounded = false; // some exit has a count without conditions
  std::string ConstMax, BtcText;
  bool UsesInner = false;
  SmallPtrSet<const BasicBlock *, 8> Reached; // whole functions: blocks that can be reached at all

  // The mode "guarded_fast_path": an edge into one of these blocks is an exit, what follows is not described.
  SmallPtrSet<const BasicBlock *, 8> Skip;
  std::vector<std::pair<int, Reason>> Blockers; // why the whole region has no contract
  // After a run that failed: the blocks with calls that cannot be taken in, if nothing else is wrong.
  std::vector<const BasicBlock *> Blocked;
  bool OnlyCalls = false;

  // The inlined function being evaluated. Calls in it may be inlined in turn.
  struct Frame {
    const CallBase *Call; // in the function above
    Callee *X;
    Frame *Up;
    DenseSet<const Instruction *> Done; // instructions with a role
  };
  Frame *Cur = nullptr;
  DenseMap<const Value *, const Value *> Actual; // argument of an inlined function -> value passed for it
  int After = -1; // the guard behind a call that may not come back
  unsigned Budget = MaxInlineTotal;
  SmallPtrSet<const Callee *, 4> Stacks; // inlined functions with stack slots
  struct InlinedCall {
    int Inst;
    const Callee *X;
    unsigned Depth;
  };
  std::vector<InlinedCall> InlinedCalls;

  const Instruction *site(const Instruction *I) const;
  const SmallPtrSetImpl<const BasicBlock *> &cold() const { return Cur ? Cur->X->Cold : Cold; }
  bool reached(const BasicBlock *B) const { return Cur ? Cur->X->Reached.contains(B) : L || Reached.contains(B); }
  const TargetLibraryInfo &tli() const;
  bool foreign(const Value *V) const;
  const Value *outward(const Value *V) const;
  const Value *under(const Value *Ptr) const;
  const Value *stable(const Value *Ptr) const;

  bool varies(const Value *V) const;
  bool inside(const Value *V) const;
  bool leaves(const BasicBlock *To) const;

  // -- bookkeeping --------------------------------------------------------------------------

  void reject(const char *Code, const Twine &Detail, const Instruction *I = nullptr);
  bool fail(Env &E, const char *Code, const Twine &Detail, const Instruction *I = nullptr);
  void unreached(const Instruction *I);
  // The summary of the function runs the same code over the same instructions, but the roles are those of the region. If it
  // is given up halfway its terms are taken back, and roles that name them would point past the last one.
  bool Summing = false;
  void account(const Instruction *I, const char *R, ArrayRef<int> N = {});

  bool widths(Type *T, SmallVectorImpl<unsigned> &W);

  // The scalar and vector members of a type with their byte offsets: what one load or store touches.
  struct Field {
    uint64_t Off, Bytes;
    unsigned Lane, Lanes;
  };
  const char *fields(Type *T, uint64_t Off, SmallVectorImpl<Field> &Out);

  // Lanes side by side in one integer, lane 0 lowest, and back. Remembered, so that a round trip
  // through memory or a bitcast costs no terms.
  DenseMap<int, std::pair<unsigned, Nodes>> PackOf;
  struct Part {
    int Whole;
    unsigned W, Index;
  };
  DenseMap<int, Part> PartOf;
  int pack(ArrayRef<int> A);
  Nodes unpack(int N, unsigned W);

  const char *typeReason(Type *T);

  int global(const GlobalValue *GV);

  // -- operands -----------------------------------------------------------------------------

  // An undefined value. LLVM may see different bits each time it looks at one, so every place that mentions one gets a
  // term of its own, and one inside a loop is new in every turn.
  int Undefs = 0;
  bool Entering = false; // what is evaluated now is evaluated before the loop
  int undefined(unsigned W, bool Turning);
  bool isUndef(int N) const { return G[N].Op == "undef"; }
  // Does an undefined value go into N? Remembered for each term, of which the operands always come first.
  bool mentionsUndef(int N) const { return G[N].Undef; }

  bool constant(const Constant *C, Env &E, Nodes &Out);

  int resize(int A, unsigned W);

  bool liveIn(const Value *V, Nodes &Out, bool PhiEntry = false);

  bool operand(const Value *V, Env &E, Nodes &Out);

  // What a segment gets from outside: its arguments, in the order in which it needs them. Stack slots are among them,
  // since what is written there is still looked at later.
  std::vector<std::pair<const Value *, unsigned>> Inputs; // value, component
  bool input(const Value *V, Nodes &Out);

  int argumentIndex(const Argument *A);

  // A value outside the loop, written over arguments where the slice is pure, else opaque.
  unsigned SliceBudget = 256;
  bool outerValue(const Value *V, Nodes &Out);

  // -- instructions -------------------------------------------------------------------------

  static unsigned gepFlags(const GEPOperator &GEP);
  void divided(int X, int Y, bool Signed, int Guard);
  uint64_t laneIndex(int &At, uint64_t Size, APInt &Up);

  bool gepOffset(const GEPOperator &GEP, Env &E, int &Off);

  bool offsetFrom(const Value *Ptr, const Value *Obj, Env &E, int &Off);

  void locate(Stream &S, const Value *Ptr, int Addr, uint64_t Off, uint64_t Bytes);
  Effect effect(const Instruction &I, const char *Op, int Guard);
  int access(const Instruction &I, const Value *Ptr, int Addr, uint64_t Off, uint64_t Bytes, int Guard, int Val, uint64_t Align);

  bool splitTable(const Instruction &I, const Value *Ptr, uint64_t Bytes, int Guard, uint64_t Align, int &Out);

  bool evalMemory(const Instruction &I, Env &E, int Guard);

  static unsigned chunk(uint64_t Left) { return Left >= 8 ? 8 : Left >= 4 ? 4 : Left >= 2 ? 2 : 1; }

  bool evalBulk(const MemIntrinsic &C, int Guard);

  bool evalLibcall(const CallInst &C, LibFunc LF, int Guard);

  bool evalVector(const CallInst &C, Intrinsic::ID ID, ArrayRef<Nodes> A, Nodes &Out);

  bool evalIeee(const CallInst &C, Intrinsic::ID ID, ArrayRef<Nodes> A, Nodes &Out);

  bool evalCall(const CallInst &C, Env &E, int Guard);

  bool member(Type *T, ArrayRef<unsigned> Idx, unsigned &First, unsigned &Count);

  bool evalInst(const Instruction &I, Env &E, int Guard);

  // -- calls to functions of the same module --------------------------------------------------

  Reason plan(const CallBase &C, Callee *&X, bool &Inline);
  bool callOut(const CallBase &C, int Guard);
  int past(int Guard);
  bool actsOnUnwind(const CallBase &C);
  void thrown(const CallBase &C, int Cond, std::string Callee, bool Acts);

  struct Returned {
    int Guard;
    Nodes Values;
  };

  bool inlineCall(const CallBase &C, Callee &X, int Guard);
  void define(const CallBase &C, const char *R, const Nodes &Out);

  bool stepCall(const CallBase &C, Callee &X, int Guard);

  // -- control flow -------------------------------------------------------------------------

  int Ord = 0;
  using Edge = std::pair<const BasicBlock *, const BasicBlock *>;
  DenseMap<Edge, int> EdgeCond, OuterEdge;
  DenseMap<const Loop *, std::vector<BasicBlock *>> RpoCache;

  const std::vector<BasicBlock *> &rpo(Loop *X);

  bool terminator(const BasicBlock *B, int Guard, Env &E, DenseMap<Edge, int> &Edges);

  bool mergePhi(const PHINode &P, ArrayRef<std::pair<const BasicBlock *, int>> In, Env &E, Nodes &Out);

  bool evalBlock(const BasicBlock *B, int Guard);

  bool evalBody(ArrayRef<const BasicBlock *> Order, int Entry, std::vector<Returned> &Ends);

  bool incoming(const BasicBlock *B, const Loop *Within, const Loop *NotWithin,
                SmallVectorImpl<std::pair<const BasicBlock *, int>> &In, int &Guard);

  bool setPhis(const BasicBlock *B, ArrayRef<std::pair<const BasicBlock *, int>> In, const char *R);

  bool evalIteration(Loop *X, int HeaderGuard);

  // Everything evaluating a block can change, so that an attempt can be taken back.
  struct Checkpoint {
    size_t Graph, Effects, Exits, Assumes, Uses, Calls, Inlined, LiveIns, Unaccounted, InlinedCalls;
    unsigned Budget;
    int Ord, CallLeaves;
    DenseMap<const Value *, Nodes> Map;
    DenseMap<Edge, int> EdgeCond;
    std::vector<const char *> Role;
    std::vector<Nodes> RoleNodes;
  };
  Checkpoint save();
  void restore(Checkpoint &&C);
  void forget(int Mark);

  bool innerLoop(Loop *Y);

  bool callChild(Loop *Y);

  bool inlineInner(Loop *Y);

  // -- SCEV, affine forms -------------------------------------------------------------------

  DenseMap<const SCEV *, int> ScevMemo;
  int iter(unsigned W) { return resize(G.leaf("iter", 64, -1, false), W); }

  int scevNode(const SCEV *S);
  int scevNodeImpl(const SCEV *S);

  // sum of coefficient * atom + constant + Step * iteration, modulo 2^W
  struct Linear {
    unsigned W;
    std::map<int, APInt> C;
    APInt K, Step;
    explicit Linear(unsigned W = 64) : W(W), K(W, 0), Step(W, 0) {}
    void add(const Linear &O, const APInt &M) {
      K += O.K * M;
      Step += O.Step * M;
      for (auto &[A, V] : O.C) {
        auto It = C.try_emplace(A, APInt(W, 0)).first;
        It->second += V * M;
        if (It->second.isZero())
          C.erase(It);
      }
    }
    bool operator==(const Linear &O) const { return W == O.W && C == O.C && K == O.K && Step == O.Step; }
    Linear negated() const {
      Linear R(W);
      R.add(*this, APInt::getAllOnes(W));
      return R;
    }
  };

  // Do the flags on N hold whenever `Now` does? Only then may a sum be widened term by term.
  int Now = -1;
  bool flagsHold(int N);

  bool linear(int N, Linear &Out, int Self, bool Expand, bool Any = false, unsigned Depth = 0);

  static std::optional<ConstantRange> rangeOf(const Value *V);

  void promised(const Value *V, bool NoUndef, const Nodes &N, int Guard);

  APInt top(int N, unsigned Depth = 0);

  int definition(int LiveInId);
  bool outerOperand(const Value *V, Nodes &N);

  SmallVector<int, 8> conjuncts(ArrayRef<int> True);

  int assuming(int N, ArrayRef<int> True, bool Narrow = false);
  // What terms are replaced by, for one call of `assuming`. An array, since it is asked for every operand.
  std::vector<std::pair<unsigned, int>> Replaced;
  unsigned Round = 0;
  void replace(int N, int By) {
    if (size_t(N) >= Replaced.size())
      Replaced.resize(G.N.size());
    Replaced[size_t(N)] = {Round, By};
  }
  int rebuild(int N, unsigned &Budget, bool Narrow);

  void affinePhis();

  bool saturating(Phi &P);
  bool unequal(int X, Linear &Out);

  int defined(int N, ArrayRef<int> True = {});
  int definedUnder(int N, ArrayRef<int> True, unsigned &Budget);
  void definedEffects();

  // Nothing the loop does may depend on an undefined value, unless the reader has asked for such regions.
  // Initial values that are never read and live-outs keep the leaf: the source leaves those open, and the consumer
  // sees that it does.
  bool UndefDecides = false;
  void undefinedUses();
  bool hasUndef();

  int linearNode(const Linear &X);

  int pointerOf(const Linear &X, const Value *Object);

  bool linearRange(Stream &S, bool Expand);

  bool follows(int N, int Base, int Offset) const;

  void footprint(Stream &S, bool Load, bool InnerCopy, int Guard);

  bool bounded(Stream &S, const Linear &A, int Guard);

  bool cursor(Stream &S, const Linear &A);
  bool advance(int N, int P, APInt &Most, unsigned Depth = 0);

  void ranges();

  bool dependences();

  DenseSet<std::pair<int, int>> FactSet;
  void fact(int N, int Guard);

  void termFacts(ArrayRef<std::pair<int, int>> From);

  void poisonFacts();

  void entryConditions();

  // -- the region ---------------------------------------------------------------------------

  struct Panic {
    std::string Callee;
    bool Effects = false; // may do something visible before it gets there
    bool Never = false;   // no panic at all: it is undefined to go there
  };
  Panic panic(const BasicBlock *From);
  void spellOut();

  bool run();

  // -- the code between loops ----------------------------------------------------------------

  static bool isSlot(const Instruction &I) { return isa<AllocaInst>(I) && cast<AllocaInst>(I).isStaticAlloca(); }
  template <typename Fn> static void each(const Segment &S, Fn Do) {
    for (const Piece &P : S.Pieces)
      for (const Instruction &I : make_range(P.First->getIterator(), P.Stop ? P.Stop->getIterator() : P.B->end()))
        if (!isSlot(I))
          Do(I);
  }

  Reason obstacle(const Instruction &I);

  std::vector<Segment> segments(const SmallPtrSetImpl<const Loop *> &Covered, const SmallPtrSetImpl<const Instruction *> &Refused);

  // Where a segment goes on, and what it hands over: the value it returns, the phis of the next block, and what is used
  // later on. Each way out gives all of them. The ones that nobody needs there are undefined, and listed as absent.
  struct Way {
    const BasicBlock *To; // both null: the function returns
    const Instruction *Stop;
  };
  struct Slot {
    const char *Kind; // return | phi | value
    const Value *V;
    unsigned Comp, W;
    bool PanicOnly = false; // used only by code that ends in a panic
  };
  std::vector<Way> Ways;
  std::vector<Slot> Slots;
  bool comesBack(const ExitEdge &X) const { return !X.Thrown && (!X.To || (Seg && !Cold.contains(X.To))); }

  bool runSegment();

  bool handOver();

  void spread();
  std::vector<const BasicBlock *> Skipped;
  bool fallback();

  bool runLoop();

  bool runAcyclic();

  SmallVector<int, 8> implied(int N, unsigned Depth = 0);

  unsigned lowZeros(int N, unsigned Depth = 0);

  int countFrom(int X, bool &Exact, int &Requires);

  bool exactInScev(const BasicBlock *B);

  void trip();

  struct ExitValue {
    int Exit;
    const PHINode *P;
    Nodes N;
  };
  std::vector<ExitValue> ExitValues;
  std::vector<std::pair<const Instruction *, Nodes>> DirectOuts;

  bool liveOuts();

  ChildInfo childInfo(std::string Id, bool Complete);
  static void touched(const LoopCall &C, std::vector<ChildInfo::Access> &Out);
  bool steady() const;

  bool describe(Callee &X);

  // -- the rest of the function (PARE_CONTRACT_FUNCTION=1, at most one outermost loop) ---------

  std::vector<OuterEffect> OuterEffects;
  struct End {
    const char *Kind; // return | unreachable
    int Guard;
    Nodes N;
    std::string Callee;
  };
  std::vector<End> Ends;
  int Enter = -1;
  std::string FunctionFail;
  bool FunctionOk = false;

  void summarizeFunction();

  bool summarizeAll();

  // -- JSON ---------------------------------------------------------------------------------

  static std::string blockName(const BasicBlock *B, int Id);

  static void fastMathList(Json &J, unsigned Flags);

  void writeNodes(Json &J);
  static void numbers(Json &J, StringRef Key, ArrayRef<int> V) {
    J.attributeArray(Key, [&] {
      for (int X : V)
        J.value(X);
    });
  }
  void optNode(Json &J, StringRef Key, int N);

  void place(Json &J, StringRef Key, const Value *V);
  void writeInputs(Json &J);

  void pointerAttributes(Json &J, const Value *V, bool Holds = true);

  static const char *valueKind(const Value *V);

  std::vector<const Value *> Objects;
  int object(const Value *V);

  void writeGlobals(Json &J);

  void writeObjects(Json &J);


  void writeArguments(Json &J);

  void writeFunction(Json &J);

  void writeRange(Json &J, const Value *V);

  static const char *levelName(OptimizationLevel Level);

  static std::string chain(const DILocation *D);

  Json json(StringRef Id, unsigned Index, OptimizationLevel Level, bool Complete, bool OnDemand = false);

  void writeFallback(Json &J);
  void writeUnaccounted(Json &J) { reasons(J, "unaccounted", Unaccounted); }
  void reasons(Json &J, StringRef Key, const std::vector<std::pair<int, Reason>> &List);

  void writeLoop(Json &J);

  void writeLoopCall(Json &J, const LoopCall &C);

  void writeEffects(Json &J);

  void writeStream(Json &J, const Stream &S);

  void writeExits(Json &J);
};

// If calls are all that keeps E from describing its region: the same region up to the first of them.
std::unique_ptr<Extractor> withoutCalls(const Extractor &E);

} // namespace pare
