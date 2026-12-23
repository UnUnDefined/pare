// pare_contract.cpp - extract a RegionContract from every natural loop, and on request from every
// function without loops, inside rustc's own LLVM.
//
// Loaded with `rustc -Zllvm-plugins=libpare_contract.so`. Runs once per module when inlining and
// simplification are over, before the loop vectorizer and the runtime unroller, and never changes the
// IR. A second read-only pass at the end of the pipeline records which functions LLVM vectorized by
// itself. Environment:
//   PARE_CONTRACT_OUT=<dir>      one JSON line per region; without it, no pass is registered
//   PARE_CONTRACT_ACYCLIC=<n>    also functions without loops, up to n instructions
//   PARE_CONTRACT_HOT=<file>     also functions without loops named in the file, one symbol a line
//   PARE_CONTRACT_FUNCTION=1     also all functions without loops, and what surrounds a single loop
//   PARE_CONTRACT_CALLS=1        take calls to functions of the same module in, see below
//   PARE_CONTRACT_UNDEF=1        undefined values as terms of their own instead of declining the region
//   PARE_CONTRACT_FLOAT=1        IEEE-754 arithmetic as terms of its own instead of declining the region
//   PARE_CONTRACT_BLOCKS=1       also the code between the loops of a function, piece by piece
//   PARE_CONTRACT_BLOCKS_MIN=<n> only pieces of at least n instructions, 8 if not given
//   PARE_CONTRACT_LOCS=1         also the source lines of each region, to match against a profile
//   PARE_CONTRACT_TEXT=1         also printed SCEVs, slow
//
// The rule that everything here serves: each instruction in the region gets exactly one role, or the
// region is marked incomplete with a reason. LLVM's analyses (SCEV, AA, MemorySSA) propose strides,
// trip counts and alias facts; the exact bit-vector terms are emitted next to them, so the consumer
// can check every proposal instead of trusting it. What could not be bounded is said to be unbounded
// (trip_kind "transition_only", footprints with extent_proved false), never guessed. Documented in
// docs/layer1_region_contract_report.md.
//
// With PARE_CONTRACT_CALLS functions are visited callees first. A call to a function whose body is
// certain to be the one that runs (not declared, weak, replaceable or recursive) is taken in as if it
// were written out if the body is small and free of loops, else as one step `fn_call` that refers to the
// contract of the whole function, as `loop_call` does for nested loops. If neither is possible the
// region is incomplete and says why. If nothing but such calls stands in the way, and the region can
// avoid them, a second contract of the mode "guarded_fast_path" describes the region up to the first
// such call, which is then an exit of its own. It never counts as a description of the whole region.
// docs/layer1_call_summaries_report.md.
//
// The last three switches use terms or kinds of regions that readers of the plain format do not know, which
// is why they are off unless asked for. docs/layer1_cpp_extract_report.md says what each means exactly:
//   undef           {"op":"undef","w":W,"x":K}: any W bits, and in every turn of a loop any W bits again. No two terms
//                   share K. Never replaced by a number: what is claimed must hold for all of them.
//   floating point  the bits of an IEEE-754 number in, the bits of one out, rounded to nearest even, with the
//                   fast-math flags LLVM has for the operation. Which NaN an operation gives is not specified.
//   straight_block  code without loops from one entry, in a function that has loops. What it reads from the rest of
//                   the function are its `args`, what the rest reads from it the `values` of its exits.

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/BasicAliasAnalysis.h"
#include "llvm/Analysis/CaptureTracking.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/LoopIterator.h"
#include "llvm/Analysis/MemoryBuiltins.h"
#include "llvm/Analysis/MemorySSA.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/Demangle/Demangle.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsX86.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include <atomic>
#include <cstdlib>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <string>
#include <unistd.h>
#include <vector>

using namespace llvm;

namespace {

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

// ---------------------------------------------------------------------------------------------
// Output: one append-only file per process, one JSON value per line, closed by a summary line.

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

  Sink() {
    if (const char *D = std::getenv("PARE_CONTRACT_OUT"))
      Dir = D;
    if (const char *M = std::getenv("PARE_CONTRACT_FUNCTION"))
      FunctionMode = StringRef(M) == "1";
    if (const char *M = std::getenv("PARE_CONTRACT_TEXT"))
      Text = StringRef(M) == "1";
    if (const char *M = std::getenv("PARE_CONTRACT_LOCS"))
      Locs = StringRef(M) == "1";
    if (const char *M = std::getenv("PARE_CONTRACT_CALLS"))
      Calls = StringRef(M) == "1";
    if (const char *M = std::getenv("PARE_CONTRACT_UNDEF"))
      Undef = StringRef(M) == "1";
    if (const char *M = std::getenv("PARE_CONTRACT_FLOAT"))
      Float = StringRef(M) == "1";
    if (const char *M = std::getenv("PARE_CONTRACT_BLOCKS"))
      Blocks = StringRef(M) == "1";
    if (const char *M = std::getenv("PARE_CONTRACT_BLOCKS_MIN"))
      if (StringRef(M).getAsInteger(10, BlockSize))
        BlockSize = MinBlock;
    if (const char *M = std::getenv("PARE_CONTRACT_ACYCLIC"))
      if (StringRef(M).getAsInteger(10, Acyclic))
        Acyclic = 0;
    if (const char *M = std::getenv("PARE_CONTRACT_HOT"); M && enabled()) {
      auto Names = MemoryBuffer::getFile(M, /*IsText=*/true);
      if (!Names) {
        errs() << "pare_contract: cannot read " << M << "\n";
        return;
      }
      SmallVector<StringRef, 0> Lines;
      (*Names)->getBuffer().split(Lines, '\n', -1, /*KeepEmpty=*/false);
      for (StringRef L : Lines)
        Hot.insert(L.trim());
    }
  }
  bool enabled() const { return !Dir.empty(); }
  bool wantsAcyclic(const Function &F) const {
    return FunctionMode || Hot.contains(F.getName()) || (Acyclic && F.getInstructionCount() <= Acyclic);
  }

  void flushLocked() {
    if (Fd < 0) {
      timespec T;
      clock_gettime(CLOCK_REALTIME, &T);
      std::string Path = Dir + "/contracts-" + std::to_string(::getpid()) + "-" +
                         std::to_string(uint64_t(T.tv_sec) * 1000000000u + uint64_t(T.tv_nsec)) + ".jsonl";
      Fd = ::open(Path.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0644);
      if (Fd < 0) {
        if (!WriteFailed)
          errs() << "pare_contract: cannot create " << Path << "\n";
        WriteFailed = true;
      }
    }
    const char *P = Buffer.data();
    size_t Left = Buffer.size();
    while (Fd >= 0 && Left) {
      ssize_t N = ::write(Fd, P, Left);
      if (N <= 0) {
        errs() << "pare_contract: write failed, contracts are incomplete\n";
        WriteFailed = true;
        break;
      }
      P += N;
      Left -= size_t(N);
    }
    Buffer.clear();
  }
  void line(StringRef S) {
    std::lock_guard<std::mutex> G(Lock);
    Buffer.append(S.data(), S.size());
    Buffer.push_back('\n');
    if (Buffer.size() > (1u << 20))
      flushLocked();
  }
  ~Sink() {
    if (!enabled() || !Functions || WriteFailed) // without a summary line, readers refuse the file
      return;
    std::string S;
    raw_string_ostream OS(S);
    json::OStream J(OS);
    J.object([&] {
      J.attribute("schema", "pare.process_summary.v1");
      J.attribute("module", json::fixUTF8(Module));
      J.attribute("functions", int64_t(Functions));
      J.attribute("skipped_available_externally", int64_t(Skipped));
      J.attribute("functions_with_loops", int64_t(WithLoops));
      J.attribute("loops", int64_t(Loops));
      J.attribute("innermost", int64_t(Innermost));
      J.attribute("complete", int64_t(Complete));
      J.attribute("acyclic", int64_t(AcyclicSeen));
      J.attribute("acyclic_complete", int64_t(AcyclicComplete));
      if (Calls) {
        J.attribute("guarded", int64_t(Guarded));
        J.attribute("acyclic_guarded", int64_t(AcyclicGuarded));
        J.attribute("whole", int64_t(Whole)); // functions with loops, as one region
        J.attribute("whole_complete", int64_t(WholeComplete));
        J.attribute("whole_guarded", int64_t(WholeGuarded));
        J.attribute("on_demand", int64_t(OnDemand)); // written only because a caller refers to them
      }
      if (Blocks) {
        J.attribute("straight_blocks", int64_t(BlocksSeen));
        J.attribute("straight_blocks_complete", int64_t(BlocksComplete));
      }
    });
    line(S);
    std::lock_guard<std::mutex> G(Lock);
    flushLocked();
    if (Fd >= 0)
      ::close(Fd);
  }
};

Sink &sink() {
  static Sink S;
  return S;
}

// ---------------------------------------------------------------------------------------------
// Terms: a hash-consed DAG of fixed-width bit-vector operations.

enum Flag : unsigned {
  NUW = 1, NSW = 2, Exact = 4, Disjoint = 8, NNeg = 16, SameSign = 32, InBounds = 64,
  // Fast-math flags. With the first two a NaN or an infinity, as operand or result, makes the result poison. The
  // others allow other results than the exact one.
  NNaN = 128, NInf = 256, NSZ = 512, ARcp = 1024, Contract = 2048, AFn = 4096, Reassoc = 8192,
  Ieee = 16384 // the operands and the result are floating-point numbers. No flag of LLVM, set on each such term
};
constexpr unsigned Poisons = NUW | NSW | Exact | Disjoint | NNeg | SameSign | InBounds | NNaN | NInf;

unsigned fastMath(const Value &V) {
  auto *Op = dyn_cast<FPMathOperator>(&V);
  if (!Op)
    return 0;
  FastMathFlags F = Op->getFastMathFlags();
  return (F.noNaNs() ? NNaN : 0u) | (F.noInfs() ? NInf : 0u) | (F.noSignedZeros() ? NSZ : 0u) | (F.allowReciprocal() ? ARcp : 0u) |
         (F.allowContract() ? Contract : 0u) | (F.approxFunc() ? AFn : 0u) | (F.allowReassoc() ? Reassoc : 0u);
}

struct Node {
  const char *Op;
  unsigned W;
  SmallVector<int, 3> A;
  unsigned Flags = 0;
  int Aux = -1;
  APInt V = APInt(1, 0);
  bool Inv = true; // does not depend on the iteration (no phi, load or counter below it)
};

class Graph {
public:
  std::vector<Node> N;
  DenseMap<size_t, SmallVector<int, 1>> Index;

  const Node &operator[](int I) const { return N[size_t(I)]; }
  bool full() const { return N.size() > MaxNodes; }

  // Forget every node made after the graph had M nodes.
  void rollback(size_t M) {
    for (; N.size() > M; N.pop_back())
      Index[hash(N.back())].pop_back(); // buckets are in creation order
  }

  int cst(const APInt &V) {
    Node X{"const", V.getBitWidth(), {}};
    X.V = V;
    return intern(std::move(X));
  }
  int cst(unsigned W, uint64_t V) { return cst(APInt(W, V, false, true)); }
  int leaf(const char *Op, unsigned W, int Aux, bool Inv) {
    Node X{Op, W, {}};
    X.Aux = Aux;
    X.Inv = Inv;
    return intern(std::move(X));
  }
  bool isConst(int I) const { return StringRef((*this)[I].Op) == "const"; }
  bool isTrue(int I) const { return isConst(I) && (*this)[I].W == 1 && (*this)[I].V.isOne(); }
  bool isFalse(int I) const { return isConst(I) && (*this)[I].W == 1 && (*this)[I].V.isZero(); }

  int mk(const char *Op, unsigned W, ArrayRef<int> A, unsigned Flags = 0, int Aux = -1) {
    if (int F = fold(Op, W, A, Flags); F >= 0)
      return F;
    Node X{Op, W, SmallVector<int, 3>(A.begin(), A.end())};
    X.Flags = Flags;
    X.Aux = Aux;
    for (int I : A)
      X.Inv &= (*this)[I].Inv;
    return intern(std::move(X));
  }

  int tru() { return cst(1, 1); }
  int fls() { return cst(1, 0); }
  int lnot(int A) { return mk("not", 1, {A}); }
  int land(int A, int B) { return mk("and", 1, {A, B}); }
  int ite(int C, int A, int B, unsigned Flags = 0) { return mk("ite", (*this)[A].W, {C, A, B}, Flags); }

  // OR of path conditions. Only sound boolean identities; keeps join guards of diamonds small.
  int lor(SmallVector<int, 4> L) {
    for (bool Changed = true; Changed;) {
      Changed = false;
      for (size_t I = 0; I < L.size() && !Changed; ++I) {
        if (isTrue(L[I]))
          return L[I];
        if (isFalse(L[I]) && L.size() > 1) {
          L.erase(L.begin() + I);
          Changed = true;
          break;
        }
        for (size_t J = I + 1; J < L.size(); ++J)
          if (int M = merge(L[I], L[J]); M >= 0) {
            L[I] = M;
            L.erase(L.begin() + J);
            Changed = true;
            break;
          }
      }
    }
    if (L.empty())
      return fls();
    int R = L[0];
    for (size_t I = 1; I < L.size(); ++I)
      R = mk("or", 1, {R, L[I]});
    return R;
  }

private:
  bool complement(int A, int B) const {
    auto Neg = [&](int X, int Y) { return StringRef((*this)[X].Op) == "not" && (*this)[X].A[0] == Y; };
    return Neg(A, B) || Neg(B, A);
  }
  int merge(int A, int B) {
    if (A == B)
      return A;
    if (complement(A, B))
      return tru();
    auto IsAnd = [&](int X) { return StringRef((*this)[X].Op) == "and"; };
    for (int S = 0; S < 2; ++S, std::swap(A, B)) {
      if (IsAnd(B) && ((*this)[B].A[0] == A || (*this)[B].A[1] == A))
        return A; // absorption
    }
    if (IsAnd(A) && IsAnd(B)) {
      int A0 = (*this)[A].A[0], A1 = (*this)[A].A[1], B0 = (*this)[B].A[0], B1 = (*this)[B].A[1];
      if (A0 == B0 && complement(A1, B1))
        return A0;
      if (A1 == B1 && complement(A0, B0))
        return A1;
    }
    return -1;
  }

  int fold(StringRef Op, unsigned W, ArrayRef<int> A, unsigned Flags) {
    if (Op == "ite") {
      if (isTrue(A[0]))
        return A[1];
      if (isFalse(A[0]))
        return A[2];
      if (A[1] == A[2])
        return A[1];
      if (W == 1) {
        int C = A[0], X = A[1], Y = A[2];
        if (isTrue(X))
          return mk("or", 1, {C, Y});
        if (isFalse(X))
          return mk("and", 1, {lnot(C), Y});
        if (isTrue(Y))
          return mk("or", 1, {lnot(C), X});
        if (isFalse(Y))
          return mk("and", 1, {C, X});
      }
      return -1;
    }
    if (Op == "not") {
      if (isConst(A[0]))
        return cst(~(*this)[A[0]].V);
      return StringRef((*this)[A[0]].Op) == "not" ? (*this)[A[0]].A[0] : -1;
    }
    if (A.size() == 1) {
      if (Op == "trunc" && StringRef((*this)[A[0]].Op) == "zext" && (*this)[(*this)[A[0]].A[0]].W == W)
        return (*this)[A[0]].A[0];
      if (!isConst(A[0]))
        return ((Op == "zext" || Op == "sext" || Op == "trunc") && (*this)[A[0]].W == W) ? A[0] : -1;
      const APInt V = (*this)[A[0]].V;
      if (Op == "zext")
        return cst(V.zext(W));
      if (Op == "sext")
        return cst(V.sext(W));
      if (Op == "trunc")
        return cst(V.trunc(W));
      return Op == "freeze" ? A[0] : -1;
    }
    if (A.size() != 2)
      return -1;
    // Comparisons have one spelling: eq, ult, slt and their negations.
    int P = A[0], Q = A[1];
    if (Op == "ne")
      return lnot(mk("eq", 1, {P, Q}, Flags));
    if (Op == "ugt" || Op == "sgt")
      return mk(Op == "ugt" ? "ult" : "slt", 1, {Q, P}, Flags);
    if (Op == "uge" || Op == "sge")
      return lnot(mk(Op == "uge" ? "ult" : "slt", 1, {P, Q}, Flags));
    if (Op == "ule" || Op == "sle")
      return lnot(mk(Op == "ule" ? "ult" : "slt", 1, {Q, P}, Flags));
    bool C0 = isConst(A[0]), C1 = isConst(A[1]);
    if (C0 && C1) {
      const APInt X = (*this)[A[0]].V, Y = (*this)[A[1]].V;
      auto B = [&](bool R) { return cst(1, R); };
      if (Op == "add" || Op == "gep")
        return cst(X + Y);
      if (Op == "sub")
        return cst(X - Y);
      if (Op == "mul")
        return cst(X * Y);
      if (Op == "and")
        return cst(X & Y);
      if (Op == "or")
        return cst(X | Y);
      if (Op == "xor")
        return cst(X ^ Y);
      if (Op == "shl" && Y.ult(W))
        return cst(X.shl(Y));
      if (Op == "lshr" && Y.ult(W))
        return cst(X.lshr(Y));
      if (Op == "ashr" && Y.ult(W))
        return cst(X.ashr(Y));
      if (Op == "eq")
        return B(X == Y);
      if (Op == "ult")
        return B(X.ult(Y));
      if (Op == "slt")
        return B(X.slt(Y));
      return -1;
    }
    if (Op == "eq" && StringRef((*this)[P].Op) == "ite" && ((*this)[P].A[1] == Q || (*this)[P].A[2] == Q)) {
      int C = (*this)[P].A[0], X = (*this)[P].A[1], Y = (*this)[P].A[2]; // which of two pointers is it
      return X == Q ? ite(C, tru(), mk("eq", 1, {Y, Q})) : ite(C, mk("eq", 1, {X, Q}), tru());
    }
    if (Op == "eq" && C1 && StringRef((*this)[P].Op) == "ite") {
      int C = (*this)[P].A[0], X = (*this)[P].A[1], Y = (*this)[P].A[2];
      if (isConst(X) || isConst(Y)) { // a null check on an Option decides which arm was taken
        int E = mk("eq", 1, {X, Q}), N = mk("eq", 1, {Y, Q});
        return ite(C, E, N);
      }
    }
    if (W == 1 && (Op == "and" || Op == "or" || Op == "xor")) {
      int K = C0 ? A[0] : C1 ? A[1] : -1, O = C0 ? A[1] : A[0];
      if (K >= 0) {
        bool One = (*this)[K].V.isOne();
        if (Op == "and")
          return One ? O : K;
        if (Op == "or")
          return One ? K : O;
        return One ? mk("not", 1, {O}) : O;
      }
      if (A[0] == A[1] && Op != "xor")
        return A[0];
    }
    if (C1 && (*this)[A[1]].V.isZero() && !Flags &&
        (Op == "add" || Op == "sub" || Op == "or" || Op == "xor" || Op == "shl" || Op == "lshr" || Op == "ashr"))
      return A[0];
    if (C1 && (*this)[A[1]].V.isZero() && Op == "gep")
      return A[0];
    return -1;
  }

  static size_t hash(const Node &X) {
    hash_code H = hash_combine(StringRef(X.Op), X.W, X.Flags, X.Aux, hash_combine_range(X.A.begin(), X.A.end()));
    return size_t(StringRef(X.Op) == "const" ? hash_combine(H, hash_value(X.V)) : H);
  }
  int intern(Node X) {
    auto &Bucket = Index[hash(X)];
    for (int I : Bucket) {
      const Node &Y = N[size_t(I)];
      if (StringRef(Y.Op) == X.Op && Y.W == X.W && Y.Flags == X.Flags && Y.Aux == X.Aux && Y.A == X.A &&
          (StringRef(X.Op) != "const" || Y.V == X.V))
        return I;
    }
    N.push_back(std::move(X));
    Bucket.push_back(int(N.size()) - 1);
    return int(N.size()) - 1;
  }
};

// ---------------------------------------------------------------------------------------------
// Target features as the code generator resolves them, implied features included.

struct TargetInfo {
  std::string Cpu, Attr;
  std::vector<std::string> Enabled;
};

const TargetInfo &targetInfo(const Function &F) {
  static std::mutex Lock;
  static StringMap<TargetInfo> Cache;
  std::string Cpu = F.getFnAttribute("target-cpu").getValueAsString().str();
  std::string Attr = F.getFnAttribute("target-features").getValueAsString().str();
  const Triple &T = F.getParent()->getTargetTriple();
  std::lock_guard<std::mutex> G(Lock);
  auto [It, New] = Cache.try_emplace(T.str() + "|" + Cpu + "|" + Attr);
  if (New) {
    It->second.Cpu = Cpu;
    It->second.Attr = Attr;
    std::string Err;
    if (const Target *Tgt = TargetRegistry::lookupTarget(T, Err)) {
      std::unique_ptr<MCSubtargetInfo> STI(Tgt->createMCSubtargetInfo(T, Cpu, Attr));
      if (STI)
        for (const SubtargetFeatureKV *KV : STI->getEnabledProcessorFeatures())
          It->second.Enabled.push_back(KV->key());
    }
  }
  return It->second;
}

// ---------------------------------------------------------------------------------------------
// Constant globals: raw bytes straight from the initializer.

struct GlobalInfo {
  const GlobalValue *G;
  bool Variable = false, Constant = false, Interposable = false, Definitive = false, ExternInit = false;
  bool ThreadLocal = false, Immutable = false, HasBytes = false;
  uint64_t Size = 0;
  std::string Bytes;
};

// Returns false for undef, poison, padding we do not know, and relocated pointers.
bool constantBytes(const Constant *C, const DataLayout &DL, std::string &Out, uint64_t At, uint64_t End) {
  Type *T = C->getType();
  uint64_t Size = DL.getTypeStoreSize(T).getFixedValue();
  if (At + Size > End)
    return false;
  if (C->isNullValue()) {
    std::fill_n(Out.begin() + At, Size, '\0');
    return true;
  }
  auto PutInt = [&](const APInt &V) {
    if (V.getBitWidth() % 8)
      return false;
    for (uint64_t I = 0; I < Size; ++I)
      Out[At + I] = char(V.extractBitsAsZExtValue(8, unsigned(I * 8)));
    return true;
  };
  if (auto *CI = dyn_cast<ConstantInt>(C); CI && T->isIntegerTy())
    return PutInt(CI->getValue());
  if (auto *CF = dyn_cast<ConstantFP>(C); CF && T->isFloatingPointTy() && Size * 8 == T->getPrimitiveSizeInBits())
    return PutInt(CF->getValueAPF().bitcastToAPInt());
  if (auto *CD = dyn_cast<ConstantDataSequential>(C)) {
    uint64_t Step = DL.getTypeAllocSize(CD->getElementType()).getFixedValue();
    for (unsigned I = 0, E = CD->getNumElements(); I != E; ++I)
      if (!constantBytes(CD->getElementAsConstant(I), DL, Out, At + I * Step, End))
        return false;
    return true;
  }
  if (auto *CA = dyn_cast<ConstantArray>(C)) {
    uint64_t Step = DL.getTypeAllocSize(CA->getType()->getElementType()).getFixedValue();
    for (unsigned I = 0, E = CA->getNumOperands(); I != E; ++I)
      if (!constantBytes(CA->getOperand(I), DL, Out, At + I * Step, End))
        return false;
    return true;
  }
  if (auto *CS = dyn_cast<ConstantStruct>(C)) {
    const StructLayout *SL = DL.getStructLayout(CS->getType());
    uint64_t Covered = 0;
    for (unsigned I = 0, E = CS->getNumOperands(); I != E; ++I) {
      uint64_t Off = SL->getElementOffset(I).getFixedValue();
      if (Off != Covered) // padding has no defined value
        return false;
      if (!constantBytes(CS->getOperand(I), DL, Out, At + Off, End))
        return false;
      Covered = Off + DL.getTypeStoreSize(CS->getOperand(I)->getType()).getFixedValue();
    }
    return Covered == SL->getSizeInBytes().getFixedValue();
  }
  return false;
}

// ---------------------------------------------------------------------------------------------
// Which instructions cannot be modelled, decided from opcodes, types and Intrinsic::ID only.

struct Reason {
  const char *Code = nullptr;
  std::string Detail;
};

// half, float or double. The formats of other processors and x87 numbers are not described.
bool ieee(const Type *T) { return T->isHalfTy() || T->isFloatTy() || T->isDoubleTy(); }

// A fixed-width vector that is spread into its lanes. Scalable vectors, pointer lanes and anything wider than
// MaxLaneBits stay "vectorish" and are declined.
bool laneable(const Type *T) {
  auto *V = dyn_cast<FixedVectorType>(T);
  if (!V || !(V->getElementType()->isIntegerTy() || ieee(V->getElementType())))
    return false;
  return uint64_t(V->getNumElements()) * V->getElementType()->getPrimitiveSizeInBits().getFixedValue() <= MaxLaneBits;
}
bool vectorish(const Type *T) { return T->isVectorTy() && !laneable(T); }
bool tooWideForMemory(const Type *T) { return laneable(T) && T->getPrimitiveSizeInBits().getFixedValue() > MaxBits; }

// The operator that stands for a floating-point intrinsic with one exact result (up to the choice of a NaN, and of
// a zero where LLVM leaves that open), or null. log, exp, sin and pow have none: LLVM does not say how good they are.
const char *ieeeIntrinsic(Intrinsic::ID ID) {
  switch (ID) {
  case Intrinsic::fma: return "fma";
  case Intrinsic::fmuladd: return "fmuladd"; // rounded once or twice, as the code generator likes
  case Intrinsic::fabs: return "fabs";
  case Intrinsic::copysign: return "copysign";
  case Intrinsic::sqrt: return "sqrt";
  case Intrinsic::minnum: return "minnum";
  case Intrinsic::maxnum: return "maxnum";
  case Intrinsic::minimum: return "minimum";
  case Intrinsic::maximum: return "maximum";
  case Intrinsic::minimumnum: return "minimumnum";
  case Intrinsic::maximumnum: return "maximumnum";
  case Intrinsic::floor: return "ffloor";
  case Intrinsic::ceil: return "fceil";
  case Intrinsic::trunc: return "ftrunc";
  case Intrinsic::round: return "fround"; // half away from zero
  case Intrinsic::roundeven:
  case Intrinsic::rint:      // these two follow the rounding mode, which is to nearest even in all code that is
  case Intrinsic::nearbyint: // not marked strictfp. They differ in the exceptions they raise, which nobody can see.
    return "froundeven";
  case Intrinsic::fptosi_sat: return "fptosi_sat";
  case Intrinsic::fptoui_sat: return "fptoui_sat";
  case Intrinsic::vector_reduce_fadd: return "fadd";
  case Intrinsic::vector_reduce_fmul: return "fmul";
  case Intrinsic::vector_reduce_fmin: return "minnum";
  case Intrinsic::vector_reduce_fmax: return "maxnum";
  case Intrinsic::vector_reduce_fminimum: return "minimum";
  case Intrinsic::vector_reduce_fmaximum: return "maximum";
  case Intrinsic::x86_sse_max_ps:
  case Intrinsic::x86_sse2_max_pd:
  case Intrinsic::x86_avx_max_ps_256:
  case Intrinsic::x86_avx_max_pd_256: return "max"; // these are no operators of the contract but a comparison
  case Intrinsic::x86_sse_min_ps:                   // and a choice, see evalIeee
  case Intrinsic::x86_sse2_min_pd:
  case Intrinsic::x86_avx_min_ps_256:
  case Intrinsic::x86_avx_min_pd_256: return "min";
  default: return nullptr;
  }
}

// The operator of a floating-point instruction, or null.
const char *ieeeOpcode(unsigned Opcode) {
  switch (Opcode) {
  case Instruction::FNeg: return "fneg";
  case Instruction::FAdd: return "fadd";
  case Instruction::FSub: return "fsub";
  case Instruction::FMul: return "fmul";
  case Instruction::FDiv: return "fdiv";
  case Instruction::FRem: return "frem";
  case Instruction::FCmp: return "fcmp";
  case Instruction::FPToUI: return "fptoui";
  case Instruction::FPToSI: return "fptosi";
  case Instruction::UIToFP: return "uitofp";
  case Instruction::SIToFP: return "sitofp";
  case Instruction::FPTrunc: return "fptrunc";
  case Instruction::FPExt: return "fpext";
  default: return nullptr;
  }
}

// May the floating-point arithmetic of I be written as terms? Only between types that are described, and only where
// the processor is in the state LLVM assumes by default: rounding to nearest even, subnormal numbers as they are.
bool plainIeee(const Instruction &I) {
  if (!sink().Float)
    return false;
  const Function &F = *I.getFunction();
  auto Fits = [&](const Type *T) {
    if (T->isVectorTy() ? !laneable(T) : !(T->isIntegerTy() || ieee(T)))
      return false;
    const Type *E = T->getScalarType();
    return !ieee(E) || F.getDenormalMode(E->getFltSemantics()) == DenormalMode::getIEEE();
  };
  if (F.hasFnAttribute(Attribute::StrictFP) || !Fits(I.getType()))
    return false;
  auto *C = dyn_cast<CallBase>(&I);
  return all_of(C ? C->args() : I.operands(), [&](const Use &U) { return Fits(U->getType()); });
}

// Operations on whole vectors that are written out lane by lane, in the operators every reader knows. One entry here
// needs one in evalVector.
bool vectorIntrinsic(Intrinsic::ID ID) {
  switch (ID) {
  case Intrinsic::vector_reduce_add:
  case Intrinsic::vector_reduce_mul:
  case Intrinsic::vector_reduce_and:
  case Intrinsic::vector_reduce_or:
  case Intrinsic::vector_reduce_xor:
  case Intrinsic::vector_reduce_smax:
  case Intrinsic::vector_reduce_smin:
  case Intrinsic::vector_reduce_umax:
  case Intrinsic::vector_reduce_umin:
  case Intrinsic::x86_sse2_pmovmskb_128:
  case Intrinsic::x86_avx2_pmovmskb:
  case Intrinsic::x86_sse_movmsk_ps:
  case Intrinsic::x86_sse2_movmsk_pd:
  case Intrinsic::x86_avx_movmsk_ps_256:
  case Intrinsic::x86_avx_movmsk_pd_256:
  case Intrinsic::x86_ssse3_pshuf_b_128:
  case Intrinsic::x86_avx2_pshuf_b:
  case Intrinsic::x86_avx2_permd:
  case Intrinsic::x86_avx2_permps:
  case Intrinsic::x86_avx_vpermilvar_ps:
  case Intrinsic::x86_avx_vpermilvar_ps_256:
  case Intrinsic::x86_avx_vpermilvar_pd:
  case Intrinsic::x86_avx_vpermilvar_pd_256:
  case Intrinsic::x86_sse41_pblendvb:
  case Intrinsic::x86_avx2_pblendvb:
  case Intrinsic::x86_sse41_blendvps:
  case Intrinsic::x86_sse41_blendvpd:
  case Intrinsic::x86_avx_blendv_ps_256:
  case Intrinsic::x86_avx_blendv_pd_256:
  case Intrinsic::x86_pclmulqdq:
  case Intrinsic::x86_pclmulqdq_256:
  case Intrinsic::x86_sse2_psad_bw:
  case Intrinsic::x86_avx2_psad_bw:
  case Intrinsic::x86_ssse3_pmadd_ub_sw_128:
  case Intrinsic::x86_avx2_pmadd_ub_sw:
  case Intrinsic::x86_sse2_pmadd_wd:
  case Intrinsic::x86_avx2_pmadd_wd:
  case Intrinsic::x86_sse2_pmulh_w:
  case Intrinsic::x86_avx2_pmulh_w:
  case Intrinsic::x86_sse2_pmulhu_w:
  case Intrinsic::x86_avx2_pmulhu_w:
  case Intrinsic::x86_ssse3_pmul_hr_sw_128:
  case Intrinsic::x86_avx2_pmul_hr_sw:
  case Intrinsic::x86_sse2_pavg_b:
  case Intrinsic::x86_sse2_pavg_w:
  case Intrinsic::x86_avx2_pavg_b:
  case Intrinsic::x86_avx2_pavg_w:
  case Intrinsic::x86_sse2_packsswb_128:
  case Intrinsic::x86_sse2_packssdw_128:
  case Intrinsic::x86_avx2_packsswb:
  case Intrinsic::x86_avx2_packssdw:
  case Intrinsic::x86_sse2_packuswb_128:
  case Intrinsic::x86_sse41_packusdw:
  case Intrinsic::x86_avx2_packuswb:
  case Intrinsic::x86_avx2_packusdw:
  case Intrinsic::x86_ssse3_psign_b_128:
  case Intrinsic::x86_ssse3_psign_w_128:
  case Intrinsic::x86_ssse3_psign_d_128:
  case Intrinsic::x86_avx2_psign_b:
  case Intrinsic::x86_avx2_psign_w:
  case Intrinsic::x86_avx2_psign_d:
  case Intrinsic::x86_sse2_pslli_w:
  case Intrinsic::x86_sse2_pslli_d:
  case Intrinsic::x86_sse2_pslli_q:
  case Intrinsic::x86_avx2_pslli_w:
  case Intrinsic::x86_avx2_pslli_d:
  case Intrinsic::x86_avx2_pslli_q:
  case Intrinsic::x86_sse2_psrli_w:
  case Intrinsic::x86_sse2_psrli_d:
  case Intrinsic::x86_sse2_psrli_q:
  case Intrinsic::x86_avx2_psrli_w:
  case Intrinsic::x86_avx2_psrli_d:
  case Intrinsic::x86_avx2_psrli_q:
  case Intrinsic::x86_sse2_psrai_w:
  case Intrinsic::x86_sse2_psrai_d:
  case Intrinsic::x86_avx2_psrai_w:
  case Intrinsic::x86_avx2_psrai_d:
  case Intrinsic::x86_sse2_psll_w:
  case Intrinsic::x86_sse2_psll_d:
  case Intrinsic::x86_sse2_psll_q:
  case Intrinsic::x86_avx2_psll_w:
  case Intrinsic::x86_avx2_psll_d:
  case Intrinsic::x86_avx2_psll_q:
  case Intrinsic::x86_sse2_psrl_w:
  case Intrinsic::x86_sse2_psrl_d:
  case Intrinsic::x86_sse2_psrl_q:
  case Intrinsic::x86_avx2_psrl_w:
  case Intrinsic::x86_avx2_psrl_d:
  case Intrinsic::x86_avx2_psrl_q:
  case Intrinsic::x86_sse2_psra_w:
  case Intrinsic::x86_sse2_psra_d:
  case Intrinsic::x86_avx2_psra_w:
  case Intrinsic::x86_avx2_psra_d:
  case Intrinsic::x86_avx2_psllv_d:
  case Intrinsic::x86_avx2_psllv_d_256:
  case Intrinsic::x86_avx2_psllv_q:
  case Intrinsic::x86_avx2_psllv_q_256:
  case Intrinsic::x86_avx2_psrlv_d:
  case Intrinsic::x86_avx2_psrlv_d_256:
  case Intrinsic::x86_avx2_psrlv_q:
  case Intrinsic::x86_avx2_psrlv_q_256:
  case Intrinsic::x86_avx2_psrav_d:
  case Intrinsic::x86_avx2_psrav_d_256:
  case Intrinsic::x86_sse41_ptestz:
  case Intrinsic::x86_sse41_ptestc:
  case Intrinsic::x86_sse41_ptestnzc:
  case Intrinsic::x86_avx_ptestz_256:
  case Intrinsic::x86_avx_ptestc_256:
  case Intrinsic::x86_avx_ptestnzc_256:
    return true;
  default:
    return false;
  }
}
// The unaligned loads that _mm_lddqu_si128 and _mm256_lddqu_si256 turn into. Loads like any other.
bool vectorLoad(Intrinsic::ID ID) { return ID == Intrinsic::x86_sse3_ldu_dq || ID == Intrinsic::x86_avx_ldu_dq_256; }

// bcmp, memcmp and memchr of the C library. The name alone proves nothing: the module must only
// declare the function, with the right type, and the call must not be marked nobuiltin.
std::optional<LibFunc> memoryLibcall(const CallBase &C, const TargetLibraryInfo &TLI) {
  LibFunc LF;
  const Function *Callee = C.getCalledFunction();
  if (!Callee || !isa<CallInst>(C) || !Callee->isDeclaration() || !Callee->hasExternalLinkage() || C.isNoBuiltin() ||
      C.hasOperandBundles() || C.getCallingConv() != Callee->getCallingConv() ||
      C.getFunctionType() != Callee->getFunctionType() || !TLI.getLibFunc(C, LF) || !TLI.has(LF))
    return std::nullopt;
  if (LF == LibFunc_bcmp || LF == LibFunc_memcmp || LF == LibFunc_memchr)
    return LF;
  return std::nullopt;
}

// llvm.is.constant of a number that is already there. LLVM decides by the same test (LowerConstantIntrinsics), and a number
// stays one until then.
bool manifest(const CallBase &C) {
  auto *K = dyn_cast<Constant>(C.getArgOperand(0));
  return K && K->isManifestConstant();
}

Reason classifyCall(const CallBase &C, const TargetLibraryInfo &TLI) {
  if (C.isInlineAsm())
    return {"inline_asm", ""};
  const Function *Callee = C.getCalledFunction();
  if (!isa<CallInst>(C))
    return {"unsupported_call", (Twine("invoke ") + (Callee ? Callee->getName() : "<indirect>")).str()};
  if (!Callee)
    return {"unsupported_call", "<indirect>"};
  // getIntrinsicID() is NotIntrinsic for any ordinary function, whatever its name contains.
  Intrinsic::ID ID = Callee->getIntrinsicID();
  switch (ID) {
  case Intrinsic::not_intrinsic:
    if (memoryLibcall(C, TLI))
      return {};
    return {"unsupported_call", Callee->getName().str()};
  case Intrinsic::assume:
  case Intrinsic::lifetime_start:
  case Intrinsic::lifetime_end:
  case Intrinsic::experimental_noalias_scope_decl:
  case Intrinsic::dbg_declare:
  case Intrinsic::dbg_value:
  case Intrinsic::dbg_label:
  case Intrinsic::dbg_assign:
  case Intrinsic::donothing:
  case Intrinsic::prefetch:
  case Intrinsic::var_annotation:
    return {};
  case Intrinsic::umin:
  case Intrinsic::umax:
  case Intrinsic::smin:
  case Intrinsic::smax:
  case Intrinsic::abs:
  case Intrinsic::ctpop:
  case Intrinsic::ctlz:
  case Intrinsic::cttz:
  case Intrinsic::bswap:
  case Intrinsic::bitreverse:
  case Intrinsic::fshl:
  case Intrinsic::fshr:
  case Intrinsic::uadd_sat:
  case Intrinsic::usub_sat:
  case Intrinsic::sadd_sat:
  case Intrinsic::ssub_sat:
  case Intrinsic::ushl_sat:
  case Intrinsic::sshl_sat:
  case Intrinsic::uadd_with_overflow:
  case Intrinsic::usub_with_overflow:
  case Intrinsic::umul_with_overflow:
  case Intrinsic::sadd_with_overflow:
  case Intrinsic::ssub_with_overflow:
  case Intrinsic::smul_with_overflow:
  case Intrinsic::ucmp:
  case Intrinsic::scmp:
  case Intrinsic::expect:
  case Intrinsic::expect_with_probability:
  case Intrinsic::annotation:
    if (vectorish(C.getArgOperand(0)->getType()))
      return {"vector_op", Callee->getName().str()};
    return {};
  case Intrinsic::is_constant: // see evalCall: the answer is known, or an open bit
    if (manifest(C) || sink().Undef)
      return {};
    return {"unsupported_call", Callee->getName().str()};
  case Intrinsic::ptr_annotation:
  case Intrinsic::launder_invariant_group:
  case Intrinsic::strip_invariant_group:
    if (vectorish(C.getType()))
      return {"vector_op", Callee->getName().str()};
    return {};
  case Intrinsic::x86_sse42_crc32_32_8:
  case Intrinsic::x86_sse42_crc32_32_16:
  case Intrinsic::x86_sse42_crc32_32_32:
  case Intrinsic::x86_sse42_crc32_64_64:
  case Intrinsic::x86_addcarry_32:
  case Intrinsic::x86_addcarry_64:
  case Intrinsic::x86_subborrow_32:
  case Intrinsic::x86_subborrow_64:
    return {};
  case Intrinsic::memcpy:
  case Intrinsic::memcpy_inline:
  case Intrinsic::memmove:
  case Intrinsic::memset:
  case Intrinsic::memset_inline:
    if (cast<MemIntrinsic>(C).isVolatile())
      return {"volatile_mem", Callee->getName().str()};
    if (cast<MemIntrinsic>(C).getDestAddressSpace() ||
        (isa<MemTransferInst>(C) && cast<MemTransferInst>(C).getSourceAddressSpace()))
      return {"address_space", Callee->getName().str()};
    return {};
  default:
    break;
  }
  if (vectorIntrinsic(ID) && !vectorish(C.getType()) && none_of(C.args(), [](const Use &A) { return vectorish(A->getType()); }))
    return {};
  if (vectorLoad(ID) && C.getArgOperand(0)->getType()->getPointerAddressSpace() == 0)
    return {};
  if (ieeeIntrinsic(ID) && plainIeee(C))
    return {};
  for (const Value *A : C.args())
    if (A->getType()->isVectorTy())
      return {"vector_op", Callee->getName().str()};
  if (C.getType()->isVectorTy())
    return {"vector_op", Callee->getName().str()};
  if (C.getType()->isFPOrFPVectorTy())
    return {"float_op", Callee->getName().str()};
  return {"unsupported_call", Callee->getName().str()};
}

Reason classify(const Instruction &I, const TargetLibraryInfo &TLI) {
  switch (I.getOpcode()) {
  case Instruction::Fence:
  case Instruction::AtomicCmpXchg:
  case Instruction::AtomicRMW:
    return {"atomic_mem", I.getOpcodeName()};
  case Instruction::Invoke:
  case Instruction::CallBr:
  case Instruction::Call:
    return classifyCall(cast<CallBase>(I), TLI);
  case Instruction::IndirectBr:
    return {"indirect_branch", ""};
  case Instruction::LandingPad:
  case Instruction::CatchPad:
  case Instruction::CleanupPad:
  case Instruction::CatchSwitch:
  case Instruction::CatchRet:
  case Instruction::CleanupRet:
  case Instruction::Resume:
    return {"eh_pad", I.getOpcodeName()};
  case Instruction::Alloca:
    return {"alloca_in_loop", ""};
  case Instruction::VAArg:
    return {"unsupported_op", I.getOpcodeName()};
  case Instruction::ExtractElement:
    if (!isa<ConstantInt>(I.getOperand(1)) && tooWideForMemory(I.getOperand(0)->getType()))
      return {"vector_op", "extractelement with a variable index"};
    break;
  case Instruction::GetElementPtr:
  case Instruction::PtrToInt:
  case Instruction::PtrToAddr:
  case Instruction::IntToPtr:
    if (I.getType()->isVectorTy() || I.getOperand(0)->getType()->isVectorTy())
      return {"vector_op", I.getOpcodeName()};
    break;
  case Instruction::FNeg:
  case Instruction::FAdd:
  case Instruction::FSub:
  case Instruction::FMul:
  case Instruction::FDiv:
  case Instruction::FRem:
  case Instruction::FCmp:
  case Instruction::FPToUI:
  case Instruction::FPToSI:
  case Instruction::UIToFP:
  case Instruction::SIToFP:
  case Instruction::FPTrunc:
  case Instruction::FPExt:
    if (plainIeee(I))
      return {};
    if (I.getOperand(0)->getType()->isVectorTy())
      return {"vector_op", I.getOpcodeName()};
    return {"float_op", I.getOpcodeName()};
  case Instruction::Load:
    if (cast<LoadInst>(I).isAtomic())
      return {"atomic_mem", "load"};
    if (cast<LoadInst>(I).isVolatile())
      return {"volatile_mem", "load"};
    if (tooWideForMemory(I.getType()))
      return {"vector_op", "load"};
    break;
  case Instruction::Store:
    if (cast<StoreInst>(I).isAtomic())
      return {"atomic_mem", "store"};
    if (cast<StoreInst>(I).isVolatile())
      return {"volatile_mem", "store"};
    if (tooWideForMemory(I.getOperand(0)->getType()))
      return {"vector_op", "store"};
    break;
  default:
    break;
  }
  if (vectorish(I.getType()))
    return {"vector_op", I.getOpcodeName()};
  for (const Value *O : I.operands())
    if (vectorish(O->getType()))
      return {"vector_op", I.getOpcodeName()};
  return {};
}

// ---------------------------------------------------------------------------------------------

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
  std::string Id, Line, Why;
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

// Blocks from which the function cannot return: every path ends in a panic, an abort or an unwind.
void findCold(const Function &F, SmallPtrSetImpl<const BasicBlock *> &Cold) {
  for (bool Changed = true; Changed;) {
    Changed = false;
    for (const BasicBlock *B : post_order(&F)) {
      const Instruction *T = B->getTerminator();
      if (!Cold.contains(B) && (isa<UnreachableInst, ResumeInst>(T) ||
                                (!succ_empty(B) && all_of(successors(B), [&](const BasicBlock *S) { return Cold.contains(S); })))) {
        Cold.insert(B);
        Changed = true;
      }
    }
  }
}

// A call to an ordinary function: not an intrinsic, assembly or a library function with a known meaning.
bool ordinary(const CallBase &C, const TargetLibraryInfo &TLI) {
  if (!isa<CallInst, InvokeInst>(C) || C.isInlineAsm())
    return false;
  const Function *Callee = C.getCalledFunction();
  return !Callee || (!Callee->isIntrinsic() && !memoryLibcall(C, TLI));
}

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

// The functions of a module that have a body, callees before callers, and what is known about each.
class CallGraphInfo {
public:
  std::vector<Callee *> Order;
  std::vector<std::pair<Function *, unsigned>> Touched; // analysed for a caller, and what was cached before
  bool AtOnce = false;                                  // no function changes while this is in use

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

  // F may have changed since it was last looked at. What was written about it stays true, since passes keep
  // the behaviour, but nothing that points into its old body may be used again.
  void refresh(const Function *F) {
    Callee *Old = of(F);
    if (!Old || (Old->Small == Callee::Open && Old->Step == Callee::Open && Old->Loops.empty()))
      return;
    auto New = std::make_unique<Callee>();
    New->Fn = F;
    New->Scc = Old->Scc;
    New->Version = Old->Version + (Old->Line.empty() && !Old->Emitted ? 0 : 1);
    New->Id = (F->getName() + "#fn").str() + (New->Version ? "." + std::to_string(New->Version) : "");
    Of[F] = New.get();
    All.push_back(std::move(New));
  }

  // Is the body that this call runs known, and the call nothing but a jump there and back? Sets X if so.
  Reason judge(const CallBase &C, const TargetLibraryInfo &TLI, Callee *&X) const {
    X = nullptr;
    const Function *H = C.getCalledFunction();
    if (!H) {
      if (isa<Function>(C.getCalledOperand()->stripPointerCasts()))
        return {"unsupported_call", "called with another type"};
      return {"indirect_call", "<indirect>"};
    }
    std::string Name = H->getName().str();
    // Weak definitions may be replaced by any other, and of an ODR definition the linker may keep a copy
    // that was optimized differently. Neither body says what the call does.
    if (!H->hasExactDefinition() || H->hasFnAttribute(Attribute::NoIPA))
      return {"external_call", Name};
    // LLVM gives a call to `memcmp` the meaning of the C library, whatever the module defines under that
    // name. Then neither reading of it is safe.
    if (LibFunc LF; TLI.getLibFunc(C, LF))
      return {"unsupported_call", Name + ": the name of a library function"};
    bool Plain = !C.hasOperandBundles() && C.getCallingConv() == H->getCallingConv() && C.getFunctionType() == H->getFunctionType() &&
                 !H->isVarArg() && !H->hasFnAttribute(Attribute::Naked) && !H->hasFnAttribute(Attribute::ReturnsTwice) &&
                 !H->hasFnAttribute(Attribute::PresplitCoroutine);
    for (unsigned I = 0; I < C.arg_size(); ++I)
      for (auto Kind : {Attribute::ByVal, Attribute::ByRef, Attribute::InAlloca, Attribute::Preallocated, Attribute::Nest, Attribute::SwiftError})
        Plain &= !C.paramHasAttr(I, Kind) && !(I < H->arg_size() && H->hasParamAttribute(I, Kind));
    if (!Plain)
      return {"unsupported_call", Name + ": calling convention"};
    X = of(H);
    if (Callee *From = of(C.getFunction()); !X || !From || X->Scc == From->Scc) {
      X = nullptr;
      return {"recursive_call", Name};
    }
    return {};
  }

  // Can the body stand in place of the call?
  bool small(Callee &X) {
    if (X.Small != Callee::Open)
      return X.Small == Callee::Yes;
    X.Small = Callee::No;
    const Function &H = *X.Fn;
    if (H.getInstructionCount() > MaxInline)
      return false;
    const TargetLibraryInfo &TLI = FAM.getResult<TargetLibraryAnalysis>(const_cast<Function &>(H));
    ReversePostOrderTraversal<const Function *> Rpo(&H);
    X.Order.assign(Rpo.begin(), Rpo.end());
    for (const BasicBlock *B : X.Order) {
      X.Reached.insert(B);
      if (any_of(successors(B), [&](const BasicBlock *S) { return X.Reached.contains(S); }))
        return false; // an edge back: some cycle
    }
    findCold(H, X.Cold);
    if (X.Cold.contains(&H.getEntryBlock()))
      return false;
    SmallPtrSet<const Callee *, 4> Stacks;
    for (const BasicBlock *B : X.Order) {
      if (X.Cold.contains(B)) {
        X.Panics = true;
        continue;
      }
      for (const Instruction &I : *B) {
        ++X.Own;
        if (auto *A = dyn_cast<AllocaInst>(&I)) {
          if (!A->isStaticAlloca())
            return false;
          X.Allocas = true;
          continue;
        }
        if (auto *C = dyn_cast<CallBase>(&I); C && ordinary(*C, TLI)) {
          Callee *Y;
          if (judge(*C, TLI, Y).Code)
            return false;
          bool Never;
          if (small(*Y)) {
            if (Y->Allocas && !Stacks.insert(Y).second)
              return false; // one stack slot cannot be two
            X.Weight += Y->Weight;
            X.Allocas |= Y->Allocas;
            Never = Y->Panics;
          } else if (step(*Y)) {
            Never = Y->CanPanic;
          } else {
            return false;
          }
          X.Panics |= Never;
          if (auto *Inv = dyn_cast<InvokeInst>(C); Inv && Never && !X.Cold.contains(Inv->getUnwindDest()))
            return false;
          continue;
        }
        if (classify(I, TLI).Code)
          return false;
      }
    }
    X.Weight += X.Own;
    if (X.Weight > MaxInline)
      return false;
    X.Small = Callee::Yes;
    return true;
  }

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

  // Tarjan's strongly connected components of the direct calls, without recursion. They come out callees
  // first. Linear in functions and calls.
  void components() {
    struct Visit {
      Callee *X;
      std::vector<Callee *> To;
      size_t Next = 0;
    };
    auto Targets = [&](Callee *X) {
      std::vector<Callee *> To;
      for (const BasicBlock &B : *X->Fn)
        for (const Instruction &I : B)
          if (auto *C = dyn_cast<CallBase>(&I))
            if (const Function *H = C->getCalledFunction())
              if (Callee *Y = Of.lookup(H))
                To.push_back(Y);
      return To;
    };
    DenseMap<const Callee *, unsigned> Index, Low;
    DenseSet<const Callee *> Open;
    std::vector<Callee *> Stack;
    std::vector<Visit> Work;
    unsigned Counter = 0;
    int Sccs = 0;
    auto Enter = [&](Callee *X) {
      Index[X] = Low[X] = Counter++;
      Stack.push_back(X);
      Open.insert(X);
      Work.push_back({X, Targets(X)});
    };
    for (auto &Root : All) {
      if (Index.count(Root.get()))
        continue;
      Enter(Root.get());
      while (!Work.empty()) {
        Visit &V = Work.back();
        if (V.Next < V.To.size()) {
          Callee *Y = V.To[V.Next++];
          if (!Index.count(Y))
            Enter(Y); // V is not valid any more
          else if (Open.contains(Y))
            Low[V.X] = std::min(Low[V.X], Index[Y]);
          continue;
        }
        Callee *X = V.X;
        Work.pop_back();
        if (!Work.empty())
          Low[Work.back().X] = std::min(Low[Work.back().X], Low[X]);
        if (Low[X] != Index[X])
          continue;
        for (Callee *Y = nullptr; Y != X;) {
          Y = Stack.back();
          Stack.pop_back();
          Open.erase(Y);
          Y->Scc = Sccs;
          Order.push_back(Y);
        }
        ++Sccs;
      }
    }
  }
};

class Extractor {
public:
  Extractor(Function &F, Loop *L, FunctionAnalysisManager &AM, LoopInfo &LI, const ChildMap &Children, CallGraphInfo *Ctx = nullptr)
      : F(F), L(L), AM(AM), LI(LI), Children(Children), DL(F.getDataLayout()),
        TLI(AM.getResult<TargetLibraryAnalysis>(F)), Ctx(Ctx) {}

  Function &F;
  Loop *L; // null for a whole function
  const Segment *Seg = nullptr; // if set, L is null and only this part of the function is the region
  FunctionAnalysisManager &AM;
  LoopInfo &LI;
  const ChildMap &Children;
  const DataLayout &DL;
  const TargetLibraryInfo &TLI;
  CallGraphInfo *Ctx; // null: every call is one too many
  ScalarEvolution *SE = nullptr;

  Graph G;
  Env Body{true}, Outer{false};
  DenseMap<const Instruction *, int> InstId;
  DenseMap<const BasicBlock *, int> BlockId;
  std::vector<const Instruction *> Insts;
  std::vector<const char *> Role;
  std::vector<Nodes> RoleNodes;
  std::vector<std::pair<int, Reason>> Unaccounted;
  std::vector<Effect> Effects;
  std::vector<ExitEdge> Exits;
  std::vector<Phi> Phis;
  std::vector<LiveIn> LiveIns;
  std::vector<GlobalInfo> Globals;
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
  SmallPtrSet<const BasicBlock *, 8> Cold; // blocks that can only end in a panic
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

  // The instruction of F that stands for I: I itself, or the call that led to it.
  const Instruction *site(const Instruction *I) const {
    for (const Frame *Fr = Cur; Fr; Fr = Fr->Up)
      I = Fr->Call;
    return I;
  }
  const SmallPtrSetImpl<const BasicBlock *> &cold() const { return Cur ? Cur->X->Cold : Cold; }
  bool reached(const BasicBlock *B) const { return Cur ? Cur->X->Reached.contains(B) : L || Reached.contains(B); }
  const TargetLibraryInfo &tli() const {
    return Cur ? AM.getResult<TargetLibraryAnalysis>(const_cast<Function &>(*Cur->X->Fn)) : TLI;
  }
  // Defined in an inlined function?
  bool foreign(const Value *V) const {
    if (auto *I = dyn_cast<Instruction>(V))
      return I->getFunction() != &F;
    if (auto *A = dyn_cast<Argument>(V))
      return A->getParent() != &F;
    return false;
  }
  // Through arguments of inlined functions back to what was passed.
  const Value *outward(const Value *V) const {
    for (auto It = Actual.find(V); It != Actual.end(); It = Actual.find(V))
      V = It->second;
    return V;
  }
  const Value *under(const Value *Ptr) const {
    while (Seg) { // what comes from outside is an input, whatever it was made from
      auto *I = dyn_cast<Instruction>(Ptr);
      if (I && !foreign(I) && !inside(I))
        return Ptr;
      const Value *Up = getUnderlyingObject(Ptr, 1);
      Up = Up == Ptr ? outward(Ptr) : Up;
      if (Up == Ptr)
        return Ptr;
      Ptr = Up;
    }
    for (;;) {
      const Value *Obj = getUnderlyingObject(Ptr, 0);
      Ptr = outward(Obj);
      if (Ptr == Obj)
        return Obj;
    }
  }
  // The object Ptr points into, if that is one value of F for the whole region (or a stack slot of an
  // inlined function, which runs once then). Null if not.
  const Value *stable(const Value *Ptr) const {
    const Value *Obj = under(Ptr);
    if (foreign(Obj))
      return isa<AllocaInst>(Obj) ? Obj : nullptr;
    if (!varies(Obj))
      return Obj;
    SmallVector<const Value *, 4> All;
    getUnderlyingObjects(Obj, All, nullptr, 0);
    return All.size() == 1 && !varies(All[0]) ? All[0] : nullptr;
  }

  // Does the value change while the region runs?
  bool varies(const Value *V) const {
    auto *I = dyn_cast<Instruction>(V);
    return I && L && L->contains(I);
  }
  // Defined inside the region?
  bool inside(const Value *V) const {
    auto *I = dyn_cast<Instruction>(V);
    return I && (Seg ? InstId.contains(I) : !L || L->contains(I));
  }
  bool leaves(const BasicBlock *To) const {
    if (Cur)
      return Cur->X->Cold.contains(To);
    if (Seg)
      return !Seg->At.contains(To) || To == Seg->Pieces[0].B;
    return (L ? !L->contains(To) : Cold.contains(To)) || Skip.contains(To);
  }

  // -- bookkeeping --------------------------------------------------------------------------

  void reject(const char *Code, const Twine &Detail, const Instruction *I = nullptr) {
    auto It = I ? InstId.find(site(I)) : InstId.end();
    Unaccounted.push_back({It == InstId.end() ? -1 : It->second, {Code, Detail.str()}});
  }
  bool fail(Env &E, const char *Code, const Twine &Detail, const Instruction *I = nullptr) {
    if (E.Loop)
      reject(Code, Detail, I);
    return false;
  }
  // Nothing happens here. In an inlined loop another copy of the instruction may have acted.
  void unreached(const Instruction *I) {
    if (Cur)
      Cur->Done.insert(I);
    if (auto It = InstId.find(I); It != InstId.end() && !Role[size_t(It->second)])
      account(I, "hint");
  }
  // The summary of the function runs the same code over the same instructions, but the roles are those of the region. If it
  // is given up halfway its terms are taken back, and roles that name them would point past the last one.
  bool Summing = false;
  void account(const Instruction *I, const char *R, ArrayRef<int> N = {}) {
    if (Summing)
      return;
    if (Cur)
      Cur->Done.insert(I);
    auto It = InstId.find(I);
    if (It == InstId.end())
      return;
    Role[size_t(It->second)] = R;
    RoleNodes[size_t(It->second)].assign(N.begin(), N.end());
  }

  // Scalar components of a type, or false. Floating-point values are carried as raw bits, small
  // vectors lane by lane.
  bool widths(Type *T, SmallVectorImpl<unsigned> &W) {
    if (auto *IT = dyn_cast<IntegerType>(T)) {
      W.push_back(IT->getBitWidth());
      return IT->getBitWidth() <= MaxBits;
    }
    if (T->isPointerTy()) {
      W.push_back(64);
      return T->getPointerAddressSpace() == 0;
    }
    if (ieee(T)) {
      W.push_back(unsigned(T->getPrimitiveSizeInBits().getFixedValue()));
      return true;
    }
    if (laneable(T)) {
      auto *VT = cast<FixedVectorType>(T);
      W.append(VT->getNumElements(), unsigned(VT->getElementType()->getPrimitiveSizeInBits().getFixedValue()));
      return true;
    }
    if (auto *ST = dyn_cast<StructType>(T)) {
      for (Type *E : ST->elements())
        if (!widths(E, W))
          return false;
      return !W.empty();
    }
    if (auto *AT = dyn_cast<ArrayType>(T)) {
      if (AT->getNumElements() > 8)
        return false;
      for (uint64_t I = 0; I < AT->getNumElements(); ++I)
        if (!widths(AT->getElementType(), W))
          return false;
      return !W.empty() && W.size() <= 64;
    }
    return false;
  }

  // The scalar and vector members of a type with their byte offsets: what one load or store touches.
  struct Field {
    uint64_t Off, Bytes;
    unsigned Lane, Lanes;
  };
  const char *fields(Type *T, uint64_t Off, SmallVectorImpl<Field> &Out) {
    if (auto *ST = dyn_cast<StructType>(T)) {
      const StructLayout *SL = DL.getStructLayout(ST);
      for (unsigned I = 0; I < ST->getNumElements(); ++I)
        if (const char *Why = fields(ST->getElementType(I), Off + SL->getElementOffset(I).getFixedValue(), Out))
          return Why;
      return nullptr;
    }
    if (auto *AT = dyn_cast<ArrayType>(T)) {
      uint64_t Step = DL.getTypeAllocSize(AT->getElementType()).getFixedValue();
      for (uint64_t I = 0; I < AT->getNumElements(); ++I)
        if (const char *Why = fields(AT->getElementType(), Off + I * Step, Out))
          return Why;
      return nullptr;
    }
    SmallVector<unsigned, 2> W;
    if (!widths(T, W))
      return typeReason(T);
    if (W[0] % 8)
      return "non_byte_sized_mem";
    if (tooWideForMemory(T))
      return "vector_op";
    Out.push_back({Off, DL.getTypeStoreSize(T).getFixedValue(), W[0], unsigned(W.size())});
    return nullptr;
  }

  // Lanes side by side in one integer, lane 0 lowest, and back. Remembered, so that a round trip
  // through memory or a bitcast costs no terms.
  DenseMap<int, std::pair<unsigned, Nodes>> PackOf;
  struct Part {
    int Whole;
    unsigned W, Index;
  };
  DenseMap<int, Part> PartOf;
  int pack(ArrayRef<int> A) {
    unsigned W = G[A[0]].W, Total = W * unsigned(A.size());
    if (A.size() == 1)
      return A[0];
    if (auto It = PartOf.find(A[0]); It != PartOf.end() && It->second.Index == 0 && G[It->second.Whole].W == Total) {
      bool Same = true;
      for (unsigned I = 0; I < A.size() && Same; ++I) {
        auto J = PartOf.find(A[I]);
        Same = J != PartOf.end() && J->second.Whole == It->second.Whole && J->second.W == W && J->second.Index == I;
      }
      if (Same)
        return It->second.Whole;
    }
    int R = -1;
    for (unsigned I = 0; I < A.size(); ++I) {
      int X = G.mk("zext", Total, {A[I]});
      if (I)
        X = G.mk("shl", Total, {X, G.cst(Total, I * W)});
      R = R < 0 ? X : G.mk("or", Total, {R, X}, Disjoint);
    }
    PackOf[R] = {W, Nodes(A.begin(), A.end())};
    return R;
  }
  Nodes unpack(int N, unsigned W) {
    unsigned Total = G[N].W, Count = Total / W;
    if (Count == 1)
      return {N};
    Nodes Out;
    if (auto It = PackOf.find(N); It != PackOf.end()) {
      auto [Have, Lanes] = It->second;
      if (W % Have == 0) {
        for (unsigned I = 0; I < Count; ++I)
          Out.push_back(pack(ArrayRef<int>(Lanes).slice(I * (W / Have), W / Have)));
        return Out;
      }
      if (Have % W == 0) {
        for (int X : Lanes)
          Out.append(unpack(X, W));
        return Out;
      }
    }
    for (unsigned I = 0; I < Count; ++I) {
      int X = I ? G.mk("lshr", Total, {N, G.cst(Total, I * W)}) : N;
      Out.push_back(G.mk("trunc", W, {X}));
      if (!G.isConst(Out.back()))
        PartOf.try_emplace(Out.back(), Part{N, W, I});
    }
    return Out;
  }

  const char *typeReason(Type *T) {
    if (T->isVectorTy())
      return "vector_op";
    if (T->isFloatingPointTy())
      return "float_op";
    if (T->isIntegerTy())
      return "wide_int";
    if (T->isPointerTy())
      return "address_space";
    return "aggregate_value";
  }

  int global(const GlobalValue *GV) {
    for (size_t I = 0; I < Globals.size(); ++I)
      if (Globals[I].G == GV)
        return int(I);
    GlobalInfo Info;
    Info.G = GV;
    Info.Interposable = GV->isInterposable();
    Info.ThreadLocal = GV->isThreadLocal();
    if (auto *V = dyn_cast<GlobalVariable>(GV)) {
      Info.Variable = true;
      Info.Constant = V->isConstant();
      Info.ExternInit = V->isExternallyInitialized();
      Info.Definitive = V->hasDefinitiveInitializer();
      if (V->getValueType()->isSized())
        Info.Size = DL.getTypeAllocSize(V->getValueType()).getFixedValue();
      Info.Immutable = Info.Constant && Info.Definitive && !Info.ExternInit && !Info.Interposable && !Info.ThreadLocal;
      if (Info.Immutable && Info.Size && Info.Size <= (1u << 20)) {
        std::string B(Info.Size, '\0');
        uint64_t Store = DL.getTypeStoreSize(V->getValueType()).getFixedValue();
        if (Store == Info.Size && constantBytes(V->getInitializer(), DL, B, 0, Info.Size)) {
          Info.HasBytes = true;
          Info.Bytes = std::move(B);
        }
      }
    }
    Globals.push_back(std::move(Info));
    return int(Globals.size()) - 1;
  }

  // -- operands -----------------------------------------------------------------------------

  // An undefined value. LLVM may see different bits each time it looks at one, so every place that mentions one gets a
  // term of its own, and one inside a loop is new in every turn.
  int Undefs = 0;
  bool Entering = false; // what is evaluated now is evaluated before the loop
  int undefined(unsigned W, bool Turning) {
    return G.leaf("undef", W, Undefs++, !(Turning && L && !Entering));
  }
  bool isUndef(int N) const { return StringRef(G[N].Op) == "undef"; }
  // Does an undefined value go into N? Remembered for each term, of which the operands always come first.
  std::vector<bool> UndefBelow;
  bool mentionsUndef(int N) {
    for (size_t I = UndefBelow.size(); I <= size_t(N); ++I)
      UndefBelow.push_back(isUndef(int(I)) || any_of(G[int(I)].A, [&](int A) { return UndefBelow[size_t(A)]; }));
    return UndefBelow[size_t(N)];
  }

  bool constant(const Constant *C, Env &E, Nodes &Out) {
    if (auto *CI = dyn_cast<ConstantInt>(C); CI && C->getType()->isIntegerTy()) {
      if (CI->getBitWidth() > MaxBits)
        return fail(E, "wide_int", "constant");
      Out.push_back(G.cst(CI->getValue()));
      return true;
    }
    if (isa<ConstantPointerNull>(C)) {
      Out.push_back(G.cst(64, 0));
      return true;
    }
    if (isa<UndefValue>(C)) { // poison included; undefinedUses() decides where it is tolerable
      SmallVector<unsigned, 2> W;
      if (!widths(C->getType(), W))
        return fail(E, typeReason(C->getType()), "undef");
      for (unsigned X : W)
        Out.push_back(undefined(X, E.Loop));
      return true;
    }
    if (auto *CF = dyn_cast<ConstantFP>(C); CF && !C->getType()->isVectorTy()) { // equal lanes make one too: see below
      Type *T = C->getType();
      if (!ieee(T))
        return fail(E, typeReason(T), "constant");
      Out.push_back(G.cst(CF->getValueAPF().bitcastToAPInt()));
      return true;
    }
    if (auto *GV = dyn_cast<GlobalValue>(C)) {
      if (GV->isThreadLocal())
        return fail(E, "thread_local", GV->getName());
      if (GV->getType()->getPointerAddressSpace() != 0)
        return fail(E, "address_space", GV->getName());
      Out.push_back(G.leaf("global", 64, global(GV), true));
      Pointers.insert(Out.back());
      return true;
    }
    if (Type *T = C->getType(); isa<StructType>(T) || isa<ArrayType>(T) || laneable(T)) {
      uint64_t Count = isa<StructType>(T)  ? cast<StructType>(T)->getNumElements()
                       : isa<ArrayType>(T) ? cast<ArrayType>(T)->getNumElements()
                                           : cast<FixedVectorType>(T)->getNumElements();
      if (Count > 64)
        return fail(E, "aggregate_value", "constant");
      for (unsigned I = 0; I < Count; ++I) {
        const Constant *El = C->getAggregateElement(I);
        if (!El || !constant(El, E, Out))
          return El ? false : fail(E, typeReason(T), "constant");
      }
      return true;
    }
    if (auto *CE = dyn_cast<ConstantExpr>(C)) {
      if (auto *GEP = dyn_cast<GEPOperator>(CE)) {
        APInt Off(64, 0);
        Nodes B;
        if (!GEP->getType()->isPointerTy() || !GEP->accumulateConstantOffset(DL, Off) ||
            !operand(GEP->getPointerOperand(), E, B))
          return fail(E, "constant_expr", "getelementptr");
        Out.push_back(G.mk("gep", 64, {B[0], G.cst(Off)}, gepFlags(*GEP)));
        return true;
      }
      Nodes A, B;
      SmallVector<unsigned, 2> W;
      if (!widths(CE->getType(), W) || W.size() != 1 || !operand(CE->getOperand(0), E, A) || A.size() != 1)
        return fail(E, "constant_expr", CE->getOpcodeName());
      switch (CE->getOpcode()) {
      case Instruction::PtrToInt:
      case Instruction::PtrToAddr:
      case Instruction::IntToPtr:
      case Instruction::BitCast:
      case Instruction::Trunc:
        Out.push_back(resize(A[0], W[0]));
        return true;
      case Instruction::Add:
      case Instruction::Sub:
      case Instruction::Xor:
        if (!operand(CE->getOperand(1), E, B))
          return false;
        Out.push_back(G.mk(CE->getOpcode() == Instruction::Add   ? "add"
                           : CE->getOpcode() == Instruction::Sub ? "sub"
                                                                 : "xor",
                           W[0], {A[0], B[0]}));
        return true;
      default:
        return fail(E, "constant_expr", CE->getOpcodeName());
      }
    }
    return fail(E, typeReason(C->getType()), "constant");
  }

  int resize(int A, unsigned W) {
    unsigned From = G[A].W;
    return From == W ? A : G.mk(From > W ? "trunc" : "zext", W, {A});
  }

  bool liveIn(const Value *V, Nodes &Out, bool PhiEntry = false) {
    for (const LiveIn &X : LiveIns)
      if (X.V == V && X.PhiEntry == PhiEntry)
        Out.push_back(X.Node);
    if (!Out.empty())
      return true;
    SmallVector<unsigned, 2> W;
    if (!widths(V->getType(), W)) {
      reject(typeReason(V->getType()), "live-in");
      return false;
    }
    for (unsigned C = 0; C < W.size(); ++C) {
      LiveIn X{V, C};
      X.PhiEntry = PhiEntry;
      X.Node = G.leaf("livein", W[C], int(LiveIns.size()), true);
      if (V->getType()->isPointerTy())
        Pointers.insert(X.Node);
      LiveIns.push_back(X);
      Out.push_back(X.Node);
    }
    return true;
  }

  bool operand(const Value *V, Env &E, Nodes &Out) {
    if (auto *C = dyn_cast<Constant>(V))
      return constant(C, E, Out);
    auto It = E.Map.find(V);
    if (It != E.Map.end()) {
      Out = It->second;
      return true;
    }
    if (E.Loop) {
      if (inside(V) || foreign(V))
        return fail(E, "use_before_definition", "", dyn_cast<Instruction>(V));
      if (!isa<Argument>(V) && !isa<Instruction>(V))
        return fail(E, "unsupported_op", "operand kind");
      if (L)
        return liveIn(V, Out);
      if (Seg)
        return input(V, Out);
      return outerValue(V, Out) || fail(E, typeReason(V->getType()), "argument");
    }
    return outerValue(V, Out);
  }

  // What a segment gets from outside: its arguments, in the order in which it needs them. Stack slots are among them,
  // since what is written there is still looked at later.
  std::vector<std::pair<const Value *, unsigned>> Inputs; // value, component
  bool input(const Value *V, Nodes &Out) {
    SmallVector<unsigned, 2> W;
    if (!widths(V->getType(), W))
      return fail(Body, typeReason(V->getType()), "input");
    for (unsigned C = 0; C < W.size(); ++C) {
      Out.push_back(G.leaf("arg", W[C], int(Inputs.size()), true));
      Inputs.push_back({V, C});
    }
    if (V->getType()->isPointerTy())
      Pointers.insert(Out[0]);
    Body.Map[V] = Out;
    return true;
  }

  // Position of an argument when every aggregate argument is spread into its scalar components.
  int argumentIndex(const Argument *A) {
    int At = 0;
    for (const Argument &X : F.args()) {
      if (&X == A)
        return At;
      SmallVector<unsigned, 2> W;
      At += widths(X.getType(), W) ? int(W.size()) : 1;
    }
    return -1;
  }

  // A value outside the loop, written over arguments where the slice is pure, else opaque.
  unsigned SliceBudget = 256;
  bool outerValue(const Value *V, Nodes &Out) {
    SmallVector<unsigned, 2> W;
    if (!widths(V->getType(), W))
      return false;
    if (auto *A = dyn_cast<Argument>(V)) {
      int First = argumentIndex(A);
      if (First < 0)
        return false;
      for (unsigned X : W)
        Out.push_back(G.leaf("arg", X, First++, true));
    } else if (auto *I = dyn_cast<Instruction>(V); I && varies(I)) {
      auto It = Body.Map.find(V); // only used by the function summary, after the body is known
      if (It == Body.Map.end())
        return false;
      for (int N : It->second)
        Out.push_back(G.leaf("loopout", G[N].W, N, true));
    } else {
      auto *J = dyn_cast<Instruction>(V);
      bool Pure = J && !isa<PHINode>(J) && !J->mayReadOrWriteMemory() && !isa<AllocaInst>(J) && !J->isTerminator() &&
                  !classify(*J, TLI).Code && SliceBudget;
      if (Pure) {
        --SliceBudget;
        if (evalInst(*J, Outer, G.tru())) {
          Out = Outer.Map[V];
          return true;
        }
      }
      const char *Kind = !J ? "other" : isa<LoadInst>(J) ? "load" : isa<PHINode>(J) ? "phi"
                         : isa<CallBase>(J) ? "call" : isa<AllocaInst>(J) ? "alloca" : "other";
      Out.clear();
      for (unsigned X : W) {
        Out.push_back(G.leaf("opaque", X, int(Opaque.size()), true));
        Opaque.push_back({Kind, V});
      }
    }
    if (V->getType()->isPointerTy())
      Pointers.insert(Out[0]);
    Outer.Map[V] = Out;
    return true;
  }

  // -- instructions -------------------------------------------------------------------------

  static unsigned gepFlags(const GEPOperator &GEP) {
    return (GEP.isInBounds() ? InBounds : 0u) | (GEP.hasNoUnsignedWrap() ? NUW : 0u) |
           (GEP.hasNoUnsignedSignedWrap() ? NSW : 0u); // NSW on gep means nusw
  }

  bool gepOffset(const GEPOperator &GEP, Env &E, int &Off) {
    SmallMapVector<Value *, APInt, 4> Var;
    APInt C(64, 0);
    if (!GEP.collectOffset(DL, 64, Var, C))
      return false;
    Off = G.cst(C);
    // LangRef: with nusw (implied by inbounds) the index times the element size does not wrap as a
    // signed product, with nuw not as an unsigned one. Clear only if one index is variable.
    unsigned Scaled = 0;
    if (count_if(GEP.indices(), [](const Use &U) { return !isa<Constant>(U); }) == 1)
      Scaled = (GEP.hasNoUnsignedSignedWrap() ? NSW : 0u) | (GEP.hasNoUnsignedWrap() ? NUW : 0u);
    for (auto &[V, Scale] : Var) {
      Nodes I;
      if (!operand(V, E, I) || I.size() != 1)
        return false;
      // LangRef: an index narrower than the pointer index type is sign-extended, a wider one truncated.
      unsigned W = G[I[0]].W;
      int X = W == 64 ? I[0] : G.mk(W < 64 ? "sext" : "trunc", 64, {I[0]});
      if (!Scale.isOne())
        X = G.mk("mul", 64, {X, G.cst(Scale)}, Scaled);
      Off = G.isConst(Off) && G[Off].V.isZero() ? X : G.mk("add", 64, {X, Off});
    }
    return true;
  }

  // Address minus Obj, provided every step from Obj to Ptr is a GEP.
  bool offsetFrom(const Value *Ptr, const Value *Obj, Env &E, int &Off) {
    Off = G.cst(64, 0);
    for (unsigned Steps = 0; Ptr != Obj; ++Steps) {
      if (const Value *Up = outward(Ptr); Up != Ptr) {
        Ptr = Up;
        continue;
      }
      auto *GEP = dyn_cast<GEPOperator>(Ptr);
      int O;
      if (!GEP || Steps > 16 || !GEP->getType()->isPointerTy() || !gepOffset(*GEP, E, O))
        return false;
      Off = G.isConst(Off) && G[Off].V.isZero() ? O : G.mk("add", 64, {O, Off});
      Ptr = GEP->getPointerOperand();
    }
    return true;
  }

  // Fill in where an address points. An object is reported only if it is the same one for the whole
  // region: a pointer that walks through one buffer keeps its object, one that is reloaded does not.
  void locate(Stream &S, const Value *Ptr, int Addr, uint64_t Off, uint64_t Bytes) {
    S.Ptr = Ptr;
    S.PtrOffset = Off;
    S.Bytes = Bytes;
    S.Addr = Off ? G.mk("gep", 64, {Addr, G.cst(64, Off)}) : Addr;
    const Value *Obj = under(Ptr);
    S.Object = stable(Ptr);
    if (S.Object == Obj) {
      if (!offsetFrom(Ptr, Obj, Body, S.ObjectOffset))
        S.ObjectOffset = -1;
      else if (Off)
        S.ObjectOffset = G.mk("add", 64, {S.ObjectOffset, G.cst(64, Off)});
    }
    if (Cur) { // pointers of another function mean nothing outside it
      S.Ptr = S.Object;
      S.PtrOffset = 0;
    }
    if (auto *GV = dyn_cast_or_null<GlobalValue>(S.Object))
      S.Global = global(GV);
  }
  Effect effect(const Instruction &I, const char *Op, int Guard) {
    Effect X;
    X.Op = Op;
    X.I = &I;
    X.Inst = InstId.lookup(site(&I));
    X.Block = BlockId.lookup(site(&I)->getParent());
    X.Ord = Ord++;
    X.Guard = Guard;
    AAMDNodes Tags = I.getAAMetadata();
    X.ScopedNoAlias = Tags.Scope || Tags.NoAlias;
    X.Nontemporal = I.hasMetadata(LLVMContext::MD_nontemporal);
    X.InnerCopy = Cur || (!Seg && LI.getLoopFor(I.getParent()) != L); // not an instruction of each turn of L
    return X;
  }
  // One ordinary access of up to 32 bytes at Ptr + Off. Val < 0 for a load; returns the value.
  int access(const Instruction &I, const Value *Ptr, int Addr, uint64_t Off, uint64_t Bytes, int Guard, int Val, uint64_t Align) {
    Effect X = effect(I, Val >= 0 ? "store" : "load", Guard);
    X.Store = Val >= 0;
    locate(X, Ptr, Addr, Off, Bytes);
    X.Align = Off ? MinAlign(Align, Off) : Align;
    X.Val = X.Store ? Val : G.leaf("load", unsigned(Bytes) * 8, int(Effects.size()), false);
    Uses.push_back({X.Addr, Guard});
    int V = X.Val;
    Effects.push_back(std::move(X));
    return V;
  }

  // A load through a pointer that picks one of a few constant tables: one guarded load per table.
  bool splitTable(const Instruction &I, const Value *Ptr, uint64_t Bytes, int Guard, uint64_t Align, int &Out) {
    const Value *Root = Ptr;
    for (unsigned N = 0; N < 16 && isa<GEPOperator>(Root); ++N)
      Root = cast<GEPOperator>(Root)->getPointerOperand();
    SmallVector<const Value *, 4> From;
    if (auto *S = dyn_cast<SelectInst>(Root))
      From = {S->getTrueValue(), S->getFalseValue()};
    else if (auto *P = dyn_cast<PHINode>(Root))
      for (const Value *V : P->incoming_values())
        if (!is_contained(From, V))
          From.push_back(V);
    if (From.size() < 2 || From.size() > 4)
      return false;
    SmallVector<std::pair<int, APInt>, 4> Tables;
    for (const Value *V : From) {
      APInt C(64, 0);
      auto *GV = dyn_cast<GlobalVariable>(V->stripAndAccumulateConstantOffsets(DL, C, /*AllowNonInbounds=*/true));
      if (!GV)
        return false;
      int Id = global(GV);
      if (!Globals[size_t(Id)].Immutable || !Globals[size_t(Id)].HasBytes)
        return false;
      Tables.push_back({Id, C});
    }
    Nodes R;
    int Off;
    if (!operand(Root, Body, R) || !offsetFrom(Ptr, Root, Body, Off))
      return false;
    SmallVector<std::pair<int, int>, 4> Got; // condition, value
    int Rest = Guard;
    for (size_t K = 0; K < Tables.size(); ++K) {
      auto &[Id, C] = Tables[K];
      int Table = G.leaf("global", 64, Id, true);
      Pointers.insert(Table);
      int Is = K + 1 < Tables.size() ? G.mk("eq", 1, {R[0], G.mk("gep", 64, {Table, G.cst(C)})}) : G.tru();
      Effect X = effect(I, "load", G.land(Rest, Is));
      X.Object = Globals[size_t(Id)].G;
      X.Global = Id;
      X.Bytes = Bytes;
      X.Align = Align;
      X.ObjectOffset = G.mk("add", 64, {Off, G.cst(C)});
      X.Addr = G.mk("gep", 64, {Table, X.ObjectOffset});
      X.Val = G.leaf("load", unsigned(Bytes) * 8, int(Effects.size()), false);
      Got.push_back({Is, X.Val});
      Effects.push_back(std::move(X));
      Rest = G.land(Rest, G.lnot(Is));
    }
    Out = Got.back().second;
    for (size_t K = Got.size() - 1; K-- > 0;)
      Out = G.ite(Got[K].first, Got[K].second, Out);
    return true;
  }

  bool evalMemory(const Instruction &I, Env &E, int Guard) {
    bool IsStore = isa<StoreInst>(I);
    const Value *Ptr = getLoadStorePointerOperand(&I);
    Type *T = getLoadStoreType(&I);
    SmallVector<unsigned, 2> W;
    SmallVector<Field, 2> Fs;
    if (!widths(T, W))
      return fail(E, typeReason(T), I.getOpcodeName(), &I);
    if (const char *Why = fields(T, 0, Fs))
      return fail(E, Why, I.getOpcodeName(), &I);
    if (Ptr->getType()->getPointerAddressSpace() != 0)
      return fail(E, "address_space", I.getOpcodeName(), &I);
    Nodes A, V, Out;
    if (!operand(Ptr, E, A) || (IsStore && !operand(I.getOperand(0), E, V)))
      return false;
    uint64_t Align = getLoadStoreAlignment(&I).value();
    if (E.Loop && G.isFalse(Guard)) { // unreachable copy inside an inlined inner loop
      if (!IsStore) {
        for (unsigned X : W)
          Out.push_back(G.cst(X, 0));
        E.Map[&I] = Out;
      }
      unreached(&I);
      return true;
    }
    bool Split = Fs.size() != 1;
    size_t At = 0;
    for (const Field &Fd : Fs) {
      int X = -1;
      if (IsStore)
        X = pack(ArrayRef<int>(V).slice(At, Fd.Lanes));
      At += Fd.Lanes;
      if (!E.Loop) {
        OuterEffect Y{IsStore ? "store" : "load", &I, Guard};
        Y.Addr = Fd.Off ? G.mk("gep", 64, {A[0], G.cst(64, Fd.Off)}) : A[0];
        Y.Ord = Ord++;
        Y.Bytes = Fd.Bytes;
        Y.Object = getUnderlyingObject(Ptr, 0);
        if (!offsetFrom(Ptr, Y.Object, E, Y.ObjectOffset))
          Y.ObjectOffset = -1;
        else if (Fd.Off)
          Y.ObjectOffset = G.mk("add", 64, {Y.ObjectOffset, G.cst(64, Fd.Off)});
        Y.Val = X = IsStore ? X : G.leaf("oload", unsigned(Fd.Bytes) * 8, int(OuterEffects.size()), true);
        OuterEffects.push_back(Y);
      } else if (!IsStore && Fs.size() == 1 && splitTable(I, Ptr, Fd.Bytes, Guard, Align, X)) {
        Split = true;
      } else {
        X = access(I, Ptr, A[0], Fd.Off, Fd.Bytes, Guard, X, Align);
      }
      if (!IsStore)
        Out.append(unpack(X, Fd.Lane));
      else
        Out.push_back(X);
    }
    if (!IsStore) {
      if (T->isPointerTy())
        Pointers.insert(Out[0]);
      E.Map[&I] = Out;
    }
    if (E.Loop) {
      account(&I, IsStore ? (Split ? "split_store" : "store") : Split ? "split_load" : "load", Out);
      if (!IsStore)
        promised(&I, I.hasMetadata(LLVMContext::MD_noundef), Out, Guard);
    }
    return true;
  }

  static unsigned chunk(uint64_t Left) { return Left >= 8 ? 8 : Left >= 4 ? 4 : Left >= 2 ? 2 : 1; }

  // memcpy, memmove, memset. Short constant lengths become single accesses, all loads before any
  // store, which is right for overlapping buffers too. Everything else is one bulk effect.
  bool evalBulk(const MemIntrinsic &C, int Guard) {
    Nodes D, S, N;
    auto *Copy = dyn_cast<MemTransferInst>(&C);
    if (!operand(C.getRawDest(), Body, D) || !operand(Copy ? Copy->getRawSource() : C.getArgOperand(1), Body, S) ||
        !operand(C.getLength(), Body, N))
      return false;
    int Len = resize(N[0], 64);
    uint64_t DA = C.getDestAlign().valueOrOne().value(), SA = Copy ? Copy->getSourceAlign().valueOrOne().value() : 1;
    if (G.isFalse(Guard) || (G.isConst(Len) && G[Len].V.isZero())) {
      unreached(&C);
      return true;
    }
    if (G.isConst(Len) && G[Len].V.ule(MaxExpand)) {
      uint64_t Size = G[Len].V.getZExtValue();
      SmallVector<int, 8> Vals;
      for (uint64_t At = 0; At < Size; At += chunk(Size - At)) {
        unsigned Bytes = chunk(Size - At);
        if (Copy)
          Vals.push_back(access(C, Copy->getRawSource(), S[0], At, Bytes, Guard, -1, SA));
        else
          Vals.push_back(Bytes == 1 ? S[0] : G.mk("mul", Bytes * 8, {G.mk("zext", Bytes * 8, {S[0]}),
                                                                     G.cst(APInt::getSplat(Bytes * 8, APInt(8, 1)))}));
      }
      size_t K = 0;
      for (uint64_t At = 0; At < Size; At += chunk(Size - At))
        access(C, C.getRawDest(), D[0], At, chunk(Size - At), Guard, Vals[K++], DA);
      account(&C, "bulk");
      return true;
    }
    Effect X = effect(C, !Copy                 ? "bulk_fill"
                         : isa<MemMoveInst>(C) ? "bulk_copy_overlap"
                                               : "bulk_copy_disjoint", Guard);
    X.Store = true;
    X.Len = Len;
    X.Align = DA;
    X.SourceAlign = SA;
    locate(X, C.getRawDest(), D[0], 0, 0);
    if (Copy) {
      X.Two = true;
      locate(X.Source2, Copy->getRawSource(), S[0], 0, 0);
    } else {
      X.Val = S[0];
    }
    Effects.push_back(std::move(X));
    account(&C, "bulk");
    return true;
  }

  // bcmp, memcmp, memchr. The C standard fixes only the sign of the result (for bcmp: zero or not),
  // so an exact value is given only if nothing but that is looked at.
  bool evalLibcall(const CallInst &C, LibFunc LF, int Guard) {
    Nodes P, Q, N;
    if (!operand(C.getArgOperand(0), Body, P) || !operand(C.getArgOperand(1), Body, Q) || !operand(C.getArgOperand(2), Body, N))
      return false;
    unsigned W = C.getType()->isPointerTy() ? 64 : C.getType()->getIntegerBitWidth();
    int Len = resize(N[0], 64);
    auto Def = [&](int R) {
      if (C.getType()->isPointerTy())
        Pointers.insert(R);
      Body.Map[&C] = {R};
      account(&C, "compare", {R});
      return true;
    };
    if (G.isFalse(Guard) || (G.isConst(Len) && G[Len].V.isZero())) {
      Body.Map[&C] = {G.cst(W, 0)};
      unreached(&C);
      return true;
    }
    bool Find = LF == LibFunc_memchr, Equality = isOnlyUsedInZeroEqualityComparison(&C);
    if (!Find && G.isConst(Len) && G[Len].V.ule(MaxExpand) &&
        (Equality || (LF == LibFunc_memcmp && isOnlyUsedInZeroComparison(&C)))) {
      uint64_t Size = G[Len].V.getZExtValue();
      SmallVector<std::pair<int, int>, 8> Pairs;
      for (uint64_t At = 0; At < Size; At += chunk(Size - At)) {
        int A = access(C, C.getArgOperand(0), P[0], At, chunk(Size - At), Guard, -1, 1);
        Pairs.push_back({A, access(C, C.getArgOperand(1), Q[0], At, chunk(Size - At), Guard, -1, 1)});
      }
      int R = Equality ? G.tru() : G.cst(W, 0);
      for (auto &[A, B] : reverse(Pairs)) {
        int Same = G.mk("eq", 1, {A, B});
        if (Equality) {
          R = G.land(Same, R);
          continue;
        }
        unsigned Bits = G[A].W;
        int X = Bits > 8 ? G.mk("bswap", Bits, {A}) : A, Y = Bits > 8 ? G.mk("bswap", Bits, {B}) : B;
        R = G.ite(Same, R, G.ite(G.mk("ult", 1, {X, Y}), G.cst(APInt::getAllOnes(W)), G.cst(W, 1)));
      }
      return Def(Equality ? G.mk("zext", W, {G.lnot(R)}) : R);
    }
    Effect X = effect(C, Find ? "mem_find" : "mem_compare", Guard);
    X.Signed = LF == LibFunc_memcmp;
    X.Len = Len;
    locate(X, C.getArgOperand(0), P[0], 0, 0);
    if (Find) {
      X.Val = G.mk("trunc", 8, {Q[0]});
    } else {
      X.Two = true;
      locate(X.Source2, C.getArgOperand(1), Q[0], 0, 0);
    }
    int R = X.Result = G.leaf("mem_result", W, int(Effects.size()), false);
    Effects.push_back(std::move(X));
    return Def(R);
  }

  // Vector operations, lane by lane. What works on 128-bit halves does the same in each half. Checked against the
  // processor in tools/test_pare_contract_cpp_ext.py.
  bool evalVector(const CallInst &C, Intrinsic::ID ID, ArrayRef<Nodes> A, Nodes &Out) {
    const Nodes &X = A[0], &Y = A[A.size() > 1 ? 1 : 0];
    const unsigned W = G[X[0]].W;
    const size_t N = X.size(), Half = std::max(1u, 128 / W);
    auto K = [&](unsigned Bits, uint64_t V) { return G.cst(Bits, V); };
    auto Zx = [&](int V, unsigned Bits) { return G.mk("zext", Bits, {V}); };
    auto Sx = [&](int V, unsigned Bits) { return G.mk("sext", Bits, {V}); };
    auto Low = [&](int V, unsigned Bits) { return G.mk("trunc", Bits, {V}); };
    auto Two = [&](const char *Op, int P, int Q) { return G.mk(Op, G[P].W, {P, Q}); };
    auto Top = [&](int V) { return G.mk("slt", 1, {V, K(G[V].W, 0)}); };
    auto Each = [&](auto Fn) {
      for (size_t J = 0; J < N; ++J)
        Out.push_back(Fn(J));
      return true;
    };
    auto Reduce = [&](const char *Op) {
      int R = X[0];
      for (int V : ArrayRef<int>(X).drop_front())
        R = Two(Op, R, V);
      Out.push_back(R);
      return true;
    };
    // The lane that the low bits of Index select, of 2^n lanes.
    auto Pick = [&](ArrayRef<int> Lanes, int Index) {
      unsigned Bits = Log2_64(Lanes.size()), Total = W * unsigned(Lanes.size()), IW = G[Index].W;
      if (G.isConst(Index))
        return Lanes[G[Index].V.extractBitsAsZExtValue(Bits, 0)];
      int At = resize(Two("and", Index, K(IW, Lanes.size() - 1)), Total);
      return Low(Two("lshr", pack(Lanes), Two("shl", At, K(Total, Log2_32(W)))), W);
    };
    // Shifts by the width or more leave zeros, or copies of the sign. In LLVM's own shifts that would be poison.
    auto Shift = [&](StringRef Op, int V, int Count) {
      unsigned CW = G[Count].W;
      if (Op == "ashr") {
        int Most = K(CW, W - 1);
        int By = !G.isConst(Count) ? Two("umin", Count, Most) : G[Count].V.ult(W) ? Count : Most;
        return Two("ashr", V, resize(By, W));
      }
      if (G.isConst(Count))
        return G[Count].V.ult(W) ? Two(Op.data(), V, resize(Count, W)) : K(W, 0);
      return G.ite(G.mk("ult", 1, {Count, K(CW, W)}), Two(Op.data(), V, resize(Count, W)), K(W, 0));
    };
    auto ByCount = [&](const char *Op) { // one count for all lanes, in the low 64 bits of a register
      int Count = pack(ArrayRef<int>(Y).take_front(64 / W));
      return Each([&](size_t J) { return Shift(Op, X[J], Count); });
    };
    auto ByImmediate = [&](const char *Op) { return Each([&](size_t J) { return Shift(Op, X[J], Y[0]); }); };
    auto ByLane = [&](const char *Op) { return Each([&](size_t J) { return Shift(Op, X[J], Y[J]); }); };
    auto Narrow = [&](bool Signed) { // saturate signed numbers to half the width, first X then Y
      APInt Lo = Signed ? APInt::getSignedMinValue(W / 2).sext(W) : APInt(W, 0);
      APInt Hi = Signed ? APInt::getSignedMaxValue(W / 2).sext(W) : APInt::getMaxValue(W / 2).zext(W);
      for (size_t B = 0; B < N; B += Half)
        for (const Nodes *From : {&X, &Y})
          for (size_t J = B; J < B + Half; ++J)
            Out.push_back(Low(Two("smin", Two("smax", (*From)[J], G.cst(Lo)), G.cst(Hi)), W / 2));
      return true;
    };
    auto MulHigh = [&](const char *Ext) {
      return Each([&](size_t J) {
        int P = Two("mul", G.mk(Ext, 2 * W, {X[J]}), G.mk(Ext, 2 * W, {Y[J]}));
        return Low(Two("lshr", P, K(2 * W, W)), W);
      });
    };
    auto Carryless = [&](int P, int Q) { // 64 by 64 bits, 128 bits
      if (G.isConst(P))
        std::swap(P, Q);
      int Wide = Zx(P, 128), R = K(128, 0);
      for (unsigned I = 0; I < 64; ++I) {
        if (G.isConst(Q) && !G[Q].V[I])
          continue;
        int T = Two("shl", Wide, K(128, I));
        if (!G.isConst(Q))
          T = G.ite(Low(Two("lshr", Q, K(64, I)), 1), T, K(128, 0));
        R = G.isConst(R) && G[R].V.isZero() ? T : Two("xor", R, T);
      }
      Out.append(unpack(R, 64));
    };
    auto Test = [&](bool Inverted) { // are X and Y, or not X and Y, zero?
      int R = G.tru();
      for (size_t J = 0; J < N; ++J)
        R = G.land(R, G.mk("eq", 1, {Two("and", Inverted ? G.mk("not", W, {X[J]}) : X[J], Y[J]), K(W, 0)}));
      return R;
    };
    switch (ID) {
    case Intrinsic::vector_reduce_add: return Reduce("add");
    case Intrinsic::vector_reduce_mul: return Reduce("mul");
    case Intrinsic::vector_reduce_and: return Reduce("and");
    case Intrinsic::vector_reduce_or: return Reduce("or");
    case Intrinsic::vector_reduce_xor: return Reduce("xor");
    case Intrinsic::vector_reduce_smax: return Reduce("smax");
    case Intrinsic::vector_reduce_smin: return Reduce("smin");
    case Intrinsic::vector_reduce_umax: return Reduce("umax");
    case Intrinsic::vector_reduce_umin: return Reduce("umin");
    case Intrinsic::x86_sse2_pmovmskb_128:
    case Intrinsic::x86_avx2_pmovmskb:
    case Intrinsic::x86_sse_movmsk_ps:
    case Intrinsic::x86_sse2_movmsk_pd:
    case Intrinsic::x86_avx_movmsk_ps_256:
    case Intrinsic::x86_avx_movmsk_pd_256: {
      Nodes Bits;
      for (int V : X)
        Bits.push_back(Low(Two("lshr", V, K(W, W - 1)), 1));
      Out.push_back(resize(pack(Bits), C.getType()->getIntegerBitWidth()));
      return true;
    }
    case Intrinsic::x86_ssse3_pshuf_b_128:
    case Intrinsic::x86_avx2_pshuf_b:
      return Each([&](size_t J) {
        return G.ite(Top(Y[J]), K(8, 0), Pick(ArrayRef<int>(X).slice(J / 16 * 16, 16), Y[J]));
      });
    case Intrinsic::x86_avx2_permd:
    case Intrinsic::x86_avx2_permps:
      return Each([&](size_t J) { return Pick(X, Y[J]); });
    case Intrinsic::x86_avx_vpermilvar_ps:
    case Intrinsic::x86_avx_vpermilvar_ps_256:
      return Each([&](size_t J) { return Pick(ArrayRef<int>(X).slice(J / 4 * 4, 4), Y[J]); });
    case Intrinsic::x86_avx_vpermilvar_pd: // bit 1 of the control, not bit 0
    case Intrinsic::x86_avx_vpermilvar_pd_256:
      return Each([&](size_t J) { return Pick(ArrayRef<int>(X).slice(J / 2 * 2, 2), Two("lshr", Y[J], K(64, 1))); });
    case Intrinsic::x86_sse41_pblendvb:
    case Intrinsic::x86_avx2_pblendvb:
    case Intrinsic::x86_sse41_blendvps:
    case Intrinsic::x86_sse41_blendvpd:
    case Intrinsic::x86_avx_blendv_ps_256:
    case Intrinsic::x86_avx_blendv_pd_256:
      return Each([&](size_t J) { return G.ite(Top(A[2][J]), Y[J], X[J]); });
    case Intrinsic::x86_pclmulqdq:
    case Intrinsic::x86_pclmulqdq_256: {
      uint64_t Which = cast<ConstantInt>(C.getArgOperand(2))->getZExtValue();
      for (size_t B = 0; B < N; B += 2)
        Carryless(X[B + (Which & 1)], Y[B + (Which >> 4 & 1)]);
      return true;
    }
    case Intrinsic::x86_sse2_psad_bw:
    case Intrinsic::x86_avx2_psad_bw:
      for (size_t B = 0; B < N; B += 8) {
        int Sum = K(16, 0);
        for (size_t J = B; J < B + 8; ++J)
          Sum = Two("add", Zx(Two("sub", Two("umax", X[J], Y[J]), Two("umin", X[J], Y[J])), 16), Sum);
        Out.push_back(Zx(Sum, 64));
      }
      return true;
    case Intrinsic::x86_ssse3_pmadd_ub_sw_128: // the first operand is unsigned, the second is not
    case Intrinsic::x86_avx2_pmadd_ub_sw:
      for (size_t J = 0; J < N; J += 2)
        Out.push_back(Two("sadd_sat", Two("mul", Zx(X[J], 16), Sx(Y[J], 16)), Two("mul", Zx(X[J + 1], 16), Sx(Y[J + 1], 16))));
      return true;
    case Intrinsic::x86_sse2_pmadd_wd:
    case Intrinsic::x86_avx2_pmadd_wd:
      for (size_t J = 0; J < N; J += 2)
        Out.push_back(Two("add", Two("mul", Sx(X[J], 32), Sx(Y[J], 32)), Two("mul", Sx(X[J + 1], 32), Sx(Y[J + 1], 32))));
      return true;
    case Intrinsic::x86_sse2_pmulh_w:
    case Intrinsic::x86_avx2_pmulh_w: return MulHigh("sext");
    case Intrinsic::x86_sse2_pmulhu_w:
    case Intrinsic::x86_avx2_pmulhu_w: return MulHigh("zext");
    case Intrinsic::x86_ssse3_pmul_hr_sw_128:
    case Intrinsic::x86_avx2_pmul_hr_sw:
      return Each([&](size_t J) {
        int P = Two("lshr", Two("mul", Sx(X[J], 32), Sx(Y[J], 32)), K(32, 14));
        return Low(Two("lshr", Two("add", P, K(32, 1)), K(32, 1)), 16);
      });
    case Intrinsic::x86_sse2_pavg_b:
    case Intrinsic::x86_sse2_pavg_w:
    case Intrinsic::x86_avx2_pavg_b:
    case Intrinsic::x86_avx2_pavg_w:
      return Each([&](size_t J) {
        int Sum = Two("add", Two("add", Zx(X[J], 2 * W), Zx(Y[J], 2 * W)), K(2 * W, 1));
        return Low(Two("lshr", Sum, K(2 * W, 1)), W);
      });
    case Intrinsic::x86_sse2_packsswb_128:
    case Intrinsic::x86_sse2_packssdw_128:
    case Intrinsic::x86_avx2_packsswb:
    case Intrinsic::x86_avx2_packssdw: return Narrow(true);
    case Intrinsic::x86_sse2_packuswb_128:
    case Intrinsic::x86_sse41_packusdw:
    case Intrinsic::x86_avx2_packuswb:
    case Intrinsic::x86_avx2_packusdw: return Narrow(false);
    case Intrinsic::x86_ssse3_psign_b_128:
    case Intrinsic::x86_ssse3_psign_w_128:
    case Intrinsic::x86_ssse3_psign_d_128:
    case Intrinsic::x86_avx2_psign_b:
    case Intrinsic::x86_avx2_psign_w:
    case Intrinsic::x86_avx2_psign_d:
      return Each([&](size_t J) {
        int Zero = K(W, 0);
        return G.ite(Top(Y[J]), Two("sub", Zero, X[J]), G.ite(G.mk("eq", 1, {Y[J], Zero}), Zero, X[J]));
      });
    case Intrinsic::x86_sse2_pslli_w:
    case Intrinsic::x86_sse2_pslli_d:
    case Intrinsic::x86_sse2_pslli_q:
    case Intrinsic::x86_avx2_pslli_w:
    case Intrinsic::x86_avx2_pslli_d:
    case Intrinsic::x86_avx2_pslli_q: return ByImmediate("shl");
    case Intrinsic::x86_sse2_psrli_w:
    case Intrinsic::x86_sse2_psrli_d:
    case Intrinsic::x86_sse2_psrli_q:
    case Intrinsic::x86_avx2_psrli_w:
    case Intrinsic::x86_avx2_psrli_d:
    case Intrinsic::x86_avx2_psrli_q: return ByImmediate("lshr");
    case Intrinsic::x86_sse2_psrai_w:
    case Intrinsic::x86_sse2_psrai_d:
    case Intrinsic::x86_avx2_psrai_w:
    case Intrinsic::x86_avx2_psrai_d: return ByImmediate("ashr");
    case Intrinsic::x86_sse2_psll_w:
    case Intrinsic::x86_sse2_psll_d:
    case Intrinsic::x86_sse2_psll_q:
    case Intrinsic::x86_avx2_psll_w:
    case Intrinsic::x86_avx2_psll_d:
    case Intrinsic::x86_avx2_psll_q: return ByCount("shl");
    case Intrinsic::x86_sse2_psrl_w:
    case Intrinsic::x86_sse2_psrl_d:
    case Intrinsic::x86_sse2_psrl_q:
    case Intrinsic::x86_avx2_psrl_w:
    case Intrinsic::x86_avx2_psrl_d:
    case Intrinsic::x86_avx2_psrl_q: return ByCount("lshr");
    case Intrinsic::x86_sse2_psra_w:
    case Intrinsic::x86_sse2_psra_d:
    case Intrinsic::x86_avx2_psra_w:
    case Intrinsic::x86_avx2_psra_d: return ByCount("ashr");
    case Intrinsic::x86_avx2_psllv_d:
    case Intrinsic::x86_avx2_psllv_d_256:
    case Intrinsic::x86_avx2_psllv_q:
    case Intrinsic::x86_avx2_psllv_q_256: return ByLane("shl");
    case Intrinsic::x86_avx2_psrlv_d:
    case Intrinsic::x86_avx2_psrlv_d_256:
    case Intrinsic::x86_avx2_psrlv_q:
    case Intrinsic::x86_avx2_psrlv_q_256: return ByLane("lshr");
    case Intrinsic::x86_avx2_psrav_d:
    case Intrinsic::x86_avx2_psrav_d_256: return ByLane("ashr");
    case Intrinsic::x86_sse41_ptestz:
    case Intrinsic::x86_avx_ptestz_256:
      Out.push_back(Zx(Test(false), 32));
      return true;
    case Intrinsic::x86_sse41_ptestc:
    case Intrinsic::x86_avx_ptestc_256:
      Out.push_back(Zx(Test(true), 32));
      return true;
    case Intrinsic::x86_sse41_ptestnzc:
    case Intrinsic::x86_avx_ptestnzc_256:
      Out.push_back(Zx(G.land(G.lnot(Test(false)), G.lnot(Test(true))), 32));
      return true;
    default:
      return false;
    }
  }

  // Floating-point intrinsics, lane by lane. Nothing is computed here, not even on constants.
  bool evalIeee(const CallInst &C, Intrinsic::ID ID, ArrayRef<Nodes> A, Nodes &Out) {
    const char *Op = ieeeIntrinsic(ID);
    const unsigned Fl = Ieee | fastMath(C);
    SmallVector<unsigned, 8> W;
    if (!widths(C.getType(), W))
      return false;
    switch (ID) {
    case Intrinsic::vector_reduce_fadd: // from the start value on, one lane after the other. With `reassoc` LLVM may
    case Intrinsic::vector_reduce_fmul: // do it in another order, and the flag says so on each term.
      Out.push_back(A[0][0]);
      for (int X : A[1])
        Out[0] = G.mk(Op, W[0], {Out[0], X}, Fl);
      return true;
    case Intrinsic::vector_reduce_fmin:
    case Intrinsic::vector_reduce_fmax:
    case Intrinsic::vector_reduce_fminimum:
    case Intrinsic::vector_reduce_fmaximum:
      Out.push_back(A[0][0]);
      for (int X : ArrayRef<int>(A[0]).drop_front())
        Out[0] = G.mk(Op, W[0], {Out[0], X}, Fl);
      return true;
    case Intrinsic::x86_sse_max_ps:
    case Intrinsic::x86_sse2_max_pd:
    case Intrinsic::x86_avx_max_ps_256:
    case Intrinsic::x86_avx_max_pd_256:
    case Intrinsic::x86_sse_min_ps:
    case Intrinsic::x86_sse2_min_pd:
    case Intrinsic::x86_avx_min_ps_256:
    case Intrinsic::x86_avx_min_pd_256: { // the second operand if one is a NaN or both are zero
      auto Pred = StringRef(Op) == "max" ? CmpInst::FCMP_OGT : CmpInst::FCMP_OLT;
      for (size_t J = 0; J < A[0].size(); ++J)
        Out.push_back(G.ite(G.mk("fcmp", 1, {A[0][J], A[1][J]}, Ieee, int(Pred)), A[0][J], A[1][J]));
      return true;
    }
    default:
      for (size_t J = 0; J < W.size(); ++J) {
        SmallVector<int, 3> X;
        for (const Nodes &Y : A)
          X.push_back(Y[J]);
        Out.push_back(G.mk(Op, W[J], X, Fl));
      }
      return true;
    }
  }

  bool evalCall(const CallInst &C, Env &E, int Guard) {
    Reason R = classifyCall(C, tli());
    if (R.Code)
      return fail(E, R.Code, R.Detail, &C);
    Intrinsic::ID ID = C.getIntrinsicID();
    if (vectorLoad(ID)) {
      Nodes P;
      SmallVector<unsigned, 32> W;
      if (!E.Loop || !widths(C.getType(), W) || !operand(C.getArgOperand(0), E, P))
        return false;
      if (G.isFalse(Guard)) {
        E.Map[&C] = Nodes(W.size(), G.cst(W[0], 0));
        unreached(&C);
        return true;
      }
      Nodes Out = unpack(access(C, C.getArgOperand(0), P[0], 0, W.size() * W[0] / 8, Guard, -1, 1), W[0]);
      account(&C, "load", Out);
      E.Map[&C] = std::move(Out);
      return true;
    }
    if (vectorIntrinsic(ID) || ieeeIntrinsic(ID)) {
      SmallVector<Nodes, 3> A;
      Nodes Out;
      for (const Use &U : C.args()) {
        A.emplace_back();
        if (!operand(U.get(), E, A.back()))
          return false;
      }
      if (!(vectorIntrinsic(ID) ? evalVector(C, ID, A, Out) : evalIeee(C, ID, A, Out)))
        return fail(E, "unsupported_call", C.getCalledFunction()->getName(), &C);
      Barrier.insert(Out.begin(), Out.end());
      account(&C, "term", Out);
      E.Map[&C] = std::move(Out);
      return true;
    }
    if (auto *M = dyn_cast<MemIntrinsic>(&C))
      return E.Loop && evalBulk(*M, Guard);
    if (ID == Intrinsic::not_intrinsic) {
      std::optional<LibFunc> LF = memoryLibcall(C, tli());
      return E.Loop && LF && evalLibcall(C, *LF, Guard);
    }
    SmallVector<Nodes, 3> A;
    auto Lanes = [&](unsigned N) { // the first N arguments, each with the same number of lanes
      for (unsigned I = 0; I < N; ++I) {
        A.emplace_back();
        if (!operand(C.getArgOperand(I), E, A.back()) || A.back().size() != A[0].size())
          return false;
      }
      return true;
    };
    auto Args = [&](unsigned N) { return Lanes(N) && A[0].size() == 1; };
    auto Def = [&](Nodes N) {
      account(&C, "term", N);
      E.Map[&C] = std::move(N);
      return true;
    };
    auto Simple = [&](const char *Op, unsigned N) {
      if (!Lanes(N))
        return false;
      Nodes Out;
      for (size_t J = 0; J < A[0].size(); ++J) {
        SmallVector<int, 3> X;
        for (auto &Y : A)
          X.push_back(Y[J]);
        Out.push_back(G.mk(Op, G[X[0]].W, X));
      }
      return Def(Out);
    };
    auto Overflow = [&](const char *Op, const char *Ov) {
      if (!Lanes(2))
        return false;
      Nodes Out, Flags;
      for (size_t J = 0; J < A[0].size(); ++J) {
        Out.push_back(G.mk(Op, G[A[0][J]].W, {A[0][J], A[1][J]}));
        Flags.push_back(G.mk(Ov, 1, {A[0][J], A[1][J]}));
      }
      Out.append(Flags);
      return Def(Out);
    };
    auto Target = [&](Nodes N) {
      Barrier.insert(N.begin(), N.end());
      return Def(N);
    };
    switch (ID) {
    case Intrinsic::assume:
      if (!Args(1))
        return false;
      if (E.Loop) {
        Assumes.push_back({A[0][0], Guard});
        Uses.push_back({A[0][0], Guard});
      }
      for (unsigned I = 0; E.Loop && I < C.getNumOperandBundles(); ++I) {
        OperandBundleUse U = C.getOperandBundleAt(I);
        Nodes P;
        if (U.getTagName() == "nonnull" && U.Inputs.size() == 1 && operand(U.Inputs[0], E, P))
          Assumes.push_back({G.mk("ne", 1, {P[0], G.cst(64, 0)}), Guard});
      }
      account(&C, "assume", {A[0][0]});
      return true;
    case Intrinsic::lifetime_start:
    case Intrinsic::lifetime_end:
      account(&C, "lifetime");
      return true;
    case Intrinsic::experimental_noalias_scope_decl:
      account(&C, "noalias_scope");
      return true;
    case Intrinsic::dbg_declare:
    case Intrinsic::dbg_value:
    case Intrinsic::dbg_label:
    case Intrinsic::dbg_assign:
    case Intrinsic::donothing:
      account(&C, "debug");
      return true;
    case Intrinsic::prefetch:
    case Intrinsic::var_annotation:
      account(&C, "hint");
      return true;
    case Intrinsic::umin: return Simple("umin", 2);
    case Intrinsic::umax: return Simple("umax", 2);
    case Intrinsic::smin: return Simple("smin", 2);
    case Intrinsic::smax: return Simple("smax", 2);
    case Intrinsic::abs: return Simple("abs", 1);     // the poison flag only widens the source
    case Intrinsic::ctpop: return Simple("ctpop", 1);
    case Intrinsic::ctlz: return Simple("ctlz", 1);
    case Intrinsic::cttz: return Simple("cttz", 1);
    case Intrinsic::bswap: return Simple("bswap", 1);
    case Intrinsic::bitreverse: return Simple("bitreverse", 1);
    case Intrinsic::fshl: return Simple("fshl", 3);
    case Intrinsic::fshr: return Simple("fshr", 3);
    case Intrinsic::uadd_sat: return Simple("uadd_sat", 2);
    case Intrinsic::usub_sat: return Simple("usub_sat", 2);
    case Intrinsic::sadd_sat: return Simple("sadd_sat", 2);
    case Intrinsic::ssub_sat: return Simple("ssub_sat", 2);
    case Intrinsic::ushl_sat: return Simple("ushl_sat", 2);
    case Intrinsic::sshl_sat: return Simple("sshl_sat", 2);
    case Intrinsic::expect: return Simple("freeze", 1);
    // LLVM answers this after us, and what is no number yet can be one by then: is.constant(zext(is.constant(X))) is true,
    // since the inner answer is a number once it is given. So neither 0 nor 1 would be safe to write down, and the
    // answer is left open. What is claimed about the region then holds for both.
    case Intrinsic::is_constant: return Def({manifest(C) ? G.tru() : undefined(1, E.Loop)});
    case Intrinsic::expect_with_probability:
    case Intrinsic::annotation:
    case Intrinsic::ptr_annotation:
    case Intrinsic::launder_invariant_group:
    case Intrinsic::strip_invariant_group:
      return Lanes(1) && Def(A[0]); // the first argument, unchanged
    case Intrinsic::x86_sse42_crc32_32_8:
    case Intrinsic::x86_sse42_crc32_32_16:
    case Intrinsic::x86_sse42_crc32_32_32:
    case Intrinsic::x86_sse42_crc32_64_64:
      if (!Args(2)) // the 64-bit form ignores the top half of the state and clears it in the result
        return false;
      return Target({resize(G.mk("crc32c", 32, {resize(A[0][0], 32), A[1][0]}), C.getType()->getIntegerBitWidth())});
    case Intrinsic::uadd_with_overflow: return Overflow("add", "uadd_ov");
    case Intrinsic::usub_with_overflow: return Overflow("sub", "usub_ov");
    case Intrinsic::umul_with_overflow: return Overflow("mul", "umul_ov");
    case Intrinsic::sadd_with_overflow: return Overflow("add", "sadd_ov");
    case Intrinsic::ssub_with_overflow: return Overflow("sub", "ssub_ov");
    case Intrinsic::smul_with_overflow: return Overflow("mul", "smul_ov");
    case Intrinsic::ucmp:
    case Intrinsic::scmp: {
      if (!Lanes(2))
        return false;
      unsigned W = C.getType()->getScalarSizeInBits();
      bool S = ID == Intrinsic::scmp;
      Nodes Out;
      for (size_t J = 0; J < A[0].size(); ++J) {
        int Lt = G.mk(S ? "slt" : "ult", 1, {A[0][J], A[1][J]}), Gt = G.mk(S ? "sgt" : "ugt", 1, {A[0][J], A[1][J]});
        Out.push_back(G.ite(Lt, G.cst(APInt::getAllOnes(W)), G.ite(Gt, G.cst(W, 1), G.cst(W, 0))));
      }
      return Def(Out);
    }
    case Intrinsic::x86_addcarry_32:
    case Intrinsic::x86_addcarry_64:
    case Intrinsic::x86_subborrow_32:
    case Intrinsic::x86_subborrow_64: {
      // {i8 carry-out, iN result} = (i8 carry-in, iN a, iN b); any nonzero carry-in counts as one.
      if (!Lanes(3))
        return false;
      bool Sub = ID == Intrinsic::x86_subborrow_32 || ID == Intrinsic::x86_subborrow_64;
      unsigned W = G[A[1][0]].W;
      int Cin = G.mk("ne", 1, {A[0][0], G.cst(8, 0)});
      const char *Op = Sub ? "sub" : "add";
      int X = G.mk("zext", W + 1, {A[1][0]}), Y = G.mk("zext", W + 1, {A[2][0]});
      int Wide = G.mk(Op, W + 1, {G.mk(Op, W + 1, {X, Y}), G.mk("zext", W + 1, {Cin})});
      int Top = G.mk("trunc", 1, {G.mk("lshr", W + 1, {Wide, G.cst(W + 1, W)})});
      return Target({G.mk("zext", 8, {Top}), G.mk("trunc", W, {Wide})});
    }
    default:
      return fail(E, "unsupported_call", C.getCalledFunction()->getName(), &C);
    }
  }

  // First scalar component of the aggregate member selected by Idx, and its component count.
  bool member(Type *T, ArrayRef<unsigned> Idx, unsigned &First, unsigned &Count) {
    First = 0;
    for (unsigned I : Idx) {
      auto *ST = dyn_cast<StructType>(T);
      auto *AT = dyn_cast<ArrayType>(T);
      if (!ST && !AT)
        return false;
      for (unsigned J = 0; J < I; ++J) {
        SmallVector<unsigned, 2> W;
        if (!widths(ST ? ST->getElementType(J) : AT->getElementType(), W))
          return false;
        First += W.size();
      }
      T = ST ? ST->getElementType(I) : AT->getElementType();
    }
    SmallVector<unsigned, 2> W;
    if (!widths(T, W))
      return false;
    Count = W.size();
    return true;
  }

  bool evalInst(const Instruction &I, Env &E, int Guard) {
    if (G.full())
      return fail(E, "too_large", "term graph", &I);
    if (auto *C = dyn_cast<CallBase>(&I); C && E.Loop && Ctx && ordinary(*C, tli()))
      return callOut(*C, Guard);
    if (Reason R = classify(I, tli()); R.Code)
      return fail(E, R.Code, R.Detail, &I);
    if (isa<LoadInst>(I) || isa<StoreInst>(I))
      return evalMemory(I, E, Guard);
    if (auto *C = dyn_cast<CallInst>(&I))
      return evalCall(*C, E, Guard);

    SmallVector<unsigned, 2> W;
    if (!widths(I.getType(), W))
      return fail(E, typeReason(I.getType()), I.getOpcodeName(), &I);
    auto Def = [&](Nodes N, const char *R = "term") {
      account(&I, R, N);
      if (I.getType()->isPointerTy())
        Pointers.insert(N[0]);
      E.Map[&I] = std::move(N);
      return true;
    };
    SmallVector<Nodes, 3> A;
    // Applies one operator to every lane; the operands have as many lanes as the result or W says.
    auto EachLane = [&](const char *Op, bool Test, unsigned Flags) {
      Nodes N;
      for (size_t J = 0; J < W.size(); ++J) {
        SmallVector<int, 2> X;
        for (auto &Y : A)
          X.push_back(Y[J]);
        N.push_back(G.mk(Op, Test ? 1 : W[J], X, Flags));
      }
      return Def(N);
    };
    if (!isa<GetElementPtrInst>(I))
      for (const Value *O : I.operands()) {
        A.emplace_back();
        if (!operand(O, E, A.back()))
          return false;
      }
    if (const char *Op = ieeeOpcode(I.getOpcode())) {
      unsigned Fl = Ieee | fastMath(I) | (I.getOpcode() == Instruction::UIToFP && I.hasNonNeg() ? NNeg : 0u);
      auto *C = dyn_cast<FCmpInst>(&I);
      if (!C)
        return EachLane(Op, false, Fl);
      Nodes N;
      for (size_t J = 0; J < W.size(); ++J)
        N.push_back(C->getPredicate() == CmpInst::FCMP_TRUE    ? G.tru()
                    : C->getPredicate() == CmpInst::FCMP_FALSE ? G.fls()
                                                               : G.mk(Op, 1, {A[0][J], A[1][J]}, Fl, int(C->getPredicate())));
      return Def(N);
    }
    if (auto *B = dyn_cast<BinaryOperator>(&I)) {
      unsigned Fl = 0;
      if (auto *O = dyn_cast<OverflowingBinaryOperator>(B))
        Fl |= (O->hasNoUnsignedWrap() ? NUW : 0u) | (O->hasNoSignedWrap() ? NSW : 0u);
      if (auto *P = dyn_cast<PossiblyExactOperator>(B))
        Fl |= P->isExact() ? Exact : 0u;
      if (auto *D = dyn_cast<PossiblyDisjointInst>(B))
        Fl |= D->isDisjoint() ? Disjoint : 0u;
      const char *Op;
      switch (B->getOpcode()) {
      case Instruction::Add: Op = "add"; break;
      case Instruction::Sub: Op = "sub"; break;
      case Instruction::Mul: Op = "mul"; break;
      case Instruction::UDiv: Op = "udiv"; break;
      case Instruction::SDiv: Op = "sdiv"; break;
      case Instruction::URem: Op = "urem"; break;
      case Instruction::SRem: Op = "srem"; break;
      case Instruction::Shl: Op = "shl"; break;
      case Instruction::LShr: Op = "lshr"; break;
      case Instruction::AShr: Op = "ashr"; break;
      case Instruction::And: Op = "and"; break;
      case Instruction::Or: Op = "or"; break;
      case Instruction::Xor: Op = "xor"; break;
      default: return fail(E, "unsupported_op", I.getOpcodeName(), &I);
      }
      if (E.Loop && B->isIntDivRem())
        for (int X : A[1])
          Uses.push_back({X, Guard});
      return EachLane(Op, false, Fl);
    }
    switch (I.getOpcode()) {
    case Instruction::ICmp: {
      auto &C = cast<ICmpInst>(I);
      const char *Op;
      switch (C.getPredicate()) {
      case CmpInst::ICMP_EQ: Op = "eq"; break;
      case CmpInst::ICMP_NE: Op = "ne"; break;
      case CmpInst::ICMP_ULT: Op = "ult"; break;
      case CmpInst::ICMP_ULE: Op = "ule"; break;
      case CmpInst::ICMP_UGT: Op = "ugt"; break;
      case CmpInst::ICMP_UGE: Op = "uge"; break;
      case CmpInst::ICMP_SLT: Op = "slt"; break;
      case CmpInst::ICMP_SLE: Op = "sle"; break;
      case CmpInst::ICMP_SGT: Op = "sgt"; break;
      case CmpInst::ICMP_SGE: Op = "sge"; break;
      default: return fail(E, "unsupported_op", "icmp predicate", &I);
      }
      return EachLane(Op, true, C.hasSameSign() ? SameSign : 0u);
    }
    case Instruction::ZExt:
      return EachLane("zext", false, I.hasNonNeg() ? NNeg : 0u);
    case Instruction::SExt:
      return EachLane("sext", false, 0);
    case Instruction::Trunc: {
      auto &T = cast<TruncInst>(I);
      return EachLane("trunc", false, (T.hasNoUnsignedWrap() ? NUW : 0u) | (T.hasNoSignedWrap() ? NSW : 0u));
    }
    case Instruction::PtrToInt:
    case Instruction::PtrToAddr:
    case Instruction::IntToPtr:
      return Def({resize(A[0][0], W[0])});
    case Instruction::BitCast: { // lane 0 is the low end, x86 is little-endian
      unsigned From = G[A[0][0]].W, Unit = From * unsigned(A[0].size());
      if (Unit != W[0] * W.size())
        return fail(E, "unsupported_op", "bitcast", &I);
      if (Unit > MaxBits) // too wide for one term: in pieces of the wider lanes
        Unit = std::max(From, W[0]);
      if (Unit % From || Unit % W[0])
        return fail(E, "vector_op", "bitcast", &I);
      Nodes N;
      for (size_t J = 0; J < A[0].size(); J += Unit / From)
        N.append(unpack(pack(ArrayRef<int>(A[0]).slice(J, Unit / From)), W[0]));
      return Def(N);
    }
    case Instruction::ExtractElement: {
      auto *C = dyn_cast<ConstantInt>(I.getOperand(1));
      if (uint64_t K = C ? C->getLimitedValue() : 0; C)
        return Def({K < A[0].size() ? A[0][K] : undefined(W[0], E.Loop)});
      // An index past the end gives poison, and so does this term then: one of the two flags is violated, or
      // the last shift is too long.
      unsigned Total = W[0] * unsigned(A[0].size()), IW = G[A[1][0]].W;
      int At = IW > Total ? G.mk("trunc", Total, {A[1][0]}, NUW) : resize(A[1][0], Total);
      At = G.mk("mul", Total, {At, G.cst(Total, W[0])}, NUW);
      return Def({G.mk("trunc", W[0], {G.mk("lshr", Total, {pack(A[0]), At})})});
    }
    case Instruction::InsertElement: {
      auto *C = dyn_cast<ConstantInt>(I.getOperand(2));
      Nodes N = A[0];
      if (!C) { // past the end LLVM promises nothing. Here nothing is replaced then.
        for (size_t J = 0; J < N.size(); ++J)
          N[J] = G.ite(G.mk("eq", 1, {A[2][0], G.cst(G[A[2][0]].W, J)}), A[1][0], N[J]);
        return Def(N);
      }
      if (uint64_t K = C->getLimitedValue(); K < N.size())
        N[K] = A[1][0];
      else
        for (int &X : N)
          X = undefined(W[0], E.Loop);
      return Def(N);
    }
    case Instruction::ShuffleVector: {
      Nodes N;
      for (int K : cast<ShuffleVectorInst>(I).getShuffleMask())
        N.push_back(K < 0                       ? undefined(W[0], E.Loop)
                    : size_t(K) < A[0].size() ? A[0][size_t(K)]
                                              : A[1][size_t(K) - A[0].size()]);
      return Def(N);
    }
    case Instruction::Freeze: {
      Nodes N;
      for (int X : A[0])
        N.push_back(G.mk("freeze", G[X].W, {X}));
      return Def(N);
    }
    case Instruction::Select: {
      Nodes N;
      for (unsigned J = 0; J < W.size(); ++J)
        N.push_back(G.ite(A[0][A[0].size() == 1 ? 0 : J], A[1][J], A[2][J], sink().Float ? fastMath(I) : 0));
      return Def(N);
    }
    case Instruction::GetElementPtr: {
      auto &GEP = cast<GEPOperator>(I);
      Nodes B;
      int Off;
      if (!operand(GEP.getPointerOperand(), E, B))
        return false;
      if (!gepOffset(GEP, E, Off))
        return fail(E, "unsupported_op", "getelementptr", &I);
      return Def({G.mk("gep", 64, {B[0], Off}, gepFlags(GEP))}, "address");
    }
    case Instruction::ExtractValue: {
      unsigned First, Count;
      if (!member(I.getOperand(0)->getType(), cast<ExtractValueInst>(I).getIndices(), First, Count) ||
          First + Count > A[0].size())
        return fail(E, "aggregate_value", I.getOpcodeName(), &I);
      return Def(Nodes(A[0].begin() + First, A[0].begin() + First + Count));
    }
    case Instruction::InsertValue: {
      unsigned First, Count;
      if (!member(I.getType(), cast<InsertValueInst>(I).getIndices(), First, Count) ||
          First + Count > A[0].size() || A[1].size() != Count)
        return fail(E, "aggregate_value", I.getOpcodeName(), &I);
      Nodes N = A[0];
      std::copy(A[1].begin(), A[1].end(), N.begin() + First);
      return Def(N);
    }
    default:
      return fail(E, "unsupported_op", I.getOpcodeName(), &I);
    }
  }

  // -- calls to functions of the same module --------------------------------------------------

  // How a call is taken in: the body in place of it, one step, or for some reason not at all.
  Reason plan(const CallBase &C, Callee *&X, bool &Inline) {
    if (Reason R = Ctx->judge(C, tli(), X); R.Code)
      return R;
    bool Once = !L && !LI.getLoopFor(site(&C)->getParent());
    Inline = Ctx->small(*X) && X->Own <= Budget && (!X->Allocas || (Once && !Stacks.contains(X)));
    if (!Inline && !Ctx->step(*X))
      return {"incomplete_callee", (X->Fn->getName() + ": " + X->Why).str()};
    if (auto *Inv = dyn_cast<InvokeInst>(&C); Inv && (Inline ? X->Panics : X->CanPanic) && !cold().contains(Inv->getUnwindDest()))
      return {"unsupported_call", ("invoke with a handler " + X->Fn->getName()).str()};
    return {};
  }
  bool callOut(const CallBase &C, int Guard) {
    Callee *X;
    bool Inline;
    if (Reason R = plan(C, X, Inline); R.Code) {
      reject(R.Code, R.Detail, &C);
      return false;
    }
    UsesInner = true; // one instruction, many terms; and a guard that changes within a block
    return Inline ? inlineCall(C, *X, Guard) : stepCall(C, *X, Guard);
  }
  // The guard of what follows the instruction just evaluated.
  int past(int Guard) {
    int R = After < 0 ? Guard : After;
    After = -1;
    return R;
  }
  bool actsOnUnwind(const CallBase &C) {
    auto *Inv = dyn_cast<InvokeInst>(&C);
    return Inv && panic(Inv->getUnwindDest()).Effects;
  }
  // A panic in a called function. It leaves F as well, through whatever cleans up on the way.
  void thrown(const CallBase &C, int Cond, std::string Callee, bool Acts) {
    ExitEdge X{C.getParent(), nullptr, Cond, Ord++, {}};
    X.Callee = std::move(Callee);
    X.Acts = Acts || actsOnUnwind(C);
    for (const Frame *Fr = Cur; Fr; Fr = Fr->Up)
      X.Acts |= actsOnUnwind(*Fr->Call);
    const Instruction *At = site(&C);
    X.Thrown = cast<CallBase>(At);
    X.From = At->getParent();
    Exits.push_back(std::move(X));
  }

  struct Returned {
    int Guard;
    Nodes Values;
  };

  // The body in place of the call. Exactly one return is reached, unless the function panics: every edge
  // into a panic path is an exit of this region, and what follows the call runs only if none was taken.
  bool inlineCall(const CallBase &C, Callee &X, int Guard) {
    const Function &H = *X.Fn;
    std::vector<Nodes> Args;
    for (const Argument &P : H.args()) {
      Args.emplace_back();
      if (!P.use_empty() && !operand(C.getArgOperand(P.getArgNo()), Body, Args.back()))
        return false;
    }
    for (const Argument &P : H.args()) {
      Actual[&P] = C.getArgOperand(P.getArgNo());
      if (P.use_empty())
        Body.Map.erase(&P);
      else
        Body.Map[&P] = Args[P.getArgNo()];
      promised(&P, P.hasAttribute(Attribute::NoUndef), Args[P.getArgNo()], Guard);
    }
    unsigned Depth = 1;
    for (const Frame *Fr = Cur; Fr; Fr = Fr->Up)
      ++Depth;
    InlinedCalls.push_back({InstId.lookup(site(&C)), &X, Depth});
    Budget -= std::min(Budget, X.Own);
    if (X.Allocas)
      Stacks.insert(&X);
    size_t Before = Exits.size();
    std::vector<Returned> Ends;
    Frame Fr{&C, &X, Cur, {}};
    Cur = &Fr;
    bool Ok = evalBody(X.Order, Guard, Ends);
    if (Ok)
      for (const BasicBlock *B : X.Order)
        for (const Instruction &I : *B)
          if (!X.Cold.contains(B) && !Fr.Done.contains(&I)) {
            reject("unhandled_instruction", I.getOpcodeName(), &I);
            Ok = false;
          }
    Cur = Fr.Up;
    if (!Ok)
      return false;
    Nodes Out;
    SmallVector<unsigned, 2> W;
    if (!C.getType()->isVoidTy() && !widths(C.getType(), W))
      return fail(Body, typeReason(C.getType()), "result of a call", &C);
    SmallVector<int, 4> Back;
    for (const Returned &E : reverse(Ends)) {
      Back.push_back(E.Guard);
      for (size_t J = 0; J < E.Values.size(); ++J)
        if (Out.size() <= J)
          Out.push_back(E.Values[J]);
        else
          Out[J] = G.ite(E.Guard, E.Values[J], Out[J]);
    }
    for (size_t J = Out.size(); J < W.size(); ++J)
      Out.push_back(G.cst(W[J], 0)); // it always panics, or is not called at all
    if (Exits.size() != Before)
      After = G.lor(Back);
    define(C, "inlined_call", Out);
    return true;
  }
  void define(const CallBase &C, const char *R, const Nodes &Out) {
    account(&C, R, Out);
    if (Out.empty())
      return;
    if (C.getType()->isPointerTy())
      Pointers.insert(Out[0]);
    Body.Map[&C] = Out;
  }

  // The call as one step: whatever the contract of the function says happens. Here its results are
  // unknown, memory it may write is unknown afterwards, and it may panic if the function can.
  bool stepCall(const CallBase &C, Callee &X, int Guard) {
    const Function &H = *X.Fn;
    LoopCall Call;
    Call.Fn = &X;
    for (const Argument &P : H.args()) {
      const Value *V = C.getArgOperand(P.getArgNo());
      Nodes N;
      if (!operand(V, Body, N))
        return false;
      Call.Args.append(N);
      Call.ArgObjects.push_back(V->getType()->isPointerTy() ? stable(V) : nullptr);
    }
    bool Dead = G.isFalse(Guard);
    Nodes Out;
    for (unsigned W : X.Returns)
      Out.push_back(Dead ? G.cst(W, 0) : G.leaf("call_out", W, CallLeaves++, false));
    define(C, Dead ? "hint" : "call", Out);
    if (Dead)
      return true;
    Effect E = effect(C, "fn_call", Guard);
    E.InnerCopy = true;
    E.Kind = "child";
    E.Call = int(Calls.size());
    for (const ChildInfo::Access &A : X.Memory) {
      const Value *Obj = A.Ptr;
      if (auto *P = dyn_cast_or_null<Argument>(Obj))
        Obj = Call.ArgObjects[P->getArgNo()];
      if (A.Reads && !is_contained(Call.Reads, Obj))
        Call.Reads.push_back(Obj);
      if (A.Writes && !is_contained(Call.Writes, Obj))
        Call.Writes.push_back(Obj);
    }
    E.Store = !Call.Writes.empty();
    Effects.push_back(std::move(E));
    Call.Returns = Out;
    Call.Conds = {Guard};
    if (X.CanPanic) {
      int Sel = G.leaf("call_exit", 1, CallLeaves++, false); // comes back
      Call.Selectors = {Sel};
      Call.Conds = {G.land(Guard, Sel), G.land(Guard, G.lnot(Sel))};
      thrown(C, Call.Conds[1], X.PanicCallee, X.PanicActs);
      After = Call.Conds[0];
    }
    promised(&C, C.hasRetAttr(Attribute::NoUndef), Out, After < 0 ? Guard : After);
    Calls.push_back(std::move(Call));
    return true;
  }

  // -- control flow -------------------------------------------------------------------------

  int Ord = 0;
  using Edge = std::pair<const BasicBlock *, const BasicBlock *>;
  DenseMap<Edge, int> EdgeCond, OuterEdge;
  DenseMap<const Loop *, std::vector<BasicBlock *>> RpoCache;

  const std::vector<BasicBlock *> &rpo(Loop *X) {
    auto &V = RpoCache[X];
    if (V.empty()) {
      LoopBlocksDFS D(X);
      D.perform(&LI);
      V.assign(D.beginRPO(), D.endRPO());
    }
    return V;
  }

  // Conditions of the outgoing edges of B, given that B is reached under Guard.
  bool terminator(const BasicBlock *B, int Guard, Env &E, DenseMap<Edge, int> &Edges) {
    const Instruction *T = B->getTerminator();
    SmallMapVector<const BasicBlock *, SmallVector<int, 4>, 4> Out;
    if (isa<UncondBrInst>(T)) {
      Out[T->getSuccessor(0)].push_back(Guard);
    } else if (auto *Br = dyn_cast<CondBrInst>(T)) {
      Nodes C;
      if (!operand(Br->getCondition(), E, C))
        return false;
      if (E.Loop)
        Uses.push_back({C[0], Guard});
      Out[Br->getSuccessor(0)].push_back(G.land(Guard, C[0]));
      Out[Br->getSuccessor(1)].push_back(G.land(Guard, G.lnot(C[0])));
    } else if (auto *S = dyn_cast<SwitchInst>(T)) {
      Nodes C;
      if (!operand(S->getCondition(), E, C))
        return false;
      if (E.Loop)
        Uses.push_back({C[0], Guard});
      int None = Guard;
      for (auto &Case : S->cases()) {
        int Eq = G.mk("eq", 1, {C[0], G.cst(Case.getCaseValue()->getValue())});
        Out[Case.getCaseSuccessor()].push_back(G.land(Guard, Eq));
        None = G.land(None, G.lnot(Eq));
      }
      Out[S->getDefaultDest()].push_back(None);
    } else if (auto *Inv = dyn_cast<InvokeInst>(T); Inv && E.Loop && Ctx) {
      // Where it lands after a panic is a cleanup that ends in another one (see plan), so that way out is
      // the panic itself.
      if (!evalInst(*Inv, E, Guard))
        return false;
      Out[Inv->getNormalDest()].push_back(past(Guard));
      Out[Inv->getUnwindDest()].push_back(G.fls());
    } else {
      return fail(E, "unsupported_terminator", T->getOpcodeName(), T);
    }
    bool Leaves = false;
    for (auto &[To, Conds] : Out) {
      int C = G.lor(Conds);
      Edges[{B, To}] = C;
      if (E.Loop && leaves(To)) {
        Leaves = true;
        if (G.isFalse(C))
          continue;
        if (Cur) {
          Panic P = panic(To);
          const Frame *Here = Cur;
          Cur = Cur->Up; // the call that led here is what does not come back
          thrown(*Here->Call, C, P.Callee, P.Effects);
          Cur = const_cast<Frame *>(Here);
        } else {
          Exits.push_back({B, To, C, Ord++, {}});
        }
      }
    }
    if (!isa<InvokeInst>(T))
      account(T, Leaves ? "exit" : "branch");
    return true;
  }

  // Value of a phi given the conditions of its incoming edges. Exactly one edge is taken.
  bool mergePhi(const PHINode &P, ArrayRef<std::pair<const BasicBlock *, int>> In, Env &E, Nodes &Out) {
    bool First = true, Dead = all_of(In, [&](auto &X) { return G.isFalse(X.second); });
    const unsigned Fl = sink().Float ? fastMath(P) : 0;
    for (auto It = In.rbegin(); It != In.rend(); ++It) {
      Nodes V;
      if (!Dead && G.isFalse(It->second))
        continue; // the value on an edge that is never taken does not matter
      if (!operand(P.getIncomingValueForBlock(It->first), E, V))
        return false;
      if (First)
        Out = V;
      else
        for (size_t J = 0; J < V.size(); ++J)
          Out[J] = G.ite(It->second, V[J], Out[J], Fl);
      First = false;
    }
    return !First;
  }

  bool evalBlock(const BasicBlock *B, int Guard) {
    for (const Instruction &I : *B) {
      if (isa<PHINode>(I) || I.isTerminator())
        continue;
      if (!evalInst(I, Body, Guard))
        return false;
      Guard = past(Guard);
    }
    return terminator(B, Guard, Body, EdgeCond);
  }

  // A whole function, F itself or an inlined one, entered under Entry. Panic paths are not followed: each
  // edge into one is an exit. Loops of F are steps, an inlined function has none. The returns of F are
  // exits, those of an inlined function go to Ends.
  bool evalBody(ArrayRef<const BasicBlock *> Order, int Entry, std::vector<Returned> &Ends) {
    for (const BasicBlock *B : Order) {
      if (cold().contains(B) || Skip.contains(B))
        continue;
      const Piece *Part = Cur || !Seg ? nullptr : &Seg->Pieces[Seg->At.lookup(B)];
      if (Loop *Y = Cur || Part ? nullptr : LI.getLoopFor(B)) {
        if (Y->getHeader() == B && !Y->getParentLoop() && !innerLoop(Y))
          return false;
        continue;
      }
      int Guard = Entry;
      if (Part ? B != Order[0] : !B->isEntryBlock()) {
        SmallVector<std::pair<const BasicBlock *, int>, 4> In;
        if (!incoming(B, nullptr, nullptr, In, Guard) || !setPhis(B, In, "merge"))
          return false;
      }
      for (const Instruction &I : make_range(Part ? Part->First->getIterator() : B->begin(), Part && Part->Stop ? Part->Stop->getIterator() : B->end())) {
        if (isa<PHINode>(I) || I.isTerminator())
          continue;
        if (isa<AllocaInst>(I) && Part)
          continue;
        if (isa<AllocaInst>(I)) {
          int N = G.leaf("opaque", 64, int(Opaque.size()), true);
          Opaque.push_back({"alloca", &I});
          Pointers.insert(N);
          Body.Map[&I] = {N};
          account(&I, "alloca", {N});
          continue;
        }
        if (!evalInst(I, Body, Guard)) {
          if (Part && !Unaccounted.empty() && Unaccounted.back().first < 0) // it can be left out next time
            Unaccounted.back().first = InstId.lookup(&I);
          return false;
        }
        Guard = past(Guard);
      }
      if (Part && Part->Stop) {
        if (!G.isFalse(Guard)) {
          Exits.push_back({B, nullptr, Guard, Ord++, {}});
          Exits.back().Stop = Part->Stop;
        }
        continue;
      }
      auto *R = dyn_cast<ReturnInst>(B->getTerminator());
      if (!R) {
        if (!terminator(B, Guard, Body, EdgeCond))
          return false;
        continue;
      }
      Nodes V;
      if (R->getReturnValue() && !operand(R->getReturnValue(), Body, V))
        return false;
      account(R, "return", V);
      if (G.isFalse(Guard))
        continue;
      if (Cur)
        Ends.push_back({Guard, V});
      else
        Exits.push_back({B, nullptr, Guard, Ord++, V});
    }
    return true;
  }

  bool incoming(const BasicBlock *B, const Loop *Within, const Loop *NotWithin,
                SmallVectorImpl<std::pair<const BasicBlock *, int>> &In, int &Guard) {
    SmallPtrSet<const BasicBlock *, 4> Seen;
    SmallVector<int, 4> Conds;
    for (const BasicBlock *P : predecessors(B)) {
      if ((Within ? !Within->contains(P) : !reached(P)) || (NotWithin && NotWithin->contains(P)) || Skip.contains(P) ||
          !Seen.insert(P).second)
        continue;
      auto It = EdgeCond.find({P, B});
      if (It == EdgeCond.end()) {
        reject("irreducible_cfg", "");
        return false;
      }
      In.push_back({P, It->second});
      Conds.push_back(It->second);
    }
    Guard = G.lor(Conds);
    return true;
  }

  bool setPhis(const BasicBlock *B, ArrayRef<std::pair<const BasicBlock *, int>> In, const char *R) {
    SmallVector<std::pair<const PHINode *, Nodes>, 4> New; // phis of a block are assigned in parallel
    for (const PHINode &P : B->phis()) {
      SmallVector<unsigned, 2> W;
      Nodes V;
      if (!widths(P.getType(), W)) {
        reject(typeReason(P.getType()), "phi", &P);
        return false;
      }
      if (!mergePhi(P, In, Body, V))
        return false;
      New.push_back({&P, V});
    }
    for (auto &[P, V] : New) {
      account(P, R, V);
      if (P->getType()->isPointerTy())
        Pointers.insert(V[0]);
      Body.Map[P] = V;
    }
    return true;
  }

  bool evalIteration(Loop *X, int HeaderGuard) {
    for (BasicBlock *B : rpo(X)) {
      if (Skip.contains(B))
        continue;
      Loop *In = LI.getLoopFor(B);
      if (In != X) {
        while (In->getParentLoop() != X)
          In = In->getParentLoop();
        if (In->getHeader() == B && !innerLoop(In))
          return false;
        continue;
      }
      int Guard = HeaderGuard;
      if (B != X->getHeader()) {
        SmallVector<std::pair<const BasicBlock *, int>, 4> Preds;
        if (!incoming(B, X, nullptr, Preds, Guard) || !setPhis(B, Preds, "merge"))
          return false;
      }
      if (!evalBlock(B, Guard))
        return false;
    }
    return true;
  }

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
  Checkpoint save() {
    return {G.N.size(),     Effects.size(), Exits.size(), Assumes.size(), Uses.size(), Calls.size(), Inlined.size(),
            LiveIns.size(), Unaccounted.size(), InlinedCalls.size(), Budget, Ord, CallLeaves, Body.Map, EdgeCond, Role, RoleNodes};
  }
  void restore(Checkpoint &&C) {
    int Mark = int(C.Graph);
    G.rollback(C.Graph);
    Effects.resize(C.Effects);
    Exits.erase(Exits.begin() + long(C.Exits), Exits.end());
    Assumes.resize(C.Assumes);
    Uses.resize(C.Uses);
    Calls.erase(Calls.begin() + long(C.Calls), Calls.end());
    Inlined.resize(C.Inlined);
    LiveIns.erase(LiveIns.begin() + long(C.LiveIns), LiveIns.end());
    Unaccounted.resize(C.Unaccounted);
    InlinedCalls.resize(C.InlinedCalls);
    Budget = C.Budget;
    After = -1;
    Ord = C.Ord;
    CallLeaves = C.CallLeaves;
    Body.Map = std::move(C.Map);
    EdgeCond = std::move(C.EdgeCond);
    Role = std::move(C.Role);
    RoleNodes = std::move(C.RoleNodes);
    // Node numbers from Mark on will be given out again.
    UndefBelow.resize(std::min(UndefBelow.size(), C.Graph));
    auto Stale = [&](int N) { return N >= Mark; };
    auto Purge = [&](auto &Set) {
      SmallVector<int, 32> Drop;
      for (int N : Set)
        if (Stale(N))
          Drop.push_back(N);
      for (int N : Drop)
        Set.erase(N);
    };
    Purge(Pointers);
    Purge(Barrier);
    SmallVector<int, 32> Drop;
    for (auto &[N, X] : PackOf)
      if (Stale(N) || any_of(X.second, Stale))
        Drop.push_back(N);
    for (int N : Drop)
      PackOf.erase(N);
    Drop.clear();
    for (auto &[N, X] : PartOf)
      if (Stale(N) || Stale(X.Whole))
        Drop.push_back(N);
    for (int N : Drop)
      PartOf.erase(N);
  }

  // A loop inside the region: run it if it is short and its trip count is fixed, else refer to its
  // own contract.
  bool innerLoop(Loop *Y) {
    bool Small = true;
    for (Loop *S : Y->getLoopsInPreorder()) {
      unsigned T = SE->getSmallConstantTripCount(S);
      Small &= T && T <= MaxInnerTrip;
    }
    if (Small) {
      Checkpoint C = save();
      if (inlineInner(Y))
        return true;
      restore(std::move(C));
    }
    return callChild(Y);
  }

  // One execution of an inner loop stands for whatever its contract says. Its results are fresh
  // unknowns, one exit is taken, and memory it may write is unknown afterwards. That is all the
  // parent claims; the child's own claims are checked on the child.
  bool callChild(Loop *Y) {
    const BasicBlock *H = Y->getHeader();
    auto It = Children.find(Y);
    if (It == Children.end() || !It->second.Complete) {
      reject("incomplete_child_loop", It == Children.end() ? "" : Twine(It->second.Id), &H->front());
      return false;
    }
    const ChildInfo &Info = It->second;
    SmallVector<std::pair<const BasicBlock *, int>, 4> In;
    int Guard;
    if (!incoming(H, L, Y, In, Guard))
      return false;
    LoopCall Call;
    Call.Child = &Info;
    for (const LiveIn &X : Info.Ins) {
      Nodes N;
      if (X.PhiEntry ? !mergePhi(*cast<PHINode>(X.V), In, Body, N) : !operand(X.V, Body, N))
        return false;
      Call.Args.push_back(N[X.Comp]);
    }
    bool Dead = G.isFalse(Guard);
    if (!Dead) {
      Effect E = effect(H->front(), "loop_call", Guard);
      E.InnerCopy = true;
      E.Kind = "child";
      E.Call = int(Calls.size());
      for (const ChildInfo::Access &A : Info.Memory) {
        const Value *Obj = A.Ptr ? stable(A.Ptr) : nullptr;
        if (A.Reads && !is_contained(Call.Reads, Obj))
          Call.Reads.push_back(Obj);
        if (A.Writes && !is_contained(Call.Writes, Obj))
          Call.Writes.push_back(Obj);
      }
      E.Store = !Call.Writes.empty();
      Effects.push_back(std::move(E));
    }
    // Exactly one exit is taken: the first whose selector is set, else the last one.
    SmallVector<Loop::Edge, 4> Leaving;
    Y->getExitEdges(Leaving);
    for (auto &Ed : Leaving)
      EdgeCond[{Ed.first, Ed.second}] = G.fls();
    int Rest = Guard;
    for (size_t K = 0; K < Info.Exits.size(); ++K) {
      ExitEdge X = Info.Exits[K];
      int Taken = Rest;
      if (K + 1 < Info.Exits.size() && !Dead) {
        int Sel = G.leaf("call_exit", 1, CallLeaves++, false);
        Call.Selectors.push_back(Sel);
        Taken = G.land(Rest, Sel);
        Rest = G.land(Rest, G.lnot(Sel));
      }
      Call.Conds.push_back(Taken);
      if (!X.Thrown)
        EdgeCond[{X.From, X.To}] = Taken;
      if ((X.Thrown || leaves(X.To)) && !Dead) {
        X.Cond = Taken;
        X.Ord = Ord++;
        Exits.push_back(std::move(X));
      }
    }
    for (auto &[I, Theirs] : Info.Outs) {
      Nodes N;
      for (int X : Theirs) {
        SmallVector<unsigned, 2> W;
        widths(I->getType(), W);
        unsigned Bits = W[N.size()];
        N.push_back(Dead ? G.cst(Bits, 0) : G.leaf("call_out", Bits, CallLeaves++, false));
        if (!Dead)
          Call.Outs.push_back({N.back(), X});
      }
      if (I->getType()->isPointerTy())
        Pointers.insert(N[0]);
      Body.Map[I] = N;
    }
    for (const BasicBlock *B : Y->blocks())
      for (const Instruction &I : *B)
        account(&I, "child");
    if (!Dead)
      Calls.push_back(std::move(Call));
    return true;
  }

  // Inline an inner loop by running it. Its trip count is not taken from SCEV: iteration stops when
  // the back-edge condition folds to false, and any earlier possible exit is a rejection.
  bool inlineInner(Loop *Y) {
    const BasicBlock *H = Y->getHeader();
    SmallVector<std::pair<const BasicBlock *, int>, 4> In;
    int Guard;
    if (!incoming(H, L, Y, In, Guard) || !setPhis(H, In, "inner_phi"))
      return false;
    SmallVector<BasicBlock *, 2> Latches;
    Y->getLoopLatches(Latches);
    SmallVector<Loop::Edge, 4> Leaving;
    Y->getExitEdges(Leaving);
    for (unsigned Trip = 1;; ++Trip) {
      if (!evalIteration(Y, Guard))
        return false;
      In.clear();
      SmallVector<int, 4> Conds;
      for (BasicBlock *B : Latches) {
        In.push_back({B, EdgeCond.lookup({B, H})});
        Conds.push_back(In.back().second);
      }
      int Again = G.lor(Conds);
      if (G.isFalse(Again)) {
        Inlined.push_back({H, Trip});
        return true;
      }
      for (auto &Ed : Leaving)
        if (!G.isFalse(EdgeCond.lookup({Ed.first, Ed.second}))) {
          reject("nested_loop", "inner trip count depends on data");
          return false;
        }
      if (Trip >= MaxInnerTrip) {
        reject("nested_loop", "inner trip count over limit");
        return false;
      }
      if (!setPhis(H, In, "inner_phi"))
        return false;
      Guard = Again;
    }
  }

  // -- SCEV, affine forms -------------------------------------------------------------------

  DenseMap<const SCEV *, int> ScevMemo;
  int iter(unsigned W) { return resize(G.leaf("iter", 64, -1, false), W); }

  int scevNode(const SCEV *S) {
    auto It = ScevMemo.find(S);
    if (It != ScevMemo.end())
      return It->second;
    int R = scevNodeImpl(S);
    ScevMemo[S] = R;
    return R;
  }
  int scevNodeImpl(const SCEV *S) {
    if (G.full() || isa<SCEVCouldNotCompute>(S))
      return -1;
    Type *T = S->getType();
    unsigned W = T->isPointerTy() ? 64 : T->getIntegerBitWidth();
    if (W > 128)
      return -1;
    auto Chain = [&](const char *Op) {
      int R = -1;
      for (const SCEV *O : S->operands()) {
        int X = scevNode(O);
        if (X < 0)
          return -1;
        R = R < 0 ? X : G.mk(Op, W, {R, X});
      }
      return R;
    };
    switch (S->getSCEVType()) {
    case scConstant: return G.cst(cast<SCEVConstant>(S)->getAPInt());
    case scTruncate:
    case scZeroExtend:
    case scSignExtend: {
      int X = scevNode(cast<SCEVCastExpr>(S)->getOperand());
      return X < 0 ? -1
                   : G.mk(S->getSCEVType() == scTruncate     ? "trunc"
                          : S->getSCEVType() == scZeroExtend ? "zext"
                                                             : "sext",
                          W, {X});
    }
    case scPtrToAddr:
    case scPtrToInt: {
      int X = scevNode(cast<SCEVCastExpr>(S)->getOperand());
      return X < 0 ? -1 : resize(X, W);
    }
    case scAddExpr: return Chain("add");
    case scMulExpr: return Chain("mul");
    case scUMaxExpr: return Chain("umax");
    case scSMaxExpr: return Chain("smax");
    case scUMinExpr:
    case scSequentialUMinExpr: return Chain("umin");
    case scSMinExpr: return Chain("smin");
    case scUDivExpr: return Chain("udiv");
    case scAddRecExpr: {
      auto *AR = cast<SCEVAddRecExpr>(S);
      if (AR->getLoop() != L || !AR->isAffine())
        return -1;
      int A = scevNode(AR->getStart()), B = scevNode(AR->getStepRecurrence(*SE));
      return A < 0 || B < 0 ? -1 : G.mk("add", W, {A, G.mk("mul", W, {B, iter(W)})});
    }
    case scUnknown: {
      const Value *V = cast<SCEVUnknown>(S)->getValue();
      Nodes N;
      if (varies(V))
        return -1;
      if (auto *C = dyn_cast<Constant>(V)) {
        Env Quiet{false};
        return constant(C, Quiet, N) && N.size() == 1 ? N[0] : -1;
      }
      SmallVector<unsigned, 2> Ws;
      if (!widths(V->getType(), Ws) || Ws.size() != 1)
        return -1;
      return liveIn(V, N) ? N[0] : -1;
    }
    default:
      return -1;
    }
  }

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
  bool flagsHold(int N) {
    SmallVector<int, 8> Have;
    for (auto &[X, When] : Facts) {
      if (X != N)
        continue;
      if (G.isTrue(When) || When == Now)
        return true;
      if (Now < 0)
        continue;
      if (Have.empty())
        Have = conjuncts({Now});
      if (all_of(conjuncts({When}), [&](int C) { return is_contained(Have, C); }))
        return true;
    }
    return false;
  }

  // Self: a phi that may appear as an atom of its own. Expand: replace live-ins by definitions.
  // Any: values that change during the loop may be atoms too.
  bool linear(int N, Linear &Out, int Self, bool Expand, bool Any = false, unsigned Depth = 0) {
    const Node X = G[N]; // a copy, terms are added below
    Out = Linear(X.W);
    if (X.W > 64 || X.W < 8 || Depth > 64)
      return false;
    StringRef Op = X.Op;
    APInt One(X.W, 1);
    auto Sub = [&](int M, Linear &R) { return linear(M, R, Self, Expand, Any, Depth + 1); };
    if (Op == "const") {
      Out.K = X.V;
      return true;
    }
    if (Op == "iter" || (Op == "trunc" && StringRef(G[X.A[0]].Op) == "iter")) {
      Out.Step = One;
      return true;
    }
    if (Op == "add" || Op == "gep" || Op == "sub" || (Op == "or" && (X.Flags & Disjoint))) {
      Linear A, B;
      if (!Sub(X.A[0], A) || !Sub(X.A[1], B))
        return false;
      Out.add(A, One);
      Out.add(B, Op == "sub" ? -One : One);
      return true;
    }
    if ((Op == "mul" || Op == "shl") && G.isConst(X.A[1])) {
      APInt M = G[X.A[1]].V;
      if (Op == "shl" && M.uge(X.W))
        return false;
      Linear A;
      if (!Sub(X.A[0], A))
        return false;
      Out.add(A, Op == "shl" ? One.shl(M) : M);
      return true;
    }
    if (Op == "trunc" && G[X.A[0]].W <= 64) { // truncation distributes over sums
      Linear A;
      if (Sub(X.A[0], A)) {
        Out.K = A.K.trunc(X.W);
        Out.Step = A.Step.trunc(X.W);
        for (auto &[Atom, C] : A.C) {
          Linear T(X.W);
          T.C.insert_or_assign(G.mk("trunc", X.W, {Atom}), One);
          Out.add(T, C.trunc(X.W));
        }
        return true;
      }
    }
    if ((Op == "zext" || Op == "sext") && X.W == 64) { // widening does only where nothing wraps
      const Node Y = G[X.A[0]];
      unsigned Need = Op == "zext" ? NUW : NSW;
      auto Wide = [&](int M) { return G.mk(X.Op, 64, {M}); };
      auto Ext = [&](const APInt &V) { return Op == "zext" ? V.zext(64) : V.sext(64); };
      if ((StringRef(Y.Op) == "add" && (Y.Flags & Need) && flagsHold(X.A[0])) ||
          (StringRef(Y.Op) == "or" && Op == "zext" && (Y.Flags & Disjoint) && flagsHold(X.A[0]))) {
        Linear A, B;
        if (!Sub(Wide(Y.A[0]), A) || !Sub(Wide(Y.A[1]), B))
          return false;
        Out.add(A, One);
        Out.add(B, One);
        return true;
      }
      if (StringRef(Y.Op) == "mul" && G.isConst(Y.A[1]) && (Y.Flags & Need) && flagsHold(X.A[0])) {
        Linear A;
        if (!Sub(Wide(Y.A[0]), A))
          return false;
        Out.add(A, Ext(G[Y.A[1]].V));
        return true;
      }
      if (StringRef(Y.Op) == "phi" && X.A[0] != Self && !CountedExits.empty()) {
        const Phi P = Phis[size_t(Y.Aux)];
        Linear A;
        if (P.Step >= 0 && G.isConst(P.Step) && (Op == "zext" ? P.NUW : P.NSW) && Sub(Wide(P.Start), A)) {
          Out.add(A, One);
          Out.Step += Ext(G[P.Step].V);
          return true;
        }
      }
    }
    if (Op == "phi" && N != Self) {
      const Phi P = Phis[size_t(X.Aux)];
      Linear A;
      if (P.Step >= 0 && G.isConst(P.Step) && Sub(P.Start, A)) {
        Out.add(A, One);
        Out.Step += G[P.Step].V;
        return true;
      }
      if (!Any)
        return false;
    }
    if (Op == "livein" && Expand) {
      int D = definition(X.Aux);
      if (D >= 0) {
        D = assuming(D, EntryConds);
        if (D != N)
          return Sub(D, Out);
      }
    }
    if (N != Self && !X.Inv && !Any)
      return false;
    Out.C.insert_or_assign(N, One);
    return true;
  }

  // The range the compiler was told a value lies in.
  static std::optional<ConstantRange> rangeOf(const Value *V) {
    if (auto *A = dyn_cast<Argument>(V)) {
      if (Attribute At = A->getAttribute(Attribute::Range); At.isValid())
        return At.getRange();
    } else if (auto *I = dyn_cast<LoadInst>(V)) {
      if (MDNode *M = I->getMetadata(LLVMContext::MD_range))
        return getConstantRangeFromMetadata(*M);
    } else if (auto *C = dyn_cast<CallBase>(V)) {
      if (MDNode *M = C->getMetadata(LLVMContext::MD_range))
        return getConstantRangeFromMetadata(*M);
      return C->getRange();
    }
    return std::nullopt;
  }

  // N, which is V, lies in the range that V has. A value outside it is poison, and that is undefined behaviour at once only
  // where noundef rules poison out. Rust says both of every bool, char and enum it loads, passes or returns.
  void promised(const Value *V, bool NoUndef, const Nodes &N, int Guard) {
    if (!NoUndef || N.size() != 1 || G.isConst(N[0]) || G.isFalse(Guard))
      return;
    std::optional<ConstantRange> R = rangeOf(V);
    if (!R || R->isFullSet() || R->isEmptySet() || R->getBitWidth() != G[N[0]].W)
      return;
    int X = R->getLower().isZero() ? N[0] : G.mk("sub", G[N[0]].W, {N[0], G.cst(R->getLower())});
    int Holds = G.mk("ult", 1, {X, G.cst(R->getUpper() - R->getLower())});
    if (!G.isConst(Holds))
      Assumes.push_back({Holds, Guard});
  }

  // Largest unsigned value of a term, read off its shape. The checker can derive every step again.
  APInt top(int N, unsigned Depth = 0) {
    const Node X = G[N];
    APInt All = APInt::getMaxValue(X.W);
    if (Depth > 12)
      return All;
    StringRef Op = X.Op;
    auto T = [&](unsigned I) { return top(X.A[I], Depth + 1); };
    if (Op == "const")
      return X.V;
    if (Op == "zext")
      return T(0).zext(X.W);
    if (Op == "freeze")
      return T(0);
    if (Op == "trunc")
      return T(0).getActiveBits() <= X.W ? T(0).trunc(X.W) : All;
    if (Op == "ite")
      return APIntOps::umax(T(1), T(2));
    if (Op == "umin" || (Op == "and" && X.W > 1))
      return APIntOps::umin(T(0), T(1));
    if (Op == "umax")
      return APIntOps::umax(T(0), T(1));
    if (Op == "or" || Op == "xor")
      return APInt::getLowBitsSet(X.W, std::max(T(0).getActiveBits(), T(1).getActiveBits()));
    if (Op == "ctpop" || Op == "ctlz" || Op == "cttz")
      return X.W > 8 ? APInt(X.W, X.W) : All;
    if (Op == "add") {
      bool Over;
      APInt R = T(0).uadd_ov(T(1), Over);
      return Over ? All : R;
    }
    if (X.A.size() == 2 && G.isConst(X.A[1])) {
      APInt C = G[X.A[1]].V;
      bool Over;
      if (Op == "lshr" && C.ult(X.W))
        return T(0).lshr(C);
      if (Op == "urem" && !C.isZero())
        return APIntOps::umin(T(0), C - 1);
      if (Op == "udiv" && !C.isZero())
        return T(0).udiv(C);
      if ((Op == "mul" || Op == "shl") && (Op == "mul" || C.ult(X.W))) {
        APInt R = T(0).umul_ov(Op == "mul" ? C : APInt(X.W, 1).shl(C), Over);
        return Over ? All : R;
      }
    }
    if (Op == "livein") {
      if (auto R = rangeOf(LiveIns[size_t(X.Aux)].V); R && R->getBitWidth() == X.W)
        return R->getUnsignedMax();
      if (int D = definition(X.Aux); D >= 0 && D != N)
        return top(D, Depth + 1);
    }
    return All;
  }

  int definition(int LiveInId) {
    LiveIn &X = LiveIns[size_t(LiveInId)];
    if (X.Def < 0 && !X.PhiEntry) {
      Nodes N;
      const Value *V = X.V;
      unsigned C = X.Comp;
      if (outerOperand(V, N) && C < N.size())
        LiveIns[size_t(LiveInId)].Def = N[C];
    }
    return LiveIns[size_t(LiveInId)].Def;
  }
  bool outerOperand(const Value *V, Nodes &N) {
    auto It = Outer.Map.find(V);
    if (It != Outer.Map.end()) {
      N = It->second;
      return true;
    }
    return outerValue(V, N);
  }

  // The literals of a conjunction, looking through and / not-or.
  SmallVector<int, 8> conjuncts(ArrayRef<int> True) {
    SmallVector<int, 8> Work(True.begin(), True.end()), Out;
    DenseSet<int> Seen;
    while (!Work.empty()) {
      int C = Work.pop_back_val();
      if (C < 0 || G.isConst(C) || !Seen.insert(C).second)
        continue;
      int X = StringRef(G[C].Op) == "not" ? G[C].A[0] : -1;
      if (StringRef(G[C].Op) == "and") {
        Work.append(G[C].A.begin(), G[C].A.end());
      } else if (X >= 0 && StringRef(G[X].Op) == "or") {
        int P = G[X].A[0], Q = G[X].A[1];
        Work.push_back(G.lnot(P));
        Work.push_back(G.lnot(Q));
      } else {
        Out.push_back(C);
      }
    }
    return Out;
  }

  // Rewrite N under the assumption that every condition in True holds.
  // Narrow: only what decides about undefined values matters, numbers without one in them stay as they are.
  int assuming(int N, ArrayRef<int> True, bool Narrow = false) {
    DenseMap<int, int> Known;
    int T = G.tru(), Fa = G.fls();
    for (int C : conjuncts(True)) {
      Known[C] = T;
      if (StringRef(G[C].Op) == "not")
        Known[G[C].A[0]] = Fa;
    }
    unsigned Budget = 512;
    return rebuild(N, Known, Budget, Narrow);
  }
  int rebuild(int N, DenseMap<int, int> &Known, unsigned &Budget, bool Narrow) {
    auto It = Known.find(N);
    if (It != Known.end())
      return It->second;
    if (G[N].A.empty() || !Budget || (Narrow && G[N].W > 1 && !mentionsUndef(N)))
      return N;
    --Budget;
    SmallVector<int, 3> A(G[N].A.begin(), G[N].A.end());
    bool Changed = false;
    for (int &X : A) {
      int Y = rebuild(X, Known, Budget, Narrow);
      Changed |= Y != X;
      X = Y;
    }
    Node Old = G[N];
    int R = Changed ? G.mk(Old.Op, Old.W, A, Old.Flags, Old.Aux) : N;
    Known[N] = R;
    return R;
  }

  void affinePhis() {
    for (Phi &P : Phis) {
      Type *T = P.P->getType();
      if (!SE->isSCEVable(T))
        continue;
      const SCEV *S = SE->getSCEV(const_cast<PHINode *>(P.P));
      auto *AR = dyn_cast<SCEVAddRecExpr>(S);
      if (!AR || AR->getLoop() != L || !AR->isAffine() || !SE->isAvailableAtLoopEntry(AR->getStart(), L))
        continue;
      int A = scevNode(AR->getStart()), B = scevNode(AR->getStepRecurrence(*SE));
      if (A >= 0 && B >= 0) {
        // SCEV may know the start under another name, e.g. through a phi outside. What the phi holds on
        // entry is the start by definition.
        P.Start = P.Init;
        P.Step = B;
        P.Source = "scev";
        P.NUW = AR->hasNoUnsignedWrap();
        P.NSW = AR->hasNoSignedWrap();
      }
    }
    // SCEV cannot see through induction variables that saturate on the last iteration (common at
    // -Copt-level=1). Their step is affine on every path that takes the back edge.
    for (bool Changed = true; Changed;) {
      Changed = false;
      for (Phi &P : Phis) {
        if (P.Step >= 0 || G[P.Node].W > 64 || G[P.Node].W < 8)
          continue;
        int Next = P.Next;
        Linear N, I;
        if (linear(Next, N, P.Node, false)) {
          auto Self = N.C.find(P.Node);
          if (Self != N.C.end() && Self->second.isOne() && N.C.size() == 1 && N.Step.isZero()) {
            P.Start = P.Init;
            P.Step = G.cst(N.K);
            P.Source = "term_induction";
            Changed = true;
            continue;
          }
          if (Self != N.C.end())
            continue;
          // next(K) = a + K*s is the value at K+1, so the phi is affine if init = a - s.
          Linear NX;
          if (linear(Next, NX, -1, true) && linear(P.Init, I, -1, true)) {
            Linear Want = NX;
            Want.K -= NX.Step;
            Want.Step = APInt(NX.W, 0);
            if (Want == I) {
              P.Start = P.Init;
              P.Step = G.cst(NX.Step);
              P.Source = "term_induction";
              Changed = true;
            }
          }
        } else if (saturating(P)) {
          Changed = true;
        }
      }
    }
  }

  // next = p + (c ? s : 0), where c is "not at the end yet" for a second counter that the back edge
  // also tests: assume p = init + K*s and check that c then says the same as a back-edge condition.
  bool saturating(Phi &P) {
    int Cond = -1;
    SmallVector<int, 8> Work{P.Next};
    for (unsigned Steps = 0; !Work.empty() && Steps < 64 && Cond < 0; ++Steps) {
      int X = Work.pop_back_val();
      StringRef Op = G[X].Op;
      if (Op == "ite" || (Op == "zext" && G[G[X].A[0]].W == 1))
        Cond = G[X].A[0];
      else
        Work.append(G[X].A.begin(), G[X].A.end());
    }
    Linear N, D, E;
    if (Cond < 0 || !linear(assuming(P.Next, {Backedge, Cond}), N, P.Node, false))
      return false;
    auto Self = N.C.find(P.Node);
    if (Self == N.C.end() || !Self->second.isOne() || N.C.size() != 1 || !N.Step.isZero())
      return false;
    Phi Old = P;
    P.Start = assuming(P.Init, EntryConds);
    P.Step = G.cst(N.K);
    P.Source = "term_induction";
    if (unequal(Cond, D)) {
      for (int X : conjuncts({Backedge}))
        if (unequal(X, E) && (D == E || D == E.negated()))
          return true;
    }
    P = Old;
    return false;
  }
  // X says A != B; Out = A - B over live-in definitions.
  bool unequal(int X, Linear &Out) {
    if (StringRef(G[X].Op) != "not" || StringRef(G[G[X].A[0]].Op) != "eq")
      return false;
    X = G[X].A[0];
    Linear A, B;
    int P = G[X].A[0], Q = G[X].A[1];
    if (!linear(P, A, -1, true) || !linear(Q, B, -1, true))
      return false;
    Out = Linear(A.W);
    Out.add(A, APInt(A.W, 1));
    Out.add(B, APInt::getAllOnes(A.W));
    return true;
  }

  // N without the undefined values that nobody can see: what counts only under a condition is simplified under it.
  // The result is N wherever all of True hold. Only for terms with an undefined value in them, others stay as they are.
  int defined(int N, ArrayRef<int> True = {}) {
    unsigned Budget = 64;
    return definedUnder(N, True, Budget);
  }
  // True is what is new: N holds nothing any more that earlier conditions could simplify.
  int definedUnder(int N, ArrayRef<int> True, unsigned &Budget) {
    if (!True.empty() && N >= 0 && mentionsUndef(N) && !isUndef(N))
      N = assuming(N, True, true);
    if (N < 0 || !mentionsUndef(N) || G[N].A.empty() || !Budget)
      return N;
    --Budget;
    const Node X = G[N];
    StringRef Op = X.Op;
    auto Under = [&](int M, int C) { return definedUnder(M, C, Budget); };
    SmallVector<int, 3> A(X.A.begin(), X.A.end());
    bool Junction = X.W == 1 && (Op == "and" || Op == "or");
    if (Junction && mentionsUndef(A[0]) && !mentionsUndef(A[1])) {
      A[0] = Under(A[0], Op == "and" ? A[1] : G.lnot(A[1]));
    } else {
      A[0] = definedUnder(A[0], {}, Budget);
      if (Op == "ite") {
        A[1] = Under(A[1], A[0]);
        A[2] = Under(A[2], G.lnot(A[0]));
      } else if (Junction) {
        A[1] = Under(A[1], Op == "and" ? A[0] : G.lnot(A[0]));
      } else {
        for (size_t I = 1; I < A.size(); ++I)
          A[I] = definedUnder(A[I], {}, Budget);
      }
    }
    return G.mk(X.Op, X.W, A, X.Flags, X.Aux);
  }
  void definedEffects() {
    for (Effect &E : Effects) {
      E.Guard = defined(E.Guard);
      if (E.Store || E.Op == StringRef("mem_find"))
        E.Val = defined(E.Val, {E.Guard});
      E.Len = defined(E.Len, {E.Guard});
      if (E.Call >= 0) {
        for (int &X : Calls[size_t(E.Call)].Args)
          X = defined(X, {E.Guard});
        for (int &X : Calls[size_t(E.Call)].Conds)
          X = defined(X);
      }
    }
    for (ExitEdge &X : Exits)
      X.Cond = defined(X.Cond);
  }

  // Nothing the loop does may depend on an undefined value, unless the reader has asked for such regions.
  // Initial values that are never read and live-outs keep the leaf: the source leaves those open, and the consumer
  // sees that it does.
  bool UndefDecides = false;
  void undefinedUses() {
    SmallVector<int, 64> Work{Backedge};
    auto Address = [&](const Stream &S) { Work.append({S.Addr, S.Base, S.Start, S.Stride, S.Index, S.Bound}); };
    for (const Effect &E : Effects) {
      Address(E);
      Address(E.Source2);
      Work.append({E.Guard, E.Val, E.Len});
    }
    for (const LoopCall &C : Calls) {
      Work.append(C.Args.begin(), C.Args.end());
      Work.append(C.Conds.begin(), C.Conds.end());
    }
    for (const ExitEdge &X : Exits)
      Work.push_back(X.Cond);
    for (const Phi &P : Phis)
      Work.append({P.Next, P.Start, P.Step});
    for (const Counted &C : CountedExits)
      Work.append({C.Count, C.Requires});
    DenseSet<int> Seen;
    while (!Work.empty()) {
      int X = Work.pop_back_val();
      if (X < 0 || !Seen.insert(X).second)
        continue;
      if (isUndef(X)) {
        UndefDecides = true;
        if (!sink().Undef)
          reject("undef_value", "");
        return;
      }
      Work.append(G[X].A.begin(), G[X].A.end());
    }
  }
  // Is an undefined value part of anything the contract says about the region?
  bool hasUndef() {
    if (UndefDecides)
      return true;
    auto Any = [&](ArrayRef<int> V) { return any_of(V, [&](int N) { return N >= 0 && mentionsUndef(N); }); };
    auto Given = [&](const ExitEdge &X) {
      for (size_t I = 0; I < X.Values.size(); ++I)
        if (!is_contained(X.Absent, int(I)) && mentionsUndef(X.Values[I]))
          return true;
      return false;
    };
    return any_of(Phis, [&](const Phi &P) { return Any({P.Init}); }) || any_of(Exits, Given) ||
           any_of(ExitValues, [&](const ExitValue &X) { return Any(X.N); }) || any_of(DirectOuts, [&](auto &X) { return Any(X.second); }) ||
           any_of(LiveIns, [&](const LiveIn &X) { return Any({X.Def}); }) ||
           (FunctionOk && (Any({Enter}) || any_of(Ends, [&](const End &X) { return Any({X.Guard}) || Any(X.N); }) ||
                           any_of(OuterEffects, [&](const OuterEffect &X) { return Any({X.Guard, X.Addr, X.Val}); })));
  }

  int linearNode(const Linear &X) {
    int R = -1;
    for (auto &[A, C] : X.C) {
      int T = C.isOne() ? A : G.mk("mul", X.W, {A, G.cst(C)});
      R = R < 0 ? T : G.mk("add", X.W, {R, T});
    }
    int K = G.cst(X.K);
    return R < 0 ? K : X.K.isZero() ? R : G.mk("add", X.W, {R, K});
  }

  // The atom of a sum that plays the pointer: the object itself if it is there, else any pointer.
  // The choice is a matter of presentation, the claim is about the whole sum.
  int pointerOf(const Linear &X, const Value *Object) {
    int Any = -1;
    for (auto &[A, C] : X.C) {
      if (!C.isOne() || !Pointers.contains(A) || (L && !G[A].Inv))
        continue;
      if (StringRef(G[A].Op) == "livein" && LiveIns[size_t(G[A].Aux)].V == Object)
        return A;
      if (Any < 0)
        Any = A;
    }
    return Any;
  }

  // Address = Base + Start + Stride * iteration, read off the address term itself.
  bool linearRange(Stream &S, bool Expand) {
    Linear X;
    if (!linear(S.Addr, X, -1, Expand))
      return false;
    int Base = pointerOf(X, S.Object);
    if (Base < 0)
      return false;
    S.Base = Base;
    S.Kind = X.Step.isZero() ? "invariant" : "affine";
    S.Stride = G.cst(X.Step);
    X.C.erase(Base);
    X.Step = APInt(64, 0);
    S.Start = linearNode(X);
    S.Source = "term_linear";
    return true;
  }

  // Can N be the sum of Base and Offset as far as this contract tells? What a nested loop or a called function
  // hands back is unknown here, even where LLVM knows how two such values belong together.
  bool follows(int N, int Base, int Offset) const {
    auto Given = [&](SmallVector<int, 16> Work) {
      DenseSet<int> Seen, Leaves;
      while (!Work.empty()) {
        int X = Work.pop_back_val();
        if (!Seen.insert(X).second)
          continue;
        if (StringRef(G[X].Op) == "call_out")
          Leaves.insert(X);
        Work.append(G[X].A.begin(), G[X].A.end());
      }
      return Leaves;
    };
    DenseSet<int> Known = Given({Base, Offset});
    return all_of(Given({N}), [&](int X) { return Known.contains(X); });
  }

  void footprint(Stream &S, bool Load, bool InnerCopy, int Guard) {
    // A load from a table whose contents are fixed: the whole table bounds it.
    if (Load && S.Bytes && S.Global >= 0 && Globals[size_t(S.Global)].Immutable && S.ObjectOffset >= 0) {
      S.Kind = "lut";
      S.Source = "initializer";
      S.RangeHi = Globals[size_t(S.Global)].Size;
      return;
    }
    Now = Guard;
    if (L && linearRange(S, false))
      return;
    if (L && !InnerCopy && S.Ptr) {
      const SCEV *P = SE->getSCEV(const_cast<Value *>(S.Ptr));
      const SCEV *BaseS = SE->getPointerBase(P);
      auto *U = dyn_cast<SCEVUnknown>(BaseS);
      if (U && !varies(U->getValue())) {
        const SCEV *Off = SE->removePointerBase(P);
        auto *AR = dyn_cast<SCEVAddRecExpr>(Off);
        const SCEV *Start = nullptr, *Step = nullptr;
        if (AR && AR->getLoop() == L && AR->isAffine()) {
          Start = AR->getStart();
          Step = AR->getStepRecurrence(*SE);
        } else if (SE->isLoopInvariant(Off, L)) {
          Start = Off;
          Step = SE->getZero(Off->getType());
        }
        int B = scevNode(BaseS);
        if (Start && B >= 0 && SE->isAvailableAtLoopEntry(Start, L)) {
          int A = scevNode(Start), T = scevNode(Step);
          if (A >= 0 && T >= 0) {
            S.Base = B;
            S.Start = S.PtrOffset ? G.mk("add", 64, {A, G.cst(64, S.PtrOffset)}) : A;
            S.Stride = T;
            S.Kind = Step->isZero() ? "invariant" : "affine";
            S.Source = "scev";
            if (sink().Text)
              raw_string_ostream(S.Text) << *P;
            return;
          }
        }
        if (B >= 0 && !Start && S.Bytes) {
          ConstantRange R = SE->getUnsignedRange(Off);
          if (!R.isFullSet() && R.getUnsignedMax().ult(uint64_t(1) << 32)) {
            S.Kind = "bounded_range";
            S.Source = "scev_range";
            S.Base = B;
            S.RangeLo = R.getUnsignedMin().getZExtValue() + S.PtrOffset;
            S.RangeHi = R.getUnsignedMax().getZExtValue() + S.PtrOffset + S.Bytes;
            return;
          }
        }
      }
    }
    if (linearRange(S, L != nullptr))
      return;
    // Any access outside a stack slot or global variable is undefined behaviour in the source.
    if (S.Bytes && S.Object && (isa<AllocaInst>(S.Object) || isa<GlobalVariable>(S.Object))) {
      uint64_t Size = 0;
      if (getObjectSize(S.Object, Size, DL, &TLI) && Size) {
        S.Kind = "bounded_object";
        S.Source = "object_size";
        S.RangeHi = Size;
        return;
      }
    }
    // From here on the address follows no formula in the iteration number.
    Linear X;
    if (linear(S.Addr, X, -1, false, /*Any=*/true) && (bounded(S, X, Guard) || cursor(S, X)))
      return;
    Nodes Obj;
    if (S.Object && S.ObjectOffset >= 0 && operand(S.Object, Body, Obj) && Obj.size() == 1 && follows(S.Addr, Obj[0], S.ObjectOffset)) {
      S.Kind = "in_object";
      S.Source = "provenance";
      S.Base = Obj[0];
      S.Start = S.ObjectOffset;
    }
  }

  // Address = Base + Start + Scale * Index with Index < Bound, from a test the access is guarded by
  // (a slice bounds check), or from the width of the index. In a loop, all but Index is invariant.
  bool bounded(Stream &S, const Linear &A, int Guard) {
    SmallVector<int, 4> Var;
    for (auto &[N, C] : A.C)
      if (!G[N].Inv && !(Pointers.contains(N) && C.isOne()))
        Var.push_back(N);
    if (Var.empty())
      return false;
    auto Try = [&](int Index, int Bound, bool Inclusive, const char *Source) {
      Linear X;
      if (G[Index].W != 64 || !linear(Index, X, -1, false, true))
        return false;
      int Pivot = -1;
      for (int V : Var)
        if (X.C.count(V))
          Pivot = V;
      if (Pivot < 0)
        return false;
      APInt M, Rem;
      APInt::udivrem(A.C.at(Pivot), X.C.at(Pivot), M, Rem);
      if (!Rem.isZero() || M.isZero() || M.ugt(1u << 20))
        return false;
      Linear Rest = A;
      Rest.add(X, -M);
      if (!Rest.Step.isZero() || (L && any_of(Rest.C, [&](auto &Y) { return !G[Y.first].Inv; })))
        return false;
      int Base = pointerOf(Rest, S.Object);
      if (Base < 0)
        return false;
      Rest.C.erase(Base);
      if (!L && !Rest.C.empty())
        return false;
      S.Kind = "bounded_symbolic";
      S.Source = Source;
      S.Base = Base;
      S.Start = linearNode(Rest);
      S.Index = Index;
      S.Scale = M.getZExtValue();
      S.Bound = Bound;
      S.Inclusive = Inclusive;
      return true;
    };
    SmallVector<int, 8> Known{Guard};
    Known.append(EntryConds.begin(), EntryConds.end());
    for (int C : conjuncts(Known)) {
      bool Neg = StringRef(G[C].Op) == "not";
      const Node Y = G[Neg ? G[C].A[0] : C];
      if (StringRef(Y.Op) != "ult")
        continue;
      int Index = Y.A[Neg ? 1 : 0], Bound = Y.A[Neg ? 0 : 1]; // x < n, or not n < x
      if (G[Index].Inv || (L && !G[Bound].Inv))
        continue;
      if (G[Index].W < 64) { // the address uses the widened index
        int Wide = -1;
        for (int V : Var)
          if (StringRef(G[V].Op) == "zext" && G[V].A[0] == Index)
            Wide = V;
        if (Wide < 0)
          continue;
        Index = Wide;
        Bound = G.mk("zext", 64, {Bound});
      }
      if (Try(Index, Bound, Neg, "guard"))
        return true;
    }
    if (Var.size() == 1)
      if (APInt T = top(Var[0]); T.ult(uint64_t(1) << 32))
        return Try(Var[0], G.cst(T + 1), false, "width");
    return false;
  }

  // Address = Base + Start + Scale * p where the loop only ever moves p up, by at most Advance a
  // turn. How far it gets in total is not known.
  bool cursor(Stream &S, const Linear &A) {
    int P = -1;
    for (auto &[N, C] : A.C)
      if (!G[N].Inv) {
        if (P >= 0 || StringRef(G[N].Op) != "phi" || C.ugt(1u << 20))
          return false;
        P = N;
      }
    APInt Most(64, 0);
    if (P < 0 || !A.Step.isZero() || G[P].W != 64 || !advance(Phis[size_t(G[P].Aux)].Next, P, Most) || Most.ugt(1u << 30))
      return false;
    Linear Rest = A;
    S.Scale = A.C.at(P).getZExtValue();
    Rest.C.erase(P);
    int Base = pointerOf(Rest, S.Object);
    if (Base >= 0)
      Rest.C.erase(Base);
    S.Kind = "monotonic_cursor";
    S.Source = "step";
    S.Base = Base;
    S.Start = linearNode(Rest);
    S.Cursor = G[P].Aux;
    S.Advance = Most.getZExtValue();
    return true;
  }
  // N = P + d with 0 <= d <= Most on every path?
  bool advance(int N, int P, APInt &Most, unsigned Depth = 0) {
    if (StringRef(G[N].Op) == "ite" && Depth < 16) {
      int X = G[N].A[1], Y = G[N].A[2];
      APInt A(64, 0), B(64, 0);
      if (!advance(X, P, A, Depth + 1) || !advance(Y, P, B, Depth + 1))
        return false;
      Most = APIntOps::umax(A, B);
      return true;
    }
    Linear X;
    if (!linear(N, X, P, false, true) || !X.Step.isZero())
      return false;
    if (X.C.size() == 1 && X.C.begin()->second.isOne() && StringRef(G[X.C.begin()->first].Op) == "ite" && Depth < 16) {
      if (!advance(X.C.begin()->first, P, Most, Depth + 1))
        return false;
      Most += X.K;
      return X.K.ult(1u << 30);
    }
    auto It = X.C.find(P);
    if (It == X.C.end() || !It->second.isOne())
      return false;
    Most = X.K;
    for (auto &[A, C] : X.C) {
      if (Most.ugt(1u << 30))
        return false;
      if (A == P)
        continue;
      APInt T = top(A);
      if (C.ugt(1u << 20) || T.ugt(1u << 30))
        return false;
      Most += C * T;
    }
    return Most.ule(1u << 30);
  }

  void ranges() {
    int Max = Btc >= 0 ? Btc : SymMax;
    for (Effect &E : Effects) {
      if (!E.Bytes || E.Base < 0 || E.Start < 0 || E.Stride < 0)
        continue;
      int First = G.mk("add", 64, {E.Base, E.Start});
      if (StringRef(E.Kind) == "invariant") {
        E.Lo = First;
        E.Hi = G.mk("add", 64, {First, G.cst(64, E.Bytes)});
      } else if (Max >= 0 && G.isConst(E.Stride) && G[Max].W <= 64) {
        int Span = G.mk("mul", 64, {E.Stride, resize(Max, 64)});
        int Last = G.mk("add", 64, {First, Span});
        bool Down = G[E.Stride].V.isNegative();
        E.Lo = Down ? Last : First;
        E.Hi = G.mk("add", 64, {Down ? First : Last, G.cst(64, E.Bytes)});
      }
    }
  }

  // Aliasing is decided between underlying objects that do not change during the region, with no
  // metadata attached. Per-iteration !noalias / !alias.scope facts therefore cannot enter.
  bool dependences() {
    AAResults &AA = AM.getResult<AAManager>(F);
    MapVector<const Value *, SmallVector<int, 4>> Stores, All;
    DenseMap<const Value *, bool> Scoped;
    auto Note = [&](MapVector<const Value *, SmallVector<int, 4>> &To, const Value *Obj, size_t I) {
      if (auto &V = To[Obj]; V.empty() || V.back() != int(I))
        V.push_back(int(I));
      Scoped[Obj] |= Effects[I].ScopedNoAlias;
    };
    for (size_t I = 0; I < Effects.size(); ++I) {
      const Effect &E = Effects[I];
      if (E.Call >= 0) {
        for (const Value *V : Calls[size_t(E.Call)].Reads)
          Note(All, V, I);
        for (const Value *V : Calls[size_t(E.Call)].Writes) {
          Note(All, V, I);
          Note(Stores, V, I);
        }
        continue;
      }
      if (StringRef(E.Kind) == "lut")
        continue;
      Note(All, E.Object, I);
      if (E.Store)
        Note(Stores, E.Object, I);
      if (E.Two)
        Note(All, E.Source2.Object, I);
    }
    if (Stores.size() * All.size() > MaxPairs) {
      reject("too_large", "dependence pairs");
      return false;
    }
    for (auto &[A, EA] : Stores)
      for (auto &[B, EB] : All) {
        Dep D{A, B, "may_alias", EA, EB, Scoped[A] || Scoped[B]};
        if (A && A == B)
          D.Relation = "same_object";
        else if (A && B && (foreign(A) || foreign(B))) { // a stack slot newer than all that came from outside
          if (isa<Argument, GlobalVariable, AllocaInst>(A) && isa<Argument, GlobalVariable, AllocaInst>(B))
            D.Relation = "no_alias";
        } else if (A && B &&
                   AA.alias(MemoryLocation::getBeforeOrAfter(A), MemoryLocation::getBeforeOrAfter(B)) == AliasResult::NoAlias)
          D.Relation = "no_alias";
        Deps.push_back(std::move(D));
      }
    return true;
  }

  DenseSet<std::pair<int, int>> FactSet;
  void fact(int N, int Guard) {
    if ((G[N].Flags & Poisons) && FactSet.insert({N, Guard}).second)
      Facts.push_back({N, Guard});
  }

  // The same as poisonFacts, over terms. Works where one instruction has several terms (inlined inner
  // loops) and on regions without a loop.
  void termFacts(ArrayRef<std::pair<int, int>> From) {
    SmallVector<std::pair<int, int>, 32> Work(From.begin(), From.end());
    DenseMap<int, SmallVector<int, 2>> Seen;
    unsigned Budget = 8192;
    while (!Work.empty() && Budget--) {
      auto [N, Guard] = Work.pop_back_val();
      if (N < 0)
        continue;
      const Node X = G[N];
      if (StringRef(X.Op) == "livein")
        Work.push_back({definition(X.Aux), Guard});
      else if (StringRef(X.Op) == "phi" && G.isTrue(Guard)) // looked at in every turn, so in the first
        Work.push_back({Phis[size_t(X.Aux)].Init, Guard});
      if (X.A.empty() || G.isFalse(Guard) || Barrier.contains(N))
        continue;
      auto &Guards = Seen[N];
      if (is_contained(Guards, Guard) || is_contained(Guards, G.tru()) || Guards.size() >= 4)
        continue;
      Guards.push_back(Guard);
      StringRef Op = X.Op;
      if (Op == "freeze")
        continue;
      fact(N, Guard);
      if (Op == "ite") {
        Work.push_back({X.A[0], Guard});
        Work.push_back({X.A[1], G.land(Guard, X.A[0])});
        Work.push_back({X.A[2], G.land(Guard, G.lnot(X.A[0]))});
      } else if (X.W == 1 && (Op == "and" || Op == "or")) {
        // may stand for a select or a join of paths: the right side counts only if the left decides nothing
        Work.push_back({X.A[0], Guard});
        Work.push_back({X.A[1], G.land(Guard, Op == "and" ? X.A[0] : G.lnot(X.A[0]))});
      } else {
        for (int A : X.A)
          Work.push_back({A, Guard});
      }
    }
  }

  void poisonFacts() {
    if (UsesInner || !L)
      return termFacts(Uses);
    SmallVector<std::pair<const Value *, int>, 32> Work;
    DenseMap<const Value *, SmallVector<int, 2>> Seen;
    for (BasicBlock *B : rpo(L)) {
      SmallVector<std::pair<const BasicBlock *, int>, 4> In;
      int Guard = G.tru();
      if (B != L->getHeader() && !incoming(B, L, nullptr, In, Guard))
        return;
      for (const Instruction &I : *B) {
        SmallVector<const Value *, 4> Ops;
        if (auto *S = dyn_cast<StoreInst>(&I))
          Ops.push_back(S->getPointerOperand());
        else if (auto *D = dyn_cast<LoadInst>(&I))
          Ops.push_back(D->getPointerOperand());
        else if (auto *C = dyn_cast<CondBrInst>(&I))
          Ops.push_back(C->getCondition());
        else if (auto *W = dyn_cast<SwitchInst>(&I))
          Ops.push_back(W->getCondition());
        else if (I.getOpcode() == Instruction::UDiv || I.getOpcode() == Instruction::URem ||
                 I.getOpcode() == Instruction::SDiv || I.getOpcode() == Instruction::SRem)
          Ops.push_back(I.getOperand(1));
        else if (auto *A = dyn_cast<AssumeInst>(&I))
          Ops.push_back(A->getArgOperand(0));
        for (const Value *V : Ops)
          Work.push_back({V, Guard});
      }
    }
    unsigned Budget = 2048;
    while (!Work.empty() && Budget--) {
      auto [V, Guard] = Work.pop_back_val();
      auto *I = dyn_cast<Instruction>(V);
      if (!I)
        continue;
      auto &Guards = Seen[V];
      if (is_contained(Guards, Guard) || is_contained(Guards, G.tru()) || Guards.size() >= 4)
        continue;
      Guards.push_back(Guard);
      Nodes N;
      if (inside(I)) {
        N = Body.Map.lookup(V);
      } else if (!outerOperand(V, N)) {
        continue;
      }
      for (int X : N) {
        fact(X, Guard);
        if (StringRef(G[X].Op) == "gep") { // the scaled index is no IR value of its own
          int Y = G[X].A[1];
          fact(Y, Guard);
          for (int Z : SmallVector<int, 3>(G[Y].A.begin(), G[Y].A.end()))
            if (StringRef(G[Y].Op) == "add" && StringRef(G[Z].Op) == "mul")
              fact(Z, Guard);
        }
      }
      for (const Use &U : I->operands())
        if (propagatesPoison(U))
          Work.push_back({U.get(), Guard});
      if (auto *P = dyn_cast<PHINode>(I); P && P->getParent() == L->getHeader() && G.isTrue(Guard))
        if (const BasicBlock *Entry = L->getLoopPredecessor()) // looked at in every turn, so in the first
          Work.push_back({P->getIncomingValueForBlock(Entry), Guard});
      if (auto *P = dyn_cast<PHINode>(I); P && inside(P) && P->getParent() != L->getHeader())
        for (unsigned K = 0; K < P->getNumIncomingValues(); ++K) {
          auto It = EdgeCond.find({P->getIncomingBlock(K), P->getParent()});
          if (It != EdgeCond.end())
            Work.push_back({P->getIncomingValue(K), G.land(Guard, It->second)});
        }
      // select c, x, y passes on the poison of the arm it picks.
      if (auto *S = dyn_cast<SelectInst>(I)) {
        Nodes C = inside(I) ? Body.Map.lookup(S->getCondition()) : Nodes();
        if (C.size() == 1) {
          Work.push_back({S->getTrueValue(), G.land(Guard, C[0])});
          Work.push_back({S->getFalseValue(), G.land(Guard, G.lnot(C[0]))});
        }
      }
    }
  }

  void entryConditions() {
    DominatorTree &DT = AM.getResult<DominatorTreeAnalysis>(F);
    auto *N = DT.getNode(L->getHeader());
    for (unsigned Steps = 0; N && N->getIDom() && Steps < 16 && EntryConds.size() < 12; ++Steps) {
      N = N->getIDom();
      auto *Br = dyn_cast<CondBrInst>(N->getBlock()->getTerminator());
      if (!Br || Br->getSuccessor(0) == Br->getSuccessor(1))
        continue;
      for (unsigned S = 0; S < 2; ++S)
        if (DT.dominates(BasicBlockEdge(N->getBlock(), Br->getSuccessor(S)), L->getHeader())) {
          Nodes C;
          if (varies(Br->getCondition()))
            continue;
          Env Quiet{false};
          bool Ok = isa<Constant>(Br->getCondition()) ? constant(cast<Constant>(Br->getCondition()), Quiet, C)
                                                      : outerOperand(Br->getCondition(), C);
          if (Ok && C.size() == 1)
            EntryConds.push_back(S ? G.lnot(C[0]) : C[0]);
        }
    }
  }

  // -- the region ---------------------------------------------------------------------------

  struct Panic {
    std::string Callee;
    bool Effects = false; // may do something visible before it gets there
  };
  Panic panic(const BasicBlock *From) {
    Panic R;
    SmallVector<const BasicBlock *, 8> Work{From};
    SmallPtrSet<const BasicBlock *, 8> Seen{From};
    while (!Work.empty()) {
      const BasicBlock *B = Work.pop_back_val();
      for (const Instruction &I : *B) {
        auto *C = dyn_cast<CallBase>(&I);
        if (C && C->doesNotReturn()) {
          if (R.Callee.empty())
            R.Callee = C->getCalledFunction() ? C->getCalledFunction()->getName().str() : "<indirect>";
          continue;
        }
        if (!I.mayWriteToMemory() || isa<LifetimeIntrinsic, AssumeInst, DbgInfoIntrinsic>(I))
          continue;
        const Value *Ptr = getLoadStorePointerOperand(&I);
        if (!Ptr && isa<MemIntrinsic>(I))
          Ptr = cast<MemIntrinsic>(I).getRawDest();
        if (!Ptr || !isa<AllocaInst>(getUnderlyingObject(Ptr, 0)))
          R.Effects = true;
      }
      for (const BasicBlock *S : successors(B))
        if (Seen.insert(S).second)
          Work.push_back(S);
      if (Seen.size() > 64) {
        R.Effects = true;
        break;
      }
    }
    return R;
  }

  bool run() {
    unsigned B = 0;
    for (const BasicBlock &BB : F)
      BlockId[&BB] = int(B++);
    findCold(F, Cold);
    if (!Skip.empty())
      spread();
    auto Own = [&](const BasicBlock *BB) { return Seg || LI.getLoopFor(BB) == L; };
    unsigned Mine = 0;
    auto Collect = [&](const BasicBlock *BB) {
      for (const Instruction &I : *BB) {
        InstId[&I] = int(Insts.size());
        Insts.push_back(&I);
        Mine += Own(BB);
      }
    };
    if (Seg)
      each(*Seg, [&](const Instruction &I) {
        InstId[&I] = int(Insts.size());
        Insts.push_back(&I);
        ++Mine;
      });
    else if (L)
      for (const BasicBlock *BB : L->blocks())
        Collect(BB);
    else
      for (const BasicBlock &BB : F)
        Collect(&BB);
    Role.assign(Insts.size(), nullptr);
    RoleNodes.resize(Insts.size());
    if (Mine > MaxInstructions || Insts.size() > 4 * MaxInstructions) {
      reject("too_large", Twine(Mine) + " instructions");
      return false;
    }
    // Instructions of nested loops are judged when that loop is unrolled or called.
    for (const Instruction *I : Insts) {
      const BasicBlock *BB = I->getParent();
      if (!Own(BB) || Skip.contains(BB) || (!L && (Cold.contains(BB) || (isa<AllocaInst>(I) && cast<AllocaInst>(I)->isStaticAlloca()))))
        continue;
      if (auto *C = dyn_cast<CallBase>(I); C && Ctx && ordinary(*C, TLI)) {
        Callee *X;
        bool Inline;
        if (Reason R = plan(*C, X, Inline); R.Code) {
          reject(R.Code, R.Detail, I);
          Blocked.push_back(BB);
        }
        continue;
      }
      if (Reason R = classify(*I, TLI); R.Code)
        reject(R.Code, R.Detail, I);
    }
    if (!Unaccounted.empty()) {
      OnlyCalls = Blocked.size() == Unaccounted.size() && !is_contained(Blocked, L ? L->getHeader() : &F.getEntryBlock());
      return false;
    }
    if (!(L ? runLoop() : Seg ? runSegment() : runAcyclic()))
      return false;
    definedEffects();
    for (Effect &E : Effects) {
      if (E.Call >= 0)
        continue;
      auto Place = [&](Stream &S, bool Load) {
        int A = defined(assuming(S.Addr, {E.Guard}), {E.Guard}); // the address only matters when the access happens
        if (A != S.Addr) {
          S.Addr = A;
          if (S.Bytes) // still the address of a real access, so not poison
            termFacts({{A, E.Guard}});
        }
        footprint(S, Load, E.InnerCopy, E.Guard);
        // What keeps the index inside the table is often decided before the segment starts. The source is undefined
        // otherwise, which is as good as an llvm.assume at the load.
        if (Seg && StringRef(S.Kind) == "lut" && S.RangeHi >= S.Bytes &&
            top(S.ObjectOffset).ugt(S.RangeHi - S.Bytes))
          Assumes.push_back({G.mk("ule", 1, {S.ObjectOffset, G.cst(64, uint64_t(S.RangeHi - S.Bytes))}), E.Guard});
      };
      Place(E, !E.Store);
      if (E.Two)
        Place(E.Source2, true);
    }
    if (!Unaccounted.empty())
      return false;
    undefinedUses();
    if (!Unaccounted.empty())
      return false;
    ranges();
    if (!dependences() || !liveOuts())
      return false;
    for (size_t I = 0; I < LiveIns.size(); ++I)
      definition(int(I));
    // The golden rule: nothing in the region may be left without a role.
    for (size_t I = 0; I < Insts.size(); ++I)
      if (!Role[I])
        reject("unhandled_instruction", Insts[I]->getOpcodeName(), Insts[I]);
    if (G.full())
      reject("too_large", "term graph");
    return Unaccounted.empty();
  }

  // -- the code between loops ----------------------------------------------------------------

  static bool isSlot(const Instruction &I) { return isa<AllocaInst>(I) && cast<AllocaInst>(I).isStaticAlloca(); }
  template <typename Fn> static void each(const Segment &S, Fn Do) {
    for (const Piece &P : S.Pieces)
      for (const Instruction &I : make_range(P.First->getIterator(), P.Stop ? P.Stop->getIterator() : P.B->end()))
        if (!isSlot(I))
          Do(I);
  }

  // Why I cannot be part of a segment.
  Reason obstacle(const Instruction &I) {
    if (auto *C = dyn_cast<CallBase>(&I); C && Ctx && ordinary(*C, TLI)) {
      Callee *X;
      bool Inline;
      return plan(*C, X, Inline);
    }
    if (I.isTerminator() && !isa<UncondBrInst, CondBrInst, SwitchInst, ReturnInst>(I))
      return {"unsupported_terminator", I.getOpcodeName()};
    return classify(I, TLI);
  }

  // Splits what is in no loop of its own, and in no loop that has a contract, into segments. Refused instructions
  // turned out to have no terms after all.
  std::vector<Segment> segments(const SmallPtrSetImpl<const Loop *> &Covered, const SmallPtrSetImpl<const Instruction *> &Refused) {
    findCold(F, Cold);
    std::vector<Segment> Out;
    DenseMap<const BasicBlock *, int> EndsIn; // the segment that the terminator of the block is part of, or -1
    ReversePostOrderTraversal<const Function *> Order(&F);
    SmallPtrSet<const BasicBlock *, 32> Live(Order.begin(), Order.end());
    for (const BasicBlock *B : Order) {
      Loop *Y = LI.getLoopFor(B);
      bool Skipped = Cold.contains(B) || (Y && Y->isInnermost());
      for (const Loop *X = Y; X; X = X->getParentLoop())
        Skipped |= Covered.contains(X);
      if (Skipped)
        continue;
      auto Deeper = [&](const BasicBlock *X) { return LI.getLoopFor(X) != Y && (!Y || Y->contains(X)); };
      int S = -2;
      for (const BasicBlock *P : predecessors(B))
        if (Live.contains(P)) {
          auto It = EndsIn.find(P);
          int From = It == EndsIn.end() ? -1 : It->second;
          S = S == -2 || S == From ? From : -1;
        }
      auto Open = [&](const Instruction *First) {
        Out.emplace_back();
        Out.back().Around = Y;
        Out.back().Pieces.push_back({B, First, nullptr});
        Out.back().At[B] = 0;
        S = int(Out.size()) - 1;
      };
      if (S >= 0 && Out[size_t(S)].Around == Y && Out[size_t(S)].Size + B->size() <= MaxInstructions) {
        Segment &X = Out[size_t(S)];
        X.At[B] = unsigned(X.Pieces.size());
        X.Pieces.push_back({B, &B->front(), nullptr});
      } else { // the values of phis are inputs
        const BasicBlock::const_iterator Start = B->getFirstNonPHIIt();
        Open(&*Start);
        Out.back().AfterLoop = any_of(predecessors(B), Deeper);
      }
      EndsIn[B] = -1;
      for (const Instruction *I = Out[size_t(S)].Pieces.back().First; I; I = I->getNextNode()) {
        if (isSlot(*I))
          continue;
        if (!Refused.contains(I) && !obstacle(*I).Code) {
          ++Out[size_t(S)].Size;
          if (I->isTerminator()) {
            EndsIn[B] = S;
            Out[size_t(S)].BeforeLoop |= any_of(successors(B), Deeper);
          }
          continue;
        }
        Out[size_t(S)].Pieces.back().Stop = I;
        if (I->isTerminator())
          break;
        Open(I->getNextNode());
      }
    }
    llvm::erase_if(Out, [](const Segment &X) { return X.Size < std::max(1u, sink().BlockSize); });
    return Out;
  }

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

  bool runSegment() {
    std::vector<const BasicBlock *> Blocks;
    for (const Piece &P : Seg->Pieces)
      Blocks.push_back(P.B);
    Reached.insert(Blocks.begin(), Blocks.end());
    std::vector<Returned> None;
    if (!evalBody(Blocks, G.tru(), None) || !handOver())
      return false;
    termFacts(Uses);
    return true;
  }

  bool handOver() {
    const DominatorTree &DT = AM.getResult<DominatorTreeAnalysis>(F);
    std::vector<SmallPtrSet<const BasicBlock *, 16>> Later; // for each way: the blocks that can still run from the start
    std::vector<Nodes> Returned(Exits.size());
    for (size_t I = 0; I < Exits.size(); ++I) {
      ExitEdge &X = Exits[I];
      if (!comesBack(X))
        continue;
      std::swap(Returned[I], X.Values);
      auto It = find_if(Ways, [&](const Way &W) { return W.To == X.To && W.Stop == X.Stop; });
      X.Goes = int(It - Ways.begin());
      if (It != Ways.end())
        continue;
      Ways.push_back({X.To, X.Stop});
      Later.emplace_back();
      SmallVector<const BasicBlock *, 16> Work;
      auto Add = [&](const BasicBlock *B) {
        if (Later.back().insert(B).second)
          Work.push_back(B);
      };
      if (X.To)
        Add(X.To);
      else if (X.Stop)
        for (const BasicBlock *B : successors(X.Stop->getParent()))
          Add(B);
      while (!Work.empty())
        for (const BasicBlock *B : successors(Work.pop_back_val()))
          Add(B);
    }
    if (Ways.empty()) {
      reject("no_exit", "");
      return false;
    }
    // One row per slot, one column per exit. An empty cell: absent.
    std::vector<std::vector<int>> Table;
    auto Column = [&](const Slot &S) -> std::vector<int> & {
      Slots.push_back(S);
      return Table.emplace_back(Exits.size(), -1);
    };
    for (size_t I = 0; I < Exits.size(); ++I)
      if (Table.empty() && !Returned[I].empty())
        for (unsigned C = 0; C < Returned[I].size(); ++C)
          Column({"return", nullptr, C, G[Returned[I][C]].W});
    for (size_t I = 0; I < Exits.size(); ++I)
      for (size_t C = 0; C < Returned[I].size(); ++C)
        Table[C][I] = Returned[I][C];
    for (size_t K = 0; K < Ways.size(); ++K) {
      if (!Ways[K].To)
        continue;
      for (const PHINode &P : Ways[K].To->phis()) {
        size_t First = Table.size();
        SmallVector<unsigned, 2> W;
        if (!widths(P.getType(), W)) {
          reject(typeReason(P.getType()), "phi after the region");
          return false;
        }
        for (unsigned C = 0; C < W.size(); ++C)
          Column({"phi", &P, C, W[C]});
        for (size_t I = 0; I < Exits.size(); ++I) {
          Nodes N;
          if (Exits[I].Goes != int(K))
            continue;
          if (!operand(P.getIncomingValueForBlock(Exits[I].From), Body, N))
            return false;
          for (size_t C = 0; C < N.size(); ++C)
            Table[First + C][I] = N[C];
        }
      }
    }
    for (const Instruction *V : Insts) {
      SmallVector<std::pair<const BasicBlock *, const Instruction *>, 4> Uses; // where it is still needed
      bool PanicOnly = true;
      for (const Use &U : V->uses()) {
        const auto *J = cast<Instruction>(U.getUser());
        const BasicBlock *At = J->getParent();
        if (auto *P = dyn_cast<PHINode>(J)) { // needed at the end of the block before
          At = P->getIncomingBlock(U);
          J = At->getTerminator();
        }
        if (inside(J))
          continue;
        Uses.push_back({At, J});
        PanicOnly &= Cold.contains(At);
      }
      if (Uses.empty())
        continue;
      Nodes N = Body.Map.lookup(V);
      SmallVector<size_t, 4> Where;
      for (size_t I = 0; I < Exits.size(); ++I) {
        const ExitEdge &X = Exits[I];
        if (X.Goes < 0 || !DT.dominates(V->getParent(), X.From))
          continue;
        if (any_of(Uses, [&](auto &U) {
              return Later[size_t(X.Goes)].contains(U.first) || (X.Stop && X.Stop->getParent() == U.first && !U.second->comesBefore(X.Stop));
            }))
          Where.push_back(I);
      }
      if (Where.empty())
        continue;
      for (unsigned C = 0; C < N.size(); ++C) {
        auto &Row = Column({"value", V, C, G[N[C]].W, PanicOnly});
        for (size_t I : Where)
          Row[I] = N[C];
      }
    }
    for (size_t I = 0; I < Exits.size(); ++I) {
      ExitEdge &X = Exits[I];
      if (X.Goes < 0)
        continue;
      X.Values.push_back(G.cst(32, uint64_t(X.Goes)));
      for (size_t K = 0; K < Slots.size(); ++K) {
        if (Table[K][I] < 0)
          X.Absent.push_back(int(K) + 1);
        X.Values.push_back(Table[K][I] < 0 ? undefined(Slots[K].W, false) : Table[K][I]);
      }
    }
    return true;
  }

  // Blocks that only skipped ones lead to are skipped too.
  void spread() {
    SmallVector<const BasicBlock *, 32> Order;
    if (L) {
      Order.append(rpo(L).begin(), rpo(L).end());
    } else {
      ReversePostOrderTraversal<const Function *> Rpo(&F);
      Order.append(Rpo.begin(), Rpo.end());
    }
    SmallPtrSet<const BasicBlock *, 32> Before;
    for (const BasicBlock *B : Order) {
      bool Any = false, All = true;
      for (const BasicBlock *P : predecessors(B))
        if (Before.contains(P)) { // an edge back says nothing about how B is reached first
          Any = true;
          All &= Skip.contains(P);
        }
      if (Any && All)
        Skip.insert(B);
      Before.insert(B);
    }
    UsesInner = true;
    for (const BasicBlock *B : Order)
      if (Skip.contains(B))
        Skipped.push_back(B);
  }
  std::vector<const BasicBlock *> Skipped;
  // The fast path must come to an end of its own, and there must be a way off it.
  bool fallback() {
    for (const BasicBlock *B : Skipped)
      for (const Instruction &I : *B)
        account(&I, "fallback_path");
    if (Skip.empty() || any_of(Exits, [&](const ExitEdge &X) { return X.To && Skip.contains(X.To); }))
      return true;
    reject("no_fallback", "");
    return false;
  }

  bool runLoop() {
    if (L->hasNoExitBlocks()) {
      reject("no_exit", "");
      return false;
    }
    UsesInner |= !L->isInnermost();
    SE = &AM.getResult<ScalarEvolutionAnalysis>(F);
    const BasicBlock *H = L->getHeader();
    const BasicBlock *Entry = L->getLoopPredecessor();
    for (const PHINode &P : H->phis()) {
      SmallVector<unsigned, 2> W;
      if (!widths(P.getType(), W)) {
        reject(typeReason(P.getType()), "phi", &P);
        return false;
      }
      Nodes Init, N;
      Entering = true;
      bool Known = Entry ? operand(P.getIncomingValueForBlock(Entry), Body, Init) : liveIn(&P, Init, true);
      Entering = false;
      if (!Known)
        return false;
      for (unsigned C = 0; C < W.size(); ++C) {
        Phi X{&P, C};
        X.Node = G.leaf("phi", W[C], int(Phis.size()), false);
        X.Init = Init[C];
        N.push_back(X.Node);
        Phis.push_back(X);
      }
      if (P.getType()->isPointerTy())
        Pointers.insert(N[0]);
      account(&P, "phi", N);
      Body.Map[&P] = N;
    }
    if (!evalIteration(L, G.tru()))
      return false;
    if (Exits.empty()) {
      reject("no_exit", "");
      return false;
    }

    SmallVector<BasicBlock *, 2> Latches;
    L->getLoopLatches(Latches);
    SmallVector<std::pair<const BasicBlock *, int>, 4> Back;
    SmallVector<int, 4> Conds;
    for (BasicBlock *X : Latches) {
      if (Skip.contains(X))
        continue;
      Back.push_back({X, EdgeCond.lookup({X, H})});
      Conds.push_back(Back.back().second);
    }
    if (!fallback())
      return false;
    if (Back.empty()) {
      reject("no_fast_path", "");
      return false;
    }
    Backedge = defined(G.lor(Conds));
    if (!Skip.empty() && G.isFalse(Backedge)) {
      reject("no_fast_path", "");
      return false;
    }
    for (size_t I = 0; I < Phis.size();) {
      const PHINode *P = Phis[I].P;
      Nodes N;
      if (!mergePhi(*P, Back, Body, N))
        return false;
      for (int X : N)
        Phis[I++].Next = defined(assuming(X, {Backedge}), {Backedge});
      if (!sink().Undef && mentionsUndef(Phis[I - 1].Next)) { // sooner than undefinedUses, which would find it too
        reject("undef_value", "");
        return false;
      }
    }
    entryConditions();
    poisonFacts();
    affinePhis();
    trip();
    return true;
  }

  // A whole function as one step from the arguments to what it returns, writes and may panic with. Loops
  // in it are steps of their own.
  bool runAcyclic() {
    if (Cold.contains(&F.getEntryBlock())) {
      reject("noreturn_function", "");
      return false;
    }
    if (!LI.empty())
      SE = &AM.getResult<ScalarEvolutionAnalysis>(F);
    ReversePostOrderTraversal<const Function *> Order(&F);
    Reached.insert(Order.begin(), Order.end());
    for (const BasicBlock &B : F)
      if (Cold.contains(&B) || !Reached.contains(&B))
        for (const Instruction &I : B)
          account(&I, "panic_path");
    std::vector<const BasicBlock *> Blocks(Order.begin(), Order.end());
    std::vector<Returned> None;
    if (!evalBody(Blocks, G.tru(), None) || !fallback())
      return false;
    if (Ctx && none_of(Exits, [](const ExitEdge &X) { return !X.To && !X.Thrown; })) {
      reject("noreturn_function", "");
      return false;
    }
    termFacts(Uses);
    return true;
  }

  // Literals that hold whenever N does; of a disjunction, those that both sides share.
  SmallVector<int, 8> implied(int N, unsigned Depth = 0) {
    SmallVector<int, 8> Out;
    for (int C : conjuncts({N})) {
      if (StringRef(G[C].Op) != "or" || Depth >= 6) {
        Out.push_back(C);
        continue;
      }
      SmallVector<int, 8> P = implied(G[C].A[0], Depth + 1), Q = implied(G[C].A[1], Depth + 1);
      for (int X : P)
        if (is_contained(Q, X))
          Out.push_back(X);
    }
    return Out;
  }

  // How many low bits of N are zero for certain.
  unsigned lowZeros(int N, unsigned Depth = 0) {
    const Node X = G[N]; // a copy, definition() may add terms
    if (G.isConst(N))
      return X.V.countr_zero();
    StringRef Op = X.Op;
    if (Op == "livein" && Depth <= 12) {
      int D = definition(X.Aux);
      return D < 0 || D == N ? 0 : lowZeros(D, Depth + 1);
    }
    if (Depth > 12 || X.A.empty())
      return 0;
    auto Of = [&](unsigned I) { return lowZeros(X.A[I], Depth + 1); };
    if (Op == "and")
      return std::max(Of(0), Of(1));
    if (Op == "add" || Op == "sub" || Op == "gep" || Op == "or" || Op == "xor" || Op == "umin" || Op == "umax")
      return std::min(Of(0), Of(1));
    if (Op == "ite")
      return std::min(Of(1), Of(2));
    if (Op == "mul")
      return std::min(X.W, Of(0) + Of(1));
    if (Op == "shl" && G.isConst(X.A[1]))
      return unsigned(std::min<uint64_t>(X.W, Of(0) + G[X.A[1]].V.getLimitedValue(X.W)));
    if (Op == "zext" || Op == "sext" || Op == "trunc")
      return std::min(Of(0), X.W);
    return 0;
  }

  // A number K such that X, which every further turn needs, is false in iteration K. All sums are
  // modulo 2^W, so the cases below say when nothing wraps around on the way: `i < n; i += 2` has no
  // such K for n near 2^W. -1 if there is no safe formula. check_self proves each one again.
  int countFrom(int X, bool &Exact, int &Requires) {
    Exact = true;
    Requires = -1;
    bool Neg = StringRef(G[X].Op) == "not";
    const Node Y = G[Neg ? G[X].A[0] : X];
    StringRef Op = Y.Op;
    if (Y.A.size() != 2 || G[Y.A[0]].W > 64 || G[Y.A[0]].W < 8)
      return -1;
    unsigned W = G[Y.A[0]].W;
    APInt One(W, 1);
    int Zero = G.cst(W, 0);
    if (Op == "eq" && Neg) { // d + K*s != 0
      int Distance = -1;
      bool Up = false;
      APInt Stride(W, 0);
      for (bool Expand : {false, true}) {
        Linear D, B;
        if (!linear(Y.A[0], D, -1, Expand) || !linear(Y.A[1], B, -1, Expand))
          return -1;
        D.add(B, APInt::getAllOnes(W));
        APInt S = D.Step, M = S.abs();
        if (M.isZero() || M.isNegative())
          return -1;
        D.Step = APInt(W, 0);
        if (!S.isNegative())
          D = D.negated();
        if (!Expand) {
          Distance = linearNode(D);
          Stride = M;
          Up = !S.isNegative();
        }
        bool Whole = D.K.srem(M).isZero();
        D.K = D.K.sdiv(M);
        for (auto &[A, C] : D.C) {
          Whole &= C.srem(M).isZero();
          C = C.sdiv(M);
        }
        if (Whole) {
          Exact = M.isOne(); // else d + K*s may be 0 modulo 2^W before that
          return linearNode(D);
        }
      }
      // `p != end; p += 8` with nothing known about end - p. If that is no multiple of 8 the pointer
      // runs past the end until it wraps around, which is undefined. LLVM uses that silently; here it
      // is a condition that the contract states.
      if (Distance < 0 || Stride.isOne() || (Up && G.isConst(Y.A[1]) && G[Y.A[1]].V.isZero()))
        return -1; // the last case is a pointer compared with null
      bool Shift = Stride.isPowerOf2();
      if (!Shift || lowZeros(Distance) < Stride.logBase2())
        Requires = G.mk("eq", 1, {Shift ? G.mk("and", W, {Distance, G.cst(Stride - 1)}) : G.mk("urem", W, {Distance, G.cst(Stride)}), Zero});
      return Shift ? G.mk("lshr", W, {Distance, G.cst(W, Stride.logBase2())}) : G.mk("udiv", W, {Distance, G.cst(Stride)});
    }
    bool Signed = Op == "slt";
    if (Op != "ult" && !Signed)
      return -1;
    const char *Max = Signed ? "smax" : "umax";
    int P = Y.A[0], Q = Y.A[1];
    bool Right = G[P].Inv; // which side moves
    int B = Right ? P : Q;
    Linear A;
    if (!G[B].Inv || !linear(Right ? Q : P, A, -1, false) || A.Step.isZero())
      return -1;
    APInt S = A.Step, M = S.abs();
    bool Up = !S.isNegative();
    A.Step = APInt(W, 0);
    int Start = linearNode(A);
    auto Turns = [&](int D) { // ceil(D / M)
      if (M.isOne())
        return D;
      int Less = G.mk("sub", W, {D, G.cst(One)});
      return G.ite(G.mk("eq", 1, {D, Zero}), Zero, G.mk("add", W, {G.mk("udiv", W, {Less, G.cst(M)}), G.cst(One)}));
    };
    auto Past = [&](int From, int To) { // From passes To by one step: 0 if it already has
      int D = G.mk("sub", W, Up ? ArrayRef<int>({To, From}) : ArrayRef<int>({From, To}));
      int T = G.mk("add", W, {M.isOne() ? D : G.mk("udiv", W, {D, G.cst(M)}), G.cst(One)});
      return G.ite(Up ? G.mk("ult", 1, {To, From}) : G.mk("ult", 1, {From, To}), Zero, T);
    };
    if (!Right && !Neg && Up) { // x < B
      if (!M.isOne() && (Signed || top(B).ugt(-M)))
        return -1;
      return Turns(G.mk("sub", W, {G.mk(Max, W, {B, Start}), Start}));
    }
    if (Right && !Neg && !Up) { // x > B
      if (!M.isOne() && (Signed || !G.isConst(B) || G[B].V.ult(M - 1)))
        return -1;
      return Turns(G.mk("sub", W, {G.mk(Max, W, {Start, B}), B}));
    }
    if (Signed)
      return -1;
    if (!Right && Neg && !Up) { // x >= B
      if (!G.isConst(B) || G[B].V.ult(M))
        return -1;
      if (G[B].V == M) // the remaining-length test of chunks_exact(B)
        return G.mk("udiv", W, {Start, B});
      return Past(Start, B);
    }
    if (Right && Neg && Up) // x <= B
      return top(B).ugt(APInt::getMaxValue(W) - M) ? -1 : Past(Start, B);
    return -1;
  }

  bool exactInScev(const BasicBlock *B) {
    const SCEV *S = SE->getExitCount(L, B, ScalarEvolution::Exact);
    return !isa<SCEVCouldNotCompute>(S);
  }

  void trip() {
    // From the terms: each test that every further turn has to pass, and the exit it belongs to.
    SmallPtrSet<const BasicBlock *, 4> Done;
    SmallVector<Counted, 4> Found;
    for (int X : implied(Backedge)) {
      bool Exact;
      int Requires;
      int N = countFrom(X, Exact, Requires);
      if (N < 0)
        continue;
      int Leave = G.lnot(X);
      const ExitEdge *E = nullptr;
      for (const ExitEdge &Y : Exits)
        if (!Y.Thrown && is_contained(conjuncts({Y.Cond}), Leave) && LI.getLoopFor(Y.From) == L)
          E = &Y;
      if (E)
        Found.push_back({E->From, N, Exact || exactInScev(E->From), "term", Requires});
      else
        Found.push_back({L->getHeader(), N, false, "term", Requires});
    }
    // One count per exit, and one that always holds before one that needs a condition.
    for (bool Always : {true, false})
      for (const Counted &C : Found)
        if ((C.Requires < 0) == Always && Done.insert(C.B).second)
          CountedExits.push_back(C);
    // The remaining exits as SCEV counts them.
    SmallVector<BasicBlock *, 4> Exiting;
    L->getExitingBlocks(Exiting);
    for (BasicBlock *B : Exiting) {
      if (LI.getLoopFor(B) != L || Done.contains(B) || Skip.contains(B))
        continue; // the exit of a loop inside this one, or no part of the fast path
      for (auto Kind : {ScalarEvolution::Exact, ScalarEvolution::SymbolicMaximum}) {
        const SCEV *S = SE->getExitCount(L, B, Kind);
        if (isa<SCEVCouldNotCompute>(S) || !SE->isAvailableAtLoopEntry(S, L))
          continue;
        if (Kind != ScalarEvolution::Exact && isa<SCEVConstant>(S))
          continue; // found by trying values out, no induction shows it
        if (int N = scevNode(S); N >= 0) {
          CountedExits.push_back({B, N, Kind == ScalarEvolution::Exact, "scev"});
          break;
        }
      }
    }
    if (CountedExits.empty())
      return; // transition_only: what one turn does is known, how many there are is not
    // The loop as a whole, in terms of the exits above and not of any further claim.
    unsigned W = 0;
    for (const Counted &C : CountedExits)
      if (C.Requires < 0) {
        W = std::max(W, G[C.Count].W);
        Bounded = true;
      }
    if (Bounded && W <= 64) {
      for (const Counted &C : CountedExits)
        if (C.Requires < 0)
          SymMax = SymMax < 0 ? resize(C.Count, W) : G.mk("umin", W, {SymMax, resize(C.Count, W)});
      if (Exits.size() == 1 && CountedExits[0].Exact)
        Btc = CountedExits[0].Count;
      if (APInt T = top(SymMax); !T.isAllOnes())
        ConstMax = toString(T, 10, false);
    }
    if (sink().Text)
      raw_string_ostream(BtcText) << *SE->getSymbolicMaxBackedgeTakenCount(L);
  }

  struct ExitValue {
    int Exit;
    const PHINode *P;
    Nodes N;
  };
  std::vector<ExitValue> ExitValues;
  std::vector<std::pair<const Instruction *, Nodes>> DirectOuts;

  bool liveOuts() {
    if (!L)
      return true;
    for (size_t I = 0; I < Exits.size(); ++I) {
      if (Exits[I].Thrown)
        continue; // nothing of this function is looked at any more
      for (const PHINode &P : Exits[I].To->phis()) {
        Nodes N;
        if (!operand(P.getIncomingValueForBlock(Exits[I].From), Body, N))
          return false;
        ExitValues.push_back({int(I), &P, N});
      }
    }
    for (const Instruction *I : Insts) {
      if (Skip.contains(I->getParent()))
        continue;
      bool Direct = false;
      for (const User *U : I->users()) {
        auto *J = dyn_cast<Instruction>(U);
        if (!J || L->contains(J))
          continue;
        auto *P = dyn_cast<PHINode>(J);
        if (P) {
          bool Edge = true;
          for (unsigned K = 0; K < P->getNumIncomingValues(); ++K)
            if (P->getIncomingValue(K) == I && !L->contains(P->getIncomingBlock(K)))
              Edge = false;
          if (Edge)
            continue;
        }
        Direct = true;
      }
      if (Direct)
        DirectOuts.push_back({I, Body.Map.lookup(I)});
    }
    return true;
  }

  ChildInfo childInfo(std::string Id, bool Complete) {
    ChildInfo X;
    X.Id = std::move(Id);
    X.Complete = Complete;
    if (!Complete)
      return X;
    X.Ins = LiveIns;
    X.Bounded = Bounded && steady();
    X.Exits = Exits;
    for (const Instruction *I : Insts)
      if (any_of(I->users(), [&](const User *U) { return !L->contains(cast<Instruction>(U)); }))
        X.Outs.push_back({I, Body.Map.lookup(I)});
    for (const Effect &E : Effects) {
      if (E.Call >= 0) {
        const LoopCall &C = Calls[size_t(E.Call)];
        if (C.Child)
          append_range(X.Memory, C.Child->Memory);
        else
          touched(C, X.Memory);
        continue;
      }
      // One of several constant tables that a load picks from has no pointer of its own.
      X.Memory.push_back({!E.Ptr && StringRef(E.Kind) == "lut" ? E.Object : E.Ptr, !E.Store, E.Store});
      if (E.Two)
        X.Memory.push_back({E.Source2.Ptr, true, false});
    }
    return X;
  }
  static void touched(const LoopCall &C, std::vector<ChildInfo::Access> &Out) {
    for (const Value *V : C.Reads)
      Out.push_back({V, true, false});
    for (const Value *V : C.Writes)
      Out.push_back({V, false, true});
  }
  // Do all loops that run as a step have a bound?
  bool steady() const {
    return all_of(Calls, [](const LoopCall &C) { return C.Child ? C.Child->Bounded : C.Fn->Bounded; });
  }

  // What a caller has to know to run the whole function as one step. Its own stack is gone by then.
  bool describe(Callee &X) {
    SmallVector<unsigned, 2> W;
    for (const Argument &A : F.args())
      if (!widths(A.getType(), W)) {
        reject(typeReason(A.getType()), "argument");
        return false;
      }
    W.clear();
    if (!F.getReturnType()->isVoidTy() && !widths(F.getReturnType(), W)) {
      reject(typeReason(F.getReturnType()), "return value");
      return false;
    }
    X.Returns.assign(W.begin(), W.end());
    X.Bounded = steady();
    for (const ExitEdge &E : Exits) {
      if (!E.To && !E.Thrown)
        continue;
      Panic P = E.Thrown ? Panic{E.Callee, E.Acts} : panic(E.To);
      if (!X.CanPanic)
        X.PanicCallee = P.Callee;
      X.CanPanic = true;
      X.PanicActs |= P.Effects;
    }
    std::vector<ChildInfo::Access> All;
    for (const Effect &E : Effects) {
      if (E.Call >= 0) {
        const LoopCall &C = Calls[size_t(E.Call)];
        touched(C, All);
        if (C.Fn && !is_contained(X.Uses, C.Fn))
          X.Uses.push_back(C.Fn);
        continue;
      }
      if (StringRef(E.Kind) != "lut")
        All.push_back({E.Object, !E.Store, E.Store});
      if (E.Two)
        All.push_back({E.Source2.Object, true, false});
    }
    for (const ChildInfo::Access &A : All) {
      if (isa_and_nonnull<AllocaInst>(A.Ptr))
        continue;
      ChildInfo::Access Y = A;
      if (Y.Ptr && !isa<Argument, GlobalValue>(Y.Ptr))
        Y.Ptr = nullptr; // a pointer it got from somewhere
      if (none_of(X.Memory, [&](const ChildInfo::Access &Z) { return Z.Ptr == Y.Ptr && Z.Reads == Y.Reads && Z.Writes == Y.Writes; }))
        X.Memory.push_back(Y);
    }
    return true;
  }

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

  // A summary that is given up halfway leaves no nodes behind: they would refer to effects that are
  // never written out.
  void summarizeFunction() {
    size_t Before = G.N.size();
    Summing = true;
    bool Ok = summarizeAll();
    Summing = false;
    if (!Ok) {
      G.rollback(Before);
      UndefBelow.resize(std::min(UndefBelow.size(), Before));
    }
  }

  bool summarizeAll() {
    DenseMap<Edge, int> Edges;
    ReversePostOrderTraversal<const Function *> Order(&F);
    Ord = 0;
    if (L) {
      Enter = G.fls();
      Outer.Map.clear();
    }
    SmallVector<int, 4> EnterConds;
    for (const BasicBlock *B : Order) {
      if (L && L->contains(B))
        continue;
      SmallVector<std::pair<const BasicBlock *, int>, 4> In;
      SmallVector<int, 4> Conds;
      SmallPtrSet<const BasicBlock *, 4> Seen;
      for (const BasicBlock *P : predecessors(B)) {
        if (!Seen.insert(P).second)
          continue;
        int C = -1;
        if (L && L->contains(P)) {
          for (size_t I = 0; I < Exits.size(); ++I)
            if (Exits[I].From == P && Exits[I].To == B)
              C = G.leaf("exit", 1, int(I), true);
          if (C < 0)
            continue; // that edge is never taken
        } else {
          auto It = Edges.find({P, B});
          if (It == Edges.end())
            continue; // unreachable predecessor
          C = It->second;
        }
        In.push_back({P, C});
        Conds.push_back(C);
      }
      int Guard = B->isEntryBlock() ? G.tru() : G.lor(Conds);
      SmallVector<std::pair<const PHINode *, Nodes>, 4> New;
      for (const PHINode &P : B->phis()) {
        Nodes V;
        if (!mergePhi(P, In, Outer, V)) {
          FunctionFail = "phi";
          return false;
        }
        New.push_back({&P, V});
      }
      for (auto &[P, V] : New)
        Outer.Map[P] = V;
      std::string LastCall;
      for (const Instruction &I : *B) {
        if (isa<PHINode>(I) || I.isTerminator())
          continue;
        if (isa<AllocaInst>(I)) {
          Outer.Map[&I] = {G.leaf("opaque", 64, int(Opaque.size()), true)};
          Opaque.push_back({"alloca", &I});
          continue;
        }
        if (auto *C = dyn_cast<CallInst>(&I);
            C && (classifyCall(*C, TLI).Code || isa<MemIntrinsic>(C) || memoryLibcall(*C, TLI) || vectorLoad(C->getIntrinsicID()))) {
          const Function *Callee = C->getCalledFunction();
          LastCall = Callee ? Callee->getName().str() : "<indirect>";
          OuterEffect X{"call", &I, Guard};
          X.Ord = Ord++;
          OuterEffects.push_back(X);
          SmallVector<unsigned, 2> W;
          if (!C->getType()->isVoidTy() && widths(C->getType(), W)) {
            Nodes N;
            for (unsigned Y : W) {
              N.push_back(G.leaf("opaque", Y, int(Opaque.size()), true));
              Opaque.push_back({"call", &I});
            }
            Outer.Map[&I] = N;
          }
          continue;
        }
        if (Outer.Map.count(&I))
          continue; // already evaluated by a slice
        if (!evalInst(I, Outer, Guard)) {
          FunctionFail = I.getOpcodeName();
          return false;
        }
      }
      const Instruction *T = B->getTerminator();
      if (auto *R = dyn_cast<ReturnInst>(T)) {
        End X{"return", Guard, {}, ""};
        if (R->getReturnValue() && !operand(R->getReturnValue(), Outer, X.N)) {
          FunctionFail = "return value";
          return false;
        }
        Ends.push_back(X);
      } else if (isa<UnreachableInst>(T)) {
        Ends.push_back({"unreachable", Guard, {}, LastCall});
      } else if (!terminator(B, Guard, Outer, Edges)) {
        FunctionFail = T->getOpcodeName();
        return false;
      }
      if (L)
        for (const BasicBlock *S : successors(B))
          if (S == L->getHeader())
            if (auto It = Edges.find({B, S}); It != Edges.end() && !is_contained(EnterConds, It->second))
              EnterConds.push_back(It->second);
    }
    if (L) {
      Enter = G.lor(EnterConds);
      for (LiveIn &X : LiveIns) { // definitions over the complete entry region
        Nodes N;
        X.Def = -1;
        if (X.PhiEntry) {
          SmallVector<std::pair<const BasicBlock *, int>, 4> In;
          for (const BasicBlock *P : predecessors(L->getHeader()))
            if (!L->contains(P))
              if (auto It = Edges.find({P, L->getHeader()}); It != Edges.end())
                In.push_back({P, It->second});
          if (!mergePhi(*cast<PHINode>(X.V), In, Outer, N))
            continue;
        } else if (!operand(X.V, Outer, N)) {
          continue;
        }
        X.Def = N[X.Comp];
      }
    }
    FunctionOk = true;
    return true;
  }

  // -- JSON ---------------------------------------------------------------------------------

  static std::string blockName(const BasicBlock *B, int Id) {
    return B->hasName() ? B->getName().str() : ("#" + Twine(Id)).str();
  }

  // Always there on a floating-point operation: an empty list means exactly what IEEE-754 says.
  static void fastMathList(raw_ostream &OS, unsigned Flags) {
    static const std::pair<unsigned, const char *> Names[] = {{Reassoc, "reassoc"}, {NNaN, "nnan"}, {NInf, "ninf"}, {NSZ, "nsz"},
                                                              {ARcp, "arcp"}, {Contract, "contract"}, {AFn, "afn"}};
    OS << '[';
    const char *Sep = "\"";
    for (auto &[Bit, Name] : Names)
      if (Flags & Bit)
        OS << std::exchange(Sep, ",\"") << Name << '"';
    OS << ']';
  }

  void writeNodes(json::OStream &J) {
    static const std::pair<unsigned, const char *> Names[] = {
        {NUW, "nuw"}, {NSW, "nsw"}, {Exact, "exact"}, {Disjoint, "disjoint"},
        {NNeg, "nneg"}, {SameSign, "samesign"}, {InBounds, "inbounds"}};
    constexpr unsigned Plain = NUW | NSW | Exact | Disjoint | NNeg | SameSign | InBounds;
    // Plain text: this and the roles are most of the output, and nothing in them needs escaping.
    rawArray(J, "nodes", G.N, [&](raw_ostream &OS, const Node &X) {
      OS << "{\"op\":\"" << X.Op << "\",\"w\":" << X.W;
      if (!X.A.empty()) {
        const char *Sep = ",\"a\":[";
        for (int A : X.A)
          OS << std::exchange(Sep, ",") << A;
        OS << ']';
      }
      if (StringRef(X.Op) == "const") {
        OS << ",\"v\":\"";
        X.V.print(OS, false);
        OS << '"';
      }
      if (X.Op == StringRef("fcmp"))
        OS << ",\"pred\":\"" << CmpInst::getPredicateName(CmpInst::Predicate(X.Aux)) << '"';
      else if (X.Aux >= 0)
        OS << ",\"x\":" << X.Aux;
      if (X.Flags & ~Plain) {
        OS << ",\"fmf\":";
        fastMathList(OS, X.Flags);
      }
      if (X.Flags & Plain) {
        const char *Sep = ",\"f\":[\"";
        for (auto &[Bit, Name] : Names)
          if (X.Flags & Bit)
            OS << std::exchange(Sep, "\",\"") << Name;
        OS << "\"]";
      }
      OS << '}';
    });
  }
  template <typename Range, typename Fn> static void rawArray(json::OStream &J, StringRef Key, const Range &R, Fn Write) {
    J.attributeBegin(Key);
    J.rawValue([&](raw_ostream &OS) {
      OS << '[';
      const char *Sep = "";
      for (const auto &X : R) {
        OS << std::exchange(Sep, ",");
        Write(OS, X);
      }
      OS << ']';
    });
    J.attributeEnd();
  }

  void optNode(json::OStream &J, StringRef Key, int N) {
    if (N >= 0)
      J.attribute(Key, N);
    else
      J.attribute(Key, nullptr);
  }

  // Where V is made: the number of the block and of the instruction in it. The same in all regions of the function.
  void place(json::OStream &J, StringRef Key, const Value *V) {
    if (auto *I = dyn_cast<Instruction>(V))
      J.attributeArray(Key, [&] {
        J.value(BlockId.lookup(I->getParent()));
        J.value(int64_t(std::distance(I->getParent()->begin(), I->getIterator())));
      });
  }
  // The arguments of a segment, and what it hands over.
  void writeInputs(json::OStream &J) {
    J.attributeArray("args", [&] {
      for (auto &[V, C] : Inputs)
        J.object([&, V = V, C = C] {
          SmallVector<unsigned, 2> W;
          widths(V->getType(), W);
          bool Ptr = V->getType()->isPointerTy();
          J.attribute("w", int64_t(W[C]));
          J.attribute("ptr", Ptr);
          J.attribute("kind", valueKind(V));
          J.attribute("component", int64_t(C));
          if (auto *A = dyn_cast<Argument>(V))
            J.attribute("arg", int64_t(A->getArgNo()));
          place(J, "made_at", V);
          // A promise about a loaded value that is broken gives poison and not undefined behaviour, so it is only passed
          // on if poison is ruled out too.
          auto *I = dyn_cast<Instruction>(V);
          bool Holds = !I || I->hasMetadata(LLVMContext::MD_noundef);
          if (Ptr)
            pointerAttributes(J, V, Holds);
          else
            J.attribute("nonnull", false);
          if (W.size() == 1 && Holds)
            writeRange(J, V);
        });
    });
    J.attributeArray("continuations", [&] {
      for (const Way &W : Ways)
        J.object([&] {
          J.attribute("kind", W.To ? "edge" : W.Stop ? "stop" : "return");
          if (W.To) {
            J.attribute("to_block", BlockId.lookup(W.To));
            J.attribute("loop_header", LI.isLoopHeader(W.To));
          }
          if (W.Stop) {
            place(J, "before", W.Stop);
            J.attribute("opcode", W.Stop->getOpcodeName());
          }
        });
    });
    J.attributeArray("outputs", [&] {
      for (const Slot &S : Slots)
        J.object([&] {
          J.attribute("kind", S.Kind);
          J.attribute("w", int64_t(S.W));
          J.attribute("component", int64_t(S.Comp));
          if (!S.V)
            return;
          J.attribute("ptr", S.V->getType()->isPointerTy());
          place(J, "made_at", S.V);
          J.attribute("panic_only", S.PanicOnly);
        });
    });
  }

  void pointerAttributes(json::OStream &J, const Value *V, bool Holds = true) {
    if (!V->getType()->isPointerTy())
      return;
    bool CanBeNull = true, CanBeFreed = true;
    uint64_t D = V->getPointerDereferenceableBytes(DL, CanBeNull, &CanBeFreed);
    J.attribute("dereferenceable", int64_t(CanBeNull ? 0 : D));
    J.attribute("dereferenceable_or_null", int64_t(CanBeNull ? D : 0));
    J.attribute("align", int64_t(V->getPointerAlignment(DL).value()));
    bool NoAlias = false, NonNull = false, ReadOnly = false, WriteOnly = false;
    if (auto *A = dyn_cast<Argument>(V)) {
      NoAlias = A->hasNoAliasAttr();
      NonNull = A->hasNonNullAttr(false);
      ReadOnly = A->onlyReadsMemory();
      WriteOnly = A->hasAttribute(Attribute::WriteOnly);
    } else if (auto *C = dyn_cast<CallBase>(V)) {
      NoAlias = C->returnDoesNotAlias();
      NonNull = C->isReturnNonNull();
    } else if (auto *I = dyn_cast<LoadInst>(V)) {
      NonNull = I->hasMetadata(LLVMContext::MD_nonnull);
    }
    NonNull = (NonNull && Holds) || (Seg && isa<AllocaInst>(V));
    J.attribute("noalias", NoAlias); // whole-function scope, never from !noalias metadata
    J.attribute("nonnull", NonNull);
    J.attribute("readonly", ReadOnly);
    J.attribute("writeonly", WriteOnly);
  }

  static const char *valueKind(const Value *V) {
    return !V                       ? "unknown"
           : isa<Argument>(V)       ? "argument"
           : isa<AllocaInst>(V)     ? "alloca"
           : isa<GlobalVariable>(V) ? "global"
           : isa<Constant>(V)       ? "constant"
           : isa<CallBase>(V)       ? "call"
           : isa<LoadInst>(V)       ? "load"
           : isa<PHINode>(V)        ? "phi"
                                    : "instruction";
  }

  std::vector<const Value *> Objects;
  int object(const Value *V) {
    if (!V)
      return -1;
    for (size_t I = 0; I < Objects.size(); ++I)
      if (Objects[I] == V)
        return int(I);
    Objects.push_back(V);
    return int(Objects.size()) - 1;
  }

  void writeGlobals(json::OStream &J) {
    J.attributeArray("globals", [&] {
      for (const GlobalInfo &X : Globals)
        J.object([&] {
          J.attribute("name", json::fixUTF8(X.G->getName()));
          J.attribute("variable", X.Variable);
          J.attribute("global_mutable", X.Variable && !X.Constant);
          J.attribute("interposable", X.Interposable);
          J.attribute("externally_initialized", X.ExternInit);
          J.attribute("definitive_initializer", X.Definitive);
          J.attribute("thread_local", X.ThreadLocal);
          J.attribute("immutable", X.Immutable);
          J.attribute("size", int64_t(X.Size));
          if (X.HasBytes)
            J.attribute("bytes", toHex(X.Bytes, true));
          else
            J.attribute("bytes", nullptr);
        });
    });
  }

  void writeObjects(json::OStream &J) {
    J.attributeArray("objects", [&] {
      for (size_t I = 0; I < Objects.size(); ++I)
        J.object([&] {
          const Value *V = Objects[I];
          J.attribute("kind", valueKind(V));
          J.attribute("identified", isIdentifiedObject(V));
          if (Seg) { // the argument of the region
            auto It = find_if(Inputs, [&](auto &X) { return X.first == V; });
            if (It != Inputs.end())
              J.attribute("arg", int64_t(It - Inputs.begin()));
          } else if (auto *A = dyn_cast<Argument>(V))
            J.attribute("arg", int64_t(A->getArgNo()));
          if (auto *GV = dyn_cast<GlobalValue>(V))
            J.attribute("global", global(GV));
          if (isa<AllocaInst>(V)) {
            uint64_t Size = 0;
            if (getObjectSize(V, Size, DL, &AM.getResult<TargetLibraryAnalysis>(F)))
              J.attribute("size", int64_t(Size));
            J.attribute("escapes", PointerMayBeCaptured(V, /*ReturnCaptures=*/true));
            for (size_t K = 0; K < Opaque.size(); ++K)
              if (Opaque[K].second == V) {
                J.attribute("opaque", int64_t(K));
                break;
              }
          }
          pointerAttributes(J, V);
        });
    });
  }

  void writeTarget(json::OStream &J) {
    const TargetInfo &T = targetInfo(F);
    J.attributeObject("target", [&] {
      J.attribute("triple", F.getParent()->getTargetTriple().str());
      J.attribute("cpu", T.Cpu);
      J.attribute("features_attribute", T.Attr);
      J.attributeArray("enabled", [&] {
        for (const std::string &S : T.Enabled)
          J.value(S);
      });
    });
  }

  // One entry per scalar component, see argumentIndex.
  void writeArguments(json::OStream &J) {
    J.attributeArray("args", [&] {
      for (const Argument &A : F.args()) {
        SmallVector<unsigned, 2> W;
        if (!widths(A.getType(), W))
          W.assign(1, 0);
        for (unsigned X : W)
          J.object([&] {
            J.attribute("w", int64_t(X));
            J.attribute("ptr", A.getType()->isPointerTy());
            if (A.getType()->isPointerTy())
              pointerAttributes(J, &A);
            else
              J.attribute("nonnull", false);
            if (W.size() == 1)
              writeRange(J, &A);
          });
      }
    });
  }

  void writeFunction(json::OStream &J) {
    J.attributeObject("function", [&] {
      J.attribute("complete", FunctionOk);
      if (!FunctionOk) {
        J.attribute("reason", FunctionFail);
        return;
      }
      optNode(J, "enter", Enter);
      writeArguments(J);
      J.attributeArray("effects", [&] {
        for (const OuterEffect &X : OuterEffects)
          J.object([&] {
            J.attribute("kind", X.Kind);
            J.attribute("ord", X.Ord);
            J.attribute("guard", X.Guard);
            if (StringRef(X.Kind) == "call") {
              auto *C = cast<CallInst>(X.I);
              J.attribute("callee", C->getCalledFunction() ? json::fixUTF8(C->getCalledFunction()->getName()) : "<indirect>");
              J.attribute("noreturn", C->doesNotReturn());
              return;
            }
            J.attribute("addr", X.Addr);
            J.attribute("value", X.Val);
            J.attribute("bytes", int64_t(X.Bytes));
            J.attribute("object", object(X.Object));
            optNode(J, "object_offset", X.ObjectOffset);
          });
      });
      J.attributeArray("ends", [&] {
        for (const End &X : Ends)
          J.object([&] {
            J.attribute("kind", X.Kind);
            J.attribute("guard", X.Guard);
            if (StringRef(X.Kind) == "return")
              J.attributeArray("values", [&] {
                for (int N : X.N)
                  J.value(N);
              });
            else
              J.attribute("callee", json::fixUTF8(X.Callee));
          });
      });
    });
  }

  void writeRange(json::OStream &J, const Value *V) {
    if (auto R = rangeOf(V))
      J.attributeArray("range", [&] {
        J.value(toString(R->getLower(), 10, false));
        J.value(toString(R->getUpper(), 10, false));
      });
  }

  static const char *levelName(OptimizationLevel Level) {
    return Level == OptimizationLevel::O1   ? "1"
           : Level == OptimizationLevel::O2 ? "2"
           : Level == OptimizationLevel::O3 ? "3"
                                            : "other";
  }

  // Inline chain of an instruction, innermost first: file:line:column<file:line:column<...
  static std::string chain(const DILocation *D) {
    std::string S;
    for (; D; D = D->getInlinedAt()) {
      if (!S.empty())
        S += "<";
      S += (sys::path::filename(D->getFilename()) + ":" + Twine(D->getLine()) + ":" + Twine(D->getColumn())).str();
    }
    return S;
  }

  std::string json(StringRef Id, unsigned Index, OptimizationLevel Level, bool Complete, bool OnDemand = false) {
    std::string S;
    raw_string_ostream OS(S);
    OS.SetBufferSize(1 << 14); // json::quote writes single characters
    json::OStream J(OS);
    J.object([&] {
      J.attribute("schema", "pare.region_contract.v2");
      J.attribute("kind", L ? "loop" : Seg ? "straight_block" : LI.empty() ? "acyclic_function" : "function");
      J.attribute("contract_complete", Complete);
      if (Ctx) {
        J.attribute("region_mode", Skip.empty() ? "full" : "guarded_fast_path");
        J.attribute("has_fallback_exit", !Skip.empty());
      }
      if (!Skip.empty())
        writeFallback(J);
      J.attributeObject("metadata", [&] {
        J.attribute("module", json::fixUTF8(F.getParent()->getModuleIdentifier()));
        J.attribute("function", json::fixUTF8(F.getName()));
        J.attribute("demangled", json::fixUTF8(demangle(F.getName().str())));
        J.attribute("region_id", json::fixUTF8(Id));
        J.attribute("hook", Ctx && Ctx->AtOnce ? "optimizer_early" : "vectorizer_start");
        if (OnDemand)
          J.attribute("on_demand", true); // written because another region refers to it
        J.attribute("opt_level", levelName(Level));
        J.attribute("optsize", F.hasFnAttribute(Attribute::OptimizeForSize) || F.hasFnAttribute(Attribute::MinSize));
        const BasicBlock *H = L ? L->getHeader() : Seg ? Seg->Pieces[0].B : &F.getEntryBlock();
        J.attribute("header", blockName(H, BlockId.lookup(H)));
        J.attribute("header_block", BlockId.lookup(H));
        J.attribute("blocks", int64_t(L ? L->getNumBlocks() : Seg ? Seg->Pieces.size() : F.size()));
        J.attribute("instructions", int64_t(Insts.size()));
        std::string Source;
        if (L) {
          J.attribute("loop_index", int64_t(Index));
          J.attribute("depth", int64_t(L->getLoopDepth()));
          J.attribute("innermost", L->isInnermost());
          J.attribute("loop_simplify_form", L->isLoopSimplifyForm());
          J.attribute("rotated", L->isRotatedForm());
          if (const Loop *Up = L->getParentLoop())
            J.attribute("parent_header", BlockId.lookup(Up->getHeader()));
          if (DebugLoc D = L->getStartLoc())
            Source = (D->getFilename() + ":" + Twine(D.getLine())).str();
        } else if (Seg) {
          J.attribute("loop_depth", int64_t(Seg->Around ? Seg->Around->getLoopDepth() : 0)); // of the loops around it
          place(J, "starts_at", Seg->Pieces[0].First);
          J.attribute("follows_loop", Seg->AfterLoop);
          J.attribute("leads_to_loop", Seg->BeforeLoop);
          for (const Instruction *I : Insts)
            if (const DILocation *D = I->getDebugLoc().get(); D && D->getLine()) {
              Source = (D->getFilename() + ":" + Twine(D->getLine())).str();
              break;
            }
        } else if (const DISubprogram *D = F.getSubprogram()) {
          Source = (D->getFilename() + ":" + Twine(D->getLine())).str();
        }
        if (!Source.empty())
          J.attribute("source", json::fixUTF8(Source));
        J.attributeArray("inlined_inner_loops", [&] {
          for (auto &[B, T] : Inlined)
            J.object([&] {
              J.attribute("header", blockName(B, BlockId.lookup(B)));
              J.attribute("trip", int64_t(T));
            });
        });
        if (Ctx)
          J.attributeArray("inlined_calls", [&] {
            for (const InlinedCall &X : InlinedCalls)
              J.object([&] {
                J.attribute("inst", X.Inst);
                J.attribute("callee", json::fixUTF8(X.X->Fn->getName()));
                J.attribute("instructions", int64_t(X.X->Own));
                J.attribute("depth", int64_t(X.Depth));
              });
          });
        if (Complete)
          writeTarget(J);
        if (Complete && sink().Undef) {
          J.attribute("has_undef", hasUndef());
          J.attribute("undef_decides", UndefDecides); // not only a start value nobody reads or a result
        }
        if (Complete && sink().Float)
          J.attribute("has_float", any_of(G.N, [](const Node &X) { return (X.Flags & Ieee) != 0; }));
        if (sink().Locs) {
          StringSet<> Seen;
          J.attributeArray("locs", [&] {
            for (const Instruction *I : Insts)
              if (std::string C = chain(I->getDebugLoc().get()); !C.empty() && Seen.insert(C).second)
                J.value(json::fixUTF8(C));
          });
        }
      });
      if (!Complete) {
        writeUnaccounted(J);
        return;
      }
      if (L)
        writeLoop(J);
      else if (Seg)
        writeInputs(J);
      else
        writeArguments(J);
      writeEffects(J);
      writeExits(J);
      if (sink().FunctionMode && !Seg)
        writeFunction(J);
      J.attributeObject("body", [&] {
        if (L) {
          J.attributeArray("phis", [&] {
            for (const Phi &P : Phis)
              J.object([&] {
                J.attribute("node", P.Node);
                J.attribute("ptr", P.P->getType()->isPointerTy());
                if (sink().Blocks)
                  place(J, "made_at", P.P);
                J.attribute("init", P.Init);
                J.attribute("next", P.Next);
                if (unsigned Fl = sink().Float ? fastMath(*P.P) : 0) {
                  J.attributeBegin("fmf");
                  J.rawValue([&](raw_ostream &OS) { fastMathList(OS, Fl); });
                  J.attributeEnd();
                }
                if (P.Step >= 0)
                  J.attributeObject("affine", [&] {
                    J.attribute("start", P.Start);
                    J.attribute("step", P.Step);
                    J.attribute("source", P.Source);
                    J.attribute("nuw", P.NUW); // the SCEV flags, a hint
                    J.attribute("nsw", P.NSW);
                  });
                else
                  J.attribute("affine", nullptr);
              });
          });
          J.attribute("backedge", Backedge);
        }
        auto Pairs = [&](StringRef Key, const std::vector<std::pair<int, int>> &V) {
          J.attributeArray(Key, [&] {
            for (auto &[A, B] : V)
              J.array([&] {
                J.value(A);
                J.value(B);
              });
          });
        };
        Pairs("no_poison_facts", Facts);
        Pairs("assumes", Assumes);
        J.attributeArray("entry_conditions", [&] {
          for (int C : EntryConds)
            J.value(C);
        });
        J.attributeArray("opaque", [&] {
          for (auto &[K, V] : Opaque)
            J.value(K);
        });
        writeNodes(J);
      });
      writeObjects(J);
      writeGlobals(J);
      writeUnaccounted(J);
    });
    OS.flush();
    return S;
  }

  // The part of the region that the contract does not describe, and how it is left for it.
  // The region is only what happens until one of these exits is taken. There a call would come that has no
  // contract, and nothing is said about what it does.
  void writeFallback(json::OStream &J) {
    auto Each = [&](auto Get) {
      for (size_t I = 0; I < Exits.size(); ++I)
        if (Exits[I].To && Skip.contains(Exits[I].To))
          J.value(Get(int64_t(I)));
    };
    J.attributeArray("fallback_guard", [&] { Each([&](int64_t I) { return int64_t(Exits[size_t(I)].Cond); }); });
    J.attributeObject("fallback", [&] {
      J.attributeArray("exits", [&] { Each([](int64_t I) { return I; }); });
      reasons(J, "instead_of", Blockers);
    });
  }
  void writeUnaccounted(json::OStream &J) { reasons(J, "unaccounted", Unaccounted); }
  void reasons(json::OStream &J, StringRef Key, const std::vector<std::pair<int, Reason>> &List) {
    J.attributeArray(Key, [&] {
      for (auto &[I, R] : List)
        J.object([&] {
          J.attribute("inst", I);
          J.attribute("reason", R.Code);
          J.attribute("detail", json::fixUTF8(R.Detail));
        });
    });
  }

  void writeLoop(json::OStream &J) {
    DominatorTree &DT = AM.getResult<DominatorTreeAnalysis>(F);
    J.attributeArray("live_ins", [&] {
      for (const LiveIn &X : LiveIns)
        J.object([&] {
          J.attribute("node", X.Node);
          J.attribute("kind", X.PhiEntry ? "phi_entry" : valueKind(X.V));
          J.attribute("ptr", X.V->getType()->isPointerTy());
          if (X.V->hasName())
            J.attribute("name", json::fixUTF8(X.V->getName()));
          if (auto *A = dyn_cast<Argument>(X.V))
            J.attribute("arg", int64_t(A->getArgNo()));
          if (sink().Blocks)
            place(J, "made_at", X.V);
          optNode(J, "def", X.Def);
          auto *I = dyn_cast<Instruction>(X.V);
          J.attribute("dominates_header", X.PhiEntry || !I || DT.dominates(I, L->getHeader()));
          writeRange(J, X.V);
          pointerAttributes(J, X.V);
        });
    });

    J.attributeObject("trip", [&] {
      J.attribute("trip_kind", Bounded ? "counted" : "transition_only"); // counts with a condition stay listed
      // "counted" bounds the turns; a turn also has to end, which nested loops may not.
      J.attribute("trip_bounded", Bounded);
      optNode(J, "exact", Btc);
      optNode(J, "symbolic_max", SymMax);
      if (ConstMax.empty())
        J.attribute("constant_max", nullptr);
      else
        J.attribute("constant_max", ConstMax);
      if (!BtcText.empty())
        J.attribute("text", BtcText);
      J.attributeArray("counted_exits", [&] {
        for (const Counted &C : CountedExits)
          J.object([&] {
            J.attribute("block", BlockId.lookup(C.B));
            J.attribute("count", C.Count);
            J.attribute("exact", C.Exact);
            J.attribute("source", C.Source);
            optNode(J, "requires", C.Requires);
          });
      });
    });
    J.attributeArray("direct_live_outs", [&] {
      for (auto &[I, N] : DirectOuts)
        J.array([&] {
          for (int X : N)
            J.value(X);
        });
    });
    if (sink().Blocks)
      J.attributeArray("live_outs_made_at", [&] { // of the values listed there, in the same order
        for (auto &[I, N] : DirectOuts)
          J.array([&] {
            J.value(BlockId.lookup(I->getParent()));
            J.value(int64_t(std::distance(I->getParent()->begin(), I->getIterator())));
          });
      });
  }

  void writeLoopCall(json::OStream &J, const LoopCall &C) {
    auto List = [&](StringRef Key, ArrayRef<int> V) {
      J.attributeArray(Key, [&] {
        for (int X : V)
          J.value(X);
      });
    };
    if (C.Fn) {
      J.attribute("callee", json::fixUTF8(C.Fn->Id));
      J.attribute("callee_bounded", C.Fn->Bounded);
      J.attribute("can_panic", C.Fn->CanPanic);
      J.attributeArray("arg_objects", [&] { // per argument of the function: what it points into, -1 if unknown
        for (const Value *V : C.ArgObjects)
          J.value(object(V));
      });
    } else {
      J.attribute("child", json::fixUTF8(C.Child->Id));
      J.attribute("child_bounded", C.Child->Bounded);
    }
    List("args", C.Args);           // values of the child's live_ins or of the function's args, in order
    List("selectors", C.Selectors); // the child leaves by its first exit whose selector is set, else by the last
    List("exits", C.Conds);         // condition here for each exit of the child, in order
    if (C.Fn) // a function comes back by its first exit, and panics by the second if there is one
      List("returns", C.Returns);
    else
      J.attributeArray("outs", [&] { // value here, term of the child it stands for (as of the child's last turn)
        for (auto &[Here, There] : C.Outs)
          J.array([&] {
            J.value(Here);
            J.value(There);
          });
      });
    auto Memory = [&](StringRef Key, ArrayRef<const Value *> V) { // -1: anything
      J.attributeArray(Key, [&] {
        for (const Value *X : V)
          J.value(object(X));
      });
    };
    Memory("reads", C.Reads);
    Memory("writes", C.Writes);
  }

  void writeEffects(json::OStream &J) {
    MemorySSA *MSSA = nullptr;
    int FirstStore = INT_MAX;
    bool AnyLoad = false;
    for (const Effect &E : Effects) {
      if (E.Store)
        FirstStore = std::min(FirstStore, E.Ord);
      else
        AnyLoad |= StringRef(E.Kind) != "lut";
    }
    if (L && AnyLoad && FirstStore != INT_MAX)
      MSSA = &AM.getResult<MemorySSAAnalysis>(F).getMSSA();

    J.attributeArray("effects", [&] {
      for (const Effect &E : Effects)
        J.object([&] {
          StringRef Op = E.Op;
          J.attribute("kind", Op);
          J.attribute("ord", E.Ord);
          J.attribute("block", E.Block);
          J.attribute("inst", E.Inst);
          J.attribute("guard", E.Guard);
          J.attribute("volatile", false);
          J.attribute("atomic", false);
          J.attribute("per_iteration_noalias_metadata", E.ScopedNoAlias);
          if (E.Call >= 0)
            return writeLoopCall(J, Calls[size_t(E.Call)]);
          bool Plain = Op == "load" || Op == "store", Compare = Op == "mem_compare";
          if (Plain) {
            J.attribute("addr", E.Addr);
            J.attribute("value", E.Val);
            J.attribute("bytes", int64_t(E.Bytes));
            J.attribute("align", int64_t(E.Align));
            if (E.Nontemporal)
              J.attribute("nontemporal", true);
          } else {
            J.attribute(E.Store ? "dst" : Compare ? "lhs" : "ptr", E.Addr);
            if (E.Two)
              J.attribute(Compare ? "rhs" : "src", E.Source2.Addr);
            if (Op == "bulk_fill" || Op == "mem_find")
              J.attribute("val", E.Val);
            J.attribute("len", E.Len);
            if (E.Store)
              J.attribute("align", int64_t(E.Align));
            if (E.Store && E.Two)
              J.attribute("src_align", int64_t(E.SourceAlign));
            if (Compare)
              J.attribute("ordered", E.Signed);
            if (!E.Store)
              J.attribute("value", E.Result);
          }
          J.attribute("object", object(E.Object));
          optNode(J, "object_offset", E.ObjectOffset);
          J.attribute("global", E.Global);
          if (E.Two) {
            J.attribute("second_object", object(E.Source2.Object));
            optNode(J, "second_object_offset", E.Source2.ObjectOffset);
            J.attribute("second_global", E.Source2.Global);
          }
          if (!E.Store)
            J.attribute("load_after_store", FirstStore < E.Ord);
          if (MSSA && Op == "load" && !E.InnerCopy)
            if (auto *A = dyn_cast_or_null<MemoryUse>(MSSA->getMemoryAccess(E.I))) {
              // Advisory: MemorySSA may use scoped metadata, so consumers must rely on `ord`.
              const MemoryAccess *D = A->getDefiningAccess();
              J.attribute("mssa_hint", MSSA->isLiveOnEntryDef(D) || !L->contains(D->getBlock()) ? "outside"
                                       : isa<MemoryPhi>(D)                                      ? "carried_or_merge"
                                                                                                : "same_iteration_store");
            }
        });
    });

    J.attributeObject("footprint", [&] {
      J.attributeArray("ranges", [&] {
        for (const Effect &E : Effects)
          J.object([&] {
            if (E.Call >= 0) {
              J.attribute("kind", "child");
              J.attribute("extent_proved", false);
              return;
            }
            writeStream(J, E);
            if (E.Two)
              J.attributeObject("second", [&] { writeStream(J, E.Source2); });
          });
      });
      J.attributeArray("dependences", [&] {
        for (const Dep &D : Deps)
          J.object([&] {
            J.attribute("store_object", object(D.A));
            J.attribute("other_object", object(D.B));
            J.attribute("relation", D.Relation);
            J.attribute("obligation", StringRef(D.Relation) == "no_alias" ? "none" : "prove_disjoint_or_keep_order");
            J.attribute("per_iter_noalias_ignored", D.Scoped);
            auto List = [&](StringRef K, ArrayRef<int> V) {
              J.attributeArray(K, [&] {
                for (int X : V)
                  J.value(X);
              });
            };
            List("stores", D.EA);
            List("others", D.EB);
          });
      });
    });
  }

  void writeStream(json::OStream &J, const Stream &S) {
    StringRef Kind = S.Kind;
    bool Counted = !L || Bounded;
    J.attribute("kind", Kind);
    J.attribute("source", S.Source);
    J.attribute("is_affine", S.Stride >= 0);
    // Can the bytes touched by the whole region be named before it runs (in an acyclic region: from
    // base and bound)? Otherwise this record says something about single accesses only.
    J.attribute("extent_proved", Kind == "affine" ? Counted
                                                  : Kind != "monotonic_cursor" && Kind != "in_object" && Kind != "opaque_addr");
    optNode(J, "base", S.Base);
    optNode(J, "start", S.Start);
    optNode(J, "stride", S.Stride);
    if (S.Start >= 0 && G.isConst(S.Start))
      J.attribute("start_bytes", G[S.Start].V.getSExtValue());
    if (S.Stride >= 0 && G.isConst(S.Stride) && G[S.Stride].W == 64)
      J.attribute("stride_bytes", G[S.Stride].V.getSExtValue());
    optNode(J, "lo", S.Lo);
    optNode(J, "hi", S.Hi);
    if (S.RangeHi) {
      J.attribute("offset_lo", int64_t(S.RangeLo));
      J.attribute("offset_hi", int64_t(S.RangeHi));
    }
    if (Kind == "bounded_symbolic") {
      J.attribute("index", S.Index);
      J.attribute("scale", int64_t(S.Scale));
      J.attribute("bound", S.Bound);
      J.attribute("inclusive", S.Inclusive);
    }
    if (Kind == "monotonic_cursor") {
      J.attribute("cursor_phi", S.Cursor);
      J.attribute("scale", int64_t(S.Scale));
      J.attribute("max_advance", int64_t(S.Advance));
    }
    if (!S.Text.empty())
      J.attribute("text", S.Text);
  }

  void writeExits(json::OStream &J) {
    J.attributeArray("exits", [&] {
      for (size_t I = 0; I < Exits.size(); ++I)
        J.object([&] {
          const ExitEdge &X = Exits[I];
          bool Never = X.Thrown || (X.To && Cold.contains(X.To));
          // A panic inside a called function gets a block number of its own: it is no edge of this function.
          J.attribute("from_block", X.Thrown ? int(F.size() + I) : BlockId.lookup(X.From));
          if (X.To)
            J.attribute("to_block", BlockId.lookup(X.To));
          else
            J.attribute("to_block", nullptr);
          J.attribute("target_kind", Never ? "noreturn_panic" : comesBack(X) ? "return" : Skip.contains(X.To) ? "fallback" : "normal");
          if (Never) {
            Panic P = X.Thrown ? Panic{X.Callee, X.Acts} : panic(X.To);
            J.attribute("noreturn_callee", json::fixUTF8(P.Callee));
            J.attribute("effects_on_the_way", P.Effects);
          }
          if (X.Thrown)
            J.attribute("in_call", InstId.lookup(X.Thrown));
          J.attribute("cond", X.Cond);
          J.attribute("ord", X.Ord);
          J.attributeArray("effects_before", [&] {
            for (size_t K = 0; K < Effects.size(); ++K)
              if (Effects[K].Ord < X.Ord)
                J.value(int64_t(K));
          });
          if (Seg && comesBack(X)) { // the first value says where it goes on, then come the outputs
            J.attribute("continuation", X.Goes);
            J.attributeArray("absent", [&] {
              for (int I : X.Absent)
                J.value(I);
            });
          }
          if (comesBack(X))
            J.attributeArray("values", [&] {
              for (int N : X.Values)
                J.value(N);
            });
          else
            J.attributeArray("live_outs", [&] {
              for (const ExitValue &V : ExitValues)
                if (V.Exit == int(I))
                  J.array([&] {
                    for (int N : V.N)
                      J.value(N);
                  });
            });
        });
    });
    if (!L)
      J.attributeArray("returns", [&] {
        for (size_t I = 0; I < Exits.size(); ++I)
          if (comesBack(Exits[I]))
            J.value(int64_t(I));
      });

    J.attributeObject("accounting", [&] {
      J.attribute("instructions", int64_t(Insts.size()));
      rawArray(J, "roles", seq<size_t>(0, Insts.size()), [&](raw_ostream &OS, size_t I) {
        OS << "[\"" << Insts[I]->getOpcodeName() << "\",";
        if (Role[I])
          OS << '"' << Role[I] << '"';
        else
          OS << "null";
        for (int N : RoleNodes[I])
          OS << ',' << N;
        OS << ']';
      });
    });
  }
};

// If calls are all that keeps E from describing its region: the same region up to the first of them.
std::unique_ptr<Extractor> withoutCalls(const Extractor &E) {
  if (!E.Ctx || !E.OnlyCalls)
    return nullptr;
  auto Fast = std::make_unique<Extractor>(E.F, E.L, E.AM, E.LI, E.Children, E.Ctx);
  Fast->Skip.insert(E.Blocked.begin(), E.Blocked.end());
  Fast->Blockers = E.Unaccounted;
  return Fast->run() ? std::move(Fast) : nullptr;
}

bool CallGraphInfo::step(Callee &X) {
  if (X.Step != Callee::Open)
    return X.Step == Callee::Yes;
  X.Step = Callee::No;
  Sink &S = sink();
  Function &F = const_cast<Function &>(*X.Fn);
  X.Asked = S.wantsAcyclic(F);
  if (Depth >= MaxCallDepth) {
    X.Why = "calls nested too deep";
    return false;
  }
  ++Depth;
  Touched.push_back({&F, Used::of(F, FAM)});
  LoopInfo &LI = FAM.getResult<LoopAnalysis>(F);
  auto E = std::make_unique<Extractor>(F, nullptr, FAM, LI, X.Loops, this);
  bool Ok = E->run() && E->describe(X), Straight = LI.empty();
  if (Ok) {
    X.Step = Callee::Yes;
  } else {
    SmallVector<StringRef, 4> Codes;
    for (auto &[I, R] : E->Unaccounted)
      if (!is_contained(Codes, StringRef(R.Code)))
        Codes.push_back(R.Code);
    X.Why = join(Codes, ", ");
  }
  X.Seen = Straight ? &S.AcyclicSeen : &S.Whole;
  X.Kept = !Ok ? nullptr : Straight ? &S.AcyclicComplete : &S.WholeComplete;
  if (Ok || X.Asked) {
    std::unique_ptr<Extractor> Fast = Ok ? nullptr : withoutCalls(*E);
    if (Fast) {
      Callee Unused; // only to find out what it refers to
      if (Fast->describe(Unused)) {
        X.Uses = Unused.Uses;
        X.Kept = Straight ? &S.AcyclicGuarded : &S.WholeGuarded;
        E = std::move(Fast);
      }
    }
    if (Ok && Straight && S.FunctionMode)
      E->summarizeFunction();
    X.Line = E->json(X.Id, 0, Level, X.Kept != nullptr, !X.Asked);
  }
  --Depth;
  return Ok;
}

void CallGraphInfo::emit(Callee &X) {
  SmallVector<Callee *, 8> Work{&X};
  while (!Work.empty()) {
    Callee &Y = *Work.pop_back_val();
    if (Y.Emitted || Y.Line.empty())
      continue;
    Y.Emitted = true;
    sink().line(Y.Line);
    std::string().swap(Y.Line);
    ++*Y.Seen;
    if (Y.Kept)
      ++*Y.Kept;
    sink().OnDemand += !Y.Asked;
    Work.append(Y.Uses.begin(), Y.Uses.end());
  }
}

// Without calls, one function at a time where the vectorizer starts. With calls the whole module at once,
// just before that, while no function has been vectorized yet. When a program is linked with full LTO there
// is no such place, and functions come one at a time there too: of two, the later one has not been
// optimized to the end, and the earlier one has been vectorized already.
struct ContractPass : PassInfoMixin<ContractPass> {
  OptimizationLevel Level;
  std::unique_ptr<CallGraphInfo> Late;
  const Module *LateFor = nullptr;
  Function *Last = nullptr;
  explicit ContractPass(OptimizationLevel L) : Level(L) {}

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &MAM) {
    FunctionAnalysisManager &AM = MAM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
    CallGraphInfo Ctx(M, AM, Level);
    Ctx.AtOnce = true;
    std::vector<std::pair<Function *, unsigned>> Before;
    for (Callee *X : Ctx.Order) {
      Function *F = const_cast<Function *>(X->Fn);
      Before.push_back({F, Used::of(*F, AM)});
    }
    for (auto &[F, Bits] : Before)
      function(*F, AM, &Ctx);
    for (auto &[F, Bits] : Before)
      Used::restore(*F, AM, Bits);
    return PreservedAnalyses::all();
  }

  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM) {
    if (!sink().Calls) {
      function(F, AM, nullptr);
      return PreservedAnalyses::all();
    }
    if (!Late || LateFor != F.getParent()) {
      Late = std::make_unique<CallGraphInfo>(*F.getParent(), AM, Level);
      LateFor = F.getParent();
      Last = nullptr;
    }
    // Between two visits only these two functions have been worked on.
    if (Last)
      Late->refresh(Last);
    Late->refresh(&F);
    Last = &F;
    function(F, AM, Late.get());
    // Backwards, since a function can be there twice.
    for (auto &[H, Bits] : reverse(Late->Touched))
      if (H != &F)
        Used::restore(*H, AM, Bits);
    Late->Touched.clear();
    return PreservedAnalyses::all();
  }

  void function(Function &F, FunctionAnalysisManager &AM, CallGraphInfo *Ctx) {
    Sink &S = sink();
    if (F.hasAvailableExternallyLinkage()) { // the defining module reports it
      ++S.Skipped;
      return;
    }
    if (!S.Functions++)
      S.Module = F.getParent()->getModuleIdentifier();
    LoopInfo &LI = AM.getResult<LoopAnalysis>(F);
    ChildMap Local;
    Callee *Self = Ctx ? Ctx->of(&F) : nullptr;
    ChildMap &Children = Self ? Self->Loops : Local;
    if (LI.empty()) {
      if (!S.wantsAcyclic(F))
        return;
      if (Ctx) {
        Ctx->step(*Self);
        return Ctx->emit(*Self);
      }
      Extractor E(F, nullptr, AM, LI, Children);
      bool Ok = E.run();
      ++S.AcyclicSeen;
      S.AcyclicComplete += Ok;
      if (Ok && S.FunctionMode)
        E.summarizeFunction();
      S.line(E.json((F.getName() + "#fn").str(), 0, Level, Ok));
      return;
    }
    ++S.WithLoops;
    SmallPtrSet<const Loop *, 8> Covered;
    SmallVector<Loop *, 4> All = LI.getLoopsInPreorder();
    std::vector<std::string> Lines(All.size());
    std::vector<Callee *> Uses;
    for (size_t I = All.size(); I-- > 0;) { // children before their parents
      Loop *L = All[I];
      ++S.Loops;
      S.Innermost += L->isInnermost();
      auto E = std::make_unique<Extractor>(F, L, AM, LI, Children, Ctx);
      bool Ok = E->run();
      S.Complete += Ok;
      if (Ok)
        Covered.insert(L);
      std::string Id = (F.getName() + "#L" + Twine(I)).str();
      std::optional<ChildInfo> Info;
      if (Ctx || L->getParentLoop())
        Info = E->childInfo(Id, Ok);
      std::unique_ptr<Extractor> Fast = Ok ? nullptr : withoutCalls(*E);
      if (Fast) {
        ++S.Guarded;
        E = std::move(Fast);
      }
      if (Ok && S.FunctionMode && LI.getTopLevelLoops().size() == 1 && !L->getParentLoop())
        E->summarizeFunction();
      Lines[I] = E->json(Id, unsigned(I), Level, Ok || !E->Skip.empty());
      if (Ok || !E->Skip.empty())
        for (const LoopCall &C : E->Calls)
          if (C.Fn)
            Uses.push_back(C.Fn);
      if (Info) // last, since E holds pointers into the map
        Children[L] = std::move(*Info);
    }
    for (const std::string &X : Lines)
      S.line(X);
    if (S.Blocks)
      for (const std::string &X : between(F, AM, LI, Children, Ctx, Covered, Uses))
        S.line(X);
    for (Callee *X : Uses)
      Ctx->emit(*X);
    if (Ctx && S.wantsAcyclic(F)) {
      Ctx->step(*Self);
      Ctx->emit(*Self);
    }
  }
  // The code around and between the loops of F. What turns out to have no terms only when it is evaluated is left out,
  // and everything split anew.
  std::vector<std::string> between(Function &F, FunctionAnalysisManager &AM, LoopInfo &LI, ChildMap &Children, CallGraphInfo *Ctx,
                                   const SmallPtrSetImpl<const Loop *> &Covered, std::vector<Callee *> &Uses) {
    Sink &S = sink();
    SmallPtrSet<const Instruction *, 8> Refused;
    for (unsigned Try = 0;; ++Try) {
      Extractor Scout(F, nullptr, AM, LI, Children, Ctx);
      std::vector<Segment> Parts = Scout.segments(Covered, Refused);
      std::vector<std::string> Lines;
      std::vector<Callee *> Called;
      unsigned Good = 0;
      size_t Before = Refused.size();
      for (const Segment &P : Parts) {
        auto E = std::make_unique<Extractor>(F, nullptr, AM, LI, Children, Ctx);
        E->Seg = &P;
        bool Ok = E->run();
        Good += Ok;
        if (Ok)
          for (const LoopCall &C : E->Calls)
            Called.push_back(C.Fn);
        else if (Try < 4)
          for (auto &[I, R] : E->Unaccounted)
            if (I >= 0)
              Refused.insert(E->Insts[size_t(I)]);
        Lines.push_back(E->json((F.getName() + "#S" + Twine(Lines.size())).str(), 0, Level, Ok));
      }
      if (Refused.size() != Before)
        continue;
      S.BlocksSeen += Parts.size();
      S.BlocksComplete += Good;
      Uses.insert(Uses.end(), Called.begin(), Called.end());
      return Lines;
    }
  }
  static bool isRequired() { return true; }
};

// What the optimizer left behind: which loops and functions ended up with vector code. Runs last and
// reads only. It keeps its own dominator tree and loop info, so no analysis cache is touched.
struct PostOptPass : PassInfoMixin<PostOptPass> {
  OptimizationLevel Level;
  explicit PostOptPass(OptimizationLevel L) : Level(L) {}

  static bool vectorial(const Instruction &I) {
    return I.getType()->isVectorTy() || any_of(I.operands(), [](const Use &U) { return U->getType()->isVectorTy(); });
  }

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    for (Function &F : M)
      if (!F.isDeclaration() && !F.hasAvailableExternallyLinkage())
        report(F);
    return PreservedAnalyses::all();
  }

  void report(Function &F) {
    DominatorTree DT(F);
    LoopInfo LI(DT);
    struct Count {
      uint64_t Total = 0, Vector = 0;
    };
    Count All;
    DenseMap<const Loop *, Count> Per;
    for (const BasicBlock &B : F)
      for (const Instruction &I : B) {
        bool V = vectorial(I);
        ++All.Total;
        All.Vector += V;
        if (const Loop *L = LI.getLoopFor(&B)) { // the innermost loop only
          ++Per[L].Total;
          Per[L].Vector += V;
        }
      }
    // LLVM marks the vector loop and its scalar remainder alike, so the mark alone means: a remainder,
    // or a loop that was only interleaved.
    unsigned Scalar = 0, Vectorized = 0, Marked = 0;
    SmallVector<std::pair<const Loop *, const char *>, 8> Kinds;
    for (const Loop *L : LI.getLoopsInPreorder()) {
      bool V = Per[L].Vector != 0, Mark = getBooleanLoopAttribute(L, "llvm.loop.isvectorized");
      Vectorized += V || Mark;
      Marked += !V && Mark;
      Scalar += !V && !Mark;
      Kinds.push_back({L, V ? "vector" : Mark ? "remainder" : "scalar"});
    }
    std::string S;
    raw_string_ostream OS(S);
    json::OStream J(OS);
    J.object([&] {
      J.attribute("schema", "pare.llvm_post_opt.v1");
      J.attribute("module", json::fixUTF8(F.getParent()->getModuleIdentifier()));
      J.attribute("function", json::fixUTF8(F.getName()));
      J.attribute("demangled", json::fixUTF8(demangle(F.getName().str())));
      J.attribute("opt_level", Extractor::levelName(Level));
      J.attribute("scalar_loops", int64_t(Scalar));
      J.attribute("vectorized_loops", int64_t(Vectorized));
      J.attribute("remainder_loops", int64_t(Marked)); // counted in vectorized_loops
      J.attribute("total_insns", int64_t(All.Total));
      J.attribute("vector_insns", int64_t(All.Vector));
      J.attribute("is_vectorized", LI.empty() ? All.Vector != 0 : Vectorized != Marked);
      J.attributeArray("loops", [&] {
        for (auto &[L, Kind] : Kinds)
          J.object([&] {
            J.attribute("kind", Kind);
            if (DebugLoc D = L->getStartLoc())
              J.attribute("source", json::fixUTF8((D->getFilename() + ":" + Twine(D.getLine())).str()));
            J.attribute("depth", int64_t(L->getLoopDepth()));
            J.attribute("insns", int64_t(Per[L].Total));
            J.attribute("vector_insns", int64_t(Per[L].Vector));
          });
      });
    });
    sink().line(S);
  }
  static bool isRequired() { return true; }
};

} // namespace

extern "C" LLVM_ATTRIBUTE_VISIBILITY_DEFAULT PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "pare_contract", LLVM_VERSION_STRING, [](PassBuilder &PB) {
            if (!sink().enabled())
              return;
            // Both are asked while the pipeline is put together, in the order of the pipeline.
            auto Early = std::make_shared<bool>(false);
            PB.registerOptimizerEarlyEPCallback([Early](ModulePassManager &MPM, OptimizationLevel L, ThinOrFullLTOPhase Phase) {
              if (!sink().Calls || L == OptimizationLevel::O0 || Phase == ThinOrFullLTOPhase::ThinLTOPreLink)
                return;
              *Early = true;
              MPM.addPass(ContractPass(L));
            });
            PB.registerVectorizerStartEPCallback([Early](FunctionPassManager &FPM, OptimizationLevel L) {
              if (L != OptimizationLevel::O0 && !std::exchange(*Early, false))
                FPM.addPass(ContractPass(L));
            });
            PB.registerOptimizerLastEPCallback([](ModulePassManager &MPM, OptimizationLevel L, ThinOrFullLTOPhase Phase) {
              if (L != OptimizationLevel::O0 && Phase != ThinOrFullLTOPhase::ThinLTOPreLink && Phase != ThinOrFullLTOPhase::FullLTOPreLink)
                MPM.addPass(PostOptPass(L));
            });
            PB.registerFullLinkTimeOptimizationLastEPCallback([](ModulePassManager &MPM, OptimizationLevel L) {
              if (L != OptimizationLevel::O0)
                MPM.addPass(PostOptPass(L));
            });
            PB.registerPipelineParsingCallback([](StringRef Name, ModulePassManager &MPM, ArrayRef<PassBuilder::PipelineElement>) {
              if (Name == "pare-post-opt")
                MPM.addPass(PostOptPass(OptimizationLevel::O3));
              else if (Name == "pare-contract-module")
                MPM.addPass(ContractPass(OptimizationLevel::O3));
              else
                return false;
              return true;
            });
            PB.registerPipelineParsingCallback([](StringRef Name, FunctionPassManager &FPM, ArrayRef<PassBuilder::PipelineElement>) {
              if (Name != "pare-contract")
                return false;
              FPM.addPass(ContractPass(OptimizationLevel::O3));
              return true;
            });
          }};
}
