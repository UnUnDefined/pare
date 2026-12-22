// pare_contract.cpp - extract a LoopContract from every natural loop, inside rustc's own LLVM.
//
// Loaded with `rustc -Zllvm-plugins=libpare_contract.so`. Runs at VectorizerStart, before the
// loop vectorizer and the runtime unroller, and never changes the IR. With PARE_CONTRACT_OUT=<dir>
// it writes one JSON line per loop; without it, no pass is registered.
//
// The rule that everything here serves: each instruction in the loop gets exactly one role, or the
// loop is marked incomplete with a reason. LLVM's analyses (SCEV, AA, MemorySSA) propose strides,
// trip counts and alias facts; the exact bit-vector terms are emitted next to them, so the consumer
// can check every proposal instead of trusting it. Documented in docs/layer1_llvm_contract_report.md.

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/AliasAnalysis.h"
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

constexpr unsigned MaxInstructions = 4096; // per loop, before inlining constant-trip inner loops
constexpr unsigned MaxNodes = 30000;
constexpr unsigned MaxInnerTrip = 64;
constexpr unsigned MaxPairs = 4096;

// ---------------------------------------------------------------------------------------------
// Output: one append-only file per process, one JSON value per line, closed by a summary line.

struct Sink {
  std::mutex Lock;
  std::string Buffer, Dir;
  int Fd = -1;
  bool WriteFailed = false;
  bool FunctionMode = false;
  // Also print each SCEV. For people only, and slow: every print numbers the whole module again.
  bool Text = false;
  std::string Module; // the first one seen, names the crate
  std::atomic<uint64_t> Functions{0}, Skipped{0}, WithLoops{0}, Loops{0}, Innermost{0}, Complete{0};

  Sink() {
    if (const char *D = std::getenv("PARE_CONTRACT_OUT"))
      Dir = D;
    if (const char *M = std::getenv("PARE_CONTRACT_FUNCTION"))
      FunctionMode = StringRef(M) == "1";
    if (const char *M = std::getenv("PARE_CONTRACT_TEXT"))
      Text = StringRef(M) == "1";
  }
  bool enabled() const { return !Dir.empty(); }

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

enum Flag : unsigned { NUW = 1, NSW = 2, Exact = 4, Disjoint = 8, NNeg = 16, SameSign = 32, InBounds = 64 };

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
  int ite(int C, int A, int B) { return mk("ite", (*this)[A].W, {C, A, B}); }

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

  int intern(Node X) {
    hash_code H = hash_combine(StringRef(X.Op), X.W, X.Flags, X.Aux, hash_combine_range(X.A.begin(), X.A.end()));
    if (StringRef(X.Op) == "const")
      H = hash_combine(H, hash_value(X.V));
    auto &Bucket = Index[size_t(H)];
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

bool vectorish(const Type *T) { return T->isVectorTy(); }

Reason classifyCall(const CallBase &C) {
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
  case Intrinsic::uadd_with_overflow:
  case Intrinsic::usub_with_overflow:
  case Intrinsic::umul_with_overflow:
  case Intrinsic::sadd_with_overflow:
  case Intrinsic::ssub_with_overflow:
  case Intrinsic::smul_with_overflow:
  case Intrinsic::ucmp:
  case Intrinsic::scmp:
  case Intrinsic::expect:
    if (vectorish(C.getArgOperand(0)->getType()))
      return {"vector_op", Callee->getName().str()};
    return {};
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
    return {"mem_intrinsic", Callee->getName().str()};
  default:
    break;
  }
  for (const Value *A : C.args())
    if (vectorish(A->getType()))
      return {"vector_op", Callee->getName().str()};
  if (vectorish(C.getType()))
    return {"vector_op", Callee->getName().str()};
  if (C.getType()->isFPOrFPVectorTy())
    return {"float_op", Callee->getName().str()};
  return {"unsupported_call", Callee->getName().str()};
}

Reason classify(const Instruction &I) {
  switch (I.getOpcode()) {
  case Instruction::Fence:
  case Instruction::AtomicCmpXchg:
  case Instruction::AtomicRMW:
    return {"atomic_mem", I.getOpcodeName()};
  case Instruction::Invoke:
  case Instruction::CallBr:
  case Instruction::Call:
    return classifyCall(cast<CallBase>(I));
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
  case Instruction::InsertElement:
  case Instruction::ShuffleVector:
    return {"vector_op", I.getOpcodeName()};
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
    if (vectorish(I.getOperand(0)->getType()))
      return {"vector_op", I.getOpcodeName()};
    return {"float_op", I.getOpcodeName()};
  case Instruction::Load:
    if (cast<LoadInst>(I).isAtomic())
      return {"atomic_mem", "load"};
    if (cast<LoadInst>(I).isVolatile())
      return {"volatile_mem", "load"};
    break;
  case Instruction::Store:
    if (cast<StoreInst>(I).isAtomic())
      return {"atomic_mem", "store"};
    if (cast<StoreInst>(I).isVolatile())
      return {"volatile_mem", "store"};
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

struct Effect {
  bool Store = false;
  const Instruction *I = nullptr;
  const Value *Ptr = nullptr;
  int Inst = -1, Block = -1, Ord = -1, Guard = -1, Addr = -1, Val = -1;
  uint64_t Bytes = 0, Align = 1;
  bool ScopedNoAlias = false, InnerCopy = false, Nontemporal = false;
  const Value *Object = nullptr; // underlying object, only if defined outside the loop
  int ObjectOffset = -1;         // address minus object, when every step is a GEP
  int Global = -1;
  // footprint
  const char *Kind = "unknown"; // affine | invariant | lut | bounded_object | bounded_range | unknown
  int Base = -1, Start = -1, Stride = -1, Lo = -1, Hi = -1;
  uint64_t RangeLo = 0, RangeHi = 0;
  const char *Source = "";
  std::string Text;
};

struct ExitEdge {
  const BasicBlock *From, *To;
  int Cond, Ord;
};

struct Phi {
  const PHINode *P;
  unsigned Comp;
  int Node = -1, Init = -1, Next = -1;
  int Start = -1, Step = -1;
  const char *Source = nullptr;
};

struct LiveIn {
  const Value *V;
  unsigned Comp;
  int Node = -1, Def = -1;
  bool PhiEntry = false; // value a header phi has on entry when there are several entry edges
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

class Extractor {
public:
  Extractor(Function &F, Loop *L, FunctionAnalysisManager &AM, LoopInfo &LI)
      : F(F), L(L), AM(AM), LI(LI), DL(F.getDataLayout()) {}

  Function &F;
  Loop *L; // null for a function without loops
  FunctionAnalysisManager &AM;
  LoopInfo &LI;
  const DataLayout &DL;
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
  std::vector<int> EntryConds;
  std::vector<std::pair<const char *, const Value *>> Opaque;
  std::vector<std::pair<const BasicBlock *, unsigned>> Inlined;
  struct Counted {
    const BasicBlock *B;
    int Count;
    bool Exact; // the block leaves in iteration Count and not before; otherwise no later than Count
    const char *Source;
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
  std::string ConstMax, BtcText;
  bool UsesInner = false;

  // -- bookkeeping --------------------------------------------------------------------------

  void reject(const char *Code, const Twine &Detail, const Instruction *I = nullptr) {
    auto It = I ? InstId.find(I) : InstId.end();
    Unaccounted.push_back({It == InstId.end() ? -1 : It->second, {Code, Detail.str()}});
  }
  bool fail(Env &E, const char *Code, const Twine &Detail, const Instruction *I = nullptr) {
    if (E.Loop)
      reject(Code, Detail, I);
    return false;
  }
  void account(const Instruction *I, const char *R, ArrayRef<int> N = {}) {
    auto It = InstId.find(I);
    if (It == InstId.end())
      return;
    Role[size_t(It->second)] = R;
    RoleNodes[size_t(It->second)].assign(N.begin(), N.end());
  }

  // Scalar components of a type, or false. Floating-point values are carried as raw bits.
  bool widths(Type *T, SmallVectorImpl<unsigned> &W) {
    if (auto *IT = dyn_cast<IntegerType>(T)) {
      W.push_back(IT->getBitWidth());
      return IT->getBitWidth() <= 128;
    }
    if (T->isPointerTy()) {
      W.push_back(64);
      return T->getPointerAddressSpace() == 0;
    }
    if (T->isHalfTy() || T->isFloatTy() || T->isDoubleTy()) {
      W.push_back(unsigned(T->getPrimitiveSizeInBits().getFixedValue()));
      return true;
    }
    if (auto *ST = dyn_cast<StructType>(T)) {
      for (Type *E : ST->elements())
        if (!widths(E, W))
          return false;
      return !W.empty();
    }
    return false;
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

  bool constant(const Constant *C, Env &E, Nodes &Out) {
    if (auto *CI = dyn_cast<ConstantInt>(C); CI && C->getType()->isIntegerTy()) {
      if (CI->getBitWidth() > 128)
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
        Out.push_back(G.leaf("undef", X, -1, true));
      return true;
    }
    if (auto *CF = dyn_cast<ConstantFP>(C)) {
      Type *T = C->getType();
      if (!T->isHalfTy() && !T->isFloatTy() && !T->isDoubleTy())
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
      return true;
    }
    if (isa<StructType>(C->getType())) {
      auto *ST = cast<StructType>(C->getType());
      for (unsigned I = 0; I < ST->getNumElements(); ++I) {
        const Constant *El = C->getAggregateElement(I);
        if (!El || !constant(El, E, Out))
          return El ? false : fail(E, "aggregate_value", "constant");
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
      LiveIns.push_back(X);
      Out.push_back(X.Node);
    }
    return true;
  }

  bool inLoop(const Value *V) const {
    auto *I = dyn_cast<Instruction>(V);
    return L && I && L->contains(I);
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
      if (inLoop(V))
        return fail(E, "use_before_definition", "", cast<Instruction>(V));
      if (!isa<Argument>(V) && !isa<Instruction>(V))
        return fail(E, "unsupported_op", "operand kind");
      return liveIn(V, Out);
    }
    return outerValue(V, Out);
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
    } else if (auto *I = dyn_cast<Instruction>(V); I && inLoop(I)) {
      auto It = Body.Map.find(V); // only used by the function summary, after the body is known
      if (It == Body.Map.end())
        return false;
      for (int N : It->second)
        Out.push_back(G.leaf("loopout", G[N].W, N, true));
    } else {
      auto *J = dyn_cast<Instruction>(V);
      bool Pure = J && !isa<PHINode>(J) && !J->mayReadOrWriteMemory() && !isa<AllocaInst>(J) && !J->isTerminator() &&
                  !classify(*J).Code && SliceBudget;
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
    for (auto &[V, Scale] : Var) {
      Nodes I;
      if (!operand(V, E, I) || I.size() != 1)
        return false;
      // LangRef: an index narrower than the pointer index type is sign-extended, a wider one truncated.
      unsigned W = G[I[0]].W;
      int X = W == 64 ? I[0] : G.mk(W < 64 ? "sext" : "trunc", 64, {I[0]});
      if (!Scale.isOne())
        X = G.mk("mul", 64, {X, G.cst(Scale)});
      Off = G.isConst(Off) && G[Off].V.isZero() ? X : G.mk("add", 64, {X, Off});
    }
    return true;
  }

  // Address minus Obj, provided every step from Obj to Ptr is a GEP.
  bool offsetFrom(const Value *Ptr, const Value *Obj, Env &E, int &Off) {
    Off = G.cst(64, 0);
    for (unsigned Steps = 0; Ptr != Obj; ++Steps) {
      auto *GEP = dyn_cast<GEPOperator>(Ptr);
      int O;
      if (!GEP || Steps > 16 || !GEP->getType()->isPointerTy() || !gepOffset(*GEP, E, O))
        return false;
      Off = G.isConst(Off) && G[Off].V.isZero() ? O : G.mk("add", 64, {O, Off});
      Ptr = GEP->getPointerOperand();
    }
    return true;
  }

  bool evalMemory(const Instruction &I, Env &E, int Guard) {
    bool IsStore = isa<StoreInst>(I);
    const Value *Ptr = getLoadStorePointerOperand(&I);
    Type *T = getLoadStoreType(&I);
    SmallVector<unsigned, 2> W;
    if (!widths(T, W))
      return fail(E, typeReason(T), I.getOpcodeName(), &I);
    if (T->isStructTy())
      return fail(E, "aggregate_value", I.getOpcodeName(), &I);
    if (W[0] % 8 || Ptr->getType()->getPointerAddressSpace() != 0)
      return fail(E, W[0] % 8 ? "non_byte_sized_mem" : "address_space", I.getOpcodeName(), &I);
    Nodes A, V;
    if (!operand(Ptr, E, A) || (IsStore && !operand(I.getOperand(0), E, V)))
      return false;
    uint64_t Bytes = DL.getTypeStoreSize(T).getFixedValue();
    const Value *Obj = getUnderlyingObject(Ptr, 0);
    if (!E.Loop) {
      OuterEffect X{IsStore ? "store" : "load", &I, Guard};
      X.Addr = A[0];
      X.Ord = Ord++;
      X.Bytes = Bytes;
      X.Object = Obj;
      if (!offsetFrom(Ptr, Obj, E, X.ObjectOffset))
        X.ObjectOffset = -1;
      if (IsStore) {
        X.Val = V[0];
      } else {
        X.Val = G.leaf("oload", W[0], int(OuterEffects.size()), true);
        E.Map[&I] = {X.Val};
      }
      OuterEffects.push_back(X);
      return true;
    }
    if (G.isFalse(Guard)) { // unreachable copy inside an inlined inner loop
      if (!IsStore)
        E.Map[&I] = {G.cst(W[0], 0)};
      account(&I, IsStore ? "store" : "load");
      return true;
    }
    Effect X;
    X.Store = IsStore;
    X.I = &I;
    X.Ptr = Ptr;
    X.Inst = InstId.lookup(&I);
    X.Block = BlockId.lookup(I.getParent());
    X.Ord = Ord++;
    X.Guard = Guard;
    X.Addr = A[0];
    X.Bytes = Bytes;
    X.Align = getLoadStoreAlignment(&I).value();
    AAMDNodes Tags = I.getAAMetadata();
    X.ScopedNoAlias = Tags.Scope || Tags.NoAlias;
    X.Nontemporal = I.hasMetadata(LLVMContext::MD_nontemporal);
    X.InnerCopy = LI.getLoopFor(I.getParent()) != L;
    if (!inLoop(Obj)) {
      X.Object = Obj;
      if (!offsetFrom(Ptr, Obj, E, X.ObjectOffset))
        X.ObjectOffset = -1;
      if (auto *GV = dyn_cast<GlobalValue>(Obj))
        X.Global = global(GV);
    }
    if (IsStore) {
      X.Val = V[0];
    } else {
      X.Val = G.leaf("load", W[0], int(Effects.size()), false);
      E.Map[&I] = {X.Val};
    }
    account(&I, IsStore ? "store" : "load", {X.Val});
    Effects.push_back(X);
    return true;
  }

  bool evalCall(const CallInst &C, Env &E, int Guard) {
    Reason R = classifyCall(C);
    if (R.Code)
      return fail(E, R.Code, R.Detail, &C);
    Intrinsic::ID ID = C.getIntrinsicID();
    SmallVector<Nodes, 3> A;
    auto Args = [&](unsigned N) {
      for (unsigned I = 0; I < N; ++I) {
        A.emplace_back();
        if (!operand(C.getArgOperand(I), E, A.back()) || A.back().size() != 1)
          return false;
      }
      return true;
    };
    auto Def = [&](Nodes N) {
      account(&C, "term", N);
      E.Map[&C] = std::move(N);
      return true;
    };
    auto Simple = [&](const char *Op, unsigned N) {
      if (!Args(N))
        return false;
      SmallVector<int, 3> X;
      for (auto &Y : A)
        X.push_back(Y[0]);
      return Def({G.mk(Op, G[X[0]].W, X)});
    };
    auto Overflow = [&](const char *Op, const char *Ov) {
      if (!Args(2))
        return false;
      return Def({G.mk(Op, G[A[0][0]].W, {A[0][0], A[1][0]}), G.mk(Ov, 1, {A[0][0], A[1][0]})});
    };
    switch (ID) {
    case Intrinsic::assume:
      if (!Args(1))
        return false;
      if (E.Loop)
        Assumes.push_back({A[0][0], Guard});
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
    case Intrinsic::expect: return Simple("freeze", 1);
    case Intrinsic::uadd_with_overflow: return Overflow("add", "uadd_ov");
    case Intrinsic::usub_with_overflow: return Overflow("sub", "usub_ov");
    case Intrinsic::umul_with_overflow: return Overflow("mul", "umul_ov");
    case Intrinsic::sadd_with_overflow: return Overflow("add", "sadd_ov");
    case Intrinsic::ssub_with_overflow: return Overflow("sub", "ssub_ov");
    case Intrinsic::smul_with_overflow: return Overflow("mul", "smul_ov");
    case Intrinsic::ucmp:
    case Intrinsic::scmp: {
      if (!Args(2))
        return false;
      unsigned W = C.getType()->getIntegerBitWidth();
      bool S = ID == Intrinsic::scmp;
      int Lt = G.mk(S ? "slt" : "ult", 1, {A[0][0], A[1][0]}), Gt = G.mk(S ? "sgt" : "ugt", 1, {A[0][0], A[1][0]});
      return Def({G.ite(Lt, G.cst(APInt::getAllOnes(W)), G.ite(Gt, G.cst(W, 1), G.cst(W, 0)))});
    }
    case Intrinsic::x86_addcarry_32:
    case Intrinsic::x86_addcarry_64:
    case Intrinsic::x86_subborrow_32:
    case Intrinsic::x86_subborrow_64: {
      // {i8 carry-out, iN result} = (i8 carry-in, iN a, iN b); any nonzero carry-in counts as one.
      if (!Args(3))
        return false;
      bool Sub = ID == Intrinsic::x86_subborrow_32 || ID == Intrinsic::x86_subborrow_64;
      unsigned W = G[A[1][0]].W;
      int Cin = G.mk("ne", 1, {A[0][0], G.cst(8, 0)});
      const char *Op = Sub ? "sub" : "add";
      int X = G.mk("zext", W + 1, {A[1][0]}), Y = G.mk("zext", W + 1, {A[2][0]});
      int Wide = G.mk(Op, W + 1, {G.mk(Op, W + 1, {X, Y}), G.mk("zext", W + 1, {Cin})});
      int Top = G.mk("trunc", 1, {G.mk("lshr", W + 1, {Wide, G.cst(W + 1, W)})});
      return Def({G.mk("zext", 8, {Top}), G.mk("trunc", W, {Wide})});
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
      if (!ST)
        return false;
      for (unsigned J = 0; J < I; ++J) {
        SmallVector<unsigned, 2> W;
        if (!widths(ST->getElementType(J), W))
          return false;
        First += W.size();
      }
      T = ST->getElementType(I);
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
    if (Reason R = classify(I); R.Code)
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
      E.Map[&I] = std::move(N);
      return true;
    };
    SmallVector<Nodes, 3> A;
    if (!isa<GetElementPtrInst>(I))
      for (const Value *O : I.operands()) {
        A.emplace_back();
        if (!operand(O, E, A.back()))
          return false;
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
      return Def({G.mk(Op, W[0], {A[0][0], A[1][0]}, Fl)});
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
      return Def({G.mk(Op, 1, {A[0][0], A[1][0]}, C.hasSameSign() ? SameSign : 0u)});
    }
    case Instruction::ZExt:
      return Def({G.mk("zext", W[0], {A[0][0]}, I.hasNonNeg() ? NNeg : 0u)});
    case Instruction::SExt:
      return Def({G.mk("sext", W[0], {A[0][0]})});
    case Instruction::Trunc: {
      auto &T = cast<TruncInst>(I);
      return Def({G.mk("trunc", W[0], {A[0][0]}, (T.hasNoUnsignedWrap() ? NUW : 0u) | (T.hasNoSignedWrap() ? NSW : 0u))});
    }
    case Instruction::PtrToInt:
    case Instruction::PtrToAddr:
    case Instruction::IntToPtr:
      return Def({resize(A[0][0], W[0])});
    case Instruction::BitCast:
      if (A[0].size() != 1 || G[A[0][0]].W != W[0])
        return fail(E, "unsupported_op", "bitcast", &I);
      return Def({A[0][0]});
    case Instruction::Freeze: {
      Nodes N;
      for (int X : A[0])
        N.push_back(G.mk("freeze", G[X].W, {X}));
      return Def(N);
    }
    case Instruction::Select: {
      Nodes N;
      for (unsigned J = 0; J < W.size(); ++J)
        N.push_back(G.ite(A[0][0], A[1][J], A[2][J]));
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
      Out[Br->getSuccessor(0)].push_back(G.land(Guard, C[0]));
      Out[Br->getSuccessor(1)].push_back(G.land(Guard, G.lnot(C[0])));
    } else if (auto *S = dyn_cast<SwitchInst>(T)) {
      Nodes C;
      if (!operand(S->getCondition(), E, C))
        return false;
      int None = Guard;
      for (auto &Case : S->cases()) {
        int Eq = G.mk("eq", 1, {C[0], G.cst(Case.getCaseValue()->getValue())});
        Out[Case.getCaseSuccessor()].push_back(G.land(Guard, Eq));
        None = G.land(None, G.lnot(Eq));
      }
      Out[S->getDefaultDest()].push_back(None);
    } else {
      return fail(E, "unsupported_terminator", T->getOpcodeName(), T);
    }
    bool Leaves = false;
    for (auto &[To, Conds] : Out) {
      int C = G.lor(Conds);
      Edges[{B, To}] = C;
      if (E.Loop && !L->contains(To)) {
        Leaves = true;
        if (!G.isFalse(C))
          Exits.push_back({B, To, C, Ord++});
      }
    }
    account(T, Leaves ? "exit" : "branch");
    return true;
  }

  // Value of a phi given the conditions of its incoming edges. Exactly one edge is taken.
  bool mergePhi(const PHINode &P, ArrayRef<std::pair<const BasicBlock *, int>> In, Env &E, Nodes &Out) {
    bool First = true;
    for (auto It = In.rbegin(); It != In.rend(); ++It) {
      Nodes V;
      if (!operand(P.getIncomingValueForBlock(It->first), E, V))
        return false;
      if (First)
        Out = V;
      else
        for (size_t J = 0; J < V.size(); ++J)
          Out[J] = G.ite(It->second, V[J], Out[J]);
      First = false;
    }
    return !First;
  }

  bool evalBlock(const BasicBlock *B, int Guard) {
    for (const Instruction &I : *B)
      if (!isa<PHINode>(I) && !I.isTerminator() && !evalInst(I, Body, Guard))
        return false;
    return terminator(B, Guard, Body, EdgeCond);
  }

  bool incoming(const BasicBlock *B, const Loop *Within, const Loop *NotWithin,
                SmallVectorImpl<std::pair<const BasicBlock *, int>> &In, int &Guard) {
    SmallPtrSet<const BasicBlock *, 4> Seen;
    SmallVector<int, 4> Conds;
    for (const BasicBlock *P : predecessors(B)) {
      if (!Within->contains(P) || (NotWithin && NotWithin->contains(P)) || !Seen.insert(P).second)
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
      Body.Map[P] = V;
    }
    return true;
  }

  bool evalIteration(Loop *X, int HeaderGuard) {
    for (BasicBlock *B : rpo(X)) {
      Loop *In = LI.getLoopFor(B);
      if (In != X) {
        while (In->getParentLoop() != X)
          In = In->getParentLoop();
        if (In->getHeader() == B && !inlineInner(In))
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
      if (inLoop(V))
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

  // sum of coefficient * invariant atom + constant + Step * iteration, 64-bit modular
  struct Linear {
    std::map<int, APInt> C;
    APInt K = APInt(64, 0), Step = APInt(64, 0);
    void add(const Linear &O, const APInt &M) {
      K += O.K * M;
      Step += O.Step * M;
      for (auto &[A, V] : O.C) {
        auto It = C.try_emplace(A, APInt(64, 0)).first;
        It->second += V * M;
        if (It->second.isZero())
          C.erase(It);
      }
    }
    bool operator==(const Linear &O) const { return C == O.C && K == O.K && Step == O.Step; }
    Linear negated() const {
      Linear R;
      R.add(*this, APInt::getAllOnes(64));
      return R;
    }
  };

  // Self: a phi that may appear as an atom of its own. Expand: replace live-ins by definitions.
  bool linear(int N, Linear &Out, int Self, bool Expand, unsigned Depth = 0) {
    const Node &X = G[N];
    if (X.W != 64 || Depth > 64)
      return false;
    StringRef Op = X.Op;
    APInt One(64, 1);
    if (Op == "const") {
      Out.K = X.V;
      return true;
    }
    if (Op == "iter") {
      Out.Step = One;
      return true;
    }
    if (Op == "add" || Op == "gep" || Op == "sub") {
      Linear A, B;
      if (!linear(X.A[0], A, Self, Expand, Depth + 1) || !linear(G[N].A[1], B, Self, Expand, Depth + 1))
        return false;
      Out.add(A, One);
      Out.add(B, Op == "sub" ? -One : One);
      return true;
    }
    if ((Op == "mul" || Op == "shl") && G.isConst(X.A[1])) {
      APInt M = G[X.A[1]].V;
      if (Op == "shl" && M.uge(64))
        return false;
      Linear A;
      if (!linear(X.A[0], A, Self, Expand, Depth + 1))
        return false;
      Out.add(A, Op == "shl" ? One.shl(M) : M);
      return true;
    }
    if (Op == "phi" && N != Self) {
      const Phi &P = Phis[size_t(X.Aux)];
      if (P.Step < 0 || !G.isConst(P.Step) || G[P.Step].W != 64)
        return false;
      Linear A;
      if (!linear(P.Start, A, Self, Expand, Depth + 1))
        return false;
      Out.add(A, One);
      Out.Step += G[P.Step].V;
      return true;
    }
    if (Op == "livein" && Expand) {
      int D = definition(X.Aux);
      if (D >= 0) {
        D = assuming(D, EntryConds);
        if (D != N)
          return linear(D, Out, Self, Expand, Depth + 1);
      }
    }
    if (N != Self && !X.Inv)
      return false;
    Out.C.insert_or_assign(N, One);
    return true;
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
  int assuming(int N, ArrayRef<int> True) {
    DenseMap<int, int> Known;
    int T = G.tru(), Fa = G.fls();
    for (int C : conjuncts(True)) {
      Known[C] = T;
      if (StringRef(G[C].Op) == "not")
        Known[G[C].A[0]] = Fa;
    }
    unsigned Budget = 512;
    return rebuild(N, Known, Budget);
  }
  int rebuild(int N, DenseMap<int, int> &Known, unsigned &Budget) {
    auto It = Known.find(N);
    if (It != Known.end())
      return It->second;
    if (G[N].A.empty() || !Budget)
      return N;
    --Budget;
    SmallVector<int, 3> A(G[N].A.begin(), G[N].A.end());
    bool Changed = false;
    for (int &X : A) {
      int Y = rebuild(X, Known, Budget);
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
        P.Start = A;
        P.Step = B;
        P.Source = "scev";
      }
    }
    // SCEV cannot see through induction variables that saturate on the last iteration (common at
    // -Copt-level=1). Their step is affine on every path that takes the back edge.
    for (bool Changed = true; Changed;) {
      Changed = false;
      for (Phi &P : Phis) {
        if (P.Step >= 0 || G[P.Node].W != 64)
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
            Want.Step = APInt(64, 0);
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
    Out = Linear();
    Out.add(A, APInt(64, 1));
    Out.add(B, APInt::getAllOnes(64));
    return true;
  }

  // Nothing the loop does may depend on an undefined value. Initial values that are never read and
  // live-outs keep the leaf: the source leaves those open, and the consumer sees that it does.
  void undefinedUses() {
    SmallVector<int, 64> Work{Backedge};
    for (const Effect &E : Effects)
      Work.append({E.Guard, E.Addr, E.Val, E.Base, E.Start, E.Stride});
    for (const ExitEdge &X : Exits)
      Work.push_back(X.Cond);
    for (const Phi &P : Phis)
      Work.append({P.Next, P.Start, P.Step});
    for (const Counted &C : CountedExits)
      Work.push_back(C.Count);
    DenseSet<int> Seen;
    while (!Work.empty()) {
      int X = Work.pop_back_val();
      if (X < 0 || !Seen.insert(X).second)
        continue;
      if (StringRef(G[X].Op) == "undef")
        return reject("undef_value", "");
      Work.append(G[X].A.begin(), G[X].A.end());
    }
  }

  int linearNode(const Linear &X) {
    int R = -1;
    for (auto &[A, C] : X.C) {
      int T = C.isOne() ? A : G.mk("mul", 64, {A, G.cst(C)});
      R = R < 0 ? T : G.mk("add", 64, {R, T});
    }
    int K = G.cst(X.K);
    return R < 0 ? K : X.K.isZero() ? R : G.mk("add", 64, {R, K});
  }

  void footprint(Effect &E) {
    // A load from a table whose contents are fixed: the whole table bounds it.
    if (!E.Store && E.Global >= 0 && Globals[size_t(E.Global)].Immutable && E.ObjectOffset >= 0) {
      E.Kind = "lut";
      E.Source = "initializer";
      E.RangeHi = Globals[size_t(E.Global)].Size;
      return;
    }
    if (!E.InnerCopy) {
      const SCEV *S = SE->getSCEV(const_cast<Value *>(E.Ptr));
      const SCEV *BaseS = SE->getPointerBase(S);
      auto *U = dyn_cast<SCEVUnknown>(BaseS);
      if (U && !inLoop(U->getValue())) {
        const SCEV *Off = SE->removePointerBase(S);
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
            E.Base = B;
            E.Start = A;
            E.Stride = T;
            E.Kind = Step->isZero() ? "invariant" : "affine";
            E.Source = "scev";
            if (sink().Text)
              raw_string_ostream(E.Text) << *S;
            return;
          }
        }
        if (B >= 0 && !Start) {
          ConstantRange R = SE->getUnsignedRange(Off);
          if (!R.isFullSet() && R.getUnsignedMax().ult(uint64_t(1) << 32)) {
            E.Kind = "bounded_range";
            E.Source = "scev_range";
            E.Base = B;
            E.RangeLo = R.getUnsignedMin().getZExtValue();
            E.RangeHi = R.getUnsignedMax().getZExtValue() + E.Bytes;
            return;
          }
        }
      }
    }
    Linear X;
    if (linear(E.Addr, X, -1, false)) {
      int Base = -1;
      unsigned Pointers = 0;
      for (auto &[A, C] : X.C) {
        StringRef Op = G[A].Op;
        bool Ptr = Op == "global" || (Op == "livein" && LiveIns[size_t(G[A].Aux)].V->getType()->isPointerTy());
        if (Ptr && C.isOne()) {
          Base = A;
          ++Pointers;
        }
      }
      if (Pointers == 1) {
        E.Base = Base;
        E.Kind = X.Step.isZero() ? "invariant" : "affine";
        E.Stride = G.cst(X.Step);
        X.C.erase(Base);
        X.Step = APInt(64, 0);
        E.Start = linearNode(X);
        E.Source = "term_linear";
        return;
      }
    }
    // Any access outside a stack slot or global variable is undefined behaviour in the source.
    if (E.Object && (isa<AllocaInst>(E.Object) || isa<GlobalVariable>(E.Object))) {
      uint64_t Size = 0;
      if (getObjectSize(E.Object, Size, DL, &AM.getResult<TargetLibraryAnalysis>(F)) && Size) {
        E.Kind = "bounded_object";
        E.Source = "object_size";
        E.RangeHi = Size;
      }
    }
  }

  void ranges() {
    int Max = Btc >= 0 ? Btc : SymMax;
    for (Effect &E : Effects) {
      if (E.Base < 0 || E.Start < 0 || E.Stride < 0)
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

  // Aliasing is decided between underlying objects that do not change during the loop, with no
  // metadata attached. Per-iteration !noalias / !alias.scope facts therefore cannot enter.
  bool dependences() {
    AAResults &AA = AM.getResult<AAManager>(F);
    MapVector<const Value *, SmallVector<int, 4>> Stores, All;
    DenseMap<const Value *, bool> Scoped;
    for (size_t I = 0; I < Effects.size(); ++I) {
      const Effect &E = Effects[I];
      if (StringRef(E.Kind) == "lut")
        continue;
      All[E.Object].push_back(int(I));
      Scoped[E.Object] |= E.ScopedNoAlias;
      if (E.Store)
        Stores[E.Object].push_back(int(I));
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
        else if (A && B &&
                 AA.alias(MemoryLocation::getBeforeOrAfter(A), MemoryLocation::getBeforeOrAfter(B)) == AliasResult::NoAlias)
          D.Relation = "no_alias";
        Deps.push_back(std::move(D));
      }
    return true;
  }

  // Values that must not be poison whenever their guard holds, because the source would be
  // undefined otherwise. This is what lets a consumer use nuw/nsw/inbounds as facts.
  void poisonFacts() {
    if (UsesInner)
      return;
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
      if (inLoop(I)) {
        N = Body.Map.lookup(V);
      } else if (!outerOperand(V, N)) {
        continue;
      }
      for (int X : N)
        if (G[X].Flags)
          Facts.push_back({X, Guard});
      for (const Use &U : I->operands())
        if (propagatesPoison(U))
          Work.push_back({U.get(), Guard});
      if (auto *P = dyn_cast<PHINode>(I); P && inLoop(P) && P->getParent() != L->getHeader())
        for (unsigned K = 0; K < P->getNumIncomingValues(); ++K) {
          auto It = EdgeCond.find({P->getIncomingBlock(K), P->getParent()});
          if (It != EdgeCond.end())
            Work.push_back({P->getIncomingValue(K), G.land(Guard, It->second)});
        }
      // select c, x, y passes on the poison of the arm it picks.
      if (auto *S = dyn_cast<SelectInst>(I)) {
        Nodes C = inLoop(I) ? Body.Map.lookup(S->getCondition()) : Nodes();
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
          if (inLoop(Br->getCondition()))
            continue;
          Env Quiet{false};
          bool Ok = isa<Constant>(Br->getCondition()) ? constant(cast<Constant>(Br->getCondition()), Quiet, C)
                                                      : outerOperand(Br->getCondition(), C);
          if (Ok && C.size() == 1)
            EntryConds.push_back(S ? G.lnot(C[0]) : C[0]);
        }
    }
  }

  // -- the loop -----------------------------------------------------------------------------

  bool run() {
    unsigned B = 0;
    for (const BasicBlock &BB : F)
      BlockId[&BB] = int(B++);
    if (!L)
      return true;
    for (const BasicBlock *BB : L->blocks())
      for (const Instruction &I : *BB) {
        InstId[&I] = int(Insts.size());
        Insts.push_back(&I);
      }
    Role.assign(Insts.size(), nullptr);
    RoleNodes.resize(Insts.size());
    if (Insts.size() > MaxInstructions) {
      reject("too_large", Twine(Insts.size()) + " instructions");
      return false;
    }
    for (const Instruction *I : Insts)
      if (Reason R = classify(*I); R.Code)
        reject(R.Code, R.Detail, I);
    UsesInner = !L->isInnermost();
    if (!Unaccounted.empty()) {
      if (UsesInner)
        reject("nested_loop", "");
      return false;
    }
    SE = &AM.getResult<ScalarEvolutionAnalysis>(F);
    if (UsesInner) {
      for (Loop *S : L->getLoopsInPreorder())
        if (S != L) {
          unsigned T = SE->getSmallConstantTripCount(S);
          if (!T || T > MaxInnerTrip) {
            reject("nested_loop", T ? "inner trip count over limit" : "inner trip count not constant");
            return false;
          }
        }
    }

    const BasicBlock *H = L->getHeader();
    const BasicBlock *Entry = L->getLoopPredecessor();
    for (const PHINode &P : H->phis()) {
      SmallVector<unsigned, 2> W;
      if (!widths(P.getType(), W)) {
        reject(typeReason(P.getType()), "phi", &P);
        return false;
      }
      Nodes Init, N;
      if (Entry ? !operand(P.getIncomingValueForBlock(Entry), Body, Init) : !liveIn(&P, Init, true))
        return false;
      for (unsigned C = 0; C < W.size(); ++C) {
        Phi X{&P, C};
        X.Node = G.leaf("phi", W[C], int(Phis.size()), false);
        X.Init = Init[C];
        N.push_back(X.Node);
        Phis.push_back(X);
      }
      account(&P, "phi", N);
      Body.Map[&P] = N;
    }
    if (!evalIteration(L, G.tru()))
      return false;

    SmallVector<BasicBlock *, 2> Latches;
    L->getLoopLatches(Latches);
    SmallVector<std::pair<const BasicBlock *, int>, 4> Back;
    SmallVector<int, 4> Conds;
    for (BasicBlock *X : Latches) {
      Back.push_back({X, EdgeCond.lookup({X, H})});
      Conds.push_back(Back.back().second);
    }
    Backedge = G.lor(Conds);
    for (size_t I = 0; I < Phis.size();) {
      const PHINode *P = Phis[I].P;
      Nodes N;
      if (!mergePhi(*P, Back, Body, N))
        return false;
      for (int X : N)
        Phis[I++].Next = assuming(X, {Backedge});
    }

    entryConditions();
    affinePhis();
    trip();
    for (Effect &E : Effects) {
      E.Addr = assuming(E.Addr, {E.Guard}); // the address only matters when the access happens
      footprint(E);
      if (StringRef(E.Kind) == "unknown")
        reject("non_affine_ptr", E.Store ? "store" : "load", E.I);
    }
    if (CountedExits.empty())
      reject("uncomputable_trip", "no exit has a loop-invariant count");
    if (!Unaccounted.empty())
      return false;
    undefinedUses();
    if (!Unaccounted.empty())
      return false;
    ranges();
    if (!dependences() || !liveOuts())
      return false;
    poisonFacts();
    for (size_t I = 0; I < LiveIns.size(); ++I)
      definition(int(I));
    // The golden rule: nothing in the loop may be left without a role.
    for (size_t I = 0; I < Insts.size(); ++I)
      if (!Role[I])
        reject("unhandled_instruction", Insts[I]->getOpcodeName(), Insts[I]);
    return Unaccounted.empty();
  }

  void trip() {
    SmallVector<BasicBlock *, 4> Exiting;
    L->getExitingBlocks(Exiting);
    for (BasicBlock *B : Exiting) {
      for (auto Kind : {ScalarEvolution::Exact, ScalarEvolution::SymbolicMaximum}) {
        const SCEV *S = SE->getExitCount(L, B, Kind);
        if (isa<SCEVCouldNotCompute>(S) || !SE->isAvailableAtLoopEntry(S, L))
          continue;
        if (int N = scevNode(S); N >= 0) {
          CountedExits.push_back({B, N, Kind == ScalarEvolution::Exact, "scev"});
          break;
        }
      }
    }
    // A top-tested counter that SCEV gives up on: the back edge needs start + K < bound.
    for (int X : conjuncts({Backedge})) {
      if (!CountedExits.empty())
        break;
      Linear A;
      if (int Y = G[X].A.empty() ? X : G[X].A[0];
          StringRef(G[X].Op) == "not" && StringRef(G[Y].Op) == "ult" && G[G[Y].A[0]].W == 64 && G.isConst(G[Y].A[1])) {
        // C <= start - C*K, the remaining-length test of chunks_exact(C)
        int C = G[Y].A[1];
        if (linear(G[Y].A[0], A, -1, false) && !A.Step.isZero() && A.Step == -G[C].V) {
          A.Step = APInt(64, 0);
          CountedExits.push_back({L->getHeader(), G.mk("udiv", 64, {linearNode(A), C}), false, "term"});
        }
        continue;
      }
      if (StringRef(G[X].Op) != "ult" || G[G[X].A[0]].W != 64 || !G[G[X].A[1]].Inv)
        continue;
      int Bound = G[X].A[1];
      if (!linear(G[X].A[0], A, -1, false) || !A.Step.isOne())
        continue;
      A.Step = APInt(64, 0);
      int Start = linearNode(A);
      CountedExits.push_back({L->getHeader(), G.mk("sub", 64, {G.mk("umax", 64, {Bound, Start}), Start}), false, "term"});
    }
    const SCEV *S = SE->getBackedgeTakenCount(L);
    if (!isa<SCEVCouldNotCompute>(S) && SE->isAvailableAtLoopEntry(S, L))
      Btc = scevNode(S);
    const SCEV *M = SE->getSymbolicMaxBackedgeTakenCount(L);
    if (!isa<SCEVCouldNotCompute>(M) && SE->isAvailableAtLoopEntry(M, L))
      SymMax = scevNode(M);
    if (auto *C = dyn_cast<SCEVConstant>(SE->getConstantMaxBackedgeTakenCount(L)))
      ConstMax = toString(C->getAPInt(), 10, false);
    if (sink().Text)
      raw_string_ostream(BtcText) << (Btc >= 0 ? *S : *M);
  }

  struct ExitValue {
    int Exit;
    const PHINode *P;
    Nodes N;
  };
  std::vector<ExitValue> ExitValues;
  std::vector<std::pair<const Instruction *, Nodes>> DirectOuts;

  bool liveOuts() {
    for (size_t I = 0; I < Exits.size(); ++I)
      for (const PHINode &P : Exits[I].To->phis()) {
        Nodes N;
        if (!operand(P.getIncomingValueForBlock(Exits[I].From), Body, N))
          return false;
        ExitValues.push_back({int(I), &P, N});
      }
    for (const Instruction *I : Insts) {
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

  // -- the rest of the function (PARE_CONTRACT_FUNCTION=1, at most one loop) -----------------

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

  bool summarizeFunction() {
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
        if (auto *C = dyn_cast<CallInst>(&I); C && classifyCall(*C).Code) {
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

  void writeNodes(json::OStream &J) {
    static const std::pair<unsigned, const char *> Names[] = {
        {NUW, "nuw"}, {NSW, "nsw"}, {Exact, "exact"}, {Disjoint, "disjoint"},
        {NNeg, "nneg"}, {SameSign, "samesign"}, {InBounds, "inbounds"}};
    J.attributeArray("nodes", [&] {
      for (const Node &X : G.N)
        J.object([&] {
          J.attribute("op", X.Op);
          J.attribute("w", int64_t(X.W));
          if (!X.A.empty())
            J.attributeArray("a", [&] {
              for (int A : X.A)
                J.value(A);
            });
          if (StringRef(X.Op) == "const")
            J.attribute("v", toString(X.V, 10, false));
          if (X.Aux >= 0)
            J.attribute("x", X.Aux);
          if (X.Flags)
            J.attributeArray("f", [&] {
              for (auto &[Bit, Name] : Names)
                if (X.Flags & Bit)
                  J.value(Name);
            });
        });
    });
  }

  void optNode(json::OStream &J, StringRef Key, int N) {
    if (N >= 0)
      J.attribute(Key, N);
    else
      J.attribute(Key, nullptr);
  }

  void pointerAttributes(json::OStream &J, const Value *V) {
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
          if (auto *A = dyn_cast<Argument>(V))
            J.attribute("arg", int64_t(A->getArgNo()));
          if (auto *GV = dyn_cast<GlobalValue>(V))
            J.attribute("global", global(GV));
          if (isa<AllocaInst>(V)) {
            uint64_t Size = 0;
            if (getObjectSize(V, Size, DL, &AM.getResult<TargetLibraryAnalysis>(F)))
              J.attribute("size", int64_t(Size));
            J.attribute("escapes", PointerMayBeCaptured(V, /*ReturnCaptures=*/true));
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

  void writeFunction(json::OStream &J) {
    J.attributeObject("function", [&] {
      J.attribute("complete", FunctionOk);
      if (!FunctionOk) {
        J.attribute("reason", FunctionFail);
        return;
      }
      optNode(J, "enter", Enter);
      J.attributeArray("args", [&] {
        for (const Argument &A : F.args()) { // one entry per scalar component, see argumentIndex
          SmallVector<unsigned, 2> W;
          if (!widths(A.getType(), W))
            W.assign(1, 0);
          for (unsigned X : W)
            J.object([&] {
              J.attribute("w", int64_t(X));
              J.attribute("ptr", A.getType()->isPointerTy());
              J.attribute("nonnull", A.getType()->isPointerTy() && A.hasNonNullAttr(/*AllowUndefOrPoison=*/false));
              if (W.size() == 1)
                writeRange(J, &A);
            });
        }
      });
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
    std::optional<ConstantRange> R;
    if (auto *A = dyn_cast<Argument>(V)) {
      Attribute At = A->getAttribute(Attribute::Range);
      if (At.isValid())
        R = At.getRange();
    } else if (auto *I = dyn_cast<LoadInst>(V)) {
      if (MDNode *M = I->getMetadata(LLVMContext::MD_range))
        R = getConstantRangeFromMetadata(*M);
    }
    if (R)
      J.attributeArray("range", [&] {
        J.value(toString(R->getLower(), 10, false));
        J.value(toString(R->getUpper(), 10, false));
      });
  }

  std::string json(unsigned Index, OptimizationLevel Level, bool Complete) {
    std::string S;
    raw_string_ostream OS(S);
    json::OStream J(OS);
    J.object([&] {
      J.attribute("schema", "pare.loop_contract.v1");
      J.attribute("kind", L ? "loop" : "acyclic_function");
      J.attribute("contract_complete", Complete);
      J.attributeObject("metadata", [&] {
        J.attribute("module", json::fixUTF8(F.getParent()->getModuleIdentifier()));
        J.attribute("function", json::fixUTF8(F.getName()));
        J.attribute("demangled", json::fixUTF8(demangle(F.getName().str())));
        J.attribute("hook", "vectorizer_start");
        J.attribute("opt_level", Level == OptimizationLevel::O1   ? "1"
                                 : Level == OptimizationLevel::O2 ? "2"
                                 : Level == OptimizationLevel::O3 ? "3"
                                                                  : "other");
        J.attribute("optsize", F.hasFnAttribute(Attribute::OptimizeForSize) || F.hasFnAttribute(Attribute::MinSize));
        if (L) {
          const BasicBlock *H = L->getHeader();
          J.attribute("loop_index", int64_t(Index));
          J.attribute("header", blockName(H, BlockId.lookup(H)));
          J.attribute("header_block", BlockId.lookup(H));
          J.attribute("depth", int64_t(L->getLoopDepth()));
          J.attribute("innermost", L->isInnermost());
          J.attribute("blocks", int64_t(L->getNumBlocks()));
          J.attribute("instructions", int64_t(Insts.size()));
          J.attribute("loop_simplify_form", L->isLoopSimplifyForm());
          J.attribute("rotated", L->isRotatedForm());
          DebugLoc D = L->getStartLoc();
          if (D)
            J.attribute("source", json::fixUTF8((D->getFilename() + ":" + Twine(D.getLine())).str()));
          J.attributeArray("inlined_inner_loops", [&] {
            for (auto &[B, T] : Inlined)
              J.object([&] {
                J.attribute("header", blockName(B, BlockId.lookup(B)));
                J.attribute("trip", int64_t(T));
              });
          });
        }
        if (Complete)
          writeTarget(J);
      });
      if (!Complete) {
        writeUnaccounted(J);
        return;
      }
      if (L)
        writeLoop(J);
      if (sink().FunctionMode)
        writeFunction(J);
      J.attributeObject("body", [&] {
        if (L) {
          J.attributeArray("phis", [&] {
            for (const Phi &P : Phis)
              J.object([&] {
                J.attribute("node", P.Node);
                J.attribute("ptr", P.P->getType()->isPointerTy());
                J.attribute("init", P.Init);
                J.attribute("next", P.Next);
                if (P.Step >= 0)
                  J.attributeObject("affine", [&] {
                    J.attribute("start", P.Start);
                    J.attribute("step", P.Step);
                    J.attribute("source", P.Source);
                  });
                else
                  J.attribute("affine", nullptr);
              });
          });
          J.attribute("backedge", Backedge);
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
        }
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
    return S;
  }

  void writeUnaccounted(json::OStream &J) {
    J.attributeArray("unaccounted", [&] {
      for (auto &[I, R] : Unaccounted)
        J.object([&] {
          J.attribute("inst", I);
          J.attribute("reason", R.Code);
          J.attribute("detail", json::fixUTF8(R.Detail));
        });
    });
  }

  void writeLoop(json::OStream &J) {
    DominatorTree &DT = AM.getResult<DominatorTreeAnalysis>(F);
    MemorySSA *MSSA = nullptr;
    bool AnyStore = any_of(Effects, [](const Effect &E) { return E.Store; });
    bool AnyLoad = any_of(Effects, [](const Effect &E) { return !E.Store && StringRef(E.Kind) != "lut"; });
    if (AnyStore && AnyLoad)
      MSSA = &AM.getResult<MemorySSAAnalysis>(F).getMSSA();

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
          optNode(J, "def", X.Def);
          auto *I = dyn_cast<Instruction>(X.V);
          J.attribute("dominates_header", X.PhiEntry || !I || DT.dominates(I, L->getHeader()));
          writeRange(J, X.V);
          pointerAttributes(J, X.V);
        });
    });

    J.attributeObject("trip", [&] {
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
          });
      });
    });

    J.attributeArray("effects", [&] {
      for (const Effect &E : Effects)
        J.object([&] {
          J.attribute("kind", E.Store ? "store" : "load");
          J.attribute("ord", E.Ord);
          J.attribute("block", E.Block);
          J.attribute("inst", E.Inst);
          J.attribute("guard", E.Guard);
          J.attribute("addr", E.Addr);
          J.attribute("value", E.Val);
          J.attribute("bytes", int64_t(E.Bytes));
          J.attribute("align", int64_t(E.Align));
          J.attribute("volatile", false);
          J.attribute("atomic", false);
          if (E.Nontemporal)
            J.attribute("nontemporal", true);
          J.attribute("object", object(E.Object));
          optNode(J, "object_offset", E.ObjectOffset);
          J.attribute("global", E.Global);
          J.attribute("per_iteration_noalias_metadata", E.ScopedNoAlias);
          bool After = !E.Store && any_of(Effects, [&](const Effect &X) { return X.Store && X.Ord < E.Ord; });
          if (!E.Store)
            J.attribute("load_after_store", After);
          if (MSSA && !E.Store && !E.InnerCopy)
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
            J.attribute("kind", E.Kind);
            J.attribute("source", E.Source);
            J.attribute("is_affine", E.Stride >= 0);
            optNode(J, "base", E.Base);
            optNode(J, "start", E.Start);
            optNode(J, "stride", E.Stride);
            if (E.Start >= 0 && G.isConst(E.Start))
              J.attribute("start_bytes", G[E.Start].V.getSExtValue());
            if (E.Stride >= 0 && G.isConst(E.Stride) && G[E.Stride].W == 64)
              J.attribute("stride_bytes", G[E.Stride].V.getSExtValue());
            optNode(J, "lo", E.Lo);
            optNode(J, "hi", E.Hi);
            if (E.RangeHi) {
              J.attribute("offset_lo", int64_t(E.RangeLo));
              J.attribute("offset_hi", int64_t(E.RangeHi));
            }
            if (!E.Text.empty())
              J.attribute("text", E.Text);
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

    J.attributeArray("exits", [&] {
      for (size_t I = 0; I < Exits.size(); ++I)
        J.object([&] {
          const ExitEdge &X = Exits[I];
          J.attribute("from_block", BlockId.lookup(X.From));
          J.attribute("to_block", BlockId.lookup(X.To));
          J.attribute("cond", X.Cond);
          J.attribute("ord", X.Ord);
          J.attributeArray("effects_before", [&] {
            for (size_t K = 0; K < Effects.size(); ++K)
              if (Effects[K].Ord < X.Ord)
                J.value(int64_t(K));
          });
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
    J.attributeArray("direct_live_outs", [&] {
      for (auto &[I, N] : DirectOuts)
        J.array([&] {
          for (int X : N)
            J.value(X);
        });
    });

    J.attributeObject("accounting", [&] {
      J.attribute("instructions", int64_t(Insts.size()));
      J.attributeArray("roles", [&] {
        for (size_t I = 0; I < Insts.size(); ++I)
          J.array([&] {
            J.value(Insts[I]->getOpcodeName());
            J.value(Role[I]);
            for (int N : RoleNodes[I])
              J.value(N);
          });
      });
    });
  }
};

struct ContractPass : PassInfoMixin<ContractPass> {
  OptimizationLevel Level;
  explicit ContractPass(OptimizationLevel L) : Level(L) {}

  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM) {
    Sink &S = sink();
    if (F.hasAvailableExternallyLinkage()) { // the defining module reports it
      ++S.Skipped;
      return PreservedAnalyses::all();
    }
    if (!S.Functions++)
      S.Module = F.getParent()->getModuleIdentifier();
    LoopInfo &LI = AM.getResult<LoopAnalysis>(F);
    if (LI.empty()) {
      if (S.FunctionMode) {
        Extractor E(F, nullptr, AM, LI);
        E.run();
        E.summarizeFunction();
        S.line(E.json(0, Level, true));
      }
      return PreservedAnalyses::all();
    }
    ++S.WithLoops;
    SmallVector<Loop *, 4> All = LI.getLoopsInPreorder();
    unsigned Index = 0;
    for (Loop *L : All) {
      ++S.Loops;
      S.Innermost += L->isInnermost();
      Extractor E(F, L, AM, LI);
      bool Ok = E.run();
      S.Complete += Ok;
      if (Ok && S.FunctionMode && All.size() == 1u + L->getSubLoops().size() && !L->getParentLoop())
        E.summarizeFunction();
      S.line(E.json(Index++, Level, Ok));
    }
    return PreservedAnalyses::all();
  }
  static bool isRequired() { return true; }
};

} // namespace

extern "C" LLVM_ATTRIBUTE_VISIBILITY_DEFAULT PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "pare_contract", LLVM_VERSION_STRING, [](PassBuilder &PB) {
            if (!sink().enabled())
              return;
            PB.registerVectorizerStartEPCallback([](FunctionPassManager &FPM, OptimizationLevel L) {
              if (L != OptimizationLevel::O0)
                FPM.addPass(ContractPass(L));
            });
            PB.registerPipelineParsingCallback(
                [](StringRef Name, FunctionPassManager &FPM, ArrayRef<PassBuilder::PipelineElement>) {
                  if (Name != "pare-contract")
                    return false;
                  FPM.addPass(ContractPass(OptimizationLevel::O3));
                  return true;
                });
          }};
}
