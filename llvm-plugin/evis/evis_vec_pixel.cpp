// evis_vec_pixel.cpp - Engine A, "vec_pixel": clamped fixed-point loops over pixels and samples, 16 turns at a time.
//
// This is pare_x86_pixel.cpp (Wave D Track 3) with the interface of evis_vec.h.
//
// THE REWRITE. In front of the loop goes a test and a "fast forward": the kernel does the next turns of the loop, 16 at a time, and
// then the untouched loop is entered with its counters moved on. Every way out of the loop, every value that is used after it and
// every turn that is left stay with the original code. The claim to get right is: these turns happen, none of them leaves the loop
// or goes another way through it, and this is what they do.
//
// WHY IT MAY BE BELIEVED. The plan maps formulas to kernels and says nothing about programs. All that it is asked is: "which code computes this
// formula". What a loop computes, where, and how often is derived here from the IR:
//   * `Walk` executes one turn with linear forms for counters and addresses. Counters may also live on the stack, as in iterators
//     that LLVM could not take apart. It must understand every instruction on the way, or the loop is left alone.
//   * Some places on the stack and phis are taken for constant. The new code compares all of them before it does anything.
//   * How many turns are left comes from the tests that the turn passed, with arithmetic that is exact for all inputs.
//   * `Reader` turns the stored values into formulas. The rules use intervals: a value counts as signed or unsigned only if that
//     cannot be wrong. Then the turn and its formula are compared on edge cases and random numbers by LLVM's constant folder.
//   * An entry of the plan has the text of the kernel, and PlanLoader has checked its digest.
// Anything unexpected leaves the loop alone.
//
// A kernel has a COMDAT section of its own, weak and hidden, and is named after its text. Two codegen units that need the same one bring two
// copies, and the linker keeps one. The older plugin defined a local symbol in .text, which a fat LTO link saw twice.
#include "evis_vec.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Analysis/CaptureTracking.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/Transforms/Utils/LoopUtils.h"

#include <functional>
#include <numeric>
#include <random>

using namespace llvm;

namespace evis::vec {

// -- the kernels, also for evis_vec.cpp ---------------------------------------------------------------------------------

namespace detail {

// An address that the program writes down as a number. In evis_vec_symbolic.cpp.
std::optional<APInt> constantAddress(const Value *V, const DataLayout &DL);

std::string pixelKernelName(const PixelKernelEntry &K) { return K.Name.empty() ? "evis_pixel_" + sha256Hex(K.Asm).substr(0, 16) : K.Name; }

// void f(ptr source0, .., ptr target0, .., i64 turns). With six pointers no register is left for the number of turns. A `nest` pointer has one of its
// own, r10.
FunctionType *pixelKernelType(LLVMContext &C, unsigned Pointers) {
  Type *Ptr = PointerType::get(C, 0);
  SmallVector<Type *, 7> Types(Pointers, Ptr);
  Types.push_back(Pointers == 6 ? Ptr : Type::getInt64Ty(C));
  return FunctionType::get(Type::getVoidTy(C), Types, false);
}

// "u8*1[0] u8*1[0] -> u8*3[0,1,2] ; 0.0 = .." has three. 0 if this is no formula.
unsigned pixelPointers(StringRef Formula) {
  auto [From, To] = Formula.split(';').first.split("->");
  auto Count = [](StringRef S) {
    SmallVector<StringRef, 6> Words;
    S.split(Words, ' ', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
    return unsigned(Words.size());
  };
  const unsigned A = Count(From), B = Count(To);
  return A && B && A + B <= 6 ? A + B : 0;
}

Function *pixelKernel(Module &M, const PixelKernelEntry &K, unsigned Pointers) {
  Function *F = emitAsmKernelFunction(M, pixelKernelName(K), K.Asm, pixelKernelType(M.getContext(), Pointers), /*AlignLog2=*/6, /*Nest7thParam=*/Pointers == 6);
  F->setOnlyAccessesArgMemory();
  return F;
}

} // namespace detail

namespace {

constexpr unsigned kTurns = 16; // that a kernel does per round
// Sizes in bytes are computed modulo 2^64, and a size that wraps around to 0 would be apart from everything. So a pointer moves by at most kMostBytes
// per turn, the elements of one turn lie within as many, and no more than kMostTurns are done here: what is left stays with the loop.
constexpr int64_t kMostBytes = 4096, kMostTurns = int64_t(1) << 50, kMostLeast = int64_t(1) << 40;

// What the text of a kernel needs, for Feat_*. Nothing if there is an instruction or a directive in it that is not known here: the assembler takes any
// instruction of any processor, whatever the function was compiled for.
std::optional<uint64_t> featuresOf(StringRef Asm, std::string &Why) {
  static const StringSet<> Base = {
      "mov", "movabs", "movzx", "movsx", "movsxd", "lea", "add", "adc", "sub", "sbb", "and", "or", "xor", "not", "neg", "inc", "dec", "cmp", "test", "shl", "shr", "sar", "rol", "ror",
      "imul", "mul", "push", "pop", "bswap", "bt", "nop", "ret", "jmp", "ja", "jae", "jb", "jbe", "jc", "jnc", "je", "jne", "jz", "jnz", "jg", "jge", "jl", "jle", "js", "jns",
      "cmova", "cmovae", "cmovb", "cmovbe", "cmove", "cmovne", "cmovg", "cmovge", "cmovl", "cmovle", "cmovs", "cmovns", "seta", "setae", "setb", "setbe", "sete", "setne", "setg", "setge", "setl", "setle"};
  static const StringSet<> Avx2 = {
      "vzeroupper", "vzeroall", "vmovdqa", "vmovdqu", "vmovd", "vmovq", "vmovaps", "vmovups", "vlddqu", "vpand", "vpandn", "vpor", "vpxor", "vptest",
      "vpaddb", "vpaddw", "vpaddd", "vpaddq", "vpaddsb", "vpaddsw", "vpaddusb", "vpaddusw", "vpsubb", "vpsubw", "vpsubd", "vpsubq", "vpsubsb", "vpsubsw", "vpsubusb", "vpsubusw",
      "vpavgb", "vpavgw", "vpabsb", "vpabsw", "vpabsd", "vpsignb", "vpsignw", "vpsignd", "vphaddw", "vphaddd", "vphaddsw", "vphsubw", "vphsubd", "vphsubsw",
      "vpmullw", "vpmulld", "vpmulhw", "vpmulhuw", "vpmulhrsw", "vpmuludq", "vpmuldq", "vpmaddwd", "vpmaddubsw", "vpsadbw",
      "vpminsb", "vpminsw", "vpminsd", "vpminub", "vpminuw", "vpminud", "vpmaxsb", "vpmaxsw", "vpmaxsd", "vpmaxub", "vpmaxuw", "vpmaxud",
      "vpcmpeqb", "vpcmpeqw", "vpcmpeqd", "vpcmpeqq", "vpcmpgtb", "vpcmpgtw", "vpcmpgtd", "vpcmpgtq",
      "vpsllw", "vpslld", "vpsllq", "vpslldq", "vpsrlw", "vpsrld", "vpsrlq", "vpsrldq", "vpsraw", "vpsrad", "vpsllvd", "vpsllvq", "vpsrlvd", "vpsrlvq", "vpsravd",
      "vpshufb", "vpshufd", "vpshufhw", "vpshuflw", "vpalignr", "vpunpcklbw", "vpunpcklwd", "vpunpckldq", "vpunpcklqdq", "vpunpckhbw", "vpunpckhwd", "vpunpckhdq", "vpunpckhqdq",
      "vpacksswb", "vpackssdw", "vpackuswb", "vpackusdw", "vpblendvb", "vpblendw", "vpblendd", "vpmovmskb", "vpmovzxbw", "vpmovzxbd", "vpmovzxbq", "vpmovzxwd", "vpmovzxwq", "vpmovzxdq",
      "vpmovsxbw", "vpmovsxbd", "vpmovsxbq", "vpmovsxwd", "vpmovsxwq", "vpmovsxdq", "vinserti128", "vextracti128", "vperm2i128", "vpermq", "vpermd", "vbroadcasti128",
      "vpbroadcastb", "vpbroadcastw", "vpbroadcastd", "vpbroadcastq", "vpinsrb", "vpinsrw", "vpinsrd", "vpinsrq", "vpextrb", "vpextrw", "vpextrd", "vpextrq"};
  static const StringSet<> Bmi = {"andn", "bextr", "blsi", "blsmsk", "blsr", "tzcnt"}, Bmi2 = {"bzhi", "mulx", "pdep", "pext", "rorx", "sarx", "shlx", "shrx"};
  static const StringSet<> Data = {".byte", ".short", ".word", ".value", ".long", ".int", ".quad", ".octa", ".zero"};
  auto No = [&](const Twine &What) -> std::optional<uint64_t> {
    Why = ("the kernel has something that is not known: " + What).str();
    return std::nullopt;
  };
  const std::string Lower = Asm.lower();
  uint64_t Needs = Feat_AVX | Feat_AVX2;
  StringRef Last;       // instruction
  bool Constants = false; // after the code
  SmallVector<StringRef, 64> Lines;
  SplitString(Lower, Lines, "\n\r");
  for (StringRef Line : Lines) {
    SmallVector<StringRef, 4> Parts;
    Line.split('#').first.split(Parts, ';');
    for (StringRef X : Parts) {
      X = X.trim();
      for (size_t At; (At = X.find(':')) != StringRef::npos && X.take_front(At).find_first_of(" \t,[") == StringRef::npos;)
        X = X.drop_front(At + 1).ltrim(); // a label
      if (X.empty())
        continue;
      const size_t End = X.find_first_of(" \t");
      const StringRef Op = X.take_front(End), Rest = End == StringRef::npos ? StringRef() : X.drop_front(End).trim();
      if (Op == ".p2align" || Op == ".align" || Op == ".balign")
        continue;
      if (Data.contains(Op)) {
        if (Last != "ret")
          return No("data between instructions");
        Constants = true;
        continue;
      }
      if (Constants)
        return No("an instruction after data");
      Last = Op;
      // Only AVX-512 and APX have these registers, masks and broadcasts
      if (Rest.contains("zmm") || Rest.contains('{'))
        return No(X);
      SmallVector<StringRef, 4> Args;
      if (!Rest.empty())
        Rest.split(Args, ',');
      StringRef Tail = Rest;
      while (!Tail.empty()) {
        const StringRef Word = Tail.take_while([](char C) { return isAlnum(C) || C == '_' || C == '.' || C == '$'; });
        StringRef Digits = Word;
        unsigned N = 0;
        if ((Digits.consume_front("xmm") || Digits.consume_front("ymm") || Digits.consume_front("r")) && !Digits.consumeInteger(10, N) && N > 15)
          return No(X);
        Tail = Tail.drop_front(std::max<size_t>(Word.size(), 1));
      }
      auto Number = [&](size_t I) { return I < Args.size() && !Args[I].trim().empty() && (isDigit(Args[I].trim()[0]) || Args[I].trim()[0] == '-'); };
      auto Vector = [&](size_t I) { return I < Args.size() && (Args[I].trim().starts_with("xmm") || Args[I].trim().starts_with("ymm")); };
      auto Memory = [&](size_t I) { return I < Args.size() && Args[I].contains('['); };
      if (Base.contains(Op))
        continue;
      if (Avx2.contains(Op)) {
        // Forms that only AVX-512 has
        if (Op == "vpermq" && !Number(2))
          return No(X);
        if (Op.starts_with("vpbroadcast") && !Vector(1) && !Memory(1))
          return No(X);
        if ((Op.starts_with("vpsll") || Op.starts_with("vpsrl") || Op.starts_with("vpsra")) && Memory(1))
          return No(X);
      } else if (Bmi.contains(Op))
        Needs |= Feat_BMI;
      else if (Bmi2.contains(Op))
        Needs |= Feat_BMI2;
      else if (Op == "adcx" || Op == "adox")
        Needs |= Feat_ADX;
      else if (Op == "popcnt")
        Needs |= Feat_POPCNT;
      else if (Op == "crc32")
        Needs |= Feat_CRC32;
      else if (Op == "vpclmulqdq")
        Needs |= Rest.contains("ymm") ? Feat_PCLMUL | Feat_VPCLMULQDQ : Feat_PCLMUL;
      else if (Op == "vgf2p8affineqb" || Op == "vgf2p8affineinvqb" || Op == "vgf2p8mulb")
        Needs |= Feat_GFNI;
      else if ((Op.starts_with("vfmadd") || Op.starts_with("vfmsub") || Op.starts_with("vfnmadd") || Op.starts_with("vfnmsub")) &&
               (Op.ends_with("ps") || Op.ends_with("pd") || Op.ends_with("ss") || Op.ends_with("sd")))
        Needs |= Feat_FMA;
      else
        return No(X);
    }
  }
  if (Last != "ret")
    return No("it does not end with ret");
  return Needs;
}

// -- what a value is ------------------------------------------------------------------------------------------------------

// What is known about a value: nothing, a linear form, or that it is one bit: all or any of some comparisons.
struct Val {
  enum { Unknown, Linear, All, Any } Kind = Unknown;
  Lin L{APInt(1, 0)};
  SmallVector<Exit, 1> Tests;

  static Val linear(Lin L) {
    Val V;
    V.Kind = Linear;
    V.L = std::move(L);
    return V;
  }
  static Val constant(APInt C) { return linear(Lin(std::move(C))); }
  bool isConst() const { return Kind == Linear && L.isConst(); }
  bool isTest() const { return Kind == All || Kind == Any; }
  Val inverted() const {
    Val V = *this;
    if (isTest()) {
      V.Kind = Kind == All ? Any : All;
      for (Exit &E : V.Tests)
        E.P = CmpInst::getInversePredicate(E.P);
    } else if (isConst())
      V.L.C.flipAllBits();
    else
      return {};
    return V;
  }
};

// -- one turn -------------------------------------------------------------------------------------------------------------

using Place = std::pair<AllocaInst *, int64_t>; // on the stack
struct Before { // in the order of the program, so that the same source always becomes the same code
  bool operator()(const Place &A, const Place &B) const {
    if (A.first == B.first)
      return A.second < B.second;
    return A.first->getParent() == B.first->getParent() ? A.first->comesBefore(B.first) : A.first < B.first;
  }
};

struct Cell { // what a place on the stack holds
  Val V;
  Value *From = nullptr; // the value that this turn stored there
  Type *T = nullptr;
  uint64_t Size = 0;
  Align A;
};

// Symbols for what places on the stack hold when a turn begins. They are arguments of no function.
struct Symbols {
  std::map<Place, std::unique_ptr<Argument>, Before> Of;

  Value *get(Place P, Type *T) {
    auto &X = Of[P];
    if (!X)
      X = std::make_unique<Argument>(T, "cell");
    return X.get();
  }
};

struct Access {
  Instruction *I;
  Lin Address;
  unsigned Order;
  Value *V; // what is stored there, nothing for a load
};

using Fixed = DenseMap<const Value *, APInt>;

// Follows control through one turn. `Ways` says how to go on at tests that decide between two ways through the loop. If `Why` is not empty,
// nothing else may be used.
struct Walk {
  std::string Why;
  SmallVector<bool, 4> Ways;
  SmallVector<Exit, 4> Exits; // tests on counters that would have sent the turn another way
  SmallVector<Access, 8> Loads, Stores; // in memory that is not on the stack
  SmallVector<std::pair<PHINode *, Val>, 8> Next;
  DenseMap<const PHINode *, Value *> Picked;   // inner phi -> the value it had
  DenseMap<const LoadInst *, Cell> FromStack;  // load -> what was there
  std::map<Place, Cell, Before> Cells;                 // written by the turn and still there at its end
  SetVector<AllocaInst *> Stack;               // all that it used
  SmallPtrSet<AllocaInst *, 4> Gone;           // what they held at the start of the turn is lost
  bool Reached = false;                        // the turn came back to the head

  Walk(Loop &L, Symbols &S, const Fixed &F, ArrayRef<bool> W, const DataLayout &DL) : Ways(W), L(L), S(S), F(F), DL(DL) { run(); }

  Val get(Value *V) const {
    unsigned W = widthOf(V->getType());
    if (!W)
      return {};
    if (auto It = F.find(V); It != F.end())
      return Val::constant(It->second);
    if (auto *C = dyn_cast<ConstantInt>(V))
      return Val::constant(C->getValue());
    if (auto A = detail::constantAddress(V, DL))
      return Val::constant(*A);
    if (isa<Constant>(V) && !isa<GlobalVariable>(V)) // undef, poison and expressions, too
      return {};
    auto *I = dyn_cast<Instruction>(V);
    if (I && L.contains(I) && !(isa<PHINode>(I) && I->getParent() == L.getHeader()))
      return Known.lookup(V); // unknown when the turn did not pass it
    if (V->getType()->isPointerTy()) { // addresses of places on the stack are often computed in front of the loop
      APInt Off(DL.getIndexTypeSizeInBits(V->getType()), 0);
      Value *Base = V->stripAndAccumulateConstantOffsets(DL, Off, /*AllowNonInbounds=*/true);
      if (isa<AllocaInst>(Base)) {
        Lin R = Lin::of(Base, 64);
        R.C = Off.sextOrTrunc(64);
        return Val::linear(R);
      }
    }
    return Val::linear(Lin::of(V, W));
  }

private:
  Loop &L;
  Symbols &S;
  const Fixed &F;
  const DataLayout &DL;
  DenseMap<const Value *, Val> Known;
  unsigned Count = 0, Decided = 0;

  bool fail(const Twine &T) {
    Why = T.str();
    return false;
  }

  Val compare(ICmpInst &I) const {
    Val A = get(I.getOperand(0)), B = get(I.getOperand(1));
    if (A.Kind != Val::Linear || B.Kind != Val::Linear)
      return {};
    CmpInst::Predicate P = I.getPredicate();
    if (A.isConst() && B.isConst())
      return Val::constant(APInt(1, ICmpInst::compare(A.L.C, B.L.C, P)));
    Lin D = A.L.minus(B.L);
    if (D.isConst() && ICmpInst::isEquality(P))
      return Val::constant(APInt(1, D.C.isZero() == (P == CmpInst::ICMP_EQ)));
    Val R;
    R.Kind = Val::All;
    R.Tests.push_back({P, A.L, B.L});
    return R;
  }

  Val both(const Val &A, const Val &B, bool And) const { // a and b, a or b
    for (auto [X, Y] : {std::pair(&A, &B), std::pair(&B, &A)})
      if (X->isConst())
        return X->L.C.isZero() == And ? *X : *Y;
    auto Fits = [&](const Val &X) { return X.isTest() && (X.Tests.size() == 1 || (X.Kind == Val::All) == And); };
    if (!Fits(A) || !Fits(B))
      return {};
    Val R = A;
    R.Kind = And ? Val::All : Val::Any;
    for (const Exit &E : B.Tests) {
      if (is_contained(R.Tests, E))
        continue;
      if (R.Tests.size() >= 64)
        return {};
      R.Tests.push_back(E);
    }
    return R;
  }

  Val gep(GEPOperator &G) const {
    Val Base = get(G.getPointerOperand());
    if (Base.Kind != Val::Linear)
      return {};
    SmallMapVector<Value *, APInt, 4> Var;
    APInt Off(64, 0);
    if (!G.getType()->isPointerTy() || !G.collectOffset(DL, 64, Var, Off))
      return {};
    Lin R = Base.L;
    R.C += Off;
    for (auto &[V, Scale] : Var) {
      Val X = get(V);
      if (X.Kind != Val::Linear || (X.L.width() != 64 && !X.isConst()))
        return {};
      R.add(X.L.width() == 64 ? X.L : Lin(X.L.C.sextOrTrunc(64)), Scale);
    }
    return Val::linear(R);
  }

  Val eval(Instruction &I) const {
    unsigned W = widthOf(I.getType());
    if (!W)
      return {};
    if (auto *G = dyn_cast<GEPOperator>(&I))
      return gep(*G);
    if (auto *C = dyn_cast<ICmpInst>(&I))
      return compare(*C);
    auto Op = [&](unsigned N) { return get(I.getOperand(N)); };
    switch (I.getOpcode()) {
    case Instruction::Or:
      if (W == 1)
        return both(Op(0), Op(1), false);
      if (!cast<PossiblyDisjointInst>(I).isDisjoint())
        return {};
      [[fallthrough]];
    case Instruction::Add:
    case Instruction::Sub: {
      Val A = Op(0), B = Op(1);
      if (A.Kind != Val::Linear || B.Kind != Val::Linear)
        return {};
      A.L.add(B.L, I.getOpcode() == Instruction::Sub ? APInt::getAllOnes(W) : APInt(W, 1));
      return A;
    }
    case Instruction::And:
      return W == 1 ? both(Op(0), Op(1), true) : Val();
    case Instruction::Xor: {
      Val A = Op(0), B = Op(1);
      if (W > 1 || !B.isConst())
        return {};
      return B.L.C.isZero() ? A : A.inverted();
    }
    case Instruction::Mul:
    case Instruction::Shl: {
      Val A = Op(0), B = Op(1);
      bool Shift = I.getOpcode() == Instruction::Shl;
      if (!Shift && A.isConst())
        std::swap(A, B);
      if (A.Kind != Val::Linear || !B.isConst() || (Shift && B.L.C.uge(W)))
        return {};
      Lin R(APInt(W, 0));
      R.add(A.L, Shift ? APInt(W, 1).shl(B.L.C) : B.L.C);
      return Val::linear(R);
    }
    case Instruction::Trunc: {
      Val A = Op(0);
      return A.Kind == Val::Linear ? Val::linear(A.L.trunc(W)) : Val();
    }
    case Instruction::PtrToInt: {
      Val A = Op(0);
      return A.Kind == Val::Linear && W == 64 ? A : Val();
    }
    case Instruction::Select: {
      Val C = Op(0), A = Op(1), B = Op(2);
      if (C.isConst())
        return C.L.C.isZero() ? B : A;
      if (W == 1 && B.isConst() && B.L.C.isZero())
        return both(C, A, true);
      if (W == 1 && A.isConst() && A.L.C.isOne())
        return both(C, B, false);
      return {};
    }
    default:
      return {};
    }
  }

  // Is this a fixed place on the stack? Everything else is data, also buffers on the stack that are used element by element. The new code
  // makes sure that data and the places used here are apart.
  static std::optional<Place> onStack(const Lin &A) {
    if (A.T.size() != 1 || !A.T[0].second.isOne() || !isa<AllocaInst>(A.T[0].first))
      return std::nullopt;
    return Place{cast<AllocaInst>(A.T[0].first), A.C.getSExtValue()};
  }

  bool meets(Place P, uint64_t Size) const { // another place that shares bytes with this one, but is not the same
    for (auto &[Q, C] : Cells)
      if (Q.first == P.first && !(Q.second == P.second && C.Size == Size) && Q.second < P.second + int64_t(Size) && P.second < Q.second + int64_t(C.Size))
        return true;
    return false;
  }

  bool inside(Place P, uint64_t Size) const {
    auto All = P.first->getAllocationSize(DL);
    return All && !All->isScalable() && P.second >= 0 && All->getFixedValue() <= uint64_t(INT64_MAX) && Size <= All->getFixedValue() &&
           uint64_t(P.second) <= All->getFixedValue() - Size;
  }

  bool load(LoadInst &I) {
    if (!I.isSimple())
      return fail("a load that is atomic or volatile");
    Val A = get(I.getPointerOperand());
    if (A.Kind != Val::Linear)
      return fail("a load from an address that is not understood");
    auto P = onStack(A.L);
    if (!P) {
      Loads.push_back({&I, A.L, Count++, nullptr});
      return true;
    }
    unsigned W = widthOf(I.getType());
    Stack.insert(P->first);
    if (!W)
      return fail("a load of part of what is on the stack");
    uint64_t Size = DL.getTypeStoreSize(I.getType());
    if (W != 8 * Size || !inside(*P, Size) || meets(*P, Size))
      return fail("a load of part of what is on the stack");
    if (auto It = Cells.find(*P); It != Cells.end()) {
      FromStack[&I] = It->second;
      Known[&I] = It->second.V;
      return true;
    }
    if (Gone.count(P->first))
      return fail("a load of nothing");
    Value *X = S.get(*P, I.getType());
    if (widthOf(X->getType()) != W)
      return fail("a place on the stack with two types");
    Cell C{get(X), nullptr, X->getType(), Size, I.getAlign()};
    First.insert({*P, C});
    FromStack[&I] = C;
    Known[&I] = C.V;
    return true;
  }

  bool store(StoreInst &I) {
    if (!I.isSimple())
      return fail("a store that is atomic or volatile");
    Val A = get(I.getPointerOperand());
    if (A.Kind != Val::Linear)
      return fail("a store to an address that is not understood");
    auto P = onStack(A.L);
    if (!P) {
      Stores.push_back({&I, A.L, Count++, I.getValueOperand()});
      return true;
    }
    Type *T = I.getValueOperand()->getType();
    unsigned W = widthOf(T);
    Stack.insert(P->first);
    if (!W)
      return fail("a store over part of what is on the stack");
    uint64_t Size = DL.getTypeStoreSize(T);
    if (W != 8 * Size || !inside(*P, Size) || meets(*P, Size))
      return fail("a store over part of what is on the stack");
    for (auto &[Q, C] : First)
      if (Q.first == P->first && !(Q.second == P->second && C.Size == Size) && Q.second < P->second + int64_t(Size) && P->second < Q.second + int64_t(C.Size))
        return fail("a store over part of what was read from the stack");
    Cells[*P] = Cell{get(I.getValueOperand()), I.getValueOperand(), T, Size, I.getAlign()};
    return true;
  }

  // `[u8; 3]` often goes to its place as a copy of three bytes from the stack. It counts as stores of the values that this turn put there.
  bool copy(MemTransferInst &I) {
    auto *N = dyn_cast<ConstantInt>(I.getLength());
    Val To = get(I.getRawDest()), From = get(I.getRawSource());
    if (I.isVolatile() || !N || N->getValue().ugt(64) || To.Kind != Val::Linear || From.Kind != Val::Linear)
      return fail("a copy that is not understood");
    auto P = onStack(From.L);
    if (!P || onStack(To.L) || !inside(*P, N->getZExtValue()))
      return fail("a copy from or to something else");
    Stack.insert(P->first);
    for (int64_t At = P->second, End = At + int64_t(N->getZExtValue()); At < End;) {
      auto It = Cells.find({P->first, At});
      if (It == Cells.end() || !It->second.From || At + int64_t(It->second.Size) > End)
        return fail("a copy of what this turn did not write");
      Lin X = To.L;
      X.C += APInt(64, uint64_t(At - P->second));
      Stores.push_back({&I, X, Count, It->second.From});
      At += int64_t(It->second.Size);
    }
    ++Count;
    return true;
  }

  bool call(CallInst &C) {
    auto *I = dyn_cast<IntrinsicInst>(&C);
    if (!I)
      return fail("a call");
    if (auto *X = dyn_cast<MemTransferInst>(I))
      return copy(*X);
    switch (I->getIntrinsicID()) {
    case Intrinsic::lifetime_start:
    case Intrinsic::lifetime_end: {
      auto *A = dyn_cast<AllocaInst>(I->getArgOperand(I->arg_size() - 1)->stripPointerCasts());
      if (!A)
        return fail("a lifetime of something else");
      Gone.insert(A);
      for (auto It = Cells.begin(); It != Cells.end();)
        It = It->first.first == A ? Cells.erase(It) : std::next(It);
      return true;
    }
    case Intrinsic::assume:
    case Intrinsic::experimental_noalias_scope_decl:
    case Intrinsic::donothing:
      return true;
    default:
      return (I->doesNotAccessMemory() && I->willReturn() && I->doesNotThrow() && !I->isConvergent()) || fail("a call");
    }
  }

  bool run() {
    BasicBlock *H = L.getHeader(), *B = H, *From = nullptr;
    SmallPtrSet<BasicBlock *, 16> Seen;
    for (;;) {
      if (!Seen.insert(B).second)
        return fail("a turn passes a block twice");
      for (Instruction &I : *B) {
        if (auto *P = dyn_cast<PHINode>(&I)) {
          if (B != H) {
            Value *V = P->getIncomingValueForBlock(From);
            Picked[P] = V;
            Known[P] = get(V);
          }
          continue;
        }
        if (I.isTerminator())
          break;
        bool Fine = true;
        if (auto *X = dyn_cast<LoadInst>(&I))
          Fine = load(*X);
        else if (auto *X = dyn_cast<StoreInst>(&I))
          Fine = store(*X);
        else {
          if (auto *C = dyn_cast<CallInst>(&I))
            Fine = call(*C);
          else if (I.mayReadOrWriteMemory() || I.mayThrow() || !I.willReturn() || isa<AllocaInst>(I))
            Fine = fail("an instruction with side effects");
          if (Fine && !I.getType()->isVoidTy())
            Known[&I] = eval(I);
        }
        if (!Fine)
          return false;
      }
      BasicBlock *To = nullptr;
      Instruction *T = B->getTerminator();
      if (auto *U = dyn_cast<UncondBrInst>(T))
        To = U->getSuccessor(0);
      else if (auto *C = dyn_cast<CondBrInst>(T)) {
        Val V = get(C->getCondition());
        BasicBlock *Yes = C->getSuccessor(0), *No = C->getSuccessor(1);
        if (V.isConst())
          To = V.L.C.isZero() ? No : Yes;
        else if (!V.isTest())
          return fail("a branch on something that is not known");
        else {
          bool Go = L.contains(Yes); // is the turn to go on where the test holds?
          if (L.contains(Yes) == L.contains(No)) {
            if (Decided == Ways.size())
              Ways.push_back(true);
            Go = Ways[Decided++];
          }
          Val Leave = Go ? V.inverted() : V;
          if (Leave.Kind != Val::Any && Leave.Tests.size() != 1)
            return fail("a branch on several tests at once");
          Exits.append(Leave.Tests.begin(), Leave.Tests.end());
          To = Go ? Yes : No;
        }
      } else if (auto *X = dyn_cast<SwitchInst>(T)) {
        Val V = get(X->getCondition());
        if (!V.isConst())
          return fail("a switch on something that is not known");
        To = X->findCaseValue(ConstantInt::get(X->getContext(), V.L.C))->getCaseSuccessor();
      } else
        return fail("a terminator that is not a branch");
      From = B;
      if (!L.contains(To))
        return fail("the turn leaves the loop");
      if (To == H)
        break;
      B = To;
    }
    for (PHINode &P : H->phis())
      Next.push_back({&P, get(P.getIncomingValueForBlock(From))});
    return Reached = true;
  }

public:
  std::map<Place, Cell, Before> First; // read before the turn wrote there
};

// -- formulas ------------------------------------------------------------------------------------------------------------------

// The same rules as in tools/pare_opt_pixel/refit.py, written a second time. Both must give the same text for the same loop.
using Int = __int128;
constexpr Int kHuge = Int(1) << 100, kLim = Int(1) << 126;

bool safeAdd(Int A, Int B, Int &R) { return !__builtin_add_overflow(A, B, &R) && R >= -kLim && R <= kLim; }
bool safeSub(Int A, Int B, Int &R) { return !__builtin_sub_overflow(A, B, &R) && R >= -kLim && R <= kLim; }
bool safeMul(Int A, Int B, Int &R) { return !__builtin_mul_overflow(A, B, &R) && R >= -kLim && R <= kLim; }

std::string str(Int X) {
  if (X == 0)
    return "0";
  std::string S;
  for (Int Y = X < 0 ? -X : X; Y; Y /= 10)
    S.push_back(char('0' + int(Y % 10)));
  if (X < 0)
    S.push_back('-');
  return {S.rbegin(), S.rend()};
}
Int floorDiv(Int A, Int B) { return A / B - (A % B != 0 && (A < 0) != (B < 0)); }
Int floorMod(Int A, Int B) { return A - B * floorDiv(A, B); }
Int gcd(Int A, Int B) {
  A = A < 0 ? -A : A, B = B < 0 ? -B : B;
  while (B)
    std::swap(A %= B, B);
  return A;
}

struct Atom;
using AtomP = std::shared_ptr<const Atom>;

struct Form { // C + the sum of factor * atom, exact
  Int C = 0;
  std::vector<std::pair<AtomP, Int>> T; // sorted by the text of the atoms, no zeros
  bool Bad = false;
  std::string text() const;
  std::pair<Int, Int> span(bool &Ov) const;
  std::pair<Int, Int> span() const {
    bool Ov = false;
    return span(Ov);
  }
};

Form badForm() {
  Form F;
  F.Bad = true;
  return F;
}

struct Atom {
  enum { Input, Floor, Clamp } Kind;
  int Group = 0;
  int64_t At = 0;
  bool Wide = false; // i16, not u8
  Form F = {};
  Int D = 1, Lo = 0, Hi = 0;
  std::string Text = {};
  std::pair<Int, Int> Bounds = {0, 0};
  unsigned Depth = 0;
  bool Bad = false;

  void name() {
    if (Kind == Input) {
      Bounds = Wide ? std::pair<Int, Int>(-32768, 32767) : std::pair<Int, Int>(0, 255);
      Depth = 0;
      Text = (Twine(Wide ? "i16:" : "u8:") + Twine(Group) + "." + Twine(At)).str();
      return;
    }
    if (F.Bad || F.T.size() > 64 || (Kind == Floor && D <= 0)) {
      Bad = true;
      return;
    }
    unsigned Deep = 0;
    for (auto &[A, K] : F.T)
      Deep = std::max(Deep, A->Depth);
    Depth = Deep + 1;
    if (Depth > 32) {
      Bad = true;
      return;
    }
    bool Ov = false;
    auto [A, B] = F.span(Ov);
    if (Ov) {
      Bad = true;
      return;
    }
    if (Kind == Floor) {
      Bounds = {floorDiv(A, D), floorDiv(B, D)};
      Text = "[" + F.text() + "]/" + str(D);
    } else {
      Bounds = {std::min(std::max(A, Lo), Hi), std::min(std::max(B, Lo), Hi)};
      Text = "<" + F.text() + "|" + str(Lo) + "|" + str(Hi) + ">";
    }
    if (Text.size() > 8192)
      Bad = true, Text.clear();
  }
  std::pair<Int, Int> span() const { return Bounds; }
};

std::string Form::text() const {
  std::string S = str(C);
  for (auto &[A, K] : T)
    S += " + " + str(K) + "*" + A->Text;
  return S;
}
std::pair<Int, Int> Form::span(bool &Ov) const {
  if (Bad) {
    Ov = true;
    return {0, 0};
  }
  Int L = C, H = C;
  for (auto &[A, K] : T) {
    if (A->Bad) {
      Ov = true;
      return {0, 0};
    }
    auto [X, Y] = A->span();
    Int P, Q;
    if (!safeMul(K, X, P) || !safeMul(K, Y, Q) || !safeAdd(L, std::min(P, Q), L) || !safeAdd(H, std::max(P, Q), H)) {
      Ov = true;
      return {0, 0};
    }
  }
  return {L, H};
}

Form form(Int C, const std::vector<std::pair<AtomP, Int>> &Terms) {
  if (C < -kLim || C > kLim)
    return badForm();
  std::map<std::string, std::pair<AtomP, Int>> M;
  for (auto &[A, K] : Terms) {
    if (A->Bad)
      return badForm();
    auto &X = M[A->Text];
    X.first = A;
    if (!safeAdd(X.second, K, X.second))
      return badForm();
  }
  Form F;
  F.C = C;
  for (auto &[S, X] : M)
    if (X.second) {
      if (F.T.size() >= 64)
        return badForm();
      F.T.push_back(X);
    }
  return F;
}
Form plus(const Form &A, const Form &B, Int K = 1) {
  if (A.Bad || B.Bad)
    return badForm();
  auto T = A.T;
  for (auto &[X, Q] : B.T) {
    Int P;
    if (!safeMul(K, Q, P))
      return badForm();
    T.push_back({X, P});
  }
  Int BC, C;
  if (!safeMul(K, B.C, BC) || !safeAdd(A.C, BC, C))
    return badForm();
  return form(C, T);
}
Form times(const Form &A, Int K) { return plus(Form(), A, K); }
Form constant(Int C) {
  Form F;
  F.C = C;
  return F;
}
Form of(Atom A) {
  A.name();
  if (A.Bad)
    return badForm();
  Form F;
  F.T.push_back({std::make_shared<const Atom>(std::move(A)), 1});
  return F;
}

Form floorOf(const Form &F, Int D) {
  if (F.Bad || D <= 0 || D > kHuge)
    return badForm();
  if (D == 1)
    return F;
  AtomP Inner;
  unsigned Floors = 0;
  Int Factor = 0;
  for (auto &[A, K] : F.T)
    if (A->Kind == Atom::Floor)
      ++Floors, Inner = A, Factor = K;
  if (Floors == 1 && Factor == 1 && Inner->D <= kHuge / D) {
    Form Rest = F;
    erase_if(Rest.T, [&](auto &X) { return X.first == Inner; });
    return floorOf(plus(Inner->F, Rest, Inner->D), Inner->D * D);
  }
  Form Out = constant(floorDiv(F.C, D)), Left = constant(floorMod(F.C, D));
  Int G = D;
  for (auto &[A, K] : F.T)
    if (K % D == 0)
      Out.T.push_back({A, K / D});
    else
      Left.T.push_back({A, K}), G = gcd(G, K);
  if (Left.T.empty())
    return Out;
  Left.C = floorDiv(Left.C, G);
  for (auto &X : Left.T)
    X.second /= G;
  bool Ov = false;
  auto [A, B] = Left.span(Ov);
  if (Ov)
    return badForm();
  if (floorDiv(A, D / G) == floorDiv(B, D / G)) {
    if (!safeAdd(Out.C, floorDiv(A, D / G), Out.C))
      return badForm();
    return Out;
  }
  Atom X{Atom::Floor};
  X.F = Left, X.D = D / G;
  return plus(Out, of(X));
}

Form clampOf(const Form &F, Int Lo, Int Hi) {
  if (F.Bad)
    return badForm();
  if (F.T.size() == 1 && F.T[0].second == 1 && F.T[0].first->Kind == Atom::Clamp) {
    const Atom &A = *F.T[0].first;
    Int X, Y, GC;
    if (!safeAdd(A.Lo, F.C, X) || !safeAdd(A.Hi, F.C, Y) || !safeAdd(A.F.C, F.C, GC))
      return badForm();
    Form G = A.F;
    G.C = GC;
    return clampOf(G, std::min(std::max(X, Lo), Hi), std::max(std::min(Y, Hi), Lo));
  }
  bool Ov = false;
  auto [X, Y] = F.span(Ov);
  if (Ov)
    return badForm();
  if (X >= Lo && Y <= Hi)
    return F;
  if (Y <= Lo || X >= Hi)
    return constant(Y <= Lo ? Lo : Hi);
  Atom A{Atom::Clamp};
  A.F = F, A.Lo = Lo, A.Hi = Hi;
  return of(A);
}

// F modulo M, with factors around 0. K * floor(G / D) stays the same modulo M if G changes by multiples of D * M / gcd(K, M).
Form reduced(const Form &F, Int M) {
  if (F.Bad || M <= 0 || M > kLim / 2)
    return badForm();
  auto Near = [&](Int K, Int &Out) -> bool {
    Int S;
    if (!safeAdd(K, M / 2, S))
      return false;
    Out = floorMod(S, M) - M / 2;
    return true;
  };
  Int C0;
  if (!Near(F.C, C0))
    return badForm();
  Form Out = constant(C0);
  for (auto &[A, Old] : F.T) {
    Int K;
    if (!Near(Old, K))
      return badForm();
    if (!K)
      continue;
    Form X;
    X.T.push_back({A, 1});
    if (Int Rest = M / gcd(K, M); A->Kind == Atom::Floor && Rest <= kHuge / A->D)
      X = floorOf(reduced(A->F, A->D * Rest), A->D);
    Out = plus(Out, X, K);
    if (Out.Bad)
      return Out;
  }
  if (!Near(Out.C, Out.C))
    return badForm();
  for (auto &X : Out.T)
    if (!Near(X.second, X.second))
      return badForm();
  return form(Out.C, Out.T);
}

// W bits, of which the lowest V are the form modulo 2^V. Nothing is known about the others.
struct Word {
  unsigned W = 0, V = 0;
  Form F;

  Word() = default;
  Word(unsigned W, const Form &G, unsigned Known = ~0u) : W(W), V(std::min(W, Known)), F(G.Bad ? badForm() : reduced(G, Int(1) << V)) {}

  // The form whose value is this word, read as a number between Lo and Lo + 2^W - 1. Nothing if it may wrap around.
  std::optional<Form> within(Int Lo) const {
    if (F.Bad || V < W)
      return std::nullopt;
    bool Ov = false;
    auto [A, B] = F.span(Ov);
    if (Ov)
      return std::nullopt;
    Int Full = Int(1) << W, Diff, Move, BShift, NewC;
    if (!safeSub(A, Lo, Diff) || !safeMul(floorDiv(Diff, Full), Full, Move) || !safeSub(B, Move, BShift) || !safeSub(F.C, Move, NewC))
      return std::nullopt;
    if (BShift > Lo + Full - 1)
      return std::nullopt;
    Form R = F;
    R.C = NewC;
    return R;
  }
  std::optional<Form> asSigned() const { return within(-(Int(1) << (W - 1))); }
  std::optional<Form> asUnsigned() const { return within(0); }
  std::optional<Int> value() const { return F.T.empty() && V == W ? std::optional<Int>(floorMod(F.C, Int(1) << W)) : std::nullopt; }

  // floor(this / 2^Shift) in To bits, for this read as signed or unsigned. If it may wrap around, only the bits that this leaves alone.
  Word read(unsigned To, bool Signed, unsigned Shift = 0) const {
    auto G = Signed ? asSigned() : asUnsigned();
    return Word(To, floorOf(G ? *G : F, Int(1) << Shift), G ? To : V > Shift ? V - Shift : 0);
  }
};

struct Side { // memory that moves on by Step elements per turn. A turn uses the elements At, the first of which is 0
  bool Wide = false;
  int64_t Step = 0;
  std::vector<int64_t> At;
  Lin First{APInt(64, 0)}; // address of element 0 in the turn that comes next

  int64_t size() const { return Wide ? 2 : 1; }
  std::string text() const {
    std::string S = (Twine(Wide ? "i16" : "u8") + "*" + Twine(Step) + "[").str();
    for (size_t I = 0; I < At.size(); ++I)
      S += (I ? "," : "") + std::to_string(At[I]);
    return S + "]";
  }
};

struct Pixel { // what a turn computes, in the numbering of the text
  std::string Text;
  std::vector<Side> Sources, Targets;
  std::vector<std::tuple<int, int64_t, Form>> Outputs; // group, element, formula
};

Form renamed(const Form &F, ArrayRef<int> Order) {
  std::vector<std::pair<AtomP, Int>> T;
  for (auto &[A, K] : F.T) {
    Atom B = *A;
    if (B.Kind == Atom::Input)
      B.Group = Order[B.Group];
    else
      B.F = renamed(B.F, Order);
    B.name();
    T.push_back({std::make_shared<const Atom>(std::move(B)), K});
  }
  return form(F.C, T);
}

// From stored values to formulas.
struct Reader {
  std::string Why;
  struct Group {
    Lin Rest; // the address without its constant
    bool Wide;
  };
  SmallVector<Group, 4> Groups;
  DenseMap<const LoadInst *, std::pair<int, int64_t>> Placed; // load -> group, constant of its address

  Reader(Loop &L, const Walk &T, const Fixed &F) : L(L), T(T), F(F) {
    for (const Access &A : T.Loads)
      Address.try_emplace(cast<LoadInst>(A.I), A.Address);
  }

  std::optional<Word> fail(const Twine &W) {
    if (Why.empty())
      Why = W.str();
    return std::nullopt;
  }

  std::optional<Word> read(Value *Root) {
    if (auto It = Memo.find(Root); It != Memo.end())
      return It->second;
    SmallVector<std::pair<Value *, uint8_t>, 64> Stack{{Root, 0}};
    SmallPtrSet<Value *, 32> OnStack{Root};
    auto Need = [&](Value *Child) -> int { // 0: in Memo, 1: pushed, -1: cycle
      if (Memo.count(Child))
        return 0;
      if (!OnStack.insert(Child).second) {
        fail("a value from the turn before");
        return -1;
      }
      Stack.push_back({Child, 0});
      return 1;
    };
    auto Finish = [&](Value *V, std::optional<Word> R) -> bool {
      if (!R) {
        fail("a value that is not understood");
        return false;
      }
      if (R->F.Bad || R->F.T.size() > 64) {
        fail("a factor that is too large");
        return false;
      }
      for (auto &[A, K] : R->F.T)
        if (K > kHuge || K < -kHuge) {
          fail("a factor that is too large");
          return false;
        }
      Memo[V] = std::move(R);
      OnStack.erase(V);
      Stack.pop_back();
      return true;
    };
    while (!Stack.empty()) {
      Value *V = Stack.back().first;
      uint8_t Stage = Stack.back().second;
      if (Memo.count(V)) {
        OnStack.erase(V);
        Stack.pop_back();
        continue;
      }
      unsigned W = V->getType()->isIntegerTy() ? V->getType()->getIntegerBitWidth() : 0;
      if (!W || W > 64)
        return fail("a value that is not an integer");
      if (auto *C = dyn_cast<ConstantInt>(V)) {
        if (!Finish(V, Word(W, constant(Int(C->getZExtValue())))))
          return std::nullopt;
        continue;
      }
      if (auto It = F.find(V); It != F.end()) {
        if (!Finish(V, Word(W, constant(Int(It->second.getZExtValue())))))
          return std::nullopt;
        continue;
      }
      auto *I = dyn_cast<Instruction>(V);
      if (!I || !L.contains(I))
        return fail(isa<UndefValue>(V) ? "a value that is undefined" : "a value that is the same in every turn");
      if (auto *P = dyn_cast<PHINode>(I)) {
        Value *X = T.Picked.lookup(P);
        if (!X)
          return fail("a value from the turn before");
        if (int S = Need(X)) {
          if (S < 0)
            return std::nullopt;
          continue;
        }
        if (!Finish(V, *Memo[X]))
          return std::nullopt;
        continue;
      }
      if (auto *X = dyn_cast<LoadInst>(I)) {
        if (auto It = T.FromStack.find(X); It != T.FromStack.end()) {
          if (It->second.V.isConst()) {
            if (!Finish(V, Word(W, constant(Int(It->second.V.L.C.getZExtValue())))))
              return std::nullopt;
            continue;
          }
          if (!It->second.From || It->second.From->getType() != V->getType())
            return fail("data that an earlier turn left on the stack");
          if (int S = Need(It->second.From)) {
            if (S < 0)
              return std::nullopt;
            continue;
          }
          if (!Finish(V, *Memo[It->second.From]))
            return std::nullopt;
          continue;
        }
        if (!Finish(V, input(*X)))
          return std::nullopt;
        continue;
      }
      if (auto *Sel = dyn_cast<SelectInst>(I)) {
        if (Val C = T.get(Sel->getCondition()); C.isConst()) {
          Value *Arm = C.L.C.isZero() ? Sel->getFalseValue() : Sel->getTrueValue();
          if (int S = Need(Arm)) {
            if (S < 0)
              return std::nullopt;
            continue;
          }
          if (!Finish(V, *Memo[Arm]))
            return std::nullopt;
          continue;
        }
        auto *C = dyn_cast<ICmpInst>(Sel->getCondition());
        if (!C)
          return fail("a choice by something that is not a comparison");
        if (Stage == 0) {
          if (int S = Need(Sel->getTrueValue())) {
            if (S < 0)
              return std::nullopt;
            continue;
          }
          Stack.back().second = Stage = 1;
        }
        if (Stage == 1) {
          if (int S = Need(Sel->getFalseValue())) {
            if (S < 0)
              return std::nullopt;
            continue;
          }
          const Word &X = *Memo[Sel->getTrueValue()], &Y = *Memo[Sel->getFalseValue()];
          if (X.F.text() == Y.F.text()) {
            if (!Finish(V, X))
              return std::nullopt;
            continue;
          }
          Stack.back().second = Stage = 2;
        }
        if (Stage == 2) {
          if (int S = Need(C->getOperand(0))) {
            if (S < 0)
              return std::nullopt;
            continue;
          }
          Stack.back().second = Stage = 3;
        }
        if (int S = Need(C->getOperand(1))) {
          if (S < 0)
            return std::nullopt;
          continue;
        }
        if (!Finish(V, clampedBy(C->getPredicate(), *Memo[C->getOperand(0)], *Memo[C->getOperand(1)], *Memo[Sel->getTrueValue()], *Memo[Sel->getFalseValue()])))
          return std::nullopt;
        continue;
      }
      if (isa<FreezeInst>(I)) {
        if (int S = Need(I->getOperand(0))) {
          if (S < 0)
            return std::nullopt;
          continue;
        }
        if (!Finish(V, *Memo[I->getOperand(0)]))
          return std::nullopt;
        continue;
      }
      auto *Call = dyn_cast<IntrinsicInst>(I);
      if (!isa<BinaryOperator>(I) && !isa<TruncInst>(I) && !isa<ZExtInst>(I) && !isa<SExtInst>(I) && !Call)
        return fail(Twine("the operation ") + I->getOpcodeName());
      if (Stage == 0) {
        if (int S = Need(I->getOperand(0))) {
          if (S < 0)
            return std::nullopt;
          continue;
        }
        Stack.back().second = Stage = 1;
      }
      const Word &X0 = *Memo[I->getOperand(0)];
      if (isa<TruncInst>(I)) {
        if (!Finish(V, Word(W, X0.F, X0.V)))
          return std::nullopt;
        continue;
      }
      if (isa<ZExtInst>(I) || isa<SExtInst>(I)) {
        if (!Finish(V, X0.read(W, isa<SExtInst>(I))))
          return std::nullopt;
        continue;
      }
      if (I->getNumOperands() < 2)
        return fail("an operation with one operand");
      if (int S = Need(I->getOperand(1))) {
        if (S < 0)
          return std::nullopt;
        continue;
      }
      if (!Finish(V, stepOp(*I, Call, W, X0, *Memo[I->getOperand(1)])))
        return std::nullopt;
    }
    return Memo[Root];
  }

  static std::pair<Lin, int64_t> split(const Lin &A) {
    Lin R = A;
    int64_t C = R.C.getSExtValue();
    R.C = APInt(64, 0);
    return {R, C};
  }

private:
  Loop &L;
  const Walk &T;
  const Fixed &F;
  DenseMap<const LoadInst *, Lin> Address;
  std::map<Value *, std::optional<Word>> Memo;

  std::optional<Word> input(LoadInst &I) {
    auto It = Address.find(&I);
    if (It == Address.end())
      return fail("a load that the turn did not pass");
    unsigned W = I.getType()->isIntegerTy() ? I.getType()->getIntegerBitWidth() : 0;
    if (!W || W % 8 || W > 64)
      return fail("a load of another width");
    auto [Rest, C] = split(It->second);
    if (C > INT64_MAX - 8 || C < INT64_MIN + 8)
      return fail("an address offset that is too large");
    int G = -1;
    for (size_t J = 0; J < Groups.size(); ++J)
      if (Groups[J].Wide == (W == 16) && Groups[J].Rest == Rest)
        G = int(J);
    if (G < 0)
      G = int(Groups.size()), Groups.push_back({Rest, W == 16});
    Placed[&I] = {G, C};
    Form R;
    for (unsigned K = 0; K < (W == 16 ? 1 : W / 8); ++K) {
      Atom A{Atom::Input};
      A.Group = G, A.At = C + K, A.Wide = W == 16;
      R = plus(R, of(A), Int(1) << (8 * K));
    }
    return Word(W, R);
  }

  std::optional<Word> clampedBy(CmpInst::Predicate P, const Word &A, const Word &B, const Word &X, const Word &Y) { // X if P(A, B), else Y
    bool Signed = CmpInst::isSigned(P);
    if (ICmpInst::isEquality(P) || !B.value())
      return fail("a choice that is not a clamp");
    auto G = Signed ? A.asSigned() : A.asUnsigned();
    auto Low = X.asSigned(), High = Y.asSigned();
    if (!G || !Low || !High)
      return fail("the value may wrap around");
    Int C = Signed ? B.asSigned()->C : *B.value();
    if (P == CmpInst::ICMP_SGT || P == CmpInst::ICMP_SGE || P == CmpInst::ICMP_UGT || P == CmpInst::ICMP_UGE) {
      std::swap(Low, High);
      C += P == CmpInst::ICMP_SGT || P == CmpInst::ICMP_UGT;
    } else if (P == CmpInst::ICMP_SLE || P == CmpInst::ICMP_ULE)
      C += 1;
    // Low where G < C, High from C on.
    for (bool Upper : {false, true}) {
      const Form &Const = Upper ? *High : *Low, &Other = Upper ? *Low : *High;
      if (!Const.T.empty())
        continue;
      Form H = Other;
      Int Lo = -kHuge, Hi = kHuge;
      if (H.T.size() == 1 && H.T[0].second == 1 && H.T[0].first->Kind == Atom::Clamp) {
        const Atom &Z = *H.T[0].first;
        Int NewLo, NewHi, NewC;
        if (!safeAdd(Z.Lo, H.C, NewLo) || !safeAdd(Z.Hi, H.C, NewHi) || !safeAdd(Z.F.C, H.C, NewC))
          return fail("a choice that is not a clamp");
        Lo = NewLo, Hi = NewHi;
        Form In = Z.F;
        In.C = NewC;
        H = In;
      }
      if (plus(constant(0), H).text().substr(str(H.C).size()) != plus(constant(0), *G).text().substr(str(G->C).size()))
        return fail("a choice between different things");
      Int Move, K = Const.C;
      if (!safeSub(H.C, G->C, Move))
        return fail("a choice that is not a clamp");
      if (C - 1 + Move <= K && K <= C + Move && Lo <= K && K <= Hi) {
        bool Ov = false;
        auto [A0, B0] = H.span(Ov);
        if (Ov)
          return fail("a choice that is not a clamp");
        if (!Upper)
          return Word(X.W, clampOf(H, K, Hi < kHuge ? Hi : std::max(K, B0)));
        return Word(X.W, clampOf(H, Lo > -kHuge ? Lo : std::min(K, A0), K));
      }
    }
    return fail("a choice that is not a clamp");
  }

  std::optional<Word> stepOp(Instruction &I, IntrinsicInst *Call, unsigned W, Word X, Word Y) {
    auto Bad = [&](const char *S) { return fail(S); };
    if (Call)
      return intrinsic(*Call, W, std::move(X), std::move(Y));
    if (X.value() && I.isCommutative())
      std::swap(X, Y);
    auto K = Y.value();
    unsigned Both = std::min(X.V, Y.V);
    auto Of = [&](std::optional<Form> G) { return G ? std::optional<Word>(Word(W, *G)) : Bad("the value may wrap around"); };
    switch (I.getOpcode()) {
    case Instruction::Add:
      return Word(W, plus(X.F, Y.F), Both);
    case Instruction::Sub:
      return Word(W, plus(X.F, Y.F, -1), Both);
    case Instruction::Mul: {
      if (!K)
        return Bad("a product of two inputs");
      Int Half = Int(1) << (W - 1), SignedK = *K >= Half ? *K - (Int(1) << W) : *K;
      return Word(W, times(X.F, SignedK), X.V);
    }
    case Instruction::Or: {
      if (cast<PossiblyDisjointInst>(&I)->isDisjoint())
        return Word(W, plus(X.F, Y.F), Both);
      auto A = X.asUnsigned(), B = Y.asUnsigned();
      if (!A || !B)
        return Bad("the value may wrap around");
      for (auto [P, Q] : {std::pair(&*A, &*B), std::pair(&*B, &*A)}) {
        Int S = 1;
        while (S <= Q->span().second)
          S *= 2;
        if (P->C % S == 0 && all_of(P->T, [&](auto &Z) { return Z.second % S == 0; }))
          return Word(W, plus(*P, *Q));
      }
      return Bad("an `or` of bits that overlap");
    }
    case Instruction::Xor:
      if (K && *K == (Int(1) << W) - 1)
        return Word(W, plus(constant(-1), X.F, -1), X.V);
      if (K && *K == Int(1) << (W - 1))
        return Word(W, plus(X.F, constant(*K)), X.V);
      return Bad("an `xor` that is not a sum");
    case Instruction::And: {
      if (!K)
        return Bad("an `and` of two inputs");
      Int S = *K & -*K;
      if (!S || (*K & (*K + S)) != 0)
        return Bad("an `and` with holes");
      unsigned Bits = 0;
      while ((*K >> Bits) != 0)
        ++Bits;
      Word Low = Bits < W ? Word(Bits, X.F, X.V).read(W, false) : X;
      return S == 1 ? Low : Word(W, times(floorOf(Low.F, S), S), Low.V);
    }
    case Instruction::Shl:
      return K && *K < W ? std::optional<Word>(Word(W, times(X.F, Int(1) << int(*K)), X.V + unsigned(*K))) : Bad("a shift by an amount that is not constant");
    case Instruction::LShr:
    case Instruction::AShr:
      return K && *K < W ? std::optional<Word>(X.read(W, I.getOpcode() == Instruction::AShr, unsigned(*K))) : Bad("a shift by an amount that is not constant");
    case Instruction::UDiv: {
      auto A = X.asUnsigned();
      return K && *K ? Of(A ? std::optional<Form>(floorOf(*A, *K)) : A) : Bad("a division by an input");
    }
    case Instruction::SDiv: {
      auto A = X.asSigned();
      if (!A || !K || Y.asSigned()->C <= 0 || A->span().first < 0)
        return Bad("a division that rounds towards zero");
      return Of(floorOf(*A, *K));
    }
    default:
      return fail(Twine("the operation ") + I.getOpcodeName());
    }
  }

  std::optional<Word> intrinsic(IntrinsicInst &I, unsigned W, Word X, Word Y) {
    Intrinsic::ID ID = I.getIntrinsicID();
    bool Sum = ID == Intrinsic::sadd_sat || ID == Intrinsic::uadd_sat, Signed = ID == Intrinsic::sadd_sat || ID == Intrinsic::ssub_sat;
    Int Half = Int(1) << (W - 1);
    switch (ID) {
    case Intrinsic::sadd_sat:
    case Intrinsic::ssub_sat:
    case Intrinsic::uadd_sat:
    case Intrinsic::usub_sat: {
      auto A = Signed ? X.asSigned() : X.asUnsigned(), B = Signed ? Y.asSigned() : Y.asUnsigned();
      if (!A || !B)
        return fail("the value may wrap around");
      return Word(W, clampOf(plus(*A, *B, Sum ? 1 : -1), Signed ? -Half : 0, Signed ? Half - 1 : 2 * Half - 1));
    }
    case Intrinsic::smax:
    case Intrinsic::smin:
    case Intrinsic::umax:
    case Intrinsic::umin: {
      if (X.value())
        std::swap(X, Y);
      if (!Y.value())
        return fail("the larger or smaller of two inputs");
      bool S = ID == Intrinsic::smax || ID == Intrinsic::smin;
      auto A = S ? X.asSigned() : X.asUnsigned(), C = S ? Y.asSigned() : Y.asUnsigned();
      if (!A || !C)
        return fail("the value may wrap around");
      auto [Lo, Hi] = A->span();
      if (ID == Intrinsic::smax || ID == Intrinsic::umax)
        return Word(W, clampOf(*A, C->C, std::max(C->C, Hi)));
      return Word(W, clampOf(*A, std::min(C->C, Lo), C->C));
    }
    default:
      return fail(Twine("the operation ") + I.getCalledFunction()->getName());
    }
  }
};

// One turn with numbers, by LLVM's constant folder.
struct Trial {
  const Walk &T;
  const Fixed &F;
  const DataLayout &DL;
  DenseMap<const LoadInst *, APInt> In = DenseMap<const LoadInst *, APInt>();
  DenseMap<Value *, Constant *> Memo = DenseMap<Value *, Constant *>();

  Constant *get(Value *Root) { // null if it is poison or something that the folder cannot do
    auto Ready = [&](Value *V, Constant *&Out) -> bool {
      if (auto *C = dyn_cast<Constant>(V)) {
        Out = C;
        return true;
      }
      if (auto It = F.find(V); It != F.end()) {
        Out = ConstantInt::get(V->getContext(), It->second);
        return true;
      }
      if (auto It = Memo.find(V); It != Memo.end()) {
        Out = It->second;
        return true;
      }
      return false;
    };
    Constant *Fast = nullptr;
    if (Ready(Root, Fast))
      return Fast;
    SmallVector<Value *, 64> Stack{Root};
    SmallPtrSet<Value *, 32> OnStack{Root};
    auto Need = [&](Value *Child) -> int {
      Constant *Ignore = nullptr;
      if (Ready(Child, Ignore))
        return 0;
      if (!OnStack.insert(Child).second)
        return -1;
      Stack.push_back(Child);
      return 1;
    };
    while (!Stack.empty()) {
      Value *V = Stack.back();
      Constant *Ignore = nullptr;
      if (Ready(V, Ignore)) {
        OnStack.erase(V);
        Stack.pop_back();
        continue;
      }
      Constant *R = nullptr;
      bool Pushed = false;
      auto *I = dyn_cast<Instruction>(V);
      if (auto *P = dyn_cast<PHINode>(V)) {
        if (Value *X = T.Picked.lookup(P)) {
          if (int S = Need(X); S > 0)
            Pushed = true;
          else if (S == 0)
            Ready(X, R);
        }
      } else if (auto *X = dyn_cast<LoadInst>(V)) {
        if (auto It = In.find(X); It != In.end())
          R = ConstantInt::get(V->getContext(), It->second);
        else if (auto It = T.FromStack.find(X); It != T.FromStack.end()) {
          if (It->second.V.isConst())
            R = ConstantInt::get(V->getContext(), It->second.V.L.C);
          else if (It->second.From) {
            if (int S = Need(It->second.From); S > 0)
              Pushed = true;
            else if (S == 0)
              Ready(It->second.From, R);
          }
        }
      } else if (I) {
        if (Val K = T.get(I); K.isConst() && V->getType()->isIntegerTy())
          R = ConstantInt::get(V->getContext(), K.L.C);
        else {
          for (Value *O : I->operands())
            if (Need(O) > 0)
              Pushed = true;
          if (!Pushed) {
            SmallVector<Constant *, 4> Ops;
            for (Value *O : I->operands()) {
              Constant *C = nullptr;
              if (Ready(O, C) && C)
                Ops.push_back(C);
            }
            if (Ops.size() == I->getNumOperands())
              R = isa<FreezeInst>(I) ? Ops[0] : isa<ICmpInst>(I) ? ConstantFoldCompareInstOperands(cast<ICmpInst>(I)->getPredicate(), Ops[0], Ops[1], DL) : ConstantFoldInstOperands(I, Ops, DL);
          }
        }
      }
      if (Pushed)
        continue;
      if (R && !isa<ConstantInt>(R) && !isa<Function>(R))
        R = nullptr;
      Memo[V] = R;
      OnStack.erase(V);
      Stack.pop_back();
    }
    return Memo.lookup(Root);
  }
};

Int evaluate(const Form &F, const std::map<std::pair<int, int64_t>, int64_t> &In) {
  Int R = F.C;
  for (auto &[A, K] : F.T)
    if (A->Kind == Atom::Input)
      R += K * In.at({A->Group, A->At});
    else if (Int X = evaluate(A->F, In); A->Kind == Atom::Floor)
      R += K * floorDiv(X, A->D);
    else
      R += K * std::min(std::max(X, A->Lo), A->Hi);
  return R;
}

// -- one loop ----------------------------------------------------------------------------------------------------------------------

struct PixelLoop {
  Function &F;
  Loop &L;
  const DataLayout &DL;
  std::string Why;
  Symbols Sym;
  Fixed Pins; // phis and places on the stack that hold the same number in every turn
  std::optional<Walk> T;
  Steps S;
  Counted Left; // how many turns are certain to come
  Pixel P;
  bool Writes = false; // bytes or 16-bit numbers

  PixelLoop(Function &F, Loop &L) : F(F), L(L), DL(F.getDataLayout()) {}

  bool no(const Twine &W) {
    Why = W.str();
    return false;
  }

  // The constant that was stored last into a place on the stack in front of the loop. Only a guess: the new code compares.
  ConstantInt *guess(Place X, BasicBlock *B) {
    for (unsigned Blocks = 0; B && Blocks < 8; ++Blocks, B = B->getSinglePredecessor())
      for (Instruction &I : reverse(*B))
        if (auto *St = dyn_cast<StoreInst>(&I)) {
          if (St->getPointerOperand()->getType() != X.first->getType())
            continue;
          APInt Off(DL.getIndexTypeSizeInBits(St->getPointerOperand()->getType()), 0);
          if (St->getPointerOperand()->stripAndAccumulateConstantOffsets(DL, Off, true) == X.first && Off.getSignificantBits() <= 64 && Off.getSExtValue() == X.second)
            return dyn_cast<ConstantInt>(St->getValueOperand());
        }
    return nullptr;
  }

  // A turn that comes back to the head and writes something. Tries the ways through the loop one after the other.
  bool walk() {
    SmallVector<bool, 4> Ways;
    std::string First;
    for (unsigned N = 0; N < 16; ++N) {
      T.emplace(L, Sym, Pins, Ways, DL);
      if (T->Reached && !T->Stores.empty())
        return true;
      if (First.empty() || T->Reached)
        First = T->Reached ? "a turn writes nothing" : T->Why;
      Ways = T->Ways;
      while (!Ways.empty() && !Ways.back())
        Ways.pop_back();
      if (Ways.empty())
        break;
      Ways.back() = false;
    }
    return no(First);
  }

  std::optional<APInt> change(Value *V, const Val &To) {
    if (To.Kind != Val::Linear)
      return std::nullopt;
    Lin D = To.L.minus(Pins.count(V) ? Lin(Pins.lookup(V)) : Lin::of(V, To.L.width()));
    return D.isConst() ? std::optional<APInt>(D.C) : std::nullopt;
  }

  bool turn() {
    BasicBlock *H = L.getHeader(), *Out = nullptr;
    for (BasicBlock *B : predecessors(H))
      if (!L.contains(B))
        Out = Out ? H : B; // H: more than one
    for (PHINode &X : H->phis()) {
      if (!Out || Out == H || !X.getType()->isIntegerTy() || !widthOf(X.getType()) || widthOf(X.getType()) > 64)
        continue;
      auto *C = dyn_cast<ConstantInt>(X.getIncomingValueForBlock(Out));
      bool Moves = any_of(X.incoming_values(), [&](Value *V) { return isa<BinaryOperator>(V) && is_contained(cast<User>(V)->operands(), &X); });
      if (C && !Moves)
        Pins.insert({&X, C->getValue()});
    }
    // Every round takes something for constant, or gives something up that turned out to change. What is taken for constant: what a store in
    // front of the loop says, what a test on the way asks for, and what such a phi gets in the next turn.
    DenseSet<Value *> Never, Tried;
    auto Hold = [&](Value *Y, const APInt &V) {
      auto *P = dyn_cast<PHINode>(Y);
      bool Mine = P ? P->getParent() == H : any_of(Sym.Of, [&](auto &X) { return X.second.get() == Y; });
      if (!Mine || !Out || Out == H || !Y->getType()->isIntegerTy() || Y->getType()->getIntegerBitWidth() != V.getBitWidth() || V.getBitWidth() > 64 || Pins.count(Y) || Never.count(Y))
        return false;
      Pins.insert({Y, V});
      return true;
    };
    for (unsigned Round = 0; Round < 12; ++Round) {
      bool Fine = walk(), Again = false;
      for (auto &[X, V] : Sym.Of) {
        Value *Y = V.get();
        if (!Out || Out == H || Pins.count(Y) || !Tried.insert(Y).second)
          continue;
        if (auto *C = guess(X, Out))
          Again |= Hold(Y, C->getValue());
      }
      for (const Exit &E : T->Exits) // a turn that leaves unless Y = V
        if (Lin D = E.A.minus(E.B); E.P == CmpInst::ICMP_NE && D.T.size() == 1 && (D.T[0].second.isOne() || D.T[0].second.isAllOnes()))
          Again |= Hold(D.T[0].first, D.T[0].second.isOne() ? -D.C : D.C);
      if (Again)
        continue;
      if (!Fine)
        return false;
      for (auto &[X, V] : T->Next)
        if (auto PIt = Pins.find(X); PIt != Pins.end() && !(V.isConst() && V.L.C.getBitWidth() == PIt->second.getBitWidth() && V.L.C == PIt->second)) {
          Again = true;
          if (!(V.Kind == Val::Linear && V.L.C.getBitWidth() == PIt->second.getBitWidth() && V.L.T.size() == 1 && V.L.T[0].second.isOne() && V.L.T[0].first != X && Hold(V.L.T[0].first, PIt->second - V.L.C)))
            Pins.erase(X), Never.insert(X);
        }
      for (auto &[X, V] : Sym.Of)
        if (auto PIt = Pins.find(V.get()); PIt != Pins.end())
          if (auto It = T->Cells.find(X); It != T->Cells.end())
            if (Val &Y = It->second.V; !(Y.isConst() && Y.L.C.getBitWidth() == PIt->second.getBitWidth() && Y.L.C == PIt->second))
              Pins.erase(V.get()), Never.insert(V.get()), Again = true;
      if (!Again)
        return true;
    }
    return no("it is not clear what stays the same");
  }

  bool understand() {
    for (BasicBlock *B : L.blocks())
      for (Instruction &I : *B)
        if (auto *X = dyn_cast<MemTransferInst>(&I)) {
          auto *N = dyn_cast<ConstantInt>(X->getLength());
          Writes |= N && N->getValue().ule(64) && isa<AllocaInst>(X->getRawSource()->stripInBoundsConstantOffsets()) && !isa<AllocaInst>(X->getRawDest()->stripInBoundsConstantOffsets());
        } else if (auto *X = dyn_cast<StoreInst>(&I)) {
          Type *Ty = X->getValueOperand()->getType();
          Writes |= Ty->isIntegerTy() && Ty->getIntegerBitWidth() % 8 == 0 && Ty->getIntegerBitWidth() <= 64 && !isa<AllocaInst>(X->getPointerOperand()->stripInBoundsConstantOffsets());
        }
    if (!Writes)
      return no("a turn writes nothing");
    if (!isStandardLoopEntry(L))
      return no("the loop is entered in an unusual way");
    if (!turn())
      return false;
    if (T->Loads.empty())
      return no("a turn reads nothing");

    for (auto &[X, V] : T->Next) {
      auto D = change(X, V);
      if (!D)
        return no("a phi that does not move in steps");
      S.set(X, *D);
    }
    for (auto &[X, V] : Sym.Of) {
      Value *Y = V.get();
      auto It = T->Cells.find(X);
      if (It == T->Cells.end())
        S.set(Y, APInt(widthOf(Y->getType()), 0));
      else if (auto D = change(Y, It->second.V))
        S.set(Y, *D);
    }
    for (auto &[X, C] : T->Cells)
      if (C.V.Kind != Val::Linear || !stepOf(C.V.L, S, L) || T->Gone.count(X.first)) // the new code must not store where nothing lives yet
        return no("a turn leaves data on the stack");
    if (!Left.add(T->Exits, S, L))
      return no(Left.Why);
    if (Left.Bounds.empty())
      return no("the loop has no counter");
    return formulas();
  }

  struct Written {
    int Group;
    int64_t C;
    Form F;
    Value *V;
    unsigned Byte;
    bool Wide;
  };

  bool side(const Lin &Rest, bool Wide, ArrayRef<int64_t> Places, Side &Out) {
    Out.Wide = Wide;
    if (!LinearEmitter::isAddress(Rest))
      return no("an address that is not one pointer and a number");
    auto Step = stepOf(Rest, S, L);
    if (!Step)
      return no("a pointer that does not move on by the same number of bytes in every turn");
    int64_t First = *min_element(Places), D = Step->getSExtValue();
    if (D <= 0) // what a turn uses begins at First, and so do all turns together only if they go up
      return no("a pointer that moves backwards");
    if (D > kMostBytes || uint64_t(*max_element(Places)) - uint64_t(First) > uint64_t(kMostBytes))
      return no("a pointer that moves too far in a turn");
    if (D % Out.size() || any_of(Places, [&](int64_t X) { return (X - First) % Out.size(); }))
      return no("data that is not aligned to its elements");
    Out.Step = D / Out.size();
    for (int64_t X : Places)
      Out.At.push_back((X - First) / Out.size());
    llvm::sort(Out.At);
    Out.At.erase(std::unique(Out.At.begin(), Out.At.end()), Out.At.end());
    Out.First = Rest;
    Out.First.C += APInt(64, uint64_t(First), true);
    return true;
  }

  bool formulas() {
    Reader R(L, *T, Pins);
    SmallVector<Written, 8> Outs;
    SmallVector<std::pair<Lin, bool>, 4> Targets;
    for (const Access &A : T->Stores) {
      Value *V = A.V;
      unsigned W = V->getType()->isIntegerTy() ? V->getType()->getIntegerBitWidth() : 0;
      if (!W || W % 8 || W > 64)
        return no("a store of another width");
      auto X = R.read(V);
      if (!X)
        return no(R.Why);
      auto [Rest, C] = Reader::split(A.Address);
      if (C > INT64_MAX - 8 || C < INT64_MIN + 8)
        return no("an address offset that is too large");
      SmallVector<Form, 8> Parts;
      bool Wide = W == 16 && X->asSigned();
      if (Wide)
        Parts.push_back(*X->asSigned());
      else {
        for (unsigned J = 0; J < W / 8; ++J) {
          auto B = Word(8, floorOf(X->F, Int(1) << (8 * J)), X->V > 8 * J ? X->V - 8 * J : 0).asUnsigned();
          if (!B)
            return no("the value may wrap around");
          Parts.push_back(*B);
        }
      }
      int G = -1;
      for (size_t J = 0; J < Targets.size(); ++J)
        if (Targets[J].second == Wide && Targets[J].first == Rest)
          G = int(J);
      if (G < 0)
        G = int(Targets.size()), Targets.push_back({Rest, Wide});
      for (unsigned J = 0; J < Parts.size(); ++J) {
        if (any_of(Outs, [&](Written &Y) { return Y.Group == G && Y.C == C + int64_t(J); }))
          return no("a turn writes the same place twice");
        Outs.push_back({G, C + int64_t(J), Parts[J], V, J, Wide});
      }
    }
    // Which inputs are used
    std::map<std::pair<int, int64_t>, bool> Used;
    std::function<void(const Form &)> Note = [&](const Form &F) {
      for (auto &[A, K] : F.T)
        if (A->Kind == Atom::Input)
          Used[{A->Group, A->At}] = A->Wide;
        else
          Note(A->F);
    };
    for (Written &X : Outs)
      Note(X.F);
    std::vector<Side> In(R.Groups.size()), To(Targets.size());
    if (In.empty() || In.size() + To.size() > 6)
      return no("more than six pointers");
    if (!check(R, Outs))
      return false;
    for (size_t G = 0; G < In.size(); ++G) {
      SmallVector<int64_t, 8> At;
      for (auto &[K, W] : Used)
        if (K.first == int(G))
          At.push_back(K.second);
      if (At.empty())
        return no("a turn reads something that it does not use");
      if (!side(R.Groups[G].Rest, R.Groups[G].Wide, At, In[G]))
        return false;
    }
    if (R.Placed.size() != T->Loads.size())
      return no("a turn reads something that it does not use");
    for (size_t G = 0; G < To.size(); ++G) {
      SmallVector<int64_t, 8> At;
      for (Written &X : Outs)
        if (X.Group == int(G))
          At.push_back(X.C);
      if (!side(Targets[G].first, Targets[G].second, At, To[G]))
        return false;
    }
    // Elements instead of bytes
    std::function<Form(const Form &)> Placed = [&](const Form &F) {
      std::vector<std::pair<AtomP, Int>> N;
      for (auto &[A, K] : F.T) {
        Atom B = *A;
        if (B.Kind == Atom::Input)
          B.At = (B.At - (In[B.Group].First.C.getSExtValue())) / In[B.Group].size();
        else
          B.F = Placed(B.F);
        B.name();
        N.push_back({std::make_shared<const Atom>(std::move(B)), K});
      }
      return form(F.C, N);
    };
    for (Written &X : Outs)
      X.F = Placed(X.F);
    // The numbering of the pointers with the smallest text
    std::vector<int> Src(In.size()), Dst(To.size());
    std::iota(Src.begin(), Src.end(), 0);
    do {
      std::vector<int> Back(Src.size());
      for (size_t I = 0; I < Src.size(); ++I)
        Back[Src[I]] = int(I);
      std::vector<Form> Fs;
      for (Written &X : Outs)
        Fs.push_back(renamed(X.F, Back));
      std::iota(Dst.begin(), Dst.end(), 0);
      do {
        Pixel Q;
        std::vector<int> There(Dst.size());
        for (size_t I = 0; I < Dst.size(); ++I)
          There[Dst[I]] = int(I);
        for (int I : Src)
          Q.Sources.push_back(In[I]), Q.Text += (Q.Text.empty() ? "" : " ") + In[I].text();
        Q.Text += " ->";
        for (int I : Dst)
          Q.Targets.push_back(To[I]), Q.Text += " " + To[I].text();
        for (size_t I = 0; I < Outs.size(); ++I)
          Q.Outputs.push_back({There[Outs[I].Group], (Outs[I].C - To[Outs[I].Group].First.C.getSExtValue()) / To[Outs[I].Group].size(), Fs[I]});
        llvm::sort(Q.Outputs, [](auto &A, auto &B) { return std::tie(std::get<0>(A), std::get<1>(A)) < std::tie(std::get<0>(B), std::get<1>(B)); });
        for (auto &[G, I, Y] : Q.Outputs)
          Q.Text += " ; " + std::to_string(G) + "." + std::to_string(I) + " = " + Y.text();
        if (P.Text.empty() || Q.Text < P.Text)
          P = std::move(Q);
      } while (std::next_permutation(Dst.begin(), Dst.end()));
    } while (std::next_permutation(Src.begin(), Src.end()));
    return true;
  }

  // The turn and its formulas, on edge cases and random numbers
  bool check(Reader &R, ArrayRef<Written> Outs) {
    std::mt19937_64 Dice(20261223);
    unsigned Compared = 0;
    for (unsigned N = 0; N < 48; ++N) {
      Trial X{*T, Pins, DL};
      std::map<std::pair<int, int64_t>, int64_t> In;
      auto Draw = [&](bool Wide) -> int64_t {
        static const int64_t Edge8[] = {0, 1, 127, 128, 129, 254, 255}, Edge16[] = {-32768, -32767, -1, 0, 1, 32766, 32767};
        if (N < 24)
          return Wide ? Edge16[Dice() % 7] : Edge8[Dice() % 7];
        return Wide ? int64_t(int16_t(Dice())) : int64_t(uint8_t(Dice()));
      };
      for (auto &[I, P] : R.Placed) {
        unsigned W = I->getType()->getIntegerBitWidth();
        APInt V(W, 0);
        for (unsigned J = 0; J < (W == 16 ? 1 : W / 8); ++J) {
          auto It = In.insert({{P.first, P.second + J}, 0});
          if (It.second)
            It.first->second = Draw(W == 16);
          V |= APInt(64, uint64_t(It.first->second)).zextOrTrunc(W).shl(8 * J);
        }
        X.In.insert({I, V});
      }
      for (const Written &Y : Outs) {
        auto *C = dyn_cast_or_null<ConstantInt>(X.get(Y.V));
        if (!C)
          continue;
        APInt Got = C->getValue().lshr(8 * Y.Byte).trunc(Y.Wide ? 16 : 8);
        Int Want = evaluate(Y.F, In);
        if (Int(Y.Wide ? Got.getSExtValue() : int64_t(Got.getZExtValue())) != Want)
          return no("THE FORMULA IS WRONG. This is a bug in evis_vec_pixel.cpp");
        ++Compared;
      }
    }
    return Compared >= 24 || no("the turn could not be tried with numbers");
  }

  // -- the rewrite -----------------------------------------------------------------------------------------------------------------

  // The pointer of this form was loaded, passed in or belongs to something else, so it cannot be `A` if that was never given away.
  static bool foreign(const Lin &X, const Now &At, const AllocaInst *A) {
    for (auto &[V, K] : X.T)
      if (V->getType()->isPointerTy()) {
        Value *P = At.count(V) ? At.lookup(V) : V;
        SmallVector<const Value *, 4> Objects;
        getUnderlyingObjects(P, Objects);
        return all_of(Objects, [&](const Value *O) { return O != A && (isa<LoadInst>(O) || isa<Argument>(O) || isa<GlobalVariable>(O) || isa<AllocaInst>(O)); });
      }
    return false;
  }

  // As LinearEmitter::moved, for any form: what a turn leaves on the stack may be a pointer that is no address, null for example.
  static Value *moved(const LinearEmitter &M, const Lin &X, const APInt &Step, Value *Turns, Type *T) {
    if (!T->isPointerTy() || LinearEmitter::isAddress(X))
      return M.moved(X, Step, Turns, T);
    return M.B.CreateIntToPtr(M.moved(X, Step, Turns, M.B.getInt64Ty()), T);
  }

  // `Least`: with fewer turns than this the loop stays as it is.
  bool lower(const PixelKernelEntry &E, int64_t Least) {
    // Loads that come after a store of the same turn: fine if they are apart, and also if they are other elements of the same group.
    bool Late = false;
    for (const Access &A : T->Loads)
      for (const Access &B : T->Stores)
        if (B.Order < A.Order) {
          Lin D = A.Address.minus(B.Address);
          uint64_t SA = DL.getTypeStoreSize(A.I->getType()), SB = DL.getTypeStoreSize(B.V->getType());
          if (!D.isConst())
            Late = true;
          else if (D.C.slt(int64_t(SB)) && D.C.sgt(-int64_t(SA)))
            return no("a turn reads what it wrote");
        }
    bool Spare = false; // a kernel reads whole turns, also the elements at the end of a turn that the loop does not read
    for (const Side &X : P.Sources)
      Spare |= X.At.back() + 1 < X.Step;

    // A target a few elements away from a source, whatever the pointers are: the checks below would always fail
    for (const Side &X : P.Targets)
      for (const Side &Y : P.Sources)
        if (Lin D = X.First.minus(Y.First); D.isConst() && !D.C.isZero() && D.C.slt(Least * Y.Step * Y.size()) && D.C.sgt(-Least * X.Step * X.size()))
          return no("the target is a few elements away from a source");

    if (Function *Old = F.getParent()->getFunction(detail::pixelKernelName(E)); Old && Old->getFunctionType() != detail::pixelKernelType(F.getContext(), unsigned(P.Sources.size() + P.Targets.size())))
      return no("the name of the kernel is taken");
    BasicBlock *H = L.getHeader();
    LLVMContext &C = H->getContext();
    BasicBlock *Test = L.getLoopPreheader();
    if (!Test)
      Test = InsertPreheaderForLoop(&L, nullptr, nullptr, nullptr, /*PreserveLCSSA=*/false);
    if (!Test)
      return no("no place in front of the loop");
    DebugLoc Where = T->Stores[0].I->getDebugLoc();
    IRBuilder<> B(Test->getTerminator());
    B.SetCurrentDebugLocation(Where);
    Type *I64 = B.getInt64Ty();
    auto Num = [&](int64_t X) { return ConstantInt::get(I64, uint64_t(X)); };

    Now At;
    for (PHINode &X : H->phis())
      At[&X] = X.getIncomingValueForBlock(Test);
    auto Spot = [&](Place X) { return X.second ? B.CreateConstInBoundsGEP1_64(B.getInt8Ty(), X.first, uint64_t(X.second)) : (Value *)X.first; };
    for (auto &[X, V] : Sym.Of)
      if (T->First.count(X))
        At[V.get()] = B.CreateAlignedLoad(V->getType(), Spot(X), commonAlignment(X.first->getAlign(), uint64_t(X.second)));
    LinearEmitter M{B, At};

    // Test (enough turns?) -> Check (everything else) -> Fast (whole rounds) -> Last (the 16 turns at the end, some of them
    // once more) -> Done -> Rest -> the loop
    auto Block = [&](const char *Name) { return BasicBlock::Create(C, Name, &F, H); };
    BasicBlock *Check = Block("evis.pixel.check"), *Fast = Block("evis.pixel"), *Last = Block("evis.pixel.last"), *Done = Block("evis.pixel.done"), *Rest = Block("evis.pixel.rest");

    Value *Ok = nullptr, *Turns = B.CreateBinaryIntrinsic(Intrinsic::umin, Left.emit(M), Num(kMostTurns));
    Instruction *Old = Test->getTerminator();
    B.CreateCondBr(B.CreateICmpUGE(Turns, Num(Least + Spare)), Check, Rest);
    Old->eraseFromParent();
    B.SetInsertPoint(Check);
    B.SetCurrentDebugLocation(Where);
    auto And = [&](Value *X) { Ok = Ok ? B.CreateAnd(Ok, X) : X; };
    SmallVector<std::pair<Value *, APInt>, 4> Taken;
    for (PHINode &X : H->phis())
      if (auto It = Pins.find(&X); It != Pins.end())
        Taken.push_back({&X, It->second});
    for (auto &[X, V] : Sym.Of)
      if (auto It = Pins.find(V.get()); It != Pins.end() && T->First.count(X))
        Taken.push_back({V.get(), It->second});
    for (auto &[X, V] : Taken)
      if (!(isa<ConstantInt>(At[X]) && cast<ConstantInt>(At[X])->getValue() == V))
        And(B.CreateICmpEQ(M.value(X), ConstantInt::get(C, V)));
    if (Spare)
      Turns = B.CreateSub(Turns, Num(1));

    // Where everything is, and how many bytes of it the turns use
    SmallVector<Value *, 8> Ptr, Size;
    for (const std::vector<Side> *Sides : {&P.Sources, &P.Targets})
      for (const Side &X : *Sides) {
        Ptr.push_back(M.pointer(X.First));
        int64_t Bytes = X.Step * X.size(), More = std::max<int64_t>(X.At.back() + 1 - X.Step, 0) * X.size();
        Value *V = Bytes == 1 ? Turns : B.CreateMul(Turns, Num(Bytes));
        Size.push_back(More ? B.CreateAdd(V, Num(More)) : V);
      }
    Value *Clear = nullptr; // no source is a target
    size_t NS = P.Sources.size(), NT = P.Targets.size();
    for (size_t I = 0; I < NT; ++I) {
      for (size_t J = 0; J < NS; ++J) {
        Value *X = emitApart(B, Ptr[NS + I], Size[NS + I], Ptr[J], Size[J]);
        Clear = Clear ? B.CreateAnd(Clear, X) : X;
        // The same place, turn by turn: a round reads everything before it writes, and a later turn reads nothing that an earlier one wrote. That is
        // so if a turn writes nothing at or after the place where the next one begins.
        const Side &To = P.Targets[I];
        if (!Late && P.Sources[J].Step * P.Sources[J].size() == To.Step * To.size() && To.At.back() < To.Step)
          X = B.CreateOr(X, B.CreateICmpEQ(Ptr[NS + I], Ptr[J]));
        And(X);
      }
      for (size_t J = 0; J < I; ++J)
        And(emitApart(B, Ptr[NS + I], Size[NS + I], Ptr[NS + J], Size[NS + J]));
    }
    // Pointers into the stack, unless nobody else has one and it is clear where this one comes from
    for (AllocaInst *A : T->Stack) {
      bool Known = PointerMayBeCaptured(A, /*ReturnCaptures=*/false);
      Value *Bytes = Num(int64_t(A->getAllocationSize(DL)->getFixedValue()));
      for (size_t I = 0; I < NS + NT; ++I)
        if (Known || !foreign((I < NS ? P.Sources[I] : P.Targets[I - NS]).First, At, A))
          And(emitApart(B, Ptr[I], Size[I], A, Bytes));
    }

    B.CreateCondBr(Ok, Fast, Rest);

    Function *K = detail::pixelKernel(*F.getParent(), E, unsigned(NS + NT));
    Type *Count = K->getFunctionType()->params().back();
    SmallVector<Value *, 8> Args(Ptr.begin(), Ptr.end());
    B.SetInsertPoint(Fast);
    Value *Whole = B.CreateAnd(Turns, Num(-int64_t(kTurns)));
    auto Call = [&](Value *Turns) {
      Args.push_back(B.CreateBitOrPointerCast(Turns, Count));
      CallInst *X = B.CreateCall(K, Args);
      if (NS + NT == 6)
        X->addParamAttr(6, Attribute::Nest);
      Args.pop_back();
    };
    Call(Whole);
    // The turns that are left over are done together with some before them. That needs sources that are still what they were.
    B.CreateCondBr(B.CreateAnd(B.CreateICmpNE(Turns, Whole), Clear), Last, Done);
    B.SetInsertPoint(Last);
    Value *From = B.CreateSub(Turns, Num(kTurns));
    for (size_t I = 0; I < NS + NT; ++I) {
      const Side &X = I < NS ? P.Sources[I] : P.Targets[I - NS];
      Args[I] = B.CreateGEP(B.getInt8Ty(), Ptr[I], X.Step * X.size() == 1 ? From : B.CreateMul(From, Num(X.Step * X.size())));
    }
    Call(Num(kTurns));
    B.CreateBr(Done);

    B.SetInsertPoint(Done);
    PHINode *Did = B.CreatePHI(I64, 2);
    Did->addIncoming(Whole, Fast);
    Did->addIncoming(Turns, Last);
    if (!T->Cells.empty()) { // what the last of these turns left on the stack
      Value *Before = B.CreateSub(Did, Num(1));
      for (auto &[X, V] : T->Cells)
        B.CreateAlignedStore(moved(M, V.V.L, *stepOf(V.V.L, S, L), Before, V.T), Spot(X), V.A);
    }
    SmallVector<Value *, 8> Moved;
    for (PHINode &X : H->phis())
      Moved.push_back(Pins.count(&X) ? At[&X] : moved(M, Lin::of(&X, widthOf(X.getType())), *S.find(&X), Did, X.getType()));
    B.CreateBr(Rest);
    B.SetInsertPoint(Rest);
    unsigned N = 0;
    for (PHINode &X : H->phis()) {
      PHINode *Y = B.CreatePHI(X.getType(), 3);
      Y->addIncoming(At[&X], Test);
      Y->addIncoming(At[&X], Check);
      Y->addIncoming(Moved[N++], Done);
      int I = X.getBasicBlockIndex(Test);
      X.setIncomingValue(I, Y);
      X.setIncomingBlock(I, Rest);
    }
    B.CreateBr(H);
    // The rest of the turns stay with this loop, and LLVM may do with it what it likes. Only nobody should lower it for a second time.
    LoopGuard::markLoweredLoop(L, /*DisableVectorize=*/false, /*DisableUnroll=*/false, /*AlignBytes=*/0);
    return true;
  }
};

// -- the survey ------------------------------------------------------------------------------------------------------------------------

// A call from a function with another convention would have to keep registers that these kernels do not keep.
bool allowed(const Function &F) {
  return isFunctionEligible(F, /*AllowMinSize=*/true, /*AllowStrictFP=*/true) && is_contained({CallingConv::C, CallingConv::Fast, CallingConv::Cold}, F.getCallingConv());
}

json::Object record(const PixelLoop &X, bool Understood, const char *Hook, int64_t Header) {
  json::Array Known; // what was taken for constant
  int64_t N = 0;
  for (PHINode &P : X.L.getHeader()->phis()) {
    if (auto It = X.Pins.find(&P); It != X.Pins.end())
      Known.push_back(json::Object{{"phi", N}, {"value", It->second.getSExtValue()}});
    ++N;
  }
  for (auto &[P, V] : X.Sym.Of)
    if (auto It = X.Pins.find(V.get()); It != X.Pins.end())
      Known.push_back(json::Object{{"size", int64_t(P.first->getAllocationSize(X.DL)->getFixedValue())}, {"offset", P.second}, {"value", It->second.getSExtValue()}});
  json::Object O{{"module", X.F.getParent()->getModuleIdentifier()}, {"function", X.F.getName()}, {"hook", Hook}, {"header", Header},
                 {"action", Understood ? "formula" : "none"}, {"why", Understood ? std::string() : X.Why}, {"formula", Understood ? X.P.Text : std::string()}, {"known", std::move(Known)}};
  if (X.T && !X.T->Stores.empty())
    if (const DebugLoc &D = X.T->Stores[0].I->getDebugLoc())
      O["line"] = (D->getFilename() + ":" + Twine(D.getLine())).str();
  return O;
}

// One line for every innermost loop that writes bytes or 16-bit numbers. `FP` is made for the first loop with a formula, for it has to look at the whole module.
void look(Function &F, std::optional<FunctionFingerprint> &FP, const char *Hook, StringRef OutPath) {
  if (F.isDeclaration() || !allowed(F))
    return;
  DominatorTree DT(F); // of our own: a survey leaves no trace in an analysis manager
  LoopInfo LI(DT);
  if (LI.empty())
    return;
  DenseMap<const BasicBlock *, int64_t> Number;
  for (BasicBlock &B : F) {
    const int64_t Next = int64_t(Number.size());
    Number[&B] = Next;
  }
  for (Loop *L : LI.getLoopsInPreorder()) {
    if (!L->isInnermost() || LoopGuard::isLowered(*L))
      continue;
    PixelLoop X(F, *L);
    const bool Understood = X.understand();
    if (!X.Writes)
      continue;
    json::Object O = record(X, Understood, Hook, Number[L->getHeader()]);
    if (Understood) {
      if (!FP)
        FP.emplace(*F.getParent());
      O["ir"] = FP->own(F);
    }
    JsonLog::write(OutPath, std::move(O));
  }
}

} // namespace

// -- what evis_vec.h promises ----------------------------------------------------------------------------------------------------------

std::string pixelFormula(LoopSite &S) {
  if (!allowed(S.F)) {
    S.fail("an attribute of the function forbids it");
    return {};
  }
  PixelLoop X(S.F, S.L);
  if (X.understand())
    return X.P.Text;
  S.fail(X.Why);
  return {};
}

bool lowerPixel(LoopSite &S, const PixelKernelEntry &K) {
  if (!allowed(S.F))
    return S.fail("an attribute of the function forbids it");
  if (!S.Features.has(Feat_AVX2))
    return S.fail("the function is not compiled for AVX2");
  // The kernel is a function of the System V convention in a section of ELF.
  const Triple &TT = S.F.getParent()->getTargetTriple();
  if (!TT.isX86_64() || TT.isX32() || !TT.isOSBinFormatELF() || TT.isOSWindows())
    return S.fail("not a target with ELF and the System V convention of x86-64");
  if (LoopGuard::isLowered(S.L))
    return S.fail("this loop has been lowered already");
  if (K.Formula.empty() || K.Asm.empty() || K.Min < int64_t(kTurns))
    return S.fail("not a complete kernel");
  std::string Why;
  const std::optional<uint64_t> Needs = featuresOf(K.Asm, Why);
  if (!Needs)
    return S.fail(Why);
  if (!S.Features.has(*Needs))
    return S.fail("the function is not compiled for all instructions of the kernel");
  PixelLoop X(S.F, S.L);
  if (!X.understand())
    return S.fail(X.Why);
  if (X.P.Text != K.Formula)
    return S.fail("the formula of the loop is not the one of the kernel");
  // The arbiter may ask for more turns than the kernel was measured with.
  const int64_t Least = S.Entry && S.Entry->Kind == "vec_pixel" ? std::max(K.Min, S.Entry->min()) : K.Min;
  if (Least > kMostLeast)
    return S.fail("a kernel for more turns than there are");
  return X.lower(K, Least) || S.fail(X.Why);
}

void surveyPixel(Module &M, StringRef OutPath) {
  std::optional<FunctionFingerprint> FP;
  for (Function &F : M)
    look(F, FP, HookOptimizerEarly, OutPath);
}

void surveyPixelFunction(Function &F, StringRef OutPath) {
  std::optional<FunctionFingerprint> FP;
  look(F, FP, HookVectorizerStart, OutPath);
}

} // namespace evis::vec
