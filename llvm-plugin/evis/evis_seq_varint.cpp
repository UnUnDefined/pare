// evis_seq_varint.cpp - Engine B, kind seq_varint_decode: streams of numbers whose bytes say themselves whether another one follows.
//
// THE SHAPE. One turn of the loop reads bytes b0, b1, .. until one has its highest bit clear, puts their low 7 bits together, the first byte lowest, and
// either stores the number (32 or 64 bits) in the next place of an array or adds or xors it to a sum. Two forms arrive here: a loop over bytes inside a
// loop over numbers, and one loop with the bytes written out one after the other. Nothing is matched by name or by pattern. `Walk` executes
// one turn for a number of 1, 2, 3 and 4 bytes. The continuation bits are fixed, the 7 bits of each byte are a symbol, and all that the turn does has to come out
// as this sum. A decoder that masks, one that subtracts 128 later on, one that tests the sign and one that compares with 128 look the same then.
//
// THE REWRITE is that of evis_seq_lower.cpp: the loop stays as it is, and in front of it goes a test and a fast forward. The test asks whether 16 bytes
// and enough numbers are left. The kernel then does as many turns as it can and the loop goes on from there. It stops in front of a number of five or more bytes,
// so whatever the loop does with those, with an overflow or with an end in the middle of a number is done by the loop.
//
// WHAT MAY BE READ. That 16 bytes are left by the loop's own counters does not mean that they can be read: the counter may be wrong and the loop may
// leave for another reason before it gets there, and some loops have no counter for their input at all. The kernel reads 16 bytes only if they are in the page of
// the byte that the loop reads next. Else it does one number byte by byte, and reads each byte only after the one before said that it follows.
//
// WHAT IS WRITTEN. Exactly the numbers that were decoded: a loop that stops behind them has not touched the place after them either.
//
// The machine code of the kernels, tables included, is proved for all 256 masks by tools/pare_opt_x86/varint_proofs.py. It reads the text from this file, and
// a plan entry has the SHA-256 of the text that was proved. `wanted` is the only place where the number of bits per byte is written down.
#include "evis_seq.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/ConstantRange.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"

#include <array>

#ifdef __SANITIZE_ADDRESS__ // see evis_seq_lower.cpp
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

using namespace llvm;

namespace evis::seq {

namespace detail {
json::Array surveyVarint(Function &F);
bool lowerVarint(LoopSite &S);
void emitVarintKernels(Module &M);
} // namespace detail

namespace {

constexpr unsigned MostBytes = 4;  // of a number that the kernels decode
constexpr unsigned Window = 8;     // bytes whose continuation bits select an entry of the table
constexpr unsigned LoadBytes = 16; // read at once
constexpr unsigned Lanes = 4;      // numbers per entry

// -- the kernels ------------------------------------------------------------------------------------------------------

// VARINT_LUT[m]: bit i of m is the highest bit of byte i. How many whole numbers of up to four bytes stand in the first eight bytes, how many bytes they
// have, and where each byte goes: number i into lane i, 0x80 (a zero) where a number has no byte.
struct LutEntry {
  uint8_t Consumed = 0, Count = 0;
  std::array<uint8_t, 16> Shuffle;
};

// `Twice` is the layout for stores. The upper two lanes have the last two numbers again, so that one store of two lanes at the first place and one that ends
// at the last place write two, three or four numbers and nothing else. For sums the lanes without a number are zero.
LutEntry lutEntry(unsigned M, bool Twice) {
  LutEntry E;
  E.Shuffle.fill(0x80);
  std::array<std::pair<unsigned, unsigned>, Lanes> Number{}; // first byte, bytes
  unsigned N = 0, At = 0;
  while (N < Lanes) {
    unsigned End = At;
    while (End < Window && (M >> End & 1))
      ++End;
    if (End >= Window || End - At >= MostBytes)
      break;
    Number[N++] = {At, End - At + 1};
    At = End + 1;
  }
  E.Consumed = uint8_t(At), E.Count = uint8_t(N);
  for (unsigned Lane = 0; Lane < Lanes; ++Lane) {
    const unsigned I = Twice && N >= 2 && Lane >= 2 ? N + Lane - Lanes : Lane;
    for (unsigned T = 0; I < N && T < Number[I].second; ++T)
      E.Shuffle[4 * Lane + T] = uint8_t(Number[I].first + T);
  }
  return E;
}

// rdi: the input. rsi: the place of the next number, or the sum. rdx: bytes at which a number may begin, rcx: numbers, both before the loop could leave.
// Returns rax: bytes, rdx: numbers, rcx: the sum. Keeps every other general register but r11, as preserve_most wants it.
// Nothing is padded by the assembler, which takes other instructions for that on other processors: the bytes that were proved are those in the program.
// Where the next number begins depends on the table, and the table on where this one begins: some 18 cycles for an entry. If all 16 bytes are numbers of one, two,
// three or four bytes, the branch says how far to go, and the processor does not wait. Without that, streams of equal numbers would be slower than before.
// r9: shuffles, r10: bytes and numbers of an entry. xmm4 to xmm7: the 7 bits of each byte of a lane.
constexpr const char kVarint[] = R"ASM(
.Lentry:
    push rcx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    lea r9, [rip + .Lshuffles]
    lea r10, [rip + .Lcounts]
    vpbroadcastd xmm4, dword ptr [rip + .Lfields]
    vpbroadcastd xmm5, dword ptr [rip + .Lfields + 4]
    vpbroadcastd xmm6, dword ptr [rip + .Lfields + 8]
    vpbroadcastd xmm7, dword ptr [rip + .Lfields + 12]
    .byte 15,31,68,0,0
@BEGIN@
.Lnext:
    cmp rdx, 16
    jb .Ldone
    cmp rcx, 4
    jb .Ldone
    mov eax, edi
    and eax, 4095
    cmp eax, 4080
    ja .Ledge
.Lload:
    vmovdqu xmm0, xmmword ptr [rdi]
    vpmovmskb r11d, xmm0
    test r11d, r11d
    je .Lsingles
.Lmixed:
    cmp r11d, 21845
    je .Ltwos
    cmp r11d, 46811
    je .Lthrees
    cmp r11d, 30583
    je .Lfours
    movzx r11d, r11b
    movzx eax, byte ptr [r10 + 2*r11]
    movzx r8d, byte ptr [r10 + 2*r11 + 1]
    shl r11d, 4
    test r8d, r8d
    je .Ldone
.Lshuffle:
    vpshufb xmm0, xmm0, xmmword ptr [r9 + r11]
    vpand xmm1, xmm0, xmm4
    vpand xmm2, xmm0, xmm5
    vpand xmm3, xmm0, xmm6
    vpand xmm0, xmm0, xmm7
    vpsrld xmm2, xmm2, 1
    vpsrld xmm3, xmm3, 2
    vpsrld xmm0, xmm0, 3
    vpor xmm1, xmm1, xmm2
    vpor xmm0, xmm0, xmm3
    vpor xmm1, xmm1, xmm0
    add rdi, rax
    sub rdx, rax
    sub rcx, r8
@WRITE@
    jmp .Lnext
.Ltwos:
    mov eax, 8
    mov r8d, 4
    mov r11d, 1360
    jmp .Lshuffle
.Lthrees:
    mov eax, 12
    mov r8d, 4
    mov r11d, 4096
    jmp .Lshuffle
.Lfours:
    mov eax, 16
    mov r8d, 4
    mov r11d, 4112
    jmp .Lshuffle
.Lsingles:
    cmp rcx, 16
    jb .Lmixed
@SINGLES@
    add rdi, 16
    sub rdx, 16
    sub rcx, 16
    jmp .Lnext
.Ledge:
    movzx eax, byte ptr [rdi]
    mov r8d, 1
    test eax, 128
    je .Lput
    movzx r11d, byte ptr [rdi + 1]
    and eax, 127
    shl r11d, 7
    or eax, r11d
    mov r8d, 2
    test r11d, 16384
    je .Lput
    movzx r11d, byte ptr [rdi + 2]
    and eax, 16383
    shl r11d, 14
    or eax, r11d
    mov r8d, 3
    test r11d, 2097152
    je .Lput
    movzx r11d, byte ptr [rdi + 3]
    and eax, 2097151
    shl r11d, 21
    or eax, r11d
    mov r8d, 4
    test r11d, 268435456
    jne .Ldone
.Lput:
@PUT@
    add rdi, r8
    sub rdx, r8
    sub rcx, 1
    jmp .Lnext
.Ldone:
@END@
    vzeroupper
    pop r10
    pop r9
    pop r8
    mov rax, rdi
    pop rdi
    sub rax, rdi
    pop rsi
    pop rdx
    sub rdx, rcx
@RETURN@
    ret
)ASM";

// What is done with the numbers. Lanes are 32 bits wide, since a number of four bytes has 28.
struct Sink {
  const char *Name, *Begin, *Write, *Singles, *Put, *End, *Return;
};
constexpr Sink kSinks[] = {
    {"decode_u32", R"ASM()ASM", R"ASM(
    cmp r8d, 1
    je .Lone
    vmovq qword ptr [rsi], xmm1
    vpextrq qword ptr [rsi + 4*r8 - 8], xmm1, 1
    lea rsi, [rsi + 4*r8]
    jmp .Lnext
.Lone:
    vmovd dword ptr [rsi], xmm1
    add rsi, 4)ASM",
     R"ASM(
    vpmovzxbd ymm1, xmm0
    vpsrldq xmm0, xmm0, 8
    vpmovzxbd ymm2, xmm0
    vmovdqu ymmword ptr [rsi], ymm1
    vmovdqu ymmword ptr [rsi + 32], ymm2
    add rsi, 64)ASM",
     R"ASM(
    mov dword ptr [rsi], eax
    add rsi, 4)ASM",
     R"ASM()ASM",
     R"ASM(
    add rcx, rdx)ASM"},
    {"decode_u64", R"ASM()ASM", R"ASM(
    vpmovzxdq ymm1, xmm1
    cmp r8d, 1
    je .Lone
    vmovdqu xmmword ptr [rsi], xmm1
    vextracti128 xmmword ptr [rsi + 8*r8 - 16], ymm1, 1
    lea rsi, [rsi + 8*r8]
    jmp .Lnext
.Lone:
    vmovq qword ptr [rsi], xmm1
    add rsi, 8)ASM",
     R"ASM(
    vpmovzxbq ymm1, xmm0
    vpsrldq xmm2, xmm0, 4
    vpmovzxbq ymm2, xmm2
    vpsrldq xmm3, xmm0, 8
    vpmovzxbq ymm3, xmm3
    vpsrldq xmm0, xmm0, 12
    vpmovzxbq ymm0, xmm0
    vmovdqu ymmword ptr [rsi], ymm1
    vmovdqu ymmword ptr [rsi + 32], ymm2
    vmovdqu ymmword ptr [rsi + 64], ymm3
    vmovdqu ymmword ptr [rsi + 96], ymm0
    sub rsi, -128)ASM",
     R"ASM(
    mov qword ptr [rsi], rax
    add rsi, 8)ASM",
     R"ASM()ASM",
     R"ASM(
    add rcx, rdx)ASM"},
    {"sum_add", R"ASM(
    vpxor xmm8, xmm8, xmm8
    vpxor xmm9, xmm9, xmm9)ASM",
     R"ASM(
    vpmovzxdq ymm1, xmm1
    vpaddq ymm8, ymm8, ymm1)ASM",
     R"ASM(
    vpsadbw xmm1, xmm0, xmm9
    vpaddq ymm8, ymm8, ymm1)ASM",
     R"ASM(
    add rsi, rax)ASM",
     R"ASM(
    vextracti128 xmm1, ymm8, 1
    vpaddq xmm1, xmm1, xmm8
    vpsrldq xmm2, xmm1, 8
    vpaddq xmm1, xmm1, xmm2
    vmovq r11, xmm1
    add r11, rsi)ASM",
     R"ASM(
    mov rcx, r11)ASM"},
    {"sum_xor", R"ASM(
    vpxor xmm8, xmm8, xmm8)ASM",
     R"ASM(
    vpxor xmm8, xmm8, xmm1)ASM",
     R"ASM(
    vpsrldq xmm1, xmm0, 8
    vpxor xmm0, xmm0, xmm1
    vpmovzxbd ymm0, xmm0
    vextracti128 xmm1, ymm0, 1
    vpxor xmm0, xmm0, xmm1
    vpxor xmm8, xmm8, xmm0)ASM",
     R"ASM(
    xor rsi, rax)ASM",
     R"ASM(
    vpsrldq xmm1, xmm8, 8
    vpxor xmm1, xmm1, xmm8
    vpsrldq xmm2, xmm1, 4
    vpxor xmm1, xmm1, xmm2
    vmovd r11d, xmm1
    xor r11, rsi)ASM",
     R"ASM(
    mov rcx, r11)ASM"},
};

bool stores(const Sink &K) { return StringRef(K.Name).starts_with("decode_"); }

std::string kernelText(const Sink &K) {
  std::string Text = kVarint;
  const std::pair<StringRef, StringRef> Parts[] = {{"@BEGIN@", K.Begin}, {"@WRITE@", K.Write}, {"@SINGLES@", K.Singles}, {"@PUT@", K.Put}, {"@END@", K.End}, {"@RETURN@", K.Return}};
  for (auto [Mark, With] : Parts)
    Text.replace(Text.find(Mark.str()), Mark.size(), With.trim('\n').str());
  std::string Shuffles, Counts;
  auto Row = [&](function_ref<unsigned(unsigned)> Place) {
    for (unsigned I = 0; I < 16; ++I)
      Shuffles += (I ? "," : "    .byte ") + std::to_string(Place(I));
    Shuffles += "\n";
  };
  for (unsigned M = 0; M < 256; ++M) {
    const LutEntry E = lutEntry(M, stores(K));
    Row([&](unsigned I) { return E.Shuffle[I]; });
    Counts += "    .byte " + std::to_string(E.Consumed) + "," + std::to_string(E.Count) + "\n";
  }
  for (unsigned Size : {3u, 4u}) // .Lthrees and .Lfours: four numbers of this size. Those of two bytes are in the table
    Row([&](unsigned I) { return I % 4 < Size ? I / 4 * Size + I % 4 : 0x80; });
  return Text + "    .p2align 4, 204\n.Lshuffles:\n" + Shuffles + ".Lcounts:\n" + Counts + ".Lfields:\n    .long 127,32512,8323072,2130706432\n";
}

// One text per sink and process
const std::string &kernelTextOf(const Sink &K) {
  static const std::array<std::string, std::size(kSinks)> All = [] {
    std::array<std::string, std::size(kSinks)> R;
    for (size_t I = 0; I < R.size(); ++I)
      R[I] = kernelText(kSinks[I]);
    return R;
  }();
  return All[size_t(&K - kSinks)];
}

// {i64 bytes, i64 numbers[, i64 sum]} (ptr in, ptr out or i64 sum, i64 bytes left, i64 numbers left)
Function *kernel(Module &M, const Sink &K) {
  const std::string &Text = kernelTextOf(K);
  LLVMContext &X = M.getContext();
  Type *I64 = Type::getInt64Ty(X), *Ptr = PointerType::getUnqual(X);
  const bool Stores = stores(K);
  Type *Back = Stores ? StructType::get(I64, I64) : StructType::get(I64, I64, I64);
  Function *F = emitAsmKernelFunction(M, std::string("evis_seq_varint_") + K.Name + "_" + sha256Hex(Text).substr(0, 16), Text, FunctionType::get(Back, {Ptr, Stores ? Ptr : I64, I64, I64}, false));
  F->setCallingConv(CallingConv::PreserveMost);
  F->addFnAttr(OutlinedAttr);
  F->setOnlyAccessesArgMemory();
  F->addParamAttr(0, Attribute::ReadOnly);
  if (Stores)
    F->addParamAttr(1, Attribute::WriteOnly);
  else
    F->setOnlyReadsMemory();
  return F;
}

// -- one turn for a number of K bytes ---------------------------------------------------------------------------------------

using Fields = std::array<std::unique_ptr<Argument>, MostBytes>; // the low 7 bits of byte t, as symbols of no function

// A form over the fields, or `Toggled`: a header phi xor such a form, or the bit P(L, R).
struct Val {
  enum { Unknown, Linear, Compare, Toggled } Kind = Unknown;
  Lin L{APInt(1, 0)}, R{APInt(1, 0)};
  CmpInst::Predicate P = CmpInst::ICMP_EQ;
  PHINode *With = nullptr;

  static Val linear(Lin L) {
    Val V;
    V.Kind = Linear;
    V.L = std::move(L);
    return V;
  }
  static Val constant(APInt C) { return linear(Lin(std::move(C))); }
  bool isConst() const { return Kind == Linear && L.isConst(); }
  bool isTrue() const { return isConst() && !L.C.isZero(); }
};

struct Walk {
  std::string Why;
  SmallVector<Exit, 8> Exits; // tests that did not leave, in the order of the program
  std::optional<Lin> At;      // of the first byte
  LoadInst *First = nullptr;
  StoreInst *Store = nullptr;
  std::optional<Lin> To, Stored;
  SmallVector<std::pair<PHINode *, Val>, 8> Next;

  Walk(const Loop &L, unsigned K, const Fields &X, const DataLayout &DL) : L(L), K(K), X(X), DL(DL) {
    if (run() && Read != (1u << K) - 1)
      fail("it does not read all bytes of a number");
  }

private:
  struct Extreme {
    Lin A, B;
    bool Max;
  };
  const Loop &L;
  const unsigned K;
  const Fields &X;
  const DataLayout &DL;
  unsigned Read = 0; // one bit per byte
  DenseMap<const Value *, Val> Known;
  std::map<const Value *, Extreme> Extremes; // umin and umax of numbers that are not known yet
  SmallVector<Exit, 8> Facts;

  bool fail(const Twine &T) {
    if (Why.empty())
      Why = T.str();
    return false;
  }

  // -- fields

  bool isField(const Value *V) const {
    return any_of(X, [&](auto &F) { return F.get() == V; });
  }
  bool onlyFields(const Lin &A) const {
    return all_of(A.T, [&](auto &T) { return isField(T.first); });
  }
  // The largest value, if the sum of the largest parts has room in the width. The smallest one is C.
  std::optional<APInt> top(const Lin &A) const {
    if (!onlyFields(A))
      return std::nullopt;
    const unsigned W = A.width(), Wide = 2 * W + 16;
    APInt Sum = A.C.zext(Wide);
    for (auto &[V, C] : A.T)
      Sum += C.zext(Wide) * 127;
    return Sum.getActiveBits() <= W ? std::optional<APInt>(Sum.trunc(W)) : std::nullopt;
  }
  // The bits that one field can set
  static std::optional<APInt> columns(const APInt &C) {
    const unsigned W = C.getBitWidth();
    if (!C.isPowerOf2())
      return std::nullopt;
    return APInt::getBitsSet(W, C.logBase2(), std::min(W, C.logBase2() + 7));
  }
  // The bits that are not known, if every part of the sum has bits of its own. Then the sum is the bits side by side.
  std::optional<APInt> open(const Lin &A) const {
    APInt Taken = A.C, All(A.width(), 0);
    for (auto &[V, C] : A.T) {
      auto M = isField(V) ? columns(C) : std::nullopt;
      if (!M || Taken.intersects(*M))
        return std::nullopt;
      Taken |= *M, All |= *M;
    }
    return All;
  }

  // -- values

  Val get(const Value *V) const {
    const unsigned W = widthOf(V->getType());
    if (!W)
      return {};
    if (auto *C = dyn_cast<ConstantInt>(V))
      return Val::constant(C->getValue());
    if (isa<ConstantPointerNull>(V))
      return Val::constant(APInt(64, 0));
    if (isa<Constant>(V) && !isa<GlobalVariable>(V)) // undef and poison are among them
      return {};
    if (auto *I = dyn_cast<Instruction>(V); I && L.contains(I) && !(isa<PHINode>(I) && I->getParent() == L.getHeader()))
      return Known.lookup(V);
    return Val::linear(Lin::of(const_cast<Value *>(V), W));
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
    Val A = get(I.getOperand(0)), B = get(I.getOperand(1));
    if (A.Kind != Val::Linear || B.Kind != Val::Linear)
      return {};
    const CmpInst::Predicate P = I.getPredicate();
    auto Truth = [](bool Yes) { return Val::constant(APInt(1, Yes)); };
    if (auto HiA = top(A.L), HiB = top(B.L); HiA && HiB) {
      ConstantRange RA = ConstantRange::getNonEmpty(A.L.C, *HiA + 1), RB = ConstantRange::getNonEmpty(B.L.C, *HiB + 1);
      if (RA.icmp(P, RB))
        return Truth(true);
      if (RA.icmp(CmpInst::getInversePredicate(P), RB))
        return Truth(false);
    }
    Lin D = A.L.minus(B.L);
    if (D.isConst() && ICmpInst::isEquality(P))
      return Truth(D.C.isZero() == (P == CmpInst::ICMP_EQ));
    Val R;
    R.Kind = Val::Compare;
    R.P = P, R.L = A.L, R.R = B.L;
    return R;
  }

  Val gep(const GEPOperator &G) const {
    Val Base = get(G.getPointerOperand());
    if (Base.Kind != Val::Linear)
      return {};
    SmallMapVector<Value *, APInt, 4> Var;
    APInt Off(64, 0);
    if (!G.collectOffset(DL, 64, Var, Off))
      return {};
    Lin R = Base.L;
    R.C += Off;
    for (auto &[V, Scale] : Var) {
      Val Y = get(V);
      if (Y.Kind != Val::Linear || (Y.L.width() != 64 && !Y.isConst()))
        return {};
      R.add(Y.L.width() == 64 ? Y.L : Lin(Y.L.C.sextOrTrunc(64)), Scale);
    }
    return Val::linear(R);
  }

  Val masked(const Lin &A, const APInt &M) const {
    if (!open(A))
      return {};
    Lin R(A.C & M);
    for (auto &[V, C] : A.T) {
      const APInt Mine = *columns(C);
      if ((Mine & M) == Mine)
        R.add(V, C);
      else if (Mine.intersects(M))
        return {};
    }
    return Val::linear(R);
  }

  // or: a bit that is set on both sides stays set. xor: it goes away. Where a bit is not known, the other side has to have none.
  Val together(const Lin &A, const Lin &B, bool Xor) const {
    auto OA = open(A), OB = open(B);
    if (!OA || !OB || OA->intersects(*OB | B.C) || OB->intersects(A.C))
      return {};
    Lin R(Xor ? A.C ^ B.C : A.C | B.C);
    for (const Lin *S : {&A, &B})
      for (auto &[V, C] : S->T)
        R.add(V, C);
    return Val::linear(R);
  }

  Val shiftedDown(const Lin &A, unsigned N) const {
    if (!open(A))
      return {};
    Lin R(A.C.lshr(N));
    for (auto &[V, C] : A.T) {
      const unsigned From = C.logBase2();
      if (From + 7 <= N && From + 7 <= A.width())
        continue;
      if (From < N || From + 7 > A.width())
        return {};
      R.add(V, C.lshr(N));
    }
    return Val::linear(R);
  }

  Val extended(const Lin &A, unsigned W, bool Signed) const {
    auto Hi = top(A);
    if (!Hi || (Signed && A.C.isNegative() != Hi->isNegative()))
      return {};
    Lin R(Signed ? A.C.sext(W) : A.C.zext(W));
    for (auto &[V, C] : A.T)
      R.add(V, C.zext(W));
    return Val::linear(R);
  }

  Val eval(const Instruction &I) {
    const unsigned W = widthOf(I.getType());
    if (!W)
      return {};
    if (auto *G = dyn_cast<GEPOperator>(&I))
      return gep(*G);
    if (auto *C = dyn_cast<ICmpInst>(&I))
      return compare(*C);
    auto Op = [&](unsigned N) { return get(I.getOperand(N)); };
    SmallVector<Constant *, 3> Ops; // nothing but constants: LLVM's own folder. Poison is not a constant
    for (const Value *V : I.operands()) {
      if (auto *C = dyn_cast<Function>(V)) {
        Ops.push_back(const_cast<Function *>(C));
        continue;
      }
      Val Y = get(V);
      if (!Y.isConst() || !V->getType()->isIntegerTy())
        break;
      Ops.push_back(ConstantInt::get(V->getContext(), Y.L.C));
    }
    if (Ops.size() == I.getNumOperands()) {
      auto *C = dyn_cast_or_null<ConstantInt>(ConstantFoldInstOperands(const_cast<Instruction *>(&I), Ops, DL));
      return C ? Val::constant(C->getValue()) : Val();
    }
    const APInt One(W, 1);
    switch (I.getOpcode()) {
    case Instruction::Add:
    case Instruction::Sub: {
      Val A = Op(0), B = Op(1);
      if (A.Kind != Val::Linear || B.Kind != Val::Linear)
        return {};
      A.L.add(B.L, I.getOpcode() == Instruction::Sub ? APInt::getAllOnes(W) : One);
      return A;
    }
    case Instruction::Mul:
    case Instruction::Shl: {
      Val A = Op(0), B = Op(1);
      const bool Shift = I.getOpcode() == Instruction::Shl;
      if (!Shift && A.isConst())
        std::swap(A, B);
      if (A.Kind != Val::Linear || !B.isConst() || (Shift && B.L.C.uge(W)))
        return {};
      Lin R(APInt(W, 0));
      R.add(A.L, Shift ? One.shl(B.L.C) : B.L.C);
      return Val::linear(R);
    }
    case Instruction::LShr: {
      Val A = Op(0), B = Op(1);
      return A.Kind == Val::Linear && B.isConst() && B.L.C.ult(W) ? shiftedDown(A.L, unsigned(B.L.C.getZExtValue())) : Val();
    }
    case Instruction::And: {
      Val A = Op(0), B = Op(1);
      if (A.isConst())
        std::swap(A, B);
      if (!B.isConst())
        return {};
      if (B.L.C.isAllOnes())
        return A;
      if (B.L.C.isZero())
        return B;
      return A.Kind == Val::Linear ? masked(A.L, B.L.C) : Val();
    }
    case Instruction::Or: {
      Val A = Op(0), B = Op(1);
      if (A.isConst())
        std::swap(A, B);
      if (B.isConst() && B.L.C.isZero())
        return A;
      if (B.isConst() && B.L.C.isAllOnes())
        return B;
      if (A.Kind != Val::Linear || B.Kind != Val::Linear)
        return {};
      if (cast<PossiblyDisjointInst>(I).isDisjoint()) {
        A.L.add(B.L, One);
        return A;
      }
      return together(A.L, B.L, /*Xor=*/false);
    }
    case Instruction::Xor: {
      Val A = Op(0), B = Op(1);
      if (A.isConst())
        std::swap(A, B);
      if (B.isConst() && B.L.C.isZero())
        return A;
      if (W == 1)
        return B.isConst() ? inverted(A) : Val();
      if (B.Kind == Val::Toggled || (B.Kind == Val::Linear && !onlyFields(B.L)))
        std::swap(A, B);
      if (B.Kind != Val::Linear || !onlyFields(B.L))
        return {};
      if (A.Kind == Val::Linear && !onlyFields(A.L)) { // a value of the turn before, and nothing else
        auto *P = A.L.T.size() == 1 && A.L.T[0].second.isOne() && A.L.C.isZero() ? dyn_cast<PHINode>(A.L.T[0].first) : nullptr;
        if (!P || P->getParent() != L.getHeader())
          return {};
        A.Kind = Val::Toggled, A.With = P, A.L = Lin(APInt(W, 0));
      }
      if (A.Kind != Val::Linear && A.Kind != Val::Toggled)
        return {};
      Val Both = together(A.L, B.L, /*Xor=*/true);
      if (Both.Kind == Val::Unknown)
        return {};
      A.L = Both.L;
      return A;
    }
    case Instruction::Trunc: {
      Val A = Op(0);
      return A.Kind == Val::Linear ? Val::linear(A.L.trunc(W)) : Val();
    }
    case Instruction::ZExt:
    case Instruction::SExt: {
      Val A = Op(0);
      return A.Kind == Val::Linear ? extended(A.L, W, I.getOpcode() == Instruction::SExt) : Val();
    }
    case Instruction::PtrToInt: {
      Val A = Op(0);
      return A.Kind == Val::Linear && W == 64 ? A : Val();
    }
    case Instruction::Select: {
      Val C = Op(0), A = Op(1), B = Op(2);
      if (C.isConst())
        return C.isTrue() ? A : B;
      return A.Kind == Val::Linear && B.Kind == Val::Linear && A.L == B.L ? A : Val();
    }
    case Instruction::Freeze: { // the kernel reads each byte once, and what it finds is one of the values that the program may see
      Val A = Op(0);
      return A.Kind == Val::Linear && onlyFields(A.L) ? A : Val();
    }
    case Instruction::Call:
      if (auto *E = dyn_cast<IntrinsicInst>(&I); E && (E->getIntrinsicID() == Intrinsic::umin || E->getIntrinsicID() == Intrinsic::umax)) {
        Val A = Op(0), B = Op(1);
        if (A.Kind != Val::Linear || B.Kind != Val::Linear)
          return {};
        Extremes.insert_or_assign(&I, Extreme{A.L, B.L, E->getIntrinsicID() == Intrinsic::umax});
        return Val::linear(Lin::of(const_cast<Instruction *>(&I), W));
      }
      return {};
    default:
      return {};
    }
  }

  // -- tests

  bool notAbove(const Lin &A, const Lin &B) const { // A <= B, unsigned, on this path
    return any_of(Facts, [&](const Exit &F) {
      if (F.P == CmpInst::ICMP_ULT || F.P == CmpInst::ICMP_ULE || F.P == CmpInst::ICMP_EQ)
        if (F.A == A && F.B == B)
          return true;
      return (F.P == CmpInst::ICMP_UGT || F.P == CmpInst::ICMP_UGE || F.P == CmpInst::ICMP_EQ) && F.A == B && F.B == A;
    });
  }
  // With every umin and umax that the tests so far have decided
  Lin settled(Lin A) const {
    for (unsigned Round = 0; Round < 4; ++Round) {
      auto *It = find_if(A.T, [&](auto &T) {
        auto E = Extremes.find(T.first);
        return E != Extremes.end() && (notAbove(E->second.A, E->second.B) || notAbove(E->second.B, E->second.A));
      });
      if (It == A.T.end())
        break;
      const auto [V, C] = *It;
      const Extreme &E = Extremes.find(V)->second;
      A.add(V, -C);
      A.add(notAbove(E.A, E.B) == E.Max ? E.B : E.A, C);
    }
    return A;
  }

  // c == umin(X, C) says c == X if C is larger than c, and so do c >= and c >. Loops that take at most C bytes ask like this. `bound` of varint_proofs.py has it too
  Exit unclamped(Exit E) const {
    auto Clamp = [&](const Lin &A) -> const Extreme * {
      if (A.T.size() != 1 || !A.T[0].second.isOne() || !A.C.isZero())
        return nullptr;
      auto It = Extremes.find(A.T[0].first);
      return It != Extremes.end() && !It->second.Max ? &It->second : nullptr;
    };
    if (E.P == CmpInst::ICMP_EQ && !E.A.isConst() && !E.B.isConst() && E.A.width() == E.B.width()) { // the same on both sides
      const Lin D = E.A.minus(E.B), N = E.B.minus(E.A);
      for (const Lin *Y : {&D, &N})
        if (Lin Rest = *Y; Rest.T.size() == 1 && Rest.T[0].second.isOne()) {
          const APInt C = -Rest.C;
          Rest.C = APInt(C.getBitWidth(), 0);
          if (Clamp(Rest))
            E.A = Lin(C), E.B = Rest;
        }
    }
    if (E.B.isConst())
      std::swap(E.A, E.B), E.P = CmpInst::getSwappedPredicate(E.P);
    const Extreme *M = E.A.isConst() ? Clamp(E.B) : nullptr;
    if (!M || (E.P != CmpInst::ICMP_EQ && E.P != CmpInst::ICMP_UGE && E.P != CmpInst::ICMP_UGT))
      return E;
    if (M->B.isConst() && M->B.C.ugt(E.A.C))
      E.B = M->A;
    else if (M->A.isConst() && M->A.C.ugt(E.A.C))
      E.B = M->B;
    return E;
  }

  static bool harmless(const CallInst &C) {
    if (auto *I = dyn_cast<IntrinsicInst>(&C))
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
    return false;
  }

  bool load(LoadInst &I) {
    if (!I.isSimple() || !I.getType()->isIntegerTy(8) || I.getPointerAddressSpace())
      return fail("a load that is not of one byte");
    Val A = get(I.getPointerOperand());
    if (A.Kind != Val::Linear || !LinearEmitter::isAddress(A.L))
      return fail("an address that is not linear");
    if (!At)
      At = A.L, First = &I;
    const Lin D = A.L.minus(*At);
    if (!D.isConst() || D.C.uge(K))
      return fail("it reads something besides the bytes of the number");
    const unsigned T = unsigned(D.C.getZExtValue());
    if (T && !(Read >> (T - 1) & 1))
      return fail("the bytes are not read one after the other");
    Read |= 1u << T;
    Lin V(APInt(8, T + 1 < K ? 128 : 0));
    V.add(X[T].get(), APInt(8, 1));
    Known[&I] = Val::linear(V);
    return true;
  }

  bool store(StoreInst &I) {
    if (Store || !I.isSimple() || I.getPointerAddressSpace())
      return fail("a store besides the one of the number");
    Val A = get(I.getPointerOperand()), V = get(I.getValueOperand());
    if (A.Kind != Val::Linear || !LinearEmitter::isAddress(A.L))
      return fail("an address that is not linear");
    if (V.Kind != Val::Linear)
      return fail("a store of something that is not understood");
    if (!I.getValueOperand()->getType()->isIntegerTy())
      return fail("a store of a pointer"); // the kernel stores numbers, and those belong to no object
    Store = &I, To = A.L, Stored = V.L;
    return true;
  }

  // The loop goes on if this is `Stays`. LLVM likes to make one branch of two tests: each of them is an exit of its own
  bool test(const Value *C, bool Stays, unsigned Deep = 0) {
    const Val V = get(C);
    if (V.isConst())
      return V.isTrue() == Stays;
    if (V.Kind == Val::Compare) {
      const Exit E = unclamped({Stays ? CmpInst::getInversePredicate(V.P) : V.P, settled(V.L), settled(V.R)});
      Exits.push_back(E);
      Facts.push_back(Exit{CmpInst::getInversePredicate(E.P), E.A, E.B});
      return true;
    }
    auto *I = dyn_cast<Instruction>(C);
    if (!I || Deep == 8 || !L.contains(I))
      return false;
    const Value *A = nullptr, *B = nullptr;
    if (auto *Y = dyn_cast<SelectInst>(I)) { // a && b, a || b, where b may be poison if a decides
      const auto *K = dyn_cast<ConstantInt>(Stays ? Y->getFalseValue() : Y->getTrueValue());
      if (K && K->isOne() != Stays)
        A = Y->getCondition(), B = Stays ? Y->getTrueValue() : Y->getFalseValue();
    } else if (I->getOpcode() == (Stays ? Instruction::And : Instruction::Or)) {
      A = I->getOperand(0), B = I->getOperand(1);
    }
    return A && test(A, Stays, Deep + 1) && test(B, Stays, Deep + 1);
  }

  BasicBlock *after(BasicBlock &B) {
    Instruction *T = B.getTerminator();
    if (auto *U = dyn_cast<UncondBrInst>(T))
      return U->getSuccessor(0);
    if (auto *C = dyn_cast<CondBrInst>(T)) {
      Val V = get(C->getCondition());
      BasicBlock *Yes = C->getSuccessor(0), *No = C->getSuccessor(1);
      if (V.isConst())
        return V.isTrue() ? Yes : No;
      if (L.contains(Yes) == L.contains(No)) {
        fail("a counter, or the number itself, decides between two ways through the loop");
        return nullptr;
      }
      const bool Leaves = L.contains(No); // when the condition is true
      if (!test(C->getCondition(), !Leaves)) {
        fail("a branch on something that is not understood");
        return nullptr;
      }
      return Leaves ? No : Yes;
    }
    if (auto *S = dyn_cast<SwitchInst>(T))
      if (Val V = get(S->getCondition()); V.isConst())
        return S->findCaseValue(ConstantInt::get(S->getContext(), V.L.C))->getCaseSuccessor();
    fail("the way through the loop is not understood");
    return nullptr;
  }

  bool run() {
    BasicBlock *H = L.getHeader(), *B = H, *From = nullptr;
    for (unsigned Blocks = 0;; ++Blocks) {
      if (Blocks == 256)
        return fail("a turn does not end");
      if (B != H) { // all at once: one may be the value of another one
        SmallVector<std::pair<PHINode *, Val>, 8> New;
        for (PHINode &P : B->phis())
          New.push_back({&P, get(P.getIncomingValueForBlock(From))});
        for (auto &[P, V] : New)
          Known[P] = V;
      }
      for (Instruction &I : make_range(B->getFirstNonPHIIt(), B->getTerminator()->getIterator())) {
        if (auto *Y = dyn_cast<LoadInst>(&I)) {
          if (!load(*Y))
            return false;
          continue;
        }
        if (auto *Y = dyn_cast<StoreInst>(&I)) {
          if (!store(*Y))
            return false;
          continue;
        }
        if (auto *C = dyn_cast<CallInst>(&I); C ? !harmless(*C) : I.mayReadOrWriteMemory() || I.mayThrow() || !I.willReturn())
          return fail("an instruction with side effects");
        if (!I.getType()->isVoidTy())
          Known[&I] = eval(I);
      }
      BasicBlock *To = after(*B);
      if (!To)
        return false;
      if (!L.contains(To))
        return fail("a number of " + Twine(K) + " bytes leaves the loop");
      From = B;
      if (To == H)
        break;
      B = To;
    }
    for (PHINode &P : H->phis())
      Next.push_back({&P, get(P.getIncomingValueForBlock(From))});
    return true;
  }
};

// -- the loop ---------------------------------------------------------------------------------------------------------

// The value of a number of K bytes
Lin wanted(unsigned K, unsigned W, const Fields &X) {
  Lin R(APInt(W, 0));
  for (unsigned T = 0; T < K; ++T)
    R.add(X[T].get(), APInt::getOneBitSet(W, 7 * T));
  return R;
}

// Tests on the input. A number that begins j bytes further on, with j < max(max(High - Low, 0) - Over, 0), does not leave by any of them: `bound` of
// varint_proofs.py proves it for every form that `take` lets in. One value for all tests, since a decoder has one in front of each byte.
struct Limit {
  Lin High, Low;
  uint64_t Over = 0;
  static constexpr uint64_t Most = 64;

  // By how much A is larger than B, if that is a small constant
  static std::optional<uint64_t> above(const Lin &A, const Lin &B) {
    if (A.width() != B.width())
      return std::nullopt;
    const Lin D = A.minus(B);
    return D.isConst() && D.C.ule(Most) ? std::optional<uint64_t>(D.C.getZExtValue()) : std::nullopt;
  }
  bool merge(const Limit &O) {
    std::optional<uint64_t> H, G, X, Y;
    if (!(H = above(High, O.High)) && !(G = above(O.High, High)))
      return false;
    if (!(X = above(O.Low, Low)) && !(Y = above(Low, O.Low)))
      return false;
    const uint64_t Now = std::max(Over + G.value_or(0) + Y.value_or(0), H.value_or(0) + X.value_or(0));
    if (Now >> 20)
      return false;
    Over = Now;
    if (G)
      High = O.High;
    if (Y)
      Low = O.Low;
    return true;
  }
};

struct Stream {
  std::optional<Lin> At, To;
  LoadInst *Load = nullptr;
  const Sink *Into = nullptr;
  PHINode *Sum = nullptr;
  unsigned Width = 0;
  Steps PerByte, PerNumber;
  SmallVector<PHINode *, 4> Cursors;
  SmallVector<Limit, 2> Bytes;
  Counted Numbers;
  bool Near = false; // it does read numbers of one and two bytes, whatever becomes of them
  std::string Why;

  bool fail(const Twine &T) {
    if (Why.empty())
      Why = T.str();
    return false;
  }

  bool find(const Loop &L, const DataLayout &DL) {
    if (!L.getLoopLatch())
      return fail("more than one way back to the header");
    Fields X;
    for (auto &F : X)
      F = std::make_unique<Argument>(Type::getInt64Ty(L.getHeader()->getContext()));
    std::vector<std::unique_ptr<Walk>> Ways; // of K - 1
    for (unsigned K = 1; K <= MostBytes; ++K) {
      Ways.push_back(std::make_unique<Walk>(L, K, X, DL));
      const Walk &T = *Ways.back();
      if (!T.Why.empty())
        return fail("a number of " + Twine(K) + " bytes: " + T.Why);
      if (!(*T.At == *Ways[0]->At) || T.First != Ways[0]->First || T.Store != Ways[0]->Store)
        return fail("numbers of different lengths are treated differently");
      Near |= K == 2;
    }
    At = Ways[0]->At, Load = Ways[0]->First;
    return phis(Ways, X) && sink(Ways, X, L) && tests(Ways, L);
  }

private:
  bool phis(ArrayRef<std::unique_ptr<Walk>> Ways, const Fields &X) {
    for (size_t I = 0; I < Ways[0]->Next.size(); ++I) {
      PHINode *P = Ways[0]->Next[I].first;
      const unsigned W = widthOf(P->getType());
      if (!W)
        return fail("a value of a type that is not known here");
      SmallVector<APInt, MostBytes> By;
      bool Adds = W == 32 || W == 64, Toggles = Adds;
      for (unsigned K = 1; K <= MostBytes; ++K) {
        const Val &V = Ways[K - 1]->Next[I].second;
        const Lin Mine = wanted(K, W, X);
        Toggles &= V.Kind == Val::Toggled && V.With == P && V.L == Mine;
        if (V.Kind != Val::Linear) {
          Adds = false;
          continue;
        }
        const Lin D = V.L.minus(Lin::of(P, W));
        Adds &= D == Mine;
        if (D.isConst())
          By.push_back(D.C);
      }
      if (Adds || Toggles) {
        if (Sum || P->getType()->isPointerTy())
          return fail("more than one sum");
        Sum = P, Width = W;
        Into = &kSinks[Adds ? 2 : 3];
        continue;
      }
      if (By.size() != MostBytes)
        return fail("a value that is neither a counter, nor a place in the input, nor a sum of the numbers");
      if (all_of(By, [&](const APInt &Y) { return Y == By[0]; })) {
        PerNumber.set(P, By[0]);
        if (By[0].isZero())
          PerByte.set(P, By[0]);
        continue;
      }
      for (unsigned K = 1; K <= MostBytes; ++K)
        if (By[K - 1] != By[0] * K)
          return fail("a value that does not move with the bytes");
      PerByte.set(P, By[0]);
      Cursors.push_back(P);
    }
    return true;
  }

  bool sink(ArrayRef<std::unique_ptr<Walk>> Ways, const Fields &X, const Loop &L) {
    if (auto By = stepOf(*At, PerByte, L); !By || !By->isOne())
      return fail("the next number does not begin behind the last byte");
    const Walk &One = *Ways[0];
    if (!One.Store)
      return Sum || fail("nothing is done with the numbers");
    if (Sum)
      return fail("the numbers are stored and summed up");
    Width = One.Stored->width();
    if (Width != 32 && Width != 64)
      return fail("numbers of neither 32 nor 64 bits are stored");
    for (unsigned K = 1; K <= MostBytes; ++K)
      if (!(*Ways[K - 1]->To == *One.To) || !(*Ways[K - 1]->Stored == wanted(K, Width, X)))
        return fail("something else than the number is stored");
    if (auto By = stepOf(*One.To, PerNumber, L); !By || *By != Width / 8)
      return fail("the numbers are not stored one after the other");
    To = One.To;
    Into = &kSinks[Width == 32 ? 0 : 1];
    return true;
  }

  // A test that moves with the input leaves when Low + j reaches High, or later.
  bool take(Exit E, const APInt &DA, const APInt &DB) {
    if ((DA.getBitWidth() != 32 && DA.getBitWidth() != 64) || (!(DA + DB).isOne() && !(DA + DB).isAllOnes()))
      return fail("a test that does not move byte by byte");
    if (!DA.isZero() && !DB.isZero())
      return fail("a test of two places in the input");
    if (!DB.isZero()) {
      std::swap(E.A, E.B);
      E.P = CmpInst::getSwappedPredicate(E.P);
    }
    const bool Rises = (DA + DB).isOne(); // E.A does
    const bool Fits = E.P == CmpInst::ICMP_EQ || (Rises ? E.P == CmpInst::ICMP_UGT || E.P == CmpInst::ICMP_UGE : E.P == CmpInst::ICMP_ULT || E.P == CmpInst::ICMP_ULE);
    if (!Fits)
      return fail("a test whose turn cannot be computed");
    Limit New = Rises ? Limit{E.B, E.A} : Limit{E.A, E.B};
    if (none_of(Bytes, [&](Limit &Old) { return Old.merge(New); }))
      Bytes.push_back(std::move(New));
    return true;
  }

  bool tests(ArrayRef<std::unique_ptr<Walk>> Ways, const Loop &L) {
    for (auto &T : Ways)
      for (const Exit &E : T->Exits) {
        auto DA = stepOf(E.A, PerByte, L), DB = stepOf(E.B, PerByte, L);
        if (DA && DB && !(DA->isZero() && DB->isZero())) {
          if (!take(E, *DA, *DB))
            return false;
        } else if (!Numbers.add({E}, PerNumber, L))
          return fail(Numbers.Why);
      }
    return !Bytes.empty() || !Numbers.Bounds.empty() || fail("nothing but data ends the loop");
  }
};

// The object that an address points into
Value *baseOf(const Lin &A) {
  for (auto &[V, C] : A.T)
    if (V->getType()->isPointerTy())
      return V;
  return nullptr;
}

} // namespace

namespace detail {

// {"header", "form": "nested" or "unrolled", "load": "block:n", "sink", "width"} for every loop that `lowerVarint` would take, and {"header", "form", "why"} for one that
// reads such numbers and is not taken
json::Array surveyVarint(Function &F) {
  json::Array Out;
  if (F.isDeclaration())
    return Out;
  DominatorTree DT(F);
  LoopInfo LI(DT);
  for (Loop *L : LI.getLoopsInPreorder()) {
    Stream S;
    if (!isStandardLoopEntry(*L))
      continue;
    const char *Form = L->isInnermost() ? "unrolled" : "nested";
    if (!S.find(*L, F.getDataLayout())) {
      if (S.Near)
        Out.push_back(json::Object{{"header", int64_t(std::distance(F.begin(), L->getHeader()->getIterator()))}, {"form", Form}, {"why", S.Why}});
      continue;
    }
    BasicBlock *Home = S.Load->getParent(), *H = L->getHeader();
    auto Number = [&](BasicBlock *B) { return int64_t(std::distance(F.begin(), B->getIterator())); };
    int64_t Nth = 0;
    for (auto I = Home->begin(); &*I != S.Load; ++I)
      Nth += isa<LoadInst>(*I);
    Out.push_back(json::Object{{"header", Number(H)},
                               {"form", Form},
                               {"load", std::to_string(Number(Home)) + ":" + std::to_string(Nth)},
                               {"sink", S.Into->Name},
                               {"width", int64_t(S.Width)}});
  }
  return Out;
}

bool lowerVarint(LoopSite &S) {
  Function &F = S.F;
  if (!S.Features.has(Feat_AVX2))
    return S.fail("the function is not compiled for AVX2");
  if (!F.getParent()->getTargetTriple().isOSBinFormatELF())
    return S.fail("the kernels are for ELF files");
  if (F.hasOptSize())
    return S.fail("the table is too large for a function that is to be small");
  Stream T;
  if (!T.find(S.L, S.DL))
    return S.fail(T.Why);
  if (S.Loads.size() != 1 || S.Loads[0] != T.Load)
    return S.fail("the first byte is not read where the plan says");
  if (S.Entry->paramStr("sink") != T.Into->Name || S.Entry->paramInt("width") != T.Width)
    return S.fail("the plan is about another use of the numbers");
  if (S.Entry->paramStr("kernel") != sha256Hex(kernelTextOf(*T.Into)))
    return S.fail("the kernel is not the one that was proved");

  bool Apart = !T.To;
  if (T.To && S.AA) {
    Value *A = baseOf(*T.At), *B = baseOf(*T.To);
    Apart = A && B && S.AA->isNoAlias(MemoryLocation::getBeforeOrAfter(A), MemoryLocation::getBeforeOrAfter(B));
  }

  // From here on the function changes.
  LLVMContext &X = F.getContext();
  LoopGuard::markLoweredLoop(S.L);
  LoopGuard::PreheaderFork P(S.L, /*EveryTurn=*/false);
  IRBuilder<> B(P.Test->getTerminator());
  B.SetCurrentDebugLocation(T.Load->getDebugLoc());
  LinearEmitter M{B, P.At};
  Type *I64 = B.getInt64Ty();
  auto Less = [&](Value *Y, Value *Z) { return B.CreateBinaryIntrinsic(Intrinsic::umin, Y, Z); };
  // What the first turn would not look at may be undef or poison, and here it is looked at in front of the loop. After the freeze it is some number. If that lets the
  // kernel begin, the loop either branches on it or uses it as an address in the turn of the first number that the kernel takes, or the kernel takes none.
  //
  // Short inputs pay for these tests and for nothing else. They only save the call: the kernel asks the same of the limits that it is given.
  Value *Numbers = B.CreateFreeze(T.Numbers.emit(M)), *Ok = B.CreateICmpUGE(Numbers, B.getInt64(std::max<int64_t>(S.Entry->min(), Lanes)));
  SmallVector<Value *, 2> Left;
  for (const Limit &Y : T.Bytes) {
    Value *High = B.CreateFreeze(M.integer(Y.High));
    Left.push_back(Y.Low.isConst() && Y.Low.C.isZero() ? High : B.CreateBinaryIntrinsic(Intrinsic::usub_sat, High, B.CreateFreeze(M.integer(Y.Low))));
    Ok = B.CreateAnd(Ok, B.CreateICmpUGE(Left.back(), ConstantInt::get(High->getType(), Y.Over + LoadBytes)));
  }

  BasicBlock *Fast = BasicBlock::Create(X, "evis.varint", &F, P.Rest);
  B.SetInsertPoint(Fast);
  Value *Bytes = nullptr;
  for (auto [Y, V] : zip_equal(T.Bytes, Left)) {
    V = B.CreateZExt(Y.Over ? B.CreateBinaryIntrinsic(Intrinsic::usub_sat, V, ConstantInt::get(V->getType(), Y.Over)) : V, I64);
    Bytes = Bytes ? Less(Bytes, V) : V;
  }
  if (!Bytes)
    Bytes = B.getInt64(INT64_MAX);
  Value *In = M.pointer(*T.At), *Out = T.To ? M.pointer(*T.To) : nullptr;
  if (!Apart) {
    // Every number has a byte at least and four at most, and 16 bytes are read only where 16 are left. The clamp keeps the sizes from wrapping, and the kernel
    // does not go further than that. If input and output are too close, it is told that there is no place, and takes nothing.
    Numbers = Less(Less(Numbers, Bytes), B.getInt64(int64_t(1) << 56));
    Value *Reach = Less(Bytes, B.CreateAdd(B.CreateShl(Numbers, 2), B.getInt64(LoadBytes)));
    Value *Far = B.CreateFreeze(emitApart(B, In, Reach, Out, B.CreateMul(Numbers, B.getInt64(T.Width / 8))));
    Numbers = B.CreateSelect(Far, Numbers, B.getInt64(0));
  }
  Function *K = kernel(*F.getParent(), *T.Into);
  Value *Second = Out ? Out : B.CreateZExt(M.value(T.Sum), I64);
  CallInst *C = B.CreateCall(K, {In, Second, Bytes, Numbers});
  C->setCallingConv(K->getCallingConv());
  C->setDoesNotThrow();
  Value *Gone = B.CreateExtractValue(C, 0), *Done = B.CreateExtractValue(C, 1);
  DenseMap<PHINode *, Value *> States;
  for (PHINode *Y : T.Cursors) {
    const APInt By = *T.PerByte.find(Y);
    Value *Here = M.value(Y); // the frozen one, from which the kernel began
    const bool Ptr = Y->getType()->isPointerTy();
    Value *Way = B.CreateZExtOrTrunc(Gone, Ptr ? I64 : Y->getType());
    if (By.isAllOnes())
      Way = B.CreateNeg(Way);
    else if (!By.isOne())
      Way = B.CreateMul(Way, ConstantInt::get(X, By));
    States[Y] = Ptr ? B.CreateGEP(B.getInt8Ty(), Here, Way) : B.CreateAdd(Here, Way);
  }
  if (T.Sum)
    States[T.Sum] = B.CreateTrunc(B.CreateExtractValue(C, 2), T.Sum->getType());
  P.close(Ok, Fast, Fast, Done, T.PerNumber, States);
  return true;
}

void emitVarintKernels(Module &M) {
  for (const Sink &K : kSinks)
    kernel(M, K);
}

} // namespace detail
} // namespace evis::seq
