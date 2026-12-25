// evis_vec_symbolic.cpp - Engine A, "vec_lanes" and "vec_copy": loops whose turns do not depend on each other, several turns at once.
//
// This is pare_x86_ext.cpp as of Batch 2 Track 2, with the interface of evis_vec.h.
//
// THE REWRITE. No loop is ever replaced. In front of a loop goes a test and a fast loop that performs the first K turns, W at a
// time. Then the untouched loop goes on: its phis and the memory it keeps its state in are exactly what they are after K turns.
// Every way out, every odd turn and every short or unusual input stays with the original code.
//
// WHICH LOOPS. `Walker` executes one turn on symbols and gives every value a formula in the turn number, what was there before
// the loop, and the data that the turn reads. Conditions on the way become guards. No crate, name or constant is looked for.
// That covers, with one mechanism: clamped colour and pixel transforms, table lookups of bytes (vpshufb), codecs that move bit
// fields, and lane-wise floating point. Iterators that keep their state in stack memory and panics behind a test are no obstacle;
// these are what stops LLVM's own vectorizer. Plain copies that may overlap (LZ77) get a kernel in assembly.
//
// WAYS THAT DATA CHOOSES. Where data decides between two ways that meet again within the turn, both are executed and every value
// behind them is a `select` (vpblendvb). Nothing may happen that the program would not do: there is no form for a division but by a constant, a
// place that only one way writes ends it, and so does a byte that only one way reads, unless every turn reads it anyway. Tables
// are read whole, so an index on the way not taken does no harm. Flags such as nsw are never taken over.
//
// WHY IT MAY BE BELIEVED. A plan entry is a hint: the turn is derived again here and must hash to the turn that was proved. The
// planner proves with two solvers that this turn is what the contract of layer 1 says about the loop, and that the machine code
// of a block does W of these turns. Anything unexpected leaves the function alone.
//
// TWO STEPS. `prepareLanes` understands a loop, `lowerLanes` rewrites it. A function with several loops is prepared as a whole first, since a
// rewrite changes what stands in front of the next loop. In between nothing points to a Loop, a DominatorTree or an AAResults.
//
// FIELDS OF RECORDS. A turn may write some bytes of a record and leave the others alone. `classifyAccess` says how a stream is reached. What
// lies between the bytes of a turn belongs to somebody else: it is never written, not even with what was there, and it is only read
// in frames of up to 16 bytes, where it shares a page with bytes on both sides. Everything else is gathered and stored number by number.
//
// SEVERAL LOOPS. In a function with more than one loop the block becomes a function of its own (`lower`, "evis.vec_lanes"). Then the others keep
// their registers and their place in the cache, and the caller has only the tests and a call.
//
// CALLS. A turn may call a small function: evis_vec_callee_inline.cpp goes through it, with the walker of this file. The text of the turn then has the
// fingerprint of that function ("callees").
//
// EXTENSION POINT for Wave F: `Walker::reduction` finds sums and the like. The survey writes them down ("reductions"). No loop is lowered because
// of them yet, and the text of a turn, which is what gets hashed, does not have them. Nor does it have "access", how each stream is reached.
#include "evis_digests.h"
#include "evis_vec_ir.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/Analysis/Loads.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/Analysis/VectorUtils.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsX86.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Scalar/LoopPassManager.h"
#include "llvm/Transforms/Scalar/LoopRotation.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include "llvm/Transforms/Utils/ValueMapper.h"
#include "llvm/Transforms/Vectorize/LoopVectorize.h"

#include <functional>

using namespace llvm;

namespace evis::detail {
struct CalleeFingerprint;
struct CalleeFingerprintDeleter {
  void operator()(CalleeFingerprint *P) const;
};
std::unique_ptr<CalleeFingerprint, CalleeFingerprintDeleter> makeCalleeFingerprint(const llvm::Module &M);
const std::string &calleeFingerprintOwn(CalleeFingerprint &FP, const llvm::Function &F);
} // namespace evis::detail

namespace evis::vec {

using namespace ir;
using detail::BitopKind;
using detail::emitBitopsOp;
using detail::surveyBitopsOp;

// for i in 0 .. rdx: rdi[i] = rdi[i - rsi], one byte after the other, for every distance rsi >= 1. The text is the one that
// tools/pare_x86_codec_opt/lz77_synth.py makes; tools/pare_opt_x86_ext/proofs.py compares the two and proves it for all lengths.
// Python finds the text by the words in front of it and behind it, so those have to stay as they are.
static const char kCopy[] = R"pare(
    test    rdx, rdx
    jz      .Lret
    test    rsi, rsi
    jz      .Lret
    mov     rax, rdi
    sub     rax, rsi
    cmp     rdx, 16
    jb      .Lsmall
    cmp     rsi, 32
    jae     .Lfar
    cmp     rsi, 16
    jae     .Lmid
    cmp     rdx, 64
    jb      .Lnear16
    cmp     rsi, 8
    je      .Lp8
    ja      .Lp9
    cmp     rsi, 4
    je      .Lp4
    ja      .Lp5
    cmp     rsi, 2
    je      .Lp2
    ja      .Lp3
    vpbroadcastb ymm0, byte ptr [rax]
    jmp     .Lpow2
.Lp2:
    vpbroadcastw ymm0, word ptr [rax]
    jmp     .Lpow2
.Lp4:
    vpbroadcastd ymm0, dword ptr [rax]
    jmp     .Lpow2
.Lp8:
    vpbroadcastq ymm0, qword ptr [rax]
.Lpow2:
    mov     ecx, 32
    jmp     .Lrun32
.Lp3:
    movzx   ecx, word ptr [rax]
    movzx   r8d, word ptr [rdi - 2]
    shl     r8d, 16
    or      ecx, r8d
    vmovd   xmm0, ecx
    jmp     .Lshuf32
.Lp5:
    vmovd   xmm0, dword ptr [rax]
    vmovd   xmm1, dword ptr [rdi - 4]
    vpunpckldq xmm0, xmm0, xmm1
    jmp     .Lshuf32
.Lp9:
    vmovq   xmm0, qword ptr [rax]
    vmovq   xmm1, qword ptr [rdi - 8]
    vpunpcklqdq xmm0, xmm0, xmm1
.Lshuf32:
    lea     r8, [rip + .Ltab]
    mov     r9, rsi
    shl     r9, 5
    vinserti128 ymm0, ymm0, xmm0, 1
    vpshufb ymm0, ymm0, ymmword ptr [r8 + r9]
    movzx   ecx, byte ptr [r8 + rsi + 1024]
    jmp     .Lrun32
.Lmid:
    cmp     rdx, 32
    jb      .Lpair
    vmovdqu xmm0, xmmword ptr [rax]
    vmovdqu xmm1, xmmword ptr [rdi - 16]
    lea     r8, [rip + .Ltab]
    mov     r9, rsi
    shl     r9, 5
    vpshufb xmm2, xmm1, xmmword ptr [r8 + r9]
    vpshufb xmm3, xmm0, xmmword ptr [r8 + r9 + 16]
    vpor    xmm2, xmm2, xmm3
    vinserti128 ymm0, ymm0, xmm2, 1
    mov     rcx, rsi
.Lrun32:
    lea     r10, [rdx - 32]
    xor     r11d, r11d
.Lloop32:
    vmovdqu ymmword ptr [rdi + r11], ymm0
    add     r11, rcx
    cmp     r11, r10
    jbe     .Lloop32
    mov     rax, r10
    sub     rax, rcx
    vmovdqu ymm1, ymmword ptr [rdi + rax]
    vmovdqu ymmword ptr [rdi + r10], ymm1
    vzeroupper
    ret
.Lfar:
    cmp     rdx, 32
    jb      .Lpair
    lea     r10, [rdx - 32]
    xor     ecx, ecx
.Lfloop:
    vmovdqu ymm0, ymmword ptr [rax + rcx]
    vmovdqu ymmword ptr [rdi + rcx], ymm0
    add     rcx, 32
    cmp     rcx, r10
    jb      .Lfloop
    vmovdqu ymm0, ymmword ptr [rax + r10]
    vmovdqu ymmword ptr [rdi + r10], ymm0
    vzeroupper
    ret
.Lpair:
    vmovdqu xmm0, xmmword ptr [rax]
    vmovdqu xmmword ptr [rdi], xmm0
    vmovdqu xmm1, xmmword ptr [rax + rdx - 16]
    vmovdqu xmmword ptr [rdi + rdx - 16], xmm1
    ret
.Lnear16:
    cmp     rsi, 8
    jae     .Ln8
    cmp     rsi, 4
    jae     .Ln4
    cmp     rsi, 2
    jae     .Ln2
    movzx   ecx, byte ptr [rax]
    vmovd  xmm0, ecx
    jmp     .Lshuf16
.Ln2:
    movzx   ecx, word ptr [rax]
    movzx   r8d, word ptr [rdi - 2]
    shl     r8d, 16
    or      ecx, r8d
    vmovd  xmm0, ecx
    jmp     .Lshuf16
.Ln4:
    vmovd  xmm0, dword ptr [rax]
    vmovd  xmm1, dword ptr [rdi - 4]
    vpunpckldq xmm0, xmm0, xmm1
    jmp     .Lshuf16
.Ln8:
    vmovq  xmm0, qword ptr [rax]
    vmovq  xmm1, qword ptr [rdi - 8]
    vpunpcklqdq xmm0, xmm0, xmm1
.Lshuf16:
    lea     r8, [rip + .Ltab]
    mov     r9, rsi
    shl     r9, 5
    vpshufb xmm0, xmm0, xmmword ptr [r8 + r9]
    movzx   ecx, byte ptr [r8 + rsi + 1040]
    lea     r10, [rdx - 16]
    xor     r11d, r11d
.Lloop16:
    vmovdqu xmmword ptr [rdi + r11], xmm0
    add     r11, rcx
    cmp     r11, r10
    jbe     .Lloop16
    mov     r9, r10
    mov     ecx, 15
    cmp     r9, rcx
    cmova   r9, rcx
    shl     rsi, 4
    add     rsi, r9
    movzx   ecx, byte ptr [r8 + rsi + 1056]
    mov     rax, r10
    sub     rax, rcx
    vmovdqu xmm1, xmmword ptr [rdi + rax]
    vmovdqu xmmword ptr [rdi + r10], xmm1
    ret
.Lsmall:
    movzx   ecx, byte ptr [rax]
    mov     byte ptr [rdi], cl
    inc     rax
    inc     rdi
    dec     rdx
    jnz     .Lsmall
.Lret:
    ret
    .p2align 5
.Ltab:
    .byte 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
    .byte 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
    .byte 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
    .byte 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
    .byte 0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1
    .byte 0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1
    .byte 0,1,3,0,1,3,0,1,3,0,1,3,0,1,3,0
    .byte 1,3,0,1,3,0,1,3,0,1,3,0,1,3,0,1
    .byte 0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3
    .byte 0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3
    .byte 0,1,2,3,7,0,1,2,3,7,0,1,2,3,7,0
    .byte 1,2,3,7,0,1,2,3,7,0,1,2,3,7,0,1
    .byte 0,1,2,3,6,7,0,1,2,3,6,7,0,1,2,3
    .byte 6,7,0,1,2,3,6,7,0,1,2,3,6,7,0,1
    .byte 0,1,2,3,5,6,7,0,1,2,3,5,6,7,0,1
    .byte 2,3,5,6,7,0,1,2,3,5,6,7,0,1,2,3
    .byte 0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7
    .byte 0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7
    .byte 0,1,2,3,4,5,6,7,15,0,1,2,3,4,5,6
    .byte 7,15,0,1,2,3,4,5,6,7,15,0,1,2,3,4
    .byte 0,1,2,3,4,5,6,7,14,15,0,1,2,3,4,5
    .byte 6,7,14,15,0,1,2,3,4,5,6,7,14,15,0,1
    .byte 0,1,2,3,4,5,6,7,13,14,15,0,1,2,3,4
    .byte 5,6,7,13,14,15,0,1,2,3,4,5,6,7,13,14
    .byte 0,1,2,3,4,5,6,7,12,13,14,15,0,1,2,3
    .byte 4,5,6,7,12,13,14,15,0,1,2,3,4,5,6,7
    .byte 0,1,2,3,4,5,6,7,11,12,13,14,15,0,1,2
    .byte 3,4,5,6,7,11,12,13,14,15,0,1,2,3,4,5
    .byte 0,1,2,3,4,5,6,7,10,11,12,13,14,15,0,1
    .byte 2,3,4,5,6,7,10,11,12,13,14,15,0,1,2,3
    .byte 0,1,2,3,4,5,6,7,9,10,11,12,13,14,15,0
    .byte 1,2,3,4,5,6,7,9,10,11,12,13,14,15,0,1
    .byte 128,128,128,128,128,128,128,128,128,128,128,128,128,128,128,128
    .byte 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    .byte 15,128,128,128,128,128,128,128,128,128,128,128,128,128,128,128
    .byte 128,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14
    .byte 14,15,128,128,128,128,128,128,128,128,128,128,128,128,128,128
    .byte 128,128,0,1,2,3,4,5,6,7,8,9,10,11,12,13
    .byte 13,14,15,128,128,128,128,128,128,128,128,128,128,128,128,128
    .byte 128,128,128,0,1,2,3,4,5,6,7,8,9,10,11,12
    .byte 12,13,14,15,128,128,128,128,128,128,128,128,128,128,128,128
    .byte 128,128,128,128,0,1,2,3,4,5,6,7,8,9,10,11
    .byte 11,12,13,14,15,128,128,128,128,128,128,128,128,128,128,128
    .byte 128,128,128,128,128,0,1,2,3,4,5,6,7,8,9,10
    .byte 10,11,12,13,14,15,128,128,128,128,128,128,128,128,128,128
    .byte 128,128,128,128,128,128,0,1,2,3,4,5,6,7,8,9
    .byte 9,10,11,12,13,14,15,128,128,128,128,128,128,128,128,128
    .byte 128,128,128,128,128,128,128,0,1,2,3,4,5,6,7,8
    .byte 8,9,10,11,12,13,14,15,128,128,128,128,128,128,128,128
    .byte 128,128,128,128,128,128,128,128,0,1,2,3,4,5,6,7
    .byte 7,8,9,10,11,12,13,14,15,128,128,128,128,128,128,128
    .byte 128,128,128,128,128,128,128,128,128,0,1,2,3,4,5,6
    .byte 6,7,8,9,10,11,12,13,14,15,128,128,128,128,128,128
    .byte 128,128,128,128,128,128,128,128,128,128,0,1,2,3,4,5
    .byte 5,6,7,8,9,10,11,12,13,14,15,128,128,128,128,128
    .byte 128,128,128,128,128,128,128,128,128,128,128,0,1,2,3,4
    .byte 4,5,6,7,8,9,10,11,12,13,14,15,128,128,128,128
    .byte 128,128,128,128,128,128,128,128,128,128,128,128,0,1,2,3
    .byte 3,4,5,6,7,8,9,10,11,12,13,14,15,128,128,128
    .byte 128,128,128,128,128,128,128,128,128,128,128,128,128,0,1,2
    .byte 2,3,4,5,6,7,8,9,10,11,12,13,14,15,128,128
    .byte 128,128,128,128,128,128,128,128,128,128,128,128,128,128,0,1
    .byte 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,128
    .byte 128,128,128,128,128,128,128,128,128,128,128,128,128,128,128,0
    .byte 0,32,32,30,32,30,30,28,32,27,30,22,24,26,28,30
    .byte 0,16,16,15,16,15,12,14,16,9,10,11,12,13,14,15
    .byte 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
    .byte 1,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    .byte 2,2,2,4,4,6,6,8,8,10,10,12,12,14,14,16
    .byte 3,3,3,3,6,6,6,9,9,9,12,12,12,15,15,15
    .byte 4,4,4,4,4,8,8,8,8,12,12,12,12,16,16,16
    .byte 5,5,5,5,5,5,10,10,10,10,10,15,15,15,15,15
    .byte 6,6,6,6,6,6,6,12,12,12,12,12,12,18,18,18
    .byte 7,7,7,7,7,7,7,7,14,14,14,14,14,14,14,21
    .byte 8,8,8,8,8,8,8,8,8,16,16,16,16,16,16,16
    .byte 9,9,9,9,9,9,9,9,9,9,18,18,18,18,18,18
    .byte 10,10,10,10,10,10,10,10,10,10,10,20,20,20,20,20
    .byte 11,11,11,11,11,11,11,11,11,11,11,11,22,22,22,22
    .byte 12,12,12,12,12,12,12,12,12,12,12,12,12,24,24,24
    .byte 13,13,13,13,13,13,13,13,13,13,13,13,13,13,26,26
    .byte 14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,28
    .byte 15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15
)pare";

namespace detail {

// An address that the program writes down as a number: null, or what Rust gives a slice without elements, `inttoptr (i64 8 to ptr)`, also with a constant
// distance to it. The contract has a number there as well. Nothing for globals: only the linker knows where they are, and to ask what their address is as a
// number would leave a new use of them in the module. Nothing for other address spaces either, where a pointer may be no number or have fewer bits.
std::optional<APInt> constantAddress(const Value *V, const DataLayout &DL) {
  auto Flat = [&](const Value *X) {
    auto *P = dyn_cast<PointerType>(X->getType());
    return P && !P->getAddressSpace() && DL.getPointerSizeInBits(0) == 64 && DL.getIndexSizeInBits(0) == 64 && !DL.isNonIntegralAddressSpace(0);
  };
  if (!isa<Constant>(V) || !Flat(V))
    return std::nullopt;
  APInt Off(64, 0);
  auto *Base = dyn_cast<Constant>(V->stripAndAccumulateConstantOffsets(DL, Off, /*AllowNonInbounds=*/true));
  if (!Base || !Flat(Base))
    return std::nullopt;
  if (isa<ConstantPointerNull>(Base))
    return Off;
  auto *E = dyn_cast<ConstantExpr>(Base);
  if (!E || E->getOpcode() != Instruction::IntToPtr || !isa<ConstantInt>(E->getOperand(0)))
    return std::nullopt;
  auto *Is = dyn_cast_or_null<ConstantInt>(ConstantFoldCastOperand(Instruction::PtrToInt, const_cast<Constant *>(Base), DL.getIntPtrType(Base->getType()), DL));
  return Is && Is->getBitWidth() == 64 ? std::optional(Is->getValue() + Off) : std::nullopt;
}

} // namespace detail

namespace {

// -- one turn, executed -------------------------------------------------------------------------------------------

// A phi of the loop, or some bytes at a fixed address that a turn reads before it writes them.
struct Slot {
  PHINode *P = nullptr;
  N At = nullptr; // address
  unsigned Bytes = 0;
  N Symbol = nullptr, First = nullptr; // before it is explained; its value in front of the loop
  N Form = nullptr;                    // at the beginning of turn t
  N Now = nullptr;                     // at the end of turn t
  enum { Unknown, Same, Counts, Last, Reduce } Is = Unknown; // Reduce: see `Walker::reduction`
};

struct Cell {
  N Root;
  int64_t Off;
  unsigned Bytes;
  N Val;
  bool Written;
};

struct Write { // to memory that moves with the turn, one byte
  N At, Val;
  N Base; // the address without its constant part
  int64_t Off;
  N Word; // the number that it is byte `Byte` of
  unsigned Byte;
};

// What a turn has done to memory so far. Where data chooses between two ways, each of them goes on from a copy.
struct Doings {
  SmallVector<Cell, 32> Cells;
  SmallPtrSet<N, 4> Dead;    // stack slots whose content is undefined now
  SmallVector<Cell, 8> Gone; // what such slots held within the turn
  SmallVector<Write, 16> Writes;
};

struct Walker : Doings {
  Terms &T;
  Function &F;
  Loop &L;
  const DataLayout &DL;
  std::string Why;

  SmallVector<Slot, 16> Slots;
  DenseMap<Value *, N> Env;
  SmallVector<Guard, 16> Guards;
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
  DenseMap<N, std::pair<unsigned, unsigned>> Fetched; // fixed address -> how many guards came before the turn first read it, and bytes
  unsigned Executed = 0, Work = 0; // instructions of this turn, and of all that were tried
  bool Undecided = false; // failed only because of the way that was taken
  SmallVector<ReductionSlot, 2> Reductions; // if these are all that is left to explain

  // Where a turn may go on in two ways: the instruction and how often it was met -> the way.
  SmallVector<std::pair<std::pair<const Instruction *, unsigned>, unsigned>, 8> Ways;
  DenseMap<const Instruction *, unsigned> Met;

  // The functions that this turn goes through in place of calls. What they promise, `nsw` or an `assume`, does not show in a formula, but the proof was made with
  // it. So their target-blind fingerprints are a part of the turn (P19a: target-cpu/target-features do not alter semantic promises).
  SmallSetVector<const Function *, 2> Callees;
  std::unique_ptr<evis::detail::CalleeFingerprint, evis::detail::CalleeFingerprintDeleter> Prints;
  std::string printOf(const Function &H) {
    if (!Prints)
      Prints = evis::detail::makeCalleeFingerprint(*F.getParent());
    return evis::detail::calleeFingerprintOwn(*Prints, H);
  }

  Walker(Terms &T, Function &F, Loop &L) : T(T), F(F), L(L), DL(F.getDataLayout()) {
    for (PHINode &P : L.getHeader()->phis()) {
      Slot S;
      S.P = &P;
      Slots.push_back(S);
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
  unsigned bits(Type *Ty) {
    if (Ty->isPointerTy())
      return Ty->getPointerAddressSpace() ? 0 : 64;
    if (Ty->isIntegerTy())
      return Ty->getIntegerBitWidth() <= 64 ? Ty->getIntegerBitWidth() : 0;
    return Ty->isFloatTy() ? 32 : Ty->isDoubleTy() ? 64 : 0;
  }

  // A value from outside of the loop.
  N outer(Value *V) {
    unsigned W = bits(V->getType());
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
      return T.add(T.make(Op::Sym, 64, {}, {}, Base), T.num(Off.sextOrTrunc(64)));
    }
    return T.make(Op::Sym, W, {}, {}, V);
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
    if (auto It = Known.find(X); It != Known.end())
      return KnownMemo[X] = T.bit(It->second);
    if (auto It = Here.find(X); It != Here.end())
      return KnownMemo[X] = T.bit(It->second);
    N R = X;
    if (X->K == Op::Not)
      R = T.notOf(known(X->A[0]));
    else if (X->K == Op::And || X->K == Op::Or || X->K == Op::Xor)
      R = T.both(X->K, known(X->A[0]), known(X->A[1]));
    return KnownMemo[X] = R;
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
    Guards.push_back({Guard::Fact, X, Is});
    return true;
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
    bool Is = way(I) ? !First : First;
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
        Guard G{Signed ? Guard::Signed : Guard::Unsigned, X, true};
        if (none_of(Guards, [&](const Guard &H) { return H.Kind == G.Kind && H.X == X; }))
          Guards.push_back(G);
        N Base = Signed ? T.sext(M->first, W) : T.zext(M->first, W);
        return T.add(Base, T.times(T.turn(W), M->second.sext(W)));
      }
    return Signed ? T.sext(X, W) : T.zext(X, W);
  }

  // -- memory

  // A number that somebody stored at this address before the loop. A guess: the program compares.
  std::optional<APInt> guess(N Root, int64_t Off, unsigned Bytes) {
    std::optional<APInt> R;
    if (Root->K != Op::Sym || !Root->V || !Root->V->getType()->isPointerTy())
      return R;
    for (Instruction &I : instructions(F)) {
      auto *S = dyn_cast<StoreInst>(&I);
      if (!S || L.contains(S) || DL.getTypeStoreSize(S->getValueOperand()->getType()) != TypeSize::getFixed(Bytes))
        continue;
      if (S->getPointerOperand()->getType() != Root->V->getType())
        continue;
      APInt O(DL.getIndexTypeSizeInBits(S->getPointerOperand()->getType()), 0);
      if (S->getPointerOperand()->stripAndAccumulateConstantOffsets(DL, O, true) != Root->V || O.getSignificantBits() > 64 || O.getSExtValue() != Off)
        continue;
      auto *C = dyn_cast<ConstantInt>(S->getValueOperand());
      if (!C || C->getBitWidth() != 8 * Bytes || (R && *R != C->getValue()))
        return std::nullopt;
      R = C->getValue();
    }
    return R;
  }
  static bool farOffset(int64_t Off) { return Off < -(int64_t(1) << 56) || Off > (int64_t(1) << 56); }
  N begin(Slot &S) { return S.Is == Slot::Unknown ? S.Symbol : S.Form; }
  N carried(N Root, int64_t Off, unsigned Bytes) {
    N At = T.plus(Root, Off);
    for (Slot &S : Slots)
      if (!S.P && S.At == At && S.Bytes == Bytes)
        return begin(S);
    Slot S;
    S.At = At, S.Bytes = Bytes;
    S.Symbol = T.make(Op::Start, 8 * Bytes, {}, APInt(32, Slots.size()));
    S.First = T.memory(Op::Init, At, Bytes);
    Slots.push_back(S);
    return S.Symbol;
  }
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
      Found = true;
      unsigned Lo = unsigned(I - C->Off), Len = std::min(C->Bytes - Lo, Bytes - K);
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
    unsigned Bytes = Val->W / 8;
    SmallVector<Cell, 8> Pieces;
    erase_if(Cells, [&, R = Root, O = Off](Cell &C) {
      if (C.Root != R || C.Off + int64_t(C.Bytes) <= O || O + int64_t(Bytes) <= C.Off)
        return false;
      if (C.Off != O || C.Bytes != Bytes)
        for (int64_t I = C.Off; I < C.Off + int64_t(C.Bytes); ++I)
          if (I < O || I >= O + int64_t(Bytes))
            Pieces.push_back({R, I, 1, T.ext(C.Val, 8 * (I - C.Off), 8), C.Written});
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
      if (const uint64_t D = uint64_t(W.Off) - uint64_t(Off); W.Base == Base && D < Bytes)
        Mine += !Parts[D], Parts[D] = W.Val;
    if (!Mine) {
      N R = T.memory(Op::Load, At, Bytes);
      Sure->insert(R);
      if (!Path && none_of(Guards, [](const Guard &G) { return G.X->Data; }))
        Early.insert(R);
      return R;
    }
    return Mine == Bytes ? T.concat(Parts) : fail("reads back only a part of what it wrote");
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
        Old->Val = V, Old->Word = Val, Old->Byte = I;
      else
        Writes.push_back({A, V, Base, int64_t(uint64_t(Off) + I), Val, I});
      if (Writes.size() > 128) // a matrix of sixteen doubles
        return no("a turn writes more than 128 bytes");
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
    bool Signed = R->K == Op::SMin || R->K == Op::SMax, Min = R->K == Op::UMin || R->K == Op::SMin;
    N Less = Signed ? T.slt(X, Y) : T.ult(X, Y);
    auto D = decide(I, Less, !Min); // X < Y: the minimum is X. First try the other way
    return D ? (*D == Min ? X : Y) : nullptr;
  }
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
      X = X->W > 64 ? T.ext(X, 0, 64) : wider(X, 64, /*Signed=*/true);
      R = T.add(R, T.times(X, K));
    }
    if (const char *No = PointerGuard::refuseSum(From, R))
      return fail(No);
    return R;
  }
  N bitop(const Instruction &I, N X, N Y) { // see evis_vec_bitops.cpp. None of them can trap, so they may stand on a way that a turn does not take
    std::string No;
    auto O = surveyBitopsOp(I, No);
    if (!O)
      return fail(No);
    const Op K = ir::bitop(O->Kind);
    if (O->Kind >= BitopKind::UDiv)
      return T.make(K, O->Width, {X}, O->Divisor);
    return O->Kind >= BitopKind::UAddSat ? T.make(K, O->Width, {X, Y}) : T.make(K, O->Width, {X});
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
    bool step(Instruction &I) override {
      if (++W.Executed > 2000 || ++W.Work > 40000)
        return W.no("a turn is too long");
      if (I.isTerminator())
        return true;
      bool Ok = false;
      N X = W.compute(I, Ok);
      if (X)
        W.Env[&I] = X;
      return X || Ok || W.no(Twine("an instruction: ") + I.getOpcodeName());
    }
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
    case Intrinsic::assume:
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
      unsigned Size = Len->C[0].getZExtValue();
      for (unsigned K = 0; K < Size;) { // whole words where the source has them
        N V = nullptr;
        if (From->fixed()) {
          auto [Root, Off] = T.split(T.plus(From, K));
          for (Cell &X : Cells)
            if (X.Root == Root && X.Off == Off && K + X.Bytes <= Size)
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
      Ok = true;
      return nullptr;
    }
    case Intrinsic::memset: {
      N To = Arg(0), With = Arg(1), Len = Arg(2);
      if (!To || !With || !Len || !Len->isConst() || Len->C[0].ugt(64) || cast<MemIntrinsic>(I)->isVolatile())
        return fail("fills a block whose size is not known or large");
      for (unsigned K = 0; K < Len->C[0].getZExtValue(); ++K)
        if (!write(T.plus(To, K), With))
          return nullptr;
      Ok = true;
      return nullptr;
    }
    default: break;
    }
    N X = I->arg_size() ? Arg(0) : nullptr, Y = I->arg_size() > 1 ? Arg(1) : nullptr;
    unsigned W = bits(I->getType());
    if (!X || !W)
      return fail("a call of " + Intrinsic::getBaseName(I->getIntrinsicID()));
    bool Fp = I->getType()->isFloatTy() || I->getType()->isDoubleTy();
    switch (I->getIntrinsicID()) {
    case Intrinsic::umin: return Y ? extremum(I, Op::UMin, X, Y) : nullptr;
    case Intrinsic::umax: return Y ? extremum(I, Op::UMax, X, Y) : nullptr;
    case Intrinsic::smin: return Y ? extremum(I, Op::SMin, X, Y) : nullptr;
    case Intrinsic::smax: return Y ? extremum(I, Op::SMax, X, Y) : nullptr;
    case Intrinsic::usub_sat: // max(x, y) - y
      return Y && X->Data | Y->Data ? T.sub(T.order(Op::UMax, X, Y), Y) : Y ? bitop(*I, X, Y) : nullptr;
    case Intrinsic::uadd_sat: // min(x, ~y) + y
      return Y && X->Data | Y->Data ? T.add(T.order(Op::UMin, X, T.notOf(Y)), Y) : Y ? bitop(*I, X, Y) : nullptr;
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
    case Intrinsic::fmuladd:
      // LLVM leaves open whether this rounds once or twice. The code generator rounds once if the processor has FMA, and then the lanes do the same.
      // Without FMA it rounds twice, so a fused product would give other bits than the loop.
      if (!TargetFeatures::of(F).has(Feat_FMA) || !TargetFeatures::of(*I->getFunction()).has(Feat_FMA))
        return fail("a call of llvm.fmuladd, and a processor without FMA");
      [[fallthrough]];
    case Intrinsic::fma: {
      N Z = Arg(2);
      return Fp && Y && Z ? T.make(Op::FMA, W, {X, Y, Z}) : nullptr;
    }
    default: return fail("a call of " + Intrinsic::getBaseName(I->getIntrinsicID()));
    }
  }
  N compute(Instruction &I, bool &Ok) {
    if (auto *X = dyn_cast<LoadInst>(&I)) {
      unsigned W = bits(X->getType()), Bytes = W ? (W + 7) / 8 : 0;
      if (!W || !X->isSimple())
        return fail("a load of an unusual kind");
      N V = read(value(X->getPointerOperand()), Bytes);
      return V ? T.ext(V, 0, W) : nullptr;
    }
    if (auto *X = dyn_cast<StoreInst>(&I)) {
      unsigned W = bits(X->getValueOperand()->getType());
      if (!W || !X->isSimple())
        return fail("a store of an unusual kind");
      N V = value(X->getValueOperand());
      Ok = V && write(value(X->getPointerOperand()), T.zext(V, alignTo(W, 8)));
      return nullptr;
    }
    if (auto *X = dyn_cast<GEPOperator>(&I))
      return gep(X);
    if (auto *X = dyn_cast<CallBase>(&I))
      return call(*X, Ok);
    unsigned W = bits(I.getType());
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
      if (!C->Data && !C->isConst()) {
        auto D = decide(&I, C, true);
        return D ? value(*D ? X->getTrueValue() : X->getFalseValue()) : nullptr;
      }
      if (C->isConst())
        return value(C->isConst(1) ? X->getTrueValue() : X->getFalseValue());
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
    case Instruction::FAdd: return T.make(Op::FAdd, W, {X, Y});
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

  // The first block that every way from B to the end of the turn goes through; the header stands for that end. Ways out of the loop
  // do not count. Null if there is a loop inside.
  BasicBlock *join(BasicBlock *B) {
    if (Tangled || !L.isInnermost())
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
          if (Y == H || !L.contains(Y) || Rank.contains(Y))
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
          if (!L.contains(Y) || (Y != H && !After.lookup(Y)))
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
          unsigned Next = Rank.size();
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
        if ((isa<GetElementPtrInst, CastInst, BinaryOperator>(J)) && L.contains(J) && Seen.insert(J).second)
          Open.push_back(J);
      }
    }
    return false;
  }

  // What two ways left behind, chosen by X. A place that only one of them writes would be written by every turn of a block, and
  // nothing says that it may be: another thread may use it, or it may be constant.
  bool merge(N X, const Doings &A, const Doings &B) {
    Doings R;
    for (const Doings *D : {&A, &B}) {
      R.Dead.insert(D->Dead.begin(), D->Dead.end());
      append_range(R.Gone, D->Gone);
    }
    auto Near = [](const Doings &D, const Cell &C) {
      auto *I = find_if(D.Cells, [&](const Cell &Y) { return Y.Root == C.Root && Y.Off < C.Off + C.Bytes && C.Off < Y.Off + Y.Bytes; });
      return I == D.Cells.end() ? nullptr : I;
    };
    for (const Cell &C : A.Cells) {
      const Cell *D = Near(B, C);
      if (D && (D->Off != C.Off || D->Bytes != C.Bytes))
        return no("two ways use some state in different pieces");
      if (C.Written != (D && D->Written))
        return no("only one of two ways changes some state");
      R.Cells.push_back({C.Root, C.Off, C.Bytes, D ? T.select(X, C.Val, D->Val) : C.Val, C.Written});
    }
    for (const Cell &C : B.Cells)
      if (!Near(A, C)) {
        if (C.Written)
          return no("only one of two ways changes some state");
        R.Cells.push_back(C);
      }
    if (A.Writes.size() != B.Writes.size())
      return no("only one of two ways writes");
    for (const Write &P : A.Writes) {
      auto *Q = find_if(B.Writes, [&](const Write &Y) { return Y.At == P.At; });
      if (Q == B.Writes.end())
        return no("only one of two ways writes");
      Write Both = P;
      Both.Val = T.select(X, P.Val, Q->Val);
      if (P.Byte == Q->Byte && P.Word->W == Q->Word->W)
        Both.Word = T.select(X, P.Word, Q->Word);
      else
        Both.Word = Both.Val, Both.Byte = 0;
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
    unsigned Start = Executed, Steps = 0;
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
      for (Instruction &I : *B) {
        if (isa<PHINode>(I) || I.isTerminator())
          continue;
        if (I.isDebugOrPseudoInst())
          continue;
        if (++Executed > 2000 || ++Work > 40000)
          return no("a turn is too long");
        bool Ok = false;
        N X = compute(I, Ok);
        if (!X && !Ok)
          return no(Twine("an instruction: ") + I.getOpcodeName());
        if (X)
          Env[&I] = X;
      }
      Instruction *E = B->getTerminator();
      BasicBlock *Next = nullptr;
      if (++Executed > 2000 || ++Work > 40000)
        return no("a turn is too long");
      SmallVector<std::pair<BasicBlock *, N>, 4> Ways; // more than one: data decides
      if (isa<UncondBrInst>(E))
        Next = E->getSuccessor(0);
      else if (auto *C = dyn_cast<CondBrInst>(E)) {
        N X = value(C->getCondition());
        if (!X)
          return false;
        X = known(X);
        BasicBlock *Yes = E->getSuccessor(0), *No = E->getSuccessor(1);
        bool InYes = L.contains(Yes), InNo = L.contains(No);
        if (X->isConst())
          Next = X->isConst(1) ? Yes : No;
        else if (InYes != InNo) {
          if (!require(X, InYes))
            return false;
          Next = InYes ? Yes : No;
        } else if (!InYes)
          return no("a turn that always leaves");
        else if (X->Data)
          Ways = {{Yes, X}, {No, nullptr}};
        else {
          auto D = decide(E, X, true);
          if (!D)
            return false;
          Next = *D ? Yes : No;
        }
      } else if (auto *C = dyn_cast<SwitchInst>(E)) {
        N X = value(C->getCondition());
        if (!X)
          return false;
        if (X->isConst())
          Next = C->findCaseValue(ConstantInt::get(E->getContext(), X->C[0]))->getCaseSuccessor();
        else if (!X->Data || C->getNumCases() > 16)
          return no("a switch that data does not decide, or a large one");
        else {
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
          bool Leaves = !L.contains(Default), Dead = isa<UnreachableInst>(Default->getFirstNonPHIOrDbg());
          if (Leaves && !Dead && !require(Rest, false))
            return false;
          for (auto &[Block, Is] : To)
            if (!L.contains(Block)) {
              if (!require(Is, false))
                return false;
            } else if (Block != Default)
              Ways.push_back({Block, Is});
          if (!Leaves)
            Ways.push_back({Default, nullptr});
          if (Ways.empty())
            return no("a turn that always leaves");
          if (Ways.size() == 1)
            Next = Ways[0].first;
        }
      } else
        return no(Twine("ends a block: ") + E->getOpcodeName());
      if (Ways.size() > 1) {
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
      if (!L.contains(Next)) {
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
    Env.clear(), Cells.clear(), Dead.clear(), Gone.clear(), Writes.clear(), Guards.clear(), Known.clear(), KnownMemo.clear(), Met.clear(), Looked.clear(), Real.clear(), Early.clear(), Fetched.clear(), Callees.clear();
    Path = nullptr, Here.clear(), Sure = &Real, Forks = 0;
    Why.clear(), Undecided = false, Executed = 0;
    for (Slot &S : Slots) {
      if (!S.P)
        continue;
      if (!S.First) {
        unsigned W = bits(S.P->getType());
        if (!W)
          return no("a carried value of a type that is not handled");
        Value *V = S.P->getIncomingValueForBlock(L.getLoopPredecessor());
        S.First = isa<UndefValue>(V) ? T.make(Op::Sym, W, {}, {}, V) : outer(V);
        S.Symbol = T.make(Op::Start, W, {}, APInt(32, &S - Slots.begin()));
      }
      Env[S.P] = begin(S);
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
    return true;
  }

  // EXTENSION POINT for sums and the like, which no block computes yet. Such a value ends a turn as itself combined with something that no
  // turn before has a say in, by an operation that may be done in any order.
  std::optional<ReductionSlot> reduction(const Slot &S) {
    ReductionSlot R;
    R.Phi = S.P;
    if (!S.P || !S.Now || !S.Now->Open)
      return std::nullopt;
    const unsigned W = R.WidthBits = S.Now->W;
    N Each = nullptr; // what a turn adds
    auto Is = [&](ReduceOp Op, const APInt &Identity) { R.Op = Op, R.IdentityBits = Identity.getZExtValue(); };
    switch (Op K = S.Now->K) {
    case Op::Sum: {
      Lin X = T.lin(S.Now), Rest(X.C);
      bool Once = false;
      for (auto &[Y, By] : X.T)
        if (Y == S.Symbol)
          Once = By.isOne();
        else if (Y->Open)
          return std::nullopt;
        else
          Rest.add(Y, By);
      if (!Once)
        return std::nullopt;
      Each = T.sum(Rest), Is(ReduceOp::Add, APInt(W, 0));
      break;
    }
    case Op::And:
    case Op::Or:
    case Op::Xor:
    case Op::UMin:
    case Op::UMax:
    case Op::SMin:
    case Op::SMax: {
      const bool Bits = K == Op::And || K == Op::Or || K == Op::Xor;
      unsigned Met = 0;
      SmallVector<N, 8> Work{S.Now};
      SmallPtrSet<N, 16> Seen;
      while (!Work.empty()) {
        N X = Work.pop_back_val();
        if (X == S.Symbol) {
          if (++Met > 1)
            return std::nullopt;
        } else if (X->Open && (X->K != K || !Seen.insert(X).second))
          return std::nullopt;
        else if (X->Open)
          append_range(Work, X->A);
        else
          Each = !Each ? X : Bits ? T.both(K, Each, X) : T.order(K, Each, X);
      }
      if (Met != 1 || !Each)
        return std::nullopt;
      switch (K) {
      case Op::And: Is(ReduceOp::And, APInt::getAllOnes(W)); break;
      case Op::Or: Is(ReduceOp::Or, APInt(W, 0)); break;
      case Op::Xor: Is(ReduceOp::Xor, APInt(W, 0)); break;
      case Op::UMin: Is(ReduceOp::UMin, APInt::getAllOnes(W)); break;
      case Op::UMax: Is(ReduceOp::UMax, APInt(W, 0)); break;
      case Op::SMin: Is(ReduceOp::SMin, APInt::getSignedMaxValue(W)); break;
      default: Is(ReduceOp::SMax, APInt::getSignedMinValue(W)); break;
      }
      break;
    }
    case Op::FAdd: { // only if the program allows another order
      BasicBlock *Latch = L.getLoopLatch();
      auto *I = Latch ? dyn_cast<BinaryOperator>(S.P->getIncomingValueForBlock(Latch)) : nullptr;
      bool Left = S.Now->A[0] == S.Symbol;
      if (!I || I->getOpcode() != Instruction::FAdd || !I->hasAllowReassoc() || !is_contained(I->operands(), S.P) || Left == (S.Now->A[1] == S.Symbol))
        return std::nullopt;
      Each = S.Now->A[Left];
      if (Each->Open)
        return std::nullopt;
      Is(ReduceOp::FAddReassoc, APInt::getSignMask(W)); // -0.0
      break;
    }
    default: return std::nullopt;
    }
    R.LaneExprNodeId = Each->Id;
    return R;
  }
  // Called when some values are left that nobody could explain. Notes them if they are all of this kind; the loop is left alone either way.
  void reductions() {
    SmallVector<ReductionSlot, 2> All;
    for (const Slot &S : Slots)
      if (S.Is == Slot::Unknown) {
        auto R = reduction(S);
        if (!R)
          return;
        All.push_back(*R);
      }
    for (Slot &S : Slots)
      if (S.Is == Slot::Unknown)
        S.Is = Slot::Reduce, S.Form = S.Symbol;
    Reductions = std::move(All);
  }

  // The forms of all carried values: each one is tried and then checked by another turn that begins with it.
  bool explain() {
    for (Slot &S : Slots)
      S.Is = Slot::Unknown, S.Form = nullptr;
    Reductions.clear();
    for (unsigned Round = 0; Round < 8; ++Round) {
      if (!run())
        return false;
      bool Changed = false, Left = false;
      for (Slot &S : Slots) {
        if (S.Is == Slot::Unknown) {
          Lin D = T.lin(T.sub(S.Now, S.Symbol));
          if (D.T.empty() && D.C.isZero()) {
            S.Is = Slot::Same, S.Form = S.First;
            if (!S.P)
              if (auto [Root, Off] = T.split(S.At); auto C = guess(Root, Off, S.Bytes))
                S.Form = T.num(*C);
          } else if (D.T.empty())
            S.Is = Slot::Counts, S.Form = T.add(S.First, T.times(T.turn(S.Now->W), D.C));
          else if (!S.Now->Open)
            S.Is = Slot::Last, S.Form = T.later(S.Now, -1);
          else {
            Left = true;
            continue;
          }
          Changed = true;
        } else if (S.Is == Slot::Last) {
          if (S.Now->Open)
            return no("a carried value depends on another one");
          if (N X = T.later(S.Now, -1); X != S.Form)
            S.Form = X, Changed = true;
        } else if (S.Now != (S.Is == Slot::Same ? S.Form : T.later(S.Form, 1)))
          return no("a carried value does not do what it seemed to do");
      }
      if (!Changed && Left)
        reductions();
      if (!Changed)
        return Left ? no("a carried value that is neither a counter nor the last one of something") : true;
    }
    return no("the carried values are not explained");
  }
};

// -- the turn, summed up ------------------------------------------------------------------------------------------

// What is only there while a loop is looked at. The functions that need it get it handed in, so that nothing keeps it.
struct Around {
  Loop &L;
  AAResults &AA;
  DominatorTree &DT;
};

struct Span { // bytes [Off, Off + Bytes) of a turn
  int64_t Off, Bytes;
};
struct Stream { // memory that is walked through: turn t is at Root + Stride * t
  N Root;
  int64_t Stride, Lo = INT64_MAX, Hi = INT64_MIN; // bytes [Lo, Hi) belong to one turn
  bool Reads = false, Writes = false;
  SmallVector<Span, 4> Put; // what a turn writes, in order, with a gap between any two
  unsigned Part = 0;        // other streams may have the same root and step, see `Summary::separate`
  void cover(int64_t A, int64_t B) { Lo = std::min(Lo, A), Hi = std::max(Hi, B); }
  // Every byte of a step is written. The hull [Lo, Hi) does not say so: there may be gaps inside of it.
  bool dense() const { return Put.size() == 1 && Put[0].Bytes == std::abs(Stride); }
};
constexpr int64_t kLongestStep = 4096;

// How a block gets at elements of `Bytes` bytes in this stream.
//   Contiguous     the elements follow each other, forward or backward
//   FrameWeave     short steps forward: whole frames. What is read of the gaps lies between bytes of the first and of the last turn, and is dropped.
//                  A block writes frames only if it owns every byte of them
//   GatherScatter  all others: exactly the bytes of the element, turn by turn
StreamAccessPlan classifyAccess(unsigned Index, const Stream &S, unsigned Bytes, bool Write) {
  StreamAccessPlan P;
  P.StreamIndex = Index, P.StrideBytes = S.Stride, P.SpanBytes = unsigned(S.Hi - S.Lo);
  const uint64_t Width = std::abs(S.Stride);
  P.Strategy = Bytes == Width                                              ? AccessStrategy::Contiguous
               : S.Stride > 0 && Width <= 16 && (!Write || S.dense()) ? AccessStrategy::FrameWeave
                                                                           : AccessStrategy::GatherScatter;
  return P;
}
// Does a turn read some of the bytes that an earlier one wrote? They do if D * Step is strictly between Gap - Read.Bytes and Gap + Write.Bytes for
// some D >= 1, where Gap is from the byte that is read to the one that is written.
bool readsBack(const Span &Write, const Span &Read, int64_t Step) {
  const int64_t Gap = int64_t(uint64_t(Write.Off) - uint64_t(Read.Off)), Width = std::abs(Step);
  if (Gap > (int64_t(1) << 40) || Gap < -(int64_t(1) << 40))
    return true; // nobody has such records, and the numbers below stay small
  const int64_t From = Step > 0 ? Gap - Read.Bytes : -Gap - Write.Bytes, To = Step > 0 ? Gap + Write.Bytes : Read.Bytes - Gap;
  const int64_t D = From < Width ? 1 : From / Width + 1; // the first turn after `From`
  return D * Width < To;
}

struct Table {
  N Root; // the address of entry 0
  unsigned Size;
  unsigned read() const { return std::max(Size, 16u); } // whole rows are loaded
};
struct Block { // bytes that do not move
  N Root;
  int64_t Lo, Hi;
  bool Written;
};
struct Out { // one element that a turn writes
  int64_t Off;
  N Val;
};

// Outlives the analyses that it was made with, see `PreparedSymbolic` in evis_vec.h.
struct Summary {
  Terms &T;
  Function &F;
  BasicBlock *Header;
  SmallVector<Slot, 16> Slots;
  SmallVector<Cell, 16> Kept; // cells that a turn writes, with what they hold afterwards
  SmallVector<Guard, 16> Once, Count, Stop;
  SmallVector<Fence, 4> Fences; // fixed addresses that may only be read before the loop if something holds
  SmallVector<N, 2> Late; // conditions for the first turn that look at memory; asked once it is known that turns follow
  SmallVector<Stream, 8> Streams;
  SmallVector<Table, 2> Tables;
  SmallVector<Block, 4> Blocks, Scratch; // Scratch: stack slots that live no longer than a turn
  SmallVector<std::pair<unsigned, SmallVector<Out, 8>>, 2> Outs; // stream -> elements in order. Of one size, unless they are stored one by one
  DenseMap<N, std::pair<unsigned, int64_t>> Where;               // load -> stream and offset
  DenseMap<N, std::pair<unsigned, N>> Looks;                     // load -> table and index
  Facts Known;
  unsigned Executed = 0, Forks = 0;
  std::string Why, Text;
  bool Copy = false; // the turn only copies
  struct Pair {
    unsigned A, B; // areas: streams, then tables, then blocks, then scratch
    bool Ask;      // when the program runs. Else the compiler knows that they are apart
  };
  SmallVector<Pair, 16> Apart;
  unsigned Paged = 0; // when data can end the loop: the stream that is read, and the last and the first byte of it that a turn reads in any case
  int64_t First = 0, FirstMin = 0;
  unsigned Lookahead = 0; // a turn looks at bytes that only one so many turns later reads in any case. So that one has to take place as well
  SmallVector<ReductionSlot, 2> Reductions; // none as long as `explain` refuses them
  SmallSet<unsigned, 4> Sizes;              // bits of everything that the loop reads in one piece
  SmallVector<std::string, 1> Callees;      // fingerprints of the functions that a turn goes through, in the order in which it meets them

  Summary(Walker &W, const Around &At)
      : T(W.T), F(W.F), Header(W.L.getHeader()), Slots(W.Slots), Known(W.Known), Executed(W.Executed), Forks(W.Forks), Reductions(W.Reductions) {
    if (!build(W, At) && Why.empty())
      Why = "not handled";
    if (!Why.empty())
      return;
    for (BasicBlock *B : At.L.blocks())
      for (Instruction &I : *B) {
        for (Value *V : I.operands())
          if (auto *X = dyn_cast<Instruction>(V); ((X && !At.L.contains(X)) || isa<Argument>(V)) && W.bits(V->getType()))
            Outer.insert({V, W.outer(V)});
        if (I.mayReadFromMemory()) {
          if (auto *LI = dyn_cast<LoadInst>(&I)) {
            const TypeSize TS = F.getDataLayout().getTypeSizeInBits(LI->getType());
            Sizes.insert(TS.isFixed() ? TS.getFixedValue() : 8);
          } else
            Sizes.insert(8);
        }
      }
    for (const Function *H : W.Callees)
      Callees.push_back(W.printOf(*H));
    Text = print();
  }
  bool ok() const { return Why.empty(); }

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
  unsigned stream(N Root, int64_t Stride, int64_t Off) {
    unsigned Part = 0;
    if (auto It = Parts.find({Root, Stride}); It != Parts.end())
      Part = unsigned(upper_bound(It->second, Off) - It->second.begin());
    for (unsigned I = 0; I < Streams.size(); ++I)
      if (Streams[I].Root == Root && Streams[I].Stride == Stride && Streams[I].Part == Part)
        return I;
    Stream S;
    S.Root = Root, S.Stride = Stride, S.Part = Part;
    Streams.push_back(S);
    return Streams.size() - 1;
  }

  // Not more turns than this, if the program says so with constants: turn T is one that a counter ends.
  std::optional<uint64_t> mostTurns() {
    std::optional<uint64_t> Most;
    for (const Guard &G : Count) {
      if (G.Kind != Guard::Fact || !countable(G))
        continue;
      const bool Equal = G.X->K == Op::Eq, Signed = G.X->K == Op::SLt;
      const auto A = *T.moves(G.X->A[0]), C = Equal ? std::pair(T.num(G.X->A[0]->W, 0), APInt(G.X->A[0]->W, 0)) : *T.moves(G.X->A[1]);
      if (!A.first->isConst() || !C.first->isConst() || A.first->W > 64)
        continue;
      // The difference goes from Gap by Step each turn. A guess when it gets to where the loop ends, as if nothing wrapped around ..
      const unsigned W = A.first->W;
      auto Is = [&](const APInt &X) { return Signed ? __int128(X.getSExtValue()) : __int128(X.getZExtValue()); };
      __int128 Gap = Is(A.first->C[0]) - Is(C.first->C[0]), Step = __int128(A.second.getSExtValue()) - C.second.getSExtValue();
      const bool Up = Step > 0;
      if (Step < 0)
        Gap = -Gap, Step = -Step;
      if (!Step || (!Equal && Up != G.Is))
        continue;
      if (Equal && Gap > 0)
        Gap -= __int128(1) << W;
      const bool Past = !Equal && !Up; // it goes on at 0 and ends behind it
      const __int128 At = Gap > 0 ? 0 : (-Gap + Step - 1) / Step + (Past && -Gap % Step == 0);
      if (At > INT64_MAX)
        continue;
      // .. and whether this turn is one that does not take place, in the numbers of the program. Without that there is no bound.
      const APInt Turn = APInt(64, uint64_t(At)).zextOrTrunc(W), X = A.first->C[0] + A.second * Turn, Y = C.first->C[0] + C.second * Turn;
      if ((Equal ? X == Y : Signed ? X.slt(Y) : X.ult(Y)) != G.Is)
        Most = std::min(Most.value_or(UINT64_MAX), uint64_t(At));
    }
    return Most;
  }

  // Two halves of one array, `a[i]` and `a[i + 128]` for i < 128, have one root and one step. As one stream a turn writes further than a step, or reads what an earlier turn may have
  // written. But with M turns at most, places that are at least (M - 1) steps apart never meet: each is a stream of its own. That is only the reason to try it. Whether the two are apart is
  // asked when the program runs, like for any two streams, and the proofs know them as two. An array that nobody has to take apart stays one stream, and its turn the text that it was.
  void separate(Walker &W) {
    const auto Most = mostTurns();
    if (!Most || *Most < 4) // no block is that short
      return;
    struct Piece {
      int64_t Lo, Hi;
      bool Put;
    };
    MapVector<std::pair<N, int64_t>, SmallVector<Piece, 16>> All;
    auto Note = [&](N At, int64_t Bytes, bool Put) {
      if (const auto P = place(At))
        All[{std::get<0>(*P), std::get<1>(*P)}].push_back({std::get<2>(*P), std::get<2>(*P) + Bytes, Put});
    };
    SmallVector<N, 32> Todo;
    for (const Write &X : W.Writes)
      Note(X.At, 1, true), append_values(Todo, X.Val, X.Word);
    for (const Guard &G : Stop)
      Todo.push_back(G.X);
    for (const Slot &S : Slots)
      Todo.push_back(S.Now);
    for (const Cell &X : W.Cells)
      Todo.push_back(X.Val);
    for (SmallPtrSet<N, 32> Seen; !Todo.empty();) {
      N X = Todo.pop_back_val();
      if (!X || !Seen.insert(X).second || X->K == Op::Init)
        continue;
      if (X->K == Op::Load && !X->A[0]->Data)
        Note(X->A[0], X->W / 8, false);
      else
        append_range(Todo, X->A);
    }
    for (auto &[Of, Pieces] : All) {
      const int64_t Step = Of.second;
      const uint64_t Width = uint64_t(std::abs(Step));
      SmallVector<Span, 8> Put;
      llvm::sort(Pieces, [](const Piece &X, const Piece &Y) { return std::tuple(X.Lo, X.Hi, X.Put) < std::tuple(Y.Lo, Y.Hi, Y.Put); });
      for (const Piece &X : Pieces)
        if (X.Put && !Put.empty() && X.Lo <= Put.back().Off + Put.back().Bytes)
          Put.back().Bytes = std::max(Put.back().Bytes, X.Hi - Put.back().Off);
        else if (X.Put)
          Put.push_back({X.Lo, X.Hi - X.Lo});
      if (Put.empty())
        continue;
      if (uint64_t(Put.back().Off + Put.back().Bytes - Put.front().Off) <= Width &&
          none_of(Pieces, [&](const Piece &X) { return !X.Put && any_of(Put, [&](const Span &Y) { return readsBack(Y, {X.Lo, X.Hi - X.Lo}, Step); }); }))
        continue; // good as it is
      struct Group {
        int64_t Lo, Hi;
        bool Put;
      };
      SmallVector<Group, 8> Groups;
      for (const Piece &X : Pieces) // the numbers are those of `farOffset` at most, so no difference wraps
        if (!Groups.empty() && (X.Lo < Groups.back().Hi || uint64_t(X.Lo - Groups.back().Hi) / Width < *Most - 1))
          Groups.back().Hi = std::max(Groups.back().Hi, X.Hi), Groups.back().Put |= X.Put;
        else
          Groups.push_back({X.Lo, X.Hi, X.Put});
      auto &Cuts = Parts[Of];
      for (unsigned I = 1; I < Groups.size(); ++I) // two that are only read may stay together: a block has a pointer for each stream, and not many
        if (Groups[I - 1].Put || Groups[I].Put)
          Cuts.push_back(Groups[I].Lo);
    }
  }
  DenseMap<std::pair<N, int64_t>, SmallVector<int64_t, 4>> Parts; // root and step -> where the next part of this memory begins, in order
  bool visit(Walker &W, N X, SmallPtrSetImpl<N> &Seen) {
    if (!Seen.insert(X).second)
      return true;
    if (X->K == Op::Init)
      return true;
    if (X->K != Op::Load)
      return all_of(X->A, [&](N Y) { return visit(W, Y, Seen); });
    N At = X->A[0];
    if (!At->Data) {
      auto P = place(At);
      if (!P)
        return no("an address that does not move in steps");
      auto [Root, Stride, Off] = *P;
      unsigned S = stream(Root, Stride, Off);
      Streams[S].Reads = true, Streams[S].cover(Off, Off + X->W / 8);
      Where[X] = {S, Off};
      if (W.Real.contains(X))
        return true;
      // Part of what this turn loads, or a value that the turn before has loaded. Those bytes may be read if one of the next turns
      // reads them anyway: the nearest one, `Ahead`.
      constexpr int64_t None = 4;
      int64_t Ahead = None;
      for (N Y : W.Real)
        if (auto Q = Y->A[0]->Data ? std::nullopt : place(Y->A[0]); Q && std::get<0>(*Q) == Root && std::get<1>(*Q) == Stride)
          for (int64_t D = 0; D < Ahead; ++D)
            if (int64_t At = Off - D * Stride - std::get<2>(*Q); At >= 0 && At + X->W / 8 <= Y->W / 8)
              Ahead = D;
      if (Ahead == None)
        return no("a value from the turn before that the first turns do not read");
      if (Ahead && !Stop.empty())
        return no("data can end the loop before the turn that reads what this one looks at");
      Lookahead = std::max(Lookahead, unsigned(Ahead));
      return true;
    }
    // One entry of a table: a fixed address and a small number.
    Lin A = T.lin(At), Base(A.C);
    N Index = nullptr;
    for (auto &[Y, K] : A.T) {
      if (Y->fixed())
        Base.add(Y, K);
      else if (Index || !K.isOne() || !Y->Data)
        return no("data decides where the loop reads");
      else
        Index = Y;
    }
    APInt Top = T.top(Index, &Known);
    if (X->W != 8 || Top.uge(256))
      return no("a table that is not of at most 256 bytes");
    N Root = T.sum(Base);
    unsigned Size = Top.getZExtValue() + 1, I = 0;
    for (; I < Tables.size() && Tables[I].Root != Root; ++I)
      ;
    if (I == Tables.size())
      Tables.push_back({Root, Size});
    Tables[I].Size = std::max(Tables[I].Size, Size);
    N Short = T.ext(Index, 0, 8); // this may load less than `Index` does
    Looks[X] = {I, Short};
    return visit(W, Index, Seen) && visit(W, Short, Seen);
  }
  static void block(SmallVectorImpl<Block> &Blocks, N Root, int64_t Lo, int64_t Hi, bool Written) {
    for (Block &B : Blocks)
      if (B.Root == Root) {
        B.Lo = std::min(B.Lo, Lo), B.Hi = std::max(B.Hi, Hi), B.Written |= Written;
        return;
      }
    Blocks.push_back({Root, Lo, Hi, Written});
  }

  bool build(Walker &W, const Around &Now) {
    if (W.Writes.empty())
      return no("writes nothing");
    for (const Guard &G : W.Guards) {
      if (G.Kind == Guard::Fact && G.X->Data)
        Stop.push_back(G);
      else if (G.X->Turns)
        Count.push_back(G);
      else
        Once.push_back(G);
    }
    // What a turn begins with must be there before the first one, too.
    bool Alike = true; // the first turn is one of these turns, whatever the numbers are
    for (Slot &S : Slots) {
      if (S.Is == Slot::Same && S.Form != S.First)
        Alike = false, Once.push_back({Guard::Fact, T.eq(S.First, S.Form), true});
      if (S.Is != Slot::Last || (S.P && !W.Looked.contains(S.P)))
        continue;
      N Same = T.eq(S.First, atFirst(S.Form));
      if (Same->isConst(0))
        return no("the first turn is unlike the others");
      if (Same->isConst())
        continue;
      Alike = false;
      if (Same->Data)
        Late.push_back(Same);
      else
        Once.push_back({Guard::Fact, Same, true});
    }
    separate(W);
    // The bytes that are written, in elements that are as large as possible.
    std::map<std::pair<unsigned, int64_t>, const Write *> From;
    for (const Write &X : W.Writes) {
      auto P = place(X.At);
      if (!P)
        return no("writes to an address that does not move in steps");
      auto [Root, Stride, Off] = *P;
      unsigned S = stream(Root, Stride, Off);
      Streams[S].Writes = true, Streams[S].cover(Off, Off + 1);
      auto *O = find_if(Outs, [&](auto &Y) { return Y.first == S; });
      if (O == Outs.end())
        Outs.push_back({S, {}}), O = &Outs.back();
      O->second.push_back({Off, X.Val});
      From[{S, Off}] = &X;
    }
    for (auto &[S, List] : Outs) {
      llvm::sort(List, [](const Out &A, const Out &B) { return A.Off < B.Off; });
      Stream &To = Streams[S];
      const int64_t Width = std::abs(To.Stride);
      if (Width > kLongestStep)
        return no("steps that are too long");
      if (uint64_t(List.back().Off) - uint64_t(List.front().Off) >= uint64_t(Width)) // turns could write over each other
        return no("writes further than a step");
      for (const Out &X : List)
        if (To.Put.empty() || To.Put.back().Off + To.Put.back().Bytes != X.Off)
          To.Put.push_back({X.Off, 1});
        else
          ++To.Put.back().Bytes;
      const SmallVector<Out, 8> Bytes = List;
      // The number that these bytes are together. Null if they are not one number.
      auto Number = [&, S = S](unsigned I, unsigned Size, bool Any = false) -> N {
        SmallVector<N, 8> Parts;
        for (unsigned K = 0; K < Size; ++K)
          Parts.push_back(Bytes[I + K].Val);
        // Two ways may have written it, each a number of its own. In single bytes that is hard to see. A sum is, too: its lowest byte is a
        // sum of bytes. `Any`: whatever the program has stored in one piece is one number.
        N Word = From[{S, Bytes[I].Off}]->Word;
        bool Chosen = (Any || (Forks && Word->K == Op::Select)) && Word->W == 8 * Size;
        for (unsigned K = 0; K < Size && Chosen; ++K) {
          const Write *X = From[{S, Bytes[I + K].Off}];
          Chosen = X->Word == Word && X->Byte == K;
        }
        N V = Chosen ? Word : T.concat(Parts);
        return V->K == Op::Concat && !(Any && Chosen) ? nullptr : V;
      };
      if (To.dense()) {
        for (unsigned Size : {8u, 4u, 2u}) {
          SmallVector<Out, 8> Big;
          for (unsigned I = 0; Width % Size == 0 && I < Width; I += Size)
            if (N V = Number(I, Size))
              Big.push_back({Bytes[I].Off, V});
          if (!Big.empty() && Big.size() * Size == Bytes.size()) {
            List = Big;
            break;
          }
        }
        if (classifyAccess(S, To, List[0].Val->W / 8, /*Write=*/true).Strategy != AccessStrategy::GatherScatter)
          continue;
      }
      // Numbers of 8, 4, 2 or 1 bytes that are stored one by one. None of them has a byte that the turn does not write.
      List.clear();
      unsigned I = 0;
      for (const Span &X : To.Put)
        for (const unsigned End = I + unsigned(X.Bytes); I < End;) {
          Out Next = Bytes[I];
          for (unsigned Size : {8u, 4u, 2u})
            if (N V = I + Size <= End ? Number(I, Size, /*Any=*/true) : nullptr) {
              Next.Val = V;
              break;
            }
          List.push_back(Next);
          I += Next.Val->W / 8;
        }
      if (List.size() > 32)
        return no("writes too many numbers in a turn");
    }
    SmallPtrSet<N, 32> Seen;
    for (auto &[S, List] : Outs)
      for (Out &O : List)
        if (!visit(W, O.Val, Seen))
          return false;
    for (const Guard &G : Stop)
      if (!visit(W, G.X, Seen))
        return false;
    Copy = Outs.size() == 1 && Stop.empty() && Outs[0].second.size() == 1 && Outs[0].second[0].Val->K == Op::Load && Where.contains(Outs[0].second[0].Val);
    if (Copy) { // both sides go forward by the size of the element
      const Stream &To = Streams[Outs[0].first], &From = Streams[Where.lookup(Outs[0].second[0].Val).first];
      Copy = To.Stride > 0 && To.dense() && To.Stride == From.Stride && To.Hi - To.Lo == To.Stride && From.Hi - From.Lo == To.Stride;
    }
    // What has to be put right after the last fast turn.
    for (const Cell &C : W.Cells) {
      block(Blocks, C.Root, C.Off, C.Off + C.Bytes, C.Written);
      if (C.Written)
        Kept.push_back(C);
    }
    SmallVector<N, 16> Finals;
    for (Slot &S : Slots)
      if (S.P)
        Finals.push_back(S.Now);
    for (Cell &C : Kept)
      Finals.push_back(C.Val);
    for (N X : Finals) {
      SmallPtrSet<N, 32> Mine;
      if (!visit(W, X, Mine))
        return false;
      for (N Y : Mine)
        if (auto It = Where.find(Y); It != Where.end() && Streams[It->second.first].Writes)
          return no("a carried value was read from what the loop writes");
    }
    // A stream that is read and written: later turns must not read what earlier ones wrote.
    for (auto &[X, At] : Where) {
      const Stream &S = Streams[At.first];
      if (any_of(S.Put, [&, X = X, Off = At.second](const Span &Y) { return readsBack(Y, {Off, int64_t(X->W / 8)}, S.Stride); }))
        return no("reads what an earlier turn wrote");
    }
    if (any_of(Streams, [](const Stream &X) { return std::abs(X.Stride) > kLongestStep; }))
      return no("steps that are too long");
    for (const Guard &G : Count)
      if (G.Kind == Guard::Fact && !countable(G))
        return no("an exit whose turn cannot be computed");
    if (Streams.size() > 6 || Tables.size() > 2 || Blocks.size() > 6)
      return no("too much memory of different kinds");
    if (!Stop.empty()) { // see `Page` below
      unsigned Read = 0;
      for (unsigned I = 0; I < Streams.size(); ++I)
        if (Streams[I].Reads) {
          ++Read;
          Paged = I, First = INT64_MIN, FirstMin = INT64_MAX;
          for (auto &[X, At] : Where)
            if (At.first == I && W.Early.contains(X))
              First = std::max(First, At.second + X->W / 8 - 1), FirstMin = std::min(FirstMin, At.second);
        }
      if (Read != 1 || First == INT64_MIN || Streams[Paged].Stride < 0)
        return no("data can end the loop and it is not clear what may be read");
      if (Streams[Paged].Writes) // a block that moves back does some turns twice, and they would read what they wrote
        return no("data can end the loop, and it changes what it reads");
    }
    // Memory that is written must be apart from everything else.
    SmallVector<std::pair<N, bool>, 12> Areas;
    for (Stream &S : Streams)
      Areas.push_back({S.Root, S.Writes});
    for (Table &X : Tables)
      Areas.push_back({X.Root, false});
    for (Block &B : Blocks)
      Areas.push_back({B.Root, B.Written});
    // Nobody sees what a turn leaves in a slot that ends with it. But nothing else may lie there.
    for (const Cell &C : W.Gone)
      block(Scratch, C.Root, C.Off, C.Off + C.Bytes, true);
    for (Block &B : Scratch)
      Areas.push_back({B.Root, true});
    for (unsigned I = 0; I < Areas.size(); ++I)
      for (unsigned J = I + 1; J < Areas.size(); ++J)
        if (Areas[I].second || Areas[J].second)
          Apart.push_back({I, J, !strangers(Areas[I].first, Areas[J].first, Now.AA)});
    // Fixed addresses are read in front of the loop, before it is known that the loop reads them.
    for (Block &B : Blocks)
      if (!readable(B.Root, B.Lo, B.Hi, Now) && !(Alike && fetched(W, B)))
        return no("state at an address that may not be read before the loop");
    for (Table &X : Tables)
      if (!readable(X.Root, 0, X.read(), Now))
        return no("a table that may be smaller than what is read of it");
    return true;
  }
  static bool strangers(N X, N Y, AAResults &AA) {
    Value *A = baseOf(X), *B = baseOf(Y);
    return A && B && AA.isNoAlias(MemoryLocation::getBeforeOrAfter(A), MemoryLocation::getBeforeOrAfter(B));
  }
  bool readable(N Root, int64_t Lo, int64_t Hi, const Around &Now) {
    Lin X = T.lin(Root);
    if (X.T.size() != 1 || X.T[0].first->K != Op::Sym || !X.T[0].second.isOne() || !X.T[0].first->V->getType()->isPointerTy())
      return false;
    if (X.C.getSignificantBits() > 48 || __builtin_add_overflow(Lo, X.C.getSExtValue(), &Lo) || __builtin_add_overflow(Hi, X.C.getSExtValue(), &Hi))
      return false;
    return Lo >= 0 && isDereferenceablePointer(X.T[0].first->V, APInt(64, Hi), SimplifyQuery(F.getDataLayout(), &Now.DT, nullptr, Now.L.getLoopPredecessor()->getTerminator()));
  }
  // The first turn reads all of this block that is looked at before the loop, if what it tests on the way there comes out as in the
  // other turns. `Fences` says what that is: the read in front of the loop asks for it first.
  bool fetched(Walker &W, const Block &B) {
    for (const Slot &S : Slots) {
      if (S.P)
        continue;
      auto [Root, Off] = T.split(S.At);
      if (Root != B.Root || Off + int64_t(S.Bytes) <= B.Lo || B.Hi <= Off)
        continue;
      auto It = W.Fetched.find(S.At);
      if (It == W.Fetched.end() || It->second.second < S.Bytes)
        return false;
      N All = T.num(1, 1);
      for (const Guard &G : ArrayRef(W.Guards).take_front(It->second.first))
        if (G.Kind == Guard::Fact) {
          if (G.X->Data)
            return false;
          N X = atFirst(G.X);
          All = T.both(Op::And, All, G.Is ? X : T.notOf(X));
        }
      if (All->isConst(0))
        return false;
      if (!All->isConst())
        Fences.push_back({Root, Off, Off + int64_t(S.Bytes), All});
    }
    return true;
  }
  N atFirst(N X) {
    DenseMap<N, N> Memo;
    return T.replace(X, [&](N Y) { return Y->K == Op::Turn ? T.num(Y->W, 0) : nullptr; }, Memo);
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

  // How each stream is read and written, by its smallest element. The one of the two that costs more.
  SmallVector<StreamAccessPlan, 8> access() const {
    SmallVector<std::array<unsigned, 2>, 8> Least(Streams.size(), {~0u, ~0u}); // read, written
    for (auto &[X, At] : Where)
      Least[At.first][0] = std::min(Least[At.first][0], X->W / 8);
    for (auto &[S, List] : Outs)
      for (const Out &X : List)
        Least[S][1] = std::min(Least[S][1], X.Val->W / 8);
    SmallVector<StreamAccessPlan, 8> R;
    for (unsigned I = 0; I < Streams.size(); ++I) {
      StreamAccessPlan P = classifyAccess(I, Streams[I], std::min(Least[I][0], Least[I][1]), /*Write=*/false);
      for (bool Write : {false, true})
        if (Least[I][Write] != ~0u)
          P.Strategy = std::max(P.Strategy, classifyAccess(I, Streams[I], Least[I][Write], Write).Strategy);
      R.push_back(P);
    }
    return R;
  }

  // The turn as numbered formulas, and everything else in terms of these numbers.
  struct Listing {
    SmallVector<N, 64> Order;
    DenseMap<N, unsigned> At;
    unsigned of(N X) {
      if (auto It = At.find(X); It != At.end())
        return It->second;
      for (N Y : X->A)
        of(Y);
      Order.push_back(X);
      return At[X] = Order.size() - 1;
    }
  };
  // `Names` says what the symbols are; without it they are only told apart.
  json::Object describe(function_ref<json::Value(const Value *)> Names, Summary *Keep = nullptr) const {
    Listing Li;
    auto Num = [&](N X) { return int64_t(Li.of(X)); };
    json::Object O;
    json::Array SlotsJ, StreamsJ, TablesJ, BlocksJ, ScratchJ, OutsJ, KeptJ, ApartJ, LateJ;
    for (const Slot &S : Slots) {
      json::Object X{{"first", Num(S.First)}, {"form", Num(S.Form)}, {"now", Num(S.Now)}};
      if (S.P)
        X["phi"] = int64_t(std::distance(S.P->getParent()->begin(), S.P->getIterator()));
      else
        X["at"] = Num(S.At), X["bytes"] = int64_t(S.Bytes);
      SlotsJ.push_back(std::move(X));
    }
    auto GuardsOf = [&](ArrayRef<Guard> List) {
      json::Array R;
      for (const Guard &G : List)
        R.push_back(json::Object{{"kind", G.Kind == Guard::Fact ? "fact" : G.Kind == Guard::Unsigned ? "unsigned" : "signed"}, {"node", Num(G.X)}, {"is", G.Is}});
      return R;
    };
    O["once"] = GuardsOf(Once), O["count"] = GuardsOf(Count), O["stop"] = GuardsOf(Stop);
    for (N X : Late)
      LateJ.push_back(Num(X));
    for (const Stream &S : Streams)
      StreamsJ.push_back(json::Object{{"root", Num(S.Root)}, {"stride", S.Stride}, {"lo", S.Lo}, {"hi", S.Hi}, {"reads", S.Reads}, {"writes", S.Writes}});
    for (const Table &X : Tables)
      TablesJ.push_back(json::Object{{"root", Num(X.Root)}, {"size", int64_t(X.Size)}});
    for (const Block &B : Blocks)
      BlocksJ.push_back(json::Object{{"root", Num(B.Root)}, {"lo", B.Lo}, {"hi", B.Hi}, {"writes", B.Written}});
    for (const Block &B : Scratch)
      ScratchJ.push_back(json::Object{{"root", Num(B.Root)}, {"lo", B.Lo}, {"hi", B.Hi}});
    for (auto &[S, List] : Outs) {
      json::Array E;
      for (const Out &X : List)
        E.push_back(json::Array{X.Off, Num(X.Val)});
      OutsJ.push_back(json::Object{{"stream", int64_t(S)}, {"elements", std::move(E)}});
    }
    for (const Cell &C : Kept)
      KeptJ.push_back(json::Object{{"root", Num(C.Root)}, {"off", C.Off}, {"now", Num(C.Val)}});
    for (const Pair &P : Apart)
      ApartJ.push_back(json::Array{int64_t(P.A), int64_t(P.B), P.Ask});
    O["slots"] = std::move(SlotsJ), O["late"] = std::move(LateJ), O["streams"] = std::move(StreamsJ), O["tables"] = std::move(TablesJ);
    O["blocks"] = std::move(BlocksJ), O["scratch"] = std::move(ScratchJ), O["outs"] = std::move(OutsJ), O["kept"] = std::move(KeptJ), O["apart"] = std::move(ApartJ);
    O["paged"] = Stop.empty() ? json::Value(nullptr) : json::Value(json::Array{int64_t(Paged), First});
    O["copy"] = Copy;
    if (!Callees.empty()) // a turn without calls has the text that it always had
      O["callees"] = json::Array(Callees);
    if (Lookahead) // the same for one that does not look ahead
      O["lookahead"] = int64_t(Lookahead);
    if (Names) { // values from outside that the loop uses, for whoever reads the loop on his own
      json::Array Live;
      for (auto &[V, X] : Outer)
        Live.push_back(json::Object{{"what", Names(V)}, {"node", Num(X)}});
      O["live"] = std::move(Live);
    }
    json::Array Nodes;
    unsigned Syms = 0;
    for (N X : Li.Order) {
      json::Array A, C;
      for (N Y : X->A)
        A.push_back(int64_t(Li.At[Y]));
      for (const APInt &Y : X->C)
        C.push_back(toString(Y, 10, false));
      json::Object E{{"op", opName(X->K, T.D)}, {"w", int64_t(X->W)}, {"a", std::move(A)}, {"c", std::move(C)}};
      if (X->K == Op::Sym)
        E["of"] = Names ? Names(X->V) : json::Value(int64_t(Syms++));
      Nodes.push_back(std::move(E));
    }
    O["nodes"] = std::move(Nodes);
    if (Keep)
      Keep->Listed = Li.At, Keep->Order = Li.Order;
    return O;
  }
  MapVector<Value *, N> Outer; // values from outside that the loop uses
  DenseMap<N, unsigned> Listed; // the numbers in `Text`
  SmallVector<N, 64> Order;
  std::string print() {
    std::string S;
    raw_string_ostream(S) << json::Value(describe(nullptr, this));
    return S;
  }
};

// All ways through a turn. The one that reads from most places that move is taken, and of those the shortest: a loop over data
// can often also do nothing with it, at the end of a file for example, and that is not what it is there for.
std::unique_ptr<Summary> understand(Terms &T, Function &F, Loop &L, AAResults &AA, DominatorTree &DT, std::string &Why, SmallVectorImpl<ReductionSlot> *Reduced = nullptr) {
  Why.clear();
  unsigned Size = 0;
  bool Writes = false;
  for (BasicBlock *B : L.blocks()) {
    Size += B->size();
    for (Instruction &I : *B)
      Writes |= isa<StoreInst>(I) || isa<MemIntrinsic>(I) || detail::writesThrough(I);
  }
  if (!Writes || Size > 1500) {
    Why = Writes ? "a large loop" : "writes nothing";
    return nullptr;
  }
  if (!L.getLoopPredecessor() || (!L.getLoopLatch() && !L.isInnermost())) {
    Why = L.getLoopLatch() ? "more than one way into the loop" : "more than one way back to the start of the loop";
    return nullptr;
  }
  if (Instruction *E = L.getLoopPredecessor()->getTerminator(); !isa<UncondBrInst>(E) && !(isa<CondBrInst>(E) && E->getSuccessor(0) != E->getSuccessor(1))) {
    Why = "the way into the loop is not a branch";
    return nullptr;
  }
  Walker W(T, F, L);
  std::unique_ptr<Summary> Best;
  auto Rank = [](const Summary &S) { return std::pair{-count_if(S.Streams, [](const Stream &X) { return X.Reads; }), long(S.Executed)}; };
  for (unsigned Try = 0; Try < 64; ++Try) {
    if (W.explain()) {
      auto S = std::make_unique<Summary>(W, Around{L, AA, DT});
      if (!S->ok()) {
        if (Why.empty())
          Why = S->Why;
      } else if (!Best || Rank(*S) < Rank(*Best))
        Best = std::move(S);
    } else {
      if (!W.Undecided && Why.empty())
        Why = W.Why;
      if (Reduced && Reduced->empty())
        Reduced->assign(W.Reductions.begin(), W.Reductions.end());
    }
    while (!W.Ways.empty() && W.Ways.back().second)
      W.Ways.pop_back();
    if (W.Ways.empty())
      break;
    W.Ways.back().second = 1;
  }
  if (Best)
    Why.clear();
  else if (Why.empty())
    Why = "no way through a turn can be repeated";
  return Best;
}

// -- formulas as code ---------------------------------------------------------------------------------------------

// Between `prepareLanes` and `lowerLanes` other loops of the function are rewritten, and what this loop uses may have got another name.
using Replaced = DenseMap<Value *, Value *>; // a value as it was when the loop was understood -> what stands for it now

// W turns at once. `Setup` stands in front of the fast loop, `B` in it.
struct Lanes {
  IR &Setup, &B;
  const Summary &S;
  unsigned W;
  using ByNode = std::function<Value *(N)>;
  using ByNumber = std::function<Value *(unsigned)>;
  ByNode Fixed;    // a number that does not change, made in front of the loop
  ByNumber Stream; // the address of byte 0 of a stream at the first of these turns
  ByNumber Look;   // the address of a table, in front of the loop
  Value *Time;                            // the first of these turns
  std::string Why;
  DenseMap<N, Value *> Memo;
  DenseMap<unsigned, SmallVector<Value *, 16>> Rows;

  Lanes(IR &Setup, IR &B, const Summary &S, unsigned W, ByNode Fixed, ByNumber Stream, ByNumber Look, Value *Time)
      : Setup(Setup), B(B), S(S), W(W), Fixed(std::move(Fixed)), Stream(std::move(Stream)), Look(std::move(Look)), Time(Time) {}

  Value *no(const Twine &X) {
    if (Why.empty())
      Why = X.str();
    return nullptr;
  }
  bool loose() const { return !S.Stop.empty(); }
  Value *at(Value *P, int64_t Off) { return Off ? B.CreateGEP(B.getInt8Ty(), P, B.getInt64(Off)) : P; }

  // Some bytes. When data can end the loop these may lie behind the end of an object, though never in a page without any
  // byte that the loop reads. LLVM IR has no such load, hence the assembly.
  // An ordinary load is frozen, here and everywhere else: the program may freeze what it reads, and the formulas do not say so. Bytes that were
  // never written, or that nobody needs, are then some number, and a larger number that they are a part of is one as well.
  Value *bytes(Value *P, unsigned Size) {
    Type *V = vec(B, Size, 8);
    if (!loose())
      return solid(B.CreateAlignedLoad(V, P, Align(1)));
    if (Size > 32 && Size % 32 == 0) {
      SmallVector<Value *, 8> Parts;
      for (unsigned I = 0; I < Size; I += 32)
        Parts.push_back(bytes(at(P, I), 32));
      return concatenateVectors(B, Parts);
    }
    if (Size != 16 && Size != 32)
      return no("a block of an odd size, and data can end the loop");
    return peek(P, Size);
  }
  // 4, 8, 16 or 32 bytes. Of 4 and 8 this is a whole register, with zeros behind them.
  Value *peek(Value *P, unsigned Size) {
    // That it reads memory is not enough: only what has an effect stays behind every store and test that it stands behind. The scheduler of LLVM 23.1
    // moved the assembly in front of a store without that.
    const char *Text = Size == 32 ? "vmovdqu $0, ymmword ptr $1" : Size == 16 ? "vmovdqu $0, xmmword ptr $1" : Size == 8 ? "vmovq $0, qword ptr $1" : "vmovd $0, dword ptr $1";
    auto *Ty = FunctionType::get(vec(B, std::max(Size, 16u), 8), {B.getPtrTy()}, false);
    CallInst *C = B.CreateCall(Ty, InlineAsm::get(Ty, Text, "=x,*m,~{memory},~{dirflag},~{fpsr},~{flags}", /*hasSideEffects=*/true, false, InlineAsm::AD_Intel), {P});
    C->addParamAttr(0, Attribute::get(B.getContext(), Attribute::ElementType, vec(B, Size, 8)));
    C->setDoesNotThrow();
    C->addFnAttr(Attribute::WillReturn);
    return C;
  }
  // Bytes that nobody needs are poison after `mix`. In a larger number they would spoil the bytes beside them, which are separate numbers for the
  // program: `solid` comes before every step from bytes to larger numbers.
  Value *solid(Value *V) { return B.CreateFreeze(V); }
  // Does the program read this number in one piece? If not, a part of it may be poison.
  bool whole(N X) const {
    return X->W == 8 || all_of(S.Sizes, [&](unsigned Size) { return Size >= X->W; });
  }
  Value *mix(Value *X, Value *Y, function_ref<int(int)> From, unsigned Size) {
    SmallVector<int, 64> M;
    for (unsigned I = 0; I < Size; ++I)
      M.push_back(From(I));
    return B.CreateShuffleVector(X, Y ? Y : PoisonValue::get(X->getType()), M);
  }

  // -- frames: what a turn reads or writes of a stream, `P` bytes per turn, `E` bytes in each element

  // Unpack: registers i and i + n/2 are interleaved, `Rounds` times.
  void weave(SmallVectorImpl<Value *> &R, unsigned E, unsigned Rounds) {
    unsigned Half = R.size() / 2, Size = cast<FixedVectorType>(R[0]->getType())->getNumElements(), Per = 16 / E;
    for (; Rounds; --Rounds) {
      SmallVector<Value *, 16> New;
      for (unsigned I = 0; I < Half; ++I)
        for (unsigned High : {0u, 1u})
          New.push_back(mix(R[I], R[I + Half], [&](int K) {
            unsigned Lane = K / 16, U = (K % 16) / E, Byte = K % E; // element U of this half comes from one of the two
            return int((U % 2 ? Size : 0) + Lane * 16 + (U / 2 + High * Per / 2) * E + Byte);
          }, Size));
      R.assign(New.begin(), New.end());
    }
  }

  DenseMap<N, Value *> Fetched;
  int64_t Low = INT64_MAX, High = INT64_MIN; // what a block reads of the paged stream

  // All loads of one stream that a block needs.
  bool fetch(unsigned I, SmallVector<std::pair<int64_t, N>, 8> Need) {
    const auto &St = S.Streams[I];
    int64_t Step = St.Stride, Width = std::abs(Step);
    Value *Base = Stream(I);
    llvm::sort(Need, [](auto &X, auto &Y) { return X.first != Y.first ? X.first < Y.first : X.second->W < Y.second->W; });
    for (auto &[Off, X] : Need)
      Low = std::min(Low, Off), High = std::max(High, Off + X->W / 8 + (W - 1) * Step);
    SmallVector<std::pair<int64_t, N>, 8> Rest;
    for (auto &[Off, X] : Need) {
      const AccessStrategy How = classifyAccess(I, St, X->W / 8, /*Write=*/false).Strategy;
      if (How == AccessStrategy::FrameWeave)
        Rest.push_back({Off, X});
      if (How == AccessStrategy::GatherScatter && !gather(Base, Step, {Off, X}))
        return false;
      if (How != AccessStrategy::Contiguous)
        continue;
      Value *V = bytes(at(Base, Step > 0 ? Off : Off + (W - 1) * Step), W * Width);
      if (!V)
        return false;
      V = B.CreateBitCast(V, vec(B, W, X->W));
      Fetched[X] = Step > 0 ? V : B.CreateVectorReverse(V);
    }
    for (unsigned From = 0; From < Rest.size();) {
      int64_t Lo = Rest[From].first, Hi = Lo;
      unsigned To = From;
      for (; To < Rest.size() && std::max<int64_t>(Hi, Rest[To].first + Rest[To].second->W / 8) - Lo <= Width; ++To)
        Hi = std::max<int64_t>(Hi, Rest[To].first + Rest[To].second->W / 8);
      if (To == From)
        return no("an element that is larger than a step");
      if (!frame(Base, Lo, Hi - Lo, Width, ArrayRef(Rest).slice(From, To - From)))
        return false;
      From = To;
    }
    return true;
  }
  // One number of each turn, and no byte beside it. Numbers of 4 and 8 bytes come with vpgatherdd and vpgatherdq, 32 bytes at a time, and smaller
  // ones with a load each. tools/pare_opt_x86_ext/strided_isa.py has the meaning of the first two.
  bool gather(Value *Base, int64_t Step, std::pair<int64_t, N> Need) {
    auto [Off, X] = Need;
    const unsigned Size = X->W / 8;
    if (loose()) {
      // A turn that the loop never gets to may lie in a page that is not there. So no vpgatherdd, whose lanes LLVM could take for ordinary loads, but one load in
      // assembly for each turn: exactly the bytes of the element. `fetch` has counted all of them, up to the last turn, to what the block looks at. `PageBounds::safe`, the
      // test in front of the block and the proof `page` are about these numbers, whatever the size of a load is.
      if (Step <= 0 || Size > Step || (Size != 4 && Size != 8) || X->W != 8 * Size)
        return no("parts of large or backward elements");
      Fetched[X] = laneByLane(Base, Step, Off, Size);
      return true;
    }
    if (Size > std::abs(Step))
      return no("an element that is larger than a step");
    if (X->W % 8 || !isPowerOf2_32(Size) || Size > 8)
      return no("an element of an odd size");
    if (Size < 4 || !whole(X)) {
      // One freeze for all lanes together, see `freezeLanes`. Bytes that the program reads one by one have to be frozen before they are one number.
      const bool Together = whole(X);
      Value *V = PoisonValue::get(vec(B, W, X->W));
      for (unsigned L = 0; L < W; ++L) {
        Value *P = at(Base, Off + L * Step);
        Value *One = Together ? B.CreateAlignedLoad(B.getIntNTy(X->W), P, Align(1)) : B.CreateBitCast(solid(B.CreateAlignedLoad(vec(B, Size, 8), P, Align(1))), B.getIntNTy(X->W));
        V = B.CreateInsertElement(V, One, L);
      }
      Fetched[X] = Together ? freezeLanes(B, V) : V;
      return true;
    }
    const unsigned Each = std::min(W, 32 / Size);
    Type *Some = vec(B, Each, X->W);
    SmallVector<Constant *, 8> Far;
    for (unsigned L = 0; L < Each; ++L)
      Far.push_back(ConstantInt::getSigned(B.getInt32Ty(), L * Step));
    const Intrinsic::ID Id = Size == 8 ? Intrinsic::x86_avx2_gather_d_q_256 : Each == 8 ? Intrinsic::x86_avx2_gather_d_d_256 : Intrinsic::x86_avx2_gather_d_d;
    SmallVector<Value *, 8> Parts;
    for (unsigned L = 0; L < W; L += Each)
      Parts.push_back(solid(B.CreateIntrinsic(Id, {}, {Constant::getNullValue(Some), at(Base, Off + L * Step), ConstantVector::get(Far), Constant::getAllOnesValue(Some), B.getInt8(1)})));
    Fetched[X] = Parts.size() == 1 ? Parts[0] : concatenateVectors(B, Parts);
    return true;
  }
  // `Size` bytes, 4 or 8, of each turn. The registers are put together in pairs: vpunpckldq, vpunpcklqdq, vinserti128.
  Value *laneByLane(Value *Base, int64_t Step, int64_t Off, unsigned Size) {
    SmallVector<Value *, 32> Row;
    for (unsigned L = 0; L < W; ++L) // frozen: LLVM promises nothing about what assembly returns
      Row.push_back(B.CreateBitCast(solid(peek(at(Base, Off + L * Step), Size)), vec(B, 16 / Size, 8 * Size)));
    for (unsigned Has = 1; Row.size() > 1; Has *= 2) { // so many elements at the beginning of each of them
      SmallVector<Value *, 32> Next;
      for (unsigned I = 0; I < Row.size(); I += 2) {
        const unsigned Wide = cast<FixedVectorType>(Row[I]->getType())->getNumElements(), Get = std::max(Wide, 2 * Has);
        SmallVector<int, 32> From(Get, PoisonMaskElem);
        for (unsigned K = 0; K < Has; ++K)
          From[K] = int(K), From[Has + K] = int(Wide + K);
        Next.push_back(B.CreateShuffleVector(Row[I], Row[I + 1], From));
      }
      Row = std::move(Next);
    }
    return Row[0];
  }
  bool gatherAll(Value *Base, int64_t Step, ArrayRef<std::pair<int64_t, N>> Need, const char *Else) {
    if (loose())
      return no(Else);
    return all_of(Need, [&](const auto &X) { return gather(Base, Step, X); });
  }
  bool frame(Value *Base, int64_t Lo, unsigned Span, unsigned Step, ArrayRef<std::pair<int64_t, N>> Need) {
    unsigned E = 8;
    for (auto &[Off, X] : Need)
      E = std::min(E, X->W / 8);
    for (auto &[Off, X] : Need)
      if ((Off - Lo) % E || X->W / 8 % E)
        E = 1;
    unsigned P = PowerOf2Ceil(Step), Count = P / E, Total = (W - 1) * Step + Span;
    bool Wide = W * E == 32, Narrow = W * E == 16;
    if (Count == 1)
      return gatherAll(Base, Step, Need, "an element with a gap behind it");
    SmallVector<Value *, 16> Units(Count, nullptr);
    if ((Wide || Narrow) && P <= 16) {
      // Half a register holds 16 / P turns. In wide registers the upper halves hold the second half of the turns.
      unsigned T = 16 / P, Regs = Count;
      if (Total < 16)
        return gatherAll(Base, Step, Need, "a short block");
      SmallVector<Value *, 16> R;
      auto Lane = [&](unsigned C) -> Value * {
        int64_t A = C * T * Step, Shift = std::max<int64_t>(A + 16 - Total, 0);
        Value *V = bytes(at(Base, Lo + A - Shift), 16);
        if (!V || (Step == P && !Shift))
          return V;
        return mix(V, nullptr, [&](int K) { return K % P < Span ? int(Shift + K / P * Step + K % P) : -1; }, 16);
      };
      for (unsigned I = 0; I < Regs; ++I) {
        Value *V = Lane(I), *U = Wide && V ? Lane(I + Regs) : nullptr;
        if (!V || (Wide && !U))
          return false;
        R.push_back(Wide ? mix(V, U, [](int K) { return K; }, 32) : V);
      }
      if (Count == 2) {
        for (unsigned K : {0u, 1u})
          Units[K] = mix(R[0], R[1], [&](int I) {
            unsigned U = (I % 16) / E, Per = 16 / E;
            return int((U >= Per / 2 ? W * E : 0) + I / 16 * 16 + (U % (Per / 2) * 2 + K) * E + I % E);
          }, W * E);
      } else {
        weave(R, E, Log2_32(16 / E));
        Units.assign(R.begin(), R.end());
      }
      for (Value *&U : Units)
        U = B.CreateBitCast(U, vec(B, W, 8 * E));
    } else {
      if (P > 8)
        return gatherAll(Base, Step, Need, "frames of 16 bytes in a block of this size");
      Value *V = bytes(at(Base, Lo), Total);
      if (!V)
        return false;
      if (Step != P || Total != W * P)
        V = solid(mix(V, nullptr, [&](int K) { return K % P < Span ? int(K / P * Step + K % P) : -1; }, W * P));
      V = B.CreateBitCast(V, vec(B, W, 8 * P));
      for (unsigned K = 0; K < Count; ++K)
        Units[K] = B.CreateTrunc(K ? B.CreateLShr(V, ConstantInt::get(V->getType(), 8 * E * K)) : V, vec(B, W, 8 * E));
    }
    for (auto &[Off, X] : Need) {
      Value *V = nullptr;
      for (unsigned K = 0; K < X->W / 8 / E; ++K) {
        Value *U = Units[(Off - Lo) / E + K];
        if (X->W == 8 * E) {
          V = U;
          break;
        }
        U = B.CreateZExt(U, vec(B, W, X->W));
        if (K)
          U = B.CreateShl(U, ConstantInt::get(U->getType(), 8 * E * K));
        V = V ? B.CreateOr(V, U) : U;
      }
      Fetched[X] = V;
    }
    return true;
  }

  // One entry of a table for each lane. With T the rows of 16 entries, entry i is T[0][i % 16] ^ D[1][i % 16] ^ .. ^ D[i / 16][i % 16]
  // where D[j] = T[j] ^ T[j - 1], and vpshufb gives 0 for the rows behind i / 16 because i - 16 j is negative there.
  Value *lookup(N X) {
    auto [I, Index] = S.Looks.lookup(X);
    Value *V = get(Index);
    if (!V)
      return nullptr;
    unsigned Size = S.Tables[I].Size, Count = divideCeil(Size, 16), Width = W >= 32 ? 32 : 16;
    if (W > 32)
      return no("too many lanes for a table");
    auto &R = Rows[I];
    if (R.empty()) {
      Value *P = Look(I);
      SmallVector<Value *, 16> Raw;
      for (unsigned J = 0; J < Count; ++J) {
        unsigned Read = S.Tables[I].read(), Shift = 16 * J + 16 > Read ? 16 * J + 16 - Read : 0;
        Value *Row = Setup.CreateFreeze(Setup.CreateAlignedLoad(vec(Setup, 16, 8), Setup.CreateGEP(Setup.getInt8Ty(), P, Setup.getInt64(16 * J - Shift)), Align(1)));
        SmallVector<int, 32> M;
        for (unsigned K = 0; K < Width; ++K)
          M.push_back(K % 16 + Shift < 16 ? int(K % 16 + Shift) : -1);
        Raw.push_back(Setup.CreateFreeze(Setup.CreateShuffleVector(Row, M))); // once: two rows have to agree about an entry that was never written
      }
      for (unsigned J = 0; J < Count; ++J)
        R.push_back(J % 8 ? Setup.CreateXor(Raw[J], Raw[J - 1]) : Raw[J]);
    }
    if (W < 16)
      V = solid(mix(V, nullptr, [&](int K) { return K < int(W) ? K : -1; }, 16));
    auto Part = [&](unsigned From) {
      Value *Y = From ? B.CreateXor(V, ConstantInt::get(V->getType(), 128)) : V, *Z = nullptr;
      for (unsigned J = From; J < std::min(From + 8, Count); ++J) {
        Value *At = J == From ? Y : B.CreateSub(Y, ConstantInt::get(V->getType(), 16 * (J - From)));
        Value *G = B.CreateIntrinsic(Width == 32 ? Intrinsic::x86_avx2_pshuf_b : Intrinsic::x86_ssse3_pshuf_b_128, {}, {R[J], At});
        Z = Z ? B.CreateXor(Z, G) : G;
      }
      return Z;
    };
    Value *Z = Part(0);
    if (Count > 8)
      Z = B.CreateSelect(B.CreateICmpSLT(V, ConstantInt::get(V->getType(), 0)), Part(8), Z);
    return W < 16 ? mix(Z, nullptr, [](int K) { return K; }, W) : Z;
  }

  // A piece of a number that no lane fits is kept in the next larger lane, with zeros on top.
  static unsigned lane(unsigned W) { return W == 1 ? 1 : std::max(8u, unsigned(PowerOf2Ceil(W))); }
  static bool odd(N X) { return lane(X->W) != X->W; }
  Value *piece(N X) {
    unsigned R = lane(X->W);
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
      unsigned Size = lane(X->A[0]->W);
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

  Value *get(N X) {
    if (Value *V = Memo.lookup(X))
      return V;
    Value *V;
    if (X->isConst())
      V = ConstantInt::get(vec(B, W, lane(X->W)), X->C[0].zext(lane(X->W)));
    else if (X->fixed())
      V = Setup.CreateVectorSplat(W, Setup.CreateZExt(Fixed(X), Setup.getIntNTy(lane(X->W))));
    else if (X->K == Op::Turn && !odd(X)) {
      SmallVector<Constant *, 32> C;
      for (unsigned I = 0; I < W; ++I)
        C.push_back(ConstantInt::get(B.getIntNTy(X->W), I));
      V = B.CreateAdd(B.CreateVectorSplat(W, B.CreateTrunc(Time, B.getIntNTy(X->W))), ConstantVector::get(C));
    } else if (X->K == Op::Load)
      V = odd(X) ? nullptr : X->A[0]->Data ? lookup(X) : Fetched.lookup(X);
    else if (odd(X) || any_of(X->A, odd)) {
      if (!(V = piece(X)))
        return nullptr;
    } else {
      for (N Y : X->A)
        if (!get(Y))
          return nullptr;
      V = Maker{B, W, S.T.D}(X, [&](N Y) { return get(Y); });
    }
    if (!V)
      return no("a value that has no form in lanes");
    return Memo[X] = V;
  }

  // Everything that a block reads. After it `Low` and `High` are known.
  bool begin() {
    SmallVector<N, 32> Work;
    SmallPtrSet<N, 32> Seen;
    for (auto &[I, List] : S.Outs)
      for (const Out &O : List)
        Work.push_back(O.Val);
    for (const Guard &G : S.Stop)
      Work.push_back(G.X);
    MapVector<unsigned, SmallVector<std::pair<int64_t, N>, 8>> Need;
    SmallVector<N, 16> Loads;
    while (!Work.empty()) {
      N X = Work.pop_back_val();
      if (!Seen.insert(X).second)
        continue;
      if (X->K == Op::Load && !X->A[0]->Data) {
        Loads.push_back(X);
        continue;
      }
      if (X->K == Op::Load)
        if (auto It = S.Looks.find(X); It == S.Looks.end())
          return no("a table that was not looked at before");
        else
          Work.push_back(It->second.second);
      else
        append_range(Work, X->A);
    }
    llvm::sort(Loads, [](N X, N Y) { return X->Id < Y->Id; });
    for (N X : Loads) {
      auto It = S.Where.find(X);
      if (It == S.Where.end())
        return no("a load that was not looked at before");
      Need[It->second.first].push_back({It->second.second, X});
    }
    for (auto &[I, List] : Need)
      if (!fetch(I, List))
        return false;
    return true;
  }
  // Does data end the loop in one of these turns? Null if it cannot. Look at `Why`.
  Value *stops() {
    Value *Any = nullptr;
    for (const Guard &G : S.Stop) {
      Value *V = get(G.X);
      if (!V)
        return nullptr;
      if (G.Is)
        V = B.CreateNot(V);
      Any = Any ? B.CreateOr(Any, V) : V;
    }
    return Any ? B.CreateICmpNE(B.CreateBitCast(Any, B.getIntNTy(W)), B.getIntN(W, 0)) : nullptr;
  }
  // The values first, then the stores: a block reads everything before it writes.
  bool finish() {
    SmallVector<SmallVector<Value *, 8>, 2> Values;
    for (auto &[I, List] : S.Outs) {
      Values.emplace_back();
      for (const Out &O : List) {
        Values.back().push_back(get(O.Val));
        if (!Values.back().back())
          return false;
      }
    }
    for (unsigned K = 0; K < S.Outs.size(); ++K)
      if (!put(S.Outs[K].first, S.Outs[K].second, Values[K]))
        return false;
    return true;
  }
  // Each number of each turn by itself. What lies between them may belong to another thread, so it is not enough to write back what was there: no
  // vector is stored here, and no vpmaskmov either.
  bool scatter(Value *Base, int64_t Step, ArrayRef<Out> List, ArrayRef<Value *> V) {
    for (unsigned L = 0; L < W; ++L)
      for (unsigned K = 0; K < List.size(); ++K) // how the program's own store is aligned is not known here, and 1 divides everything
        B.CreateAlignedStore(B.CreateExtractElement(V[K], L), at(Base, List[K].Off + L * Step), Align(1));
    return true;
  }
  bool put(unsigned I, ArrayRef<Out> List, SmallVector<Value *, 8> V) {
    int64_t Step = S.Streams[I].Stride, Lo = List[0].Off;
    Value *Base = Stream(I);
    unsigned Width = std::abs(Step), E = List[0].Val->W / 8, P = PowerOf2Ceil(Width), Count = P / E;
    auto Store = [&](Value *X, int64_t Off) { B.CreateAlignedStore(X, at(Base, Lo + Off), Align(1)); };
    const AccessStrategy How = classifyAccess(I, S.Streams[I], E, /*Write=*/true).Strategy;
    if (How == AccessStrategy::Contiguous) {
      Store(Step > 0 ? V[0] : B.CreateVectorReverse(V[0]), Step > 0 ? 0 : (W - 1) * Step);
      return true;
    }
    if (How == AccessStrategy::GatherScatter)
      return scatter(Base, Step, List, V);
    unsigned T = 16 / P, Total = W * Width;
    SmallVector<Value *, 32> Parts; // 16 bytes each, in the order of the turns
    if (W * E == 32 || W * E == 16) {
      unsigned Size = W * E;
      SmallVector<Value *, 16> R;
      for (unsigned K = 0; K < Count; ++K)
        R.push_back(K < V.size() ? B.CreateBitCast(V[K], vec(B, Size, 8)) : PoisonValue::get(vec(B, Size, 8)));
      weave(R, E, Log2_32(Count));
      for (unsigned Upper = 0; Upper < Size / 16; ++Upper)
        for (Value *X : R)
          Parts.push_back(Size == 16 ? X : mix(X, nullptr, [&](int K) { return K + 16 * Upper; }, 16));
    } else {
      if (P > 8 || W * P < 16)
        return no("writes too little or too much at once");
      Value *All = nullptr;
      for (unsigned K = 0; K < V.size(); ++K) {
        Value *X = B.CreateZExt(solid(V[K]), vec(B, W, 8 * P));
        if (K)
          X = B.CreateShl(X, ConstantInt::get(X->getType(), 8 * E * K));
        All = All ? B.CreateOr(All, X) : X;
      }
      All = B.CreateBitCast(All, vec(B, W * P, 8));
      if (Width == P) {
        Store(All, 0);
        return true;
      }
      for (unsigned K = 0; K < W * P / 16; ++K)
        Parts.push_back(mix(All, nullptr, [&](int X) { return X + 16 * K; }, 16));
    }
    unsigned Bytes = T * Width; // of each part
    for (unsigned K = 0; K < Parts.size(); ++K) {
      Value *X = Parts[K];
      if (Width != P)
        X = mix(X, nullptr, [&](int J) { return J < int(Bytes) ? int(J / Width * P + J % Width) : -1; }, 16);
      if (K * Bytes + 16 <= Total) { // the next part writes over what is too much
        Store(X, K * Bytes);
        continue;
      }
      for (unsigned At = 0; At < Bytes;) { // the last one must not be too much
        unsigned Size = PowerOf2Ceil(Bytes - At + 1) / 2;
        Size = std::min(Size, At ? 1u << countr_zero(At) : 16u);
        Value *Y = B.CreateBitCast(X, vec(B, 16 / Size, 8 * Size));
        Store(B.CreateExtractElement(Y, At / Size), K * Bytes + At);
        At += Size;
      }
    }
    return true;
  }
};

bool fits(const TargetFeatures &Has, const Summary &S) {
  bool Fma = false;
  SmallVector<N, 32> Work(S.Late.begin(), S.Late.end()); // all that becomes code
  SmallPtrSet<N, 32> Seen;
  for (auto &[I, List] : S.Outs)
    for (const Out &O : List)
      Work.push_back(O.Val);
  for (auto *List : {&S.Stop, &S.Once, &S.Count})
    for (const Guard &G : *List)
      Work.push_back(G.X);
  for (const Slot &X : S.Slots)
    Work.push_back(X.Now);
  for (const Cell &X : S.Kept)
    Work.push_back(X.Val);
  while (!Work.empty())
    if (N X = Work.pop_back_val(); X && Seen.insert(X).second)
      Fma |= X->K == Op::FMA, append_range(Work, X->A);
  return Has.has(Feat_AVX2) && (!Fma || Has.has(Feat_FMA));
}

// -- the program --------------------------------------------------------------------------------------------------

// The turns that all counting conditions allow, without the last few if a turn looks ahead: those stay with the loop. The clamp keeps sizes from wrapping: all
// steps together are less than 2^63 bytes.
Value *turnsOf(IR &B, const Summary &S, Scalars &At) {
  const bool Long = any_of(S.Streams, [](const Stream &X) { return std::abs(X.Stride) > 64; });
  static_assert(kLongestStep <= 1 << 12);
  Value *Turns = B.getInt64(int64_t(1) << (Long ? 50 : 56));
  for (const Guard &G : S.Count)
    Turns = B.CreateBinaryIntrinsic(Intrinsic::umin, Turns, turnsUntil(B, At, G));
  return S.Lookahead ? B.CreateBinaryIntrinsic(Intrinsic::usub_sat, Turns, B.getInt64(S.Lookahead)) : Turns;
}

// Raw trip-count precheck emitted FIRST before `turnsOf`'s min-chains, overflow guards, divisions, or non-bound loads.
// Whenever this returns false, at least one `Guard::Fact` bound in `S.Count` allows fewer than `Least + S.Lookahead` turns,
// so `turnsOf` would be `< Least`. Whenever it returns true, `evis.count` still computes full `turnsOf` before entering `Ask`.
// Prefers register-only bounds (no `Op::Init`/`Op::Load`) so short runs avoid memory loads whenever a register bound exists.
Value *longEnough(IR &B, const Summary &S, Scalars &At, uint64_t Least) {
  auto Cheap = [](N X) {
    SmallPtrSet<N, 16> Seen;
    for (SmallVector<N, 16> Todo{X}; !Todo.empty();) {
      N Y = Todo.pop_back_val();
      if (!Seen.insert(Y).second)
        continue;
      if (Y->K == Op::Init || Y->K == Op::Load)
        return false;
      append_range(Todo, Y->A);
    }
    return true;
  };
  auto SymCount = [](N X) {
    SmallPtrSet<N, 16> Seen;
    SmallPtrSet<const Value *, 8> Syms;
    for (SmallVector<N, 16> Todo{X}; !Todo.empty();) {
      N Y = Todo.pop_back_val();
      if (!Seen.insert(Y).second)
        continue;
      if (Y->K == Op::Sym)
        Syms.insert(Y->V);
      append_range(Todo, Y->A);
    }
    return Syms.size();
  };
  Formulas &T = At.T;
  const unsigned __int128 Need = static_cast<unsigned __int128>(Least) + S.Lookahead;
  struct Raw {
    N Span;
    uint64_t Far;
    bool RegisterOnly;
    bool TwoSyms;
  };
  SmallVector<Raw, 4> Bounds;
  for (const Guard &G : S.Count) {
    if (G.Kind != Guard::Fact)
      continue;
    const bool Equal = G.X->K == Op::Eq;
    N X = G.X->A[0], Y = Equal ? T.num(X->W, 0) : G.X->A[1];
    if (G.X->K == Op::SLt) {
      N Zero = T.num(APInt::getSignMask(X->W));
      X = T.add(X, Zero), Y = T.add(Y, Zero);
    }
    const auto [A, DA] = *T.moves(X);
    const auto [C, DC] = *T.moves(Y);
    const bool Up = DA.isZero() ? DC.isNegative() : !DA.isNegative();
    const APInt &D = DA.isZero() ? DC : DA;
    if (D.isZero() || (!Equal && Up != G.Is))
      continue;
    const unsigned __int128 Far = (Equal ? Need : Need - 1) * D.abs().getZExtValue() + (!Equal && G.Is);
    N Span = Up ? T.sub(C, A) : T.sub(A, C);
    if (Span->isConst() || Far >> X->W)
      continue;
    // A primary trip bound between two runtime values (e.g. idx != end or idx < end) references >= 2 distinct
    // symbols; a secondary single-IV wrap bound (e.g. (u32)(idx - 1) != 0) references only 1 symbol and is still
    // checked inside `evis.count` by `turnsOf`.
    Bounds.push_back({Span, uint64_t(Far), Cheap(Span), SymCount(Span) >= 2});
  }
  if (Bounds.empty())
    return nullptr;
  const bool AnyReg = any_of(Bounds, [](const Raw &R) { return R.RegisterOnly; });
  const bool AnyTwo = any_of(Bounds, [&](const Raw &R) { return (!AnyReg || R.RegisterOnly) && R.TwoSyms; });
  Value *Ok = nullptr;
  for (const Raw &R : Bounds) {
    if ((AnyReg && !R.RegisterOnly) || (AnyTwo && !R.TwoSyms))
      continue;
    Value *Is = B.CreateICmpUGE(At(R.Span), ConstantInt::get(B.getContext(), APInt(R.Span->W, R.Far)));
    Ok = Ok ? B.CreateAnd(Ok, Is) : Is;
  }
  return Ok;
}

struct Conditions {
  Value *Ok, *Distance = nullptr, *Size = nullptr; // the last two for a copy: from source to target, and bytes
};
// Everything that has to be true once, for `Turns` >= 1 turns.
Conditions conditions(IR &B, const Summary &S, Scalars &Now, Value *Turns, unsigned Width) {
  Conditions R;
  Value *&Ok = R.Ok = B.getTrue();
  for (const Guard &G : S.Once) {
    Value *V = Now(G.X);
    Ok = B.CreateAnd(Ok, G.Is ? V : B.CreateNot(V));
  }
  // The bytes of each area that these turns touch.
  SmallVector<std::pair<Value *, Value *>, 12> Areas;
  Value *Before = B.CreateSub(Turns, B.getInt64(1));
  for (const Stream &X : S.Streams) {
    Value *Far = B.CreateMul(Before, B.getInt64(std::abs(X.Stride))), *From = B.CreateAdd(Now(X.Root), B.getInt64(X.Lo));
    Areas.push_back({X.Stride > 0 ? From : B.CreateSub(From, Far), B.CreateAdd(Far, B.getInt64(X.Hi - X.Lo))});
  }
  for (const Table &X : S.Tables)
    Areas.push_back({Now(X.Root), B.getInt64(X.read())});
  for (auto *List : {&S.Blocks, &S.Scratch})
    for (const Block &X : *List)
      Areas.push_back({B.CreateAdd(Now(X.Root), B.getInt64(X.Lo)), B.getInt64(X.Hi - X.Lo)});
  unsigned Target = S.Outs[0].first, Source = Width ? 0 : S.Where.lookup(S.Outs[0].second[0].Val).first;
  for (const Summary::Pair &P : S.Apart) {
    if (!Width && ((P.A == Target && P.B == Source) || (P.B == Target && P.A == Source)))
      continue; // the copy kernel asks for less
    if (P.Ask)
      Ok = B.CreateAnd(Ok, emitApart(B, Areas[P.A].first, Areas[P.A].second, Areas[P.B].first, Areas[P.B].second));
  }
  if (!Width) {
    // Each turn reads its element before it writes: with a distance of at least one element that is a copy byte by byte.
    R.Distance = B.CreateSub(Areas[Target].first, Areas[Source].first), R.Size = Areas[Target].second;
    Ok = B.CreateAnd(Ok, B.CreateICmpUGE(R.Distance, B.getInt64(S.Streams[Source].Stride)));
    Ok = B.CreateAnd(Ok, B.CreateICmpULE(R.Distance, B.CreateNot(R.Size)));
  }
  return R;
}
// What can only be asked by looking at memory that the first turn reads.
Value *late(IR &B, const Summary &S, Scalars &There) {
  Value *Ok = B.getTrue();
  for (N X : S.Late)
    Ok = B.CreateAnd(Ok, There(X));
  return Ok;
}

// Would a block of W turns be possible? Tried in a function of its own, because nothing may be half done in the real one. Says what such a block reads of
// the paged stream.
std::optional<PageBounds> rehearse(const Summary &S, unsigned Width, std::string &Why) {
  LLVMContext &C = S.F.getContext();
  Module Scratch("scratch", C);
  Scratch.setDataLayout(S.F.getParent()->getDataLayout());
  Function *G = Function::Create(FunctionType::get(Type::getVoidTy(C), {PointerType::get(C, 0), Type::getInt64Ty(C)}, false), GlobalValue::ExternalLinkage, "f", Scratch);
  IR A(BasicBlock::Create(C, "", G)), B(BasicBlock::Create(C, "", G));
  Lanes Try(A, B, S, Width, [&](N X) { return A.CreateTrunc(G->getArg(1), A.getIntNTy(X->W)); }, [&](unsigned) { return G->getArg(0); },
            [&](unsigned) { return G->getArg(0); }, G->getArg(1));
  if (!(Try.begin() && (Try.stops() || Try.Why.empty()) && Try.finish())) {
    Why = Try.Why;
    return std::nullopt;
  }
  return PageBounds{S.Paged, Try.Low, S.FirstMin, S.First, Try.High};
}

// May a loop be cloned for a bounded scalar page-boundary bridge? As `LoopGuard::canPeelLoop`, plus `invoke` to a landing pad.
bool copyable(const Loop &L) {
  return all_of(L.blocks(), [](const BasicBlock *B) {
    const Instruction *End = B->getTerminator();
    if (B->isEHPad() || B->hasAddressTaken() || !isa<UncondBrInst, CondBrInst, SwitchInst, InvokeInst>(End) ||
        (isa<InvokeInst>(End) && !isa<LandingPadInst>(cast<InvokeInst>(End)->getUnwindDest()->getFirstNonPHIIt())))
      return false;
    return none_of(*B, [](const Instruction &I) {
      auto *C = dyn_cast<CallBase>(&I);
      return I.getType()->isTokenTy() || isa<AllocaInst>(I) || (C && (C->cannotDuplicate() || C->isConvergent()));
    });
  });
}

// Put the fast loop in front of the loop. `Width` = 0: the copy kernel. `Least`: with fewer turns than this the loop stays as it is.
bool lower(Summary &S, LoopSite &Site, unsigned Width, int64_t Least, const Replaced &Now) {
  Function &F = S.F;
  Loop &L = Site.L;
  LLVMContext &C = F.getContext();
  Terms &T = S.T;
  if (!fits(Site.Features, S))
    return Site.fail("the processor lacks AVX2 or FMA");
  if (!S.Reductions.empty())
    return Site.fail("a reduction, and no block computes one yet");
  if (Width == 0 && !S.Copy)
    return Site.fail("not a copy");
  if (Width && (!isPowerOf2_32(Width) || Width < 4 || Width > 32))
    return Site.fail("no such number of lanes");
  if (!L.getLoopPredecessor())
    return Site.fail("more than one way into the loop");
  for (PHINode &P : L.getHeader()->phis())
    if (none_of(S.Slots, [&](const Slot &X) { return X.P == &P; }))
      return Site.fail("the loop is another one than when it was understood");
  PageBounds Reads;
  if (Width) {
    std::string Why;
    auto Block = rehearse(S, Width, Why);
    if (!Block)
      return Site.fail(Why);
    Reads = *Block;
    if (!S.Stop.empty() && !Reads.safe())
      return Site.fail(Reads.Low < Reads.FirstMin ? "data can end the loop before it reads the lowest byte of a block" : "data can end the loop, and a block reads too far from what a turn reads for certain");
  }
  Least = std::max<int64_t>(Least, Width ? Width : 16); // a block needs as many, and the copy kernel was measured from there on

  // Speculative early-exit loops cross 4 KB page boundaries via a bounded scalar bridge (cloned from L) and re-enter the vector loop on the next page.
  const bool MultiPage = Width && !S.Stop.empty() && copyable(L);
  struct ExitPhi {
    PHINode *P;
    BasicBlock *From;
    Value *V;
  };
  SmallVector<BasicBlock *, 16> LoopBlocks;
  SmallPtrSet<BasicBlock *, 16> InLoop;
  SmallVector<MDNode *, 4> LoopScopes;
  SmallVector<ExitPhi, 8> ExitPhis;
  if (MultiPage) {
    formLCSSA(L, Site.DT, &Site.LI, nullptr);
    LoopBlocks.assign(L.block_begin(), L.block_end());
    InLoop.insert(LoopBlocks.begin(), LoopBlocks.end());
    identifyNoAliasScopesToClone(LoopBlocks, LoopScopes);
    SmallPtrSet<BasicBlock *, 4> Exits;
    for (BasicBlock *BB : LoopBlocks)
      for (BasicBlock *To : successors(BB))
        if (!InLoop.contains(To) && Exits.insert(To).second)
          for (PHINode &P : To->phis())
            for (unsigned I = 0; I < P.getNumIncomingValues(); ++I)
              if (InLoop.contains(P.getIncomingBlock(I)))
                ExitPhis.push_back({&P, P.getIncomingBlock(I), P.getIncomingValue(I)});
  }

  // With other loops around, the block goes into a function of its own.
  const bool Far = Width && Site.LI.getLoopsInPreorder().size() > 1;
  BasicBlock *H = L.getHeader(), *Test = L.getLoopPreheader();
  if (!Test)
    Test = SplitEdge(L.getLoopPredecessor(), H);
  Instruction *Old = Test->getTerminator();
  DebugLoc Loc = Old->getDebugLoc();
  auto New = [&](const char *Name) { return BasicBlock::Create(C, Name, &F, H); };
  BasicBlock *Count = New("evis.count"), *Ask = New("evis.ask"), *Enter = New("evis.enter"), *End = New("evis.end"), *Rest = New("evis.rest");
  SmallVector<std::pair<PHINode *, PHINode *>, 8> Merged;
  SmallVector<Value *, 8> Initial;
  IR R(Rest);
  R.SetCurrentDebugLocation(Loc);
  for (PHINode &P : H->phis()) {
    Merged.push_back({&P, R.CreatePHI(P.getType(), 5)});
    Initial.push_back(P.getIncomingValueForBlock(Test));
  }
  R.CreateBr(H);
  auto Skip = [&](BasicBlock *From) {
    for (unsigned I = 0; I < Merged.size(); ++I)
      Merged[I].second->addIncoming(Initial[I], From);
  };
  Skip(Count), Skip(Ask);

  // Raw length test FIRST in Test, before any non-bound loads, freezes, overflow guards, or umin chains.
  Outside Raw(Old, nullptr, &Now);
  Raw.Fences = S.Fences;
  Raw.B.SetCurrentDebugLocation(Loc);
  auto *RawMark = cast<Instruction>(Raw.B.CreateFreeze(PoisonValue::get(Type::getInt1Ty(C))));
  Raw.B.SetInsertPoint(RawMark);
  IR TB(Old);
  TB.SetCurrentDebugLocation(Loc);
  Scalars Short{TB, T, Raw, nullptr};
  if (Value *Long = longEnough(TB, S, Short, uint64_t(Least))) {
    TB.CreateCondBr(Long, Count, Rest);
    Skip(Test);
  } else {
    TB.CreateBr(Count);
  }

  IR B(Count);
  B.SetCurrentDebugLocation(Loc);
  // Values from outside needed only past the raw length check live at the head of Count.
  auto *Mark = cast<Instruction>(B.CreateFreeze(PoisonValue::get(Type::getInt1Ty(C))));
  Outside Out(Mark, nullptr, &Now);
  Out.Fences = S.Fences;
  Out.B.SetCurrentDebugLocation(Loc);
  Out.Frozen = Raw.Frozen;
  Out.Loaded = Raw.Loaded;
  Scalars At{B, T, Out, nullptr};
  Value *Turns = turnsOf(B, S, At);
  B.CreateCondBr(B.CreateICmpUGE(Turns, B.getInt64(Least)), Ask, Rest);

  // Everything that has to be true once.
  B.SetInsertPoint(Ask);
  Scalars Here{B, T, Out, nullptr};
  Conditions Asked = conditions(B, S, Here, Turns, Width);
  Value *Ok = Asked.Ok;
  if (!S.Late.empty()) {
    BasicBlock *First = New("evis.first");
    First->moveBefore(Enter);
    B.CreateCondBr(Ok, First, Rest);
    Skip(First);
    B.SetInsertPoint(First);
    Scalars There{B, T, Out, B.getInt64(0)};
    Ok = late(B, S, There);
  }
  B.CreateCondBr(Ok, Enter, Rest);

  B.SetInsertPoint(Enter);
  BasicBlock *OutlineBegin = Enter;
  Value *Done = nullptr; // turns
  BasicBlock *Last = End;
  if (!Width) {
    Value *To = Here.ptr(T.plus(S.Streams[S.Outs[0].first].Root, S.Streams[S.Outs[0].first].Lo));
    B.CreateCall(detail::copyKernel(*F.getParent()), {To, Asked.Distance, Asked.Size});
    B.CreateBr(End);
    B.SetInsertPoint(End);
    Done = Turns;
  } else if (MultiPage) {
    // Outer page loop: run vector blocks across the current 4 KB page; at a page boundary (with >= Width turns still left after crossing),
    // execute the exact minimal number of original scalar turns (`Ahead >= 1`) in a cloned bridge and re-enter the vector loop on the next page.
    // Every outer iteration strictly advances K by >= 1 (either >= 1 vector turn or Ahead >= 1 bridge turns) while K <= Limit.
    BasicBlock *PageLoop = New("evis.page"), *Page = New("evis.page.enter"), *Head = New("evis.fast");
    BasicBlock *Back = New("evis.back"), *PageHit = New("evis.pagehit"), *Go = New("evis.go");
    BasicBlock *Body = New("evis.write"), *Leave = New("evis.leave");
    PageLoop->moveBefore(End), Page->moveBefore(End), Head->moveBefore(End);
    Back->moveBefore(End), PageHit->moveBefore(End), Go->moveBefore(End);
    Body->moveBefore(End), Leave->moveBefore(End);
    BasicBlock *AfterPage = New("evis.after"), *MakeState = New("evis.state"), *Dispatch = New("evis.dispatch");
    AfterPage->moveBefore(Rest), MakeState->moveBefore(Rest), Dispatch->moveBefore(Rest);
    OutlineBegin = Page;

    Scalars Fix{B, T, Out, nullptr};
    Value *Limit = B.CreateSub(Turns, B.getInt64(Width));
    SmallVector<Value *, 8> Base;
    for (const Stream &X : S.Streams)
      Base.push_back(Fix.ptr(X.Root));
    B.CreateBr(PageLoop);
    B.SetInsertPoint(Enter->getTerminator()); // scalar invariant values live in Enter

    IR PL(PageLoop);
    PL.SetCurrentDebugLocation(Loc);
    PHINode *KIn = PL.CreatePHI(PL.getInt64Ty(), 2, "evis.k.in");
    KIn->addIncoming(PL.getInt64(0), Enter);
    SmallVector<PHINode *, 8> CurPhis;
    for (unsigned I = 0; I < Merged.size(); ++I) {
      PHINode *Q = PL.CreatePHI(Merged[I].first->getType(), 2);
      Q->addIncoming(Initial[I], Enter);
      CurPhis.push_back(Q);
    }
    PL.CreateBr(Page);

    IR PInit(Page);
    PInit.SetCurrentDebugLocation(Loc);
    PInit.CreateBr(Head);
    IR Setup(Page->getTerminator()), V(Head);
    Setup.SetCurrentDebugLocation(Loc), V.SetCurrentDebugLocation(Loc);

    MDNode *Often = MDBuilder(C).createLikelyBranchWeights(), *Rare = MDBuilder(C).createUnlikelyBranchWeights();
    PHINode *K = V.CreatePHI(V.getInt64Ty(), 2, "evis.k");
    K->addIncoming(KIn, Page);
    const Stream &X = S.Streams[S.Paged];
    Value *Start = V.CreatePtrToInt(V.CreateGEP(V.getInt8Ty(), Base[S.Paged], V.CreateMul(K, V.getInt64(X.Stride))), V.getInt64Ty());
    Value *Sure = V.CreateAdd(Start, V.getInt64(Reads.Sure)), *FarByte = V.CreateAdd(Start, V.getInt64(Reads.High - 1));
    Value *Same = V.CreateICmpULT(V.CreateXor(Sure, FarByte), V.getInt64(4096));
    V.CreateCondBr(Same, Go, Back, Often);

    V.SetInsertPoint(Back);
    // FarByte - Stride * By is in the page before FarByte's.
    Value *By = V.CreateAdd(V.CreateUDiv(V.CreateAnd(FarByte, V.getInt64(4095)), V.getInt64(X.Stride)), V.getInt64(1));
    Value *Fine = V.CreateAnd(V.CreateICmpUGE(K, By), V.CreateICmpULT(By, V.getInt64(Width)));
    Value *Earlier = V.CreateSub(K, By);
    Value *Near = V.CreateICmpULT(V.CreateXor(Sure, V.CreateSub(FarByte, V.CreateMul(By, V.getInt64(X.Stride)))), V.getInt64(4096));
    V.CreateCondBr(V.CreateAnd(Fine, Near), Go, PageHit);

    V.SetInsertPoint(PageHit);
    // Exact number of scalar turns until turn K + Ahead reads Sure on the next 4 KB page (>= 1).
    Value *Ahead = V.CreateAdd(V.CreateUDiv(V.CreateAnd(V.CreateNot(Sure), V.getInt64(4095)), V.getInt64(X.Stride)), V.getInt64(1));
    Value *CanReenter = V.CreateICmpULE(Ahead, V.CreateSub(Limit, K));
    Value *HitSteps = V.CreateSelect(CanReenter, Ahead, V.getInt64(0));
    V.CreateBr(End);

    V.SetInsertPoint(Go);
    PHINode *Here = V.CreatePHI(V.getInt64Ty(), 2);
    Here->addIncoming(K, Head), Here->addIncoming(Earlier, Back);
    Value *Time = Here;
    Lanes Do(Setup, V, S, Width, [&](N Node) { return Fix(Node); },
             [&](unsigned I) { return V.CreateGEP(V.getInt8Ty(), Base[I], V.CreateMul(Time, V.getInt64(S.Streams[I].Stride))); },
             [&](unsigned I) { return Fix.ptr(S.Tables[I].Root); }, Time);
    if (!Do.begin())
      report_fatal_error("evis vec: a block that was possible is not");
    Value *Stop = Do.stops();
    if (!Stop)
      report_fatal_error("evis vec: a stop condition that was possible is not");
    V.CreateCondBr(Stop, Leave, Body, Rare);

    IR Q(Leave);
    Q.SetCurrentDebugLocation(Loc);
    Q.CreateBr(End);

    V.SetInsertPoint(Body);
    if (!Do.finish())
      report_fatal_error("evis vec: a block that was possible is not");
    Value *Next = V.CreateAdd(Time, V.getInt64(Width));
    K->addIncoming(Next, Body);
    Instruction *Latch = V.CreateCondBr(V.CreateICmpULE(Next, Limit), Head, End);
    LoopGuard::markLoweredLatch(*Latch); // these are vectors already

    B.SetInsertPoint(End);
    PHINode *Sum = B.CreatePHI(B.getInt64Ty(), 3, "evis.done");
    Sum->addIncoming(Next, Body);
    Sum->addIncoming(K, Leave);
    Sum->addIncoming(K, PageHit);
    PHINode *Steps = B.CreatePHI(B.getInt64Ty(), 3, "evis.steps");
    Steps->addIncoming(B.getInt64(0), Body);
    Steps->addIncoming(B.getInt64(0), Leave);
    Steps->addIncoming(HitSteps, PageHit);
    B.CreateBr(AfterPage);
    Done = Sum;

    B.SetInsertPoint(AfterPage);
    B.CreateCondBr(B.CreateICmpNE(Done, KIn), MakeState, Dispatch, Often);

    // Materialize state after `Done` >= 1 turns when at least one vector turn ran on this page.
    B.SetInsertPoint(MakeState);
    Scalars Final{B, T, Out, B.CreateSub(Done, B.getInt64(1))};
    SmallVector<std::pair<Value *, Value *>, 16> Stores;
    for (const Cell &CellX : S.Kept) {
      if (CellX.Val->K == Op::Init && CellX.Val->A[0] == T.plus(CellX.Root, CellX.Off))
        continue; // as it was
      Value *Val = Scalars::isPointer(CellX.Val) ? Final.ptr(CellX.Val) : Final(CellX.Val);
      Stores.push_back({Val, Final.ptr(T.plus(CellX.Root, CellX.Off))});
    }
    SmallVector<Value *, 8> StatePhis;
    for (auto &[P, M] : Merged) {
      const Slot *SlotX = find_if(S.Slots, [&, P = P](const Slot &Y) { return Y.P == P; });
      Value *Val;
      if (P->getType()->isPointerTy())
        Val = Final.ptr(SlotX->Now);
      else {
        Val = Final(SlotX->Now);
        if (P->getType()->isFloatingPointTy())
          Val = B.CreateBitCast(Val, P->getType());
      }
      StatePhis.push_back(Val);
    }
    for (auto &[Val, Ptr] : Stores)
      B.CreateAlignedStore(Val, Ptr, Align(1));
    B.CreateBr(Dispatch);

    B.SetInsertPoint(Dispatch);
    SmallVector<PHINode *, 8> NextPhis;
    for (unsigned I = 0; I < Merged.size(); ++I) {
      PHINode *NP = B.CreatePHI(Merged[I].first->getType(), 2);
      NP->addIncoming(CurPhis[I], AfterPage);
      NP->addIncoming(StatePhis[I], MakeState);
      NextPhis.push_back(NP);
      Merged[I].second->addIncoming(NP, Dispatch);
    }
    Value *BridgeNextK = B.CreateAdd(Done, Steps);

    // Clone L's body once for the bounded scalar page-boundary bridge.
    ValueToValueMapTy Map;
    SmallVector<BasicBlock *, 16> Cloned;
    for (BasicBlock *BB : LoopBlocks) {
      BasicBlock *CB = CloneBasicBlock(BB, Map, ".bridge", &F);
      Map[BB] = CB;
      CB->moveBefore(Rest);
      if (is_contained(successors(BB), H))
        CB->getTerminator()->setMetadata(LLVMContext::MD_loop, nullptr);
      Cloned.push_back(CB);
    }
    remapInstructionsInBlocks(Cloned, Map);
    cloneAndAdaptNoAliasScopes(LoopScopes, Cloned, C, "bridge");
    auto In = [&](Value *Val) -> Value * {
      auto It = Map.find(Val);
      return It == Map.end() ? Val : static_cast<Value *>(It->second);
    };
    for (const ExitPhi &EX : ExitPhis)
      EX.P->addIncoming(In(EX.V), cast<BasicBlock>(In(EX.From)));

    BasicBlock *BridgeHead = cast<BasicBlock>(In(H));
    BasicBlock *BridgeLatch = New("evis.bridge.latch"), *BridgeDone = New("evis.bridge.done");
    BridgeLatch->moveBefore(Rest), BridgeDone->moveBefore(Rest);

    SmallVector<PHINode *, 8> LatchPhis;
    for (auto &[P, M] : Merged) {
      PHINode *LP = PHINode::Create(P->getType(), 2, "", BridgeLatch);
      for (unsigned I = 0; I < P->getNumIncomingValues(); ++I)
        if (InLoop.contains(P->getIncomingBlock(I)))
          LP->addIncoming(In(P->getIncomingValue(I)), cast<BasicBlock>(In(P->getIncomingBlock(I))));
      LatchPhis.push_back(LP);
    }
    for (BasicBlock *BB : LoopBlocks)
      if (is_contained(successors(BB), H))
        cast<BasicBlock>(In(BB))->getTerminator()->replaceSuccessorWith(BridgeHead, BridgeLatch);

    for (unsigned I = 0; I < Merged.size(); ++I) {
      auto *BP = cast<PHINode>(In(Merged[I].first));
      while (BP->getNumIncomingValues())
        BP->removeIncomingValue(0u, /*DeletePHIIfEmpty=*/false);
      BP->addIncoming(NextPhis[I], Dispatch);
      BP->addIncoming(LatchPhis[I], BridgeLatch);
    }
    PHINode *BridgeLeft = PHINode::Create(B.getInt64Ty(), 2, "evis.bridge.left", BridgeHead->begin());
    BridgeLeft->addIncoming(Steps, Dispatch);

    B.SetInsertPoint(Dispatch);
    B.CreateCondBr(B.CreateICmpNE(Steps, B.getInt64(0)), BridgeHead, Rest);

    B.SetInsertPoint(BridgeLatch);
    Value *BridgeDec = B.CreateSub(BridgeLeft, B.getInt64(1));
    BridgeLeft->addIncoming(BridgeDec, BridgeLatch);
    Instruction *BridgeBr = B.CreateCondBr(B.CreateICmpNE(BridgeDec, B.getInt64(0)), BridgeHead, BridgeDone, Rare);
    LoopGuard::markLoweredLatch(*BridgeBr, /*DisableVectorize=*/true, /*DisableUnroll=*/true, /*AlignBytes=*/0);

    B.SetInsertPoint(BridgeDone);
    Instruction *PageBack = B.CreateBr(PageLoop);
    LoopGuard::markLoweredLatch(*PageBack, /*DisableVectorize=*/true, /*DisableUnroll=*/true, /*AlignBytes=*/0);
    KIn->addIncoming(BridgeNextK, BridgeDone);
    for (unsigned I = 0; I < Merged.size(); ++I)
      CurPhis[I]->addIncoming(LatchPhis[I], BridgeDone);
  } else {
    BasicBlock *Head = New("evis.fast"), *Body = Head;
    Head->moveBefore(End);
    Scalars Fix{B, T, Out, nullptr};
    Value *Limit = B.CreateSub(Turns, B.getInt64(Width));
    B.CreateBr(Head);
    IR Setup(Enter->getTerminator()), V(Head);
    Setup.SetCurrentDebugLocation(Loc), V.SetCurrentDebugLocation(Loc);
    B.SetInsertPoint(Enter->getTerminator());
    PHINode *K = V.CreatePHI(V.getInt64Ty(), 2);
    K->addIncoming(V.getInt64(0), Enter);
    Value *Time = K;
    SmallVector<Value *, 8> Base;
    BasicBlock *Leave = nullptr;
    for (const Stream &X : S.Streams)
      Base.push_back(Fix.ptr(X.Root));
    if (!S.Stop.empty()) {
      // `Page`. Data may end the loop at any of these turns, so only bytes in a page that the loop reads for certain may be
      // looked at: the page of the last byte that turn K reads before any test. A block that would go on into the next page
      // moves back by as many turns as it takes. Turns that are done twice write the same bytes twice, because nothing that they
      // read was written by the loop. What lies in front of that byte is no question: `PageBounds::safe`.
      BasicBlock *Back = New("evis.back"), *Go = New("evis.go");
      Leave = New("evis.leave");
      Back->moveBefore(End), Go->moveBefore(End), Leave->moveBefore(End);
      const Stream &X = S.Streams[S.Paged];
      Value *Start = V.CreatePtrToInt(V.CreateGEP(V.getInt8Ty(), Base[S.Paged], V.CreateMul(K, V.getInt64(X.Stride))), V.getInt64Ty());
      Value *Sure = V.CreateAdd(Start, V.getInt64(Reads.Sure)), *Far = V.CreateAdd(Start, V.getInt64(Reads.High - 1));
      Value *Same = V.CreateICmpULT(V.CreateXor(Sure, Far), V.getInt64(4096));
      V.CreateCondBr(Same, Go, Back);
      V.SetInsertPoint(Back);
      // Far - Stride * By is in the page before Far's.
      Value *By = V.CreateAdd(V.CreateUDiv(V.CreateAnd(Far, V.getInt64(4095)), V.getInt64(X.Stride)), V.getInt64(1));
      Value *Fine = V.CreateAnd(V.CreateICmpUGE(K, By), V.CreateICmpULT(By, V.getInt64(Width)));
      Value *Earlier = V.CreateSub(K, By);
      Value *Near = V.CreateICmpULT(V.CreateXor(Sure, V.CreateSub(Far, V.CreateMul(By, V.getInt64(X.Stride)))), V.getInt64(4096));
      V.CreateCondBr(V.CreateAnd(Fine, Near), Go, Leave);
      V.SetInsertPoint(Go);
      PHINode *Here = V.CreatePHI(V.getInt64Ty(), 2);
      Here->addIncoming(K, Head), Here->addIncoming(Earlier, Back);
      Time = Here;
      IR Q(Leave);
      Q.SetCurrentDebugLocation(Loc);
      if (Far) { // one way out is enough, and whoever calls asks if a turn was done
        Q.CreateBr(End);
      } else {
        Q.CreateCondBr(Q.CreateICmpEQ(K, Q.getInt64(0)), Rest, End);
        Skip(Leave);
      }
    }
    Lanes Do(Setup, V, S, Width, [&](N X) { return Fix(X); },
             [&](unsigned I) { return V.CreateGEP(V.getInt8Ty(), Base[I], V.CreateMul(Time, V.getInt64(S.Streams[I].Stride))); },
             [&](unsigned I) { return Fix.ptr(S.Tables[I].Root); }, Time);
    if (!Do.begin())
      report_fatal_error("evis vec: a block that was possible is not");
    if (Value *Stop = Do.stops()) {
      Body = New("evis.write");
      Body->moveBefore(Leave);
      V.CreateCondBr(Stop, Leave, Body);
      V.SetInsertPoint(Body);
    }
    if (!Do.finish())
      report_fatal_error("evis vec: a block that was possible is not");
    Value *Next = V.CreateAdd(Time, V.getInt64(Width));
    K->addIncoming(Next, V.GetInsertBlock());
    Instruction *Latch = V.CreateCondBr(V.CreateICmpULE(Next, Limit), Head, End);
    LoopGuard::markLoweredLatch(*Latch); // these are vectors already
    B.SetInsertPoint(End);
    PHINode *Sum = B.CreatePHI(B.getInt64Ty(), 2);
    for (BasicBlock *P : predecessors(End))
      Sum->addIncoming(P == Latch->getParent() ? Next : K, P);
    Done = Sum;
    if (Far) { // the state is computed out here, so that the number of turns is the only thing that the block hands over
      Last = New("evis.after");
      Last->moveBefore(Rest);
      B.CreateBr(Last);
      B.SetInsertPoint(Last);
      if (Leave) {
        BasicBlock *Some = New("evis.state");
        Some->moveBefore(Rest);
        B.CreateCondBr(B.CreateICmpEQ(Done, B.getInt64(0)), Rest, Some);
        Skip(Last);
        Last = Some;
        B.SetInsertPoint(Last);
      }
    }
  }

  if (!MultiPage) {
    // The state after `Done` >= 1 turns is what turn Done - 1 leaves behind.
    Scalars Final{B, T, Out, B.CreateSub(Done, B.getInt64(1))};
    SmallVector<std::pair<Value *, Value *>, 16> Stores;
    for (const Cell &X : S.Kept) {
      if (X.Val->K == Op::Init && X.Val->A[0] == T.plus(X.Root, X.Off))
        continue; // as it was
      Value *V = Scalars::isPointer(X.Val) ? Final.ptr(X.Val) : Final(X.Val);
      Stores.push_back({V, Final.ptr(T.plus(X.Root, X.Off))});
    }
    for (auto &[P, M] : Merged) {
      const Slot *X = find_if(S.Slots, [&, P = P](const Slot &Y) { return Y.P == P; });
      Value *V;
      if (P->getType()->isPointerTy())
        V = Final.ptr(X->Now);
      else {
        V = Final(X->Now);
        if (P->getType()->isFloatingPointTy())
          V = B.CreateBitCast(V, P->getType());
      }
      M->addIncoming(V, Last);
    }
    for (auto &[V, P] : Stores)
      B.CreateAlignedStore(V, P, Align(1));
    B.CreateBr(Rest);
  }

  for (auto &[P, M] : Merged) {
    int I = P->getBasicBlockIndex(Test);
    P->setIncomingValue(I, M), P->setIncomingBlock(I, Rest);
  }
  Old->eraseFromParent();
  Mark->eraseFromParent();
  RawMark->eraseFromParent();
  // The rest of the turns stay with this loop, and LLVM may do with it what it likes. Only nobody should lower it for a second time.
  LoopGuard::markLoweredLoop(L, /*DisableVectorize=*/false, /*DisableUnroll=*/false, /*AlignBytes=*/0);
  if (Far) {
    SmallVector<BasicBlock *, 8> Blocks;
    for (BasicBlock &X : make_range(OutlineBegin->getIterator(), std::next(End->getIterator())))
      Blocks.push_back(&X);
    DominatorTree Tree(F);
    OutlineOptions O;
    O.Suffix = "evis.vec_lanes";
    O.PreserveMost = true;
    const OutlineResult Own = Outliner::extractRegion(F, Blocks, Tree, O); // if LLVM cannot, the block stays where it is, and is as right there
    if (Own.Fn && (verifyFunction(F, &errs()) || verifyFunction(*Own.Fn, &errs())))
      report_fatal_error(Twine("evis vec: broken IR after a block has left ") + F.getName());
  }
  return true;
}

bool allowed(const Function &F) { return isFunctionEligible(F, /*AllowMinSize=*/false, /*AllowStrictFP=*/false); }

// -- the survey -----------------------------------------------------------------------------------------------------

// Blocks in functions of their own, to be compiled and proved: i32 f(ptr numbers, ptr stream0, .., ptr table0, ..). The numbers
// that do not change are read from `numbers`, 8 bytes each. Returns 1 if data ends the loop in one of these turns. Then the
// program leaves before the stores; here they happen all the same.
json::Value standalone(Module &K, const Function &Like, const Summary &S, unsigned W, const std::string &Name) {
  LLVMContext &C = K.getContext();
  unsigned Count = S.Streams.size() + S.Tables.size();
  if (Count > 5)
    return nullptr;
  SmallVector<Type *, 6> Args(Count + 1, PointerType::get(C, 0));
  Function *F = Function::Create(FunctionType::get(Type::getInt32Ty(C), Args, false), GlobalValue::ExternalLinkage, Name, K);
  F->setDoesNotThrow();
  for (const char *X : {"target-cpu", "target-features"})
    if (Like.hasFnAttribute(X)) // -Ctarget-cpu=x86-64-v3 sets the first one alone
      F->addFnAttr(Like.getFnAttribute(X));
  for (unsigned I = 1; I <= Count; ++I)
    F->addParamAttr(I, Attribute::NoAlias); // the program has made sure of it
  IR B(BasicBlock::Create(C, "", F));
  SmallVector<N, 8> Numbers;
  DenseMap<N, Value *> Got;
  auto Number = [&](N X) {
    Value *&V = Got[X];
    if (!V) {
      V = B.CreateAlignedLoad(B.getIntNTy(std::max(X->W, 8u)), B.CreateGEP(B.getInt8Ty(), F->getArg(0), B.getInt64(8 * Numbers.size())), Align(1));
      V = B.CreateTrunc(V, B.getIntNTy(X->W));
      Numbers.push_back(X);
    }
    return V;
  };
  Lanes Do(B, B, S, W, Number, [&](unsigned I) { return F->getArg(1 + I); }, [&](unsigned I) { return F->getArg(1 + S.Streams.size() + I); }, nullptr);
  Do.Time = Number(S.T.turn());
  Value *Stop = nullptr;
  bool Ok = Do.begin() && ((Stop = Do.stops()) || Do.Why.empty()) && Do.finish();
  if (!Ok) {
    F->eraseFromParent();
    return Do.Why;
  }
  B.CreateRet(Stop ? B.CreateZExt(Stop, B.getInt32Ty()) : B.getInt32(0));
  json::Array Nums; // as in the text of the turn; -1 is the number of the first turn
  for (N X : Numbers)
    Nums.push_back(X->K == Op::Turn ? -1 : int64_t(S.Listed.lookup(X)));
  return json::Object{{"name", Name}, {"lanes", int64_t(W)}, {"numbers", std::move(Nums)}, {"low", Do.Low == INT64_MAX ? 0 : Do.Low}, {"high", Do.High == INT64_MIN ? 0 : Do.High}};
}

// i64 f(ptr numbers): how many turns the program lets the fast loop have, 0 if it does not enter it. What comes from outside or
// from memory is read from `numbers`, 8 bytes each. Only to be read and proved.
json::Value entrance(Module &K, Summary &S, bool Lanes, const std::string &Name) {
  LLVMContext &C = K.getContext();
  Function *F = Function::Create(FunctionType::get(Type::getInt64Ty(C), {PointerType::get(C, 0)}, false), GlobalValue::ExternalLinkage, Name, K);
  IR B(BasicBlock::Create(C, "", F));
  Instruction *End = B.CreateRet(B.getInt64(0));
  B.SetInsertPoint(End);
  Outside None(End);
  Scalars At{B, S.T, None, nullptr};
  json::Array Nums;
  for (N X : S.Order)
    if (X->K == Op::Sym || X->K == Op::Init || X->K == Op::Load) {
      Value *V = B.CreateAlignedLoad(B.getInt64Ty(), B.CreateGEP(B.getInt8Ty(), F->getArg(0), B.getInt64(8 * Nums.size())), Align(1));
      At.Memo[X] = B.CreateTrunc(V, B.getIntNTy(X->W));
      Nums.push_back(int64_t(S.Listed.lookup(X)));
    }
  Value *Turns = turnsOf(B, S, At);
  Value *Ok = B.CreateAnd(B.CreateICmpUGE(Turns, B.getInt64(Lanes ? 4 : 16)), conditions(B, S, At, Turns, Lanes).Ok);
  Value *R = B.CreateSelect(B.CreateAnd(Ok, late(B, S, At)), Turns, B.getInt64(0));
  End->eraseFromParent();
  B.SetInsertPoint(&F->getEntryBlock());
  B.CreateRet(R);
  return json::Object{{"name", Name}, {"numbers", std::move(Nums)}};
}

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

const char *name(AccessStrategy How) {
  switch (How) {
  case AccessStrategy::Contiguous: return "contiguous";
  case AccessStrategy::FrameWeave: return "frame_weave";
  case AccessStrategy::GatherScatter: return "gather_scatter";
  }
  return "none";
}

// What tools/pare_opt_x86_ext reads: <name>.json with the loops, and <name>.ll with their blocks and conditions.
class Surveyor {
  Module K; // the blocks
  json::Object Functions, Turns;
  json::Array Loops, Refused; // Refused: they write nothing and add nothing up. Nobody plans anything for these, so they do not stand among the others

public:
  explicit Surveyor(const Module &M) : K("evis-vec-blocks", M.getContext()) { K.setDataLayout(M.getDataLayout()), K.setTargetTriple(M.getTargetTriple()); }
  bool empty() const { return Loops.empty() && Refused.empty(); }

  void look(Function &F, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP) {
    Functions[F.getName().str()] = FP.own(F);
    if (!allowed(F) || !TargetFeatures::of(F).has(Feat_AVX2))
      return;
    auto &LI = FAM.getResult<LoopAnalysis>(F);
    auto &DT = FAM.getResult<DominatorTreeAnalysis>(F);
    auto &AA = FAM.getResult<AAManager>(F);
    DenseMap<const BasicBlock *, int64_t> Number;
    for (BasicBlock &B : F) {
      int64_t Next = Number.size();
      Number[&B] = Next;
    }
    auto Names = [&](const Value *V) -> json::Value {
      if (auto *A = dyn_cast<Argument>(V))
        return json::Object{{"arg", int64_t(A->getArgNo())}};
      if (auto *I = dyn_cast<Instruction>(V))
        return json::Object{{"at", json::Array{Number[I->getParent()], int64_t(std::distance(I->getParent()->begin(), I->getIterator()))}}};
      if (auto *G = dyn_cast<GlobalValue>(V))
        return json::Object{{"global", G->getName()}};
      return json::Object{{"other", isa<UndefValue>(V) ? "undef" : "constant"}};
    };
    SmallVector<std::pair<BasicBlock *, json::Object>, 4> Mine;
    for (Loop *L : LI.getLoopsInPreorder()) {
      if (LoopGuard::isLowered(*L))
        continue;
      Terms T{Dialect::Lanes};
      std::string Why;
      SmallVector<ReductionSlot, 2> Reduced;
      auto S = understand(T, F, *L, AA, DT, Why, &Reduced);
      json::Object O{{"function", F.getName()}, {"header", Number[L->getHeader()]}, {"innermost", L->isInnermost()}};
      if (DebugLoc D = L->getStartLoc())
        O["source"] = (Twine(D->getFilename()) + ":" + Twine(D->getLine())).str();
      if (!S) {
        O["why"] = Why;
        if (Why == "writes nothing" && Reduced.empty()) {
          Refused.push_back(std::move(O));
          continue;
        }
        if (!Reduced.empty()) {
          json::Array List;
          for (const ReductionSlot &R : Reduced)
            List.push_back(json::Object{{"phi", int64_t(std::distance(R.Phi->getParent()->begin(), R.Phi->getIterator()))}, {"op", ir::name(R.Op)}, {"width", int64_t(R.WidthBits)}, {"identity", std::to_string(R.IdentityBits)}});
          O["reductions"] = std::move(List);
        }
        Loops.push_back(std::move(O));
        continue;
      }
      std::string Turn = sha256Hex(S->Text);
      if (!Turns.get(Turn)) { // many functions share a turn
        json::Array Ks;
        for (unsigned W : {4u, 8u, 16u, 32u})
          Ks.push_back(standalone(K, F, *S, W, "pare_ext_" + Turn.substr(0, 24) + "_" + std::to_string(W)));
        std::string Name = "pare_enter_" + Turn.substr(0, 24);
        Turns[Turn] = json::Object{{"blocks", std::move(Ks)}, {"text", S->Text}, {"lanes", entrance(K, *S, true, Name + "_lanes")}, {"copy", S->Copy ? entrance(K, *S, false, Name + "_copy") : json::Value(nullptr)}};
      }
      json::Array Access;
      for (const StreamAccessPlan &P : S->access()) {
        json::Array Put; // what a turn writes, without what lies between
        for (const Span &X : S->Streams[P.StreamIndex].Put)
          Put.push_back(json::Array{X.Off, X.Bytes});
        Access.push_back(json::Object{{"stream", int64_t(P.StreamIndex)}, {"stride", P.StrideBytes}, {"span", int64_t(P.SpanBytes)}, {"strategy", name(P.Strategy)}, {"writes", std::move(Put)}});
      }
      O["access"] = std::move(Access);
      O["turn"] = Turn, O["steps"] = int64_t(S->Executed), O["forks"] = int64_t(S->Forks), O["about"] = S->describe(Names);
      Mine.push_back({L->getHeader(), std::move(O)});
    }
    if (Mine.empty())
      return;
    SmallVector<BasicBlock *> Headers;
    for (auto &[H, O] : Mine)
      Headers.push_back(H);
    auto Known = vectorized(F, Headers, FAM);
    for (auto &[H, O] : Mine) {
      O["vectorized"] = Known.contains(H);
      Loops.push_back(std::move(O));
    }
  }

  void write(const Module &M, StringRef Hook, StringRef Folder, StringRef Id) {
    if (verifyModule(K, &errs()))
      report_fatal_error("evis vec: a block is broken");
    json::Object O{{"module", M.getModuleIdentifier()}, {"hook", Hook}, {"kernels", evisVecSourceKey()}, {"functions", std::move(Functions)}, {"loops", std::move(Loops)}, {"turns", std::move(Turns)}};
    if (!Refused.empty())
      O["refused"] = std::move(Refused);
    auto Write = [&](const char *End, function_ref<void(raw_ostream &)> What) {
      std::error_code EC;
      raw_fd_ostream OS((Folder + "/" + Id + End).str(), EC);
      if (EC)
        errs() << "evis vec: " << Folder << ": " << EC.message() << "\n";
      else
        What(OS);
    };
    if (!K.empty())
      Write(".ll", [&](raw_ostream &OS) { K.print(OS, nullptr); });
    Write(".json", [&](raw_ostream &OS) { OS << json::Value(std::move(O)) << "\n"; });
  }
};

} // namespace

// -- what evis_vec.h promises -------------------------------------------------------------------------------------------

Function *detail::copyKernel(Module &M) {
  LLVMContext &C = M.getContext();
  static const std::string Name = "evis_vec_copy_" + sha256Hex(kCopy).substr(0, 16);
  auto *T = FunctionType::get(Type::getVoidTy(C), {PointerType::get(C, 0), Type::getInt64Ty(C), Type::getInt64Ty(C)}, false);
  return emitAsmKernelFunction(M, Name, kCopy, T, /*AlignLog2=*/5);
}

namespace {

// A value of the function that a formula names, and how to find it again. Other engines replace values in two ways. A test in every turn of an earlier
// loop gives its phis a new name everywhere, which `Is` follows. Copies of its first turns put phis behind it, and only who stands there reads those: then the
// old value does not even dominate this loop any more. So one of the readers is kept as well.
struct Named {
  Value *Was;
  WeakTrackingVH Is;
  WeakVH Reader;    // an instruction of this loop, or one in front of it that every way here passes
  int Operand = -1; // of the reader. -1: what this phi of the header begins with

  Named(Value *V, const LoopSite &S) : Was(V), Is(V) {
    auto *D = dyn_cast<Instruction>(V);
    if (!D)
      return;
    const BasicBlock *H = S.L.getHeader();
    const Loop *Of = nullptr; // the outermost loop that D is in and this one is not: inside of it D is still changing
    for (const Loop *X = S.LI.getLoopFor(D->getParent()); X && !X->contains(H); X = X->getParentLoop())
      Of = X;
    for (const Use &U : D->uses()) {
      auto *I = dyn_cast<Instruction>(U.getUser());
      if (!I)
        continue;
      const bool Phi = isa<PHINode>(I), In = S.L.contains(I);
      if (Phi ? I->getParent() == H && !S.L.contains(cast<PHINode>(I)->getIncomingBlock(U)) : In || (!(Of && Of->contains(I)) && S.DT.dominates(I->getParent(), H)))
        Reader = I, Operand = Phi ? -1 : int(U.getOperandNo());
      if (In && Reader == I)
        return;
    }
  }

  // Null if there is nothing that has this value in front of the loop.
  Value *now(const LoopSite &S, const BasicBlock *Before) const {
    auto Good = [&](Value *V) {
      if (!V || V->getType() != Was_)
        return false;
      if (auto *I = dyn_cast<Instruction>(V))
        return I->getFunction() == &S.F && S.DT.dominates(I, Before->getTerminator());
      return isa<Constant>(V) || (isa<Argument>(V) && cast<Argument>(V)->getParent() == &S.F);
    };
    if (Value *V = Is; Good(V))
      return V;
    auto *I = dyn_cast_or_null<Instruction>(static_cast<Value *>(Reader));
    if (!I || I->getFunction() != &S.F || (Operand >= 0 && unsigned(Operand) >= I->getNumOperands()))
      return nullptr;
    auto *P = dyn_cast<PHINode>(I);
    if ((Operand < 0) != (P != nullptr) || (P && (P->getParent() != S.L.getHeader() || P->getBasicBlockIndex(Before) < 0)))
      return nullptr;
    Value *V = P ? P->getIncomingValueForBlock(Before) : I->getOperand(unsigned(Operand));
    return Good(V) ? V : nullptr;
  }

private:
  Type *Was_ = Was->getType(); // `Was` itself may be gone by then
};

} // namespace

// -- what evis_vec.cpp needs of this file. It says for each entry whether this file or evis_vec_reduce.cpp is meant ------------------------

namespace detail {

struct PreparedLanes {
  Terms T{Dialect::Lanes}; // S points into it
  std::unique_ptr<Summary> S;
  std::string Turn;
  std::vector<Named> Outer;
};

std::shared_ptr<PreparedLanes> prepareLanes(LoopSite &S, const LoweringEntry &E) {
  auto No = [&](const char *Why) {
    S.fail(Why);
    return nullptr;
  };
  if (E.Kind != "vec_lanes" && E.Kind != "vec_copy")
    return No("no such kind of rewrite");
  if ((E.Kind == "vec_copy") != (E.paramInt("lanes") == 0))
    return No("a kind that does not go with its lanes");
  const std::string Turn = E.paramStr("turn_sha256");
  if (Turn.empty())
    return No("an entry that does not say what a turn does");
  if (!allowed(S.F))
    return No("an attribute of the function forbids it");
  if (LoopGuard::isLowered(S.L))
    return No("this loop has been lowered already");
  if (const Triple &TT = S.F.getParent()->getTargetTriple(); E.Kind == "vec_copy" && (!TT.isOSBinFormatELF() || TT.isOSWindows())) // the kernel is a function of the System V convention in a section of ELF
    return No("not an ELF target of the System V convention");
  if (!S.AA)
    return No("nobody can say which pointers are apart");
  auto R = std::make_shared<PreparedLanes>();
  std::string Why;
  R->S = understand(R->T, S.F, S.L, *S.AA, S.DT, Why);
  if (!R->S) {
    S.fail(Why);
    return nullptr;
  }
  R->Turn = sha256Hex(R->S->Text);
  if (R->Turn != Turn)
    return No("the turn is not the one that was proved");
  for (Value *V : R->T.values())
    R->Outer.emplace_back(V, S);
  return R;
}

bool lowerLanes(LoopSite &S, const LoweringEntry &E, PreparedLanes *Known) {
  std::shared_ptr<PreparedLanes> Mine;
  if (!Known) {
    Mine = prepareLanes(S, E);
    Known = Mine.get();
  }
  if (!Known)
    return S.fail("the loop was not understood");
  const int64_t Lanes = E.paramInt("lanes");
  if (&Known->S->F != &S.F || Known->S->Header != S.L.getHeader() || Known->Turn != E.paramStr("turn_sha256") || (E.Kind == "vec_copy") != (Lanes == 0))
    return S.fail("this was prepared for another loop or another entry");
  if (LoopGuard::isLowered(S.L))
    return S.fail("this loop has been lowered already");
  if (Lanes < 0 || Lanes > 32)
    return S.fail("no such number of lanes");
  const BasicBlock *Before = S.L.getLoopPredecessor();
  if (!Before)
    return S.fail("more than one way into the loop");
  Replaced Now;
  for (const Named &X : Known->Outer) {
    Value *V = X.now(S, Before);
    if (!V)
      return S.fail("another engine has replaced a value that the loop uses");
    if (V != X.Was)
      Now[X.Was] = V;
  }
  return lower(*Known->S, S, unsigned(Lanes), E.min(), Now);
}

void surveyLanes(Module &M, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, StringRef Hook, StringRef OutDir) {
  AnalysisCacheGuard Clean(M, FAM);
  Surveyor X(M);
  for (Function *F : defined(M))
    X.look(*F, FAM, FP);
  X.write(M, Hook, OutDir, surveyId(M, Hook, nullptr));
}

void surveyLanesFunction(Function &F, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, StringRef Hook, StringRef OutDir) {
  if (F.isDeclaration())
    return;
  AnalysisCacheGuard Clean(F, FAM);
  const Module &M = *F.getParent();
  Surveyor X(M);
  X.look(F, FAM, FP);
  if (!X.empty()) // a link has thousands of functions without any loop
    X.write(M, Hook, OutDir, surveyId(M, Hook, &F));
}

} // namespace detail

} // namespace evis::vec
