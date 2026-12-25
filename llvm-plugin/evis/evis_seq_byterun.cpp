// evis_seq_byterun.cpp - Engine B: the code for a run of bytes, whoever found it. See evis_seq_byterun.h.
//
// WHY IT MAY BE BELIEVED. A front end has executed a turn for each byte of the set and vouches for ByteRunSpec::Set, Moves and the counters. What is asked
// here is asked of the values that the header phis have at that very moment, on every visit: that enough turns are left, and that a table of the
// program still says what the plan expects. The kernels are the texts of evis_seq_kernels.inc, proved for every address, length and content. The loop itself is never
// changed, and does every turn that is left.
#include "evis_seq_byterun.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

#ifdef __SANITIZE_ADDRESS__ // with ASan, g++ 13 takes an IRBuilder in its own constructor for uninitialized
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

using namespace llvm;

namespace evis::seq {
#include "evis_seq_kernels.inc"

namespace detail {
namespace {

using IR = IRBuilder<>;

static_assert(kCopyMin == kParserCopyMin);

std::string searchText(SearchText T, const ClassRow &C) {
  std::string Text = T == SearchText::Scan ? kScan : kRun;
  for (size_t At; (At = Text.find("@CLASS@")) != std::string::npos;)
    Text.replace(At, 7, C.Asm.str());
  return Text;
}

} // namespace

// -- classes of bytes ---------------------------------------------------------------------------------------------------

ArrayRef<ClassRow> byteClasses(SearchText T) {
  static const std::vector<ClassRow> All = [] {
    std::vector<ClassRow> R;
    for (const ScanClass &C : kClasses)
      R.push_back({C.Name, C.Text, C.Clobber, C.Tables});
    R.push_back({kNib.Name, kNib.Text, kNib.Clobber, kNib.Tables});
    return R;
  }();
  return T == SearchText::Scan ? ArrayRef<ClassRow>(All).drop_back() : ArrayRef<ClassRow>(All);
}

const ClassRow *byteClass(StringRef Name, SearchText T) {
  const ArrayRef<ClassRow> All = byteClasses(T);
  const ClassRow *C = find_if(All, [&](const ClassRow &X) { return X.Name == Name; });
  return C == All.end() ? nullptr : C;
}

bool classSkips(const ClassRow &R, ArrayRef<std::string> Tables, unsigned B) {
  auto At = [&](unsigned I, unsigned J) { return uint8_t(Tables[I][J]); };
  if (R.Name == "nib")
    return (B < 128 ? At(0, B & 15) : 0) != B;
  if (R.Name == "low" || R.Name == "high" || R.Name == "full") {
    unsigned Row = B < 128 ? At(0, B & 15) : R.Name == "full" ? At(4, B & 15) : 0;
    bool Hit = Row & At(1, B >> 4);
    return R.Name == "high" ? Hit : !Hit;
  }
  if (R.Name == "range")
    return uint8_t(B - At(0, 0)) <= At(1, 0);
  if (R.Name == "sign")
    return B < 128;
  for (const std::string &X : Tables)
    if (uint8_t(X[0]) == B)
      return false;
  return true;
}

bool classFits(const ClassRow &R, ArrayRef<std::string> Tables) {
  if (Tables.size() != R.Tables || any_of(Tables, [](const std::string &X) { return X.size() != 16; }))
    return false;
  auto All = [&](unsigned I, uint8_t B) { return all_of(Tables[I], [&](char C) { return uint8_t(C) == B; }); };
  if (R.Name == "nib") // any row will do
    return true;
  if (R.Name == "low" || R.Name == "high")
    return All(2, 15) && All(3, 0);
  if (R.Name == "full")
    return All(2, 15) && All(3, 0) && All(5, 128);
  return all_of(Tables, [](const std::string &X) { return X.find_first_not_of(X[0]) == std::string::npos; });
}

bool readClass(const LoweringEntry &E, ByteRunSpec &R, std::string &Why) {
  auto No = [&](const char *Reason) {
    Why = Reason;
    return false;
  };
  R.Class = byteClass(E.paramStr("class"), R.Text);
  if (!R.Class)
    return No("no such class of bytes");
  for (const std::string &X : E.paramStrList("tables")) {
    std::string Row;
    if (X.size() != 32 || !tryGetFromHex(X, Row))
      return No("a table that is not 16 bytes");
    R.Tables.push_back(std::move(Row));
  }
  if (!classFits(*R.Class, R.Tables))
    return No("the tables do not fit the class");
  for (unsigned B = 0; B < 256; ++B)
    R.Set[B] = classSkips(*R.Class, R.Tables, B);
  return true;
}

// -- kernels ------------------------------------------------------------------------------------------------------------

SmallVector<TableRow, 6> knownRows(ArrayRef<std::string> Tables) {
  SmallVector<TableRow, 6> R;
  for (const std::string &X : Tables)
    R.push_back({nullptr, X});
  return R;
}

Constant *inBothLanes(IR &B, StringRef Row) {
  SmallVector<uint8_t, 32> V;
  for (unsigned I = 0; I < 32; ++I)
    V.push_back(uint8_t(Row[I & 15]));
  return ConstantDataVector::get(B.getContext(), V);
}

// rcx and rdx are all that the text changes beside the result, and nobody expects to find a vector register as it was: preserve_most and the C
// convention do not promise one. Both want clean upper halves.
std::string searchBody(SearchText T, const ClassRow &C, ArrayRef<TableRow> Rows) {
  std::string Before = "\n    push rcx\n    push rdx\n", Behind;
  unsigned Passed = 0;
  for (unsigned I = 0; I < Rows.size(); ++I) {
    const std::string To = "ymm" + std::to_string(3 + I), &Row = Rows[I].Known;
    if (Row.empty()) {
      Before += "    vmovdqa " + To + ", ymm" + std::to_string(Passed++) + "\n"; // goes up, so none is lost: there are at most three
      continue;
    }
    Before += "    vbroadcasti128 " + To + ", xmmword ptr [rip + .Lrow" + std::to_string(I) + "]\n";
    Behind += ".Lrow" + std::to_string(I) + ":\n    .byte ";
    for (unsigned J = 0; J < 16; ++J)
      Behind += (J ? "," : "") + std::to_string(uint8_t(Row[J]));
    Behind += "\n";
  }
  return Before + searchText(T, C) + "    pop rdx\n    pop rcx\n    vzeroupper\n    ret\n" + (Behind.empty() ? "" : "    .p2align 4\n" + Behind);
}

std::string searchBodyWithRowsInMemory(const ClassRow &C) {
  std::string Rows = "\n";
  for (unsigned I = 0; I < C.Tables; ++I)
    Rows += "    vmovdqu ymm" + std::to_string(3 + I) + ", ymmword ptr [rdx + " + std::to_string(32 * I) + "]\n";
  return Rows + searchText(SearchText::Scan, C) + "    vzeroupper\n    ret\n";
}

std::string copyBody() { return std::string("\n    push rax\n    push rcx") + kParserCopy + "    pop rcx\n    pop rax\n    vzeroupper\n    ret\n"; }

namespace {

// The name has the hash of the text in it, so two copies with the same name are the same.
CallInst *callFar(IR &B, const Twine &Name, const std::string &Body, Type *Result, ArrayRef<Value *> Args) {
  SmallVector<Type *, 4> Types;
  for (Value *V : Args)
    Types.push_back(V->getType());
  Function *K = emitAsmKernelFunction(*B.GetInsertBlock()->getModule(), (Name + "_" + sha256Hex(Body).substr(0, 16)).str(), Body, FunctionType::get(Result, Types, false));
  K->setCallingConv(CallingConv::PreserveMost);
  CallInst *C = B.CreateCall(K, Args);
  C->setCallingConv(CallingConv::PreserveMost);
  C->setDoesNotThrow();
  C->addFnAttr(Attribute::WillReturn);
  return C;
}

} // namespace

// `memory` and the side effect are for the code generator. It does not look at what a call says about memory: without them a search is an instruction
// on registers, and the scheduler puts it in front of a store that it has to see.
CallInst *emitAssembly(IR &B, StringRef Text, Type *Result, ArrayRef<Value *> Args, StringRef Constraints) {
  SmallVector<Type *, 8> Types;
  for (Value *V : Args)
    Types.push_back(V->getType());
  auto *T = FunctionType::get(Result, Types, false);
  CallInst *C = B.CreateCall(T, InlineAsm::get(T, Text, (Constraints + ",~{memory},~{dirflag},~{fpsr},~{flags}").str(), /*hasSideEffects=*/true, false, InlineAsm::AD_Intel), Args);
  C->setDoesNotThrow();
  C->addFnAttr(Attribute::WillReturn);
  return C;
}

CallInst *emitSearch(IR &B, SearchText T, const ClassRow &C, ArrayRef<TableRow> Rows, Value *From, Value *Turns, bool Far) {
  const bool Scan = T == SearchText::Scan;
  SmallVector<Value *, 8> Args{From, Turns};
  CallInst *K;
  if (Far) {
    for (const TableRow &R : Rows)
      if (R.Known.empty())
        Args.push_back(R.V);
    // A search with kRun says nothing about memory, so that nothing moves across the call: it reads whole blocks, more than the loop would.
    K = callFar(B, Twine(Scan ? "evis_seq_scan_" : "evis_seq_run_") + C.Name, searchBody(T, C, Rows), B.getInt64Ty(), Args);
    if (Scan)
      K->getCalledFunction()->addFnAttr(OutlinedAttr);
  } else {
    std::string Constraints = "={rax},{rdi},{rsi}";
    for (unsigned I = 0; I < Rows.size(); ++I) {
      Args.push_back(Rows[I].V ? Rows[I].V : inBothLanes(B, Rows[I].Known));
      Constraints += ",{ymm" + std::to_string(3 + I) + "}";
    }
    K = emitAssembly(B, searchText(T, C), B.getInt64Ty(), Args, Constraints + ",~{rcx},~{rdx}," + C.Clobber.str());
  }
  if (Scan)
    K->setOnlyReadsMemory();
  return K;
}

void emitCopy(IR &B, Value *To, Value *From, Value *Count, bool Far) {
  if (Far)
    callFar(B, "evis_seq_copy", copyBody(), B.getVoidTy(), {To, From, Count});
  else
    emitAssembly(B, kParserCopy, B.getVoidTy(), {To, From, Count}, "{rdi},{rsi},{rdx},~{rax},~{rcx},~{ymm0},~{ymm1}");
}

// void (ptr to, ptr from, i64 k): to[i] = from[i], from 8 to 32 bits, for k >= 4 and areas that are apart. Reads from[0 .. k) and writes to[0 .. k), and no
// byte beside them: the last block of eight, or of four, goes back as far as it has to. In LLVM IR for AVX2 whatever the module is built for, so
// llc makes the same code everywhere. The name ends in the digest of the text, which has only numbers for values and blocks: rustc throws their names
// away and `opt` keeps them, and the kernel that was proved with one has to be found again by the other.
Function *widenKernel(Module &M) {
  LLVMContext &C = M.getContext();
  const bool Nameless = C.shouldDiscardValueNames();
  C.setDiscardValueNames(true);
  IR B(C);
  Type *I64 = B.getInt64Ty(), *Ptr = B.getPtrTy();
  Function *F = Function::Create(FunctionType::get(B.getVoidTy(), {Ptr, Ptr, I64}, false), GlobalValue::WeakAnyLinkage, "evis_seq_widen1to4", M);
  Argument *To = F->getArg(0), *From = F->getArg(1), *K = F->getArg(2);
  auto New = [&](const char *Name) { return BasicBlock::Create(C, Name, F); };
  BasicBlock *Entry = New("entry"), *Few = New("few"), *Many = New("many"), *Turn = New("turn"), *Last = New("last");
  auto Block = [&](Value *At, unsigned Lanes) {
    Value *X = B.CreateAlignedLoad(FixedVectorType::get(B.getInt8Ty(), Lanes), B.CreateGEP(B.getInt8Ty(), From, At), Align(1));
    B.CreateAlignedStore(B.CreateZExt(X, FixedVectorType::get(B.getInt32Ty(), Lanes)), B.CreateGEP(B.getInt32Ty(), To, At), Align(1));
  };
  B.SetInsertPoint(Entry);
  B.CreateCondBr(B.CreateICmpUGE(K, B.getInt64(8)), Many, Few);
  B.SetInsertPoint(Few);
  Block(B.getInt64(0), 4);
  Block(B.CreateSub(K, B.getInt64(4)), 4);
  B.CreateRetVoid();
  B.SetInsertPoint(Many);
  Value *End = B.CreateSub(K, B.getInt64(8));
  B.CreateBr(Turn);
  B.SetInsertPoint(Turn);
  PHINode *I = B.CreatePHI(I64, 2);
  Block(I, 8);
  Value *Next = B.CreateAdd(I, B.getInt64(8));
  Instruction *Back = B.CreateCondBr(B.CreateICmpULT(Next, End), Turn, Last);
  I->addIncoming(B.getInt64(0), Many);
  I->addIncoming(Next, Turn);
  B.SetInsertPoint(Last);
  Block(End, 8);
  B.CreateRetVoid();

  F->setVisibility(GlobalValue::HiddenVisibility);
  F->setDSOLocal(true);
  F->setAlignment(Align(64));
  for (Attribute::AttrKind A : {Attribute::NoInline, Attribute::NoUnwind, Attribute::WillReturn, Attribute::NoFree, Attribute::NoRecurse, Attribute::NoCallback, Attribute::NoSync})
    F->addFnAttr(A);
  F->addFnAttr(OutlinedAttr); // no engine of this plugin touches it again
  F->addFnAttr("target-cpu", "x86-64");
  F->addFnAttr("target-features", "+avx2");
  F->addFnAttr("tune-cpu", "generic");

  std::string Text;
  raw_string_ostream OS(Text);
  ModuleSlotTracker Slots(&M, /*ShouldInitializeAllMetadata=*/false);
  Slots.incorporateFunction(*F);
  for (const BasicBlock &X : *F)
    for (const Instruction &Y : X)
      Y.print(OS, Slots), OS << '\n';
  OS << "target-features=+avx2 widen-1";
  LoopGuard::markLoweredLatch(*Back, /*DisableVectorize=*/true, /*DisableUnroll=*/true, /*AlignBytes=*/32); // after that: metadata has numbers of the module
  C.setDiscardValueNames(Nameless);
  const std::string Name = "evis_seq_widen1to4_" + sha256Hex(Text).substr(0, 16);
  if (Function *Old = M.getFunction(Name)) {
    F->eraseFromParent();
    return Old;
  }
  F->setName(Name);
  F->setComdat(M.getOrInsertComdat(Name));
  return F;
}

Value *emitTableHolds(IR &B, Value *Base, function_ref<std::optional<uint8_t>(unsigned)> Want) {
  Value *Differs = nullptr;
  auto *V32 = FixedVectorType::get(B.getInt8Ty(), 32);
  for (unsigned J = 0; J < 256; J += 32) {
    SmallVector<uint8_t, 32> Value_, Mask;
    for (unsigned X = J; X < J + 32; ++X) {
      auto W = Want(X);
      Value_.push_back(W.value_or(0)), Mask.push_back(W ? 255 : 0);
    }
    if (all_of(Mask, [](uint8_t X) { return X == 0; }))
      continue;
    Value *X = B.CreateAlignedLoad(V32, B.CreateConstGEP1_64(B.getInt8Ty(), Base, J), Align(1));
    X = B.CreateXor(X, ConstantDataVector::get(B.getContext(), Value_)); // folds away for zeros
    X = B.CreateAnd(X, ConstantDataVector::get(B.getContext(), Mask));
    Differs = Differs ? B.CreateOr(Differs, X) : X;
  }
  auto *I256 = B.getIntNTy(256);
  return B.CreateICmpEQ(B.CreateBitCast(Differs, I256), ConstantInt::get(I256, 0));
}

// A row has one bit per high half for each low half; the first one is for bytes below 0x80. Both are in both lanes.
std::pair<Value *, Value *> emitRowsOf(IR &B, Value *Table, Value *Want, const ByteSet &Never) {
  auto *V32 = FixedVectorType::get(B.getInt8Ty(), 32);
  Value *All = B.CreateVectorSplat(32, Want), *Row[2];
  SmallVector<int, 32> Swap;
  for (int I = 0; I < 32; ++I)
    Swap.push_back(I ^ 16);
  for (unsigned Half = 0; Half < 2; ++Half) {
    Value *Sum = nullptr;
    for (unsigned J = 0; J < 4; ++J) {
      Value *Entries = B.CreateAlignedLoad(V32, B.CreateConstGEP1_64(B.getInt8Ty(), Table, 128 * Half + 32 * J), Align(1));
      SmallVector<uint8_t, 32> Bit;
      for (unsigned I = 0; I < 32; ++I)
        Bit.push_back(uint8_t(1 << (2 * J + (I >= 16))));
      Value *Stop = B.CreateAnd(B.CreateSExt(B.CreateICmpNE(Entries, All), V32), ConstantDataVector::get(B.getContext(), Bit));
      Sum = Sum ? B.CreateOr(Sum, Stop) : Stop;
    }
    Sum = B.CreateOr(Sum, B.CreateShuffleVector(Sum, Swap));
    SmallVector<uint8_t, 32> Fixed(32, 0);
    for (unsigned I = 0; I < 128; ++I)
      if (Never[128 * Half + I])
        Fixed[I & 15] |= uint8_t(1 << (I >> 4)), Fixed[16 + (I & 15)] |= uint8_t(1 << (I >> 4));
    Row[Half] = B.CreateOr(Sum, ConstantDataVector::get(B.getContext(), Fixed)); // folds away for zeros
  }
  return {Row[0], Row[1]};
}

// -- where it stands ----------------------------------------------------------------------------------------------------

bool keepsKernelsFar(const Function &F, const LoopInfo &LI) {
  size_t Loops = 0;
  for (const Loop *L : LI)
    Loops += L->getLoopsInPreorder().size();
  return Loops > 1 && F.getParent()->getTargetTriple().isOSBinFormatELF();
}

void moveOut(Function &F, ArrayRef<BasicBlock *> Blocks, StringRef Suffix, StringRef By, bool Cold) {
  DominatorTree Tree(F); // the one of the caller is about the function as it was
  OutlineOptions O;
  O.Suffix = Suffix;
  O.PreserveMost = true; // the Outliner looks whether a vector register is needed behind the call
  O.ColdStub = Cold;
  const OutlineResult R = Outliner::extractRegion(F, Blocks, Tree, O);
  if (verifyFunction(F, &errs()) || (R.Fn && verifyFunction(*R.Fn, &errs())))
    report_fatal_error("evis: broken IR in " + F.getName() + " after moving out " + By + (R.Fn ? "" : ", which failed: " + R.Why));
}

namespace {

constexpr unsigned kLongest = 96, kMostCopies = 32; // LLVM instructions in one turn, turns

// What a loop needs from outside, and its own state: the values that a function with its body in it would be called with. Constants are none.
size_t liveIns(const Loop &L) {
  SmallPtrSet<const Value *, 16> In;
  for (const PHINode &P : L.getHeader()->phis())
    In.insert(&P);
  for (const BasicBlock *B : L.blocks())
    for (const Instruction &I : *B)
      for (const Value *V : I.operands())
        if (isa<Argument>(V) || (isa<Instruction>(V) && !L.contains(cast<Instruction>(V))))
          In.insert(V);
  return In.size();
}

constexpr size_t kMostArguments = 6; // in registers: rdi, rsi, rdx, rcx, r8, r9

} // namespace

unsigned copies(const Loop &L, int64_t Turns) {
  unsigned Size = 0;
  for (const BasicBlock *X : L.blocks())
    Size += X->size();
  std::string Why;
  return Size <= kLongest && LoopGuard::canPeelLoop(L, Why) ? unsigned(std::clamp<int64_t>(Turns, 0, kMostCopies)) : 0;
}

// -- one run in front of a loop -------------------------------------------------------------------------------------------

void emitByteRun(const ByteRunSpec &R, const ByteRunSite &S) {
  BasicBlock *const H = S.L.getHeader();
  Function &F = *H->getParent();
  LLVMContext &X = F.getContext();
  const bool Scan = R.Text == SearchText::Scan;
  const int64_t Peel = R.PeelTurns;
  LoopGuard::Peeled Front;
  if (Peel)
    Front = LoopGuard::peelLoop(S.L, R.PeelTurns, S.DT, S.LI);
  LoopGuard::PreheaderFork P(S.L, R.Entry == EntryOrder::EveryTurn); // behind the copies. `P.At` is what the last of them hands on
  auto New = [&](const char *Name) { return BasicBlock::Create(X, Name, &F, P.Rest); };

  // If the length is asked for in front of the copies, what is left of it stands behind them. Asked again it must be: a copy may go on behind a byte that is not
  // in the set, and such a turn may move the counters by more. The kernel needs one turn at least.
  const bool Twice = Peel && R.Entry == EntryOrder::LengthFirst;
  const int64_t Least = Twice ? std::max<int64_t>(R.MinTurns - Peel, 1) : R.MinTurns;
  IR B(P.Test->getTerminator());
  B.SetCurrentDebugLocation(S.Where);
  const LinearEmitter Emit{B, P.At};
  Value *Turns = S.Turns.emit(Emit), *Due = B.CreateICmpUGE(Turns, B.getInt64(uint64_t(Least)));

  BasicBlock *First = S.Table ? New("evis.table") : nullptr, *Run = New(Scan ? "evis.scan" : "evis.subset"), *End = nullptr;
  if (S.Table) {
    End = New("evis.end");
    B.SetInsertPoint(First);
    Value *Good = emitTableHolds(B, Emit.pointer(*S.Table), [&](unsigned C) { return R.Set[C] ? std::optional<uint8_t>(S.Entry) : std::nullopt; });
    B.CreateCondBr(Good, Run, End);
  } else {
    First = Run;
  }
  SmallVector<BasicBlock *, 4> Cold{Run};
  B.SetInsertPoint(Run);
  Value *From = Emit.pointer(S.From), *K = emitSearch(B, R.Text, *R.Class, knownRows(R.Tables), From, Turns, R.Place != Placement::Inline);
  if (R.Copy != CopyMode::None) {
    Function *Widen = R.Copy == CopyMode::Widen1to4 ? widenKernel(*F.getParent()) : nullptr;
    BasicBlock *Copy = New("evis.subset.copy"), *Join = New("evis.subset.join");
    Value *To = Emit.pointer(*S.To);
    Value *Fits = B.CreateICmpULE(B.CreateSub(K, B.getInt64(kCopyMin)), B.getInt64(kCopyMax - kCopyMin)); // kCopyMin <= K <= kCopyMax
    Value *Apart = Widen ? emitApart(B, From, K, To, B.CreateShl(K, 2)) : emitForwardApart(B, To, From, K);
    B.CreateCondBr(B.CreateAnd(Fits, Apart), Copy, Join);
    B.SetInsertPoint(Copy);
    if (Widen)
      B.CreateCall(Widen, {To, From, K})->setDoesNotThrow();
    else
      emitCopy(B, To, From, K, /*Far=*/true);
    B.CreateBr(Join);
    B.SetInsertPoint(Join);
    PHINode *Done = B.CreatePHI(B.getInt64Ty(), 2);
    Done->addIncoming(B.getInt64(0), Run);
    Done->addIncoming(K, Copy);
    K = Done;
    Cold.append({Copy, Join});
  }
  if (S.Table) {
    BasicBlock *Last = B.GetInsertBlock();
    B.CreateBr(End);
    B.SetInsertPoint(End);
    PHINode *Both = B.CreatePHI(B.getInt64Ty(), 2);
    Both->addIncoming(B.getInt64(0), First), Both->addIncoming(K, Last);
    K = Both;
  } else if (Scan) {
    End = Run;
  } else { // stays here: only K comes back from the cold function, and the phis move on in front of the loop
    End = New("evis.subset.end");
    B.CreateBr(End);
  }
  const SmallVector<Value *, 8> Moved = P.close(Due, First, End, K, R.Moves);

  if (Twice) {
    BasicBlock *Before = Front.Phis[0]->getIncomingBlock(0u); // nobody else comes to the first copy yet
    Now Start;
    for (auto [Q, M] : zip_equal(Front.Phis, P.Merged))
      Start[M.first] = Q->getIncomingValue(0u);
    Instruction *Old = Before->getTerminator();
    IR A(Old);
    A.SetCurrentDebugLocation(S.Where);
    // Who has no more turns than there are copies never gets behind them.
    Value *Long = A.CreateICmpUGE(S.Turns.emit(LinearEmitter{A, Start}), A.getInt64(uint64_t(std::max<int64_t>(R.MinTurns, Peel + 1))));
    A.CreateCondBr(Long, Front.First, P.Rest);
    Old->eraseFromParent();
    for (auto &[Phi, M] : P.Merged)
      M->addIncoming(Start.lookup(Phi), Before);
  }
  if (Peel && R.Reenter == ReenterMode::Paid) {
    // This loop goes on after a byte that matters, so there may be more to skip behind it. Back to the first copy, but only if
    // the kernel was worth its cost this time and enough is left for another go. A text full of such bytes stays scalar.
    Instruction *Old = End->getTerminator();
    IR A(Old);
    A.SetCurrentDebugLocation(S.Where);
    Value *Paid = A.CreateICmpUGE(K, A.getInt64(uint64_t(R.Long)));
    Value *More = A.CreateICmpUGE(A.CreateSub(Turns, K), A.getInt64(uint64_t(R.MinTurns + Peel)));
    A.CreateCondBr(A.CreateAnd(Paid, More), Front.First, P.Rest);
    Old->eraseFromParent();
    for (auto [Q, V] : zip_equal(Front.Phis, Moved))
      Q->addIncoming(V, End);
  }
  if (R.Place == Placement::RegionFar)
    moveOut(F, Cold, "evis.subset_scan", "seq_subset_scan");
}

// -- up to four runs behind one gate ----------------------------------------------------------------------------------------

void emitGatedRuns(Function &F, Loop &L, const DominatorTree &DT, const LoopInfo &LI, const DebugLoc &Where, ArrayRef<ByteRunSpec> Runs,
                   function_ref<Value *(size_t, LoopGuard::TurnGate &, int64_t)> Enough,
                   function_ref<RunEnd(size_t, LoopGuard::TurnGate &, BasicBlock *, BasicBlock *, bool)> Emit) {
  int64_t Peel = kMostCopies;
  for (const ByteRunSpec &R : Runs)
    Peel = std::min<int64_t>(Peel, R.PeelTurns);
  unsigned Copies = copies(L, Peel);
  const bool GoesOn = Copies && any_of(Runs, [](const ByteRunSpec &R) { return R.GoesOn; });
  // The whole way behind the gate becomes a function of its own if the plan says so, if the function has other loops, or if the loop is a search: that
  // one gets here once at most, and many get through it on a few bytes. In there the kernel stands in line, so there is one call and not two.
  // Not so for a loop that comes back again and again and has more state than fits into the registers for arguments: every run would write it to
  // the stack and read it back (6% of csv_core). There the gate stays, and only the scan and the copy are functions, as before.
  const bool Asked = any_of(Runs, [](const ByteRunSpec &R) { return R.Place == Placement::RegionFar; }), Many = keepsKernelsFar(F, LI);
  const bool Heavy = GoesOn && liveIns(L) > kMostArguments, Cold = !Heavy && (Asked || Many || (!GoesOn && Copies));
  const bool Far = !Cold && (Many || (Asked && F.getParent()->getTargetTriple().isOSBinFormatELF()));
  if (Cold && !GoesOn) // every copy of a turn takes a place in the branch predictor
    Copies = copies(L, std::min<int64_t>(Peel, 4));
  const unsigned Again = GoesOn ? copies(L, Runs[0].AgainTurns) : 0;
  LoopGuard::markLoweredLoop(L); // now, while the LoopInfo still knows the loop
  LoopGuard::TurnGate G(L, DT, LI, Where, Copies, Again);
  Value *Due = nullptr;
  for (size_t I = 0; I < Runs.size(); ++I) {
    Value *Ok = Enough(I, G, Copies ? Runs[I].MinTurns : Runs[I].Alone);
    Due = Due ? G.B.CreateOr(Due, Ok) : Ok;
  }
  // If it is moved out, all ways end in Out, with the number of turns that are done: 0 if there was no run. What follows from it is computed behind the
  // call, so that one number comes back, and with several ways also which one was taken. Both in one register was tried: the call got shorter,
  // but LLVM then kept fewer values of the loop in registers, and the program that has such a loop was slower.
  IR &B = G.B;
  BasicBlock *Before = G.No->getPrevNode();
  SmallVector<BasicBlock *, 5> Begin;
  for (size_t I = 0; I < Runs.size(); ++I)
    Begin.push_back(G.block("evis.gate"));
  BasicBlock *Out = Cold ? G.block("evis.out") : nullptr, *Miss = Cold ? G.block("evis.miss") : G.No;
  Begin.push_back(Miss);
  SmallVector<RunEnd, 4> Ends;
  for (size_t I = 0; I < Runs.size(); ++I) {
    Ends.push_back(Emit(I, G, Begin[I], Begin[I + 1], Far));
    if (Out)
      B.CreateBr(Out);
    else
      G.leave(Ends[I].End, Ends[I].Turns, Runs[I].Long, Runs[I].Moves);
  }
  if (!Cold) {
    G.close(Begin[0], Due);
    return;
  }
  B.SetInsertPoint(Miss);
  B.CreateBr(Out);
  SmallVector<BasicBlock *, 16> Blocks{Begin[0]}; // the way in comes first
  for (BasicBlock *X = Before->getNextNode(); X != G.No; X = X->getNextNode())
    if (X != Begin[0])
      Blocks.push_back(X);
  B.SetInsertPoint(Out);
  const unsigned Ways = unsigned(Runs.size());
  PHINode *K = B.CreatePHI(B.getInt64Ty(), Ways + 1), *Way = Ways > 1 ? B.CreatePHI(B.getInt64Ty(), Ways + 1) : nullptr;
  K->addIncoming(B.getInt64(0), Miss);
  if (Way)
    Way->addIncoming(B.getInt64(Ways), Miss);
  BasicBlock *After = G.block("evis.after");
  B.CreateBr(After);
  SmallVector<BasicBlock *, 4> Leave;
  for (unsigned I = 0; I < Ways; ++I) {
    K->addIncoming(Ends[I].Turns, Ends[I].End);
    if (Way)
      Way->addIncoming(B.getInt64(I), Ends[I].End);
    Leave.push_back(G.block("evis.leave"));
  }
  B.SetInsertPoint(After);
  if (Way) {
    SwitchInst *S = B.CreateSwitch(Way, G.No, Ways);
    for (unsigned I = 0; I < Ways; ++I)
      S->addCase(B.getInt64(I), Leave[I]);
  } else {
    B.CreateCondBr(B.CreateICmpNE(K, B.getInt64(0)), Leave[0], G.No);
  }
  for (unsigned I = 0; I < Ways; ++I)
    G.leave(Leave[I], K, Runs[I].Long, Runs[I].Moves);
  G.close(Begin[0], Due);
  moveOut(F, Blocks, "evis.parser_run", "seq_parser_run");
}

} // namespace detail
} // namespace evis::seq
