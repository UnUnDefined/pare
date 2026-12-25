// evis_seq_byterun.cpp - Engine B: the code for a run of bytes, whoever found it. See evis_seq_byterun.h.
//
// WHY IT MAY BE BELIEVED. A front end has executed a turn for each byte of the set and vouches for ByteRunSpec::Set, Moves and the counters. What is asked
// here is asked of the values that the header phis have at that very moment, on every visit: that enough turns are left, and that a table of the
// program still says what the plan expects. The kernels are the texts of evis_seq_kernels.inc, proved for every address, length and content. The loop itself is never
// changed, and does every turn that is left.
//
// A visit after another one is no new case: it asks everything again, of the values that the phis have then. In between lies at least one turn of the
// loop itself, so the program gets on even if a visit has skipped nothing.
#include "evis_seq_byterun.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/MDBuilder.h"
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

bool readCredit(const LoweringEntry &E, ByteRunSpec &R, std::string &Why) {
  constexpr int64_t kMost = 1 << 20;
  const CreditRule Usual;
  R.HasCredit = E.has("first") || E.has("ask") || E.has("cap");
  R.Credit = {E.paramInt("first", Usual.First), E.paramInt("ask", Usual.Ask), E.paramInt("cap", Usual.Cap)};
  const auto &[First, Ask, Cap] = R.Credit;
  if (First >= 0 && First <= kMost && Ask >= 1 && Ask <= kMost && Cap >= 0 && Cap <= kMost) // for nothing, a text full of bytes that matter would be asked for ever
    return true;
  Why = "a credit that makes no sense";
  return false;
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
  // Keep the 256-byte table loads inside the scan block: hoisting them across an outer gate loop makes the allocator keep
  // eight ymm registers live through the wait loop and spill/reload them around the scan on every visit.
  auto *FT = FunctionType::get(Table->getType(), {Table->getType()}, false);
  CallInst *Keep = B.CreateCall(FT, InlineAsm::get(FT, "", "=r,0", /*hasSideEffects=*/true), {Table});
  Keep->setDoesNotThrow();
  Keep->addFnAttr(Attribute::WillReturn);
  Table = Keep;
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

// Turns in front of a search. Every copy of a turn takes a place in the branch predictor, so there were few of them. But who gets to the gate with a token of 9 to 15 bytes has paid
// for it and for the call, and saved nothing. So with a plan that counts the turns on the way back as copies too, a search gets those as well, for it has no such way.
constexpr unsigned kSearchCopies = 4, kSearchCopiesMost = 16, kSearchCopied = 1024; // the last one: LLVM instructions in all of them

// LoopGuard::peelLoop for a function that has changed since anybody looked at it
LoopGuard::Peeled peelAnew(const Loop &L, unsigned Count) {
  const DominatorTree Tree(*L.getHeader()->getParent());
  const LoopInfo Loops(Tree);
  return LoopGuard::peelLoop(*Loops.getLoopFor(L.getHeader()), Count, Tree, Loops);
}

// `Again` more copies of a turn that lead to the gate, for a loop that has none on the way back. Nobody comes to them yet. As `turns` in
// evis_loop_utils.cpp does it, but there may be no copies in front.
LoopGuard::Peeled wayBack(const Loop &L, unsigned Again) {
  LoopGuard::Peeled R = peelAnew(L, Again);
  BasicBlock *Before = R.First->getSinglePredecessor(); // nobody else comes to the first copy
  Before->getTerminator()->replaceSuccessorWith(R.First, R.Gate);
  for (auto [Q, P] : zip_equal(R.Phis, R.Gate->phis()))
    P.addIncoming(Q->removeIncomingValue(0u, /*DeletePHIIfEmpty=*/false), Before);
  return R;
}

// Who has fewer than `Least` turns from the start gets a loop of his own, which is a copy of this one as it is, notes and all. Around a gate to which one comes back
// more values have to be kept than there are registers for free, and a loop that both use would make the short text save and restore them: that was 20% of a text of
// 9 to 15 bytes.
void shortTextsApart(const ByteRunSite &S, int64_t Least) {
  const MDNode *Notes = S.L.getLoopID();
  const LoopGuard::Peeled R = LoopGuard::peelLoop(S.L, 1, S.DT, S.LI); // one turn, which goes on to R.Gate. Now it goes on to itself
  BasicBlock *Before = R.First->getSinglePredecessor();
  LLVMContext &X = Before->getContext();
  MDNode *Mine = nullptr;
  if (Notes) { // a node says which loop it is, so each has its own
    SmallVector<Metadata *, 8> Ops{nullptr};
    append_range(Ops, drop_begin(Notes->operands()));
    Mine = MDNode::getDistinct(X, Ops);
    Mine->replaceOperandWith(0, Mine);
  }
  Now Start;
  for (auto [Q, G, P] : zip_equal(R.Phis, R.Gate->phis(), S.L.getHeader()->phis())) {
    Start[&P] = Q->getIncomingValue(0u);
    for (unsigned I = 0; I < G.getNumIncomingValues(); ++I)
      Q->addIncoming(G.getIncomingValue(I), G.getIncomingBlock(I));
    while (G.getNumIncomingValues())
      G.removeIncomingValue(0u, /*DeletePHIIfEmpty=*/false);
    G.addIncoming(Start[&P], Before);
  }
  const SmallSetVector<BasicBlock *, 4> Latches(pred_begin(R.Gate), pred_end(R.Gate));
  for (BasicBlock *B : Latches) {
    B->getTerminator()->replaceSuccessorWith(R.Gate, R.First);
    B->getTerminator()->setMetadata(LLVMContext::MD_loop, Mine);
  }
  Instruction *Old = Before->getTerminator();
  IR A(Old);
  A.SetCurrentDebugLocation(S.Where);
  A.CreateCondBr(A.CreateICmpUGE(S.Turns.emit(LinearEmitter{A, Start}), A.getInt64(uint64_t(Least))), R.Gate, R.First);
  Old->eraseFromParent();
}

// The edges to `Old` from copies to which nobody comes yet lead to `To` in place of it. Returns what the header phis have there.
SmallVector<PHINode *, 8> lead(BasicBlock *Old, BasicBlock *To) {
  const DominatorTree Tree(*Old->getParent());
  SmallVector<BasicBlock *, 4> Ends; // one for each edge
  copy_if(predecessors(Old), std::back_inserter(Ends), [&](BasicBlock *X) { return !Tree.isReachableFromEntry(X); });
  SmallVector<PHINode *, 8> Out;
  for (PHINode &G : Old->phis()) {
    PHINode *P = PHINode::Create(G.getType(), unsigned(Ends.size()), "", To);
    for (BasicBlock *X : Ends)
      P->addIncoming(G.removeIncomingValue(X, /*DeletePHIIfEmpty=*/false), X);
    Out.push_back(P);
  }
  for (BasicBlock *X : Ends)
    X->getTerminator()->replaceSuccessorWith(Old, To);
  return Out;
}

// How likely a branch goes the one way and the other. Without that LLVM takes the gate for the inside of a hot loop, and what its kernels need is kept in registers,
// or saved and loaded again, also for those who never get to them. That was 1% of csv_core.
MDNode *likely(LLVMContext &X, uint32_t Yes, uint32_t No) { return MDBuilder(X).createBranchWeights(Yes, No); }

// The credit of a loop in which only the byte decides, see CreditRule. It is settled on the way back and not right behind a run, so a loop that ends
// in the turns in between pays nothing for it.
class Purse {
public:
  // P.Test is the gate, and the copies in Back lead there. Nobody comes to them yet.
  Purse(const LoopGuard::PreheaderFork &P, const LoopGuard::Peeled &Back, const CreditRule &C, const DebugLoc &Where) : Back(Back), Where(Where) {
    BasicBlock *Gate = P.Test;
    LLVMContext &X = Gate->getContext();
    Type *I64 = Type::getInt64Ty(X);
    BasicBlock *Check = BasicBlock::Create(X, "evis.credit", Gate->getParent(), P.Rest);
    const SmallVector<PHINode *, 8> At = lead(Gate, Check);
    for (auto [G, M, V] : zip_equal(Gate->phis(), P.Merged, At))
      G.addIncoming(V, Check), M.second->addIncoming(V, Check);
    Sum = PHINode::Create(I64, 4, "", Back.First->getFirstNonPHIIt());
    Now = PHINode::Create(I64, 4, "", Gate->getFirstNonPHIIt());
    IR B(Check);
    B.SetCurrentDebugLocation(Where);
    Value *Next = B.CreateBinaryIntrinsic(Intrinsic::smin, B.CreateSub(Sum, B.getInt64(uint64_t(C.Ask))), B.getInt64(uint64_t(C.Cap)));
    B.CreateCondBr(B.CreateICmpSGE(Next, B.getInt64(0)), Gate, P.Rest)->setMetadata(LLVMContext::MD_prof, likely(X, 1, 1));
    for (BasicBlock *E : predecessors(Gate))
      Now->addIncoming(E == Check ? Next : ConstantInt::getSigned(I64, C.First), E);
  }

  // K turns are done at End, which goes to Rest or to Back. From now on it always goes to Back, whose phis have their values from End already.
  void ran(BasicBlock *End, Value *K) {
    Instruction *Old = End->getTerminator();
    auto *Asked = isa<CondBrInst>(Old) ? dyn_cast<Instruction>(cast<CondBrInst>(Old)->getCondition()) : nullptr;
    for (BasicBlock *S : SmallVector<BasicBlock *, 2>(successors(End)))
      if (S != Back.First)
        S->removePredecessor(End, /*KeepOneInputPHIs=*/true);
    IR B(Old);
    B.SetCurrentDebugLocation(Where);
    Sum->addIncoming(B.CreateAdd(Now, K), End);
    B.CreateBr(Back.First);
    Old->eraseFromParent();
    if (Asked && Asked->use_empty())
      Asked->eraseFromParent();
  }

private:
  const LoopGuard::Peeled &Back;
  const DebugLoc Where;
  PHINode *Now, *Sum; // the credit at the gate, and what a visit has made of it
};

constexpr unsigned kRoundMulti = 4; // turns per wait round for multi-block loops (single-block loops use 1 turn/round so the wait loop fits in one cache line)

// The other half of CreditRule, for a loop whose state decides as well. A visit that was worth it goes back to the gate as it would without a credit, and
// pays nothing for this. Any other goes through rounds of copies, and at the gate stands only how many of them it will be the next time.
class Patience {
public:
  // P.Test is the gate, and the copies in Round lead to a block in front of it. Nobody comes to them yet.
  Patience(LoopGuard::PreheaderFork &P, const LoopGuard::Peeled &Round, bool AllowUnroll, const DebugLoc &Where) : P(P), Round(Round) {
    BasicBlock *Gate = P.Test;
    LLVMContext &X = Gate->getContext();
    Type *I64 = Type::getInt64Ty(X);
    BasicBlock *Turned = BasicBlock::Create(X, "evis.wait", Gate->getParent(), P.Rest);
    const SmallVector<PHINode *, 8> At = lead(Round.Gate, Turned);
    for (auto [Q, G, V] : zip_equal(Round.Phis, Gate->phis(), At))
      Q->addIncoming(V, Turned), G.addIncoming(V, Turned);
    Left = PHINode::Create(I64, 4, "", Round.First->getFirstNonPHIIt());
    Now = PHINode::Create(I64, 4, "", Gate->getFirstNonPHIIt());
    IR B(Turned);
    B.SetCurrentDebugLocation(Where);
    Value *Fewer = B.CreateSub(Left, B.getInt64(1)), *Twice = B.CreateShl(Now, 1);
    auto *Latch = B.CreateCondBr(B.CreateICmpEQ(Fewer, B.getInt64(0)), Gate, Round.First);
    LoopGuard::markLoweredLatch(*Latch, /*DisableVectorize=*/true, /*DisableUnroll=*/!AllowUnroll, /*AlignBytes=*/64);
    Latch->setMetadata(LLVMContext::MD_prof, likely(X, 1, 31));
    Left->addIncoming(Fewer, Turned);
    for (BasicBlock *E : predecessors(Gate))
      Now->addIncoming(E == Turned ? Twice : B.getInt64(1), E);
  }

  // End goes to Rest, in some cases or always. Now it waits in place of that.
  void wait(BasicBlock *End) {
    for (auto [Q, M] : zip_equal(Round.Phis, P.Merged))
      Q->addIncoming(M.second->getIncomingValueForBlock(End), End);
    Left->addIncoming(Now, End);
    P.Rest->removePredecessor(End, /*KeepOneInputPHIs=*/true);
    End->getTerminator()->replaceSuccessorWith(P.Rest, Round.First);
  }

private:
  const LoopGuard::PreheaderFork &P;
  const LoopGuard::Peeled Round;
  PHINode *Now, *Left; // rounds: how many if this visit is for nothing, and how many are still to come
};

} // namespace

uint64_t turnSize(const Loop &L) {
  uint64_t N = 0;
  for (const BasicBlock *B : L.blocks())
    N += B->size();
  return N;
}

unsigned copies(const Loop &L, int64_t Turns) {
  std::string Why;
  return turnSize(L) <= kLongest && LoopGuard::canPeelLoop(L, Why) ? unsigned(std::clamp<int64_t>(Turns, 0, kMostCopies)) : 0;
}

// -- one run in front of a loop -------------------------------------------------------------------------------------------

void emitByteRun(const ByteRunSpec &R, const ByteRunSite &S) {
  BasicBlock *const H = S.L.getHeader();
  Function &F = *H->getParent();
  LLVMContext &X = F.getContext();
  const bool Scan = R.Text == SearchText::Scan;
  const int64_t Peel = R.PeelTurns;
  const bool Credit = R.Reenter == ReenterMode::Credit;
  LoopGuard::Peeled Front, Back;
  // Who has no more turns than there are copies never gets behind them.
  const int64_t AtFirst = std::max<int64_t>(R.MinTurns, Peel + 1);
  if (Credit && R.Entry == EntryOrder::LengthFirst)
    shortTextsApart(S, AtFirst);
  if (Peel)
    Front = Credit ? peelAnew(S.L, R.PeelTurns) : LoopGuard::peelLoop(S.L, R.PeelTurns, S.DT, S.LI);
  if (Credit)
    Back = wayBack(S.L, R.AgainTurns);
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

  if (Twice && !Credit) {
    BasicBlock *Before = Front.First->getSinglePredecessor(); // nobody else comes to the first copy yet
    Now Start;
    for (auto [Q, M] : zip_equal(Front.Phis, P.Merged))
      Start[M.first] = Q->getIncomingValue(0u);
    Instruction *Old = Before->getTerminator();
    IR A(Old);
    A.SetCurrentDebugLocation(S.Where);
    Value *Long = A.CreateICmpUGE(S.Turns.emit(LinearEmitter{A, Start}), A.getInt64(uint64_t(AtFirst)));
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
  if (Credit) {
    for (auto [Q, V] : zip_equal(Back.Phis, Moved))
      Q->addIncoming(V, End);
    Purse(P, Back, R.Credit, S.Where).ran(End, K);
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
  const bool Knows = all_of(Runs, [](const ByteRunSpec &R) { return R.HasCredit; });
  if (Cold && !GoesOn) {
    const int64_t Most = std::min<int64_t>(Peel + Runs[0].AgainTurns, kSearchCopiesMost);
    Copies = copies(L, Knows && uint64_t(Most) * turnSize(L) <= kSearchCopied ? Most : std::min<int64_t>(Peel, kSearchCopies));
  }
  const unsigned Again = GoesOn ? copies(L, Runs[0].AgainTurns) : 0;
  const bool Credit = Knows && Again, Waits = Credit && any_of(Runs, [](const ByteRunSpec &R) { return R.AsksState; });
  LoopGuard::markLoweredLoop(L); // now, while the LoopInfo still knows the loop
  BasicBlock *BeforePeels = L.getHeader()->getPrevNode();
  const unsigned PerRound = L.getNumBlocks() == 1 ? 1u : kRoundMulti;
  LoopGuard::Peeled Round;
  if (Waits)
    Round = wayBack(L, PerRound);
  std::optional<DominatorTree> Tree; // of the function with these copies in it
  std::optional<LoopInfo> Loops;
  if (Waits)
    Tree.emplace(F), Loops.emplace(*Tree);
  LoopGuard::TurnGate G(Waits ? *Loops->getLoopFor(L.getHeader()) : L, Waits ? *Tree : DT, Waits ? *Loops : LI, Where, Copies, Again);
  Value *Due = nullptr;
  for (size_t I = 0; I < Runs.size(); ++I) {
    Value *Ok = Enough(I, G, Copies ? Runs[I].MinTurns : Runs[I].Alone);
    Due = Due ? G.B.CreateOr(Due, Ok) : Ok;
  }
  std::optional<Purse> Money;
  std::optional<Patience> Calm;
  if (Waits) {
    Calm.emplace(G.P, Round, PerRound == 1, Where);
    // Without weights on the peeled copies' loop-exit checks, LLVM assumes 50% exit per copy (0.5^8 < 0.004 at the gate)
    // and marks the wait loop cold, skipping loop alignment and spilling registers inside it.
    SmallPtrSet<BasicBlock *, 32> Inside;
    for (BasicBlock *X = BeforePeels ? BeforePeels->getNextNode() : &F.front(); X != G.P.Rest; X = X->getNextNode())
      Inside.insert(X);
    for (BasicBlock *X : Inside)
      if (X != G.P.Test && X != G.No)
        if (auto *Br = dyn_cast<CondBrInst>(X->getTerminator()); Br && !Br->getMetadata(LLVMContext::MD_prof))
          if (const bool A = Inside.count(Br->getSuccessor(0)), B = Inside.count(Br->getSuccessor(1)); A != B)
            Br->setMetadata(LLVMContext::MD_prof, likely(F.getContext(), A ? 15 : 1, B ? 15 : 1));
  } else if (Credit) {
    Money.emplace(G.P, G.Back, Runs[0].Credit, Where);
  }
  auto Leave = [&](BasicBlock *End, Value *K, size_t I) {
    G.leave(End, K, Calm ? Runs[I].Credit.Ask : Runs[I].Long, Runs[I].Moves);
    if (Money)
      Money->ran(End, K);
    if (Calm)
      Calm->wait(End);
  };
  // No run could be asked. With a credit that is a visit too, one that skipped nothing.
  auto Missed = [&](BasicBlock *End) {
    if (!Calm)
      return Leave(End, G.B.getInt64(0), 0);
    G.B.SetInsertPoint(End);
    G.B.CreateBr(G.P.Rest);
    G.P.skip(End);
    Calm->wait(End);
  };
  auto Close = [&](BasicBlock *Fast) {
    G.close(Fast, Due);
    if (Credit)
      G.P.Test->getTerminator()->setMetadata(LLVMContext::MD_prof, likely(F.getContext(), Waits ? 7 : 1, Waits ? 1 : 7));
  };
  // If it is moved out, all ways end in Out, with the number of turns that are done: 0 if there was no run. What follows from it is computed behind the
  // call, so that one number comes back, and with several ways also which one was taken. Both in one register was tried: the call got shorter,
  // but LLVM then kept fewer values of the loop in registers, and the program that has such a loop was slower.
  IR &B = G.B;
  BasicBlock *Before = G.No->getPrevNode();
  SmallVector<BasicBlock *, 5> Begin;
  for (size_t I = 0; I < Runs.size(); ++I)
    Begin.push_back(G.block("evis.gate"));
  BasicBlock *Out = Cold ? G.block("evis.out") : nullptr, *Miss = Cold || Credit ? G.block("evis.miss") : G.No;
  Begin.push_back(Miss);
  SmallVector<RunEnd, 4> Ends;
  for (size_t I = 0; I < Runs.size(); ++I) {
    Ends.push_back(Emit(I, G, Begin[I], Begin[I + 1], Far));
    if (Out)
      B.CreateBr(Out);
    else
      Leave(Ends[I].End, Ends[I].Turns, I);
  }
  if (!Cold) {
    if (Credit)
      Missed(Miss);
    Close(Begin[0]);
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
  SmallVector<BasicBlock *, 4> Behind;
  for (unsigned I = 0; I < Ways; ++I) {
    K->addIncoming(Ends[I].Turns, Ends[I].End);
    if (Way)
      Way->addIncoming(B.getInt64(I), Ends[I].End);
    Behind.push_back(G.block("evis.leave"));
  }
  BasicBlock *None = Waits ? G.block("evis.none") : Credit ? Behind[0] : G.No; // with K = 0 nothing moves
  B.SetInsertPoint(After);
  if (Way) {
    SwitchInst *S = B.CreateSwitch(Way, None, Ways);
    for (unsigned I = 0; I < Ways; ++I)
      S->addCase(B.getInt64(I), Behind[I]);
  } else if (None == Behind[0]) {
    B.CreateBr(None);
  } else {
    B.CreateCondBr(B.CreateICmpNE(K, B.getInt64(0)), Behind[0], None);
  }
  for (unsigned I = 0; I < Ways; ++I)
    Leave(Behind[I], K, I);
  if (Waits)
    Missed(None);
  Close(Begin[0]);
  moveOut(F, Blocks, "evis.parser_run", "seq_parser_run");
}

} // namespace detail
} // namespace evis::seq
