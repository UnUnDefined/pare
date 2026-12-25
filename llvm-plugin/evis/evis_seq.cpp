// evis_seq.cpp - Engine B: which entry goes to which rewrite, the two surveys, the kernels as functions, and the digests of old plans.
//
//   evis_seq_lower.cpp       scans, limbs, codecs, sums and checksums
//   evis_seq_parsers.cpp     runs of idle bytes in a state of a parser, and states as bits
//   evis_seq_vec_prefix.cpp  the turns of a loop that do not grow a buffer
//   evis_seq_bitbuf.cpp      bit buffers that are filled up byte by byte
//   evis_seq_byterun.cpp     what all searches for the end of a run of bytes have in common: classes, kernels, gates, the way back
//
// Who calls lowerSingle or lowerParserRunGroup has found the header and the loads of all entries of a function before the first rewrite, for a
// rewrite moves the numbers of blocks. Afterwards the DominatorTree and the LoopInfo that were passed in are out of date.
#include "evis_seq_byterun.h"

#include "llvm/Analysis/CFG.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;

namespace evis {
// As evis_digests.h declares them. This engine includes nothing of the project but its own headers.
const char *evisSeqKernelDigest();
std::string legacySeqLowerDigest();
std::string legacySeqParsersDigest();
} // namespace evis

namespace evis::seq {
#include "evis_seq_kernels.inc"

// Between the files of this engine, beside evis_seq_byterun.h. evis_seq.h is all that the others see.
namespace detail {
bool lowerCounted(LoopSite &S);                                                                      // evis_seq_lower.cpp
bool lowerParserBits(LoopSite &S);                                                                   // evis_seq_parsers.cpp
bool lowerVecPrefix(LoopSite &S, FunctionAnalysisManager &FAM, FunctionPassManager &Polish);         // evis_seq_vec_prefix.cpp
void emitLowerKernels(Module &M, StringRef Folds);
void emitParserKernels(Module &M);
bool lowerSubsetScan(LoopSite &S);                                     // evis_seq_subset_scan.cpp
void surveySubsetScan(Function &F, StringRef Print, StringRef OutDir); // appends lines to <OutDir>/subset_scan.jsonl
void emitSubsetWidenKernel(Module &M);
bool lowerVarint(LoopSite &S); // evis_seq_varint.cpp
json::Array surveyVarint(Function &F);
void emitVarintKernels(Module &M);
bool lowerBitbuf(LoopSite &S);                                     // evis_seq_bitbuf.cpp
void surveyBitbuf(Function &F, StringRef Print, StringRef OutDir); // appends lines to <OutDir>/bitbuf.jsonl
void emitBitbufKernels(Module &M);
bool lowerBitclosed(LoopSite &S);                                     // evis_seq_bitclosed.cpp
void surveyBitclosed(Function &F, StringRef Print, StringRef OutDir); // appends lines to <OutDir>/bitclosed.jsonl
void emitBitclosedKernels(Module &M);
bool lowerUnrolledLimbsFunction(Function &F, const TargetFeatures &Features, AAResults *AA,
                                int64_t BlockIdx, unsigned RequestedLimbs, StringRef Mode, std::string &Why);
json::Array surveyUnrolledLimbs(Function &F);
} // namespace detail

namespace {

// The search of seq_scan as a function: i64 (ptr from, i64 turns, ptr rows), one row of 32 bytes for each register that the class wants. In a program it
// stands in line and its registers hold constants. This is the same text, to be run and looked at.
void emitScanKernels(Module &M) {
  Type *I64 = Type::getInt64Ty(M.getContext()), *Ptr = PointerType::get(M.getContext(), 0);
  auto *T = FunctionType::get(I64, {Ptr, I64, Ptr}, false);
  for (const detail::ClassRow &C : detail::byteClasses(detail::SearchText::Scan)) {
    const std::string Body = detail::searchBodyWithRowsInMemory(C);
    emitAsmKernelFunction(M, (Twine("evis_seq_scan_") + C.Name + "_" + sha256Hex(Body).substr(0, 16)).str(), Body, T);
  }
}

void writeSurvey(const Module &M, StringRef Hook, StringRef Dir, json::Object O) {
  O["module"] = M.getModuleIdentifier();
  O["hook"] = Hook;
  std::string S;
  raw_string_ostream(S) << json::Value(std::move(O)) << "\n";
  const std::string Path = (Dir + "/" + sha256Hex((Hook + ":" + M.getModuleIdentifier()).str()).substr(0, 24) + ".json").str();
  std::error_code EC;
  raw_fd_ostream OS(Path, EC);
  if (EC)
    errs() << "evis: " << Path << ": " << EC.message() << "\n";
  else
    OS << S;
}

// The digest that whoever reads this survey compares with his own: that of the old planner if the old variable asked for the survey.
std::string digestFor(StringRef Dir, const EvisConfig::LegacyPaths &Old, std::string (*Legacy)()) {
  return EvisConfig::get().LegacyEnv && !Old.Survey.empty() && Dir == Old.Survey ? Legacy() : evisSeqKernelDigest();
}

} // namespace

// -- lowering ---------------------------------------------------------------------------------------------------------

bool lowerSingle(LoopSite &S, const LoweringEntry &E, FunctionAnalysisManager &FAM, FunctionPassManager *PolishFPM) {
  S.Entry = &E;
  if (E.Kind == "seq_parser_run")
    return S.fail("such entries go through lowerParserRunGroup");
  if (!isFunctionEligible(S.F, /*AllowMinSize=*/true))
    return S.fail("an attribute of the function forbids it");
  if (!isStandardLoopEntry(S.L))
    return S.fail("the loop is entered in an unusual way");
  if (LoopGuard::isLowered(S.L))
    return S.fail("another entry was there first");
  bool Done;
  if (E.Kind == "seq_vec_prefix")
    Done = PolishFPM ? detail::lowerVecPrefix(S, FAM, *PolishFPM) : S.fail("there is no pipeline for the new function");
  else if (E.Kind == "seq_parser_bits")
    Done = detail::lowerParserBits(S);
  else if (E.Kind == "seq_subset_scan")
    Done = detail::lowerSubsetScan(S);
  else if (E.Kind == "seq_varint_decode")
    Done = detail::lowerVarint(S);
  else if (E.Kind == "seq_bitbuf_refill")
    Done = detail::lowerBitbuf(S);
  else if (E.Kind == "seq_bitclosed")
    Done = detail::lowerBitclosed(S);
  else
    Done = detail::lowerCounted(S);
  if (Done && verifyFunction(S.F, &errs()))
    report_fatal_error("evis: broken IR in " + S.F.getName() + " after " + E.Kind);
  return Done;
}

// -- surveys ----------------------------------------------------------------------------------------------------------

bool lowerUnrolledLimbsFunction(Function &F, const TargetFeatures &Features, AAResults *AA,
                                int64_t BlockIdx, unsigned RequestedLimbs, StringRef Mode, std::string &Why) {
  bool Done = detail::lowerUnrolledLimbsFunction(F, Features, AA, BlockIdx, RequestedLimbs, Mode, Why);
  if (Done && verifyFunction(F, &errs()))
    report_fatal_error("evis: broken IR in " + F.getName() + " after seq_limbs(unrolled)");
  return Done;
}

void SeqSurvey::lower(Function &F, const FunctionFingerprint &FP) {
  if (F.isDeclaration())
    return;
  if (json::Array UL = detail::surveyUnrolledLimbs(F); !UL.empty()) {
    Functions[F.getName().str()] = FP.own(F);
    UnrolledLimbs[F.getName().str()] = std::move(UL);
  }
  SmallVector<std::pair<const BasicBlock *, const BasicBlock *>, 8> Back;
  FindFunctionBackedges(F, Back);
  if (Back.empty()) // there is nothing to plan in it
    return;
  Functions[F.getName().str()] = FP.own(F);
  detail::surveySubsetScan(F, FP.own(F), EvisConfig::get().Survey); // nothing if only an older variable has asked for a survey
  detail::surveyBitbuf(F, FP.own(F), EvisConfig::get().Survey);
  detail::surveyBitclosed(F, FP.own(F), EvisConfig::get().Survey);
  if (json::Array Found = detail::surveyVarint(F); !Found.empty())
    Varint[F.getName().str()] = std::move(Found);
}

void SeqSurvey::tables(Module &M) {
  const DataLayout &DL = M.getDataLayout();
  Type *Byte = Type::getInt8Ty(M.getContext());
  auto At = [&](const GlobalVariable &G, uint64_t I) { return dyn_cast_or_null<ConstantInt>(ConstantFoldLoadFromConst(const_cast<Constant *>(G.getInitializer()), Byte, APInt(64, I), DL)); };
  for (GlobalVariable &G : M.globals()) {
    if (!G.isConstant() || !G.hasDefinitiveInitializer())
      continue;
    const uint64_t Size = DL.getTypeAllocSize(G.getValueType());
    // What tables hold that other modules only declare: hints for the planner, checked by the program.
    if (!G.hasLocalLinkage() && Size == 256) {
      std::string Row;
      for (unsigned I = 0; I < 256; ++I)
        if (auto *C = At(G, I))
          Row.push_back(char(C->getZExtValue()));
      if (Row.size() == 256)
        Tables[G.getName().str()] = toHex(Row, /*LowerCase=*/true);
    }
    // Constants of which some bytes have no value here: padding, or the address of something. A contract leaves all of such a constant out, and a
    // table in a struct beside its parameters is one. The planner gets the bytes there are, and has to prove that a loop reads no others.
    if (!G.hasName() || G.isThreadLocal() || G.isExternallyInitialized() || Size < 256 || Size > 1 << 17 ||
        isa<ConstantDataSequential, ConstantAggregateZero>(G.getInitializer()))
      continue;
    std::string Bytes(Size, '\0');
    json::Array Without; // [from, to), one after the other
    uint64_t From = Size;
    for (uint64_t I = 0; I <= Size; ++I) {
      auto *C = I < Size ? At(G, I) : nullptr;
      if (C)
        Bytes[I] = char(C->getZExtValue());
      if (!C && I < Size)
        From = std::min(From, I);
      else if (From < Size)
        Without.push_back(json::Array{int64_t(From), int64_t(I)}), From = Size;
    }
    if (!Without.empty())
      Holes[G.getName().str()] = json::Object{{"bytes", toHex(Bytes, /*LowerCase=*/true)}, {"without", std::move(Without)}};
  }
}

void SeqSurvey::write(const Module &M, StringRef Hook, StringRef LowerDir, StringRef ParsersDir) {
  const EvisConfig::LegacyFiles &Old = EvisConfig::get().Legacy;
  if (!LowerDir.empty())
    writeSurvey(M, Hook, LowerDir, json::Object{{"kernels", digestFor(LowerDir, Old.Lower, legacySeqLowerDigest)}, {"functions", std::move(Functions)}, {"tables", std::move(Tables)}, {"holes", std::move(Holes)}, {"varint", std::move(Varint)}, {"unrolled_limbs", std::move(UnrolledLimbs)}});
  if (!ParsersDir.empty())
    writeSurvey(M, Hook, ParsersDir, json::Object{{"kernels", digestFor(ParsersDir, Old.Parsers, legacySeqParsersDigest)}, {"functions", std::move(Parsers)}});
  Functions = json::Object(), Tables = json::Object(), Holes = json::Object(), Parsers = json::Object(), Varint = json::Object(), UnrolledLimbs = json::Object();
}

void surveyLowerModule(Module &M, const FunctionFingerprint &FP, StringRef Hook, StringRef OutDir) {
  SeqSurvey S;
  for (Function &F : M)
    S.lower(F, FP);
  S.tables(M);
  S.write(M, Hook, OutDir, "");
}

// -- kernels ----------------------------------------------------------------------------------------------------------

PreservedAnalyses EvisSeqKernelsPass::run(Module &M, ModuleAnalysisManager &) {
  emitScanKernels(M);
  detail::emitLowerKernels(M, EvisConfig::get().KernelsEmit);
  detail::emitParserKernels(M);
  detail::emitSubsetWidenKernel(M);
  detail::emitVarintKernels(M);
  detail::emitBitbufKernels(M);
  detail::emitBitclosedKernels(M);
  if (verifyModule(M, &errs()))
    report_fatal_error("evis: broken IR in the kernels of Engine B");
  return PreservedAnalyses::none();
}

} // namespace evis::seq

// -- the digests of old plans, see evis_digests.h -----------------------------------------------------------------------

std::string evis::legacySeqLowerDigest() {
  std::string All = seq::kScan;
  for (const seq::ScanClass &C : seq::kClasses)
    All += std::string(C.Name) + ":" + C.Text;
  return sha256Hex(All + seq::kMulAcc);
}

std::string evis::legacySeqParsersDigest() {
  std::string All = std::string(seq::kRun) + seq::kParserCopy + seq::kClass_nib + "ir-1";
  for (const seq::ScanClass &C : seq::kClasses)
    All += std::string(C.Name) + ":" + C.Text;
  return sha256Hex(All);
}
