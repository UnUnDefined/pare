// evis_seq.h - Engine B: loops in which one turn depends on the one before. FROZEN (Wave E.0).
//
// evis_seq_lower.cpp is pare_x86_lower.cpp, evis_seq_parsers.cpp is pare_x86_parsers.cpp, evis_seq_vec_prefix.cpp is pare_vec_prefix.cpp, evis_seq_subset_scan.cpp
// skips bytes of any set, evis_seq_varint.cpp decodes numbers of one to four bytes, and evis_seq.cpp is what they share: the choice by kind, EvisSeqKernelsPass, SeqSurvey::write and the two old digests of evis_digests.h. The assembly is in
// evis_seq_kernels.inc, which the .cpp files that need it include inside `namespace evis::seq`.
#ifndef EVIS_SEQ_H
#define EVIS_SEQ_H

#include "evis_common.h"

#include "llvm/ADT/SmallPtrSet.h"

namespace evis::seq {

// -- lowering -----------------------------------------------------------------------------------------------------------

// What the kinds need, all of it asked with S.Features.has(...):
//   seq_scan, seq_parser_run    AVX2, BMI, BMI2
//   seq_limbs                   ADX, BMI2, 64Bit
//   seq_hex_decode, seq_hex_encode, seq_adler4    AVX2
//   seq_crc32c, seq_crc32c_step CRC32, 64Bit
//   seq_crc_fold                PCLMUL, SSSE3; twice as wide with AVX2 and VPCLMULQDQ
//   seq_parser_bits             AVX2, BMI, BMI2, PCLMUL, POPCNT
//   seq_subset_scan             AVX2, BMI, BMI2, 64Bit
//   seq_varint_decode           AVX2

// One entry of any kind but seq_parser_run. PolishFPM is for seq_vec_prefix alone and may be null for the others.
bool lowerSingle(LoopSite &S, const LoweringEntry &E, llvm::FunctionAnalysisManager &FAM, llvm::FunctionPassManager *PolishFPM);
bool lowerUnrolledLimbsFunction(llvm::Function &F, const TargetFeatures &Features, llvm::AAResults *AA,
                                int64_t BlockIdx, unsigned RequestedLimbs, llvm::StringRef Mode, std::string &Why);

// One to four entries seq_parser_run for the same loop and the same load share one LoopGuard::TurnGate. WhyOut[i] is empty if entry i was
// lowered. True if at least one was.
bool lowerParserRunGroup(llvm::Function &F, llvm::Loop &L, llvm::DominatorTree &DT, llvm::LoopInfo &LI, const TargetFeatures &Features,
                         llvm::AAResults &AA, llvm::LoadInst *ByteLoad, llvm::ArrayRef<const LoweringEntry *> Group,
                         llvm::MutableArrayRef<std::string> WhyOut);

// EVIS_VEC_PREFIX=1: the loops around a growing buffer that no entry of the plan names. Makes new functions at the end of the module, marked
// "evis-outlined". Whoever walks over the functions of a module has to have made the list before.
bool tryOptInVecPrefix(llvm::Function &F, llvm::FunctionAnalysisManager &FAM, llvm::FunctionPassManager &PolishFPM,
                       const llvm::SmallPtrSetImpl<const llvm::BasicBlock *> &ClaimedHeaders);

// -- surveys. They change nothing ---------------------------------------------------------------------------------------

void surveyLowerModule(llvm::Module &M, const FunctionFingerprint &FP, llvm::StringRef Hook, llvm::StringRef OutDir);
void surveyParsersModule(llvm::Module &M, llvm::FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, llvm::StringRef Hook, llvm::StringRef OutDir);
void surveyVecPrefixFunction(llvm::Function &F, llvm::FunctionAnalysisManager &FAM, llvm::FunctionPassManager &PolishFPM, llvm::StringRef OutFile);

// The first two under fat LTO, where functions pass by one at a time and the file is written at the end of the link. evis_plugin.cpp keeps one per
// PassBuilder: tables() at FullLinkTimeOptimizationEarly, lower() and parsers() at VectorizerStart, write() at FullLinkTimeOptimizationLast. The two module
// forms above do the same in one go.
struct SeqSurvey {
  llvm::json::Object Functions;     // name -> fingerprint
  llvm::json::Object Tables, Holes; // constants of 256 bytes, and those of which some bytes have no value here
  llvm::json::Object Parsers;       // name -> {"ir", "loops", "refused"}
  llvm::json::Object Varint;        // name -> [{"header", "form", "load", "sink", "width"}]. Loops for seq_subset_scan have a file of their own
  llvm::json::Object UnrolledLimbs; // name -> [{"block", "limbs", "mode", ...}] straight-line unrolled MAC rows

  void tables(llvm::Module &M);
  void lower(llvm::Function &F, const FunctionFingerprint &FP);
  void parsers(llvm::Function &F, llvm::FunctionAnalysisManager &FAM, const FunctionFingerprint &FP);
  // One file in each folder, <sha256(hook ":" module), 24 digits>.json. An empty folder name leaves that file out. Empties everything.
  void write(const llvm::Module &M, llvm::StringRef Hook, llvm::StringRef LowerDir, llvm::StringRef ParsersDir);
};

// -- kernels ------------------------------------------------------------------------------------------------------------

// The kernels that are written in LLVM IR, as functions, to be compiled and proved: `opt -passes=evis-seq-kernels`. Those of both old plugins, under their
// old names, and the folds that EVIS_KERNELS_EMIT asks for.
struct EvisSeqKernelsPass : llvm::PassInfoMixin<EvisSeqKernelsPass> {
  llvm::PreservedAnalyses run(llvm::Module &M, llvm::ModuleAnalysisManager &MAM);
  static bool isRequired() { return true; }
};

} // namespace evis::seq

#endif // EVIS_SEQ_H
