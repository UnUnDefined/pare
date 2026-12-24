// evis_hints.h - Engine C: facts for LLVM instead of code. FROZEN (Wave E.0).
//
// evis_clang_guard.cpp is pare_clang_guard.cpp (stage 0). evis_hints.cpp is pare_hints.cpp (stage 1, stage 3 and the trace).
#ifndef EVIS_HINTS_H
#define EVIS_HINTS_H

#include "evis_common.h"

namespace llvm {
class PassBuilder;
} // namespace llvm

namespace evis::hints {

// -- stage 0: what C does not say about its buffers -------------------------------------------------------------------------

// Drafts or finishes, by EvisConfig::ClangGuard. In front of everything else, so that all others see `noalias`.
struct EvisClangGuardPass : llvm::PassInfoMixin<EvisClangGuardPass> {
  llvm::FunctionPassManager Cleanup;
  explicit EvisClangGuardPass(llvm::FunctionPassManager C);
  llvm::PreservedAnalyses run(llvm::Module &M, llvm::ModuleAnalysisManager &MAM);
  static bool isRequired() { return true; }
};

// -- stage 1: proved hints ----------------------------------------------------------------------------------------------------

// What the function passes of one fat LTO link have in common (`Link` in pare_hints.cpp): the fingerprints as they were first seen, which functions
// came by, and the file of the record.
struct HintsLinkState;
std::shared_ptr<HintsLinkState> makeHintsLinkState();

// Records and applies, by EvisConfig and PlanLoader::get(). As a module pass at OptimizerEarly, as a function pass at VectorizerStart of a fat LTO link.
struct EvisHintsPass : llvm::PassInfoMixin<EvisHintsPass> {
  llvm::OptimizationLevel Level;
  std::shared_ptr<llvm::FunctionPassManager> Cleanup;
  bool Rewrite;                         // false in front of a link that shows the functions to a planner again (FullLTOPreLink): record only
  std::shared_ptr<HintsLinkState> Link; // the function pass needs it. One per PassBuilder

  EvisHintsPass(llvm::OptimizationLevel L, llvm::FunctionPassManager C, bool Rewrite = true, std::shared_ptr<HintsLinkState> Link = nullptr);
  llvm::PreservedAnalyses run(llvm::Module &M, llvm::ModuleAnalysisManager &MAM);
  llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
  static bool isRequired() { return true; }
};

// At FullLinkTimeOptimizationLast: says which functions of the plan never came, and lets the fingerprints go.
struct EvisHintsLinkEndPass : llvm::PassInfoMixin<EvisHintsLinkEndPass> {
  std::shared_ptr<HintsLinkState> Link;
  explicit EvisHintsLinkEndPass(std::shared_ptr<HintsLinkState> L) : Link(std::move(L)) {}
  llvm::PreservedAnalyses run(llvm::Module &M, llvm::ModuleAnalysisManager &MAM);
  static bool isRequired() { return true; }
};

// -- stage 3: multiplications that are better left alone ------------------------------------------------------------------------

struct AntiSlpConfig {
  bool Enabled = false;
  bool Speculative = false;      // let SLP loose on a copy and look at what it packs. Without it only stage3_anti_slp of the plan counts
  bool Target64Bit = true;       // products of 64 bits, which have no vector instruction below AVX-512DQ
  bool Target32Bit = false;      // products of 32 bits (vpmulld), PARE_HINTS_ANTISLP_WORDS=1
  unsigned MinExtractInsert = 4; // moves between general and vector registers that SLP has to add. B2-T3 measured its rule WITHOUT this test, so
                                 // write the number to the log and do not decide by it before that has been measured
  unsigned MostOthers = 13;      // useful vector instructions for each packed product, from which on SLP is right after all (B2-T3)

  // Off: Enabled is false. Plan: Enabled. Auto: Enabled and Speculative, with the widths of the environment.
  static AntiSlpConfig from(const EvisConfig &C);
};

// The way B2-T3 does it: no instruction and no attribute is changed. LLVM asks right before each optional pass whether to run it for this function, and for
// SLPVectorizerPass the answer is no if the plan names the function or the trial on a copy says so (`Lanes` in pare_hints.cpp). Leaving an
// optimization out cannot change a result, so there is nothing to prove.
//
// The answer needs the function's analysis manager, which that question does not come with. EvisAntiSlpPass runs at VectorizerStart, directly in front, and
// leaves it here. So both have to have the same object: evis_plugin.cpp calls registerAntiSlpVeto once per PassBuilder and gives the result to the pass.
class AntiSlpVeto;
std::shared_ptr<AntiSlpVeto> registerAntiSlpVeto(llvm::PassBuilder &PB, const AntiSlpConfig &Cfg); // null if Cfg is not Enabled or PB has no callbacks

struct EvisAntiSlpPass : llvm::PassInfoMixin<EvisAntiSlpPass> {
  AntiSlpConfig Cfg;
  std::shared_ptr<AntiSlpVeto> Veto; // null: `opt -passes=evis-anti-slp` alone, which writes to the log what it would do
  explicit EvisAntiSlpPass(AntiSlpConfig C, std::shared_ptr<AntiSlpVeto> V = nullptr) : Cfg(C), Veto(std::move(V)) {}
  llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
  static bool isRequired() { return true; }
};

// -- at the end ---------------------------------------------------------------------------------------------------------------

// What became of the loops that lost their panics: one line each to EvisConfig::Hints.Trace.
struct EvisTracePass : llvm::PassInfoMixin<EvisTracePass> {
  llvm::PreservedAnalyses run(llvm::Module &M, llvm::ModuleAnalysisManager &MAM);
  static bool isRequired() { return true; }
};

} // namespace evis::hints

#endif // EVIS_HINTS_H
