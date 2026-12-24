// evis_contract.h - Layer 1: what a region of code does, as terms. FROZEN (Wave E.0). Defined in evis_contract.cpp.
//
// A shell around src/*.cpp (namespace pare), which stays as it is. evis_contract.cpp also defines pare::vectorIntrinsic, which src/ needs
// and pare_contract.cpp has: that file has an entry point of its own and is not part of this library.
//
// src/sink.cpp reads PARE_CONTRACT_* by itself, when pare::sink() is called for the first time. Its fields are public, so evis_contract.cpp sets
// them from Config right after that first call, before any region is extracted, and nothing in src/ has to change.
#ifndef EVIS_CONTRACT_H
#define EVIS_CONTRACT_H

#include "evis_common.h"

namespace evis::contract {

enum class Mode { Off, Full, FastFacts, OnDemand }; // off, full, fast, on_demand

struct Config {
  Mode ExtractMode = Mode::Off;
  std::string OutDir;
  std::string FilterFile; // OnDemand: lines of "<function>", "<function>#L<index of the loop>" or "<function>#H<block of the header>"
  std::string HotFile;    // functions without loops, one symbol a line
  bool FunctionMode = false, Calls = false, Undef = true, Float = true, Blocks = false, Locs = false, Text = false;
  unsigned AcyclicMaxInsts = 0, BlocksMinInsts = 8;
  bool PostOptReport = true;

  // Without EVIS_CONTRACT_FLAGS the defaults above hold. A list of flags replaces them: what it does not name is off. From PARE_CONTRACT_*
  // (ContractEnv::Legacy) it is such a list, so an old command line gives the old output. No mode but a folder means Full.
  static Config from(const EvisConfig &C);
};

// A loop in a few numbers, for picking those that are worth terms. Made of the dominator tree and the loops alone.
struct FastLoopFacts {
  std::string FunctionName, LoopId, FunctionFp, SourceLoc; // LoopId: "<function>#L<n>", as in a contract
  int HeaderBlock = -1, Depth = 0;
  bool Innermost = false, HasStores = false, HasLoads = false, HasCalls = false;
  bool HasPanics = false, HasFloats = false, HasVectors = false, HasSwitch = false;
  unsigned BlockCount = 0, InstCount = 0, PhiCount = 0, ExitCount = 0;
  uint8_t LoadWidthMask = 0, StoreWidthMask = 0; // bit 0: i8, 1: i16, 2: i32, 3: i64, 4: f32 or f64, 5: vectors
  llvm::SmallVector<const char *, 4> CandidateTags; // vec_candidate, pixel_candidate, parser_candidate, crc_candidate, vec_prefix_candidate
};

// One per loop, in preorder. Uses an AnalysisCacheGuard of its own.
void extractFastFacts(llvm::Function &F, llvm::FunctionAnalysisManager &FAM, const std::string &FuncFp, llvm::SmallVectorImpl<FastLoopFacts> &Out);

struct ContractState; // of a fat LTO link that takes calls in: what `Late`, `LateFor` and `Last` are in pare_contract.cpp

// As a module pass at OptimizerEarly, as a function pass at VectorizerStart. Changes nothing, not even which analyses are cached.
struct EvisContractPass : llvm::PassInfoMixin<EvisContractPass> {
  llvm::OptimizationLevel Level;
  std::shared_ptr<ContractState> State; // made by the first run that needs it

  explicit EvisContractPass(llvm::OptimizationLevel L) : Level(L) {}
  llvm::PreservedAnalyses run(llvm::Module &M, llvm::ModuleAnalysisManager &MAM);
  llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
  static bool isRequired() { return true; }
};

// At the very end: which loops LLVM vectorized by itself, "pare.llvm_post_opt.v1".
struct EvisPostOptPass : llvm::PassInfoMixin<EvisPostOptPass> {
  llvm::OptimizationLevel Level;

  explicit EvisPostOptPass(llvm::OptimizationLevel L) : Level(L) {}
  llvm::PreservedAnalyses run(llvm::Module &M, llvm::ModuleAnalysisManager &MAM);
  static bool isRequired() { return true; }
};

} // namespace evis::contract

#endif // EVIS_CONTRACT_H
