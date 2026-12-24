// Which extension points of LLVM's pipeline does rustc reach under each kind of LTO, in which phase, and what do they see there?
//
//   PARE_PROBE_OUT=<file>   append one JSON line per extension point and module. Changes nothing
//
// It answers three questions for the plugins in llvm-plugin/: does the hook run at all, does it run once per function, and are there
// still `available_externally` bodies when it runs? Such a body is a copy that ThinLTO brought in from another crate. The linker may
// pick a differently optimized one, so nothing may be concluded from it.
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"
#include "llvm/Support/JSON.h"
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>

using namespace llvm;

namespace {

void look(const Module &M, StringRef Hook, StringRef Phase) {
  int64_t Defined = 0, Copies = 0, Declared = 0, Loops = 0, Vectorized = 0, ToCopies = 0, ToDeclared = 0;
  json::Array Names, Callers;
  for (const Function &F : M) {
    if (F.isIntrinsic())
      continue;
    if (F.isDeclaration()) {
      ++Declared;
      continue;
    }
    if (F.hasAvailableExternallyLinkage()) {
      ++Copies;
      Names.push_back(F.getName().str());
      continue;
    }
    ++Defined;
    for (const Instruction &I : instructions(F))
      if (auto *C = dyn_cast<CallBase>(&I))
        if (const Function *G = C->getCalledFunction(); G && !G->isIntrinsic()) {
          ToCopies += G->hasAvailableExternallyLinkage();
          if (G->isDeclaration() || G->hasAvailableExternallyLinkage()) {
            ++ToDeclared;
            Callers.push_back((F.getName() + " -> " + G->getName()).str());
          }
        }
    DominatorTree DT(const_cast<Function &>(F));
    LoopInfo LI(DT);
    for (const Loop *L : LI.getLoopsInPreorder()) {
      ++Loops;
      Vectorized += getBooleanLoopAttribute(L, "llvm.loop.isvectorized");
    }
  }
  json::Object O{{"hook", Hook}, {"phase", Phase}, {"module", M.getModuleIdentifier()}, {"defined", Defined}, {"available_externally", Copies}, {"declared", Declared}, {"loops", Loops}, {"vectorized", Vectorized},
                 {"calls_of_copies", ToCopies}, {"calls_leaving", ToDeclared}, {"copies", std::move(Names)}, {"leaving", std::move(Callers)}};
  std::string S;
  raw_string_ostream(S) << json::Value(std::move(O)) << "\n";
  int Fd = ::open(getenv("PARE_PROBE_OUT"), O_CREAT | O_APPEND | O_WRONLY | O_CLOEXEC, 0644);
  if (Fd < 0 || ::write(Fd, S.data(), S.size()) != ssize_t(S.size()))
    report_fatal_error("pare_probe: cannot write");
  ::close(Fd);
}

struct ModuleProbe : PassInfoMixin<ModuleProbe> {
  std::string Hook, Phase;
  ModuleProbe(StringRef H, StringRef P) : Hook(H), Phase(P) {}
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    look(M, Hook, Phase);
    return PreservedAnalyses::all();
  }
  static bool isRequired() { return true; }
};

// A hook for functions: the module is looked at when the first function comes by.
struct FunctionProbe : PassInfoMixin<FunctionProbe> {
  std::string Hook;
  std::string Last;
  explicit FunctionProbe(StringRef H) : Hook(H) {}
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    if (F.getParent()->getModuleIdentifier() != Last) {
      Last = F.getParent()->getModuleIdentifier();
      look(*F.getParent(), Hook, "");
    }
    return PreservedAnalyses::all();
  }
  static bool isRequired() { return true; }
};

const char *name(ThinOrFullLTOPhase P) {
  switch (P) {
  case ThinOrFullLTOPhase::None: return "None";
  case ThinOrFullLTOPhase::ThinLTOPreLink: return "ThinLTOPreLink";
  case ThinOrFullLTOPhase::ThinLTOPostLink: return "ThinLTOPostLink";
  case ThinOrFullLTOPhase::FullLTOPreLink: return "FullLTOPreLink";
  case ThinOrFullLTOPhase::FullLTOPostLink: return "FullLTOPostLink";
  default: return "other";
  }
}

} // namespace

extern "C" LLVM_ATTRIBUTE_VISIBILITY_DEFAULT PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "pare_probe", LLVM_VERSION_STRING, [](PassBuilder &PB) {
            if (!getenv("PARE_PROBE_OUT"))
              return;
            using MP = ModulePassManager;
            using FP = FunctionPassManager;
            using OL = OptimizationLevel;
            PB.registerPipelineStartEPCallback([](MP &M, OL) { M.addPass(ModuleProbe("PipelineStart", "")); });
            PB.registerPipelineEarlySimplificationEPCallback([](MP &M, OL, ThinOrFullLTOPhase P) { M.addPass(ModuleProbe("EarlySimplification", name(P))); });
            PB.registerOptimizerEarlyEPCallback([](MP &M, OL, ThinOrFullLTOPhase P) { M.addPass(ModuleProbe("OptimizerEarly", name(P))); });
            PB.registerVectorizerStartEPCallback([](FP &F, OL) { F.addPass(FunctionProbe("VectorizerStart")); });
            PB.registerOptimizerLastEPCallback([](MP &M, OL, ThinOrFullLTOPhase P) { M.addPass(ModuleProbe("OptimizerLast", name(P))); });
            PB.registerFullLinkTimeOptimizationEarlyEPCallback([](MP &M, OL) { M.addPass(ModuleProbe("FullLTOEarly", "FullLTOPostLink")); });
            PB.registerFullLinkTimeOptimizationLastEPCallback([](MP &M, OL) { M.addPass(ModuleProbe("FullLTOLast", "FullLTOPostLink")); });
          }};
}
