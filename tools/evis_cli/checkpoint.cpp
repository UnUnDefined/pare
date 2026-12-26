// checkpoint.cpp: one module of a compilation is written down and, later, compiled to its end by another process.
//
// tools/evis_cli/checkpoint.py builds this and says what it is for. It is a plugin of its own beside libevis.so, and its name comes first in -Zllvm-plugins, so that what it
// does at OptimizerEarly happens right before anything that libevis.so does there.
//
//   EVIS_CHECKPOINT_SAVE=folder    each module that arrives at OptimizerEarly goes to <folder>/<hash of its name>.bc. The module stays as it is. Beside it <hash>.json says
//                                  what bitcode does not: the name of the module, which functions it defines, and the state of LLVM that later passes depend on. An empty
//                                  file <hash>.slp says that the SLP pass came by a function in which the veto of evis_hints.cpp might see something, and <hash>.names that a pass
//                                  of libevis.so has used up numbers for names, and a pass of LLVM has taken one after that. A second pass, in which libevis.so looks for other
//                                  things, then has another number there, for example in the label of a table for a `switch`
//   EVIS_CHECKPOINT_LOAD=stem      the module with the function `evis_checkpoint_stub` is emptied at OptimizerEarly, and gets all that is in <stem>.bc. From there on
//                                  the compiler goes through the passes that it would have gone through, with its own options and its own code generator
//
// Whatever cannot be done ends the process. checkpoint.py then compiles everything again.

#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/BasicAliasAnalysis.h"
#include "llvm/Analysis/BlockFrequencyInfo.h"
#include "llvm/Analysis/BranchProbabilityInfo.h"
#include "llvm/Analysis/CallGraph.h"
#include "llvm/Analysis/DemandedBits.h"
#include "llvm/Analysis/GlobalsModRef.h"
#include "llvm/Analysis/LazyValueInfo.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/MemoryDependenceAnalysis.h"
#include "llvm/Analysis/MemorySSA.h"
#include "llvm/Analysis/OptimizationRemarkEmitter.h"
#include "llvm/Analysis/PostDominators.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/StructuralHash.h"
#include "llvm/IR/ValueSymbolTable.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/xxhash.h"
#include "llvm/Transforms/Vectorize/SLPVectorizer.h"

#include <cstdlib>
#include <memory>

using namespace llvm;

namespace {

constexpr StringLiteral Stub = "evis_checkpoint_stub";

std::string env(const char *Name) {
  const char *V = std::getenv(Name);
  return V ? V : "";
}

[[noreturn]] void die(const Twine &Why) { report_fatal_error("evis checkpoint: " + Why, /*gen_crash_diag=*/false); }

std::string stem(const Module &M) { return env("EVIS_CHECKPOINT_SAVE") + "/" + toHex(SHA256::hash(arrayRefFromStringRef(M.getModuleIdentifier())), /*LowerCase=*/true).substr(0, 24); }

void write(const std::string &Path, function_ref<void(raw_ostream &)> What) {
  std::error_code E;
  raw_fd_ostream OS(Path, E, sys::fs::OF_None);
  if (!E)
    What(OS), OS.close(), E = OS.error();
  if (E)
    OS.clear_error(), die(Path + ": " + E.message());
}

std::unique_ptr<MemoryBuffer> read(const std::string &Path) {
  auto B = MemoryBuffer::getFile(Path);
  if (!B)
    die(Path + ": " + B.getError().message());
  return std::move(*B);
}

// If a name is taken LLVM appends the next number of a counter, and some of those names end up in the object file, as the name of a table for a `switch` does. The counter is
// private and no format has it. An explicit instantiation may name private members ([temp.spec.general]/6), and that is how this reads and sets it.
using Counter = uint32_t ValueSymbolTable::*;
Counter counter();
template <Counter C> struct Open {
  friend Counter counter() { return C; }
};
template struct Open<&ValueSymbolTable::LastUnique>;

// Some passes ask only for what is known already (getCachedResult), and find other things to do when it is not. So a function gets back the analyses that it had. In an order in
// which each finds the ones that it needs. One bit each, and a new one only at the end.
template <typename... A> struct Analyses {
  static uint64_t cached(Function &F, FunctionAnalysisManager &FAM) {
    uint64_t Bits = 0, Bit = 1;
    ((Bits |= FAM.getCachedResult<A>(F) ? Bit : 0, Bit <<= 1), ...);
    return Bits;
  }
  static void restore(Function &F, FunctionAnalysisManager &FAM, uint64_t Bits) {
    uint64_t Bit = 1;
    (((Bits & Bit) ? (void)FAM.getResult<A>(F) : (void)0, Bit <<= 1), ...);
  }
};
using Known = Analyses<DominatorTreeAnalysis, PostDominatorTreeAnalysis, LoopAnalysis, AssumptionAnalysis, BasicAA, AAManager, ScalarEvolutionAnalysis, MemorySSAAnalysis, BranchProbabilityAnalysis,
                       BlockFrequencyAnalysis, LazyValueAnalysis, DemandedBitsAnalysis, MemoryDependenceAnalysis, OptimizationRemarkEmitterAnalysis>;

// The reader of bitcode gives every intrinsic the attributes that this LLVM would declare it with. Passes had added some, and the fingerprint of a function in a plan is about its callees too.
// So the declarations travel a second time, under names that the reader does not know.
constexpr StringLiteral Plain = "evis.";

void writeIntrinsics(const Module &M, SmallVectorImpl<char> &To) {
  Module N("intrinsics", M.getContext());
  N.setDataLayout(M.getDataLayout());
  N.setTargetTriple(M.getTargetTriple());
  for (const Function &F : M)
    if (F.isIntrinsic())
      Function::Create(F.getFunctionType(), GlobalValue::ExternalLinkage, Twine(Plain) + F.getName(), N)->setAttributes(F.getAttributes());
  raw_svector_ostream OS(To);
  WriteBitcodeToFile(N, OS);
}

// The two files with bitcode, as they were written
std::string sum(StringRef Module, StringRef Intrinsics) {
  const uint64_t Both[] = {xxh3_64bits(Module), xxh3_64bits(Intrinsics)};
  return utohexstr(xxh3_64bits(ArrayRef<uint8_t>(reinterpret_cast<const uint8_t *>(Both), sizeof(Both))), /*LowerCase=*/true);
}

std::unique_ptr<Module> parse(const MemoryBuffer &Data, StringRef Name, LLVMContext &C) {
  Expected<std::unique_ptr<Module>> Got = parseBitcodeFile(MemoryBufferRef(Data.getBuffer(), Name), C);
  if (!Got)
    die(Data.getBufferIdentifier() + ": " + toString(Got.takeError()));
  return std::move(*Got);
}

// What a reader of bitcode could change: declarations, attributes, flags, metadata, instructions. (Bitcode that was read and is written once more has other bytes, so those say nothing.)
std::string digest(const Module &M) {
  std::vector<uint64_t> All{StructuralHash(M, /*DetailedHash=*/true)};
  DenseMap<const void *, uint64_t> Known;
  auto Attributes = [&](AttributeList L) {
    auto [It, New] = Known.try_emplace(L.getRawPointer(), 0);
    if (New) {
      std::string S;
      for (unsigned I : L.indexes())
        if (L.getAttributes(I).hasAttributes())
          S += std::to_string(I) + " " + L.getAttributes(I).getAsString() + "\n";
      It->second = xxh3_64bits(S);
    }
    All.push_back(It->second);
  };
  SmallVector<std::pair<unsigned, MDNode *>, 8> Attached;
  SmallVector<StringRef, 64> Kinds; // the numbers of kinds that LLVM does not know itself, like `srcloc`, depend on which came first in this process
  M.getContext().getMDKindNames(Kinds);
  auto Notes = [&] {
    for (auto &[Kind, N] : Attached) {
      All.push_back(xxh3_64bits(Kinds[Kind]));
      All.push_back(uint64_t(N->isDistinct()) << 32 | N->getNumOperands());
    }
    Attached.clear();
  };
  for (const GlobalValue &G : M.global_values()) {
    All.push_back(xxh3_64bits(G.getName()));
    All.push_back(uint64_t(G.getLinkage()) << 16 | uint64_t(G.getVisibility()) << 8 | uint64_t(G.getUnnamedAddr()) << 4 | uint64_t(G.isDSOLocal()) << 1 | G.isDeclaration());
    if (auto *O = dyn_cast<GlobalObject>(&G)) {
      O->getAllMetadata(Attached);
      Notes();
    }
  }
  for (const Function &F : M) {
    Attributes(F.getAttributes());
    for (const Instruction &I : instructions(F)) {
      All.push_back(uint64_t(I.getOpcode()) << 8 | I.getRawSubclassOptionalData());
      if (auto *C = dyn_cast<CallBase>(&I))
        Attributes(C->getAttributes());
      I.getAllMetadata(Attached);
      Notes();
    }
  }
  return utohexstr(xxh3_64bits(ArrayRef<uint8_t>(reinterpret_cast<const uint8_t *>(All.data()), All.size() * sizeof(uint64_t))), /*LowerCase=*/true);
}

struct SavePass : PassInfoMixin<SavePass> {
  bool Watched; // somebody tells us about the SLP pass
  explicit SavePass(bool Watched) : Watched(Watched) {}
  static bool isRequired() { return true; }

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &MAM) {
    FunctionAnalysisManager &FAM = MAM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
    json::Array Names, Cached;
    bool Builtins = true, Text = json::isUTF8(M.getModuleIdentifier());
    for (Function &F : M)
      if (!F.isDeclaration()) {
        Text &= json::isUTF8(F.getName());
        Builtins &= !F.hasFnAttribute("no-builtins"); // #![no_builtins] is an option of the code generator too, and a stub does not have it
        Names.push_back(json::fixUTF8(F.getName()));
        Cached.push_back(int64_t(Known::cached(F, FAM)));
      }
    const std::string To = stem(M);
    SmallVector<char, 0> Code, Intrinsics;
    raw_svector_ostream CodeOS(Code);
    WriteBitcodeToFile(M, CodeOS, /*ShouldPreserveUseListOrder=*/true);
    writeIntrinsics(M, Intrinsics);
    write(To + ".bc", [&](raw_ostream &OS) { OS << toStringRef(Code); });
    write(To + ".intrinsics.bc", [&](raw_ostream &OS) { OS << toStringRef(Intrinsics); });
    write(To + ".json", [&](raw_ostream &OS) {
      OS << json::Value(json::Object{{"module", json::fixUTF8(M.getModuleIdentifier())},
                                     {"functions", std::move(Names)},
                                     {"cached", std::move(Cached)},
                                     {"sum", sum(toStringRef(Code), toStringRef(Intrinsics))},
                                     {"content", digest(M)},
                                     {"globals_aa", MAM.getCachedResult<GlobalsAA>(M) != nullptr},
                                     {"last_unique", int64_t(M.getValueSymbolTable().*counter())},
                                     {"replayable", Builtins && Text}});
    });
    if (!Watched)
      write(To + ".slp", [](raw_ostream &) {}), write(To + ".names", [](raw_ostream &) {});
    return PreservedAnalyses::all();
  }
};

// Whether the veto in evis_hints.cpp (AntiSlpVeto::better) could have a word to say about F, if no plan names it: that takes two products of 64 or of 32 bits in one block, or an
// integer that is put together from four bytes. This says yes more often than the veto does, and never no where that says yes.
bool mayVeto(const Function &F) {
  for (const BasicBlock &B : F) {
    unsigned Products = 0, Bytes = 0;
    bool Or = false;
    for (const Instruction &I : B) {
      Products += I.getOpcode() == Instruction::Mul && (I.getType()->isIntegerTy(32) || I.getType()->isIntegerTy(64));
      Bytes += isa<LoadInst>(I) && I.getType()->isIntegerTy(8);
      Or |= I.getOpcode() == Instruction::Or;
    }
    if (Products >= 2 || (Bytes >= 4 && Or))
      return true;
  }
  return false;
}

const Module *moduleOf(const Any &IR) {
  if (const auto *M = any_cast<const Module *>(&IR))
    return *M;
  const auto *F = any_cast<const Function *>(&IR);
  return F ? (*F)->getParent() : nullptr;
}

struct LoadPass : PassInfoMixin<LoadPass> {
  static bool isRequired() { return true; }

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &MAM) {
    if (!M.getFunction(Stub))
      return PreservedAnalyses::all();
    const std::string From = env("EVIS_CHECKPOINT_LOAD");
    Expected<json::Value> Said = json::parse(read(From + ".json")->getBuffer());
    const json::Object *About = Said ? Said->getAsObject() : nullptr;
    if (!About)
      die(From + ".json is damaged");
    const auto Name = About->getString("module");
    const auto Content = About->getString("content");
    const auto Sum = About->getString("sum");
    const auto Last = About->getInteger("last_unique");
    const auto Globals = About->getBoolean("globals_aa");
    const json::Array *Cached = About->getArray("cached");
    if (!Name || !Content || !Sum || !Last || !Globals || !Cached)
      die(From + ".json is damaged");
    const std::unique_ptr<MemoryBuffer> Code = read(From + ".bc"), More = read(From + ".intrinsics.bc");
    if (sum(Code->getBuffer(), More->getBuffer()) != *Sum)
      die(From + ".bc is not what was written");
    const std::unique_ptr<Module> Got = parse(*Code, *Name, M.getContext()), Intrinsics = parse(*More, "intrinsics", M.getContext());
    Module &N = *Got;
    for (const Function &F : *Intrinsics) {
      Function *Mine = N.getFunction(F.getName().drop_front(Plain.size()));
      if (!Mine || Mine->getFunctionType() != F.getFunctionType())
        die(From + ".intrinsics.bc is about another module");
      Mine->setAttributes(F.getAttributes());
    }
    if (digest(N) != *Content) // the reader changed something else on its way
      die(From + ".bc does not read as it was written");

    MAM.invalidate(M, PreservedAnalyses::none()); // before the functions go that all of it is about
    M.dropAllReferences();
    while (!M.empty())
      M.begin()->eraseFromParent();
    while (!M.global_empty())
      M.global_begin()->eraseFromParent();
    while (!M.alias_empty())
      M.alias_begin()->eraseFromParent();
    while (!M.ifunc_empty())
      M.ifunc_begin()->eraseFromParent();
    while (!M.named_metadata_empty())
      M.eraseNamedMetadata(&*M.named_metadata_begin());
    M.getComdatSymbolTable().clear();

    M.setModuleIdentifier(N.getModuleIdentifier());
    M.setSourceFileName(N.getSourceFileName());
    M.setDataLayout(N.getDataLayout());
    M.setTargetTriple(N.getTargetTriple());
    M.setModuleInlineAsm(N.getModuleInlineAsm());
    for (GlobalObject &G : N.global_objects())
      if (const Comdat *C = G.getComdat()) { // belongs to its module
        Comdat *D = M.getOrInsertComdat(C->getName());
        D->setSelectionKind(C->getSelectionKind());
        G.setComdat(D);
      }
    while (!N.global_empty()) {
      GlobalVariable *G = &*N.global_begin();
      N.removeGlobalVariable(G), M.insertGlobalVariable(G);
    }
    while (!N.empty()) {
      Function *F = &*N.begin();
      F->removeFromParent(), M.getFunctionList().push_back(F);
    }
    while (!N.alias_empty()) {
      GlobalAlias *A = &*N.alias_begin();
      N.removeAlias(A), M.insertAlias(A);
    }
    while (!N.ifunc_empty()) {
      GlobalIFunc *I = &*N.ifunc_begin();
      N.removeIFunc(I), M.insertIFunc(I);
    }
    for (NamedMDNode &X : N.named_metadata()) {
      NamedMDNode *Y = M.getOrInsertNamedMetadata(X.getName());
      for (MDNode *O : X.operands())
        Y->addOperand(O);
    }
    M.getValueSymbolTable().*counter() = uint32_t(*Last);

    FunctionAnalysisManager &FAM = MAM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
    if (*Globals) { // LLVM makes it anew right before OptimizerEarly, and the alias analysis of each function takes it along if it is there
      MAM.getResult<GlobalsAA>(M);
      PreservedAnalyses PA = PreservedAnalyses::all();
      PA.abandon<CallGraphAnalysis>();
      MAM.invalidate(M, PA);
    }
    size_t I = 0;
    for (Function &F : M)
      if (!F.isDeclaration()) {
        const auto Bits = I < Cached->size() ? (*Cached)[I++].getAsInteger() : std::nullopt;
        if (!Bits)
          die(From + ".json is about another module");
        Known::restore(F, FAM, uint64_t(*Bits));
      }
    if (I != Cached->size())
      die(From + ".json is about another module");
    write(From + ".loaded", [](raw_ostream &) {}); // else what comes out is the code of the stub
    return PreservedAnalyses::all(); // all that is there now is about what is there now
  }
};

} // namespace

extern "C" LLVM_ATTRIBUTE_VISIBILITY_DEFAULT PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "evis-checkpoint", LLVM_VERSION_STRING, [](PassBuilder &PB) {
            const bool Save = !env("EVIS_CHECKPOINT_SAVE").empty(), Load = !env("EVIS_CHECKPOINT_LOAD").empty();
            if (!Save && !Load) // nobody asks: this adds nothing
              return;
            PassInstrumentationCallbacks *Watch = PB.getPassInstrumentationCallbacks();
            if (Save && Watch) {
              struct Numbers {
                uint32_t Last = 0;
                bool Ours = false; // libevis.so has taken some
              };
              const auto Seen = std::make_shared<Numbers>();
              Watch->registerBeforeNonSkippedPassCallback([Seen](StringRef Pass, Any IR) {
                if (const Module *M = Pass.contains("Evis") && !Seen->Ours ? moduleOf(IR) : nullptr)
                  Seen->Last = M->getValueSymbolTable().*counter();
              });
              Watch->registerAfterPassCallback([Seen](StringRef Pass, Any IR, const PreservedAnalyses &) {
                const bool Evis = Pass.contains("Evis");
                const Module *M = Evis || Seen->Ours ? moduleOf(IR) : nullptr;
                if (!M || Seen->Last == M->getValueSymbolTable().*counter())
                  return;
                Seen->Last = M->getValueSymbolTable().*counter();
                if (Evis)
                  Seen->Ours = true;
                else
                  write(stem(*M) + ".names", [](raw_ostream &) {});
              });
              Watch->registerBeforeNonSkippedPassCallback([Said = std::string()](StringRef Pass, Any IR) mutable {
                const auto *F = Pass == SLPVectorizerPass::name() ? any_cast<const Function *>(&IR) : nullptr;
                if (!F || !*F || (*F)->getParent()->getModuleIdentifier() == Said || !mayVeto(**F))
                  return;
                Said = (*F)->getParent()->getModuleIdentifier();
                write(stem(*(*F)->getParent()) + ".slp", [](raw_ostream &) {});
              });
            }
            PB.registerOptimizerEarlyEPCallback([=](ModulePassManager &MPM, OptimizationLevel L, ThinOrFullLTOPhase Phase) {
              if (L == OptimizationLevel::O0 || Phase == ThinOrFullLTOPhase::ThinLTOPreLink || Phase == ThinOrFullLTOPhase::FullLTOPreLink)
                return; // it comes by here once more, or never. In both cases libevis.so changes nothing at this place
              if (Load)
                MPM.addPass(LoadPass());
              if (Save)
                MPM.addPass(SavePass(Watch != nullptr));
            });
          }};
}
