// pare_contract.cpp - extract a RegionContract from every natural loop, and on request from every
// function without loops, inside rustc's own LLVM.
//
// Loaded with `rustc -Zllvm-plugins=libpare_contract.so`. Runs once per module when inlining and
// simplification are over, before the loop vectorizer and the runtime unroller, and never changes the
// IR. A second read-only pass at the end of the pipeline records which functions LLVM vectorized by
// itself. Environment:
//   PARE_CONTRACT_OUT=<dir>      one JSON line per region; without it, no pass is registered
//   PARE_CONTRACT_ACYCLIC=<n>    also functions without loops, up to n instructions
//   PARE_CONTRACT_HOT=<file>     also functions without loops named in the file, one symbol a line
//   PARE_CONTRACT_FUNCTION=1     also all functions without loops, and what surrounds a single loop
//   PARE_CONTRACT_CALLS=1        take calls to functions of the same module in, see below
//   PARE_CONTRACT_UNDEF=1        undefined values as terms of their own instead of declining the region
//   PARE_CONTRACT_FLOAT=1        IEEE-754 arithmetic as terms of its own instead of declining the region
//   PARE_CONTRACT_BLOCKS=1       also the code between the loops of a function, piece by piece
//   PARE_CONTRACT_BLOCKS_MIN=<n> only pieces of at least n instructions, 8 if not given
//   PARE_CONTRACT_LOCS=1         also the source lines of each region, to match against a profile
//   PARE_CONTRACT_TEXT=1         also printed SCEVs, slow
//
// The rule that everything here serves: each instruction in the region gets exactly one role, or the
// region is marked incomplete with a reason. LLVM's analyses (SCEV, AA, MemorySSA) propose strides,
// trip counts and alias facts; the exact bit-vector terms are emitted next to them, so the consumer
// can check every proposal instead of trusting it. What could not be bounded is said to be unbounded
// (trip_kind "transition_only", footprints with extent_proved false), never guessed. Documented in
// docs/layer1_region_contract_report.md.
//
// With PARE_CONTRACT_CALLS functions are visited callees first. A call to a function whose body is
// certain to be the one that runs (not declared, weak, replaceable or recursive) is taken in as if it
// were written out if the body is small and free of loops, else as one step `fn_call` that refers to the
// contract of the whole function, as `loop_call` does for nested loops. If neither is possible the
// region is incomplete and says why. If nothing but such calls stands in the way, and the region can
// avoid them, a second contract of the mode "guarded_fast_path" describes the region up to the first
// such call, which is then an exit of its own. It never counts as a description of the whole region.
// docs/layer1_call_summaries_report.md.
//
// The last three switches use terms or kinds of regions that readers of the plain format do not know, which
// is why they are off unless asked for. docs/layer1_cpp_extract_report.md says what each means exactly:
//   undef           {"op":"undef","w":W,"x":K}: any W bits, and in every turn of a loop any W bits again. No two terms
//                   share K. Never replaced by a number: what is claimed must hold for all of them.
//   floating point  the bits of an IEEE-754 number in, the bits of one out, rounded to nearest even, with the
//                   fast-math flags LLVM has for the operation. Which NaN an operation gives is not specified.
//   straight_block  code without loops from one entry, in a function that has loops. What it reads from the rest of
//                   the function are its `args`, what the rest reads from it the `values` of its exits.
//
// This file holds the passes. The rest is in src/, one module per subject, with everything they share in
// src/contract_internal.h.

#include "src/contract_internal.h"

#include "llvm/Config/llvm-config.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IntrinsicsX86.h"
#include "llvm/Demangle/Demangle.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"

using namespace pare;

// Operations on whole vectors that are written out lane by lane, in the operators every reader knows. One entry here
// needs one in evalVector. It stands in this file because test_pare_contract_cpp_ext.py compares its text with the tested ones.
bool pare::vectorIntrinsic(Intrinsic::ID ID) {
  switch (ID) {
  case Intrinsic::vector_reduce_add:
  case Intrinsic::vector_reduce_mul:
  case Intrinsic::vector_reduce_and:
  case Intrinsic::vector_reduce_or:
  case Intrinsic::vector_reduce_xor:
  case Intrinsic::vector_reduce_smax:
  case Intrinsic::vector_reduce_smin:
  case Intrinsic::vector_reduce_umax:
  case Intrinsic::vector_reduce_umin:
  case Intrinsic::x86_sse2_pmovmskb_128:
  case Intrinsic::x86_avx2_pmovmskb:
  case Intrinsic::x86_sse_movmsk_ps:
  case Intrinsic::x86_sse2_movmsk_pd:
  case Intrinsic::x86_avx_movmsk_ps_256:
  case Intrinsic::x86_avx_movmsk_pd_256:
  case Intrinsic::x86_ssse3_pshuf_b_128:
  case Intrinsic::x86_avx2_pshuf_b:
  case Intrinsic::x86_avx2_permd:
  case Intrinsic::x86_avx2_permps:
  case Intrinsic::x86_avx_vpermilvar_ps:
  case Intrinsic::x86_avx_vpermilvar_ps_256:
  case Intrinsic::x86_avx_vpermilvar_pd:
  case Intrinsic::x86_avx_vpermilvar_pd_256:
  case Intrinsic::x86_sse41_pblendvb:
  case Intrinsic::x86_avx2_pblendvb:
  case Intrinsic::x86_sse41_blendvps:
  case Intrinsic::x86_sse41_blendvpd:
  case Intrinsic::x86_avx_blendv_ps_256:
  case Intrinsic::x86_avx_blendv_pd_256:
  case Intrinsic::x86_pclmulqdq:
  case Intrinsic::x86_pclmulqdq_256:
  case Intrinsic::x86_sse2_psad_bw:
  case Intrinsic::x86_avx2_psad_bw:
  case Intrinsic::x86_ssse3_pmadd_ub_sw_128:
  case Intrinsic::x86_avx2_pmadd_ub_sw:
  case Intrinsic::x86_sse2_pmadd_wd:
  case Intrinsic::x86_avx2_pmadd_wd:
  case Intrinsic::x86_sse2_pmulh_w:
  case Intrinsic::x86_avx2_pmulh_w:
  case Intrinsic::x86_sse2_pmulhu_w:
  case Intrinsic::x86_avx2_pmulhu_w:
  case Intrinsic::x86_ssse3_pmul_hr_sw_128:
  case Intrinsic::x86_avx2_pmul_hr_sw:
  case Intrinsic::x86_sse2_pavg_b:
  case Intrinsic::x86_sse2_pavg_w:
  case Intrinsic::x86_avx2_pavg_b:
  case Intrinsic::x86_avx2_pavg_w:
  case Intrinsic::x86_sse2_packsswb_128:
  case Intrinsic::x86_sse2_packssdw_128:
  case Intrinsic::x86_avx2_packsswb:
  case Intrinsic::x86_avx2_packssdw:
  case Intrinsic::x86_sse2_packuswb_128:
  case Intrinsic::x86_sse41_packusdw:
  case Intrinsic::x86_avx2_packuswb:
  case Intrinsic::x86_avx2_packusdw:
  case Intrinsic::x86_ssse3_psign_b_128:
  case Intrinsic::x86_ssse3_psign_w_128:
  case Intrinsic::x86_ssse3_psign_d_128:
  case Intrinsic::x86_avx2_psign_b:
  case Intrinsic::x86_avx2_psign_w:
  case Intrinsic::x86_avx2_psign_d:
  case Intrinsic::x86_sse2_pslli_w:
  case Intrinsic::x86_sse2_pslli_d:
  case Intrinsic::x86_sse2_pslli_q:
  case Intrinsic::x86_avx2_pslli_w:
  case Intrinsic::x86_avx2_pslli_d:
  case Intrinsic::x86_avx2_pslli_q:
  case Intrinsic::x86_sse2_psrli_w:
  case Intrinsic::x86_sse2_psrli_d:
  case Intrinsic::x86_sse2_psrli_q:
  case Intrinsic::x86_avx2_psrli_w:
  case Intrinsic::x86_avx2_psrli_d:
  case Intrinsic::x86_avx2_psrli_q:
  case Intrinsic::x86_sse2_psrai_w:
  case Intrinsic::x86_sse2_psrai_d:
  case Intrinsic::x86_avx2_psrai_w:
  case Intrinsic::x86_avx2_psrai_d:
  case Intrinsic::x86_sse2_psll_w:
  case Intrinsic::x86_sse2_psll_d:
  case Intrinsic::x86_sse2_psll_q:
  case Intrinsic::x86_avx2_psll_w:
  case Intrinsic::x86_avx2_psll_d:
  case Intrinsic::x86_avx2_psll_q:
  case Intrinsic::x86_sse2_psrl_w:
  case Intrinsic::x86_sse2_psrl_d:
  case Intrinsic::x86_sse2_psrl_q:
  case Intrinsic::x86_avx2_psrl_w:
  case Intrinsic::x86_avx2_psrl_d:
  case Intrinsic::x86_avx2_psrl_q:
  case Intrinsic::x86_sse2_psra_w:
  case Intrinsic::x86_sse2_psra_d:
  case Intrinsic::x86_avx2_psra_w:
  case Intrinsic::x86_avx2_psra_d:
  case Intrinsic::x86_avx2_psllv_d:
  case Intrinsic::x86_avx2_psllv_d_256:
  case Intrinsic::x86_avx2_psllv_q:
  case Intrinsic::x86_avx2_psllv_q_256:
  case Intrinsic::x86_avx2_psrlv_d:
  case Intrinsic::x86_avx2_psrlv_d_256:
  case Intrinsic::x86_avx2_psrlv_q:
  case Intrinsic::x86_avx2_psrlv_q_256:
  case Intrinsic::x86_avx2_psrav_d:
  case Intrinsic::x86_avx2_psrav_d_256:
  case Intrinsic::x86_sse41_ptestz:
  case Intrinsic::x86_sse41_ptestc:
  case Intrinsic::x86_sse41_ptestnzc:
  case Intrinsic::x86_avx_ptestz_256:
  case Intrinsic::x86_avx_ptestc_256:
  case Intrinsic::x86_avx_ptestnzc_256:
    return true;
  default:
    return false;
  }
}

namespace {

// Without calls, one function at a time where the vectorizer starts. With calls the whole module at once,
// just before that, while no function has been vectorized yet. When a program is linked with full LTO there
// is no such place, and functions come one at a time there too: of two, the later one has not been
// optimized to the end, and the earlier one has been vectorized already.
struct ContractPass : PassInfoMixin<ContractPass> {
  OptimizationLevel Level;
  std::unique_ptr<CallGraphInfo> Late;
  const Module *LateFor = nullptr;
  Function *Last = nullptr;
  explicit ContractPass(OptimizationLevel L) : Level(L) {}

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &MAM) {
    FunctionAnalysisManager &AM = MAM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
    CallGraphInfo Ctx(M, AM, Level);
    Ctx.AtOnce = true;
    std::vector<std::pair<Function *, unsigned>> Before;
    for (Callee *X : Ctx.Order) {
      Function *F = const_cast<Function *>(X->Fn);
      Before.push_back({F, Used::of(*F, AM)});
    }
    for (auto &[F, Bits] : Before)
      function(*F, AM, &Ctx);
    for (auto &[F, Bits] : Before)
      Used::restore(*F, AM, Bits);
    return PreservedAnalyses::all();
  }

  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM) {
    if (!sink().Calls) {
      function(F, AM, nullptr);
      return PreservedAnalyses::all();
    }
    if (!Late || LateFor != F.getParent()) {
      Late = std::make_unique<CallGraphInfo>(*F.getParent(), AM, Level);
      LateFor = F.getParent();
      Last = nullptr;
    }
    Late->Common.clear();
    // Between two visits only these two functions have been worked on.
    if (Last)
      Late->refresh(Last);
    Late->refresh(&F);
    Last = &F;
    function(F, AM, Late.get());
    // Backwards, since a function can be there twice.
    for (auto &[H, Bits] : reverse(Late->Touched))
      if (H != &F)
        Used::restore(*H, AM, Bits);
    Late->Touched.clear();
    return PreservedAnalyses::all();
  }

  void function(Function &F, FunctionAnalysisManager &AM, CallGraphInfo *Ctx) {
    Sink &S = sink();
    if (F.hasAvailableExternallyLinkage()) { // the defining module reports it
      ++S.Skipped;
      return;
    }
    if (!S.Functions++)
      S.Module = F.getParent()->getModuleIdentifier();
    LoopInfo &LI = AM.getResult<LoopAnalysis>(F);
    ChildMap Local;
    Shared Own;
    Shared &Common = Ctx ? Ctx->Common : Own;
    Callee *Self = Ctx ? Ctx->of(&F) : nullptr;
    ChildMap &Children = Self ? Self->Loops : Local;
    if (LI.empty()) {
      if (!S.wantsAcyclic(F))
        return;
      if (Ctx) {
        Ctx->step(*Self);
        return Ctx->emit(*Self);
      }
      Extractor E(F, nullptr, AM, LI, Children, Common);
      bool Ok = E.run();
      ++S.AcyclicSeen;
      S.AcyclicComplete += Ok;
      if (Ok && S.FunctionMode)
        E.summarizeFunction();
      S.line(E.json((F.getName() + "#fn").str(), 0, Level, Ok).text());
      return;
    }
    ++S.WithLoops;
    SmallPtrSet<const Loop *, 8> Covered;
    SmallVector<Loop *, 4> All = LI.getLoopsInPreorder();
    std::vector<Json> Lines(All.size());
    std::vector<Callee *> Uses;
    for (size_t I = All.size(); I-- > 0;) { // children before their parents
      Loop *L = All[I];
      ++S.Loops;
      S.Innermost += L->isInnermost();
      auto E = std::make_unique<Extractor>(F, L, AM, LI, Children, Common, Ctx);
      bool Ok = E->run();
      S.Complete += Ok;
      if (Ok)
        Covered.insert(L);
      std::string Id = (F.getName() + "#L" + Twine(I)).str();
      std::optional<ChildInfo> Info;
      if (Ctx || L->getParentLoop())
        Info = E->childInfo(Id, Ok);
      std::unique_ptr<Extractor> Fast = Ok ? nullptr : withoutCalls(*E);
      if (Fast) {
        ++S.Guarded;
        E = std::move(Fast);
      }
      if (Ok && S.FunctionMode && LI.getTopLevelLoops().size() == 1 && !L->getParentLoop())
        E->summarizeFunction();
      Lines[I] = E->json(Id, unsigned(I), Level, Ok || !E->Skip.empty());
      if (Ok || !E->Skip.empty())
        for (const LoopCall &C : E->Calls)
          if (C.Fn)
            Uses.push_back(C.Fn);
      if (Info) // last, since E holds pointers into the map
        Children[L] = std::move(*Info);
    }
    for (const Json &X : Lines)
      S.line(X.text());
    if (S.Blocks)
      for (const Json &X : between(F, AM, LI, Children, Common, Ctx, Covered, Uses))
        S.line(X.text());
    for (Callee *X : Uses)
      Ctx->emit(*X);
    if (Ctx && S.wantsAcyclic(F)) {
      Ctx->step(*Self);
      Ctx->emit(*Self);
    }
  }
  // The code around and between the loops of F. What turns out to have no terms only when it is evaluated is left out,
  // and everything split anew.
  std::vector<Json> between(Function &F, FunctionAnalysisManager &AM, LoopInfo &LI, ChildMap &Children, Shared &Common, CallGraphInfo *Ctx,
                                   const SmallPtrSetImpl<const Loop *> &Covered, std::vector<Callee *> &Uses) {
    Sink &S = sink();
    SmallPtrSet<const Instruction *, 8> Refused;
    for (unsigned Try = 0;; ++Try) {
      Extractor Scout(F, nullptr, AM, LI, Children, Common, Ctx);
      std::vector<Segment> Parts = Scout.segments(Covered, Refused);
      std::vector<Json> Lines;
      std::vector<Callee *> Called;
      unsigned Good = 0;
      size_t Before = Refused.size();
      for (const Segment &P : Parts) {
        auto E = std::make_unique<Extractor>(F, nullptr, AM, LI, Children, Common, Ctx);
        E->Seg = &P;
        bool Ok = E->run();
        Good += Ok;
        if (Ok)
          for (const LoopCall &C : E->Calls)
            Called.push_back(C.Fn);
        else if (Try < 4)
          for (auto &[I, R] : E->Unaccounted)
            if (I >= 0)
              Refused.insert(E->Insts[size_t(I)]);
        Lines.push_back(E->json((F.getName() + "#S" + Twine(Lines.size())).str(), 0, Level, Ok));
      }
      if (Refused.size() != Before)
        continue;
      S.BlocksSeen += Parts.size();
      S.BlocksComplete += Good;
      Uses.insert(Uses.end(), Called.begin(), Called.end());
      return Lines;
    }
  }
  static bool isRequired() { return true; }
};

// What the optimizer left behind: which loops and functions ended up with vector code. Runs last and
// reads only. It keeps its own dominator tree and loop info, so no analysis cache is touched.
struct PostOptPass : PassInfoMixin<PostOptPass> {
  OptimizationLevel Level;
  explicit PostOptPass(OptimizationLevel L) : Level(L) {}

  static bool vectorial(const Instruction &I) {
    return I.getType()->isVectorTy() || any_of(I.operands(), [](const Use &U) { return U->getType()->isVectorTy(); });
  }

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    for (Function &F : M)
      if (!F.isDeclaration() && !F.hasAvailableExternallyLinkage())
        report(F);
    return PreservedAnalyses::all();
  }

  void report(Function &F) {
    DominatorTree DT;
    LoopInfo LI;
    // Whatever the order of the blocks, a loop has an edge back to its own block or an earlier one.
    const bool Loops = any_of(F, [](const BasicBlock &B) { return any_of(successors(&B), [&](const BasicBlock *S) { return S->getNumber() <= B.getNumber(); }); });
    if (Loops) {
      DT.recalculate(F);
      LI.analyze(DT);
    }
    struct Count {
      uint64_t Total = 0, Vector = 0;
    };
    Count All;
    DenseMap<const Loop *, Count> Per;
    for (const BasicBlock &B : F)
      for (const Instruction &I : B) {
        bool V = vectorial(I);
        ++All.Total;
        All.Vector += V;
        if (const Loop *L = Loops ? LI.getLoopFor(&B) : nullptr) { // the innermost loop only
          ++Per[L].Total;
          Per[L].Vector += V;
        }
      }
    // LLVM marks the vector loop and its scalar remainder alike, so the mark alone means: a remainder,
    // or a loop that was only interleaved.
    unsigned Scalar = 0, Vectorized = 0, Marked = 0;
    SmallVector<std::pair<const Loop *, const char *>, 8> Kinds;
    for (const Loop *L : LI.getLoopsInPreorder()) {
      bool V = Per[L].Vector != 0, Mark = getBooleanLoopAttribute(L, "llvm.loop.isvectorized");
      Vectorized += V || Mark;
      Marked += !V && Mark;
      Scalar += !V && !Mark;
      Kinds.push_back({L, V ? "vector" : Mark ? "remainder" : "scalar"});
    }
    Json J(512);
    J.object([&] {
      J.attribute("schema", "pare.llvm_post_opt.v1");
      J.attribute("module", F.getParent()->getModuleIdentifier());
      J.attribute("function", F.getName());
      J.attribute("demangled", demangle(F.getName().str()));
      J.attribute("opt_level", Extractor::levelName(Level));
      J.attribute("scalar_loops", int64_t(Scalar));
      J.attribute("vectorized_loops", int64_t(Vectorized));
      J.attribute("remainder_loops", int64_t(Marked)); // counted in vectorized_loops
      J.attribute("total_insns", int64_t(All.Total));
      J.attribute("vector_insns", int64_t(All.Vector));
      J.attribute("is_vectorized", LI.empty() ? All.Vector != 0 : Vectorized != Marked);
      J.attributeArray("loops", [&] {
        for (auto &[L, Kind] : Kinds)
          J.object([&] {
            J.attribute("kind", Kind);
            if (DebugLoc D = L->getStartLoc())
              J.attribute("source", (D->getFilename() + ":" + Twine(D.getLine())).str());
            J.attribute("depth", int64_t(L->getLoopDepth()));
            J.attribute("insns", int64_t(Per[L].Total));
            J.attribute("vector_insns", int64_t(Per[L].Vector));
          });
      });
    });
    sink().line(J.text());
  }
  static bool isRequired() { return true; }
};

} // namespace

extern "C" LLVM_ATTRIBUTE_VISIBILITY_DEFAULT PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "pare_contract", LLVM_VERSION_STRING, [](PassBuilder &PB) {
            if (!sink().enabled())
              return;
            // Both are asked while the pipeline is put together, in the order of the pipeline.
            auto Early = std::make_shared<bool>(false);
            PB.registerOptimizerEarlyEPCallback([Early](ModulePassManager &MPM, OptimizationLevel L, ThinOrFullLTOPhase Phase) {
              if (!sink().Calls || L == OptimizationLevel::O0 || Phase == ThinOrFullLTOPhase::ThinLTOPreLink)
                return;
              *Early = true;
              MPM.addPass(ContractPass(L));
            });
            PB.registerVectorizerStartEPCallback([Early](FunctionPassManager &FPM, OptimizationLevel L) {
              if (L != OptimizationLevel::O0 && !std::exchange(*Early, false))
                FPM.addPass(ContractPass(L));
            });
            PB.registerOptimizerLastEPCallback([](ModulePassManager &MPM, OptimizationLevel L, ThinOrFullLTOPhase Phase) {
              if (L != OptimizationLevel::O0 && Phase != ThinOrFullLTOPhase::ThinLTOPreLink && Phase != ThinOrFullLTOPhase::FullLTOPreLink)
                MPM.addPass(PostOptPass(L));
            });
            PB.registerFullLinkTimeOptimizationLastEPCallback([](ModulePassManager &MPM, OptimizationLevel L) {
              if (L != OptimizationLevel::O0)
                MPM.addPass(PostOptPass(L));
            });
            PB.registerPipelineParsingCallback([](StringRef Name, ModulePassManager &MPM, ArrayRef<PassBuilder::PipelineElement>) {
              if (Name == "pare-post-opt")
                MPM.addPass(PostOptPass(OptimizationLevel::O3));
              else if (Name == "pare-contract-module")
                MPM.addPass(ContractPass(OptimizationLevel::O3));
              else
                return false;
              return true;
            });
            PB.registerPipelineParsingCallback([](StringRef Name, FunctionPassManager &FPM, ArrayRef<PassBuilder::PipelineElement>) {
              if (Name != "pare-contract")
                return false;
              FPM.addPass(ContractPass(OptimizationLevel::O3));
              return true;
            });
          }};
}
