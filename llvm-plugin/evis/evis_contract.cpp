// evis_contract.cpp - Layer 1 inside libevis.so: the passes of pare_contract.cpp around src/*.cpp, and two cheaper ways to ask.
//
//   full       what pare_contract.cpp does, term for term: one contract for every loop, and on request for what is around it
//   fast       a few numbers for every loop, out of the dominator tree and the loops alone, "evis.fast_facts.v1". No scalar evolution, no alias
//              analysis, no memory SSA, no terms. For choosing the loops that deserve a contract
//   on_demand  full contracts, but only for the functions and loops that a file names
//
// A contract of the mode on_demand reads the same as one of the mode full. A loop is described by reference to the loops inside it, so these come
// along unasked; so do the contracts of called functions, which full writes for the same reason.
//
// In a fat LTO link the functions come to the vectorizer one after the other, and what one of them calls has been through it already. So the merged
// module can be looked at as a whole before the link optimizes it: fullLinkContract, a module pass for FullLinkTimeOptimizationEarly. Its contracts
// say "full_lto_early", and the function pass keeps quiet about that module afterwards. The code is not yet what the vectorizer will see, so
// blocks and fingerprints of such a contract are those of the start of the link.
//
// Next to the contracts lies loop_profile.evisprof: how often LLVM believes that every loop runs. It is a file of its own, and not one of the
// *.jsonl, because digests and proofs are made from those, and a guess about speed must not change either.

#include "evis_contract.h"

#include "src/contract_internal.h"

#include "llvm/Analysis/BlockFrequencyInfo.h"
#include "llvm/Analysis/BranchProbabilityInfo.h"
#include "llvm/Demangle/Demangle.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IntrinsicsX86.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SaveAndRestore.h"

#include <cstdlib>
#include <ctime>
#include <mutex>
#include <unistd.h>

using namespace llvm;

// Operations on whole vectors that are written out lane by lane. The same list as in pare_contract.cpp, which is not part of this library; one entry
// here needs one in evalVector. tools/test_evis_plugin_core.py compares the two.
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

namespace evis::contract {

// ---------------------------------------------------------------------------------------------------------------------
// What is asked for

Config Config::from(const EvisConfig &E) {
  const EvisConfig::ContractEnv &K = E.Contract;
  Config C;
  C.OutDir = K.Out;
  C.FilterFile = K.Filter;
  if (K.Mode == "fast")
    C.ExtractMode = Mode::FastFacts;
  else if (K.Mode == "on_demand")
    C.ExtractMode = Mode::OnDemand;
  else if (K.Mode == "full" || (K.Mode.empty() && !K.Out.empty()))
    C.ExtractMode = Mode::Full;
  else if (!K.Mode.empty() && K.Mode != "off")
    errs() << "evis: EVIS_CONTRACT_MODE: nobody knows \"" << K.Mode << "\", no contracts are written\n";
  if (C.ExtractMode != Mode::Off && C.OutDir.empty()) {
    errs() << "evis: EVIS_CONTRACT_MODE=" << K.Mode << " needs EVIS_CONTRACT_OUT, no contracts are written\n";
    C.ExtractMode = Mode::Off;
  }
  if (!E.runs(Engine_Contract))
    C.ExtractMode = Mode::Off;
  if (K.Flags.empty() && !K.Legacy)
    return C;

  C.Undef = C.Float = false; // a list says everything
  StringRef Rest = K.Flags;
  while (!Rest.empty()) {
    if (Rest.ltrim().consume_front("hot=")) { // the rest is a path, which may contain commas
      C.HotFile = Rest.ltrim().drop_front(4).str();
      break;
    }
    auto [Word, More] = Rest.split(',');
    Rest = More;
    Word = Word.trim();
    if (Word == "calls")
      C.Calls = true;
    else if (Word == "undef")
      C.Undef = true;
    else if (Word == "float")
      C.Float = true;
    else if (Word == "blocks")
      C.Blocks = true;
    else if (Word == "function")
      C.FunctionMode = true;
    else if (Word == "locs")
      C.Locs = true;
    else if (Word == "text")
      C.Text = true;
    else if (Word.consume_front("acyclic=")) {
      if (Word.getAsInteger(10, C.AcyclicMaxInsts))
        C.AcyclicMaxInsts = 0;
    } else if (Word.consume_front("blocks_min=")) {
      if (Word.getAsInteger(10, C.BlocksMinInsts))
        C.BlocksMinInsts = pare::MinBlock;
    } else if (!Word.empty())
      errs() << "evis: EVIS_CONTRACT_FLAGS: nobody knows \"" << Word << "\", it is ignored\n";
  }
  return C;
}

namespace {

const Config &config() {
  static const Config C = Config::from(EvisConfig::get());
  return C;
}

// The lines of a file, trimmed. Nothing, and a message, if it cannot be read.
std::vector<std::string> linesOf(const std::string &Path) {
  std::vector<std::string> R;
  auto Text = MemoryBuffer::getFile(Path, /*IsText=*/true);
  if (!Text) {
    errs() << "evis: cannot read " << Path << ": " << Text.getError().message() << "\n";
    return R;
  }
  SmallVector<StringRef, 0> Lines;
  (*Text)->getBuffer().split(Lines, '\n', -1, /*KeepEmpty=*/false);
  for (StringRef L : Lines)
    if (L = L.trim(); !L.empty())
      R.push_back(L.str());
  return R;
}

// What the file of the mode on_demand says about one function.
struct Want {
  bool Whole = false; // everything that `full` would give, and its code even if it has no loop
  SmallVector<unsigned, 2> Loops;
  SmallVector<unsigned, 2> Headers;

  bool loop(unsigned Index, int Header) const { return Whole || is_contained(Loops, Index) || is_contained(Headers, unsigned(Header)); }
};

const StringMap<Want> &wanted() {
  static const StringMap<Want> All = [] {
    StringMap<Want> R;
    const Config &C = config();
    if (C.ExtractMode != Mode::OnDemand)
      return R;
    if (C.FilterFile.empty()) {
      errs() << "evis: EVIS_CONTRACT_MODE=on_demand needs EVIS_CONTRACT_FILTER, no contracts are written\n";
      return R;
    }
    for (const std::string &L : linesOf(C.FilterFile)) {
      auto [Name, What] = StringRef(L).rsplit('#');
      unsigned N;
      if (What == "fn")
        R[Name].Whole = true;
      else if (What.size() > 1 && (What[0] == 'L' || What[0] == 'H') && !What.drop_front().getAsInteger(10, N))
        (What[0] == 'L' ? R[Name].Loops : R[Name].Headers).push_back(N);
      else
        R[L].Whole = true;
    }
    return R;
  }();
  return All;
}

const Want kAll = [] {
  Want W;
  W.Whole = true;
  return W;
}();

// Null if nobody has asked for F.
const Want *want(const Function &F) {
  if (config().ExtractMode == Mode::Full)
    return &kAll;
  auto It = wanted().find(F.getName());
  return It == wanted().end() ? nullptr : &It->second;
}

// The output of src/, set up as Config says. It has read PARE_CONTRACT_* when it was made, and none of that counts here.
pare::Sink &out() {
  static pare::Sink &Ready = []() -> pare::Sink & {
    pare::Sink &S = pare::sink();
    const Config &C = config();
    const bool Terms = C.ExtractMode == Mode::Full || C.ExtractMode == Mode::OnDemand;
    S.Dir = Terms ? C.OutDir : ""; // without a folder it writes nothing, not even when the process ends
    S.FunctionMode = C.FunctionMode;
    S.Calls = C.Calls;
    S.Undef = C.Undef;
    S.Float = C.Float;
    S.Blocks = C.Blocks;
    S.Locs = C.Locs;
    S.Text = C.Text;
    S.Acyclic = C.AcyclicMaxInsts;
    S.BlockSize = C.BlocksMinInsts;
    S.Hot.clear();
    if (Terms && !C.HotFile.empty())
      for (const std::string &L : linesOf(C.HotFile))
        S.Hot.insert(L);
    for (const auto &X : wanted()) // so that a function that is asked for by name also counts as asked for in src/
      if (X.second.Whole)
        S.Hot.insert(X.first());
    if (C.ExtractMode != Mode::Off && !EvisConfig::get().Contract.Legacy)
      if (std::error_code E = sys::fs::create_directories(C.OutDir))
        errs() << "evis: cannot make " << C.OutDir << ": " << E.message() << "\n";
    return S;
  }();
  return Ready;
}

// Whatever the order of the blocks, a loop has an edge back to its own block or one with a smaller number.
bool mayLoop(const Function &F) {
  return any_of(F, [](const BasicBlock &B) { return any_of(successors(&B), [&](const BasicBlock *S) { return S->getNumber() <= B.getNumber(); }); });
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// fast

namespace {

// What a loop consists of, the loops inside it included.
struct Sum {
  enum : unsigned { Load = 1, Store = 2, Call = 4, Panic = 8, Float = 16, Vector = 32, Switch = 64, Xor = 128, Shift = 256, Crc32 = 512, SkippedCall = 1024 };
  unsigned Has = 0, Blocks = 0, Insts = 0;
  int Exits = 0;
  uint8_t Loads = 0, Stores = 0;

  void add(const Sum &O) {
    Has |= O.Has;
    Blocks += O.Blocks;
    Insts += O.Insts;
    Exits += O.Exits;
    Loads |= O.Loads;
    Stores |= O.Stores;
  }
};

uint8_t widthBit(const Type *T) {
  if (T->isVectorTy())
    return 1 << 5;
  if (T->isFloatTy() || T->isDoubleTy())
    return 1 << 4;
  if (T->isPointerTy())
    return 1 << 3;
  if (auto *I = dyn_cast<IntegerType>(T))
    return I->getBitWidth() <= 8 ? 1 : I->getBitWidth() <= 16 ? 1 << 1 : I->getBitWidth() <= 32 ? 1 << 2 : I->getBitWidth() <= 64 ? 1 << 3 : 0;
  return 0;
}

void count(const Instruction &I, Sum &S) {
  if (I.isDebugOrPseudoInst())
    return;
  ++S.Insts;
  auto Type = [&](const llvm::Type *T) {
    if (T->isVectorTy())
      S.Has |= Sum::Vector;
    if (T->isFPOrFPVectorTy())
      S.Has |= Sum::Float;
  };
  Type(I.getType());
  for (const Use &U : I.operands())
    Type(U->getType());
  switch (I.getOpcode()) {
  case Instruction::Load:
    S.Has |= Sum::Load;
    S.Loads |= widthBit(I.getType());
    break;
  case Instruction::Store:
    S.Has |= Sum::Store;
    S.Stores |= widthBit(cast<StoreInst>(I).getValueOperand()->getType());
    break;
  case Instruction::AtomicRMW:
  case Instruction::AtomicCmpXchg:
    S.Has |= Sum::Load | Sum::Store;
    break;
  case Instruction::Xor:
    S.Has |= Sum::Xor;
    break;
  case Instruction::Shl:
  case Instruction::LShr:
    S.Has |= Sum::Shift;
    break;
  case Instruction::Switch:
    S.Has |= Sum::Switch;
    break;
  case Instruction::Call:
  case Instruction::Invoke:
  case Instruction::CallBr:
    switch (cast<CallBase>(I).getIntrinsicID()) {
    case Intrinsic::not_intrinsic:
      S.Has |= Sum::Call;
      break;
    case Intrinsic::memcpy:
    case Intrinsic::memcpy_inline:
    case Intrinsic::memmove:
      S.Has |= Sum::Load | Sum::Store;
      break;
    case Intrinsic::memset:
    case Intrinsic::memset_inline:
      S.Has |= Sum::Store;
      break;
    case Intrinsic::x86_sse42_crc32_32_8:
    case Intrinsic::x86_sse42_crc32_32_16:
    case Intrinsic::x86_sse42_crc32_32_32:
    case Intrinsic::x86_sse42_crc32_64_64:
      S.Has |= Sum::Crc32;
      break;
    default:
      break;
    }
    break;
  default:
    break;
  }
}

// The blocks from which every way ends in `unreachable` or goes on unwinding, by number: the least set, as findCold in src/callgraph.cpp has it,
// but every edge is looked at once.
BitVector coldBlocks(const Function &F) {
  BitVector Cold(F.getMaxBlockNumber());
  std::vector<unsigned> Left(F.getMaxBlockNumber());
  SmallVector<const BasicBlock *, 16> Work;
  for (const BasicBlock &B : F) {
    Left[B.getNumber()] = unsigned(succ_size(&B));
    if (isa<UnreachableInst, ResumeInst>(B.getTerminator())) {
      Cold.set(B.getNumber());
      Work.push_back(&B);
    }
  }
  while (!Work.empty())
    for (const BasicBlock *P : predecessors(Work.pop_back_val())) // one that goes there twice is seen twice
      if (!--Left[P->getNumber()]) {
        Cold.set(P->getNumber());
        Work.push_back(P);
      }
  return Cold;
}

// Which engines may have something for a loop like this. Too many rather than too few: a tag costs one contract, a missing one costs the loop.
void tag(const Loop &L, const Sum &S, FastLoopFacts &X) {
  const bool Bytes = S.Loads & 1;
  if (X.Innermost && X.HasStores && !X.HasCalls)
    X.CandidateTags.push_back("vec_candidate");
  if (X.Innermost && Bytes && (S.Stores & 1) && !X.HasCalls)
    X.CandidateTags.push_back("pixel_candidate");
  if (Bytes && (X.ExitCount >= 2 || X.HasSwitch))
    X.CandidateTags.push_back("parser_candidate");
  // The remainder in a phi, and xor with a table or with shifted bits
  const bool State = any_of(L.getHeader()->phis(), [](const PHINode &P) { return P.getType()->isIntegerTy(); });
  if ((S.Has & Sum::Crc32) || (State && (S.Has & Sum::Xor) && (S.Has & Sum::Shift)))
    X.CandidateTags.push_back("crc_candidate");
  if (X.Innermost && X.HasStores && (S.Has & Sum::SkippedCall)) // the call that lets the buffer grow, which most turns leave out
    X.CandidateTags.push_back("vec_prefix_candidate");
}

} // namespace

void extractFastFacts(Function &F, FunctionAnalysisManager &FAM, const std::string &FuncFp, SmallVectorImpl<FastLoopFacts> &Out) {
  if (F.isDeclaration() || !mayLoop(F))
    return;
  AnalysisCacheGuard Keep(F, FAM);
  const DominatorTree &DT = FAM.getResult<DominatorTreeAnalysis>(F);
  const LoopInfo &LI = FAM.getResult<LoopAnalysis>(F);
  if (LI.empty())
    return;
  const SmallVector<Loop *, 4> All = LI.getLoopsInPreorder();
  const unsigned Count = unsigned(All.size());
  DenseMap<const Loop *, unsigned> At;
  At.reserve(Count);
  std::vector<unsigned> Last(Count); // the last loop inside this one: a loop and what is in it are a range of the preorder
  for (unsigned I = 0; I < Count; ++I)
    At[All[I]] = Last[I] = I;
  for (unsigned I = Count; I-- > 0;)
    if (const Loop *Up = All[I]->getParentLoop())
      Last[At.lookup(Up)] = std::max(Last[At.lookup(Up)], Last[I]);

  // First every block for the innermost loop around it only.
  const BitVector Cold = coldBlocks(F);
  std::vector<int> Number(F.getMaxBlockNumber());
  std::vector<Sum> Sums(Count);
  int Next = 0;
  for (const BasicBlock &B : F) {
    Number[B.getNumber()] = Next++;
    const Loop *L = LI.getLoopFor(&B);
    if (!L)
      continue;
    const unsigned Mine = At.lookup(L);
    Sum S;
    S.Blocks = 1;
    for (const Instruction &I : B)
      count(I, S);
    if ((S.Has & Sum::Call) && L->isInnermost() && L->getLoopLatch() && !DT.dominates(&B, L->getLoopLatch()))
      S.Has |= Sum::SkippedCall;
    for (const BasicBlock *To : successors(&B)) {
      if (Cold.test(To->getNumber())) {
        S.Has |= Sum::Panic;
        continue;
      }
      // The innermost loop that has both ends of this edge. If B is not in the innermost loop around To, then To is its header.
      const Loop *Both = LI.getLoopFor(To);
      if (Both == L)
        continue;
      if (Both && !(At.lookup(Both) <= Mine && Mine <= Last[At.lookup(Both)]))
        Both = Both->getParentLoop();
      if (Both == L)
        continue;
      ++S.Exits; // of L and of all loops around it, up to that one
      if (Both)
        --Sums[At.lookup(Both)].Exits;
    }
    Sums[Mine].add(S);
  }
  // Then from the inside to the outside.
  for (unsigned I = Count; I-- > 0;)
    if (const Loop *Up = All[I]->getParentLoop())
      Sums[At.lookup(Up)].add(Sums[I]);

  for (unsigned I = 0; I < Count; ++I) {
    const Loop &L = *All[I];
    const Sum &S = Sums[I];
    FastLoopFacts X;
    X.FunctionName = F.getName().str();
    X.LoopId = X.FunctionName + "#L" + std::to_string(I);
    X.FunctionFp = FuncFp;
    if (DebugLoc D = L.getStartLoc())
      X.SourceLoc = (D->getFilename() + ":" + Twine(D.getLine())).str();
    X.HeaderBlock = Number[L.getHeader()->getNumber()];
    X.Depth = int(L.getLoopDepth());
    X.Innermost = L.isInnermost();
    X.HasStores = S.Has & Sum::Store;
    X.HasLoads = S.Has & Sum::Load;
    X.HasCalls = S.Has & Sum::Call;
    X.HasPanics = S.Has & Sum::Panic;
    X.HasFloats = S.Has & Sum::Float;
    X.HasVectors = S.Has & Sum::Vector;
    X.HasSwitch = S.Has & Sum::Switch;
    X.BlockCount = S.Blocks;
    X.InstCount = S.Insts;
    X.PhiCount = unsigned(range_size(L.getHeader()->phis()));
    X.ExitCount = unsigned(S.Exits); // without those that lead into a panic
    X.LoadWidthMask = S.Loads;
    X.StoreWidthMask = S.Stores;
    tag(L, S, X);
    Out.push_back(std::move(X));
  }
}

namespace {

void widths(pare::Json &J, StringRef Key, uint8_t Mask) {
  static const char *const Names[] = {"i8", "i16", "i32", "i64", "float", "vector"};
  J.attributeArray(Key, [&] {
    for (unsigned I = 0; I < std::size(Names); ++I)
      if (Mask >> I & 1)
        J.value(Names[I]);
  });
}

void factLine(const Module &M, const FastLoopFacts &X, OptimizationLevel Level, const char *Hook, std::string &To) {
  pare::Json J(1024);
  J.object([&] {
    J.attribute("schema", "evis.fast_facts.v1");
    J.attribute("module", M.getModuleIdentifier());
    J.attribute("function", X.FunctionName);
    J.attribute("loop_id", X.LoopId);
    J.attribute("function_fp", X.FunctionFp);
    J.attribute("hook", Hook);
    J.attribute("opt_level", pare::Extractor::levelName(Level));
    J.attribute("header_block", X.HeaderBlock);
    J.attribute("depth", X.Depth);
    J.attribute("innermost", X.Innermost);
    J.attribute("blocks", int64_t(X.BlockCount));
    J.attribute("instructions", int64_t(X.InstCount));
    J.attribute("phis", int64_t(X.PhiCount));
    J.attribute("exits", int64_t(X.ExitCount));
    J.attribute("has_loads", X.HasLoads);
    J.attribute("has_stores", X.HasStores);
    J.attribute("has_calls", X.HasCalls);
    J.attribute("has_panics", X.HasPanics);
    J.attribute("has_floats", X.HasFloats);
    J.attribute("has_vectors", X.HasVectors);
    J.attribute("has_switch", X.HasSwitch);
    widths(J, "load_widths", X.LoadWidthMask);
    widths(J, "store_widths", X.StoreWidthMask);
    J.attributeArray("candidate_tags", [&] {
      for (const char *T : X.CandidateTags)
        J.value(T);
    });
    if (!X.SourceLoc.empty())
      J.attribute("source", X.SourceLoc);
  });
  if (!To.empty())
    To += '\n';
  To += J.text();
}

// One file for each process, named like those with contracts.
const std::string &factsFile() {
  static const std::string Path = [] {
    out(); // makes the folder
    timespec T;
    clock_gettime(CLOCK_REALTIME, &T);
    return config().OutDir + "/fast_facts-" + std::to_string(::getpid()) + "-" + std::to_string(uint64_t(T.tv_sec) * 1000000000u + uint64_t(T.tv_nsec)) + ".jsonl";
  }();
  return Path;
}

void facts(Function &F, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, OptimizationLevel Level, const char *Hook, std::string &To) {
  if (F.isDeclaration() || F.hasAvailableExternallyLinkage())
    return;
  SmallVector<FastLoopFacts, 8> Found;
  extractFastFacts(F, FAM, std::string(), Found);
  if (Found.empty()) // nobody needs the fingerprint of a function without loops, and it is the most expensive part
    return;
  const std::string &Print = FP.own(F);
  for (FastLoopFacts &X : Found) {
    X.FunctionFp = Print;
    factLine(*F.getParent(), X, Level, Hook, To);
  }
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// full and on_demand

struct ContractState {
  bool FullLink = false; // set by fullLinkContract, before the first run
  std::unique_ptr<pare::CallGraphInfo> Late;
  const Module *LateFor = nullptr;
  Function *Last = nullptr;
  std::unique_ptr<FunctionFingerprint> Prints;
  const Module *PrintsFor = nullptr;
};

} // namespace evis::contract

namespace pare { // callgraph.cpp
extern thread_local const char *PlaceInstead;
void writeContract(StringRef Line);
} // namespace pare

namespace evis::contract {

// The pass for FullLinkTimeOptimizationEarly. evis_contract.h is frozen, so whoever adds it declares it.
EvisContractPass fullLinkContract(OptimizationLevel L) {
  EvisContractPass P(L);
  P.State = std::make_shared<ContractState>();
  P.State->FullLink = true;
  return P;
}

namespace {

using namespace pare;

constexpr char HookFullLink[] = "full_lto_early";

// Modules that were described as a whole when their link began. An entry goes when the pipeline does that made it: a later module can lie at the
// same address, and nobody has looked at that one.
class ExtractedModules {
  static std::mutex &lock() {
    static std::mutex M;
    return M;
  }
  static DenseMap<const Module *, unsigned> &all() {
    static DenseMap<const Module *, unsigned> A;
    return A;
  }

public:
  static bool has(const Module &M) {
    const std::lock_guard<std::mutex> L(lock());
    return all().contains(&M);
  }

  class Entry {
    const Module *M;

  public:
    explicit Entry(const Module &M) : M(&M) {
      const std::lock_guard<std::mutex> L(lock());
      ++all()[&M];
    }
    Entry(Entry &&O) : M(std::exchange(O.M, nullptr)) {}
    Entry &operator=(Entry &&) = delete;
    ~Entry() {
      if (!M)
        return;
      const std::lock_guard<std::mutex> L(lock());
      if (auto It = all().find(M); !--It->second)
        all().erase(It);
    }
  };

  // An analysis that is never out of date, so its result lives exactly as long as the analysis manager of the pipeline.
  struct Mark : AnalysisInfoMixin<Mark> {
    struct Result {
      Entry E;
      bool invalidate(Module &, const PreservedAnalyses &, ModuleAnalysisManager::Invalidator &) { return false; }
    };
    Result run(Module &M, ModuleAnalysisManager &) { return {Entry(M)}; }
    static AnalysisKey Key;
  };

  // False if that has been done before.
  static bool enter(Module &M, ModuleAnalysisManager &MAM) {
    if (has(M))
      return false;
    MAM.registerPass([] { return Mark(); });
    (void)MAM.getResult<Mark>(M);
    return true;
  }
};
AnalysisKey ExtractedModules::Mark::Key;

// `opt` has no name for the pass of the link: EVIS_CONTRACT_HOOK=full_lto_early makes the module pass that one.
bool saysFullLink() {
  static const bool Yes = [] {
    const char *V = std::getenv("EVIS_CONTRACT_HOOK");
    if (V && *V && StringRef(V) != HookFullLink)
      errs() << "evis: EVIS_CONTRACT_HOOK can only be " << HookFullLink << ", ignored\n";
    return V && StringRef(V) == HookFullLink;
  }();
  return Yes;
}

} // namespace

// Whether somebody wants the contracts of a whole link. Declared next to fullLinkContract, for the same reason. By itself a link is described
// function by function at its end: the plans for fat LTO are about the code there.
bool wantsFullLink() { return saysFullLink(); }

namespace {

// The regions of one function after the other. What pare_contract.cpp says about the order of things holds here as well.
class Regions {
  FunctionAnalysisManager &AM;
  OptimizationLevel Level;
  CallGraphInfo *Ctx;
  const bool Early; // the module has not been through the vectorizer. src/ says so itself if there is a Ctx, else it has to be put right
  Sink &S = out();

public:
  // The loops of a function that nobody has asked for, only something that may call it. Written if a contract refers to that function.
  struct Kept {
    Callee *Of;
    std::vector<Json> Lines;
    std::vector<Callee *> Uses;
    unsigned Loops = 0, Innermost = 0, Complete = 0, Guarded = 0;
  };
  std::vector<Kept> Waiting;

  Regions(FunctionAnalysisManager &AM, OptimizationLevel Level, CallGraphInfo *Ctx, bool Early) : AM(AM), Level(Level), Ctx(Ctx), Early(Early) {}

  // Null: F is only here for its callers.
  void function(Function &F, const Want *W) {
    if (F.hasAvailableExternallyLinkage()) { // the defining module reports it
      S.Skipped += W != nullptr;
      return;
    }
    if (W && !S.Functions++)
      S.Module = F.getParent()->getModuleIdentifier();
    LoopInfo &LI = AM.getResult<LoopAnalysis>(F);
    ChildMap Local;
    Shared Own;
    Shared &Common = Ctx ? Ctx->Common : Own;
    Callee *Self = Ctx ? Ctx->of(&F) : nullptr;
    ChildMap &Children = Self ? Self->Loops : Local;
    if (LI.empty()) {
      if (!W || !W->Whole || !S.wantsAcyclic(F))
        return;
      if (Ctx) {
        Ctx->step(*Self);
        return Ctx->emit(*Self);
      }
      Extractor E(F, nullptr, AM, LI, Children, Common);
      const bool Ok = E.run();
      ++S.AcyclicSeen;
      S.AcyclicComplete += Ok;
      if (Ok && S.FunctionMode)
        E.summarizeFunction();
      write(E.json((F.getName() + "#fn").str(), 0, Level, Ok));
      return;
    }
    SmallVector<Loop *, 4> All = LI.getLoopsInPreorder();
    const std::vector<bool> Mine = chosen(F, All, W);
    if (!is_contained(Mine, true))
      return;
    S.WithLoops += W != nullptr;
    // What ScalarEvolution says about a loop rests on the conditions in front of it, so on the loops before it. It goes there by recursion, 6 KB of
    // stack for each, and rustc's threads have 2 MB. Asked in the order of the program it has each answer when the next loop needs it.
    if (All.size() > 64) {
      ScalarEvolution &SE = AM.getResult<ScalarEvolutionAnalysis>(F);
      for (const Loop *L : All)
        (void)SE.getBackedgeTakenCount(L);
    }
    Kept K;
    K.Of = Self;
    SmallPtrSet<const Loop *, 8> Covered;
    std::vector<Json> Lines(All.size());
    std::vector<Callee *> Uses;
    for (size_t I = All.size(); I-- > 0;) { // children before their parents
      if (!Mine[I])
        continue;
      Loop *L = All[I];
      ++K.Loops;
      K.Innermost += L->isInnermost();
      auto E = std::make_unique<Extractor>(F, L, AM, LI, Children, Common, Ctx);
      const bool Ok = E->run();
      K.Complete += Ok;
      if (Ok)
        Covered.insert(L);
      std::string Id = (F.getName() + "#L" + Twine(I)).str();
      std::optional<ChildInfo> Info;
      if (Ctx || L->getParentLoop())
        Info = E->childInfo(Id, Ok);
      std::unique_ptr<Extractor> Fast = Ok ? nullptr : withoutCalls(*E);
      if (Fast) {
        ++K.Guarded;
        E = std::move(Fast);
      }
      if (Ok && S.FunctionMode && LI.getTopLevelLoops().size() == 1 && !L->getParentLoop())
        E->summarizeFunction();
      const bool Good = Ok || !E->Skip.empty();
      Lines[I] = E->json(Id, unsigned(I), Level, Good);
      if (Good)
        for (const LoopCall &C : E->Calls)
          if (C.Fn)
            Uses.push_back(C.Fn);
      if (Info) // last, since E holds pointers into the map
        Children[L] = std::move(*Info);
    }
    K.Lines = std::move(Lines);
    if (!W) {
      K.Uses = std::move(Uses);
      Waiting.push_back(std::move(K));
      return;
    }
    write(K);
    if (S.Blocks && W->Whole)
      for (const Json &X : between(F, LI, Children, Common, Covered, Uses))
        write(X);
    for (Callee *X : Uses)
      Ctx->emit(*X);
    if (Ctx && W->Whole && S.wantsAcyclic(F)) {
      Ctx->step(*Self);
      Ctx->emit(*Self);
    }
  }

  // At the end: the loops of functions that some contract refers to. They may refer to more functions in turn.
  void settle() {
    for (bool Again = true; Again;) {
      Again = false;
      for (Kept &K : Waiting) {
        if (!K.Of || !K.Of->Emitted)
          continue;
        write(K);
        for (Callee *X : K.Uses)
          Ctx->emit(*X);
        K.Of = nullptr;
        Again = true;
      }
    }
    Waiting.clear();
  }

private:
  void write(const Json &X) {
    if (X.empty())
      return;
    if (Ctx)
      return writeContract(X.text());
    if (!Early)
      return S.line(X.text());
    // No quote stands in a name without a backslash in front of it, so the first place that reads like this is the right one.
    static constexpr StringRef Says = "\"hook\":\"vectorizer_start\"";
    const size_t At = X.text().find(Says);
    if (At == StringRef::npos)
      return S.line(X.text());
    S.line((X.text().take_front(At) + "\"hook\":\"" + HookOptimizerEarly + "\"" + X.text().drop_front(At + Says.size())).str());
  }

  void write(const Kept &K) {
    S.Loops += K.Loops;
    S.Innermost += K.Innermost;
    S.Complete += K.Complete;
    S.Guarded += K.Guarded;
    for (const Json &X : K.Lines)
      write(X);
  }

  // The loops that are asked for, and those inside them.
  static std::vector<bool> chosen(const Function &F, ArrayRef<Loop *> All, const Want *W) {
    std::vector<bool> R(All.size(), !W || W->Whole);
    if (!W || W->Whole)
      return R;
    DenseMap<const BasicBlock *, int> Header;
    for (const Loop *L : All)
      Header[L->getHeader()] = -1;
    int N = 0;
    for (const BasicBlock &B : F) {
      if (auto It = Header.find(&B); It != Header.end())
        It->second = N;
      ++N;
    }
    SmallPtrSet<const Loop *, 8> In;
    for (size_t I = 0; I < All.size(); ++I) // parents before their children
      if (W->loop(unsigned(I), Header.lookup(All[I]->getHeader())) || In.contains(All[I]->getParentLoop())) {
        In.insert(All[I]);
        R[I] = true;
      }
    return R;
  }

  // The code around and between the loops of F. What turns out to have no terms only when it is evaluated is left out, and everything split anew.
  std::vector<Json> between(Function &F, LoopInfo &LI, ChildMap &Children, Shared &Common, const SmallPtrSetImpl<const Loop *> &Covered, std::vector<Callee *> &Uses) {
    SmallPtrSet<const Instruction *, 8> Refused;
    for (unsigned Try = 0;; ++Try) {
      Extractor Scout(F, nullptr, AM, LI, Children, Common, Ctx);
      const std::vector<Segment> Parts = Scout.segments(Covered, Refused);
      std::vector<Json> Lines;
      std::vector<Callee *> Called;
      unsigned Good = 0;
      const size_t Before = Refused.size();
      for (const Segment &P : Parts) {
        auto E = std::make_unique<Extractor>(F, nullptr, AM, LI, Children, Common, Ctx);
        E->Seg = &P;
        const bool Ok = E->run();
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
};

// The functions that those in Asked can reach by direct calls, themselves not among them.
SmallPtrSet<const Function *, 16> below(ArrayRef<const Function *> Asked) {
  SmallPtrSet<const Function *, 16> Seen(Asked.begin(), Asked.end()), R;
  SmallVector<const Function *, 16> Work(Asked.begin(), Asked.end());
  while (!Work.empty())
    for (const BasicBlock &B : *Work.pop_back_val())
      for (const Instruction &I : B)
        if (auto *C = dyn_cast<CallBase>(&I))
          if (const Function *G = C->getCalledFunction(); G && !G->isDeclaration() && Seen.insert(G).second) {
            R.insert(G);
            Work.push_back(G);
          }
  return R;
}

// Whether I pushes a return address while F runs. A function without any does not have to align the stack. A call that never comes back does not count:
// it stands in a cold block, and that is where LLVM then puts the push as well.
bool isRealCall(const Instruction &I) {
  auto *C = dyn_cast<CallBase>(&I);
  if (!C || C->isInlineAsm() || C->doesNotReturn() || C->isMustTailCall())
    return false;
  if (auto *M = dyn_cast<MemIntrinsic>(C)) { // short ones of a known length become moves
    auto *N = dyn_cast<ConstantInt>(M->getLength());
    return !N || N->getValue().ugt(128);
  }
  return !isa<IntrinsicInst>(C);
}

// How often LLVM believes that the loops of F run, one line for each loop in loop_profile.evisprof, "evis.loop_profile.v1":
//
//   header             the number of its block, header_block in the contract
//   header_freq_milli  visits of the header for 1000 calls of the function
//   backedge_ppm       of a million visits of the header, those after which it is visited again
//   exit_ppms          and those after which the loop is left, for every edge out of it
//   is_leaf            the function calls nothing, see isRealCall
//   has_pgo            the numbers come from a profile. Otherwise they are LLVM's guesses, about 32 turns for every loop: good for comparing two places
//                      of a function, and worthless as a number of turns
//
// Everything is built here and thrown away again, so no cached analysis is touched.
void profile(Function &F, StringRef Hook) {
  if (EvisConfig::get().Contract.Legacy || F.isDeclaration() || F.hasAvailableExternallyLinkage() || !mayLoop(F))
    return; // Legacy: the folder is to look as the old plugin left it
  DominatorTree DT(F);
  LoopInfo LI(DT);
  if (LI.empty())
    return;
  const BranchProbabilityInfo BPI(F, LI, /*TLI=*/nullptr, &DT);
  const BlockFrequencyInfo BFI(F, BPI, LI);
  // Doubles: a frequency has up to 64 bits, and nobody needs more than the first few digits of a guess.
  auto Often = [&](const BasicBlock *B) { return double(BFI.getBlockFreq(B).getFrequency()); };
  auto Whole = [](double X, double Most) { return int64_t(std::min(X, Most) + 0.5); };
  const double Entry = std::max(1.0, double(BFI.getEntryFreq().getFrequency()));
  const bool Leaf = none_of(instructions(F), isRealCall), Measured = F.hasProfileData();
  DenseMap<const BasicBlock *, int64_t> Number;
  for (const BasicBlock &B : F)
    Number.insert({&B, int64_t(Number.size())});

  std::string Lines;
  for (const Loop *L : LI.getLoopsInPreorder()) {
    const BasicBlock *H = L->getHeader();
    const double Visits = std::max(1.0, Often(H));
    double Back = 0;
    SmallVector<int64_t, 4> Exits;
    for (const BasicBlock *B : L->blocks())
      for (auto [I, To] : enumerate(successors(B))) {
        const BranchProbability P = BPI.getEdgeProbability(B, unsigned(I));
        const double Taken = Often(B) * double(P.getNumerator()) / double(BranchProbability::getDenominator());
        if (To == H)
          Back += Taken;
        else if (!L->contains(To))
          Exits.push_back(Whole(Taken * 1e6 / Visits, 1e6));
      }
    Json J(256);
    J.object([&] {
      J.attribute("schema", "evis.loop_profile.v1");
      J.attribute("function", F.getName());
      J.attribute("hook", Hook);
      J.attribute("header", Number.lookup(H));
      J.attribute("header_freq_milli", Whole(Often(H) * 1000 / Entry, 9e15));
      J.attribute("backedge_ppm", Whole(Back * 1e6 / Visits, 1e6));
      J.attributeArray("exit_ppms", [&] {
        for (const int64_t X : Exits)
          J.value(X);
      });
      J.attribute("is_leaf", Leaf);
      J.attribute("has_pgo", Measured);
    });
    if (!Lines.empty())
      Lines += '\n';
    Lines += J.text();
  }
  JsonLog::append(config().OutDir + "/loop_profile.evisprof", Lines);
}

} // namespace

PreservedAnalyses EvisContractPass::run(Module &M, ModuleAnalysisManager &MAM) {
  const Config &C = config();
  if (C.ExtractMode == Mode::Off)
    return PreservedAnalyses::all();
  FunctionAnalysisManager &FAM = MAM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
  const bool FullLink = State ? State->FullLink : saysFullLink();
  if (FullLink && !ExtractedModules::enter(M, MAM))
    return PreservedAnalyses::all();
  if (C.ExtractMode == Mode::FastFacts) {
    const FunctionFingerprint FP(M);
    std::string Lines;
    for (Function &F : M)
      facts(F, FAM, FP, Level, FullLink ? HookFullLink : HookOptimizerEarly, Lines);
    if (!Lines.empty())
      JsonLog::append(factsFile(), Lines);
    return PreservedAnalyses::all();
  }

  Sink &S = out();
  std::vector<const Function *> Asked;
  for (const Function &F : M)
    if (!F.isDeclaration() && want(F))
      Asked.push_back(&F);
  if (Asked.empty())
    return PreservedAnalyses::all();
  // Everything that is looked at, callees and what they call included, before the first question.
  AnalysisCacheGuard Keep(M, FAM);
  std::unique_ptr<CallGraphInfo> Ctx;
  // The old plugin was a module pass only with calls, or if `opt` was told so, and had them in both cases. A whole link is looked at for its calls.
  if (S.Calls || FullLink || EvisConfig::get().Contract.Legacy) {
    Ctx = std::make_unique<CallGraphInfo>(M, FAM, Level);
    Ctx->AtOnce = true;
  }
  Regions R(FAM, Level, Ctx.get(), /*Early=*/true);
  const StringRef Hook = FullLink ? HookFullLink : HookOptimizerEarly;
  if (!Ctx) {
    for (const Function *F : Asked) {
      profile(const_cast<Function &>(*F), Hook);
      R.function(const_cast<Function &>(*F), want(*F));
    }
    return PreservedAnalyses::all();
  }
  const SaveAndRestore Place(PlaceInstead, FullLink ? HookFullLink : nullptr);
  const SmallPtrSet<const Function *, 16> Below = C.ExtractMode == Mode::OnDemand ? below(Asked) : SmallPtrSet<const Function *, 16>();
  for (Callee *X : Ctx->Order)
    if (const Want *W = want(*X->Fn); W || Below.contains(X->Fn)) {
      profile(const_cast<Function &>(*X->Fn), Hook);
      R.function(const_cast<Function &>(*X->Fn), W);
    }
  R.settle();
  return PreservedAnalyses::all();
}

PreservedAnalyses EvisContractPass::run(Function &F, FunctionAnalysisManager &FAM) {
  const Config &C = config();
  if (C.ExtractMode == Mode::Off || ExtractedModules::has(*F.getParent()))
    return PreservedAnalyses::all();
  if (!State)
    State = std::make_shared<ContractState>();
  if (C.ExtractMode == Mode::FastFacts) {
    if (!State->Prints || State->PrintsFor != F.getParent()) {
      State->Prints = std::make_unique<FunctionFingerprint>(*F.getParent());
      State->PrintsFor = F.getParent();
    }
    State->Prints->forget(F); // it may have come by before
    std::string Lines;
    facts(F, FAM, *State->Prints, Level, HookVectorizerStart, Lines);
    State->Prints->forget(F);
    if (!Lines.empty())
      JsonLog::append(factsFile(), Lines);
    return PreservedAnalyses::all();
  }

  Sink &S = out();
  const Want *W = want(F);
  if (!S.Calls) {
    if (!W)
      return PreservedAnalyses::all();
    AnalysisCacheGuard Keep(F, FAM);
    profile(F, HookVectorizerStart);
    Regions(FAM, Level, nullptr, /*Early=*/false).function(F, W);
    return PreservedAnalyses::all();
  }
  std::unique_ptr<CallGraphInfo> &Late = State->Late;
  if (!Late || State->LateFor != F.getParent()) {
    if (!W) // nothing is known yet that could get out of date
      return PreservedAnalyses::all();
    Late = std::make_unique<CallGraphInfo>(*F.getParent(), FAM, Level);
    State->LateFor = F.getParent();
    State->Last = nullptr;
  }
  Late->Common.clear();
  // Between two visits only these two functions have been worked on.
  if (State->Last)
    Late->refresh(State->Last);
  Late->refresh(&F);
  State->Last = &F;
  if (!W)
    return PreservedAnalyses::all();
  {
    AnalysisCacheGuard Keep(F, FAM);
    profile(F, HookVectorizerStart);
    Regions(FAM, Level, Late.get(), /*Early=*/false).function(F, W);
  }
  // Backwards, since a function can be there twice.
  for (auto &[H, Bits] : reverse(Late->Touched))
    if (H != &F)
      AnalysisCacheGuard::restore(*H, FAM, Bits);
  Late->Touched.clear();
  return PreservedAnalyses::all();
}

// ---------------------------------------------------------------------------------------------------------------------
// At the end of the pipeline

namespace {

bool vectorial(const Instruction &I) {
  return I.getType()->isVectorTy() || any_of(I.operands(), [](const Use &U) { return U->getType()->isVectorTy(); });
}

// It keeps its own dominator tree and loops, so no cached analysis is touched.
void report(Function &F, OptimizationLevel Level) {
  DominatorTree DT;
  LoopInfo LI;
  const bool Loops = mayLoop(F);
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
      const bool V = vectorial(I);
      ++All.Total;
      All.Vector += V;
      if (const Loop *L = Loops ? LI.getLoopFor(&B) : nullptr) { // the innermost loop only
        ++Per[L].Total;
        Per[L].Vector += V;
      }
    }
  // LLVM marks the vector loop and its scalar remainder alike, so the mark alone means: a remainder, or a loop that was only interleaved.
  // Under EVIS_CONTRACT_OUT (!Legacy), require llvm.loop.isvectorized for "vector" so scalar loops whose body merely uses intra-iteration
  // SLP (e.g. 4-wide matrix rows inside an early-exit loop) stay classified as scalar (tagged slp_scalar=true) instead of blocking Engine A.
  // Legacy PARE_CONTRACT_OUT preserves byte-for-byte parity with the standalone pare_contract golden fixtures.
  const bool Legacy = EvisConfig::get().Contract.Legacy;
  unsigned Scalar = 0, Vectorized = 0, Marked = 0;
  struct LoopKind {
    const Loop *L;
    const char *Kind;
    bool SlpScalar;
  };
  SmallVector<LoopKind, 8> Kinds;
  for (const Loop *L : LI.getLoopsInPreorder()) {
    const bool V = Per[L].Vector != 0, Mark = getBooleanLoopAttribute(L, "llvm.loop.isvectorized");
    if (Legacy) {
      Vectorized += V || Mark;
      Marked += !V && Mark;
      Scalar += !V && !Mark;
      Kinds.push_back({L, V ? "vector" : Mark ? "remainder" : "scalar", false});
    } else {
      const bool LoopVec = V && Mark;
      const bool SlpScalar = V && !Mark;
      Vectorized += Mark;
      Marked += !V && Mark;
      Scalar += !Mark;
      Kinds.push_back({L, LoopVec ? "vector" : Mark ? "remainder" : "scalar", SlpScalar});
    }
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
      for (const LoopKind &K : Kinds)
        J.object([&, L = K.L, Kind = K.Kind, SlpScalar = K.SlpScalar] {
          J.attribute("kind", Kind);
          if (SlpScalar)
            J.attribute("slp_scalar", true);
          if (DebugLoc D = L->getStartLoc())
            J.attribute("source", (D->getFilename() + ":" + Twine(D.getLine())).str());
          J.attribute("depth", int64_t(L->getLoopDepth()));
          J.attribute("insns", int64_t(Per[L].Total));
          J.attribute("vector_insns", int64_t(Per[L].Vector));
        });
    });
  });
  out().line(J.text());
}

} // namespace

PreservedAnalyses EvisPostOptPass::run(Module &M, ModuleAnalysisManager &) {
  const Config &C = config();
  if (C.PostOptReport && (C.ExtractMode == Mode::Full || C.ExtractMode == Mode::OnDemand))
    for (Function &F : M)
      if (!F.isDeclaration() && !F.hasAvailableExternallyLinkage() && want(F))
        report(F, Level);
  return PreservedAnalyses::all();
}

} // namespace evis::contract
