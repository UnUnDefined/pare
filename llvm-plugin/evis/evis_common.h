// evis_common.h - what all engines of libevis.so share. FROZEN (Wave E.0): the four tracks compile against it at the same time.
//
// Defined in:  evis_common.cpp      TargetFeatures, FunctionFingerprint, sha256Hex, canonicalJson, JsonLog, EvisConfig,
//                                   AnalysisCacheGuard, InternalPipelineScope, isFunctionEligible
//              evis_plan.cpp        EvisPlan, PlanLoader
//              evis_loop_utils.cpp  everything from "Linear forms" on
//
// Rules for whoever includes it:
//   * Private types of an engine go into `namespace evis::vec { namespace { ... } }` and so on, never into a namespace at the top with
//     `using namespace evis`. The engines have a Lin, Val, Plan and Slot of their own, and only the inner namespace hides the ones here.
//   * It includes no transform or analysis pass. LoopInfo.h, Dominators.h and the like belong into the .cpp files that use them.
//   * No llvm::cl::opt anywhere in the plugin.
#ifndef EVIS_COMMON_H
#define EVIS_COMMON_H

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/DebugLoc.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/ModuleSlotTracker.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Passes/OptimizationLevel.h"
#include "llvm/Support/JSON.h"
#include "llvm/Transforms/Utils/ValueMapper.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace llvm {
class AAResults;
class DominatorTree;
class GlobalVariable;
class Loop;
class LoopInfo;
class Module;
class ScalarEvolution;
} // namespace llvm

namespace evis {

// ---------------------------------------------------------------------------------------------------------------------
// What the processor can do

enum Feat : uint64_t {
  Feat_None       = 0,
  Feat_64Bit      = 1ull << 0,
  Feat_SSE2       = 1ull << 1,
  Feat_SSSE3      = 1ull << 2,
  Feat_SSE41      = 1ull << 3,
  Feat_SSE42      = 1ull << 4,
  Feat_CRC32      = 1ull << 5,
  Feat_POPCNT     = 1ull << 6,
  Feat_PCLMUL     = 1ull << 7,
  Feat_AVX        = 1ull << 8,
  Feat_AVX2       = 1ull << 9,
  Feat_FMA        = 1ull << 10,
  Feat_BMI        = 1ull << 11,
  Feat_BMI2       = 1ull << 12,
  Feat_ADX        = 1ull << 13,
  Feat_VPCLMULQDQ = 1ull << 14,
  Feat_AVX512F    = 1ull << 15,
  Feat_AVX512VL   = 1ull << 16,
  Feat_AVX512BW   = 1ull << 17,
  Feat_GFNI       = 1ull << 18,
};

// What a function may use, by LLVM's own table and read the way its code generator reads it: first what target-cpu stands for, then
// target-features word by word. The last word counts, and what is taken away takes along what builds on it.
//
// Mask is 0 unless the pointers have 64 bits (x86-64, and not x32): all kernels address memory with 64-bit registers. That is asked of
// the triple. LLVM's feature "64bit" does not answer it, because the processor "x86-64" has it under an i386 triple as well.
// A module without a triple (a test) counts as x86_64-unknown-linux-gnu if target-cpu or target-features are those of an x86.
struct TargetFeatures {
  std::string TripleStr, Cpu, FeaturesAttr;
  uint64_t Mask = 0;                       // one bit per Feat
  std::vector<std::string> Enabled;        // all features by LLVM's names, sorted
  std::string Json;                        // {"triple", "cpu", "features_attribute", "enabled"}, as src/classify.cpp writes it

  bool has(uint64_t RequiredBits) const { return (Mask & RequiredBits) == RequiredBits; }
  bool hasByName(llvm::StringRef Name) const; // "avx512dq" or "+avx512dq": for what has no bit above. False whenever Mask is 0

  // Looked up once for each triple, processor and list of features. Any thread may ask; what comes back lives as long as the process.
  static const TargetFeatures &of(const llvm::Function &F);
};

// ---------------------------------------------------------------------------------------------------------------------
// Hashes and JSON

std::string sha256Hex(llvm::StringRef Data); // 64 lower-case digits

// The text that Python's json.dumps(V, sort_keys=True, separators=(",", ":")) gives for the same value, without the key SkipTopKey of
// the outermost object. So: only ASCII, everything else as \uXXXX in lower case and in surrogate pairs, 0x7f included; keys sorted by code point.
// A number that is not an integer has no such text that both sides agree on. Then the result is empty, and nothing hashes to that.
std::string canonicalJson(const llvm::json::Value &V, llvm::StringRef SkipTopKey = "sha256");

// ---------------------------------------------------------------------------------------------------------------------
// Fingerprints

// Ties a proof to the function it is about. Take all fingerprints of a module before the first function is changed: the text of a
// function contains numbers that a change elsewhere may shift.
//
// All questions are const, because the engines get a const reference. What was asked once is kept, so this is not for several threads.
class FunctionFingerprint {
public:
  // A plan of the old plugins holds a hash that was made in the old way. One object answers in one way only.
  enum class Scheme : uint8_t {
    Evis,      // "evis.fp.v1", for evis.plan.v1
    PareX86,   // own(): `fingerprint` of pare_x86_lower.cpp, which ext and parsers use as well
    PareHints, // transitive(), passing(): `Fingerprints` of pare_hints.cpp, "pare.fingerprint.v1"
  };

private:
  const llvm::Module &M;
  Scheme How;
  mutable llvm::ModuleSlotTracker Slots; // made once per module
  std::string ModuleHeader;              // "evis.fp.v1\n" + triple + "\n" + data layout
  mutable llvm::DenseMap<const void *, std::string> AttrCache;
  mutable llvm::DenseMap<const llvm::GlobalVariable *, std::string> GlobalCache;
  mutable std::map<const llvm::Function *, std::string> OwnCache; // no DenseMap: own() hands out references
  mutable llvm::DenseMap<const llvm::Function *, llvm::SmallVector<const llvm::Function *, 8>> DirectCallees;

public:
  explicit FunctionFingerprint(const llvm::Module &M, Scheme How = Scheme::Evis);
  FunctionFingerprint(const FunctionFingerprint &) = delete;
  FunctionFingerprint &operator=(const FunctionFingerprint &) = delete;

  // Everything about F that is written in F: triple, data layout, instructions, attributes, metadata other than debug info, loop and profile
  // data, and the constants it refers to. "ir_sha256" of stage 2 and 3. The reference is good until forget(F).
  const std::string &own(const llvm::Function &F) const;

  // The same with Level and own() of every function that F can reach by direct calls. "ir_sha256" of stage 1.
  std::string transitive(const llvm::Function &F, llvm::OptimizationLevel Level) const;

  // For a fat LTO link, where functions pass by one at a time. F counts as it is now, and what it calls as it was when it was first looked
  // at. Ask it for every function that passes, with hints or without, or a later caller sees another callee than the planner did.
  std::string passing(const llvm::Function &F, llvm::OptimizationLevel Level) const;

  // F was changed, or is about to be erased. The next own(F) has to number F anew: ModuleSlotTracker does that only if it has seen
  // another function in between.
  void forget(const llvm::Function &F) const;

  // SHA-256 of the printed module. "module_sha256" of stage 0. The old guard plugin has the same one.
  static std::string moduleDigest(const llvm::Module &M);
};

// ---------------------------------------------------------------------------------------------------------------------
// The environment

enum EngineBit : uint32_t {
  Engine_None       = 0,
  Engine_ClangGuard = 1u << 0, // "clang_guard"
  Engine_Hints      = 1u << 1, // "hints"
  Engine_Vec        = 1u << 2, // "vec"
  Engine_Pixel      = 1u << 3, // "pixel"
  Engine_Seq        = 1u << 4, // "seq"
  Engine_Parsers    = 1u << 5, // "parsers"
  Engine_VecPrefix  = 1u << 6, // "vec_prefix"
  Engine_AntiSlp    = 1u << 7, // "anti_slp"
  Engine_Contract   = 1u << 8, // "contract"
  Engine_All        = (1u << 9) - 1,
};

// Everything that is set from outside, read once. An EVIS_* variable that is set wins. The PARE_* variables of the old plugins fill in
// what is not, unless EVIS_LEGACY_ENV=0. Nobody else calls getenv, except src/sink.cpp, see evis_contract.h.
struct EvisConfig {
  std::string Plan;   // EVIS_PLAN=<file>
  std::string Survey; // EVIS_SURVEY=<dir>
  std::string Log;    // EVIS_LOG=<file>, one JSON line per event
  uint32_t SurveyEngines = Engine_All; // EVIS_SURVEY_ENGINES=all or a list. Every word stands for one bit
  uint32_t Engines = Engine_All;       // EVIS_ENGINES=all or a list. Here "vec" includes pixel, and "seq" parsers and vec_prefix

  struct ContractEnv {          // as text. evis::contract::Config::from() reads it
    std::string Mode;           // EVIS_CONTRACT_MODE=off|fast|full|on_demand
    std::string Out;            // EVIS_CONTRACT_OUT=<dir>
    std::string Filter;         // EVIS_CONTRACT_FILTER=<file>
    std::string Flags;          // EVIS_CONTRACT_FLAGS=calls,undef,float,blocks,function,locs,text,acyclic=N,blocks_min=N,hot=PATH
    bool Legacy = false;        // Out is from PARE_CONTRACT_OUT, and Flags are the PARE_CONTRACT_* ones written in this form
  } Contract;

  struct VecPrefixEnv {
    bool On = false;     // EVIS_VEC_PREFIX=1        PARE_VEC=1
    uint64_t Min = 15;   // EVIS_VEC_PREFIX_MIN      PARE_VEC_MIN: fewest turns worth a call, 1 to 2^20
    bool Scalar = false; // EVIS_VEC_PREFIX_SCALAR   PARE_VEC_SCALAR: also loops that LLVM does not vectorize afterwards
    bool OnlyC = false;  // EVIS_VEC_PREFIX_CC=c     PARE_VEC_CC=c: never preserve_most
  } VecPrefix;

  // EVIS_ANTI_SLP=off|plan|auto|64|32,64. "auto" is what B2-T3 measured: tries SLP on a copy, 64-bit products only. A list of widths is the
  // same for those widths. All but "off" obey stage3_anti_slp of the plan as well, and "plan" does nothing else.
  // Not set: Plan if there is an EVIS_PLAN. With the variables of the old plugin instead: Auto if PARE_HINTS_FILE is set and neither
  // PARE_HINTS_RECORD nor PARE_HINTS_PLACEBO=1, and PARE_HINTS_ANTISLP=0 or 1 decides whatever else is set. PARE_HINTS_ANTISLP_WORDS=1
  // adds Width32. Otherwise Off.
  enum class AntiSlpMode : uint8_t { Off, Plan, Auto };
  struct AntiSlpEnv {
    AntiSlpMode Mode = AntiSlpMode::Off;
    bool Width64 = true, Width32 = false;
  } AntiSlp;

  enum class VectorMode : uint8_t { Off, Force, Early };
  struct HintsEnv {            // EVIS_HINTS_FLAGS=        PARE_HINTS_*
    bool Assume = false;       //   assume                 ASSUME=1
    bool Cleanup = true;       //   nocleanup              CLEANUP=0
    bool Versions = true;      //   noversions             VERSIONS=0
    bool Placebo = false;      //   placebo                PLACEBO=1
    VectorMode Vector = VectorMode::Off; // vector=force|early   VECTOR
    std::string Trace;         //   trace=<file>           TRACE. Last in the list, since a path may contain a comma
  } Hints;

  enum class GuardMode : uint8_t { Off, Draft, Plan };
  struct GuardEnv {
    GuardMode Mode = GuardMode::Off; // EVIS_CLANG_GUARD=off|draft|plan
    bool All = false;                // EVIS_CLANG_GUARD_ALL=1     PARE_GUARD_ALL=1
  } ClangGuard;

  std::string KernelsEmit;  // EVIS_KERNELS_EMIT=width:lsb|msb:poly,...     PARE_X86_KERNELS
  bool FaultInject = false; // EVIS_FAULT_INJECT=1     PARE_HINTS_FAULT=1, PARE_VEC_FAULT=1: break the trial run on purpose
  bool LegacyEnv = true;    // EVIS_LEGACY_ENV=0 switches everything below off, and whatever is said about PARE_* above

  struct LegacyPaths {
    std::string Plan, Survey, Log;
  };
  struct LegacyFiles {
    LegacyPaths Hints;     // PARE_HINTS_FILE,      _RECORD, _STATS
    LegacyPaths Lower;     // PARE_X86_PLAN,        _SURVEY, _LOG
    LegacyPaths Ext;       // PARE_X86_EXT_PLAN,    _SURVEY, _LOG
    LegacyPaths Pixel;     // PARE_PIXEL_PLAN,      _SURVEY, _LOG
    LegacyPaths Parsers;   // PARE_PARSERS_PLAN,    _SURVEY, _LOG
    LegacyPaths VecPrefix; // (none)      PARE_VEC_SURVEY,   _LOG
    LegacyPaths Guard;     // PARE_GUARD_PLAN,      _DRAFT,  _LOG
    std::string AntiSlpLog; // PARE_HINTS_ANTISLP_LOG
  } Legacy;

  static const EvisConfig &get(); // of this process
  static EvisConfig read(llvm::function_ref<const char *(const char *)> Env); // of anything that answers like getenv, for tests

  // Whether anything at all is asked for. If not, the plugin adds no pass to a default pipeline.
  bool active() const;
  bool runs(EngineBit E) const { return (Engines & E) != 0; }
  // Whether a survey of this engine is asked for, by either name.
  bool surveys(EngineBit E) const;
  // Where that survey goes. The path of the old variable, if that one asks. Else <EVIS_SURVEY>/<word of the engine>, a folder that this call
  // makes: the old plugins name their files after the module alone, so two engines in one folder would overwrite each other. For
  // Engine_Pixel and Engine_VecPrefix it is a file, <EVIS_SURVEY>/<word>.jsonl, to which lines are appended.
  std::string surveyPath(EngineBit E) const;
  // EVIS_LOG, else the log of the old variable, else nothing.
  std::string logPath(EngineBit E) const;
};

// ---------------------------------------------------------------------------------------------------------------------
// The plan: evis_plan.json, schema evis.plan.v1

// The place in the pipeline that a fingerprint is from. A proof for one is no proof for the other.
inline constexpr const char HookOptimizerEarly[] = "optimizer_early";
inline constexpr const char HookVectorizerStart[] = "vectorizer_start"; // fat LTO only

enum class PlanOrigin : uint8_t { Evis, LegacyLower, LegacyExt, LegacyPixel, LegacyParsers, LegacyHints, LegacyGuard };

// One of "stage2_lowering".
//
// `kind` is one of vec_lanes, vec_copy, vec_pixel, seq_scan, seq_limbs, seq_hex_decode, seq_hex_encode, seq_adler4, seq_crc32c,
// seq_crc32c_step, seq_crc_fold, seq_parser_run, seq_parser_bits, seq_vec_prefix. An entry of an old plan gets the new kind
// (lanes -> vec_lanes, run -> seq_parser_run, scan -> seq_scan, ...) and all its fields in Params under their old names, but `turn` as
// turn_sha256. So an engine reads the same names from both.
struct LoweringEntry {
  std::string Id, Engine, Kind, Function, Region, Hook, IrSha256, Proof, Sha256;
  int64_t Header = -1; // number of the block, in the order of the function
  int64_t Priority = 0;
  llvm::json::Object Params; // whatever the kind needs. A new parameter needs no change of this file
  PlanOrigin Origin = PlanOrigin::Evis;
  std::string Rejected; // why the arbiter took another entry for this loop. Such an entry is only good for the log

  bool has(llvm::StringRef Key) const { return Params.get(Key) != nullptr; }
  std::string paramStr(llvm::StringRef Key, llvm::StringRef Else = "") const {
    return Params.getString(Key).value_or(Else).str();
  }
  int64_t paramInt(llvm::StringRef Key, int64_t Else = 0) const { return Params.getInteger(Key).value_or(Else); }
  // Also 0 and 1, which is how the old plans write it.
  bool paramBool(llvm::StringRef Key, bool Else = false) const {
    if (auto B = Params.getBoolean(Key))
      return *B;
    if (auto N = Params.getInteger(Key))
      return *N != 0;
    return Else;
  }
  // ["15:0", "16:0"], or the same as one string with commas. Numbers become text. Empty if there is nothing.
  std::vector<std::string> paramStrList(llvm::StringRef Key) const {
    std::vector<std::string> R;
    const llvm::json::Value *V = Params.get(Key);
    if (!V)
      return R;
    if (const llvm::json::Array *A = V->getAsArray()) {
      for (const llvm::json::Value &X : *A) {
        if (auto S = X.getAsString())
          R.push_back(S->str());
        else if (auto N = X.getAsInteger())
          R.push_back(std::to_string(*N));
      }
    } else if (auto S = V->getAsString()) {
      llvm::SmallVector<llvm::StringRef, 8> Parts;
      S->split(Parts, ',', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
      for (llvm::StringRef X : Parts)
        R.push_back(X.trim().str());
    }
    return R;
  }
  // The fewest turns that must be left: "min", at least 1.
  int64_t min() const { return std::max<int64_t>(paramInt("min", 1), 1); }
};

// An operation of a test in front of a loop: "guard" of a version, "of" of a table. PlanLoader has checked widths and operands, so that
// each is defined for all inputs whatever the plan says (Manifest::op of pare_hints.cpp).
struct HintOp {
  enum Code { Const, Arg, Outer, Add, Sub, Mul, And, Or, Xor, UMin, UMax, SMin, SMax, Shl, LShr, UDiv, URem, Eq, ULt, ULe, SLt, SLe, ZExt, SExt, Trunc, Not, Ite } What = Const;
  unsigned Width = 0;               // "w"
  uint64_t Value = 0;               // Const: "v", a decimal number in quotes
  int Block = -1, At = -1;          // Outer ("value" in JSON): instruction number At of Block. Arg: argument number At
  llvm::SmallVector<int, 3> Args;   // "a": earlier operations
};

struct HintWay { // one of "ways": never taken in this loop
  int Block = -1, To = -1;
  std::string Tests;
};

// One of the "hints" of a function.
struct HintItem {
  enum KindT : uint8_t { Edge, Bit, Table, Version } Kind = Edge;
  std::string Id, Tests;
  int Block = -1, To = -1;     // Edge: the way from Block to To is never taken
  int At = -1;                 // Bit, Table: instruction number At of Block
  bool Value = false;          // Bit: always has this value
  int Header = -1, Depth = 0;  // "loop": the one the proof is about
  std::vector<HintWay> Ways;   // Version
  std::vector<HintOp> Guard;   // Version: if this is true before the loop starts; the last one is the result. Table: one op, the number that is looked up
  int First = -1;              // Version: this one is tested before the rest is computed. Without it the last one cannot be true
  unsigned Width = 0;          // Table: bits of an entry, "w"
  std::vector<uint64_t> Values; // Table: the entries
  std::vector<std::string> Requires; // {"guard"} for a version, else empty. Anything else refuses the plan
};

// One of "stage1_hints": what is known about one function.
struct HintPlan {
  std::string Id, Module, Function, Hook, IrSha256, Proof, Sha256; // IrSha256 is a FunctionFingerprint::transitive
  int Blocks = 0;
  std::vector<HintItem> Hints;
  PlanOrigin Origin = PlanOrigin::Evis;
};

// One of "stage0_clang_guards".
struct ClangGuardEntry {
  std::string Id; // "<function>#<n>", n counts the innermost loops of the untouched function
  std::string ModuleSha256, Function, DraftSha256, Proof, Sha256;
  int64_t Header = -1; // number of the block of the old loop
  llvm::SmallVector<int64_t, 4> NoAlias; // parameters of the copy
  PlanOrigin Origin = PlanOrigin::Evis;
};

// One of "pixel_kernels": good for every loop whose formula reads the same.
struct PixelKernelEntry {
  std::string Formula, Asm, Proof, Sha256;
  int64_t Min = 16; // turns. Less than 16 refuses the plan
  std::string Name; // not in the file: "evis_pixel_" + the first 16 digits of sha256Hex(Asm)
  PlanOrigin Origin = PlanOrigin::Evis;
};

// One of "stage3_anti_slp": leave LLVM's SLP pass out for a function, whatever a trial on a copy would say.
struct AntiSlpEntry {
  std::string Id, Function, Hook, IrSha256, Mode, Proof, Sha256; // IrSha256 may be empty: any version of the function. Proof: "semantics_preserving"
  int64_t Header = -1;                 // -1: the whole function. SLP can only be left out for a whole function, so this is for the log
  llvm::SmallVector<unsigned, 2> Widths; // {64}, {32, 64}. Mode says the same as a word: suppress_64, suppress_32, suppress_32_64
};

// A plan that was read and checked. It cannot be copied, since the index points into the lists.
class EvisPlan {
public:
  std::string Path, Schema; // "evis.plan.v1"
  int64_t Version = 0;      // 1

  struct DigestSet {
    std::string VecSource, SeqKernels, PlanSha256;
  } Digests;
  struct ArbiterRules {
    std::string Policy; // "exclusive_per_loop"
    std::vector<std::string> TieBreak; // kinds, the first one wins among equal priorities
  } Arbiter;

  std::vector<ClangGuardEntry> Stage0ClangGuards; // "stage0_clang_guards"
  std::vector<HintPlan> Stage1Hints;              // "stage1_hints"
  std::vector<PixelKernelEntry> PixelKernels;     // "pixel_kernels"
  std::vector<LoweringEntry> Stage2Lowering;      // "stage2_lowering"
  std::vector<AntiSlpEntry> Stage3AntiSlp;        // "stage3_anti_slp"

  std::string Error; // why the whole plan is refused. Then all lists are empty

  EvisPlan() = default;
  EvisPlan(EvisPlan &&) = default;
  EvisPlan &operator=(EvisPlan &&) = default;
  EvisPlan(const EvisPlan &) = delete;
  EvisPlan &operator=(const EvisPlan &) = delete;

  bool ok() const { return Error.empty(); }
  bool empty() const {
    return Stage0ClangGuards.empty() && Stage1Hints.empty() && PixelKernels.empty() && Stage2Lowering.empty() && Stage3AntiSlp.empty();
  }

  // The entries for one function at one place. Highest priority first, then by TieBreak. Those that the arbiter rejected come last and say so.
  llvm::SmallVector<const LoweringEntry *, 4> lowering(llvm::StringRef Function, llvm::StringRef Hook) const;
  llvm::SmallVector<const HintPlan *, 1> hints(llvm::StringRef Module, llvm::StringRef Function) const;
  const ClangGuardEntry *guard(llvm::StringRef Id) const;
  const PixelKernelEntry *pixel(llvm::StringRef Formula) const;
  const AntiSlpEntry *antiSlp(llvm::StringRef Function, llvm::StringRef Hook) const;

private:
  friend class PlanLoader;
  llvm::StringMap<std::vector<unsigned>> LoweringOf, HintsOf, AntiSlpOf; // function -> numbers in the lists
  llvm::StringMap<unsigned> GuardOf, PixelOf;                            // id, formula
};

// Reads plans. A plan is believed completely or not at all: whatever is wrong with it, Error says what, one line goes to stderr, and
// nothing is changed.
//
//   1. It is JSON, schema is "evis.plan.v1", version is 1, and every field has the type that the structs above say.
//   2. Every entry has a proof, and sha256Hex(canonicalJson(entry)) is its "sha256".
//   3. plan_sha256 is, in Python,
//          sha256("".join(x + "\n" for x in [vec_source, seq_kernels, *entry_sha256s]))
//      with the entries in the order stage0_clang_guards, stage1_hints, pixel_kernels, stage2_lowering, stage3_anti_slp, and within each as they stand.
//      A stage that is missing counts as empty.
//   4. An entry with the engine "vec", other than vec_pixel, needs vec_source == evisVecSourceKey(). One with the engine "seq", other than
//      seq_vec_prefix, needs seq_kernels == evisSeqKernelDigest().
// Then the arbiter: of several entries for one (function, hook, header) the one with the highest priority stays, ties broken by tie_break.
// Up to four seq_parser_run with the same `loads` count as one.
//
// Plans of the old plugins (EVIS_LEGACY_ENV) are checked by the old rules and digests and land in the same lists, with their Origin.
class PlanLoader {
public:
  // The plan of this process: EVIS_PLAN, or else whatever old plans the environment names. Read once. Empty if there is none.
  static const EvisPlan &get();

  static EvisPlan load(llvm::StringRef Path);
  static EvisPlan parse(llvm::StringRef Text, llvm::StringRef Path = "<memory>");
  static EvisPlan loadLegacy(PlanOrigin Origin, llvm::StringRef Path);
};

// ---------------------------------------------------------------------------------------------------------------------
// The log

class JsonLog {
public:
  // One line in one write() with O_APPEND and O_CLOEXEC, so that lines of several compilers do not mix. The newline is added here. Nothing happens
  // if Path is empty.
  static void append(llvm::StringRef Path, llvm::StringRef Line);
  static void write(llvm::StringRef Path, llvm::json::Object O);

  // What became of an entry, to EvisConfig::logPath(E). Action is "lowered" or "skipped". Why is empty for the first.
  // {"module", "engine", "id", "function", "region", "header", "kind", "action", "why"}
  static void entry(const llvm::Module &M, EngineBit E, const LoweringEntry &X, llvm::StringRef Action, llvm::StringRef Why);
};

// ---------------------------------------------------------------------------------------------------------------------
// One loop

struct LoopSite {
  llvm::Function &F;
  llvm::Loop &L;
  const llvm::DataLayout &DL;
  llvm::DominatorTree &DT;
  llvm::LoopInfo &LI;
  const TargetFeatures &Features;
  llvm::AAResults *AA = nullptr;
  llvm::ScalarEvolution *SE = nullptr;
  const LoweringEntry *Entry = nullptr;
  llvm::SmallVector<llvm::LoadInst *, 4> Loads; // those that "loads" names, in that order. Null where there is none
  std::string Why;                              // the first reason to leave the loop alone

  LoopSite(llvm::Function &F, llvm::Loop &L, llvm::DominatorTree &DT, llvm::LoopInfo &LI,
           const TargetFeatures &Features, llvm::AAResults *AA = nullptr,
           llvm::ScalarEvolution *SE = nullptr, const LoweringEntry *Entry = nullptr,
           llvm::ArrayRef<llvm::LoadInst *> Loads = {})
      : F(F), L(L), DL(F.getDataLayout()), DT(DT), LI(LI), Features(Features),
        AA(AA), SE(SE), Entry(Entry), Loads(Loads.begin(), Loads.end()) {}

  bool fail(const llvm::Twine &Reason) {
    if (Why.empty())
      Why = Reason.str();
    return false;
  }
};
using Site = LoopSite;

// Whether a function may be rewritten at all. Not if it is only declared or available_externally, optnone, naked, noimplicitfloat, built
// with a sanitizer, a coroutine that is not split yet, or one that this plugin has outlined ("evis-outlined").
bool isFunctionEligible(const llvm::Function &F, bool AllowMinSize = false, bool AllowStrictFP = true);

// Whether code can be put in front of this loop: the header is no landing pad, and only br, switch and invoke lead to it.
bool isStandardLoopEntry(const llvm::Loop &L);

// ---------------------------------------------------------------------------------------------------------------------
// Linear forms

unsigned widthOf(llvm::Type *T); // of an integer of up to 128 bits, 64 for a pointer in address space 0, else 0

// C + the sum of symbol * coefficient, modulo 2^width. Pointers count as 64-bit integers.
struct Lin {
  llvm::APInt C;
  llvm::SmallVector<std::pair<llvm::Value *, llvm::APInt>, 4> T;

  explicit Lin(llvm::APInt C) : C(std::move(C)) {}
  static Lin of(llvm::Value *V, unsigned W) {
    Lin R(llvm::APInt(W, 0));
    R.add(V, llvm::APInt(W, 1));
    return R;
  }
  unsigned width() const { return C.getBitWidth(); }
  bool isConst() const { return T.empty(); }
  void add(llvm::Value *V, const llvm::APInt &K) {
    for (auto *It = T.begin(); It != T.end(); ++It)
      if (It->first == V) {
        It->second += K;
        if (It->second.isZero())
          T.erase(It);
        return;
      }
    if (!K.isZero())
      T.push_back({V, K});
  }
  void add(const Lin &O, const llvm::APInt &K) {
    C += O.C * K;
    for (auto &[V, X] : O.T)
      add(V, X * K);
  }
  Lin minus(const Lin &O) const {
    Lin R = *this;
    R.add(O, llvm::APInt::getAllOnes(width()));
    return R;
  }
  Lin trunc(unsigned W) const {
    Lin R(C.trunc(W));
    for (auto &[V, X] : T)
      R.add(V, X.trunc(W));
    return R;
  }
  bool operator==(const Lin &O) const {
    if (width() != O.width())
      return false;
    Lin D = minus(O);
    return D.isConst() && D.C.isZero();
  }
};

struct Exit { // the turn goes another way when P(A, B)
  llvm::CmpInst::Predicate P;
  Lin A, B;
  bool operator==(const Exit &O) const { return P == O.P && A == O.A && B == O.B; }
};

// How much a header phi, or a symbol that an engine made up, changes per turn. In the order in which they were set.
class Steps {
  llvm::SmallVector<std::pair<llvm::Value *, llvm::APInt>, 8> List;

public:
  void set(llvm::Value *V, llvm::APInt By) {
    for (auto &X : List)
      if (X.first == V) {
        X.second = std::move(By);
        return;
      }
    List.push_back({V, std::move(By)});
  }
  const llvm::APInt *find(const llvm::Value *V) const {
    for (auto &X : List)
      if (X.first == V)
        return &X.second;
    return nullptr;
  }
  bool empty() const { return List.empty(); }
  size_t size() const { return List.size(); }
  auto begin() const { return List.begin(); }
  auto end() const { return List.end(); }
};

// How much a form changes per turn. Nothing if it contains something of the loop, or an argument of no function, that is not in S, or
// something in S that is narrower than the form.
std::optional<llvm::APInt> stepOf(const Lin &X, const Steps &S, const llvm::Loop &L);

using Now = llvm::DenseMap<llvm::Value *, llvm::Value *>; // header phi or symbol -> its value where the new code stands

// Forms as code. Every value is frozen first unless it is certain not to be poison: the loop may leave by its first exit before it ever looks
// at the operands of its second one, while a test in front of the loop looks at all of them at once. Where the loop does look, frozen or
// not is the same.
struct LinearEmitter {
  llvm::IRBuilder<> &B;
  const Now &At;
  mutable llvm::DenseMap<llvm::Value *, llvm::Value *> Frozen = llvm::DenseMap<llvm::Value *, llvm::Value *>();

  llvm::Value *value(llvm::Value *V) const;
  llvm::Value *integer(const Lin &X) const;
  llvm::Value *pointer(const Lin &X) const; // only if isAddress(X)
  // As a value of type T, `Turns` turns further on
  llvm::Value *moved(const Lin &X, const llvm::APInt &Step, llvm::Value *Turns, llvm::Type *T) const;
  static bool isAddress(const Lin &X); // 64 bits, and exactly one pointer, once
};

// The number of turns t = 0, 1, ... for which an exit is certain not to be taken, for all inputs and without assuming that nothing wraps around.
struct Bound {
  enum KindT { Never, Invariant, Equal, Down, Up } Kind = Never;
  Exit E;
  llvm::APInt Step; // per turn, positive
  bool Strict = false;

  static std::optional<Bound> of(Exit E, const Steps &S, const llvm::Loop &L);
  // The same with any other rule for how a form moves. The parsers have one that knows the state.
  static std::optional<Bound> of(Exit E, llvm::function_ref<std::optional<llvm::APInt>(const Lin &)> StepOf);

  llvm::Value *emit(const LinearEmitter &M) const; // i64
};

// All exits of a turn together.
struct Counted {
  llvm::SmallVector<Bound, 4> Bounds;
  std::string Why;

  bool add(llvm::ArrayRef<Exit> Exits, const Steps &S, const llvm::Loop &L); // each different one once. False, and Why, if one has no bound
  llvm::Value *emit(const LinearEmitter &M) const; // i64, INT64_MAX without bounds

private:
  llvm::SmallVector<Exit, 4> Seen;
};

// ---------------------------------------------------------------------------------------------------------------------
// Two areas of memory. All are true when it is SAFE. Pointers and i64 are both fine.

// [PtrA, PtrA + SizeA) and [PtrB, PtrB + SizeB) share no byte: B - A >= SizeA and A - B >= SizeB, unsigned. Exact for all inputs, areas that wrap
// around the end of the address space included.
llvm::Value *emitApart(llvm::IRBuilder<> &B, llvm::Value *PtrA, llvm::Value *SizeA, llvm::Value *PtrB, llvm::Value *SizeB);

// Len bytes may be copied from Src to Dst from the first to the last, whole blocks at a time: Dst - Src is 0, or, unsigned, at least Len.
llvm::Value *emitForwardApart(llvm::IRBuilder<> &B, llvm::Value *Dst, llvm::Value *Src, llvm::Value *Len);

// ---------------------------------------------------------------------------------------------------------------------
// Places for new code. The loop itself always stays as it is and does the turns that are left.
//
// Everything here changes the function when it is made, so check first and build then. Afterwards the DominatorTree and the LoopInfo that
// were passed in are out of date.

struct LoopGuard {
  // A test in front of the loop, or of each of its turns, and the way back into it.
  class PreheaderFork {
  public:
    llvm::Loop &L;
    llvm::BasicBlock *Test, *Rest; // new tests go in front of Test's terminator. Rest leads to the turn that comes next
    Now At;                        // header phi -> its value in Test
    llvm::SmallVector<std::pair<llvm::PHINode *, llvm::PHINode *>, 8> Merged; // header phi -> its value from Rest on

    PreheaderFork(llvm::Loop &L, bool EveryTurn);

    // Another block that goes to Rest and has changed nothing. It has to have that branch already or get it afterwards. For tests
    // in several steps.
    void skip(llvm::BasicBlock *From);

    // Test goes to Fast if Ok and else to Rest. End, which has no terminator yet, stands behind `Turns` turns and goes to Rest: phis move by S, those
    // in States have that value. Returns the new values in the order of Merged. Every header phi has to be in one of the two.
    llvm::SmallVector<llvm::Value *, 8>
    close(llvm::Value *Ok, llvm::BasicBlock *Fast, llvm::BasicBlock *End, llvm::Value *Turns, const Steps &S,
          const llvm::DenseMap<llvm::PHINode *, llvm::Value *> &States = llvm::DenseMap<llvm::PHINode *, llvm::Value *>());
  };

  // Copies of the first turns in front of the loop.
  struct Peeled {
    llvm::BasicBlock *First = nullptr;           // the first copy
    llvm::SmallVector<llvm::PHINode *, 8> Phis;  // its phis, in the order of the header
    llvm::BasicBlock *Gate = nullptr;            // behind the last copy: the new preheader
  };
  static bool canPeelLoop(const llvm::Loop &L, std::string &Why);
  static Peeled peelLoop(llvm::Loop &L, unsigned Count, const llvm::DominatorTree &DT, const llvm::LoopInfo &LI);

  // Where the parsers ask their kernels (`Gate` of pare_x86_parsers.cpp as of B2-T5). The first `Peel` turns are copies in a straight
  // line and without a counter, so an input that ends in them costs nothing more than before. Behind them stands the gate, once. Who comes out of it
  // with a long run comes back to it after `Again` more copies; everybody else goes on in the untouched loop.
  // Peel = 0: the gate is asked once, in front of the loop ("gate": "preheader").
  class TurnGate {
  public:
    Peeled Back;           // the copies on the way back to the gate. Back.First is null if Again is 0
    PreheaderFork P;
    llvm::IRBuilder<> B;
    llvm::BasicBlock *No;  // whoever comes here has changed nothing

    TurnGate(llvm::Loop &L, const llvm::DominatorTree &DT, const llvm::LoopInfo &LI, const llvm::DebugLoc &Where, unsigned Peel, unsigned Again);

    llvm::BasicBlock *block(const llvm::Twine &Name); // a new one, in front of No
    // End stands behind K turns that move the phis by Moves, or to States. On to the turn behind them; back to the gate if K >= Long.
    void leave(llvm::BasicBlock *End, llvm::Value *K, int64_t Long, const Steps &Moves,
               const llvm::DenseMap<llvm::PHINode *, llvm::Value *> &States = llvm::DenseMap<llvm::PHINode *, llvm::Value *>());
    // Last of all: the visit begins at Fast, if enough is left (Due).
    void close(llvm::BasicBlock *Fast, llvm::Value *Due);
  };

  // Tells LLVM that a loop is finished: llvm.loop.vectorize.enable=false, llvm.loop.unroll.disable, llvm.loop.align, and "evis.lowered", which
  // isLowered() finds again. AlignBytes = 0 leaves the alignment out.
  static void markLoweredLoop(llvm::Loop &L, bool DisableVectorize = true, bool DisableUnroll = true, unsigned AlignBytes = 64);
  // The same for a loop that is being built and that no LoopInfo knows yet.
  static void markLoweredLatch(llvm::Instruction &Latch, bool DisableVectorize = true, bool DisableUnroll = true, unsigned AlignBytes = 64);
  static bool isLowered(const llvm::Loop &L);
};

// ---------------------------------------------------------------------------------------------------------------------
// Moving a region into a function of its own

inline constexpr const char OutlinedAttr[] = "evis-outlined";

struct OutlineOptions {
  llvm::StringRef Suffix;       // the new function is <caller>.<suffix>
  bool PreserveMost = false;    // on x86-64 other than Windows, and only if no vector or floating-point value is needed behind the call
  bool ColdStub = false;        // Attribute::Cold. Else Cold is taken off, for the caller may have had it
  unsigned AlignBytes = 64;
  bool StripInlineHints = true; // AlwaysInline, InlineHint
};

struct OutlineResult {
  llvm::Function *Fn = nullptr;
  llvm::CallInst *Call = nullptr; // the only one
  bool UsedPreserveMost = false;
  std::string Why; // if Fn is null. Then nothing was changed
};

struct Outliner {
  // Whether a vector or floating-point value that exists before the call is used behind it. preserve_most keeps no xmm register.
  static bool hasLiveVectorOrFP(llvm::Function &Caller, llvm::CallInst *Call);

  // internal, noinline, nounwind, aligned, without personality, "evis-outlined", without Memory and NoReturn. The calling convention is set on both sides,
  // since a difference is undefined behaviour. The region must not unwind. DT is up to date before and after.
  static OutlineResult extractRegion(llvm::Function &Caller, llvm::ArrayRef<llvm::BasicBlock *> Blocks, llvm::DominatorTree &DT, const OutlineOptions &Opt);
};

// ---------------------------------------------------------------------------------------------------------------------
// Trying something on a copy first

// A copy of a function that is thrown away in the end, whatever happened to it. Before anything is erased, the analyses of it are cleared,
// so that no FunctionAnalysisManager is left with a pointer to nothing.
class CloneRehearsal {
  llvm::Function *Clone = nullptr;
  llvm::FunctionAnalysisManager *FAM = nullptr;
  llvm::SmallVector<llvm::Function *, 4> ExtraFns;
  llvm::SmallVector<llvm::GlobalVariable *, 4> ExtraGlobals;

public:
  llvm::ValueToValueMapTy VMap; // from the original to the copy

  explicit CloneRehearsal(llvm::Function &Orig, llvm::FunctionAnalysisManager *FAM = nullptr);
  ~CloneRehearsal();
  CloneRehearsal(const CloneRehearsal &) = delete;
  CloneRehearsal &operator=(const CloneRehearsal &) = delete;

  llvm::Function &fn() { return *Clone; }
  // What the trial made besides, to be erased as well. The copy goes first, then these, the last one first.
  void track(llvm::Function *F) { ExtraFns.push_back(F); }
  void track(llvm::GlobalVariable *G) { ExtraGlobals.push_back(G); }
  // Whether LLVM accepts the copy and every function that is tracked. InjectFault breaks the copy first, to test that this is noticed.
  bool verify(std::string &Why, bool InjectFault = false);
};

// ---------------------------------------------------------------------------------------------------------------------
// Kernels in assembly

// A function in Intel syntax, as module assembly in a COMDAT section of its own, .weak and .hidden, so that every module that needs it can bring a
// copy and the linker keeps one. Local labels (.Lx) become .L<Name>_x. If the module has it already, that one is returned.
//
// The declaration is external, hidden, dso_local, nounwind, willreturn, nocallback, nofree and norecurse. Nothing is said about memory: a caller
// that knows adds setOnlyAccessesArgMemory(). With Nest7thParam the seventh parameter is `nest` (r10), and each call has to say so too.
// The name has to change whenever the text does, for the linker takes any of the copies.
llvm::Function *emitAsmKernelFunction(llvm::Module &M, llvm::StringRef Name, llvm::StringRef IntelAsmBody, llvm::FunctionType *FT,
                                      unsigned AlignLog2 = 6, bool Nest7thParam = false);

// ---------------------------------------------------------------------------------------------------------------------
// Leaving no trace

// Some passes of LLVM behave differently when an analysis happens to be cached. A pass that only reads takes away in the end what was not
// there before: dominator tree, loops, scalar evolution, memory SSA, alias analysis, assumptions, basic AA (`Used` in src/contract_internal.h).
class AnalysisCacheGuard {
  llvm::FunctionAnalysisManager &FAM;
  llvm::SmallVector<std::pair<llvm::Function *, unsigned>, 1> Before;

public:
  AnalysisCacheGuard(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
  AnalysisCacheGuard(llvm::Module &M, llvm::FunctionAnalysisManager &FAM); // all functions with a body
  ~AnalysisCacheGuard();
  AnalysisCacheGuard(const AnalysisCacheGuard &) = delete;
  AnalysisCacheGuard &operator=(const AnalysisCacheGuard &) = delete;

  void watch(llvm::Function &F); // one more, before anything is asked about it. It must not be erased while this lives

  static unsigned cached(llvm::Function &F, llvm::FunctionAnalysisManager &FAM); // one bit each, in the order above
  static void restore(llvm::Function &F, llvm::FunctionAnalysisManager &FAM, unsigned Before);
};

// While one of these lives, the callbacks that evis_plugin.cpp gave to a PassBuilder add nothing. Around every buildFunctionSimplificationPipeline and
// the like that the plugin does for itself. Counted per thread.
class InternalPipelineScope {
public:
  InternalPipelineScope();
  ~InternalPipelineScope();
  InternalPipelineScope(const InternalPipelineScope &) = delete;
  InternalPipelineScope &operator=(const InternalPipelineScope &) = delete;
  static bool active();
};

} // namespace evis

#endif // EVIS_COMMON_H
