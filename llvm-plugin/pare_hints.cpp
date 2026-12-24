// pare_hints.cpp - put facts that Pare proved about compiled code back into the compiler that left them there.
//
// Loaded with `rustc -Zllvm-plugins=libpare_hints.so`. It runs at the place where libpare_contract.so reads a function
// (OptimizerEarly: inlining and simplification are over, the loop vectorizer has not started), so a fact about a block of
// a contract is a fact about the same block here. Under fat LTO that place is VectorizerStart in the pipeline of the link, one
// function at a time. Environment, and without the first two nothing of a manifest is looked for:
//   PARE_HINTS_FILE=<file>    the manifest that tools/pare_opt_hints/planner.py wrote. Applies it
//   PARE_HINTS_RECORD=<dir>   writes the fingerprint and the branches of every function, for the planner. Changes nothing
//   PARE_HINTS_STATS=<file>   appends one JSON line per module: what was applied, what was skipped, and why
//   PARE_HINTS_ASSUME=1       leaves an llvm.assume where a branch was folded
//   PARE_HINTS_CLEANUP=0      does not simplify the changed functions again
//   PARE_HINTS_VERSIONS=0     only the hints without a condition, no second copies of loops
//   PARE_HINTS_PLACEBO=1      simplifies the functions that have hints again and applies none. A control for measurements
//   PARE_HINTS_VECTOR=force   asks LLVM's vectorizer to take every loop that lost its panics, whatever it thinks of the cost
//   PARE_HINTS_VECTOR=early   the same, and runs the vectorizer, LICM and the unroller on those loops at once instead of later
//   PARE_HINTS_TRACE=<file>   one JSON line for every loop that lost its panics and is still there at the end. The name stays on the
//                             loop until then, so a build with a trace is for looking and not for measuring
//   PARE_HINTS_FAULT=1        breaks the IR of the trial run on purpose, to test that nothing gets past it
//   PARE_HINTS_ANTISLP=0      does not keep LLVM from packing 64-bit multiplications, see class Lanes. 1: also while recording and for a placebo
//   PARE_HINTS_ANTISLP_WORDS=1  the same for 32-bit multiplications. Not what this was made for, so only if asked
//   PARE_HINTS_ANTISLP_LOG=<file>  one JSON line for every function with such multiplications side by side: what was tried, what was done
//
// Lanes is no hint of a manifest and needs no proof: it leaves out one optional pass of LLVM for a function and changes no instruction.
//
// The rest of this file proves nothing. It believes the manifest, whose every line went through hacks.gate, and it makes sure that the
// manifest speaks about this very code:
//   1. the SHA-256 in the manifest is the one of the manifest;
//   2. the fingerprint of the function is the recorded one. It covers the text of all its instructions, attributes, metadata
//      other than debug info, the constants it refers to, and the same for every function it can reach by direct calls,
//      since a contract may have taken those in. One changed bit anywhere and the function is left alone;
//   3. the branch is where it should be, tests what it should test, and lies in the loop the proof was about;
//      what holds only under a condition is used in a copy of the loop, behind a test of that very condition. The old loop
//      stays and runs whenever the test fails;
//   4. the edit is done on a copy first and LLVM's verifier has to accept that. Only then the function itself is touched.
// Whatever does not fit is skipped and counted. All facts of a manifest are about the unchanged program, so all functions are
// compared before the first one is changed.

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/ModuleSlotTracker.h"
#include "llvm/IR/PassInstrumentation.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/Verifier.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/KnownBits.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"
#include "llvm/Transforms/Scalar/LICM.h"
#include "llvm/Transforms/Scalar/LoopPassManager.h"
#include "llvm/Transforms/Scalar/LoopRotation.h"
#include "llvm/Transforms/Scalar/LoopUnrollPass.h"
#include "llvm/Transforms/Scalar/SimplifyCFG.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include "llvm/Transforms/Vectorize/LoopVectorize.h"
#include "llvm/Transforms/Vectorize/SLPVectorizer.h"

#include <cstdlib>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <unistd.h>
#include <vector>

using namespace llvm;

namespace {

constexpr const char *ManifestSchema = "pare.opt_hints.v1";

bool flag(const char *Name, bool Default = false) {
  const char *V = std::getenv(Name);
  return V ? StringRef(V) == "1" : Default;
}

StringRef word(const char *Name) {
  const char *V = std::getenv(Name);
  return V ? V : "";
}

constexpr const char *TraceName = "pare.hint";

std::string hex(const std::array<uint8_t, 32> &D) { return toHex(ArrayRef<uint8_t>(D), /*LowerCase=*/true); }

std::string sha256(StringRef S) {
  SHA256 H;
  H.update(S);
  return hex(H.final());
}

void append(const std::string &Path, StringRef Line) { // one write, so that lines of several processes do not mix
  int Fd = ::open(Path.c_str(), O_CREAT | O_APPEND | O_WRONLY | O_CLOEXEC, 0644);
  if (Fd < 0 || ::write(Fd, Line.data(), Line.size()) != ssize_t(Line.size()))
    errs() << "pare_hints: cannot write " << Path << "\n";
  if (Fd >= 0)
    ::close(Fd);
}

// ---------------------------------------------------------------------------------------------
// Fingerprints

class Fingerprints {
  const Module &M;
  ModuleSlotTracker Slots;
  DenseMap<const void *, std::string> Attributes;
  DenseMap<const GlobalVariable *, std::string> Globals;
  DenseMap<const Function *, std::string> Own;
  DenseMap<const Function *, SmallVector<const Function *, 8>> Calls;
  std::string Head;

  // Numbers of metadata and attribute groups depend on the rest of the module. What they stand for is hashed separately.
  static void plain(StringRef S, std::string &Out) {
    bool Quoted = false;
    for (size_t I = 0; I < S.size(); ++I) {
      Out.push_back(S[I]);
      if (S[I] == '"')
        Quoted = !Quoted; // a quote inside of a name or string is printed as \22
      if (!Quoted && (S[I] == '!' || S[I] == '#'))
        while (I + 1 < S.size() && isDigit(S[I + 1]))
          ++I;
    }
  }

  const std::string &attributes(AttributeList L) {
    std::string &S = Attributes[L.getRawPointer()];
    if (S.empty()) {
      S = "attributes";
      for (unsigned I : L.indexes())
        if (L.getAttributes(I).hasAttributes())
          S += "\n" + std::to_string(I) + " " + L.getAttributes(I).getAsString();
    }
    return S;
  }

  void constant(const Constant *C, std::string &Out) {
    std::string S;
    raw_string_ostream T(S);
    C->print(T, Slots);
    plain(S, Out);
  }

  // Nodes that refer to each other are told apart by the order in which they are met.
  void metadata(const Metadata *MD, std::string &Out, DenseMap<const Metadata *, unsigned> &Seen) {
    if (!MD) {
      Out += "null;";
    } else if (auto *S = dyn_cast<MDString>(MD)) {
      Out += "\"" + std::to_string(S->getString().size()) + ":" + S->getString().str() + "\";";
    } else if (auto *C = dyn_cast<ConstantAsMetadata>(MD)) {
      constant(C->getValue(), Out);
      Out += ";";
    } else if (isa<DINode>(MD) || isa<DIExpression>(MD) || isa<DILocation>(MD)) {
      Out += "debug;";
    } else if (auto *N = dyn_cast<MDNode>(MD)) {
      auto [It, New] = Seen.try_emplace(N, Seen.size());
      Out += (N->isDistinct() ? "distinct " : "node ") + std::to_string(It->second);
      if (!New) {
        Out += ";";
        return;
      }
      Out += "{";
      for (const MDOperand &Op : N->operands())
        metadata(Op.get(), Out, Seen);
      Out += "}";
    } else {
      Out += "local;"; // names a value of the function, and the text says which
    }
  }

  const std::string &global(const GlobalVariable &G) {
    if (auto It = Globals.find(&G); It != Globals.end())
      return It->second;
    std::string S = G.getName().str();
    raw_string_ostream OS(S);
    OS << "\n" << G.isConstant() << G.isExternallyInitialized() << G.isThreadLocal() << " linkage " << unsigned(G.getLinkage()) << " align "
       << (G.getAlign() ? G.getAlign()->value() : 0) << " " << *G.getValueType() << "\n";
    if (G.hasInitializer())
      constant(G.getInitializer(), S);
    return Globals[&G] = sha256(S);
  }

  // Everything about F that is written in F.
  const std::string &own(const Function &F) {
    if (auto It = Own.find(&F); It != Own.end())
      return It->second;
    std::string S;
    raw_string_ostream OS(S);
    OS << F.getName() << "\n" << *F.getFunctionType() << " cc " << F.getCallingConv() << " linkage " << unsigned(F.getLinkage()) << " blocks " << F.size() << "\n"
       << attributes(F.getAttributes()) << "\n";
    DenseMap<const Metadata *, unsigned> Seen;
    SmallVector<std::pair<unsigned, MDNode *>, 4> Attached;
    auto Attachments = [&] {
      for (auto &[Kind, N] : Attached)
        if (Kind != LLVMContext::MD_dbg) {
          S += "\n!" + std::to_string(Kind) + " ";
          metadata(N, S, Seen);
        }
      Attached.clear();
    };
    F.getAllMetadata(Attached);
    Attachments();
    SmallPtrSet<const Constant *, 32> Known;
    SmallVector<const Function *, 8> Callees;
    SmallVector<const Constant *, 16> Work;
    auto Refer = [&](const Value *V) {
      if (auto *C = dyn_cast<Constant>(V); C && Known.insert(C).second)
        Work.push_back(C);
    };
    if (!F.isDeclaration())
      Slots.incorporateFunction(F);
    if (F.hasPersonalityFn())
      Refer(F.getPersonalityFn());
    std::string Line;
    for (const BasicBlock &B : F) {
      S += "\nblock";
      for (const Instruction &I : B) {
        Line.clear();
        raw_string_ostream L(Line);
        I.print(L, Slots);
        S += "\n";
        plain(Line, S);
        I.getAllMetadataOtherThanDebugLoc(Attached);
        Attachments();
        if (auto *C = dyn_cast<CallBase>(&I))
          S += "\n" + attributes(C->getAttributes());
        for (const Use &U : I.operands()) {
          if (auto *MV = dyn_cast<MetadataAsValue>(U.get()))
            metadata(MV->getMetadata(), S, Seen);
          else
            Refer(U.get());
        }
      }
    }
    while (!Work.empty()) {
      const Constant *C = Work.pop_back_val();
      if (auto *G = dyn_cast<GlobalVariable>(C)) {
        S += "\n@" + global(*G);
      } else if (auto *Fn = dyn_cast<Function>(C)) {
        if (Fn != &F)
          Callees.push_back(Fn);
      } else if (auto *A = dyn_cast<GlobalAlias>(C)) {
        S += "\nalias " + A->getName().str();
        Refer(A->getAliasee());
      } else {
        for (const Use &U : C->operands())
          Refer(U.get());
      }
    }
    Calls[&F] = std::move(Callees);
    return Own[&F] = sha256(S);
  }

public:
  Fingerprints(const Module &M, OptimizationLevel Level) : M(M), Slots(&M, /*ShouldInitializeAllMetadata=*/false) {
    Head = "pare.fingerprint.v1\n" + M.getTargetTriple().str() + "\n" + M.getDataLayoutStr() + "\nO" + std::to_string(int(Level));
  }

  std::string of(const Function &F) {
    std::map<std::string, std::string> Below; // sorted, so that the order of the module does not matter
    SmallPtrSet<const Function *, 32> Seen{&F};
    SmallVector<const Function *, 16> Work{&F};
    std::string S = Head + own(F);
    while (!Work.empty()) {
      const Function *G = Work.pop_back_val();
      if (G != &F)
        Below[G->getName().str()] = own(*G);
      own(*G);
      for (const Function *H : Calls[G])
        if (Seen.insert(H).second)
          Work.push_back(H);
    }
    for (auto &[Name, D] : Below)
      S += "\n" + Name + " " + D;
    return sha256(S);
  }

  // Under fat LTO functions pass by one at a time. F counts as it is now, and what it calls as it was when it was first looked at.
  // Every function is looked at before a manifest changes it, with a manifest or without, so both builds see the same.
  std::string passing(const Function &F) {
    std::optional<std::pair<std::string, SmallVector<const Function *, 8>>> First;
    if (auto It = Own.find(&F); It != Own.end()) {
      First.emplace(It->second, Calls[&F]);
      Own.erase(It);
    }
    for (const Function &G : M) // the tracker numbers the values of F anew only if it saw another function in between
      if (&G != &F && !G.isDeclaration()) {
        Slots.incorporateFunction(G);
        break;
      }
    std::string S = of(F);
    if (First) {
      Own[&F] = std::move(First->first);
      Calls[&F] = std::move(First->second);
    }
    return S;
  }
};

// What a branch or a value tests, in one word or three. Not a proof of anything, but a wrong place seldom reads the same.
std::string describe(const Value *V) {
  std::string S;
  raw_string_ostream OS(S);
  if (auto *C = dyn_cast<ICmpInst>(V))
    OS << "icmp " << ICmpInst::getPredicateName(C->getPredicate()) << " " << *C->getOperand(0)->getType();
  else if (auto *I = dyn_cast<Instruction>(V))
    OS << I->getOpcodeName() << " " << *I->getType();
  else
    OS << (isa<Constant>(V) ? "constant " : "argument ") << *V->getType();
  return S;
}

// ---------------------------------------------------------------------------------------------
// Recording

bool ours(const Function &F) { return !F.isDeclaration() && !F.hasAvailableExternallyLinkage(); }

void record(Function &F, FunctionAnalysisManager &AM, const std::string &Print, std::string &S) {
  const Module &M = *F.getParent();
  {
    DenseMap<const BasicBlock *, int> Id;
    for (const BasicBlock &B : F)
      Id[&B] = int(Id.size());
    bool Had = AM.getCachedResult<LoopAnalysis>(F), HadTree = AM.getCachedResult<DominatorTreeAnalysis>(F);
    LoopInfo &LI = AM.getResult<LoopAnalysis>(F); // the order of its blocks is the order of a contract's instructions
    raw_string_ostream OS(S);
    json::OStream J(OS);
    J.object([&] {
      J.attribute("schema", "pare.hint_record.v1");
      J.attribute("module", json::fixUTF8(M.getModuleIdentifier()));
      J.attribute("function", json::fixUTF8(F.getName()));
      J.attribute("fingerprint", Print);
      J.attribute("args", int64_t(F.arg_size()));
      J.attributeArray("blocks", [&] { // opcodes, the loop around, what the branch tests, where it goes
        for (const BasicBlock &B : F)
          J.object([&] {
            J.attributeArray("ops", [&] {
              for (const Instruction &I : B)
                J.value(I.getOpcodeName());
            });
            const Loop *L = LI.getLoopFor(&B);
            J.attribute("loop", L ? Id.lookup(L->getHeader()) : -1);
            const Instruction *T = B.getTerminator();
            if (auto *Br = dyn_cast<CondBrInst>(T))
              J.attribute("tests", describe(Br->getCondition()));
            else if (auto *Sw = dyn_cast<SwitchInst>(T))
              J.attribute("tests", "switch " + describe(Sw->getCondition()));
            J.attributeArray("to", [&] {
              for (const BasicBlock *X : successors(&B))
                J.value(Id.lookup(X));
            });
            J.attributeArray("bits", [&] { // conditions computed here: position, description
              int At = 0;
              for (const Instruction &I : B) {
                if (I.getType()->isIntegerTy(1) && !I.isTerminator())
                  J.array([&] {
                    J.value(At);
                    J.value(describe(&I));
                  });
                ++At;
              }
            });
          });
      });
      J.attributeArray("loops", [&] {
        for (const Loop *L : LI.getLoopsInPreorder())
          J.object([&] {
            J.attribute("header", Id.lookup(L->getHeader()));
            J.attribute("depth", int64_t(L->getLoopDepth()));
            J.attributeArray("blocks", [&] {
              for (const BasicBlock *B : L->blocks())
                J.value(Id.lookup(B));
            });
          });
      });
    });
    OS << "\n";
    if (!Had || !HadTree) { // some passes behave differently when an analysis happens to be there
      PreservedAnalyses PA = PreservedAnalyses::all();
      if (!Had)
        PA.abandon<LoopAnalysis>();
      if (!HadTree)
        PA.abandon<DominatorTreeAnalysis>();
      AM.invalidate(F, PA);
    }
  }
}

std::string recordFile(const std::string &Dir) {
  timespec T;
  clock_gettime(CLOCK_REALTIME, &T);
  return Dir + "/record-" + std::to_string(::getpid()) + "-" + std::to_string(uint64_t(T.tv_sec) * 1000000000u + uint64_t(T.tv_nsec)) + ".jsonl";
}

// ---------------------------------------------------------------------------------------------
// The manifest

struct Op { // of a test in front of a loop
  enum Code { Const, Arg, Outer, Add, Sub, Mul, And, Or, Xor, UMin, UMax, SMin, SMax, Shl, LShr, UDiv, URem, Eq, ULt, ULe, SLt, SLe, ZExt, SExt, Trunc, Not, Ite } What;
  unsigned Width;
  uint64_t Value = 0;     // Const
  int Block = -1, At = -1; // Outer: instruction number At of Block. Arg: argument number At
  SmallVector<int, 3> A;  // earlier operations
};

struct Way {
  int Block, To;
  std::string Tests;
};

struct Hint {
  enum { Edge, Bit, Table, Version } Kind;
  std::string Id, Tests;
  int Block, To = -1;  // Edge: the way from Block to To is never taken
  int At = -1;         // Bit, Table: instruction number At of Block
  bool Value = false;  //      always has this value
  int Header = -1, Depth = 0; // of the loop the proof is about
  std::vector<Way> Ways; // Version: never taken in this loop
  std::vector<Op> Guard; //          if this is true before it starts. The last one is the result
  int First = -1;        //          this one is tested before the rest is computed. Without it the last one cannot be true
  unsigned Width = 0;           // Table: bits of an entry
  std::vector<uint64_t> Values; //        the entries, one for each value of the number
};                              //        which is the only thing in Guard

struct Plan {
  std::string Module, Name, Print;
  int Blocks = 0;
  std::vector<Hint> Hints;
};

struct Manifest {
  std::vector<Plan> Plans;
  std::string Sum, Error;

  explicit Manifest(const std::string &Path) {
    auto File = MemoryBuffer::getFile(Path, /*IsText=*/false, /*RequiresNullTerminator=*/false);
    if (!File) {
      Error = "cannot read it";
      return;
    }
    std::string Text = (*File)->getBuffer().str();
    auto V = json::parse(Text);
    if (!V) {
      Error = "not JSON: " + toString(V.takeError());
      return;
    }
    const json::Object *O = V->getAsObject();
    if (!O || O->getString("schema").value_or("") != ManifestSchema) {
      Error = "unknown schema";
      return;
    }
    Sum = O->getString("sha256").value_or("").str();
    // The sum is that of the file with 64 zeros in its place.
    size_t At = Text.find(Sum);
    if (Sum.size() != 64 || At == std::string::npos) {
      Error = "no checksum";
      return;
    }
    Text.replace(At, 64, std::string(64, '0'));
    if (sha256(Text) != Sum) {
      Error = "the checksum is wrong";
      return;
    }
    const json::Array *Fs = O->getArray("functions");
    if (!Fs || !all_of(*Fs, [&](const json::Value &F) { return plan(F.getAsObject()); })) {
      Plans.clear();
      Error = "malformed entry";
    }
  }

private:
  static bool table(const json::Object &H, int64_t Blocks, Hint &Y) {
    auto At = H.getInteger("at"), Width = H.getInteger("w");
    const json::Object *Of = H.getObject("of");
    const json::Array *Values = H.getArray("values");
    if (!At || *At < 0 || *At > INT32_MAX || !Width || *Width < 1 || *Width > 64 || !Of || !op(*Of, Blocks, Y.Guard) || !Values)
      return false;
    const Op &Number = Y.Guard[0];
    if ((Number.What != Op::Arg && Number.What != Op::Outer) || Number.Width > 8 || Values->size() != size_t(1) << Number.Width)
      return false;
    Y.At = int(*At);
    Y.Width = unsigned(*Width);
    for (const json::Value &V : *Values) {
      uint64_t N;
      auto S = V.getAsString();
      if (!S || S->getAsInteger(10, N) || (Y.Width < 64 && N >> Y.Width))
        return false;
      Y.Values.push_back(N);
    }
    return true;
  }

  static bool version(const json::Object &H, int64_t Blocks, Hint &Y) {
    const json::Array *Ways = H.getArray("ways"), *Ops = H.getArray("guard");
    if (!Ways || Ways->empty() || !Ops || Ops->empty() || Ops->size() > 200)
      return false;
    std::set<std::pair<int64_t, int64_t>> Twice; // a way can be closed once
    for (const json::Value &X : *Ways) {
      const json::Object *W = X.getAsObject();
      auto From = W ? W->getInteger("block") : std::nullopt, To = W ? W->getInteger("to") : std::nullopt;
      auto Tests = W ? W->getString("tests") : std::nullopt;
      if (!From || !To || !Tests || *From < 0 || *From >= Blocks || *To < 0 || *To >= Blocks || !Twice.insert({*From, *To}).second)
        return false;
      Y.Ways.push_back({int(*From), int(*To), Tests->str()});
    }
    for (const json::Value &X : *Ops)
      if (!X.getAsObject() || !op(*X.getAsObject(), Blocks, Y.Guard))
        return false;
    if (const json::Value *F = H.get("first")) { // whatever it says, a test that fails early leads to the old loop, and that one is always right
      auto N = F->getAsInteger();
      if (!N || *N < 0 || *N >= int64_t(Y.Guard.size()) || Y.Guard[size_t(*N)].Width != 1)
        return false;
      Y.First = int(*N);
    }
    return Y.Guard.back().Width == 1;
  }

  // Every operation gets operands of the right width and is defined for all of them, whatever the manifest says.
  static bool op(const json::Object &O, int64_t Blocks, std::vector<Op> &Before) {
    static const std::map<StringRef, std::pair<Op::Code, unsigned>> Known{
        {"const", {Op::Const, 0}}, {"arg", {Op::Arg, 0}}, {"value", {Op::Outer, 0}}, {"add", {Op::Add, 2}}, {"sub", {Op::Sub, 2}}, {"mul", {Op::Mul, 2}},
        {"and", {Op::And, 2}}, {"or", {Op::Or, 2}}, {"xor", {Op::Xor, 2}}, {"umin", {Op::UMin, 2}}, {"umax", {Op::UMax, 2}}, {"smin", {Op::SMin, 2}},
        {"smax", {Op::SMax, 2}}, {"shl", {Op::Shl, 2}}, {"lshr", {Op::LShr, 2}}, {"udiv", {Op::UDiv, 2}}, {"urem", {Op::URem, 2}}, {"eq", {Op::Eq, 2}},
        {"ult", {Op::ULt, 2}}, {"ule", {Op::ULe, 2}}, {"slt", {Op::SLt, 2}}, {"sle", {Op::SLe, 2}}, {"zext", {Op::ZExt, 1}}, {"sext", {Op::SExt, 1}},
        {"trunc", {Op::Trunc, 1}}, {"not", {Op::Not, 1}}, {"ite", {Op::Ite, 3}}};
    auto What = O.getString("op");
    auto Width = O.getInteger("w");
    auto It = What ? Known.find(*What) : Known.end();
    if (It == Known.end() || !Width || *Width < 1 || *Width > 64)
      return false;
    Op X{It->second.first, unsigned(*Width), 0, -1, -1, {}};
    if (X.What == Op::Const) {
      auto V = O.getString("v");
      if (!V || V->getAsInteger(10, X.Value) || (X.Width < 64 && X.Value >> X.Width))
        return false;
    } else if (X.What == Op::Arg || X.What == Op::Outer) {
      auto At = O.getInteger("at"), Block = O.getInteger("block");
      if (!At || *At < 0 || *At > INT32_MAX || (X.What == Op::Outer && (!Block || *Block < 0 || *Block >= Blocks)))
        return false;
      X.At = int(*At);
      X.Block = X.What == Op::Outer ? int(*Block) : -1;
    } else {
      const json::Array *A = O.getArray("a");
      if (!A || A->size() != It->second.second)
        return false;
      for (const json::Value &V : *A) {
        auto N = V.getAsInteger();
        if (!N || *N < 0 || *N >= int64_t(Before.size()))
          return false;
        X.A.push_back(int(*N));
      }
      auto W = [&](int I) { return Before[size_t(X.A[size_t(I)])].Width; };
      const Op &Last = Before[size_t(X.A.back())];
      if (X.What == Op::ZExt || X.What == Op::SExt ? W(0) >= X.Width : X.What == Op::Trunc ? W(0) <= X.Width : false)
        return false;
      if (X.What >= Op::Add && X.What <= Op::URem && (W(0) != X.Width || W(1) != X.Width))
        return false;
      if (X.What >= Op::Eq && X.What <= Op::SLe && (X.Width != 1 || W(0) != W(1)))
        return false;
      if ((X.What == Op::Not && W(0) != X.Width) || (X.What == Op::Ite && (W(0) != 1 || W(1) != X.Width || W(2) != X.Width)))
        return false;
      if ((X.What == Op::Shl || X.What == Op::LShr) && (Last.What != Op::Const || Last.Value >= X.Width))
        return false;
      if ((X.What == Op::UDiv || X.What == Op::URem) && (Last.What != Op::Const || !Last.Value))
        return false;
    }
    Before.push_back(std::move(X));
    return true;
  }

  bool plan(const json::Object *F) {
    if (!F)
      return false;
    Plan P;
    auto M = F->getString("module"), N = F->getString("function"), D = F->getString("fingerprint");
    auto B = F->getInteger("blocks");
    const json::Array *Hs = F->getArray("hints");
    if (!M || !N || !D || D->size() != 64 || !B || *B <= 0 || *B > INT32_MAX || !Hs)
      return false;
    P.Module = M->str();
    P.Name = N->str();
    P.Print = D->str();
    P.Blocks = int(*B);
    std::set<std::pair<int64_t, int64_t>> Twice;
    for (const json::Value &X : *Hs) {
      const json::Object *H = X.getAsObject();
      if (!H)
        return false;
      auto Id = H->getString("id"), Kind = H->getString("kind"), Tests = H->getString("tests");
      auto Block = H->getInteger("block");
      const json::Array *Needs = H->getArray("requires");
      if (!Id || !Kind || !Tests || !Block || *Block < 0 || *Block >= *B || !Needs)
        return false;
      // A fact that holds only under a condition is good for one thing, a copy of a loop behind a test of that condition.
      if (*Kind == "version" ? Needs->size() != 1 || (*Needs)[0].getAsString().value_or("") != "guard" : !Needs->empty())
        return false;
      Hint Y{*Kind == "edge" ? Hint::Edge : *Kind == "bit" ? Hint::Bit : *Kind == "table" ? Hint::Table : Hint::Version, Id->str(), Tests->str(), int(*Block), -1, -1, false, -1, 0, {}, {}, -1, 0, {}};
      if (*Kind == "edge") {
        auto To = H->getInteger("to");
        if (!To || *To < 0 || *To >= *B || !Twice.insert({*Block, *To}).second)
          return false;
        Y.To = int(*To);
      } else if (*Kind == "bit") {
        auto At = H->getInteger("at");
        auto Value = H->getBoolean("value");
        if (!At || *At < 0 || *At > INT32_MAX || !Value)
          return false;
        Y.At = int(*At);
        Y.Value = *Value;
      } else if (*Kind == "table") {
        if (!table(*H, *B, Y))
          return false;
      } else if (*Kind != "version" || !H->getObject("loop") || !version(*H, *B, Y)) {
        return false;
      }
      if (const json::Object *L = H->getObject("loop")) {
        auto Header = L->getInteger("header"), Depth = L->getInteger("depth");
        if (!Header || *Header < 0 || *Header >= *B || !Depth || *Depth < 1 || *Depth > INT32_MAX)
          return false;
        Y.Header = int(*Header);
        Y.Depth = int(*Depth);
      }
      P.Hints.push_back(std::move(Y));
    }
    Plans.push_back(std::move(P));
    return true;
  }
};

const Manifest &manifest(const std::string &Path) {
  static const Manifest M(Path);
  static std::once_flag Said;
  if (!M.Error.empty())
    std::call_once(Said, [&] { errs() << "pare_hints: " << Path << " is refused, no hint is applied: " << M.Error << "\n"; });
  return M;
}

// ---------------------------------------------------------------------------------------------
// Applying

struct Size {
  uint64_t Blocks = 0, Instructions = 0, Branches = 0, Panics = 0;
  void add(const Function &F, int Sign) {
    for (const BasicBlock &B : F) {
      Blocks += Sign;
      for (const Instruction &I : B) {
        Instructions += Sign;
        Branches += (isa<CondBrInst>(I) || isa<SwitchInst>(I)) ? Sign : 0;
        if (auto *C = dyn_cast<CallBase>(&I))
          Panics += C->doesNotReturn() ? Sign : 0;
      }
    }
  }
};

struct Job {
  Function *F;
  const Plan *P;
  std::vector<const Hint *> Use;
};

class Applier {
  Module &M;
  bool Assume = flag("PARE_HINTS_ASSUME"), Fault = flag("PARE_HINTS_FAULT"), Versions = flag("PARE_HINTS_VERSIONS", true), Trace = std::getenv("PARE_HINTS_TRACE");
  StringRef Vector = word("PARE_HINTS_VECTOR");
  std::vector<std::pair<std::string, std::string>> Log; // hint, what became of it
  std::vector<GlobalVariable *> Made;                   // tables

public:
  explicit Applier(Module &M) : M(M) {}
  unsigned Applied = 0, Rejected = 0;
  std::map<std::string, unsigned> Skipped;

  void skip(const Hint &H, const char *Why) {
    ++Skipped[Why];
    Log.push_back({H.Id, Why});
  }
  void skip(const Plan &P, const char *Why) {
    for (const Hint &H : P.Hints)
      skip(H, Why);
  }
  void done(const Job &J, const std::map<const Hint *, const char *> &Left) {
    for (const Hint *H : J.Use) {
      if (auto It = Left.find(H); It != Left.end()) {
        skip(*H, It->second);
        continue;
      }
      ++Applied;
      Log.push_back({H->Id, "applied"});
    }
  }

  // Keeps the hints that fit the function. Looks only.
  void select(Job &J) {
    Function &F = *J.F;
    std::vector<BasicBlock *> At;
    for (BasicBlock &B : F)
      At.push_back(&B);
    DominatorTree DT(F);
    LoopInfo LI(DT);
    std::map<int, SmallPtrSet<const BasicBlock *, 4>> Closed; // block -> ways out of it that are never taken
    for (const Hint &H : J.P->Hints)
      if (H.Kind == Hint::Edge)
        Closed[H.Block].insert(At[size_t(H.To)]);
    for (const Hint &H : J.P->Hints)
      if (const char *Why = H.Kind == Hint::Version && !Versions ? "not asked for" : misfit(H, At, DT, LI, Closed))
        skip(H, Why);
      else
        J.Use.push_back(&H);
  }

  static const char *misfit(const Hint &H, ArrayRef<BasicBlock *> At, const DominatorTree &DT, const LoopInfo &LI, const std::map<int, SmallPtrSet<const BasicBlock *, 4>> &Closed) {
    BasicBlock *B = At[size_t(H.Block)];
    if (H.Header >= 0) {
      const Loop *L = LI.getLoopFor(At[size_t(H.Header)]);
      if (!L || L->getHeader() != At[size_t(H.Header)] || int(L->getLoopDepth()) != H.Depth || !L->contains(B))
        return "not the loop of the proof";
    }
    if (H.Kind == Hint::Table) {
      auto *I = dyn_cast_or_null<PHINode>(instruction(B, H.At));
      Value *Of = outer(*B->getParent(), At, H.Guard[0]);
      if (!I || !I->getType()->isIntegerTy(H.Width) || describe(I) != H.Tests)
        return "no such value";
      auto *N = dyn_cast_or_null<Instruction>(Of);
      if (!Of || !Of->getType()->isIntegerTy(H.Guard[0].Width) || (N && (N == I || !DT.dominates(N, &*B->getFirstInsertionPt()))))
        return "the number is not there yet";
      return nullptr;
    }
    if (H.Kind == Hint::Bit) {
      Instruction *I = instruction(B, H.At);
      if (!I || !I->getType()->isIntegerTy(1) || I->isTerminator())
        return "no such condition";
      return describe(I) == H.Tests ? nullptr : "the condition is another one";
    }
    if (H.Kind == Hint::Version) {
      const Loop *L = LI.getLoopFor(At[size_t(H.Header)]);
      if ("loop of " + std::to_string(L->getNumBlocks()) != H.Tests || H.Block != H.Header || !L->isInnermost())
        return "not the loop of the proof";
      std::map<int, SmallPtrSet<const BasicBlock *, 4>> Here;
      for (const Way &W : H.Ways) {
        if (auto It = Closed.find(W.Block); It != Closed.end())
          Here[W.Block] = It->second;
        Here[W.Block].insert(At[size_t(W.To)]);
      }
      for (const Way &W : H.Ways) {
        if (!L->contains(At[size_t(W.Block)]) || L->contains(At[size_t(W.To)]))
          return "the branch does not leave the loop";
        if (const char *Why = blocked(At[size_t(W.Block)], At[size_t(W.To)], W.Tests, Here[W.Block]))
          return Why;
      }
      for (const Op &X : H.Guard)
        if (X.What == Op::Arg || X.What == Op::Outer) {
          Value *V = outer(*B->getParent(), At, X);
          if (!V || !V->getType()->isIntegerTy(X.Width))
            return "no such value in front of the loop";
        }
      return nullptr;
    }
    return blocked(B, At[size_t(H.To)], H.Tests, Closed.at(H.Block));
  }

  static Value *outer(Function &F, ArrayRef<BasicBlock *> At, const Op &X) {
    if (X.What == Op::Arg)
      return size_t(X.At) < F.arg_size() ? F.getArg(unsigned(X.At)) : nullptr;
    return instruction(At[size_t(X.Block)], X.At);
  }

  // Why the way from B to To cannot be closed, or null.
  static const char *blocked(BasicBlock *B, BasicBlock *To, StringRef Tests, const SmallPtrSet<const BasicBlock *, 4> &Never) {
    if (all_of(successors(B), [&](const BasicBlock *S) { return Never.contains(S); }))
      return "every way out would be closed"; // then the block is dead itself. Another hint may say so, this one does not
    Instruction *T = B->getTerminator();
    if (auto *Br = dyn_cast<CondBrInst>(T)) {
      if ((Br->getSuccessor(0) == To) == (Br->getSuccessor(1) == To))
        return "the branch does not go there";
      return describe(Br->getCondition()) == Tests ? nullptr : "the branch tests something else";
    }
    if (auto *Sw = dyn_cast<SwitchInst>(T)) {
      if (!is_contained(successors(Sw), To))
        return "the branch does not go there";
      return "switch " + describe(Sw->getCondition()) == Tests ? nullptr : "the branch tests something else";
    }
    return "no branch";
  }

  static Instruction *instruction(BasicBlock *B, int N) {
    for (Instruction &I : *B)
      if (!N--)
        return &I;
    return nullptr;
  }

  struct Copy { // a version of a loop to be made. Handles, since hints without a condition go first and may take things away
    const Hint *H;
    WeakTrackingVH Header;
    std::vector<std::pair<WeakTrackingVH, SmallVector<unsigned, 2>>> Cuts; // block, which of its ways
    std::vector<WeakTrackingVH> Values;                                    // for the leaves of the guard, in order
  };

  // Does it, on the function or on a copy of it. Places are found before anything moves. Returns what came to nothing, and why.
  std::map<const Hint *, const char *> edit(Function &F, const Job &J) {
    std::vector<BasicBlock *> At;
    for (BasicBlock &B : F)
      At.push_back(&B);
    std::vector<std::pair<Instruction *, const Hint *>> Bits;
    std::vector<Copy> Copies;
    std::vector<std::tuple<Instruction *, Value *, const Hint *>> Entries; // a value, and the number it depends on
    for (const Hint *H : J.Use)
      if (H->Kind == Hint::Table)
        Entries.push_back({instruction(At[size_t(H->Block)], H->At), outer(F, At, H->Guard[0]), H});
    for (const Hint *H : J.Use) {
      if (H->Kind == Hint::Bit)
        Bits.push_back({instruction(At[size_t(H->Block)], H->At), H});
      if (H->Kind != Hint::Version)
        continue;
      Copy C{H, WeakTrackingVH(At[size_t(H->Header)]), {}, {}};
      for (const Way &W : H->Ways)
        C.Cuts.push_back({WeakTrackingVH(At[size_t(W.Block)]), ways(At[size_t(W.Block)], At[size_t(W.To)])});
      for (const Op &X : H->Guard)
        if (X.What == Op::Arg || X.What == Op::Outer)
          C.Values.push_back(WeakTrackingVH(outer(F, At, X)));
      Copies.push_back(std::move(C));
    }
    SmallVector<WeakTrackingVH, 8> Dead; // deleted at the end: the condition of a closed branch may have a hint of its own
    for (const Hint *H : J.Use)
      if (H->Kind == Hint::Edge)
        close(At[size_t(H->Block)], ways(At[size_t(H->Block)], At[size_t(H->To)]), Dead);
    for (auto &[I, Of, H] : Entries) {
      I->replaceAllUsesWith(entry(*H, I->getParent(), Of));
      Dead.push_back(I);
    }
    for (auto &[I, H] : Bits) {
      SmallPtrSet<const User *, 2> Keep;
      if (Assume) {
        IRBuilder<> B(I->getParent(), isa<PHINode>(I) ? I->getParent()->getFirstInsertionPt() : std::next(I->getIterator()));
        Value *Fact = I;
        if (!H->Value)
          Keep.insert(cast<User>(Fact = B.CreateNot(I)));
        CallInst *A = B.CreateAssumption(Fact);
        if (H->Value)
          Keep.insert(A);
      }
      I->replaceUsesWithIf(ConstantInt::getBool(F.getContext(), H->Value), [&](const Use &U) { return !Keep.contains(U.getUser()); });
      Dead.push_back(I);
    }
    std::map<const Hint *, const char *> Left;
    auto Sweep = [&] {
      for (WeakTrackingVH &V : Dead)
        if (auto *I = dyn_cast_or_null<Instruction>(V))
          RecursivelyDeleteTriviallyDeadInstructions(I);
      Dead.clear();
      removeUnreachableBlocks(F);
    };
    Sweep();
    for (Copy &C : Copies) {
      if (const char *Why = version(F, C, Dead))
        Left[C.H] = Why;
      Sweep();
    }
    return Left;
  }

  // The entry of a table, at the start of block B. A small table is a constant that is shifted.
  Value *entry(const Hint &H, BasicBlock *Where, Value *Of) {
    IRBuilder<> B(Where, Where->getFirstInsertionPt());
    const size_t Bits = H.Values.size() * H.Width;
    Type *T = B.getIntNTy(H.Width);
    if (!isGuaranteedNotToBeUndefOrPoison(Of, nullptr, &*B.GetInsertPoint()))
      Of = B.CreateFreeze(Of);
    if (Bits <= 64) {
      uint64_t All = 0;
      for (size_t I = 0; I < H.Values.size(); ++I)
        All |= H.Values[I] << (I * H.Width);
      return B.CreateTrunc(B.CreateLShr(B.getInt64(All), B.CreateMul(B.CreateZExt(Of, B.getInt64Ty()), B.getInt64(H.Width))), T);
    }
    Type *Cell = B.getIntNTy(unsigned(std::max<uint64_t>(8, PowerOf2Ceil(H.Width))));
    std::vector<Constant *> Cells;
    for (uint64_t V : H.Values)
      Cells.push_back(ConstantInt::get(Cell, V));
    auto *Array = ArrayType::get(Cell, Cells.size());
    auto *G = new GlobalVariable(M, Array, /*isConstant=*/true, GlobalValue::PrivateLinkage, ConstantArray::get(Array, Cells), "pare_table");
    G->setUnnamedAddr(GlobalValue::UnnamedAddr::Global);
    Made.push_back(G);
    Value *P = B.CreateInBoundsGEP(Array, G, {B.getInt64(0), B.CreateZExt(Of, B.getInt64Ty())});
    return B.CreateTrunc(B.CreateLoad(Cell, P), T);
  }

  // Two versions of a loop: the one that is there loses the ways that are never taken if the guard holds, a copy of the old one runs
  // if it does not. Looks at everything before it changes anything. Returns why it did nothing, or null.
  const char *version(Function &F, Copy &C, SmallVectorImpl<WeakTrackingVH> &Dead) {
    DominatorTree DT(F);
    LoopInfo LI(DT);
    auto *Header = dyn_cast_or_null<BasicBlock>(C.Header);
    Loop *L = Header ? LI.getLoopFor(Header) : nullptr;
    if (!L || L->getHeader() != Header || !L->isInnermost() || !L->getLoopLatch())
      return "nothing is left of the loop";
    if (!L->isSafeToClone() || any_of(predecessors(Header), [](const BasicBlock *P) { return isa<IndirectBrInst>(P->getTerminator()) || isa<CallBrInst>(P->getTerminator()); }))
      return "a loop that cannot be copied";
    for (auto &[B, Ways] : C.Cuts) {
      auto *From = dyn_cast_or_null<BasicBlock>(B);
      if (!From || !L->contains(From) || any_of(Ways, [&](unsigned N) { return N >= From->getTerminator()->getNumSuccessors() || L->contains(From->getTerminator()->getSuccessor(N)); }))
        return "nothing is left of the loop";
    }
    for (WeakTrackingVH &V : C.Values)
      if (auto *I = dyn_cast_or_null<Instruction>(V); !V || (I && (L->contains(I) || !DT.dominates(I, Header))))
        return "no such value in front of the loop";

    simplifyLoop(L, &DT, &LI, nullptr, nullptr, nullptr, /*PreserveLCSSA=*/false); // a block in front of it, and exits of its own
    formLCSSA(*L, DT, &LI, nullptr);
    BasicBlock *Check = L->getLoopPreheader();
    if (!Check || !L->hasDedicatedExits())
      return "a loop that cannot be copied";
    BasicBlock *Fast = SplitBlock(Check, Check->getTerminator(), &DT, &LI);
    ValueToValueMapTy Map;
    SmallVector<BasicBlock *, 8> Blocks, Exits;
    cloneLoopWithPreheader(Fast, Check, L, Map, ".slow", &LI, &DT, Blocks);
    remapInstructionsInBlocks(Blocks, Map);
    L->getUniqueExitBlocks(Exits);
    for (BasicBlock *E : Exits)
      for (PHINode &P : E->phis())
        for (unsigned I = 0, N = P.getNumIncomingValues(); I < N; ++I) {
          Value *V = P.getIncomingValue(I), *W = Map.lookup(V);
          P.addIncoming(W ? W : V, cast<BasicBlock>(Map.lookup(P.getIncomingBlock(I))));
        }

    // The test and the fast loop have to see the same values. An undefined one could be another one at every look.
    Instruction *T = Check->getTerminator();
    IRBuilder<> B(T);
    std::vector<Value *> Values;
    for (WeakTrackingVH &H : C.Values) {
      Value *V = H;
      if (!isGuaranteedNotToBeUndefOrPoison(V, nullptr, T, &DT)) {
        Value *Fixed = B.CreateFreeze(V);
        V->replaceUsesWithIf(Fixed, [&](const Use &U) {
          auto *I = dyn_cast<Instruction>(U.getUser());
          return I && (I->getParent() == Fast || L->contains(I));
        });
        V = Fixed;
      }
      Values.push_back(V);
    }
    auto *Slow = cast<BasicBlock>(Map.lookup(Fast));
    guard(B, C.H->Guard, Values, C.H->First, Slow, Fast);
    T->eraseFromParent();
    for (auto &[From, Ways] : C.Cuts)
      close(cast<BasicBlock>(From), Ways, Dead);
    mark(*L, *C.H); // after that, since the name of a loop hangs on its last branch
    return nullptr;
  }

  // What becomes of the two loops is up to LLVM. To keep it from unrolling the old one changed nothing, and to tell it that the old one runs for
  // few turns made the inflate loop of yazi slower (0.857 instead of 0.841 of the instructions of the workload).
  void mark(Loop &Fast, const Hint &H) const {
    if (!Vector.empty())
      addStringMetadataToLoop(&Fast, "llvm.loop.vectorize.enable", 1);
    if (Trace) {
      LLVMContext &Ctx = Fast.getHeader()->getContext();
      Fast.setLoopID(makePostTransformationMetadata(Ctx, Fast.getLoopID(), {}, {MDNode::get(Ctx, {MDString::get(Ctx, TraceName), MDString::get(Ctx, H.Id)})}));
    }
  }

  // Computes the test at B and ends the block: to Yes if it holds, else to No. If operation `First` is false, it goes to No right there.
  static void guard(IRBuilder<> &B, ArrayRef<Op> Ops, ArrayRef<Value *> Values, int First, BasicBlock *No, BasicBlock *Yes) {
    std::vector<Value *> V;
    size_t Leaf = 0;
    for (const Op &X : Ops) {
      auto A = [&](int I) { return V[size_t(X.A[size_t(I)])]; };
      Type *T = B.getIntNTy(X.Width);
      auto Make = [&]() -> Value * {
        switch (X.What) {
        case Op::Const: return ConstantInt::get(T, X.Value);
        case Op::Arg:
        case Op::Outer: return Values[Leaf++];
        case Op::Add: return B.CreateAdd(A(0), A(1));
        case Op::Sub: return B.CreateSub(A(0), A(1));
        case Op::Mul: return B.CreateMul(A(0), A(1));
        case Op::And: return B.CreateAnd(A(0), A(1));
        case Op::Or: return B.CreateOr(A(0), A(1));
        case Op::Xor: return B.CreateXor(A(0), A(1));
        case Op::UMin: return B.CreateBinaryIntrinsic(Intrinsic::umin, A(0), A(1));
        case Op::UMax: return B.CreateBinaryIntrinsic(Intrinsic::umax, A(0), A(1));
        case Op::SMin: return B.CreateBinaryIntrinsic(Intrinsic::smin, A(0), A(1));
        case Op::SMax: return B.CreateBinaryIntrinsic(Intrinsic::smax, A(0), A(1));
        case Op::Shl: return B.CreateShl(A(0), A(1));
        case Op::LShr: return B.CreateLShr(A(0), A(1));
        case Op::UDiv: return B.CreateUDiv(A(0), A(1));
        case Op::URem: return B.CreateURem(A(0), A(1));
        case Op::Eq: return B.CreateICmpEQ(A(0), A(1));
        case Op::ULt: return B.CreateICmpULT(A(0), A(1));
        case Op::ULe: return B.CreateICmpULE(A(0), A(1));
        case Op::SLt: return B.CreateICmpSLT(A(0), A(1));
        case Op::SLe: return B.CreateICmpSLE(A(0), A(1));
        case Op::ZExt: return B.CreateZExt(A(0), T);
        case Op::SExt: return B.CreateSExt(A(0), T);
        case Op::Trunc: return B.CreateTrunc(A(0), T);
        case Op::Not: return B.CreateNot(A(0));
        case Op::Ite: return B.CreateSelect(A(0), A(1), A(2));
        }
        llvm_unreachable("all kinds are there");
      };
      V.push_back(Make());
      if (int(V.size()) == First + 1 && V.size() < Ops.size()) {
        BasicBlock *Rest = BasicBlock::Create(B.getContext(), "", Yes->getParent(), Yes);
        B.CreateCondBr(V.back(), Rest, No);
        B.SetInsertPoint(Rest);
      }
    }
    B.CreateCondBr(V.back(), Yes, No, MDBuilder(B.getContext()).createLikelyBranchWeights());
  }

  static SmallVector<unsigned, 2> ways(const BasicBlock *From, const BasicBlock *To) {
    SmallVector<unsigned, 2> Out;
    const Instruction *T = From->getTerminator();
    for (unsigned I = 0; I < T->getNumSuccessors(); ++I)
      if (T->getSuccessor(I) == To)
        Out.push_back(I);
    return Out;
  }

  void close(BasicBlock *From, ArrayRef<unsigned> Ways, SmallVectorImpl<WeakTrackingVH> &Dead) {
    Instruction *T = From->getTerminator();
    if (auto *Br = dyn_cast<CondBrInst>(T)) {
      Value *C = Br->getCondition();
      bool First = Ways[0] == 0;
      if (Assume) {
        IRBuilder<> B(Br);
        B.CreateAssumption(First ? B.CreateNot(C) : C);
      }
      Br->getSuccessor(!First)->removePredecessor(From, /*KeepOneInputPHIs=*/true);
      auto *New = UncondBrInst::Create(Br->getSuccessor(First), Br->getIterator());
      New->setDebugLoc(Br->getDebugLoc());
      Br->eraseFromParent();
      Dead.push_back(C);
      return;
    }
    auto *Sw = cast<SwitchInst>(T);
    BasicBlock *Never = BasicBlock::Create(From->getContext(), "", From->getParent());
    new UnreachableInst(From->getContext(), Never);
    for (unsigned I : Ways) {
      Sw->getSuccessor(I)->removePredecessor(From, /*KeepOneInputPHIs=*/true);
      Sw->setSuccessor(I, Never);
    }
  }

  // On a copy that is thrown away, whatever comes out.
  bool rehearse(const Job &J) {
    ValueToValueMapTy Map;
    Function *Copy = CloneFunction(J.F, Map);
    edit(*Copy, J);
    if (Fault) // a block that ends nowhere
      Copy->back().getTerminator()->eraseFromParent();
    std::string Why;
    raw_string_ostream OS(Why);
    bool Broken = verifyFunction(*Copy, &OS);
    Copy->eraseFromParent();
    for (GlobalVariable *G : Made)
      G->eraseFromParent();
    Made.clear();
    if (Broken) {
      errs() << "pare_hints: " << J.F->getName() << " is left as it was, LLVM does not accept the changed copy: " << Why << "\n";
      ++Rejected;
      for (const Hint *H : J.Use)
        skip(*H, "refused by the verifier");
    }
    return !Broken;
  }

  void keep() { Made.clear(); }

  void write(const std::string &Path, const std::string &Sum, const Size &Before, const Size &Edited, const Size &After, size_t Functions, bool Placebo) {
    std::string S;
    raw_string_ostream OS(S);
    json::OStream J(OS);
    auto Sizes = [&](const char *Key, const Size &X) {
      J.attributeObject(Key, [&] {
        J.attribute("blocks", int64_t(X.Blocks));
        J.attribute("instructions", int64_t(X.Instructions));
        J.attribute("branches", int64_t(X.Branches));
        J.attribute("panic_calls", int64_t(X.Panics));
      });
    };
    J.object([&] {
      J.attribute("schema", "pare.hint_stats.v1");
      J.attribute("module", json::fixUTF8(M.getModuleIdentifier()));
      J.attribute("manifest", Sum);
      J.attribute("placebo", Placebo);
      J.attribute("applied", int64_t(Applied));
      J.attributeObject("skipped", [&] {
        for (auto &[Why, N] : Skipped)
          J.attribute(Why, int64_t(N));
      });
      J.attribute("functions", int64_t(Functions));
      J.attribute("rejected_functions", int64_t(Rejected));
      Sizes("before", Before);
      Sizes("edited", Edited);
      Sizes("after", After);
      J.attributeArray("hints", [&] {
        for (auto &[Id, What] : Log)
          J.array([&] {
            J.value(Id);
            J.value(What);
          });
      });
    });
    OS << "\n";
    append(Path, S);
  }
};

// What became of the loops without panics, at the very end. Looks only, and only if asked.
struct TracePass : PassInfoMixin<TracePass> {
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    std::string S;
    for (Function &F : M) {
      if (F.isDeclaration())
        continue;
      DominatorTree DT(F);
      LoopInfo LI(DT);
      for (const Loop *L : LI.getLoopsInPreorder()) {
        MDNode *Name = findOptionMDForLoop(L, TraceName);
        if (!Name || Name->getNumOperands() != 2)
          continue;
        int64_t Instructions = 0, Wide = 0;
        for (const BasicBlock *B : L->blocks())
          for (const Instruction &I : *B) {
            ++Instructions;
            Wide += I.getType()->isVectorTy() || any_of(I.operands(), [](const Use &U) { return U->getType()->isVectorTy(); });
          }
        raw_string_ostream OS(S);
        json::OStream J(OS);
        J.object([&] {
          J.attribute("id", cast<MDString>(Name->getOperand(1))->getString());
          J.attribute("function", json::fixUTF8(F.getName()));
          J.attribute("blocks", int64_t(L->getNumBlocks()));
          J.attribute("exits", [&] { SmallVector<BasicBlock *, 8> E; L->getExitingBlocks(E); return int64_t(E.size()); }());
          J.attribute("instructions", Instructions);
          J.attribute("vector_instructions", Wide);
          J.attribute("vectorized", findOptionMDForLoop(L, "llvm.loop.isvectorized") != nullptr);
        });
        OS << "\n";
      }
    }
    if (!S.empty())
      append(std::getenv("PARE_HINTS_TRACE"), S);
    return PreservedAnalyses::all();
  }
  static bool isRequired() { return true; }
};

// The vectorizer and what goes with it, for loops that carry `llvm.loop.vectorize.enable` and no others.
FunctionPassManager vectorizer() {
  FunctionPassManager P;
  P.addPass(createFunctionToLoopPassAdaptor(LoopRotatePass()));
  P.addPass(LoopVectorizePass(LoopVectorizeOptions(/*InterleaveOnlyWhenForced=*/true, /*VectorizeOnlyWhenForced=*/true)));
  P.addPass(InstCombinePass());
  P.addPass(SimplifyCFGPass());
  P.addPass(createFunctionToLoopPassAdaptor(LICMPass(LICMOptions()), /*UseMemorySSA=*/true));
  P.addPass(LoopUnrollPass(LoopUnrollOptions(/*OptLevel=*/3, /*OnlyWhenForced=*/true)));
  P.addPass(InstCombinePass());
  P.addPass(SimplifyCFGPass());
  return P;
}

struct HintPass : PassInfoMixin<HintPass> {
  OptimizationLevel Level;
  FunctionPassManager Cleanup;
  bool Rewrite; // not in front of a link that shows the functions to a planner again
  HintPass(OptimizationLevel L, FunctionPassManager C, bool Rewrite = true) : Level(L), Cleanup(std::move(C)), Rewrite(Rewrite) {
    if (word("PARE_HINTS_VECTOR") == "early")
      Cleanup.addPass(vectorizer());
  }

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &MAM) {
    FunctionAnalysisManager &AM = MAM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
    if (const char *Dir = std::getenv("PARE_HINTS_RECORD")) {
      Fingerprints Prints(M, Level);
      std::string S;
      for (Function &F : M)
        if (ours(F))
          record(F, AM, Prints.of(F), S);
      append(recordFile(Dir), S);
    }
    const char *Path = Rewrite ? std::getenv("PARE_HINTS_FILE") : nullptr;
    return Path && apply(M, AM, manifest(Path)) ? changed() : PreservedAnalyses::all();
  }

  // Function analyses of what was changed have been thrown away one by one.
  static PreservedAnalyses changed() {
    PreservedAnalyses PA;
    PA.preserveSet<AllAnalysesOn<Function>>();
    PA.preserve<FunctionAnalysisManagerModuleProxy>();
    return PA;
  }

  // With `Only`, what the manifest says about this one function, whose fingerprint is Print.
  bool apply(Module &M, FunctionAnalysisManager &AM, const Manifest &All, const Function *Only = nullptr, StringRef Print = "") {
    const bool Placebo = flag("PARE_HINTS_PLACEBO"), Clean = flag("PARE_HINTS_CLEANUP", true);
    Applier A(M);
    std::vector<Job> Jobs;
    std::optional<Fingerprints> Prints;
    size_t Mine = 0;
    for (const Plan &P : All.Plans) {
      if (P.Module != M.getModuleIdentifier() || (Only && P.Name != Only->getName()))
        continue;
      Mine += P.Hints.size();
      Function *F = M.getFunction(P.Name);
      if (!F || F->isDeclaration() || F->hasAvailableExternallyLinkage()) {
        A.skip(P, "no such function");
        continue;
      }
      if (!Only && !Prints)
        Prints.emplace(M, Level);
      if (int(F->size()) != P.Blocks || (Only ? Print.str() : Prints->of(*F)) != P.Print) {
        A.skip(P, "the function is not the one of the proof");
        continue;
      }
      if (any_of(Jobs, [&](const Job &J) { return J.F == F; })) {
        A.skip(P, "a second entry for the same function");
        continue;
      }
      Job J{F, &P, {}};
      A.select(J);
      if (!J.Use.empty())
        Jobs.push_back(std::move(J));
    }
    if (!Mine)
      return false;
    Prints.reset();
    Size Before, Edited, After;
    size_t Functions = 0;
    for (const Job &J : Jobs) {
      bool Nothing = false;
      if (!A.rehearse(J))
        continue;
      ++Functions;
      Before.add(*J.F, 1);
      if (!Placebo) {
        const auto Left = A.edit(*J.F, J);
        A.keep();
        if (verifyFunction(*J.F, &errs())) // the copy was fine, so this cannot happen. If it does, no code is better than wrong code
          report_fatal_error("pare_hints: broken IR");
        A.done(J, Left);
        Nothing = Left.size() == J.Use.size();
      }
      Edited.add(*J.F, 1);
      AM.invalidate(*J.F, PreservedAnalyses::none());
      if (Clean && !Nothing) {
        AM.invalidate(*J.F, Cleanup.run(*J.F, AM));
        if (verifyFunction(*J.F, &errs()))
          report_fatal_error("pare_hints: broken IR after simplification");
      }
      After.add(*J.F, 1);
    }
    if (const char *Stats = std::getenv("PARE_HINTS_STATS"))
      A.write(Stats, All.Sum, Before, Edited, After, Functions, Placebo);
    return Functions != 0;
  }
  static bool isRequired() { return true; }
};

// The same in the pipeline of a link with fat LTO, which has no place where a plugin gets the whole module before the vectorizer.
struct Link {
  std::optional<Fingerprints> Prints;
  std::set<std::string> Came;
  std::string File; // of the record
};

struct LinkHintPass : PassInfoMixin<LinkHintPass> {
  std::shared_ptr<Link> S;
  HintPass Hints;
  LinkHintPass(std::shared_ptr<Link> S, HintPass H) : S(std::move(S)), Hints(std::move(H)) {}

  static bool about(const Manifest &All, const Module &M) {
    return any_of(All.Plans, [&](const Plan &P) { return P.Module == M.getModuleIdentifier(); });
  }

  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM) {
    Module &M = *F.getParent();
    const char *Dir = std::getenv("PARE_HINTS_RECORD"), *Path = std::getenv("PARE_HINTS_FILE");
    const Manifest *All = Path ? &manifest(Path) : nullptr;
    if (!ours(F) || (!Dir && !(All && about(*All, M))))
      return PreservedAnalyses::all();
    if (!S->Prints)
      S->Prints.emplace(M, Hints.Level);
    std::string Print = S->Prints->passing(F); // also of functions without hints, since a later one may call them
    S->Came.insert(F.getName().str());
    if (Dir) {
      if (S->File.empty())
        S->File = recordFile(Dir);
      std::string Line;
      record(F, AM, Print, Line);
      append(S->File, Line);
    }
    return All && Hints.apply(M, AM, *All, &F, Print) ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
  static bool isRequired() { return true; }
};

// At the end of the link: which functions of the manifest never came.
struct LinkEndPass : PassInfoMixin<LinkEndPass> {
  std::shared_ptr<Link> S;
  explicit LinkEndPass(std::shared_ptr<Link> S) : S(std::move(S)) {}
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    const char *Path = std::getenv("PARE_HINTS_FILE"), *Stats = std::getenv("PARE_HINTS_STATS");
    if (Path && Stats) {
      Applier A(M);
      const Manifest &All = manifest(Path);
      for (const Plan &P : All.Plans)
        if (P.Module == M.getModuleIdentifier() && !S->Came.count(P.Name))
          A.skip(P, "no such function");
      if (!A.Skipped.empty())
        A.write(Stats, All.Sum, {}, {}, {}, 0, flag("PARE_HINTS_PLACEBO"));
    }
    S->Prints.reset();
    return PreservedAnalyses::all();
  }
  static bool isRequired() { return true; }
};

// ---------------------------------------------------------------------------------------------
// 64-bit multiplications side by side

// Below AVX-512DQ x86 has no vector instruction for the low 64 bits of a 64-bit product. A vector of them becomes three `vpmuludq`, two shifts
// and two additions, one after the other, and often a way into vector registers and back. LLVM's SLP pass takes the lanes of a hash
// for a bargain all the same: it counts instructions, and in a chain of multiplications the time goes by latency. `imul` needs 3 cycles.
//
// So the SLP pass is left out for a function if all of this holds:
//   1. it is compiled for x86-64 without AVX-512DQ, which is asked of LLVM's own table of processors with the function's attributes;
//   2. one of its blocks has two such multiplications that do not wait for each other, each mixed with xor, shift or rotate, and what
//      they give is multiplied again or carried into the next turn of the loop. Without such a chain latency does not matter. A sum of
//      products is no mixing: there vectors can pay. No name and no constant is looked for;
//   3. SLP, let loose on a copy of the function just then, does pack multiplications of this kind. The copy is thrown away;
//   4. it packs no floating point there, which would be lost as well, and not much else: a vector multiplication costs about ten
//      cycles more than `imul`, and in ten cycles a core does some 40 instructions. Every other vector of four saves three.
// Nothing else is touched: the loop vectorizer has run, all other functions get their SLP pass, and no attribute or instruction is
// added. What the pass would have done is an optimization, so leaving it out cannot change a result.
class Lanes {
  FunctionAnalysisManager *AM = nullptr;
  const Function *Next = nullptr; // whose passes run now
  std::map<std::pair<std::string, std::string>, bool> Targets;
  const bool Words = flag("PARE_HINTS_ANTISLP_WORDS"); // `vpmulld` exists, and takes ten cycles too
  static constexpr unsigned MostOthers = 13;            // for one multiplication, see 4

  struct Count {
    unsigned Packed = 0, Floats = 0, Others = 0;
  };

public:
  void enter(const Function &F, FunctionAnalysisManager &A) {
    Next = &F;
    AM = &A;
  }

  // Whether F can do without its SLP pass, asked right before that would run.
  bool better(const Function &F) {
    if (Next != &F || !AM || !ours(F) || F.hasOptNone() || none_of(F, [&](const BasicBlock &B) { return side(B); }) || !lacks(F))
      return false;
    const Count Before = count(F);
    ValueToValueMapTy Map;
    Function *Copy = CloneFunction(const_cast<Function *>(&F), Map);
    SLPVectorizerPass().run(*Copy, *AM);
    const Count After = count(*Copy);
    AM->clear(*Copy, Copy->getName());
    Copy->eraseFromParent();
    const int Packed = int(After.Packed) - int(Before.Packed), Floats = int(After.Floats) - int(Before.Floats), Others = int(After.Others) - int(Before.Others);
    const char *Why = Packed <= 0 ? "SLP packs none of them" : Floats > 0 ? "SLP packs floating point too" : Others > int(MostOthers) * Packed ? "SLP packs much else" : nullptr;
    if (const char *Path = std::getenv("PARE_HINTS_ANTISLP_LOG")) {
      std::string S;
      raw_string_ostream OS(S);
      json::OStream J(OS);
      J.object([&] {
        J.attribute("schema", "pare.antislp.v1");
        J.attribute("module", json::fixUTF8(F.getParent()->getModuleIdentifier()));
        J.attribute("function", json::fixUTF8(F.getName()));
        J.attribute("what", Why ? Why : "without SLP");
        J.attribute("multiplications", int64_t(Packed)); // vectors of them that SLP makes
        J.attribute("floats", int64_t(Floats));
        J.attribute("others", int64_t(Others));
      });
      OS << "\n";
      append(Path, S);
    }
    return !Why;
  }

private:
  // Whether a vector of this multiplication, or this vector of them, has to be put together.
  bool emulated(const Instruction &I) const {
    if (I.getOpcode() != Instruction::Mul || !lane(I.getType()->getScalarType()))
      return false;
    const DataLayout &DL = I.getDataLayout();
    const Value *A = I.getOperand(0), *B = I.getOperand(1);
    const APInt *C;
    if (PatternMatch::match(B, PatternMatch::m_APInt(C)) && (C->isPowerOf2() || (*C - 1).isPowerOf2() || (*C + 1).isPowerOf2()))
      return false; // a shift, and an addition or subtraction
    if (I.getType()->getScalarType()->isIntegerTy(32))
      return true;
    if (computeKnownBits(A, DL).countMinLeadingZeros() >= 32 && computeKnownBits(B, DL).countMinLeadingZeros() >= 32)
      return false; // one pmuludq
    return ComputeNumSignBits(A, DL) <= 32 || ComputeNumSignBits(B, DL) <= 32; // else one pmuldq
  }

  bool lane(const Type *T) const { return T->isIntegerTy(64) || (Words && T->isIntegerTy(32)); }

  static bool stirs(const Value *V) {
    if (auto *C = dyn_cast<IntrinsicInst>(V))
      return C->getIntrinsicID() == Intrinsic::fshl || C->getIntrinsicID() == Intrinsic::fshr;
    auto *I = dyn_cast<BinaryOperator>(V);
    return I && (I->getOpcode() == Instruction::Xor || I->getOpcode() == Instruction::Shl || I->getOpcode() == Instruction::LShr);
  }

  // The products in a sum, 2 for two or more.
  static unsigned products(const Value *V, unsigned Depth = 0) {
    auto *I = dyn_cast<BinaryOperator>(V);
    if (!I || Depth == 8)
      return 0;
    if (I->getOpcode() == Instruction::Mul)
      return 1;
    return I->getOpcode() == Instruction::Add ? std::min(2u, products(I->getOperand(0), Depth + 1) + products(I->getOperand(1), Depth + 1)) : 0;
  }

  bool mixed(const Instruction &I) const {
    return any_of(I.operands(), [](const Use &U) { return stirs(U.get()); }) || any_of(I.users(), [&](const User *U) {
             return stirs(U) || (lane(U->getType()) && products(U) == 1 && !isa<PHINode>(U) && cast<Instruction>(U)->getOpcode() == Instruction::Add && any_of(U->users(), stirs));
           });
  }

  // Two of them that do not wait for each other, in a chain. The rank of a value is the number of multiplications on the longest way
  // to it, and of two with the same rank neither can depend on the other.
  bool side(const BasicBlock &B) const {
    if (count_if(B, [&](const Instruction &I) { return I.getOpcode() == Instruction::Mul && lane(I.getType()); }) < 2)
      return false;
    DenseMap<const Value *, unsigned> Rank;
    SmallSet<unsigned, 8> Seen;
    bool Two = false, Chain = false;
    for (const Instruction &I : B) {
      if (isa<PHINode>(I))
        continue;
      unsigned R = 0;
      for (const Use &U : I.operands())
        R = std::max(R, Rank.lookup(U.get()));
      if (lane(I.getType()) && emulated(I)) {
        if (mixed(I)) {
          Two |= !Seen.insert(R).second;
          Chain |= R > 0;
        }
        ++R;
      }
      Rank[&I] = R;
    }
    for (const PHINode &P : B.phis())
      if (int N = P.getBasicBlockIndex(&B); N >= 0 && lane(P.getType()))
        Chain |= Rank.lookup(P.getIncomingValue(unsigned(N))) > 0;
    return Two && Chain;
  }

  // Compiled for x86-64, and for a processor that lacks the instruction.
  bool lacks(const Function &F) {
    const Triple &T = F.getParent()->getTargetTriple();
    if (T.getArch() != Triple::x86_64 || !F.hasFnAttribute("target-cpu"))
      return false;
    std::pair<std::string, std::string> Key{F.getFnAttribute("target-cpu").getValueAsString().str(), F.getFnAttribute("target-features").getValueAsString().str()};
    auto [It, New] = Targets.try_emplace(Key, false);
    if (New) {
      std::string Error;
      const Target *X = TargetRegistry::lookupTarget(T, Error);
      std::unique_ptr<MCSubtargetInfo> Info(X ? X->createMCSubtargetInfo(T, Key.first, Key.second) : nullptr);
      It->second = Info && !Info->checkFeatures("+avx512dq");
    }
    return It->second;
  }

  Count count(const Function &F) const {
    Count N;
    for (const BasicBlock &B : F)
      for (const Instruction &I : B) {
        if (!I.getType()->isVectorTy() || !(isa<BinaryOperator>(I) || isa<UnaryOperator>(I) || isa<CallBase>(I) || isa<CastInst>(I)))
          continue;
        if (I.getType()->isFPOrFPVectorTy())
          ++N.Floats;
        else if (emulated(I))
          ++N.Packed;
        else
          ++N.Others;
      }
    return N;
  }
};

struct EnterPass : PassInfoMixin<EnterPass> {
  std::shared_ptr<Lanes> S;
  explicit EnterPass(std::shared_ptr<Lanes> S) : S(std::move(S)) {}
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM) {
    S->enter(F, AM);
    return PreservedAnalyses::all();
  }
  static bool isRequired() { return true; }
};

} // namespace

extern "C" LLVM_ATTRIBUTE_VISIBILITY_DEFAULT PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "pare_hints", LLVM_VERSION_STRING, [](PassBuilder &PB) {
            // An optional pass can be left out for one function, and that is asked right before it would run.
            if (auto *Ask = PB.getPassInstrumentationCallbacks(); Ask && flag("PARE_HINTS_ANTISLP", !std::getenv("PARE_HINTS_RECORD") && !flag("PARE_HINTS_PLACEBO"))) {
              auto S = std::make_shared<Lanes>();
              PB.registerVectorizerStartEPCallback([S](FunctionPassManager &FPM, OptimizationLevel L) {
                if (L != OptimizationLevel::O0)
                  FPM.addPass(EnterPass(S));
              });
              Ask->registerShouldRunOptionalPassCallback([S](StringRef Pass, Any IR) {
                if (Pass != SLPVectorizerPass::name())
                  return true;
                const auto *F = any_cast<const Function *>(&IR);
                return !F || !S->better(**F);
              });
            }
            if (!std::getenv("PARE_HINTS_FILE") && !std::getenv("PARE_HINTS_RECORD"))
              return;
            // The callbacks are asked while a pipeline is put together, in its order. In a link with fat LTO there is no OptimizerEarly.
            auto Early = std::make_shared<bool>(false);
            auto Late = std::make_shared<Link>();
            auto Pass = [&PB](OptimizationLevel L, bool Rewrite = true) { return HintPass(L, PB.buildFunctionSimplificationPipeline(L, ThinOrFullLTOPhase::None), Rewrite); };
            PB.registerOptimizerEarlyEPCallback([Pass, Early](ModulePassManager &MPM, OptimizationLevel L, ThinOrFullLTOPhase Phase) {
              if (L == OptimizationLevel::O0 || Phase == ThinOrFullLTOPhase::ThinLTOPreLink)
                return;
              *Early = true; // the vectorizer of this pipeline comes next
              MPM.addPass(Pass(L, Phase != ThinOrFullLTOPhase::FullLTOPreLink));
            });
            PB.registerVectorizerStartEPCallback([Pass, Early, Late](FunctionPassManager &FPM, OptimizationLevel L) {
              if (L != OptimizationLevel::O0 && !std::exchange(*Early, false))
                FPM.addPass(LinkHintPass(Late, Pass(L)));
            });
            PB.registerFullLinkTimeOptimizationLastEPCallback([Late](ModulePassManager &MPM, OptimizationLevel L) {
              if (L == OptimizationLevel::O0)
                return;
              MPM.addPass(LinkEndPass(Late));
              if (std::getenv("PARE_HINTS_TRACE"))
                MPM.addPass(TracePass());
            });
            if (std::getenv("PARE_HINTS_TRACE"))
              PB.registerOptimizerLastEPCallback([](ModulePassManager &MPM, OptimizationLevel, ThinOrFullLTOPhase) { MPM.addPass(TracePass()); });
            PB.registerPipelineParsingCallback([Pass](StringRef Name, ModulePassManager &MPM, ArrayRef<PassBuilder::PipelineElement>) {
              if (Name != "pare-hints")
                return false;
              MPM.addPass(Pass(OptimizationLevel::O3));
              return true;
            });
          }};
}
