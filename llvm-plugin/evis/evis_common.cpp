// evis_common.cpp - processor features, hashes, canonical JSON, fingerprints, the environment, the log and two small guards.
// evis_common.h says what each of them promises.

#include "evis_common.h"
#include "evis_digests.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/BasicAliasAnalysis.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/MemorySSA.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/GlobalAlias.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/ConvertUTF.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/TargetParser/X86TargetParser.h"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <new>
#include <unistd.h>

using namespace llvm;

namespace evis {

// ---------------------------------------------------------------------------------------------------------------------
// What the processor can do

namespace {

struct Named {
  uint64_t Bit;
  const char *Name;
};
constexpr Named kFeatures[] = {
    {Feat_SSE2, "sse2"},       {Feat_SSSE3, "ssse3"},           {Feat_SSE41, "sse4.1"},   {Feat_SSE42, "sse4.2"},     {Feat_CRC32, "crc32"},       {Feat_POPCNT, "popcnt"},
    {Feat_PCLMUL, "pclmul"},   {Feat_AVX, "avx"},               {Feat_AVX2, "avx2"},      {Feat_FMA, "fma"},          {Feat_BMI, "bmi"},           {Feat_BMI2, "bmi2"},
    {Feat_ADX, "adx"},         {Feat_VPCLMULQDQ, "vpclmulqdq"}, {Feat_AVX512F, "avx512f"}, {Feat_AVX512VL, "avx512vl"}, {Feat_AVX512BW, "avx512bw"}, {Feat_GFNI, "gfni"},
};

SmallVector<StringRef, 64> words(StringRef List) {
  SmallVector<StringRef, 64> R;
  List.split(R, ',', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
  return R;
}

// Does a function without a triple say that it is for an x86? By its processor, or by one feature that only an x86 has a name for.
bool speaksX86(StringRef Cpu, StringRef Attr) {
  if (X86::parseArchX86(Cpu) != X86::CK_None)
    return true;
  return any_of(words(Attr), [](StringRef W) {
    W = W.drop_while([](char C) { return C == '+' || C == '-'; });
    return any_of(kFeatures, [&](const Named &N) { return W == N.Name; }) || W.starts_with("avx") || W.starts_with("sse") || W == "64bit";
  });
}

// Without a registered target. The same rules, by the table of LLVM's TargetParser: clang uses that one for the same purpose.
std::vector<std::string> parserFeatures(StringRef Cpu, StringRef Attr) {
  StringMap<bool> On;
  auto Set = [&](StringRef Name, bool Yes) {
    On[Name] = Yes;
    X86::updateImpliedFeatures(Name, Yes, On);
  };
  Set("sse2", true); // every x86-64 has it
  if (X86::parseArchX86(Cpu, /*Only64Bit=*/true) != X86::CK_None) {
    SmallVector<StringRef, 64> Usual;
    X86::getFeaturesForCPU(Cpu, Usual);
    for (StringRef X : Usual)
      Set(X, true);
  }
  for (StringRef W : words(Attr))
    if (W.consume_front("+"))
      Set(W, true);
    else if (W.consume_front("-"))
      Set(W, false);
  std::vector<std::string> R;
  for (auto &X : On)
    if (X.second)
      R.push_back(X.first().str());
  return R;
}

} // namespace

bool TargetFeatures::hasByName(StringRef Name) const {
  Name.consume_front("+");
  return Mask && std::binary_search(Enabled.begin(), Enabled.end(), Name.str());
}

const TargetFeatures &TargetFeatures::of(const Function &F) {
  static std::mutex Lock;
  static std::map<std::string, std::unique_ptr<TargetFeatures>> Known; // the entries stay where they are
  const std::string Cpu = F.getFnAttribute("target-cpu").getValueAsString().str();
  const std::string Attr = F.getFnAttribute("target-features").getValueAsString().str();
  Triple T = F.getParent()->getTargetTriple();
  if (T.str().empty() && speaksX86(Cpu, Attr))
    T = Triple("x86_64-unknown-linux-gnu");

  std::lock_guard<std::mutex> G(Lock);
  std::unique_ptr<TargetFeatures> &Slot = Known[T.str() + "|" + Cpu + "|" + Attr];
  if (Slot)
    return *Slot;
  auto R = std::make_unique<TargetFeatures>();
  R->TripleStr = T.str();
  R->Cpu = Cpu;
  R->FeaturesAttr = Attr;
  const bool Wide = T.isX86_64() && !T.isX32();
  std::string Error;
  if (const Target *Tgt = TargetRegistry::lookupTarget(T, Error)) {
    // No object: a list that LLVM would not read. Then nothing may be used.
    std::unique_ptr<MCSubtargetInfo> STI(Tgt->createMCSubtargetInfo(T, Cpu, Attr));
    if (STI)
      for (const SubtargetFeatureKV *KV : STI->getEnabledProcessorFeatures())
        R->Enabled.push_back(KV->key());
  } else if (Wide) {
    R->Enabled = parserFeatures(Cpu, Attr);
  }
  llvm::sort(R->Enabled);
  if (Wide && !R->Enabled.empty()) {
    R->Mask = Feat_64Bit;
    for (const Named &N : kFeatures)
      if (std::binary_search(R->Enabled.begin(), R->Enabled.end(), std::string(N.Name)))
        R->Mask |= N.Bit;
  }
  raw_string_ostream OS(R->Json);
  json::OStream J(OS);
  J.object([&] {
    J.attribute("triple", json::fixUTF8(R->TripleStr));
    J.attribute("cpu", json::fixUTF8(Cpu));
    J.attribute("features_attribute", json::fixUTF8(Attr));
    J.attributeArray("enabled", [&] {
      for (const std::string &X : R->Enabled)
        J.value(X);
    });
  });
  Slot = std::move(R);
  return *Slot;
}

// ---------------------------------------------------------------------------------------------------------------------
// Hashes and JSON

std::string sha256Hex(StringRef Data) {
  SHA256 H;
  H.update(Data);
  auto D = H.final();
  return toHex(ArrayRef<uint8_t>(D.data(), D.size()), /*LowerCase=*/true);
}

namespace {

void escape(unsigned Unit, std::string &Out) {
  static const char Digits[] = "0123456789abcdef";
  Out += "\\u";
  for (int Shift = 12; Shift >= 0; Shift -= 4)
    Out += Digits[Unit >> Shift & 15];
}

// Like the C encoder of Python's json with ensure_ascii: a short form where JSON has one, but none for the slash.
bool quoted(StringRef S, std::string &Out) {
  Out += '"';
  const auto *P = reinterpret_cast<const UTF8 *>(S.begin()), *End = reinterpret_cast<const UTF8 *>(S.end());
  while (P < End) {
    if (*P < 0x80) {
      const char C = char(*P++);
      switch (C) {
      case '"': Out += "\\\""; break;
      case '\\': Out += "\\\\"; break;
      case '\n': Out += "\\n"; break;
      case '\r': Out += "\\r"; break;
      case '\t': Out += "\\t"; break;
      case '\f': Out += "\\f"; break;
      case '\b': Out += "\\b"; break;
      default:
        if (C >= ' ' && C <= '~')
          Out += C;
        else
          escape(uint8_t(C), Out);
      }
      continue;
    }
    UTF32 Code;
    if (convertUTF8Sequence(&P, End, &Code, strictConversion) != conversionOK)
      return false;
    if (Code >= 0x10000) {
      Code -= 0x10000;
      escape(0xd800 + unsigned(Code >> 10), Out);
      escape(0xdc00 + unsigned(Code & 0x3ff), Out);
    } else {
      escape(unsigned(Code), Out);
    }
  }
  Out += '"';
  return true;
}

bool canonical(const json::Value &V, StringRef Skip, std::string &Out) {
  switch (V.kind()) {
  case json::Value::Null:
    Out += "null";
    return true;
  case json::Value::Boolean:
    Out += *V.getAsBoolean() ? "true" : "false";
    return true;
  case json::Value::Number: {
    if (auto U = V.getAsUINT64()) { // only for numbers that are kept as integers
      Out += std::to_string(*U);
      return true;
    }
    // A negative one. LLVM does not say whether -1 was written as -1.0. PlanLoader looks at the text for that.
    auto N = V.getAsInteger();
    if (!N || *N >= 0)
      return false;
    Out += std::to_string(*N);
    return true;
  }
  case json::Value::String:
    return quoted(*V.getAsString(), Out);
  case json::Value::Array: {
    Out += '[';
    bool First = true;
    for (const json::Value &X : *V.getAsArray()) {
      if (!First)
        Out += ',';
      First = false;
      if (!canonical(X, "", Out))
        return false;
    }
    Out += ']';
    return true;
  }
  case json::Value::Object: {
    SmallVector<std::pair<StringRef, const json::Value *>, 16> Members;
    for (auto &[K, X] : *V.getAsObject())
      if (Skip.empty() || StringRef(K) != Skip)
        Members.push_back({StringRef(K), &X});
    llvm::sort(Members, [](auto &A, auto &B) { return A.first < B.first; }); // bytes of UTF-8 sort like code points
    Out += '{';
    bool First = true;
    for (auto &[K, X] : Members) {
      if (!First)
        Out += ',';
      First = false;
      if (!quoted(K, Out))
        return false;
      Out += ':';
      if (!canonical(*X, "", Out))
        return false;
    }
    Out += '}';
    return true;
  }
  }
  return false;
}

} // namespace

std::string canonicalJson(const json::Value &V, StringRef SkipTopKey) {
  std::string S;
  return canonical(V, SkipTopKey, S) ? S : std::string();
}

// ---------------------------------------------------------------------------------------------------------------------
// Fingerprints

namespace {

using Scheme = FunctionFingerprint::Scheme;

// Numbers of metadata and attribute groups are handed out in the order in which LLVM prints. What they stand for is hashed by itself.
// `Everywhere` is how pare_hints.cpp leaves them out, else it is only done behind a blank or a bracket, as in pare_x86_lower.cpp.
void plain(StringRef S, bool Everywhere, std::string &Out) {
  bool Quoted = false; // names and data in quotes stay as they are; a quote inside them is written \22
  for (size_t I = 0; I < S.size(); ++I) {
    Out += S[I];
    Quoted ^= S[I] == '"';
    if (!Quoted && (S[I] == '!' || S[I] == '#') && (Everywhere || I == 0 || S[I - 1] == ' ' || S[I - 1] == '('))
      while (I + 1 < S.size() && isDigit(S[I + 1]))
        ++I;
  }
}

// The line of an instruction or function without what says nothing about its meaning: `, !dbg !7` and the like. The comma is missing behind `define`.
std::string withoutNotes(StringRef S) {
  std::string R;
  bool Quoted = false;
  for (size_t I = 0; I < S.size(); ++I) {
    Quoted ^= S[I] == '"';
    if (!Quoted && (S[I] == ',' || S[I] == ' ')) {
      StringRef Rest = S.substr(I);
      Rest.consume_front(",");
      if (Rest.consume_front(" !dbg !") || Rest.consume_front(" !llvm.loop !") || Rest.consume_front(" !prof !")) {
        Rest = Rest.drop_while([](char C) { return isDigit(C); });
        I = S.size() - Rest.size() - 1;
        continue;
      }
    }
    R += S[I];
  }
  return R;
}

struct Printer {
  Scheme How;
  ModuleSlotTracker &Slots;
  DenseMap<const void *, std::string> &AttrCache;
  DenseMap<const GlobalVariable *, std::string> &GlobalCache;

  const std::string &attributes(AttributeList L) {
    std::string &S = AttrCache[L.getRawPointer()];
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
    plain(S, true, Out);
  }

  // The printed function without debug info, comments and what withoutNotes and plain leave out. Printed as a whole, because LLVM walks over all globals
  // of the module whenever it starts to print something: instruction by instruction a module of 4000 functions took 6 s.
  void body(const Function &F, std::string &Out) {
    std::string Raw;
    {
      raw_string_ostream OS(Raw);
      static_cast<const Value &>(F).print(OS, Slots);
    }
    for (StringRef Rest = Raw, Line; !Rest.empty();) {
      std::tie(Line, Rest) = Rest.split('\n');
      const StringRef Word = Line.ltrim(' ');
      if (Word.empty() || Word.starts_with(";") || Word.starts_with("#dbg_") || Word.starts_with("call void @llvm.dbg.") || Word.starts_with("tail call void @llvm.dbg."))
        continue;
      if (Line[0] != ' ') { // behind the name of a block: `; preds = ` in an order that means nothing
        bool Quoted = false;
        for (size_t I = 0; I < Line.size(); ++I) {
          Quoted ^= Line[I] == '"';
          if (!Quoted && Line[I] == ';') {
            Line = Line.take_front(I).rtrim(' ');
            break;
          }
        }
      }
      Out += '\n';
      plain(withoutNotes(Line), true, Out);
    }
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
    if (auto It = GlobalCache.find(&G); It != GlobalCache.end())
      return It->second;
    std::string S = G.getName().str();
    raw_string_ostream OS(S);
    OS << "\n" << G.isConstant() << G.isExternallyInitialized() << G.isThreadLocal() << " linkage " << unsigned(G.getLinkage()) << " align "
       << (G.getAlign() ? G.getAlign()->value() : 0) << " " << *G.getValueType() << "\n";
    if (G.hasInitializer())
      constant(G.getInitializer(), S);
    return GlobalCache[&G] = sha256Hex(S);
  }

  // Schemes Evis and PareHints. The second is letter by letter what pare_hints.cpp hashes. The first leaves out loop and profile data, and has the
  // names of arguments and blocks, without which f(a, b) and f(b, a) with the same body read the same. It has the instructions first and then, with the
  // number of the instruction, what their lines only name.
  std::string text(const Function &F, SmallVectorImpl<const Function *> &Callees) {
    const bool Mine = How == Scheme::Evis;
    std::string S;
    raw_string_ostream OS(S);
    OS << F.getName() << "\n" << *F.getFunctionType() << " cc " << F.getCallingConv() << " linkage " << unsigned(F.getLinkage()) << " blocks " << F.size() << "\n"
       << attributes(F.getAttributes()) << "\n";
    auto Silent = [&](unsigned Kind) { return Kind == LLVMContext::MD_dbg || (Mine && (Kind == LLVMContext::MD_loop || Kind == LLVMContext::MD_prof)); };
    DenseMap<const Metadata *, unsigned> Seen;
    SmallVector<std::pair<unsigned, MDNode *>, 4> Attached;
    unsigned At = 0;
    auto Place = [&] { S += Mine ? "\n" + std::to_string(At) + " " : "\n"; };
    auto Attachments = [&] {
      for (auto &[Kind, N] : Attached)
        if (!Silent(Kind)) {
          Place();
          S += "!" + std::to_string(Kind) + " ";
          metadata(N, S, Seen);
        }
      Attached.clear();
    };
    F.getAllMetadata(Attached);
    Attachments();
    SmallPtrSet<const Constant *, 32> Known;
    SmallVector<const Constant *, 16> Work;
    auto Refer = [&](const Value *V) {
      if (auto *C = dyn_cast<Constant>(V); C && Known.insert(C).second)
        Work.push_back(C);
    };
    if (!F.isDeclaration())
      Slots.incorporateFunction(F);
    if (F.hasPersonalityFn())
      Refer(F.getPersonalityFn());
    if (Mine && !F.isDeclaration())
      body(F, S);
    DenseMap<const void *, unsigned> Lists; // attributes are written out where they come first
    std::string Line;
    for (const BasicBlock &B : F) {
      if (!Mine)
        S += "\nblock";
      for (const Instruction &I : B) {
        if (Mine && isa<DbgInfoIntrinsic>(I))
          continue;
        ++At;
        if (!Mine) {
          Line.clear();
          raw_string_ostream L(Line);
          I.print(L, Slots);
          S += "\n";
          plain(Line, true, S);
        }
        I.getAllMetadataOtherThanDebugLoc(Attached);
        Attachments();
        if (auto *C = dyn_cast<CallBase>(&I)) {
          const AttributeList L = C->getAttributes();
          auto [It, New] = Lists.try_emplace(L.getRawPointer(), Lists.size());
          Place();
          S += Mine && !New ? "attributes of " + std::to_string(It->second) : attributes(L);
        }
        for (const Use &U : I.operands()) {
          if (auto *MV = dyn_cast<MetadataAsValue>(U.get())) {
            if (Mine)
              Place();
            metadata(MV->getMetadata(), S, Seen);
          } else {
            Refer(U.get());
          }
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
    return S;
  }

  // Scheme PareX86: `describe` and `fingerprint` of pare_x86_lower.cpp, letter by letter.
  static void describe(const Metadata *M, raw_ostream &OS, unsigned Depth = 0) {
    if (auto *C = dyn_cast_or_null<ConstantAsMetadata>(M))
      C->getValue()->printAsOperand(OS);
    else if (auto *T = dyn_cast_or_null<MDString>(M))
      OS << '"' << T->getString() << '"';
    else if (auto *N = dyn_cast_or_null<MDNode>(M); N && Depth < 4) {
      OS << "(";
      for (const MDOperand &X : N->operands())
        if (X.get() != M) // scopes begin with a pointer to themselves
          describe(X, OS, Depth + 1);
      OS << ")";
    }
    OS << ",";
  }

  std::string oldText(const Function &F) {
    std::string Raw, S;
    {
      raw_string_ostream OS(Raw);
      Slots.incorporateFunction(F);
      static_cast<const Value &>(F).print(OS, Slots);
    }
    plain(Raw, false, S);
    raw_string_ostream OS(S);
    auto Attrs = [&](const AttributeList &A) {
      for (unsigned I : A.indexes())
        OS << I << ":" << A.getAsString(I) << "\n";
    };
    Attrs(F.getAttributes());
    SetVector<const GlobalVariable *> Globals;
    SmallVector<const Constant *> Work;
    for (const Instruction &I : instructions(F)) {
      if (auto *C = dyn_cast<CallBase>(&I))
        Attrs(C->getAttributes());
      SmallVector<std::pair<unsigned, MDNode *>, 4> MD;
      I.getAllMetadataOtherThanDebugLoc(MD);
      for (auto &[K, N] : MD)
        if (K != LLVMContext::MD_loop && K != LLVMContext::MD_prof) {
          OS << K << "=";
          describe(N, OS);
          OS << "\n";
        }
      for (const Value *V : I.operands())
        if (auto *C = dyn_cast<Constant>(V))
          Work.push_back(C);
    }
    SmallPtrSet<const Constant *, 16> Seen;
    while (!Work.empty()) {
      const Constant *C = Work.pop_back_val();
      if (!Seen.insert(C).second || isa<Function>(C))
        continue;
      if (auto *G = dyn_cast<GlobalVariable>(C)) {
        Globals.insert(G);
        continue; // what it points to is only read through its text
      }
      for (const Value *V : C->operand_values())
        if (auto *X = dyn_cast<Constant>(V))
          Work.push_back(X);
    }
    for (const GlobalVariable *G : Globals) {
      OS << G->getName() << G->isConstant() << G->hasDefinitiveInitializer();
      if (G->hasInitializer())
        G->getInitializer()->print(OS); // names what it points to, no more
      OS << "\n";
    }
    return S;
  }
};

// The tracker numbers the values of a function anew only if it saw another one in between.
void lookAway(const Module &M, ModuleSlotTracker &Slots, bool AllMetadata, const Function &F) {
  if (Slots.getCurrentFunction() != &F)
    return;
  for (const Function &G : M)
    if (&G != &F) {
      Slots.incorporateFunction(G);
      return;
    }
  Slots.~ModuleSlotTracker(); // there is no other one
  new (&Slots) ModuleSlotTracker(&M, AllMetadata);
}

} // namespace

FunctionFingerprint::FunctionFingerprint(const Module &M, Scheme How) : M(M), How(How), Slots(&M, /*ShouldInitializeAllMetadata=*/How == Scheme::PareX86) {
  ModuleHeader = (How == Scheme::PareHints ? "pare.fingerprint.v1\n" : "evis.fp.v1\n") + M.getTargetTriple().str() + "\n" + M.getDataLayoutStr();
}

const std::string &FunctionFingerprint::own(const Function &F) const {
  if (auto It = OwnCache.find(&F); It != OwnCache.end())
    return It->second;
  Printer P{How, Slots, AttrCache, GlobalCache};
  SmallVector<const Function *, 8> Callees;
  std::string S;
  if (How == Scheme::PareX86)
    S = P.oldText(F);
  else
    S = (How == Scheme::Evis ? ModuleHeader + "\n" : std::string()) + P.text(F, Callees);
  DirectCallees[&F] = std::move(Callees);
  return OwnCache[&F] = sha256Hex(S);
}

namespace {

// F as `Own` says, and below it everything that it can reach, in the order of the names: the order of the module does not matter.
std::string together(const std::string &Head, const Function &F, const std::string &Own, ArrayRef<const Function *> Callees,
                     function_ref<std::pair<std::string, ArrayRef<const Function *>>(const Function &)> Ask) {
  std::map<std::string, std::string> Below;
  SmallPtrSet<const Function *, 32> Seen{&F};
  SmallVector<const Function *, 16> Work;
  auto Reach = [&](ArrayRef<const Function *> L) {
    for (const Function *H : L)
      if (Seen.insert(H).second)
        Work.push_back(H);
  };
  Reach(Callees);
  while (!Work.empty()) {
    const Function *G = Work.pop_back_val();
    auto [Print, More] = Ask(*G);
    Below[G->getName().str()] = Print;
    Reach(More);
  }
  std::string S = Head + Own;
  for (auto &[Name, D] : Below)
    S += "\n" + Name + " " + D;
  return sha256Hex(S);
}

} // namespace

std::string FunctionFingerprint::transitive(const Function &F, OptimizationLevel Level) const {
  const std::string Own = own(F);
  const SmallVector<const Function *, 8> Callees = DirectCallees[&F];
  SmallVector<const Function *, 8> Held; // the map may move its lists while it grows
  return together(ModuleHeader + "\nO" + std::to_string(int(Level)), F, Own, Callees, [&](const Function &G) {
    std::string S = own(G);
    Held = DirectCallees[&G];
    return std::make_pair(S, ArrayRef<const Function *>(Held));
  });
}

std::string FunctionFingerprint::passing(const Function &F, OptimizationLevel Level) const {
  // F as it is now. What was seen first stays for those that call it.
  std::optional<std::pair<std::string, SmallVector<const Function *, 8>>> First;
  if (auto It = OwnCache.find(&F); It != OwnCache.end())
    First.emplace(It->second, DirectCallees[&F]);
  forget(F);
  std::string S = transitive(F, Level);
  if (First) {
    OwnCache[&F] = std::move(First->first);
    DirectCallees[&F] = std::move(First->second);
  }
  return S;
}

void FunctionFingerprint::forget(const Function &F) const {
  OwnCache.erase(&F);
  DirectCallees.erase(&F);
  lookAway(M, Slots, How == Scheme::PareX86, F);
}

std::string FunctionFingerprint::moduleDigest(const Module &M) {
  std::string S;
  raw_string_ostream(S) << M;
  return sha256Hex(S);
}

// ---------------------------------------------------------------------------------------------------------------------
// The environment

namespace {

struct EngineWord {
  EngineBit Bit;
  const char *Word;
};
constexpr EngineWord kEngines[] = {
    {Engine_ClangGuard, "clang_guard"}, {Engine_Hints, "hints"},          {Engine_Vec, "vec"},          {Engine_Pixel, "pixel"},       {Engine_Seq, "seq"},
    {Engine_Parsers, "parsers"},        {Engine_VecPrefix, "vec_prefix"}, {Engine_AntiSlp, "anti_slp"}, {Engine_Contract, "contract"},
};

const char *wordOf(EngineBit E) {
  for (const EngineWord &X : kEngines)
    if (X.Bit == E)
      return X.Word;
  return "other";
}

void complain(StringRef Name, StringRef Word) { errs() << "evis: " << Name << ": nobody knows \"" << Word << "\", it is ignored\n"; }

uint32_t engines(StringRef Name, StringRef List, bool Families) {
  uint32_t R = 0;
  for (StringRef W : words(List)) {
    W = W.trim();
    if (W == "all") {
      R |= Engine_All;
      continue;
    }
    const auto *It = find_if(kEngines, [&](const EngineWord &X) { return W == X.Word; });
    if (It == std::end(kEngines)) {
      if (W != "none")
        complain(Name, W);
      continue;
    }
    R |= It->Bit;
    if (Families && It->Bit == Engine_Vec)
      R |= Engine_Pixel;
    if (Families && It->Bit == Engine_Seq)
      R |= Engine_Parsers | Engine_VecPrefix;
  }
  return R;
}

} // namespace

EvisConfig EvisConfig::read(function_ref<const char *(const char *)> Env) {
  EvisConfig C;
  auto New = [&](const char *Name) -> std::string { // set, but to nothing, is not set
    const char *V = Env(Name);
    return V ? V : "";
  };
  C.LegacyEnv = New("EVIS_LEGACY_ENV") != "0";
  auto Old = [&](const char *Name) { return C.LegacyEnv ? New(Name) : std::string(); };
  auto Set = [&](const char *Name, const char *Before) { // "1" is yes. The new name wins if it says anything
    std::string V = New(Name);
    return (V.empty() && Before ? Old(Before) : V) == "1";
  };

  C.Plan = New("EVIS_PLAN");
  C.Survey = New("EVIS_SURVEY");
  C.Log = New("EVIS_LOG");
  if (std::string V = New("EVIS_SURVEY_ENGINES"); !V.empty())
    C.SurveyEngines = engines("EVIS_SURVEY_ENGINES", V, false);
  if (std::string V = New("EVIS_ENGINES"); !V.empty())
    C.Engines = engines("EVIS_ENGINES", V, true);

  LegacyFiles &L = C.Legacy;
  L.Hints = {Old("PARE_HINTS_FILE"), Old("PARE_HINTS_RECORD"), Old("PARE_HINTS_STATS")};
  L.Lower = {Old("PARE_X86_PLAN"), Old("PARE_X86_SURVEY"), Old("PARE_X86_LOG")};
  L.Ext = {Old("PARE_X86_EXT_PLAN"), Old("PARE_X86_EXT_SURVEY"), Old("PARE_X86_EXT_LOG")};
  L.Pixel = {Old("PARE_PIXEL_PLAN"), Old("PARE_PIXEL_SURVEY"), Old("PARE_PIXEL_LOG")};
  L.Parsers = {Old("PARE_PARSERS_PLAN"), Old("PARE_PARSERS_SURVEY"), Old("PARE_PARSERS_LOG")};
  L.VecPrefix = {"", Old("PARE_VEC_SURVEY"), Old("PARE_VEC_LOG")};
  L.Guard = {Old("PARE_GUARD_PLAN"), Old("PARE_GUARD_DRAFT"), Old("PARE_GUARD_LOG")};
  L.AntiSlpLog = Old("PARE_HINTS_ANTISLP_LOG");

  ContractEnv &K = C.Contract;
  K.Mode = New("EVIS_CONTRACT_MODE");
  K.Out = New("EVIS_CONTRACT_OUT");
  K.Filter = New("EVIS_CONTRACT_FILTER");
  K.Flags = New("EVIS_CONTRACT_FLAGS");
  if (K.Out.empty() && !Old("PARE_CONTRACT_OUT").empty()) {
    K.Out = Old("PARE_CONTRACT_OUT");
    K.Legacy = true;
    if (K.Flags.empty()) {
      auto Add = [&](const std::string &X) { K.Flags += (K.Flags.empty() ? "" : ",") + X; };
      for (auto [Name, Word] : {std::make_pair("PARE_CONTRACT_CALLS", "calls"), std::make_pair("PARE_CONTRACT_UNDEF", "undef"), std::make_pair("PARE_CONTRACT_FLOAT", "float"),
                                std::make_pair("PARE_CONTRACT_BLOCKS", "blocks"), std::make_pair("PARE_CONTRACT_FUNCTION", "function"), std::make_pair("PARE_CONTRACT_LOCS", "locs"),
                                std::make_pair("PARE_CONTRACT_TEXT", "text")})
        if (Old(Name) == "1")
          Add(Word);
      for (auto [Name, Word] : {std::make_pair("PARE_CONTRACT_ACYCLIC", "acyclic="), std::make_pair("PARE_CONTRACT_BLOCKS_MIN", "blocks_min="), std::make_pair("PARE_CONTRACT_HOT", "hot=")})
        if (std::string V = Old(Name); !V.empty()) // the file comes last: its name may contain a comma
          Add(Word + V);
    }
  }

  VecPrefixEnv &P = C.VecPrefix;
  P.On = New("EVIS_VEC_PREFIX").empty() ? Old("PARE_VEC") == "1" && L.VecPrefix.Survey.empty() : New("EVIS_VEC_PREFIX") == "1";
  std::string Min = New("EVIS_VEC_PREFIX_MIN");
  if (Min.empty())
    Min = Old("PARE_VEC_MIN");
  if (uint64_t N; !Min.empty() && !StringRef(Min).getAsInteger(10, N) && N >= 1 && N <= 1u << 20)
    P.Min = N;
  P.Scalar = Set("EVIS_VEC_PREFIX_SCALAR", "PARE_VEC_SCALAR");
  const std::string Conv = New("EVIS_VEC_PREFIX_CC");
  P.OnlyC = (Conv.empty() ? Old("PARE_VEC_CC") : Conv) == "c";

  AntiSlpEnv &A = C.AntiSlp;
  if (std::string V = New("EVIS_ANTI_SLP"); !V.empty()) {
    if (V == "plan") {
      A.Mode = AntiSlpMode::Plan;
    } else if (V == "auto") {
      A.Mode = AntiSlpMode::Auto;
      A.Width32 = true;
    } else if (V != "off") {
      A.Width64 = A.Width32 = false;
      for (StringRef W : words(V)) {
        W = W.trim();
        A.Width64 |= W == "64";
        A.Width32 |= W == "32";
        if (W != "64" && W != "32")
          complain("EVIS_ANTI_SLP", W);
      }
      if (A.Width64 || A.Width32)
        A.Mode = AntiSlpMode::Auto;
      else
        A.Width64 = true; // as if it had not been set
    }
  } else if (!C.Plan.empty()) {
    A.Mode = AntiSlpMode::Plan;
  } else {
    const std::string Said = Old("PARE_HINTS_ANTISLP");
    const bool Usual = !L.Hints.Plan.empty() && L.Hints.Survey.empty() && Old("PARE_HINTS_PLACEBO") != "1";
    if (Said.empty() ? Usual : Said == "1")
      A.Mode = AntiSlpMode::Auto;
    A.Width32 = Old("PARE_HINTS_ANTISLP_WORDS") == "1";
  }

  HintsEnv &H = C.Hints;
  if (std::string V = New("EVIS_HINTS_FLAGS"); !V.empty()) {
    StringRef Rest = V;
    while (!Rest.empty()) {
      if (Rest.consume_front("trace=")) { // all that is left
        H.Trace = Rest.str();
        break;
      }
      StringRef W;
      std::tie(W, Rest) = Rest.split(',');
      W = W.trim();
      if (W == "assume")
        H.Assume = true;
      else if (W == "nocleanup")
        H.Cleanup = false;
      else if (W == "noversions")
        H.Versions = false;
      else if (W == "placebo")
        H.Placebo = true;
      else if (W == "vector=force")
        H.Vector = VectorMode::Force;
      else if (W == "vector=early")
        H.Vector = VectorMode::Early;
      else if (!W.empty())
        complain("EVIS_HINTS_FLAGS", W);
    }
  } else {
    auto Flag = [&](const char *Name, bool Else) {
      std::string S = Old(Name);
      return S.empty() ? Else : S == "1";
    };
    H.Assume = Flag("PARE_HINTS_ASSUME", false);
    H.Cleanup = Flag("PARE_HINTS_CLEANUP", true);
    H.Versions = Flag("PARE_HINTS_VERSIONS", true);
    H.Placebo = Flag("PARE_HINTS_PLACEBO", false);
    const std::string S = Old("PARE_HINTS_VECTOR");
    H.Vector = S == "force" ? VectorMode::Force : S == "early" ? VectorMode::Early : VectorMode::Off;
    H.Trace = Old("PARE_HINTS_TRACE");
  }

  if (std::string V = New("EVIS_CLANG_GUARD"); !V.empty()) {
    if (V == "draft")
      C.ClangGuard.Mode = GuardMode::Draft;
    else if (V == "plan")
      C.ClangGuard.Mode = GuardMode::Plan;
    else if (V != "off")
      complain("EVIS_CLANG_GUARD", V);
  } else if (!L.Guard.Plan.empty()) {
    C.ClangGuard.Mode = GuardMode::Plan;
  } else if (!L.Guard.Survey.empty()) {
    C.ClangGuard.Mode = GuardMode::Draft;
  }
  C.ClangGuard.All = Set("EVIS_CLANG_GUARD_ALL", "PARE_GUARD_ALL");

  C.KernelsEmit = New("EVIS_KERNELS_EMIT");
  if (C.KernelsEmit.empty())
    C.KernelsEmit = Old("PARE_X86_KERNELS");
  const std::string Fault = New("EVIS_FAULT_INJECT");
  C.FaultInject = Fault.empty() ? Old("PARE_HINTS_FAULT") == "1" || Old("PARE_VEC_FAULT") == "1" : Fault == "1";
  return C;
}

const EvisConfig &EvisConfig::get() {
  static const EvisConfig C = read([](const char *Name) -> const char * { return std::getenv(Name); });
  return C;
}

namespace {

const EvisConfig::LegacyPaths *oldPaths(const EvisConfig::LegacyFiles &L, EngineBit E) {
  switch (E) {
  case Engine_ClangGuard: return &L.Guard;
  case Engine_Hints: return &L.Hints;
  case Engine_Vec: return &L.Ext;
  case Engine_Pixel: return &L.Pixel;
  case Engine_Seq: return &L.Lower;
  case Engine_Parsers: return &L.Parsers;
  case Engine_VecPrefix: return &L.VecPrefix;
  default: return nullptr;
  }
}

} // namespace

bool EvisConfig::active() const {
  if (!Plan.empty() || !Survey.empty() || VecPrefix.On || AntiSlp.Mode != AntiSlpMode::Off || ClangGuard.Mode != GuardMode::Off || !Hints.Trace.empty())
    return true;
  if (!Contract.Out.empty() && Contract.Mode != "off")
    return true;
  for (const LegacyPaths *P : {&Legacy.Hints, &Legacy.Lower, &Legacy.Ext, &Legacy.Pixel, &Legacy.Parsers, &Legacy.VecPrefix, &Legacy.Guard})
    if (!P->Plan.empty() || !P->Survey.empty())
      return true;
  return false;
}

bool EvisConfig::surveys(EngineBit E) const {
  const LegacyPaths *P = oldPaths(Legacy, E);
  return (P && !P->Survey.empty()) || (!Survey.empty() && (SurveyEngines & E));
}

std::string EvisConfig::surveyPath(EngineBit E) const {
  if (const LegacyPaths *P = oldPaths(Legacy, E); P && !P->Survey.empty())
    return P->Survey;
  if (Survey.empty())
    return "";
  const bool File = E == Engine_Pixel || E == Engine_VecPrefix;
  const std::string Path = Survey + "/" + wordOf(E);
  if (std::error_code EC = sys::fs::create_directories(File ? Survey : Path))
    errs() << "evis: " << Path << ": " << EC.message() << "\n";
  return File ? Path + ".jsonl" : Path;
}

std::string EvisConfig::logPath(EngineBit E) const {
  if (!Log.empty())
    return Log;
  if (E == Engine_AntiSlp)
    return Legacy.AntiSlpLog;
  const LegacyPaths *P = oldPaths(Legacy, E);
  return P ? P->Log : "";
}

// ---------------------------------------------------------------------------------------------------------------------
// The log

void JsonLog::append(StringRef Path, StringRef Line) {
  if (Path.empty())
    return;
  const std::string Name = Path.str(), Text = Line.str() + "\n";
  int Fd;
  do
    Fd = ::open(Name.c_str(), O_CREAT | O_APPEND | O_WRONLY | O_CLOEXEC, 0644);
  while (Fd < 0 && errno == EINTR);
  ssize_t N = -1;
  if (Fd >= 0)
    do
      N = ::write(Fd, Text.data(), Text.size());
    while (N < 0 && errno == EINTR);
  if (N != ssize_t(Text.size()))
    errs() << "evis: cannot write " << Name << ": " << std::strerror(errno) << "\n";
  if (Fd >= 0)
    ::close(Fd);
}

void JsonLog::write(StringRef Path, json::Object O) {
  if (Path.empty())
    return;
  std::string S;
  raw_string_ostream(S) << json::Value(std::move(O));
  append(Path, S);
}

void JsonLog::entry(const Module &M, EngineBit E, const LoweringEntry &X, StringRef Action, StringRef Why) {
  const std::string Path = EvisConfig::get().logPath(E);
  if (Path.empty())
    return;
  // Who still reads the log of an old plugin knows its words.
  const std::string Kind = X.Origin == PlanOrigin::Evis ? X.Kind : X.paramStr("kind", X.Kind);
  write(Path, json::Object{{"module", json::fixUTF8(M.getModuleIdentifier())},
                           {"engine", wordOf(E)},
                           {"id", json::fixUTF8(X.Id)},
                           {"function", json::fixUTF8(X.Function)},
                           {"region", json::fixUTF8(X.Region)},
                           {"header", X.Header},
                           {"kind", json::fixUTF8(Kind)},
                           {"action", Action},
                           {"why", json::fixUTF8(Why)}});
}

// ---------------------------------------------------------------------------------------------------------------------
// One function

bool isFunctionEligible(const Function &F, bool AllowMinSize, bool AllowStrictFP) {
  if (F.isDeclaration() || F.hasAvailableExternallyLinkage() || F.hasOptNone() || F.isPresplitCoroutine() || F.hasFnAttribute(OutlinedAttr))
    return false;
  for (Attribute::AttrKind A : {Attribute::Naked, Attribute::NoImplicitFloat, Attribute::SanitizeAddress, Attribute::SanitizeHWAddress, Attribute::SanitizeMemory, Attribute::SanitizeThread,
                                Attribute::SanitizeMemTag, Attribute::SanitizeType, Attribute::SanitizeRealtime, Attribute::SanitizeNumericalStability, Attribute::SanitizeAllocToken})
    if (F.hasFnAttribute(A))
      return false;
  return (AllowMinSize || !F.hasFnAttribute(Attribute::MinSize)) && (AllowStrictFP || !F.hasFnAttribute(Attribute::StrictFP));
}

// ---------------------------------------------------------------------------------------------------------------------
// Leaving no trace

namespace {

template <typename... As> struct Caches {
  static unsigned of(Function &F, FunctionAnalysisManager &AM) {
    unsigned Bits = 0, I = 0;
    ((Bits |= unsigned(AM.getCachedResult<As>(F) != nullptr) << I++), ...);
    return Bits;
  }
  static void restore(Function &F, FunctionAnalysisManager &AM, unsigned Before) {
    PreservedAnalyses PA = PreservedAnalyses::all();
    const unsigned Extra = of(F, AM) & ~Before;
    unsigned I = 0;
    auto One = [&](auto Abandon) {
      if (Extra >> I++ & 1)
        Abandon();
    };
    (One([&] { PA.abandon<As>(); }), ...);
    if (Extra)
      AM.invalidate(F, PA);
  }
};
// `Used` of src/contract_internal.h, which this file must not include
using Watched = Caches<DominatorTreeAnalysis, LoopAnalysis, ScalarEvolutionAnalysis, MemorySSAAnalysis, AAManager, AssumptionAnalysis, BasicAA>;

} // namespace

unsigned AnalysisCacheGuard::cached(Function &F, FunctionAnalysisManager &FAM) { return Watched::of(F, FAM); }
void AnalysisCacheGuard::restore(Function &F, FunctionAnalysisManager &FAM, unsigned Before) { Watched::restore(F, FAM, Before); }

AnalysisCacheGuard::AnalysisCacheGuard(Function &F, FunctionAnalysisManager &FAM) : FAM(FAM) { watch(F); }
AnalysisCacheGuard::AnalysisCacheGuard(Module &M, FunctionAnalysisManager &FAM) : FAM(FAM) {
  for (Function &F : M)
    if (!F.isDeclaration())
      watch(F);
}
void AnalysisCacheGuard::watch(Function &F) { Before.push_back({&F, cached(F, FAM)}); }
AnalysisCacheGuard::~AnalysisCacheGuard() {
  for (auto &[F, Bits] : reverse(Before)) // a function can be there twice, and what counts is how it was the first time
    restore(*F, FAM, Bits);
}

namespace {
thread_local unsigned InternalDepth = 0; // pipelines that this plugin is putting together right now
} // namespace

InternalPipelineScope::InternalPipelineScope() { ++InternalDepth; }
InternalPipelineScope::~InternalPipelineScope() { --InternalDepth; }
bool InternalPipelineScope::active() { return InternalDepth != 0; }

} // namespace evis
