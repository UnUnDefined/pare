// evis_common.cpp - processor features, hashes, canonical JSON, fingerprints, the environment, the log and two small guards.
// evis_common.h says what each of them promises.

#include "evis_common.h"
#include "evis_digests.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/bit.h"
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
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif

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

namespace {

#if defined(__x86_64__) && defined(__GNUC__)
// Hardware SHA-NI compression (FIPS 180-4 SHA-256), dispatched only when the host CPU reports SHA + SSE4.1.
__attribute__((target("sha,sse4.1"))) void sha256CompressNI(uint32_t State[8], const uint8_t *Data, size_t Blocks) {
  const __m128i Swap = _mm_set_epi8(12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);
  __m128i S0 = _mm_set_epi32(int(State[0]), int(State[1]), int(State[4]), int(State[5]));
  __m128i S1 = _mm_set_epi32(int(State[2]), int(State[3]), int(State[6]), int(State[7]));
#define EVIS_SHA4(M, K0, K1, K2, K3)                                                    \
  do {                                                                                  \
    __m128i W = _mm_add_epi32((M), _mm_setr_epi32(int(K0), int(K1), int(K2), int(K3))); \
    S1 = _mm_sha256rnds2_epu32(S1, S0, W);                                              \
    S0 = _mm_sha256rnds2_epu32(S0, S1, _mm_shuffle_epi32(W, 0x0E));                     \
  } while (0)
#define EVIS_SHANEXT(A, B, C, D)                            \
  do {                                                      \
    (A) = _mm_sha256msg1_epu32((A), (B));                   \
    (A) = _mm_add_epi32((A), _mm_alignr_epi8((D), (C), 4)); \
    (A) = _mm_sha256msg2_epu32((A), (D));                   \
  } while (0)
  for (size_t I = 0; I < Blocks; ++I, Data += 64) {
    const __m128i Save0 = S0, Save1 = S1;
    __m128i M0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(Data + 0)), Swap);
    __m128i M1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(Data + 16)), Swap);
    __m128i M2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(Data + 32)), Swap);
    __m128i M3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(Data + 48)), Swap);
    EVIS_SHA4(M0, 0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u);
    EVIS_SHA4(M1, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u);
    EVIS_SHA4(M2, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u);
    EVIS_SHA4(M3, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u);
    EVIS_SHANEXT(M0, M1, M2, M3); EVIS_SHA4(M0, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu);
    EVIS_SHANEXT(M1, M2, M3, M0); EVIS_SHA4(M1, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau);
    EVIS_SHANEXT(M2, M3, M0, M1); EVIS_SHA4(M2, 0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u);
    EVIS_SHANEXT(M3, M0, M1, M2); EVIS_SHA4(M3, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u);
    EVIS_SHANEXT(M0, M1, M2, M3); EVIS_SHA4(M0, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u);
    EVIS_SHANEXT(M1, M2, M3, M0); EVIS_SHA4(M1, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u);
    EVIS_SHANEXT(M2, M3, M0, M1); EVIS_SHA4(M2, 0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u);
    EVIS_SHANEXT(M3, M0, M1, M2); EVIS_SHA4(M3, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u);
    EVIS_SHANEXT(M0, M1, M2, M3); EVIS_SHA4(M0, 0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u);
    EVIS_SHANEXT(M1, M2, M3, M0); EVIS_SHA4(M1, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u);
    EVIS_SHANEXT(M2, M3, M0, M1); EVIS_SHA4(M2, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u);
    EVIS_SHANEXT(M3, M0, M1, M2); EVIS_SHA4(M3, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u);
    S0 = _mm_add_epi32(S0, Save0);
    S1 = _mm_add_epi32(S1, Save1);
  }
#undef EVIS_SHANEXT
#undef EVIS_SHA4
  uint32_t Out0[4], Out1[4];
  _mm_storeu_si128(reinterpret_cast<__m128i *>(Out0), S0);
  _mm_storeu_si128(reinterpret_cast<__m128i *>(Out1), S1);
  State[0] = Out0[3], State[1] = Out0[2], State[2] = Out1[3], State[3] = Out1[2];
  State[4] = Out0[1], State[5] = Out0[0], State[6] = Out1[1], State[7] = Out1[0];
}

bool hasShaNI() {
  static const bool Yes = __builtin_cpu_supports("sha") && __builtin_cpu_supports("sse4.1");
  return Yes;
}
#else
bool hasShaNI() { return false; }
#endif

// Streaming SHA-256 with a 4 KiB L1 staging buffer and optional SHA-NI acceleration.
struct FastSha256 {
  bool UseNI = hasShaNI();
  SHA256 Fallback;
  uint32_t State[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  uint64_t TotalBytes = 0;
  uint8_t Buf[4096];
  size_t Pos = 0;

  void flushBlocks(const uint8_t *Data, size_t Bytes) {
    if (!Bytes)
      return;
#if defined(__x86_64__) && defined(__GNUC__)
    if (UseNI) {
      sha256CompressNI(State, Data, Bytes / 64);
      return;
    }
#endif
    Fallback.update(ArrayRef<uint8_t>(Data, Bytes));
  }

  void push(const void *Src, size_t Len) {
    const auto *P = static_cast<const uint8_t *>(Src);
    TotalBytes += Len;
    if (Pos + Len < sizeof(Buf)) {
      std::memcpy(Buf + Pos, P, Len);
      Pos += Len;
      return;
    }
    if (Pos) {
      const size_t Fill = sizeof(Buf) - Pos;
      std::memcpy(Buf + Pos, P, Fill);
      flushBlocks(Buf, sizeof(Buf));
      P += Fill;
      Len -= Fill;
      Pos = 0;
    }
    if (const size_t Bulk = Len & ~size_t(63)) {
      flushBlocks(P, Bulk);
      P += Bulk;
      Len -= Bulk;
    }
    if (Len) {
      std::memcpy(Buf, P, Len);
      Pos = Len;
    }
  }

  void push(StringRef S) { push(S.data(), S.size()); }
  void pushByte(char C) {
    ++TotalBytes;
    Buf[Pos++] = uint8_t(C);
    if (Pos == sizeof(Buf)) {
      flushBlocks(Buf, sizeof(Buf));
      Pos = 0;
    }
  }

  std::string hex() {
#if defined(__x86_64__) && defined(__GNUC__)
    if (UseNI) {
      const size_t Bulk = Pos & ~size_t(63);
      if (Bulk) {
        sha256CompressNI(State, Buf, Bulk / 64);
        Pos -= Bulk;
        if (Pos)
          std::memmove(Buf, Buf + Bulk, Pos);
      }
      uint8_t Pad[128] = {};
      std::memcpy(Pad, Buf, Pos);
      Pad[Pos] = 0x80;
      const size_t PadLen = Pos < 56 ? 64 : 128;
      const uint64_t Bits = TotalBytes * 8;
      for (unsigned I = 0; I < 8; ++I)
        Pad[PadLen - 1 - I] = uint8_t(Bits >> (8 * I));
      sha256CompressNI(State, Pad, PadLen / 64);
      uint8_t Digest[32];
      for (unsigned I = 0; I < 8; ++I) {
        Digest[4 * I + 0] = uint8_t(State[I] >> 24);
        Digest[4 * I + 1] = uint8_t(State[I] >> 16);
        Digest[4 * I + 2] = uint8_t(State[I] >> 8);
        Digest[4 * I + 3] = uint8_t(State[I]);
      }
      return toHex(ArrayRef<uint8_t>(Digest, 32), /*LowerCase=*/true);
    }
#endif
    if (Pos) {
      Fallback.update(ArrayRef<uint8_t>(Buf, Pos));
      Pos = 0;
    }
    auto D = Fallback.final();
    return toHex(ArrayRef<uint8_t>(D.data(), D.size()), /*LowerCase=*/true);
  }
};

} // namespace

std::string sha256Hex(StringRef Data) {
  FastSha256 H;
  H.push(Data);
  return H.hex();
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

// Removes standalone attribute-group references (` #0`, ` #12`) outside quotes so target-only attribute groups
// hash identically to functions without attributes when target attributes are stripped.
std::string withoutAttrRefs(StringRef S) {
  std::string R;
  R.reserve(S.size());
  bool Quoted = false;
  for (size_t I = 0; I < S.size(); ++I) {
    Quoted ^= S[I] == '"';
    if (!Quoted && S[I] == ' ' && I + 2 < S.size() && S[I + 1] == '#' && isDigit(S[I + 2])) {
      I += 2;
      while (I + 1 < S.size() && isDigit(S[I + 1]))
        ++I;
      continue;
    }
    R += S[I];
  }
  return R;
}

bool isTargetAttr(Attribute A) {
  if (A.isEnumAttribute() && A.getKindAsEnum() == Attribute::NonLazyBind)
    return true;
  if (!A.isStringAttribute())
    return false;
  const StringRef K = A.getKindAsString();
  return K == "target-cpu" || K == "target-features" || K == "tune-cpu";
}

struct Printer {
  Scheme How;
  ModuleSlotTracker &Slots;
  DenseMap<const void *, std::string> &AttrCache;
  DenseMap<const GlobalVariable *, std::string> &GlobalCache;
  bool TargetBlind = false;

  const std::string &attributes(AttributeList L) {
    std::string &S = AttrCache[L.getRawPointer()];
    if (S.empty()) {
      S = "attributes";
      for (unsigned I : L.indexes()) {
        const AttributeSet Set = L.getAttributes(I);
        if (!Set.hasAttributes())
          continue;
        if (!TargetBlind) {
          S += "\n" + std::to_string(I) + " " + Set.getAsString();
          continue;
        }
        std::string Line;
        for (Attribute A : Set) {
          if (isTargetAttr(A))
            continue;
          if (!Line.empty())
            Line += ' ';
          Line += A.getAsString();
        }
        if (!Line.empty())
          S += "\n" + std::to_string(I) + " " + Line;
      }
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
      std::string Clean = withoutNotes(Line);
      if (TargetBlind)
        Clean = withoutAttrRefs(Clean);
      plain(Clean, true, Out);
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

uint64_t prefixKey(StringRef S) {
  uint64_t K = 0;
  const size_t N = std::min<size_t>(S.size(), 8);
  for (size_t I = 0; I < N; ++I)
    K |= uint64_t(uint8_t(S[I])) << (56 - 8 * I);
  return K;
}

// Reusable per-thread index for large call graphs (e.g. deep call chains) without changing the frozen header.
// Invalidated on construction of a new FunctionFingerprint at the same address, on forget(), and on passing() restore.
struct TransitiveIndex {
  const FunctionFingerprint *Owner = nullptr;
  const Module *Mod = nullptr;
  FunctionFingerprint::Scheme How = FunctionFingerprint::Scheme::Evis;
  size_t FuncCount = 0;
  bool Usable = false;
  bool SccReady = false;
  bool SccFailed = false;
  uint32_t DeepQueries = 0;
  std::vector<const Function *> Funcs;
  DenseMap<const Function *, uint32_t> IdOf;
  std::vector<std::string> Lines;
  std::vector<SmallVector<uint32_t, 4>> Adj;
  std::vector<uint8_t> Ready;
  std::vector<uint32_t> Mark;
  uint32_t Gen = 0;

  // Dense sorted line buffer + SCC reachability bitsets for deep call graphs (bounded to <= 32 MiB).
  std::string FlatLines;
  std::vector<uint32_t> LineOff;
  std::vector<uint32_t> SccOf;
  std::vector<uint32_t> SccMinWord;
  std::vector<uint32_t> SccMaxWord;
  std::vector<uint64_t> SccReach;
  uint32_t Words = 0;

  void clearScc() {
    SccReady = false;
    SccFailed = false;
    DeepQueries = 0;
    FlatLines.clear();
    LineOff.clear();
    SccOf.clear();
    SccMinWord.clear();
    SccMaxWord.clear();
    SccReach.clear();
    Words = 0;
  }

  void invalidate(const FunctionFingerprint *FP) {
    if (Owner == FP) {
      Owner = nullptr;
      Mod = nullptr;
      FuncCount = 0;
      Usable = false;
      clearScc();
    }
  }

  void invalidateOne(const FunctionFingerprint *FP, const Function *F) {
    if (Owner != FP || !Usable)
      return;
    clearScc();
    auto It = IdOf.find(F);
    if (It == IdOf.end()) {
      invalidate(FP);
      return;
    }
    const uint32_t Id = It->second;
    if (Ready[Id]) {
      const StringRef Name = F->getName();
      const std::string &Line = Lines[Id];
      if (Line.size() < Name.size() + 2 || Line[0] != '\n' || StringRef(Line.data() + 1, Name.size()) != Name || Line[Name.size() + 1] != ' ') {
        invalidate(FP);
        return;
      }
      Ready[Id] = 0;
    }
  }

  bool build(const FunctionFingerprint *FP, const Module &M, FunctionFingerprint::Scheme S) {
    Owner = FP;
    Mod = &M;
    How = S;
    FuncCount = M.size();
    Usable = false;
    clearScc();
    Funcs.clear();
    IdOf.clear();
    Lines.clear();
    Adj.clear();
    Ready.clear();
    Mark.clear();
    Gen = 0;
    struct Named {
      uint64_t Key;
      const Function *Fn;
    };
    std::vector<Named> Sorted;
    Sorted.reserve(FuncCount);
    for (const Function &G : M)
      Sorted.push_back({prefixKey(G.getName()), &G});
    llvm::sort(Sorted, [](const Named &A, const Named &B) {
      return A.Key != B.Key ? A.Key < B.Key : A.Fn->getName() < B.Fn->getName();
    });
    for (size_t I = 1; I < Sorted.size(); ++I)
      if (Sorted[I - 1].Key == Sorted[I].Key && Sorted[I - 1].Fn->getName() == Sorted[I].Fn->getName())
        return false; // duplicate names: fall back to exact map-like deduplication
    const uint32_t N = uint32_t(Sorted.size());
    Funcs.resize(N);
    IdOf.reserve(N);
    for (uint32_t I = 0; I < N; ++I) {
      Funcs[I] = Sorted[I].Fn;
      IdOf[Sorted[I].Fn] = I;
    }
    Lines.resize(N);
    Adj.resize(N);
    Ready.assign(N, 0);
    Mark.assign(N, 0);
    Usable = true;
    return true;
  }

  // Iterative Tarjan SCC + dense bitset reachability + flat sorted line packing.
  template <typename EnsureFn> bool buildSccReach(EnsureFn &&Ensure) {
    const uint32_t N = uint32_t(Funcs.size());
    if (N == 0 || N > 16384) {
      SccFailed = true;
      return false;
    }
    for (uint32_t I = 0; I < N; ++I)
      if (!Ensure(I)) {
        SccFailed = true;
        return false;
      }
    std::vector<uint32_t> Disc(N, 0), Low(N, 0);
    std::vector<uint8_t> OnStack(N, 0);
    SccOf.assign(N, ~uint32_t(0));
    std::vector<uint32_t> TarjanStack;
    TarjanStack.reserve(N);
    struct Frame {
      uint32_t U;
      uint32_t Edge;
    };
    std::vector<Frame> Dfs;
    Dfs.reserve(N);
    std::vector<uint32_t> SccMembers;
    SccMembers.reserve(N);
    std::vector<uint32_t> SccStart;
    SccStart.reserve(N + 1);
    uint32_t Timer = 0;

    for (uint32_t Start = 0; Start < N; ++Start) {
      if (Disc[Start])
        continue;
      Disc[Start] = Low[Start] = ++Timer;
      TarjanStack.push_back(Start);
      OnStack[Start] = 1;
      Dfs.push_back({Start, 0});
      while (!Dfs.empty()) {
        Frame &Top = Dfs.back();
        const uint32_t U = Top.U;
        const auto &Edges = Adj[U];
        if (Top.Edge < Edges.size()) {
          const uint32_t V = Edges[Top.Edge++];
          if (!Disc[V]) {
            Disc[V] = Low[V] = ++Timer;
            TarjanStack.push_back(V);
            OnStack[V] = 1;
            Dfs.push_back({V, 0});
          } else if (OnStack[V]) {
            Low[U] = std::min(Low[U], Disc[V]);
          }
          continue;
        }
        Dfs.pop_back();
        if (!Dfs.empty()) {
          const uint32_t P = Dfs.back().U;
          Low[P] = std::min(Low[P], Low[U]);
        }
        if (Low[U] == Disc[U]) {
          const uint32_t SccId = uint32_t(SccStart.size());
          SccStart.push_back(uint32_t(SccMembers.size()));
          for (;;) {
            const uint32_t W = TarjanStack.back();
            TarjanStack.pop_back();
            OnStack[W] = 0;
            SccOf[W] = SccId;
            SccMembers.push_back(W);
            if (W == U)
              break;
          }
        }
      }
    }
    const uint32_t NumSccs = uint32_t(SccStart.size());
    SccStart.push_back(uint32_t(SccMembers.size()));
    Words = (N + 63u) / 64u;
    if (uint64_t(NumSccs) * uint64_t(Words) > 4u * 1024u * 1024u) {
      SccFailed = true;
      return false;
    }
    size_t TotalLen = 0;
    for (uint32_t I = 0; I < N; ++I)
      TotalLen += Lines[I].size();
    if (TotalLen > uint64_t(UINT32_MAX)) {
      SccFailed = true;
      return false;
    }
    FlatLines.clear();
    FlatLines.reserve(TotalLen);
    LineOff.resize(N + 1);
    for (uint32_t I = 0; I < N; ++I) {
      LineOff[I] = uint32_t(FlatLines.size());
      FlatLines.append(Lines[I]);
    }
    LineOff[N] = uint32_t(FlatLines.size());

    SccReach.assign(size_t(NumSccs) * size_t(Words), 0);
    SccMinWord.assign(NumSccs, Words);
    SccMaxWord.assign(NumSccs, 0);
    for (uint32_t S = 0; S < NumSccs; ++S) {
      uint64_t *Dst = &SccReach[size_t(S) * size_t(Words)];
      uint32_t MinW = Words, MaxW = 0;
      for (uint32_t K = SccStart[S]; K < SccStart[S + 1]; ++K) {
        const uint32_t U = SccMembers[K];
        const uint32_t W = U >> 6;
        Dst[W] |= uint64_t(1) << (U & 63u);
        MinW = std::min(MinW, W);
        MaxW = std::max(MaxW, W);
      }
      for (uint32_t K = SccStart[S]; K < SccStart[S + 1]; ++K) {
        const uint32_t U = SccMembers[K];
        for (uint32_t To : Adj[U]) {
          const uint32_t T = SccOf[To];
          if (T == S)
            continue;
          const uint64_t *Src = &SccReach[size_t(T) * size_t(Words)];
          const uint32_t Lo = SccMinWord[T], Hi = SccMaxWord[T];
          for (uint32_t W = Lo; W <= Hi; ++W)
            Dst[W] |= Src[W];
          MinW = std::min(MinW, Lo);
          MaxW = std::max(MaxW, Hi);
        }
      }
      SccMinWord[S] = MinW;
      SccMaxWord[S] = MaxW;
    }
    SccReady = true;
    return true;
  }
};

thread_local TransitiveIndex TIdx;

} // namespace

FunctionFingerprint::FunctionFingerprint(const Module &M, Scheme How) : M(M), How(How), Slots(&M, /*ShouldInitializeAllMetadata=*/How == Scheme::PareX86) {
  TIdx.invalidate(this);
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

namespace detail {

// Target-blind per-function fingerprint for Turn callees (P19a): hashes semantic promises (`nsw`, `assume`, `!range`,
// `noalias`, `noundef`, etc.) while stripping target-cpu / target-features / tune-cpu so identical x86-64 callees
// share warm Turn digests across count and wall builds.
struct CalleeFingerprint {
  mutable ModuleSlotTracker Slots;
  mutable DenseMap<const void *, std::string> AttrCache;
  mutable DenseMap<const GlobalVariable *, std::string> GlobalCache;
  mutable DenseMap<const Function *, std::string> OwnCache;
  std::string ModuleHeader;

  explicit CalleeFingerprint(const Module &M)
      : Slots(&M, /*ShouldInitializeAllMetadata=*/false),
        ModuleHeader("evis.fp.v1\n" + M.getTargetTriple().str() + "\n" + M.getDataLayoutStr()) {}
};

struct CalleeFingerprintDeleter {
  void operator()(CalleeFingerprint *P) const;
};

void CalleeFingerprintDeleter::operator()(CalleeFingerprint *P) const { delete P; }

std::unique_ptr<CalleeFingerprint, CalleeFingerprintDeleter> makeCalleeFingerprint(const Module &M) {
  return std::unique_ptr<CalleeFingerprint, CalleeFingerprintDeleter>(new CalleeFingerprint(M));
}

const std::string &calleeFingerprintOwn(CalleeFingerprint &FP, const Function &F) {
  if (auto It = FP.OwnCache.find(&F); It != FP.OwnCache.end())
    return It->second;
  Printer P{Scheme::Evis, FP.Slots, FP.AttrCache, FP.GlobalCache, /*TargetBlind=*/true};
  SmallVector<const Function *, 8> Callees;
  std::string S = FP.ModuleHeader + "\n" + P.text(F, Callees);
  return FP.OwnCache[&F] = sha256Hex(S);
}

} // namespace detail

std::string FunctionFingerprint::transitive(const Function &F, OptimizationLevel Level) const {
  const std::string &Own = own(F);
  auto HashSlow = [&]() -> std::string {
    struct Item {
      uint64_t Key;
      const char *Name;
      uint32_t NameLen;
      const char *Digest;
    };
    SmallVector<Item, 32> Below;
    SmallPtrSet<const Function *, 32> Seen{&F};
    SmallVector<const Function *, 32> Work;
    auto Reach = [&](ArrayRef<const Function *> L) {
      for (const Function *H : L)
        if (Seen.insert(H).second)
          Work.push_back(H);
    };
    Reach(DirectCallees.find(&F)->second);
    while (!Work.empty()) {
      const Function *G = Work.pop_back_val();
      const std::string &Print = own(*G);
      const StringRef Name = G->getName();
      Below.push_back({prefixKey(Name), Name.data(), uint32_t(Name.size()), Print.data()});
      Reach(DirectCallees.find(G)->second);
    }
    llvm::sort(Below, [](const Item &A, const Item &B) {
      return A.Key != B.Key ? A.Key < B.Key : StringRef(A.Name, A.NameLen) < StringRef(B.Name, B.NameLen);
    });
    FastSha256 H;
    H.push(ModuleHeader);
    H.push("\nO");
    H.push(std::to_string(int(Level)));
    H.push(Own);
    for (size_t I = 0; I < Below.size(); ++I) {
      if (I + 1 < Below.size() && Below[I].Key == Below[I + 1].Key &&
          StringRef(Below[I].Name, Below[I].NameLen) == StringRef(Below[I + 1].Name, Below[I + 1].NameLen))
        continue;
      H.pushByte('\n');
      H.push(Below[I].Name, Below[I].NameLen);
      H.pushByte(' ');
      H.push(Below[I].Digest, 64);
    }
    return H.hex();
  };

  if (TIdx.Owner != this || TIdx.Mod != &M || TIdx.How != How || TIdx.FuncCount != M.size()) {
    // Only build the module-wide sorted index once a module is large enough to benefit.
    if (M.size() <= 128 || !TIdx.build(this, M, How))
      return HashSlow();
  }
  if (!TIdx.Usable)
    return HashSlow();
  auto RootIt = TIdx.IdOf.find(&F);
  if (RootIt == TIdx.IdOf.end())
    return HashSlow();
  const uint32_t Root = RootIt->second;
  auto Ensure = [&](uint32_t Id) -> bool {
    if (TIdx.Ready[Id])
      return true;
    const Function *G = TIdx.Funcs[Id];
    const std::string &Print = own(*G);
    const StringRef Name = G->getName();
    std::string &Line = TIdx.Lines[Id];
    Line.clear();
    Line.reserve(Name.size() + Print.size() + 2);
    Line.push_back('\n');
    Line.append(Name.data(), Name.size());
    Line.push_back(' ');
    Line.append(Print.data(), Print.size());
    auto &Edges = TIdx.Adj[Id];
    Edges.clear();
    for (const Function *Callee : DirectCallees.find(G)->second) {
      auto It = TIdx.IdOf.find(Callee);
      if (It == TIdx.IdOf.end())
        return false;
      Edges.push_back(It->second);
    }
    TIdx.Ready[Id] = 1;
    return true;
  };
  auto HashFromScc = [&]() -> std::string {
    FastSha256 H;
    H.push(ModuleHeader);
    H.push("\nO");
    H.push(std::to_string(int(Level)));
    H.push(Own);
    const uint32_t S = TIdx.SccOf[Root];
    const uint64_t *Bits = &TIdx.SccReach[size_t(S) * size_t(TIdx.Words)];
    const uint32_t MinW = TIdx.SccMinWord[S], MaxW = TIdx.SccMaxWord[S];
    const uint32_t RootW = Root >> 6;
    const uint64_t RootMask = ~(uint64_t(1) << (Root & 63u));
    uint32_t RunStart = 0, RunEnd = 0;
    auto FlushRun = [&]() {
      if (RunStart < RunEnd)
        H.push(TIdx.FlatLines.data() + TIdx.LineOff[RunStart], TIdx.LineOff[RunEnd] - TIdx.LineOff[RunStart]);
      RunStart = RunEnd = 0;
    };
    for (uint32_t W = MinW; W <= MaxW; ++W) {
      uint64_t Mask = Bits[W];
      if (W == RootW)
        Mask &= RootMask;
      if (!Mask) {
        FlushRun();
        continue;
      }
      const uint32_t Base = W << 6;
      if (Mask == ~uint64_t(0)) {
        if (RunStart == RunEnd)
          RunStart = Base;
        RunEnd = Base + 64u;
        continue;
      }
      while (Mask) {
        const uint32_t Lo = uint32_t(llvm::countr_zero(Mask));
        const uint64_t Shifted = Mask >> Lo;
        const uint32_t Len = Shifted == ~uint64_t(0) ? 64u - Lo : uint32_t(llvm::countr_one(Shifted));
        const uint32_t A = Base + Lo, B = A + Len;
        if (RunStart == RunEnd) {
          RunStart = A;
          RunEnd = B;
        } else if (A == RunEnd) {
          RunEnd = B;
        } else {
          FlushRun();
          RunStart = A;
          RunEnd = B;
        }
        Mask = (Lo + Len >= 64u) ? 0 : (Mask & (~uint64_t(0) << (Lo + Len)));
      }
    }
    FlushRun();
    return H.hex();
  };
  if (TIdx.SccReady)
    return HashFromScc();
  if (!Ensure(Root))
    return HashSlow();
  if (++TIdx.Gen == 0) {
    std::fill(TIdx.Mark.begin(), TIdx.Mark.end(), 0);
    TIdx.Gen = 1;
  }
  const uint32_t Gen = TIdx.Gen;
  TIdx.Mark[Root] = Gen;
  SmallVector<uint32_t, 64> Work;
  uint32_t MinId = uint32_t(TIdx.Funcs.size()), MaxId = 0, Count = 0;
  for (uint32_t To : TIdx.Adj[Root])
    if (TIdx.Mark[To] != Gen) {
      TIdx.Mark[To] = Gen;
      Work.push_back(To);
    }
  while (!Work.empty()) {
    const uint32_t U = Work.pop_back_val();
    if (!Ensure(U))
      return HashSlow();
    MinId = std::min(MinId, U);
    MaxId = std::max(MaxId, U);
    ++Count;
    for (uint32_t To : TIdx.Adj[U])
      if (TIdx.Mark[To] != Gen) {
        TIdx.Mark[To] = Gen;
        Work.push_back(To);
      }
  }
  if (Count >= 64 && !TIdx.SccFailed && ++TIdx.DeepQueries >= 2 && TIdx.buildSccReach(Ensure))
    return HashFromScc();
  FastSha256 H;
  H.push(ModuleHeader);
  H.push("\nO");
  H.push(std::to_string(int(Level)));
  H.push(Own);
  if (Count) {
    for (uint32_t I = MinId; I <= MaxId; ++I)
      if (TIdx.Mark[I] == Gen && I != Root)
        H.push(TIdx.Lines[I]);
  }
  return H.hex();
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
    TIdx.invalidateOne(this, &F);
  }
  return S;
}

void FunctionFingerprint::forget(const Function &F) const {
  OwnCache.erase(&F);
  DirectCallees.erase(&F);
  TIdx.invalidateOne(this, &F);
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
