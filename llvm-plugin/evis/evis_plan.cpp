// evis_plan.cpp - reads evis_plan.json (evis.plan.v1) and the plans of the six older plugins. A plan is believed completely or not at all.
//
// The rules are those of verify_plan in tools/evis_opt/plan_schema.py. plan_sha256 leaves two things open, and both are closed here as there:
//   * the "arbiter" block has to be word for word that of this version
//   * an entry that was moved over the border between two sections keeps its digest and its place in the row. So every section asks for its own
//     fields, and an entry that has a field which only belongs to another section is refused
// The digests find damage and edits. They are no signature.

#include "evis_common.h"
#include "evis_digests.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/ConvertUTF.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include <climits>
#include <set>
#include <tuple>

using namespace llvm;

namespace evis {

namespace {

constexpr const char kSchema[] = "evis.plan.v1";
constexpr const char kPolicy[] = "exclusive_per_loop";
constexpr const char *kTieBreak[] = {"seq_crc_fold", "seq_crc32c", "seq_limbs", "seq_adler4", "seq_hex_decode",  "seq_hex_encode", "vec_pixel",
                                     "vec_lanes",    "vec_copy",   "seq_parser_bits", "seq_parser_run", "seq_scan", "seq_vec_prefix"};
constexpr unsigned kParserWays = 4; // so many seq_parser_run share a loop if they read the same byte
constexpr int64_t kPixelMin = 16;

bool isHash(StringRef S) {
  return S.size() == 64 && all_of(S, [](char C) { return isDigit(C) || (C >= 'a' && C <= 'f'); });
}

// ---------------------------------------------------------------------------------------------------------------------
// What a json::Value no longer shows. LLVM takes the last one of two equal keys, turns numbers that are too large into doubles, reads 1.0 as 1 and half
// of a surrogate pair as U+FFFD. Python refuses all of these, and so has to be sure that both have read the same.
// It also reads a correct pair wrongly where bit 16 is set twice (\ud840\udc00 is U+20000, LLVM says U+10000), so pairs are written out for it.

class Strict {
  StringRef S;
  size_t I = 0, Copied = 0;

public:
  std::string Why;
  std::string Plain; // the same JSON without surrogate pairs

  explicit Strict(StringRef S) : S(S) {}
  bool run() {
    if (!value(0))
      return false;
    blank();
    Plain += S.substr(Copied);
    return I == S.size() || no("something behind the end");
  }

private:
  bool no(const Twine &W) {
    if (Why.empty())
      Why = (W + " (byte " + Twine(I) + ")").str();
    return false;
  }
  void blank() {
    while (I < S.size() && StringRef(" \t\r\n").contains(S[I]))
      ++I;
  }
  bool eat(char C) {
    blank();
    if (I >= S.size() || S[I] != C)
      return false;
    ++I;
    return true;
  }

  bool value(unsigned Depth) {
    if (Depth > 64)
      return no("nested too deeply");
    blank();
    if (I >= S.size())
      return no("it ends too early");
    std::string Text;
    switch (S[I]) {
    case '"':
      return string(Text);
    case '[':
      ++I;
      if (eat(']'))
        return true;
      do
        if (!value(Depth + 1))
          return false;
      while (eat(','));
      return eat(']') || no("a list without an end");
    case '{': {
      ++I;
      if (eat('}'))
        return true;
      StringSet<> Keys;
      do {
        blank();
        Text.clear();
        if (!string(Text))
          return false;
        if (!Keys.insert(Text).second)
          return no("the same key twice in one object: " + Text);
        if (!eat(':'))
          return no("a key without a value");
        if (!value(Depth + 1))
          return false;
      } while (eat(','));
      return eat('}') || no("an object without an end");
    }
    default:
      break;
    }
    for (StringRef W : {"true", "false", "null"})
      if (S.substr(I).starts_with(W)) {
        I += W.size();
        return true;
      }
    return number();
  }

  bool number() {
    const size_t From = I;
    while (I < S.size() && (isAlnum(S[I]) || S[I] == '-' || S[I] == '+' || S[I] == '.'))
      ++I;
    const StringRef Word = S.slice(From, I);
    StringRef Digits = Word;
    Digits.consume_front("-");
    int64_t Signed;
    uint64_t Unsigned;
    if (Digits.empty() || !all_of(Digits, isDigit) || (Digits.size() > 1 && Digits[0] == '0'))
      return no("not an integer: " + Word.take_front(40));
    if (Word.getAsInteger(10, Signed) && Word.getAsInteger(10, Unsigned))
      return no("an integer that does not fit into 64 bits");
    return true;
  }

  bool unit(unsigned &U) { // behind \u
    if (I + 4 > S.size() || S.substr(I, 4).getAsInteger(16, U) || !all_of(S.substr(I, 4), isHexDigit))
      return no("not four hex digits");
    I += 4;
    return true;
  }

  bool string(std::string &Out) {
    if (I >= S.size() || S[I] != '"')
      return no("not a string");
    for (++I; I < S.size();) {
      const char C = S[I++];
      if (C == '"')
        return true;
      if (uint8_t(C) < 0x20)
        return no("a control character in a string");
      if (C != '\\') {
        Out += C;
        continue;
      }
      if (I >= S.size())
        break;
      const char E = S[I++];
      switch (E) {
      case '"': case '\\': case '/': Out += E; break;
      case 'b': Out += '\b'; break;
      case 'f': Out += '\f'; break;
      case 'n': Out += '\n'; break;
      case 'r': Out += '\r'; break;
      case 't': Out += '\t'; break;
      case 'u': {
        const size_t Start = I - 2;
        unsigned U, Low;
        if (!unit(U))
          return false;
        if (U >= 0xd800 && U < 0xe000) {
          if (U >= 0xdc00 || !S.substr(I).starts_with("\\u"))
            return no("half of a surrogate pair");
          I += 2;
          if (!unit(Low))
            return false;
          if (Low < 0xdc00 || Low >= 0xe000)
            return no("half of a surrogate pair");
          U = 0x10000 + ((U - 0xd800) << 10) + (Low - 0xdc00);
        }
        char Buffer[UNI_MAX_UTF8_BYTES_PER_CODE_POINT], *P = Buffer;
        if (!ConvertCodePointToUTF8(U, P))
          return no("not a character");
        Out.append(Buffer, P);
        if (U >= 0x10000) {
          Plain += S.slice(Copied, Start);
          Plain.append(Buffer, P);
          Copied = I;
        }
        break;
      }
      default:
        return no("an escape that JSON does not have");
      }
    }
    return no("a string without an end");
  }
};

// ---------------------------------------------------------------------------------------------------------------------
// The fields of an entry, section by section: FIELDS of plan_schema.py

enum class Want { Hash, Word, AnyWord, Int, List, Map, Hook, Engine };
struct Field {
  const char *Name;
  Want What;
};
struct Section {
  const char *Name;
  ArrayRef<Field> Fields; // besides "proof" and "sha256", which all have
};

constexpr Field kGuardFields[] = {{"id", Want::Word}, {"module_sha256", Want::Hash}, {"function", Want::Word}, {"header", Want::Int}, {"draft_sha256", Want::Hash}, {"noalias", Want::List}};
constexpr Field kHintFields[] = {{"id", Want::Word}, {"module", Want::Word}, {"function", Want::Word}, {"hook", Want::Hook}, {"ir_sha256", Want::Hash}, {"blocks", Want::Int}, {"hints", Want::List}};
constexpr Field kPixelFields[] = {{"formula", Want::Word}, {"asm", Want::Word}, {"min", Want::Int}};
constexpr Field kLoweringFields[] = {{"id", Want::Word},        {"engine", Want::Engine},  {"kind", Want::Word},  {"function", Want::Word}, {"region", Want::Word},
                                     {"hook", Want::Hook},      {"ir_sha256", Want::Hash}, {"header", Want::Int}, {"priority", Want::Int},  {"params", Want::Map}};
constexpr Field kSlpFields[] = {{"id", Want::Word}, {"function", Want::Word}, {"hook", Want::Hook}, {"ir_sha256", Want::AnyWord}, {"header", Want::Int}, {"widths", Want::List}, {"mode", Want::Word}};

const Section kSections[] = { // in the order in which plan_sha256 takes them
    {"stage0_clang_guards", kGuardFields}, {"stage1_hints", kHintFields}, {"pixel_kernels", kPixelFields}, {"stage2_lowering", kLoweringFields}, {"stage3_anti_slp", kSlpFields}};

bool hasField(const Section &S, StringRef Name) {
  return any_of(S.Fields, [&](const Field &F) { return Name == F.Name; });
}

const char *misfit(const json::Value *V, Want W) { // what it should be, or null if it is
  auto Text = [&] { return V ? V->getAsString() : std::nullopt; };
  switch (W) {
  case Want::Hash: return Text() && isHash(*Text()) ? nullptr : "64 hex digits";
  case Want::Word: return Text() && !Text()->trim().empty() ? nullptr : "text";
  case Want::AnyWord: return Text() ? nullptr : "text, maybe empty";
  case Want::Int: return V && V->getAsInteger() ? nullptr : "an integer";
  case Want::List: return V && V->getAsArray() ? nullptr : "a list";
  case Want::Map: return V && V->getAsObject() ? nullptr : "an object";
  case Want::Hook: return Text() && (*Text() == HookOptimizerEarly || *Text() == HookVectorizerStart) ? nullptr : "one of optimizer_early, vectorizer_start";
  case Want::Engine: return Text() && (*Text() == "vec" || *Text() == "seq") ? nullptr : "one of vec, seq";
  }
  return "something else";
}

unsigned rankOf(ArrayRef<std::string> TieBreak, StringRef Kind) { // seq_crc32c_step is a kind that the list does not name. It comes last
  return unsigned(std::distance(TieBreak.begin(), find(TieBreak, Kind)));
}

bool isKind(StringRef Engine, StringRef Kind) {
  if (Engine == "vec")
    return Kind == "vec_lanes" || Kind == "vec_copy" || Kind == "vec_pixel";
  // The first five have no name in kTieBreak and come last. That list stands in every plan, so it stays as it is.
  return Kind == "seq_crc32c_step" || Kind == "seq_subset_scan" || Kind == "seq_varint_decode" || Kind == "seq_bitbuf_refill" || Kind == "seq_bitclosed" || (Kind.starts_with("seq_") && is_contained(kTieBreak, Kind));
}

// What the plan has to say about a loop of the kinds that came last. Whether it is true of the loop is for the engine to find out.
const char *badParams(StringRef Kind, const json::Object &P) {
  if (Kind == "seq_bitclosed") {
    const StringRef Form = P.getString("form").value_or("");
    const bool KnownForm = Form == "select_blsr_mask" || Form == "select_bitscan" ||
                           Form == "unary_l1" || Form == "unary_l0" || Form == "unary_t1" || Form == "unary_t0" ||
                           Form == "unary_idx_l1" || Form == "unary_idx_l0" || Form == "unary_idx_t1" || Form == "unary_idx_t0";
    const auto W = P.getInteger("width");
    if (!KnownForm)
      return "params: no such closed-form bit-manipulation form";
    if (!W || (*W != 32 && *W != 64))
      return "params: width is not 32 or 64";
    return misfit(P.get("kernel"), Want::Hash) ? "params: kernel hash is missing or malformed" : nullptr;
  }
  if (Kind != "seq_subset_scan" && Kind != "seq_varint_decode" && Kind != "seq_bitbuf_refill")
    return nullptr;
  auto Words = [&](StringRef Key) { // a list of texts
    const json::Array *A = P.getArray(Key);
    return A && all_of(*A, [](const json::Value &V) { return V.getAsString().has_value(); });
  };
  const size_t Loads = Kind == "seq_bitbuf_refill" && P.getString("form").value_or("") == "msb_skew" ? 2 : 1; // there a turn reads two bytes
  if (!Words("loads") || P.getArray("loads")->size() != Loads)
    return Loads == 1 ? "params: loads is not one load" : "params: loads is not two loads";
  if (P.getInteger("min").value_or(0) < 1)
    return "params: min is less than 1";
  if (Kind == "seq_varint_decode")
    return misfit(P.get("sink"), Want::Word) || misfit(P.get("width"), Want::Int) || misfit(P.get("kernel"), Want::Hash) ? "params: sink, width or the hash of the kernel is missing" : nullptr;
  if (Kind == "seq_bitbuf_refill") {
    const StringRef Form = P.getString("form").value_or(""), Goal = P.getString("goal").value_or("");
    if (Form != "msb" && Form != "msb_top" && Form != "lsb" && Form != "msb_skew")
      return "params: no such form of a bit buffer";
    if (Goal != "fixed" && Goal != "value" && Goal != "left")
      return "params: no such goal";
    return misfit(P.get("offset"), Want::Int) || misfit(P.get("kernel"), Want::Hash) ? "params: offset or the hash of the kernel is missing" : nullptr;
  }
  if (misfit(P.get("set"), Want::Hash) || misfit(P.get("class"), Want::Word) || !Words("tables"))
    return "params: set, class or tables is missing";
  const StringRef Copy = P.getString("copy").value_or("");
  if (Copy != "none" && Copy != "copy1" && Copy != "widen1to4")
    return "params: no such way to copy";
  return Copy == "widen1to4" && misfit(P.get("widen"), Want::Word) ? "params: the kernel that widens has no name" : nullptr;
}

std::vector<std::string> tieBreak() { return {std::begin(kTieBreak), std::end(kTieBreak)}; }

// ---------------------------------------------------------------------------------------------------------------------
// Hints: `Manifest` of pare_hints.cpp. Whatever stands in a plan, every operation has to be defined for all inputs

std::optional<int> within(std::optional<int64_t> V, int64_t Below) {
  if (!V || *V < 0 || *V >= Below || *V > INT32_MAX)
    return std::nullopt;
  return int(*V);
}
constexpr int64_t kAny = int64_t(INT32_MAX) + 1;

bool hintOp(const json::Object &O, int64_t Blocks, std::vector<HintOp> &Before) {
  static const std::map<StringRef, std::pair<HintOp::Code, unsigned>> Known{
      {"const", {HintOp::Const, 0}}, {"arg", {HintOp::Arg, 0}},   {"value", {HintOp::Outer, 0}}, {"add", {HintOp::Add, 2}},   {"sub", {HintOp::Sub, 2}},   {"mul", {HintOp::Mul, 2}},
      {"and", {HintOp::And, 2}},     {"or", {HintOp::Or, 2}},     {"xor", {HintOp::Xor, 2}},     {"umin", {HintOp::UMin, 2}}, {"umax", {HintOp::UMax, 2}}, {"smin", {HintOp::SMin, 2}},
      {"smax", {HintOp::SMax, 2}},   {"shl", {HintOp::Shl, 2}},   {"lshr", {HintOp::LShr, 2}},   {"udiv", {HintOp::UDiv, 2}}, {"urem", {HintOp::URem, 2}}, {"eq", {HintOp::Eq, 2}},
      {"ult", {HintOp::ULt, 2}},     {"ule", {HintOp::ULe, 2}},   {"slt", {HintOp::SLt, 2}},     {"sle", {HintOp::SLe, 2}},   {"zext", {HintOp::ZExt, 1}}, {"sext", {HintOp::SExt, 1}},
      {"trunc", {HintOp::Trunc, 1}}, {"not", {HintOp::Not, 1}},   {"ite", {HintOp::Ite, 3}}};
  auto What = O.getString("op");
  auto Width = O.getInteger("w");
  auto It = What ? Known.find(*What) : Known.end();
  if (It == Known.end() || !Width || *Width < 1 || *Width > 64)
    return false;
  HintOp X;
  X.What = It->second.first;
  X.Width = unsigned(*Width);
  if (X.What == HintOp::Const) {
    auto V = O.getString("v");
    if (!V || V->getAsInteger(10, X.Value) || (X.Width < 64 && X.Value >> X.Width))
      return false;
  } else if (X.What == HintOp::Arg || X.What == HintOp::Outer) {
    auto At = within(O.getInteger("at"), kAny), Block = within(O.getInteger("block"), Blocks);
    if (!At || (X.What == HintOp::Outer && !Block))
      return false;
    X.At = *At;
    X.Block = X.What == HintOp::Outer ? *Block : -1;
  } else {
    const json::Array *A = O.getArray("a");
    if (!A || A->size() != It->second.second)
      return false;
    for (const json::Value &V : *A) {
      auto N = within(V.getAsInteger(), int64_t(Before.size()));
      if (!N)
        return false;
      X.Args.push_back(*N);
    }
    auto W = [&](unsigned I) { return Before[size_t(X.Args[I])].Width; };
    const HintOp &Last = Before[size_t(X.Args.back())];
    if (X.What == HintOp::ZExt || X.What == HintOp::SExt ? W(0) >= X.Width : X.What == HintOp::Trunc ? W(0) <= X.Width : false)
      return false;
    if (X.What >= HintOp::Add && X.What <= HintOp::URem && (W(0) != X.Width || W(1) != X.Width))
      return false;
    if (X.What >= HintOp::Eq && X.What <= HintOp::SLe && (X.Width != 1 || W(0) != W(1)))
      return false;
    if ((X.What == HintOp::Not && W(0) != X.Width) || (X.What == HintOp::Ite && (W(0) != 1 || W(1) != X.Width || W(2) != X.Width)))
      return false;
    if ((X.What == HintOp::Shl || X.What == HintOp::LShr) && (Last.What != HintOp::Const || Last.Value >= X.Width))
      return false;
    if ((X.What == HintOp::UDiv || X.What == HintOp::URem) && (Last.What != HintOp::Const || !Last.Value))
      return false;
  }
  Before.push_back(std::move(X));
  return true;
}

bool hintTable(const json::Object &H, int64_t Blocks, HintItem &Y) {
  auto At = within(H.getInteger("at"), kAny), Width = within(H.getInteger("w"), 65);
  const json::Object *Of = H.getObject("of");
  const json::Array *Values = H.getArray("values");
  if (!At || !Width || !*Width || !Of || !hintOp(*Of, Blocks, Y.Guard) || !Values)
    return false;
  const HintOp &Number = Y.Guard[0];
  if ((Number.What != HintOp::Arg && Number.What != HintOp::Outer) || Number.Width > 8 || Values->size() != size_t(1) << Number.Width)
    return false;
  Y.At = *At;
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

bool hintVersion(const json::Object &H, int64_t Blocks, HintItem &Y) {
  const json::Array *Ways = H.getArray("ways"), *Ops = H.getArray("guard");
  if (!Ways || Ways->empty() || !Ops || Ops->empty() || Ops->size() > 200)
    return false;
  std::set<std::pair<int, int>> Twice; // a way can be closed once
  for (const json::Value &X : *Ways) {
    const json::Object *W = X.getAsObject();
    if (!W)
      return false;
    auto From = within(W->getInteger("block"), Blocks), To = within(W->getInteger("to"), Blocks);
    auto Tests = W->getString("tests");
    if (!From || !To || !Tests || !Twice.insert({*From, *To}).second)
      return false;
    Y.Ways.push_back({*From, *To, Tests->str()});
  }
  for (const json::Value &X : *Ops)
    if (!X.getAsObject() || !hintOp(*X.getAsObject(), Blocks, Y.Guard))
      return false;
  if (const json::Value *F = H.get("first")) { // whatever it says, a test that fails early leads to the old loop, and that one is always right
    auto N = within(F->getAsInteger(), int64_t(Y.Guard.size()));
    if (!N || Y.Guard[size_t(*N)].Width != 1)
      return false;
    Y.First = *N;
  }
  return Y.Guard.back().Width == 1;
}

// The hints of one function. False if one of them is malformed.
bool hintItems(const json::Array &List, int64_t Blocks, std::vector<HintItem> &Out) {
  std::set<std::pair<int, int>> Twice;
  for (const json::Value &X : List) {
    const json::Object *H = X.getAsObject();
    if (!H)
      return false;
    auto Id = H->getString("id"), Kind = H->getString("kind"), Tests = H->getString("tests");
    auto Block = within(H->getInteger("block"), Blocks);
    const json::Array *Needs = H->getArray("requires");
    if (!Id || Id->trim().empty() || !Kind || !Tests || !Block || !Needs)
      return false;
    // A fact that holds only under a condition is good for one thing, a copy of a loop behind a test of that condition.
    if (*Kind == "version" ? Needs->size() != 1 || (*Needs)[0].getAsString().value_or("") != "guard" : !Needs->empty())
      return false;
    HintItem Y;
    Y.Id = Id->str();
    Y.Tests = Tests->str();
    Y.Block = *Block;
    if (*Kind == "edge") {
      auto To = within(H->getInteger("to"), Blocks);
      if (!To || !Twice.insert({*Block, *To}).second)
        return false;
      Y.Kind = HintItem::Edge;
      Y.To = *To;
    } else if (*Kind == "bit") {
      auto At = within(H->getInteger("at"), kAny);
      auto Value = H->getBoolean("value");
      if (!At || !Value)
        return false;
      Y.Kind = HintItem::Bit;
      Y.At = *At;
      Y.Value = *Value;
    } else if (*Kind == "table") {
      Y.Kind = HintItem::Table;
      if (!hintTable(*H, Blocks, Y))
        return false;
    } else if (*Kind == "version") {
      Y.Kind = HintItem::Version;
      Y.Requires.push_back("guard");
      if (!H->getObject("loop") || !hintVersion(*H, Blocks, Y))
        return false;
    } else {
      return false;
    }
    if (const json::Object *L = H->getObject("loop")) {
      auto Header = within(L->getInteger("header"), Blocks), Depth = within(L->getInteger("depth"), kAny);
      if (!Header || !Depth || !*Depth)
        return false;
      Y.Header = *Header;
      Y.Depth = *Depth;
    }
    Out.push_back(std::move(Y));
  }
  return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// The arbiter and the index

using Many = StringMap<std::vector<unsigned>>;
using One = StringMap<unsigned>;

// Who gets the loop, if several entries want the same one. An old plan has no priorities, so there the kind decides.
void index(EvisPlan &P, Many &LoweringOf, Many &HintsOf, Many &AntiSlpOf, One &GuardOf, One &PixelOf) {
  LoweringOf.clear(), HintsOf.clear(), AntiSlpOf.clear(), GuardOf.clear(), PixelOf.clear();
  std::vector<LoweringEntry> &All = P.Stage2Lowering;
  auto Better = [&](unsigned A, unsigned B) {
    const LoweringEntry &X = All[A], &Y = All[B];
    return std::make_tuple(-X.Priority, rankOf(P.Arbiter.TieBreak, X.Kind), A) < std::make_tuple(-Y.Priority, rankOf(P.Arbiter.TieBreak, Y.Kind), B);
  };
  std::map<std::tuple<StringRef, StringRef, int64_t>, std::vector<unsigned>> Loops;
  for (unsigned I = 0; I < All.size(); ++I) {
    All[I].Rejected.clear();
    Loops[{All[I].Function, All[I].Hook, All[I].Header}].push_back(I);
    LoweringOf[All[I].Function].push_back(I);
  }
  for (auto &[Loop, Mine] : Loops) {
    llvm::sort(Mine, Better);
    const LoweringEntry &First = All[Mine[0]];
    unsigned Ways = 1;
    for (unsigned I : drop_begin(Mine)) {
      LoweringEntry &X = All[I];
      const bool Shares = First.Kind == "seq_parser_run" && X.Kind == First.Kind && X.Origin == First.Origin && X.paramStrList("loads") == First.paramStrList("loads");
      if (Shares && Ways < kParserWays)
        ++Ways;
      else
        X.Rejected = Shares ? "too many ways through one loop" : "the arbiter gave this loop to " + First.Id;
    }
  }
  for (auto &X : LoweringOf)
    llvm::sort(X.second, [&](unsigned A, unsigned B) {
      if (All[A].Rejected.empty() != All[B].Rejected.empty())
        return All[A].Rejected.empty();
      return Better(A, B);
    });
  for (unsigned I = 0; I < P.Stage1Hints.size(); ++I)
    HintsOf[P.Stage1Hints[I].Function].push_back(I);
  for (unsigned I = 0; I < P.Stage3AntiSlp.size(); ++I)
    AntiSlpOf[P.Stage3AntiSlp[I].Function].push_back(I);
  for (unsigned I = 0; I < P.Stage0ClangGuards.size(); ++I)
    GuardOf.try_emplace(P.Stage0ClangGuards[I].Id, I);
  for (unsigned I = 0; I < P.PixelKernels.size(); ++I)
    PixelOf.try_emplace(P.PixelKernels[I].Formula, I);
}

std::string pixelName(StringRef Asm) { return "evis_pixel_" + sha256Hex(Asm).substr(0, 16); }

// ---------------------------------------------------------------------------------------------------------------------
// evis.plan.v1

// One entry of section S into its list. What is wrong with it, or nothing.
std::string take(const Section &S, const json::Object &E, EvisPlan &P) {
  for (const Field &F : S.Fields)
    if (const char *Should = misfit(E.get(F.Name), F.What))
      return std::string(F.Name) + (E.get(F.Name) ? " is not " + std::string(Should) : " is missing");
  for (auto &[K, V] : E) {
    const StringRef Key = K;
    if (Key == "proof" || Key == "sha256" || hasField(S, Key))
      continue;
    for (const Section &Other : kSections)
      if (hasField(Other, Key))
        return (Key + " belongs to " + Other.Name).str();
  }
  if (misfit(E.get("proof"), Want::Word))
    return "no proof";
  if (misfit(E.get("sha256"), Want::Hash))
    return "no sha256";
  const std::string Text = canonicalJson(json::Value(json::Object(E)));
  if (Text.empty() || sha256Hex(Text) != *E.getString("sha256"))
    return "sha256 does not match: the entry was changed";

  auto Str = [&](StringRef K) { return E.getString(K)->str(); };
  auto Int = [&](StringRef K) { return *E.getInteger(K); };
  const std::string Proof = Str("proof"), Sha = Str("sha256");
  const StringRef Name = S.Name;
  if (Name == "stage0_clang_guards") {
    ClangGuardEntry X;
    X.Id = Str("id"), X.ModuleSha256 = Str("module_sha256"), X.Function = Str("function"), X.DraftSha256 = Str("draft_sha256");
    X.Proof = Proof, X.Sha256 = Sha, X.Header = Int("header");
    for (const json::Value &V : *E.getArray("noalias")) {
      auto N = within(V.getAsInteger(), kAny);
      if (!N || is_contained(X.NoAlias, *N))
        return "noalias is not a list of parameters";
      X.NoAlias.push_back(*N);
    }
    P.Stage0ClangGuards.push_back(std::move(X));
  } else if (Name == "stage1_hints") {
    HintPlan X;
    X.Id = Str("id"), X.Module = Str("module"), X.Function = Str("function"), X.Hook = Str("hook"), X.IrSha256 = Str("ir_sha256");
    X.Proof = Proof, X.Sha256 = Sha;
    const auto Blocks = within(Int("blocks"), kAny);
    const json::Array &List = *E.getArray("hints");
    if (!Blocks || !*Blocks || List.empty() || !hintItems(List, *Blocks, X.Hints))
      return "a malformed hint";
    X.Blocks = *Blocks;
    P.Stage1Hints.push_back(std::move(X));
  } else if (Name == "pixel_kernels") {
    PixelKernelEntry X;
    X.Formula = Str("formula"), X.Asm = Str("asm"), X.Min = Int("min"), X.Proof = Proof, X.Sha256 = Sha;
    if (X.Min < kPixelMin)
      return "min is less than 16";
    if (any_of(P.PixelKernels, [&](const PixelKernelEntry &Y) { return Y.Formula == X.Formula; }))
      return "a second kernel for the same formula";
    X.Name = pixelName(X.Asm);
    P.PixelKernels.push_back(std::move(X));
  } else if (Name == "stage2_lowering") {
    LoweringEntry X;
    X.Id = Str("id"), X.Engine = Str("engine"), X.Kind = Str("kind"), X.Function = Str("function"), X.Region = Str("region"), X.Hook = Str("hook");
    X.IrSha256 = Str("ir_sha256"), X.Proof = Proof, X.Sha256 = Sha, X.Header = Int("header"), X.Priority = Int("priority");
    if (!isKind(X.Engine, X.Kind))
      return "engine " + X.Engine + " has no kind " + X.Kind;
    X.Params = *E.getObject("params");
    if (const char *Why = badParams(X.Kind, X.Params))
      return Why;
    P.Stage2Lowering.push_back(std::move(X));
  } else {
    AntiSlpEntry X;
    X.Id = Str("id"), X.Function = Str("function"), X.Hook = Str("hook"), X.IrSha256 = Str("ir_sha256"), X.Mode = Str("mode");
    X.Proof = Proof, X.Sha256 = Sha, X.Header = Int("header");
    if (!X.IrSha256.empty() && !isHash(X.IrSha256))
      return "ir_sha256 is neither empty nor 64 hex digits";
    for (const json::Value &V : *E.getArray("widths")) {
      auto N = V.getAsInteger();
      if (!N || (*N != 32 && *N != 64) || is_contained(X.Widths, unsigned(*N)))
        return "widths is not made of 32 and 64";
      X.Widths.push_back(unsigned(*N));
    }
    const bool W32 = is_contained(X.Widths, 32u), W64 = is_contained(X.Widths, 64u);
    if (X.Mode != (W32 && W64 ? "suppress_32_64" : W32 ? "suppress_32" : W64 ? "suppress_64" : "nothing"))
      return "mode does not go with widths";
    P.Stage3AntiSlp.push_back(std::move(X));
  }
  return "";
}

std::string read(StringRef Text, EvisPlan &P) {
  Strict Scan(Text);
  if (!Scan.run())
    return "not a plan: " + Scan.Why;
  auto V = json::parse(Scan.Plain);
  if (!V)
    return "not JSON: " + toString(V.takeError());
  const json::Object *O = V->getAsObject();
  if (!O)
    return "the plan is not an object";
  for (auto &[K, X] : *O) {
    const StringRef Key = K;
    if (Key != "schema" && Key != "version" && Key != "digests" && Key != "arbiter" && none_of(kSections, [&](const Section &S) { return Key == S.Name; }))
      return ("unknown, and covered by no digest: " + Key).str();
  }
  if (O->getString("schema").value_or("") != kSchema)
    return std::string("schema is not ") + kSchema;
  if (O->getInteger("version").value_or(0) != 1)
    return "version is not 1";
  P.Schema = kSchema;
  P.Version = 1;

  const json::Object *A = O->getObject("arbiter");
  const json::Array *Ties = A ? A->getArray("tie_break") : nullptr;
  if (!Ties || A->size() != 2 || A->getString("policy").value_or("") != kPolicy || Ties->size() != std::size(kTieBreak) ||
      !std::equal(Ties->begin(), Ties->end(), std::begin(kTieBreak), [](const json::Value &X, const char *Y) { return X.getAsString().value_or("") == Y; }))
    return "arbiter: not the policy of this version, and no digest covers it";
  P.Arbiter.Policy = kPolicy;
  P.Arbiter.TieBreak = tieBreak();

  const json::Object *D = O->getObject("digests");
  if (!D || D->size() != 3)
    return "digests: vec_source, seq_kernels and plan_sha256 have to be 64 hex digits each";
  for (auto [Key, To] : {std::make_pair("vec_source", &P.Digests.VecSource), std::make_pair("seq_kernels", &P.Digests.SeqKernels), std::make_pair("plan_sha256", &P.Digests.PlanSha256)}) {
    if (misfit(D->get(Key), Want::Hash))
      return "digests: vec_source, seq_kernels and plan_sha256 have to be 64 hex digits each";
    *To = D->getString(Key)->str();
  }

  std::string All = P.Digests.VecSource + "\n" + P.Digests.SeqKernels + "\n";
  for (const Section &S : kSections) {
    const json::Value *List = O->get(S.Name);
    if (!List)
      continue; // counts as empty
    if (!List->getAsArray())
      return std::string(S.Name) + " is not a list";
    StringSet<> Ids;
    unsigned N = 0;
    for (const json::Value &X : *List->getAsArray()) {
      const json::Object *E = X.getAsObject();
      const std::string At = std::string(S.Name) + "[" + std::to_string(N++) + "]";
      if (!E)
        return At + ": not an object";
      if (std::string Why = take(S, *E, P); !Why.empty())
        return At + ": " + Why;
      if (auto Id = E->getString("id"); Id && !Ids.insert(*Id).second)
        return At + ": this id is used twice";
      All += E->getString("sha256")->str() + "\n";
    }
  }
  if (sha256Hex(All) != P.Digests.PlanSha256)
    return "plan_sha256 does not match: an entry, their order or a kernel digest was changed";

  for (const LoweringEntry &X : P.Stage2Lowering) {
    if (X.Engine == "vec" && X.Kind != "vec_pixel" && P.Digests.VecSource != evisVecSourceKey())
      return X.Id + " was proved for another version of the vector engine";
    if (X.Engine == "seq" && X.Kind != "seq_vec_prefix" && P.Digests.SeqKernels != evisSeqKernelDigest())
      return X.Id + " was proved for other kernels than the ones in this plugin";
  }
  return "";
}

void empty(EvisPlan &P) {
  P.Stage0ClangGuards.clear(), P.Stage1Hints.clear(), P.PixelKernels.clear(), P.Stage2Lowering.clear(), P.Stage3AntiSlp.clear();
}

void refuse(EvisPlan &P, std::string Why) {
  empty(P);
  P.Error = std::move(Why);
  errs() << "evis: " << P.Path << ": plan refused, nothing is changed: " << P.Error << "\n";
}

// ---------------------------------------------------------------------------------------------------------------------
// Plans of the older plugins, by their own rules

// `canonical` of pare_x86_lower.cpp: "key=value" lines in the order of the keys, without the digest itself
std::string oldText(const json::Object &O) {
  std::vector<std::string> Lines;
  for (auto &[K, V] : O) {
    if (StringRef(K) == "digest")
      continue;
    std::string S = StringRef(K).str() + "=";
    if (auto X = V.getAsString())
      S += X->str();
    else if (auto N = V.getAsInteger())
      S += std::to_string(*N);
    else
      S += "?";
    Lines.push_back(S + "\n");
  }
  llvm::sort(Lines);
  return join(Lines, "");
}

std::string oldKernels(const json::Object &O, PlanOrigin Origin, EvisPlan &P) {
  if (Origin == PlanOrigin::LegacyExt)
    return "plans of pare_x86_ext name the hash of that plugin's source, which is not in this library. Plan anew with evis";
  static const std::map<StringRef, const char *> Lower{{"scan", "seq_scan"},     {"limbs", "seq_limbs"},     {"hex_decode", "seq_hex_decode"},  {"hex_encode", "seq_hex_encode"},
                                                       {"adler4", "seq_adler4"}, {"crc32c", "seq_crc32c"}, {"crc32c_step", "seq_crc32c_step"}, {"crc_fold", "seq_crc_fold"}};
  static const std::map<StringRef, const char *> Parsers{{"run", "seq_parser_run"}, {"bits", "seq_parser_bits"}};
  const bool IsLower = Origin == PlanOrigin::LegacyLower;
  const std::string Kernels = IsLower ? legacySeqLowerDigest() : legacySeqParsersDigest();
  const json::Array *Entries = O.getArray("entries");
  if (!Entries || O.getInteger("version").value_or(0) != 1)
    return "the plan has another format";
  if (O.getString("kernels").value_or("") != Kernels)
    return "the plan was made for other kernels than the ones in this plugin";
  std::string All = Kernels + "\n";
  for (const json::Value &V : *Entries) {
    const json::Object *E = V.getAsObject();
    if (!E || sha256Hex(oldText(*E)) != E->getString("digest").value_or(""))
      return "an entry was changed after it was proved";
    auto Str = [&](StringRef K) { return E->getString(K).value_or("").str(); };
    LoweringEntry X;
    X.Sha256 = Str("digest"), X.Function = Str("function"), X.IrSha256 = Str("ir"), X.Region = Str("region"), X.Proof = Str("proof");
    X.Hook = IsLower ? Str("hook") : HookOptimizerEarly;
    X.Engine = "seq";
    X.Header = E->getInteger("header").value_or(-1);
    X.Origin = Origin;
    X.Id = X.Region + "/" + Str("kind");
    All += X.Sha256 + "\n";
    if (X.Proof.empty())
      return "an entry has no proof";
    const auto &Kinds = IsLower ? Lower : Parsers;
    const std::string Kind = Str("kind");
    auto It = Kinds.find(Kind);
    if (It == Kinds.end())
      return "no such kind of rewrite: " + Kind;
    X.Kind = It->second;
    X.Params = *E;
    if (auto Turn = E->getString("turn")) {
      X.Params["turn_sha256"] = Turn->str();
      X.Params.erase("turn");
    }
    P.Stage2Lowering.push_back(std::move(X));
  }
  return sha256Hex(All) == O.getString("digest").value_or("") ? "" : "the list of entries was changed";
}

std::string oldPixel(const json::Object &O, EvisPlan &P) {
  const json::Array *Entries = O.getArray("kernels");
  if (!Entries || O.getInteger("version").value_or(0) != 1)
    return "the plan has another format";
  for (const json::Value &V : *Entries) {
    const json::Object *E = V.getAsObject();
    auto Str = [&](StringRef K) { return E ? E->getString(K).value_or("").str() : std::string(); };
    PixelKernelEntry X;
    X.Formula = Str("formula"), X.Asm = Str("asm"), X.Proof = Str("proof"), X.Sha256 = Str("digest");
    X.Min = E ? E->getInteger("min").value_or(0) : 0;
    X.Origin = PlanOrigin::LegacyPixel;
    if (X.Formula.empty() || X.Asm.empty() || X.Proof.empty() || X.Min < kPixelMin)
      return "an entry has no formula, kernel or proof";
    if (sha256Hex(X.Formula + "\n" + X.Asm + "\n" + X.Proof + "\n" + std::to_string(X.Min)) != X.Sha256)
      return "an entry was changed after it was proved";
    X.Name = pixelName(X.Asm);
    // The old plugin took the last one of two entries for one formula.
    erase_if(P.PixelKernels, [&](const PixelKernelEntry &Y) { return Y.Formula == X.Formula; });
    P.PixelKernels.push_back(std::move(X));
  }
  return "";
}

std::string oldHints(const json::Object &O, std::string Text, EvisPlan &P) {
  if (O.getString("schema").value_or("") != "pare.opt_hints.v1")
    return "unknown schema";
  const std::string Sum = O.getString("sha256").value_or("").str();
  const size_t At = Text.find(Sum); // the sum is that of the file with 64 zeros in its place
  if (Sum.size() != 64 || At == std::string::npos)
    return "no checksum";
  Text.replace(At, 64, std::string(64, '0'));
  if (sha256Hex(Text) != Sum)
    return "the checksum is wrong";
  const json::Array *Functions = O.getArray("functions");
  if (!Functions)
    return "malformed entry";
  for (const json::Value &V : *Functions) {
    const json::Object *F = V.getAsObject();
    auto Module = F ? F->getString("module") : std::nullopt, Name = F ? F->getString("function") : std::nullopt, Print = F ? F->getString("fingerprint") : std::nullopt;
    const json::Array *Hints = F ? F->getArray("hints") : nullptr;
    auto Blocks = F ? within(F->getInteger("blocks"), kAny) : std::nullopt;
    HintPlan X;
    if (!Module || !Name || !Print || Print->size() != 64 || !Blocks || !*Blocks || !Hints || !hintItems(*Hints, *Blocks, X.Hints))
      return "malformed entry";
    X.Module = Module->str(), X.Function = Name->str(), X.IrSha256 = Print->str(), X.Blocks = *Blocks;
    X.Id = X.Function;
    X.Proof = X.Sha256 = Sum; // the old plugin knew the sum of the file and no more. Hook stays empty: such a plan is good at both places
    X.Origin = PlanOrigin::LegacyHints;
    P.Stage1Hints.push_back(std::move(X));
  }
  if (P.Digests.PlanSha256.empty())
    P.Digests.PlanSha256 = Sum;
  return "";
}

std::string oldGuard(const json::Object &O, EvisPlan &P) {
  const json::Array *Loops = O.getArray("loops");
  if (!Loops || O.getInteger("version").value_or(0) != 1)
    return "the plan has another format";
  const std::string Module = O.getString("module").value_or("").str(); // the pass compares it with the module at hand
  std::string All = Module + "\n";
  for (const json::Value &V : *Loops) {
    const json::Object *E = V.getAsObject();
    const json::Array *Params = E ? E->getArray("noalias") : nullptr;
    if (!Params || !E->getString("id") || !E->getString("digest") || E->getString("proof").value_or("").empty())
      return "an entry without a proof";
    ClangGuardEntry X;
    X.Id = E->getString("id")->str(), X.DraftSha256 = X.Sha256 = E->getString("digest")->str(), X.Proof = E->getString("proof")->str();
    X.Function = StringRef(X.Id).rsplit('#').first.str();
    X.ModuleSha256 = Module;
    X.Header = E->getInteger("header").value_or(-1);
    X.Origin = PlanOrigin::LegacyGuard;
    All += X.Id + " " + X.DraftSha256 + " " + X.Proof;
    for (const json::Value &N : *Params) {
      X.NoAlias.push_back(N.getAsInteger().value_or(-1));
      All += " " + std::to_string(X.NoAlias.back());
    }
    All += "\n";
    P.Stage0ClangGuards.push_back(std::move(X));
  }
  return sha256Hex(All) == O.getString("digest").value_or("") ? "" : "the plan was changed after it was proved";
}

std::string readOld(StringRef Text, PlanOrigin Origin, EvisPlan &P) {
  auto V = json::parse(Text);
  if (!V) {
    consumeError(V.takeError());
    return "the plan is not JSON";
  }
  const json::Object *O = V->getAsObject();
  if (!O)
    return "the plan has another format";
  switch (Origin) {
  case PlanOrigin::LegacyLower:
  case PlanOrigin::LegacyExt:
  case PlanOrigin::LegacyParsers: return oldKernels(*O, Origin, P);
  case PlanOrigin::LegacyPixel: return oldPixel(*O, P);
  case PlanOrigin::LegacyHints: return oldHints(*O, Text.str(), P);
  case PlanOrigin::LegacyGuard: return oldGuard(*O, P);
  case PlanOrigin::Evis: break;
  }
  return "not a plan of an old plugin";
}

template <typename T> void append(std::vector<T> &To, std::vector<T> &&From) { To.insert(To.end(), std::make_move_iterator(From.begin()), std::make_move_iterator(From.end())); }

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// PlanLoader and EvisPlan

EvisPlan PlanLoader::parse(StringRef Text, StringRef Path) {
  EvisPlan P;
  P.Path = Path.str();
  if (std::string Why = read(Text, P); !Why.empty())
    refuse(P, std::move(Why));
  index(P, P.LoweringOf, P.HintsOf, P.AntiSlpOf, P.GuardOf, P.PixelOf);
  return P;
}

EvisPlan PlanLoader::load(StringRef Path) {
  auto File = MemoryBuffer::getFile(Path, /*IsText=*/false, /*RequiresNullTerminator=*/false);
  if (File)
    return parse((*File)->getBuffer(), Path);
  EvisPlan P;
  P.Path = Path.str();
  refuse(P, "the plan cannot be read: " + File.getError().message());
  return P;
}

EvisPlan PlanLoader::loadLegacy(PlanOrigin Origin, StringRef Path) {
  EvisPlan P;
  P.Path = Path.str();
  P.Arbiter.Policy = kPolicy;
  P.Arbiter.TieBreak = tieBreak();
  auto File = MemoryBuffer::getFile(Path, /*IsText=*/false, /*RequiresNullTerminator=*/false);
  std::string Why = File ? readOld((*File)->getBuffer(), Origin, P) : "the plan cannot be read";
  if (!Why.empty())
    refuse(P, std::move(Why));
  index(P, P.LoweringOf, P.HintsOf, P.AntiSlpOf, P.GuardOf, P.PixelOf);
  return P;
}

const EvisPlan &PlanLoader::get() {
  static const EvisPlan Mine = [] {
    const EvisConfig &C = EvisConfig::get();
    if (!C.Plan.empty())
      return load(C.Plan);
    // Each old plan stands for itself, as it did when each had a plugin of its own: one that is refused takes no other along.
    EvisPlan All;
    std::string Error;
    All.Arbiter.Policy = kPolicy;
    All.Arbiter.TieBreak = tieBreak();
    const EvisConfig::LegacyFiles &L = C.Legacy;
    for (auto [Origin, Path] : {std::make_pair(PlanOrigin::LegacyLower, &L.Lower.Plan), std::make_pair(PlanOrigin::LegacyExt, &L.Ext.Plan), std::make_pair(PlanOrigin::LegacyPixel, &L.Pixel.Plan),
                                std::make_pair(PlanOrigin::LegacyParsers, &L.Parsers.Plan), std::make_pair(PlanOrigin::LegacyHints, &L.Hints.Plan), std::make_pair(PlanOrigin::LegacyGuard, &L.Guard.Plan)}) {
      if (Path->empty())
        continue;
      EvisPlan P = loadLegacy(Origin, *Path);
      if (Error.empty())
        Error = P.Error;
      All.Path += (All.Path.empty() ? "" : ",") + *Path;
      append(All.Stage0ClangGuards, std::move(P.Stage0ClangGuards));
      if (All.Digests.PlanSha256.empty() && !P.Digests.PlanSha256.empty())
        All.Digests.PlanSha256 = P.Digests.PlanSha256;
      append(All.Stage1Hints, std::move(P.Stage1Hints));
      append(All.PixelKernels, std::move(P.PixelKernels));
      append(All.Stage2Lowering, std::move(P.Stage2Lowering));
    }
    if (All.empty())
      All.Error = Error;
    index(All, All.LoweringOf, All.HintsOf, All.AntiSlpOf, All.GuardOf, All.PixelOf);
    return All;
  }();
  return Mine;
}

SmallVector<const LoweringEntry *, 4> EvisPlan::lowering(StringRef Function, StringRef Hook) const {
  SmallVector<const LoweringEntry *, 4> R;
  if (auto It = LoweringOf.find(Function); It != LoweringOf.end())
    for (unsigned I : It->second)
      if (Stage2Lowering[I].Hook == Hook)
        R.push_back(&Stage2Lowering[I]);
  return R;
}

SmallVector<const HintPlan *, 1> EvisPlan::hints(StringRef Module, StringRef Function) const {
  SmallVector<const HintPlan *, 1> R;
  if (auto It = HintsOf.find(Function); It != HintsOf.end())
    for (unsigned I : It->second)
      if (Stage1Hints[I].Module == Module)
        R.push_back(&Stage1Hints[I]);
  return R;
}

const ClangGuardEntry *EvisPlan::guard(StringRef Id) const {
  auto It = GuardOf.find(Id);
  return It == GuardOf.end() ? nullptr : &Stage0ClangGuards[It->second];
}

const PixelKernelEntry *EvisPlan::pixel(StringRef Formula) const {
  auto It = PixelOf.find(Formula);
  return It == PixelOf.end() ? nullptr : &PixelKernels[It->second];
}

const AntiSlpEntry *EvisPlan::antiSlp(StringRef Function, StringRef Hook) const {
  if (auto It = AntiSlpOf.find(Function); It != AntiSlpOf.end())
    for (unsigned I : It->second)
      if (Stage3AntiSlp[I].Hook == Hook)
        return &Stage3AntiSlp[I];
  return nullptr;
}

} // namespace evis
