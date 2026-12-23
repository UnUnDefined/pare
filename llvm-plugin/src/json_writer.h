// json_writer.h - the few calls of llvm::json::OStream that this plugin needs, written straight into a buffer.
//
// The text is the same byte for byte. What is saved: a json::Value for every number, a check of every key for valid
// UTF-8, and a conversion of every name to UTF-32 and back. Writing was a third of the time spent in this plugin.
#pragma once

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemAlloc.h"
#include "llvm/Support/raw_ostream.h"

#include <charconv>
#include <cstring>
#include <string>

namespace pare {

using namespace llvm;

class Json {
public:
  Json() = default; // no memory until something is written
  explicit Json(size_t Expected) { grow(Expected); }
  Json(Json &&O) noexcept : Start(O.Start), P(O.P), End(O.End) { O.Start = O.P = O.End = nullptr; }
  Json &operator=(Json &&O) noexcept {
    std::swap(Start, O.Start);
    std::swap(P, O.P);
    std::swap(End, O.End);
    return *this;
  }
  ~Json() { std::free(Start); }
  StringRef text() const { return {Start, size_t(P - Start)}; }
  bool empty() const { return P == Start; }

  template <typename Fn> void object(Fn Body) { bracket('{', '}', Body); }
  template <typename Fn> void array(Fn Body) { bracket('[', ']', Body); }
  template <typename T> void value(const T &X) {
    comma();
    put(X);
  }
  template <typename T> LLVM_ATTRIBUTE_ALWAYS_INLINE void attribute(StringRef Key, const T &X) {
    key(Key);
    put(X);
  }
  template <typename Fn> LLVM_ATTRIBUTE_ALWAYS_INLINE void attributeObject(StringRef Key, Fn Body) {
    key(Key);
    bracket('{', '}', Body);
  }
  template <typename Fn> LLVM_ATTRIBUTE_ALWAYS_INLINE void attributeArray(StringRef Key, Fn Body) {
    key(Key);
    bracket('[', ']', Body);
  }

  // Keys are literals of this plugin: nothing in them needs escaping, and inlined their length is a constant.
  LLVM_ATTRIBUTE_ALWAYS_INLINE void key(StringRef Key) {
    room(Key.size() + 4);
    comma();
    *P++ = '"';
    std::memcpy(P, Key.data(), Key.size());
    P += Key.size();
    *P++ = '"';
    *P++ = ':';
  }
  // One more element that is JSON already.
  void json(StringRef Json) {
    comma();
    raw(Json);
  }
  // Any piece of text.
  void raw(StringRef Text) {
    room(Text.size());
    std::memcpy(P, Text.data(), Text.size());
    P += Text.size();
  }
  void raw(char C) {
    room(1);
    *P++ = C;
  }
  void number(int64_t X) {
    room(24);
    P = digits(P, X);
  }
  // X written at To, at most 20 characters. Where they end.
  LLVM_ATTRIBUTE_ALWAYS_INLINE static char *digits(char *To, int64_t X) {
    if (uint64_t(X) < 10) {
      *To = char('0' + X);
      return To + 1;
    }
    if (uint64_t(X) < 100) {
      To[0] = char('0' + X / 10);
      To[1] = char('0' + X % 10);
      return To + 2;
    }
    return longer(To, X);
  }
  // For what is written by hand: the end of the text, with room for so many characters, and the new end.
  char *open(size_t Bytes) {
    room(Bytes);
    return P;
  }
  void close(char *To) { P = To; }
  void hex(StringRef Bytes) { // lower case, with the quotes
    static const char Digit[] = "0123456789abcdef";
    room(2 * Bytes.size() + 2);
    *P++ = '"';
    for (unsigned char C : Bytes) {
      *P++ = Digit[C >> 4];
      *P++ = Digit[C & 15];
    }
    *P++ = '"';
  }

private:
  char *Start = nullptr, *P = nullptr, *End = nullptr;

  // At least one character more is free afterwards, for a comma.
  LLVM_ATTRIBUTE_ALWAYS_INLINE void room(size_t Bytes) {
    if (LLVM_UNLIKELY(size_t(End - P) < Bytes + 1))
      grow(Bytes);
  }
  LLVM_ATTRIBUTE_NOINLINE static char *longer(char *To, int64_t X) {
    if (X < 0 || X >= 10000)
      return std::to_chars(To, To + 20, X).ptr;
    const unsigned V = unsigned(X), H = V / 100, L = V % 100;
    if (H >= 10)
      *To++ = char('0' + H / 10);
    To[0] = char('0' + H % 10);
    To[1] = char('0' + L / 10);
    To[2] = char('0' + L % 10);
    return To + 3;
  }
  LLVM_ATTRIBUTE_NOINLINE void grow(size_t Bytes) {
    const size_t Used = size_t(P - Start), Size = std::max(2 * size_t(End - Start), Used + Bytes + 64);
    Start = static_cast<char *>(safe_realloc(Start, Size));
    P = Start + Used;
    End = Start + Size;
  }
  // No JSON value ends in one of these, so the last character tells whether something stands before.
  // It takes the character that `room` keeps free; whatever follows asks for room itself.
  LLVM_ATTRIBUTE_ALWAYS_INLINE void comma() {
    if (LLVM_UNLIKELY(P == Start))
      return;
    const char C = P[-1];
    *P = ',';
    P += (C | 0x20) != '{' && C != ':'; // '[' and '{' differ in this bit
  }
  template <typename Fn> void bracket(char Open, char Close, Fn Body) {
    comma();
    raw(Open);
    Body();
    raw(Close);
  }

  void put(bool X) { raw(X ? StringRef("true") : StringRef("false")); }
  void put(int X) { number(X); }
  void put(int64_t X) { number(X); }
  void put(std::nullptr_t) { raw(StringRef("null")); }
  void put(const char *X) { quoted(X); } // a literal of this plugin, as the keys are
  void put(const std::string &X) { put(StringRef(X)); }
  // Printable ASCII without quotes and backslashes? Eight characters at a time.
  static bool plain(StringRef X) {
    constexpr uint64_t Ones = 0x0101010101010101u;
    auto Odd = [](uint64_t W) { // the top bit of some byte is set if one of them is not plain
      return W | (W - 0x20 * Ones) | (W + Ones) | ((W ^ '"' * Ones) - Ones) | ((W ^ '\\' * Ones) - Ones);
    };
    uint64_t Seen = 0, W;
    const char *C = X.data(), *E = C + X.size();
    for (; E - C >= 8; C += 8) {
      std::memcpy(&W, C, 8);
      Seen |= Odd(W);
    }
    W = 0x2020202020202020u;
    for (; C != E; ++C)
      W = W << 8 | uint8_t(*C);
    return !((Seen | Odd(W)) & 0x80 * Ones);
  }
  void put(StringRef X) {
    if (LLVM_UNLIKELY(!plain(X))) { // seldom: a name with other characters than ASCII, or with quotes
      std::string S;
      raw_string_ostream(S) << json::Value(json::fixUTF8(X));
      return raw(S);
    }
    quoted(X);
  }
  void quoted(StringRef X) {
    room(X.size() + 2);
    *P++ = '"';
    std::memcpy(P, X.data(), X.size());
    P += X.size();
    *P++ = '"';
  }
};

} // namespace pare
