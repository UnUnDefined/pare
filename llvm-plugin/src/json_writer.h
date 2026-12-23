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
  explicit Json(size_t Expected = 256) { grow(Expected); }
  Json(const Json &) = delete;
  Json &operator=(const Json &) = delete;
  ~Json() { std::free(Start); }
  StringRef text() const { return {Start, size_t(P - Start)}; }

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
    if (X >= 0 && X < 10)
      *P++ = char('0' + X);
    else
      P = std::to_chars(P, P + 24, X).ptr;
  }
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

  void room(size_t Bytes) {
    if (LLVM_UNLIKELY(size_t(End - P) < Bytes + 1)) // one more for a comma
      grow(Bytes);
  }
  LLVM_ATTRIBUTE_NOINLINE void grow(size_t Bytes) {
    const size_t Used = size_t(P - Start), Size = std::max(2 * size_t(End - Start), Used + Bytes + 64);
    Start = static_cast<char *>(safe_realloc(Start, Size));
    P = Start + Used;
    End = Start + Size;
  }
  // No JSON value ends in one of these, so the last character tells whether something stands before.
  void comma() {
    if (P != Start && P[-1] != '{' && P[-1] != '[' && P[-1] != ':') {
      room(1);
      *P++ = ',';
    }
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
  void put(const char *X) { put(StringRef(X)); }
  void put(const std::string &X) { put(StringRef(X)); }
  void put(StringRef X) {
    bool Plain = true;
    for (char C : X)
      Plain &= C >= 0x20 && C < 0x7f && C != '"' && C != '\\';
    if (!Plain) { // seldom: a name with other characters than ASCII, or with quotes
      std::string S;
      raw_string_ostream(S) << json::Value(json::fixUTF8(X));
      return raw(S);
    }
    room(X.size() + 2);
    *P++ = '"';
    std::memcpy(P, X.data(), X.size());
    P += X.size();
    *P++ = '"';
  }
};

} // namespace pare
