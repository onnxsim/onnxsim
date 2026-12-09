// SPDX-License-Identifier: Apache-2.0
//
// A minimal, dependency-free JSON reader/writer, used by the pass registry
// (pass_registry.h) to take a pass's options as one JSON object from every
// binding -- C, Rust, JavaScript/WASM and Python all have JSON at hand, so a
// single string crosses each FFI boundary instead of one hand-written typed
// argument list per pass and per binding.
//
// Scope: RFC 8259 values (null, booleans, numbers, strings with escapes
// including \uXXXX surrogate pairs, arrays, objects). Numbers keep their
// source text so 64-bit integers (seeds, token ids) round-trip exactly
// instead of going through a double.

#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace onnxsim {
namespace json {

class Value {
 public:
  enum class Type { kNull, kBool, kNumber, kString, kArray, kObject };

  Value() = default;
  static Value Null() { return Value(); }
  static Value Bool(bool b);
  // `text` must be a valid JSON number literal.
  static Value NumberText(std::string text);
  static Value Int(int64_t v);
  static Value UInt(uint64_t v);
  static Value Double(double v);
  static Value String(std::string s);
  static Value Array(std::vector<Value> items = {});
  static Value Object(std::map<std::string, Value> members = {});

  Type type() const { return type_; }
  bool is_null() const { return type_ == Type::kNull; }
  bool is_bool() const { return type_ == Type::kBool; }
  bool is_number() const { return type_ == Type::kNumber; }
  bool is_string() const { return type_ == Type::kString; }
  bool is_array() const { return type_ == Type::kArray; }
  bool is_object() const { return type_ == Type::kObject; }

  // Accessors throw std::invalid_argument on a type mismatch; `what` names the
  // value in the message (e.g. an option name).
  bool AsBool(const std::string& what = "value") const;
  double AsDouble(const std::string& what = "value") const;
  // Integer accessors reject fractional or out-of-range numbers.
  int64_t AsInt(const std::string& what = "value") const;
  uint64_t AsUInt(const std::string& what = "value") const;
  const std::string& AsString(const std::string& what = "value") const;
  const std::vector<Value>& AsArray(const std::string& what = "value") const;
  const std::map<std::string, Value>& AsObject(
      const std::string& what = "value") const;

  std::vector<Value>& MutableArray();
  std::map<std::string, Value>& MutableObject();

  // Compact serialization (no whitespace), object keys in sorted order.
  std::string Dump() const;

 private:
  Type type_ = Type::kNull;
  bool bool_ = false;
  std::string text_;  // number literal or string contents
  std::vector<Value> array_;
  std::map<std::string, Value> object_;
};

// Parses a complete JSON document. Throws std::invalid_argument (with the
// byte offset) on malformed input or trailing garbage.
Value Parse(const std::string& text);

// Escapes `s` as a JSON string literal, including the surrounding quotes.
std::string Quote(const std::string& s);

}  // namespace json
}  // namespace onnxsim
