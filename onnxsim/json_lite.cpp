// SPDX-License-Identifier: Apache-2.0

#include "json_lite.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace onnxsim {
namespace json {

namespace {

const char* TypeName(Value::Type t) {
  switch (t) {
    case Value::Type::kNull:
      return "null";
    case Value::Type::kBool:
      return "boolean";
    case Value::Type::kNumber:
      return "number";
    case Value::Type::kString:
      return "string";
    case Value::Type::kArray:
      return "array";
    case Value::Type::kObject:
      return "object";
  }
  return "?";
}

[[noreturn]] void TypeError(const std::string& what, const char* expected,
                            Value::Type got) {
  throw std::invalid_argument(what + ": expected " + expected + ", got " +
                              TypeName(got));
}

class Parser {
 public:
  explicit Parser(const std::string& s) : s_(s) {}

  Value ParseDocument() {
    SkipWs();
    Value v = ParseValue(0);
    SkipWs();
    if (pos_ != s_.size()) Fail("trailing characters after JSON value");
    return v;
  }

 private:
  static constexpr int kMaxDepth = 256;

  [[noreturn]] void Fail(const std::string& msg) const {
    throw std::invalid_argument("invalid JSON at offset " +
                                std::to_string(pos_) + ": " + msg);
  }

  void SkipWs() {
    while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' ||
                                s_[pos_] == '\n' || s_[pos_] == '\r')) {
      ++pos_;
    }
  }

  bool Consume(const char* lit) {
    size_t n = 0;
    while (lit[n] != '\0') ++n;
    if (s_.compare(pos_, n, lit) == 0) {
      pos_ += n;
      return true;
    }
    return false;
  }

  Value ParseValue(int depth) {
    if (depth > kMaxDepth) Fail("nesting too deep");
    if (pos_ >= s_.size()) Fail("unexpected end of input");
    const char c = s_[pos_];
    if (c == '{') return ParseObject(depth);
    if (c == '[') return ParseArray(depth);
    if (c == '"') return Value::String(ParseString());
    if (c == '-' || (c >= '0' && c <= '9')) return ParseNumber();
    if (Consume("true")) return Value::Bool(true);
    if (Consume("false")) return Value::Bool(false);
    if (Consume("null")) return Value::Null();
    Fail(std::string("unexpected character '") + c + "'");
  }

  Value ParseObject(int depth) {
    ++pos_;  // '{'
    std::map<std::string, Value> members;
    SkipWs();
    if (pos_ < s_.size() && s_[pos_] == '}') {
      ++pos_;
      return Value::Object(std::move(members));
    }
    while (true) {
      SkipWs();
      if (pos_ >= s_.size() || s_[pos_] != '"') Fail("expected object key");
      std::string key = ParseString();
      SkipWs();
      if (pos_ >= s_.size() || s_[pos_] != ':') Fail("expected ':'");
      ++pos_;
      SkipWs();
      Value v = ParseValue(depth + 1);
      if (!members.emplace(key, std::move(v)).second) {
        Fail("duplicate object key \"" + key + "\"");
      }
      SkipWs();
      if (pos_ < s_.size() && s_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (pos_ < s_.size() && s_[pos_] == '}') {
        ++pos_;
        return Value::Object(std::move(members));
      }
      Fail("expected ',' or '}'");
    }
  }

  Value ParseArray(int depth) {
    ++pos_;  // '['
    std::vector<Value> items;
    SkipWs();
    if (pos_ < s_.size() && s_[pos_] == ']') {
      ++pos_;
      return Value::Array(std::move(items));
    }
    while (true) {
      SkipWs();
      items.push_back(ParseValue(depth + 1));
      SkipWs();
      if (pos_ < s_.size() && s_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (pos_ < s_.size() && s_[pos_] == ']') {
        ++pos_;
        return Value::Array(std::move(items));
      }
      Fail("expected ',' or ']'");
    }
  }

  unsigned ParseHex4() {
    if (pos_ + 4 > s_.size()) Fail("truncated \\u escape");
    unsigned v = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = s_[pos_++];
      v <<= 4;
      if (c >= '0' && c <= '9') {
        v |= static_cast<unsigned>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        v |= static_cast<unsigned>(c - 'a' + 10);
      } else if (c >= 'A' && c <= 'F') {
        v |= static_cast<unsigned>(c - 'A' + 10);
      } else {
        Fail("bad hex digit in \\u escape");
      }
    }
    return v;
  }

  static void AppendUtf8(std::string& out, unsigned cp) {
    if (cp < 0x80) {
      out += static_cast<char>(cp);
    } else if (cp < 0x800) {
      out += static_cast<char>(0xC0 | (cp >> 6));
      out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
      out += static_cast<char>(0xE0 | (cp >> 12));
      out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
      out += static_cast<char>(0xF0 | (cp >> 18));
      out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
      out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (cp & 0x3F));
    }
  }

  std::string ParseString() {
    ++pos_;  // opening quote
    std::string out;
    while (true) {
      if (pos_ >= s_.size()) Fail("unterminated string");
      const char c = s_[pos_++];
      if (c == '"') return out;
      if (static_cast<unsigned char>(c) < 0x20) {
        Fail("unescaped control character in string");
      }
      if (c != '\\') {
        out += c;
        continue;
      }
      if (pos_ >= s_.size()) Fail("unterminated escape");
      const char e = s_[pos_++];
      switch (e) {
        case '"':
          out += '"';
          break;
        case '\\':
          out += '\\';
          break;
        case '/':
          out += '/';
          break;
        case 'b':
          out += '\b';
          break;
        case 'f':
          out += '\f';
          break;
        case 'n':
          out += '\n';
          break;
        case 'r':
          out += '\r';
          break;
        case 't':
          out += '\t';
          break;
        case 'u': {
          unsigned cp = ParseHex4();
          if (cp >= 0xD800 && cp <= 0xDBFF) {
            if (!Consume("\\u")) Fail("unpaired high surrogate");
            const unsigned lo = ParseHex4();
            if (lo < 0xDC00 || lo > 0xDFFF) Fail("bad low surrogate");
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
            Fail("unpaired low surrogate");
          }
          AppendUtf8(out, cp);
          break;
        }
        default:
          Fail(std::string("bad escape '\\") + e + "'");
      }
    }
  }

  Value ParseNumber() {
    const size_t start = pos_;
    if (s_[pos_] == '-') ++pos_;
    if (pos_ >= s_.size()) Fail("bad number");
    if (s_[pos_] == '0') {
      ++pos_;
    } else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
    } else {
      Fail("bad number");
    }
    if (pos_ < s_.size() && s_[pos_] == '.') {
      ++pos_;
      const size_t d = pos_;
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
      if (pos_ == d) Fail("bad fraction");
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
      const size_t d = pos_;
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
      if (pos_ == d) Fail("bad exponent");
    }
    return Value::NumberText(s_.substr(start, pos_ - start));
  }

  const std::string& s_;
  size_t pos_ = 0;
};

bool IsIntegerLiteral(const std::string& t) {
  return t.find_first_of(".eE") == std::string::npos;
}

void DumpTo(const Value& v, std::string& out) {
  switch (v.type()) {
    case Value::Type::kNull:
      out += "null";
      return;
    case Value::Type::kBool:
      out += v.AsBool() ? "true" : "false";
      return;
    case Value::Type::kNumber:
      // AsString is not valid for numbers; re-serialize via the accessor that
      // preserves the source text.
      out += v.Dump();
      return;
    case Value::Type::kString:
      out += Quote(v.AsString());
      return;
    case Value::Type::kArray: {
      out += '[';
      bool first = true;
      for (const auto& item : v.AsArray()) {
        if (!first) out += ',';
        first = false;
        DumpTo(item, out);
      }
      out += ']';
      return;
    }
    case Value::Type::kObject: {
      out += '{';
      bool first = true;
      for (const auto& kv : v.AsObject()) {
        if (!first) out += ',';
        first = false;
        out += Quote(kv.first);
        out += ':';
        DumpTo(kv.second, out);
      }
      out += '}';
      return;
    }
  }
}

}  // namespace

Value Value::Bool(bool b) {
  Value v;
  v.type_ = Type::kBool;
  v.bool_ = b;
  return v;
}

Value Value::NumberText(std::string text) {
  Value v;
  v.type_ = Type::kNumber;
  v.text_ = std::move(text);
  return v;
}

Value Value::Int(int64_t i) { return NumberText(std::to_string(i)); }
Value Value::UInt(uint64_t i) { return NumberText(std::to_string(i)); }

Value Value::Double(double d) {
  if (!std::isfinite(d)) {
    throw std::invalid_argument("JSON cannot represent a non-finite number");
  }
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.17g", d);
  std::string s(buf);
  // Keep it recognizably floating point so it reads back the same way.
  if (s.find_first_of(".eE") == std::string::npos) s += ".0";
  return NumberText(s);
}

Value Value::String(std::string s) {
  Value v;
  v.type_ = Type::kString;
  v.text_ = std::move(s);
  return v;
}

Value Value::Array(std::vector<Value> items) {
  Value v;
  v.type_ = Type::kArray;
  v.array_ = std::move(items);
  return v;
}

Value Value::Object(std::map<std::string, Value> members) {
  Value v;
  v.type_ = Type::kObject;
  v.object_ = std::move(members);
  return v;
}

bool Value::AsBool(const std::string& what) const {
  if (type_ != Type::kBool) TypeError(what, "a boolean", type_);
  return bool_;
}

double Value::AsDouble(const std::string& what) const {
  if (type_ != Type::kNumber) TypeError(what, "a number", type_);
  return std::strtod(text_.c_str(), nullptr);
}

int64_t Value::AsInt(const std::string& what) const {
  if (type_ != Type::kNumber) TypeError(what, "an integer", type_);
  if (IsIntegerLiteral(text_)) {
    errno = 0;
    const long long v = std::strtoll(text_.c_str(), nullptr, 10);
    if (errno == ERANGE) {
      throw std::invalid_argument(what + ": integer out of range");
    }
    return static_cast<int64_t>(v);
  }
  // Accept an integral value spelled as a float (e.g. "2.0", "1e3").
  const double d = std::strtod(text_.c_str(), nullptr);
  if (std::floor(d) != d || d < -9.2233720368547758e18 ||
      d >= 9.2233720368547758e18) {
    throw std::invalid_argument(what + ": expected an integer, got " + text_);
  }
  return static_cast<int64_t>(d);
}

uint64_t Value::AsUInt(const std::string& what) const {
  if (type_ != Type::kNumber) TypeError(what, "a non-negative integer", type_);
  if (!text_.empty() && text_[0] == '-') {
    throw std::invalid_argument(what + ": expected a non-negative integer");
  }
  if (IsIntegerLiteral(text_)) {
    errno = 0;
    const unsigned long long v = std::strtoull(text_.c_str(), nullptr, 10);
    if (errno == ERANGE) {
      throw std::invalid_argument(what + ": integer out of range");
    }
    return static_cast<uint64_t>(v);
  }
  const double d = std::strtod(text_.c_str(), nullptr);
  if (std::floor(d) != d || d >= 1.8446744073709552e19) {
    throw std::invalid_argument(what + ": expected an integer, got " + text_);
  }
  return static_cast<uint64_t>(d);
}

const std::string& Value::AsString(const std::string& what) const {
  if (type_ != Type::kString) TypeError(what, "a string", type_);
  return text_;
}

const std::vector<Value>& Value::AsArray(const std::string& what) const {
  if (type_ != Type::kArray) TypeError(what, "an array", type_);
  return array_;
}

const std::map<std::string, Value>& Value::AsObject(
    const std::string& what) const {
  if (type_ != Type::kObject) TypeError(what, "an object", type_);
  return object_;
}

std::vector<Value>& Value::MutableArray() {
  if (type_ != Type::kArray) TypeError("value", "an array", type_);
  return array_;
}

std::map<std::string, Value>& Value::MutableObject() {
  if (type_ != Type::kObject) TypeError("value", "an object", type_);
  return object_;
}

std::string Value::Dump() const {
  if (type_ == Type::kNumber) return text_;
  std::string out;
  DumpTo(*this, out);
  return out;
}

Value Parse(const std::string& text) { return Parser(text).ParseDocument(); }

std::string Quote(const std::string& s) {
  std::string out = "\"";
  for (const char ch : s) {
    const unsigned char c = static_cast<unsigned char>(ch);
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out += ch;
        }
    }
  }
  out += '"';
  return out;
}

}  // namespace json
}  // namespace onnxsim
