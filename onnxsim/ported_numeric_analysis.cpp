// SPDX-License-Identifier: Apache-2.0
//
// See ported_numeric_analysis.h. Comments note where the C++ mirrors a detail
// of the Python original that output parity depends on (numpy's float64
// arithmetic, json.dumps' float repr, Python's '.3g' / '.6g' formatting, dict
// insertion order).

#include "ported_numeric_analysis.h"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "json_lite.h"
#include "pass_registry.h"
#include "ported_fp_error.h"
#include "ported_zonotope.h"

// Bit parity with numpy's float64 arithmetic (atol + rtol * |v| etc.).
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace onnxsim {
namespace numeric_analysis {

using interval::Array;

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// Python repr() of a str.
std::string PyRepr(const std::string& s) {
  const bool has_single = s.find('\'') != std::string::npos;
  const bool has_double = s.find('"') != std::string::npos;
  const char quote = (has_single && !has_double) ? '"' : '\'';
  std::string out(1, quote);
  for (unsigned char c : s) {
    if (c == '\\') {
      out += "\\\\";
    } else if (c == static_cast<unsigned char>(quote)) {
      out += '\\';
      out += static_cast<char>(c);
    } else if (c == '\n') {
      out += "\\n";
    } else if (c == '\r') {
      out += "\\r";
    } else if (c == '\t') {
      out += "\\t";
    } else if (c < 0x20 || c == 0x7f) {
      static const char* kHex = "0123456789abcdef";
      out += "\\x";
      out += kHex[c >> 4];
      out += kHex[c & 15];
    } else {
      out += static_cast<char>(c);
    }
  }
  out += quote;
  return out;
}

// format(v, '.<prec>g') for a Python float (C's %g, but "nan"/"inf" spelled
// as Python does, whatever the NaN's sign).
std::string PyFormatG(double v, int prec) {
  if (std::isnan(v)) return "nan";
  if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.*g", prec, v);
  return buf;
}

// float(s) for a numeric string inside a range annotation, as
// np.asarray(s, dtype=np.float64) parses it: surrounding whitespace allowed,
// "inf"/"nan"/"infinity" in any case, no hex.
double ParseNumericString(const std::string& s) {
  size_t b = 0, e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  const std::string t = s.substr(b, e - b);
  if (t.empty() || t.find_first_of("xX") != std::string::npos) {
    throw std::invalid_argument("could not convert string to float: " + s);
  }
  char* end = nullptr;
  const double d = std::strtod(t.c_str(), &end);
  if (end != t.c_str() + t.size()) {
    throw std::invalid_argument("could not convert string to float: " + s);
  }
  return d;
}

// np.asarray(v, dtype=np.float64) of a decoded JSON value: numbers, bools,
// numeric strings, null (NaN inside a list) and rectangular nested lists.
// `leaf_depth` is the nesting depth of the first scalar (every scalar must
// sit at that depth: [1, [2]] is ragged).
void FlattenJsonBound(const json::Value& v, std::vector<double>* out,
                      std::vector<int64_t>* shape, size_t depth,
                      std::vector<bool>* seen_depth,
                      std::optional<size_t>* leaf_depth) {
  if (v.is_array()) {
    if (*leaf_depth && depth >= **leaf_depth) {
      throw std::invalid_argument("inhomogeneous range bound");
    }
    const auto& items = v.AsArray();
    if (seen_depth->size() <= depth) seen_depth->resize(depth + 1, false);
    if (!(*seen_depth)[depth]) {
      if (shape->size() != depth) {
        throw std::invalid_argument("inhomogeneous range bound");
      }
      shape->push_back(static_cast<int64_t>(items.size()));
      (*seen_depth)[depth] = true;
    } else if (shape->size() <= depth ||
               (*shape)[depth] != static_cast<int64_t>(items.size())) {
      throw std::invalid_argument("inhomogeneous range bound");
    }
    for (const auto& it : items) {
      FlattenJsonBound(it, out, shape, depth + 1, seen_depth, leaf_depth);
    }
    return;
  }
  if (shape->size() > depth || (*leaf_depth && **leaf_depth != depth)) {
    throw std::invalid_argument("inhomogeneous range bound");
  }
  *leaf_depth = depth;
  if (v.is_null()) {
    out->push_back(kNaN);
  } else if (v.is_string()) {
    out->push_back(ParseNumericString(v.AsString()));
  } else if (v.is_bool()) {
    out->push_back(v.AsBool() ? 1.0 : 0.0);
  } else {
    out->push_back(v.AsDouble("range bound"));  // throws for an object
  }
}

Array BoundFromJson(const json::Value& v) {
  std::vector<double> vals;
  std::vector<int64_t> shape;
  std::vector<bool> seen;
  std::optional<size_t> leaf_depth;
  FlattenJsonBound(v, &vals, &shape, 0, &seen, &leaf_depth);
  return Array::Double(shape, std::move(vals));
}

// ranges._decode: a missing / null side is the default scalar.
Array DecodeBound(const json::Value* v, double def) {
  if (v == nullptr || v->is_null()) return Array::Double({}, {def});
  return BoundFromJson(*v);
}

std::string ShapeStr(const std::vector<int64_t>& s) {
  std::string out = "(";
  for (size_t k = 0; k < s.size(); ++k) {
    if (k) out += ",";
    out += std::to_string(s[k]);
  }
  return out + (s.size() == 1 ? ",)" : ")");
}

// numpy's two-way broadcast shape; nullopt when incompatible.
std::optional<std::vector<int64_t>> BroadcastShape(
    const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
  const size_t n = std::max(a.size(), b.size());
  std::vector<int64_t> out(n);
  for (size_t k = 0; k < n; ++k) {
    const int64_t da = k < n - a.size() ? 1 : a[k - (n - a.size())];
    const int64_t db = k < n - b.size() ? 1 : b[k - (n - b.size())];
    if (da != db && da != 1 && db != 1) return std::nullopt;
    out[k] = da == 1 ? db : da;
  }
  return out;
}

// Flat source index of every element of `a` broadcast to `shape` (the
// caller has checked compatibility).
std::vector<int64_t> BroadcastIndex(const std::vector<int64_t>& a,
                                    const std::vector<int64_t>& shape) {
  int64_t total = 1;
  for (int64_t d : shape) total *= d;
  std::vector<int64_t> idx(static_cast<size_t>(total));
  const size_t n = shape.size(), off = n - a.size();
  std::vector<int64_t> stride(n, 0);
  int64_t s = 1;
  for (size_t k = a.size(); k-- > 0;) {
    stride[off + k] = a[k] == 1 ? 0 : s;
    s *= a[k];
  }
  std::vector<int64_t> pos(n, 0);
  for (int64_t f = 0; f < total; ++f) {
    int64_t src = 0;
    for (size_t k = 0; k < n; ++k) src += pos[k] * stride[k];
    idx[static_cast<size_t>(f)] = src;
    for (size_t k = n; k-- > 0;) {
      if (++pos[k] < shape[k]) break;
      pos[k] = 0;
    }
  }
  return idx;
}

// np.broadcast_to(a, shape) as float64 values.
std::vector<double> BroadcastTo(const Array& a,
                                const std::vector<int64_t>& shape) {
  bool ok = a.shape.size() <= shape.size();
  for (size_t k = 0; ok && k < a.shape.size(); ++k) {
    const int64_t d = a.shape[k];
    ok = d == 1 || d == shape[shape.size() - a.shape.size() + k];
  }
  if (!ok) {
    throw std::invalid_argument(
        "operands could not be broadcast together with remapped shapes "
        "[original->remapped]: " +
        ShapeStr(a.shape) + " and requested shape " + ShapeStr(shape));
  }
  const auto v = a.AsDouble();
  const auto idx = BroadcastIndex(a.shape, shape);
  std::vector<double> o(idx.size());
  for (size_t k = 0; k < idx.size(); ++k) o[k] = v[idx[k]];
  return o;
}

// json.dumps of a.tolist() (a.item() for a 0-d array) of float64 values.
void DumpNested(const std::vector<double>& v, const std::vector<int64_t>& shape,
                size_t depth, size_t* pos, std::string* out) {
  if (depth == shape.size()) {
    *out += PyFloatRepr(v[(*pos)++]);
    return;
  }
  *out += "[";
  for (int64_t k = 0; k < shape[depth]; ++k) {
    if (k) *out += ", ";
    DumpNested(v, shape, depth + 1, pos, out);
  }
  *out += "]";
}

// ranges._encode
std::string EncodeBound(const std::optional<Array>& b) {
  if (!b) return "null";
  const auto v = b->AsDouble();
  for (double x : v) {
    if (!std::isfinite(x)) {
      throw std::invalid_argument(
          "use None for an unbounded side, not inf/nan");
    }
  }
  std::string out;
  size_t pos = 0;
  DumpNested(v, b->shape, 0, &pos, &out);
  return out;
}

// np.max of float64 values, NaN-propagating (`empty` when there are none).
double NpMax(const std::vector<double>& v, double empty) {
  if (v.empty()) return empty;
  double m = v[0];
  for (double x : v) {
    if (std::isnan(x)) return x;
    if (x > m) m = x;
  }
  return m;
}

}  // namespace

std::string PyFloatRepr(double v) {
  if (std::isnan(v)) return "nan";
  if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
  // Shortest round-trip digits; repr uses positional notation for decimal
  // exponents in [-4, 16), scientific ("1e-05", "1.5e+16") otherwise.
  char buf[64];
  auto r =
      std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::scientific);
  std::string sci(buf, r.ptr);
  const size_t e = sci.find('e');
  std::string mant = sci.substr(0, e);
  const int exp = std::atoi(sci.c_str() + e + 1);
  std::string sign;
  if (!mant.empty() && mant[0] == '-') {
    sign = "-";
    mant = mant.substr(1);
  }
  std::string digits;
  for (char c : mant) {
    if (c != '.') digits += c;
  }
  if (exp < -4 || exp >= 16) {
    std::string s = sign + digits.substr(0, 1);
    if (digits.size() > 1) s += "." + digits.substr(1);
    char eb[16];
    std::snprintf(eb, sizeof(eb), "e%c%02d", exp < 0 ? '-' : '+',
                  exp < 0 ? -exp : exp);
    return s + eb;
  }
  std::string s;
  if (exp < 0) {
    s = "0." + std::string(static_cast<size_t>(-exp - 1), '0') + digits;
  } else if (static_cast<size_t>(exp) + 1 >= digits.size()) {
    s = digits + std::string(exp + 1 - digits.size(), '0') + ".0";
  } else {
    s = digits.substr(0, exp + 1) + "." + digits.substr(exp + 1);
  }
  return sign + s;
}

// ---------------------------------------------------------------------------
// ranges

Box GetRanges(const onnx::ModelProto& model) {
  Box out;
  const std::string prefix = kRangeKeyPrefix;
  for (const auto& p : model.metadata_props()) {
    if (p.key().rfind(prefix, 0) != 0) continue;
    std::pair<Array, Array> range;
    try {
      const json::Value d = json::Parse(p.value());
      const auto& obj = d.AsObject();
      auto mn = obj.find("min");
      auto mx = obj.find("max");
      range = {DecodeBound(mn == obj.end() ? nullptr : &mn->second, -kInf),
               DecodeBound(mx == obj.end() ? nullptr : &mx->second, kInf)};
    } catch (const std::exception&) {
      throw std::invalid_argument("malformed range annotation " +
                                  PyRepr(p.key()) + ": " + PyRepr(p.value()));
    }
    // dict assignment: an existing name keeps its position
    const std::string name = p.key().substr(prefix.size());
    bool found = false;
    for (auto& [k, v] : out) {
      if (k == name) {
        v = std::move(range);
        found = true;
        break;
      }
    }
    if (!found) out.emplace_back(name, std::move(range));
  }
  return out;
}

void ClearRange(onnx::ModelProto* model,
                const std::optional<std::string>& name) {
  const std::string prefix = kRangeKeyPrefix;
  std::vector<onnx::StringStringEntryProto> keep;
  for (const auto& p : model->metadata_props()) {
    const bool is_range = p.key().rfind(prefix, 0) == 0;
    if (!is_range || (name && p.key() != prefix + *name)) keep.push_back(p);
  }
  model->clear_metadata_props();
  for (auto& p : keep) *model->add_metadata_props() = std::move(p);
}

void SetRange(onnx::ModelProto* model, const std::string& name,
              const std::optional<Array>& lo, const std::optional<Array>& hi) {
  if (lo && hi) {
    const auto shape = BroadcastShape(lo->shape, hi->shape);
    if (!shape) {
      throw std::invalid_argument(
          "operands could not be broadcast together with shapes " +
          ShapeStr(lo->shape) + " " + ShapeStr(hi->shape));
    }
    const auto l = BroadcastTo(*lo, *shape);
    const auto h = BroadcastTo(*hi, *shape);
    for (size_t k = 0; k < l.size(); ++k) {
      if (l[k] > h[k]) {
        throw std::invalid_argument("empty range for " + PyRepr(name) +
                                    ": min > max");
      }
    }
  }
  const std::string payload =
      "{\"min\": " + EncodeBound(lo) + ", \"max\": " + EncodeBound(hi) + "}";
  ClearRange(model, name);
  auto* e = model->add_metadata_props();
  e->set_key(kRangeKeyPrefix + name);
  e->set_value(payload);
}

std::vector<std::string> CheckOutputs(
    const Box& ranges,
    const std::vector<std::pair<std::string, Array>>& outputs, double rtol,
    double atol) {
  std::vector<std::string> problems;
  for (const auto& [name, value] : outputs) {
    const std::pair<Array, Array>* r = nullptr;
    for (const auto& [k, v] : ranges) {
      if (k == name) r = &v;
    }
    if (r == nullptr || !value.is_float()) continue;
    const auto v = value.AsDouble();
    const auto lo = BroadcastTo(r->first, value.shape);
    const auto hi = BroadcastTo(r->second, value.shape);
    int64_t bad = 0;
    double mn = kNaN, mx = kNaN;
    for (size_t k = 0; k < v.size(); ++k) {
      const double slack = atol + rtol * std::fabs(v[k]);
      if (v[k] < lo[k] - slack) ++bad;
      if (v[k] > hi[k] + slack) ++bad;
      if (!std::isnan(v[k])) {
        if (std::isnan(mn) || v[k] < mn) mn = v[k];
        if (std::isnan(mx) || v[k] > mx) mx = v[k];
      }
    }
    if (bad > 0) {
      problems.push_back(name + ": observed [" + PyFormatG(mn, 6) + ", " +
                         PyFormatG(mx, 6) + "] leaves the annotated range (" +
                         std::to_string(bad) + " of " +
                         std::to_string(v.size()) + " elements)");
    }
  }
  return problems;
}

// ---------------------------------------------------------------------------
// grad_health

namespace {

struct PrecisionLimits {
  double normal_min, subnormal_min;
};

const PrecisionLimits* FindLimits(const std::string& precision) {
  static const auto* table = new std::map<std::string, PrecisionLimits>{
      {"fp32", {std::ldexp(1.0, -126), std::ldexp(1.0, -149)}},
      {"fp16", {std::ldexp(1.0, -14), std::ldexp(1.0, -24)}},
      {"bf16", {std::ldexp(1.0, -126), std::ldexp(1.0, -133)}},
  };
  auto it = table->find(precision);
  return it == table->end() ? nullptr : &it->second;
}

// fp_error._ZONOTOPE_MAX_INPUTS
constexpr int64_t kZonotopeMaxInputs = 4096;

// fp_error.roundoff_bound(model, input_ranges, precision, input_exact=False)
// with its defaults ranges="auto", tight=True. input_exact=False makes
// _tighten_errors return before doing anything, so only the forward pass
// (with zonotope range hints when affordable) contributes to the bounds.
fp_error::Result RoundoffBound(
    const onnx::ModelProto& model,
    const std::map<std::string, std::pair<Array, Array>>& input_ranges,
    const std::string& precision) {
  fp_error::Options o;
  o.precision = precision;
  o.input_exact = false;
  for (const auto& [k, v] : input_ranges) o.interval.input_ranges[k] = v;
  fp_error::Result fw = fp_error::RoundoffBound(model, o);
  if (fw.n_input_elements > kZonotopeMaxInputs) return fw;
  try {
    zonotope::PropagateOptions zo;
    zo.input_ranges =
        zonotope::Ranges(input_ranges.begin(), input_ranges.end());
    const auto z = zonotope::Propagate(model, zo);
    for (const auto& name : z.order) {
      fp_error::Tensor lo, hi;
      z.Bounds(name, &lo.v, &hi.v, &lo.shape);
      hi.shape = lo.shape;
      o.range_hints[name] = {std::move(lo), std::move(hi)};
    }
  } catch (const std::exception&) {
    // "zonotope ranges unavailable (...); interval ranges used"
    return fw;
  }
  return fp_error::RoundoffBound(model, o);
}

// grad_health._magnitude: max(max(|lo|, |hi|)), NaN-propagating; 0 if empty.
double Magnitude(const interval::Interval& iv) {
  const auto lo = iv.lo->AsDouble();
  const auto hi = iv.hi->AsDouble();
  if (lo.empty()) return 0.0;
  std::vector<double> m(lo.size());
  for (size_t k = 0; k < lo.size(); ++k) {
    const double a = std::fabs(lo[k]);
    const double b = std::fabs(hi.size() == lo.size() ? hi[k] : hi[0]);
    m[k] = (std::isnan(a) || std::isnan(b)) ? kNaN : (a > b ? a : b);
  }
  return NpMax(m, 0.0);
}

}  // namespace

GradHealthReport CheckGradientHealth(
    const onnx::ModelProto& model,
    const std::map<std::string, std::pair<Array, Array>>& input_ranges,
    const std::vector<std::string>& grads, const std::string& precision,
    double rel_tol) {
  const PrecisionLimits* lim = FindLimits(precision);
  if (lim == nullptr) {
    throw std::invalid_argument("unknown precision " + PyRepr(precision));
  }
  interval::Options io;
  for (const auto& [k, v] : input_ranges) io.input_ranges[k] = v;
  const interval::Result res = interval::Propagate(model, io);
  const fp_error::Result rounding =
      RoundoffBound(model, input_ranges, precision);
  std::vector<std::string> names = grads;
  if (names.empty()) {
    for (const auto& o : model.graph().output()) names.push_back(o.name());
  }
  GradHealthReport rep;
  rep.precision = precision;
  for (const auto& g : names) {
    const interval::Interval* iv = res.Find(g);
    auto e = rounding.errors.find(g);
    if (iv == nullptr || e == rounding.errors.end()) {
      rep.unanalysed.push_back(g);
      continue;
    }
    const double mag = Magnitude(*iv);
    const double err = NpMax(e->second.v, 0.0);  // RoundoffResult.bound
    if (mag == 0.0) {
      rep.findings.push_back(
          {g, "dead", 0.0, err, "gradient is zero over the box"});
    } else if (mag <= lim->subnormal_min / 2) {
      rep.findings.push_back(
          {g, "flushed", mag, err,
           "|g| <= " + PyFormatG(mag, 3) + " rounds to zero in " + precision});
    } else if (mag < lim->normal_min) {
      rep.findings.push_back(
          {g, "subnormal", mag, err,
           "|g| <= " + PyFormatG(mag, 3) + " is subnormal in " + precision});
    }
    if (mag > 0.0 && (!std::isfinite(err) || err >= rel_tol * mag)) {
      rep.findings.push_back({g, "imprecise", mag, err,
                              "roundoff " + PyFormatG(err, 3) +
                                  " against magnitude " + PyFormatG(mag, 3) +
                                  " in " + precision});
    }
  }
  return rep;
}

}  // namespace numeric_analysis

// ---------------------------------------------------------------------------
// registry glue

namespace {

using numeric_analysis::Box;

// A float for JSON; non-finite values as the strings float() parses back.
json::Value Num(double v) {
  if (std::isfinite(v)) return json::Value::Double(v);
  return json::Value::String(std::isnan(v) ? "nan" : (v > 0 ? "inf" : "-inf"));
}

json::Value StrList(const std::vector<std::string>& v) {
  std::vector<json::Value> out;
  for (const auto& s : v) out.push_back(json::Value::String(s));
  return json::Value::Array(std::move(out));
}

// A JSON-text bound option: "null" / "" (unbounded), a number, a numeric
// string or nested lists.
std::optional<interval::Array> BoundOption(const std::string& text,
                                           const std::string& what) {
  if (text.empty()) return std::nullopt;
  const json::Value v = json::Parse(text);
  if (v.is_null()) return std::nullopt;
  try {
    return numeric_analysis::BoundFromJson(v);
  } catch (const std::exception& e) {
    throw std::invalid_argument(what + ": " + e.what());
  }
}

onnx::ModelProto Copy(const onnx::ModelProto& m) { return m; }

}  // namespace

void RegisterNumericAnalysisPasses() {
  {
    PassInfo p;
    p.name = "ranges_get";
    p.category = "analysis";
    p.description =
        "The model's expected value ranges (onnxsim.range.<tensor> "
        "metadata_props annotations, JSON {\"min\": ..., \"max\": ...} with "
        "null for an unbounded side and nested lists for per-element "
        "bounds). Returns a model of DOUBLE initializers lo:<name> / "
        "hi:<name> (unbounded sides as -inf / +inf scalars). info: {names} "
        "in annotation order (the last annotation of a name wins). Raises on "
        "a malformed annotation. Port of onnxsim/ranges.py get_ranges.";
    p.run = [](const PassArgs& a) {
      const Box box = numeric_analysis::GetRanges(a.model(0));
      onnx::ModelProto out;
      out.set_ir_version(a.model(0).ir_version());
      *out.mutable_opset_import() = a.model(0).opset_import();
      auto* g = out.mutable_graph();
      g->set_name("ranges_get");
      std::vector<std::string> names;
      for (const auto& [name, r] : box) {
        names.push_back(name);
        *g->add_initializer() =
            interval::TensorFromArray(r.first, "lo:" + name);
        *g->add_initializer() =
            interval::TensorFromArray(r.second, "hi:" + name);
      }
      PassResult res;
      res.model = std::move(out);
      res.info = json::Value::Object({{"names", StrList(names)}});
      return res;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "ranges_set";
    p.category = "transform";
    p.description =
        "Annotate tensor `tensor` with the expected range [min, max] "
        "(model-level metadata_props entry onnxsim.range.<tensor>, replacing "
        "any earlier one and appended last). `min` / `max` are JSON text: "
        "null for unbounded, a number, or nested lists broadcastable to the "
        "tensor's shape; non-finite values and min > max anywhere are "
        "errors. Port of onnxsim/ranges.py set_range.";
    p.options = {
        OptString("tensor", "", "the tensor to annotate"),
        OptString("min", "null", "JSON lower bound (null: unbounded)"),
        OptString("max", "null", "JSON upper bound (null: unbounded)"),
    };
    p.options[0].default_json = "";  // required
    p.run = [](const PassArgs& a) {
      onnx::ModelProto m = Copy(a.model(0));
      numeric_analysis::SetRange(&m, a.GetString("tensor"),
                                 BoundOption(a.GetString("min"), "min"),
                                 BoundOption(a.GetString("max"), "max"));
      PassResult res;
      res.model = std::move(m);
      return res;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "ranges_clear";
    p.category = "transform";
    p.description =
        "Remove the onnxsim.range.<tensor> annotation of `tensor`, or every "
        "range annotation when `tensor` is null; other metadata_props keep "
        "their order. Port of onnxsim/ranges.py clear_range.";
    p.options = {
        Opt("tensor", PassOptionType::kString, "null",
            "the tensor whose annotation to remove (null: all)"),
    };
    p.run = [](const PassArgs& a) {
      onnx::ModelProto m = Copy(a.model(0));
      numeric_analysis::ClearRange(&m, a.GetOptionalString("tensor"));
      PassResult res;
      res.model = std::move(m);
      return res;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "ranges_check_outputs";
    p.category = "analysis";
    p.description =
        "Check observed tensor values against the model's range "
        "annotations: every floating-point initializer of the second model "
        "(`outputs`, e.g. run results) whose name is annotated and that "
        "leaves [min - slack, max + slack], slack = atol + rtol * |v|, "
        "elementwise, is reported. info: {problems: [message, ...]}. Port "
        "of onnxsim/ranges.py check_outputs.";
    p.model_inputs = {"model", "outputs"};
    p.returns_model = false;
    p.options = {
        OptFloat("rtol", 1e-5, "relative slack"),
        OptFloat("atol", 1e-6, "absolute slack"),
    };
    p.run = [](const PassArgs& a) {
      const Box box = numeric_analysis::GetRanges(a.model(0));
      std::vector<std::pair<std::string, interval::Array>> outs;
      for (const auto& t : a.model(1).graph().initializer()) {
        outs.emplace_back(t.name(), interval::ArrayFromTensor(t));
      }
      PassResult res;
      res.info = json::Value::Object(
          {{"problems",
            StrList(numeric_analysis::CheckOutputs(
                box, outs, a.GetFloat("rtol"), a.GetFloat("atol")))}});
      return res;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "grad_health_check";
    p.category = "analysis";
    p.description =
        "Gradient health of a training graph over an input box "
        "(input_ranges over the model's onnxsim.range.* annotations): a "
        "gradient whose proved magnitude bound (interval propagation) is "
        "zero is `dead`, at most half the smallest subnormal `flushed`, "
        "below the smallest normal `subnormal`; one whose certified roundoff "
        "bound (fp_roundoff_bound with zonotope range hints when the box is "
        "small, inputs not assumed representable) is at least rel_tol times "
        "its magnitude, or unbounded, `imprecise`. info: {precision, "
        "findings: [{tensor, kind, magnitude, error, detail}], unanalysed} "
        "(non-finite numbers as \"inf\"/\"nan\" strings). Port of "
        "onnxsim/grad_health.py check_gradient_health.";
    p.returns_model = false;
    p.options = {
        Opt("grads", PassOptionType::kStringList, "null",
            "tensors to check (null or empty: the graph outputs)"),
        OptString("precision", "fp16", "\"fp32\", \"fp16\" or \"bf16\""),
        OptFloat("rel_tol", 1.0,
                 "imprecise when roundoff >= rel_tol * magnitude"),
        Opt("input_ranges", PassOptionType::kRangeMap, "{}",
            "{input: [lo, hi]} scalar boxes, merged over the model's "
            "onnxsim.range.* annotations"),
    };
    p.run = [](const PassArgs& a) {
      std::map<std::string, std::pair<interval::Array, interval::Array>> box;
      for (const auto& [name, r] : a.GetRangeMapF64("input_ranges")) {
        box[name] = {interval::Array::Double({}, {r.first}),
                     interval::Array::Double({}, {r.second})};
      }
      std::vector<std::string> grads;
      if (a.Has("grads")) grads = a.GetStringList("grads");
      const auto rep = numeric_analysis::CheckGradientHealth(
          a.model(0), box, grads, a.GetString("precision"),
          a.GetFloat("rel_tol"));
      std::vector<json::Value> findings;
      for (const auto& f : rep.findings) {
        findings.push_back(
            json::Value::Object({{"tensor", json::Value::String(f.tensor)},
                                 {"kind", json::Value::String(f.kind)},
                                 {"magnitude", Num(f.magnitude)},
                                 {"error", Num(f.error)},
                                 {"detail", json::Value::String(f.detail)}}));
      }
      PassResult res;
      res.info = json::Value::Object(
          {{"precision", json::Value::String(rep.precision)},
           {"findings", json::Value::Array(std::move(findings))},
           {"unanalysed", StrList(rep.unanalysed)}});
      return res;
    };
    RegisterPass(std::move(p));
  }
}

}  // namespace onnxsim
