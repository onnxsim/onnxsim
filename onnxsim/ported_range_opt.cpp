// SPDX-License-Identifier: Apache-2.0
//
// See ported_range_opt.h. Comments note where the C++ mirrors a detail of the
// Python original that output parity depends on (dict/insertion order,
// Python's float repr and str.format, json.dumps with ensure_ascii, numpy's
// summation order, numpy_helper's raw_data encoding).

// Bit parity with Python's float arithmetic: no fused multiply-add.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include "ported_range_opt.h"

#include <onnx/shape_inference/implementation.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pass_registry.h"
#include "raw_data_le.h"

namespace onnxsim {
namespace range_opt {

namespace {

using interval::Array;
using onnx::TensorProto;
using Hull = std::pair<double, double>;
using HullFn = std::function<std::optional<Hull>(const std::string&)>;

constexpr const char* kPreconditionPrefix = "onnxsim.precondition.range.";
constexpr const char* kLogKey = "onnxsim.range_opt.log";
constexpr const char* kRangeKeyPrefix = "onnxsim.range.";
constexpr int64_t kInt32Max = 2147483647;
constexpr int64_t kInt32Min = -2147483648LL;
constexpr double kFp16Max = 65504.0;
constexpr double kExpHi = 88.0;
constexpr double kExpLo = -80.0;
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

const std::vector<std::string>& AllRules() {
  static const std::vector<std::string> r = {
      "dead_relu",          "dead_abs",     "dead_clip",     "dead_minmax",
      "decided_where",      "decided_if",   "cast_noop",     "cast_roundtrip",
      "narrow_const_index", "narrow_input", "softmax_no_max"};
  return r;
}
const std::vector<std::string>& ReportRules() {
  static const std::vector<std::string> r = {"fp16_risk", "int64_fits_int32"};
  return r;
}

[[noreturn]] void Fail(const std::string& what) {
  throw std::invalid_argument("range_opt: " + what);
}

bool IsDefaultDomain(const std::string& d) {
  return d.empty() || d == "ai.onnx";
}

const onnx::AttributeProto* FindAttr(const onnx::NodeProto& n,
                                     const std::string& name) {
  for (const auto& a : n.attribute()) {
    if (a.name() == name) return &a;
  }
  return nullptr;
}

// next((int(a.i) for a in node.attribute if a.name == name), def)
std::optional<int64_t> FirstAttrInt(const onnx::NodeProto& n,
                                    const std::string& name) {
  for (const auto& a : n.attribute()) {
    if (a.name() == name) return a.i();
  }
  return std::nullopt;
}

// ---------------------------------------------------------------------------
// Python formatting

// repr(float)
std::string PyRepr(double v) {
  if (std::isnan(v)) return "nan";
  if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
  if (v == 0) return std::signbit(v) ? "-0.0" : "0.0";
  char buf[64];
  auto r =
      std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::scientific);
  std::string s(buf, r.ptr);
  const bool neg = s[0] == '-';
  if (neg) s = s.substr(1);
  const size_t e = s.find('e');
  const std::string mant = s.substr(0, e);
  const int exp = std::atoi(s.c_str() + e + 1);
  std::string digits;
  for (char c : mant) {
    if (c != '.') digits += c;
  }
  const int decpt = exp + 1;
  std::string out;
  if (-4 < decpt && decpt <= 16) {
    if (decpt <= 0) {
      out = "0." + std::string(-decpt, '0') + digits;
    } else if (decpt >= static_cast<int>(digits.size())) {
      out = digits + std::string(decpt - digits.size(), '0') + ".0";
    } else {
      out = digits.substr(0, decpt) + "." + digits.substr(decpt);
    }
  } else {
    out = digits.substr(0, 1);
    if (digits.size() > 1) out += "." + digits.substr(1);
    char eb[16];
    std::snprintf(eb, sizeof(eb), "e%c%02d", exp < 0 ? '-' : '+',
                  exp < 0 ? -exp : exp);
    out += eb;
  }
  return (neg ? "-" : "") + out;
}

// f"{v:.6g}" / f"{v:.0f}"
std::string PyFmt(double v, const char* fmt) {
  if (std::isnan(v)) return "nan";
  if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
  char buf[512];
  std::snprintf(buf, sizeof(buf), fmt, v);
  return buf;
}
std::string G6(double v) { return PyFmt(v, "%.6g"); }

std::string PyBool(bool b) { return b ? "True" : "False"; }

std::string Rng(const Hull& h) {
  return "[" + G6(h.first) + ", " + G6(h.second) + "]";
}

// json.dumps string literal (ensure_ascii=True).
std::string PyQuote(const std::string& s) {
  std::string out = "\"";
  auto hex4 = [&](unsigned v) {
    char b[16];
    std::snprintf(b, sizeof(b), "\\u%04x", v & 0xFFFFu);
    out += b;
  };
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    uint32_t cp = c;
    size_t len = 1;
    if (c >= 0x80) {
      if ((c & 0xE0) == 0xC0) {
        len = 2;
        cp = c & 0x1F;
      } else if ((c & 0xF0) == 0xE0) {
        len = 3;
        cp = c & 0x0F;
      } else if ((c & 0xF8) == 0xF0) {
        len = 4;
        cp = c & 0x07;
      }
      for (size_t k = 1; k < len && i + k < s.size(); ++k)
        cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
    }
    i += len;
    switch (cp) {
      case '"':
        out += "\\\"";
        continue;
      case '\\':
        out += "\\\\";
        continue;
      case '\n':
        out += "\\n";
        continue;
      case '\r':
        out += "\\r";
        continue;
      case '\t':
        out += "\\t";
        continue;
      case '\b':
        out += "\\b";
        continue;
      case '\f':
        out += "\\f";
        continue;
      default:
        break;
    }
    if (cp >= 0x20 && cp <= 0x7E) {
      out += static_cast<char>(cp);
    } else if (cp >= 0x10000) {
      const uint32_t v = cp - 0x10000;
      hex4(0xD800 | (v >> 10));
      hex4(0xDC00 | (v & 0x3FF));
    } else {
      hex4(cp);
    }
  }
  return out + "\"";
}

// json.dumps(float)
std::string PyJsonFloat(double v) {
  if (std::isnan(v)) return "NaN";
  if (std::isinf(v)) return v > 0 ? "Infinity" : "-Infinity";
  return PyRepr(v);
}

// A float for the info JSON: non-finite values as strings.
json::Value Num(double v) {
  if (std::isfinite(v)) return json::Value::Double(v);
  return json::Value::String(std::isnan(v) ? "nan" : (v > 0 ? "inf" : "-inf"));
}
json::Value HullJson(const Hull& h) {
  return json::Value::Array({Num(h.first), Num(h.second)});
}
json::Value Str(const std::string& s) { return json::Value::String(s); }
json::Value StrList(const std::vector<std::string>& v) {
  std::vector<json::Value> out;
  for (const auto& s : v) out.push_back(Str(s));
  return json::Value::Array(std::move(out));
}

std::string DataTypeName(int64_t t) {
  return TensorProto::DataType_Name(static_cast<TensorProto::DataType>(t));
}

// ---------------------------------------------------------------------------
// Ranges (ranges.get_ranges / np.asarray(v, float64))

void FlattenBound(const json::Value& v, std::vector<double>* out,
                  std::vector<int64_t>* shape, size_t depth,
                  std::vector<bool>* seen) {
  if (v.is_array()) {
    const auto& items = v.AsArray();
    if (seen->size() <= depth) seen->resize(depth + 1, false);
    if (!(*seen)[depth]) {
      if (shape->size() != depth) Fail("ragged range");
      shape->push_back(static_cast<int64_t>(items.size()));
      (*seen)[depth] = true;
    } else if (shape->size() <= depth ||
               (*shape)[depth] != static_cast<int64_t>(items.size())) {
      Fail("ragged range");
    }
    for (const auto& it : items) FlattenBound(it, out, shape, depth + 1, seen);
    return;
  }
  if (shape->size() > depth) Fail("ragged range");
  if (v.is_null()) {
    out->push_back(kNaN);
  } else if (v.is_string()) {
    const std::string& s = v.AsString();
    char* end = nullptr;
    const double d = std::strtod(s.c_str(), &end);
    if (end == s.c_str()) Fail("malformed range value " + s);
    out->push_back(d);
  } else if (v.is_bool()) {
    out->push_back(v.AsBool() ? 1.0 : 0.0);
  } else {
    out->push_back(v.AsDouble());
  }
}

Array DecodeBound(const json::Value* v, double def) {
  if (v == nullptr || v->is_null()) return Array::Double({}, {def});
  std::vector<double> vals;
  std::vector<int64_t> shape;
  std::vector<bool> seen;
  FlattenBound(*v, &vals, &shape, 0, &seen);
  return Array::Double(shape, std::move(vals));
}

// Ordered dict assignment: an existing key keeps its position.
void BoxSet(Box* box, const std::string& name, std::pair<Array, Array> range) {
  for (auto& [k, v] : *box) {
    if (k == name) {
      v = std::move(range);
      return;
    }
  }
  box->emplace_back(name, std::move(range));
}

Box GetRanges(const onnx::ModelProto& model) {
  Box out;
  const std::string prefix = kRangeKeyPrefix;
  for (const auto& p : model.metadata_props()) {
    if (p.key().rfind(prefix, 0) != 0) continue;
    try {
      const json::Value d = json::Parse(p.value());
      const auto& obj = d.AsObject();
      auto mn = obj.find("min");
      auto mx = obj.find("max");
      BoxSet(&out, p.key().substr(prefix.size()),
             {DecodeBound(mn == obj.end() ? nullptr : &mn->second, -kInf),
              DecodeBound(mx == obj.end() ? nullptr : &mx->second, kInf)});
    } catch (const std::exception&) {
      throw std::invalid_argument("malformed range annotation '" + p.key() +
                                  "': " + p.value());
    }
  }
  return out;
}

// The `input_ranges` option: [[name, lo, hi], ...] (ordered) or
// {name: {"min": lo, "max": hi}} / {name: [lo, hi]}.
Box BoxFromJson(const std::string& text) {
  Box out;
  if (text.empty()) return out;
  const json::Value v = json::Parse(text);
  if (v.is_array()) {
    for (const auto& e : v.AsArray("input_ranges")) {
      const auto& a = e.AsArray("input_ranges entry");
      if (a.size() != 3) Fail("an input_ranges entry is [name, lo, hi]");
      BoxSet(&out, a[0].AsString("input name"),
             {DecodeBound(&a[1], -kInf), DecodeBound(&a[2], kInf)});
    }
    return out;
  }
  for (const auto& [name, r] : v.AsObject("input_ranges")) {
    if (r.is_array()) {
      const auto& a = r.AsArray();
      if (a.size() != 2) Fail("an input range is [lo, hi]");
      BoxSet(&out, name, {DecodeBound(&a[0], -kInf), DecodeBound(&a[1], kInf)});
    } else {
      const auto& obj = r.AsObject("input range");
      auto mn = obj.find("min");
      auto mx = obj.find("max");
      BoxSet(&out, name,
             {DecodeBound(mn == obj.end() ? nullptr : &mn->second, -kInf),
              DecodeBound(mx == obj.end() ? nullptr : &mx->second, kInf)});
    }
  }
  return out;
}

std::unordered_map<std::string, std::vector<interval::DimSpec>>
InputShapesFromJson(const std::string& text) {
  std::unordered_map<std::string, std::vector<interval::DimSpec>> out;
  if (text.empty()) return out;
  const json::Value v = json::Parse(text);
  for (const auto& [name, dims] : v.AsObject("input_shapes")) {
    std::vector<interval::DimSpec> specs;
    for (const auto& d : dims.AsArray("input_shapes entry")) {
      interval::DimSpec s;
      if (d.is_null()) {
        s.unbounded = true;
      } else if (d.is_number()) {
        s.exact = true;
        s.lo = d.AsInt("dim");
        s.hi = s.lo;
      } else {
        const auto& a = d.AsArray("dim range");
        if (a.size() != 2) Fail("a dim range is [lo, hi]");
        s.lo = a[0].AsInt("dim lo");
        if (!a[1].is_null()) s.hi = a[1].AsInt("dim hi");
      }
      specs.push_back(s);
    }
    out[name] = std::move(specs);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Graph facts (range_opt._Facts)

// onnx.shape_inference.infer_shapes(m) as the Python package runs it: only
// the standard domains have schemas there, so other domains are hidden.
void InferShapesLikePython(onnx::ModelProto* m) {
  static const std::unordered_set<std::string> kKnown = {
      "", "ai.onnx", "ai.onnx.ml", "ai.onnx.preview.training"};
  std::unordered_set<std::string> fn_domains;
  for (const auto& f : m->functions()) fn_domains.insert(f.domain());
  const std::string kMask = "onnxsim.range_opt.masked.";
  std::vector<std::pair<int, std::string>> masked;
  std::set<std::string> masked_domains;
  auto* g = m->mutable_graph();
  for (int i = 0; i < g->node_size(); ++i) {
    const std::string& d = g->node(i).domain();
    if (!kKnown.count(d) && !fn_domains.count(d)) {
      masked.emplace_back(i, d);
      masked_domains.insert(kMask + d);
      g->mutable_node(i)->set_domain(kMask + d);
    }
  }
  const int num_opsets = m->opset_import_size();
  for (const auto& d : masked_domains) {
    auto* op = m->add_opset_import();
    op->set_domain(d);
    op->set_version(1);
  }
  try {
    onnx::shape_inference::InferShapes(*m);
  } catch (const std::exception&) {
    // (non-strict Python inference does not raise for inference errors)
  }
  while (m->opset_import_size() > num_opsets) {
    m->mutable_opset_import()->RemoveLast();
  }
  for (const auto& [i, d] : masked) g->mutable_node(i)->set_domain(d);
}

struct DimFact {
  char kind = '?';  // 'v' value, 'p' param, '?' unknown
  int64_t value = 0;
  std::string param;
  bool operator==(const DimFact& o) const {
    return kind == o.kind && value == o.value && param == o.param;
  }
};

struct Const {
  int32_t dtype = 0;
  std::vector<int64_t> dims;
  std::optional<Array> arr;  // nullopt: numpy_helper could not decode it here
  std::pair<std::string, int> origin;
  int64_t size() const {
    int64_t n = 1;
    for (int64_t d : dims) n *= d;
    return n;
  }
};

// Python `name in mapping` for the `_subgraph_inputs` generator.
void SubgraphInputs(const onnx::NodeProto& node,
                    const std::function<void(const std::string&)>& emit) {
  for (const auto& a : node.attribute()) {
    std::vector<const onnx::GraphProto*> graphs;
    if (a.has_g()) graphs.push_back(&a.g());
    for (const auto& g : a.graphs()) graphs.push_back(&g);
    for (const auto* g : graphs) {
      for (const auto& n : g->node()) {
        for (const auto& x : n.input()) {
          if (!x.empty()) emit(x);
        }
        SubgraphInputs(n, emit);
      }
      for (const auto& o : g->output()) emit(o.name());
    }
  }
}

struct Facts {
  std::vector<const onnx::NodeProto*> nodes;
  std::unordered_map<std::string, int> producer;
  std::unordered_map<std::string, std::vector<std::pair<int, int>>> consumers;
  std::vector<std::string> outputs;
  std::unordered_set<std::string> output_set;
  std::vector<std::string> inputs;
  std::vector<std::string> const_order;
  std::unordered_map<std::string, Const> consts;
  std::unordered_map<std::string, int32_t> dtype;
  std::unordered_map<std::string, std::vector<DimFact>> dims;

  Facts(const onnx::ModelProto& model, bool infer = true) {
    const auto& g = model.graph();
    for (const auto& n : g.node()) nodes.push_back(&n);
    for (int i = 0; i < static_cast<int>(nodes.size()); ++i) {
      for (const auto& o : nodes[i]->output()) {
        if (!o.empty()) producer[o] = i;
      }
    }
    for (int i = 0; i < static_cast<int>(nodes.size()); ++i) {
      const auto& n = *nodes[i];
      for (int pos = 0; pos < n.input_size(); ++pos) {
        if (!n.input(pos).empty()) consumers[n.input(pos)].emplace_back(i, pos);
      }
      SubgraphInputs(
          n, [&](const std::string& x) { consumers[x].emplace_back(i, -1); });
    }
    for (const auto& o : g.output()) {
      outputs.push_back(o.name());
      output_set.insert(o.name());
    }
    std::unordered_set<std::string> init_names;
    for (const auto& t : g.initializer()) init_names.insert(t.name());
    for (const auto& i : g.input()) {
      if (!init_names.count(i.name())) inputs.push_back(i.name());
    }
    auto add_const = [&](const std::string& name, const TensorProto& t,
                         std::pair<std::string, int> origin) {
      Const c;
      c.dtype = t.data_type();
      c.dims.assign(t.dims().begin(), t.dims().end());
      try {
        if (t.data_type() != TensorProto::STRING)
          c.arr = interval::ArrayFromTensor(t);
      } catch (const std::exception&) {
      }
      c.origin = std::move(origin);
      if (!consts.count(name)) const_order.push_back(name);
      consts[name] = std::move(c);
    };
    for (int k = 0; k < g.initializer_size(); ++k) {
      add_const(g.initializer(k).name(), g.initializer(k), {"init", k});
    }
    for (int i = 0; i < static_cast<int>(nodes.size()); ++i) {
      const auto& n = *nodes[i];
      if (n.op_type() == "Constant" && n.domain().empty() &&
          n.output_size() > 0) {
        for (const auto& a : n.attribute()) {
          if (a.name() == "value") add_const(n.output(0), a.t(), {"node", i});
        }
      }
    }
    if (infer) {
      onnx::ModelProto inferred = model;
      InferShapesLikePython(&inferred);
      const auto& ig = inferred.graph();
      for (const auto* list : {&ig.input(), &ig.value_info(), &ig.output()}) {
        for (const auto& vi : *list) {
          if (!vi.type().has_tensor_type()) continue;
          const auto& tt = vi.type().tensor_type();
          if (!tt.elem_type()) continue;
          dtype[vi.name()] = tt.elem_type();
          if (tt.has_shape()) {
            std::vector<DimFact> d;
            for (const auto& x : tt.shape().dim()) {
              DimFact f;
              if (x.has_dim_value()) {
                f.kind = 'v';
                f.value = x.dim_value();
              } else if (x.has_dim_param()) {
                f.kind = 'p';
                f.param = x.dim_param();
              }
              d.push_back(f);
            }
            dims[vi.name()] = std::move(d);
          }
        }
      }
    }
    for (const auto& t : g.initializer()) {
      dtype[t.name()] = t.data_type();
      std::vector<DimFact> d;
      for (int64_t v : t.dims()) {
        DimFact f;
        f.kind = 'v';
        f.value = v;
        d.push_back(f);
      }
      dims[t.name()] = std::move(d);
    }
  }

  const Const* GetConst(const std::string& name) const {
    auto it = consts.find(name);
    return it == consts.end() ? nullptr : &it->second;
  }
  std::optional<int32_t> DType(const std::string& name) const {
    auto it = dtype.find(name);
    if (it == dtype.end()) return std::nullopt;
    return it->second;
  }
  const std::vector<DimFact>* Dims(const std::string& name) const {
    auto it = dims.find(name);
    return it == dims.end() ? nullptr : &it->second;
  }
  const std::vector<std::pair<int, int>>& Consumers(
      const std::string& name) const {
    static const std::vector<std::pair<int, int>> kNone;
    auto it = consumers.find(name);
    return it == consumers.end() ? kNone : it->second;
  }
  std::optional<int> Producer(const std::string& name) const {
    auto it = producer.find(name);
    if (it == producer.end()) return std::nullopt;
    return it->second;
  }

  bool SameShape(const std::string& a, const std::string& b) const {
    const auto* da = Dims(a);
    const auto* db = Dims(b);
    if (!da || !db || da->size() != db->size()) return false;
    for (size_t k = 0; k < da->size(); ++k) {
      if (!((*da)[k] == (*db)[k]) || (*da)[k].kind == '?') return false;
    }
    return true;
  }

  std::optional<int64_t> Numel(const std::string& name) const {
    const auto* d = Dims(name);
    if (!d) return std::nullopt;
    int64_t n = 1;
    for (const auto& x : *d) {
      if (x.kind != 'v') return std::nullopt;
      n *= x.value;
    }
    return n;
  }
};

// (malformed nodes without an input / output never match a rule)
bool HasIO(const onnx::NodeProto& n) {
  return n.input_size() > 0 && n.output_size() > 0;
}

std::string NodeLabel(const onnx::NodeProto& n, int idx) {
  return n.name().empty() ? n.op_type() + "#" + std::to_string(idx) : n.name();
}

// The numeric value of element k as Python's float(): unsigned 64-bit values
// are stored as their bit pattern.
double ConstValue(const Const& c, int64_t k) {
  const Array& a = *c.arr;
  if (a.dtype == TensorProto::UINT64)
    return static_cast<double>(static_cast<uint64_t>(a.i[k]));
  return a.at(k);
}

bool KindFIU(int32_t t) {
  switch (t) {
    case TensorProto::FLOAT:
    case TensorProto::DOUBLE:
    case TensorProto::FLOAT16:
    case TensorProto::INT8:
    case TensorProto::UINT8:
    case TensorProto::INT16:
    case TensorProto::UINT16:
    case TensorProto::INT32:
    case TensorProto::UINT32:
    case TensorProto::INT64:
    case TensorProto::UINT64:
      return true;
    default:
      return false;
  }
}

// range_opt._scalar_const
std::optional<double> ScalarConst(const Facts& f, const std::string& name) {
  if (name.empty()) return std::nullopt;
  const Const* c = f.GetConst(name);
  if (!c || !c->arr || c->size() != 1 || !KindFIU(c->dtype)) {
    return std::nullopt;
  }
  return ConstValue(*c, 0);
}

// ---------------------------------------------------------------------------
// Rewrites

using Proof = std::vector<std::pair<std::string, json::Value>>;

Rewrite MakeRewrite(const std::string& rule, const onnx::NodeProto& node,
                    int idx, std::string desc, Proof proof,
                    std::vector<json::Value> action) {
  Rewrite rw;
  rw.rule = rule;
  rw.node = NodeLabel(node, idx);
  rw.op_type = node.op_type();
  rw.description = std::move(desc);
  rw.proof = std::move(proof);
  rw.index = idx;
  rw.action = std::move(action);
  return rw;
}

Rewrite Bypass(const std::string& rule, int idx, const onnx::NodeProto& node,
               const std::string& src, std::string desc, Proof proof) {
  return MakeRewrite(rule, node, idx, std::move(desc), std::move(proof),
                     {Str("bypass"), Str(src)});
}

using RuleFn = std::function<std::optional<Rewrite>(
    const Facts&, int, const onnx::NodeProto&, const HullFn&, double)>;

std::optional<Rewrite> RuleDeadRelu(const Facts&, int idx,
                                    const onnx::NodeProto& node,
                                    const HullFn& H, double margin) {
  if (node.op_type() != "Relu" || !IsDefaultDomain(node.domain()) ||
      !HasIO(node))
    return std::nullopt;
  const std::string& x = node.input(0);
  auto h = H(x);
  if (!h || !(h->first >= margin)) return std::nullopt;
  return Bypass(
      "dead_relu", idx, node, x,
      "Relu(" + x + ") is the identity: " + x + " in " + Rng(*h) +
          " is non-negative",
      {{"tensor", Str(x)}, {"hull", HullJson(*h)}, {"needs", Str(">= 0")}});
}

std::optional<Rewrite> RuleDeadAbs(const Facts&, int idx,
                                   const onnx::NodeProto& node, const HullFn& H,
                                   double margin) {
  if (node.op_type() != "Abs" || !IsDefaultDomain(node.domain()) ||
      !HasIO(node))
    return std::nullopt;
  const std::string& x = node.input(0);
  auto h = H(x);
  if (!h) return std::nullopt;
  if (h->first >= margin) {
    return Bypass(
        "dead_abs", idx, node, x,
        "Abs(" + x + ") is the identity: " + x + " in " + Rng(*h) +
            " is non-negative",
        {{"tensor", Str(x)}, {"hull", HullJson(*h)}, {"needs", Str(">= 0")}});
  }
  if (h->second <= -margin) {
    return MakeRewrite(
        "dead_abs", node, idx,
        "Abs(" + x + ") is Neg: " + x + " in " + Rng(*h) + " is non-positive",
        {{"tensor", Str(x)}, {"hull", HullJson(*h)}, {"needs", Str("<= 0")}},
        {Str("to_neg")});
  }
  return std::nullopt;
}

struct ClipBounds {
  std::optional<double> lo, hi;
  std::string kind;
};

double AttrAsFloat(const onnx::AttributeProto& a) {
  if (a.type() == onnx::AttributeProto::INT) return static_cast<double>(a.i());
  return a.f();
}

std::optional<ClipBounds> GetClipBounds(const Facts& f,
                                        const onnx::NodeProto& node) {
  const auto* amin = FindAttr(node, "min");
  const auto* amax = FindAttr(node, "max");
  // {a.name: a} keeps the LAST attribute of a name
  for (const auto& a : node.attribute()) {
    if (a.name() == "min") amin = &a;
    if (a.name() == "max") amax = &a;
  }
  ClipBounds b;
  if (amin || amax) {
    if (amin) b.lo = AttrAsFloat(*amin);
    if (amax) b.hi = AttrAsFloat(*amax);
    b.kind = "attrs";
    return b;
  }
  if (node.input_size() > 1 && !node.input(1).empty()) {
    b.lo = ScalarConst(f, node.input(1));
    if (!b.lo) return std::nullopt;
  }
  if (node.input_size() > 2 && !node.input(2).empty()) {
    b.hi = ScalarConst(f, node.input(2));
    if (!b.hi) return std::nullopt;
  }
  b.kind = "inputs";
  return b;
}

std::string OptRepr(const std::optional<double>& v) {
  return v ? PyRepr(*v) : "None";
}
json::Value OptNum(const std::optional<double>& v) {
  return v ? Num(*v) : json::Value::Null();
}

std::optional<Rewrite> RuleDeadClip(const Facts& f, int idx,
                                    const onnx::NodeProto& node,
                                    const HullFn& H, double margin) {
  if (node.op_type() != "Clip" || !IsDefaultDomain(node.domain()) ||
      !HasIO(node))
    return std::nullopt;
  auto b = GetClipBounds(f, node);
  const std::string& x = node.input(0);
  auto h = H(x);
  if (!b || !h) return std::nullopt;
  const bool lo_ok = !b->lo || h->first >= *b->lo + margin;
  const bool hi_ok = !b->hi || h->second <= *b->hi - margin;
  const std::string rng = Rng(*h);
  Proof proof = {{"tensor", Str(x)},
                 {"hull", HullJson(*h)},
                 {"clip", json::Value::Array({OptNum(b->lo), OptNum(b->hi)})}};
  const std::string head =
      "Clip(" + x + ", " + OptRepr(b->lo) + ", " + OptRepr(b->hi) + ")";
  if (lo_ok && hi_ok) {
    return Bypass("dead_clip", idx, node, x,
                  head + " is the identity: " + x + " in " + rng +
                      " already satisfies both bounds",
                  proof);
  }
  if (b->lo && b->hi && lo_ok != hi_ok) {
    const std::string drop = lo_ok ? "min" : "max";
    proof.emplace_back("dropped", Str(drop));
    return MakeRewrite(
        "dead_clip", node, idx,
        head + " keeps only its " + std::string(lo_ok ? "max" : "min") +
            " bound: " + x + " in " + rng + " already satisfies the " + drop +
            " bound",
        std::move(proof), {Str("clip_drop"), Str(drop), Str(b->kind)});
  }
  return std::nullopt;
}

std::optional<Rewrite> RuleDeadMinMax(const Facts& f, int idx,
                                      const onnx::NodeProto& node,
                                      const HullFn& H, double margin) {
  if ((node.op_type() != "Min" && node.op_type() != "Max") ||
      !IsDefaultDomain(node.domain()))
    return std::nullopt;
  if (node.input_size() != 2 || node.input(0).empty() ||
      node.input(1).empty() || !HasIO(node))
    return std::nullopt;
  const std::string& a = node.input(0);
  const std::string& b = node.input(1);
  const std::string& out = node.output(0);
  const bool is_max = node.op_type() == "Max";
  for (const auto& [keep, other] :
       {std::pair<std::string, std::string>{a, b}, {b, a}}) {
    auto hk = H(keep);
    auto ho = H(other);
    if (!hk || !ho || !f.SameShape(keep, out)) continue;
    if ((is_max && hk->first >= ho->second + margin) ||
        (!is_max && hk->second <= ho->first - margin)) {
      const std::string op = is_max ? ">=" : "<=";
      return Bypass("dead_minmax", idx, node, keep,
                    node.op_type() + "(" + a + ", " + b + ") is " + keep +
                        ": " + keep + " in " + Rng(*hk) + " is always " + op +
                        " " + other + " in " + Rng(*ho),
                    {{"kept", Str(keep)},
                     {"kept_hull", HullJson(*hk)},
                     {"other", Str(other)},
                     {"other_hull", HullJson(*ho)}});
    }
  }
  return std::nullopt;
}

bool IsCmp(const std::string& t) {
  return t == "Greater" || t == "Less" || t == "GreaterOrEqual" ||
         t == "LessOrEqual" || t == "Equal";
}

// range_opt._decide
std::optional<bool> Decide(const Facts& f, const std::string& name,
                           const HullFn& H, double margin, int depth = 0) {
  if (depth > 4) return std::nullopt;
  const Const* c = f.GetConst(name);
  if (c && c->dtype == TensorProto::BOOL && c->arr && c->size()) {
    bool all = true, any = false;
    for (int64_t v : c->arr->i) {
      all = all && v != 0;
      any = any || v != 0;
    }
    if (all) return true;
    if (!any) return false;
    return std::nullopt;
  }
  auto i = f.Producer(name);
  if (!i) return std::nullopt;
  const auto& n = *f.nodes[*i];
  if (!IsDefaultDomain(n.domain())) return std::nullopt;
  if (n.op_type() == "Not") {
    auto d = Decide(f, n.input(0), H, margin, depth + 1);
    if (!d) return std::nullopt;
    return !*d;
  }
  if ((n.op_type() == "And" || n.op_type() == "Or") && n.input_size() == 2) {
    auto x = Decide(f, n.input(0), H, margin, depth + 1);
    auto y = Decide(f, n.input(1), H, margin, depth + 1);
    if (n.op_type() == "And") {
      if ((x && !*x) || (y && !*y)) return false;
      if (x && *x && y && *y) return true;
      return std::nullopt;
    }
    if ((x && *x) || (y && *y)) return true;
    if (x && !*x && y && !*y) return false;
    return std::nullopt;
  }
  if (IsCmp(n.op_type()) && n.input_size() == 2) {
    auto ha = H(n.input(0));
    auto hb = H(n.input(1));
    if (!ha || !hb) return std::nullopt;
    const auto& [a0, a1] = *ha;
    const auto& [b0, b1] = *hb;
    const std::string& t = n.op_type();
    if (t == "Greater") {
      if (a0 > b1 + margin) return true;
      if (a1 <= b0 - margin) return false;
      return std::nullopt;
    }
    if (t == "Less") {
      if (a1 < b0 - margin) return true;
      if (a0 >= b1 + margin) return false;
      return std::nullopt;
    }
    if (t == "GreaterOrEqual") {
      if (a0 >= b1 + margin) return true;
      if (a1 < b0 - margin) return false;
      return std::nullopt;
    }
    if (t == "LessOrEqual") {
      if (a1 <= b0 - margin) return true;
      if (a0 > b1 + margin) return false;
      return std::nullopt;
    }
    if (a1 < b0 - margin || b1 < a0 - margin) return false;
    if (a0 == a1 && a1 == b0 && b0 == b1) return true;
  }
  return std::nullopt;
}

std::optional<Rewrite> RuleDecidedWhere(const Facts& f, int idx,
                                        const onnx::NodeProto& node,
                                        const HullFn& H, double margin) {
  if (node.op_type() != "Where" || !IsDefaultDomain(node.domain()) ||
      node.input_size() != 3 || !HasIO(node))
    return std::nullopt;
  auto d = Decide(f, node.input(0), H, margin);
  if (!d) return std::nullopt;
  const std::string& keep = *d ? node.input(1) : node.input(2);
  if (!f.SameShape(keep, node.output(0))) return std::nullopt;
  return Bypass(
      "decided_where", idx, node, keep,
      "Where(" + node.input(0) + ", ...) is its " +
          std::string(*d ? "then" : "else") + " input " + keep +
          ": the condition is " + PyBool(*d) + " everywhere in the box",
      {{"condition", Str(node.input(0))}, {"decided", json::Value::Bool(*d)}});
}

// {a.name: a for a in node.attribute}[name] (the last of that name)
const onnx::AttributeProto* LastAttr(const onnx::NodeProto& n,
                                     const std::string& name) {
  const onnx::AttributeProto* r = nullptr;
  for (const auto& a : n.attribute()) {
    if (a.name() == name) r = &a;
  }
  return r;
}

std::optional<Rewrite> RuleDecidedIf(const Facts& f, int idx,
                                     const onnx::NodeProto& node,
                                     const HullFn& H, double margin) {
  if (node.op_type() != "If" || !IsDefaultDomain(node.domain()) ||
      node.input_size() == 0)
    return std::nullopt;
  auto d = Decide(f, node.input(0), H, margin);
  if (!d) return std::nullopt;
  const auto* attr = LastAttr(node, *d ? "then_branch" : "else_branch");
  if (!attr) Fail("If without its branch");
  const auto& br = attr->g();
  for (const auto& n : br.node()) {
    for (const auto& a : n.attribute()) {
      if (a.has_g() || a.graphs_size()) return std::nullopt;
    }
  }
  if (br.output_size() != node.output_size()) return std::nullopt;
  return MakeRewrite(
      "decided_if", node, idx,
      "If(" + node.input(0) + ") is inlined to its " +
          std::string(*d ? "then" : "else") + " branch: the condition is " +
          PyBool(*d) + " everywhere in the box",
      {{"condition", Str(node.input(0))}, {"decided", json::Value::Bool(*d)}},
      {Str("inline_if"), json::Value::Bool(*d)});
}

// _INT_RANGE: (lo, hi) with hi == UINT64_MAX flagged.
struct IntRange {
  int64_t lo;
  int64_t hi;
  bool hi_u64max = false;
};

std::optional<IntRange> IntRangeOf(int32_t t) {
  switch (t) {
    case TensorProto::INT8:
      return IntRange{-128, 127};
    case TensorProto::UINT8:
      return IntRange{0, 255};
    case TensorProto::INT16:
      return IntRange{-32768, 32767};
    case TensorProto::UINT16:
      return IntRange{0, 65535};
    case TensorProto::INT32:
      return IntRange{kInt32Min, kInt32Max};
    case TensorProto::UINT32:
      return IntRange{0, 4294967295LL};
    case TensorProto::INT64:
      return IntRange{std::numeric_limits<int64_t>::min(),
                      std::numeric_limits<int64_t>::max()};
    case TensorProto::UINT64:
      return IntRange{0, 0, true};
    default:
      return std::nullopt;
  }
}

double HiAsFloat(const IntRange& r) {
  return r.hi_u64max ? 18446744073709551616.0 : static_cast<double>(r.hi);
}

// Exact Python comparisons of a float with an int.
bool FloatGeInt(double d, int64_t m) {
  if (std::isnan(d)) return false;
  if (d >= 9223372036854775808.0) return true;
  if (d < -9223372036854775808.0) return false;
  return static_cast<int64_t>(std::floor(d)) >= m;
}
bool FloatLeInt(double d, int64_t m) {
  if (std::isnan(d)) return false;
  if (d >= 9223372036854775808.0) return false;
  if (d < -9223372036854775808.0) return true;
  return static_cast<int64_t>(std::ceil(d)) <= m;
}
bool FloatLeHi(double d, const IntRange& r) {
  if (r.hi_u64max) return d < 18446744073709551616.0;
  return FloatLeInt(d, r.hi);
}

std::optional<int> FloatExactBits(int32_t t) {
  switch (t) {
    case TensorProto::FLOAT16:
      return 11;
    case TensorProto::BFLOAT16:
      return 8;
    case TensorProto::FLOAT:
      return 24;
    case TensorProto::DOUBLE:
      return 53;
    default:
      return std::nullopt;
  }
}

std::optional<std::set<int32_t>> FloatWiden(int32_t t) {
  switch (t) {
    case TensorProto::FLOAT16:
    case TensorProto::BFLOAT16:
      return std::set<int32_t>{TensorProto::FLOAT, TensorProto::DOUBLE};
    case TensorProto::FLOAT:
      return std::set<int32_t>{TensorProto::DOUBLE};
    case TensorProto::DOUBLE:
      return std::set<int32_t>{};
    default:
      return std::nullopt;
  }
}

// range_opt._lossless (`h` is set whenever `src` is an integer type, as the
// only caller guarantees).
bool Lossless(int32_t src, int32_t mid, const std::optional<Hull>& h) {
  if (src == mid) return true;
  if (auto sr = IntRangeOf(src)) {
    const double lo = h ? h->first : static_cast<double>(sr->lo);
    const double hi = h ? h->second : HiAsFloat(*sr);
    if (auto mr = IntRangeOf(mid)) {
      return FloatGeInt(lo, mr->lo) && FloatLeHi(hi, *mr);
    }
    if (auto bits = FloatExactBits(mid)) {
      const double bound = std::ldexp(1.0, *bits);
      return lo >= -bound && hi <= bound;
    }
    return false;
  }
  if (auto w = FloatWiden(src)) return w->count(mid) > 0;
  return false;
}

std::optional<Rewrite> RuleCast(const Facts& f, int idx,
                                const onnx::NodeProto& node, const HullFn& H,
                                double) {
  if (node.op_type() != "Cast" || !IsDefaultDomain(node.domain()) ||
      !HasIO(node))
    return std::nullopt;
  auto to = FirstAttrInt(node, "to");
  const std::string& x = node.input(0);
  auto src = f.DType(x);
  if (!to || !src) return std::nullopt;
  if (*src == *to) {
    const std::string tn = DataTypeName(*to);
    return Bypass("cast_noop", idx, node, x,
                  "Cast(" + x + ") is the identity: it is already " + tn,
                  {{"tensor", Str(x)}, {"dtype", Str(tn)}});
  }
  auto p = f.Producer(x);
  if (!p || f.nodes[*p]->op_type() != "Cast") return std::nullopt;
  const auto& inner = *f.nodes[*p];
  auto a_type = FirstAttrInt(inner, "to");
  const std::string& root = inner.input(0);
  if (!a_type || f.DType(root) != std::optional<int32_t>(*to))
    return std::nullopt;
  auto full = IntRangeOf(static_cast<int32_t>(*to));
  auto h = H(root);
  if (full) {
    const double lo_t = static_cast<double>(full->lo);
    const double hi_t = HiAsFloat(*full);
    if (!h) {
      h = Hull{lo_t, hi_t};
    } else {
      // Python max(a, b) / min(a, b)
      h = Hull{std::max(h->first, lo_t), std::min(h->second, hi_t)};
    }
  }
  if (!Lossless(static_cast<int32_t>(*to), static_cast<int32_t>(*a_type), h))
    return std::nullopt;
  const std::string an = DataTypeName(*a_type);
  const std::string tn = DataTypeName(*to);
  const std::string hs =
      h ? "[" + PyRepr(h->first) + ", " + PyRepr(h->second) + "]" : "None";
  return Bypass("cast_roundtrip", idx, node, root,
                "Cast(" + an + ") then Cast(" + tn + ") of " + root +
                    " is the identity: every value of " + root + " (hull " +
                    hs + ") is exact in " + an,
                {{"tensor", Str(root)},
                 {"hull", h ? HullJson(*h) : json::Value::Null()},
                 {"via", Str(an)}});
}

// ---- integer narrowing

bool IsIndexUse(const std::string& op, int pos) {
  return (op == "Gather" || op == "GatherElements") && pos == 1;
}
bool IsSlicePos(int pos) { return pos >= 1 && pos <= 4; }

std::vector<std::string> SliceInputs(const onnx::NodeProto& n) {
  std::vector<std::string> out;
  for (int p = 1; p <= 4; ++p) {
    if (n.input_size() > p && !n.input(p).empty()) out.push_back(n.input(p));
  }
  return out;
}

std::vector<std::string> Roles(const Facts& f,
                               const std::vector<std::pair<int, int>>& uses) {
  std::set<std::string> s;
  for (const auto& [i, pos] : uses)
    s.insert(f.nodes[i]->op_type() + "[" + std::to_string(pos) + "]");
  return {s.begin(), s.end()};
}

std::string Join(const std::vector<std::string>& v, const std::string& sep) {
  std::string out;
  for (size_t k = 0; k < v.size(); ++k) out += (k ? sep : "") + v[k];
  return out;
}

std::vector<Rewrite> RuleNarrowConstIndex(const Facts& f) {
  std::vector<Rewrite> out;
  for (const auto& name : f.const_order) {
    const Const& c = f.consts.at(name);
    if (c.dtype != TensorProto::INT64 || f.output_set.count(name)) continue;
    if (!c.arr) continue;
    const auto& uses = f.Consumers(name);
    if (uses.empty()) continue;
    bool ok = true;
    bool clampable = true;
    for (const auto& [i, pos] : uses) {
      const auto& n = *f.nodes[i];
      if (!IsDefaultDomain(n.domain()) || pos < 0) {
        ok = false;
        break;
      }
      if (IsIndexUse(n.op_type(), pos)) {
        clampable = false;
      } else if (n.op_type() == "Slice" && IsSlicePos(pos)) {
        clampable = clampable && (pos == 1 || pos == 2);
        for (const auto& other : SliceInputs(n)) {
          const Const* oc = f.GetConst(other);
          if (!oc || oc->dtype != TensorProto::INT64) ok = false;
        }
      } else {
        ok = false;
      }
      if (!ok) break;
    }
    if (!ok) continue;
    const auto& v = c.arr->i;
    bool fits = true;
    int64_t mn = 0, mx = 0;
    if (!v.empty()) {
      mn = *std::min_element(v.begin(), v.end());
      mx = *std::max_element(v.begin(), v.end());
      fits = mn >= kInt32Min && mx <= kInt32Max;
    }
    if (!fits && !clampable) continue;
    const int i0 = uses[0].first;
    const auto roles = Roles(f, uses);
    Rewrite rw = MakeRewrite(
        "narrow_const_index", *f.nodes[i0], i0,
        "constant int64 tensor " + name + " used as " + Join(roles, ", ") +
            " becomes int32" +
            (fits ? ""
                  : " (out-of-range Slice bounds clamped to +-(2^31-1): "
                    "Slice clamps to the dimension anyway)"),
        {{"tensor", Str(name)},
         {"min", v.empty() ? json::Value::Null() : json::Value::Int(mn)},
         {"max", v.empty() ? json::Value::Null() : json::Value::Int(mx)},
         {"clamped", json::Value::Bool(!fits)},
         {"uses", StrList(roles)}},
        {Str("retype_const"), Str(name), json::Value::Bool(!fits)});
    rw.unconditional = true;
    out.push_back(std::move(rw));
  }
  return out;
}

std::vector<Rewrite> RuleNarrowInput(const Facts& f, const HullFn& H,
                                     bool allow) {
  std::vector<Rewrite> out;
  for (const auto& name : f.inputs) {
    if (f.DType(name) != std::optional<int32_t>(TensorProto::INT64)) continue;
    auto h = H(name);
    const auto& uses = f.Consumers(name);
    if (!h || uses.empty() ||
        !(h->first >= static_cast<double>(kInt32Min) &&
          h->second <= static_cast<double>(kInt32Max)))
      continue;
    bool all = true;
    for (const auto& [i, pos] : uses) {
      const auto& n = *f.nodes[i];
      if (!(pos >= 0 && IsDefaultDomain(n.domain()) &&
            (IsIndexUse(n.op_type(), pos) || n.op_type() == "Cast"))) {
        all = false;
        break;
      }
    }
    if (!all) continue;
    const auto roles = Roles(f, uses);
    Rewrite rw;
    rw.rule = "narrow_input";
    rw.node = "<input " + name + ">";
    rw.op_type = "graph input";
    rw.description = "graph input " + name + " int64 -> int32 (used only as " +
                     Join(roles, ", ") + "; hull [" + PyFmt(h->first, "%.0f") +
                     ", " + PyFmt(h->second, "%.0f") +
                     "] fits int32). Callers must now feed int32.";
    rw.proof = {{"tensor", Str(name)},
                {"hull", HullJson(*h)},
                {"uses", StrList(roles)}};
    rw.applies = allow;
    rw.interface_change = true;
    rw.index = uses[0].first;
    rw.action = {Str("retype_input"), Str(name)};
    out.push_back(std::move(rw));
  }
  return out;
}

// ---- decomposed softmax

std::optional<std::vector<int64_t>> ReduceAxes(const Facts& f,
                                               const onnx::NodeProto& node,
                                               int64_t rank) {
  std::optional<std::vector<int64_t>> ax;
  for (const auto& a : node.attribute()) {
    if (a.name() == "axes")
      ax = std::vector<int64_t>(a.ints().begin(), a.ints().end());
  }
  if (!ax && node.input_size() > 1 && !node.input(1).empty()) {
    const Const* c = f.GetConst(node.input(1));
    if (!c || !c->arr) return std::nullopt;
    std::vector<int64_t> v;
    for (int64_t k = 0; k < c->arr->size(); ++k) {
      if (c->arr->is_float()) {
        const double d = c->arr->f[k];
        if (!std::isfinite(d)) return std::nullopt;
        v.push_back(static_cast<int64_t>(d));
      } else {
        v.push_back(c->arr->i[k]);
      }
    }
    ax = v;
  }
  std::vector<int64_t> out;
  if (!ax) {
    for (int64_t k = 0; k < rank; ++k) out.push_back(k);
    return out;
  }
  if (rank == 0 && !ax->empty()) return std::nullopt;  // Python: modulo by 0
  for (int64_t v : *ax) out.push_back(((v % rank) + rank) % rank);
  std::sort(out.begin(), out.end());
  return out;
}

int64_t Keepdims(const onnx::NodeProto& n) {
  return FirstAttrInt(n, "keepdims").value_or(1);
}

std::optional<Rewrite> RuleSoftmaxNoMax(const Facts& f, int idx,
                                        const onnx::NodeProto& node,
                                        const HullFn& H, double margin) {
  if (node.op_type() != "Exp" || !IsDefaultDomain(node.domain()) ||
      !HasIO(node))
    return std::nullopt;
  const std::string& d = node.input(0);
  auto p = f.Producer(d);
  if (!p || f.nodes[*p]->op_type() != "Sub" || f.nodes[*p]->input_size() != 2)
    return std::nullopt;
  const auto& sub = *f.nodes[*p];
  const std::string& x = sub.input(0);
  const std::string& m = sub.input(1);
  auto pm = f.Producer(m);
  if (!pm || f.nodes[*pm]->op_type() != "ReduceMax" ||
      f.nodes[*pm]->input(0) != x)
    return std::nullopt;
  const auto& rmax = *f.nodes[*pm];
  if (f.Consumers(d) != std::vector<std::pair<int, int>>{{idx, 0}})
    return std::nullopt;
  const std::string& e = node.output(0);
  const auto& cons = f.Consumers(e);
  std::vector<std::string> kinds;
  for (const auto& [i, pos] : cons) kinds.push_back(f.nodes[i]->op_type());
  std::sort(kinds.begin(), kinds.end());
  if (kinds != std::vector<std::string>{"Div", "ReduceSum"})
    return std::nullopt;
  int rs_i = -1, dv_i = -1, dv_pos = -1;
  for (const auto& [i, pos] : cons) {
    if (rs_i < 0 && f.nodes[i]->op_type() == "ReduceSum") rs_i = i;
    if (dv_i < 0 && f.nodes[i]->op_type() == "Div") {
      dv_i = i;
      dv_pos = pos;
    }
  }
  const auto& rsum = *f.nodes[rs_i];
  const auto& div = *f.nodes[dv_i];
  if (dv_pos != 0 || div.input(1) != rsum.output(0) ||
      f.Consumers(rsum.output(0)) !=
          std::vector<std::pair<int, int>>{{dv_i, 1}})
    return std::nullopt;
  const auto* dims = f.Dims(x);
  if (f.DType(x) != std::optional<int32_t>(TensorProto::FLOAT) || !dims)
    return std::nullopt;
  const int64_t rank = static_cast<int64_t>(dims->size());
  auto ax_max = ReduceAxes(f, rmax, rank);
  auto ax_sum = ReduceAxes(f, rsum, rank);
  if (!ax_max || !ax_sum || *ax_max != *ax_sum || Keepdims(rmax) != 1 ||
      Keepdims(rsum) != 1)
    return std::nullopt;
  int64_t n = 1;
  for (int64_t a : *ax_max) {
    if ((*dims)[a].kind != 'v') return std::nullopt;
  }
  for (int64_t a : *ax_max) n *= (*dims)[a].value;
  auto h = H(x);
  if (!h || n < 1) return std::nullopt;
  const double ln_n = std::log(static_cast<double>(n));
  if (!(h->second + ln_n <= kExpHi - margin && h->first >= kExpLo + margin))
    return std::nullopt;
  return MakeRewrite(
      "softmax_no_max", node, idx,
      "decomposed softmax over " + x +
          ": the max subtraction is dropped; logits in " + Rng(*h) + " over " +
          std::to_string(n) +
          " elements keep exp(x) finite and exp(sum) normal in float32",
      {{"tensor", Str(x)},
       {"hull", HullJson(*h)},
       {"reduced_elements", json::Value::Int(n)},
       {"needs", Str("hi + ln(n) <= " + PyRepr(kExpHi) +
                     " and lo >= " + PyRepr(kExpLo))}},
      {Str("bypass_index"), json::Value::Int(*p), Str(x)});
}

// _NODE_RULES, in dict order.
const std::vector<std::pair<std::string, RuleFn>>& NodeRules() {
  static const std::vector<std::pair<std::string, RuleFn>> r = {
      {"dead_relu", RuleDeadRelu},
      {"dead_abs", RuleDeadAbs},
      {"dead_clip", RuleDeadClip},
      {"dead_minmax", RuleDeadMinMax},
      {"decided_where", RuleDecidedWhere},
      {"decided_if", RuleDecidedIf},
      {"cast_noop", RuleCast},
      {"cast_roundtrip", RuleCast},
      {"softmax_no_max", RuleSoftmaxNoMax}};
  return r;
}

const RuleFn* FindNodeRule(const std::string& rule) {
  for (const auto& [name, fn] : NodeRules()) {
    if (name == rule) return &fn;
  }
  return nullptr;
}

// ---- report-only

// numpy's pairwise summation (pairwise_sum_DOUBLE) of n values at stride.
double PairwiseSum(const double* a, int64_t n, int64_t stride) {
  if (n < 8) {
    double res = 0.;
    for (int64_t i = 0; i < n; ++i) res += a[i * stride];
    return res;
  }
  if (n <= 128) {
    double r[8];
    for (int j = 0; j < 8; ++j) r[j] = a[j * stride];
    int64_t i;
    for (i = 8; i < n - (n % 8); i += 8) {
      for (int j = 0; j < 8; ++j) r[j] += a[(i + j) * stride];
    }
    double res =
        ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) res += a[i * stride];
    return res;
  }
  int64_t n2 = n / 2;
  n2 -= n2 % 8;
  return PairwiseSum(a, n2, stride) +
         PairwiseSum(a + n2 * stride, n - n2, stride);
}

// np.max(x.sum(axis)) of a C-contiguous array viewed as [outer, red, inner]:
// numpy sums a reduced axis pairwise when it is the innermost non-trivial
// axis, otherwise it accumulates outer slices sequentially.
std::optional<double> MaxOfSum(const std::vector<double>& w, int64_t outer,
                               int64_t red, int64_t inner) {
  if (outer * inner == 0) return std::nullopt;  // max of an empty array
  double best = 0;
  bool first = true;
  for (int64_t o = 0; o < outer; ++o) {
    for (int64_t k = 0; k < inner; ++k) {
      const double* p = w.data() + o * red * inner + k;
      double s;
      if (inner == 1) {
        s = PairwiseSum(p, red, 1);
      } else {
        s = red ? p[0] : 0.0;
        for (int64_t r = 1; r < red; ++r) s += p[r * inner];
      }
      if (first) {
        best = s;
        first = false;
      } else if (std::isnan(best) || std::isnan(s)) {
        best = kNaN;
      } else if (s > best) {
        best = s;
      }
    }
  }
  return best;
}

std::optional<Rewrite> ReportFp16(const Facts& f, const HullFn& H) {
  std::vector<json::Value> unsafe;
  int64_t checked = 0, safe = 0, unbounded = 0;
  auto entry = [](const std::string& t, const std::string& op, double m,
                  const std::string& why) {
    return json::Value::Object({{"tensor", Str(t)},
                                {"op", Str(op)},
                                {"max_abs", Num(m)},
                                {"why", Str(why)}});
  };
  for (const auto* np : f.nodes) {
    const auto& n = *np;
    for (const auto& o : n.output()) {
      if (o.empty() || f.DType(o) != std::optional<int32_t>(TensorProto::FLOAT))
        continue;
      auto h = H(o);
      if (!h) continue;
      ++checked;
      const double m = std::max(std::fabs(h->first), std::fabs(h->second));
      if (std::isinf(m)) {
        ++unbounded;
      } else if (m > kFp16Max) {
        unsafe.push_back(
            entry(o, n.op_type(), m, "proven bound exceeds float16"));
      } else {
        ++safe;
      }
    }
    if (n.op_type() == "Exp" && n.input_size() > 0) {
      auto h = H(n.input(0));
      if (h && std::isfinite(h->second) && h->second > std::log(kFp16Max)) {
        unsafe.push_back(entry(n.output(0), "Exp", h->second,
                               "exp operand above ln(65504)"));
      }
    }
    if ((n.op_type() == "MatMul" || n.op_type() == "Gemm" ||
         n.op_type() == "Conv") &&
        n.input_size() > 1 && f.GetConst(n.input(1))) {
      const Const& c = *f.GetConst(n.input(1));
      auto hx = H(n.input(0));
      if (!c.arr || !hx || c.dims.size() < 2) continue;
      std::vector<double> w = c.arr->AsDouble();
      if (c.dtype == TensorProto::UINT64) {
        for (size_t k = 0; k < w.size(); ++k)
          w[k] = static_cast<double>(static_cast<uint64_t>(c.arr->i[k]));
      }
      for (double& v : w) v = std::fabs(v);
      const auto& s = c.dims;
      int64_t total = 1;
      for (int64_t d : s) total *= d;
      std::optional<double> mx;
      bool transB = false;
      for (const auto& a : n.attribute()) {
        if (a.name() == "transB" && a.i()) transB = true;
      }
      if (n.op_type() == "Conv") {
        // w.reshape(O, -1).sum(axis=1)
        const int64_t rows = s[0];
        mx = MaxOfSum(w, rows, rows ? total / rows : 0, 1);
      } else if (n.op_type() == "Gemm" && transB) {
        // w.sum(axis=1)
        int64_t inner = 1;
        for (size_t k = 2; k < s.size(); ++k) inner *= s[k];
        mx = MaxOfSum(w, s[0], s[1], inner);
      } else {
        // w.reshape(-1, w.shape[-1]).sum(axis=0)
        const int64_t last = s.back();
        mx = MaxOfSum(w, 1, last ? total / last : 0, last);
      }
      if (!mx) continue;
      const double bound =
          *mx * std::max(std::fabs(hx->first), std::fabs(hx->second));
      if (std::isfinite(bound) && bound > kFp16Max) {
        unsafe.push_back(entry(n.output(0), n.op_type(), bound,
                               "accumulator bound sum|w|*max|x| exceeds "
                               "float16"));
      }
    }
  }
  if (checked == 0) return std::nullopt;
  Rewrite rw;
  rw.rule = "fp16_risk";
  rw.node = "<model>";
  rw.op_type = "report";
  rw.description =
      "of " + std::to_string(checked) +
      " float32 tensors with a proven range: " + std::to_string(safe) +
      " are proven inside float16; " + std::to_string(unsafe.size()) +
      " finding(s) have a proven bound beyond float16 (tensor range, Exp "
      "operand or accumulator sum|w|*max|x|), so overflow is not excluded -- "
      "intervals over-approximate, so this is a risk, not a certainty; " +
      std::to_string(unbounded) +
      " have no finite bound (unknown) -- informational, never applied";
  const int64_t risk_count = static_cast<int64_t>(unsafe.size());
  if (unsafe.size() > 25) unsafe.resize(25);
  rw.proof = {{"checked", json::Value::Int(checked)},
              {"safe_count", json::Value::Int(safe)},
              {"risk_count", json::Value::Int(risk_count)},
              {"unbounded_count", json::Value::Int(unbounded)},
              {"risk", json::Value::Array(std::move(unsafe))}};
  rw.applies = false;
  return rw;
}

std::optional<Rewrite> ReportInt64(const Facts& f, const HullFn& H) {
  std::vector<std::string> fits;
  int64_t total = 0;
  for (const auto* np : f.nodes) {
    for (const auto& o : np->output()) {
      if (!o.empty() &&
          f.DType(o) == std::optional<int32_t>(TensorProto::INT64) &&
          !f.GetConst(o)) {
        ++total;
        auto h = H(o);
        if (h && h->first >= static_cast<double>(kInt32Min) &&
            h->second <= static_cast<double>(kInt32Max))
          fits.push_back(o);
      }
    }
  }
  if (total == 0) return std::nullopt;
  Rewrite rw;
  rw.rule = "int64_fits_int32";
  rw.node = "<model>";
  rw.op_type = "report";
  rw.description =
      std::to_string(fits.size()) + " of " + std::to_string(total) +
      " computed int64 tensors have a proven range that fits int32 (report "
      "only: ops such as Reshape/Expand/Tile/ConstantOfShape require int64 "
      "shape operands)";
  const int64_t nfits = static_cast<int64_t>(fits.size());
  if (fits.size() > 15) fits.resize(15);
  rw.proof = {{"fits", json::Value::Int(nfits)},
              {"computed_int64", json::Value::Int(total)},
              {"examples", StrList(fits)}};
  rw.applies = false;
  return rw;
}

// ---- analysis helpers

HullFn ResultHulls(std::shared_ptr<const interval::Result> res) {
  return [res](const std::string& name) -> std::optional<Hull> {
    if (!res->Find(name) && !res->ranged.count(name)) return std::nullopt;
    Hull h;
    try {
      h = res->HullOf(name);
    } catch (const std::exception&) {
      return std::nullopt;
    }
    if (std::isnan(h.first) || std::isnan(h.second)) return std::nullopt;
    return h;
  };
}

interval::Options PropagateOptions(const Box& box, const AnalyzeOptions& o) {
  interval::Options io;
  for (const auto& [k, v] : box) io.input_ranges[k] = v;
  io.input_shapes = o.input_shapes;
  return io;
}

std::vector<std::string> OperandNames(const Facts& f,
                                      const onnx::NodeProto& node) {
  const std::string& t = node.op_type();
  if (t == "Relu" || t == "Abs" || t == "Clip") return {node.input(0)};
  if ((t == "Min" || t == "Max") && node.input_size() == 2)
    return {node.input(0), node.input(1)};
  if ((t == "Where" || t == "If") && node.input_size() > 0) {
    std::vector<std::string> out, stack = {node.input(0)};
    for (int k = 0; k < 8; ++k) {
      if (stack.empty()) break;
      const std::string c = stack.back();
      stack.pop_back();
      auto i = f.Producer(c);
      if (!i) continue;
      const auto& n = *f.nodes[*i];
      if (IsCmp(n.op_type())) {
        for (const auto& x : n.input()) out.push_back(x);
      } else if (n.op_type() == "Not" || n.op_type() == "And" ||
                 n.op_type() == "Or") {
        for (const auto& x : n.input()) stack.push_back(x);
      }
    }
    return out;
  }
  return {};
}

bool ProofHas(const Proof& p, const std::string& key) {
  for (const auto& [k, v] : p) {
    if (k == key) return true;
  }
  return false;
}

bool SameAction(const std::vector<json::Value>& a,
                const std::vector<json::Value>& b) {
  return json::Value::Array(a).Dump() == json::Value::Array(b).Dump();
}

// ---------------------------------------------------------------------------
// Applying (range_opt._Editor)

onnx::NodeProto MakeNode(const std::string& op, const std::string& in,
                         const std::string& out, const std::string& name) {
  onnx::NodeProto n;
  n.set_op_type(op);
  n.add_input(in);
  n.add_output(out);
  if (!name.empty()) n.set_name(name);
  return n;
}

void AllReads(const onnx::NodeProto& n, std::unordered_set<std::string>* used) {
  for (const auto& x : n.input()) {
    if (!x.empty()) used->insert(x);
  }
  SubgraphInputs(n, [&](const std::string& x) { used->insert(x); });
}

class Editor {
 public:
  explicit Editor(const onnx::ModelProto& model) : model_(model) {
    g_ = model_.mutable_graph();
    nodes_.assign(g_->node().begin(), g_->node().end());
    for (const auto& o : g_->output()) outputs_.insert(o.name());
  }

  std::string Resolve(std::string name) const {
    int seen = 0;
    for (auto it = alias_.find(name); it != alias_.end() && seen < 10000;
         it = alias_.find(name)) {
      name = it->second;
      ++seen;
    }
    return name;
  }

  void Bypass(int idx, const std::string& src) {
    const auto& node = nodes_[idx];
    const std::string y = node.output(0);
    const std::string s = Resolve(src);
    Orphan(node, &s);
    if (outputs_.count(y)) {
      replace_[idx] = {MakeNode(
          "Identity", s, y,
          (node.name().empty() ? node.op_type() + "_" + std::to_string(idx)
                               : node.name()) +
              "_bypass")};
    } else {
      alias_[y] = s;
      deleted_.insert(idx);
    }
  }

  void ToNeg(int idx) {
    const auto& n = nodes_[idx];
    replace_[idx] = {MakeNode("Neg", n.input(0), n.output(0), n.name())};
  }

  void ClipDrop(int idx, const std::string& which, const std::string& kind) {
    onnx::NodeProto n = nodes_[idx];
    if (kind == "attrs") {
      auto* attrs = n.mutable_attribute();
      for (int k = attrs->size() - 1; k >= 0; --k) {
        if (attrs->Get(k).name() == which) attrs->DeleteSubrange(k, 1);
      }
    } else if (which == "max") {
      while (n.input_size() > 2) n.mutable_input()->RemoveLast();
    } else {
      n.set_input(1, "");
    }
    replace_[idx] = {n};
  }

  void InlineIf(int idx, bool taken) {
    const auto node = nodes_[idx];
    const auto* attr = LastAttr(node, taken ? "then_branch" : "else_branch");
    const auto& br = attr->g();
    const std::string prefix = (node.name().empty() ? "If" : node.name()) +
                               "_" + std::to_string(idx) + "_" +
                               (taken ? "then" : "else") + "__";
    std::unordered_set<std::string> defined;
    for (const auto& t : br.initializer()) defined.insert(t.name());
    for (const auto& n : br.node()) {
      for (const auto& o : n.output()) {
        if (!o.empty()) defined.insert(o);
      }
    }
    auto ren = [&](const std::string& x) {
      return defined.count(x) ? prefix + x : x;
    };
    std::vector<onnx::NodeProto> out;
    for (const auto& n : br.node()) {
      onnx::NodeProto c = n;
      for (int k = 0; k < c.input_size(); ++k) {
        if (!c.input(k).empty()) c.set_input(k, ren(c.input(k)));
      }
      for (int k = 0; k < c.output_size(); ++k) {
        if (!c.output(k).empty()) c.set_output(k, ren(c.output(k)));
      }
      if (!c.name().empty()) c.set_name(prefix + c.name());
      out.push_back(std::move(c));
    }
    for (const auto& t : br.initializer()) {
      TensorProto c = t;
      c.set_name(ren(t.name()));
      new_inits_.push_back(std::move(c));
    }
    Orphan(node, nullptr);
    const int k_max = std::min(node.output_size(), br.output_size());
    for (int k = 0; k < k_max; ++k) {
      const std::string& o_if = node.output(k);
      const std::string src = ren(br.output(k).name());
      if (outputs_.count(o_if)) {
        out.push_back(MakeNode("Identity", src, o_if, prefix + "out_" + o_if));
      } else {
        alias_[o_if] = src;
      }
    }
    replace_[idx] = std::move(out);
  }

  void RetypeConst(const std::string& name,
                   const std::pair<std::string, int>& origin) {
    auto narrow = [](const TensorProto& t) {
      const Array a = interval::ArrayFromTensor(t);
      std::vector<int32_t> v;
      v.reserve(a.i.size());
      for (int64_t x : a.i)
        v.push_back(static_cast<int32_t>(std::clamp(x, -kInt32Max, kInt32Max)));
      TensorProto out;  // numpy_helper.from_array(arr, t.name)
      for (int64_t d : a.shape) out.add_dims(d);
      if (!t.name().empty()) out.set_name(t.name());
      out.set_raw_data(EncodeLE(v));
      out.set_data_type(TensorProto::INT32);
      return out;
    };
    if (origin.first == "init") {
      auto* t = g_->mutable_initializer(origin.second);
      *t = narrow(*t);
    } else {
      auto& n = nodes_[origin.second];
      for (auto& a : *n.mutable_attribute()) {
        if (a.name() == "value") *a.mutable_t() = narrow(a.t());
      }
    }
    for (auto& vi : *g_->mutable_value_info()) {
      if (vi.name() == name)
        vi.mutable_type()->mutable_tensor_type()->set_elem_type(
            TensorProto::INT32);
    }
    RetypeInput(name);
  }

  void RetypeInput(const std::string& name) {
    for (auto& vi : *g_->mutable_input()) {
      if (vi.name() == name)
        vi.mutable_type()->mutable_tensor_type()->set_elem_type(
            TensorProto::INT32);
    }
  }

  onnx::ModelProto Finish() {
    std::vector<onnx::NodeProto> final_nodes;
    for (int i = 0; i < static_cast<int>(nodes_.size()); ++i) {
      if (auto it = replace_.find(i); it != replace_.end()) {
        for (const auto& r : it->second) final_nodes.push_back(r);
      } else if (!deleted_.count(i)) {
        final_nodes.push_back(nodes_[i]);
      }
    }
    for (auto& n : final_nodes) RenameRefs(&n);
    std::unordered_set<std::string> cand = candidates_;
    for (const auto& c : candidates_) cand.insert(Resolve(c));
    bool changed = true;
    while (changed) {
      changed = false;
      std::unordered_set<std::string> used = outputs_;
      for (const auto& n : final_nodes) AllReads(n, &used);
      std::vector<bool> removed(final_nodes.size(), false);
      for (size_t k = 0; k < final_nodes.size(); ++k) {
        const auto& n = final_nodes[k];
        std::vector<std::string> outs;
        for (const auto& o : n.output()) {
          if (!o.empty()) outs.push_back(o);
        }
        bool all = !outs.empty();
        for (const auto& o : outs) {
          if (!cand.count(o) || used.count(o)) {
            all = false;
            break;
          }
        }
        if (all) {
          removed[k] = true;
          for (const auto& x : n.input()) {
            if (!x.empty()) cand.insert(x);
          }
          changed = true;
        }
      }
      if (changed) {
        std::vector<onnx::NodeProto> kept;
        for (size_t k = 0; k < final_nodes.size(); ++k) {
          if (!removed[k]) kept.push_back(std::move(final_nodes[k]));
        }
        final_nodes = std::move(kept);
      }
    }
    g_->clear_node();
    for (auto& n : final_nodes) *g_->add_node() = n;
    for (auto& t : new_inits_) *g_->add_initializer() = t;
    std::unordered_set<std::string> live;
    for (const auto& n : final_nodes) {
      for (const auto& o : n.output()) live.insert(o);
    }
    for (const auto& t : g_->initializer()) live.insert(t.name());
    for (const auto& i : g_->input()) live.insert(i.name());
    std::vector<onnx::ValueInfoProto> keep;
    for (const auto& vi : g_->value_info()) {
      if (live.count(vi.name()) && !alias_.count(vi.name())) keep.push_back(vi);
    }
    g_->clear_value_info();
    for (auto& vi : keep) *g_->add_value_info() = vi;
    return model_;
  }

 private:
  void Orphan(const onnx::NodeProto& node, const std::string* keep) {
    for (const auto& x : node.input()) {
      if (!x.empty() && (!keep || x != *keep)) candidates_.insert(x);
    }
  }

  void RenameRefs(onnx::NodeProto* node) const {
    for (int k = 0; k < node->input_size(); ++k) {
      const std::string& x = node->input(k);
      if (!x.empty()) {
        std::string r = Resolve(x);
        if (r != x) node->set_input(k, r);
      }
    }
    for (auto& a : *node->mutable_attribute()) {
      std::vector<onnx::GraphProto*> graphs;
      if (a.has_g()) graphs.push_back(a.mutable_g());
      for (auto& g : *a.mutable_graphs()) graphs.push_back(&g);
      for (auto* g : graphs) {
        for (auto& n : *g->mutable_node()) RenameRefs(&n);
        std::unordered_set<std::string> produced;
        for (const auto& n : g->node()) {
          for (const auto& o : n.output()) produced.insert(o);
        }
        for (auto& o : *g->mutable_output()) {
          std::string r = Resolve(o.name());
          if (r != o.name() && !produced.count(o.name())) o.set_name(r);
        }
      }
    }
  }

  onnx::ModelProto model_;
  onnx::GraphProto* g_;
  std::vector<onnx::NodeProto> nodes_;
  std::unordered_set<std::string> outputs_;
  std::unordered_map<std::string, std::string> alias_;
  std::set<int> deleted_;
  std::map<int, std::vector<onnx::NodeProto>> replace_;
  std::vector<TensorProto> new_inits_;
  std::unordered_set<std::string> candidates_;
};

std::string ActionKind(const Rewrite& rw) {
  return rw.action.empty() ? "" : rw.action[0].AsString("action kind");
}

// _bound_json as json.dumps writes it.
std::string BoundJson(const Array& a) {
  const std::vector<double> v = a.AsDouble();
  if (!v.empty()) {
    bool all_inf = true;
    for (double x : v) all_inf = all_inf && std::isinf(x);
    if (all_inf) return "null";
  }
  if (a.shape.empty()) return PyJsonFloat(v.at(0));
  std::function<std::string(size_t, size_t)> rec = [&](size_t dim, size_t off) {
    std::string s = "[";
    int64_t stride = 1;
    for (size_t k = dim + 1; k < a.shape.size(); ++k) stride *= a.shape[k];
    for (int64_t j = 0; j < a.shape[dim]; ++j) {
      if (j) s += ", ";
      if (dim + 1 == a.shape.size()) {
        s += PyJsonFloat(v[off + j]);
      } else {
        s += rec(dim + 1, off + j * stride);
      }
    }
    return s + "]";
  };
  return rec(0, 0);
}

}  // namespace

// ---------------------------------------------------------------------------
// Public API

Box MergedRanges(const onnx::ModelProto& model, const Box& explicit_ranges) {
  Box merged = GetRanges(model);
  for (const auto& [k, v] : explicit_ranges) BoxSet(&merged, k, v);
  std::unordered_set<std::string> inputs;
  for (const auto& i : model.graph().input()) inputs.insert(i.name());
  Box out;
  for (auto& [k, v] : merged) {
    if (inputs.count(k)) out.emplace_back(k, std::move(v));
  }
  return out;
}

std::vector<Rewrite> Analyze(const onnx::ModelProto& model,
                             const AnalyzeOptions& options,
                             std::vector<std::string>* crown_operands) {
  std::set<std::string> want;
  if (options.rules) {
    want.insert(options.rules->begin(), options.rules->end());
  } else {
    want.insert(AllRules().begin(), AllRules().end());
    want.insert(ReportRules().begin(), ReportRules().end());
  }
  {
    std::vector<std::string> unknown;
    for (const auto& r : want) {
      if (std::find(AllRules().begin(), AllRules().end(), r) ==
              AllRules().end() &&
          std::find(ReportRules().begin(), ReportRules().end(), r) ==
              ReportRules().end())
        unknown.push_back("'" + r + "'");
    }
    if (!unknown.empty())
      throw std::invalid_argument("unknown rule(s): [" + Join(unknown, ", ") +
                                  "]");
  }
  const Facts f(model);
  const Box merged = MergedRanges(model, options.input_ranges);
  const double margin = options.margin;

  HullFn H_cond;
  std::function<bool(const std::string&)> is_static;
  if (options.given_hulls) {
    const auto given = std::make_shared<std::map<std::string, GivenHull>>(
        *options.given_hulls);
    H_cond = [given](const std::string& n) -> std::optional<Hull> {
      auto it = given->find(n);
      if (it == given->end()) return std::nullopt;
      return it->second.hull;
    };
    is_static = [given](const std::string& n) {
      auto it = given->find(n);
      return it != given->end() && it->second.is_static;
    };
  } else {
    auto res = std::make_shared<const interval::Result>(
        interval::Propagate(model, PropagateOptions(merged, options)));
    H_cond = ResultHulls(res);
    is_static = [res](const std::string& n) { return res->Find(n) != nullptr; };
  }
  HullFn H_free = [](const std::string&) -> std::optional<Hull> {
    return std::nullopt;
  };
  if (options.check_unconditional) {
    Box free;
    std::unordered_set<std::string> inits;
    for (const auto& t : model.graph().initializer()) inits.insert(t.name());
    for (const auto& i : model.graph().input()) {
      if (!inits.count(i.name()))
        BoxSet(&free, i.name(),
               {Array::Double({}, {-kInf}), Array::Double({}, {kInf})});
    }
    H_free = ResultHulls(std::make_shared<const interval::Result>(
        interval::Propagate(model, PropagateOptions(free, options))));
  }

  auto run_node_rules = [&](const HullFn& H, const std::set<int>& skip) {
    std::map<int, Rewrite> found;
    for (int idx = 0; idx < static_cast<int>(f.nodes.size()); ++idx) {
      if (skip.count(idx)) continue;
      for (const auto& [rule, fn] : NodeRules()) {
        if (!want.count(rule)) continue;
        auto rw = fn(f, idx, *f.nodes[idx], H, margin);
        if (rw && want.count(rw->rule)) {
          found.emplace(idx, std::move(*rw));
          break;
        }
      }
    }
    return found;
  };

  std::map<int, Rewrite> found = run_node_rules(H_cond, {});
  if (crown_operands) {
    std::set<std::string> names;
    for (int idx = 0; idx < static_cast<int>(f.nodes.size()); ++idx) {
      if (found.count(idx)) continue;
      for (const auto& n : OperandNames(f, *f.nodes[idx])) {
        if (!is_static(n)) continue;
        auto numel = f.Numel(n);
        const int64_t e =
            (numel && *numel) ? *numel : options.max_crown_elements + 1;
        if (e <= options.max_crown_elements) names.insert(n);
      }
    }
    crown_operands->assign(names.begin(), names.end());
  }
  if (!options.tight_hulls.empty()) {
    const auto tight = options.tight_hulls;
    HullFn H_tight = [&H_cond,
                      tight](const std::string& n) -> std::optional<Hull> {
      auto h = H_cond(n);
      auto it = tight.find(n);
      if (it == tight.end()) return h;
      if (!h) return it->second;
      return Hull{std::max(h->first, it->second.first),
                  std::min(h->second, it->second.second)};
    };
    std::set<int> skip;
    for (const auto& [k, v] : found) skip.insert(k);
    for (auto& [idx, rw] : run_node_rules(H_tight, skip)) {
      rw.proof.emplace_back("engine", Str("crown"));
      found.insert_or_assign(idx, std::move(rw));
    }
  }
  std::vector<Rewrite> out;
  for (auto& [idx, rw] : found) {
    if (!ProofHas(rw.proof, "engine"))
      rw.proof.emplace_back("engine", Str("interval"));
    // the SAME rewrite must be provable with every input unbounded
    bool uncond = rw.unconditional;
    if (rw.index >= 0 && rw.rule != "narrow_const_index" &&
        rw.rule != "narrow_input") {
      uncond = false;
      if (const RuleFn* fn = FindNodeRule(rw.rule)) {
        auto again = (*fn)(f, rw.index, *f.nodes[rw.index], H_free, margin);
        uncond = again && again->rule == rw.rule &&
                 SameAction(again->action, rw.action);
      }
    }
    rw.unconditional = uncond;
    out.push_back(std::move(rw));
  }
  if (want.count("narrow_const_index")) {
    for (auto& rw : RuleNarrowConstIndex(f)) out.push_back(std::move(rw));
  }
  if (want.count("narrow_input")) {
    auto rws = RuleNarrowInput(f, H_cond, options.allow_interface_change);
    if (!rws.empty()) {
      const bool uncond = !RuleNarrowInput(f, H_free, true).empty();
      for (auto& rw : rws) {
        rw.unconditional = uncond;
        out.push_back(std::move(rw));
      }
    }
  }
  if (want.count("fp16_risk")) {
    if (auto rep = ReportFp16(f, H_cond)) out.push_back(std::move(*rep));
  }
  if (want.count("int64_fits_int32")) {
    if (auto rep = ReportInt64(f, H_cond)) out.push_back(std::move(*rep));
  }
  return out;
}

onnx::ModelProto Edit(const onnx::ModelProto& model,
                      const std::vector<Rewrite>& todo,
                      std::vector<size_t>* done) {
  Editor ed(model);
  const Facts f(model, /*infer=*/false);
  std::set<int> touched;
  for (size_t k = 0; k < todo.size(); ++k) {
    const Rewrite& rw = todo[k];
    const std::string kind = ActionKind(rw);
    if (touched.count(rw.index) && kind != "retype_const" &&
        kind != "retype_input")
      continue;
    const auto& a = rw.action;
    if (kind == "bypass") {
      ed.Bypass(rw.index, a.at(1).AsString());
    } else if (kind == "bypass_index") {
      ed.Bypass(static_cast<int>(a.at(1).AsInt()), a.at(2).AsString());
    } else if (kind == "to_neg") {
      ed.ToNeg(rw.index);
    } else if (kind == "clip_drop") {
      ed.ClipDrop(rw.index, a.at(1).AsString(), a.at(2).AsString());
    } else if (kind == "inline_if") {
      ed.InlineIf(rw.index, a.at(1).AsBool());
    } else if (kind == "retype_const") {
      const Const* c = f.GetConst(a.at(1).AsString());
      if (!c) Fail("retype_const of an unknown constant " + a.at(1).AsString());
      ed.RetypeConst(a.at(1).AsString(), c->origin);
    } else if (kind == "retype_input") {
      ed.RetypeInput(a.at(1).AsString());
    } else {
      continue;
    }
    touched.insert(rw.index);
    if (done) done->push_back(k);
  }
  return ed.Finish();
}

void Stamp(onnx::ModelProto* model, const Box& merged,
           const std::vector<LogEntry>& log) {
  const std::string prefix = kPreconditionPrefix;
  std::vector<onnx::StringStringEntryProto> keep;
  for (const auto& p : model->metadata_props()) {
    if (p.key().rfind(prefix, 0) == 0 || p.key() == kLogKey) continue;
    keep.push_back(p);
  }
  model->clear_metadata_props();
  for (auto& p : keep) *model->add_metadata_props() = p;
  bool needs_box = false;
  for (const auto& e : log) needs_box = needs_box || !e.rewrite.unconditional;
  if (needs_box) {
    for (const auto& [name, r] : merged) {
      auto* e = model->add_metadata_props();
      e->set_key(prefix + name);
      e->set_value("{\"min\": " + BoundJson(r.first) +
                   ", \"max\": " + BoundJson(r.second) + "}");
    }
  }
  std::string s = "[";
  for (size_t k = 0; k < log.size(); ++k) {
    const Rewrite& r = log[k].rewrite;
    if (k) s += ", ";
    s += "{\"rule\": " + PyQuote(r.rule) + ", \"node\": " + PyQuote(r.node) +
         ", \"op_type\": " + PyQuote(r.op_type) +
         ", \"description\": " + PyQuote(r.description) +
         ", \"unconditional\": " + (r.unconditional ? "true" : "false") +
         ", \"interface_change\": " + (r.interface_change ? "true" : "false") +
         "}";
  }
  s += "]";
  auto* e = model->add_metadata_props();
  e->set_key(kLogKey);
  e->set_value(s);
}

onnx::ModelProto Apply(const onnx::ModelProto& model,
                       const AnalyzeOptions& options, int max_passes,
                       std::vector<LogEntry>* log_out) {
  const Box merged = MergedRanges(model, options.input_ranges);
  if (merged.empty()) {
    throw std::invalid_argument(
        "range_opt.apply needs at least one input range (input_ranges=... or "
        "an onnxsim.range.* annotation): every rewrite it makes is valid only "
        "inside a declared box");
  }
  AnalyzeOptions opts = options;
  opts.input_ranges = merged;
  opts.tight_hulls.clear();
  opts.given_hulls.reset();
  onnx::ModelProto current = model;
  std::vector<LogEntry> log, reports;
  for (int pass_no = 0; pass_no < max_passes; ++pass_no) {
    const auto props = Analyze(current, opts);
    if (pass_no == 0) {
      for (const auto& r : props) {
        if (!r.applies) reports.push_back({r, false, -1});
      }
    }
    std::vector<Rewrite> todo;
    for (const auto& r : props) {
      if (r.applies && !r.action.empty()) todo.push_back(r);
    }
    if (todo.empty()) break;
    std::vector<size_t> done;
    onnx::ModelProto next = Edit(current, todo, &done);
    for (size_t k : done) log.push_back({todo[k], true, pass_no});
    current = std::move(next);
    if (done.empty()) break;
  }
  Stamp(&current, merged, log);
  if (log_out) {
    *log_out = log;
    log_out->insert(log_out->end(), reports.begin(), reports.end());
  }
  return current;
}

json::Value RewriteJson(const Rewrite& rw) {
  std::vector<json::Value> proof;
  for (const auto& [k, v] : rw.proof)
    proof.push_back(json::Value::Array({Str(k), v}));
  return json::Value::Object({
      {"rule", Str(rw.rule)},
      {"node", Str(rw.node)},
      {"op_type", Str(rw.op_type)},
      {"description", Str(rw.description)},
      {"proof", json::Value::Array(std::move(proof))},
      {"applies", json::Value::Bool(rw.applies)},
      {"unconditional", json::Value::Bool(rw.unconditional)},
      {"interface_change", json::Value::Bool(rw.interface_change)},
      {"index", json::Value::Int(rw.index)},
      {"action", json::Value::Array(rw.action)},
  });
}

Rewrite RewriteFromJson(const json::Value& v) {
  const auto& o = v.AsObject("rewrite");
  auto str = [&](const char* k) -> std::string {
    auto it = o.find(k);
    return it == o.end() ? "" : it->second.AsString(k);
  };
  auto flag = [&](const char* k, bool def) {
    auto it = o.find(k);
    return it == o.end() ? def : it->second.AsBool(k);
  };
  Rewrite rw;
  rw.rule = str("rule");
  rw.node = str("node");
  rw.op_type = str("op_type");
  rw.description = str("description");
  rw.applies = flag("applies", true);
  rw.unconditional = flag("unconditional", false);
  rw.interface_change = flag("interface_change", false);
  if (auto it = o.find("index"); it != o.end())
    rw.index = static_cast<int>(it->second.AsInt("index"));
  if (auto it = o.find("action"); it != o.end())
    rw.action = it->second.AsArray("action");
  if (auto it = o.find("proof"); it != o.end() && it->second.is_array()) {
    for (const auto& p : it->second.AsArray()) {
      const auto& kv = p.AsArray("proof entry");
      if (kv.size() == 2) rw.proof.emplace_back(kv[0].AsString(), kv[1]);
    }
  }
  return rw;
}

}  // namespace range_opt

namespace {

using range_opt::AnalyzeOptions;

std::vector<PassOptionSpec> CommonOptions() {
  return {
      OptString("input_ranges", "",
                "JSON: [[input, lo, hi], ...] (or {input: {\"min\", \"max\"}}) "
                "merged over the model's onnxsim.range.* annotations; a bound "
                "is a number, nested list, \"inf\"/\"-inf\"/\"nan\" or null "
                "(unbounded)"),
      OptString("input_shapes", "",
                "JSON {input: [dim, ...]} (int, [lo, hi] or null), as "
                "interval_propagate"),
      Opt("rules", PassOptionType::kStringList, "null",
          "subset of the rules (null: every rule and report)"),
      OptBool("allow_interface_change", false,
              "allow narrow_input (int64 graph input -> int32)"),
      OptFloat("margin", 0.0,
               "absolute gap demanded between a bound and its threshold"),
      OptBool("check_unconditional", true,
              "also analyse with every input unbounded to mark rewrites that "
              "need no precondition"),
  };
}

AnalyzeOptions OptionsFromArgs(const PassArgs& a) {
  AnalyzeOptions o;
  o.input_ranges = range_opt::BoxFromJson(a.GetString("input_ranges"));
  o.input_shapes = range_opt::InputShapesFromJson(a.GetString("input_shapes"));
  if (a.Has("rules")) o.rules = a.GetStringList("rules");
  o.allow_interface_change = a.GetBool("allow_interface_change");
  o.margin = a.GetFloat("margin");
  o.check_unconditional = a.GetBool("check_unconditional");
  return o;
}

double JsonNum(const json::Value& v) {
  if (v.is_string()) {
    const std::string& s = v.AsString();
    char* end = nullptr;
    const double d = std::strtod(s.c_str(), &end);
    if (end == s.c_str()) throw std::invalid_argument("not a number: " + s);
    return d;
  }
  return v.AsDouble();
}

std::vector<range_opt::Rewrite> RewritesFromJson(const std::string& text) {
  std::vector<range_opt::Rewrite> out;
  if (text.empty()) return out;
  const json::Value parsed = json::Parse(text);
  for (const auto& r : parsed.AsArray("rewrites"))
    out.push_back(range_opt::RewriteFromJson(r));
  return out;
}

json::Value LogJson(const std::vector<range_opt::LogEntry>& log) {
  std::vector<json::Value> out;
  for (const auto& e : log) {
    json::Value v = range_opt::RewriteJson(e.rewrite);
    v.MutableObject()["applied"] = json::Value::Bool(e.applied);
    if (e.pass_no >= 0)
      v.MutableObject()["pass_no"] = json::Value::Int(e.pass_no);
    out.push_back(std::move(v));
  }
  return json::Value::Array(std::move(out));
}

}  // namespace

void RegisterRangeOptPasses() {
  {
    PassInfo p;
    p.name = "range_opt_analyze";
    p.category = "analysis";
    p.returns_model = false;
    p.description =
        "Range-driven simplification, analysis only: the rewrites a declared "
        "input box justifies (dead Relu/Abs/Clip/Min/Max, decided Where/If, "
        "lossless Cast pairs, int64 -> int32 index narrowing, softmax without "
        "the max subtraction) and the fp16_risk / int64_fits_int32 reports, "
        "each with its interval proof and whether it also holds with every "
        "input unbounded. info: {rewrites: [{rule, node, op_type, "
        "description, proof: [[key, value], ...], applies, unconditional, "
        "interface_change, index, action}], crown_operands}. Non-finite "
        "floats are the strings \"inf\"/\"-inf\"/\"nan\". Port of "
        "onnxsim/range_opt.py analyze (the CROWN engine passes its hulls as "
        "tight_hulls).";
    p.options = CommonOptions();
    p.options.push_back(OptString(
        "tight_hulls", "",
        "JSON {tensor: [lo, hi]}: CROWN hulls; the node rules the intervals "
        "left undecided are retried with them (proof engine \"crown\")"));
    p.options.push_back(OptString(
        "hulls", "",
        "JSON {tensor: [lo, hi, is_static] | null}: use these hulls instead "
        "of propagating the box (analyze's result=)"));
    p.options.push_back(OptInt("max_crown_elements", 4096,
                               "crown_operands only lists operands with at "
                               "most this many elements"));
    p.run = [](const PassArgs& a) {
      AnalyzeOptions o = OptionsFromArgs(a);
      o.max_crown_elements = a.GetInt("max_crown_elements");
      const std::string tight = a.GetString("tight_hulls");
      if (!tight.empty()) {
        const json::Value parsed = json::Parse(tight);
        for (const auto& [k, v] : parsed.AsObject("tight_hulls")) {
          const auto& h = v.AsArray("tight hull");
          if (h.size() != 2) throw std::invalid_argument("a hull is [lo, hi]");
          o.tight_hulls[k] = {JsonNum(h[0]), JsonNum(h[1])};
        }
      }
      const std::string hulls = a.GetString("hulls");
      if (!hulls.empty()) {
        std::map<std::string, range_opt::GivenHull> given;
        const json::Value parsed = json::Parse(hulls);
        for (const auto& [k, v] : parsed.AsObject("hulls")) {
          range_opt::GivenHull g;
          if (!v.is_null()) {
            const auto& h = v.AsArray("hull");
            if (h.size() < 2) throw std::invalid_argument("a hull is [lo, hi]");
            if (!h[0].is_null() && !h[1].is_null())
              g.hull = std::make_pair(JsonNum(h[0]), JsonNum(h[1]));
            if (h.size() > 2) g.is_static = h[2].AsBool("is_static");
          }
          given[k] = g;
        }
        o.given_hulls = std::move(given);
      }
      std::vector<std::string> operands;
      const auto rws = range_opt::Analyze(a.model(0), o, &operands);
      std::vector<json::Value> out;
      for (const auto& rw : rws) out.push_back(range_opt::RewriteJson(rw));
      std::vector<json::Value> ops;
      for (const auto& n : operands) ops.push_back(json::Value::String(n));
      PassResult r;
      r.info = json::Value::Object(
          {{"rewrites", json::Value::Array(std::move(out))},
           {"crown_operands", json::Value::Array(std::move(ops))}});
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "range_opt_apply";
    p.category = "transform";
    p.description =
        "Range-driven simplification (explicit opt-in): applies the rewrites "
        "range_opt_analyze finds, re-analysing up to max_passes times, and "
        "records the input box the result relies on "
        "(onnxsim.precondition.range.<input> metadata, omitted when every "
        "rewrite is unconditional) and the rewrite log "
        "(onnxsim.range_opt.log). Fails when no input range is declared. "
        "info: {log: [rewrite + applied (+ pass_no)]}: applied rewrites, then "
        "the first pass's report-only findings. Port of onnxsim/range_opt.py "
        "apply (interval engine).";
    p.options = CommonOptions();
    p.options.push_back(OptInt("max_passes", 4, "analysis/rewrite rounds"));
    p.run = [](const PassArgs& a) {
      std::vector<range_opt::LogEntry> log;
      PassResult r;
      r.model =
          range_opt::Apply(a.model(0), OptionsFromArgs(a),
                           static_cast<int>(a.GetInt("max_passes")), &log);
      r.info = json::Value::Object({{"log", LogJson(log)}});
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "range_opt_edit";
    p.category = "transform";
    p.description =
        "One editing step of range_opt_apply: applies the given rewrites (as "
        "range_opt_analyze reports them; index and action are what count) in "
        "order, skipping a second rewrite of an already rewritten node, then "
        "prunes what they orphaned. Adds no metadata. info: {done: [positions "
        "of the applied rewrites]}. Used by onnxsim/range_opt.py apply for "
        "the CROWN engine.";
    p.options = {OptString("rewrites", "[]", "JSON list of rewrites")};
    p.run = [](const PassArgs& a) {
      std::vector<size_t> done;
      PassResult r;
      r.model = range_opt::Edit(
          a.model(0), RewritesFromJson(a.GetString("rewrites")), &done);
      std::vector<json::Value> d;
      for (size_t k : done)
        d.push_back(json::Value::Int(static_cast<int64_t>(k)));
      r.info =
          json::Value::Object({{"done", json::Value::Array(std::move(d))}});
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "range_opt_stamp";
    p.category = "transform";
    p.description =
        "Writes range_opt_apply's metadata: replaces any "
        "onnxsim.precondition.range.* / onnxsim.range_opt.log entries with the "
        "input box (merged over the model's annotations, only when a logged "
        "rewrite is not unconditional) and the log. Port of "
        "onnxsim/range_opt.py _stamp.";
    p.options = {
        CommonOptions()[0],
        OptString("log", "[]",
                  "JSON list of applied rewrites ({rule, node, op_type, "
                  "description, unconditional, interface_change})"),
    };
    p.run = [](const PassArgs& a) {
      std::vector<range_opt::LogEntry> log;
      for (auto& rw : RewritesFromJson(a.GetString("log")))
        log.push_back({std::move(rw), true, 0});
      onnx::ModelProto m = a.model(0);
      range_opt::Stamp(
          &m,
          range_opt::MergedRanges(
              m, range_opt::BoxFromJson(a.GetString("input_ranges"))),
          log);
      PassResult r;
      r.model = std::move(m);
      return r;
    };
    RegisterPass(std::move(p));
  }
}

}  // namespace onnxsim
