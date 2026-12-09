// SPDX-License-Identifier: Apache-2.0
//
// See ported_quark_qdq.h. Comments here note where the C++ mirrors a detail
// of the Python original that output parity depends on (numpy's float32 /
// float16 arithmetic and round-half-to-even, numpy_helper's raw_data
// encoding, helper.make_tensor's typed-field encoding, helper.make_node's
// sorted attributes, the order nodes and initializers are emitted in).

#include "ported_quark_qdq.h"

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "json_lite.h"
#include "onnx/defs/schema.h"
#include "onnx/shape_inference/implementation.h"
#include "pass_registry.h"
#include "raw_data_le.h"

namespace onnxsim {

namespace {

// ---------------------------------------------------------------------------
// Shared helpers

const char kCopDomain[] = "com.amd.quark";

bool IsDefaultDomain(const std::string& domain) {
  return domain.empty() || domain == "ai.onnx";
}

template <typename C>
bool Has(const C& c, const std::string& k) {
  return c.find(k) != c.end();
}

bool IsQOp(const std::string& op) {
  return op == "QuantizeLinear" || op == "ExtendedQuantizeLinear";
}
bool IsDqOp(const std::string& op) {
  return op == "DequantizeLinear" || op == "ExtendedDequantizeLinear";
}
bool IsFnOp(const std::string& op) {
  return op == "BFPQuantizeDequantize" || op == "MXQuantizeDequantize";
}

std::string NodeKey(const onnx::NodeProto& n) {
  if (!n.name().empty()) return n.name();
  return n.output_size() ? n.output(0) : std::string();
}

const onnx::AttributeProto* FindAttr(const onnx::NodeProto& node,
                                     const std::string& name) {
  for (const auto& a : node.attribute()) {
    if (a.name() == name) return &a;
  }
  return nullptr;
}

// helper.get_attribute_value of a numeric attribute (FLOAT -> f, INT -> i).
double AttrNum(const onnx::NodeProto& node, const std::string& name,
               double def) {
  const auto* a = FindAttr(node, name);
  if (a == nullptr) return def;
  if (a->type() == onnx::AttributeProto::FLOAT) return a->f();
  return static_cast<double>(a->i());
}

// numpy's float16 <-> wider conversions (correctly rounded, half to even).
uint16_t DoubleToHalfBits(double x) {
  uint16_t sign = std::signbit(x) ? 0x8000 : 0;
  if (std::isnan(x)) return static_cast<uint16_t>(sign | 0x7e00);
  double a = std::fabs(x);
  if (a >= 65520.0) return static_cast<uint16_t>(sign | 0x7c00);
  if (a < 6.103515625e-05) {                    // subnormal (or zero)
    double m = std::nearbyint(a * 16777216.0);  // a / 2^-24, exact
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(m));
  }
  int e = 0;
  double f = std::frexp(a, &e);  // a = f * 2^e, f in [0.5, 1)
  // a = (1 + m / 1024) * 2^(e - 1)
  double m = std::nearbyint((f * 2.0 - 1.0) * 1024.0);
  int exp = e - 1;
  if (m >= 1024.0) {
    m = 0.0;
    ++exp;
  }
  if (exp + 15 >= 31) return static_cast<uint16_t>(sign | 0x7c00);
  return static_cast<uint16_t>(sign | ((exp + 15) << 10) |
                               static_cast<uint16_t>(m));
}

double HalfBitsToDouble(uint16_t h) {
  const int sign = (h >> 15) & 1;
  const int exp = (h >> 10) & 0x1f;
  const int man = h & 0x3ff;
  double v;
  if (exp == 0) {
    v = std::ldexp(static_cast<double>(man), -24);
  } else if (exp == 31) {
    v = man ? std::nan("") : INFINITY;
  } else {
    v = std::ldexp(1.0 + man / 1024.0, exp - 15);
  }
  return sign ? -v : v;
}

// ml_dtypes' float32 -> bfloat16 (round half to even, NaN kept quiet).
uint16_t FloatToBf16Bits(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, 4);
  if (std::isnan(f)) {
    return static_cast<uint16_t>((bits >> 16) | 0x0040);
  }
  bits += 0x7fff + ((bits >> 16) & 1);
  return static_cast<uint16_t>(bits >> 16);
}

// numpy_helper.to_array of a FLOAT tensor, flattened.
std::vector<float> FloatValues(const onnx::TensorProto& t) {
  if (t.data_location() == onnx::TensorProto::EXTERNAL) {
    throw std::invalid_argument("tensor " + t.name() +
                                " has external data, which is not loaded");
  }
  if (t.has_raw_data()) return DecodeLE<float>(t.raw_data());
  return std::vector<float>(t.float_data().begin(), t.float_data().end());
}

// numpy_helper.from_array(np.asarray(v, dtype=<type>).reshape(()), name): a
// 0-d tensor with little-endian raw_data.
onnx::TensorProto ScalarRaw(const std::string& name, int32_t data_type,
                            std::string raw) {
  onnx::TensorProto t;
  t.set_data_type(data_type);
  t.set_name(name);
  t.set_raw_data(std::move(raw));
  return t;
}

// ---------------------------------------------------------------------------
// quark_marking

std::vector<int> OrderIndices(const onnx::GraphProto& g,
                              const std::map<std::string, std::string>* rename,
                              bool* is_dag) {
  const int n = g.node_size();
  std::vector<int> deps_count(n, 0);
  std::unordered_map<std::string, std::vector<int>> deps_to_nodes;
  std::vector<int> ordered;
  auto renamed = [&](const std::string& x) -> const std::string& {
    if (rename != nullptr) {
      auto it = rename->find(x);
      if (it != rename->end()) return it->second;
    }
    return x;
  };
  for (int idx = 0; idx < n; ++idx) {
    const auto& node = g.node(idx);
    // (renamed first: Python renames the inputs of a copy, "" included)
    int c = 0;
    for (const auto& x : node.input()) c += renamed(x).empty() ? 0 : 1;
    deps_count[idx] = c;
    if (c == 0) {
      ordered.push_back(idx);
      continue;
    }
    for (const auto& x : node.input()) {
      const std::string& r = renamed(x);
      if (!r.empty()) deps_to_nodes[r].push_back(idx);
    }
  }
  std::set<std::string> names;  // sorted, as Python's sorted(set)
  for (const auto& t : g.initializer()) names.insert(renamed(t.name()));
  for (const auto& i : g.input()) names.insert(i.name());
  for (const auto& name : names) {
    auto it = deps_to_nodes.find(name);
    if (it == deps_to_nodes.end()) continue;
    for (int idx : it->second) {
      if (--deps_count[idx] == 0) ordered.push_back(idx);
    }
  }
  for (size_t start = 0; start < ordered.size(); ++start) {
    for (const auto& out : g.node(ordered[start]).output()) {
      auto it = deps_to_nodes.find(out);
      if (it == deps_to_nodes.end()) continue;
      for (int idx : it->second) {
        if (--deps_count[idx] == 0) ordered.push_back(idx);
      }
    }
  }
  *is_dag = static_cast<int>(ordered.size()) == n;
  return ordered;
}

std::string Before(const std::string& s, const std::string& sep) {
  const auto p = s.find(sep);
  return p == std::string::npos ? s : s.substr(0, p);
}

bool EndsWith(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() &&
         s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool HardSigmoidOk(const onnx::NodeProto& node) {
  // {a.name: a.f}: the last attribute of a name wins
  std::map<std::string, float> attrs;
  for (const auto& a : node.attribute()) attrs[a.name()] = a.f();
  const bool alpha =
      Has(attrs, "alpha") &&
      std::fabs(static_cast<double>(attrs["alpha"]) - 1.0 / 6.0) <= 1e-6;
  const bool beta = !Has(attrs, "beta") ||
                    std::fabs(static_cast<double>(attrs["beta"]) - 0.5) <= 1e-6;
  return alpha && beta;
}

// A set that also records the order its elements were added in.
struct Marks {
  std::unordered_set<std::string> set;
  std::vector<std::string>* order = nullptr;
  bool Contains(const std::string& x) const { return Has(set, x); }
  void Update(const std::vector<std::string>& xs) {
    for (const auto& x : xs) {
      if (set.insert(x).second && order != nullptr) order->push_back(x);
    }
  }
};

std::vector<std::string> Slice(const std::vector<std::string>& v, size_t a,
                               size_t b) {
  a = std::min(a, v.size());
  b = std::min(b, v.size());
  return a < b ? std::vector<std::string>(v.begin() + a, v.begin() + b)
               : std::vector<std::string>();
}

std::vector<std::string> Cat(std::vector<std::string> a,
                             const std::vector<std::string>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

}  // namespace

std::vector<int> QuarkNodeOrder(const onnx::ModelProto& model, bool* is_dag,
                                bool qdq_names) {
  bool ok = true;
  std::vector<int> order;
  if (qdq_names) {
    const auto rename = QuarkQdqNames(model);
    order = OrderIndices(model.graph(), &rename, &ok);
  } else {
    order = OrderIndices(model.graph(), nullptr, &ok);
  }
  if (is_dag != nullptr) *is_dag = ok;
  return order;
}

std::map<std::string, std::string> QuarkQdqNames(
    const onnx::ModelProto& model) {
  std::unordered_set<std::string> inits;
  for (const auto& t : model.graph().initializer()) inits.insert(t.name());
  std::map<std::string, std::string> rename;  // emplace = setdefault
  for (const auto& n : model.graph().node()) {
    if ((n.op_type() != "QuantizeLinear" &&
         n.op_type() != "DequantizeLinear") ||
        n.input_size() < 3) {
      continue;
    }
    const std::string& data = n.input(0);
    const std::string& scale = n.input(1);
    const std::string& zp = n.input(2);
    if (Has(inits, data)) {
      const std::string base = Before(data, "/qdq");
      const bool int32 = EndsWith(data, "/int32");
      rename.emplace(data, base + "_quantized");
      rename.emplace(scale, base + (int32 ? "_quantized_scale" : "_scale"));
      rename.emplace(zp,
                     base + (int32 ? "_quantized_zero_point" : "_zero_point"));
    } else if (n.op_type() == "QuantizeLinear") {
      const std::string base =
          EndsWith(data, "/f") ? data.substr(0, data.size() - 2) : data;
      rename.emplace(scale, base + "_scale");
      rename.emplace(zp, base + "_zero_point");
    }
  }
  return rename;
}

onnx::ModelProto QuarkSorted(const onnx::ModelProto& model, bool qdq_names) {
  onnx::ModelProto out = model;
  bool ok = true;
  const auto order = QuarkNodeOrder(model, &ok, qdq_names);
  if (!ok) return out;
  google::protobuf::RepeatedPtrField<onnx::NodeProto> nodes;
  for (int i : order) *nodes.Add() = model.graph().node(i);
  out.mutable_graph()->mutable_node()->Swap(&nodes);
  return out;
}

std::vector<std::string> OpsetUnquantizedOps(const onnx::ModelProto& model) {
  int64_t opset = 0;
  for (const auto& o : model.opset_import()) {
    if (IsDefaultDomain(o.domain())) {
      opset = o.version();
      break;
    }
  }
  std::vector<std::string> out;
  if (opset < 12) out.push_back("MaxPool");
  if (opset < 11) out.push_back("Resize");
  return out;
}

std::set<std::string> QuarkSkippedNodes(const onnx::ModelProto& model,
                                        const QuarkMarkingOptions& options,
                                        std::vector<std::string>* marked_out) {
  const auto& g = model.graph();
  std::optional<std::unordered_set<std::string>> types;
  if (options.op_types) {
    types.emplace(options.op_types->begin(), options.op_types->end());
  }
  const std::unordered_set<std::string> excl(options.excluded.begin(),
                                             options.excluded.end());
  const std::unordered_set<std::string> unquantized(
      options.unquantized_ops.begin(), options.unquantized_ops.end());
  std::unordered_set<std::string> inits;
  for (const auto& t : g.initializer()) inits.insert(t.name());
  std::vector<int> order;
  if (options.graph_order) {
    for (int i = 0; i < g.node_size(); ++i) order.push_back(i);
  } else {
    bool ok = true;
    order = OrderIndices(g, nullptr, &ok);
    if (!ok) throw std::invalid_argument("Graph is not a DAG");
  }
  std::unordered_set<std::string> constant_outputs;
  if (options.constant_outputs) {
    constant_outputs.insert(options.constant_outputs->begin(),
                            options.constant_outputs->end());
  } else {
    for (const auto& n : g.node()) {
      if (n.op_type() == "Constant") {
        for (const auto& o : n.output()) constant_outputs.insert(o);
      }
    }
  }
  std::unordered_set<std::string> direct = {
      "Reshape", "Transpose", "Squeeze", "Unsqueeze", "Resize", "MaxPool"};
  if (options.direct_pool) direct.insert("AveragePool");
  Marks marked;
  marked.order = marked_out;
  std::set<std::string> skipped;
  const bool force = options.force_no_input_check;

  for (int idx : order) {
    const auto& n = g.node(idx);
    const std::string& op = n.op_type();
    const bool contrib_gelu = n.domain() == "com.microsoft" && op == "Gelu";
    if ((!IsDefaultDomain(n.domain()) && !contrib_gelu) ||
        op == "QuantizeLinear" || op == "DequantizeLinear") {
      continue;
    }
    if (types && !Has(*types, op)) continue;
    if (Has(excl, n.name()) || (n.output_size() && Has(excl, n.output(0)))) {
      continue;
    }
    if (Has(unquantized, op)) {
      skipped.insert(NodeKey(n));
      continue;
    }
    std::vector<std::string> ins, outs;
    for (const auto& x : n.input()) {
      if (!x.empty()) ins.push_back(x);
    }
    for (const auto& x : n.output()) {
      if (!x.empty()) outs.push_back(x);
    }
    const bool in0_marked = !ins.empty() && marked.Contains(ins[0]);
    if (op == "Relu" || op == "Clip") {
      if (!in0_marked) {
        skipped.insert(NodeKey(n));
        continue;
      }
      marked.Update(Cat(Slice(ins, 0, 1), outs));
    } else if (Has(direct, op)) {
      if (force) {
        marked.Update(Cat(Slice(ins, 0, 1), outs));
      } else if (in0_marked) {
        marked.Update(outs);
      } else {
        skipped.insert(NodeKey(n));
      }
    } else if (op == "Gather") {
      if ((!ins.empty() && Has(inits, ins[0])) || force) {
        marked.Update(Cat(Slice(ins, 0, 1), Slice(outs, 0, 1)));
      } else if (in0_marked) {
        marked.Update(Slice(outs, 0, 1));
      } else {
        skipped.insert(NodeKey(n));
      }
    } else if (op == "Where") {
      if (force) {
        marked.Update(Cat(Slice(ins, 1, 3), outs));
      } else if (ins.size() > 2 && marked.Contains(ins[1]) &&
                 marked.Contains(ins[2])) {
        marked.Update(outs);
      } else {
        skipped.insert(NodeKey(n));
      }
    } else if (op == "LayerNormalization") {
      if (force || in0_marked) {
        marked.Update(Cat(ins, Slice(outs, 0, 1)));
      } else {
        skipped.insert(NodeKey(n));
      }
    } else if (op == "HardSigmoid" && options.npu_registry) {
      if (HardSigmoidOk(n)) {
        marked.Update(Cat(Slice(ins, 0, 1), Slice(outs, 0, 1)));
      } else {
        skipped.insert(NodeKey(n));
      }
    } else if (op == "Split") {
      marked.Update(Cat(Slice(ins, 0, 1), outs));
    } else if (op == "Conv" || op == "ConvTranspose" || op == "Gemm") {
      std::vector<std::string> m = Slice(ins, 0, 1);
      if (ins.size() > 1 &&
          (Has(inits, ins[1]) || Has(constant_outputs, ins[1]))) {
        m.push_back(ins[1]);
      }
      if (ins.size() > 2 && Has(inits, ins[2])) m.push_back(ins[2]);
      marked.Update(Cat(m, outs));
    } else {
      marked.Update(Cat(ins, outs));
    }
  }
  return skipped;
}

// ---------------------------------------------------------------------------
// quark_boundary_qdq

namespace {

std::string Canon(const std::string& name) {
  return EndsWith(name, "/f") ? name.substr(0, name.size() - 2) : name;
}

std::string Unique(const std::string& base,
                   std::unordered_set<std::string>* existing) {
  if (existing->insert(base).second) return base;
  for (int i = 1;; ++i) {
    std::string cand = base + "_" + std::to_string(i);
    if (!Has(*existing, cand)) {
      existing->insert(cand);
      return cand;
    }
  }
}

// Python's float repr-free numeric key for an attribute value: an integral
// FLOAT compares equal to the INT of the same value (("a", 1) == ("a", 1.0)).
std::string AttrKey(const onnx::AttributeProto& a, int* nan_counter) {
  std::string key = a.name() + '\x01';
  if (a.type() == onnx::AttributeProto::INT) {
    return key + "n" + std::to_string(a.i());
  }
  if (a.type() == onnx::AttributeProto::FLOAT) {
    const double f = a.f();
    if (std::isnan(f)) return key + "nan" + std::to_string((*nan_counter)++);
    if (std::floor(f) == f && std::fabs(f) < 9.2e18) {
      return key + "n" + std::to_string(static_cast<int64_t>(f));
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", f);
    return key + "n" + buf;
  }
  if (a.type() == onnx::AttributeProto::STRING) return key + "s" + a.s();
  return key + "r" + a.SerializeAsString();
}

struct Stage {
  std::string node_name;
  int tensor_index = 0;
  std::string tensor_name;
  std::optional<std::string> override_name;
  std::string calib;
  bool pair = false;  // kind: "pair" or "fn"
  std::string sig;
  std::vector<size_t> stage_nodes;
  size_t target = 0;
  int template_index = -1;
};

// Quark's get_qmin_qmax_for_qType (reduce_range=False).
void QminQmax(int32_t qtype, bool symmetric, int64_t* lo, int64_t* hi) {
  switch (qtype) {
    case onnx::TensorProto::UINT8:
      *lo = 0, *hi = 255;
      return;
    case onnx::TensorProto::INT8:
      *lo = symmetric ? -127 : -128, *hi = 127;
      return;
    case onnx::TensorProto::UINT16:
      *lo = 0, *hi = 65535;
      return;
    case onnx::TensorProto::INT16:
      *lo = symmetric ? -32767 : -32768, *hi = 32767;
      return;
    case onnx::TensorProto::UINT32:
      *lo = 0, *hi = 4294967295LL;
      return;
    case onnx::TensorProto::INT32:
      *lo = symmetric ? -2147483647LL : -2147483648LL, *hi = 2147483647LL;
      return;
    default:
      throw std::invalid_argument("boundary quantizer of type " +
                                  std::to_string(qtype));
  }
}

std::string IntRaw(int32_t qtype, int64_t v) {
  switch (qtype) {
    case onnx::TensorProto::UINT8: {
      uint8_t x = static_cast<uint8_t>(v);
      return EncodeLE(&x, 1);
    }
    case onnx::TensorProto::INT8: {
      int8_t x = static_cast<int8_t>(v);
      return EncodeLE(&x, 1);
    }
    case onnx::TensorProto::UINT16: {
      uint16_t x = static_cast<uint16_t>(v);
      return EncodeLE(&x, 1);
    }
    case onnx::TensorProto::INT16: {
      int16_t x = static_cast<int16_t>(v);
      return EncodeLE(&x, 1);
    }
    case onnx::TensorProto::UINT32: {
      uint32_t x = static_cast<uint32_t>(v);
      return EncodeLE(&x, 1);
    }
    default: {
      int32_t x = static_cast<int32_t>(v);
      return EncodeLE(&x, 1);
    }
  }
}

// A float scalar held as float32 or float16 (numpy's 0-d arrays of either).
struct FScalar {
  double v;  // exact value
  bool f16;
};

double RoundTo(double x, bool f16) {
  if (f16) return HalfBitsToDouble(DoubleToHalfBits(x));
  return static_cast<double>(static_cast<float>(x));
}

// np.asarray(scale, dtype=scale_dtype) as raw_data.
std::string ScaleRaw(int32_t scale_type, const FScalar& s) {
  switch (scale_type) {
    case onnx::TensorProto::FLOAT: {
      float f = static_cast<float>(s.v);
      return EncodeLE(&f, 1);
    }
    case onnx::TensorProto::DOUBLE: {
      double d = s.v;
      return EncodeLE(&d, 1);
    }
    case onnx::TensorProto::FLOAT16: {
      uint16_t h = DoubleToHalfBits(s.v);
      return EncodeLE(&h, 1);
    }
    case onnx::TensorProto::BFLOAT16: {
      uint16_t b = FloatToBf16Bits(static_cast<float>(s.v));
      return EncodeLE(&b, 1);
    }
    default:
      throw std::invalid_argument("boundary quantizer with a scale of type " +
                                  std::to_string(scale_type));
  }
}

bool IsHalfType(int32_t t) {
  return t == onnx::TensorProto::FLOAT16 || t == onnx::TensorProto::BFLOAT16;
}

bool IsSymmetricType(int32_t t) {
  return t == onnx::TensorProto::INT8 || t == onnx::TensorProto::INT16 ||
         t == onnx::TensorProto::INT32 || IsHalfType(t);
}

// (zero point, scale) of quark_mixing.compute_scale_zp(rmin, rmax, dtype,
// symmetric, pof2=False) for an integer qtype; the scale is float32 or
// float16 as the range is.
void ComputeScaleZpInt(const BoundaryRange& r, int32_t qtype, bool symmetric,
                       int64_t* zp, FScalar* scale) {
  int64_t qmin = 0, qmax = 0;
  QminQmax(qtype, symmetric, &qmin, &qmax);
  if (r.nan) {
    throw std::invalid_argument(
        "NaN detected, please check the correctness of the model");
  }
  const bool f16 = r.f16;
  // f32: float arithmetic; f16: numpy's half ops (float op float -> half)
  double rmin = RoundTo(r.lo, f16), rmax = RoundTo(r.hi, f16);
  rmin = std::min(rmin, 0.0);
  rmax = std::max(rmax, 0.0);
  if (!f16) {
    const double half_max = static_cast<double>(FLT_MAX / 2.0f);
    if (rmin < -half_max) rmin = -half_max;  // (-inf included)
    if (rmax > half_max) rmax = half_max;
  }
  if (symmetric) {
    const double absmax = std::max(std::fabs(rmin), std::fabs(rmax));
    rmin = -absmax;
    rmax = absmax;
  }
  double dr;
  if (f16) {
    const float d = static_cast<float>(rmax) - static_cast<float>(rmin);
    dr = HalfBitsToDouble(DoubleToHalfBits(static_cast<double>(d)));
  } else {
    dr = static_cast<double>(static_cast<float>(rmax) -
                             static_cast<float>(rmin));
  }
  const double dq = static_cast<double>(qmax) - static_cast<double>(qmin);
  const double s = dr / dq;
  if (std::isnan(s)) {
    throw std::invalid_argument(
        "NaN detected, please check the correctness of the model");
  }
  const double tiny = f16 ? 6.103515625e-05 : static_cast<double>(FLT_MIN);
  if (s < tiny) {
    *scale = {1.0, f16};
    *zp = 0;
  } else {
    const double z = std::nearbyint(static_cast<double>(qmin) - rmin / s);
    // numpy's float64 -> integer cast as x86-64 performs it (C conversion via
    // cvttsd2si): a NaN or out-of-range value becomes the 32-bit (64-bit for
    // uint32) "integer indefinite" 0x80..0, then truncated to the type.
    if (qtype == onnx::TensorProto::UINT32) {
      *zp = std::isnan(z) || z < -9.2233720368547758e18 ||
                    z >= 9.2233720368547758e18
                ? 0
                : static_cast<int64_t>(static_cast<uint32_t>(
                      static_cast<uint64_t>(static_cast<int64_t>(z))));
    } else {
      *zp = std::isnan(z) || z < -2147483648.0 || z >= 2147483648.0
                ? static_cast<int64_t>(INT32_MIN)
                : static_cast<int64_t>(z);
    }
    *scale = {RoundTo(s, f16), f16};
  }
  if (symmetric && qtype == onnx::TensorProto::UINT8 && *zp == 127) *zp = 128;
}

// _toposort of quark_mixing: a stable topological order.
std::vector<size_t> StableToposort(
    const std::vector<onnx::NodeProto>& nodes,
    const std::unordered_set<std::string>& known) {
  std::unordered_set<std::string> produced;
  for (const auto& n : nodes) {
    for (const auto& o : n.output()) {
      if (!o.empty()) produced.insert(o);
    }
  }
  std::unordered_set<std::string> done = known;
  for (const auto& n : nodes) {
    for (const auto& x : n.input()) {
      if (!x.empty() && !Has(produced, x)) done.insert(x);
    }
  }
  std::vector<size_t> todo(nodes.size());
  for (size_t i = 0; i < nodes.size(); ++i) todo[i] = i;
  std::vector<size_t> out;
  while (!todo.empty()) {
    std::vector<size_t> rest;
    bool progressed = false;
    for (size_t i : todo) {
      bool ready = true;
      for (const auto& x : nodes[i].input()) {
        if (!x.empty() && !Has(done, x)) {
          ready = false;
          break;
        }
      }
      if (ready) {
        out.push_back(i);
        for (const auto& o : nodes[i].output()) {
          if (!o.empty()) done.insert(o);
        }
        progressed = true;
      } else {
        rest.push_back(i);
      }
    }
    if (!progressed) throw std::invalid_argument("the graph is not a DAG");
    todo = std::move(rest);
  }
  return out;
}

}  // namespace

onnx::ModelProto InsertBoundaryQuantNodes(
    const onnx::ModelProto& model,
    const std::unordered_map<std::string, BoundaryRange>* ranges,
    const std::vector<std::string>& promoted_tensors,
    const std::vector<std::string>& promoted_nodes,
    const std::vector<std::string>& override_tensors,
    const std::vector<std::string>& mixed_nodes, int* inserted_out) {
  onnx::ModelProto m = model;
  onnx::GraphProto* g = m.mutable_graph();
  std::vector<onnx::NodeProto> nodes(g->node().begin(), g->node().end());
  g->clear_node();
  // name -> data type of the initializer (the last of a name wins)
  std::unordered_map<std::string, int32_t> inits;
  for (const auto& t : g->initializer()) inits[t.name()] = t.data_type();
  std::unordered_set<std::string> overrides;
  for (const auto& t : promoted_tensors) overrides.insert(Canon(t));
  for (const auto& t : override_tensors) overrides.insert(Canon(t));
  std::unordered_set<std::string> mixed(mixed_nodes.begin(), mixed_nodes.end());
  mixed.insert(promoted_nodes.begin(), promoted_nodes.end());

  std::unordered_map<std::string, size_t> out_to_node;
  std::unordered_map<std::string, std::vector<size_t>> in_to_nodes;
  for (size_t i = 0; i < nodes.size(); ++i) {
    for (const auto& o : nodes[i].output()) out_to_node[o] = i;
    for (const auto& x : nodes[i].input()) in_to_nodes[x].push_back(i);
  }
  std::unordered_set<std::string> tensor_names;
  for (const auto& kv : inits) tensor_names.insert(kv.first);
  for (const auto& i : g->input()) tensor_names.insert(i.name());
  for (const auto& o : g->output()) tensor_names.insert(o.name());
  for (const auto& n : nodes) {
    for (const auto& x : n.input()) {
      if (!x.empty()) tensor_names.insert(x);
    }
    for (const auto& x : n.output()) {
      if (!x.empty()) tensor_names.insert(x);
    }
  }
  std::unordered_set<std::string> node_names;
  for (const auto& n : nodes) {
    if (!n.name().empty()) node_names.insert(n.name());
  }

  auto range_of = [&](const std::string& name) -> const BoundaryRange* {
    if (ranges == nullptr) return nullptr;
    auto it = ranges->find(name);
    return it == ranges->end() ? nullptr : &it->second;
  };
  auto has_override = [&](const std::string& name) {
    return !overrides.empty() && Has(overrides, Canon(name));
  };
  auto qtype_of = [&](const onnx::NodeProto& q) -> std::optional<int32_t> {
    if (q.input_size() >= 3) {
      auto it = inits.find(q.input(2));
      if (it != inits.end()) return it->second;
    }
    return std::nullopt;
  };
  auto quant_signature = [&](const onnx::NodeProto& q) {
    const auto t = qtype_of(q);
    return "quant|" +
           (q.domain().empty() ? std::string("ai.onnx") : q.domain()) +
           "::" + q.op_type() + "|" + (t ? std::to_string(*t) : "None");
  };
  int nan_counter = 0;
  auto fn_signature = [&](const onnx::NodeProto& n) {
    std::vector<std::string> keys;
    for (const auto& a : n.attribute())
      keys.push_back(AttrKey(a, &nan_counter));
    std::sort(keys.begin(), keys.end());
    std::string s =
        "fn|" + (n.domain().empty() ? std::string(kCopDomain) : n.domain()) +
        "::" + n.op_type() + "|";
    for (const auto& k : keys) s += k + '\x02';
    return s;
  };
  struct Found {
    bool pair;
    std::string sig;
    std::vector<size_t> snodes;
    std::string tensor;
  };
  auto upstream = [&](const std::string& input_name) -> std::optional<Found> {
    auto pit = out_to_node.find(input_name);
    if (pit == out_to_node.end()) return std::nullopt;
    const auto& prod = nodes[pit->second];
    if (IsDqOp(prod.op_type()) && prod.input_size() > 0) {
      auto qit = out_to_node.find(prod.input(0));
      if (qit != out_to_node.end() && IsQOp(nodes[qit->second].op_type())) {
        const auto& q = nodes[qit->second];
        const std::string src =
            q.input_size() && !q.input(0).empty() ? q.input(0) : input_name;
        return Found{true, quant_signature(q), {qit->second, pit->second}, src};
      }
    }
    if (IsFnOp(prod.op_type())) {
      const std::string src = prod.input_size() && !prod.input(0).empty()
                                  ? prod.input(0)
                                  : input_name;
      return Found{false, fn_signature(prod), {pit->second}, src};
    }
    return std::nullopt;
  };
  auto downstream = [&](size_t ni) -> std::optional<Found> {
    const auto& node = nodes[ni];
    if (IsQOp(node.op_type()) && node.output_size() > 0) {
      auto cit = in_to_nodes.find(node.output(0));
      if (cit != in_to_nodes.end()) {
        for (size_t c : cit->second) {
          if (!IsDqOp(nodes[c].op_type())) continue;
          const auto& dq = nodes[c];
          const std::string target =
              dq.output_size() && !dq.output(0).empty() ? dq.output(0) : "";
          return Found{true, quant_signature(node), {ni, c}, target};
        }
      }
    }
    if (IsFnOp(node.op_type())) {
      const std::string target =
          node.output_size() && !node.output(0).empty() ? node.output(0) : "";
      return Found{false, fn_signature(node), {ni}, target};
    }
    return std::nullopt;
  };
  auto override_name =
      [&](const std::string& name,
          const std::string& other) -> std::optional<std::string> {
    if (has_override(name)) return name;
    if (!other.empty() && other != name && has_override(other)) return other;
    return std::nullopt;
  };

  auto scale_zp = [&](const std::string& tensor, int32_t qtype,
                      int32_t scale_type)
      -> std::optional<std::pair<std::string, std::string>> {
    const BoundaryRange* r = range_of(tensor);
    if (r == nullptr) return std::nullopt;
    const bool known = qtype == onnx::TensorProto::INT8 ||
                       qtype == onnx::TensorProto::UINT8 ||
                       qtype == onnx::TensorProto::INT16 ||
                       qtype == onnx::TensorProto::UINT16 ||
                       qtype == onnx::TensorProto::INT32 ||
                       qtype == onnx::TensorProto::UINT32 || IsHalfType(qtype);
    if (!known) {
      throw std::invalid_argument("boundary quantizer of type " +
                                  std::to_string(qtype));
    }
    const bool symmetric = IsSymmetricType(qtype);
    std::string zp_raw;
    FScalar scale{1.0, r->f16};
    if (IsHalfType(qtype)) {
      // compute_scale_zp_fp (always symmetric here): scale 1.0, zero point 0
      uint16_t zero = 0;
      zp_raw = EncodeLE(&zero, 1);
    } else {
      int64_t zp = 0;
      ComputeScaleZpInt(*r, qtype, symmetric, &zp, &scale);
      zp_raw = IntRaw(qtype, zp);
    }
    const std::string s_name =
        Unique(tensor + "_additional_scale", &tensor_names);
    const std::string z_name =
        Unique(tensor + "_additional_zero_point", &tensor_names);
    std::string s_raw = ScaleRaw(scale_type, scale);
    *g->add_initializer() = ScalarRaw(s_name, scale_type, std::move(s_raw));
    inits[s_name] = scale_type;
    *g->add_initializer() = ScalarRaw(z_name, qtype, std::move(zp_raw));
    inits[z_name] = qtype;
    return std::make_pair(s_name, z_name);
  };

  auto rewire = [&](size_t target, const std::string& source,
                    const std::string& out) {
    for (auto& x : *nodes[target].mutable_input()) {
      if (x == source) x = out;
    }
  };

  auto insert_between = [&](const std::string& source, size_t target, bool pair,
                            const std::vector<size_t>& stage_nodes,
                            const std::string& qparam_tensor,
                            const std::string& scope) {
    if (pair) {
      onnx::NodeProto new_q = nodes[stage_nodes[0]];
      onnx::NodeProto new_dq = nodes[stage_nodes[1]];
      const std::string q_base = scope + "_additional_" + new_q.op_type();
      const std::string dq_base = scope + "_additional_" + new_dq.op_type();
      new_q.set_name(Unique(q_base, &node_names));
      new_dq.set_name(Unique(dq_base, &node_names));
      const std::string q_out = Unique(q_base + "_output", &tensor_names);
      const std::string dq_out = Unique(dq_base + "_output", &tensor_names);
      const auto qtype = qtype_of(new_q);
      int32_t scale_type = onnx::TensorProto::FLOAT;
      if (new_q.input_size() >= 2) {
        auto it = inits.find(new_q.input(1));
        if (it != inits.end()) scale_type = it->second;
      }
      if (qtype) {
        const auto made = scale_zp(qparam_tensor, *qtype, scale_type);
        if (made && new_q.input_size() >= 3) {
          new_q.set_input(1, made->first);
          new_q.set_input(2, made->second);
          if (new_dq.input_size() >= 3) {
            new_dq.set_input(1, made->first);
            new_dq.set_input(2, made->second);
          }
        }
      }
      if (new_q.input_size() == 0 || new_q.output_size() == 0 ||
          new_dq.input_size() == 0 || new_dq.output_size() == 0) {
        throw std::invalid_argument("malformed quantizer pair");
      }
      new_q.set_input(0, source);
      new_q.set_output(0, q_out);
      new_dq.set_input(0, q_out);
      new_dq.set_output(0, dq_out);
      rewire(target, source, dq_out);
      nodes.push_back(std::move(new_q));
      nodes.push_back(std::move(new_dq));
      return;
    }
    onnx::NodeProto new_fn = nodes[stage_nodes[0]];
    const std::string base = scope + "_additional_" + new_fn.op_type();
    new_fn.set_name(Unique(base, &node_names));
    const std::string out = Unique(base + "_output", &tensor_names);
    if (new_fn.input_size() == 0 || new_fn.output_size() == 0) {
      throw std::invalid_argument("malformed quantizer node");
    }
    new_fn.set_input(0, source);
    new_fn.set_output(0, out);
    rewire(target, source, out);
    nodes.push_back(std::move(new_fn));
  };

  // phase 1: every node's upstream / downstream stages
  std::vector<std::vector<Stage>> infos;
  const size_t n_orig = nodes.size();
  for (size_t idx = 0; idx < n_orig; ++idx) {
    const auto& node = nodes[idx];
    if (IsQOp(node.op_type()) || IsDqOp(node.op_type()) ||
        IsFnOp(node.op_type())) {
      continue;
    }
    const std::string node_name =
        node.name().empty() ? node.op_type() : node.name();
    std::vector<Stage> stages;
    for (int i = 0; i < node.input_size(); ++i) {
      const std::string& name = node.input(i);
      if (name.empty()) continue;
      auto up = upstream(name);
      if (!up) continue;
      if (Has(inits, up->tensor)) continue;
      Stage st;
      st.node_name = node_name;
      st.tensor_index = i;
      st.tensor_name = name;
      st.override_name = override_name(name, up->tensor);
      st.calib = up->tensor;
      st.pair = up->pair;
      st.sig = up->sig;
      st.stage_nodes = up->snodes;
      st.target = idx;
      stages.push_back(std::move(st));
    }
    for (int i = 0; i < node.output_size(); ++i) {
      const std::string& name = node.output(i);
      auto cit = in_to_nodes.find(name);
      if (cit == in_to_nodes.end()) continue;
      for (size_t consumer : cit->second) {
        auto down = downstream(consumer);
        if (!down) continue;
        Stage st;
        st.node_name = node_name;
        st.tensor_index = i;
        st.tensor_name = name;
        st.override_name = override_name(name, down->tensor);
        st.calib = down->tensor;
        st.pair = down->pair;
        st.sig = down->sig;
        st.stage_nodes = down->snodes;
        st.target = consumer;
        stages.push_back(std::move(st));
      }
    }
    infos.push_back(std::move(stages));
  }

  auto borrowed = [&](const std::vector<Stage>& own) -> const Stage* {
    for (const auto& st : own) {
      for (const auto& others : infos) {
        for (const auto& info : others) {
          if (info.override_name == st.override_name &&
              ((st.override_name && info.tensor_name == *st.override_name) ||
               (info.override_name && *info.override_name == st.tensor_name))) {
            if (info.template_index < 0) continue;
            return &others[info.template_index];
          }
        }
      }
    }
    return nullptr;
  };

  // phase 2: a template per node, a copy of it in front of every other stage
  std::set<std::tuple<std::string, std::string, std::string>> done;
  int inserted = 0;
  for (auto& stages : infos) {
    if (stages.empty()) continue;
    const std::string node_name = stages[0].node_name;
    int tmpl_index = -1;
    for (size_t i = 0; i < stages.size(); ++i) {
      if (!mixed.empty() && !Has(mixed, node_name)) {
        if (!stages[i].override_name) {
          tmpl_index = static_cast<int>(i);
          break;
        }
      } else if (stages[i].override_name) {
        tmpl_index = static_cast<int>(i);
        break;
      }
    }
    const Stage* tmpl =
        tmpl_index >= 0 ? &stages[tmpl_index] : borrowed(stages);
    if (tmpl == nullptr) continue;
    // (copied: `tmpl` may point into `stages`, whose entries are updated)
    const bool tmpl_pair = tmpl->pair;
    const std::string tmpl_sig = tmpl->sig;
    const std::vector<size_t> tmpl_nodes = tmpl->stage_nodes;
    for (auto& info : stages) {
      if (&info == tmpl || info.sig == tmpl_sig) continue;
      info.template_index = tmpl_index;
      const std::string primary =
          info.override_name ? *info.override_name : info.tensor_name;
      std::string qparam = primary;
      if (!(ranges == nullptr || range_of(primary) != nullptr ||
            info.calib.empty())) {
        qparam = info.calib;
      }
      const auto& tgt = nodes[info.target];
      const std::string target_name =
          tgt.name().empty() ? tgt.op_type() : tgt.name();
      auto key = std::make_tuple(node_name, info.tensor_name, target_name);
      if (done.count(key)) continue;
      insert_between(info.tensor_name, info.target, tmpl_pair, tmpl_nodes,
                     qparam,
                     qparam + "_" + node_name + "_" +
                         std::to_string(info.tensor_index) + "_" + target_name);
      done.insert(key);
      ++inserted;
    }
  }
  if (inserted_out != nullptr) *inserted_out = inserted;

  if (!inserted) {
    for (auto& n : nodes) *g->add_node() = std::move(n);
    return m;
  }
  std::unordered_set<std::string> known;
  for (const auto& kv : inits) known.insert(kv.first);
  for (const auto& i : g->input()) known.insert(i.name());
  for (size_t i : StableToposort(nodes, known)) *g->add_node() = nodes[i];
  return m;
}

// ---------------------------------------------------------------------------
// quark_fakequant_graph

namespace {

const char kDqSuffix[] = "_DequantizeLinear_Output";
const char kQInputSuffix[] = "_QuantizeLinear_Input";

const std::unordered_set<std::string> kActiveOps = {"Conv",
                                                    "ConvTranspose",
                                                    "MatMul",
                                                    "Gemm",
                                                    "Add",
                                                    "Sub",
                                                    "Mul",
                                                    "Div",
                                                    "Concat",
                                                    "Pad",
                                                    "Sigmoid",
                                                    "Tanh",
                                                    "LeakyRelu",
                                                    "Softmax",
                                                    "Erf",
                                                    "Gelu",
                                                    "AveragePool",
                                                    "GlobalAveragePool",
                                                    "InstanceNormalization"};
const std::unordered_set<std::string> kFollowingActiveOps = {
    "LayerNormalization"};
const std::unordered_set<std::string> kPassThroughOps = {
    "Relu",      "MaxPool", "Flatten",   "Reshape",
    "Transpose", "Squeeze", "Unsqueeze", "Resize"};
const std::unordered_set<std::string> kSharingOps = {
    "Reshape", "Transpose", "Squeeze", "Unsqueeze",
    "Resize",  "MaxPool",   "Split",   "Gather"};
const std::unordered_set<std::string> kHalfShapeOps = {
    "MaxPool",   "Reshape", "Transpose",         "Squeeze",
    "Unsqueeze", "Resize",  "LayerNormalization"};
const std::unordered_set<std::string> kFuseProducers = {
    "Conv",   "Add",  "MaxPool",      "AveragePool", "GlobalAveragePool",
    "MatMul", "Gemm", "ConvTranspose"};
const std::unordered_set<std::string> kFuseActivations = {"Relu", "LeakyRelu",
                                                          "PRelu"};

bool IsHalfDtype(const std::string& d) {
  return d == "float16" || d == "bfloat16";
}
int32_t HalfTensorType(const std::string& d) {
  return d == "float16" ? onnx::TensorProto::FLOAT16
                        : onnx::TensorProto::BFLOAT16;
}

onnx::AttributeProto IntAttr(const std::string& name, int64_t v) {
  onnx::AttributeProto a;
  a.set_name(name);
  a.set_i(v);
  a.set_type(onnx::AttributeProto::INT);
  return a;
}
onnx::AttributeProto StrAttr(const std::string& name, const std::string& v) {
  onnx::AttributeProto a;
  a.set_name(name);
  a.set_s(v);
  a.set_type(onnx::AttributeProto::STRING);
  return a;
}

// helper.make_attribute of a JSON value; nullopt for null (make_node drops
// None-valued keyword arguments).
std::optional<onnx::AttributeProto> JsonAttr(const std::string& name,
                                             const json::Value& v) {
  auto is_int_literal = [](const json::Value& x) {
    return x.Dump().find_first_of(".eE") == std::string::npos;
  };
  onnx::AttributeProto a;
  a.set_name(name);
  if (v.is_null()) return std::nullopt;
  if (v.is_bool()) {
    a.set_i(v.AsBool() ? 1 : 0);
    a.set_type(onnx::AttributeProto::INT);
  } else if (v.is_number()) {
    if (is_int_literal(v)) {
      a.set_i(v.AsInt(name));
      a.set_type(onnx::AttributeProto::INT);
    } else {
      a.set_f(static_cast<float>(v.AsDouble(name)));
      a.set_type(onnx::AttributeProto::FLOAT);
    }
  } else if (v.is_string()) {
    a.set_s(v.AsString(name));
    a.set_type(onnx::AttributeProto::STRING);
  } else if (v.is_array()) {
    const auto& items = v.AsArray(name);
    if (items.empty()) {
      throw std::invalid_argument("attribute " + name +
                                  ": an empty list has no type");
    }
    bool all_int = true, all_num = true, all_str = true;
    for (const auto& x : items) {
      const bool num = x.is_number() || x.is_bool();
      all_num = all_num && num;
      all_int =
          all_int && (x.is_bool() || (x.is_number() && is_int_literal(x)));
      all_str = all_str && x.is_string();
    }
    if (all_int) {
      for (const auto& x : items) {
        a.add_ints(x.is_bool() ? (x.AsBool() ? 1 : 0) : x.AsInt(name));
      }
      a.set_type(onnx::AttributeProto::INTS);
    } else if (all_num) {
      for (const auto& x : items) {
        a.add_floats(x.is_bool() ? (x.AsBool() ? 1.0f : 0.0f)
                                 : static_cast<float>(x.AsDouble(name)));
      }
      a.set_type(onnx::AttributeProto::FLOATS);
    } else if (all_str) {
      for (const auto& x : items) a.add_strings(x.AsString(name));
      a.set_type(onnx::AttributeProto::STRINGS);
    } else {
      throw std::invalid_argument("attribute " + name +
                                  ": unsupported list value");
    }
  } else {
    throw std::invalid_argument("attribute " + name + ": unsupported value");
  }
  return a;
}

using AttrMap = std::map<std::string, std::optional<onnx::AttributeProto>>;

// node_spec(dtype, axis): the custom op and its default attributes.
std::string NodeSpec(const std::string& dtype, int64_t axis, AttrMap* attrs) {
  if (dtype == "bfp16" || dtype == "mx4" || dtype == "mx6" || dtype == "mx9") {
    const bool prime = dtype != "bfp16";
    if (attrs != nullptr) {
      (*attrs)["bfp_method"] =
          StrAttr("bfp_method", prime ? "to_bfp_prime" : "to_bfp");
      (*attrs)["axis"] = IntAttr("axis", axis);
      (*attrs)["bit_width"] = IntAttr("bit_width", dtype == "bfp16" ? 16
                                                   : dtype == "mx4" ? 11
                                                   : dtype == "mx6" ? 13
                                                                    : 16);
      (*attrs)["block_size"] = IntAttr("block_size", prime ? 16 : 8);
      (*attrs)["rounding_mode"] = IntAttr("rounding_mode", 2);
      (*attrs)["sub_block_size"] = IntAttr("sub_block_size", 2);
      (*attrs)["sub_block_shift_bits"] = IntAttr("sub_block_shift_bits", 1);
      (*attrs)["convert_to_bfloat_before_bfp"] =
          IntAttr("convert_to_bfloat_before_bfp", 0);
    }
    return "BFPQuantizeDequantize";
  }
  if (dtype == "mxint8" || dtype.rfind("mxfp", 0) == 0) {
    if (attrs != nullptr) {
      const std::string elem =
          dtype == "mxint8" ? "int8" : "fp" + dtype.substr(4);
      (*attrs)["element_dtype"] = StrAttr("element_dtype", elem);
      (*attrs)["axis"] = IntAttr("axis", axis);
      (*attrs)["block_size"] = IntAttr("block_size", 32);
      (*attrs)["rounding_mode"] = IntAttr("rounding_mode", 2);
    }
    return "MXQuantizeDequantize";
  }
  throw std::invalid_argument("not a block format: '" + dtype + "'");
}

onnx::NodeProto MakeCopNode(const std::string& op,
                            const std::vector<std::string>& inputs,
                            const std::vector<std::string>& outputs,
                            const std::string& name) {
  onnx::NodeProto n;
  for (const auto& x : inputs) n.add_input(x);
  for (const auto& y : outputs) n.add_output(y);
  if (!name.empty()) n.set_name(name);
  n.set_op_type(op);
  n.set_domain(kCopDomain);
  return n;
}

// _make_node
onnx::NodeProto MakeBlockNode(const std::string& dtype, const std::string& x,
                              const std::string& y, int64_t axis,
                              const std::string& name,
                              const json::Value* overrides) {
  AttrMap attrs;
  const std::string op = NodeSpec(dtype, axis, &attrs);
  if (overrides != nullptr && overrides->is_object()) {
    const auto& obj = overrides->AsObject("attr_overrides");
    auto it = obj.find(op);
    if (it != obj.end() && !it->second.is_null()) {
      for (const auto& kv : it->second.AsObject("attr_overrides")) {
        if (kv.first == "axis") continue;
        attrs[kv.first] = JsonAttr(kv.first, kv.second);
      }
    }
  }
  onnx::NodeProto n = MakeCopNode(op, {x}, {y}, name);
  for (auto& kv : attrs) {  // sorted by name, as make_node's kwargs
    if (kv.second) *n.add_attribute() = *kv.second;
  }
  return n;
}

// _make_half_pair
void MakeHalfPair(const std::string& dtype, const std::string& x,
                  const std::string& y, const std::string& tensor,
                  const std::string* share, std::vector<onnx::NodeProto>* nodes,
                  std::vector<onnx::TensorProto>* inits) {
  const std::string base = share != nullptr ? *share : tensor;
  const std::string scale = base + "_scale", zp = base + "_zero_point";
  const std::string qout = tensor + "_QuantizeLinear_Output";
  nodes->push_back(MakeCopNode("ExtendedQuantizeLinear", {x, scale, zp}, {qout},
                               tensor + "_QuantizeLinear"));
  nodes->push_back(MakeCopNode("ExtendedDequantizeLinear", {qout, scale, zp},
                               {y}, tensor + "_DequantizeLinear"));
  if (share != nullptr) return;
  float one = 1.0f;
  inits->push_back(
      ScalarRaw(scale, onnx::TensorProto::FLOAT, EncodeLE(&one, 1)));
  // helper.make_tensor(zp, <half type>, [], [0.0]): int32_data
  onnx::TensorProto z;
  z.set_data_type(HalfTensorType(dtype));
  z.add_int32_data(0);
  z.set_name(zp);
  inits->push_back(std::move(z));
}

struct Plan {
  std::unordered_map<std::string, int> inits;  // name -> index in m
  std::unordered_set<std::string> gated;
  std::set<std::string> skipped;
  std::unordered_map<std::string, int32_t> elem;

  explicit Plan(const onnx::ModelProto& m) {
    const auto& g = m.graph();
    for (int i = 0; i < g.initializer_size(); ++i) {
      inits[g.initializer(i).name()] = i;
    }
    for (const auto& op : OpsetUnquantizedOps(m)) gated.insert(op);
    onnx::ModelProto inferred = m;
    // onnx.shape_inference.infer_shapes defaults (check_type=False,
    // strict_mode=False, data_prop=False)
    onnx::ShapeInferenceOptions options{false, 0, false};
    onnx::shape_inference::InferShapes(
        inferred, onnx::OpSchemaRegistry::Instance(), options);
    const auto& ig = inferred.graph();
    for (const auto& vi : ig.input()) {
      elem[vi.name()] = vi.type().tensor_type().elem_type();
    }
    for (const auto& vi : ig.value_info()) {
      elem[vi.name()] = vi.type().tensor_type().elem_type();
    }
    for (const auto& vi : ig.output()) {
      elem[vi.name()] = vi.type().tensor_type().elem_type();
    }
    for (const auto& kv : inits) {
      elem[kv.first] = g.initializer(kv.second).data_type();
    }
  }

  bool IsFloat(const std::string& name) const {
    if (name.empty()) return false;
    auto it = elem.find(name);
    return it != elem.end() && (it->second == onnx::TensorProto::FLOAT ||
                                it->second == onnx::TensorProto::FLOAT16);
  }

  std::vector<std::string> QuantizedTensors(
      const onnx::ModelProto& model,
      const std::unordered_set<std::string>* extra_active) const {
    std::vector<std::string> q;
    std::unordered_set<std::string> seen;
    auto add = [&](const std::string& name) {
      if (!Has(seen, name) && IsFloat(name)) {
        seen.insert(name);
        q.push_back(name);
      }
    };
    for (const auto& n : model.graph().node()) {
      const std::string& op = n.op_type();
      if (Has(gated, op)) continue;
      const bool in0_seen = n.input_size() > 0 && Has(seen, n.input(0));
      if (Has(kActiveOps, op) ||
          (extra_active != nullptr && Has(*extra_active, op))) {
        if (op == "Resize") {
          if (n.input_size() > 0) add(n.input(0));
        } else {
          for (const auto& x : n.input()) add(x);
        }
        for (const auto& y : n.output()) add(y);
      } else if (Has(kPassThroughOps, op) && in0_seen) {
        for (const auto& y : n.output()) add(y);
      } else if (Has(kFollowingActiveOps, op) && in0_seen) {
        for (const auto& x : n.input()) add(x);
        for (const auto& y : n.output()) add(y);
      }
    }
    return q;
  }

  std::unordered_map<std::string, std::string> ShareRoots(
      const onnx::ModelProto& model, const std::vector<std::string>& quantized,
      const std::optional<std::vector<std::string>>& op_types) const {
    std::unordered_set<std::string> qset(quantized.begin(), quantized.end());
    std::optional<std::unordered_set<std::string>> types;
    if (op_types) types.emplace(op_types->begin(), op_types->end());
    std::unordered_map<std::string, std::string> roots;
    for (const auto& n : model.graph().node()) {
      if (Has(kSharingOps, n.op_type()) && n.input_size() > 0 &&
          Has(qset, n.input(0)) && !Has(skipped, NodeKey(n)) &&
          (!types || Has(*types, n.op_type()))) {
        for (const auto& o : n.output()) {
          if (!Has(qset, o)) continue;
          auto it = roots.find(n.input(0));
          roots[o] = it != roots.end() ? it->second : n.input(0);
        }
      }
    }
    return roots;
  }

  std::vector<std::string> MarkedTensors(
      const onnx::ModelProto& model,
      const std::optional<std::vector<std::string>>& op_types,
      bool force_no_input_check) {
    std::vector<std::string> order;
    QuarkMarkingOptions o;
    o.op_types = op_types;
    o.force_no_input_check = force_no_input_check;
    o.graph_order = true;
    o.unquantized_ops.assign(gated.begin(), gated.end());
    skipped = QuarkSkippedNodes(model, o, &order);
    std::vector<std::string> out;
    std::unordered_set<std::string> seen;
    for (const auto& name : order) {
      if (!Has(seen, name) && IsFloat(name)) {
        seen.insert(name);
        out.push_back(name);
      }
    }
    return out;
  }
};

bool IsReluClip(const onnx::NodeProto& node, const onnx::GraphProto& g,
                const std::unordered_map<std::string, int>& inits) {
  if (node.op_type() != "Clip") return false;
  std::vector<float> bounds;
  for (int i = 1; i < std::min(3, node.input_size()); ++i) {
    auto it = inits.find(node.input(i));
    if (it == inits.end()) return false;
    const auto& t = g.initializer(it->second);
    if (t.data_type() != onnx::TensorProto::FLOAT) return false;
    const auto v = FloatValues(t);
    if (v.empty()) {
      throw std::invalid_argument(
          "index 0 is out of bounds for axis 0 with size 0");
    }
    bounds.push_back(v[0]);
  }
  return bounds.size() == 2 && bounds[0] == 0.0f &&
         (bounds[1] == 1.0f || bounds[1] == 6.0f);
}

std::unordered_set<std::string> FusedActivationInputs(
    const onnx::ModelProto& model,
    const std::unordered_map<std::string, int>& inits,
    const std::optional<std::vector<std::string>>& remove_after) {
  const auto& g = model.graph();
  std::unordered_set<std::string> activations;
  if (remove_after) {
    activations.insert(remove_after->begin(), remove_after->end());
  } else {
    activations = {"Relu", "LeakyRelu", "PRelu", "Clip"};
  }
  std::unordered_map<std::string, int> consumers;
  for (const auto& n : g.node()) {
    for (const auto& x : n.input()) ++consumers[x];
  }
  std::unordered_set<std::string> graph_outputs;
  for (const auto& o : g.output()) graph_outputs.insert(o.name());
  std::unordered_set<std::string> producer_out, pad_out;
  for (const auto& n : g.node()) {
    if (n.output_size() == 0) continue;
    if (Has(kFuseProducers, n.op_type())) producer_out.insert(n.output(0));
    if (n.op_type() == "Pad") pad_out.insert(n.output(0));
  }
  auto count = [&](const std::string& t) {
    auto it = consumers.find(t);
    return it == consumers.end() ? 0 : it->second;
  };
  std::unordered_set<std::string> out;
  for (const auto& n : g.node()) {
    if (n.input_size() == 0 || !Has(producer_out, n.input(0))) continue;
    if (!((Has(kFuseActivations, n.op_type()) &&
           Has(activations, n.op_type())) ||
          (Has(activations, "Clip") && IsReluClip(n, g, inits)))) {
      continue;
    }
    const std::string& t = n.input(0);
    if (count(t) == 1 && !Has(graph_outputs, t)) out.insert(t);
  }
  for (const auto& n : g.node()) {
    if ((n.op_type() == "AveragePool" || n.op_type() == "GlobalAveragePool") &&
        n.input_size() > 0 && Has(pad_out, n.input(0))) {
      const std::string& t = n.input(0);
      if (count(t) == 1 && !Has(graph_outputs, t)) out.insert(t);
    }
  }
  return out;
}

std::unordered_map<std::string, int64_t> RefineAxes(
    const onnx::ModelProto& model,
    const std::unordered_set<std::string>& quantized,
    const std::unordered_map<std::string, int>& inits) {
  const auto& g = model.graph();
  auto rank = [&](const std::string& t) -> int {
    auto it = inits.find(t);
    return it == inits.end() ? -1 : g.initializer(it->second).dims_size();
  };
  std::unordered_map<std::string, int64_t> axis;
  for (const auto& t : quantized) {
    axis[t] = Has(inits, t) && rank(t) <= 1 ? 0 : 1;
  }
  for (const auto& n : g.node()) {
    if (n.op_type() == "MatMul" && n.input_size() == 2) {
      const std::string& a = n.input(0);
      const std::string& b = n.input(1);
      if (Has(quantized, a)) {
        const int64_t ax = rank(a) > 0 ? rank(a) - 1 : -1;
        axis[a] = ax;
        if (n.output_size() > 0 && Has(quantized, n.output(0))) {
          axis[n.output(0)] = ax;
        }
      }
      if (Has(quantized, b)) axis[b] = rank(b) > 0 ? rank(b) - 2 : -2;
    } else if (n.op_type() == "Gemm" && n.input_size() >= 2) {
      const std::string& a = n.input(0);
      const std::string& b = n.input(1);
      if (Has(quantized, a)) axis[a] = AttrNum(n, "transA", 0) != 0 ? 0 : 1;
      if (Has(quantized, b)) axis[b] = AttrNum(n, "transB", 0) != 0 ? 1 : 0;
    } else if (n.op_type() == "Softmax" && n.input_size() > 0 &&
               Has(quantized, n.input(0))) {
      axis[n.input(0)] = static_cast<int64_t>(AttrNum(n, "axis", -1));
    }
  }
  return axis;
}

void CollectUsed(const onnx::GraphProto& g,
                 std::unordered_set<std::string>* used) {
  for (const auto& n : g.node()) {
    for (const auto& x : n.input()) {
      if (!x.empty()) used->insert(x);
    }
    for (const auto& a : n.attribute()) {
      if (a.type() == onnx::AttributeProto::GRAPH) {
        CollectUsed(a.g(), used);
      } else if (a.type() == onnx::AttributeProto::GRAPHS) {
        for (const auto& sub : a.graphs()) CollectUsed(sub, used);
      }
    }
  }
}

// drop_unused_initializers (Quark's clean_initializers)
void DropUnusedInitializers(onnx::ModelProto* m) {
  auto* g = m->mutable_graph();
  std::unordered_set<std::string> used;
  for (const auto& o : g->output()) used.insert(o.name());
  CollectUsed(*g, &used);
  google::protobuf::RepeatedPtrField<onnx::TensorProto> keep;
  std::unordered_set<std::string> all, kept;
  for (const auto& t : g->initializer()) {
    all.insert(t.name());
    if (Has(used, t.name())) {
      *keep.Add() = t;
      kept.insert(t.name());
    }
  }
  if (keep.size() == g->initializer_size()) return;
  g->mutable_initializer()->Swap(&keep);
  google::protobuf::RepeatedPtrField<onnx::ValueInfoProto> inputs;
  for (const auto& i : g->input()) {
    if (!(Has(all, i.name()) && !Has(kept, i.name()))) *inputs.Add() = i;
  }
  g->mutable_input()->Swap(&inputs);
}

// Quark's bfloat16 constants: a magnitude outside bfloat16's normal range is
// clipped into it (numpy: the bounds are float32 for a float32 tensor; a NaN
// anywhere makes max / min NaN and so disables the clip).
void ClipBf16(onnx::TensorProto* t) {
  if (t->data_type() != onnx::TensorProto::FLOAT) return;  // see below
  std::vector<float> w = FloatValues(*t);
  if (w.empty()) return;
  const float hi = 3.38953139e38f, lo = 1.17549435e-38f;
  float mx = 0, mn = INFINITY;
  bool nan = false;
  for (float x : w) {
    const float a = std::fabs(x);
    if (std::isnan(a)) nan = true;
    mx = std::max(mx, a);
    mn = std::min(mn, a);
  }
  if (nan || !(mx > hi || mn < lo)) return;
  for (float& x : w) {
    const float a = std::min(std::max(std::fabs(x), lo), hi);
    const float s = x > 0 ? 1.0f : (x < 0 ? -1.0f : 0.0f);
    x = s * a;
  }
  // numpy_helper.from_array(clipped, name): dims kept, raw_data
  onnx::TensorProto out;
  *out.mutable_dims() = t->dims();
  out.set_data_type(onnx::TensorProto::FLOAT);
  out.set_name(t->name());
  out.set_raw_data(EncodeLE(w));
  *t = std::move(out);
}
// (A FLOAT16 constant is never clipped: numpy casts the bounds to float16,
// where they become inf and 0.)

}  // namespace

onnx::ModelProto ApplyFakeQuantFormat(
    const onnx::ModelProto& model, const FakeQuantOptions& opt,
    std::vector<std::pair<std::string, int64_t>>* fold_out) {
  const std::string& dtype = opt.dtype;
  const bool half = IsHalfDtype(dtype);
  if (!half) NodeSpec(dtype, 1, nullptr);  // validates the block format
  if (opt.const_dtype) {
    if (!IsHalfDtype(*opt.const_dtype)) NodeSpec(*opt.const_dtype, 1, nullptr);
    if (opt.fold_weights || !opt.activations) {
      throw std::invalid_argument(
          "const_dtype nodes cannot be combined with folding");
    }
  }
  std::optional<json::Value> overrides;
  if (!opt.attr_overrides_json.empty()) {
    overrides = json::Parse(opt.attr_overrides_json);
    if (!overrides->is_null() && !overrides->is_object()) {
      throw std::invalid_argument("attr_overrides must be a JSON object");
    }
  }
  const json::Value* ov = overrides ? &*overrides : nullptr;

  onnx::ModelProto m = model;
  const bool fold = opt.fold_weights || !opt.activations;
  onnx::GraphProto* g = m.mutable_graph();
  const std::unordered_set<std::string> excluded(opt.exclude.begin(),
                                                 opt.exclude.end());
  onnx::ModelProto work = m;
  if (!excluded.empty()) {
    google::protobuf::RepeatedPtrField<onnx::NodeProto> keep;
    for (const auto& n : work.graph().node()) {
      if (!Has(excluded, n.name()) &&
          (n.output_size() == 0 || !Has(excluded, n.output(0)))) {
        *keep.Add() = n;
      }
    }
    work.mutable_graph()->mutable_node()->Swap(&keep);
  }

  Plan plan(m);
  std::unordered_set<std::string> extra;
  const bool use_extra = opt.quantize_all_ops && !opt.const_dtype && half;
  if (use_extra) {
    extra = kHalfShapeOps;
    if (dtype == "bfloat16") {
      for (const char* op :
           {"Flatten", "Abs", "Neg", "Exp", "Sqrt", "BatchNormalization"}) {
        extra.insert(op);
      }
    }
  }
  std::vector<std::string> quantized;
  if (opt.marking) {
    quantized = plan.MarkedTensors(work, opt.marking_op_types,
                                   opt.force_no_input_check);
  } else {
    quantized = plan.QuantizedTensors(work, use_extra ? &extra : nullptr);
  }
  if (half) {
    // (structural rules of Quark's post-processing: they read the whole
    // graph, the excluded nodes included)
    const auto fused = FusedActivationInputs(m, plan.inits, opt.remove_after);
    std::vector<std::string> keep;
    for (const auto& t : quantized) {
      if (!Has(fused, t)) keep.push_back(t);
    }
    quantized = std::move(keep);
  }
  const std::unordered_set<std::string> qset(quantized.begin(),
                                             quantized.end());
  const auto axes = RefineAxes(m, qset, plan.inits);
  std::unordered_map<std::string, std::string> roots;
  if (opt.marking)
    roots = plan.ShareRoots(work, quantized, opt.marking_op_types);
  std::vector<std::string> consts, acts;
  for (const auto& t : quantized) {
    (Has(plan.inits, t) ? consts : acts).push_back(t);
  }
  if (opt.marking && dtype == "bfloat16" && !opt.const_dtype) {
    for (const auto& c : consts) {
      ClipBf16(g->mutable_initializer(plan.inits.at(c)));
    }
  }

  auto fake_quant = [&](const std::string& t, const std::string& src,
                        const std::string& dst) {
    auto rit = roots.find(t);
    const std::string* share = rit != roots.end() ? &rit->second : nullptr;
    const std::string& root = share != nullptr ? *share : t;
    const std::string tensor_dtype =
        opt.const_dtype && Has(plan.inits, root) ? *opt.const_dtype : dtype;
    std::vector<onnx::NodeProto> nodes;
    if (IsHalfDtype(tensor_dtype)) {
      std::vector<onnx::TensorProto> extra_inits;
      MakeHalfPair(tensor_dtype, src, dst, t, share, &nodes, &extra_inits);
      auto eit = plan.elem.find(t);
      if (Has(plan.inits, t) && eit != plan.elem.end() &&
          eit->second == onnx::TensorProto::FLOAT16) {
        for (auto& init : extra_inits) {
          if (init.data_type() != onnx::TensorProto::FLOAT) continue;
          std::vector<uint16_t> h;
          for (float v : FloatValues(init)) {
            h.push_back(DoubleToHalfBits(static_cast<double>(v)));
          }
          onnx::TensorProto conv;
          *conv.mutable_dims() = init.dims();
          conv.set_data_type(onnx::TensorProto::FLOAT16);
          conv.set_name(init.name());
          conv.set_raw_data(EncodeLE(h));
          init = std::move(conv);
        }
      }
      for (auto& init : extra_inits) *g->add_initializer() = std::move(init);
      return nodes;
    }
    // (Quark creates a sharing functional node without axis refinement)
    const int64_t axis =
        share != nullptr && Has(plan.inits, root) ? 1 : axes.at(t);
    nodes.push_back(MakeBlockNode(tensor_dtype, src, dst, axis,
                                  t + "_DequantizeLinear", ov));
    return nodes;
  };

  std::unordered_map<std::string, std::string> in_rename, out_rename;
  std::vector<onnx::NodeProto> const_nodes;
  for (const auto& c : consts) {
    if (fold) {
      if (fold_out != nullptr) fold_out->emplace_back(c, axes.at(c));
    } else {
      in_rename[c] = c + kDqSuffix;
      for (auto& n : fake_quant(c, c, in_rename[c])) {
        const_nodes.push_back(std::move(n));
      }
    }
  }
  std::unordered_set<std::string> graph_outputs;
  for (const auto& o : g->output()) graph_outputs.insert(o.name());
  std::unordered_map<std::string, std::vector<onnx::NodeProto>> act_nodes;
  if (opt.activations) {
    for (const auto& t : acts) {
      if (Has(graph_outputs, t)) {
        out_rename[t] = t + kQInputSuffix;
        act_nodes[t] = fake_quant(t, out_rename[t], t);
      } else {
        in_rename[t] = t + kDqSuffix;
        act_nodes[t] = fake_quant(t, t, in_rename[t]);
      }
    }
  }

  // rewire: every consumer reads the dequantized tensor; a graph output's
  // producer writes the pre-quantization name
  std::vector<onnx::NodeProto> nodes(g->node().begin(), g->node().end());
  std::unordered_set<std::string> produced;
  std::vector<std::vector<std::string>> originals;
  for (auto& n : nodes) {
    for (const auto& o : n.output()) produced.insert(o);
    originals.emplace_back(n.output().begin(), n.output().end());
    for (auto& x : *n.mutable_input()) {
      auto it = in_rename.find(x);
      if (it != in_rename.end()) x = it->second;
    }
    for (auto& o : *n.mutable_output()) {
      auto it = out_rename.find(o);
      if (it != out_rename.end()) o = it->second;
    }
  }

  // order: constants' nodes and graph-input nodes first, every other
  // activation's node(s) right after its producer
  google::protobuf::RepeatedPtrField<onnx::NodeProto> ordered;
  for (const auto& n : const_nodes) *ordered.Add() = n;
  for (const auto& t : acts) {
    auto it = act_nodes.find(t);
    if (it != act_nodes.end() && !Has(produced, t)) {
      for (const auto& n : it->second) *ordered.Add() = n;
    }
  }
  for (size_t i = 0; i < nodes.size(); ++i) {
    *ordered.Add() = nodes[i];
    for (const auto& o : originals[i]) {
      auto it = act_nodes.find(o);
      if (it == act_nodes.end()) continue;
      for (const auto& n : it->second) *ordered.Add() = n;
    }
  }
  g->mutable_node()->Swap(&ordered);
  if (!const_nodes.empty() || !act_nodes.empty()) {
    bool has = false;
    for (const auto& o : m.opset_import())
      has = has || o.domain() == kCopDomain;
    if (!has) {
      auto* op = m.add_opset_import();
      op->set_domain(kCopDomain);
      op->set_version(1);
    }
  }
  if (opt.marking) DropUnusedInitializers(&m);
  // (Quark's quantizers end with its own topological sort)
  return QuarkSorted(m);
}

// ---------------------------------------------------------------------------
// Registration

namespace {

json::Value StrArray(const std::vector<std::string>& v) {
  std::vector<json::Value> items;
  for (const auto& s : v) items.push_back(json::Value::String(s));
  return json::Value::Array(std::move(items));
}

std::optional<std::vector<std::string>> OptList(const PassArgs& a,
                                                const std::string& name) {
  if (!a.Has(name)) return std::nullopt;
  return a.GetStringList(name);
}

}  // namespace

void RegisterQuarkQdqPasses() {
  {
    PassInfo p;
    p.name = "quark_node_order";
    p.category = "analysis";
    p.returns_model = false;
    p.description =
        "The node order of Quark's (ONNX Runtime's) ONNXModel."
        "topological_sort: nodes without inputs first, then the nodes the "
        "graph inputs and initializers release in alphabetical order of "
        "their names, then a breadth-first sweep over the outputs. With "
        "qdq_names the sort is seeded with the names Quark gives the Q/DQ "
        "parameters of a full_qdq-quantized model. info: {order: [node "
        "index...], is_dag, rename: {initializer: Quark name} (qdq_names "
        "only)}. Port of onnxsim/quark_marking.py quark_node_order / "
        "_quark_names.";
    p.options = {OptBool("qdq_names", false,
                         "seed the sort with Quark's Q/DQ parameter names")};
    p.run = [](const PassArgs& a) {
      bool ok = true;
      const bool qdq = a.GetBool("qdq_names");
      const auto order = QuarkNodeOrder(a.model(0), &ok, qdq);
      PassResult r;
      auto& info = r.info.MutableObject();
      std::vector<json::Value> items;
      for (int i : order) items.push_back(json::Value::Int(i));
      info["order"] = json::Value::Array(std::move(items));
      info["is_dag"] = json::Value::Bool(ok);
      if (qdq) {
        std::map<std::string, json::Value> rename;
        for (const auto& kv : QuarkQdqNames(a.model(0))) {
          rename[kv.first] = json::Value::String(kv.second);
        }
        info["rename"] = json::Value::Object(std::move(rename));
      }
      return r;
    };
    RegisterPass(std::move(p));
  }
  for (const bool qdq : {false, true}) {
    PassInfo p;
    p.name = qdq ? "quark_qdq_sorted" : "quark_sorted";
    p.category = "transform";
    p.description =
        qdq ? "A quantized model with its nodes in the order Quark's own "
              "topological_sort gives the equivalent graph (the sort seeded "
              "with Quark's names for the Q/DQ parameters). Unchanged on a "
              "cycle. info: {is_dag}. Port of onnxsim/quark_marking.py "
              "quark_qdq_sorted."
            : "The model with its nodes in Quark's (ONNX Runtime's) "
              "ONNXModel.topological_sort order (see quark_node_order). "
              "Unchanged on a cycle. info: {is_dag}. Port of "
              "onnxsim/quark_marking.py quark_sorted.";
    p.run = [qdq](const PassArgs& a) {
      bool ok = true;
      QuarkNodeOrder(a.model(0), &ok, qdq);
      PassResult r;
      r.model = QuarkSorted(a.model(0), qdq);
      r.info.MutableObject()["is_dag"] = json::Value::Bool(ok);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quark_skipped_nodes";
    p.category = "analysis";
    p.returns_model = false;
    p.description =
        "Quark's QDQ marking walk: the nodes (name, or first output when "
        "unnamed) of the op types to quantize whose op quantizer marks "
        "nothing -- a Relu / Clip with an unmarked input, a data-movement op "
        "(and Gather / Where / LayerNormalization) with an unmarked input "
        "without force_no_input_check, a HardSigmoid that is not alpha=1/6, "
        "beta=0.5 (npu_registry), an op in unquantized_ops -- visiting the "
        "nodes in Quark's topological order (graph_order: as stored). info: "
        "{skipped: [sorted keys], marked: [tensors in marking order]}. Port "
        "of onnxsim/quark_marking.py skipped_nodes.";
    p.options = {
        Opt("op_types", PassOptionType::kStringList, "null",
            "op types Quark is asked to quantize (null: every op type)"),
        Opt("excluded", PassOptionType::kStringList, "[]",
            "node names / first outputs left alone"),
        OptBool("force_no_input_check", true,
                "ForceQuantizeNoInputCheck: data-movement ops go unchecked"),
        OptBool("direct_pool", false,
                "AveragePool behaves as a data-movement op (plain scheme)"),
        OptBool("graph_order", false,
                "visit the nodes in graph order instead of Quark's sort"),
        OptBool("npu_registry", true,
                "Quark's NPU QDQHardSigmoid condition applies"),
        Opt("unquantized_ops", PassOptionType::kStringList, "[]",
            "op types whose quantizer marks nothing (opset gating)"),
        Opt("constant_outputs", PassOptionType::kStringList, "null",
            "tensors written by Constant nodes (null: the model's own)"),
    };
    p.run = [](const PassArgs& a) {
      QuarkMarkingOptions o;
      o.op_types = OptList(a, "op_types");
      o.excluded = a.GetStringList("excluded");
      o.force_no_input_check = a.GetBool("force_no_input_check");
      o.direct_pool = a.GetBool("direct_pool");
      o.graph_order = a.GetBool("graph_order");
      o.npu_registry = a.GetBool("npu_registry");
      o.unquantized_ops = a.GetStringList("unquantized_ops");
      o.constant_outputs = OptList(a, "constant_outputs");
      std::vector<std::string> marked;
      const auto skipped = QuarkSkippedNodes(a.model(0), o, &marked);
      PassResult r;
      auto& info = r.info.MutableObject();
      info["skipped"] =
          StrArray(std::vector<std::string>(skipped.begin(), skipped.end()));
      info["marked"] = StrArray(marked);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "insert_boundary_quant_nodes";
    p.category = "quantization";
    p.description =
        "Quark AutoMixprecision's dual_quant_nodes post-processing: for every "
        "node, a template stage (a Q/DQ pair or BFP/MX node on one of its "
        "tensors, picked by promotion / overrides) is copied in front of "
        "every other stage of that node that differs from it, a Q/DQ copy "
        "getting a scale / zero point recomputed from the tensor's "
        "calibrated range, so a tensor crossing a precision boundary is "
        "quantized twice. The result is stably topologically sorted. info: "
        "{inserted}. Port of onnxsim/quark_boundary_qdq.py "
        "insert_boundary_quant_nodes.";
    p.options = {
        Opt("ranges", PassOptionType::kRangeMap, "null",
            "{tensor: [lo, hi]} calibrated ranges (null: Python's "
            "ranges=None); float32 values unless listed in f16_ranges"),
        Opt("f16_ranges", PassOptionType::kStringList, "[]",
            "tensors whose range is float16 (scale computed in float16)"),
        Opt("nan_ranges", PassOptionType::kStringList, "[]",
            "tensors whose range holds a NaN"),
        Opt("promoted_tensors", PassOptionType::kStringList, "[]",
            "float tensors the mixing promoted"),
        Opt("promoted_nodes", PassOptionType::kStringList, "[]",
            "the promoted nodes' names"),
        Opt("override_tensors", PassOptionType::kStringList, "[]",
            "tensors with quantization overrides of their own"),
        Opt("mixed_nodes", PassOptionType::kStringList, "[]",
            "nodes with a precision of their own"),
    };
    p.run = [](const PassArgs& a) {
      std::optional<std::unordered_map<std::string, BoundaryRange>> ranges;
      if (a.Has("ranges")) {
        ranges.emplace();
        for (const auto& kv : a.GetRangeMapF64("ranges")) {
          (*ranges)[kv.first] =
              BoundaryRange{kv.second.first, kv.second.second, false, false};
        }
        for (const auto& n : a.GetStringList("f16_ranges")) {
          auto it = ranges->find(n);
          if (it != ranges->end()) it->second.f16 = true;
        }
        for (const auto& n : a.GetStringList("nan_ranges")) {
          auto it = ranges->find(n);
          if (it != ranges->end()) it->second.nan = true;
        }
      }
      int inserted = 0;
      PassResult r;
      r.model =
          InsertBoundaryQuantNodes(a.model(0), ranges ? &*ranges : nullptr,
                                   a.GetStringList("promoted_tensors"),
                                   a.GetStringList("promoted_nodes"),
                                   a.GetStringList("override_tensors"),
                                   a.GetStringList("mixed_nodes"), &inserted);
      r.info.MutableObject()["inserted"] = json::Value::Int(inserted);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "apply_fake_quant_format";
    p.category = "quantization";
    p.description =
        "Inserts Quark-style fake-quantization nodes into a float graph: a "
        "com.amd.quark BFPQuantizeDequantize / MXQuantizeDequantize node per "
        "tensor for a block format (bfp16, mx4/6/9, mxint8, mxfp*), an "
        "ExtendedQuantizeLinear / ExtendedDequantizeLinear pair (scale 1, "
        "zero point 0 in that dtype) for float16 / bfloat16, on the tensors "
        "of Quark's active ops (or, with marking, of Quark's own marking "
        "walk), block axes refined to the reduction dimension; the result in "
        "Quark's topological order. Constant folding needs a numpy "
        "fake-quantizer and is left to the caller: with fold_weights (or "
        "activations=false) the constants to fold are listed. info: {fold: "
        "[[initializer, axis], ...]}. Port of onnxsim/quark_fakequant_graph.py "
        "apply_fake_quant_format.";
    p.options = {
        Opt("dtype", PassOptionType::kString, "",
            "a block format (bfp16 / mx4 / mx6 / mx9 / mxint8 / mxfp*) or "
            "float16 / bfloat16"),
        OptBool("activations", true, "insert nodes on activation tensors"),
        OptBool("fold_weights", false,
                "fold constants offline (listed in info.fold) instead of "
                "inserting nodes on them"),
        Opt("exclude", PassOptionType::kStringList, "[]",
            "node names / first-output names left alone"),
        Opt("const_dtype", PassOptionType::kString, "null",
            "another format for the constants (weights, biases)"),
        OptBool("quantize_all_ops", true,
                "float16 / bfloat16: also the wider op set of Quark's FP16 / "
                "BF16 presets"),
        Opt("attr_overrides", PassOptionType::kString, "null",
            "JSON object {op type: {attribute: value}} for the block nodes"),
        OptBool("marking", false, "pick the tensors with Quark's marking walk"),
        Opt("marking_op_types", PassOptionType::kStringList, "null",
            "marking: the op types Quark is asked to quantize (null: all)"),
        OptBool("force_no_input_check", true,
                "marking: ForceQuantizeNoInputCheck"),
        Opt("remove_after", PassOptionType::kStringList, "null",
            "half pairs: activation op types whose producer's output goes "
            "without a pair (null: Relu / Clip / LeakyRelu / PRelu)"),
    };
    p.run = [](const PassArgs& a) {
      FakeQuantOptions o;
      o.dtype = a.GetString("dtype");
      o.activations = a.GetBool("activations");
      o.fold_weights = a.GetBool("fold_weights");
      o.exclude = a.GetStringList("exclude");
      o.const_dtype = a.GetOptionalString("const_dtype");
      o.quantize_all_ops = a.GetBool("quantize_all_ops");
      if (a.Has("attr_overrides")) {
        o.attr_overrides_json = a.GetString("attr_overrides");
      }
      o.marking = a.GetBool("marking");
      o.marking_op_types = OptList(a, "marking_op_types");
      o.force_no_input_check = a.GetBool("force_no_input_check");
      o.remove_after = OptList(a, "remove_after");
      std::vector<std::pair<std::string, int64_t>> fold;
      PassResult r;
      r.model = ApplyFakeQuantFormat(a.model(0), o, &fold);
      std::vector<json::Value> items;
      for (const auto& [name, axis] : fold) {
        items.push_back(json::Value::Array(
            {json::Value::String(name), json::Value::Int(axis)}));
      }
      r.info.MutableObject()["fold"] = json::Value::Array(std::move(items));
      return r;
    };
    RegisterPass(std::move(p));
  }
}

}  // namespace onnxsim
