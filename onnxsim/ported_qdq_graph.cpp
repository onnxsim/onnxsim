// SPDX-License-Identifier: Apache-2.0
//
// See ported_qdq_graph.h. Comments here note where the C++ mirrors a specific
// detail of the Python original (onnxsim/qdq_full_graph.py) that output
// parity depends on -- chiefly which intermediate values numpy computes in
// float32 and which in float64.

#include "ported_qdq_graph.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "onnx/defs/schema.h"
#include "onnx/shape_inference/implementation.h"
#include "pass_registry.h"

namespace onnxsim {

namespace {

// Input slots that are not data: they stay float and are never QDQ'd.
const std::unordered_map<std::string, std::set<int>>& NonDataInputs() {
  static const std::unordered_map<std::string, std::set<int>> kMap = {
      {"Resize", {1, 2, 3}}, {"Upsample", {1}},
      {"Clip", {1, 2}},      {"Pad", {1, 2, 3}},
      {"Reshape", {1}},      {"Expand", {1}},
      {"Tile", {1}},         {"Slice", {1, 2, 3, 4}},
      {"Split", {1}},        {"Squeeze", {1}},
      {"Unsqueeze", {1}},    {"TopK", {1}},
      {"Gather", {1}},       {"GatherElements", {1}},
      {"GatherND", {1}},     {"ScatterElements", {1}},
      {"ScatterND", {1}},    {"ReduceMean", {1}},
      {"ReduceMax", {1}},    {"ReduceMin", {1}},
      {"ReduceSum", {1}},    {"ConstantOfShape", {0}},
      {"Range", {0, 1, 2}},  {"Shape", {0}},
      {"Size", {0}},         {"NonMaxSuppression", {0, 1, 2, 3, 4}},
      {"RoiAlign", {1, 2}},  {"BatchNormalization", {1, 2, 3, 4}},
      {"Dropout", {1, 2}},
  };
  return kMap;
}

bool IsNonDataInput(const std::string& op_type, int slot) {
  const auto& m = NonDataInputs();
  auto it = m.find(op_type);
  return it != m.end() && it->second.count(slot) != 0;
}

// Ops whose own output is not quantized even when they are not excluded.
const std::unordered_set<std::string> kSkipOps = {
    "QuantizeLinear", "DequantizeLinear", "Shape", "Size", "NonMaxSuppression"};

// Ops whose output values are a subset/rearrangement of their data input's
// (Resize: except cubic, which can overshoot).
const std::unordered_set<std::string> kSameScaleOps = {
    "Reshape", "Transpose",    "Flatten",      "Squeeze",  "Unsqueeze",
    "MaxPool", "Slice",        "Split",        "Gather",   "Expand",
    "Tile",    "DepthToSpace", "SpaceToDepth", "Identity", "Resize"};

// Ops whose output range is bounded to at most [-1, 1] by construction.
const std::unordered_set<std::string> kBoundedOutputOps = {
    "Sigmoid", "HardSigmoid", "Softmax", "Tanh"};

// (weight slot, bias slot; -1 = none) for ops whose constant weight is
// quantized INT8 symmetric and whose bias is INT32 at x_scale * w_scale.
const std::unordered_map<std::string, std::pair<int, int>> kWeightOps = {
    {"Conv", {1, 2}},
    {"ConvTranspose", {1, 2}},
    {"Gemm", {1, 2}},
    {"MatMul", {1, -1}},
};

struct ActDtype {
  int32_t elem_type;
  int64_t qmin;
  int64_t qmax;
};

std::optional<ActDtype> LookupActDtype(const std::string& name) {
  if (name == "uint8") return ActDtype{onnx::TensorProto::UINT8, 0, 255};
  if (name == "int8") return ActDtype{onnx::TensorProto::INT8, -128, 127};
  if (name == "uint16") return ActDtype{onnx::TensorProto::UINT16, 0, 65535};
  if (name == "int16") {
    return ActDtype{onnx::TensorProto::INT16, -32768, 32767};
  }
  return std::nullopt;
}

// Python repr() of a str, for error messages that quote names.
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

const onnx::AttributeProto* FindAttr(const onnx::NodeProto& node,
                                     const std::string& name) {
  for (const auto& a : node.attribute()) {
    if (a.name() == name) return &a;
  }
  return nullptr;
}

// numpy round (half to even) under the default FE_TONEAREST mode.
inline float RoundEven(float v) { return std::nearbyintf(v); }
inline double RoundEven(double v) { return std::nearbyint(v); }

// np.clip(v, lo, hi): NaN stays NaN.
template <typename T>
T Clip(T v, T lo, T hi) {
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

// Python's _activation_qparams: asymmetric (scale, zero_point) for [lo, hi]
// widened to contain 0, in float64 (Python floats).
std::pair<double, int64_t> ActivationQParams(double lo, double hi, int64_t qmin,
                                             int64_t qmax) {
  // min(lo, 0.0) / max(hi, 0.0) with Python's argument-order semantics
  // (a NaN first argument is returned as is).
  lo = (0.0 < lo) ? 0.0 : lo;
  hi = (0.0 > hi) ? 0.0 : hi;
  if (!(std::isfinite(lo) && std::isfinite(hi)) || hi - lo <= 0.0) {
    return {1.0, 0};
  }
  const double scale = (hi - lo) / static_cast<double>(qmax - qmin);
  const double z = Clip(RoundEven(static_cast<double>(qmin) - lo / scale),
                        static_cast<double>(qmin), static_cast<double>(qmax));
  return {scale, static_cast<int64_t>(z)};
}

int64_t NumElements(const onnx::TensorProto& t) {
  int64_t n = 1;
  for (int64_t d : t.dims()) n *= d;
  return n;
}

// numpy_helper.to_array(t).astype(np.float32) for a FLOAT tensor.
std::vector<float> ReadFloats(const onnx::TensorProto& t) {
  if (t.data_location() == onnx::TensorProto::EXTERNAL) {
    throw std::invalid_argument("initializer '" + t.name() +
                                "' stores its data externally");
  }
  const int64_t n = NumElements(t);
  std::vector<float> out(static_cast<size_t>(n));
  if (t.has_raw_data()) {
    if (t.raw_data().size() != static_cast<size_t>(n) * 4) {
      throw std::invalid_argument("initializer '" + t.name() +
                                  "' raw_data size mismatch");
    }
    if (n > 0) std::memcpy(out.data(), t.raw_data().data(), out.size() * 4);
  } else {
    if (t.float_data_size() != n) {
      throw std::invalid_argument("initializer '" + t.name() +
                                  "' float_data size mismatch");
    }
    for (int64_t i = 0; i < n; ++i) out[i] = t.float_data(static_cast<int>(i));
  }
  return out;
}

// numpy_helper.from_array: dims, data_type, name and little-endian raw_data.
template <typename T>
onnx::TensorProto MakeTensor(const std::string& name,
                             const std::vector<int64_t>& dims,
                             int32_t elem_type, const std::vector<T>& values) {
  onnx::TensorProto t;
  for (int64_t d : dims) t.add_dims(d);
  t.set_data_type(elem_type);
  t.set_name(name);
  std::string raw(values.size() * sizeof(T), '\0');
  if (!values.empty()) std::memcpy(raw.data(), values.data(), raw.size());
  t.set_raw_data(std::move(raw));
  return t;
}

// Integer codes stored at the activation dtype's width (np.astype of an
// already-clipped float array).
onnx::TensorProto MakeIntTensor(const std::string& name,
                                const std::vector<int64_t>& dims,
                                int32_t elem_type,
                                const std::vector<int64_t>& values) {
  switch (elem_type) {
    case onnx::TensorProto::UINT8:
      return MakeTensor(name, dims, elem_type,
                        std::vector<uint8_t>(values.begin(), values.end()));
    case onnx::TensorProto::INT8:
      return MakeTensor(name, dims, elem_type,
                        std::vector<int8_t>(values.begin(), values.end()));
    case onnx::TensorProto::UINT16:
      return MakeTensor(name, dims, elem_type,
                        std::vector<uint16_t>(values.begin(), values.end()));
    case onnx::TensorProto::INT16:
      return MakeTensor(name, dims, elem_type,
                        std::vector<int16_t>(values.begin(), values.end()));
    case onnx::TensorProto::INT32:
      return MakeTensor(name, dims, elem_type,
                        std::vector<int32_t>(values.begin(), values.end()));
    default:
      throw std::logic_error("unsupported integer element type");
  }
}

onnx::NodeProto MakeNode(const std::string& op_type,
                         const std::vector<std::string>& inputs,
                         const std::vector<std::string>& outputs,
                         const std::string& name) {
  onnx::NodeProto n;
  for (const auto& i : inputs) n.add_input(i);
  for (const auto& o : outputs) n.add_output(o);
  n.set_name(name);
  n.set_op_type(op_type);
  return n;
}

// Python _prepare: a shape-inferred copy with `Constant` nodes (holding a
// single `value` attribute) moved into initializers.
onnx::ModelProto Prepare(const onnx::ModelProto& model) {
  onnx::ModelProto m = model;
  auto* g = m.mutable_graph();
  google::protobuf::RepeatedPtrField<onnx::NodeProto> keep;
  for (auto& n : *g->mutable_node()) {
    if (n.op_type() == "Constant" && n.attribute_size() == 1 &&
        n.attribute(0).name() == "value") {
      if (n.output_size() == 0) {
        throw std::invalid_argument("Constant node '" + n.name() +
                                    "' has no output");
      }
      onnx::TensorProto* t = g->add_initializer();
      *t = n.attribute(0).t();
      t->set_name(n.output(0));
    } else {
      *keep.Add() = std::move(n);
    }
  }
  g->mutable_node()->Swap(&keep);
  // onnx.shape_inference.infer_shapes(m) with its defaults (no type check,
  // non-strict, no data propagation).
  onnx::shape_inference::InferShapes(m);
  return m;
}

std::unordered_map<std::string, int32_t> ElemTypes(
    const onnx::ModelProto& model) {
  const auto& g = model.graph();
  std::unordered_map<std::string, int32_t> types;
  auto add = [&](const onnx::ValueInfoProto& vi) {
    if (vi.type().has_tensor_type()) {
      types[vi.name()] = vi.type().tensor_type().elem_type();
    }
  };
  for (const auto& vi : g.input()) add(vi);
  for (const auto& vi : g.value_info()) add(vi);
  for (const auto& vi : g.output()) add(vi);
  for (const auto& t : g.initializer()) types[t.name()] = t.data_type();
  return types;
}

bool IsFloat(const std::unordered_map<std::string, int32_t>& types,
             const std::string& name) {
  auto it = types.find(name);
  return it != types.end() && it->second == onnx::TensorProto::FLOAT;
}

struct Exclusions {
  std::unordered_set<std::string> nodes;
  std::unordered_set<std::string> ops;
  bool Excluded(const onnx::NodeProto& n) const {
    return nodes.count(n.name()) != 0 || ops.count(n.op_type()) != 0 ||
           kSkipOps.count(n.op_type()) != 0;
  }
};

// Python _plan: the float activations to QDQ.
std::set<std::string> Plan(const onnx::ModelProto& model,
                           const Exclusions& ex) {
  const auto& g = model.graph();
  const auto types = ElemTypes(model);
  std::unordered_set<std::string> inits;
  for (const auto& t : g.initializer()) inits.insert(t.name());
  std::set<std::string> wants;
  for (const auto& n : g.node()) {
    if (ex.Excluded(n)) continue;
    for (int i = 0; i < n.input_size(); ++i) {
      const auto& x = n.input(i);
      if (!x.empty() && !IsNonDataInput(n.op_type(), i) &&
          inits.count(x) == 0 && IsFloat(types, x)) {
        wants.insert(x);
      }
    }
    // every float output of a quantized node gets its Q, even when only
    // excluded nodes read it: the NPU's node unit is DQ -> op -> Q
    for (const auto& o : n.output()) {
      if (!o.empty() && IsFloat(types, o)) wants.insert(o);
    }
  }
  return wants;
}

Exclusions MakeExclusions(const std::vector<std::string>& nodes,
                          const std::vector<std::string>& ops) {
  Exclusions ex;
  ex.nodes.insert(nodes.begin(), nodes.end());
  ex.ops.insert(ops.begin(), ops.end());
  return ex;
}

// Python _weight_axis: the output-channel axis of `node`'s weight, or none
// when only a per-tensor scale is well defined.
std::optional<int64_t> WeightAxis(const onnx::NodeProto& node, size_t ndim) {
  const auto& op = node.op_type();
  if (op == "Conv") return 0;
  if (op == "ConvTranspose") {
    const auto* g = FindAttr(node, "group");
    const int64_t group = g != nullptr ? g->i() : 1;
    return group == 1 ? std::optional<int64_t>(1) : std::nullopt;
  }
  if (op == "Gemm") {
    const auto* t = FindAttr(node, "transB");
    return (t != nullptr && t->i() != 0) ? 0 : 1;
  }
  if (op == "MatMul") {
    return ndim >= 2 ? std::optional<int64_t>(static_cast<int64_t>(ndim) - 1)
                     : std::nullopt;
  }
  return std::nullopt;
}

std::string ZeroSizeError() {
  return "zero-size array to reduction operation maximum which has no "
         "identity";
}

// max(|w|) with numpy's NaN propagation.
float AbsMaxPropagateNan(float acc, float v) {
  if (std::isnan(acc)) return acc;
  const float a = std::fabs(v);
  if (std::isnan(a)) return a;
  return a > acc ? a : acc;
}

}  // namespace

std::vector<std::string> BoundedOutputTensors(const onnx::ModelProto& model) {
  std::vector<std::string> out;
  for (const auto& n : model.graph().node()) {
    if (kBoundedOutputOps.count(n.op_type()) == 0) continue;
    for (const auto& o : n.output()) out.push_back(o);
  }
  return out;
}

std::vector<std::string> ListFullGraphActivations(
    const onnx::ModelProto& model,
    const std::vector<std::string>& nodes_to_exclude,
    const std::vector<std::string>& op_types_to_exclude) {
  const auto m = Prepare(model);
  const auto acts =
      Plan(m, MakeExclusions(nodes_to_exclude, op_types_to_exclude));
  return {acts.begin(), acts.end()};
}

onnx::ModelProto QuantizeFullGraph(
    const onnx::ModelProto& model, const ActivationRangeMap& ranges_in,
    bool per_channel, const std::vector<std::string>& nodes_to_exclude,
    const std::vector<std::string>& op_types_to_exclude,
    const std::string& activation_type, bool* changed) {
  const auto act = LookupActDtype(activation_type);
  if (!act) {
    throw std::invalid_argument(
        "activation_type must be one of uint8, int8, uint16, int16, got " +
        PyRepr(activation_type));
  }
  int64_t opset = 0;
  for (const auto& o : model.opset_import()) {
    if (o.domain().empty() || o.domain() == "ai.onnx") {
      opset = o.version();
      break;
    }
  }
  if (opset < 13) {
    throw std::invalid_argument(
        "full-graph QDQ needs opset >= 13 (per-axis DequantizeLinear), got " +
        std::to_string(opset));
  }
  if ((activation_type == "uint16" || activation_type == "int16") &&
      opset < 21) {
    throw std::invalid_argument(
        activation_type + " QuantizeLinear/DequantizeLinear needs opset >= 21");
  }
  const int32_t act_elem = act->elem_type;
  const int64_t qmin = act->qmin;
  const int64_t qmax = act->qmax;

  const Exclusions ex = MakeExclusions(nodes_to_exclude, op_types_to_exclude);
  onnx::ModelProto m = Prepare(model);
  auto* g = m.mutable_graph();
  const std::set<std::string> acts = Plan(m, ex);
  std::vector<std::string> missing;
  for (const auto& a : acts) {
    if (ranges_in.count(a) == 0) missing.push_back(a);
  }
  if (!missing.empty()) {
    std::string eg = "[";
    for (size_t i = 0; i < missing.size() && i < 5; ++i) {
      if (i > 0) eg += ", ";
      eg += PyRepr(missing[i]);
    }
    eg += "]";
    throw std::invalid_argument("no calibrated range for " +
                                std::to_string(missing.size()) +
                                " tensors, e.g. " + eg);
  }

  // Value-preserving ops share their input's scale/zero point, in graph
  // order (so a chain of them propagates).
  ActivationRangeMap ranges = ranges_in;
  for (const auto& n : g->node()) {
    if (kSameScaleOps.count(n.op_type()) == 0 || ex.Excluded(n)) continue;
    if (n.input_size() == 0) {
      throw std::invalid_argument("node '" + n.name() + "' (" + n.op_type() +
                                  ") has no inputs");
    }
    if (acts.count(n.input(0)) == 0) continue;
    if (n.op_type() == "Resize") {
      const auto* mode = FindAttr(n, "mode");
      if (mode != nullptr && mode->s() == "cubic") continue;
    }
    const auto src = ranges.at(n.input(0));
    for (const auto& o : n.output()) {
      if (acts.count(o) != 0) ranges[o] = src;
    }
  }

  std::unordered_map<std::string, const onnx::TensorProto*> inits;
  for (const auto& t : g->initializer()) inits[t.name()] = &t;
  const auto types = ElemTypes(m);
  std::unordered_set<std::string> graph_inputs;
  for (const auto& i : g->input()) graph_inputs.insert(i.name());
  std::vector<onnx::TensorProto> new_inits;
  std::unordered_map<std::string, double> act_scale;

  auto qdq_nodes = [&](const std::string& src, const std::string& q_name,
                       const std::string& dst,
                       std::vector<onnx::NodeProto>* out) {
    const auto& r = ranges.at(q_name);
    const auto qp = ActivationQParams(r.first, r.second, qmin, qmax);
    act_scale[q_name] = qp.first;
    const std::string s = q_name + "_scale";
    const std::string z = q_name + "_zero_point";
    new_inits.push_back(MakeTensor<float>(s, {}, onnx::TensorProto::FLOAT,
                                          {static_cast<float>(qp.first)}));
    new_inits.push_back(MakeIntTensor(z, {}, act_elem, {qp.second}));
    out->push_back(MakeNode("QuantizeLinear", {src, s, z},
                            {q_name + "_quantized"},
                            q_name + "_QuantizeLinear"));
    out->push_back(MakeNode("DequantizeLinear", {q_name + "_quantized", s, z},
                            {dst}, q_name + "_DequantizeLinear"));
  };

  // Activations: graph inputs are read through a new DQ output; a node
  // output keeps its name on the DQ, its producer writes `<name>_float`.
  std::map<std::string, std::string> input_rename;  // sorted, as Python
  for (const auto& x : acts) {
    if (graph_inputs.count(x) != 0) input_rename[x] = x + "_dequantized";
  }
  std::vector<onnx::NodeProto> out_nodes;
  for (const auto& kv : input_rename) {
    qdq_nodes(kv.first, kv.first, kv.second, &out_nodes);
  }

  // Constant DQs are cached by key: "<name>_<tag>" where the Python key is
  // (name, *tag parts) and tag joins those parts with "_".
  std::unordered_map<std::string, std::string> const_cache;
  std::vector<onnx::NodeProto> const_nodes;

  // dq_const: `scale` holds float32 values with `scale_dims`; `zp_dims` the
  // same shape for the zero point (all zeros, or one act zero point).
  auto dq_const =
      [&](const std::string& name, const std::string& tag,
          const std::vector<int64_t>& q_dims, const std::vector<int64_t>& q,
          int32_t q_elem, const std::vector<int64_t>& scale_dims,
          const std::vector<float>& scale, const std::vector<int64_t>& zp,
          std::optional<int64_t> axis) -> std::string {
    const std::string key = name + "\x1f" + tag;
    auto it = const_cache.find(key);
    if (it != const_cache.end()) return it->second;
    const std::string qn = name + "_" + tag + "_quantized";
    new_inits.push_back(MakeIntTensor(qn, q_dims, q_elem, q));
    const std::string s = qn + "_scale";
    const std::string z = qn + "_zero_point";
    new_inits.push_back(
        MakeTensor<float>(s, scale_dims, onnx::TensorProto::FLOAT, scale));
    new_inits.push_back(MakeIntTensor(z, scale_dims, q_elem, zp));
    const std::string dst = name + "_" + tag + "_dequantized";
    auto node = MakeNode("DequantizeLinear", {qn, s, z}, {dst},
                         dst + "_DequantizeLinear");
    if (axis) {
      auto* a = node.add_attribute();
      a->set_name("axis");
      a->set_type(onnx::AttributeProto::INT);
      a->set_i(*axis);
    }
    const_nodes.push_back(std::move(node));
    const_cache[key] = dst;
    return dst;
  };

  // INT8 symmetric weight; returns the DQ output and the float32 scale(s).
  auto weight = [&](const onnx::NodeProto& node, const std::string& name)
      -> std::pair<std::string, std::vector<float>> {
    const onnx::TensorProto& t = *inits.at(name);
    const std::vector<float> w = ReadFloats(t);
    const std::vector<int64_t> dims(t.dims().begin(), t.dims().end());
    const auto axis =
        per_channel ? WeightAxis(node, dims.size()) : std::optional<int64_t>();
    std::vector<int64_t> q(w.size());
    if (!axis) {
      if (w.empty()) throw std::invalid_argument(ZeroSizeError());
      float amax = 0.0f;
      for (float v : w) amax = AbsMaxPropagateNan(amax, v);
      // np.float32(max(float(absmax), 1e-12) / 127.0): float64 math.
      double d = static_cast<double>(amax);
      d = (1e-12 > d) ? 1e-12 : d;
      const float s = static_cast<float>(d / 127.0);
      for (size_t i = 0; i < w.size(); ++i) {
        q[i] = static_cast<int64_t>(Clip(RoundEven(w[i] / s), -127.0f, 127.0f));
      }
      return {dq_const(name, "w", dims, q, onnx::TensorProto::INT8, {}, {s},
                       {0}, std::nullopt),
              {s}};
    }
    if (*axis >= static_cast<int64_t>(dims.size())) {
      throw std::invalid_argument("weight '" + name +
                                  "' has no output-channel axis " +
                                  std::to_string(*axis));
    }
    const size_t ax = static_cast<size_t>(*axis);
    const int64_t channels = dims[ax];
    int64_t inner = 1;
    for (size_t i = ax + 1; i < dims.size(); ++i) inner *= dims[i];
    if (channels > 0 && w.empty()) {
      throw std::invalid_argument(ZeroSizeError());
    }
    // (np.maximum(np.abs(w).max(axis=red), 1e-12) / 127.0).astype(float32):
    // float32 throughout (the Python float scalars are weak).
    std::vector<float> s(static_cast<size_t>(channels), 0.0f);
    for (size_t i = 0; i < w.size(); ++i) {
      const size_t c =
          static_cast<size_t>((static_cast<int64_t>(i) / inner) % channels);
      s[c] = AbsMaxPropagateNan(s[c], w[i]);
    }
    const float eps = static_cast<float>(1e-12);
    for (auto& v : s) {
      if (!std::isnan(v) && v < eps) v = eps;
      v = v / 127.0f;
    }
    for (size_t i = 0; i < w.size(); ++i) {
      const size_t c =
          static_cast<size_t>((static_cast<int64_t>(i) / inner) % channels);
      q[i] =
          static_cast<int64_t>(Clip(RoundEven(w[i] / s[c]), -127.0f, 127.0f));
    }
    return {dq_const(name, "w_" + std::to_string(*axis), dims, q,
                     onnx::TensorProto::INT8, {channels}, s,
                     std::vector<int64_t>(s.size(), 0), *axis),
            s};
  };

  // INT32 bias at x_scale * w_scale; none if the shapes do not line up.
  auto bias = [&](const std::string& name, double x_scale,
                  const std::vector<float>& w_scale,
                  const std::string& consumer) -> std::optional<std::string> {
    const onnx::TensorProto& t = *inits.at(name);
    const std::vector<float> b = ReadFloats(t);
    if (t.dims_size() != 1 ||
        (w_scale.size() != 1 && w_scale.size() != b.size())) {
      return std::nullopt;
    }
    // (x_scale * w_scale.astype(float64)).astype(float32), then
    // np.maximum(s, float32(1e-30)).
    const float floor = static_cast<float>(1e-30);
    std::vector<float> s(w_scale.size());
    for (size_t i = 0; i < s.size(); ++i) {
      float v = static_cast<float>(x_scale * static_cast<double>(w_scale[i]));
      if (!std::isnan(v) && v < floor) v = floor;
      s[i] = v;
    }
    // b (float64) / s (float32 -> float64), rounded and clipped in float64.
    std::vector<int64_t> q(b.size());
    for (size_t i = 0; i < b.size(); ++i) {
      const double si = static_cast<double>(s.size() > 1 ? s[i] : s[0]);
      q[i] =
          static_cast<int64_t>(Clip(RoundEven(static_cast<double>(b[i]) / si),
                                    -2147483648.0, 2147483647.0));
    }
    const bool per_axis = s.size() > 1;
    const std::vector<int64_t> s_dims =
        per_axis ? std::vector<int64_t>{static_cast<int64_t>(s.size())}
                 : std::vector<int64_t>{};
    return dq_const(name, "b_" + consumer, {t.dims(0)}, q,
                    onnx::TensorProto::INT32, s_dims, s,
                    std::vector<int64_t>(s.size(), 0),
                    per_axis ? std::optional<int64_t>(0) : std::nullopt);
  };

  // A float constant in a data position, quantized like an activation.
  auto const_act = [&](const std::string& name) -> std::string {
    const onnx::TensorProto& t = *inits.at(name);
    const std::vector<float> c = ReadFloats(t);
    double lo = 0.0;
    double hi = 0.0;
    if (!c.empty()) {
      // np.min / np.max with NaN propagation.
      float mn = c[0];
      float mx = c[0];
      for (float v : c) {
        if (std::isnan(mn) || std::isnan(v)) {
          mn = mx = std::nanf("");
          break;
        }
        mn = std::min(mn, v);
        mx = std::max(mx, v);
      }
      lo = mn;
      hi = mx;
    }
    const auto qp = ActivationQParams(lo, hi, qmin, qmax);
    // c / scale, round, + zp and clip all in float32 (scale and zp are weak
    // Python scalars).
    const float sf = static_cast<float>(qp.first);
    const float zf = static_cast<float>(qp.second);
    std::vector<int64_t> q(c.size());
    for (size_t i = 0; i < c.size(); ++i) {
      const float v = RoundEven(c[i] / sf) + zf;
      q[i] = static_cast<int64_t>(
          Clip(v, static_cast<float>(qmin), static_cast<float>(qmax)));
    }
    const std::vector<int64_t> dims(t.dims().begin(), t.dims().end());
    return dq_const(name, "c", dims, q, act_elem, {}, {sf}, {qp.second},
                    std::nullopt);
  };

  for (const auto& node_in : g->node()) {
    onnx::NodeProto n = node_in;
    const_nodes.clear();
    const bool excluded = ex.Excluded(n);
    int wslot = -1;
    int bslot = -1;
    auto wit = kWeightOps.find(n.op_type());
    if (wit != kWeightOps.end()) {
      wslot = wit->second.first;
      bslot = wit->second.second;
    }
    std::vector<std::string> new_inputs(n.input().begin(), n.input().end());
    std::optional<std::vector<float>> w_scale;
    for (size_t i = 0; i < new_inputs.size(); ++i) {
      auto it = input_rename.find(n.input(static_cast<int>(i)));
      if (it != input_rename.end()) new_inputs[i] = it->second;
    }
    if (!excluded) {
      for (int i = 0; i < n.input_size(); ++i) {
        const std::string& x = n.input(i);
        if (x.empty() || inits.count(x) == 0 ||
            IsNonDataInput(n.op_type(), i) || !IsFloat(types, x)) {
          continue;
        }
        if (i == wslot) {
          auto r = weight(n, x);
          new_inputs[i] = r.first;
          w_scale = std::move(r.second);
        } else if (i == bslot) {
          std::optional<double> xs;
          if (acts.count(n.input(0)) != 0) {
            auto sit = act_scale.find(n.input(0));
            if (sit != act_scale.end()) xs = sit->second;
          }
          if (xs && w_scale) {
            if (n.name().empty() && n.output_size() == 0) {
              throw std::invalid_argument(n.op_type() + " node has no output");
            }
            auto b = bias(x, *xs, *w_scale,
                          n.name().empty() ? n.output(0) : n.name());
            if (b) {
              new_inputs[i] = *b;
              continue;
            }
          }
          new_inputs[i] = const_act(x);
        } else {
          new_inputs[i] = const_act(x);
        }
      }
    }
    n.clear_input();
    for (const auto& x : new_inputs) n.add_input(x);
    for (auto& cn : const_nodes) out_nodes.push_back(std::move(cn));
    const_nodes.clear();
    std::vector<onnx::NodeProto> tail;
    for (int j = 0; j < n.output_size(); ++j) {
      const std::string o = n.output(j);
      if (acts.count(o) != 0) {
        n.set_output(j, o + "_float");
        qdq_nodes(n.output(j), o, o, &tail);
      }
    }
    out_nodes.push_back(std::move(n));
    for (auto& t : tail) out_nodes.push_back(std::move(t));
  }

  g->clear_node();
  for (auto& n : out_nodes) *g->add_node() = std::move(n);
  std::unordered_set<std::string> used;
  for (const auto& n : g->node()) {
    for (const auto& x : n.input()) used.insert(x);
  }
  google::protobuf::RepeatedPtrField<onnx::TensorProto> kept;
  for (auto& t : *g->mutable_initializer()) {
    if (used.count(t.name()) != 0) *kept.Add() = std::move(t);
  }
  for (auto& t : new_inits) *kept.Add() = std::move(t);
  if (changed != nullptr) *changed = !new_inits.empty();
  g->mutable_initializer()->Swap(&kept);
  // drop inferred value_info so nothing stale lingers.
  g->clear_value_info();
  return m;
}

namespace {

json::Value NamesInfo(const std::vector<std::string>& names) {
  std::vector<json::Value> items;
  items.reserve(names.size());
  for (const auto& n : names) items.push_back(json::Value::String(n));
  return json::Value::Object({{"names", json::Value::Array(std::move(items))}});
}

const char kExcludeDocNodes[] = "node names left in float";
const char kExcludeDocOps[] = "op types left in float";

}  // namespace

void RegisterQdqGraphPasses() {
  {
    PassInfo p;
    p.name = "quantize_full_graph";
    p.category = "quantization";
    p.description =
        "Full-graph QDQ for NPUs that run whole graphs in integer (e.g. the "
        "Qualcomm HTP via ORT's QNN EP): every float activation gets a "
        "QuantizeLinear/DequantizeLinear pair from its calibrated range "
        "(value-preserving ops reuse their input's), Conv/ConvTranspose/Gemm/"
        "MatMul weights become INT8 symmetric, Conv/Gemm biases INT32 at "
        "x_scale * w_scale, other float data constants are quantized like "
        "activations. `ranges` must cover list_full_graph_activations. info: "
        "{changed}. Port of onnxsim/qdq_full_graph.py quantize_full_graph.";
    p.options = {
        Opt("ranges", PassOptionType::kRangeMap, "",
            "calibrated {tensor: [min, max]} for every activation "
            "list_full_graph_activations reports"),
        OptBool("per_channel", true,
                "per-output-channel weight scales rather than one per tensor"),
        Opt("nodes_to_exclude", PassOptionType::kStringList, "[]",
            kExcludeDocNodes),
        Opt("op_types_to_exclude", PassOptionType::kStringList, "[]",
            kExcludeDocOps),
        OptString("activation_type", "uint8",
                  "uint8, int8, uint16 or int16 (16-bit needs opset >= 21)"),
    };
    p.run = [](const PassArgs& a) {
      // Full double precision: the Python original computes the activation
      // qparams from float64 range values.
      ActivationRangeMap ranges;
      for (const auto& kv : a.GetRangeMapF64("ranges")) {
        ranges[kv.first] = kv.second;
      }
      bool changed = false;
      PassResult r;
      r.model = QuantizeFullGraph(a.model(0), ranges, a.GetBool("per_channel"),
                                  a.GetStringList("nodes_to_exclude"),
                                  a.GetStringList("op_types_to_exclude"),
                                  a.GetString("activation_type"), &changed);
      r.info.MutableObject()["changed"] = json::Value::Bool(changed);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "list_full_graph_activations";
    p.category = "analysis";
    p.returns_model = false;
    p.description =
        "The float activation tensors quantize_full_graph will QDQ (sorted) "
        "-- what to calibrate. info: {names}. Port of "
        "onnxsim/qdq_full_graph.py list_full_graph_activations.";
    p.options = {
        Opt("nodes_to_exclude", PassOptionType::kStringList, "[]",
            kExcludeDocNodes),
        Opt("op_types_to_exclude", PassOptionType::kStringList, "[]",
            kExcludeDocOps),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      r.info = NamesInfo(ListFullGraphActivations(
          a.model(0), a.GetStringList("nodes_to_exclude"),
          a.GetStringList("op_types_to_exclude")));
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "bounded_output_tensors";
    p.category = "analysis";
    p.returns_model = false;
    p.description =
        "Outputs of Sigmoid/HardSigmoid/Softmax/Tanh in graph order: ranges "
        "calibration should take by min/max, never clip. info: {names}. Port "
        "of onnxsim/qdq_full_graph.py bounded_output_tensors.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      r.info = NamesInfo(BoundedOutputTensors(a.model(0)));
      return r;
    };
    RegisterPass(std::move(p));
  }
}

}  // namespace onnxsim
