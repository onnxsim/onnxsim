// SPDX-License-Identifier: Apache-2.0
//
// See ported_qwen_drive_planning.h. Port of
// onnxsim/qwen_drive_planning_expert_reconstruct.py's graph builder
// (reconstruct_qwen_drive_planning_expert and its helpers), including the op
// helpers it reuses from gguf_reconstruct.py / qwen3_5_reconstruct.py
// (copied from ported_reconstruct.cpp, where they are file-local).
//
// Parity notes (as in ported_reconstruct.cpp). Node, value and constant names
// come from one counter that every op and every *new* constant advances
// (constants are deduplicated by shape, dtype and bytes, exactly like
// _Builder.const), so the order of every Op/Const call below mirrors the
// Python evaluation order -- nested Python calls are spelled as separate
// statements because C++ leaves argument evaluation order unspecified.
// Attributes are emitted sorted by name, as onnx.helper.make_node does.
// Build-time constants (RoPE inverse frequencies, Fourier frequencies, the
// sinusoidal time embedding, Euler step factors) are computed in float64 with
// the same operation order as numpy and rounded to float32 once; floating-
// point contraction is disabled so no FMA changes that rounding.

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include "ported_qwen_drive_planning.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "json_lite.h"
#include "pass_registry.h"
#include "ported_reconstruct.h"  // UnsupportedArchitectureError
#include "raw_data_le.h"

namespace onnxsim {

namespace {

constexpr int64_t kOpset = 17;
constexpr int64_t kIrVersion = 8;
constexpr double kPi = 3.14159265358979323846;
constexpr const char* kModelType = "qwen_drive_planning_expert";

// ---------------------------------------------------------------------------
// Config access with the Python original's semantics: `_cfg` (the config's
// value when the key is present, else the module's default), then int() /
// float().

const json::Value* Find(const json::Value& obj, const std::string& key) {
  const auto& members = obj.AsObject("config");
  auto it = members.find(key);
  return it == members.end() ? nullptr : &it->second;
}

// Python int(): truncates a float, maps a bool to 0/1.
int64_t PyInt(const json::Value& v, const std::string& what) {
  if (v.is_bool()) return v.AsBool() ? 1 : 0;
  if (!v.is_number()) {
    throw std::invalid_argument("config '" + what + "' must be a number");
  }
  try {
    return v.AsInt(what);
  } catch (const std::invalid_argument&) {
    return static_cast<int64_t>(std::trunc(v.AsDouble(what)));
  }
}

double PyFloat(const json::Value& v, const std::string& what) {
  if (v.is_bool()) return v.AsBool() ? 1.0 : 0.0;
  if (!v.is_number()) {
    throw std::invalid_argument("config '" + what + "' must be a number");
  }
  return v.AsDouble(what);
}

int64_t CfgInt(const json::Value& c, const std::string& key, int64_t def) {
  const json::Value* v = Find(c, key);
  return v == nullptr ? def : PyInt(*v, key);
}

double CfgFloat(const json::Value& c, const std::string& key, double def) {
  const json::Value* v = Find(c, key);
  return v == nullptr ? def : PyFloat(*v, key);
}

// A list of Python ints (used in range() arithmetic, so must be integral).
std::vector<int64_t> CfgIntList(const json::Value& c, const std::string& key,
                                std::vector<int64_t> def) {
  const json::Value* v = Find(c, key);
  if (v == nullptr) return def;
  std::vector<int64_t> out;
  for (const auto& e : v->AsArray(key)) {
    if (e.is_bool()) {
      out.push_back(e.AsBool() ? 1 : 0);
    } else {
      out.push_back(e.AsInt(key));
    }
  }
  return out;
}

std::vector<double> CfgFloatList(const json::Value& c, const std::string& key,
                                 std::vector<double> def) {
  const json::Value* v = Find(c, key);
  if (v == nullptr) return def;
  std::vector<double> out;
  for (const auto& e : v->AsArray(key)) out.push_back(PyFloat(e, key));
  return out;
}

int64_t FloorDiv(int64_t a, int64_t b, const std::string& what) {
  if (b == 0) {
    throw std::invalid_argument("ZeroDivisionError: " + what +
                                ": integer division or modulo by zero");
  }
  int64_t q = a / b;
  if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
  return q;
}

std::string PyStrRepr(const std::string& s) {
  const bool use_double =
      s.find('\'') != std::string::npos && s.find('"') == std::string::npos;
  const char q = use_double ? '"' : '\'';
  std::string out(1, q);
  for (char c : s) {
    if (c == '\\') {
      out += "\\\\";
    } else if (c == q) {
      out += '\\';
      out += c;
    } else if (c == '\n') {
      out += "\\n";
    } else if (c == '\r') {
      out += "\\r";
    } else if (c == '\t') {
      out += "\\t";
    } else {
      out += c;
    }
  }
  out += q;
  return out;
}

// Python repr() of a JSON value, for error messages.
std::string PyRepr(const json::Value* v) {
  if (v == nullptr) return "None";
  switch (v->type()) {
    case json::Value::Type::kNull:
      return "None";
    case json::Value::Type::kBool:
      return v->AsBool() ? "True" : "False";
    case json::Value::Type::kString:
      return PyStrRepr(v->AsString());
    case json::Value::Type::kNumber:
      try {
        return std::to_string(v->AsInt());
      } catch (const std::invalid_argument&) {
        char buf[64];
        auto res = std::to_chars(buf, buf + sizeof(buf), v->AsDouble());
        return std::string(buf, res.ptr);
      }
    default:
      return v->Dump();
  }
}

// ---------------------------------------------------------------------------
// onnx.helper equivalents.

onnx::AttributeProto AttrInt(const std::string& name, int64_t v) {
  onnx::AttributeProto a;
  a.set_name(name);
  a.set_i(v);
  a.set_type(onnx::AttributeProto::INT);
  return a;
}

onnx::AttributeProto AttrInts(const std::string& name,
                              const std::vector<int64_t>& v) {
  onnx::AttributeProto a;
  a.set_name(name);
  for (int64_t x : v) a.add_ints(x);
  a.set_type(onnx::AttributeProto::INTS);
  return a;
}

constexpr int64_t kPrefixLen = INT64_MIN;  // the symbolic "prefix_len" dim

// make_tensor_value_info.
onnx::ValueInfoProto ValueInfo(const std::string& name, int32_t elem_type,
                               const std::vector<int64_t>& dims) {
  onnx::ValueInfoProto vi;
  vi.set_name(name);
  auto* tt = vi.mutable_type()->mutable_tensor_type();
  tt->set_elem_type(elem_type);
  auto* shape = tt->mutable_shape();
  for (int64_t d : dims) {
    if (d == kPrefixLen) {
      shape->add_dim()->set_dim_param("prefix_len");
    } else {
      shape->add_dim()->set_dim_value(d);
    }
  }
  return vi;
}

// gguf_reconstruct._Builder.
class Builder {
 public:
  std::vector<onnx::NodeProto> nodes;
  std::vector<onnx::TensorProto> inits;

  std::string Name(const std::string& prefix) {
    ++counter_;
    return prefix + "." + std::to_string(counter_);
  }

  std::string Op(const std::string& op_type,
                 const std::vector<std::string>& inputs,
                 const std::string& prefix,
                 std::vector<onnx::AttributeProto> attrs = {}) {
    std::string out = Name(prefix);
    onnx::NodeProto n;
    for (const auto& i : inputs) n.add_input(i);
    n.add_output(out);
    n.set_op_type(op_type);
    std::stable_sort(
        attrs.begin(), attrs.end(),
        [](const onnx::AttributeProto& a, const onnx::AttributeProto& b) {
          return a.name() < b.name();
        });
    for (auto& a : attrs) *n.add_attribute() = std::move(a);
    nodes.push_back(std::move(n));
    return out;
  }

  // _Builder.const: deduplicated by (shape, dtype, bytes).
  std::string Const(int32_t data_type, const std::vector<int64_t>& dims,
                    std::string raw, const std::string& prefix) {
    std::string key = std::to_string(data_type) + ":";
    for (int64_t d : dims) key += std::to_string(d) + ",";
    key += ":" + raw;
    auto it = cache_.find(key);
    if (it != cache_.end()) return it->second;
    std::string name = Name(prefix);
    onnx::TensorProto t;
    for (int64_t d : dims) t.add_dims(d);
    t.set_data_type(data_type);
    t.set_name(name);
    t.set_raw_data(std::move(raw));
    inits.push_back(std::move(t));
    cache_.emplace(std::move(key), name);
    return name;
  }

  std::string ConstF(const std::vector<float>& v,
                     const std::vector<int64_t>& dims,
                     const std::string& prefix) {
    return Const(onnx::TensorProto::FLOAT, dims, EncodeLE(v), prefix);
  }
  std::string ScalarF(double v, const std::string& prefix) {
    return ConstF({static_cast<float>(v)}, {}, prefix);
  }
  std::string ConstI(const std::vector<int64_t>& v, const std::string& prefix) {
    return Const(onnx::TensorProto::INT64, {static_cast<int64_t>(v.size())},
                 EncodeLE(v), prefix);
  }
  std::string ScalarI(int64_t v, const std::string& prefix) {
    return Const(onnx::TensorProto::INT64, {},
                 EncodeLE(std::vector<int64_t>{v}), prefix);
  }
  std::string ShapeConst(const std::vector<int64_t>& dims) {
    return ConstI(dims, "shape");
  }

 private:
  int64_t counter_ = 0;
  std::unordered_map<std::string, std::string> cache_;
};

// ---------------------------------------------------------------------------
// Shared op helpers (gguf_reconstruct.py / qwen3_5_reconstruct.py).

std::string Unsqueeze(Builder& b, const std::string& x,
                      const std::vector<int64_t>& axes,
                      const std::string& prefix) {
  std::string axes_c = b.ConstI(axes, "unsqueeze_axes");
  return b.Op("Unsqueeze", {x, axes_c}, prefix);
}

std::string Squeeze(Builder& b, const std::string& x,
                    const std::vector<int64_t>& axes,
                    const std::string& prefix) {
  std::string axes_c = b.ConstI(axes, "squeeze_axes");
  return b.Op("Squeeze", {x, axes_c}, prefix);
}

std::string Linear(Builder& b, const std::string& x, const std::string& weight,
                   const std::string* bias, const std::string& prefix) {
  std::string wt =
      b.Op("Transpose", {weight}, prefix + ".wt", {AttrInts("perm", {1, 0})});
  std::string out = b.Op("MatMul", {x, wt}, prefix + ".matmul");
  if (bias != nullptr) out = b.Op("Add", {out, *bias}, prefix + ".bias");
  return out;
}

std::string RmsNorm(Builder& b, const std::string& x, const std::string& weight,
                    double eps, const std::string& prefix) {
  std::string eps_c = b.ScalarF(eps, "eps");
  std::string x2 = b.Op("Mul", {x, x}, prefix + ".sq");
  std::string mean = b.Op("ReduceMean", {x2}, prefix + ".mean",
                          {AttrInts("axes", {-1}), AttrInt("keepdims", 1)});
  std::string var_eps = b.Op("Add", {mean, eps_c}, prefix + ".var_eps");
  std::string rms = b.Op("Sqrt", {var_eps}, prefix + ".rms");
  std::string normed = b.Op("Div", {x, rms}, prefix + ".normed");
  return b.Op("Mul", {normed, weight}, prefix + ".scaled");
}

std::string SliceAxis(Builder& b, const std::string& x, int64_t axis,
                      int64_t start, int64_t end, const std::string& prefix) {
  std::string starts = b.ConstI({start}, "slice_start");
  std::string ends = b.ConstI({end}, "slice_end");
  std::string axes = b.ConstI({axis}, "slice_axis");
  return b.Op("Slice", {x, starts, ends, axes}, prefix);
}

std::string SliceLastDim(Builder& b, const std::string& x, int64_t start,
                         int64_t end, const std::string& prefix) {
  return SliceAxis(b, x, -1, start, end, prefix);
}

std::string RotateHalf(Builder& b, const std::string& x, int64_t head_dim,
                       const std::string& prefix) {
  int64_t half = FloorDiv(head_dim, 2, "head_dim");
  std::string x1 = SliceLastDim(b, x, 0, half, prefix + ".x1");
  std::string x2 = SliceLastDim(b, x, half, head_dim, prefix + ".x2");
  std::string neg_x2 = b.Op("Neg", {x2}, prefix + ".negx2");
  return b.Op("Concat", {neg_x2, x1}, prefix, {AttrInt("axis", -1)});
}

std::string Reshape(Builder& b, const std::string& x,
                    const std::vector<int64_t>& dims,
                    const std::string& prefix) {
  std::string shape = b.ShapeConst(dims);
  return b.Op("Reshape", {x, shape}, prefix);
}

std::string ExpandTo(Builder& b, const std::string& x,
                     const std::vector<int64_t>& dims,
                     const std::string& prefix) {
  std::string shape = b.ShapeConst(dims);
  return b.Op("Expand", {x, shape}, prefix);
}

std::string Transpose(Builder& b, const std::string& x,
                      const std::vector<int64_t>& perm,
                      const std::string& prefix) {
  return b.Op("Transpose", {x}, prefix, {AttrInts("perm", perm)});
}

// 1.0 / (base ** (arange(0, dim, 2, float64) / dim)), as float32.
std::vector<float> InvFreq(double base, int64_t dim) {
  std::vector<float> out;
  for (int64_t i = 0; i < dim; i += 2) {
    double e = static_cast<double>(i) / static_cast<double>(dim);
    out.push_back(static_cast<float>(1.0 / std::pow(base, e)));
  }
  return out;
}

std::string Silu(Builder& b, const std::string& x, const std::string& prefix) {
  std::string sig = b.Op("Sigmoid", {x}, prefix + ".sig");
  return b.Op("Mul", {x, sig}, prefix);
}

std::string ApplyPartialRope(Builder& b, const std::string& x,
                             const std::string& cos, const std::string& sin,
                             int64_t rotary_dim, int64_t head_dim,
                             const std::string& prefix) {
  if (rotary_dim == head_dim) {
    std::string rotated = RotateHalf(b, x, head_dim, prefix + ".rot");
    std::string a = b.Op("Mul", {x, cos}, prefix + ".a");
    std::string c = b.Op("Mul", {rotated, sin}, prefix + ".c");
    return b.Op("Add", {a, c}, prefix);
  }
  std::string x_rot = SliceLastDim(b, x, 0, rotary_dim, prefix + ".xrot");
  std::string x_pass =
      SliceLastDim(b, x, rotary_dim, head_dim, prefix + ".xpass");
  std::string rotated = RotateHalf(b, x_rot, rotary_dim, prefix + ".rot");
  std::string a = b.Op("Mul", {x_rot, cos}, prefix + ".a");
  std::string c = b.Op("Mul", {rotated, sin}, prefix + ".c");
  std::string x_embed = b.Op("Add", {a, c}, prefix + ".embed");
  return b.Op("Concat", {x_embed, x_pass}, prefix, {AttrInt("axis", -1)});
}

// qwen3_5_reconstruct._text_mrope_cos_sin (+ _mrope_selection_masks).
std::pair<std::string, std::string> TextMropeCosSin(
    Builder& b, const std::string& position_ids, int64_t rotary_dim,
    double rope_theta, const std::vector<int64_t>& mrope_section,
    const std::string& prefix) {
  const int64_t n_freq = FloorDiv(rotary_dim, 2, "rotary_dim");
  std::vector<float> inv_freq = InvFreq(rope_theta, rotary_dim);
  std::string inv_freq_c =
      b.ConstF(inv_freq, {1, 1, static_cast<int64_t>(inv_freq.size())},
               prefix + ".inv_freq");
  if (mrope_section.size() < 3) {
    throw std::invalid_argument("mrope_section must have 3 entries");
  }
  const size_t nf = static_cast<size_t>(std::max<int64_t>(n_freq, 0));
  std::vector<float> sel_h(nf, 0.0f), sel_w(nf, 0.0f), sel_t(nf);
  const int64_t h_len = std::min(mrope_section[1] * 3, n_freq);
  for (int64_t i = 1; i < h_len; i += 3) sel_h[static_cast<size_t>(i)] = 1.0f;
  const int64_t w_len = std::min(mrope_section[2] * 3, n_freq);
  for (int64_t i = 2; i < w_len; i += 3) sel_w[static_cast<size_t>(i)] = 1.0f;
  for (size_t i = 0; i < nf; ++i) sel_t[i] = 1.0f - sel_h[i] - sel_w[i];
  const std::vector<int64_t> sel_dims = {1, 1, static_cast<int64_t>(nf)};
  std::string sel_t_c = b.ConstF(sel_t, sel_dims, prefix + ".sel_t");
  std::string sel_h_c = b.ConstF(sel_h, sel_dims, prefix + ".sel_h");
  std::string sel_w_c = b.ConstF(sel_w, sel_dims, prefix + ".sel_w");

  std::vector<std::string> axis_freqs;
  for (int64_t axis = 0; axis < 3; ++axis) {
    const std::string pa = prefix + ".pos" + std::to_string(axis);
    std::string pos = SliceAxis(b, position_ids, 0, axis, axis + 1, pa);
    pos = Squeeze(b, pos, {0}, pa + ".sq");
    std::string pos_f = b.Op("Cast", {pos}, pa + ".f",
                             {AttrInt("to", onnx::TensorProto::FLOAT)});
    pos_f = Unsqueeze(b, pos_f, {-1}, pa + ".unsq");
    axis_freqs.push_back(b.Op("Mul", {pos_f, inv_freq_c},
                              prefix + ".freq" + std::to_string(axis)));
  }
  std::string freqs = b.Op("Mul", {axis_freqs[0], sel_t_c}, prefix + ".ft");
  std::string fh = b.Op("Mul", {axis_freqs[1], sel_h_c}, prefix + ".fh");
  freqs = b.Op("Add", {freqs, fh}, prefix + ".fth");
  std::string fw = b.Op("Mul", {axis_freqs[2], sel_w_c}, prefix + ".fw");
  freqs = b.Op("Add", {freqs, fw}, prefix + ".fthw");
  std::string emb =
      b.Op("Concat", {freqs, freqs}, prefix + ".emb", {AttrInt("axis", -1)});
  std::string cos = b.Op("Cos", {emb}, prefix + ".cos");
  std::string sin = b.Op("Sin", {emb}, prefix + ".sin");
  return {cos, sin};
}

// ---------------------------------------------------------------------------
// Numpy-only precomputes.

// np.logspace(0, log10(max_frequency), num=num_features, dtype=float64)
// .astype(float32), following numpy's linspace step-by-step.
std::vector<float> FourierFreqs(int64_t num, double max_frequency) {
  if (num < 0) {
    throw std::invalid_argument("fourier_num_features must be non-negative");
  }
  if (!(max_frequency > 0.0)) {
    throw std::invalid_argument(
        "fourier_max_frequency must be positive (math domain error)");
  }
  const double stop = std::log10(max_frequency);
  const double start = 0.0;
  const int64_t div = num - 1;
  const double delta = stop - start;
  std::vector<float> out;
  out.reserve(static_cast<size_t>(num));
  for (int64_t i = 0; i < num; ++i) {
    double y = static_cast<double>(i);
    if (div > 0) {
      const double step = delta / static_cast<double>(div);
      if (step == 0.0) {
        y = y / static_cast<double>(div);
        y = y * delta;
      } else {
        y = y * step;
      }
    } else {
      y = y * delta;
    }
    y = y + start;
    if (num > 1 && i == num - 1) y = stop;
    out.push_back(static_cast<float>(std::pow(10.0, y)));
  }
  return out;
}

// _sinusoidal_time_embedding_np(t, dim, scale).
std::vector<float> SinusoidalTimeEmbedding(double t, int64_t dim,
                                           double scale) {
  const int64_t half = FloorDiv(dim, 2, "time_embed_dim // 2");
  if (half - 1 == 0) {
    throw std::invalid_argument(
        "ZeroDivisionError: time_embed_dim: float division by zero");
  }
  if (half < 0 || 2 * half != dim) {
    throw std::invalid_argument(
        "time_embed_dim must be even and at least 4 (cannot reshape the time "
        "embedding to [1, time_embed_dim])");
  }
  const double decay = std::log(10000.0) / static_cast<double>(half - 1);
  std::vector<double> angles(static_cast<size_t>(half));
  for (int64_t i = 0; i < half; ++i) {
    const double freq = std::exp(static_cast<double>(i) * -decay);
    angles[static_cast<size_t>(i)] = scale * t * freq;
  }
  std::vector<float> out;
  out.reserve(static_cast<size_t>(dim));
  for (double a : angles) out.push_back(static_cast<float>(std::sin(a)));
  for (double a : angles) out.push_back(static_cast<float>(std::cos(a)));
  return out;
}

// ---------------------------------------------------------------------------
// Module-specific op helpers.

using DeclareFn = std::function<std::string(const std::string&)>;

// _mlp_block: Sequential(Linear, SiLU, Linear) at indices 0 and 2.
std::string MlpBlock(Builder& b, const std::string& x, const DeclareFn& declare,
                     const std::string& prefix) {
  std::string w0 = declare(prefix + ".0.weight");
  std::string b0 = declare(prefix + ".0.bias");
  std::string h = Linear(b, x, w0, &b0, prefix + ".l0");
  h = Silu(b, h, prefix + ".act");
  std::string w2 = declare(prefix + ".2.weight");
  std::string b2 = declare(prefix + ".2.bias");
  return Linear(b, h, w2, &b2, prefix + ".l2");
}

std::string OneHotMasked(Builder& b, const std::string& index,
                         int64_t num_classes, const std::string& prefix) {
  std::string depth_c = b.ScalarI(num_classes, prefix + ".depth");
  std::string values_c = b.ConstF({0.0f, 1.0f}, {2}, prefix + ".values");
  std::string zero_c = b.ScalarI(0, prefix + ".zero");
  std::string max_c = b.ScalarI(num_classes - 1, prefix + ".max");
  std::string num_classes_c = b.ScalarI(num_classes, prefix + ".numc");
  std::string idx_clamped =
      b.Op("Clip", {index, zero_c, max_c}, prefix + ".clip");
  std::string onehot = b.Op("OneHot", {idx_clamped, depth_c, values_c}, prefix,
                            {AttrInt("axis", -1)});
  std::string ge = b.Op("GreaterOrEqual", {index, zero_c}, prefix + ".ge");
  std::string lt = b.Op("Less", {index, num_classes_c}, prefix + ".lt");
  std::string valid = b.Op("And", {ge, lt}, prefix + ".valid");
  std::string valid_f = b.Op("Cast", {valid}, prefix + ".validf",
                             {AttrInt("to", onnx::TensorProto::FLOAT)});
  valid_f = Unsqueeze(b, valid_f, {-1}, prefix + ".validf.unsq");
  return b.Op("Mul", {onehot, valid_f}, prefix + ".masked");
}

// _wrap_heading3: wraps channel 2 into [-pi, pi) with floor-mod semantics.
std::string WrapHeading3(Builder& b, const std::string& x,
                         const std::string& prefix) {
  std::string pi_c = b.ScalarF(kPi, "pi");
  std::string twopi_c = b.ScalarF(2.0 * kPi, "twopi");
  std::string xy = SliceLastDim(b, x, 0, 2, prefix + ".xy");
  std::string h = SliceLastDim(b, x, 2, 3, prefix + ".h");
  std::string h_shift = b.Op("Add", {h, pi_c}, prefix + ".hshift");
  std::string qdiv = b.Op("Div", {h_shift, twopi_c}, prefix + ".qdiv");
  std::string q = b.Op("Floor", {qdiv}, prefix + ".qfloor");
  std::string qmul = b.Op("Mul", {q, twopi_c}, prefix + ".qmul");
  std::string h_mod = b.Op("Sub", {h_shift, qmul}, prefix + ".hmod");
  std::string h_wrapped = b.Op("Sub", {h_mod, pi_c}, prefix + ".hwrapped");
  return b.Op("Concat", {xy, h_wrapped}, prefix, {AttrInt("axis", -1)});
}

std::string NormalizeTrajectory(Builder& b, const std::string& x,
                                const std::string& scale_c,
                                const std::string& prefix) {
  std::string wrapped = WrapHeading3(b, x, prefix + ".wrap");
  return b.Op("Div", {wrapped, scale_c}, prefix);
}

std::string DenormalizeTrajectory(Builder& b, const std::string& x,
                                  const std::string& scale_c,
                                  const std::string& prefix) {
  std::string scaled = b.Op("Mul", {x, scale_c}, prefix + ".scaled");
  return WrapHeading3(b, scaled, prefix);
}

std::string NormalizeHistory(Builder& b, const std::string& history,
                             const std::string& scale_c,
                             int64_t num_history_points,
                             const std::string& prefix) {
  std::string origin = SliceAxis(b, history, 1, 0, 1, prefix + ".origin");
  std::string shifted = b.Op("Sub", {history, origin}, prefix + ".shifted");
  std::string wrapped = WrapHeading3(b, shifted, prefix + ".wrap1");
  std::string dropped =
      SliceAxis(b, wrapped, 1, 1, num_history_points, prefix + ".dropped");
  return NormalizeTrajectory(b, dropped, scale_c, prefix);
}

std::string ExpandBatch(Builder& b, const std::string& x, int64_t batch,
                        const std::string& prefix) {
  std::string shape_full = b.Op("Shape", {x}, prefix + ".shape");
  std::string rest = SliceAxis(b, shape_full, 0, 1, 4, prefix + ".rest");
  std::string batch_c = b.ConstI({batch}, prefix + ".batch_c");
  std::string target =
      b.Op("Concat", {batch_c, rest}, prefix + ".target", {AttrInt("axis", 0)});
  return b.Op("Expand", {x, target}, prefix);
}

std::string FourierEncoder(Builder& b, const std::string& waypoints,
                           const std::string& freqs_c, const DeclareFn& declare,
                           const std::string& prefix, int64_t point_dim,
                           int64_t num_features, int64_t batch,
                           int64_t length) {
  std::string two_pi_c = b.ScalarF(2.0 * kPi, prefix + ".two_pi");
  std::string wp_unsq = Unsqueeze(b, waypoints, {-1}, prefix + ".wp_unsq");
  std::string angles = b.Op("Mul", {wp_unsq, freqs_c}, prefix + ".angles_raw");
  angles = b.Op("Mul", {angles, two_pi_c}, prefix + ".angles");
  std::string sin_a = b.Op("Sin", {angles}, prefix + ".sin");
  std::string cos_a = b.Op("Cos", {angles}, prefix + ".cos");
  std::string feats =
      b.Op("Concat", {sin_a, cos_a}, prefix + ".feats", {AttrInt("axis", -1)});
  std::string feats_flat =
      Reshape(b, feats, {batch, length, point_dim * num_features * 2},
              prefix + ".flat");
  return MlpBlock(b, feats_flat, declare, prefix + ".net");
}

struct SplitQkv {
  std::string query, gate, key, value;
};

SplitQkv SplitQkvOp(Builder& b, const std::string& fused, int64_t batch,
                    int64_t length, int64_t num_kv_heads, int64_t n_rep,
                    int64_t head_dim, const std::string& prefix) {
  const int64_t per_group_width = (n_rep * 2 + 2) * head_dim;
  std::string fused_r = Reshape(
      b, fused, {batch, length, num_kv_heads, per_group_width}, prefix + ".r");
  std::string gated_query =
      SliceLastDim(b, fused_r, 0, n_rep * 2 * head_dim, prefix + ".gq");
  std::string key =
      SliceLastDim(b, fused_r, n_rep * 2 * head_dim,
                   n_rep * 2 * head_dim + head_dim, prefix + ".k");
  std::string value = SliceLastDim(b, fused_r, n_rep * 2 * head_dim + head_dim,
                                   per_group_width, prefix + ".v");
  std::string query =
      SliceLastDim(b, gated_query, 0, n_rep * head_dim, prefix + ".q");
  std::string gate = SliceLastDim(b, gated_query, n_rep * head_dim,
                                  n_rep * 2 * head_dim, prefix + ".gate");
  const int64_t num_heads = num_kv_heads * n_rep;
  std::string query_r =
      Reshape(b, query, {batch, length, num_heads, head_dim}, prefix + ".q_r");
  std::string gate_r = Reshape(b, gate, {batch, length, num_heads, head_dim},
                               prefix + ".gate_r");
  return {query_r, gate_r, key, value};
}

struct LayerDims {
  int64_t rotary_dim, hidden, num_heads, num_kv_heads, head_dim, intermediate;
  double eps;
  int64_t batch, length;
};

std::string PlanningExpertLayer(Builder& b, const std::string& hidden_states,
                                const std::string& scene_key_t,
                                const std::string& scene_value_t,
                                const std::string& cos, const std::string& sin,
                                const std::string& condition,
                                const DeclareFn& declare, const std::string& p,
                                const LayerDims& d) {
  const int64_t n_rep = FloorDiv(d.num_heads, d.num_kv_heads,
                                 "num_attention_heads // num_key_value_heads");
  const int64_t hidden = d.hidden;
  const int64_t head_dim = d.head_dim;
  const int64_t batch = d.batch;
  const int64_t length = d.length;
  std::string one_c = b.ScalarF(1.0, "one");

  std::string act = Silu(b, condition, p + ".adaln.act");
  std::string mod_w = declare(p + ".adaln_modulation.1.weight");
  std::string mod_b = declare(p + ".adaln_modulation.1.bias");
  std::string mod = Linear(b, act, mod_w, &mod_b, p + ".adaln_modulation");
  std::vector<std::string> mod_parts;
  for (int64_t i = 0; i < 6; ++i) {
    const std::string pm = p + ".mod" + std::to_string(i);
    std::string part = SliceLastDim(b, mod, i * hidden, (i + 1) * hidden, pm);
    mod_parts.push_back(Unsqueeze(b, part, {1}, pm + ".unsq"));
  }
  const std::string& shift_attn = mod_parts[0];
  const std::string& scale_attn = mod_parts[1];
  const std::string& gate_attn = mod_parts[2];
  const std::string& shift_ffn = mod_parts[3];
  const std::string& scale_ffn = mod_parts[4];
  const std::string& gate_ffn = mod_parts[5];

  const std::string residual = hidden_states;
  std::string ln1_w = declare(p + ".input_layernorm.weight");
  std::string normed = RmsNorm(b, hidden_states, ln1_w, d.eps, p + ".ln1");
  std::string sa1 = b.Op("Add", {one_c, scale_attn}, p + ".scale_attn1");
  std::string x_scaled = b.Op("Mul", {normed, sa1}, p + ".x_scaled");
  std::string x = b.Op("Add", {x_scaled, shift_attn}, p + ".x");

  std::string qkv_w = declare(p + ".qkv_proj.weight");
  std::string fused = Linear(b, x, qkv_w, nullptr, p + ".qkv");
  SplitQkv s = SplitQkvOp(b, fused, batch, length, d.num_kv_heads, n_rep,
                          head_dim, p + ".split");

  std::string qn_w = declare(p + ".q_norm.weight");
  std::string query = RmsNorm(b, s.query, qn_w, d.eps, p + ".qnorm");
  std::string kn_w = declare(p + ".k_norm.weight");
  std::string key = RmsNorm(b, s.key, kn_w, d.eps, p + ".knorm");
  query = ApplyPartialRope(b, query, cos, sin, d.rotary_dim, head_dim,
                           p + ".q_rope");
  key =
      ApplyPartialRope(b, key, cos, sin, d.rotary_dim, head_dim, p + ".k_rope");

  std::string query_t = Transpose(b, query, {0, 2, 1, 3}, p + ".q_t");
  std::string key_t = Transpose(b, key, {0, 2, 1, 3}, p + ".k_t");
  std::string value_t = Transpose(b, s.value, {0, 2, 1, 3}, p + ".v_t");

  std::string key_cat =
      b.Op("Concat", {scene_key_t, key_t}, p + ".k_cat", {AttrInt("axis", 2)});
  std::string value_cat = b.Op("Concat", {scene_value_t, value_t}, p + ".v_cat",
                               {AttrInt("axis", 2)});

  std::string q5 = Reshape(
      b, query_t, {batch, d.num_kv_heads, n_rep, length, head_dim}, p + ".q5");
  std::string k5 = Unsqueeze(b, key_cat, {2}, p + ".k5");
  std::string v5 = Unsqueeze(b, value_cat, {2}, p + ".v5");
  std::string k5t = Transpose(b, k5, {0, 1, 2, 4, 3}, p + ".k5t");
  std::string inv_sqrt_d =
      b.ScalarF(1.0 / std::sqrt(static_cast<double>(head_dim)), "inv_sqrt_d");
  std::string scores_raw = b.Op("MatMul", {q5, k5t}, p + ".scores");
  std::string scores =
      b.Op("Mul", {scores_raw, inv_sqrt_d}, p + ".scores_scaled");
  std::string attn =
      b.Op("Softmax", {scores}, p + ".softmax", {AttrInt("axis", -1)});
  std::string out5 = b.Op("MatMul", {attn, v5}, p + ".out5");
  std::string out =
      Reshape(b, out5, {batch, d.num_heads, length, head_dim}, p + ".out_r");
  out = Transpose(b, out, {0, 2, 1, 3}, p + ".out_t");
  std::string out_flat =
      Reshape(b, out, {batch, length, d.num_heads * head_dim}, p + ".out_flat");

  std::string gate_flat = Reshape(
      b, s.gate, {batch, length, d.num_heads * head_dim}, p + ".gate_flat");
  std::string gate_sig = b.Op("Sigmoid", {gate_flat}, p + ".gate_sig");
  std::string gated = b.Op("Mul", {out_flat, gate_sig}, p + ".gated");
  std::string o_w = declare(p + ".o_proj.weight");
  std::string o = Linear(b, gated, o_w, nullptr, p + ".o_proj");
  std::string ga1 = b.Op("Add", {one_c, gate_attn}, p + ".gate_attn1");
  std::string o_gated = b.Op("Mul", {ga1, o}, p + ".o_gated");
  std::string h1 = b.Op("Add", {residual, o_gated}, p + ".h1");

  const std::string residual2 = h1;
  std::string ln2_w = declare(p + ".post_attention_layernorm.weight");
  std::string normed2 = RmsNorm(b, h1, ln2_w, d.eps, p + ".ln2");
  std::string sf1 = b.Op("Add", {one_c, scale_ffn}, p + ".scale_ffn1");
  std::string x2_scaled = b.Op("Mul", {normed2, sf1}, p + ".x2_scaled");
  std::string x2 = b.Op("Add", {x2_scaled, shift_ffn}, p + ".x2");
  std::string gu_w = declare(p + ".gate_up_proj.weight");
  std::string gate_up = Linear(b, x2, gu_w, nullptr, p + ".gate_up");
  std::string swiglu_gate =
      SliceLastDim(b, gate_up, 0, d.intermediate, p + ".sw_gate");
  std::string swiglu_up = SliceLastDim(b, gate_up, d.intermediate,
                                       2 * d.intermediate, p + ".sw_up");
  std::string sw_act = Silu(b, swiglu_gate, p + ".sw_act");
  std::string ffn = b.Op("Mul", {sw_act, swiglu_up}, p + ".ffn_mul");
  std::string down_w = declare(p + ".down_proj.weight");
  std::string down = Linear(b, ffn, down_w, nullptr, p + ".down");
  std::string gf1 = b.Op("Add", {one_c, gate_ffn}, p + ".gate_ffn1");
  std::string down_gated = b.Op("Mul", {gf1, down}, p + ".down_gated");
  return b.Op("Add", {residual2, down_gated}, p + ".h2");
}

}  // namespace

// ---------------------------------------------------------------------------
// qwen_drive_planning_expert_reconstruct.reconstruct_qwen_drive_planning_expert

onnx::ModelProto ReconstructQwenDrivePlanningExpert(
    const std::string& config_json, const onnx::ModelProto& weights,
    int64_t num_samples, std::optional<int64_t> num_steps,
    std::vector<std::string>* declared) {
  const json::Value config = json::Parse(config_json);
  if (!config.is_object()) {
    throw std::invalid_argument("config must be a JSON object");
  }
  {
    const json::Value* mt = Find(config, "model_type");
    if (mt == nullptr || !mt->is_string() || mt->AsString() != kModelType) {
      throw UnsupportedArchitectureError("model_type=" + PyRepr(mt) +
                                         ", expected " + PyStrRepr(kModelType));
    }
  }

  Builder b;
  std::unordered_map<std::string, const onnx::TensorProto*> entries;
  for (const auto& t : weights.graph().initializer()) {
    entries.emplace(t.name(), &t);
  }
  std::unordered_map<std::string, std::string> declared_map;
  // Memoized: every conditioning encoder and transformer layer is invoked
  // once per Euler step, so each checkpoint tensor becomes one initializer.
  const DeclareFn declare = [&](const std::string& name) -> std::string {
    auto cached = declared_map.find(name);
    if (cached != declared_map.end()) return cached->second;
    std::string resolved = name;
    auto it = entries.find(resolved);
    if (it == entries.end()) {
      resolved = "planning_expert." + name;
      it = entries.find(resolved);
    }
    if (it == entries.end()) {
      throw UnsupportedArchitectureError(
          "checkpoint is missing required tensor " + PyStrRepr(name) +
          " (also tried " + PyStrRepr(resolved) + ")");
    }
    const onnx::TensorProto& t = *it->second;
    if (t.data_type() == onnx::TensorProto::UNDEFINED) {
      throw UnsupportedArchitectureError(
          "tensor " + PyStrRepr(resolved) + " has safetensors dtype " +
          PyStrRepr(t.doc_string()) +
          ", which this reconstructor cannot decode (supported: "
          "F64/F32/F16/BF16/I64/I32/I16/I8/U8/BOOL)");
    }
    b.inits.push_back(t);
    if (declared != nullptr) declared->push_back(resolved);
    std::string result = resolved;
    if (t.data_type() != onnx::TensorProto::FLOAT) {
      result = b.Op("Cast", {resolved}, resolved + ".f32",
                    {AttrInt("to", onnx::TensorProto::FLOAT)});
    }
    declared_map.emplace(name, result);
    return result;
  };

  const int64_t hidden = CfgInt(config, "hidden_size", 1024);
  const int64_t intermediate = CfgInt(config, "intermediate_size", 3584);
  const int64_t num_hidden_layers = CfgInt(config, "num_hidden_layers", 32);
  const int64_t num_heads = CfgInt(config, "num_attention_heads", 16);
  const int64_t num_kv_heads = CfgInt(config, "num_key_value_heads", 4);
  const int64_t head_dim = CfgInt(config, "head_dim", 256);
  const int64_t layers_per_kv = CfgInt(config, "layers_per_kv", 4);
  const double eps = CfgFloat(config, "rms_norm_eps", 1e-5);
  const int64_t time_embed_dim = CfgInt(config, "time_embed_dim", 128);
  const double time_embed_scale = CfgFloat(config, "time_embed_scale", 1000.0);
  const int64_t fourier_num_features =
      CfgInt(config, "fourier_num_features", 16);
  const double fourier_max_frequency =
      CfgFloat(config, "fourier_max_frequency", 16.0);
  const int64_t nav_classes = CfgInt(config, "nav_command_classes", 3);
  const int64_t ego_dim = CfgInt(config, "ego_status_dim", 8);
  const int64_t dyn_dim = CfgInt(config, "history_dynamics_dim", 2);
  const double rope_theta = CfgFloat(config, "rope_theta", 1.0e7);
  const double partial_rotary_factor =
      CfgFloat(config, "partial_rotary_factor", 0.25);
  const std::vector<int64_t> mrope_section =
      CfgIntList(config, "mrope_section", {11, 11, 10});
  const int64_t num_future_points = CfgInt(config, "num_future_points", 50);
  const int64_t num_history_points = CfgInt(config, "num_history_points", 16);
  const int64_t point_dim = CfgInt(config, "trajectory_point_dim", 3);
  const std::vector<double> trajectory_scale =
      CfgFloatList(config, "trajectory_scale", {165.0, 25.0, 1.5703125});
  const int64_t num_inference_steps =
      num_steps.has_value() ? *num_steps
                            : CfgInt(config, "num_inference_steps", 10);
  const double noise_init_std = CfgFloat(config, "noise_init_std", 1.0);
  const double min_one_minus_t = CfgFloat(config, "min_one_minus_t", 0.1);

  const int64_t rotary_dim = static_cast<int64_t>(
      std::trunc(static_cast<double>(head_dim) * partial_rotary_factor));
  const int64_t num_kv_sources = FloorDiv(num_hidden_layers, layers_per_kv,
                                          "num_hidden_layers // layers_per_kv");
  const int64_t batch = num_samples;
  const int64_t length = num_future_points;

  std::vector<std::string> scene_key_names, scene_value_names;
  for (int64_t j = 0; j < num_kv_sources; ++j) {
    scene_key_names.push_back("scene_key_" + std::to_string(j));
    scene_value_names.push_back("scene_value_" + std::to_string(j));
  }
  const std::string position_anchor_in = "position_anchor";
  const std::string history_in = "history";
  const std::string history_velocity_in = "history_velocity";
  const std::string history_acceleration_in = "history_acceleration";
  const std::string nav_command_in = "nav_command";
  const std::string ego_status_in = "ego_status";
  const std::string noise_in = "noise";

  std::vector<onnx::ValueInfoProto> graph_inputs;
  for (int64_t j = 0; j < num_kv_sources; ++j) {
    for (const auto* name : {&scene_key_names[static_cast<size_t>(j)],
                             &scene_value_names[static_cast<size_t>(j)]}) {
      graph_inputs.push_back(
          ValueInfo(*name, onnx::TensorProto::FLOAT,
                    {1, kPrefixLen, num_kv_heads, head_dim}));
    }
  }
  graph_inputs.push_back(
      ValueInfo(position_anchor_in, onnx::TensorProto::INT64, {3, 1}));
  graph_inputs.push_back(ValueInfo(history_in, onnx::TensorProto::FLOAT,
                                   {1, num_history_points, point_dim}));
  graph_inputs.push_back(ValueInfo(history_velocity_in,
                                   onnx::TensorProto::FLOAT,
                                   {1, num_history_points, dyn_dim}));
  graph_inputs.push_back(ValueInfo(history_acceleration_in,
                                   onnx::TensorProto::FLOAT,
                                   {1, num_history_points, dyn_dim}));
  graph_inputs.push_back(
      ValueInfo(nav_command_in, onnx::TensorProto::INT64, {1}));
  graph_inputs.push_back(
      ValueInfo(ego_status_in, onnx::TensorProto::FLOAT, {1, ego_dim}));
  graph_inputs.push_back(
      ValueInfo(noise_in, onnx::TensorProto::FLOAT,
                {num_samples, num_future_points, point_dim}));

  // --- VLM cache: expand to `batch` and transpose to [B, G, P, D], once ---
  std::vector<std::pair<std::string, std::string>> scene_kv_t;
  for (int64_t j = 0; j < num_kv_sources; ++j) {
    const std::string pj = "scene_kv" + std::to_string(j);
    std::string k_exp = ExpandBatch(b, scene_key_names[static_cast<size_t>(j)],
                                    batch, pj + ".k_exp");
    std::string v_exp = ExpandBatch(
        b, scene_value_names[static_cast<size_t>(j)], batch, pj + ".v_exp");
    std::string k_t = Transpose(b, k_exp, {0, 2, 1, 3}, pj + ".k_t");
    std::string v_t = Transpose(b, v_exp, {0, 2, 1, 3}, pj + ".v_t");
    scene_kv_t.emplace_back(k_t, v_t);
  }

  // --- trajectory (de)normalization ---
  if (point_dim < 0 ||
      static_cast<int64_t>(trajectory_scale.size()) != point_dim) {
    throw std::invalid_argument(
        "trajectory_scale must have trajectory_point_dim entries");
  }
  std::vector<float> scale_f;
  for (double s : trajectory_scale) scale_f.push_back(static_cast<float>(s));
  const std::string scale_c =
      b.ConstF(scale_f, {1, 1, point_dim}, "traj_scale");
  const std::string normalized_history =
      NormalizeHistory(b, history_in, scale_c, num_history_points, "norm_hist");

  // --- conditioning fixed for the whole sample() call ---
  const std::string nav_onehot =
      OneHotMasked(b, nav_command_in, nav_classes, "nav_onehot");
  const std::string hist_flat =
      Reshape(b, normalized_history, {1, (num_history_points - 1) * point_dim},
              "hist_flat");
  const std::string hist_nav_cat = b.Op("Concat", {hist_flat, nav_onehot},
                                        "hist_nav_cat", {AttrInt("axis", -1)});
  const std::string pose_q =
      MlpBlock(b, hist_nav_cat, declare, "history_encoder");
  const std::string vel_flat = Reshape(
      b, history_velocity_in, {1, num_history_points * dyn_dim}, "vel_flat");
  const std::string vel_q =
      MlpBlock(b, vel_flat, declare, "history_velocity_encoder");
  const std::string acc_flat =
      Reshape(b, history_acceleration_in, {1, num_history_points * dyn_dim},
              "acc_flat");
  const std::string acc_q =
      MlpBlock(b, acc_flat, declare, "history_acceleration_encoder");
  const std::string nav_out = MlpBlock(b, nav_onehot, declare, "nav_mlp");
  const std::string ego_out = MlpBlock(b, ego_status_in, declare, "ego_mlp");
  const std::string fixed_condition =
      b.Op("Add", {nav_out, ego_out}, "fixed_condition");

  const std::string waypoint_embed_w = declare("waypoint_embed.weight");
  const std::string waypoint_embed_unsq =
      Unsqueeze(b, waypoint_embed_w, {0}, "waypoint_embed_unsq");
  const std::string waypoint_embed_exp = ExpandTo(
      b, waypoint_embed_unsq, {batch, length, hidden}, "waypoint_embed_exp");

  // --- waypoint rotary embedding, computed once ---
  std::vector<int64_t> steps;
  for (int64_t i = 1; i <= length; ++i) steps.push_back(i);
  const std::string steps_c = b.ConstI(steps, "wp_steps");
  const std::string anchor_unsq =
      Unsqueeze(b, position_anchor_in, {-1}, "anchor_unsq");
  const std::string positions =
      b.Op("Add", {anchor_unsq, steps_c}, "positions");
  auto cs = TextMropeCosSin(b, positions, rotary_dim, rope_theta, mrope_section,
                            "wp_rope");
  const std::string cos = Unsqueeze(b, cs.first, {2}, "wp_rope.cos.unsq");
  const std::string sin = Unsqueeze(b, cs.second, {2}, "wp_rope.sin.unsq");

  const std::string freqs_c =
      b.ConstF(FourierFreqs(fourier_num_features, fourier_max_frequency),
               {fourier_num_features}, "fourier_freqs");

  const std::string noise_scale_c = b.ScalarF(noise_init_std, "noise_scale");
  std::string waypoints =
      b.Op("Mul", {noise_in, noise_scale_c}, "waypoints_init");

  if (num_inference_steps == 0) {
    throw std::invalid_argument(
        "ZeroDivisionError: num_steps: float division by zero");
  }
  const double step_size = 1.0 / static_cast<double>(num_inference_steps);
  const LayerDims dims{rotary_dim,   hidden, num_heads, num_kv_heads, head_dim,
                       intermediate, eps,    batch,     length};
  for (int64_t step = 0; step < num_inference_steps; ++step) {
    const std::string ss = std::to_string(step);
    const double t = static_cast<double>(step) * step_size;
    const std::string time_const =
        b.ConstF(SinusoidalTimeEmbedding(t, time_embed_dim, time_embed_scale),
                 {1, time_embed_dim}, "time_embed_" + ss);
    const std::string time_condition =
        MlpBlock(b, time_const, declare, "time_mlp");
    const std::string condition =
        b.Op("Add", {time_condition, fixed_condition}, "condition_" + ss);

    const std::string tp_w = declare("trajectory_proj.weight");
    const std::string tp_b = declare("trajectory_proj.bias");
    const std::string traj_proj =
        Linear(b, waypoints, tp_w, &tp_b, "traj_proj_" + ss);
    const std::string fourier =
        FourierEncoder(b, waypoints, freqs_c, declare, "fourier_encoder",
                       point_dim, fourier_num_features, batch, length);
    const std::vector<int64_t> blh = {batch, length, hidden};
    const std::string time_exp =
        ExpandTo(b, time_condition, blh, "time_exp_" + ss);
    const std::string pose_exp = ExpandTo(b, pose_q, blh, "pose_exp_" + ss);
    const std::string vel_exp = ExpandTo(b, vel_q, blh, "vel_exp_" + ss);
    const std::string acc_exp = ExpandTo(b, acc_q, blh, "acc_exp_" + ss);
    const std::string fused =
        b.Op("Concat",
             {traj_proj, fourier, time_exp, pose_exp, waypoint_embed_exp,
              vel_exp, acc_exp},
             "query_fusion_in_" + ss, {AttrInt("axis", -1)});
    std::string hidden_states = MlpBlock(b, fused, declare, "query_fusion");

    for (int64_t layer_idx = 0; layer_idx < num_hidden_layers; ++layer_idx) {
      const int64_t kv_idx =
          FloorDiv(layer_idx, layers_per_kv, "layer_idx // layers_per_kv");
      if (kv_idx < 0 || kv_idx >= num_kv_sources) {
        throw std::invalid_argument(
            "IndexError: layer_idx // layers_per_kv is out of range of the "
            "scene KV sources");
      }
      const auto& kv = scene_kv_t[static_cast<size_t>(kv_idx)];
      hidden_states = PlanningExpertLayer(
          b, hidden_states, kv.first, kv.second, cos, sin, condition, declare,
          "layers." + std::to_string(layer_idx), dims);
    }

    const std::string fl_w = declare("final_layernorm.weight");
    const std::string normed =
        RmsNorm(b, hidden_states, fl_w, eps, "final_ln_" + ss);
    const std::string op_w = declare("out_proj.weight");
    const std::string op_b = declare("out_proj.bias");
    const std::string endpoint =
        Linear(b, normed, op_w, &op_b, "out_proj_" + ss);

    const double one_minus_t = 1.0 - t;
    const double remaining =
        (min_one_minus_t > one_minus_t) ? min_one_minus_t : one_minus_t;
    const std::string alpha_c = b.ScalarF(step_size / remaining, "alpha_" + ss);
    const std::string diff = b.Op("Sub", {endpoint, waypoints}, "diff_" + ss);
    const std::string scaled = b.Op("Mul", {diff, alpha_c}, "scaled_" + ss);
    waypoints = b.Op("Add", {waypoints, scaled}, "waypoints_" + ss);
  }

  const std::string trajectories =
      DenormalizeTrajectory(b, waypoints, scale_c, "trajectories");

  onnx::ModelProto model;
  model.set_ir_version(kIrVersion);
  auto* g = model.mutable_graph();
  for (auto& n : b.nodes) *g->add_node() = std::move(n);
  g->set_name(kModelType);
  for (auto& t : b.inits) *g->add_initializer() = std::move(t);
  for (auto& i : graph_inputs) *g->add_input() = std::move(i);
  *g->add_output() = ValueInfo(trajectories, onnx::TensorProto::FLOAT,
                               {num_samples, num_future_points, point_dim});
  auto* op = model.add_opset_import();
  op->set_domain("");
  op->set_version(kOpset);
  return model;
}

// ---------------------------------------------------------------------------
// Registration

void RegisterQwenDrivePlanningPasses() {
  PassInfo p;
  p.name = "reconstruct_qwen_drive_planning_expert";
  p.category = "reconstruct";
  p.model_inputs = {"weights"};
  p.description =
      "Builds Qwen-Drive-1.0's planning expert (the flow-matching diffusion "
      "transformer that turns the VLM's attention cache into a driving "
      "trajectory) as one ONNX graph with num_steps unrolled Euler steps, "
      "from the checkpoint's config.json (option `config`, JSON text, "
      "model_type qwen_drive_planning_expert). Inputs scene_key_i / "
      "scene_value_i (the VLM cache, dynamic prefix_len), position_anchor, "
      "history, history_velocity, history_acceleration, nav_command, "
      "ego_status and standard-normal noise[num_samples, num_future_points, "
      "trajectory_point_dim]; output the denormalized trajectories; opset "
      "17. The checkpoint's tensors are the initializers of the `weights` "
      "model, looked up by name and then as planning_expert.<name>; the "
      "declared ones are copied into the built graph once, in first-use "
      "order (FLOAT used directly, any other dtype through a Cast to FLOAT). "
      "info: {weights: [declared weight names, in order]}. Port of "
      "onnxsim/qwen_drive_planning_expert_reconstruct.py "
      "reconstruct_qwen_drive_planning_expert.";
  p.options = {
      Opt("config", PassOptionType::kString, "",
          "the checkpoint's config.json, as JSON text"),
      OptInt("num_samples", 1,
             "static number of independently-noised trajectory samples"),
      Opt("num_steps", PassOptionType::kInt, "null",
          "static Euler step count (default: the config's "
          "num_inference_steps)"),
  };
  p.run = [](const PassArgs& a) {
    std::vector<std::string> declared;
    auto m = ReconstructQwenDrivePlanningExpert(
        a.GetString("config"), a.model(0), a.GetInt("num_samples"),
        a.GetOptionalInt("num_steps"), &declared);
    PassResult r;
    r.model = std::move(m);
    std::vector<json::Value> names;
    names.reserve(declared.size());
    for (const auto& n : declared) names.push_back(json::Value::String(n));
    r.info.MutableObject()["weights"] = json::Value::Array(std::move(names));
    return r;
  };
  RegisterPass(std::move(p));
}

}  // namespace onnxsim
