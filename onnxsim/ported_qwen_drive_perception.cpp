// SPDX-License-Identifier: Apache-2.0
//
// See ported_qwen_drive_perception.h. Port of
// onnxsim/qwen_drive_perception_reconstruct.py.
//
// Parity notes. Node, value and constant names come from one counter that
// every op and every *new* constant advances (constants are deduplicated by
// shape, dtype and bytes, exactly like gguf_reconstruct._Builder.const), so
// the order of every Op/Const call below mirrors the Python evaluation order
// -- nested Python calls are spelled as separate statements because C++
// leaves argument evaluation order unspecified. Attributes are emitted sorted
// by name, as onnx.helper.make_node does. The build-time geometry is
// computed in float64 with numpy's operation order: np.arange's
// `start + i * ((start + step) - start)` fill, np.linspace's
// `i * (delta / div) + start` with the exact endpoint, and np.einsum's
// four-term contraction summed as (t0 + t2) + (t1 + t3) (its two-lane SIMD
// reduction); floating-point contraction is disabled so no FMA changes the
// rounding.

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include "ported_qwen_drive_perception.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "json_lite.h"
#include "pass_registry.h"
#include "raw_data_le.h"

namespace onnxsim {

namespace {

constexpr int64_t kOpset = 17;
constexpr int64_t kIrVersion = 8;

// Fixed hyperparameters the real modeling code hardcodes (see the Python
// module's constants of the same names).
constexpr int64_t kNumHeads = 8;
constexpr int64_t kNumFeatureLevels = 4;
constexpr int64_t kPointsInPillar = 4;
constexpr int64_t kScaNumPoints = 8;
constexpr int64_t kTsaNumPoints = 4;
constexpr int64_t kDecoderNumPoints = 4;
constexpr int64_t kDefaultMaxNumBoxes = 300;
constexpr int64_t kAsppMidChannels = 96;
constexpr double kDefaultPostCenterRange[6] = {-61.2, -61.2, -10.0,
                                               61.2,  61.2,  10.0};
constexpr double kFpnAdaptorScales[4] = {4.0, 2.0, 1.0, 0.5};

// ---------------------------------------------------------------------------
// Python-semantics helpers.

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

const json::Value* Find(const json::Value& obj, const std::string& key) {
  const auto& members = obj.AsObject("config");
  auto it = members.find(key);
  return it == members.end() ? nullptr : &it->second;
}

const json::Value& Req(const json::Value& obj, const std::string& key) {
  const json::Value* v = Find(obj, key);
  if (v == nullptr) {
    throw std::invalid_argument("config is missing required key '" + key + "'");
  }
  return *v;
}

double NumberOf(const json::Value& v, const std::string& what) {
  if (v.is_bool()) return v.AsBool() ? 1.0 : 0.0;
  if (!v.is_number()) {
    throw std::invalid_argument("config '" + what + "' must be a number");
  }
  return v.AsDouble(what);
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

int64_t GetInt(const json::Value& obj, const std::string& key) {
  return PyInt(Req(obj, key), key);
}

std::vector<double> GetFloats(const json::Value& obj, const std::string& key,
                              size_t min_size) {
  const json::Value& v = Req(obj, key);
  if (!v.is_array()) {
    throw std::invalid_argument("config '" + key + "' must be a list");
  }
  std::vector<double> out;
  for (const auto& e : v.AsArray()) out.push_back(NumberOf(e, key));
  if (out.size() < min_size) {
    throw std::invalid_argument("config '" + key + "' must have at least " +
                                std::to_string(min_size) + " entries");
  }
  return out;
}

int64_t FloorDiv(int64_t a, int64_t b) {
  if (b == 0) throw std::invalid_argument("integer division by zero");
  int64_t q = a / b;
  if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
  return q;
}

// Python's max(a, b) for floats: `b if b > a else a`.
double PyMax(double a, double b) { return b > a ? b : a; }

// numpy's NaN-propagating maximum / clip.
double NpMaximum(double a, double b) {
  if (std::isnan(a)) return a;
  if (std::isnan(b)) return b;
  return a > b ? a : b;
}
double NpClip(double v, double lo, double hi) {
  if (std::isnan(v)) return v;
  return std::min(std::max(v, lo), hi);
}

// ndarray.astype(np.int64) of a float64 on x86-64 (cvttsd2si): truncation,
// INT64_MIN for NaN and out-of-range values.
int64_t NpToInt64(double v) {
  if (std::isnan(v) || v >= 9223372036854775808.0 ||
      v < -9223372036854775808.0) {
    return std::numeric_limits<int64_t>::min();
  }
  return static_cast<int64_t>(v);
}

// np.arange(start, stop, step, dtype=np.float64).
std::vector<double> NpArange(double start, double stop, double step) {
  if (step == 0.0) throw std::invalid_argument("arange: step must not be 0");
  const double delta = stop - start;
  const double tmp = delta / step;
  double len_d;
  if (tmp == 0.0 && delta != 0.0) {
    len_d = (std::signbit(delta) == std::signbit(step)) ? 1.0 : 0.0;
  } else {
    if (std::isnan(tmp)) {
      throw std::invalid_argument("arange: cannot compute length");
    }
    len_d = std::ceil(tmp);
  }
  if (!(len_d > 0.0)) return {};
  if (len_d > 1e9) throw std::invalid_argument("arange: too many elements");
  const auto len = static_cast<int64_t>(len_d);
  std::vector<double> out(static_cast<size_t>(len));
  out[0] = start;
  if (len > 1) {
    const double next = start + step;
    out[1] = next;
    const double d = next - start;
    for (int64_t i = 2; i < len; ++i) {
      out[static_cast<size_t>(i)] = start + static_cast<double>(i) * d;
    }
  }
  return out;
}

// np.linspace(start, stop, num) (endpoint=True), float64, num >= 2.
std::vector<double> NpLinspace(double start, double stop, int64_t num) {
  std::vector<double> out(static_cast<size_t>(num));
  const double div = static_cast<double>(num - 1);
  const double delta = stop - start;
  const double step = delta / div;
  for (int64_t i = 0; i < num; ++i) {
    double y = static_cast<double>(i);
    if (step == 0.0) {
      y = (y / div) * delta;
    } else {
      y = y * step;
    }
    out[static_cast<size_t>(i)] = y + start;
  }
  if (num > 1) out[static_cast<size_t>(num - 1)] = stop;
  return out;
}

// np.einsum's 4-term contraction sum order.
double Dot4(const double* row, const double* v) {
  return (row[0] * v[0] + row[2] * v[2]) + (row[1] * v[1] + row[3] * v[3]);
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

onnx::AttributeProto AttrFloat(const std::string& name, double v) {
  onnx::AttributeProto a;
  a.set_name(name);
  a.set_f(static_cast<float>(v));
  a.set_type(onnx::AttributeProto::FLOAT);
  return a;
}

onnx::AttributeProto AttrStr(const std::string& name, const std::string& v) {
  onnx::AttributeProto a;
  a.set_name(name);
  a.set_s(v);
  a.set_type(onnx::AttributeProto::STRING);
  return a;
}

onnx::ValueInfoProto ValueInfo(const std::string& name, int32_t elem_type,
                               const std::vector<int64_t>& dims) {
  onnx::ValueInfoProto vi;
  vi.set_name(name);
  auto* tt = vi.mutable_type()->mutable_tensor_type();
  tt->set_elem_type(elem_type);
  auto* shape = tt->mutable_shape();
  for (int64_t d : dims) shape->add_dim()->set_dim_value(d);
  return vi;
}

using Ints = std::vector<int64_t>;
using Attrs = std::vector<onnx::AttributeProto>;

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
                 const std::string& prefix, Attrs attrs = {}) {
    std::string out = Name(prefix);
    AddNode(op_type, inputs, {out}, std::move(attrs));
    return out;
  }

  void AddNode(const std::string& op_type,
               const std::vector<std::string>& inputs,
               const std::vector<std::string>& outputs, Attrs attrs) {
    onnx::NodeProto n;
    for (const auto& i : inputs) n.add_input(i);
    for (const auto& o : outputs) n.add_output(o);
    n.set_op_type(op_type);
    std::stable_sort(
        attrs.begin(), attrs.end(),
        [](const onnx::AttributeProto& a, const onnx::AttributeProto& b) {
          return a.name() < b.name();
        });
    for (auto& a : attrs) *n.add_attribute() = std::move(a);
    nodes.push_back(std::move(n));
  }

  // _Builder.const: deduplicated by (shape, dtype, bytes).
  std::string Const(int32_t data_type, const Ints& dims, std::string raw,
                    const std::string& prefix) {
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

  std::string ConstF(const std::vector<float>& v, const Ints& dims,
                     const std::string& prefix) {
    return Const(onnx::TensorProto::FLOAT, dims, EncodeLE(v), prefix);
  }
  std::string ScalarF(double v, const std::string& prefix) {
    return ConstF({static_cast<float>(v)}, {}, prefix);
  }
  std::string ConstI(const std::vector<int64_t>& v, const Ints& dims,
                     const std::string& prefix) {
    return Const(onnx::TensorProto::INT64, dims, EncodeLE(v), prefix);
  }
  std::string ConstI(const std::vector<int64_t>& v, const std::string& prefix) {
    return ConstI(v, {static_cast<int64_t>(v.size())}, prefix);
  }
  std::string ShapeConst(const Ints& dims) { return ConstI(dims, "shape"); }

 private:
  int64_t counter_ = 0;
  std::unordered_map<std::string, std::string> cache_;
};

float HalfToFloat(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      int e = -1;
      do {
        ++e;
        mant <<= 1;
      } while ((mant & 0x400u) == 0);
      mant &= 0x3FFu;
      bits = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | (mant << 13);
    }
  } else if (exp == 0x1F) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

// numpy_helper.to_array(t).astype(np.float32).
std::vector<float> TensorToFloat(const onnx::TensorProto& t) {
  size_t n = 1;
  for (int64_t d : t.dims()) n *= static_cast<size_t>(d);
  const bool raw = t.has_raw_data();
  const std::string& r = t.raw_data();
  auto need = [&](size_t itemsize) {
    if (r.size() != n * itemsize) {
      throw std::invalid_argument("tensor " + PyStrRepr(t.name()) +
                                  " has raw_data of the wrong size");
    }
  };
  std::vector<float> out(n);
  switch (t.data_type()) {
    case onnx::TensorProto::FLOAT:
      if (raw) {
        need(4);
        out = DecodeLE<float>(r);
      } else {
        if (static_cast<size_t>(t.float_data_size()) != n) break;
        for (size_t i = 0; i < n; ++i)
          out[i] = t.float_data(static_cast<int>(i));
      }
      return out;
    case onnx::TensorProto::DOUBLE: {
      std::vector<double> d;
      if (raw) {
        need(8);
        d = DecodeLE<double>(r);
      } else {
        d.assign(t.double_data().begin(), t.double_data().end());
      }
      if (d.size() != n) break;
      for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(d[i]);
      return out;
    }
    case onnx::TensorProto::FLOAT16:
    case onnx::TensorProto::BFLOAT16: {
      std::vector<uint16_t> h;
      if (raw) {
        need(2);
        h = DecodeLE<uint16_t>(r);
      } else {
        for (int32_t v : t.int32_data()) h.push_back(static_cast<uint16_t>(v));
      }
      if (h.size() != n) break;
      for (size_t i = 0; i < n; ++i) {
        if (t.data_type() == onnx::TensorProto::FLOAT16) {
          out[i] = HalfToFloat(h[i]);
        } else {
          const uint32_t bits = static_cast<uint32_t>(h[i]) << 16;
          std::memcpy(&out[i], &bits, sizeof(float));
        }
      }
      return out;
    }
    case onnx::TensorProto::INT64: {
      std::vector<int64_t> v;
      if (raw) {
        need(8);
        v = DecodeLE<int64_t>(r);
      } else {
        v.assign(t.int64_data().begin(), t.int64_data().end());
      }
      if (v.size() != n) break;
      for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(v[i]);
      return out;
    }
    case onnx::TensorProto::INT32:
    case onnx::TensorProto::INT16:
    case onnx::TensorProto::INT8:
    case onnx::TensorProto::UINT8:
    case onnx::TensorProto::BOOL: {
      std::vector<int64_t> v;
      if (raw) {
        switch (t.data_type()) {
          case onnx::TensorProto::INT32:
            need(4);
            for (int32_t x : DecodeLE<int32_t>(r)) v.push_back(x);
            break;
          case onnx::TensorProto::INT16:
            need(2);
            for (int16_t x : DecodeLE<int16_t>(r)) v.push_back(x);
            break;
          case onnx::TensorProto::INT8:
            need(1);
            for (char c : r) v.push_back(static_cast<int8_t>(c));
            break;
          default:
            need(1);
            for (char c : r) v.push_back(static_cast<uint8_t>(c));
            break;
        }
      } else {
        v.assign(t.int32_data().begin(), t.int32_data().end());
      }
      if (v.size() != n) break;
      for (size_t i = 0; i < n; ++i) {
        out[i] = t.data_type() == onnx::TensorProto::BOOL
                     ? (v[i] != 0 ? 1.0f : 0.0f)
                     : static_cast<float>(v[i]);
      }
      return out;
    }
    default:
      throw UnsupportedArchitectureError(
          "tensor " + PyStrRepr(t.name()) +
          " has a dtype this reconstructor cannot decode (supported: "
          "F64/F32/F16/BF16/I64/I32/I16/I8/U8/BOOL)");
  }
  throw std::invalid_argument(
      "tensor " + PyStrRepr(t.name()) +
      " carries no data, but its values are needed at build time (the "
      "multi-head attention in_proj/out_proj tensors are split and baked in "
      "as constants)");
}

// The checkpoint (`declare` and `_read_array` of the Python original).
class Weights {
 public:
  Weights(const onnx::ModelProto& weights, Builder* b,
          std::vector<std::string>* declared)
      : b_(b), declared_(declared) {
    for (const auto& t : weights.graph().initializer()) {
      by_name_.emplace(t.name(), &t);
    }
  }

  std::string Declare(const std::string& name) {
    auto it = by_name_.find(name);
    if (it == by_name_.end()) {
      throw UnsupportedArchitectureError(
          "checkpoint is missing required tensor " + PyStrRepr(name));
    }
    const onnx::TensorProto& t = *it->second;
    if (t.data_type() == onnx::TensorProto::UNDEFINED) {
      throw UnsupportedArchitectureError(
          "tensor " + PyStrRepr(name) + " has safetensors dtype " +
          PyStrRepr(t.doc_string()) +
          ", which this reconstructor cannot decode (supported: "
          "F64/F32/F16/BF16/I64/I32/I16/I8/U8/BOOL)");
    }
    b_->inits.push_back(t);
    if (declared_ != nullptr) declared_->push_back(name);
    if (t.data_type() == onnx::TensorProto::FLOAT) return name;
    return b_->Op("Cast", {name}, name + ".f32",
                  {AttrInt("to", onnx::TensorProto::FLOAT)});
  }

  // _read_array: the tensor's values as float32, with its dims.
  std::pair<Ints, std::vector<float>> Read(const std::string& name) const {
    auto it = by_name_.find(name);
    if (it == by_name_.end()) {
      throw std::runtime_error("KeyError: " + PyStrRepr(name));
    }
    const onnx::TensorProto& t = *it->second;
    if (t.data_type() == onnx::TensorProto::UNDEFINED) {
      throw UnsupportedArchitectureError(
          "tensor " + PyStrRepr(name) + " has safetensors dtype " +
          PyStrRepr(t.doc_string()) +
          ", which this reconstructor cannot decode (supported: "
          "F64/F32/F16/BF16/I64/I32/I16/I8/U8/BOOL)");
    }
    Ints dims(t.dims().begin(), t.dims().end());
    return {dims, TensorToFloat(t)};
  }

 private:
  Builder* b_;
  std::vector<std::string>* declared_;
  std::unordered_map<std::string, const onnx::TensorProto*> by_name_;
};

// ---------------------------------------------------------------------------
// Generic op helpers.

struct Ctx {
  Builder& b;
  Weights& w;
  std::string D(const std::string& name) { return w.Declare(name); }
};

std::string Unsqueeze(Builder& b, const std::string& x, const Ints& axes,
                      const std::string& prefix) {
  std::string axes_c = b.ConstI(axes, "unsqueeze_axes");
  return b.Op("Unsqueeze", {x, axes_c}, prefix);
}

std::string Squeeze(Builder& b, const std::string& x, const Ints& axes,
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

// _linear(b, x, declare(<p>.weight), declare(<p>.bias), prefix).
std::string LinearW(Ctx& c, const std::string& x, const std::string& p,
                    const std::string& prefix) {
  std::string w = c.D(p + ".weight");
  std::string bias = c.D(p + ".bias");
  return Linear(c.b, x, w, &bias, prefix);
}

std::string Reduce(Builder& b, const std::string& op_type, const std::string& x,
                   const Ints& axes, int64_t keepdims,
                   const std::string& prefix) {
  if (op_type != "ReduceSum") {
    return b.Op(op_type, {x}, prefix,
                {AttrInts("axes", axes), AttrInt("keepdims", keepdims)});
  }
  std::string axes_c = b.ConstI(axes, "reduce_axes");
  return b.Op(op_type, {x, axes_c}, prefix, {AttrInt("keepdims", keepdims)});
}

std::string ReduceSum(Builder& b, const std::string& x, const Ints& axes,
                      int64_t keepdims, const std::string& prefix) {
  return Reduce(b, "ReduceSum", x, axes, keepdims, prefix);
}

std::string ReduceMean(Builder& b, const std::string& x, const Ints& axes,
                       int64_t keepdims, const std::string& prefix) {
  return Reduce(b, "ReduceMean", x, axes, keepdims, prefix);
}

std::string Relu(Builder& b, const std::string& x, const std::string& prefix) {
  return b.Op("Relu", {x}, prefix);
}

std::string Sigmoid(Builder& b, const std::string& x,
                    const std::string& prefix) {
  return b.Op("Sigmoid", {x}, prefix);
}

std::string Softmax(Builder& b, const std::string& x, int64_t axis,
                    const std::string& prefix) {
  return b.Op("Softmax", {x}, prefix, {AttrInt("axis", axis)});
}

std::string Conv(Builder& b, const std::string& x, const std::string& weight,
                 const std::string* bias, const std::string& prefix,
                 const Ints& strides, const Ints& pads,
                 const Ints* dilations = nullptr) {
  Ints pads2 = pads;
  pads2.insert(pads2.end(), pads.begin(), pads.end());
  Attrs attrs = {AttrInts("strides", strides), AttrInts("pads", pads2)};
  if (dilations != nullptr) attrs.push_back(AttrInts("dilations", *dilations));
  std::vector<std::string> inputs = {x, weight};
  if (bias != nullptr) inputs.push_back(*bias);
  return b.Op("Conv", inputs, prefix, std::move(attrs));
}

std::string ConvTranspose(Builder& b, const std::string& x,
                          const std::string& weight, const std::string* bias,
                          const std::string& prefix, int64_t stride) {
  std::vector<std::string> inputs = {x, weight};
  if (bias != nullptr) inputs.push_back(*bias);
  return b.Op("ConvTranspose", inputs, prefix,
              {AttrInts("strides", {stride, stride}),
               AttrInts("kernel_shape", {stride, stride})});
}

std::string BatchNorm(Builder& b, const std::string& x, const std::string& w,
                      const std::string& bias, const std::string& mean,
                      const std::string& var, double eps,
                      const std::string& prefix) {
  return b.Op("BatchNormalization", {x, w, bias, mean, var}, prefix,
              {AttrFloat("epsilon", eps), AttrFloat("momentum", 0.9)});
}

// _batchnorm(b, x, declare(<p>.weight/.bias/.running_mean/.running_var)).
std::string BatchNormW(Ctx& c, const std::string& x, const std::string& p,
                       const std::string& prefix) {
  std::string w = c.D(p + ".weight");
  std::string bias = c.D(p + ".bias");
  std::string mean = c.D(p + ".running_mean");
  std::string var = c.D(p + ".running_var");
  return BatchNorm(c.b, x, w, bias, mean, var, 1e-5, prefix);
}

std::string LayerNormChannelsFirst(Builder& b, const std::string& x,
                                   const std::string& weight,
                                   const std::string& bias, double eps,
                                   const std::string& prefix) {
  std::string mean = ReduceMean(b, x, {1}, 1, prefix + ".mean");
  std::string centered = b.Op("Sub", {x, mean}, prefix + ".centered");
  std::string sq = b.Op("Mul", {centered, centered}, prefix + ".sq");
  std::string var = ReduceMean(b, sq, {1}, 1, prefix + ".var");
  std::string eps_c = b.ScalarF(eps, "ln2d_eps");
  std::string var_eps = b.Op("Add", {var, eps_c}, prefix + ".var_eps");
  std::string std_ = b.Op("Sqrt", {var_eps}, prefix + ".std");
  std::string normed = b.Op("Div", {centered, std_}, prefix + ".normed");
  std::string s1 = b.ShapeConst({1, -1, 1, 1});
  std::string weight_r = b.Op("Reshape", {weight, s1}, prefix + ".w_r");
  std::string s2 = b.ShapeConst({1, -1, 1, 1});
  std::string bias_r = b.Op("Reshape", {bias, s2}, prefix + ".b_r");
  std::string scaled = b.Op("Mul", {normed, weight_r}, prefix + ".scaled");
  return b.Op("Add", {scaled, bias_r}, prefix);
}

// _layernorm_channels_first(b, x, declare(<p>.weight), declare(<p>.bias)).
std::string LayerNormChannelsFirstW(Ctx& c, const std::string& x,
                                    const std::string& p, double eps,
                                    const std::string& prefix) {
  std::string w = c.D(p + ".weight");
  std::string bias = c.D(p + ".bias");
  return LayerNormChannelsFirst(c.b, x, w, bias, eps, prefix);
}

std::string GroupNorm(Builder& b, const std::string& x,
                      const std::string& weight, const std::string& bias,
                      int64_t num_groups, int64_t num_channels, double eps,
                      const std::string& prefix, int64_t spatial_dims) {
  std::string orig_shape = b.Op("Shape", {x}, prefix + ".orig_shape");
  std::string s0 = b.ShapeConst({0, num_groups, -1});
  std::string reshaped = b.Op("Reshape", {x, s0}, prefix + ".grouped");
  std::string mean = ReduceMean(b, reshaped, {2}, 1, prefix + ".mean");
  std::string centered = b.Op("Sub", {reshaped, mean}, prefix + ".centered");
  std::string sq = b.Op("Mul", {centered, centered}, prefix + ".sq");
  std::string var = ReduceMean(b, sq, {2}, 1, prefix + ".var");
  std::string eps_c = b.ScalarF(eps, "gn_eps");
  std::string var_eps = b.Op("Add", {var, eps_c}, prefix + ".var_eps");
  std::string std_ = b.Op("Sqrt", {var_eps}, prefix + ".std");
  std::string normed = b.Op("Div", {centered, std_}, prefix + ".normed");
  std::string back = b.Op("Reshape", {normed, orig_shape}, prefix + ".back");
  Ints wshape = {1, num_channels};
  for (int64_t i = 0; i < spatial_dims; ++i) wshape.push_back(1);
  std::string s1 = b.ShapeConst(wshape);
  std::string weight_r = b.Op("Reshape", {weight, s1}, prefix + ".w_r");
  std::string s2 = b.ShapeConst(wshape);
  std::string bias_r = b.Op("Reshape", {bias, s2}, prefix + ".b_r");
  std::string scaled = b.Op("Mul", {back, weight_r}, prefix + ".scaled");
  return b.Op("Add", {scaled, bias_r}, prefix);
}

// _groupnorm(b, x, declare(<p>.weight), declare(<p>.bias), ..., 2D).
std::string GroupNormW(Ctx& c, const std::string& x, const std::string& p,
                       int64_t num_groups, int64_t num_channels,
                       const std::string& prefix) {
  std::string w = c.D(p + ".weight");
  std::string bias = c.D(p + ".bias");
  return GroupNorm(c.b, x, w, bias, num_groups, num_channels, 1e-5, prefix, 2);
}

std::string LayerNormLastDim(Builder& b, const std::string& x,
                             const std::string& weight, const std::string& bias,
                             double eps, const std::string& prefix) {
  return b.Op("LayerNormalization", {x, weight, bias}, prefix,
              {AttrInt("axis", -1), AttrFloat("epsilon", eps)});
}

std::string LayerNormLastDimW(Ctx& c, const std::string& x,
                              const std::string& p, const std::string& prefix) {
  std::string w = c.D(p + ".weight");
  std::string bias = c.D(p + ".bias");
  return LayerNormLastDim(c.b, x, w, bias, 1e-5, prefix);
}

std::string UpsampleBilinear(Builder& b, const std::string& x, double scale,
                             bool align_corners, const std::string& prefix,
                             int dims = 2) {
  const std::string coord_mode =
      align_corners ? "align_corners" : "pytorch_half_pixel";
  std::string roi = b.ConstF({}, {0}, "resize_roi");
  std::vector<float> sv = {1.0f, 1.0f};
  for (int i = 0; i < dims; ++i) sv.push_back(static_cast<float>(scale));
  std::string scales =
      b.ConstF(sv, {static_cast<int64_t>(sv.size())}, "resize_scales");
  return b.Op("Resize", {x, roi, scales}, prefix,
              {AttrStr("mode", "linear"),
               AttrStr("coordinate_transformation_mode", coord_mode)});
}

std::string ResizeToShape(Builder& b, const std::string& x,
                          const Ints& target_shape, bool align_corners,
                          const std::string& prefix) {
  const std::string coord_mode =
      align_corners ? "align_corners" : "pytorch_half_pixel";
  std::string roi = b.ConstF({}, {0}, "resize_roi");
  std::string empty_scales = b.ConstF({}, {0}, "resize_empty_scales");
  std::string target = b.ConstI(target_shape, "resize_target_shape");
  return b.Op("Resize", {x, roi, empty_scales, target}, prefix,
              {AttrStr("mode", "linear"),
               AttrStr("coordinate_transformation_mode", coord_mode)});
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

std::string GridSample(Builder& b, const std::string& x,
                       const std::string& grid, const std::string& prefix,
                       bool align_corners) {
  return b.Op("GridSample", {x, grid}, prefix,
              {AttrStr("mode", "bilinear"), AttrStr("padding_mode", "zeros"),
               AttrInt("align_corners", align_corners ? 1 : 0)});
}

std::string Gelu(Builder& b, const std::string& x, const std::string& prefix) {
  std::string c0 = b.ScalarF(0.5, "gelu_half");
  std::string c1 = b.ScalarF(1.0, "gelu_one");
  std::string inv_sqrt2 = b.ScalarF(1.0 / std::sqrt(2.0), "gelu_inv_sqrt2");
  std::string scaled = b.Op("Mul", {x, inv_sqrt2}, prefix + ".scaled");
  std::string erf = b.Op("Erf", {scaled}, prefix + ".erf");
  std::string half_x = b.Op("Mul", {x, c0}, prefix + ".half_x");
  std::string erf_p1 = b.Op("Add", {erf, c1}, prefix + ".erf_p1");
  return b.Op("Mul", {half_x, erf_p1}, prefix);
}

// ---------------------------------------------------------------------------
// SimpleFPN, BasicBlock, ASPP, DepthNet.

std::vector<std::string> SimpleFpn(Ctx& c, const std::string& x,
                                   const std::string& prefix,
                                   const std::vector<double>& scale_factors) {
  Builder& b = c.b;
  std::vector<std::string> outputs;
  for (size_t i = 0; i < scale_factors.size(); ++i) {
    const double scale = scale_factors[i];
    const std::string p = prefix + ".stages." + std::to_string(i);
    auto L = [&](int64_t idx) { return p + "." + std::to_string(idx); };
    std::string h = x;
    int64_t layer_idx = 0;
    if (scale == 4.0) {
      {
        std::string w = c.D(L(layer_idx) + ".weight");
        std::string bias = c.D(L(layer_idx) + ".bias");
        h = ConvTranspose(b, h, w, &bias, p + ".deconv1", 2);
      }
      ++layer_idx;
      h = LayerNormChannelsFirstW(c, h, L(layer_idx), 1e-6, p + ".ln1");
      ++layer_idx;
      h = Gelu(b, h, p + ".gelu");
      ++layer_idx;
      {
        std::string w = c.D(L(layer_idx) + ".weight");
        std::string bias = c.D(L(layer_idx) + ".bias");
        h = ConvTranspose(b, h, w, &bias, p + ".deconv2", 2);
      }
      ++layer_idx;
    } else if (scale == 2.0) {
      std::string w = c.D(L(layer_idx) + ".weight");
      std::string bias = c.D(L(layer_idx) + ".bias");
      h = ConvTranspose(b, h, w, &bias, p + ".deconv", 2);
      ++layer_idx;
    } else if (scale == 1.0) {
    } else if (scale == 0.5) {
      h = b.Op("MaxPool", {h}, p + ".maxpool",
               {AttrInts("kernel_shape", {2, 2}), AttrInts("strides", {2, 2})});
      ++layer_idx;
    } else {
      char buf[64];
      auto res = std::to_chars(buf, buf + sizeof(buf), scale);
      throw UnsupportedArchitectureError(
          "SimpleFPN scale_factor=" + std::string(buf, res.ptr) +
          " is not supported");
    }
    {
      std::string w = c.D(L(layer_idx) + ".weight");
      h = Conv(b, h, w, nullptr, p + ".proj1", {1, 1}, {0, 0});
    }
    ++layer_idx;
    h = LayerNormChannelsFirstW(c, h, L(layer_idx), 1e-6, p + ".ln2");
    ++layer_idx;
    {
      std::string w = c.D(L(layer_idx) + ".weight");
      h = Conv(b, h, w, nullptr, p + ".proj2", {1, 1}, {1, 1});
    }
    ++layer_idx;
    h = LayerNormChannelsFirstW(c, h, L(layer_idx), 1e-6, p + ".ln3");
    outputs.push_back(h);
  }
  return outputs;
}

std::string BasicBlock2dNamedGn(Ctx& c, const std::string& x,
                                const std::string& prefix, int64_t planes,
                                int64_t num_groups, int64_t stride,
                                bool has_downsample,
                                const std::string& norm_prefix) {
  Builder& b = c.b;
  std::string identity = x;
  std::string w1 = c.D(prefix + ".conv1.weight");
  std::string h =
      Conv(b, x, w1, nullptr, prefix + ".conv1", {stride, stride}, {1, 1});
  const std::string n1 = prefix + "." + norm_prefix + "1";
  h = GroupNormW(c, h, n1, num_groups, planes, n1);
  h = Relu(b, h, prefix + ".relu1");
  std::string w2 = c.D(prefix + ".conv2.weight");
  h = Conv(b, h, w2, nullptr, prefix + ".conv2", {1, 1}, {1, 1});
  const std::string n2 = prefix + "." + norm_prefix + "2";
  h = GroupNormW(c, h, n2, num_groups, planes, n2);
  if (has_downsample) {
    std::string wd = c.D(prefix + ".downsample.0.weight");
    identity = Conv(b, x, wd, nullptr, prefix + ".down_conv", {stride, stride},
                    {0, 0});
    identity = GroupNormW(c, identity, prefix + ".downsample.1", num_groups,
                          planes, prefix + ".down_gn");
  }
  std::string resid = b.Op("Add", {h, identity}, prefix + ".resid");
  return Relu(b, resid, prefix + ".relu2");
}

std::string Aspp(Ctx& c, const std::string& x, const std::string& prefix,
                 int64_t inplanes, int64_t mid, int64_t batch, int64_t feat_h,
                 int64_t feat_w) {
  Builder& b = c.b;
  auto branch = [&](int idx, int64_t kernel, int64_t dilation) {
    const std::string p = prefix + ".aspp" + std::to_string(idx);
    const int64_t pad = kernel == 3 ? dilation : 0;
    std::string w = c.D(p + ".atrous_conv.weight");
    const Ints dil = {dilation, dilation};
    std::string h =
        Conv(b, x, w, nullptr, p + ".conv", {1, 1}, {pad, pad}, &dil);
    h = GroupNormW(c, h, p + ".bn", 32, mid, p + ".gn");
    return Relu(b, h, p + ".relu");
  };
  std::string x1 = branch(1, 1, 1);
  std::string x2 = branch(2, 3, 6);
  std::string x3 = branch(3, 3, 12);
  std::string x4 = branch(4, 3, 18);

  std::string gp = ReduceMean(b, x, {2, 3}, 1, prefix + ".gap");
  {
    std::string w = c.D(prefix + ".global_avg_pool.1.weight");
    gp = Conv(b, gp, w, nullptr, prefix + ".gap_conv", {1, 1}, {0, 0});
  }
  gp = GroupNormW(c, gp, prefix + ".global_avg_pool.2", 32, mid,
                  prefix + ".gap_gn");
  gp = Relu(b, gp, prefix + ".gap_relu");
  std::string x5 = ResizeToShape(b, gp, {batch, mid, feat_h, feat_w}, true,
                                 prefix + ".gap_resize");
  std::string cat = b.Op("Concat", {x1, x2, x3, x4, x5}, prefix + ".cat",
                         {AttrInt("axis", 1)});
  std::string w = c.D(prefix + ".conv1.weight");
  std::string h = Conv(b, cat, w, nullptr, prefix + ".proj", {1, 1}, {0, 0});
  h = GroupNormW(c, h, prefix + ".bn1", 32, inplanes, prefix + ".proj_gn");
  return Relu(b, h, prefix + ".proj_relu");
}

std::string DepthNet(Ctx& c, const std::string& x, const std::string& prefix,
                     int64_t mid_channels, int64_t aspp_mid, int64_t batch,
                     int64_t feat_h, int64_t feat_w) {
  Builder& b = c.b;
  std::string w0 = c.D(prefix + ".reduce_conv.0.weight");
  std::string b0 = c.D(prefix + ".reduce_conv.0.bias");
  std::string h = Conv(b, x, w0, &b0, prefix + ".reduce_conv0", {1, 1}, {1, 1});
  h = GroupNormW(c, h, prefix + ".reduce_conv.1", 32, mid_channels,
                 prefix + ".reduce_gn");
  h = Relu(b, h, prefix + ".reduce_relu");
  for (int i = 0; i < 3; ++i) {
    h = BasicBlock2dNamedGn(c, h, prefix + ".depth_conv." + std::to_string(i),
                            mid_channels, 32, 1, false, "gn");
  }
  h = Aspp(c, h, prefix + ".depth_conv.3", mid_channels, aspp_mid, batch,
           feat_h, feat_w);
  std::string w4 = c.D(prefix + ".depth_conv.4.weight");
  std::string b4 = c.D(prefix + ".depth_conv.4.bias");
  return Conv(b, h, w4, &b4, prefix + ".depth_out", {1, 1}, {0, 0});
}

// ---------------------------------------------------------------------------
// Build-time geometry.

struct VoxelPool {
  std::vector<int64_t> scatter_indices;  // N x 3
  std::vector<float> valid_mask;         // N
  std::vector<int64_t> feat_gather_index;
  std::vector<int64_t> depth_gather_index;
  int64_t w = 0, h = 0, d = 0;
};

VoxelPool PrecomputeVoxelPoolIndices(const std::vector<double>& frustum_range,
                                     const std::vector<double>& frustum_size,
                                     const std::vector<double>& img2ego,
                                     int64_t num_cams,
                                     const std::vector<double>& pc_range,
                                     const std::vector<double>& voxel_size,
                                     const Ints& voxel_shape) {
  const std::vector<double> wv =
      NpArange(frustum_range[0], frustum_range[3], frustum_size[0]);
  const std::vector<double> hv =
      NpArange(frustum_range[1], frustum_range[4], frustum_size[1]);
  const std::vector<double> dv =
      NpArange(frustum_range[2], frustum_range[5], frustum_size[2]);
  VoxelPool r;
  r.w = static_cast<int64_t>(wv.size());
  r.h = static_cast<int64_t>(hv.size());
  r.d = static_cast<int64_t>(dv.size());
  const int64_t P = r.w * r.h * r.d;
  const int64_t N = num_cams * P;
  r.scatter_indices.resize(static_cast<size_t>(N * 3));
  r.valid_mask.resize(static_cast<size_t>(N));
  r.feat_gather_index.resize(static_cast<size_t>(N));
  r.depth_gather_index.resize(static_cast<size_t>(N));
  const int64_t X = voxel_shape[0], Y = voxel_shape[1], Z = voxel_shape[2];
  const int64_t lim[3] = {X, Y, Z};
  for (int64_t c = 0; c < num_cams; ++c) {
    const double* m = &img2ego[static_cast<size_t>(c * 16)];
    for (int64_t iw = 0; iw < r.w; ++iw) {
      for (int64_t ih = 0; ih < r.h; ++ih) {
        for (int64_t id = 0; id < r.d; ++id) {
          const double u = wv[static_cast<size_t>(iw)];
          const double v = hv[static_cast<size_t>(ih)];
          const double dep = dv[static_cast<size_t>(id)];
          const double homog[4] = {u * dep, v * dep, dep, 1.0};
          const int64_t p = (iw * r.h + ih) * r.d + id;
          const size_t n = static_cast<size_t>(c * P + p);
          bool valid = true;
          for (int i = 0; i < 3; ++i) {
            const double pt = Dot4(m + i * 4, homog);
            const double vf = (pt - pc_range[static_cast<size_t>(i)]) /
                              voxel_size[static_cast<size_t>(i)];
            const int64_t vi = NpToInt64(vf);
            valid = valid && vi >= 0 && vi < lim[i];
            r.scatter_indices[n * 3 + static_cast<size_t>(i)] =
                std::min(std::max(vi, int64_t{0}), lim[i] - 1);
          }
          r.valid_mask[n] = valid ? 1.0f : 0.0f;
          r.feat_gather_index[n] = c * r.h * r.w + (ih * r.w + iw);
          r.depth_gather_index[n] =
              c * r.d * r.h * r.w + (id * r.h * r.w + ih * r.w + iw);
        }
      }
    }
  }
  return r;
}

struct PointSampling {
  std::vector<float> reference_points_cam;  // C x Q x D x 2
  std::vector<float> mask_any;              // C x Q (0/1)
  std::vector<float> count;                 // Q
};

PointSampling PrecomputePointSampling(int64_t bev_h, int64_t bev_w,
                                      const std::vector<double>& pc_range,
                                      int64_t num_points,
                                      const std::vector<double>& ego2img,
                                      int64_t num_cams, double height,
                                      double width) {
  const double z_len = pc_range[5] - pc_range[2];
  std::vector<double> zs = NpLinspace(0.5, z_len - 0.5, num_points);
  for (double& z : zs) z = z / z_len;
  std::vector<double> xs(static_cast<size_t>(bev_w));
  std::vector<double> ys(static_cast<size_t>(bev_h));
  for (int64_t j = 0; j < bev_w; ++j) {
    xs[static_cast<size_t>(j)] =
        (static_cast<double>(j) + 0.5) / static_cast<double>(bev_w);
  }
  for (int64_t i = 0; i < bev_h; ++i) {
    ys[static_cast<size_t>(i)] =
        (static_cast<double>(i) + 0.5) / static_cast<double>(bev_h);
  }
  const double sx = pc_range[3] - pc_range[0];
  const double sy = pc_range[4] - pc_range[1];
  const double sz = pc_range[5] - pc_range[2];
  const int64_t Q = bev_h * bev_w;
  const int64_t D = num_points;
  PointSampling r;
  r.reference_points_cam.resize(static_cast<size_t>(num_cams * Q * D * 2));
  r.mask_any.assign(static_cast<size_t>(num_cams * Q), 0.0f);
  std::vector<int64_t> cnt(static_cast<size_t>(Q), 0);
  constexpr double eps = 1e-5;
  for (int64_t c = 0; c < num_cams; ++c) {
    const double* m = &ego2img[static_cast<size_t>(c * 16)];
    for (int64_t d = 0; d < D; ++d) {
      const double z = zs[static_cast<size_t>(d)] * sz + pc_range[2];
      for (int64_t i = 0; i < bev_h; ++i) {
        for (int64_t j = 0; j < bev_w; ++j) {
          const int64_t q = i * bev_w + j;
          const double homog[4] = {
              xs[static_cast<size_t>(j)] * sx + pc_range[0],
              ys[static_cast<size_t>(i)] * sy + pc_range[1], z, 1.0};
          const double cx = Dot4(m, homog);
          const double cy = Dot4(m + 4, homog);
          const double depth = Dot4(m + 8, homog);
          const double denom = NpMaximum(depth, eps);
          const double uv_x = (cx / denom) / width;
          const double uv_y = (cy / denom) / height;
          const bool mask = depth > eps && uv_y > 0.0 && uv_y < 1.0 &&
                            uv_x > 0.0 && uv_x < 1.0;
          const size_t o = static_cast<size_t>(((c * Q + q) * D + d) * 2);
          r.reference_points_cam[o] = static_cast<float>(uv_x);
          r.reference_points_cam[o + 1] = static_cast<float>(uv_y);
          if (mask) r.mask_any[static_cast<size_t>(c * Q + q)] = 1.0f;
        }
      }
    }
  }
  for (int64_t c = 0; c < num_cams; ++c) {
    for (int64_t q = 0; q < Q; ++q) {
      if (r.mask_any[static_cast<size_t>(c * Q + q)] != 0.0f) {
        ++cnt[static_cast<size_t>(q)];
      }
    }
  }
  r.count.resize(static_cast<size_t>(Q));
  for (int64_t q = 0; q < Q; ++q) {
    r.count[static_cast<size_t>(q)] =
        std::max(static_cast<float>(cnt[static_cast<size_t>(q)]), 1.0f);
  }
  return r;
}

std::vector<double> AxisCenterCoords(double target_min, double target_max,
                                     double source_min, double source_max,
                                     int64_t source_size, int64_t target_size) {
  source_size = std::max<int64_t>(source_size, 1);
  target_size = std::max<int64_t>(target_size, 1);
  const double source_step =
      (source_max - source_min) / PyMax(static_cast<double>(source_size), 1e-6);
  const double source_center0 = source_min + 0.5 * source_step;
  const double target_step =
      (target_max - target_min) / PyMax(static_cast<double>(target_size), 1e-6);
  std::vector<double> out(static_cast<size_t>(target_size));
  for (int64_t i = 0; i < target_size; ++i) {
    const double tc = target_min + (static_cast<double>(i) + 0.5) * target_step;
    const double si = (tc - source_center0) / PyMax(source_step, 1e-6);
    double sn = 0.0;
    if (source_size > 1) {
      sn = 2.0 * si / static_cast<double>(source_size - 1) - 1.0;
    }
    out[static_cast<size_t>(i)] = NpClip(sn, -1.0, 1.0);
  }
  return out;
}

int64_t PyRoundInt(double v) {
  if (!std::isfinite(v)) {
    throw std::invalid_argument("cannot convert a non-finite float to int");
  }
  return static_cast<int64_t>(std::nearbyint(v));
}

struct OccGrid {
  std::vector<float> grid;  // 1 x D x H x W x 3
  int64_t target_h = 0, target_w = 0, target_d = 0;
};

OccGrid PrecomputeOccGrid(const std::vector<double>& det,
                          const std::vector<double>& occ,
                          const std::vector<double>& occ_voxel_size,
                          int64_t bev_h, int64_t bev_w, int64_t occ_pillar_h) {
  OccGrid g;
  g.target_w = std::max<int64_t>(
      PyRoundInt((occ[3] - occ[0]) / PyMax(occ_voxel_size[0], 1e-6)), 1);
  g.target_h = std::max<int64_t>(
      PyRoundInt((occ[4] - occ[1]) / PyMax(occ_voxel_size[1], 1e-6)), 1);
  g.target_d = occ_pillar_h;
  const auto x =
      AxisCenterCoords(occ[0], occ[3], det[0], det[3], bev_w, g.target_w);
  const auto y =
      AxisCenterCoords(occ[1], occ[4], det[1], det[4], bev_h, g.target_h);
  const auto z = AxisCenterCoords(occ[2], occ[5], det[2], det[5], occ_pillar_h,
                                  g.target_d);
  for (double zv : z) {
    for (double yv : y) {
      for (double xv : x) {
        g.grid.push_back(static_cast<float>(xv));
        g.grid.push_back(static_cast<float>(yv));
        g.grid.push_back(static_cast<float>(zv));
      }
    }
  }
  return g;
}

struct SlicerGrid {
  std::vector<float> grid;  // 1 x map_h x map_w x 2
  int64_t map_h = 0, map_w = 0;
};

// _precompute_bev_feature_slicer_grid. `det_x`/`det_y`/`map_x`/`map_y` are
// the grid_conf xbound/ybound triples [min, max, resolution].
SlicerGrid PrecomputeSlicerGrid(const double det_x[3], const double det_y[3],
                                const double map_x[3], const double map_y[3]) {
  const double map_res_x = map_x[2], map_res_y = map_y[2];
  const double map_start_x = map_x[0] + map_res_x / 2.0;
  const double map_start_y = map_y[0] + map_res_y / 2.0;
  const double nx = -(det_x[0] + det_x[2] / 2.0);
  const double ny = -(det_y[0] + det_y[2] / 2.0);
  std::vector<double> norm_x = NpArange(map_start_x, map_x[1], map_res_x);
  for (double& v : norm_x) v = v / nx;
  std::vector<double> norm_y = NpArange(map_start_y, map_y[1], map_res_y);
  for (double& v : norm_y) v = v / ny;
  SlicerGrid g;
  g.map_h = static_cast<int64_t>(norm_y.size());
  g.map_w = static_cast<int64_t>(norm_x.size());
  for (double yv : norm_y) {
    for (double xv : norm_x) {
      g.grid.push_back(static_cast<float>(xv));
      g.grid.push_back(static_cast<float>(yv));
    }
  }
  return g;
}

// ---------------------------------------------------------------------------
// View transform.

std::string ViewTransform(
    Ctx& c, const std::string& img_feat, const std::string& img_depth,
    const std::string& prefix, int64_t embed_dim, int64_t num_cams,
    int64_t feat_h, int64_t feat_w, int64_t depth_dim,
    const std::vector<double>& frustum_range,
    const std::vector<double>& frustum_size,
    const std::vector<double>& pc_range, const std::vector<double>& voxel_size,
    const Ints& voxel_shape, const std::vector<double>& img2ego) {
  Builder& b = c.b;
  VoxelPool vp =
      PrecomputeVoxelPoolIndices(frustum_range, frustum_size, img2ego, num_cams,
                                 pc_range, voxel_size, voxel_shape);
  const int64_t w = vp.w, h = vp.h, d = vp.d;
  if (w != feat_w || h != feat_h || d != depth_dim) {
    throw UnsupportedArchitectureError(
        "frustum grid (W=" + std::to_string(w) + ", H=" + std::to_string(h) +
        ", D=" + std::to_string(d) +
        ") does not match the feature/depth map "
        "(feat_w=" +
        std::to_string(feat_w) + ", feat_h=" + std::to_string(feat_h) +
        ", depth_dim=" + std::to_string(depth_dim) +
        ") -- the ViT neck's spatial resolution must exactly match "
        "frustum_size's bins");
  }
  const int64_t x_dim = voxel_shape[0], y_dim = voxel_shape[1],
                z_dim = voxel_shape[2];
  const int64_t N = static_cast<int64_t>(vp.valid_mask.size());

  std::string feat_t = b.Op("Transpose", {img_feat}, prefix + ".feat_t",
                            {AttrInts("perm", {0, 2, 3, 1})});
  std::string s0 = b.ShapeConst({num_cams * h * w, embed_dim});
  std::string feat_flat = b.Op("Reshape", {feat_t, s0}, prefix + ".feat_flat");
  std::string s1 = b.ShapeConst({-1});
  std::string depth_flat =
      b.Op("Reshape", {img_depth, s1}, prefix + ".depth_flat");
  std::string feat_idx_c = b.ConstI(vp.feat_gather_index, "vp_feat_idx");
  std::string depth_idx_c = b.ConstI(vp.depth_gather_index, "vp_depth_idx");
  std::string gathered_feat =
      b.Op("Gather", {feat_flat, feat_idx_c}, prefix + ".gathered_feat",
           {AttrInt("axis", 0)});
  std::string gd = b.Op("Gather", {depth_flat, depth_idx_c},
                        prefix + ".gathered_depth", {AttrInt("axis", 0)});
  std::string gathered_depth =
      Unsqueeze(b, gd, {-1}, prefix + ".gathered_depth_u");
  std::string mask_c = b.ConstF(vp.valid_mask, {N, 1}, "vp_mask");
  std::string fd = b.Op("Mul", {gathered_feat, gathered_depth}, prefix + ".fd");
  std::string weighted = b.Op("Mul", {fd, mask_c}, prefix + ".weighted");
  std::string scatter_idx_c =
      b.ConstI(vp.scatter_indices, {N, 3}, "vp_scatter_idx");
  std::string zeros_grid = b.ConstF(
      std::vector<float>(static_cast<size_t>(x_dim * y_dim * z_dim * embed_dim),
                         0.0f),
      {x_dim, y_dim, z_dim, embed_dim}, "vp_zeros");
  std::string voxel_space =
      b.Op("ScatterND", {zeros_grid, scatter_idx_c, weighted},
           prefix + ".scattered", {AttrStr("reduction", "add")});
  voxel_space = b.Op("Transpose", {voxel_space}, prefix + ".chw_first",
                     {AttrInts("perm", {3, 2, 1, 0})});
  voxel_space = Unsqueeze(b, voxel_space, {0}, prefix + ".batched");
  for (int i = 0; i < 3; ++i) {
    const std::string si = std::to_string(i);
    const std::string p = prefix + ".conv_layer." + si + ".0";
    std::string conv_bias = c.D(p + ".bias");
    std::string wt = c.D(p + ".weight");
    voxel_space = Conv(b, voxel_space, wt, &conv_bias, prefix + ".conv" + si,
                       {1, 1, 1}, {1, 1, 1});
    voxel_space =
        BatchNormW(c, voxel_space, prefix + ".conv_layer." + si + ".1",
                   prefix + ".bn" + si);
    voxel_space = Relu(b, voxel_space, prefix + ".relu" + si);
  }
  std::string sq0 = b.ConstI({0}, "squeeze0");
  return b.Op("Squeeze", {voxel_space, sq0}, prefix + ".unbatched");
}

// ---------------------------------------------------------------------------
// Multi-scale deformable attention.

std::string MsDeformAttnSample(Builder& b, const std::string& value,
                               const std::vector<std::array<int64_t, 2>>& ss,
                               const std::string& sampling_locations,
                               const std::string& attention_weights,
                               int64_t batch, int64_t nq, int64_t nh,
                               int64_t hd, int64_t nl, int64_t np_,
                               const std::string& prefix) {
  std::string two = b.ScalarF(2.0, "msda_two");
  std::string one = b.ScalarF(1.0, "msda_one");
  std::string g2 = b.Op("Mul", {sampling_locations, two}, prefix + ".grids2");
  std::string grids = b.Op("Sub", {g2, one}, prefix + ".grids");
  std::vector<std::string> level_outputs;
  int64_t value_offset = 0;
  for (size_t level = 0; level < ss.size(); ++level) {
    const std::string sl = std::to_string(level);
    const int64_t h_l = ss[level][0], w_l = ss[level][1];
    const int64_t hw_l = h_l * w_l;
    std::string value_l = SliceAxis(b, value, 1, value_offset,
                                    value_offset + hw_l, prefix + ".vsl" + sl);
    value_offset += hw_l;
    std::string s0 = b.ShapeConst({batch, hw_l, nh * hd});
    std::string v = b.Op("Reshape", {value_l, s0}, prefix + ".v_merge" + sl);
    v = b.Op("Transpose", {v}, prefix + ".v_t" + sl,
             {AttrInts("perm", {0, 2, 1})});
    std::string s1 = b.ShapeConst({batch * nh, hd, h_l, w_l});
    v = b.Op("Reshape", {v, s1}, prefix + ".v_r" + sl);
    const auto li = static_cast<int64_t>(level);
    std::string g = SliceAxis(b, grids, 3, li, li + 1, prefix + ".gsl" + sl);
    g = Squeeze(b, g, {3}, prefix + ".gsq" + sl);
    g = b.Op("Transpose", {g}, prefix + ".g_t" + sl,
             {AttrInts("perm", {0, 2, 1, 3, 4})});
    std::string s2 = b.ShapeConst({batch * nh, nq, np_, 2});
    g = b.Op("Reshape", {g, s2}, prefix + ".g_r" + sl);
    std::string sampled = GridSample(b, v, g, prefix + ".sample" + sl, false);
    level_outputs.push_back(Unsqueeze(b, sampled, {3}, prefix + ".u" + sl));
  }
  std::string stacked =
      b.Op("Concat", level_outputs, prefix + ".stacked", {AttrInt("axis", 3)});
  std::string s3 = b.ShapeConst({batch * nh, hd, nq, nl * np_});
  stacked = b.Op("Reshape", {stacked, s3}, prefix + ".stacked_flat");
  std::string aw = b.Op("Transpose", {attention_weights}, prefix + ".aw_t",
                        {AttrInts("perm", {0, 2, 1, 3, 4})});
  std::string s4 = b.ShapeConst({batch * nh, 1, nq, nl * np_});
  aw = b.Op("Reshape", {aw, s4}, prefix + ".aw_r");
  std::string weighted = b.Op("Mul", {stacked, aw}, prefix + ".weighted");
  std::string out = ReduceSum(b, weighted, {-1}, 0, prefix + ".summed");
  std::string s5 = b.ShapeConst({batch, nh * hd, nq});
  out = b.Op("Reshape", {out, s5}, prefix + ".merged");
  return b.Op("Transpose", {out}, prefix, {AttrInts("perm", {0, 2, 1})});
}

std::string BevPositionalEncoding(Ctx& c, const std::string& prefix,
                                  int64_t bev_h, int64_t bev_w,
                                  int64_t num_feats) {
  Builder& b = c.b;
  std::string row_w = c.D(prefix + ".row_embed.weight");
  std::string col_w = c.D(prefix + ".col_embed.weight");
  std::string col_u = Unsqueeze(b, col_w, {0}, prefix + ".col_u");
  std::string r1 = b.ConstI({bev_h, 1, 1}, "tile_reps");
  std::string x_embed = b.Op("Tile", {col_u, r1}, prefix + ".x_embed");
  std::string row_u = Unsqueeze(b, row_w, {1}, prefix + ".row_u");
  std::string r2 = b.ConstI({1, bev_w, 1}, "tile_reps");
  std::string y_embed = b.Op("Tile", {row_u, r2}, prefix + ".y_embed");
  std::string pos = b.Op("Concat", {x_embed, y_embed}, prefix + ".pos",
                         {AttrInt("axis", -1)});
  std::string s = b.ShapeConst({bev_h * bev_w, 2 * num_feats});
  return b.Op("Reshape", {pos, s}, prefix);
}

std::string BevRef2dConst(Builder& b, int64_t bev_h, int64_t bev_w,
                          const std::string& prefix) {
  std::vector<float> ref;
  ref.reserve(static_cast<size_t>(bev_h * bev_w * 2));
  for (int64_t i = 0; i < bev_h; ++i) {
    const float y = (static_cast<float>(i) + 0.5f) / static_cast<float>(bev_h);
    for (int64_t j = 0; j < bev_w; ++j) {
      const float x =
          (static_cast<float>(j) + 0.5f) / static_cast<float>(bev_w);
      ref.push_back(x);
      ref.push_back(y);
    }
  }
  return b.ConstF(ref, {1, bev_h * bev_w, 1, 1, 1, 2}, prefix + ".ref_2d");
}

std::string TemporalSelfAttention(Ctx& c, const std::string& query,
                                  const std::string& query_pos,
                                  const std::string& prefix, int64_t nq,
                                  int64_t embed_dims, int64_t nh, int64_t np_,
                                  int64_t bev_h, int64_t bev_w) {
  Builder& b = c.b;
  const int64_t hd = FloorDiv(embed_dims, nh);
  const std::string identity = query;
  std::string query_with_pos =
      b.Op("Add", {query, query_pos}, prefix + ".query_pos");
  std::string value_proj =
      LinearW(c, query, prefix + ".value_proj", prefix + ".value_proj");
  std::string value_dup = b.Op("Concat", {value_proj, value_proj},
                               prefix + ".value_dup", {AttrInt("axis", 0)});
  std::string s0 = b.ShapeConst({2, nq, nh, hd});
  value_dup = b.Op("Reshape", {value_dup, s0}, prefix + ".value_r");
  std::string query_cat = b.Op("Concat", {query, query_with_pos},
                               prefix + ".query_cat", {AttrInt("axis", -1)});
  std::string off_raw =
      LinearW(c, query_cat, prefix + ".sampling_offsets", prefix + ".offsets");
  std::string aw_raw =
      LinearW(c, query_cat, prefix + ".attention_weights", prefix + ".aw");
  std::string s1 = b.ShapeConst({nq, nh, 2, 1, np_, 2});
  std::string off = b.Op("Reshape", {off_raw, s1}, prefix + ".off_r");
  std::string s2 = b.ShapeConst({nq, nh, 2, 1 * np_});
  std::string aw = b.Op("Reshape", {aw_raw, s2}, prefix + ".aw_r0");
  aw = Softmax(b, aw, -1, prefix + ".aw_softmax");
  std::string s3 = b.ShapeConst({nq, nh, 2, 1, np_});
  aw = b.Op("Reshape", {aw, s3}, prefix + ".aw_r1");
  auto slot = [&](const std::string& t, int64_t idx, const std::string& name) {
    const std::string p = prefix + "." + name + std::to_string(idx);
    std::string s = SliceAxis(b, t, 2, idx, idx + 1, p);
    return Squeeze(b, s, {2}, p + "sq");
  };
  std::string off0 = slot(off, 0, "off_slot");
  std::string off1 = slot(off, 1, "off_slot");
  std::string aw0 = slot(aw, 0, "aw_slot");
  std::string aw1 = slot(aw, 1, "aw_slot");
  std::string off0u = Unsqueeze(b, off0, {0}, prefix + ".off0u");
  std::string off1u = Unsqueeze(b, off1, {0}, prefix + ".off1u");
  std::string off_cat =
      b.Op("Concat", {off0u, off1u}, prefix + ".off_cat", {AttrInt("axis", 0)});
  std::string aw0u = Unsqueeze(b, aw0, {0}, prefix + ".aw0u");
  std::string aw1u = Unsqueeze(b, aw1, {0}, prefix + ".aw1u");
  std::string aw_cat =
      b.Op("Concat", {aw0u, aw1u}, prefix + ".aw_cat", {AttrInt("axis", 0)});
  std::string ref_2d = BevRef2dConst(b, bev_h, bev_w, prefix);
  std::string norm =
      b.ConstF({static_cast<float>(bev_w), static_cast<float>(bev_h)},
               {1, 1, 1, 1, 1, 2}, "tsa_offset_norm");
  std::string off_norm = b.Op("Div", {off_cat, norm}, prefix + ".off_norm");
  std::string locs = b.Op("Add", {ref_2d, off_norm}, prefix + ".locs");
  std::string out =
      MsDeformAttnSample(b, value_dup, {{bev_h, bev_w}}, locs, aw_cat, 2, nq,
                         nh, hd, 1, np_, prefix + ".msda");
  std::string o0 = SliceAxis(b, out, 0, 0, 1, prefix + ".out0");
  std::string out0 = Squeeze(b, o0, {0}, prefix + ".out0sq");
  std::string o1 = SliceAxis(b, out, 0, 1, 2, prefix + ".out1");
  std::string out1 = Squeeze(b, o1, {0}, prefix + ".out1sq");
  std::string half = b.ScalarF(0.5, "half");
  std::string sum2 = b.Op("Add", {out0, out1}, prefix + ".sum2");
  std::string averaged = b.Op("Mul", {sum2, half}, prefix + ".avg");
  std::string projected =
      LinearW(c, averaged, prefix + ".output_proj", prefix + ".output_proj");
  return b.Op("Add", {projected, identity}, prefix);
}

std::string SpatialCrossAttention(Ctx& c, const std::string& query_in,
                                  const std::string& query_pos,
                                  const std::string& value,
                                  const std::string& prefix, int64_t nq,
                                  int64_t num_cams, int64_t embed_dims,
                                  const std::vector<std::array<int64_t, 2>>& ss,
                                  const PointSampling& ps) {
  Builder& b = c.b;
  const int64_t nh = kNumHeads, nl = kNumFeatureLevels, np_ = kScaNumPoints;
  const int64_t hd = FloorDiv(embed_dims, nh);
  const int64_t nz = kPointsInPillar;
  const std::string inp_residual = query_in;
  std::string query = b.Op("Add", {query_in, query_pos}, prefix + ".query_pos");
  const std::string da = prefix + ".deformable_attention";
  std::string value_proj =
      LinearW(c, value, da + ".value_proj", prefix + ".value_proj");
  int64_t sum_hw = 0;
  for (const auto& s : ss) sum_hw += s[0] * s[1];
  std::string s0 = b.ShapeConst({num_cams, sum_hw, nh, hd});
  value_proj = b.Op("Reshape", {value_proj, s0}, prefix + ".value_r");
  std::string off_raw =
      LinearW(c, query, da + ".sampling_offsets", prefix + ".offsets");
  std::string aw_raw =
      LinearW(c, query, da + ".attention_weights", prefix + ".aw");
  std::string s1 = b.ShapeConst({nq, nh, nl, np_, 2});
  std::string off = b.Op("Reshape", {off_raw, s1}, prefix + ".off_r");
  std::vector<float> normv;
  for (const auto& s : ss) {
    normv.push_back(static_cast<float>(s[1]));
    normv.push_back(static_cast<float>(s[0]));
  }
  std::string norm = b.ConstF(normv, {1, 1, nl, 1, 2}, "sca_offset_norm");
  off = b.Op("Div", {off, norm}, prefix + ".off_norm");
  std::string s2 = b.ShapeConst({nq, nh, nl, FloorDiv(np_, nz), nz, 2});
  off = b.Op("Reshape", {off, s2}, prefix + ".off_zsplit");
  off = Unsqueeze(b, off, {0}, prefix + ".off_u");
  std::string s3 = b.ShapeConst({nq, nh, nl * np_});
  std::string aw = b.Op("Reshape", {aw_raw, s3}, prefix + ".aw_r0");
  aw = Softmax(b, aw, -1, prefix + ".aw_softmax");
  std::string s4 = b.ShapeConst({nq, nh, nl, np_});
  aw = b.Op("Reshape", {aw, s4}, prefix + ".aw_r1");
  std::string aw_u = Unsqueeze(b, aw, {0}, prefix + ".aw_u");
  std::string s5 = b.ShapeConst({num_cams, nq, nh, nl, np_});
  std::string aw_expanded = b.Op("Expand", {aw_u, s5}, prefix + ".aw_expand");
  std::string ref_const = b.ConstF(
      ps.reference_points_cam, {num_cams, nq, 1, 1, 1, nz, 2}, "sca_ref_cam");
  std::string locs = b.Op("Add", {ref_const, off}, prefix + ".locs_zsplit");
  std::string s6 = b.ShapeConst({num_cams, nq, nh, nl, np_, 2});
  locs = b.Op("Reshape", {locs, s6}, prefix + ".locs");
  std::string sampled =
      MsDeformAttnSample(b, value_proj, ss, locs, aw_expanded, num_cams, nq, nh,
                         hd, nl, np_, prefix + ".msda");
  std::string mask_const =
      b.ConstF(ps.mask_any, {num_cams, nq, 1}, "sca_mask_any");
  std::string masked = b.Op("Mul", {sampled, mask_const}, prefix + ".masked");
  std::string summed =
      ReduceSum(b, masked, {0}, 0, prefix + ".summed_over_cams");
  std::string count_const = b.ConstF(ps.count, {nq, 1}, "sca_count");
  std::string slots = b.Op("Div", {summed, count_const}, prefix + ".slots");
  std::string projected =
      LinearW(c, slots, prefix + ".output_proj", prefix + ".output_proj");
  return b.Op("Add", {projected, inp_residual}, prefix);
}

std::string CustomMsDeformableAttention(
    Ctx& c, const std::string& query_in, const std::string& query_pos,
    const std::string& value, const std::string& prefix, int64_t nq,
    int64_t num_value, int64_t embed_dims,
    const std::vector<std::array<int64_t, 2>>& ss,
    const std::string& reference_points) {
  Builder& b = c.b;
  const int64_t nh = kNumHeads, nl = 1, np_ = kDecoderNumPoints;
  const int64_t hd = FloorDiv(embed_dims, nh);
  const std::string identity = query_in;
  std::string query = b.Op("Add", {query_in, query_pos}, prefix + ".query_pos");
  std::string value_proj =
      LinearW(c, value, prefix + ".value_proj", prefix + ".value_proj");
  std::string s0 = b.ShapeConst({1, num_value, nh, hd});
  value_proj = b.Op("Reshape", {value_proj, s0}, prefix + ".value_r");
  std::string off_raw =
      LinearW(c, query, prefix + ".sampling_offsets", prefix + ".offsets");
  std::string aw_raw =
      LinearW(c, query, prefix + ".attention_weights", prefix + ".aw");
  std::string s1 = b.ShapeConst({1, nq, nh, nl, np_, 2});
  std::string off = b.Op("Reshape", {off_raw, s1}, prefix + ".off_r");
  std::string s2 = b.ShapeConst({1, nq, nh, nl * np_});
  std::string aw = b.Op("Reshape", {aw_raw, s2}, prefix + ".aw_r0");
  aw = Softmax(b, aw, -1, prefix + ".aw_softmax");
  std::string s3 = b.ShapeConst({1, nq, nh, nl, np_});
  aw = b.Op("Reshape", {aw, s3}, prefix + ".aw_r1");
  std::vector<float> normv;
  for (const auto& s : ss) {
    normv.push_back(static_cast<float>(s[1]));
    normv.push_back(static_cast<float>(s[0]));
  }
  std::string norm = b.ConstF(normv, {1, 1, 1, nl, 1, 2}, "dec_offset_norm");
  std::string s4 = b.ShapeConst({1, nq, 1, nl, 1, 2});
  std::string ref = b.Op("Reshape", {reference_points, s4}, prefix + ".ref_r");
  std::string off_norm = b.Op("Div", {off, norm}, prefix + ".off_norm");
  std::string locs = b.Op("Add", {ref, off_norm}, prefix + ".locs");
  std::string sampled = MsDeformAttnSample(b, value_proj, ss, locs, aw, 1, nq,
                                           nh, hd, nl, np_, prefix + ".msda");
  sampled = Squeeze(b, sampled, {0}, prefix + ".sampled_sq");
  std::string projected =
      LinearW(c, sampled, prefix + ".output_proj", prefix + ".output_proj");
  return b.Op("Add", {projected, identity}, prefix);
}

std::vector<float> RowsOf(const std::vector<float>& a, const Ints& dims,
                          int64_t part, int64_t parts, Ints* out_dims) {
  if (dims.empty() || dims[0] % parts != 0) {
    throw std::invalid_argument(
        "array split does not result in an equal division");
  }
  size_t row = 1;
  for (size_t i = 1; i < dims.size(); ++i) row *= static_cast<size_t>(dims[i]);
  const auto rows = static_cast<size_t>(dims[0] / parts);
  *out_dims = dims;
  (*out_dims)[0] = dims[0] / parts;
  const auto begin = a.begin() + static_cast<std::ptrdiff_t>(
                                     static_cast<size_t>(part) * rows * row);
  return std::vector<float>(begin,
                            begin + static_cast<std::ptrdiff_t>(rows * row));
}

std::string MultiheadSelfAttention(Ctx& c, const std::string& query,
                                   const std::string& query_pos,
                                   const std::string& prefix, int64_t nq,
                                   int64_t embed_dims, int64_t nh) {
  Builder& b = c.b;
  const int64_t hd = FloorDiv(embed_dims, nh);
  auto in_w = c.w.Read(prefix + ".in_proj_weight");
  auto in_b = c.w.Read(prefix + ".in_proj_bias");
  Ints dwq, dwk, dwv, dbq, dbk, dbv;
  auto wq = RowsOf(in_w.second, in_w.first, 0, 3, &dwq);
  auto wk = RowsOf(in_w.second, in_w.first, 1, 3, &dwk);
  auto wv = RowsOf(in_w.second, in_w.first, 2, 3, &dwv);
  auto bq = RowsOf(in_b.second, in_b.first, 0, 3, &dbq);
  auto bk = RowsOf(in_b.second, in_b.first, 1, 3, &dbk);
  auto bv = RowsOf(in_b.second, in_b.first, 2, 3, &dbv);

  const std::string identity = query;
  std::string qk_input = b.Op("Add", {query, query_pos}, prefix + ".qk_in");
  std::string cwq = b.ConstF(wq, dwq, "mha_wq");
  std::string cbq = b.ConstF(bq, dbq, "mha_bq");
  std::string q = Linear(b, qk_input, cwq, &cbq, prefix + ".q");
  std::string cwk = b.ConstF(wk, dwk, "mha_wk");
  std::string cbk = b.ConstF(bk, dbk, "mha_bk");
  std::string k = Linear(b, qk_input, cwk, &cbk, prefix + ".k");
  std::string cwv = b.ConstF(wv, dwv, "mha_wv");
  std::string cbv = b.ConstF(bv, dbv, "mha_bv");
  std::string v = Linear(b, query, cwv, &cbv, prefix + ".v");
  auto split_heads = [&](const std::string& t, const std::string& name) {
    std::string s = b.ShapeConst({nq, nh, hd});
    std::string r = b.Op("Reshape", {t, s}, prefix + "." + name + "_r");
    return b.Op("Transpose", {r}, prefix + "." + name + "_t",
                {AttrInts("perm", {1, 0, 2})});
  };
  std::string qh = split_heads(q, "q");
  std::string kh = split_heads(k, "k");
  std::string vh = split_heads(v, "v");
  std::string inv_sqrt_d =
      b.ScalarF(1.0 / std::sqrt(static_cast<double>(hd)), "mha_scale");
  std::string kt =
      b.Op("Transpose", {kh}, prefix + ".k_t2", {AttrInts("perm", {0, 2, 1})});
  std::string scores = b.Op("MatMul", {qh, kt}, prefix + ".scores");
  scores = b.Op("Mul", {scores, inv_sqrt_d}, prefix + ".scores_scaled");
  std::string attn = Softmax(b, scores, -1, prefix + ".softmax");
  std::string out = b.Op("MatMul", {attn, vh}, prefix + ".attn_out");
  out = b.Op("Transpose", {out}, prefix + ".out_t",
             {AttrInts("perm", {1, 0, 2})});
  std::string s = b.ShapeConst({nq, embed_dims});
  out = b.Op("Reshape", {out, s}, prefix + ".out_r");
  auto ow = c.w.Read(prefix + ".out_proj.weight");
  auto ob = c.w.Read(prefix + ".out_proj.bias");
  std::string cow = b.ConstF(ow.second, ow.first, "mha_out_w");
  std::string cob = b.ConstF(ob.second, ob.first, "mha_out_b");
  out = Linear(b, out, cow, &cob, prefix + ".out_proj");
  return b.Op("Add", {out, identity}, prefix);
}

std::string Ffn(Ctx& c, const std::string& x, const std::string& prefix) {
  Builder& b = c.b;
  const std::string identity = x;
  std::string h = LinearW(c, x, prefix + ".layers.0.0", prefix + ".fc1");
  h = Relu(b, h, prefix + ".relu");
  h = LinearW(c, h, prefix + ".layers.1", prefix + ".fc2");
  return b.Op("Add", {h, identity}, prefix);
}

std::string BevFormerLayer(Ctx& c, const std::string& query,
                           const std::string& value, const std::string& bev_pos,
                           const std::string& lp, int64_t nq,
                           int64_t embed_dims, int64_t bev_h, int64_t bev_w,
                           const std::vector<std::array<int64_t, 2>>& ss,
                           const PointSampling& ps, int64_t num_cams) {
  std::string q =
      TemporalSelfAttention(c, query, bev_pos, lp + ".attentions.0", nq,
                            embed_dims, kNumHeads, kTsaNumPoints, bev_h, bev_w);
  q = LayerNormLastDimW(c, q, lp + ".norms.0", lp + ".norm0");
  q = SpatialCrossAttention(c, q, bev_pos, value, lp + ".attentions.1", nq,
                            num_cams, embed_dims, ss, ps);
  q = LayerNormLastDimW(c, q, lp + ".norms.1", lp + ".norm1");
  q = Ffn(c, q, lp + ".ffns.0");
  return LayerNormLastDimW(c, q, lp + ".norms.2", lp + ".norm2");
}

std::string DetrDecoderLayer(Ctx& c, const std::string& query,
                             const std::string& query_pos,
                             const std::string& value, const std::string& lp,
                             int64_t nq, int64_t num_value, int64_t embed_dims,
                             const std::vector<std::array<int64_t, 2>>& ss,
                             const std::string& reference_points) {
  std::string q =
      MultiheadSelfAttention(c, query, query_pos, lp + ".attentions.0.attn", nq,
                             embed_dims, kNumHeads);
  q = LayerNormLastDimW(c, q, lp + ".norms.0", lp + ".norm0");
  q = CustomMsDeformableAttention(c, q, query_pos, value, lp + ".attentions.1",
                                  nq, num_value, embed_dims, ss,
                                  reference_points);
  q = LayerNormLastDimW(c, q, lp + ".norms.1", lp + ".norm1");
  q = Ffn(c, q, lp + ".ffns.0");
  return LayerNormLastDimW(c, q, lp + ".norms.2", lp + ".norm2");
}

std::string InverseSigmoid(Builder& b, const std::string& x_in,
                           const std::string& prefix) {
  std::string zero = b.ScalarF(0.0, "isig_zero");
  std::string one = b.ScalarF(1.0, "isig_one");
  std::string eps_c = b.ScalarF(1e-5, "isig_eps");
  std::string x = b.Op("Clip", {x_in, zero, one}, prefix + ".clip01");
  std::string x1 = b.Op("Max", {x, eps_c}, prefix + ".x1");
  std::string omx = b.Op("Sub", {one, x}, prefix + ".1mx");
  std::string x2 = b.Op("Max", {omx, eps_c}, prefix + ".x2");
  std::string ratio = b.Op("Div", {x1, x2}, prefix + ".ratio");
  return b.Op("Log", {ratio}, prefix);
}

std::string RegBranch(Ctx& c, const std::string& x, const std::string& prefix) {
  std::string h = x;
  for (int i = 0; i < 2; ++i) {
    h = LinearW(c, h, prefix + "." + std::to_string(2 * i),
                prefix + ".fc" + std::to_string(i));
    h = Relu(c.b, h, prefix + ".relu" + std::to_string(i));
  }
  return LinearW(c, h, prefix + ".4", prefix + ".fc_out");
}

std::string ClsBranch(Ctx& c, const std::string& x, const std::string& prefix) {
  std::string h = x;
  for (int i = 0; i < 2; ++i) {
    const std::string si = std::to_string(i);
    h = LinearW(c, h, prefix + "." + std::to_string(3 * i),
                prefix + ".fc" + si);
    h = LayerNormLastDimW(c, h, prefix + "." + std::to_string(3 * i + 1),
                          prefix + ".ln" + si);
    h = Relu(c.b, h, prefix + ".relu" + si);
  }
  return LinearW(c, h, prefix + ".6", prefix + ".fc_out");
}

struct DecoderOut {
  std::vector<std::string> hs, reg_out, new_ref;
};

DecoderOut DetectionTransformerDecoder(
    Ctx& c, const std::string& query, const std::string& query_pos,
    const std::string& value, const std::string& init_reference_points,
    const std::string& prefix, int64_t num_layers, int64_t nq,
    int64_t num_value, int64_t embed_dims,
    const std::vector<std::array<int64_t, 2>>& ss) {
  Builder& b = c.b;
  DecoderOut r;
  std::string output = query;
  std::string reference_points = init_reference_points;
  for (int64_t lid = 0; lid < num_layers; ++lid) {
    const std::string sl = std::to_string(lid);
    std::string ref_input =
        SliceLastDim(b, reference_points, 0, 2, prefix + ".ref_xy." + sl);
    output =
        DetrDecoderLayer(c, output, query_pos, value, prefix + ".layers." + sl,
                         nq, num_value, embed_dims, ss, ref_input);
    std::string tmp = RegBranch(c, output, prefix + ".reg_branches." + sl);
    std::string ref_sig_inv =
        InverseSigmoid(b, reference_points, prefix + ".ref_isig." + sl);
    std::string a = SliceLastDim(b, tmp, 0, 2, prefix + ".tmp_xy." + sl);
    std::string a2 =
        SliceLastDim(b, ref_sig_inv, 0, 2, prefix + ".ref_isig_xy." + sl);
    std::string new_xy = b.Op("Add", {a, a2}, prefix + ".new_xy." + sl);
    std::string z1 = SliceLastDim(b, tmp, 4, 5, prefix + ".tmp_z." + sl);
    std::string z2 =
        SliceLastDim(b, ref_sig_inv, 2, 3, prefix + ".ref_isig_z." + sl);
    std::string new_z = b.Op("Add", {z1, z2}, prefix + ".new_z." + sl);
    std::string new_ref =
        b.Op("Concat", {new_xy, new_z}, prefix + ".new_ref_cat." + sl,
             {AttrInt("axis", -1)});
    reference_points = Sigmoid(b, new_ref, prefix + ".new_ref_sig." + sl);
    r.hs.push_back(output);
    r.reg_out.push_back(tmp);
    r.new_ref.push_back(reference_points);
  }
  return r;
}

std::pair<std::vector<std::string>, std::vector<std::string>>
DetectionHeadOutputs(Ctx& c, const DecoderOut& dec, const std::string& prefix,
                     const std::vector<double>& pc) {
  Builder& b = c.b;
  const double scale[3] = {pc[3] - pc[0], pc[4] - pc[1], pc[5] - pc[2]};
  const double offset[3] = {pc[0], pc[1], pc[2]};
  std::vector<std::string> all_cls, all_bbox;
  for (size_t lvl = 0; lvl < dec.hs.size(); ++lvl) {
    const std::string sl = std::to_string(lvl);
    std::string cls = ClsBranch(c, dec.hs[lvl], prefix + ".cls_branches." + sl);
    std::vector<std::string> scaled;
    for (int i = 0; i < 3; ++i) {
      const std::string si = std::to_string(i);
      std::string v = SliceLastDim(b, dec.new_ref[lvl], i, i + 1,
                                   prefix + ".xyz" + si + "." + sl);
      std::string scale_c = b.ScalarF(scale[i], "det_scale");
      std::string offset_c = b.ScalarF(offset[i], "det_offset");
      std::string m =
          b.Op("Mul", {v, scale_c}, prefix + ".xyz" + si + "_s." + sl);
      scaled.push_back(
          b.Op("Add", {m, offset_c}, prefix + ".xyz" + si + "_o." + sl));
    }
    std::string mid =
        SliceLastDim(b, dec.reg_out[lvl], 2, 4, prefix + ".mid." + sl);
    std::string tail =
        SliceLastDim(b, dec.reg_out[lvl], 5, 10, prefix + ".tail." + sl);
    std::string box =
        b.Op("Concat", {scaled[0], scaled[1], mid, scaled[2], tail},
             prefix + ".box." + sl, {AttrInt("axis", -1)});
    all_cls.push_back(cls);
    all_bbox.push_back(box);
  }
  return {all_cls, all_bbox};
}

std::string Atan2(Builder& b, const std::string& y, const std::string& x,
                  const std::string& prefix) {
  std::string eps = b.ScalarF(1e-7, "atan2_eps");
  std::string two = b.ScalarF(2.0, "atan2_two");
  std::string x2 = b.Op("Mul", {x, x}, prefix + ".x2");
  std::string y2 = b.Op("Mul", {y, y}, prefix + ".y2");
  std::string r2 = b.Op("Add", {x2, y2}, prefix + ".r2");
  std::string r = b.Op("Sqrt", {r2}, prefix + ".r");
  std::string rpx = b.Op("Add", {r, x}, prefix + ".rpx");
  std::string denom = b.Op("Add", {rpx, eps}, prefix + ".denom");
  std::string ratio = b.Op("Div", {y, denom}, prefix + ".ratio");
  std::string atan = b.Op("Atan", {ratio}, prefix + ".atan");
  return b.Op("Mul", {atan, two}, prefix);
}

std::string DenormalizeBbox(Builder& b, const std::string& boxes,
                            const std::string& prefix) {
  std::string rot_sine = SliceLastDim(b, boxes, 6, 7, prefix + ".rot_sin");
  std::string rot_cosine = SliceLastDim(b, boxes, 7, 8, prefix + ".rot_cos");
  std::string rot = Atan2(b, rot_sine, rot_cosine, prefix + ".atan2");
  std::string cx = SliceLastDim(b, boxes, 0, 1, prefix + ".cx");
  std::string cy = SliceLastDim(b, boxes, 1, 2, prefix + ".cy");
  std::string cz = SliceLastDim(b, boxes, 4, 5, prefix + ".cz");
  std::string wl = SliceLastDim(b, boxes, 2, 3, prefix + ".w_log");
  std::string w = b.Op("Exp", {wl}, prefix + ".w");
  std::string ll = SliceLastDim(b, boxes, 3, 4, prefix + ".l_log");
  std::string length = b.Op("Exp", {ll}, prefix + ".l");
  std::string hl = SliceLastDim(b, boxes, 5, 6, prefix + ".h_log");
  std::string h = b.Op("Exp", {hl}, prefix + ".h");
  std::string vx = SliceLastDim(b, boxes, 8, 9, prefix + ".vx");
  std::string vy = SliceLastDim(b, boxes, 9, 10, prefix + ".vy");
  return b.Op("Concat", {cx, cy, cz, w, length, h, rot, vx, vy}, prefix,
              {AttrInt("axis", -1)});
}

std::array<std::string, 4> NmsFreeDecode(Builder& b, const std::string& cls,
                                         const std::string& bbox,
                                         const std::string& prefix,
                                         int64_t num_classes, int64_t max_num,
                                         const std::vector<double>& pcr) {
  std::string scores_sig = Sigmoid(b, cls, prefix + ".sig");
  std::string s = b.ShapeConst({-1});
  std::string flat = b.Op("Reshape", {scores_sig, s}, prefix + ".flat");
  std::string values_name = b.Name(prefix + ".topk_values");
  std::string indices_name = b.Name(prefix + ".topk_indices");
  std::string k = b.ConstI({max_num}, "topk_k");
  b.AddNode("TopK", {flat, k}, {values_name, indices_name},
            {AttrInt("axis", -1), AttrInt("largest", 1), AttrInt("sorted", 1)});
  std::string ncc = b.ConstI({num_classes}, Ints{}, "nfc_num_classes");
  std::string labels = b.Op("Mod", {indices_name, ncc}, prefix + ".labels");
  std::string bbox_index =
      b.Op("Div", {indices_name, ncc}, prefix + ".bbox_index");
  std::string gathered = b.Op("Gather", {bbox, bbox_index},
                              prefix + ".gathered_boxes", {AttrInt("axis", 0)});
  std::string final_boxes = DenormalizeBbox(b, gathered, prefix + ".denorm");
  std::vector<float> lo, hi;
  for (size_t i = 0; i < pcr.size(); ++i) {
    (i < 3 ? lo : hi).push_back(static_cast<float>(pcr[i]));
  }
  std::string pcr_lo =
      b.ConstF(lo, {static_cast<int64_t>(lo.size())}, "pcr_lo");
  std::string pcr_hi =
      b.ConstF(hi, {static_cast<int64_t>(hi.size())}, "pcr_hi");
  std::string centers = SliceLastDim(b, final_boxes, 0, 3, prefix + ".centers");
  std::string ge_lo =
      b.Op("GreaterOrEqual", {centers, pcr_lo}, prefix + ".ge_lo");
  std::string le_hi = b.Op("LessOrEqual", {centers, pcr_hi}, prefix + ".le_hi");
  std::string vpa = b.Op("And", {ge_lo, le_hi}, prefix + ".valid_axis");
  std::string vi = b.Op("Cast", {vpa}, prefix + ".valid_axis_i",
                        {AttrInt("to", onnx::TensorProto::INT32)});
  std::string vmin = Reduce(b, "ReduceMin", vi, {-1}, 1, prefix + ".valid_min");
  std::string valid = Squeeze(b, vmin, {-1}, prefix + ".valid");
  return {values_name, labels, final_boxes, valid};
}

// ---------------------------------------------------------------------------
// Occupancy branch.

std::string ResidualStage3d(Ctx& c, const std::string& x_in,
                            const std::string& prefix, int64_t in_channels,
                            int64_t out_channels, const Ints& stride,
                            int64_t num_blocks) {
  Builder& b = c.b;
  std::string x = x_in;
  for (int64_t i = 0; i < num_blocks; ++i) {
    const std::string p = prefix + ".blocks." + std::to_string(i);
    const int64_t block_in = i == 0 ? in_channels : out_channels;
    const Ints block_stride = i == 0 ? stride : Ints{1, 1, 1};
    std::string identity = x;
    std::string w1 = c.D(p + ".conv1.weight");
    std::string h =
        Conv(b, x, w1, nullptr, p + ".conv1", block_stride, {1, 1, 1});
    h = BatchNormW(c, h, p + ".norm1", p + ".norm1");
    h = Relu(b, h, p + ".relu1");
    std::string w2 = c.D(p + ".conv2.weight");
    h = Conv(b, h, w2, nullptr, p + ".conv2", {1, 1, 1}, {1, 1, 1});
    h = BatchNormW(c, h, p + ".norm2", p + ".norm2");
    if (block_stride != Ints{1, 1, 1} || block_in != out_channels) {
      std::string wd = c.D(p + ".downsample.0.weight");
      identity =
          Conv(b, x, wd, nullptr, p + ".down_conv", block_stride, {0, 0, 0});
      identity = BatchNormW(c, identity, p + ".downsample.1", p + ".down_bn");
    }
    std::string resid = b.Op("Add", {h, identity}, p + ".resid");
    x = Relu(b, resid, p + ".relu2");
  }
  return x;
}

std::string OccVoxelUnetRefiner(Ctx& c, const std::string& x,
                                const std::string& prefix, int64_t in_channels,
                                int64_t out_channels, int64_t batch,
                                int64_t in_d, int64_t in_h, int64_t in_w) {
  Builder& b = c.b;
  const int64_t c0 = std::max<int64_t>(64, out_channels * 2);
  const int64_t c1 = c0 * 2, c2 = c0 * 4, c3 = c0 * 6;
  const int64_t h1 = FloorDiv(in_h, 2), w1 = FloorDiv(in_w, 2);
  const int64_t h2 = FloorDiv(h1, 2), w2 = FloorDiv(w1, 2);
  std::string skip0 = ResidualStage3d(c, x, prefix + ".input_proj", in_channels,
                                      c0, {1, 1, 1}, 2);
  std::string skip1 =
      ResidualStage3d(c, skip0, prefix + ".enc1", c0, c1, {1, 2, 2}, 2);
  std::string skip2 =
      ResidualStage3d(c, skip1, prefix + ".enc2", c1, c2, {1, 2, 2}, 2);
  std::string h =
      ResidualStage3d(c, skip2, prefix + ".enc3", c2, c3, {1, 2, 2}, 2);
  h = ResidualStage3d(c, h, prefix + ".bottleneck", c3, c3, {1, 1, 1}, 2);
  auto upsample_to = [&](const std::string& t, int64_t ch, int64_t d,
                         int64_t hh, int64_t ww, const std::string& name) {
    return ResizeToShape(b, t, {batch, ch, d, hh, ww}, false,
                         prefix + "." + name);
  };
  h = upsample_to(h, c3, in_d, h2, w2, "up2");
  std::string cat =
      b.Op("Concat", {h, skip2}, prefix + ".cat2", {AttrInt("axis", 1)});
  h = ResidualStage3d(c, cat, prefix + ".dec2", c3 + c2, c2, {1, 1, 1}, 2);
  h = upsample_to(h, c2, in_d, h1, w1, "up1");
  cat = b.Op("Concat", {h, skip1}, prefix + ".cat1", {AttrInt("axis", 1)});
  h = ResidualStage3d(c, cat, prefix + ".dec1", c2 + c1, c1, {1, 1, 1}, 2);
  h = upsample_to(h, c1, in_d, in_h, in_w, "up0");
  cat = b.Op("Concat", {h, skip0}, prefix + ".cat0", {AttrInt("axis", 1)});
  h = ResidualStage3d(c, cat, prefix + ".dec0", c1 + c0, c0, {1, 1, 1}, 2);
  h = ResidualStage3d(c, h, prefix + ".out_block", c0, c0, {1, 1, 1}, 2);
  std::string w = c.D(prefix + ".out_proj.0.weight");
  h = Conv(b, h, w, nullptr, prefix + ".out_conv", {1, 1, 1}, {1, 1, 1});
  h = BatchNormW(c, h, prefix + ".out_proj.1", prefix + ".out_bn");
  return Relu(b, h, prefix + ".out_relu");
}

std::string OccupancyBranch(Ctx& c, const std::string& bev_feat_ego,
                            const std::string& uvtr_occ_feat,
                            const std::string& prefix, int64_t embed_dims,
                            int64_t bev_h, int64_t bev_w, int64_t occ_pillar_h,
                            int64_t occ_dim, const OccGrid& grid) {
  Builder& b = c.b;
  const int64_t middle_dims = FloorDiv(embed_dims, occ_pillar_h);
  std::string grid_c =
      b.ConstF(grid.grid, {1, grid.target_d, grid.target_h, grid.target_w, 3},
               "occ_grid");
  std::string s = b.ShapeConst({1, middle_dims, occ_pillar_h, bev_h, bev_w});
  std::string bev_vol = b.Op("Reshape", {bev_feat_ego, s}, prefix + ".bev_vol");
  std::string bev_feat =
      GridSample(b, bev_vol, grid_c, prefix + ".bev_sample", true);
  std::string uvtr_vol = Unsqueeze(b, uvtr_occ_feat, {0}, prefix + ".uvtr_vol");
  std::string uvtr_feat =
      GridSample(b, uvtr_vol, grid_c, prefix + ".uvtr_sample", true);
  std::string pw = c.D(prefix + ".uvtr_occ_proj.weight");
  std::string pb = c.D(prefix + ".uvtr_occ_proj.bias");
  std::string uvtr_proj =
      Conv(b, uvtr_feat, pw, &pb, prefix + ".uvtr_proj", {1, 1, 1}, {0, 0, 0});
  std::string cat = b.Op("Concat", {bev_feat, uvtr_proj}, prefix + ".fuse_cat",
                         {AttrInt("axis", 1)});
  // _conv_module_3d(norm="bn", act=True, bias=False)
  const std::string fp = prefix + ".uvtr_occ_fuse";
  std::string fw = c.D(fp + ".conv.weight");
  std::string fused =
      Conv(b, cat, fw, nullptr, fp + ".conv", {1, 1, 1}, {0, 0, 0});
  fused = BatchNormW(c, fused, fp + ".bn", fp + ".bn");
  fused = Relu(b, fused, fp + ".act");
  bev_feat = b.Op("Add", {bev_feat, fused}, prefix + ".fused");
  std::string occ_feat = OccVoxelUnetRefiner(
      c, bev_feat, prefix + ".occ_decoder", middle_dims, occ_dim, 1,
      grid.target_d, grid.target_h, grid.target_w);
  occ_feat = Squeeze(b, occ_feat, {0}, prefix + ".occ_feat_unbatched");
  occ_feat = b.Op("Transpose", {occ_feat}, prefix + ".occ_feat_t",
                  {AttrInts("perm", {3, 2, 1, 0})});
  std::string h1 =
      LinearW(c, occ_feat, prefix + ".occ_pred_head.0", prefix + ".pred_fc1");
  h1 = b.Op("Softplus", {h1}, prefix + ".pred_softplus");
  return LinearW(c, h1, prefix + ".occ_pred_head.2", prefix + ".pred_fc2");
}

// ---------------------------------------------------------------------------
// Map segmentation branch.

std::string MapSegEncode(Ctx& c, const std::string& x,
                         const std::string& prefix) {
  Builder& b = c.b;
  auto block = [&](const std::string& in, const std::string& p, int64_t planes,
                   int64_t stride, bool has_down) {
    return BasicBlock2dNamedGn(c, in, p, planes, std::min<int64_t>(32, planes),
                               stride, has_down, "bn");
  };
  auto make_layer = [&](const std::string& in, int64_t in_planes,
                        int64_t planes, int64_t blocks, int64_t stride,
                        const std::string& name) {
    const bool has_down = stride != 1 || in_planes != planes;
    std::string h =
        block(in, prefix + "." + name + ".0", planes, stride, has_down);
    for (int64_t i = 1; i < blocks; ++i) {
      h = block(h, prefix + "." + name + "." + std::to_string(i), planes, 1,
                false);
    }
    return h;
  };
  std::string w = c.D(prefix + ".conv1.weight");
  std::string h = Conv(b, x, w, nullptr, prefix + ".conv1", {2, 2}, {3, 3});
  h = GroupNormW(c, h, prefix + ".bn1", 32, 64, prefix + ".bn1");
  h = Relu(b, h, prefix + ".relu");
  std::string x1 = make_layer(h, 64, 64, 2, 1, "layer1");
  h = make_layer(x1, 64, 128, 2, 2, "layer2");
  std::string x2 = make_layer(h, 128, 256, 2, 2, "layer3");

  std::string up = UpsampleBilinear(b, x2, 4.0, true, prefix + ".up1.up");
  std::string cat =
      b.Op("Concat", {x1, up}, prefix + ".up1.cat", {AttrInt("axis", 1)});
  w = c.D(prefix + ".up1.conv.0.weight");
  h = Conv(b, cat, w, nullptr, prefix + ".up1.conv0", {1, 1}, {1, 1});
  h = GroupNormW(c, h, prefix + ".up1.conv.1", 32, 256, prefix + ".up1.gn0");
  h = Relu(b, h, prefix + ".up1.relu0");
  w = c.D(prefix + ".up1.conv.3.weight");
  h = Conv(b, h, w, nullptr, prefix + ".up1.conv3", {1, 1}, {1, 1});
  h = GroupNormW(c, h, prefix + ".up1.conv.4", 32, 256, prefix + ".up1.gn1");
  h = Relu(b, h, prefix + ".up1.relu1");

  h = UpsampleBilinear(b, h, 2.0, true, prefix + ".up2.up");
  w = c.D(prefix + ".up2.1.weight");
  h = Conv(b, h, w, nullptr, prefix + ".up2.conv0", {1, 1}, {1, 1});
  h = GroupNormW(c, h, prefix + ".up2.2", 32, 128, prefix + ".up2.gn0");
  h = Relu(b, h, prefix + ".up2.relu0");
  w = c.D(prefix + ".up2.4.weight");
  std::string bias = c.D(prefix + ".up2.4.bias");
  return Conv(b, h, w, &bias, prefix + ".up2.conv_out", {1, 1}, {0, 0});
}

std::string MapSegmentationBranch(Ctx& c, const std::string& bev_feat_ego,
                                  const std::string& prefix,
                                  const SlicerGrid& grid) {
  Builder& b = c.b;
  std::string grid_c =
      b.ConstF(grid.grid, {1, grid.map_h, grid.map_w, 2}, "map_slicer_grid");
  std::string batched = Unsqueeze(b, bev_feat_ego, {0}, prefix + ".batched");
  std::string cropped = GridSample(b, batched, grid_c, prefix + ".crop", true);
  std::string logits = MapSegEncode(c, cropped, prefix + ".seg_decoder");
  return Squeeze(b, logits, {0}, prefix + ".unbatched");
}

std::string UvtrVoxelToBevTokens(Ctx& c, const std::string& voxel_space,
                                 const std::string& prefix, int64_t embed_dims,
                                 int64_t occ_pillar_h, int64_t bev_h,
                                 int64_t bev_w) {
  Builder& b = c.b;
  std::string s0 = b.ShapeConst({1, embed_dims * occ_pillar_h, bev_h, bev_w});
  std::string merged = b.Op("Reshape", {voxel_space, s0}, prefix + ".merged");
  std::string w = c.D(prefix + ".weight");
  std::string bias = c.D(prefix + ".bias");
  std::string proj =
      Conv(b, merged, w, &bias, prefix + ".proj", {1, 1}, {0, 0});
  proj = Squeeze(b, proj, {0}, prefix + ".unbatched");
  proj =
      b.Op("Transpose", {proj}, prefix + ".hwc", {AttrInts("perm", {1, 2, 0})});
  std::string s1 = b.ShapeConst({bev_h * bev_w, embed_dims});
  return b.Op("Reshape", {proj, s1}, prefix);
}

// 4x4 inverse by Gauss-Jordan elimination with partial pivoting.
std::array<double, 16> Inverse4(const double* m) {
  double a[4][8];
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      a[i][j] = m[i * 4 + j];
      a[i][j + 4] = i == j ? 1.0 : 0.0;
    }
  }
  for (int col = 0; col < 4; ++col) {
    int piv = col;
    for (int r = col + 1; r < 4; ++r) {
      if (std::fabs(a[r][col]) > std::fabs(a[piv][col])) piv = r;
    }
    if (a[piv][col] == 0.0 || !std::isfinite(a[piv][col])) {
      throw std::invalid_argument("calibration matrix is singular");
    }
    if (piv != col) {
      for (int j = 0; j < 8; ++j) std::swap(a[piv][j], a[col][j]);
    }
    const double inv = 1.0 / a[col][col];
    for (int j = 0; j < 8; ++j) a[col][j] *= inv;
    for (int r = 0; r < 4; ++r) {
      if (r == col) continue;
      const double f = a[r][col];
      for (int j = 0; j < 8; ++j) a[r][j] -= f * a[col][j];
    }
  }
  std::array<double, 16> out{};
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j)
      out[static_cast<size_t>(i * 4 + j)] = a[i][j + 4];
  }
  return out;
}

void MatMul4(const double* a, const double* b, double* out) {
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      double s = 0.0;
      for (int k = 0; k < 4; ++k) s += a[i * 4 + k] * b[k * 4 + j];
      out[i * 4 + j] = s;
    }
  }
}

}  // namespace

std::pair<std::vector<double>, std::vector<double>> ComposeQwenDriveCalibration(
    const std::vector<double>& lidar2img, const std::vector<double>& lidar2ego,
    int64_t num_cams) {
  if (num_cams < 1 || lidar2img.size() != static_cast<size_t>(num_cams) * 16 ||
      lidar2ego.size() != 16) {
    throw std::invalid_argument(
        "lidar2img must hold num_cams * 16 values and lidar2ego 16");
  }
  const auto inv_l2e = Inverse4(lidar2ego.data());
  std::vector<double> ego2img(lidar2img.size()), img2ego(lidar2img.size());
  for (int64_t c = 0; c < num_cams; ++c) {
    const double* l2i = &lidar2img[static_cast<size_t>(c * 16)];
    MatMul4(l2i, inv_l2e.data(), &ego2img[static_cast<size_t>(c * 16)]);
    const auto inv_l2i = Inverse4(l2i);
    MatMul4(lidar2ego.data(), inv_l2i.data(),
            &img2ego[static_cast<size_t>(c * 16)]);
  }
  return {ego2img, img2ego};
}

onnx::ModelProto ReconstructQwenDrivePerception(
    const std::string& config_json, const onnx::ModelProto& weights,
    const QwenDrivePerceptionGeometry& geo,
    std::vector<std::string>* declared) {
  const json::Value config = json::Parse(config_json);
  if (!config.is_object()) {
    throw std::invalid_argument("config must be a JSON object");
  }
  {
    const json::Value* mt = Find(config, "model_type");
    if (mt == nullptr || !mt->is_string() ||
        mt->AsString() != "qwen_drive_perception") {
      throw UnsupportedArchitectureError("model_type=" + PyRepr(mt) +
                                         ", expected 'qwen_drive_perception'");
    }
  }
  const int64_t num_cams = geo.num_cams;
  if (num_cams < 1 ||
      geo.ego2img.size() != static_cast<size_t>(num_cams) * 16 ||
      geo.img2ego.size() != static_cast<size_t>(num_cams) * 16) {
    throw std::invalid_argument(
        "ego2img / img2ego must each hold num_cams * 16 values");
  }

  Builder b;
  Weights weights_table(weights, &b, declared);
  Ctx c{b, weights_table};

  const int64_t llm_dim = GetInt(config, "llm_dim");
  const int64_t vit_dim = GetInt(config, "vit_dim");
  const int64_t embed_dim = GetInt(config, "embed_dim");
  const int64_t bev_h = GetInt(config, "bev_h");
  const int64_t bev_w = GetInt(config, "bev_w");
  const int64_t occ_pillar_h = GetInt(config, "occ_pillar_h");
  const int64_t occ_dim = GetInt(config, "occ_dim");
  const int64_t num_query = GetInt(config, "num_query");
  GetInt(config, "code_size");
  const int64_t det_num_classes = GetInt(config, "det_num_classes");
  const int64_t occ_num_classes = GetInt(config, "occ_num_classes");
  const int64_t map_num_classes = GetInt(config, "map_num_classes");
  const int64_t num_encoder_layers = GetInt(config, "num_encoder_layers");
  const int64_t num_decoder_layers = GetInt(config, "num_decoder_layers");
  const auto det_pc_range = GetFloats(config, "det_pc_range", 6);
  const auto det_voxel_size = GetFloats(config, "det_voxel_size", 2);
  const auto occ_pc_range = GetFloats(config, "nuscenes_occ_pc_range", 6);
  const auto occ_voxel_size = GetFloats(config, "nuscenes_occ_voxel_size", 2);
  const auto frustum_range = GetFloats(config, "frustum_range", 6);
  const auto frustum_size = GetFloats(config, "frustum_size", 3);
  const auto map_xbound = GetFloats(config, "map_xbound", 3);
  const auto map_ybound = GetFloats(config, "map_ybound", 3);
  std::vector<double> post_center_range(std::begin(kDefaultPostCenterRange),
                                        std::end(kDefaultPostCenterRange));
  if (Find(config, "post_center_range") != nullptr) {
    post_center_range = GetFloats(config, "post_center_range", 0);
  }
  int64_t max_num_boxes = kDefaultMaxNumBoxes;
  if (const json::Value* v = Find(config, "max_num_boxes")) {
    max_num_boxes = PyInt(*v, "max_num_boxes");
  }

  const int64_t llm_h = geo.llm_h, llm_w = geo.llm_w;
  const int64_t vit_h = geo.vit_h, vit_w = geo.vit_w;

  const std::string img_llm_feats = "img_llm_feats";
  const std::string img_vit_feats = "img_vit_feats";
  std::vector<onnx::ValueInfoProto> graph_inputs = {
      ValueInfo(img_llm_feats, onnx::TensorProto::FLOAT,
                {num_cams, llm_h, llm_w, llm_dim}),
      ValueInfo(img_vit_feats, onnx::TensorProto::FLOAT,
                {num_cams, vit_h, vit_w, vit_dim}),
  };

  // --- adaptor (main/LLM stream, 4 levels)
  std::string feat_main = b.Op("Transpose", {img_llm_feats}, "feat_main",
                               {AttrInts("perm", {0, 3, 1, 2})});
  const std::vector<double> adaptor_scales(std::begin(kFpnAdaptorScales),
                                           std::end(kFpnAdaptorScales));
  std::vector<std::string> mlvl_feats =
      SimpleFpn(c, feat_main, "bev_modeling.adaptor", adaptor_scales);
  std::vector<std::array<int64_t, 2>> spatial_shapes;
  for (double scale : adaptor_scales) {
    spatial_shapes.push_back(
        {static_cast<int64_t>(static_cast<double>(llm_h) * scale),
         static_cast<int64_t>(static_cast<double>(llm_w) * scale)});
  }

  // --- vit_neck (UVTR stream, 1 level) + depth net
  std::string feat_vit = b.Op("Transpose", {img_vit_feats}, "feat_vit",
                              {AttrInts("perm", {0, 3, 1, 2})});
  std::string vit_feat =
      SimpleFpn(c, feat_vit, "bev_modeling.vit_neck", {1.0})[0];
  const auto depth_dim = static_cast<int64_t>(
      (frustum_range[5] - frustum_range[2]) / frustum_size[2]);
  std::string depth_logits =
      DepthNet(c, vit_feat, "bev_modeling.depth_net", embed_dim,
               kAsppMidChannels, num_cams, vit_h, vit_w);
  std::string img_depth = Softmax(b, depth_logits, 1, "img_depth");

  // --- view transform
  const double pillar_z =
      (det_pc_range[5] - det_pc_range[2]) / static_cast<double>(occ_pillar_h);
  std::string uvtr_voxel_space = ViewTransform(
      c, vit_feat, img_depth, "bev_modeling.view_trans", embed_dim, num_cams,
      vit_h, vit_w, depth_dim, frustum_range, frustum_size, det_pc_range,
      {det_voxel_size[0], det_voxel_size[1], pillar_z},
      {bev_w, bev_h, occ_pillar_h}, geo.img2ego);
  std::string uvtr_bev_tokens =
      UvtrVoxelToBevTokens(c, uvtr_voxel_space, "bev_modeling.uvtr_query_proj",
                           embed_dim, occ_pillar_h, bev_h, bev_w);

  // --- BEV queries + positional encoding
  std::string bev_embedding_weight =
      c.D("bev_modeling.head.bev_embedding.weight");
  std::string bev_query =
      b.Op("Add", {bev_embedding_weight, uvtr_bev_tokens}, "bev_query");
  std::string bev_pos =
      BevPositionalEncoding(c, "bev_modeling.head.positional_encoding", bev_h,
                            bev_w, FloorDiv(embed_dim, 2));

  // --- flatten multi-level, multi-camera adaptor features
  std::string level_embeds = c.D("bev_modeling.head.transformer.level_embeds");
  std::vector<std::string> feat_flat_levels;
  for (size_t lvl = 0; lvl < mlvl_feats.size() && lvl < spatial_shapes.size();
       ++lvl) {
    const std::string sl = std::to_string(lvl);
    const auto li = static_cast<int64_t>(lvl);
    std::string f =
        b.Op("Transpose", {mlvl_feats[lvl]}, "feat_flat." + sl + ".t",
             {AttrInts("perm", {0, 2, 3, 1})});
    std::string s = b.ShapeConst(
        {num_cams, spatial_shapes[lvl][0] * spatial_shapes[lvl][1], embed_dim});
    f = b.Op("Reshape", {f, s}, "feat_flat." + sl + ".r");
    std::string le =
        SliceAxis(b, level_embeds, 0, li, li + 1, "level_embed." + sl);
    std::string le_u = Unsqueeze(b, le, {0}, "level_embed." + sl + ".u");
    f = b.Op("Add", {f, le_u}, "feat_flat." + sl + ".pe");
    feat_flat_levels.push_back(f);
  }
  std::string feat_flatten =
      b.Op("Concat", feat_flat_levels, "feat_flatten", {AttrInt("axis", 1)});

  const PointSampling ps =
      PrecomputePointSampling(bev_h, bev_w, det_pc_range, kPointsInPillar,
                              geo.ego2img, num_cams, geo.img_h, geo.img_w);

  std::string bev_embed = bev_query;
  for (int64_t i = 0; i < num_encoder_layers; ++i) {
    bev_embed = BevFormerLayer(
        c, bev_embed, feat_flatten, bev_pos,
        "bev_modeling.head.transformer.encoder.layers." + std::to_string(i),
        bev_h * bev_w, embed_dim, bev_h, bev_w, spatial_shapes, ps, num_cams);
  }
  std::string s_bev = b.ShapeConst({bev_h, bev_w, embed_dim});
  std::string bev_feat_r = b.Op("Reshape", {bev_embed, s_bev}, "bev_feat_r");
  std::string bev_feat_ego = b.Op("Transpose", {bev_feat_r}, "bev_feat_ego",
                                  {AttrInts("perm", {2, 0, 1})});

  // --- detection decoder
  std::string query_embedding_weight =
      c.D("bev_modeling.head.query_embedding.weight");
  std::string query_pos0 =
      SliceLastDim(b, query_embedding_weight, 0, embed_dim, "query_pos0");
  std::string query0 = SliceLastDim(b, query_embedding_weight, embed_dim,
                                    2 * embed_dim, "query0");
  std::string init_ref_lin =
      LinearW(c, query_pos0, "bev_modeling.head.transformer.reference_points",
              "init_ref_lin");
  std::string init_reference = Sigmoid(b, init_ref_lin, "init_reference");
  DecoderOut dec = DetectionTransformerDecoder(
      c, query0, query_pos0, bev_embed, init_reference,
      "bev_modeling.head.transformer.decoder", num_decoder_layers, num_query,
      bev_h * bev_w, embed_dim, {{bev_h, bev_w}});
  auto heads = DetectionHeadOutputs(c, dec, "bev_modeling.head", det_pc_range);
  if (heads.first.empty()) {
    throw std::invalid_argument("num_decoder_layers must be at least 1");
  }
  auto det = NmsFreeDecode(b, heads.first.back(), heads.second.back(),
                           "bev_modeling.head.bbox_coder", det_num_classes,
                           max_num_boxes, post_center_range);

  // --- occupancy branch
  const OccGrid occ_grid = PrecomputeOccGrid(
      det_pc_range, occ_pc_range, occ_voxel_size, bev_h, bev_w, occ_pillar_h);
  std::string occ_logits = OccupancyBranch(
      c, bev_feat_ego, uvtr_voxel_space, "bev_modeling.head.transformer",
      embed_dim, bev_h, bev_w, occ_pillar_h, occ_dim, occ_grid);

  // --- map segmentation branch
  const double det_x[3] = {det_pc_range[0], det_pc_range[3], det_voxel_size[0]};
  const double det_y[3] = {det_pc_range[1], det_pc_range[4], det_voxel_size[1]};
  const SlicerGrid slicer =
      PrecomputeSlicerGrid(det_x, det_y, map_xbound.data(), map_ybound.data());
  std::string map_logits =
      MapSegmentationBranch(c, bev_feat_ego, "bev_modeling.head", slicer);

  onnx::ModelProto model;
  model.set_ir_version(kIrVersion);
  auto* g = model.mutable_graph();
  for (auto& n : b.nodes) *g->add_node() = std::move(n);
  g->set_name("qwen_drive_perception");
  for (auto& t : b.inits) *g->add_initializer() = std::move(t);
  for (auto& i : graph_inputs) *g->add_input() = std::move(i);
  *g->add_output() =
      ValueInfo(det[0], onnx::TensorProto::FLOAT, {max_num_boxes});
  *g->add_output() =
      ValueInfo(det[1], onnx::TensorProto::INT64, {max_num_boxes});
  *g->add_output() =
      ValueInfo(det[2], onnx::TensorProto::FLOAT, {max_num_boxes, 9});
  *g->add_output() =
      ValueInfo(det[3], onnx::TensorProto::INT32, {max_num_boxes});
  *g->add_output() = ValueInfo(occ_logits, onnx::TensorProto::FLOAT,
                               {occ_grid.target_w, occ_grid.target_h,
                                occ_grid.target_d, occ_num_classes});
  *g->add_output() = ValueInfo(map_logits, onnx::TensorProto::FLOAT,
                               {map_num_classes, slicer.map_h, slicer.map_w});
  auto* op = model.add_opset_import();
  op->set_domain("");
  op->set_version(kOpset);
  return model;
}

// ---------------------------------------------------------------------------
// Registration

void RegisterQwenDrivePerceptionPasses() {
  PassInfo p;
  p.name = "reconstruct_qwen_drive_perception";
  p.category = "reconstruct";
  p.model_inputs = {"weights"};
  p.description =
      "Builds Qwen-Drive-1.0's BEV perception head (SimpleFPN adaptors, "
      "DepthNet, voxel-pool view transform, BEVFormer encoder, and the "
      "detection / occupancy / map-segmentation heads) from the checkpoint's "
      "config.json (option `config`, JSON text) for a static camera count, "
      "camera calibration and feature-map sizes; the calibration-derived "
      "geometry is baked in as constants. Inputs img_llm_feats float"
      "[num_cams, llm_h, llm_w, llm_dim] and img_vit_feats float[num_cams, "
      "vit_h, vit_w, vit_dim]; outputs det scores / labels / boxes / valid, "
      "occ_logits and map_logits; opset 17. Calibration: ego2img + img2ego "
      "(num_cams * 16 values each, row-major), or lidar2img (num_cams * 16) "
      "+ lidar2ego (16), composed in float64. The checkpoint's tensors are "
      "the initializers of the `weights` model; the declared ones are copied "
      "into the built graph in first-use order (FLOAT used directly, any "
      "other dtype through a Cast to FLOAT), so they may be data-less; the "
      "decoder's *.attn.in_proj_* / *.attn.out_proj.* tensors must carry "
      "data (they are split and baked in as constants). info: {weights: "
      "[declared weight names, in order]}. Port of "
      "onnxsim/qwen_drive_perception_reconstruct.py "
      "reconstruct_qwen_drive_perception.";
  p.options = {
      Opt("config", PassOptionType::kString, "",
          "the checkpoint's config.json, as JSON text"),
      OptInt("num_cams", 1, "static camera count"),
      Opt("img_shape", PassOptionType::kFloatList, "",
          "(height, width) of the calibrated camera images"),
      Opt("llm_feat_hw", PassOptionType::kIntList, "",
          "(H, W) of img_llm_feats"),
      Opt("vit_feat_hw", PassOptionType::kIntList, "",
          "(H, W) of img_vit_feats"),
      Opt("ego2img", PassOptionType::kFloatList, "[]",
          "per-camera lidar2img @ inv(lidar2ego), num_cams * 16 values"),
      Opt("img2ego", PassOptionType::kFloatList, "[]",
          "per-camera lidar2ego @ inv(lidar2img), num_cams * 16 values"),
      Opt("lidar2img", PassOptionType::kFloatList, "[]",
          "per-camera lidar-to-image matrices (used when ego2img/img2ego "
          "are not given)"),
      Opt("lidar2ego", PassOptionType::kFloatList, "[]",
          "lidar-to-ego matrix (used with lidar2img)"),
  };
  p.run = [](const PassArgs& a) {
    QwenDrivePerceptionGeometry geo;
    geo.num_cams = a.GetInt("num_cams");
    const auto img_shape = a.GetFloatList("img_shape");
    const auto llm = a.GetIntList("llm_feat_hw");
    const auto vit = a.GetIntList("vit_feat_hw");
    if (img_shape.size() != 2 || llm.size() != 2 || vit.size() != 2) {
      throw std::invalid_argument(
          "img_shape, llm_feat_hw and vit_feat_hw must each have 2 entries");
    }
    geo.img_h = img_shape[0];
    geo.img_w = img_shape[1];
    geo.llm_h = llm[0];
    geo.llm_w = llm[1];
    geo.vit_h = vit[0];
    geo.vit_w = vit[1];
    geo.ego2img = a.GetFloatList("ego2img");
    geo.img2ego = a.GetFloatList("img2ego");
    if (geo.ego2img.empty() && geo.img2ego.empty()) {
      auto composed = ComposeQwenDriveCalibration(a.GetFloatList("lidar2img"),
                                                  a.GetFloatList("lidar2ego"),
                                                  geo.num_cams);
      geo.ego2img = std::move(composed.first);
      geo.img2ego = std::move(composed.second);
    }
    std::vector<std::string> declared;
    PassResult r;
    r.model = ReconstructQwenDrivePerception(a.GetString("config"), a.model(0),
                                             geo, &declared);
    std::vector<json::Value> names;
    names.reserve(declared.size());
    for (const auto& n : declared) names.push_back(json::Value::String(n));
    r.info.MutableObject()["weights"] = json::Value::Array(std::move(names));
    return r;
  };
  RegisterPass(std::move(p));
}

}  // namespace onnxsim
