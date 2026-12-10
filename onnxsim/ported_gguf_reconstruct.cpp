// SPDX-License-Identifier: Apache-2.0
//
// See ported_gguf_reconstruct.h. Comments here note where the C++ mirrors a
// specific detail of the Python original that byte-identical output depends
// on: the _Builder's naming counter and value-keyed constant dedup,
// helper.make_node's sorted attributes, numpy's float64 -> float32 constant
// computations, numpy_helper/make_tensor raw_data encodings, and the order
// nodes, initializers and error checks happen in.

// The RoPE/YaRN constants are float64 numpy expressions cast to float32;
// a fused multiply-add would change their low bits.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include "ported_gguf_reconstruct.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gguf_dtype.h"
#include "pass_registry.h"
#include "raw_data_le.h"
#include "tensor_pool.h"
#include "tensor_pool_gguf_bridge.h"

namespace onnxsim {

namespace {

using tensor_pool::GGUFMetadata;
using tensor_pool::GGUFMetadataValue;
using tensor_pool::GGUFTensorInfo;
using KV = std::map<std::string, GGUFMetadataValue>;

// gguf_reconstruct.py's _OPSET / _IR_VERSION (see that module for why).
constexpr int64_t kOpset = 17;
constexpr int64_t kIrVersion = 8;
// math.pi (M_PI is not standard C++).
constexpr double kPi = 3.141592653589793;

[[noreturn]] void Unsupported(const std::string& msg) {
  throw std::runtime_error(kUnsupportedArchitecturePrefix + msg);
}

[[noreturn]] void PyError(const std::string& type, const std::string& msg) {
  throw std::runtime_error(type + ": " + msg);
}

// ---------------------------------------------------------------------------
// Python value semantics for metadata values and error messages.

// repr(float): the shortest round-tripping digits, fixed notation for
// decimal exponents in [-4, 16), scientific (two-digit exponent) otherwise.
std::string PyFloatRepr(double v) {
  if (std::isnan(v)) return "nan";
  if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
  if (v == 0.0) return std::signbit(v) ? "-0.0" : "0.0";
  char buf[64];
  const auto res =
      std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::scientific);
  std::string s(buf, res.ptr);
  std::string sign;
  if (s[0] == '-') {
    sign = "-";
    s.erase(0, 1);
  }
  const size_t e = s.find('e');
  const int exp = std::stoi(s.substr(e + 1));
  std::string digits;
  for (char c : s.substr(0, e)) {
    if (c != '.') digits += c;
  }
  const int nd = static_cast<int>(digits.size());
  if (exp >= -4 && exp < 16) {
    const int decpt = exp + 1;
    if (decpt <= 0) return sign + "0." + std::string(-decpt, '0') + digits;
    if (decpt >= nd) return sign + digits + std::string(decpt - nd, '0') + ".0";
    return sign + digits.substr(0, decpt) + "." + digits.substr(decpt);
  }
  std::string out = sign + digits.substr(0, 1);
  if (nd > 1) out += "." + digits.substr(1);
  const int a = std::abs(exp);
  out += exp < 0 ? "e-" : "e+";
  if (a < 10) out += "0";
  return out + std::to_string(a);
}

std::string PyStr(const GGUFMetadataValue& v) {
  switch (v.kind) {
    case GGUFMetadataValue::Kind::kInt:
      return std::to_string(v.int_value);
    case GGUFMetadataValue::Kind::kFloat:
      return PyFloatRepr(v.float_value);
    case GGUFMetadataValue::Kind::kString:
      return v.string_value;
    case GGUFMetadataValue::Kind::kBool:
      return v.bool_value ? "True" : "False";
  }
  return "";
}

std::string PyRepr(const GGUFMetadataValue* v) {
  if (v == nullptr) return "None";
  if (v->kind == GGUFMetadataValue::Kind::kString) {
    return "'" + v->string_value + "'";
  }
  return PyStr(*v);
}

std::string PyList(const std::vector<int64_t>& v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) s += ", ";
    s += std::to_string(v[i]);
  }
  return s + "]";
}

std::string Strip(const std::string& s) {
  const auto b = s.find_first_not_of(" \t\n\r\f\v");
  if (b == std::string::npos) return "";
  const auto e = s.find_last_not_of(" \t\n\r\f\v");
  return s.substr(b, e - b + 1);
}

// int(value)
int64_t PyInt(const GGUFMetadataValue& v) {
  switch (v.kind) {
    case GGUFMetadataValue::Kind::kInt:
      return v.int_value;
    case GGUFMetadataValue::Kind::kBool:
      return v.bool_value ? 1 : 0;
    case GGUFMetadataValue::Kind::kFloat: {
      const double d = v.float_value;
      if (std::isnan(d)) {
        throw std::invalid_argument("cannot convert float NaN to integer");
      }
      if (std::isinf(d) || std::fabs(d) >= 9.2e18) {
        PyError("OverflowError", "cannot convert float infinity to integer");
      }
      return static_cast<int64_t>(std::trunc(d));
    }
    case GGUFMetadataValue::Kind::kString: {
      std::string t = Strip(v.string_value);
      if (!t.empty() && t[0] == '+') t.erase(0, 1);
      int64_t out = 0;
      const auto r = std::from_chars(t.data(), t.data() + t.size(), out);
      if (t.empty() || r.ec != std::errc() || r.ptr != t.data() + t.size()) {
        throw std::invalid_argument(
            "invalid literal for int() with base 10: '" + v.string_value + "'");
      }
      return out;
    }
  }
  return 0;
}

// int(a) == int(b) without int64 overflow: a float too large for int64
// compares by its truncated value (Python ints are unbounded).
bool PyIntEqual(const GGUFMetadataValue& a, const GGUFMetadataValue& b) {
  auto big = [](const GGUFMetadataValue& v, double* t) {
    if (v.kind != GGUFMetadataValue::Kind::kFloat ||
        std::isnan(v.float_value) || std::isinf(v.float_value)) {
      return false;
    }
    *t = std::trunc(v.float_value);
    return std::fabs(*t) >= 9.2e18;
  };
  double ta = 0.0, tb = 0.0;
  const bool ba = big(a, &ta);
  const bool bb = big(b, &tb);
  if (ba || bb) {
    // Still raise what int() raises for NaN/inf on the other side.
    if (!ba) PyInt(a);
    if (!bb) PyInt(b);
    return ba && bb && ta == tb;
  }
  return PyInt(a) == PyInt(b);
}

bool PyIntEqual(const GGUFMetadataValue& a, int64_t b) {
  GGUFMetadataValue v;
  v.int_value = b;
  return PyIntEqual(a, v);
}

// float(value)
double PyFloat(const GGUFMetadataValue& v) {
  switch (v.kind) {
    case GGUFMetadataValue::Kind::kInt:
      return static_cast<double>(v.int_value);
    case GGUFMetadataValue::Kind::kBool:
      return v.bool_value ? 1.0 : 0.0;
    case GGUFMetadataValue::Kind::kFloat:
      return v.float_value;
    case GGUFMetadataValue::Kind::kString: {
      const std::string t = Strip(v.string_value);
      char* end = nullptr;
      const double d = t.empty() ? 0.0 : std::strtod(t.c_str(), &end);
      if (t.empty() || end != t.c_str() + t.size()) {
        throw std::invalid_argument("could not convert string to float: '" +
                                    v.string_value + "'");
      }
      return d;
    }
  }
  return 0.0;
}

// Python's floor division / modulo on ints (ZeroDivisionError on zero).
int64_t PyFloorDiv(int64_t a, int64_t b) {
  if (b == 0)
    PyError("ZeroDivisionError", "integer division or modulo by zero");
  int64_t q = a / b;
  if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
  return q;
}

int64_t PyMod(int64_t a, int64_t b) {
  if (b == 0) PyError("ZeroDivisionError", "integer modulo by zero");
  int64_t r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) r += b;
  return r;
}

// Python float `/` (ZeroDivisionError on a zero divisor).
double PyDiv(double a, double b) {
  if (b == 0.0) PyError("ZeroDivisionError", "float division by zero");
  return a / b;
}

// math.log (ValueError outside its domain).
double PyLog(double x) {
  if (x <= 0.0) throw std::invalid_argument("math domain error");
  return std::log(x);
}

// math.floor / math.ceil, which return ints in Python.
double PyIntegral(double x, bool ceil) {
  if (std::isnan(x)) {
    throw std::invalid_argument("cannot convert float NaN to integer");
  }
  if (std::isinf(x)) {
    PyError("OverflowError", "cannot convert float infinity to integer");
  }
  return ceil ? std::ceil(x) : std::floor(x);
}

// Python's max(a, b) / min(a, b): the first argument unless the second is
// strictly greater / smaller (so a NaN second argument loses).
double PyMax(double a, double b) { return b > a ? b : a; }
double PyMin(double a, double b) { return b < a ? b : a; }

const GGUFMetadataValue* Find(const KV& kv, const std::string& key) {
  const auto it = kv.find(key);
  return it == kv.end() ? nullptr : &it->second;
}

// kv[key] (KeyError when absent).
const GGUFMetadataValue& At(const KV& kv, const std::string& key) {
  const auto* v = Find(kv, key);
  if (v == nullptr) PyError("KeyError", "'" + key + "'");
  return *v;
}

int64_t IntOr(const KV& kv, const std::string& key, int64_t def) {
  const auto* v = Find(kv, key);
  return v == nullptr ? def : PyInt(*v);
}

double FloatOr(const KV& kv, const std::string& key, double def) {
  const auto* v = Find(kv, key);
  return v == nullptr ? def : PyFloat(*v);
}

// ---------------------------------------------------------------------------
// gguf_reconstruct.py's _Builder.

onnx::AttributeProto AInt(const std::string& name, int64_t v) {
  onnx::AttributeProto a;
  a.set_name(name);
  a.set_type(onnx::AttributeProto::INT);
  a.set_i(v);
  return a;
}

onnx::AttributeProto AInts(const std::string& name,
                           const std::vector<int64_t>& v) {
  onnx::AttributeProto a;
  a.set_name(name);
  a.set_type(onnx::AttributeProto::INTS);
  for (int64_t x : v) a.add_ints(x);
  return a;
}

// helper.make_attribute stores a Python float in the float32 `f` field.
onnx::AttributeProto AFloat(const std::string& name, double v) {
  onnx::AttributeProto a;
  a.set_name(name);
  a.set_type(onnx::AttributeProto::FLOAT);
  a.set_f(static_cast<float>(v));
  return a;
}

onnx::AttributeProto AStr(const std::string& name, const std::string& v) {
  onnx::AttributeProto a;
  a.set_name(name);
  a.set_type(onnx::AttributeProto::STRING);
  a.set_s(v);
  return a;
}

size_t OnnxItemSize(int32_t dtype) {
  switch (dtype) {
    case onnx::TensorProto::INT8:
      return 1;
    case onnx::TensorProto::FLOAT16:
    case onnx::TensorProto::BFLOAT16:
    case onnx::TensorProto::INT16:
      return 2;
    case onnx::TensorProto::FLOAT:
    case onnx::TensorProto::INT32:
      return 4;
    case onnx::TensorProto::DOUBLE:
    case onnx::TensorProto::INT64:
      return 8;
    default:
      return 0;
  }
}

class Builder {
 public:
  std::vector<onnx::NodeProto> nodes;
  std::vector<onnx::TensorProto> initializers;

  std::string Name(const std::string& prefix) {
    return prefix + "." + std::to_string(++counter_);
  }

  // helper.make_node(op_type, inputs, [out], **attrs): no node name, the
  // attributes sorted by name, the domain only when given.
  std::string Op(const std::string& op_type,
                 const std::vector<std::string>& inputs,
                 const std::string& prefix,
                 std::vector<onnx::AttributeProto> attrs = {},
                 const char* domain = nullptr) {
    const std::string out = Name(prefix);
    onnx::NodeProto n;
    for (const auto& i : inputs) n.add_input(i);
    n.add_output(out);
    n.set_op_type(op_type);
    if (domain != nullptr) n.set_domain(domain);
    std::stable_sort(
        attrs.begin(), attrs.end(),
        [](const onnx::AttributeProto& x, const onnx::AttributeProto& y) {
          return x.name() < y.name();
        });
    for (auto& a : attrs) *n.add_attribute() = std::move(a);
    nodes.push_back(std::move(n));
    return out;
  }

  // _Builder.placeholder_weight: helper.make_tensor(..., raw=True) of zeros.
  void Placeholder(const std::string& name, const std::vector<int64_t>& shape,
                   int32_t dtype) {
    int64_t n = static_cast<int64_t>(OnnxItemSize(dtype));
    for (int64_t d : shape) n *= d;
    onnx::TensorProto t;
    for (int64_t d : shape) t.add_dims(d);
    t.set_data_type(dtype);
    t.set_name(name);
    t.set_raw_data(
        std::string(static_cast<size_t>(std::max<int64_t>(n, 0)), '\0'));
    initializers.push_back(std::move(t));
  }

  // _Builder.const: numpy_helper.from_array, deduplicated by
  // (shape, dtype, bytes) -- the first prefix names it.
  std::string Const(int32_t dtype, const std::vector<int64_t>& shape,
                    std::string raw, const std::string& prefix) {
    std::string key = std::to_string(dtype) + "|";
    for (int64_t d : shape) key += std::to_string(d) + ",";
    key += "|" + raw;
    const auto it = cache_.find(key);
    if (it != cache_.end()) return it->second;
    const std::string name = Name(prefix);
    onnx::TensorProto t;
    for (int64_t d : shape) t.add_dims(d);
    t.set_data_type(dtype);
    t.set_name(name);
    t.set_raw_data(std::move(raw));
    initializers.push_back(std::move(t));
    cache_.emplace(std::move(key), name);
    return name;
  }

  std::string ConstI64(const std::vector<int64_t>& v,
                       const std::string& prefix) {
    std::string raw(v.size() * 8, '\0');
    for (size_t i = 0; i < v.size(); ++i) StoreLE<int64_t>(&raw[i * 8], v[i]);
    return Const(onnx::TensorProto::INT64, {static_cast<int64_t>(v.size())},
                 std::move(raw), prefix);
  }

  std::string ConstF32(const std::vector<int64_t>& shape,
                       const std::vector<float>& v, const std::string& prefix) {
    std::string raw(v.size() * 4, '\0');
    for (size_t i = 0; i < v.size(); ++i) StoreLE<float>(&raw[i * 4], v[i]);
    return Const(onnx::TensorProto::FLOAT, shape, std::move(raw), prefix);
  }

  // np.array(x, dtype=np.float32): a 0-d float32 constant.
  std::string ScalarF32(double x, const std::string& prefix) {
    return ConstF32({}, {static_cast<float>(x)}, prefix);
  }

  std::string ShapeConst(const std::vector<int64_t>& dims) {
    return ConstI64(dims, "shape");
  }

 private:
  int counter_ = 0;
  std::map<std::string, std::string> cache_;
};

std::string Unsqueeze(Builder& b, const std::string& x,
                      const std::vector<int64_t>& axes,
                      const std::string& prefix) {
  const std::string axes_c = b.ConstI64(axes, "unsqueeze_axes");
  return b.Op("Unsqueeze", {x, axes_c}, prefix);
}

std::string Linear(Builder& b, const std::string& x, const std::string& weight,
                   const std::optional<std::string>& bias,
                   const std::string& prefix) {
  const std::string wt =
      b.Op("Transpose", {weight}, prefix + ".wt", {AInts("perm", {1, 0})});
  std::string out = b.Op("MatMul", {x, wt}, prefix + ".matmul");
  if (bias.has_value()) out = b.Op("Add", {out, *bias}, prefix + ".bias");
  return out;
}

std::string RmsNorm(Builder& b, const std::string& x, const std::string& weight,
                    double eps, const std::string& prefix) {
  const std::string eps_c = b.ScalarF32(eps, "eps");
  const std::string x2 = b.Op("Mul", {x, x}, prefix + ".sq");
  const std::string mean = b.Op("ReduceMean", {x2}, prefix + ".mean",
                                {AInts("axes", {-1}), AInt("keepdims", 1)});
  const std::string var_eps = b.Op("Add", {mean, eps_c}, prefix + ".var_eps");
  const std::string rms = b.Op("Sqrt", {var_eps}, prefix + ".rms");
  const std::string normed = b.Op("Div", {x, rms}, prefix + ".normed");
  return b.Op("Mul", {normed, weight}, prefix + ".scaled");
}

std::string SliceLastDim(Builder& b, const std::string& x, int64_t start,
                         int64_t end, const std::string& prefix) {
  const std::string starts = b.ConstI64({start}, "slice_start");
  const std::string ends = b.ConstI64({end}, "slice_end");
  const std::string axes = b.ConstI64({-1}, "slice_axis");
  return b.Op("Slice", {x, starts, ends, axes}, prefix);
}

std::string RotateHalf(Builder& b, const std::string& x, int64_t head_dim,
                       const std::string& prefix) {
  const int64_t half = PyFloorDiv(head_dim, 2);
  const std::string x1 = SliceLastDim(b, x, 0, half, prefix + ".x1");
  const std::string x2 = SliceLastDim(b, x, half, head_dim, prefix + ".x2");
  const std::string neg = b.Op("Neg", {x2}, prefix + ".negx2");
  return b.Op("Concat", {neg, x1}, prefix, {AInt("axis", -1)});
}

std::string ApplyRope(Builder& b, const std::string& x, const std::string& cos,
                      const std::string& sin, int64_t head_dim,
                      const std::string& prefix) {
  const std::string rotated = RotateHalf(b, x, head_dim, prefix + ".rot");
  const std::string a = b.Op("Mul", {x, cos}, prefix + ".a");
  const std::string c = b.Op("Mul", {rotated, sin}, prefix + ".c");
  return b.Op("Add", {a, c}, prefix);
}

std::string Reshape(Builder& b, const std::string& t,
                    const std::vector<int64_t>& dims,
                    const std::string& prefix) {
  return b.Op("Reshape", {t, b.ShapeConst(dims)}, prefix);
}

// The `declare`/`declare_optional` closures of _reconstruct_llama_family /
// _reconstruct_gpt_oss: validate a GGUF tensor's presence, shape and ggml
// type, then add its zero placeholder.
class Declarer {
 public:
  Declarer(Builder& b, const GGUFMetadata& meta, std::string arch,
           std::string config)
      : b_(b), arch_(std::move(arch)), config_(std::move(config)) {
    for (const auto& t : meta.tensors) tensors_[t.name] = &t;
  }

  const GGUFTensorInfo* Optional(const std::string& name) const {
    const auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : it->second;
  }

  const GGUFTensorInfo& Require(const std::string& name) const {
    const auto* info = Optional(name);
    if (info == nullptr) {
      Unsupported("checkpoint is missing required tensor '" + name +
                  "' for architecture '" + arch_ + "'");
    }
    return *info;
  }

  std::string Declare(const std::string& name,
                      const std::vector<int64_t>& expected) {
    const auto& info = Require(name);
    if (info.shape != expected) {
      Unsupported("tensor '" + name + "' has shape " + PyList(info.shape) +
                  ", expected " + PyList(expected) + " for architecture '" +
                  arch_ + "' with " + config_);
    }
    const uint32_t t = info.ggml_type;
    int32_t dtype = 0;
    if (tensor_pool::gguf::IsKQuant(t) || tensor_pool::gguf::IsLegacyQuant(t) ||
        tensor_pool::gguf::IsMxfp4(t)) {
      dtype = onnx::TensorProto::FLOAT;
    } else if (!(tensor_pool::gguf::IsRaw(t) &&
                 tensor_pool::gguf::ToOnnx(t, &dtype))) {
      Unsupported(
          "tensor '" + name + "' uses ggml_type " + std::to_string(t) +
          ", which import_gguf_weights cannot decode (only F32/F16/BF16/F64/"
          "I8/I16/I32/I64, the Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_0 K-quant family, "
          "the Q4_0/Q4_1/Q5_0/Q5_1 legacy family, and MXFP4 are supported)");
    }
    b_.Placeholder(name, expected, dtype);
    return name;
  }

  std::optional<std::string> DeclareOptional(
      const std::string& name, const std::vector<int64_t>& expected) {
    if (Optional(name) == nullptr) return std::nullopt;
    return Declare(name, expected);
  }

 private:
  Builder& b_;
  std::string arch_;
  std::string config_;
  std::map<std::string, const GGUFTensorInfo*> tensors_;
};

onnx::ValueInfoProto MakeValueInfo(const std::string& name, int32_t elem_type,
                                   const std::vector<int64_t>& shape) {
  onnx::ValueInfoProto vi;
  vi.set_name(name);
  auto* tt = vi.mutable_type()->mutable_tensor_type();
  tt->set_elem_type(elem_type);
  auto* sh = tt->mutable_shape();
  for (int64_t d : shape) sh->add_dim()->set_dim_value(d);
  return vi;
}

onnx::GraphProto MakeGraph(Builder& b, const std::string& name, int64_t batch,
                           int64_t seq, const std::string& logits,
                           int64_t vocab) {
  onnx::GraphProto g;
  for (auto& n : b.nodes) *g.add_node() = std::move(n);
  g.set_name(name);
  for (auto& t : b.initializers) *g.add_initializer() = std::move(t);
  *g.add_input() =
      MakeValueInfo("input_ids", onnx::TensorProto::INT64, {batch, seq});
  *g.add_input() =
      MakeValueInfo("position_ids", onnx::TensorProto::INT64, {batch, seq});
  *g.add_output() =
      MakeValueInfo(logits, onnx::TensorProto::FLOAT, {batch, seq, vocab});
  return g;
}

// Common to both architectures: token_embd's shape check and declaration,
// returning (name, vocab_size).
std::pair<std::string, int64_t> DeclareTokenEmbd(Declarer& d, int64_t n_embd,
                                                 const std::string& key) {
  const auto& info = d.Require("token_embd.weight");
  if (info.shape.size() != 2 || info.shape[1] != n_embd) {
    Unsupported("token_embd.weight shape " + PyList(info.shape) +
                " does not match " + key + "=" + std::to_string(n_embd));
  }
  const int64_t vocab = info.shape[0];
  return {d.Declare("token_embd.weight", {vocab, n_embd}), vocab};
}

double ReadEps(const KV& kv, const std::string& arch) {
  const double inner =
      FloatOr(kv, arch + ".attention.layer_norm_epsilon", 1e-5);
  return FloatOr(kv, arch + ".attention.layer_norm_rms_epsilon", inner);
}

// The float64 RoPE frequency computation both architectures share:
// 1.0 / (freq_base ** (2*j / head_dim)) for j in [0, ceil(head_dim/2)).
std::vector<double> InvFreq(double freq_base, int64_t head_dim) {
  std::vector<double> out;
  for (int64_t i = 0; i < head_dim; i += 2) {
    const double e = static_cast<double>(i) / static_cast<double>(head_dim);
    out.push_back(1.0 / std::pow(freq_base, e));
  }
  return out;
}

void CheckExpertWeightsScale(const KV& kv, const std::string& arch) {
  const std::string k = arch + ".expert_weights_scale";
  const double s = FloatOr(kv, k, 0.0);
  if (!(s == 0.0 || s == 1.0)) {
    Unsupported(k + "=" + PyFloatRepr(s) +
                " is not implemented (only the default of no extra scaling "
                "is)");
  }
}

std::string MoeFfn(Builder& b, Declarer& d, const std::string& h,
                   const std::string& p, int64_t n_embd, int64_t n_ff,
                   int64_t n_expert, int64_t n_expert_used) {
  const std::string router_w =
      d.Declare(p + ".ffn_gate_inp.weight", {n_expert, n_embd});
  const std::string logits =
      Linear(b, h, router_w, std::nullopt, p + ".moe_router");
  const std::string router_probs =
      b.Op("Reshape", {logits, b.ShapeConst({-1, n_expert})},
           p + ".moe_router_flat");
  const std::string gate_w =
      d.Declare(p + ".ffn_gate_exps.weight", {n_expert, n_ff, n_embd});
  const std::string up_w =
      d.Declare(p + ".ffn_up_exps.weight", {n_expert, n_ff, n_embd});
  const std::string down_w =
      d.Declare(p + ".ffn_down_exps.weight", {n_expert, n_embd, n_ff});
  return b.Op("MoE", {h, router_probs, gate_w, "", down_w, "", up_w},
              p + ".moe",
              {AInt("k", n_expert_used), AStr("activation_type", "silu"),
               AInt("normalize_routing_weights", 1)},
              "com.microsoft");
}

onnx::GraphProto ReconstructLlamaFamily(const GGUFMetadata& meta,
                                        const std::string& arch, int64_t batch,
                                        int64_t seq) {
  const KV& kv = meta.kv;
  auto key = [&](const std::string& s) { return arch + "." + s; };

  const int64_t n_embd = PyInt(At(kv, key("embedding_length")));
  const int64_t n_layer = PyInt(At(kv, key("block_count")));
  const int64_t n_ff = PyInt(At(kv, key("feed_forward_length")));
  const int64_t n_head = PyInt(At(kv, key("attention.head_count")));
  const int64_t n_head_kv = IntOr(kv, key("attention.head_count_kv"), n_head);
  const double eps = ReadEps(kv, arch);
  const double freq_base = FloatOr(kv, key("rope.freq_base"), 10000.0);

  const int64_t n_expert = IntOr(kv, key("expert_count"), 0);
  const int64_t n_expert_used = IntOr(kv, key("expert_used_count"), 0);
  const double expert_weights_scale =
      FloatOr(kv, key("expert_weights_scale"), 0.0);
  if (n_expert > 0) {
    if (n_expert_used <= 0 || n_expert_used > n_expert) {
      Unsupported(key("expert_count") + "=" + std::to_string(n_expert) +
                  " but " + key("expert_used_count") + "=" +
                  std::to_string(n_expert_used) +
                  " is not a positive number <= expert_count");
    }
    if (!(expert_weights_scale == 0.0 || expert_weights_scale == 1.0)) {
      Unsupported(key("expert_weights_scale") + "=" +
                  PyFloatRepr(expert_weights_scale) +
                  " is not implemented (only the default of no extra "
                  "scaling is)");
    }
  }

  if (PyMod(n_embd, n_head) != 0) {
    Unsupported(key("embedding_length") + "=" + std::to_string(n_embd) +
                " is not divisible by " + key("attention.head_count") + "=" +
                std::to_string(n_head));
  }
  const int64_t head_dim = PyFloorDiv(n_embd, n_head);
  if (PyMod(n_head, n_head_kv) != 0) {
    Unsupported(key("attention.head_count") + "=" + std::to_string(n_head) +
                " is not a multiple of " + key("attention.head_count_kv") +
                "=" + std::to_string(n_head_kv) +
                " (grouped-query attention requires an integer head-repeat "
                "factor)");
  }
  const int64_t n_rep = PyFloorDiv(n_head, n_head_kv);

  const auto* rope_dims = Find(kv, key("rope.dimension_count"));
  if (rope_dims != nullptr && !PyIntEqual(*rope_dims, head_dim)) {
    Unsupported(key("rope.dimension_count") + "=" + PyStr(*rope_dims) +
                " != head_dim=" + std::to_string(head_dim) +
                " (partial rotary embeddings are not implemented)");
  }

  Builder b;
  Declarer d(b, meta, arch,
             "embedding_length=" + std::to_string(n_embd) +
                 ", feed_forward_length=" + std::to_string(n_ff) +
                 ", head_count=" + std::to_string(n_head) +
                 ", head_count_kv=" + std::to_string(n_head_kv));

  const auto [token_embd, vocab_size] =
      DeclareTokenEmbd(d, n_embd, key("embedding_length"));

  std::string x =
      b.Op("Gather", {token_embd, "input_ids"}, "embed", {AInt("axis", 0)});

  // np.float64 RoPE frequencies, .reshape(1, 1, -1).astype(np.float32).
  const std::vector<double> inv = InvFreq(freq_base, head_dim);
  const std::string inv_freq_c =
      b.ConstF32({1, 1, static_cast<int64_t>(inv.size())},
                 std::vector<float>(inv.begin(), inv.end()), "inv_freq");
  const std::string pos_f = b.Op("Cast", {"position_ids"}, "pos_f",
                                 {AInt("to", onnx::TensorProto::FLOAT)});
  const std::string pos_unsq = Unsqueeze(b, pos_f, {-1}, "pos_unsq");
  const std::string freqs = b.Op("Mul", {pos_unsq, inv_freq_c}, "freqs");
  const std::string emb =
      b.Op("Concat", {freqs, freqs}, "rope_emb", {AInt("axis", -1)});
  const std::string cos = b.Op("Cos", {emb}, "rope_cos");
  const std::string sin = b.Op("Sin", {emb}, "rope_sin");
  const std::string cos_b = Unsqueeze(b, cos, {1}, "rope_cos_b");
  const std::string sin_b = Unsqueeze(b, sin, {1}, "rope_sin_b");

  if (seq < 0)
    throw std::invalid_argument("negative dimensions are not allowed");
  std::vector<float> causal(static_cast<size_t>(seq * seq), 0.0f);
  for (int64_t i = 0; i < seq; ++i) {
    for (int64_t j = i + 1; j < seq; ++j) causal[i * seq + j] = -1e9f;
  }
  const std::string mask_c = b.ConstF32({seq, seq}, causal, "causal_mask");
  if (head_dim < 0) throw std::invalid_argument("math domain error");
  const std::string inv_sqrt_d = b.ScalarF32(
      PyDiv(1.0, std::sqrt(static_cast<double>(head_dim))), "inv_sqrt_d");

  const int64_t n_embd_gqa = n_head_kv * head_dim;
  for (int64_t i = 0; i < n_layer; ++i) {
    const std::string p = "blk." + std::to_string(i);
    std::string resid = x;
    std::string h = RmsNorm(b, x, d.Declare(p + ".attn_norm.weight", {n_embd}),
                            eps, p + ".attn_norm");

    std::string q;
    {
      const auto w = d.Declare(p + ".attn_q.weight", {n_embd, n_embd});
      const auto bias = d.DeclareOptional(p + ".attn_q.bias", {n_embd});
      q = Linear(b, h, w, bias, p + ".q_proj");
    }
    std::string k;
    {
      const auto w = d.Declare(p + ".attn_k.weight", {n_embd_gqa, n_embd});
      const auto bias = d.DeclareOptional(p + ".attn_k.bias", {n_embd_gqa});
      k = Linear(b, h, w, bias, p + ".k_proj");
    }
    std::string v;
    {
      const auto w = d.Declare(p + ".attn_v.weight", {n_embd_gqa, n_embd});
      const auto bias = d.DeclareOptional(p + ".attn_v.bias", {n_embd_gqa});
      v = Linear(b, h, w, bias, p + ".v_proj");
    }

    q = Reshape(b, q, {batch, seq, n_head, head_dim}, p + ".q_r");
    q = b.Op("Transpose", {q}, p + ".q_t", {AInts("perm", {0, 2, 1, 3})});
    k = Reshape(b, k, {batch, seq, n_head_kv, head_dim}, p + ".k_r");
    k = b.Op("Transpose", {k}, p + ".k_t", {AInts("perm", {0, 2, 1, 3})});
    v = Reshape(b, v, {batch, seq, n_head_kv, head_dim}, p + ".v_r");
    v = b.Op("Transpose", {v}, p + ".v_t", {AInts("perm", {0, 2, 1, 3})});

    q = ApplyRope(b, q, cos_b, sin_b, head_dim, p + ".q_rope");
    k = ApplyRope(b, k, cos_b, sin_b, head_dim, p + ".k_rope");

    const std::string q5 =
        Reshape(b, q, {batch, n_head_kv, n_rep, seq, head_dim}, p + ".q5");
    const std::string k5 = Unsqueeze(b, k, {2}, p + ".k5");
    const std::string v5 = Unsqueeze(b, v, {2}, p + ".v5");
    const std::string k5t =
        b.Op("Transpose", {k5}, p + ".k5t", {AInts("perm", {0, 1, 2, 4, 3})});
    std::string scores = b.Op("MatMul", {q5, k5t}, p + ".scores");
    scores = b.Op("Mul", {scores, inv_sqrt_d}, p + ".scores_scaled");
    scores = b.Op("Add", {scores, mask_c}, p + ".scores_masked");
    const std::string attn =
        b.Op("Softmax", {scores}, p + ".softmax", {AInt("axis", -1)});
    const std::string out5 = b.Op("MatMul", {attn, v5}, p + ".attn_out5");

    std::string out =
        Reshape(b, out5, {batch, n_head, seq, head_dim}, p + ".out_r");
    out = b.Op("Transpose", {out}, p + ".out_t", {AInts("perm", {0, 2, 1, 3})});
    out = Reshape(b, out, {batch, seq, n_embd}, p + ".out_flat");
    {
      const auto w = d.Declare(p + ".attn_output.weight", {n_embd, n_embd});
      const auto bias = d.DeclareOptional(p + ".attn_output.bias", {n_embd});
      out = Linear(b, out, w, bias, p + ".o_proj");
    }
    x = b.Op("Add", {resid, out}, p + ".attn_resid");

    resid = x;
    h = RmsNorm(b, x, d.Declare(p + ".ffn_norm.weight", {n_embd}), eps,
                p + ".ffn_norm");
    std::string ffn_out;
    if (n_expert > 0) {
      ffn_out = MoeFfn(b, d, h, p, n_embd, n_ff, n_expert, n_expert_used);
    } else {
      std::string gate;
      {
        const auto w = d.Declare(p + ".ffn_gate.weight", {n_ff, n_embd});
        const auto bias = d.DeclareOptional(p + ".ffn_gate.bias", {n_ff});
        gate = Linear(b, h, w, bias, p + ".gate_proj");
      }
      std::string up;
      {
        const auto w = d.Declare(p + ".ffn_up.weight", {n_ff, n_embd});
        const auto bias = d.DeclareOptional(p + ".ffn_up.bias", {n_ff});
        up = Linear(b, h, w, bias, p + ".up_proj");
      }
      std::string silu = b.Op("Sigmoid", {gate}, p + ".silu_sig");
      silu = b.Op("Mul", {gate, silu}, p + ".silu");
      const std::string act = b.Op("Mul", {silu, up}, p + ".act");
      const auto w = d.Declare(p + ".ffn_down.weight", {n_embd, n_ff});
      const auto bias = d.DeclareOptional(p + ".ffn_down.bias", {n_embd});
      ffn_out = Linear(b, act, w, bias, p + ".down_proj");
    }
    x = b.Op("Add", {resid, ffn_out}, p + ".ffn_resid");
  }

  x = RmsNorm(b, x, d.Declare("output_norm.weight", {n_embd}), eps,
              "output_norm");
  std::string lm_head = token_embd;
  if (d.Optional("output.weight") != nullptr) {
    lm_head = d.Declare("output.weight", {vocab_size, n_embd});
  }
  const std::string logits = Linear(b, x, lm_head, std::nullopt, "lm_head");
  return MakeGraph(b, "gguf_" + arch, batch, seq, logits, vocab_size);
}

// ---------------------------------------------------------------------------
// gpt-oss

bool GptOssIsSlidingLayer(int64_t layer_idx, int64_t swa_period) {
  return swa_period == 0 || PyMod(layer_idx, swa_period) < swa_period - 1;
}

std::vector<float> GptOssAttnMask(int64_t seq, bool sliding, int64_t n_swa) {
  const int64_t s = std::max<int64_t>(seq, 0);  // np.arange(negative) is empty
  std::vector<float> m(static_cast<size_t>(s * s));
  for (int64_t q = 0; q < s; ++q) {
    for (int64_t k = 0; k < s; ++k) {
      const int64_t diff = q - k;
      bool allowed = diff >= 0;
      if (sliding) allowed = allowed && diff < n_swa;
      m[q * s + k] = allowed ? 0.0f : -1e9f;
    }
  }
  return m;
}

std::pair<std::string, std::string> GptOssYarnCosSin(
    Builder& b, const std::string& position_ids, int64_t head_dim,
    double freq_base, double yarn_factor, double yarn_orig_ctx,
    double yarn_beta_fast, double yarn_beta_slow, const std::string& prefix) {
  const int64_t half = PyFloorDiv(head_dim, 2);
  const double hd = static_cast<double>(head_dim);
  std::vector<double> inv_freq;
  for (int64_t j = 0; j < half; ++j) {
    // numpy: 1.0 / (freq_base ** (2.0 * freq_idx / head_dim))
    const double e = (2.0 * static_cast<double>(j)) / hd;
    inv_freq.push_back(1.0 / std::pow(freq_base, e));
  }

  auto corr_dim = [&](double n_rot) {
    const double a = PyDiv(yarn_orig_ctx, n_rot * 2.0 * kPi);
    const double num = hd * PyLog(a);
    const double den = 2.0 * PyLog(freq_base);
    return PyDiv(num, den);
  };
  const double low = PyMax(0.0, PyIntegral(corr_dim(yarn_beta_fast), false));
  const double high = PyMin(static_cast<double>(head_dim - 1),
                            PyIntegral(corr_dim(yarn_beta_slow), true));
  const double denom = PyMax(1e-3, high - low);
  std::vector<double> ramp;
  for (int64_t j = 0; j < half; ++j) {
    double r = (static_cast<double>(j) - low) / denom;
    if (!std::isnan(r)) r = std::min(std::max(r, 0.0), 1.0);  // np.clip
    ramp.push_back(1.0 - r);
  }
  const double freq_scale = PyDiv(1.0, yarn_factor);
  std::vector<float> scaled;
  for (int64_t j = 0; j < half; ++j) {
    const double weight = freq_scale * (1.0 - ramp[j]) + ramp[j];
    scaled.push_back(static_cast<float>(inv_freq[j] * weight));
  }
  const double mscale =
      yarn_factor <= 1.0 ? 1.0 : 0.1 * PyLog(yarn_factor) + 1.0;

  const std::string inv_freq_scaled_c =
      b.ConstF32({1, 1, static_cast<int64_t>(scaled.size())}, scaled,
                 prefix + ".inv_freq");
  const std::string mscale_c = b.ScalarF32(mscale, prefix + ".mscale");

  const std::string pos_f = b.Op("Cast", {position_ids}, prefix + ".pos_f",
                                 {AInt("to", onnx::TensorProto::FLOAT)});
  const std::string pos_unsq = Unsqueeze(b, pos_f, {-1}, prefix + ".pos_unsq");
  const std::string freqs =
      b.Op("Mul", {pos_unsq, inv_freq_scaled_c}, prefix + ".freqs");
  const std::string emb =
      b.Op("Concat", {freqs, freqs}, prefix + ".emb", {AInt("axis", -1)});
  const std::string cos_raw = b.Op("Cos", {emb}, prefix + ".cos_raw");
  const std::string sin_raw = b.Op("Sin", {emb}, prefix + ".sin_raw");
  const std::string cos = b.Op("Mul", {cos_raw, mscale_c}, prefix + ".cos");
  const std::string sin = b.Op("Mul", {sin_raw, mscale_c}, prefix + ".sin");
  return {Unsqueeze(b, cos, {1}, prefix + ".cos_b"),
          Unsqueeze(b, sin, {1}, prefix + ".sin_b")};
}

std::string GptOssAttentionBlock(Builder& b, Declarer& d, const std::string& x,
                                 const std::string& p, int64_t layer_idx,
                                 int64_t n_embd, int64_t n_head,
                                 int64_t n_head_kv, int64_t head_dim,
                                 const std::string& cos_b,
                                 const std::string& sin_b,
                                 int64_t sliding_window, int64_t swa_period,
                                 int64_t batch, int64_t seq, double eps) {
  const std::string resid = x;
  const std::string h =
      RmsNorm(b, x, d.Declare(p + ".attn_norm.weight", {n_embd}), eps,
              p + ".attn_norm");
  const int64_t n_embd_q = n_head * head_dim;
  const int64_t n_embd_kv = n_head_kv * head_dim;
  std::string q;
  {
    const auto w = d.Declare(p + ".attn_q.weight", {n_embd_q, n_embd});
    const auto bias = d.DeclareOptional(p + ".attn_q.bias", {n_embd_q});
    q = Linear(b, h, w, bias, p + ".q_proj");
  }
  std::string k;
  {
    const auto w = d.Declare(p + ".attn_k.weight", {n_embd_kv, n_embd});
    const auto bias = d.DeclareOptional(p + ".attn_k.bias", {n_embd_kv});
    k = Linear(b, h, w, bias, p + ".k_proj");
  }
  std::string v;
  {
    const auto w = d.Declare(p + ".attn_v.weight", {n_embd_kv, n_embd});
    const auto bias = d.DeclareOptional(p + ".attn_v.bias", {n_embd_kv});
    v = Linear(b, h, w, bias, p + ".v_proj");
  }

  q = Reshape(b, q, {batch, seq, n_head, head_dim}, p + ".q_r");
  q = b.Op("Transpose", {q}, p + ".q_t", {AInts("perm", {0, 2, 1, 3})});
  k = Reshape(b, k, {batch, seq, n_head_kv, head_dim}, p + ".k_r");
  k = b.Op("Transpose", {k}, p + ".k_t", {AInts("perm", {0, 2, 1, 3})});
  v = Reshape(b, v, {batch, seq, n_head_kv, head_dim}, p + ".v_r");
  v = b.Op("Transpose", {v}, p + ".v_t", {AInts("perm", {0, 2, 1, 3})});

  q = ApplyRope(b, q, cos_b, sin_b, head_dim, p + ".q_rope");
  k = ApplyRope(b, k, cos_b, sin_b, head_dim, p + ".k_rope");

  const int64_t n_rep = PyFloorDiv(n_head, n_head_kv);
  const std::string q5 =
      Reshape(b, q, {batch, n_head_kv, n_rep, seq, head_dim}, p + ".q5");
  const std::string k5 = Unsqueeze(b, k, {2}, p + ".k5");
  const std::string v5 = Unsqueeze(b, v, {2}, p + ".v5");
  const std::string k5t =
      b.Op("Transpose", {k5}, p + ".k5t", {AInts("perm", {0, 1, 2, 4, 3})});
  std::string scores = b.Op("MatMul", {q5, k5t}, p + ".scores");
  if (head_dim < 0) throw std::invalid_argument("math domain error");
  const std::string inv_sqrt_d = b.ScalarF32(
      PyDiv(1.0, std::sqrt(static_cast<double>(head_dim))), p + ".inv_sqrt_d");
  scores = b.Op("Mul", {scores, inv_sqrt_d}, p + ".scores_scaled");

  const bool sliding = GptOssIsSlidingLayer(layer_idx, swa_period);
  const int64_t ms = std::max<int64_t>(seq, 0);
  const std::string mask_c = b.ConstF32(
      {ms, ms}, GptOssAttnMask(seq, sliding, sliding_window), p + ".attn_mask");
  scores = b.Op("Add", {scores, mask_c}, p + ".scores_masked");

  const std::string sinks = d.Declare(p + ".attn_sinks.weight", {n_head});
  const std::string sinks_b =
      Reshape(b, sinks, {1, n_head_kv, n_rep, 1, 1}, p + ".sinks_b");

  std::string row_max = b.Op("ReduceMax", {scores}, p + ".row_max",
                             {AInts("axes", {-1}), AInt("keepdims", 1)});
  row_max = b.Op("Max", {row_max, sinks_b}, p + ".row_max_sinks");
  const std::string shifted = b.Op("Sub", {scores, row_max}, p + ".shifted");
  const std::string exp_shifted = b.Op("Exp", {shifted}, p + ".exp_shifted");
  const std::string reduce_axes_c = b.ConstI64({-1}, p + ".reduce_axes");
  const std::string sum_exp = b.Op("ReduceSum", {exp_shifted, reduce_axes_c},
                                   p + ".sum_exp", {AInt("keepdims", 1)});
  const std::string sink_shifted =
      b.Op("Sub", {sinks_b, row_max}, p + ".sink_shifted");
  const std::string sink_exp = b.Op("Exp", {sink_shifted}, p + ".sink_exp");
  const std::string denom = b.Op("Add", {sum_exp, sink_exp}, p + ".denom");
  const std::string attn = b.Op("Div", {exp_shifted, denom}, p + ".attn");

  const std::string out5 = b.Op("MatMul", {attn, v5}, p + ".attn_out5");
  std::string out =
      Reshape(b, out5, {batch, n_head, seq, head_dim}, p + ".out_r");
  out = b.Op("Transpose", {out}, p + ".out_t", {AInts("perm", {0, 2, 1, 3})});
  out = Reshape(b, out, {batch, seq, n_embd_q}, p + ".out_flat");
  {
    const auto w = d.Declare(p + ".attn_output.weight", {n_embd, n_embd_q});
    const auto bias = d.DeclareOptional(p + ".attn_output.bias", {n_embd});
    out = Linear(b, out, w, bias, p + ".o_proj");
  }
  return b.Op("Add", {resid, out}, p + ".attn_resid");
}

std::string InterleaveGateUp(Builder& b, const std::string& gate,
                             const std::string& up, int64_t n_expert,
                             int64_t n_ff, const std::vector<int64_t>& trailing,
                             const std::string& prefix) {
  std::vector<int64_t> split = {n_expert, n_ff, 1};
  std::vector<int64_t> fused = {n_expert, 2 * n_ff};
  split.insert(split.end(), trailing.begin(), trailing.end());
  fused.insert(fused.end(), trailing.begin(), trailing.end());
  const std::string g =
      b.Op("Reshape", {gate, b.ShapeConst(split)}, prefix + ".g");
  const std::string u =
      b.Op("Reshape", {up, b.ShapeConst(split)}, prefix + ".u");
  const std::string cat =
      b.Op("Concat", {g, u}, prefix + ".cat", {AInt("axis", 2)});
  return b.Op("Reshape", {cat, b.ShapeConst(fused)}, prefix);
}

std::string GptOssMoeFfn(Builder& b, Declarer& d, const std::string& h,
                         const std::string& p, int64_t n_embd, int64_t n_ff,
                         int64_t n_expert, int64_t n_expert_used) {
  const std::string router_w =
      d.Declare(p + ".ffn_gate_inp.weight", {n_expert, n_embd});
  const auto router_b = d.DeclareOptional(p + ".ffn_gate_inp.bias", {n_expert});
  const std::string logits =
      Linear(b, h, router_w, router_b, p + ".moe_router");
  const std::string router_probs =
      b.Op("Reshape", {logits, b.ShapeConst({-1, n_expert})},
           p + ".moe_router_flat");

  const std::string gate_w =
      d.Declare(p + ".ffn_gate_exps.weight", {n_expert, n_ff, n_embd});
  const std::string up_w =
      d.Declare(p + ".ffn_up_exps.weight", {n_expert, n_ff, n_embd});
  const std::string down_w =
      d.Declare(p + ".ffn_down_exps.weight", {n_expert, n_embd, n_ff});
  const auto gate_b =
      d.DeclareOptional(p + ".ffn_gate_exps.bias", {n_expert, n_ff});
  const auto up_b =
      d.DeclareOptional(p + ".ffn_up_exps.bias", {n_expert, n_ff});
  const auto down_b =
      d.DeclareOptional(p + ".ffn_down_exps.bias", {n_expert, n_embd});

  if (gate_b.has_value() != up_b.has_value()) {
    Unsupported("checkpoint has exactly one of '" + p +
                ".ffn_gate_exps.bias'/'" + p +
                ".ffn_up_exps.bias' -- both or neither are required to build "
                "the fused fc1 bias swiglu_fusion=1 needs");
  }

  const std::string fc1_w = InterleaveGateUp(b, gate_w, up_w, n_expert, n_ff,
                                             {n_embd}, p + ".moe_fc1_w");
  std::string fc1_b;
  if (gate_b.has_value()) {
    fc1_b = InterleaveGateUp(b, *gate_b, *up_b, n_expert, n_ff, {},
                             p + ".moe_fc1_b");
  }
  return b.Op("MoE",
              {h, router_probs, fc1_w, fc1_b, down_w, down_b.value_or("")},
              p + ".moe",
              {AInt("k", n_expert_used), AStr("activation_type", "swiglu"),
               AInt("swiglu_fusion", 1), AFloat("activation_alpha", 1.702),
               AFloat("activation_beta", 1.0), AFloat("swiglu_limit", 7.0),
               AInt("normalize_routing_weights", 1)},
              "com.microsoft");
}

onnx::GraphProto ReconstructGptOss(const GGUFMetadata& meta,
                                   const std::string& arch, int64_t batch,
                                   int64_t seq) {
  const KV& kv = meta.kv;
  auto key = [&](const std::string& s) { return arch + "." + s; };

  const int64_t n_embd = PyInt(At(kv, key("embedding_length")));
  const int64_t n_layer = PyInt(At(kv, key("block_count")));
  const int64_t n_ff = PyInt(At(kv, key("expert_feed_forward_length")));
  const int64_t n_head = PyInt(At(kv, key("attention.head_count")));
  const int64_t n_head_kv = IntOr(kv, key("attention.head_count_kv"), n_head);
  const double eps = ReadEps(kv, arch);
  const double freq_base = FloatOr(kv, key("rope.freq_base"), 10000.0);

  if (PyMod(n_head, n_head_kv) != 0) {
    Unsupported(key("attention.head_count") + "=" + std::to_string(n_head) +
                " is not a multiple of " + key("attention.head_count_kv") +
                "=" + std::to_string(n_head_kv) +
                " (grouped-query attention requires an integer head-repeat "
                "factor)");
  }

  const auto* head_dim_kv = Find(kv, key("attention.key_length"));
  const auto* head_dim_v = Find(kv, key("attention.value_length"));
  if (head_dim_kv == nullptr && head_dim_v == nullptr) {
    Unsupported("gpt-oss requires " + key("attention.key_length") + " or " +
                key("attention.value_length") + " in GGUF metadata");
  }
  if (head_dim_kv != nullptr && head_dim_v != nullptr) {
    if (!PyIntEqual(*head_dim_kv, *head_dim_v)) {
      Unsupported(key("attention.key_length") + "=" + PyStr(*head_dim_kv) +
                  " != " + key("attention.value_length") + "=" +
                  PyStr(*head_dim_v) +
                  " (distinct key/value head dims are not implemented)");
    }
  }
  const int64_t head_dim =
      PyInt(head_dim_kv != nullptr ? *head_dim_kv : *head_dim_v);

  const int64_t n_expert = IntOr(kv, key("expert_count"), 0);
  const int64_t n_expert_used = IntOr(kv, key("expert_used_count"), 0);
  if (n_expert <= 0 || n_expert_used <= 0 || n_expert_used > n_expert) {
    Unsupported(
        "gpt-oss requires " + key("expert_count") + " > 0 and a positive " +
        key("expert_used_count") +
        " <= expert_count (got expert_count=" + std::to_string(n_expert) +
        ", expert_used_count=" + std::to_string(n_expert_used) + ")");
  }
  CheckExpertWeightsScale(kv, arch);

  if (Find(kv, key("attention.sliding_window")) == nullptr) {
    Unsupported("gpt-oss requires " + key("attention.sliding_window") +
                " in GGUF metadata");
  }
  const int64_t sliding_window = PyInt(At(kv, key("attention.sliding_window")));
  const int64_t swa_period =
      IntOr(kv, key("attention.sliding_window_pattern"), 2);

  const auto* rope_scaling_type = Find(kv, key("rope.scaling.type"));
  if (rope_scaling_type != nullptr &&
      !(rope_scaling_type->kind == GGUFMetadataValue::Kind::kString &&
        (rope_scaling_type->string_value == "yarn" ||
         rope_scaling_type->string_value == "none"))) {
    Unsupported(key("rope.scaling.type") + "=" + PyRepr(rope_scaling_type) +
                " is not implemented (only 'yarn' and 'none' are)");
  }
  const double yarn_factor = FloatOr(kv, key("rope.scaling.factor"), 1.0);
  const double yarn_orig_ctx =
      FloatOr(kv, key("rope.scaling.original_context_length"), 4096.0);
  const double yarn_beta_fast =
      FloatOr(kv, key("rope.scaling.yarn_beta_fast"), 32.0);
  const double yarn_beta_slow =
      FloatOr(kv, key("rope.scaling.yarn_beta_slow"), 1.0);

  Builder b;
  Declarer d(b, meta, arch,
             "embedding_length=" + std::to_string(n_embd) +
                 ", expert_feed_forward_length=" + std::to_string(n_ff) +
                 ", head_count=" + std::to_string(n_head) +
                 ", head_count_kv=" + std::to_string(n_head_kv));

  const auto [token_embd, vocab_size] =
      DeclareTokenEmbd(d, n_embd, key("embedding_length"));
  std::string x =
      b.Op("Gather", {token_embd, "input_ids"}, "embed", {AInt("axis", 0)});

  const auto [cos_b, sin_b] =
      GptOssYarnCosSin(b, "position_ids", head_dim, freq_base, yarn_factor,
                       yarn_orig_ctx, yarn_beta_fast, yarn_beta_slow, "rope");

  for (int64_t i = 0; i < n_layer; ++i) {
    const std::string p = "blk." + std::to_string(i);
    x = GptOssAttentionBlock(b, d, x, p, i, n_embd, n_head, n_head_kv, head_dim,
                             cos_b, sin_b, sliding_window, swa_period, batch,
                             seq, eps);
    const std::string resid = x;
    const std::string h =
        RmsNorm(b, x, d.Declare(p + ".post_attention_norm.weight", {n_embd}),
                eps, p + ".ffn_norm");
    const std::string ffn_out =
        GptOssMoeFfn(b, d, h, p, n_embd, n_ff, n_expert, n_expert_used);
    x = b.Op("Add", {resid, ffn_out}, p + ".ffn_resid");
  }

  x = RmsNorm(b, x, d.Declare("output_norm.weight", {n_embd}), eps,
              "output_norm");
  const std::string lm_head = d.Declare("output.weight", {vocab_size, n_embd});
  const std::string logits = Linear(b, x, lm_head, std::nullopt, "lm_head");
  return MakeGraph(b, "gguf_" + arch, batch, seq, logits, vocab_size);
}

// ---------------------------------------------------------------------------

onnx::ModelProto BuildModel(const GGUFMetadata& meta, int64_t batch,
                            int64_t seq) {
  const auto* arch_v = Find(meta.kv, "general.architecture");
  const bool supported =
      arch_v != nullptr && arch_v->kind == GGUFMetadataValue::Kind::kString &&
      (arch_v->string_value == "llama" || arch_v->string_value == "qwen2" ||
       arch_v->string_value == "mistral" || arch_v->string_value == "gpt-oss");
  if (!supported) {
    Unsupported("general.architecture=" + PyRepr(arch_v) +
                " has no graph template here -- supported: llama, qwen2, "
                "mistral, gpt-oss");
  }
  const std::string& arch = arch_v->string_value;
  onnx::ModelProto model;
  model.set_ir_version(kIrVersion);
  *model.mutable_graph() = arch == "gpt-oss"
                               ? ReconstructGptOss(meta, arch, batch, seq)
                               : ReconstructLlamaFamily(meta, arch, batch, seq);
  auto* op = model.add_opset_import();
  op->set_domain("");
  op->set_version(kOpset);
  op = model.add_opset_import();
  op->set_domain("com.microsoft");
  op->set_version(1);
  return model;
}

// import_gguf_weights: hydrate every same-named initializer from `pool`
// (K-quant/legacy/MXFP4 decoded to float32), skipping -- and reporting --
// one whose decoded byte count does not fit the initializer's dims.
void Hydrate(onnx::ModelProto& model, const tensor_pool::TensorPool& pool,
             std::vector<std::string>* skipped) {
  for (auto& init : *model.mutable_graph()->mutable_initializer()) {
    onnx::TensorProto scratch;
    scratch.set_data_type(init.data_type());
    *scratch.mutable_dims() = init.dims();
    if (!tensor_pool::HydrateTensorProtoFromGGUF(init.name(), scratch, pool)) {
      continue;
    }
    // _tensor_proto_nbytes: no check for a dtype without a fixed width.
    size_t expected = OnnxItemSize(scratch.data_type());
    for (int64_t dim : init.dims()) expected *= static_cast<size_t>(dim);
    if (OnnxItemSize(scratch.data_type()) != 0 &&
        expected != scratch.raw_data().size()) {
      skipped->push_back(init.name());
      continue;
    }
    init.set_data_type(scratch.data_type());
    init.set_raw_data(std::move(*scratch.mutable_raw_data()));
  }
}

}  // namespace

GgufReconstructResult ReconstructGgufGraphFromFile(const std::string& path,
                                                   int64_t batch_size,
                                                   int64_t seq_len) {
  const GGUFMetadata meta = tensor_pool::ReadGGUFMetadata(path);
  GgufReconstructResult r;
  r.model = BuildModel(meta, batch_size, seq_len);
  tensor_pool::TensorPool pool;
  r.skipped = pool.LoadGGUFMmap(path);
  Hydrate(r.model, pool, &r.skipped);
  return r;
}

GgufReconstructResult ReconstructGgufGraphFromMemory(const char* data,
                                                     size_t size,
                                                     int64_t batch_size,
                                                     int64_t seq_len) {
  const GGUFMetadata meta =
      tensor_pool::ReadGGUFMetadataFromMemory(data, size, "<gguf bytes>");
  GgufReconstructResult r;
  r.model = BuildModel(meta, batch_size, seq_len);
  tensor_pool::TensorPool pool;
  // The caller keeps `data` alive for this call; the pool is local.
  std::shared_ptr<const char[]> view(data, [](const char*) {});
  r.skipped = pool.LoadGGUFFromMemory(view, size, "<gguf bytes>");
  Hydrate(r.model, pool, &r.skipped);
  return r;
}

void RegisterGgufReconstructPasses() {
  PassInfo p;
  p.name = "gguf_reconstruct";
  p.category = "transform";
  p.description =
      "Builds an ONNX graph -- structure and weights -- directly from a GGUF "
      "LLM checkpoint of a recognized architecture: the Llama family "
      "(llama/qwen2/mistral; RMSNorm, RoPE, grouped-query attention, SwiGLU "
      "FFN or a Mixtral-style com.microsoft.MoE node when expert_count > 0) "
      "or gpt-oss (YaRN RoPE, alternating sliding-window/full attention "
      "with attention sinks, a swiglu_fusion=1 MoE FFN). Weights are "
      "hydrated from the same file (K-quant, legacy-quant and MXFP4 tensors "
      "decoded to float32). Inputs input_ids/position_ids int64[batch_size, "
      "seq_len], output logits. The GGUF comes from the gguf_path option "
      "or, when that is empty, from the 'gguf' model: a container whose "
      "graph holds exactly one UINT8 initializer with the file's bytes as "
      "raw_data (for bindings without a filesystem). info: {skipped}. Port "
      "of onnxsim/gguf_reconstruct.py reconstruct_gguf_graph.";
  p.model_inputs = {"gguf"};
  p.options = {
      OptString("gguf_path", "",
                "path of the GGUF checkpoint (empty: read it from the 'gguf' "
                "container model)"),
      OptInt("batch_size", 1, "static batch dimension of the graph"),
      OptInt("seq_len", 8, "static sequence-length dimension of the graph"),
  };
  p.run = [](const PassArgs& a) {
    const std::string path = a.GetString("gguf_path");
    const int64_t batch = a.GetInt("batch_size");
    const int64_t seq = a.GetInt("seq_len");
    const auto& container = a.model(0);
    const int n_init = container.graph().initializer_size();
    GgufReconstructResult r;
    if (!path.empty()) {
      if (n_init != 0) {
        throw std::invalid_argument(
            "gguf_reconstruct: give the GGUF either as the gguf_path option "
            "or as the 'gguf' container model's initializer, not both");
      }
      r = ReconstructGgufGraphFromFile(path, batch, seq);
    } else {
      if (n_init != 1 || container.graph().initializer(0).data_type() !=
                             onnx::TensorProto::UINT8) {
        throw std::invalid_argument(
            "gguf_reconstruct: without the gguf_path option, the 'gguf' "
            "model must hold exactly one UINT8 initializer whose raw_data "
            "is the GGUF file's bytes");
      }
      const auto& t = container.graph().initializer(0);
      if (t.data_location() == onnx::TensorProto::EXTERNAL) {
        throw std::invalid_argument(
            "gguf_reconstruct: the 'gguf' container's initializer must hold "
            "its bytes inline (raw_data), not as external data");
      }
      if (!t.has_raw_data() && t.int32_data_size() > 0) {
        // UINT8 stored in the typed int32_data field (helper.make_tensor
        // without raw=True): one byte per element.
        std::string bytes(static_cast<size_t>(t.int32_data_size()), '\0');
        for (int i = 0; i < t.int32_data_size(); ++i) {
          bytes[i] = static_cast<char>(t.int32_data(i) & 0xff);
        }
        r = ReconstructGgufGraphFromMemory(bytes.data(), bytes.size(), batch,
                                           seq);
      } else {
        r = ReconstructGgufGraphFromMemory(t.raw_data().data(),
                                           t.raw_data().size(), batch, seq);
      }
    }
    PassResult out;
    out.model = std::move(r.model);
    std::vector<json::Value> names;
    for (auto& s : r.skipped)
      names.push_back(json::Value::String(std::move(s)));
    out.info.MutableObject()["skipped"] = json::Value::Array(std::move(names));
    return out;
  };
  RegisterPass(std::move(p));
}

}  // namespace onnxsim
