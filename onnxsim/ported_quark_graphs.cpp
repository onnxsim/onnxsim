// SPDX-License-Identifier: Apache-2.0
//
// See ported_quark_graphs.h. Comments here note where the C++ mirrors a
// detail of the Python original that output parity depends on (numpy's dtype
// promotion and float32 / float16 arithmetic, round-half-to-even, the x86
// float -> integer casts numpy compiles to, numpy_helper's raw_data encoding,
// helper.make_tensor's typed-field encoding, helper.make_node's sorted
// attributes, proto2 field presence of assigned empty strings, the order
// nodes and initializers are emitted in).

#include "ported_quark_graphs.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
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

#include "json_lite.h"
#include "onnx/defs/schema.h"
#include "onnx/shape_inference/implementation.h"
#include "pass_registry.h"
#include "ported_quark_qdq.h"
#include "raw_data_le.h"

// Bit parity with numpy: no fused multiply-adds.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace onnxsim {

namespace {

// ---------------------------------------------------------------------------
// Shared helpers

const char kCopDomain[] = "com.amd.quark";
const char kMsDomain[] = "com.microsoft";

template <typename C>
bool Has(const C& c, const std::string& k) {
  return c.find(k) != c.end();
}

bool IsDefaultDomain(const std::string& d) {
  return d.empty() || d == "ai.onnx";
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

// {a.name: a for a in node.attribute}[name] (the last of a name).
const onnx::AttributeProto* LastAttr(const onnx::NodeProto& node,
                                     const std::string& name) {
  const onnx::AttributeProto* found = nullptr;
  for (const auto& a : node.attribute()) {
    if (a.name() == name) found = &a;
  }
  return found;
}

void AddOpset(onnx::ModelProto* m, const std::string& domain) {
  for (const auto& o : m->opset_import()) {
    if (o.domain() == domain) return;
  }
  auto* op = m->add_opset_import();
  op->set_domain(domain);
  op->set_version(1);
}

int64_t DefaultOpset(const onnx::ModelProto& m) {
  for (const auto& o : m.opset_import()) {
    if (IsDefaultDomain(o.domain())) return o.version();
  }
  return 0;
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
  if (std::isnan(f)) return static_cast<uint16_t>((bits >> 16) | 0x0040);
  bits += 0x7fff + ((bits >> 16) & 1);
  return static_cast<uint16_t>(bits >> 16);
}

double Bf16BitsToDouble(uint16_t b) {
  uint32_t bits = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &bits, 4);
  return static_cast<double>(f);
}

// ---------------------------------------------------------------------------
// A minimal numpy: n-d arrays of the dtypes the originals compute in, with
// numpy 2's promotion table, broadcasting, and the rounding numpy applies.

enum class DT : int { F16, BF16, F32, F64, I8, U8, I16, U16, I32, U32, I64 };

bool IsFloatDT(DT d) {
  return static_cast<int>(d) <= static_cast<int>(DT::F64);
}

// numpy 2 (+ ml_dtypes) result dtype of a binary op on two arrays.
DT Promote(DT a, DT b) {
  using D = DT;
  static const D kTable[11][11] = {
      // F16, BF16, F32, F64, I8, U8, I16, U16, I32, U32, I64
      {D::F16, D::F32, D::F32, D::F64, D::F16, D::F16, D::F32, D::F32, D::F64,
       D::F64, D::F64},
      {D::F32, D::BF16, D::F32, D::F64, D::BF16, D::BF16, D::F32, D::F32,
       D::F64, D::F64, D::F64},
      {D::F32, D::F32, D::F32, D::F64, D::F32, D::F32, D::F32, D::F32, D::F64,
       D::F64, D::F64},
      {D::F64, D::F64, D::F64, D::F64, D::F64, D::F64, D::F64, D::F64, D::F64,
       D::F64, D::F64},
      {D::F16, D::BF16, D::F32, D::F64, D::I8, D::I16, D::I16, D::I32, D::I32,
       D::I64, D::I64},
      {D::F16, D::BF16, D::F32, D::F64, D::I16, D::U8, D::I16, D::U16, D::I32,
       D::U32, D::I64},
      {D::F32, D::F32, D::F32, D::F64, D::I16, D::I16, D::I16, D::I32, D::I32,
       D::I64, D::I64},
      {D::F32, D::F32, D::F32, D::F64, D::I32, D::U16, D::I32, D::U16, D::I32,
       D::U32, D::I64},
      {D::F64, D::F64, D::F64, D::F64, D::I32, D::I32, D::I32, D::I32, D::I32,
       D::I64, D::I64},
      {D::F64, D::F64, D::F64, D::F64, D::I64, D::U32, D::I64, D::U32, D::I64,
       D::U32, D::I64},
      {D::F64, D::F64, D::F64, D::F64, D::I64, D::I64, D::I64, D::I64, D::I64,
       D::I64, D::I64},
  };
  return kTable[static_cast<int>(a)][static_cast<int>(b)];
}

int32_t OnnxType(DT d) {
  switch (d) {
    case DT::F16:
      return onnx::TensorProto::FLOAT16;
    case DT::BF16:
      return onnx::TensorProto::BFLOAT16;
    case DT::F32:
      return onnx::TensorProto::FLOAT;
    case DT::F64:
      return onnx::TensorProto::DOUBLE;
    case DT::I8:
      return onnx::TensorProto::INT8;
    case DT::U8:
      return onnx::TensorProto::UINT8;
    case DT::I16:
      return onnx::TensorProto::INT16;
    case DT::U16:
      return onnx::TensorProto::UINT16;
    case DT::I32:
      return onnx::TensorProto::INT32;
    case DT::U32:
      return onnx::TensorProto::UINT32;
    default:
      return onnx::TensorProto::INT64;
  }
}

DT FromOnnxType(int32_t t) {
  switch (t) {
    case onnx::TensorProto::FLOAT16:
      return DT::F16;
    case onnx::TensorProto::BFLOAT16:
      return DT::BF16;
    case onnx::TensorProto::FLOAT:
      return DT::F32;
    case onnx::TensorProto::DOUBLE:
      return DT::F64;
    case onnx::TensorProto::INT8:
      return DT::I8;
    case onnx::TensorProto::UINT8:
      return DT::U8;
    case onnx::TensorProto::INT16:
      return DT::I16;
    case onnx::TensorProto::UINT16:
      return DT::U16;
    case onnx::TensorProto::INT32:
      return DT::I32;
    case onnx::TensorProto::UINT32:
      return DT::U32;
    case onnx::TensorProto::INT64:
      return DT::I64;
    default:
      throw std::invalid_argument("unsupported tensor data type " +
                                  std::to_string(t));
  }
}

DT DtypeOfName(const std::string& d) {
  static const std::map<std::string, DT> kMap = {
      {"int8", DT::I8},     {"uint8", DT::U8},     {"int16", DT::I16},
      {"uint16", DT::U16},  {"int32", DT::I32},    {"uint32", DT::U32},
      {"float16", DT::F16}, {"bfloat16", DT::BF16}};
  auto it = kMap.find(d);
  if (it == kMap.end()) throw std::invalid_argument("'" + d + "'");
  return it->second;
}

// numpy's float -> integer cast as x86-64 compiles it (cvttsd2si): 32-bit
// for the narrow types, 64-bit for uint32 / int64; NaN or out of range gives
// the "integer indefinite" 0x80..0, then the value is truncated to the type.
double CastFloatToInt(double x, DT d) {
  int64_t v;
  if (d == DT::U32 || d == DT::I64) {
    v = std::isnan(x) || x < -9.2233720368547758e18 ||
                x >= 9.2233720368547758e18
            ? INT64_MIN
            : static_cast<int64_t>(x);
  } else {
    v = std::isnan(x) || x <= -2147483649.0 || x >= 2147483648.0
            ? static_cast<int64_t>(INT32_MIN)
            : static_cast<int64_t>(x);
  }
  switch (d) {
    case DT::I8:
      return static_cast<int8_t>(v);
    case DT::U8:
      return static_cast<uint8_t>(v);
    case DT::I16:
      return static_cast<int16_t>(v);
    case DT::U16:
      return static_cast<uint16_t>(v);
    case DT::I32:
      return static_cast<int32_t>(v);
    case DT::U32:
      return static_cast<uint32_t>(v);
    default:
      return static_cast<double>(v);
  }
}

// x (an exact or float64 value) stored in dtype d (numpy's astype).
double Store(double x, DT d) {
  switch (d) {
    case DT::F64:
      return x;
    case DT::F32:
      return static_cast<double>(static_cast<float>(x));
    case DT::F16:
      return HalfBitsToDouble(DoubleToHalfBits(x));
    case DT::BF16:
      return Bf16BitsToDouble(FloatToBf16Bits(static_cast<float>(x)));
    default:
      return CastFloatToInt(x, d);
  }
}

// The result of an arithmetic op computed exactly (or in float64) rounded
// the way numpy's loop for dtype d rounds it: the half types compute in
// float32 and round that.
double ArithStore(double x, DT d) {
  if (d == DT::F16 || d == DT::BF16) {
    return Store(static_cast<double>(static_cast<float>(x)), d);
  }
  return Store(x, d);
}

double Tiny(DT d) {
  switch (d) {
    case DT::F16:
      return 6.103515625e-05;
    case DT::BF16:
    case DT::F32:
      return static_cast<double>(FLT_MIN);
    case DT::F64:
      return DBL_MIN;
    default:
      throw std::invalid_argument("data type not inexact");
  }
}

struct Arr {
  DT dt = DT::F32;
  std::vector<int64_t> shape;
  std::vector<double> v;
  size_t size() const { return v.size(); }
  double item() const {
    if (v.size() != 1) {
      throw std::invalid_argument(
          "can only convert an array of size 1 to a Python scalar");
    }
    return v[0];
  }
};

Arr Scalar(double x, DT d) {
  Arr a;
  a.dt = d;
  a.v = {Store(x, d)};
  return a;
}

Arr Cast(const Arr& a, DT d) {
  Arr r = a;
  r.dt = d;
  for (auto& x : r.v) x = Store(x, d);
  return r;
}

Arr Reshape(Arr a, std::vector<int64_t> shape) {
  a.shape = std::move(shape);
  return a;
}

std::vector<int64_t> BroadcastShape(const std::vector<int64_t>& a,
                                    const std::vector<int64_t>& b) {
  const size_t n = std::max(a.size(), b.size());
  std::vector<int64_t> out(n);
  for (size_t i = 0; i < n; ++i) {
    const int64_t x = i < n - a.size() ? 1 : a[i - (n - a.size())];
    const int64_t y = i < n - b.size() ? 1 : b[i - (n - b.size())];
    if (x != y && x != 1 && y != 1) {
      throw std::invalid_argument("operands could not be broadcast together");
    }
    out[i] = x == 1 ? y : x;
  }
  return out;
}

// Flat index into `src` (shape s) of the broadcast element at `idx` of shape
// `out`.
size_t BroadcastIndex(const std::vector<int64_t>& out,
                      const std::vector<int64_t>& s,
                      const std::vector<int64_t>& idx) {
  size_t flat = 0;
  const size_t off = out.size() - s.size();
  for (size_t i = 0; i < s.size(); ++i) {
    const int64_t k = s[i] == 1 ? 0 : idx[i + off];
    flat = flat * static_cast<size_t>(s[i]) + static_cast<size_t>(k);
  }
  return flat;
}

enum class Op { kAdd, kSub, kMul, kDiv, kMin, kMax };

double Apply(Op op, double x, double y) {
  switch (op) {
    case Op::kAdd:
      return x + y;
    case Op::kSub:
      return x - y;
    case Op::kMul:
      return x * y;
    case Op::kDiv:
      return x / y;
    case Op::kMin:
      if (std::isnan(x)) return x;
      if (std::isnan(y)) return y;
      return x < y ? x : y;
    default:
      if (std::isnan(x)) return x;
      if (std::isnan(y)) return y;
      return x > y ? x : y;
  }
}

Arr Binary(Op op, const Arr& a, const Arr& b) {
  Arr r;
  r.dt = Promote(a.dt, b.dt);
  r.shape = BroadcastShape(a.shape, b.shape);
  size_t total = 1;
  for (int64_t d : r.shape) total *= static_cast<size_t>(d);
  r.v.resize(total);
  const bool same = a.shape == b.shape;
  std::vector<int64_t> idx(r.shape.size(), 0);
  for (size_t i = 0; i < total; ++i) {
    size_t ia = i, ib = i;
    if (!same) {
      ia = a.v.size() == 1 ? 0 : BroadcastIndex(r.shape, a.shape, idx);
      ib = b.v.size() == 1 ? 0 : BroadcastIndex(r.shape, b.shape, idx);
      for (size_t k = r.shape.size(); k-- > 0;) {
        if (++idx[k] < r.shape[k]) break;
        idx[k] = 0;
      }
    }
    // (operands are first cast to the result type, as numpy does)
    const double x = Store(a.v[ia], r.dt), y = Store(b.v[ib], r.dt);
    r.v[i] = ArithStore(Apply(op, x, y), r.dt);
  }
  return r;
}

Arr Add(const Arr& a, const Arr& b) { return Binary(Op::kAdd, a, b); }
Arr Sub(const Arr& a, const Arr& b) { return Binary(Op::kSub, a, b); }
Arr Mul(const Arr& a, const Arr& b) { return Binary(Op::kMul, a, b); }
Arr Div(const Arr& a, const Arr& b) { return Binary(Op::kDiv, a, b); }
Arr Minimum(const Arr& a, const Arr& b) { return Binary(Op::kMin, a, b); }
Arr Maximum(const Arr& a, const Arr& b) { return Binary(Op::kMax, a, b); }

// np.clip(a, lo, hi) (NaN propagates).
Arr Clip(const Arr& a, const Arr& lo, const Arr& hi) {
  return Minimum(Maximum(a, lo), hi);
}

Arr Abs(Arr a) {
  for (auto& x : a.v) x = std::fabs(x);
  return a;
}
Arr Neg(Arr a) {
  for (auto& x : a.v) x = -x;
  return a;
}
// np.round (half to even; exact in the array's own dtype).
Arr Round(Arr a) {
  if (IsFloatDT(a.dt)) {
    for (auto& x : a.v) x = std::nearbyint(x);
  }
  return a;
}

// a.min() / a.max() as a 0-d array (NaN propagates).
Arr ReduceAll(const Arr& a, bool max) {
  if (a.v.empty()) {
    throw std::invalid_argument(
        std::string("zero-size array to reduction operation ") +
        (max ? "maximum" : "minimum") + " which has no identity");
  }
  double r = a.v[0];
  for (double x : a.v) r = Apply(max ? Op::kMax : Op::kMin, r, x);
  Arr out;
  out.dt = a.dt;
  out.v = {r};
  return out;
}

// numpy_helper.to_array.
Arr ToArray(const onnx::TensorProto& t) {
  if (t.data_location() == onnx::TensorProto::EXTERNAL) {
    throw std::invalid_argument("tensor " + t.name() +
                                " has external data, which is not loaded");
  }
  Arr a;
  a.dt = FromOnnxType(t.data_type());
  a.shape.assign(t.dims().begin(), t.dims().end());
  size_t n = 1;
  for (int64_t d : a.shape) n *= static_cast<size_t>(d);
  const bool raw = t.has_raw_data();
  auto take = [&](auto tag, const auto& field, auto conv) {
    using T = decltype(tag);
    if (raw) {
      for (T x : DecodeLE<T>(t.raw_data())) a.v.push_back(conv(x));
    } else {
      for (auto x : field) a.v.push_back(conv(static_cast<T>(x)));
    }
  };
  auto id = [](auto x) { return static_cast<double>(x); };
  switch (a.dt) {
    case DT::F32:
      take(float(), t.float_data(), id);
      break;
    case DT::F64:
      take(double(), t.double_data(), id);
      break;
    case DT::F16:
      take(uint16_t(), t.int32_data(),
           [](uint16_t h) { return HalfBitsToDouble(h); });
      break;
    case DT::BF16:
      take(uint16_t(), t.int32_data(),
           [](uint16_t h) { return Bf16BitsToDouble(h); });
      break;
    case DT::I8:
      take(int8_t(), t.int32_data(), id);
      break;
    case DT::U8:
      take(uint8_t(), t.int32_data(), id);
      break;
    case DT::I16:
      take(int16_t(), t.int32_data(), id);
      break;
    case DT::U16:
      take(uint16_t(), t.int32_data(), id);
      break;
    case DT::I32:
      take(int32_t(), t.int32_data(), id);
      break;
    case DT::U32:
      take(uint32_t(), t.uint64_data(), id);
      break;
    default:
      take(int64_t(), t.int64_data(), id);
      break;
  }
  if (a.v.size() != n) {
    throw std::invalid_argument("tensor " + t.name() +
                                " holds the wrong number of values");
  }
  return a;
}

// numpy_helper.from_array: dims and little-endian raw_data.
onnx::TensorProto FromArray(const Arr& a, const std::string& name) {
  onnx::TensorProto t;
  for (int64_t d : a.shape) t.add_dims(d);
  t.set_data_type(OnnxType(a.dt));
  t.set_name(name);
  std::string raw;
  auto put = [&](auto tag) {
    using T = decltype(tag);
    std::vector<T> vals;
    vals.reserve(a.v.size());
    for (double x : a.v) vals.push_back(static_cast<T>(x));
    raw = EncodeLE(vals);
  };
  switch (a.dt) {
    case DT::F32:
      put(float());
      break;
    case DT::F64:
      put(double());
      break;
    case DT::F16: {
      std::vector<uint16_t> h;
      for (double x : a.v) h.push_back(DoubleToHalfBits(x));
      raw = EncodeLE(h);
      break;
    }
    case DT::BF16: {
      std::vector<uint16_t> h;
      for (double x : a.v) h.push_back(FloatToBf16Bits(static_cast<float>(x)));
      raw = EncodeLE(h);
      break;
    }
    case DT::I8:
      put(int8_t());
      break;
    case DT::U8:
      put(uint8_t());
      break;
    case DT::I16:
      put(int16_t());
      break;
    case DT::U16:
      put(uint16_t());
      break;
    case DT::I32:
      put(int32_t());
      break;
    case DT::U32:
      put(uint32_t());
      break;
    default:
      put(int64_t());
      break;
  }
  t.set_raw_data(std::move(raw));
  return t;
}

// helper.make_tensor(name, data_type, [], [value]) for a scalar 0 / small
// value: the typed field make_tensor fills for that data type.
onnx::TensorProto MakeScalarTensor(const std::string& name, int32_t data_type,
                                   double value) {
  onnx::TensorProto t;
  t.set_data_type(data_type);
  switch (data_type) {
    case onnx::TensorProto::FLOAT:
      t.add_float_data(static_cast<float>(value));
      break;
    case onnx::TensorProto::DOUBLE:
      t.add_double_data(value);
      break;
    case onnx::TensorProto::INT64:
      t.add_int64_data(static_cast<int64_t>(value));
      break;
    case onnx::TensorProto::UINT32:
    case onnx::TensorProto::UINT64:
      t.add_uint64_data(static_cast<uint64_t>(value));
      break;
    case onnx::TensorProto::FLOAT16:
      t.add_int32_data(DoubleToHalfBits(value));
      break;
    case onnx::TensorProto::BFLOAT16:
      t.add_int32_data(FloatToBf16Bits(static_cast<float>(value)));
      break;
    case onnx::TensorProto::STRING:
    case onnx::TensorProto::UNDEFINED:
      throw std::invalid_argument("make_tensor of data type " +
                                  std::to_string(data_type));
    default:  // the integer and 8-bit float types: int32_data
      t.add_int32_data(static_cast<int32_t>(value));
      break;
  }
  t.set_name(name);
  return t;
}

onnx::AttributeProto IntAttr(const std::string& name, int64_t v) {
  onnx::AttributeProto a;
  a.set_name(name);
  a.set_i(v);
  a.set_type(onnx::AttributeProto::INT);
  return a;
}
onnx::AttributeProto FloatAttr(const std::string& name, double v) {
  onnx::AttributeProto a;
  a.set_name(name);
  a.set_f(static_cast<float>(v));
  a.set_type(onnx::AttributeProto::FLOAT);
  return a;
}
onnx::AttributeProto IntsAttr(const std::string& name,
                              const std::vector<int64_t>& v) {
  onnx::AttributeProto a;
  a.set_name(name);
  for (int64_t x : v) a.add_ints(x);
  a.set_type(onnx::AttributeProto::INTS);
  return a;
}
onnx::AttributeProto StrAttr(const std::string& name, const std::string& v) {
  onnx::AttributeProto a;
  a.set_name(name);
  a.set_s(v);
  a.set_type(onnx::AttributeProto::STRING);
  return a;
}
onnx::AttributeProto TensorAttr(const std::string& name,
                                const onnx::TensorProto& t) {
  onnx::AttributeProto a;
  a.set_name(name);
  *a.mutable_t() = t;
  a.set_type(onnx::AttributeProto::TENSOR);
  return a;
}

// helper.make_node: name only when non-empty, domain when given (even "").
onnx::NodeProto MakeNode(const std::string& op,
                         const std::vector<std::string>& inputs,
                         const std::vector<std::string>& outputs,
                         const std::string& name = "",
                         const std::string* domain = nullptr) {
  onnx::NodeProto n;
  n.set_op_type(op);
  for (const auto& x : inputs) n.add_input(x);
  for (const auto& y : outputs) n.add_output(y);
  if (!name.empty()) n.set_name(name);
  if (domain != nullptr) n.set_domain(*domain);
  return n;
}

// node_spec(dtype, axis) (copied from ported_quark_qdq.cpp, which keeps it
// internal): the block-format custom op and its default attributes, sorted
// by name as make_node's keyword arguments are.
std::string NodeSpec(const std::string& dtype, int64_t axis,
                     std::map<std::string, onnx::AttributeProto>* attrs) {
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

// make_node(op, [x], [y], name=name, domain=COP_DOMAIN, **attrs) of
// node_spec(dtype, axis) (quark_mixing._make_fn / quark_fakequant_graph
// ._make_node without overrides).
onnx::NodeProto MakeBlockNode(const std::string& dtype, const std::string& x,
                              const std::string& y, int64_t axis,
                              const std::string& name) {
  std::map<std::string, onnx::AttributeProto> attrs;
  const std::string op = NodeSpec(dtype, axis, &attrs);
  const std::string domain = kCopDomain;
  onnx::NodeProto n = MakeNode(op, {x}, {y}, name, &domain);
  for (auto& kv : attrs) *n.add_attribute() = kv.second;
  return n;
}

// {name: index} of the graph's initializers (the last of a name).
std::unordered_map<std::string, int> InitIndex(const onnx::GraphProto& g) {
  std::unordered_map<std::string, int> m;
  for (int i = 0; i < g.initializer_size(); ++i) m[g.initializer(i).name()] = i;
  return m;
}

}  // namespace

// ---------------------------------------------------------------------------
// quark_npu

namespace {

constexpr double kHardSigmoidScale = (2731.0 / 16384.0) / (1.0 / 6.0);

bool Approx(double a, double b, double tol = 1e-6) {
  return std::fabs(a - b) <= tol * std::max(1.0, std::fabs(b));
}

// Python's int(round(x)) / int(np.rint(x)) refuse NaN and infinities.
int64_t RoundToInt(double x) {
  if (std::isnan(x)) {
    throw std::invalid_argument("cannot convert float NaN to integer");
  }
  if (std::isinf(x)) {
    throw std::overflow_error("cannot convert float infinity to integer");
  }
  return static_cast<int64_t>(std::nearbyint(x));
}

// scale2pos: round(-log2(scale)), the scale clamped to [2**-127, 2**127]
// (Python's min / max keep a NaN, which int() then refuses).
int64_t Scale2Pos(double scale) {
  if (!std::isnan(scale)) {
    scale =
        std::min(std::max(scale, std::ldexp(1.0, -127)), std::ldexp(1.0, 127));
  }
  return RoundToInt(-std::log2(scale));
}

double Pos2Scale(int64_t pos) {
  return std::pow(2.0, -static_cast<double>(pos));
}

double DpuLeakyReluAlpha(double alpha) {
  return static_cast<double>(RoundToInt(alpha * 256.0)) / 256.0;
}

// reciprocal_dpu_scale
double ReciprocalDpuScale(int64_t rec) {
  const double r = static_cast<double>(rec);
  const int64_t n_max = 7 + static_cast<int64_t>(std::ceil(std::log2(r)));
  int64_t best = 0;
  double best_diff = INFINITY, best_k = 0.0;
  for (int64_t n = 0; n < n_max; ++n) {
    const double p = std::ldexp(1.0, static_cast<int>(n));
    const double k = std::nearbyint(p / r);
    const double diff = std::fabs(k / p - 1.0 / r);
    if (diff < best_diff) {  // (the first minimum, as list.index(min(...)))
      best_diff = diff;
      best = n;
      best_k = k;
    }
  }
  return (best_k / std::ldexp(1.0, static_cast<int>(best))) * r;
}

// avg_pool_dpu_scale
double AvgPoolDpuScale(int64_t kh, int64_t kw) {
  if (kh > 255 || kw > 255) return 1.0;
  if (kh == kw) {
    switch (kh) {
      case 3:
        return 9.0 * 7.0 / 64.0;
      case 5:
        return 25.0 * 10.0 / 256.0;
      case 6:
        return 36.0 * 7.0 / 256.0;
      case 7:
        return 49.0 * 21.0 / 1024.0;
      case 14:
        return 196.0 * 21.0 / 4096.0;
      default:
        break;
    }
  }
  return ReciprocalDpuScale(kh * kw);
}

bool IsQdqExact(const std::string& op) {
  return op == "QuantizeLinear" || op == "DequantizeLinear";
}
bool IsAvgPool(const std::string& op) {
  return op == "AveragePool" || op == "GlobalAveragePool";
}
bool IsAnnotateOp(const std::string& op) {
  static const std::unordered_set<std::string> kOps = {
      "Conv",   "Add",  "MaxPool",      "AveragePool", "GlobalAveragePool",
      "MatMul", "Gemm", "ConvTranspose"};
  return Has(kOps, op);
}

// Quark's check_hard_sigmoid_condition (whatever the op type).
bool IsHardSigmoid(const onnx::NodeProto& node) {
  const auto* alpha = LastAttr(node, "alpha");
  const auto* beta = LastAttr(node, "beta");
  const bool a = alpha != nullptr && Approx(alpha->f(), 1.0 / 6.0);
  const bool b = beta == nullptr || Approx(beta->f(), 0.5);
  return a && b;
}

const std::string& Out0(const onnx::NodeProto& n) {
  if (n.output_size() == 0) {
    throw std::out_of_range("node " + n.name() + " has no output");
  }
  return n.output(0);
}

const std::string& In0(const onnx::NodeProto& n) {
  if (n.input_size() == 0) {
    throw std::out_of_range("node " + n.name() + " has no input");
  }
  return n.input(0);
}

// _Graph: lookups over a Q/DQ graph whose structure stays fixed while the
// positions move (node index -1 is None).
class NpuGraph {
 public:
  NpuGraph(onnx::ModelProto* m, std::vector<bool> relu_like)
      : g_(m->mutable_graph()), relu_like_(std::move(relu_like)) {
    inits_ = InitIndex(*g_);
    for (int i = 0; i < g_->node_size(); ++i) {
      const auto& n = g_->node(i);
      if (n.output_size()) by_out_.emplace(n.output(0), i);
      if (n.input_size()) by_in0_[n.input(0)].push_back(i);
      if (IsQdqExact(n.op_type())) {
        if (n.output_size()) qdq_out_.emplace(n.output(0), i);
        if (n.input_size()) qdq_in_.emplace(n.input(0), i);
      }
      if (n.op_type() == "LeakyRelu" && n.input_size()) {
        leaky_inputs_.insert(n.input(0));
      }
      if (n.input_size() && IsHardSigmoid(n)) {
        hard_sigmoid_inputs_.insert(n.input(0));
      }
    }
  }

  const onnx::GraphProto& graph() const { return *g_; }
  const onnx::NodeProto& node(int i) const { return g_->node(i); }
  int size() const { return g_->node_size(); }
  bool LeakyInput(const std::string& t) const { return Has(leaky_inputs_, t); }
  bool HardSigmoidInput(const std::string& t) const {
    return Has(hard_sigmoid_inputs_, t);
  }

  int ScaleInit(int i) const {
    const auto& n = node(i);
    if (n.input_size() <= 1) return -1;
    auto it = inits_.find(n.input(1));
    return it == inits_.end() ? -1 : it->second;
  }

  std::optional<int64_t> Pos(int i) const {
    if (i < 0 || !IsQdqExact(node(i).op_type())) return std::nullopt;
    const int t = ScaleInit(i);
    if (t < 0) return std::nullopt;
    const Arr a = ToArray(g_->initializer(t));
    if (a.v.empty()) {
      throw std::out_of_range(
          "index 0 is out of bounds for axis 0 with size 0");
    }
    return Scale2Pos(a.v[0]);
  }

  void SetPos(int i, int64_t pos) {
    const int t = ScaleInit(i);
    if (t < 0) throw std::logic_error("set_pos without a scale initializer");
    onnx::TensorProto* init = g_->mutable_initializer(t);
    Arr a = ToArray(*init);
    const double v = Store(Pos2Scale(pos), a.dt);
    for (auto& x : a.v) x = v;
    *init = FromArray(a, init->name());
  }

  int QdqProducing(const std::string& t) const {
    auto it = qdq_out_.find(t);
    return it == qdq_out_.end() ? -1 : it->second;
  }
  int QdqReading(const std::string& t) const {
    auto it = qdq_in_.find(t);
    return it == qdq_in_.end() ? -1 : it->second;
  }

  int IposNode(int i) const {
    const auto& n = node(i);
    if (!n.input_size()) return -1;
    const int found = QdqProducing(n.input(0));
    if (found >= 0) return found;
    if (IsAvgPool(n.op_type())) {
      // a pool fed by a node without its own Q/DQ (a Pad): that node's input
      auto it = by_out_.find(n.input(0));
      if (it != by_out_.end() && node(it->second).input_size()) {
        return QdqProducing(node(it->second).input(0));
      }
    }
    return -1;
  }

  int IposNodeById(int i, int k) const {
    const auto& n = node(i);
    return n.input_size() > k ? QdqProducing(n.input(k)) : -1;
  }

  int OposNode(int i) const {
    const auto& n = node(i);
    const std::string& out = Out0(n);
    const int found = QdqReading(out);
    if (found >= 0) return found;
    auto it = by_in0_.find(out);
    if (it == by_in0_.end()) return -1;
    for (int c : it->second) {
      const auto& cn = node(c);
      const bool connected =
          ((IsAvgPool(n.op_type()) || n.op_type() == "HardSigmoid") &&
           cn.op_type() == "Mul") ||
          (IsAnnotateOp(n.op_type()) && relu_like_[c]);
      if (connected) {
        const int f = QdqReading(Out0(cn));
        if (f >= 0) return f;
      }
    }
    return -1;
  }

 private:
  onnx::GraphProto* g_;
  std::vector<bool> relu_like_;
  std::unordered_map<std::string, int> inits_, by_out_, qdq_out_, qdq_in_;
  std::unordered_map<std::string, std::vector<int>> by_in0_;
  std::unordered_set<std::string> leaky_inputs_, hard_sigmoid_inputs_;
};

class Refiner {
 public:
  explicit Refiner(NpuGraph* q) : q_(q) {}
  bool changed = true;

  // _poses: the Q/DQ behind every input and their positions (false: one
  // has none)
  bool Poses(int i, std::vector<int>* nodes, std::vector<int64_t>* poses) {
    const int n_in = q_->node(i).input_size();
    for (int k = 0; k < n_in; ++k) {
      const int n = q_->IposNodeById(i, k);
      if (n < 0) return false;
      nodes->push_back(n);
    }
    for (int n : *nodes) {
      const auto p = q_->Pos(n);
      if (!p) return false;
      poses->push_back(*p);
    }
    return true;
  }

  void ShiftCut() {
    for (int i = 0; i < q_->size(); ++i) {
      const auto& op = q_->node(i).op_type();
      if (op != "Conv" && op != "Gemm") continue;
      const auto ipos = q_->Pos(q_->IposNode(i));
      const auto opos = q_->Pos(q_->OposNode(i));
      const int wnode = q_->IposNodeById(i, 1);
      const auto wpos = q_->Pos(wnode);
      if (!wpos || !ipos || !opos) continue;
      const int64_t sc = *wpos + *ipos - *opos;
      std::optional<int64_t> new_sc;
      if (sc < 0) new_sc = 0;
      if (sc > 16) new_sc = 16;
      if (new_sc) {
        changed = true;
        q_->SetPos(wnode, *new_sc + *opos - *ipos);
      }
    }
  }

  void ShiftBias() {
    for (int i = 0; i < q_->size(); ++i) {
      const auto& n = q_->node(i);
      if ((n.op_type() != "Conv" && n.op_type() != "Gemm") ||
          n.input_size() < 3) {
        continue;
      }
      const auto ipos = q_->Pos(q_->IposNode(i));
      const auto opos = q_->Pos(q_->OposNode(i));
      const auto wpos = q_->Pos(q_->IposNodeById(i, 1));
      const int bnode = q_->IposNodeById(i, 2);
      const auto bpos = q_->Pos(bnode);
      if (!wpos || !ipos || !opos || !bpos) continue;
      const int64_t shift_cut = *wpos + *ipos - *opos;
      int64_t min_sb = std::min<int64_t>(0, -(24 - (8 + shift_cut)));
      if (q_->LeakyInput(Out0(n))) min_sb = 0;
      const int64_t shift_bias = *wpos + *ipos - *bpos;
      std::optional<int64_t> new_sb;
      if (shift_bias < min_sb) {
        new_sb = min_sb;
      } else if (shift_bias > 15) {
        new_sb = 15;
      }
      if (new_sb) {
        changed = true;
        q_->SetPos(bnode, *wpos + *ipos - *new_sb);
      }
    }
  }

  void ShiftSwish() {
    for (int i = 0; i < q_->size(); ++i) {
      const auto& n = q_->node(i);
      if (n.op_type() != "Mul" || n.input_size() != 2) continue;
      if (!(q_->HardSigmoidInput(n.input(0)) ||
            q_->HardSigmoidInput(n.input(1)))) {
        continue;
      }
      const int onode = q_->OposNode(i);
      const auto opos = q_->Pos(onode);
      if (!opos) continue;
      const auto p0 = q_->Pos(q_->IposNodeById(i, 0));
      const auto p1 = q_->Pos(q_->IposNodeById(i, 1));
      if (!p0 || !p1) continue;
      const int64_t shift = *p0 + *p1 - *opos;
      int64_t new_opos = *opos;
      if (shift < 0) {
        new_opos = *p0 + *p1;
      } else if (shift > 15) {
        new_opos = *p0 + *p1 - 15;
      }
      if (new_opos != *opos) {
        changed = true;
        q_->SetPos(onode, new_opos);
      }
    }
  }

  void HardSigmoid() {
    for (int i = 0; i < q_->size(); ++i) {
      const auto& n = q_->node(i);
      if (n.op_type() != "HardSigmoid" || !IsHardSigmoid(n)) continue;
      const int inode = q_->IposNode(i), onode = q_->OposNode(i);
      const auto ipos = q_->Pos(inode), opos = q_->Pos(onode);
      if (!ipos || !opos) continue;
      const int64_t new_ipos = std::min<int64_t>(*ipos > 0 ? *ipos : 0, 15);
      int64_t new_opos = *opos > 7 ? *opos : 7;
      const int64_t shift = 14 + new_ipos - new_opos;
      new_opos = shift > 0 ? new_opos : 14 + new_ipos;
      if (new_ipos != *ipos) {
        changed = true;
        q_->SetPos(inode, new_ipos);
      }
      if (new_opos != *opos) {
        changed = true;
        q_->SetPos(onode, new_opos);
      }
    }
  }

  void ShiftRead() {
    for (int i = 0; i < q_->size(); ++i) {
      const auto& op = q_->node(i).op_type();
      if (op != "Add" && op != "Sub") continue;
      std::vector<int> nodes;
      std::vector<int64_t> poses;
      if (!Poses(i, &nodes, &poses)) continue;
      if (poses.empty()) {
        throw std::invalid_argument(
            "attempt to get argmax of an empty sequence");
      }
      const size_t hi = std::max_element(poses.begin(), poses.end()) -
                        poses.begin();  // (the first maximum, as np.argmax)
      const size_t lo =
          std::min_element(poses.begin(), poses.end()) - poses.begin();
      if (poses[hi] - poses[lo] > 7) {
        changed = true;
        q_->SetPos(nodes[hi], poses[lo] + 7);
      }
    }
  }

  void ShiftWrite() {
    for (int i = 0; i < q_->size(); ++i) {
      const auto& op = q_->node(i).op_type();
      if (op != "Add" && op != "Mul") continue;
      std::vector<int> nodes;
      std::vector<int64_t> poses;
      if (!Poses(i, &nodes, &poses)) continue;
      const int onode = q_->OposNode(i);
      const auto opos = q_->Pos(onode);
      if (!opos) continue;
      if (poses.empty()) {
        throw std::invalid_argument("min() arg is an empty sequence");
      }
      if (op == "Add") {
        const int64_t mn = *std::min_element(poses.begin(), poses.end());
        const int64_t sw = mn - *opos;
        std::optional<int64_t> new_sw;
        if (sw < -7) {
          new_sw = -7;
        } else if (sw > 25) {
          new_sw = 25;
        }
        if (new_sw) {
          changed = true;
          q_->SetPos(onode, mn - *new_sw);
        }
      } else {  // Mul: no change flag in Quark (its loop can end early)
        int64_t sum = 0;
        for (int64_t p : poses) sum += p;
        const int64_t sw = sum - *opos;
        std::optional<int64_t> new_sw;
        if (sw < 0) {
          new_sw = 0;
        } else if (sw > 32) {
          new_sw = 32;
        }
        if (new_sw) q_->SetPos(onode, sum - *new_sw);
      }
    }
  }

  void AlignConcat() {
    for (int i = 0; i < q_->size(); ++i) {
      const auto& n = q_->node(i);
      if (n.op_type() != "Concat") continue;
      const int onode = q_->OposNode(i);
      const auto opos = q_->Pos(onode);
      if (!opos) continue;
      std::vector<int> inodes;
      for (int k = 0; k < n.input_size(); ++k) {
        inodes.push_back(q_->IposNodeById(i, k));
      }
      int64_t min_pos = *opos;
      for (int in : inodes) {
        const auto p = q_->Pos(in);
        if (p) min_pos = std::min(min_pos, *p);
      }
      if (*opos != min_pos) {
        changed = true;
        q_->SetPos(onode, min_pos);
      }
      for (int in : inodes) {
        const auto p = q_->Pos(in);  // (re-read: a scale may be shared)
        if (in >= 0 && p && *p != min_pos) {
          changed = true;
          q_->SetPos(in, min_pos);
        }
      }
    }
  }

  void AlignUnary(const std::unordered_set<std::string>& ops) {
    for (int i = 0; i < q_->size(); ++i) {
      if (!Has(ops, q_->node(i).op_type())) continue;
      const int inode = q_->IposNode(i), onode = q_->OposNode(i);
      const auto ipos = q_->Pos(inode), opos = q_->Pos(onode);
      if (!ipos || !opos) continue;
      if (*opos > *ipos) {
        changed = true;
        q_->SetPos(onode, *ipos);
      } else if (*opos < *ipos) {
        changed = true;
        q_->SetPos(inode, *opos);
      }
    }
  }

 private:
  NpuGraph* q_;
};

// _insert_mul: Mul(node output, scale) under the original output name, its
// Constant and the Mul appended at the end of the node list.
void InsertMul(std::vector<onnx::NodeProto>* nodes,
               std::vector<int64_t>* origin, size_t i, double scale) {
  onnx::NodeProto& node = (*nodes)[i];
  const std::string out = Out0(node);
  const std::string pre = out + "_Mul", cst = out + "_Scale";
  if (node.name().empty()) node.set_name(out);
  node.set_output(0, pre);
  onnx::NodeProto c = MakeNode("Constant", {}, {cst});
  onnx::TensorProto t;
  t.set_data_type(onnx::TensorProto::FLOAT);
  t.add_float_data(static_cast<float>(scale));
  t.set_name("scale");
  *c.add_attribute() = TensorAttr("value", t);
  nodes->push_back(std::move(c));
  nodes->push_back(MakeNode("Mul", {pre, cst}, {out}, pre));
  origin->push_back(-1);
  origin->push_back(-1);
}

// _float_source: the float tensor behind `tensor` (through its DQ and the
// node before that); "" for a DQ writing a graph output.
std::string FloatSource(
    const std::vector<onnx::NodeProto>& nodes,
    const std::unordered_map<std::string, size_t>& producers,
    std::string tensor, const std::unordered_set<std::string>& graph_outputs) {
  auto it = producers.find(tensor);
  if (it != producers.end() &&
      nodes[it->second].op_type() == "DequantizeLinear") {
    if (Has(graph_outputs, tensor)) return "";
    tensor = In0(nodes[it->second]);
    auto q = producers.find(tensor);
    if (q != producers.end()) tensor = In0(nodes[q->second]);
  }
  return tensor;
}

// softmax_dpu_nodes
std::vector<onnx::NodeProto> SoftmaxDpuNodes(const onnx::NodeProto& node,
                                             int64_t opset) {
  std::vector<onnx::NodeProto> out;
  if (opset < 7) return out;
  int64_t axis = -1;
  for (const auto& a : node.attribute()) {
    if (a.name() == "axis") axis = a.i();
  }
  const std::string sm = node.name();
  const int32_t bf16 = onnx::TensorProto::BFLOAT16;
  const int32_t f32 = onnx::TensorProto::FLOAT;
  auto cnst = [&](const std::string& name, int32_t dtype,
                  const std::vector<int64_t>& dims, double val) {
    onnx::NodeProto c = MakeNode("Constant", {}, {name + "_output"}, name);
    onnx::TensorProto t = MakeScalarTensor(name + "_value", dtype, val);
    for (int64_t d : dims) t.add_dims(d);
    *c.add_attribute() = TensorAttr("value", t);
    out.push_back(std::move(c));
    return name;
  };
  auto op = [&](const std::string& op_type, const std::string& name,
                const std::vector<std::string>& ins,
                std::vector<onnx::AttributeProto> attrs = {}) {
    std::vector<std::string> inputs;
    for (const auto& i : ins) inputs.push_back(i + "_output");
    onnx::NodeProto n = MakeNode(op_type, inputs, {name + "_output"}, name);
    for (auto& a : attrs) *n.add_attribute() = std::move(a);
    out.push_back(std::move(n));
    return name;
  };
  auto to = [](int32_t t) {
    return std::vector<onnx::AttributeProto>{IntAttr("to", t)};
  };
  // exp by polynomial approximation
  const std::string ns = sm + "/exp_poly";
  {
    onnx::NodeProto c = MakeNode(
        "Cast", {In0(node)}, {ns + "/round/cast_output"}, ns + "/round/cast");
    *c.add_attribute() = IntAttr("to", bf16);
    out.push_back(std::move(c));
  }
  const std::string cast0 = ns + "/round/cast";
  const auto rcp = cnst(ns + "/round/rcp_ln2", bf16, {}, 1.4426950408889634);
  const auto mul0 = op("Mul", ns + "/round/mul", {cast0, rcp});
  const auto rnd = op("Floor", ns + "/round/round", {mul0});
  const auto ln2 = cnst(ns + "/modulo/ln2", bf16, {}, 0.6931471805599453);
  const auto mul1 = op("Mul", ns + "/modulo/mul", {rnd, ln2});
  const auto sub1 = op("Sub", ns + "/modulo/sub", {cast0, mul1});
  const std::string pa = ns + "/poly_approx";
  const auto c1 = op("Cast", pa + "/cast_1", {sub1}, to(f32));
  const auto a3 = cnst(pa + "/alpha_3", bf16, {}, 0.21875);
  const auto c2 = op("Cast", pa + "/cast_2", {a3}, to(f32));
  const auto m2 = op("Mul", pa + "/mul_2", {c1, c2});
  const auto a2 = cnst(pa + "/alpha_2", bf16, {}, 0.486328125);
  const auto c3 = op("Cast", pa + "/cast_3", {a2}, to(f32));
  const auto ad0 = op("Add", pa + "/add", {m2, c3});
  const auto c4 = op("Cast", pa + "/cast_4", {ad0}, to(bf16));
  const auto c5 = op("Cast", pa + "/cast_5", {c4}, to(f32));
  const auto m3 = op("Mul", pa + "/mul_3", {c1, c5});
  const auto a1 = cnst(pa + "/alpha_1", bf16, {}, 1.0);
  const auto c6 = op("Cast", pa + "/cast_6", {a1}, to(f32));
  const auto ad1 = op("Add", pa + "/add_1", {m3, c6});
  const auto c7 = op("Cast", pa + "/cast_7", {ad1}, to(bf16));
  const auto c8 = op("Cast", pa + "/cast_8", {c7}, to(f32));
  const auto m4 = op("Mul", pa + "/mul_4", {c1, c8});
  const auto a0 = cnst(pa + "/alpha_0", bf16, {}, 1.0);
  const auto c9 = op("Cast", pa + "/cast_9", {a0}, to(f32));
  const auto ad2 = op("Add", pa + "/add_2", {m4, c9});
  const auto c10 = op("Cast", pa + "/cast_10", {ad2}, to(bf16));
  const auto px = cnst(ns + "/pow/pow/x", bf16, {}, 2.0);
  const auto pw = op("Pow", ns + "/pow/pow", {px, rnd});
  const auto exp_x = op("Mul", ns + "/exp_x", {pw, c10});
  // the sum over the axis, in bfloat16
  const std::string es = sm + "/exp_sum";
  std::string sm_sum;
  if (opset <= 12) {
    sm_sum = op("ReduceSum", es + "/sum", {exp_x},
                {IntsAttr("axes", {axis}), IntAttr("keepdims", 1)});
  } else {
    const auto ax =
        cnst(es + "/sum/reduction_indices", onnx::TensorProto::INT64, {1},
             static_cast<double>(axis));
    sm_sum =
        op("ReduceSum", es + "/sum", {exp_x, ax}, {IntAttr("keepdims", 1)});
  }
  const auto total =
      op("Cast", es + "/cast_reduce_sum_out_16", {sm_sum}, to(bf16));
  const auto div = op("Div", sm + "/div", {exp_x, total});
  onnx::NodeProto last =
      MakeNode("Cast", {div + "_output"}, {Out0(node)}, sm + "/output_cast");
  *last.add_attribute() = IntAttr("to", f32);
  out.push_back(std::move(last));
  return out;
}

// Python list indexing (negative from the end).
int64_t ListAt(const std::vector<int64_t>& v, int64_t i) {
  const int64_t n = static_cast<int64_t>(v.size());
  if (i < -n || i >= n) throw std::out_of_range("list index out of range");
  return v[static_cast<size_t>(i < 0 ? i + n : i)];
}

}  // namespace

onnx::ModelProto SimulateDpu(const onnx::ModelProto& model,
                             const DpuSimulateOptions& opt) {
  onnx::ModelProto m = model;
  onnx::GraphProto* g = m.mutable_graph();
  std::vector<onnx::NodeProto> nodes(g->node().begin(), g->node().end());
  std::vector<int64_t> origin(nodes.size());
  for (size_t i = 0; i < nodes.size(); ++i) origin[i] = static_cast<int64_t>(i);
  // (should_simulate is only ever asked about the model's own nodes)
  auto sim = [&](size_t i) {
    return origin[i] < 0 || !opt.unsimulated.count(origin[i]);
  };
  // (shapes are those of the graph before any rewrite -- Quark's value_info)
  std::unordered_map<std::string, std::vector<int64_t>> shapes;
  if (opt.value_info && (opt.avg_pool || opt.reduce_mean)) {
    try {
      onnx::ModelProto probe = model;
      bool low = false;
      for (const auto& o : model.opset_import()) {
        if (IsDefaultDomain(o.domain()) && o.version() < 10) low = true;
      }
      if (low) {
        // (the Q/DQ nodes are opset 10 ops and would stop shape inference
        // below that; the shapes of the float ops do not depend on it)
        for (auto& o : *probe.mutable_opset_import()) {
          if (IsDefaultDomain(o.domain())) o.set_version(10);
        }
      }
      onnx::ShapeInferenceOptions options{false, 0, false};
      onnx::shape_inference::InferShapes(
          probe, onnx::OpSchemaRegistry::Instance(), options);
      // (Quark looks shapes up in value_info alone: a graph input or output
      // has none, and its pool / mean is left unconverted)
      for (const auto& vi : probe.graph().value_info()) {
        if (!vi.type().has_tensor_type()) continue;
        std::vector<int64_t> dims;
        for (const auto& d : vi.type().tensor_type().shape().dim()) {
          dims.push_back(d.dim_value());
        }
        shapes[vi.name()] = std::move(dims);
      }
    } catch (const std::exception&) {
      shapes.clear();
    }
  }
  if (opt.leaky_relu) {
    for (size_t i = 0; i < nodes.size(); ++i) {
      if (nodes[i].op_type() != "LeakyRelu" || !sim(i)) continue;
      for (auto& a : *nodes[i].mutable_attribute()) {
        if (a.name() == "alpha") {
          a.set_f(static_cast<float>(DpuLeakyReluAlpha(a.f())));
        }
      }
    }
  }
  if (opt.sigmoid) {
    // (the replacement is appended at the end of the graph, as in Quark)
    std::vector<onnx::NodeProto> kept, added;
    std::vector<int64_t> kept_origin;
    for (size_t i = 0; i < nodes.size(); ++i) {
      const auto& n = nodes[i];
      if (n.op_type() == "Sigmoid" && sim(i)) {
        onnx::NodeProto h =
            MakeNode("HardSigmoid", {n.input().begin(), n.input().end()},
                     {n.output().begin(), n.output().end()}, n.name());
        *h.add_attribute() = FloatAttr("alpha", 1.0 / 6.0);
        added.push_back(std::move(h));
      } else {
        kept.push_back(n);
        kept_origin.push_back(origin[i]);
      }
    }
    for (auto& n : added) {
      kept.push_back(std::move(n));
      kept_origin.push_back(-1);
    }
    nodes = std::move(kept);
    origin = std::move(kept_origin);
  }
  if (opt.hard_sigmoid) {
    const size_t count = nodes.size();
    for (size_t i = 0; i < count; ++i) {
      if (nodes[i].op_type() == "HardSigmoid" && IsHardSigmoid(nodes[i]) &&
          !opt.nodes_to_skip.count(nodes[i].name())) {
        InsertMul(&nodes, &origin, i, kHardSigmoidScale);
      }
    }
  }
  std::unordered_map<std::string, size_t> producers;
  for (size_t i = 0; i < nodes.size(); ++i) {
    for (const auto& o : nodes[i].output()) producers[o] = i;
  }
  std::unordered_set<std::string> out_names;
  for (const auto& o : g->output()) out_names.insert(o.name());
  auto shape_of = [&](const std::string& t) -> const std::vector<int64_t>* {
    auto it = shapes.find(t);
    return it == shapes.end() ? nullptr : &it->second;
  };
  if (opt.avg_pool) {
    const size_t count = nodes.size();
    for (size_t i = 0; i < count; ++i) {
      const auto& n = nodes[i];
      if (!IsAvgPool(n.op_type()) || !sim(i)) continue;
      int64_t kh = 0, kw = 0;
      bool ok = false;
      if (n.op_type() == "GlobalAveragePool") {
        const auto* shape =
            shape_of(FloatSource(nodes, producers, In0(n), out_names));
        if (shape == nullptr || shape->empty()) continue;
        if (shape->size() == 4 && (*shape)[2] == (*shape)[3]) {
          ok = true, kh = (*shape)[2], kw = (*shape)[3];
        }
      } else {
        const auto* ks = FindAttr(n, "kernel_shape");
        if (ks != nullptr && ks->ints_size() == 2 &&
            ks->ints(0) == ks->ints(1)) {
          ok = true, kh = ks->ints(0), kw = ks->ints(1);
        }
      }
      if (ok && kh * kw > 0) {
        InsertMul(&nodes, &origin, i, AvgPoolDpuScale(kh, kw));
      }
    }
  }
  if (opt.reduce_mean) {
    const size_t count = nodes.size();
    for (size_t i = 0; i < count; ++i) {
      const auto& n = nodes[i];
      if (n.op_type() != "ReduceMean" || !sim(i)) continue;
      const auto* shape =
          shape_of(FloatSource(nodes, producers, In0(n), out_names));
      std::optional<std::vector<int64_t>> axes;
      if (n.input_size() == 1) {
        const auto* a = FindAttr(n, "axes");
        if (a != nullptr) axes.emplace(a->ints().begin(), a->ints().end());
      } else if (n.input_size() == 2) {
        const auto inits = InitIndex(*g);
        auto it = inits.find(n.input(1));
        if (it != inits.end()) {
          const Arr a = ToArray(g->initializer(it->second));
          if (IsFloatDT(a.dt)) {
            throw std::invalid_argument(
                "list indices must be integers or slices, not float");
          }
          if (a.shape.empty()) {
            throw std::invalid_argument("'int' object is not iterable");
          }
          axes.emplace();
          for (double x : a.v) axes->push_back(static_cast<int64_t>(x));
        }
      }
      if (axes && shape != nullptr && !shape->empty()) {
        int64_t rec = 1;
        for (int64_t a : *axes) rec *= ListAt(*shape, a);
        if (rec > 0) InsertMul(&nodes, &origin, i, ReciprocalDpuScale(rec));
      }
    }
  }
  if (opt.softmax) {
    const int64_t opset = DefaultOpset(m);
    std::vector<onnx::NodeProto> kept, added;
    std::vector<int64_t> kept_origin;
    for (size_t i = 0; i < nodes.size(); ++i) {
      if (nodes[i].op_type() == "Softmax" && sim(i)) {
        auto repl = SoftmaxDpuNodes(nodes[i], opset);
        if (!repl.empty()) {
          for (auto& r : repl) added.push_back(std::move(r));
          continue;
        }
      }
      kept.push_back(nodes[i]);
      kept_origin.push_back(origin[i]);
    }
    for (auto& n : added) {
      kept.push_back(std::move(n));
      kept_origin.push_back(-1);
    }
    nodes = std::move(kept);
    origin = std::move(kept_origin);
  }
  if (opt.instance_norm) {
    std::vector<onnx::NodeProto> kept, added;
    std::vector<int64_t> kept_origin;
    for (size_t i = 0; i < nodes.size(); ++i) {
      const auto& n = nodes[i];
      if (n.op_type() == "InstanceNormalization" && sim(i)) {
        const auto* e = FindAttr(n, "epsilon");
        const std::string domain = kCopDomain;
        onnx::NodeProto x =
            MakeNode("ExtendedInstanceNormalization",
                     {n.input().begin(), n.input().end()},
                     {n.output().begin(), n.output().end()}, n.name(), &domain);
        *x.add_attribute() = FloatAttr("epsilon", e ? e->f() : 1e-5);
        added.push_back(std::move(x));
        continue;
      }
      kept.push_back(n);
      kept_origin.push_back(origin[i]);
    }
    const bool any = !added.empty();
    for (auto& n : added) {
      kept.push_back(std::move(n));
      kept_origin.push_back(-1);
    }
    nodes = std::move(kept);
    origin = std::move(kept_origin);
    if (any) AddOpset(&m, kCopDomain);
  }
  if (opt.clip) {
    const auto inits = InitIndex(*g);
    for (size_t i = 0; i < nodes.size(); ++i) {
      auto& n = nodes[i];
      if (n.op_type() != "Clip" || !sim(i)) continue;
      for (int k : {1, 2}) {
        const double dflt = k == 1 ? -128.0 : 127.0;
        const std::string name = n.input_size() > k ? n.input(k) : "";
        auto it = inits.find(name);
        if (it != inits.end()) {
          onnx::TensorProto* t = g->mutable_initializer(it->second);
          int64_t v = RoundToInt(ToArray(*t).item());
          v = std::max<int64_t>(-128, std::min<int64_t>(127, v));
          *t = FromArray(Scalar(static_cast<double>(v), DT::F32), name);
        } else if (name.empty()) {
          const std::string fresh = (n.name().empty() ? Out0(n) : n.name()) +
                                    (k == 1 ? "_dpu_min" : "_dpu_max");
          while (n.input_size() <= k) n.add_input("");
          n.set_input(k, fresh);
          *g->add_initializer() = FromArray(Scalar(dflt, DT::F32), fresh);
        }
      }
    }
  }
  g->clear_node();
  for (auto& n : nodes) *g->add_node() = std::move(n);
  return m;
}

onnx::ModelProto AdjustQuantizeInfo(const onnx::ModelProto& model,
                                    const AdjustQuantizeOptions& opt) {
  onnx::ModelProto m = model;
  std::vector<bool> relu(static_cast<size_t>(m.graph().node_size()), false);
  for (int64_t i : opt.relu_like_nodes) {
    if (i >= 0 && i < static_cast<int64_t>(relu.size())) relu[i] = true;
  }
  NpuGraph graph(&m, std::move(relu));
  Refiner r(&graph);
  int64_t loops = 0;
  static const std::unordered_set<std::string> kPools = {
      "MaxPool", "AveragePool", "GlobalAveragePool"};
  while (r.changed && loops < opt.max_loop_num) {
    ++loops;
    r.changed = false;
    if (opt.align_concat) r.AlignConcat();
    if (opt.align_pool) r.AlignUnary(kPools);
    if (opt.align_pad) r.AlignUnary({"Pad"});
    if (opt.align_slice) r.AlignUnary({"Slice"});
    if (opt.adjust_shift_read) r.ShiftRead();
    if (opt.adjust_shift_write) r.ShiftWrite();
    if (opt.adjust_shift_cut) r.ShiftCut();
    if (opt.adjust_shift_bias) r.ShiftBias();
    if (opt.adjust_hard_sigmoid) r.HardSigmoid();
    if (opt.adjust_shift_swish) r.ShiftSwish();
  }
  return m;
}

onnx::ModelProto ApplyNpuCnnRewrites(
    const onnx::ModelProto& model, bool simulate, bool limitation_check,
    const DpuSimulateOptions& simulate_options,
    const AdjustQuantizeOptions& adjust,
    const std::vector<std::string>& relu_like_ops) {
  // (relu_like looks bounds up among the initializers the model had before
  // the DPU simulation -- by then rewritten in place, none added)
  const auto inits = InitIndex(model.graph());
  onnx::ModelProto out =
      simulate ? SimulateDpu(model, simulate_options) : model;
  if (!limitation_check) return out;
  const std::unordered_set<std::string> ops(relu_like_ops.begin(),
                                            relu_like_ops.end());
  const auto& g = out.graph();
  auto scalar = [&](const std::string& name, double* v) {
    try {
      *v = ToArray(g.initializer(inits.at(name))).item();
      return true;
    } catch (const std::exception&) {
      return false;
    }
  };
  AdjustQuantizeOptions a = adjust;
  a.relu_like_nodes.clear();
  for (int i = 0; i < g.node_size(); ++i) {
    const auto& n = g.node(i);
    if (!Has(ops, n.op_type())) continue;
    if (n.op_type() == "Clip") {
      if (n.input_size() != 3 || !Has(inits, n.input(1)) ||
          !Has(inits, n.input(2))) {
        continue;
      }
      double lo = 0, hi = 0;
      if (!scalar(n.input(1), &lo) || !scalar(n.input(2), &hi)) continue;
      if (!(Approx(lo, 0.0) && (Approx(hi, 6.0) || Approx(hi, 1.0)))) continue;
    }
    a.relu_like_nodes.insert(i);
  }
  return AdjustQuantizeInfo(out, a);
}

// ---------------------------------------------------------------------------
// quark_mixing

namespace {

enum class Kind { kInt, kHalf, kBlock };

Kind KindOf(const std::string& dtype) {
  static const std::set<std::string> kInt = {"int8",   "uint8", "int16",
                                             "uint16", "int32", "uint32"};
  if (Has(kInt, dtype)) return Kind::kInt;
  if (dtype == "float16" || dtype == "bfloat16") return Kind::kHalf;
  NodeSpec(dtype, 1, nullptr);  // raises for an unknown dtype
  return Kind::kBlock;
}

// _qmin_qmax (Quark's get_qmin_qmax_for_qType, reduce_range=False)
void QminQmax(const std::string& dtype, bool symmetric, Arr* qmin, Arr* qmax) {
  if (dtype == "float16") {
    *qmin = Scalar(-65504.0, DT::F32), *qmax = Scalar(65504.0, DT::F32);
    return;
  }
  if (dtype == "bfloat16") {
    *qmin = Scalar(-3.38953139e38, DT::F32);
    *qmax = Scalar(3.38953139e38, DT::F32);
    return;
  }
  const DT d = DtypeOfName(dtype);
  double lo = 0, hi = 0;
  switch (d) {
    case DT::U8:
      lo = 0, hi = 255;
      break;
    case DT::I8:
      lo = symmetric ? -127 : -128, hi = 127;
      break;
    case DT::U16:
      lo = 0, hi = 65535;
      break;
    case DT::I16:
      lo = symmetric ? -32767 : -32768, hi = 32767;
      break;
    case DT::U32:
      lo = 0, hi = 4294967295.0;
      break;
    case DT::I32:
      lo = symmetric ? -2147483647.0 : -2147483648.0, hi = 2147483647.0;
      break;
    default:
      throw std::invalid_argument("'" + dtype + "'");
  }
  *qmin = Scalar(lo, d), *qmax = Scalar(hi, d);
}

// The clamps and symmetry compute_scale_zp / compute_scale_zp_fp share.
void ClampRange(Arr* rmin, Arr* rmax, bool symmetric) {
  *rmin = Minimum(*rmin, Scalar(0, rmin->dt));
  *rmax = Maximum(*rmax, Scalar(0, rmax->dt));
  const double half = static_cast<double>(FLT_MAX / 2.0f);
  // (rmin < -f32max / 2 compares exact values; full_like rounds into dtype)
  if (rmin->v[0] < -half) *rmin = Scalar(-half, rmin->dt);
  if (rmax->v[0] > half) *rmax = Scalar(half, rmax->dt);
  if (symmetric) {
    Arr absmax = Maximum(Abs(*rmin), Abs(*rmax));
    *rmin = Neg(absmax);
    *rmax = absmax;
  }
}

// compute_scale_zp -> (zero point in the integer dtype, scale in rmax's).
void ComputeScaleZp(Arr rmin, Arr rmax, const std::string& dtype,
                    bool symmetric, bool pof2, Arr* zp_out, Arr* scale_out) {
  Arr qmin, qmax;
  QminQmax(dtype, symmetric, &qmin, &qmax);
  ClampRange(&rmin, &rmax, symmetric);
  const Arr dr = Cast(Sub(rmax, rmin), DT::F64);
  const Arr dq = Sub(Cast(qmax, DT::F64), Cast(qmin, DT::F64));
  Arr scale = Div(dr, dq);
  if (std::isnan(scale.v[0])) {
    throw std::invalid_argument(
        "NaN detected, please check the correctness of the model");
  }
  Arr zero_point;
  if (scale.v[0] < Tiny(rmax.dt)) {
    scale = Scalar(1.0, rmax.dt);
    zero_point = Scalar(0, qmin.dt);
  } else {
    zero_point = Cast(Round(Sub(qmin, Div(rmin, scale))), qmin.dt);
    scale = Cast(scale, rmax.dt);
  }
  const bool fix = symmetric && dtype == "uint8";
  if (!pof2) {
    if (fix && zero_point.v[0] == 127) zero_point = Scalar(128, qmin.dt);
    *zp_out = zero_point, *scale_out = scale;
    return;
  }
  const int64_t pos = Scale2Pos(scale.v[0]);
  const Arr pof2_scale = Scalar(Pos2Scale(pos), scale.dt);
  const Arr new_rmin = Minimum(
      Mul(Sub(Cast(qmin, DT::F32), Cast(zero_point, DT::F32)), pof2_scale),
      Scalar(0, rmin.dt));
  Arr new_zp = Cast(Round(Sub(qmin, Div(new_rmin, pof2_scale))), qmin.dt);
  if (fix && new_zp.v[0] == 127) new_zp = Scalar(128, qmin.dt);
  *zp_out = new_zp, *scale_out = pof2_scale;
}

// compute_scale_zp_fp -> (zero point in rmax's dtype, scale 1.0 likewise).
void ComputeScaleZpFp(Arr rmin, Arr rmax, const std::string& dtype,
                      bool symmetric, Arr* zp_out, Arr* scale_out) {
  Arr qmin, qmax;
  QminQmax(dtype, symmetric, &qmin, &qmax);
  ClampRange(&rmin, &rmax, symmetric);
  Tiny(rmax.dt);  // (np.finfo refuses an integer dtype)
  const Arr scale = Scalar(1.0, rmax.dt);
  if (symmetric) {
    *zp_out = Scalar(0, scale.dt);
  } else {
    *zp_out = Cast(Round(Sub(qmin, Div(rmin, scale))), scale.dt);
  }
  *scale_out = scale;
}

// An insertion-ordered {name: TensorProto} with Python dict semantics.
class OrderedInits {
 public:
  onnx::TensorProto* Find(const std::string& name) {
    auto it = index_.find(name);
    return it == index_.end() ? nullptr : &items_[it->second].second;
  }
  // d[name] = t: replaces in place, or appends.
  void Assign(const std::string& name, onnx::TensorProto t) {
    auto it = index_.find(name);
    if (it != index_.end()) {
      items_[it->second].second = std::move(t);
      return;
    }
    index_[name] = items_.size();
    items_.emplace_back(name, std::move(t));
    alive_.push_back(true);
  }
  void Pop(const std::string& name) {
    auto it = index_.find(name);
    if (it == index_.end()) return;
    alive_[it->second] = false;
    index_.erase(it);
  }
  // d.pop(name); d[name] = t: moves to the end.
  void Reset(const std::string& name, onnx::TensorProto t) {
    Pop(name);
    Assign(name, std::move(t));
  }
  bool Contains(const std::string& name) const { return Has(index_, name); }
  template <typename F>
  void ForEach(F f) const {
    for (size_t i = 0; i < items_.size(); ++i) {
      if (alive_[i]) f(items_[i].first, items_[i].second);
    }
  }

 private:
  std::vector<std::pair<std::string, onnx::TensorProto>> items_;
  std::vector<bool> alive_;
  std::unordered_map<std::string, size_t> index_;
};

// A slot: (fn,) when `fn`, else (dq, q) with either possibly None.
struct Slot {
  bool fn = false;
  onnx::NodeProto* a = nullptr;
  onnx::NodeProto* b = nullptr;
};

class Mixer {
 public:
  Mixer(const onnx::ModelProto& model,
        const std::unordered_map<std::string, MixRange>* ranges,
        std::string mode)
      : mode_(std::move(mode)), ranges_(ranges) {
    if (mode_ != "propagate" && mode_ != "unshare") {
      throw std::invalid_argument(
          "shared_param_mode must be 'propagate' or 'unshare'");
    }
    meta_ = model;
    meta_.mutable_graph()->clear_node();
    meta_.mutable_graph()->clear_initializer();
    for (const auto& n : model.graph().node()) {
      pool_.push_back(n);
      nodes_.push_back(&pool_.back());
    }
    for (const auto& t : model.graph().initializer())
      inits_.Assign(t.name(), t);
    for (const auto& o : model.graph().output())
      graph_outputs_.insert(o.name());
  }

  void PromoteNode(const std::string& node_name, const MixTargetSpec& spec) {
    if (!(spec.inputs || spec.weight || spec.bias || spec.outputs)) return;
    onnx::NodeProto* target = nullptr;
    for (auto* n : nodes_) {
      const std::string key = !n->name().empty()
                                  ? n->name()
                                  : (n->output_size() ? n->output(0) : "");
      if (key == node_name) {
        target = n;
        break;
      }
    }
    if (target == nullptr) return;
    Maps();
    std::vector<Slot> input_slots, output_slots;
    for (const auto& t : target->input()) input_slots.push_back(InputSlot(t));
    for (const auto& t : target->output())
      output_slots.push_back(OutputSlot(t));
    promoted_nodes_.insert(node_name);
    auto is_const = [&](const Slot& s) {
      if (s.fn) return s.a != nullptr && inits_.Contains(In0(*s.a));
      const onnx::NodeProto* ref = s.b != nullptr ? s.b : s.a;
      return ref != nullptr && ref->input_size() > 0 &&
             inits_.Contains(ref->input(0));
    };
    if (input_slots.size() >= 1) HandleSlot(input_slots[0], spec.inputs, false);
    if (input_slots.size() >= 2) {
      HandleSlot(input_slots[1],
                 is_const(input_slots[1]) ? spec.weight : spec.inputs, false);
    }
    if (input_slots.size() >= 3) {
      if (is_const(input_slots[2])) {
        HandleSlot(input_slots[2], spec.bias, false);
        RefineBiasScale(*target);
      } else {
        HandleSlot(input_slots[2], spec.inputs, false);
      }
    }
    for (size_t i = 3; i < input_slots.size(); ++i) {
      HandleSlot(input_slots[i], spec.inputs, false);
    }
    for (const auto& s : output_slots) HandleSlot(s, spec.outputs, true);
  }

  MixResult Result() {
    MixResult r;
    std::unordered_set<std::string> used = graph_outputs_;
    for (auto* n : nodes_) {
      for (const auto& x : n->input()) {
        if (!x.empty()) used.insert(x);
      }
    }
    onnx::ModelProto m = meta_;
    auto* g = m.mutable_graph();
    std::unordered_set<std::string> known;
    inits_.ForEach([&](const std::string& name, const onnx::TensorProto&) {
      known.insert(name);
    });
    for (const auto& v : g->input()) known.insert(v.name());
    for (auto* n : StableToposort(known)) *g->add_node() = *n;
    inits_.ForEach([&](const std::string& name, const onnx::TensorProto& t) {
      if (Has(used, name)) *g->add_initializer() = t;
    });
    // value_info of a tensor a quantizer now writes in another dtype is stale
    std::unordered_set<std::string> retyped;
    for (auto* n : nodes_) {
      if (IsQOp(n->op_type()) || IsDqOp(n->op_type()) || IsFnOp(n->op_type())) {
        for (const auto& o : n->output()) retyped.insert(o);
      }
    }
    google::protobuf::RepeatedPtrField<onnx::ValueInfoProto> keep;
    for (const auto& v : g->value_info()) {
      if (!Has(retyped, v.name())) *keep.Add() = v;
    }
    g->mutable_value_info()->Swap(&keep);
    std::set<std::string> domains;
    for (const auto& o : m.opset_import()) domains.insert(o.domain());
    for (auto* n : nodes_) {
      if (!n->domain().empty() && !Has(domains, n->domain())) {
        auto* op = m.add_opset_import();
        op->set_domain(n->domain());
        op->set_version(1);
        domains.insert(n->domain());
      }
    }
    r.model = std::move(m);
    r.promoted_tensors.assign(promoted_tensors_.begin(),
                              promoted_tensors_.end());
    r.promoted_nodes.assign(promoted_nodes_.begin(), promoted_nodes_.end());
    r.warnings = warnings_;
    return r;
  }

 private:
  // _toposort: stable topological order.
  std::vector<onnx::NodeProto*> StableToposort(
      const std::unordered_set<std::string>& known) {
    std::unordered_set<std::string> produced;
    for (auto* n : nodes_) {
      for (const auto& o : n->output()) {
        if (!o.empty()) produced.insert(o);
      }
    }
    std::unordered_set<std::string> done = known;
    for (auto* n : nodes_) {
      for (const auto& x : n->input()) {
        if (!x.empty() && !Has(produced, x)) done.insert(x);
      }
    }
    std::vector<onnx::NodeProto*> todo = nodes_, out;
    while (!todo.empty()) {
      std::vector<onnx::NodeProto*> rest;
      bool progressed = false;
      for (auto* n : todo) {
        bool ready = true;
        for (const auto& x : n->input()) {
          if (!x.empty() && !Has(done, x)) {
            ready = false;
            break;
          }
        }
        if (ready) {
          out.push_back(n);
          for (const auto& o : n->output()) {
            if (!o.empty()) done.insert(o);
          }
          progressed = true;
        } else {
          rest.push_back(n);
        }
      }
      if (!progressed) throw std::invalid_argument("the graph is not a DAG");
      todo = std::move(rest);
    }
    return out;
  }

  void Maps() {
    out_to_node_.clear();
    in_to_nodes_.clear();
    for (auto* n : nodes_) {
      for (const auto& o : n->output()) out_to_node_[o] = n;
      for (const auto& x : n->input()) in_to_nodes_[x].push_back(n);
    }
  }

  void Remove(onnx::NodeProto* node) {
    auto it = std::find(nodes_.begin(), nodes_.end(), node);
    if (it != nodes_.end()) nodes_.erase(it);
  }

  std::optional<Arr> Array(const std::string& name) {
    onnx::TensorProto* t = inits_.Find(name);
    if (t == nullptr) return std::nullopt;
    return ToArray(*t);
  }

  void SetInit(const std::string& name, const Arr& value) {
    inits_.Reset(name, FromArray(value, name));
  }

  Slot InputSlot(const std::string& tensor) {
    auto it = out_to_node_.find(tensor);
    if (it != out_to_node_.end() && IsFnOp(it->second->op_type())) {
      return Slot{true, it->second, nullptr};
    }
    return FindInputQdq(tensor);
  }

  Slot FindInputQdq(const std::string& tensor) {
    auto it = out_to_node_.find(tensor);
    if (it == out_to_node_.end()) return {};
    onnx::NodeProto* dq = it->second;
    if (!IsDqOp(dq->op_type())) return {};
    auto qt = out_to_node_.find(In0(*dq));
    if (qt == out_to_node_.end()) return Slot{false, dq, nullptr};
    if (!IsQOp(qt->second->op_type())) return Slot{false, dq, nullptr};
    return Slot{false, dq, qt->second};
  }

  Slot OutputSlot(const std::string& tensor) {
    auto it = in_to_nodes_.find(tensor);
    if (it == in_to_nodes_.end()) return {};
    const auto& readers = it->second;
    if (!readers.empty() && IsFnOp(readers[0]->op_type())) {
      return Slot{true, readers[0], nullptr};
    }
    if (readers.size() != 1) {
      throw std::logic_error("output '" + tensor +
                             "' is read by several nodes (Quark asserts this "
                             "too)");
    }
    onnx::NodeProto* q = readers[0];
    if (!IsQOp(q->op_type())) return {};
    auto dt = in_to_nodes_.find(Out0(*q));
    if (dt == in_to_nodes_.end()) return Slot{false, nullptr, q};
    onnx::NodeProto* dq = dt->second[0];
    if (!IsDqOp(dq->op_type())) return Slot{false, nullptr, q};
    return Slot{false, dq, q};
  }

  // _dequantize_weight: float data of a DQ-only constant.
  std::optional<Arr> DequantizeWeight(const onnx::NodeProto& dq) {
    auto codes = Array(In0(dq));
    if (!codes || dq.input_size() < 3) return std::nullopt;
    auto scale = Array(dq.input(1));
    auto zp = Array(dq.input(2));
    if (!scale || !zp) return std::nullopt;
    return Mul(Sub(Cast(*codes, DT::F32), Cast(*zp, DT::F32)),
               Cast(*scale, DT::F32));
  }

  void ScaleZpFromRange(const Arr& rmin, const Arr& rmax, const MixPrecision& p,
                        Arr* scale, Arr* zp) {
    Arr z, s;
    DT zp_dt;
    if (KindOf(p.dtype) == Kind::kHalf) {
      ComputeScaleZpFp(rmin, rmax, p.dtype, p.symmetric, &z, &s);
      zp_dt = DtypeOfName(p.dtype);
    } else {
      ComputeScaleZp(rmin, rmax, p.dtype, p.symmetric, p.pof2, &z, &s);
      zp_dt = DtypeOfName(p.dtype);
    }
    *scale = Reshape(Cast(s, rmin.dt), {});
    *zp = Reshape(Cast(z, zp_dt), {});
  }

  bool ComputeScaleZpFor(const std::string& float_tensor,
                         const onnx::NodeProto* dq, const MixPrecision& p,
                         Arr* scale, Arr* zp) {
    if (!float_tensor.empty()) {
      const MixRange* r = nullptr;
      if (ranges_ != nullptr) {
        auto it = ranges_->find(float_tensor);
        if (it != ranges_->end()) r = &it->second;
      }
      if (r != nullptr) {
        // (Quark's calibrators report float32; a float16 range stays)
        const DT d = r->f16 ? DT::F16 : DT::F32;
        Arr rmin = Scalar(r->nan_lo ? NAN : r->lo, d);
        Arr rmax = Scalar(r->nan_hi ? NAN : r->hi, d);
        if (dq != nullptr && dq->input_size() > 1) {
          auto existing = Array(dq->input(1));
          if (existing && existing->dt != rmin.dt) {
            rmin = Cast(rmin, existing->dt);
            rmax = Cast(rmax, existing->dt);
          }
        }
        ScaleZpFromRange(rmin, rmax, p, scale, zp);
        return true;
      }
      auto init = Array(float_tensor);
      if (init) {
        ScaleZpFromRange(ReduceAll(*init, false), ReduceAll(*init, true), p,
                         scale, zp);
        return true;
      }
    }
    if (dq != nullptr) {
      auto data = DequantizeWeight(*dq);
      if (data) {
        ScaleZpFromRange(ReduceAll(*data, false), ReduceAll(*data, true), p,
                         scale, zp);
        return true;
      }
    }
    return false;
  }

  static void QdqNameDomain(const std::string& dtype, std::string* q,
                            std::string* dq, std::string* domain) {
    if (dtype == "int8" || dtype == "uint8") {
      *q = "QuantizeLinear", *dq = "DequantizeLinear", *domain = "";
    } else if (dtype == "int16" || dtype == "uint16" || dtype == "int32") {
      *q = "QuantizeLinear", *dq = "DequantizeLinear", *domain = kMsDomain;
    } else {
      *q = "ExtendedQuantizeLinear", *dq = "ExtendedDequantizeLinear";
      *domain = kCopDomain;
    }
  }

  void ApplyScaleZp(onnx::NodeProto* dq, onnx::NodeProto* q, const Arr& scale,
                    const Arr& zp, const std::string& dtype, bool symmetric) {
    std::optional<Arr> float_data;
    if (q == nullptr) float_data = DequantizeWeight(*dq);
    std::string q_name, dq_name, domain;
    QdqNameDomain(dtype, &q_name, &dq_name, &domain);
    dq->set_op_type(dq_name);
    dq->set_domain(domain);
    if (q != nullptr) {
      q->set_op_type(q_name);
      q->set_domain(domain);
    }
    std::vector<onnx::NodeProto*> promoted = {dq};
    if (q != nullptr) promoted.push_back(q);
    auto is_promoted = [&](onnx::NodeProto* n) {
      return n == dq || (q != nullptr && n == q);
    };
    auto at = [](const onnx::NodeProto& n, int idx) -> const std::string& {
      if (n.input_size() <= idx) {
        throw std::out_of_range("list index out of range");
      }
      return n.input(idx);
    };
    if (mode_ == "unshare") {
      for (int idx : {1, 2}) {
        const std::string name = at(*dq, idx);
        bool users = false;
        for (auto* n : nodes_) {
          if (n->input_size() > idx && n->input(idx) == name &&
              !is_promoted(n)) {
            users = true;
            break;
          }
        }
        if (!users || !inits_.Contains(name)) continue;
        std::string fresh = name + "_mp";
        for (int counter = 1; inits_.Contains(fresh); ++counter) {
          fresh = name + "_mp" + std::to_string(counter);
        }
        onnx::TensorProto copy = *inits_.Find(name);
        copy.set_name(fresh);
        inits_.Assign(fresh, std::move(copy));
        for (auto* n : promoted) {
          if (n->input_size() > idx && n->input(idx) == name) {
            n->set_input(idx, fresh);
          }
        }
      }
    } else {  // propagate
      for (int idx : {1, 2}) {
        const std::string name = at(*dq, idx);
        for (auto* other : nodes_) {
          if (is_promoted(other)) continue;
          const bool is_q = IsQOp(other->op_type());
          if (!is_q && !IsDqOp(other->op_type())) continue;
          if (other->input_size() <= idx || other->input(idx) != name) continue;
          other->set_op_type(is_q ? q_name : dq_name);
          other->set_domain(domain);
        }
      }
    }
    SetInit(at(*dq, 1), scale);
    SetInit(at(*dq, 2), zp);
    if (q != nullptr) {
      if (at(*q, 1) != dq->input(1)) SetInit(q->input(1), scale);
      if (at(*q, 2) != dq->input(2)) SetInit(q->input(2), zp);
    }
    if (float_data) {
      Arr new_quant;
      if (KindOf(dtype) == Kind::kHalf) {
        new_quant = Cast(*float_data, DtypeOfName(dtype));
      } else {
        Arr qmin, qmax;
        QminQmax(dtype, symmetric, &qmin, &qmax);
        new_quant =
            Cast(Clip(Round(Add(Div(*float_data, scale), zp)), qmin, qmax),
                 DtypeOfName(dtype));
      }
      if (inits_.Contains(In0(*dq))) {
        inits_.Reset(dq->input(0), FromArray(new_quant, dq->input(0)));
      }
    }
  }

  // _refine_bias_scale: the bias scale becomes input_scale * weight_scale.
  void RefineBiasScale(const onnx::NodeProto& node) {
    if (node.input_size() != 3) return;
    Maps();
    const Slot bias = FindInputQdq(node.input(2));
    onnx::NodeProto* dq = bias.a;
    onnx::NodeProto* q = bias.b;
    if (dq == nullptr || dq->input_size() < 3) return;
    const onnx::TensorProto* zp = inits_.Find(dq->input(2));
    if (zp == nullptr || zp->data_type() != onnx::TensorProto::INT32) return;
    onnx::NodeProto* input_dq = FindInputQdq(node.input(0)).a;
    if (input_dq == nullptr) return;
    if (input_dq->input_size() < 2) {
      throw std::out_of_range("list index out of range");
    }
    auto input_scale = Array(input_dq->input(1));
    if (!input_scale) return;
    onnx::NodeProto* weight_dq = FindInputQdq(node.input(1)).a;
    if (weight_dq == nullptr) return;
    if (weight_dq->input_size() < 2) {
      throw std::out_of_range("list index out of range");
    }
    auto weight_scale = Array(weight_dq->input(1));
    if (!weight_scale) return;
    const Arr new_scale =
        Cast(Mul(*input_scale, *weight_scale), input_scale->dt);
    auto must = [&](const std::string& name) {
      onnx::TensorProto* t = inits_.Find(name);
      if (t == nullptr) throw std::out_of_range("KeyError: '" + name + "'");
      return t;
    };
    if (q == nullptr) {
      auto old_scale = Array(dq->input(1));
      auto codes = Array(In0(*dq));
      if (!old_scale || !codes) {
        throw std::logic_error("bias without its scale or codes");
      }
      // (float32 codes * old scale / new scale, truncated to int32 with
      // NaN / overflow as x86 casts them)
      const Arr b =
          Cast(Div(Mul(Cast(*codes, DT::F32), *old_scale), new_scale), DT::I32);
      *must(dq->input(0)) = FromArray(b, dq->input(0));
    } else if ((q->input_size() > 1
                    ? q->input(1)
                    : throw std::out_of_range("list index out of range")) !=
               dq->input(1)) {
      *must(q->input(1)) = FromArray(new_scale, q->input(1));
    }
    *must(dq->input(1)) = FromArray(new_scale, dq->input(1));
    onnx::TensorProto* zpt = must(dq->input(2));
    const std::vector<int64_t> zp_shape(zpt->dims().begin(), zpt->dims().end());
    if (zp_shape != new_scale.shape) {
      // per-channel weights moved to one scale: Quark leaves the old
      // zero-point vector behind, which ONNX Runtime refuses to run
      Arr zeros;
      zeros.dt = DT::I32;
      zeros.shape = new_scale.shape;
      zeros.v.assign(new_scale.v.size(), 0.0);
      *zpt = FromArray(zeros, dq->input(2));
    }
  }

  void PromoteQdqWithQdq(onnx::NodeProto* dq, onnx::NodeProto* q,
                         const MixPrecision& p) {
    std::string float_tensor;
    if (Has(graph_outputs_, Out0(*dq))) {
      float_tensor = dq->output(0);
    } else if (q != nullptr) {
      float_tensor = In0(*q);
    }
    Arr scale, zp;
    if (!ComputeScaleZpFor(float_tensor, dq, p, &scale, &zp)) {
      warnings_.emplace_back("qdq", dq->name());
      return;
    }
    ApplyScaleZp(dq, q, scale, zp, p.dtype, p.symmetric);
  }

  void PromoteQdqWithFn(onnx::NodeProto* dq, onnx::NodeProto* q,
                        const std::string& dtype, bool is_output) {
    const std::string name = dq->name() + "_Mixed_fn";
    if (is_output) {
      const std::string original = Out0(*dq);
      std::string fn_out;
      if (Has(graph_outputs_, original)) {
        fn_out = original;
      } else {
        fn_out = name + "_output";
        for (auto* n : nodes_) {
          for (int i = 0; i < n->input_size(); ++i) {
            if (n->input(i) == original) n->set_input(i, fn_out);
          }
        }
      }
      if (q == nullptr) throw std::logic_error("an output slot without its Q");
      pool_.push_back(MakeBlockNode(dtype, In0(*q), fn_out, 1, name));
      nodes_.push_back(&pool_.back());
      Remove(q);
      Remove(dq);
      return;
    }
    std::string upstream;
    if (q != nullptr) {
      upstream = In0(*q);
    } else {
      auto data = DequantizeWeight(*dq);
      if (data) {
        upstream = In0(*dq) + "_float_Mixed";
        if (!inits_.Contains(upstream)) {
          inits_.Assign(upstream, FromArray(*data, upstream));
        }
      } else {
        upstream = In0(*dq);
      }
    }
    pool_.push_back(MakeBlockNode(dtype, upstream, Out0(*dq), 1, name));
    nodes_.push_back(&pool_.back());
    if (q != nullptr) Remove(q);
    Remove(dq);
  }

  void PromoteFnSlot(onnx::NodeProto* fn, const MixPrecision& p) {
    if (KindOf(p.dtype) == Kind::kBlock) {
      pool_.push_back(MakeBlockNode(p.dtype, In0(*fn), Out0(*fn), 1,
                                    fn->name() + "_Mixed"));
      nodes_.push_back(&pool_.back());
      Remove(fn);
      return;
    }
    const std::string float_tensor =
        Has(graph_outputs_, Out0(*fn)) ? fn->output(0) : In0(*fn);
    Arr scale, zp;
    if (!ComputeScaleZpFor(float_tensor, fn, p, &scale, &zp)) {
      warnings_.emplace_back("fn", fn->name());
      return;
    }
    std::string q_name, dq_name, domain;
    QdqNameDomain(p.dtype, &q_name, &dq_name, &domain);
    const std::string base = fn->name() + "_Mixed";
    const std::string scale_name = base + "_scale",
                      zp_name = base + "_zero_point",
                      q_out = base + "_quantized";
    if (!inits_.Contains(scale_name)) {
      inits_.Assign(scale_name, FromArray(scale, scale_name));
    }
    if (!inits_.Contains(zp_name)) {
      inits_.Assign(zp_name, FromArray(zp, zp_name));
    }
    pool_.push_back(MakeNode(q_name, {fn->input(0), scale_name, zp_name},
                             {q_out}, base + "_Q", &domain));
    nodes_.push_back(&pool_.back());
    pool_.push_back(MakeNode(dq_name, {q_out, scale_name, zp_name},
                             {fn->output(0)}, base + "_DQ", &domain));
    nodes_.push_back(&pool_.back());
    Remove(fn);
  }

  void HandleSlot(const Slot& slot, const std::optional<MixPrecision>& prec,
                  bool is_output) {
    if (!prec) return;
    if (slot.fn && slot.a != nullptr) {
      PromoteFnSlot(slot.a, *prec);
      promoted_tensors_.insert(In0(*slot.a));
    } else if (!slot.fn && slot.a != nullptr) {
      if (KindOf(prec->dtype) == Kind::kBlock) {
        PromoteQdqWithFn(slot.a, slot.b, prec->dtype, is_output);
      } else {
        PromoteQdqWithQdq(slot.a, slot.b, *prec);
      }
      if (slot.b != nullptr) promoted_tensors_.insert(In0(*slot.b));
    }
  }

  std::string mode_;
  const std::unordered_map<std::string, MixRange>* ranges_;
  onnx::ModelProto meta_;
  std::deque<onnx::NodeProto> pool_;  // (stable addresses: node identity)
  std::vector<onnx::NodeProto*> nodes_;
  OrderedInits inits_;
  std::unordered_set<std::string> graph_outputs_;
  std::unordered_map<std::string, onnx::NodeProto*> out_to_node_;
  std::unordered_map<std::string, std::vector<onnx::NodeProto*>> in_to_nodes_;
  std::set<std::string> promoted_tensors_, promoted_nodes_;
  std::vector<std::pair<std::string, std::string>> warnings_;
};

}  // namespace

MixResult QuarkMix(
    const onnx::ModelProto& model,
    const std::vector<std::pair<std::string, MixTargetSpec>>& promotions,
    const std::unordered_map<std::string, MixRange>* ranges,
    const std::string& shared_param_mode) {
  Mixer mixer(model, ranges, shared_param_mode);
  for (const auto& [name, spec] : promotions) mixer.PromoteNode(name, spec);
  return mixer.Result();
}

// ---------------------------------------------------------------------------
// quark_preset_graphs

namespace {

// (The op sets, Plan and DropUnusedInitializers below are copied from
// ported_quark_qdq.cpp, which keeps them internal: quark_fakequant_graph's
// _Plan / drop_unused_initializers.)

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

const char kDqSuffix[] = "_DequantizeLinear_Output";

struct Plan {
  std::unordered_map<std::string, int> inits;
  std::unordered_set<std::string> gated;
  std::set<std::string> skipped;
  std::unordered_map<std::string, int32_t> elem;

  explicit Plan(const onnx::ModelProto& m) {
    const auto& g = m.graph();
    inits = InitIndex(g);
    for (const auto& op : OpsetUnquantizedOps(m)) gated.insert(op);
    onnx::ModelProto inferred = m;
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
      const onnx::ModelProto& model) const {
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
      if (Has(kActiveOps, op)) {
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

void SetNodes(onnx::GraphProto* g, const std::vector<onnx::NodeProto*>& nodes) {
  google::protobuf::RepeatedPtrField<onnx::NodeProto> out;
  for (auto* n : nodes) *out.Add() = *n;
  g->mutable_node()->Swap(&out);
}

// A float's Python repr, for equality only ("nan" for every NaN).
std::string FloatKey(double f) {
  if (std::isnan(f)) return "nan";
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.17g", f);
  return buf;
}

// repr(helper.get_attribute_value(a)), up to equality.
std::string AttrReprKey(const onnx::AttributeProto& a) {
  std::string k;
  switch (a.type()) {
    case onnx::AttributeProto::INT:
      return "i" + std::to_string(a.i());
    case onnx::AttributeProto::FLOAT:
      return "f" + FloatKey(a.f());
    case onnx::AttributeProto::STRING:
      return "s" + a.s();
    case onnx::AttributeProto::INTS:
      if (a.ints_size() == 0) return "[]";
      for (int64_t x : a.ints()) k += std::to_string(x) + ",";
      return "I" + k;
    case onnx::AttributeProto::FLOATS:
      if (a.floats_size() == 0) return "[]";
      for (float x : a.floats()) k += FloatKey(x) + ",";
      return "F" + k;
    case onnx::AttributeProto::STRINGS:
      if (a.strings_size() == 0) return "[]";
      for (const auto& x : a.strings()) {
        k += std::to_string(x.size()) + ":" + x;
      }
      return "S" + k;
    default: {
      onnx::AttributeProto c = a;
      c.clear_name();
      return "r" + c.SerializeAsString();
    }
  }
}

// _node_attrs: the sorted (name, repr(value)) pairs.
std::string NodeAttrsKey(const onnx::NodeProto& n) {
  std::vector<std::pair<std::string, std::string>> items;
  for (const auto& a : n.attribute())
    items.emplace_back(a.name(), AttrReprKey(a));
  std::sort(items.begin(), items.end());
  std::string k;
  for (const auto& [name, v] : items) {
    k += std::to_string(name.size()) + ":" + name + std::to_string(v.size()) +
         ":" + v;
  }
  return k;
}

// _drop_bias_quantizers: the bfloat16 Q/DQ pairs on bias constants go.
void DropBiasQuantizers(onnx::ModelProto* m) {
  auto* g = m->mutable_graph();
  static const std::unordered_set<std::string> kBiasOps = {
      "Conv", "ConvTranspose", "Gemm", "InstanceNormalization"};
  std::unordered_set<std::string> inits, biases;
  for (const auto& t : g->initializer()) inits.insert(t.name());
  std::unordered_map<std::string, int> q_by_out;
  for (int i = 0; i < g->node_size(); ++i) {
    const auto& n = g->node(i);
    if (Has(kBiasOps, n.op_type()) && n.input_size() > 2) {
      biases.insert(n.input(2));
    }
    if (IsQOp(n.op_type())) q_by_out[Out0(n)] = i;
  }
  std::set<int> drop;
  std::unordered_map<std::string, std::string> rename;
  std::unordered_set<std::string> gone;
  for (int i = 0; i < g->node_size(); ++i) {
    const auto& n = g->node(i);
    if (!IsDqOp(n.op_type())) continue;
    auto it = q_by_out.find(In0(n));
    if (it == q_by_out.end()) continue;
    const auto& q = g->node(it->second);
    if (Has(biases, Out0(n)) && Has(inits, In0(q))) {
      rename[n.output(0)] = q.input(0);
      drop.insert(i);
      drop.insert(it->second);
      for (int k = 1; k < std::min(3, n.input_size()); ++k) {
        gone.insert(n.input(k));
      }
    }
  }
  if (drop.empty()) return;
  google::protobuf::RepeatedPtrField<onnx::NodeProto> keep;
  std::unordered_set<std::string> used;
  for (int i = 0; i < g->node_size(); ++i) {
    if (drop.count(i)) continue;
    onnx::NodeProto n = g->node(i);
    for (auto& x : *n.mutable_input()) {
      auto r = rename.find(x);
      if (r != rename.end()) x = r->second;
      used.insert(x);
    }
    *keep.Add() = std::move(n);
  }
  g->mutable_node()->Swap(&keep);
  google::protobuf::RepeatedPtrField<onnx::TensorProto> kept;
  for (const auto& t : g->initializer()) {
    if (!Has(gone, t.name()) || Has(used, t.name())) *kept.Add() = t;
  }
  g->mutable_initializer()->Swap(&kept);
}

std::string UniqueName(const std::string& base,
                       std::unordered_set<std::string>* existing) {
  std::string name = base;
  for (int i = 1; Has(*existing, name); ++i) {
    name = base + "_" + std::to_string(i);
  }
  existing->insert(name);
  return name;
}

}  // namespace

onnx::ModelProto WithNodeNames(const onnx::ModelProto& model) {
  onnx::ModelProto m = model;
  std::unordered_set<std::string> taken;
  for (const auto& n : m.graph().node()) {
    if (!n.name().empty()) taken.insert(n.name());
  }
  auto* g = m.mutable_graph();
  for (int i = 0; i < g->node_size(); ++i) {
    auto* n = g->mutable_node(i);
    if (!n->name().empty()) continue;
    std::string name = n->op_type() + "_" + std::to_string(i);
    while (Has(taken, name)) name += "_";
    taken.insert(name);
    n->set_name(name);
  }
  return m;
}

onnx::ModelProto ApplyFakeQuantIntConstants(const onnx::ModelProto& model,
                                            const IntConstantsOptions& opt) {
  if (opt.const_dtype != "int8" && opt.const_dtype != "uint8") {
    throw std::invalid_argument("const_dtype must be int8 or uint8");
  }
  const bool sym =
      opt.weight_symmetric ? *opt.weight_symmetric : opt.const_dtype == "int8";
  Plan plan(model);
  const onnx::ModelProto& work = model;
  std::vector<std::string> quantized =
      opt.marking ? plan.MarkedTensors(work, opt.marking_op_types,
                                       opt.force_no_input_check.value_or(false))
                  : plan.QuantizedTensors(work);
  std::vector<std::string> consts;
  for (const auto& t : quantized) {
    if (Has(plan.inits, t)) consts.push_back(t);
  }
  std::unordered_map<std::string, std::string> roots;
  if (opt.marking)
    roots = plan.ShareRoots(work, quantized, opt.marking_op_types);

  FakeQuantOptions fq;
  fq.dtype = opt.act_dtype;
  fq.activations = true;
  fq.fold_weights = true;
  fq.exclude = opt.exclude;
  fq.attr_overrides_json = opt.attr_overrides_json;
  fq.marking = opt.marking;
  fq.marking_op_types = opt.marking_op_types;
  fq.force_no_input_check = opt.force_no_input_check.value_or(true);
  std::vector<std::pair<std::string, int64_t>> fold;
  onnx::ModelProto m = ApplyFakeQuantFormat(model, fq, &fold);
  onnx::GraphProto* g = m.mutable_graph();
  // (the identity fold_fn: each listed constant re-encoded as float32)
  for (const auto& [name, axis] : fold) {
    (void)axis;
    const auto idx = InitIndex(*g);
    onnx::TensorProto* t = g->mutable_initializer(idx.at(name));
    *t = FromArray(Cast(ToArray(*t), DT::F32), name);
  }
  const auto inits = InitIndex(*g);
  const bool half_act =
      opt.act_dtype == "float16" || opt.act_dtype == "bfloat16";
  const DT np_dtype = opt.const_dtype == "int8" ? DT::I8 : DT::U8;
  const Arr qmin = Scalar(opt.const_dtype == "int8" ? -128 : 0, DT::F32);
  const Arr qmax = Scalar(opt.const_dtype == "int8" ? 127 : 255, DT::F32);
  std::unordered_map<std::string, std::string> bias_of;  // bias -> weight
  for (const auto& n : model.graph().node()) {
    if ((n.op_type() == "Conv" || n.op_type() == "ConvTranspose" ||
         n.op_type() == "Gemm") &&
        n.input_size() > 2 && !n.input(2).empty()) {
      bias_of.emplace(n.input(2), n.input(1));
    }
  }
  std::unordered_map<std::string, std::string> rename;
  std::vector<onnx::NodeProto> new_nodes;
  std::unordered_map<std::string, double> weight_scale;
  std::vector<onnx::TensorProto> added;
  const std::string ms = kMsDomain;
  auto emit = [&](const std::string& c, const Arr& codes, const Arr& scale,
                  const Arr& zp, const std::string& tag) {
    const std::vector<std::string> names = {
        c + "_quantized", c + tag + "_scale", c + tag + "_zero_point"};
    *g->add_initializer() = FromArray(codes, names[0]);
    *g->add_initializer() = FromArray(scale, names[1]);
    *g->add_initializer() = FromArray(zp, names[2]);
    rename[c] = c + kDqSuffix;
    new_nodes.push_back(MakeNode("DequantizeLinear", names, {rename[c]},
                                 c + "_DequantizeLinear", &ms));
  };
  // weights first: an int32 bias takes its weight's scale
  std::stable_partition(consts.begin(), consts.end(),
                        [&](const std::string& t) { return !Has(bias_of, t); });
  for (const auto& c : consts) {
    auto it = inits.find(c);
    if (it == inits.end()) throw std::out_of_range("KeyError: '" + c + "'");
    const Arr w = Cast(ToArray(g->initializer(it->second)), DT::F32);
    const bool is_bias = Has(bias_of, c);
    if (is_bias) {
      if (!opt.quantize_bias) continue;
      if (half_act && opt.int32_bias) {
        auto ws = weight_scale.find(bias_of.at(c));
        if (ws == weight_scale.end()) continue;  // its weight stays float
        const Arr scale = Scalar(ws->second, DT::F32);
        const Arr q =
            Cast(Clip(Round(Div(w, scale)), Scalar(-2147483648.0, DT::F32),
                      Scalar(2147483647.0, DT::F32)),
                 DT::I32);
        Arr s1 = scale;
        s1.shape = {1};
        emit(c, q, s1, Scalar(0, DT::I32), "_quantized");
        continue;
      }
    }
    Arr zp, scale;
    if (w.size() == 0) {
      zp = Scalar(0, np_dtype), scale = Scalar(1.0, DT::F32);
    } else {
      ComputeScaleZp(ReduceAll(w, false), ReduceAll(w, true), opt.const_dtype,
                     sym, false, &zp, &scale);
    }
    scale = Reshape(Cast(scale, DT::F32), {});
    zp = Reshape(Cast(zp, np_dtype), {});
    const Arr q =
        Clip(Add(Round(Div(w, scale)), Cast(zp, DT::F32)), qmin, qmax);
    if (!is_bias) weight_scale[c] = scale.v[0];
    emit(c, Cast(q, np_dtype), scale, zp, "");
  }
  std::unordered_set<std::string> used;
  for (auto& n : *g->mutable_node()) {
    for (auto& x : *n.mutable_input()) {
      auto r = rename.find(x);
      if (r != rename.end()) x = r->second;
      used.insert(x);
    }
  }
  std::unordered_set<std::string> graph_outputs;
  for (const auto& o : g->output()) {
    used.insert(o.name());
    graph_outputs.insert(o.name());
  }
  {
    google::protobuf::RepeatedPtrField<onnx::TensorProto> keep;
    for (const auto& t : g->initializer()) {
      if (!Has(rename, t.name()) || Has(used, t.name())) *keep.Add() = t;
    }
    g->mutable_initializer()->Swap(&keep);
  }
  // Outputs of Gather and subsequent data-movement operators inherit the
  // table's integer scale and zero point, even with half/block activations.
  std::unordered_map<std::string, std::string> shared;
  for (const auto& [t, root] : roots) {
    if (Has(rename, root)) shared[t] = root;
  }
  std::unordered_map<std::string, std::string> shared_dq;
  std::unordered_set<std::string> shared_q;
  for (const auto& kv : shared) {
    shared_dq[kv.first + "_DequantizeLinear"] = kv.first;
    shared_q.insert(kv.first + "_QuantizeLinear");
  }
  google::protobuf::RepeatedPtrField<onnx::NodeProto> final_nodes;
  for (auto& n : new_nodes) *final_nodes.Add() = std::move(n);
  for (const auto& n : g->node()) {
    auto it = shared_dq.find(n.name());
    if (it == shared_dq.end()) {
      if (!Has(shared_q, n.name())) *final_nodes.Add() = n;
      continue;
    }
    const std::string& tensor = it->second;
    const std::string& root = shared.at(tensor);
    const std::string sc = root + "_scale", zp = root + "_zero_point";
    const std::string source =
        Has(graph_outputs, tensor) ? tensor + "_QuantizeLinear_Input" : tensor;
    const std::string qout = tensor + "_QuantizeLinear_Output";
    *final_nodes.Add() = MakeNode("QuantizeLinear", {source, sc, zp}, {qout},
                                  tensor + "_QuantizeLinear", &ms);
    *final_nodes.Add() =
        MakeNode("DequantizeLinear", {qout, sc, zp},
                 {n.output().begin(), n.output().end()}, n.name(), &ms);
  }
  const bool any_new = !rename.empty();
  g->mutable_node()->Swap(&final_nodes);
  if (!shared.empty()) DropUnusedInitializers(&m);
  if (any_new) AddOpset(&m, kMsDomain);
  // (Quark's quantizers end with its own topological sort)
  return opt.marking ? QuarkSorted(m) : m;
}

onnx::ModelProto ApplyMixedBlockFormat(const onnx::ModelProto& input,
                                       const MixedBlockOptions& opt) {
  // Quark identifies candidate layers by node name; every unnamed node gets
  // a unique name so that all are promoted.
  const onnx::ModelProto model = WithNodeNames(input);
  std::unordered_set<std::string> float_names;
  for (const auto& n : model.graph().node()) {
    for (const auto& o : n.output()) float_names.insert(o);
  }
  for (const auto& v : model.graph().input()) float_names.insert(v.name());
  for (const auto& v : model.graph().output()) float_names.insert(v.name());
  FakeQuantOptions fq;
  fq.dtype = "bfloat16";
  fq.exclude = opt.exclude;
  fq.quantize_all_ops = false;
  fq.marking = opt.marking;
  fq.marking_op_types = opt.marking_op_types;
  fq.force_no_input_check = opt.force_no_input_check;
  fq.remove_after = opt.remove_after;
  onnx::ModelProto m = ApplyFakeQuantFormat(model, fq, nullptr);
  DropBiasQuantizers(&m);
  auto finish = [&]() {
    if (!opt.marking) return m;
    DropUnusedInitializers(&m);
    return QuarkSorted(m);
  };
  onnx::GraphProto* g = m.mutable_graph();
  std::unordered_map<std::string, int> inits = InitIndex(*g);
  std::deque<onnx::NodeProto> pool(g->node().begin(), g->node().end());
  std::vector<onnx::NodeProto*> nodes;
  for (auto& n : pool) nodes.push_back(&n);
  std::unordered_set<std::string> node_names, tensor_names;
  for (auto* n : nodes) {
    if (!n->name().empty()) node_names.insert(n->name());
    for (const auto& x : n->input()) {
      if (!x.empty()) tensor_names.insert(x);
    }
    for (const auto& x : n->output()) {
      if (!x.empty()) tensor_names.insert(x);
    }
  }
  for (const auto& kv : inits) tensor_names.insert(kv.first);
  for (const auto& v : g->input()) tensor_names.insert(v.name());
  for (const auto& v : g->output()) tensor_names.insert(v.name());
  const std::unordered_set<std::string> excluded(opt.exclude.begin(),
                                                 opt.exclude.end());
  const std::unordered_set<std::string> targets(opt.target_ops.begin(),
                                                opt.target_ops.end());
  const std::unordered_set<std::string> include(opt.include_layers.begin(),
                                                opt.include_layers.end());
  const std::unordered_set<std::string> exclude_layers(
      opt.exclude_layers.begin(), opt.exclude_layers.end());

  std::unordered_map<std::string, onnx::NodeProto*> producer;
  for (auto* n : nodes) {
    for (const auto& o : n->output()) producer[o] = n;
  }
  auto find = [](const std::unordered_map<std::string, onnx::NodeProto*>& mp,
                 const std::string& k) -> onnx::NodeProto* {
    auto it = mp.find(k);
    return it == mp.end() ? nullptr : it->second;
  };
  std::unordered_set<std::string> promoted_nodes, promoted_tensors;
  std::unordered_set<onnx::NodeProto*> removed;
  std::unordered_map<onnx::NodeProto*, onnx::NodeProto*> replaced_at;

  // -- promotion
  for (auto* n : nodes) {
    if (!Has(targets, n->op_type()) || Has(excluded, n->name())) continue;
    if ((!include.empty() && !Has(include, n->name())) ||
        Has(exclude_layers, n->name())) {
      continue;
    }
    promoted_nodes.insert(n->name().empty() ? n->op_type() : n->name());
    for (int slot : {0, 1}) {
      if (slot >= n->input_size() || n->input(slot).empty()) continue;
      onnx::NodeProto* prod = find(producer, n->input(slot));
      if (prod == nullptr) continue;
      if (IsDqOp(prod->op_type())) {
        onnx::NodeProto* q = find(producer, In0(*prod));
        if (q == nullptr || !IsQOp(q->op_type()) || removed.count(prod)) {
          continue;
        }
        pool.push_back(
            MakeBlockNode(opt.block_dtype, In0(*q), Out0(*prod), 1, ""));
        onnx::NodeProto* fn = &pool.back();
        fn->set_name(prod->name() + "_Mixed_fn");
        removed.insert(q);
        removed.insert(prod);
        replaced_at[prod] = fn;
        producer[prod->output(0)] = fn;
        promoted_tensors.insert(q->input(0));
      } else if (IsFnOp(prod->op_type()) && prod->domain() == kCopDomain) {
        // a second consumer promoting a shared tensor swaps the block node
        // for a fresh one (Quark names it <old name>_Mixed)
        prod->set_name(prod->name() + "_Mixed");
        promoted_tensors.insert(In0(*prod));
      }
    }
  }
  if (promoted_nodes.empty()) return finish();
  {
    std::vector<onnx::NodeProto*> next;
    for (auto* n : nodes) {
      auto r = replaced_at.find(n);
      if (r != replaced_at.end()) {
        next.push_back(r->second);
      } else if (!removed.count(n)) {
        next.push_back(n);
      }
    }
    nodes = std::move(next);
  }
  if (!opt.dual_nodes) {  // DualQuantNodes=False: the promoted slots only
    SetNodes(g, nodes);
    return finish();
  }

  // -- dual nodes at the precision boundaries
  producer.clear();
  std::unordered_map<std::string, std::vector<onnx::NodeProto*>> consumers;
  for (auto* n : nodes) {
    for (const auto& o : n->output()) producer[o] = n;
    for (const auto& x : n->input()) consumers[x].push_back(n);
  }
  auto zp_dtype = [&](const onnx::NodeProto& n) -> int32_t {
    if (n.input_size() >= 3) {
      auto it = inits.find(n.input(2));
      if (it != inits.end()) return g->initializer(it->second).data_type();
    }
    return 0;
  };
  auto q_sig = [&](const onnx::NodeProto& q) {
    return "quant\x01" +
           (q.domain().empty() ? std::string("ai.onnx") : q.domain()) +
           "::" + q.op_type() + "\x01" + std::to_string(zp_dtype(q));
  };
  auto fn_sig = [&](const onnx::NodeProto& f) {
    return "fn\x01" + f.domain() + "::" + f.op_type() + "\x01" +
           NodeAttrsKey(f);
  };
  struct Info {
    std::string node;
    bool pair = false;
    std::string sig;
    std::vector<onnx::NodeProto*> stage;
    std::string tensor;
    std::optional<std::string> override_name;
    std::string calib;
    int index = 0;
    onnx::NodeProto* target = nullptr;
    int tmpl = -1;
  };
  auto upstream = [&](const std::string& x, Info* st) {
    onnx::NodeProto* prod = find(producer, x);
    if (prod != nullptr && IsDqOp(prod->op_type())) {
      onnx::NodeProto* q = find(producer, In0(*prod));
      if (q != nullptr && IsQOp(q->op_type())) {
        st->pair = true, st->sig = q_sig(*q), st->stage = {q, prod};
        return true;
      }
    } else if (prod != nullptr && IsFnOp(prod->op_type()) &&
               prod->domain() == kCopDomain) {
      st->pair = false, st->sig = fn_sig(*prod), st->stage = {prod};
      return true;
    }
    return false;
  };
  auto downstream = [&](onnx::NodeProto* c, Info* st) {
    if (IsQOp(c->op_type())) {
      onnx::NodeProto* dq = nullptr;
      auto it = consumers.find(Out0(*c));
      if (it != consumers.end()) {
        for (auto* d : it->second) {
          if (IsDqOp(d->op_type())) {
            dq = d;
            break;
          }
        }
      }
      if (dq == nullptr) return false;
      st->pair = true, st->sig = q_sig(*c), st->stage = {c, dq};
      return true;
    }
    if (IsFnOp(c->op_type()) && c->domain() == kCopDomain) {
      st->pair = false, st->sig = fn_sig(*c), st->stage = {c};
      return true;
    }
    return false;
  };
  auto override_of =
      [&](const std::vector<std::string>& names) -> std::optional<std::string> {
    for (const auto& x : names) {
      if (!x.empty() && Has(promoted_tensors, x)) return x;
    }
    return std::nullopt;
  };
  std::vector<std::vector<Info>> infos_by_node;  // (insertion order)
  for (auto* n : nodes) {
    if (IsQOp(n->op_type()) || IsDqOp(n->op_type()) || IsFnOp(n->op_type())) {
      continue;
    }
    infos_by_node.emplace_back();
    auto& infos = infos_by_node.back();
    const std::string disp = n->name().empty() ? n->op_type() : n->name();
    for (int ii = 0; ii < n->input_size(); ++ii) {
      const std::string x = n->input(ii);
      Info st;
      if (x.empty() || !upstream(x, &st)) continue;
      const std::string source = In0(*st.stage[0]);
      if (Has(inits, source)) continue;
      st.node = disp, st.tensor = x;
      st.override_name = override_of({x, source});
      st.calib = source, st.index = ii, st.target = n;
      infos.push_back(std::move(st));
    }
    for (int oi = 0; oi < n->output_size(); ++oi) {
      const std::string y = n->output(oi);
      auto it = consumers.find(y);
      if (it == consumers.end()) continue;
      for (auto* c : it->second) {
        Info st;
        if (!downstream(c, &st)) continue;
        const std::string after = Out0(*st.stage.back());
        st.node = disp, st.tensor = y;
        st.override_name = override_of({y, after});
        st.calib = after, st.index = oi, st.target = c;
        infos.push_back(std::move(st));
      }
    }
  }
  // A node surrounded only by promoted tensors borrows the template of a
  // neighbour that shares the tensor.
  auto find_template = [&](const std::vector<Info>& cur) -> const Info* {
    for (const auto& st : cur) {
      for (const auto& infos : infos_by_node) {
        for (const auto& info : infos) {
          if (info.override_name == st.override_name &&
              ((st.override_name && info.tensor == *st.override_name) ||
               (info.override_name && *info.override_name == st.tensor))) {
            if (info.tmpl < 0) continue;
            return &infos[info.tmpl];
          }
        }
      }
    }
    return nullptr;
  };
  std::unordered_map<onnx::NodeProto*, std::vector<onnx::NodeProto*>> inserts;
  std::set<std::tuple<std::string, std::string, std::string>> done;
  for (auto& infos : infos_by_node) {
    if (infos.empty()) continue;
    const std::string nname = infos[0].node;
    const bool promoted = Has(promoted_nodes, nname);
    int t_idx = -1;
    for (size_t k = 0; k < infos.size(); ++k) {
      if (!promoted ? !infos[k].override_name : !!infos[k].override_name) {
        t_idx = static_cast<int>(k);
        break;
      }
    }
    // (a copy: the infos it comes from may be updated below)
    std::optional<Info> tmpl_copy;
    const Info* tmpl_ptr = nullptr;
    if (t_idx >= 0) {
      tmpl_ptr = &infos[t_idx];
    } else {
      tmpl_ptr = find_template(infos);
    }
    if (tmpl_ptr == nullptr) continue;
    tmpl_copy = *tmpl_ptr;
    const Info& tmpl = *tmpl_copy;
    for (size_t k = 0; k < infos.size(); ++k) {
      Info& info = infos[k];
      if (&info == tmpl_ptr || info.sig == tmpl.sig) continue;
      info.tmpl = t_idx;
      onnx::NodeProto* tgt = info.target;
      const std::string tname =
          tgt->name().empty() ? tgt->op_type() : tgt->name();
      const auto key = std::make_tuple(nname, info.tensor, tname);
      if (done.count(key)) continue;
      done.insert(key);
      const std::string primary =
          info.override_name ? *info.override_name : info.tensor;
      // Quark names the extra pair's parameters after a calibrated (i.e.
      // original float-model) tensor
      const std::string qparam =
          Has(float_names, primary) ? primary : info.calib;
      const std::string scope =
          qparam + "_" + nname + "_" + std::to_string(info.index) + "_" + tname;
      std::string last;
      std::vector<onnx::NodeProto*> fresh;
      if (tmpl.pair) {
        const onnx::NodeProto& tq = *tmpl.stage[0];
        const onnx::NodeProto& tdq = *tmpl.stage[1];
        onnx::NodeProto nq = tq, ndq = tdq;
        nq.set_name(
            UniqueName(scope + "_additional_" + tq.op_type(), &node_names));
        ndq.set_name(
            UniqueName(scope + "_additional_" + tdq.op_type(), &node_names));
        const std::string qout =
            UniqueName(nq.name() + "_output", &tensor_names);
        last = UniqueName(ndq.name() + "_output", &tensor_names);
        const std::string sc =
            UniqueName(qparam + "_additional_scale", &tensor_names);
        const std::string zp =
            UniqueName(qparam + "_additional_zero_point", &tensor_names);
        *g->add_initializer() = FromArray(Scalar(1.0, DT::F32), sc);
        if (tq.input_size() < 3 || !Has(inits, tq.input(2))) {
          throw std::out_of_range(
              "KeyError: the template quantizer's zero "
              "point");
        }
        *g->add_initializer() = MakeScalarTensor(
            zp, g->initializer(inits.at(tq.input(2))).data_type(), 0.0);
        nq.clear_input();
        nq.add_input(info.tensor);
        nq.add_input(sc);
        nq.add_input(zp);
        nq.set_output(0, qout);
        ndq.clear_input();
        ndq.add_input(qout);
        ndq.add_input(sc);
        ndq.add_input(zp);
        ndq.set_output(0, last);
        pool.push_back(std::move(nq));
        fresh.push_back(&pool.back());
        pool.push_back(std::move(ndq));
        fresh.push_back(&pool.back());
      } else {
        onnx::NodeProto fnode = *tmpl.stage[0];
        fnode.set_name(
            UniqueName(scope + "_additional_" + fnode.op_type(), &node_names));
        last = UniqueName(fnode.name() + "_output", &tensor_names);
        fnode.set_input(0, info.tensor);
        fnode.set_output(0, last);
        pool.push_back(std::move(fnode));
        fresh.push_back(&pool.back());
      }
      for (int i = 0; i < tgt->input_size(); ++i) {
        if (tgt->input(i) == info.tensor) tgt->set_input(i, last);
      }
      auto& ins = inserts[tgt];
      ins.insert(ins.end(), fresh.begin(), fresh.end());
    }
  }
  std::vector<onnx::NodeProto*> final_nodes;
  for (auto* n : nodes) {
    auto it = inserts.find(n);
    if (it != inserts.end()) {
      final_nodes.insert(final_nodes.end(), it->second.begin(),
                         it->second.end());
    }
    final_nodes.push_back(n);
  }
  SetNodes(g, final_nodes);
  return finish();
}

onnx::ModelProto RequantizeBiasesInt8(const onnx::ModelProto& model,
                                      const onnx::ModelProto& float_model,
                                      const RequantizeBiasOptions& opt) {
  double qmax = 0;
  DT np_dt;
  if (opt.dtype == "int8") {
    qmax = 127, np_dt = DT::I8;
  } else if (opt.dtype == "int16") {
    qmax = 32767, np_dt = DT::I16;
  } else {
    throw std::invalid_argument("'" + opt.dtype + "'");
  }
  const bool ms = opt.dtype == "int16" && DefaultOpset(model) < 21;
  onnx::ModelProto m = model;
  onnx::GraphProto* g = m.mutable_graph();
  const auto inits = InitIndex(*g);
  const auto float_inits = InitIndex(float_model.graph());
  std::unordered_map<std::string, int> dq_by_out;
  for (int i = 0; i < g->node_size(); ++i) {
    const auto& n = g->node(i);
    if (n.op_type() == "DequantizeLinear" && n.output_size()) {
      dq_by_out[n.output(0)] = i;
    }
  }
  const std::unordered_set<std::string> targets(opt.target_ops.begin(),
                                                opt.target_ops.end());
  const std::unordered_set<std::string> include(opt.include_layers.begin(),
                                                opt.include_layers.end());
  const std::unordered_set<std::string> exclude(opt.exclude_layers.begin(),
                                                opt.exclude_layers.end());
  std::unordered_set<std::string> drop;
  // (the initializers are read from the original model's list; the new ones
  // are only appended)
  const auto init_at =
      [&](const std::string& name) -> const onnx::TensorProto& {
    auto it = inits.find(name);
    if (it == inits.end()) throw std::out_of_range("KeyError: '" + name + "'");
    return g->initializer(it->second);
  };
  for (int i = 0; i < g->node_size(); ++i) {
    const auto& n = g->node(i);
    if (!Has(targets, n.op_type()) || n.input_size() < 3) continue;
    if ((!include.empty() && !Has(include, n.name())) ||
        Has(exclude, n.name())) {
      continue;
    }
    auto dit = dq_by_out.find(n.input(2));
    if (dit == dq_by_out.end()) continue;
    onnx::NodeProto* dq = g->mutable_node(dit->second);
    if (!Has(inits, In0(*dq))) continue;
    const onnx::TensorProto& q = init_at(dq->input(0));
    if (q.data_type() != onnx::TensorProto::INT32) continue;
    // "b1/qdq8/int32" -> "b1" (str.rsplit("/", 2)[0])
    std::string base = dq->input(0);
    for (int k = 0; k < 2; ++k) {
      const size_t p = base.rfind('/');
      if (p == std::string::npos) break;
      base = base.substr(0, p);
    }
    Arr b;
    if (Has(float_inits, base)) {
      b = Cast(ToArray(float_model.graph().initializer(float_inits.at(base))),
               DT::F64);
    } else {
      if (dq->input_size() < 2)
        throw std::out_of_range("list index out of range");
      b = Mul(Cast(ToArray(q), DT::F64),
              Cast(ToArray(init_at(dq->input(1))), DT::F64));
    }
    const std::vector<std::string> names = {
        base + "_quantized", base + "_scale", base + "_zero_point"};
    const bool per_channel =
        opt.per_channel && b.shape.size() == 1 && b.size() > 1;
    Arr codes, scale, zero;
    if (per_channel) {
      scale = Cast(
          Div(Maximum(Abs(b), Scalar(1e-12, DT::F64)), Scalar(qmax, DT::F64)),
          DT::F32);
      if (opt.power_of_two) {
        // 2.0 ** np.ceil(np.log2(scale)), in float32
        for (auto& x : scale.v) {
          const float l = static_cast<float>(std::log2(x));
          x = static_cast<double>(std::pow(2.0f, std::ceil(l)));
        }
      }
      codes = Cast(Clip(Round(Div(b, scale)), Scalar(-qmax, DT::F64),
                        Scalar(qmax, DT::F64)),
                   np_dt);
      zero.dt = np_dt;
      zero.shape = scale.shape;
      zero.v.assign(scale.size(), 0.0);
    } else if (!opt.symmetric && !opt.power_of_two) {
      // full_qdq._weight_qparams(b.min(), b.max(), -qmax - 1, qmax, False)
      const double qmin = -qmax - 1;
      const float lo32 =
          std::min(static_cast<float>(ReduceAll(b, false).v[0]), 0.0f);
      const float hi32 =
          std::max(static_cast<float>(ReduceAll(b, true).v[0]), 0.0f);
      const double s = static_cast<double>(hi32 - lo32) / (qmax - qmin);
      double s32 = 1.0;
      int64_t z = 0;
      if (!(s < static_cast<double>(FLT_MIN))) {
        z = RoundToInt(qmin - static_cast<double>(lo32) / s);
        s32 = static_cast<double>(static_cast<float>(s));
      }
      scale = Scalar(s32, DT::F32);
      codes = Cast(Clip(Add(Round(Div(b, scale)), Scalar(z, DT::F64)),
                        Scalar(-qmax, DT::F64), Scalar(qmax, DT::F64)),
                   np_dt);
      zero = Scalar(static_cast<double>(z), np_dt);
    } else {
      double amax = 0.0;
      if (b.size()) amax = ReduceAll(Abs(b), true).v[0];
      double s =
          amax > 0 ? static_cast<double>(static_cast<float>(amax / qmax)) : 1.0;
      if (opt.power_of_two && amax > 0) {
        s = static_cast<double>(
            static_cast<float>(std::pow(2.0, std::ceil(std::log2(s)))));
      }
      scale = Scalar(s, DT::F32);
      codes = Cast(Clip(Round(Div(b, scale)), Scalar(-qmax - 1, DT::F64),
                        Scalar(qmax, DT::F64)),
                   np_dt);
      zero = Scalar(0, np_dt);
    }
    *g->add_initializer() = FromArray(codes, names[0]);
    *g->add_initializer() = FromArray(Cast(scale, DT::F32), names[1]);
    *g->add_initializer() = FromArray(zero, names[2]);
    dq = g->mutable_node(dit->second);
    for (const auto& x : dq->input()) drop.insert(x);
    dq->clear_input();
    for (const auto& x : names) dq->add_input(x);
    dq->clear_attribute();
    if (per_channel) *dq->add_attribute() = IntAttr("axis", 0);
    dq->set_domain(ms ? kMsDomain : "");
  }
  if (ms) AddOpset(&m, kMsDomain);
  std::unordered_set<std::string> used;
  for (const auto& n : g->node()) {
    for (const auto& x : n.input()) used.insert(x);
  }
  for (const auto& o : g->output()) used.insert(o.name());
  google::protobuf::RepeatedPtrField<onnx::TensorProto> kept;
  for (const auto& t : g->initializer()) {
    if (Has(used, t.name()) || !Has(drop, t.name())) *kept.Add() = t;
  }
  g->mutable_initializer()->Swap(&kept);
  return m;
}

onnx::ModelProto DedicateQdqPairs(
    const onnx::ModelProto& model,
    const std::optional<std::set<std::string>>& receivers,
    const std::optional<std::vector<std::string>>& receiver_order) {
  onnx::ModelProto m = model;
  onnx::GraphProto* g = m.mutable_graph();
  std::deque<onnx::NodeProto> pool(g->node().begin(), g->node().end());
  std::vector<onnx::NodeProto*> nodes;
  for (auto& n : pool) nodes.push_back(&n);
  std::unordered_set<std::string> inits, outputs;
  for (const auto& t : g->initializer()) inits.insert(t.name());
  for (const auto& o : g->output()) outputs.insert(o.name());
  std::unordered_map<std::string, onnx::NodeProto*> q_by_out;
  std::unordered_map<std::string, std::vector<onnx::NodeProto*>> consumers;
  std::unordered_set<std::string> taken = inits;
  for (auto* n : nodes) {
    if (n->op_type() == "QuantizeLinear" && !Has(inits, In0(*n))) {
      q_by_out[Out0(*n)] = n;
    }
    for (const auto& x : n->input()) {
      consumers[x].push_back(n);
      taken.insert(x);
    }
    for (const auto& x : n->output()) taken.insert(x);
  }
  std::unordered_set<onnx::NodeProto*> drop;
  std::unordered_map<onnx::NodeProto*, std::vector<onnx::NodeProto*>> inserts;
  std::unordered_map<std::string, size_t> ranks;
  if (receiver_order) {
    for (size_t i = 0; i < receiver_order->size(); ++i) {
      ranks[(*receiver_order)[i]] = i;
    }
  }
  auto receiving = [&](const onnx::NodeProto* u) {
    return !receivers || u->name().empty() || receivers->count(u->name());
  };
  std::deque<onnx::NodeProto> fresh;
  for (auto* dq : nodes) {
    if (dq->op_type() != "DequantizeLinear") continue;
    auto qit = q_by_out.find(In0(*dq));
    if (qit == q_by_out.end()) continue;
    onnx::NodeProto* q = qit->second;
    const std::string dq_out = Out0(*dq);
    std::vector<onnx::NodeProto*> readers;  // one entry per input slot
    auto cit = consumers.find(dq_out);
    if (cit != consumers.end()) readers = cit->second;
    std::vector<onnx::NodeProto*> users;
    for (auto* u : readers) {
      if (std::find(users.begin(), users.end(), u) == users.end()) {
        users.push_back(u);
      }
    }
    // (Quark's list: one entry per input slot of a node it quantizes)
    std::vector<onnx::NodeProto*> slots;
    for (auto* u : readers) {
      if (receiving(u)) slots.push_back(u);
    }
    if (receiver_order) {
      std::stable_sort(slots.begin(), slots.end(),
                       [&](onnx::NodeProto* a, onnx::NodeProto* b) {
                         auto rank = [&](onnx::NodeProto* u) {
                           auto it = ranks.find(u->name());
                           return it == ranks.end() ? ranks.size() : it->second;
                         };
                         return rank(a) < rank(b);
                       });
    }
    if (slots.size() < 2) continue;
    if (Has(outputs, dq_out)) {
      // a graph output read by several quantized nodes: each gets its own
      // pair and the graph output stays the float tensor
      const std::string raw = In0(*q);
      for (auto* n : nodes) {
        if (n == dq) continue;
        for (auto& x : *n->mutable_input()) {
          if (x == raw) x = dq_out;
        }
        for (auto& x : *n->mutable_output()) {
          if (x == raw) x = dq_out;
        }
      }
    }
    drop.insert(q);
    drop.insert(dq);
    std::unordered_set<onnx::NodeProto*> first_slot;
    std::vector<onnx::NodeProto*> pairs;
    for (size_t k = 1; k <= slots.size(); ++k) {
      onnx::NodeProto* u = slots[k - 1];
      fresh.push_back(*q);
      onnx::NodeProto* qn = &fresh.back();
      fresh.push_back(*dq);
      onnx::NodeProto* dqn = &fresh.back();
      const std::string sk = "_" + std::to_string(k);
      qn->set_name(q->name() + sk);
      dqn->set_name(dq->name() + sk);
      qn->set_output(0, Out0(*q) + sk);
      dqn->set_input(0, qn->output(0));
      dqn->set_output(0, dq->output(0) + sk);
      if (Has(taken, qn->output(0)) || Has(taken, dqn->output(0))) {
        throw std::invalid_argument("tensor name clash while duplicating " +
                                    dq->name());
      }
      if (!first_slot.count(u)) {
        first_slot.insert(u);
        for (auto& x : *u->mutable_input()) {
          if (x == dq->output(0)) x = dqn->output(0);
        }
        inserts[u].push_back(qn);
        inserts[u].push_back(dqn);
      } else {
        pairs.push_back(qn);  // a second slot of the same node: unused
        pairs.push_back(dqn);
      }
    }
    for (auto* u : users) {
      if (receiving(u)) continue;
      for (auto& x : *u->mutable_input()) {
        if (x == dq->output(0)) x = q->input(0);
      }
    }
    if (!pairs.empty()) {
      // (placed in front of the first node that reads the tensor)
      auto& ins = inserts[users[0]];
      ins.insert(ins.end(), pairs.begin(), pairs.end());
    }
  }
  if (drop.empty()) return m;
  std::vector<onnx::NodeProto*> final_nodes;
  for (auto* n : nodes) {
    if (drop.count(n)) continue;
    auto it = inserts.find(n);
    if (it != inserts.end()) {
      final_nodes.insert(final_nodes.end(), it->second.begin(),
                         it->second.end());
    }
    final_nodes.push_back(n);
  }
  SetNodes(g, final_nodes);
  return m;
}

onnx::ModelProto DedicateDqNodes(const onnx::ModelProto& model) {
  onnx::ModelProto m = model;
  onnx::GraphProto* g = m.mutable_graph();
  std::deque<onnx::NodeProto> pool(g->node().begin(), g->node().end());
  std::vector<onnx::NodeProto*> nodes;
  for (auto& n : pool) nodes.push_back(&n);
  std::unordered_set<std::string> inits, outputs;
  for (const auto& t : g->initializer()) inits.insert(t.name());
  for (const auto& o : g->output()) outputs.insert(o.name());
  std::unordered_map<std::string, onnx::NodeProto*> producer;
  std::unordered_map<std::string, std::vector<onnx::NodeProto*>> readers;
  for (auto* n : nodes) {
    for (const auto& o : n->output()) producer[o] = n;
    for (const auto& x : n->input()) readers[x].push_back(n);
  }
  std::unordered_map<onnx::NodeProto*, std::vector<onnx::NodeProto*>> after;
  std::deque<onnx::NodeProto> fresh;
  for (auto* dq : nodes) {
    if (!IsDqOp(dq->op_type()) || dq->output_size() == 0) continue;
    auto rit = readers.find(dq->output(0));
    if (rit == readers.end() || rit->second.empty()) continue;
    std::vector<onnx::NodeProto*> users;
    if (Has(outputs, dq->output(0))) users.push_back(nullptr);
    users.insert(users.end(), rit->second.begin(), rit->second.end());
    if (users.size() < 2) continue;
    auto pit = producer.find(In0(*dq));
    if (pit == producer.end() || !IsQOp(pit->second->op_type())) continue;
    onnx::NodeProto* parent = pit->second;
    const bool copy_q = Has(inits, In0(*parent));
    for (size_t index = 1; index < users.size(); ++index) {
      onnx::NodeProto* user = users[index];
      const std::string post = "_" + std::to_string(index);
      fresh.push_back(*dq);
      onnx::NodeProto* new_dq = &fresh.back();
      new_dq->set_name(dq->name() + post);
      new_dq->set_output(0, dq->output(0) + post);
      if (copy_q) {
        fresh.push_back(*parent);
        onnx::NodeProto* new_q = &fresh.back();
        new_q->set_name(parent->name() + post);
        new_q->set_output(0, Out0(*parent) + post);
        new_dq->set_input(0, new_q->output(0));
        after[parent].push_back(new_q);
      }
      after[dq].push_back(new_dq);
      if (user != nullptr) {
        for (auto& x : *user->mutable_input()) {
          if (x == dq->output(0)) x = new_dq->output(0);
        }
      }
    }
  }
  if (after.empty()) return m;
  std::vector<onnx::NodeProto*> final_nodes;
  for (auto* n : nodes) {
    final_nodes.push_back(n);
    auto it = after.find(n);
    if (it != after.end()) {
      final_nodes.insert(final_nodes.end(), it->second.begin(),
                         it->second.end());
    }
  }
  SetNodes(g, final_nodes);
  return m;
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

struct FlagSpec {
  const char* option;
  bool DpuSimulateOptions::*field;
  const char* quark;
};

const FlagSpec kSimulateFlags[] = {
    {"convert_leaky_relu", &DpuSimulateOptions::leaky_relu,
     "ConvertLeakyReluToDPUVersion"},
    {"convert_sigmoid", &DpuSimulateOptions::sigmoid,
     "ConvertSigmoidToHardSigmoid"},
    {"convert_hard_sigmoid", &DpuSimulateOptions::hard_sigmoid,
     "ConvertHardSigmoidToDPUVersion"},
    {"convert_avg_pool", &DpuSimulateOptions::avg_pool,
     "ConvertAvgPoolToDPUVersion"},
    {"convert_reduce_mean", &DpuSimulateOptions::reduce_mean,
     "ConvertReduceMeanToDPUVersion"},
    {"convert_softmax", &DpuSimulateOptions::softmax,
     "ConvertSoftmaxToDPUVersion"},
    {"convert_instance_norm", &DpuSimulateOptions::instance_norm,
     "ConvertInstanceNormToDPUVersion"},
    {"convert_clip", &DpuSimulateOptions::clip, "ConvertClipToDPUVersion"},
};

struct AdjustSpec {
  const char* option;
  bool AdjustQuantizeOptions::*field;
  const char* quark;
};

const AdjustSpec kAdjustFlags[] = {
    {"adjust_shift_cut", &AdjustQuantizeOptions::adjust_shift_cut,
     "AdjustShiftCut"},
    {"adjust_shift_bias", &AdjustQuantizeOptions::adjust_shift_bias,
     "AdjustShiftBias"},
    {"adjust_shift_read", &AdjustQuantizeOptions::adjust_shift_read,
     "AdjustShiftRead"},
    {"adjust_shift_write", &AdjustQuantizeOptions::adjust_shift_write,
     "AdjustShiftWrite"},
    {"adjust_hard_sigmoid", &AdjustQuantizeOptions::adjust_hard_sigmoid,
     "AdjustHardSigmoid"},
    {"adjust_shift_swish", &AdjustQuantizeOptions::adjust_shift_swish,
     "AdjustShiftSwish"},
    {"align_concat", &AdjustQuantizeOptions::align_concat, "AlignConcat"},
    {"align_pool", &AdjustQuantizeOptions::align_pool, "AlignPool"},
    {"align_pad", &AdjustQuantizeOptions::align_pad, "AlignPad"},
    {"align_slice", &AdjustQuantizeOptions::align_slice, "AlignSlice"},
};

void AddSimulateOptions(PassInfo* p, bool npu_defaults) {
  const DpuSimulateOptions d;
  for (const auto& f : kSimulateFlags) {
    p->options.push_back(OptBool(f.option, npu_defaults ? d.*(f.field) : false,
                                 std::string("Quark's ") + f.quark));
  }
  p->options.push_back(Opt("unsimulated_nodes", PassOptionType::kIntList, "[]",
                           "indices of the nodes should_simulate refuses"));
}

DpuSimulateOptions SimulateOptionsOf(const PassArgs& a) {
  DpuSimulateOptions o;
  for (const auto& f : kSimulateFlags) o.*(f.field) = a.GetBool(f.option);
  for (int64_t i : a.GetIntList("unsimulated_nodes")) o.unsimulated.insert(i);
  return o;
}

void AddAdjustOptions(PassInfo* p) {
  p->options.push_back(OptInt("max_loop_num", 5, "Quark's MaxLoopNum"));
  for (const auto& f : kAdjustFlags) {
    p->options.push_back(
        OptBool(f.option, true, std::string("Quark's ") + f.quark));
  }
}

AdjustQuantizeOptions AdjustOptionsOf(const PassArgs& a) {
  AdjustQuantizeOptions o;
  o.max_loop_num = a.GetInt("max_loop_num");
  for (const auto& f : kAdjustFlags) o.*(f.field) = a.GetBool(f.option);
  return o;
}

std::optional<MixPrecision> PrecisionOf(const json::Value& v) {
  if (v.is_null()) return std::nullopt;
  const auto& items = v.AsArray("precision");
  if (items.empty()) throw std::invalid_argument("an empty precision");
  MixPrecision p;
  p.dtype = items[0].AsString("precision dtype");
  if (items.size() > 1 && !items[1].is_null()) {
    p.symmetric = items[1].AsBool("precision symmetric");
  }
  if (items.size() > 2 && !items[2].is_null()) {
    p.pof2 = items[2].AsBool("precision pof2");
  }
  return p;
}

}  // namespace

void RegisterQuarkGraphsPasses() {
  {
    PassInfo p;
    p.name = "quark_simulate_dpu";
    p.category = "quantization";
    p.description =
        "Quark's NPU DPU simulation (simulate_transforms) of a Q/DQ graph: "
        "LeakyRelu alpha to a multiple of 1/256, Sigmoid -> HardSigmoid(1/6), "
        "a DPU Mul after every HardSigmoid(1/6) / square AveragePool / "
        "GlobalAveragePool / ReduceMean (the NPU's fixed-point reciprocal), "
        "opt-in bfloat16 Softmax, ExtendedInstanceNormalization and int8 "
        "Clip bounds; new nodes appended at the end of the node list as "
        "Quark does. Shapes come from value_info (value_info=false: unknown, "
        "as in Quark's extended quantizer). Port of onnxsim/quark_npu.py "
        "simulate_dpu.";
    AddSimulateOptions(&p, true);
    p.options.push_back(
        OptBool("value_info", true, "pool / mean shapes from shape inference"));
    p.options.push_back(Opt("nodes_to_skip", PassOptionType::kStringList, "[]",
                            "HardSigmoid names left without the Mul"));
    p.run = [](const PassArgs& a) {
      DpuSimulateOptions o = SimulateOptionsOf(a);
      o.value_info = a.GetBool("value_info");
      for (const auto& s : a.GetStringList("nodes_to_skip")) {
        o.nodes_to_skip.insert(s);
      }
      PassResult r;
      r.model = SimulateDpu(a.model(0), o);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quark_adjust_quantize_info";
    p.category = "quantization";
    p.description =
        "Quark's NPU quantization-position refinement (adjust_quantize_info) "
        "of a power-of-two Q/DQ graph: up to max_loop_num rounds of the "
        "Align* / AdjustShift* passes, which move the 2**-pos scales of the "
        "Q/DQ pairs (codes unchanged) into the shifts the NPU supports, until "
        "a round changes nothing. Port of onnxsim/quark_npu.py "
        "adjust_quantize_info.";
    AddAdjustOptions(&p);
    p.options.push_back(
        Opt("relu_like_nodes", PassOptionType::kIntList, "[]",
            "indices of the Relu-like nodes an output position is looked up "
            "through"));
    p.run = [](const PassArgs& a) {
      AdjustQuantizeOptions o = AdjustOptionsOf(a);
      for (int64_t i : a.GetIntList("relu_like_nodes")) {
        o.relu_like_nodes.insert(i);
      }
      PassResult r;
      r.model = AdjustQuantizeInfo(a.model(0), o);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "apply_npu_cnn_rewrites";
    p.category = "quantization";
    p.description =
        "Quark's XINT8 (EnableNPUCnn) post-quantization stages on a Q/DQ "
        "graph: quark_simulate_dpu unless simulate_dpu is false, then "
        "quark_adjust_quantize_info unless npu_limitation_check is false, "
        "with the Relu-like nodes given by op type (a Clip only with (0, 6) / "
        "(0, 1) bounds). Port of onnxsim/quark_npu.py apply_npu_cnn_rewrites.";
    p.options.push_back(OptBool("simulate_dpu", true, "Quark's SimulateDPU"));
    p.options.push_back(
        OptBool("npu_limitation_check", true, "Quark's NPULimitationCheck"));
    AddSimulateOptions(&p, true);
    AddAdjustOptions(&p);
    p.options.push_back(
        Opt("relu_like_ops", PassOptionType::kStringList, "[]",
            "op types whose Q/DQ behind a Conv / Add / pool Quark removed"));
    p.run = [](const PassArgs& a) {
      PassResult r;
      r.model = ApplyNpuCnnRewrites(a.model(0), a.GetBool("simulate_dpu"),
                                    a.GetBool("npu_limitation_check"),
                                    SimulateOptionsOf(a), AdjustOptionsOf(a),
                                    a.GetStringList("relu_like_ops"));
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "apply_extended_rewrites";
    p.category = "quantization";
    p.description =
        "Quark's extended quantizer's DPU simulation (A8W8, the 16-bit "
        "presets): the conversions of quark_simulate_dpu, every one opt-in, "
        "on a graph without value_info (a GlobalAveragePool / ReduceMean is "
        "never rescaled). Port of onnxsim/quark_npu.py "
        "apply_extended_rewrites.";
    AddSimulateOptions(&p, false);
    p.run = [](const PassArgs& a) {
      DpuSimulateOptions o = SimulateOptionsOf(a);
      o.value_info = false;
      PassResult r;
      r.model = SimulateDpu(a.model(0), o);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quark_mixer";
    p.category = "quantization";
    p.description =
        "Quark AutoMixprecision's in-place precision mixing of a quantized "
        "model (MixingStrategy): each listed node's slots -- activation "
        "input, weight, bias (then the int32 bias scale is refreshed), "
        "outputs -- move to their target precision: a Q/DQ pair gets a new "
        "scale / zero point (from the calibrated range, the constant, or the "
        "dequantized constant) or becomes a BFP / MX node, a BFP / MX node "
        "becomes a fresh one or a Q/DQ pair; shared parameters propagate or "
        "are unshared. The result is stably topologically sorted, unused "
        "initializers dropped. info: {promoted_tensors, promoted_nodes, "
        "warnings: [[qdq|fn, node name], ...]}. Port of "
        "onnxsim/quark_mixing.py QuarkMixer.";
    p.options = {
        Opt("promotions", PassOptionType::kString, "",
            "JSON [[node name, {inputs, weight, bias, outputs}], ...], each "
            "precision null or [dtype, symmetric, pof2]"),
        Opt("ranges", PassOptionType::kRangeMap, "null",
            "{tensor: [lo, hi]} calibrated ranges (float32 unless listed in "
            "f16_ranges; an infinity sent as float32's largest value)"),
        Opt("f16_ranges", PassOptionType::kStringList, "[]",
            "tensors whose range is float16"),
        Opt("nan_lo_ranges", PassOptionType::kStringList, "[]",
            "tensors whose range's low end is NaN"),
        Opt("nan_hi_ranges", PassOptionType::kStringList, "[]",
            "tensors whose range's high end is NaN"),
        OptString("shared_param_mode", "propagate", "propagate or unshare"),
    };
    p.run = [](const PassArgs& a) {
      std::optional<std::unordered_map<std::string, MixRange>> ranges;
      if (a.Has("ranges")) {
        ranges.emplace();
        for (const auto& kv : a.GetRangeMapF64("ranges")) {
          MixRange r;
          r.lo = kv.second.first, r.hi = kv.second.second;
          (*ranges)[kv.first] = r;
        }
        auto flag = [&](const char* name, bool MixRange::*field) {
          for (const auto& n : a.GetStringList(name)) {
            auto it = ranges->find(n);
            if (it != ranges->end()) it->second.*field = true;
          }
        };
        flag("f16_ranges", &MixRange::f16);
        flag("nan_lo_ranges", &MixRange::nan_lo);
        flag("nan_hi_ranges", &MixRange::nan_hi);
      }
      std::vector<std::pair<std::string, MixTargetSpec>> promotions;
      const json::Value doc = json::Parse(a.GetString("promotions"));
      for (const auto& item : doc.AsArray("promotions")) {
        const auto& pair = item.AsArray("promotion");
        if (pair.size() != 2) {
          throw std::invalid_argument("a promotion is [node name, spec]");
        }
        MixTargetSpec spec;
        const auto& obj = pair[1].AsObject("spec");
        for (const auto& kv : obj) {
          if (kv.first == "inputs") {
            spec.inputs = PrecisionOf(kv.second);
          } else if (kv.first == "weight") {
            spec.weight = PrecisionOf(kv.second);
          } else if (kv.first == "bias") {
            spec.bias = PrecisionOf(kv.second);
          } else if (kv.first == "outputs") {
            spec.outputs = PrecisionOf(kv.second);
          } else {
            throw std::invalid_argument("unknown spec field " + kv.first);
          }
        }
        promotions.emplace_back(pair[0].AsString("node name"), std::move(spec));
      }
      MixResult res =
          QuarkMix(a.model(0), promotions, ranges ? &*ranges : nullptr,
                   a.GetString("shared_param_mode"));
      PassResult r;
      r.model = std::move(res.model);
      auto& info = r.info.MutableObject();
      info["promoted_tensors"] = StrArray(res.promoted_tensors);
      info["promoted_nodes"] = StrArray(res.promoted_nodes);
      std::vector<json::Value> warnings;
      for (const auto& [kind, name] : res.warnings) {
        warnings.push_back(json::Value::Array(
            {json::Value::String(kind), json::Value::String(name)}));
      }
      info["warnings"] = json::Value::Array(std::move(warnings));
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "apply_fake_quant_int_constants";
    p.category = "quantization";
    p.description =
        "Quark's integer-constant presets (MX9_INT8 and kin): fake "
        "quantization in act_dtype (a block format or float16 / bfloat16) "
        "on the activations, every constant it would quantize stored as an "
        "int8 / uint8 initializer with a per-tensor compute_scale_zp scale "
        "and read through a com.microsoft DequantizeLinear; a bias behind "
        "half-precision activations int32 with its weight's scale. Port of "
        "onnxsim/quark_preset_graphs.py apply_fake_quant_int_constants.";
    p.options = {
        Opt("act_dtype", PassOptionType::kString, "",
            "the activations' format"),
        OptString("const_dtype", "int8", "int8 or uint8"),
        Opt("exclude", PassOptionType::kStringList, "[]",
            "node names / first-output names left alone"),
        Opt("attr_overrides", PassOptionType::kString, "null",
            "JSON object {op type: {attribute: value}} for the block nodes"),
        Opt("weight_symmetric", PassOptionType::kBool, "null",
            "null: symmetric for int8, asymmetric for uint8"),
        OptBool("int32_bias", true, "int32 biases behind half activations"),
        OptBool("quantize_bias", true, "false: biases stay float"),
        OptBool("marking", false, "pick the tensors with Quark's marking"),
        Opt("marking_op_types", PassOptionType::kStringList, "null",
            "marking: the op types Quark is asked to quantize (null: all)"),
        Opt("force_no_input_check", PassOptionType::kBool, "null",
            "marking: ForceQuantizeNoInputCheck (null: the original's "
            "defaults)"),
    };
    p.run = [](const PassArgs& a) {
      IntConstantsOptions o;
      o.act_dtype = a.GetString("act_dtype");
      o.const_dtype = a.GetString("const_dtype");
      o.exclude = a.GetStringList("exclude");
      if (a.Has("attr_overrides")) {
        o.attr_overrides_json = a.GetString("attr_overrides");
      }
      if (a.Has("weight_symmetric")) {
        o.weight_symmetric = a.GetBool("weight_symmetric");
      }
      o.int32_bias = a.GetBool("int32_bias");
      o.quantize_bias = a.GetBool("quantize_bias");
      o.marking = a.GetBool("marking");
      o.marking_op_types = OptList(a, "marking_op_types");
      if (a.Has("force_no_input_check")) {
        o.force_no_input_check = a.GetBool("force_no_input_check");
      }
      PassResult r;
      r.model = ApplyFakeQuantIntConstants(a.model(0), o);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "apply_mixed_block_format";
    p.category = "quantization";
    p.description =
        "Quark's BF16_MIXED_<block> presets: a bfloat16 fake-quantized model "
        "(biases left alone) whose Conv / ConvTranspose / Gemm / MatMul nodes "
        "have their input and weight quantizers replaced by block-format "
        "nodes, with Quark's DualQuantNodes copies of a node's template "
        "quantizer inserted at every precision boundary. Port of "
        "onnxsim/quark_preset_graphs.py apply_mixed_block_format.";
    p.options = {
        Opt("block_dtype", PassOptionType::kString, "",
            "the promoted format (bfp16, mxint8, ...)"),
        Opt("exclude", PassOptionType::kStringList, "[]",
            "node names / first-output names left alone"),
        Opt("target_ops", PassOptionType::kStringList,
            "[\"Conv\", \"ConvTranspose\", \"Gemm\", \"MatMul\"]",
            "op types promoted"),
        Opt("include_layers", PassOptionType::kStringList, "[]",
            "only these node names (empty: all)"),
        Opt("exclude_layers", PassOptionType::kStringList, "[]",
            "node names never promoted"),
        OptBool("dual_nodes", true, "Quark's DualQuantNodes"),
        OptBool("marking", false, "pick the tensors with Quark's marking"),
        Opt("marking_op_types", PassOptionType::kStringList, "null",
            "marking: the op types Quark is asked to quantize (null: all)"),
        OptBool("force_no_input_check", true,
                "marking: ForceQuantizeNoInputCheck"),
        Opt("remove_after", PassOptionType::kStringList, "null",
            "activation op types whose producer's output goes without a "
            "pair (null: Relu / Clip / LeakyRelu / PRelu)"),
    };
    p.run = [](const PassArgs& a) {
      MixedBlockOptions o;
      o.block_dtype = a.GetString("block_dtype");
      o.exclude = a.GetStringList("exclude");
      o.target_ops = a.GetStringList("target_ops");
      o.include_layers = a.GetStringList("include_layers");
      o.exclude_layers = a.GetStringList("exclude_layers");
      o.dual_nodes = a.GetBool("dual_nodes");
      o.marking = a.GetBool("marking");
      o.marking_op_types = OptList(a, "marking_op_types");
      o.force_no_input_check = a.GetBool("force_no_input_check");
      o.remove_after = OptList(a, "remove_after");
      PassResult r;
      r.model = ApplyMixedBlockFormat(a.model(0), o);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "requantize_biases_int8";
    p.category = "quantization";
    p.model_inputs = {"model", "float_model"};
    p.description =
        "Quark's Int32Bias=False form: the int32 bias of every promoted node "
        "requantized like a weight of dtype (int8 / int16) from the float "
        "model's bias -- symmetric per tensor (scale max|b| / qmax, rounded "
        "up to a power of two with power_of_two), per channel, or "
        "asymmetric. Port of onnxsim/quark_preset_graphs.py "
        "requantize_biases_int8.";
    p.options = {
        Opt("target_ops", PassOptionType::kStringList,
            "[\"Conv\", \"ConvTranspose\", \"Gemm\", \"MatMul\"]",
            "op types whose bias is requantized"),
        Opt("include_layers", PassOptionType::kStringList, "[]",
            "only these node names (empty: all)"),
        Opt("exclude_layers", PassOptionType::kStringList, "[]",
            "node names left alone"),
        OptBool("power_of_two", false, "power-of-two scales (VINT8)"),
        OptString("dtype", "int8", "int8 or int16"),
        OptBool("per_channel", false, "one scale per element (axis 0)"),
        OptBool("symmetric", true, "false: the asymmetric grid"),
    };
    p.run = [](const PassArgs& a) {
      RequantizeBiasOptions o;
      o.target_ops = a.GetStringList("target_ops");
      o.include_layers = a.GetStringList("include_layers");
      o.exclude_layers = a.GetStringList("exclude_layers");
      o.power_of_two = a.GetBool("power_of_two");
      o.dtype = a.GetString("dtype");
      o.per_channel = a.GetBool("per_channel");
      o.symmetric = a.GetBool("symmetric");
      PassResult r;
      r.model = RequantizeBiasesInt8(a.model(0), a.model(1), o);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "dedicate_qdq_pairs";
    p.category = "quantization";
    p.description =
        "Quark's DedicatedQDQPair: an activation Q -> DQ pair read by "
        "several quantized nodes (receivers: their names, null: every "
        "named node) is replaced by one pair per consumer, in "
        "receiver_order. Port of onnxsim/quark_preset_graphs.py "
        "dedicate_qdq_pairs.";
    p.options = {
        Opt("receivers", PassOptionType::kStringList, "null",
            "names of the quantized nodes (null: all)"),
        Opt("receiver_order", PassOptionType::kStringList, "null",
            "the marking order of the float graph's nodes"),
    };
    p.run = [](const PassArgs& a) {
      std::optional<std::set<std::string>> receivers;
      if (a.Has("receivers")) {
        const auto v = a.GetStringList("receivers");
        receivers.emplace(v.begin(), v.end());
      }
      PassResult r;
      r.model =
          DedicateQdqPairs(a.model(0), receivers, OptList(a, "receiver_order"));
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "dedicate_dq_nodes";
    p.category = "quantization";
    p.description =
        "Quark's DedicateDQNode post-processing: a DequantizeLinear read by "
        "several nodes (a graph output counts) is copied per reader "
        "(<name>_1, <name>_2, ...), the Q of a constant too. Port of "
        "onnxsim/quark_preset_graphs.py dedicate_dq_nodes.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      r.model = DedicateDqNodes(a.model(0));
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quark_with_node_names";
    p.category = "transform";
    p.description =
        "Names every unnamed node <op_type>_<index> (made unique with '_'). "
        "Port of onnxsim/quark_preset_graphs.py _with_node_names.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      r.model = WithNodeNames(a.model(0));
      return r;
    };
    RegisterPass(std::move(p));
  }
}

}  // namespace onnxsim
