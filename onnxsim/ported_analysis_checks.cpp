// SPDX-License-Identifier: Apache-2.0
//
// See ported_analysis_checks.h. Comments note where the C++ mirrors a detail
// of the Python original that output parity depends on (numpy broadcasting of
// the hazard masks, numpy's pairwise vs. sequential float64 summation,
// Python's arbitrary-precision integers, Python's max() on NaN).

#include "ported_analysis_checks.h"

#include <onnx/shape_inference/implementation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "json_lite.h"
#include "pass_registry.h"
#include "raw_data_le.h"

namespace onnxsim {

namespace {

using onnx::TensorProto;
using Shape = std::vector<int64_t>;

// ---------------------------------------------------------------------------
// Tensor decoding (numpy_helper.to_array(...).astype(np.float64))

double HalfToDouble(uint16_t h) {
  const int sign = (h >> 15) & 1;
  const int exp = (h >> 10) & 0x1f;
  const int mant = h & 0x3ff;
  double v;
  if (exp == 0) {
    v = std::ldexp(static_cast<double>(mant), -24);
  } else if (exp == 31) {
    v = mant ? std::numeric_limits<double>::quiet_NaN()
             : std::numeric_limits<double>::infinity();
  } else {
    v = std::ldexp(static_cast<double>(mant + 1024), exp - 25);
  }
  return sign ? -v : v;
}

double BF16ToDouble(uint16_t b) {
  uint32_t bits = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof f);
  return f;
}

struct Decoded {
  Shape shape;
  std::vector<double> f;  // values as float64
  // Integer dtypes keep their exact values too (for exact comparisons).
  bool is_int = false;
  bool is_unsigned = false;
  std::vector<int64_t> i;   // signed / bool
  std::vector<uint64_t> u;  // unsigned
};

bool Decodable(int dt) {
  switch (dt) {
    case TensorProto::FLOAT:
    case TensorProto::DOUBLE:
    case TensorProto::FLOAT16:
    case TensorProto::BFLOAT16:
    case TensorProto::INT8:
    case TensorProto::UINT8:
    case TensorProto::INT16:
    case TensorProto::UINT16:
    case TensorProto::INT32:
    case TensorProto::UINT32:
    case TensorProto::INT64:
    case TensorProto::UINT64:
    case TensorProto::BOOL:
      return true;
    default:
      return false;
  }
}

int64_t NumElements(const Shape& s) {
  int64_t n = 1;
  for (int64_t d : s) n *= d;
  return n;
}

template <typename T>
std::vector<T> RawOrEmpty(const TensorProto& t) {
  return DecodeLE<T>(t.raw_data());
}

Decoded DecodeTensor(const TensorProto& t) {
  if (t.data_location() == TensorProto::EXTERNAL) {
    throw std::runtime_error("tensor " + t.name() + " has external data");
  }
  Decoded d;
  d.shape.assign(t.dims().begin(), t.dims().end());
  const int64_t n = NumElements(d.shape);
  const bool raw = t.has_raw_data();
  auto set_signed = [&](std::vector<int64_t> v) {
    d.is_int = true;
    d.i = std::move(v);
    d.f.reserve(d.i.size());
    for (int64_t x : d.i) d.f.push_back(static_cast<double>(x));
  };
  auto set_unsigned = [&](std::vector<uint64_t> v) {
    d.is_int = true;
    d.is_unsigned = true;
    d.u = std::move(v);
    d.f.reserve(d.u.size());
    for (uint64_t x : d.u) d.f.push_back(static_cast<double>(x));
  };
  switch (t.data_type()) {
    case TensorProto::FLOAT: {
      if (raw) {
        for (float x : RawOrEmpty<float>(t)) d.f.push_back(x);
      } else {
        for (float x : t.float_data()) d.f.push_back(x);
      }
      break;
    }
    case TensorProto::DOUBLE: {
      if (raw) {
        d.f = RawOrEmpty<double>(t);
      } else {
        d.f.assign(t.double_data().begin(), t.double_data().end());
      }
      break;
    }
    case TensorProto::FLOAT16:
    case TensorProto::BFLOAT16: {
      std::vector<uint16_t> bits;
      if (raw) {
        bits = RawOrEmpty<uint16_t>(t);
      } else {
        for (int32_t x : t.int32_data())
          bits.push_back(static_cast<uint16_t>(x));
      }
      const bool half = t.data_type() == TensorProto::FLOAT16;
      for (uint16_t b : bits)
        d.f.push_back(half ? HalfToDouble(b) : BF16ToDouble(b));
      break;
    }
    case TensorProto::INT8:
    case TensorProto::INT16:
    case TensorProto::INT32:
    case TensorProto::BOOL: {
      std::vector<int64_t> v;
      if (raw) {
        switch (t.data_type()) {
          case TensorProto::INT8:
            for (int8_t x : RawOrEmpty<int8_t>(t)) v.push_back(x);
            break;
          case TensorProto::INT16:
            for (int16_t x : RawOrEmpty<int16_t>(t)) v.push_back(x);
            break;
          case TensorProto::INT32:
            for (int32_t x : RawOrEmpty<int32_t>(t)) v.push_back(x);
            break;
          default:  // BOOL: one byte, any non-zero is true
            for (uint8_t x : RawOrEmpty<uint8_t>(t)) v.push_back(x != 0);
        }
      } else {
        for (int32_t x : t.int32_data()) {
          switch (t.data_type()) {
            case TensorProto::INT8:
              v.push_back(static_cast<int8_t>(x));
              break;
            case TensorProto::INT16:
              v.push_back(static_cast<int16_t>(x));
              break;
            case TensorProto::BOOL:
              v.push_back(x != 0);
              break;
            default:
              v.push_back(x);
          }
        }
      }
      set_signed(std::move(v));
      break;
    }
    case TensorProto::UINT8:
    case TensorProto::UINT16: {
      std::vector<uint64_t> v;
      if (raw) {
        if (t.data_type() == TensorProto::UINT8) {
          for (uint8_t x : RawOrEmpty<uint8_t>(t)) v.push_back(x);
        } else {
          for (uint16_t x : RawOrEmpty<uint16_t>(t)) v.push_back(x);
        }
      } else {
        for (int32_t x : t.int32_data()) {
          v.push_back(t.data_type() == TensorProto::UINT8
                          ? static_cast<uint8_t>(x)
                          : static_cast<uint16_t>(x));
        }
      }
      set_unsigned(std::move(v));
      break;
    }
    case TensorProto::INT64: {
      if (raw) {
        set_signed(RawOrEmpty<int64_t>(t));
      } else {
        set_signed({t.int64_data().begin(), t.int64_data().end()});
      }
      break;
    }
    case TensorProto::UINT32:
    case TensorProto::UINT64: {
      std::vector<uint64_t> v;
      if (raw) {
        if (t.data_type() == TensorProto::UINT32) {
          for (uint32_t x : RawOrEmpty<uint32_t>(t)) v.push_back(x);
        } else {
          v = RawOrEmpty<uint64_t>(t);
        }
      } else {
        for (uint64_t x : t.uint64_data()) {
          v.push_back(t.data_type() == TensorProto::UINT32
                          ? static_cast<uint32_t>(x)
                          : x);
        }
      }
      set_unsigned(std::move(v));
      break;
    }
    default:
      throw std::runtime_error("unsupported dtype " +
                               std::to_string(t.data_type()) + " of tensor " +
                               t.name());
  }
  if (static_cast<int64_t>(d.f.size()) != n) {
    throw std::runtime_error("tensor " + t.name() + " has " +
                             std::to_string(d.f.size()) +
                             " values for its shape");
  }
  return d;
}

// The last initializer of each name, like `{t.name: t for t in initializer}`.
std::unordered_map<std::string, const TensorProto*> InitializerMap(
    const onnx::GraphProto& g) {
  std::unordered_map<std::string, const TensorProto*> m;
  for (const auto& t : g.initializer()) m[t.name()] = &t;
  return m;
}

// ---------------------------------------------------------------------------
// Attributes (helper.get_attribute_value)

const onnx::AttributeProto* FindAttr(const onnx::NodeProto& node,
                                     const std::string& name) {
  // A dict comprehension over node.attribute keeps the last one.
  const onnx::AttributeProto* found = nullptr;
  for (const auto& a : node.attribute()) {
    if (a.name() == name) found = &a;
  }
  return found;
}

// float(attrs.get(name, def)) for a FLOAT or INT attribute.
double AttrNum(const onnx::NodeProto& node, const std::string& name,
               double def) {
  const auto* a = FindAttr(node, name);
  if (a == nullptr) return def;
  switch (a->type()) {
    case onnx::AttributeProto::FLOAT:
      return a->f();
    case onnx::AttributeProto::INT:
      return static_cast<double>(a->i());
    default:
      throw std::runtime_error("attribute " + name + " of " + node.op_type() +
                               " is not a number");
  }
}

std::string AttrStr(const onnx::NodeProto& node, const std::string& name,
                    const std::string& def) {
  const auto* a = FindAttr(node, name);
  return a == nullptr ? def : a->s();
}

// ---------------------------------------------------------------------------
// Intervals

const TensorInterval* FindInterval(const IntervalTable& t,
                                   const std::string& name) {
  auto it = t.intervals.find(name);
  return it == t.intervals.end() ? nullptr : &it->second;
}

bool IsRanged(const IntervalTable& t, const std::string& name) {
  return t.ranged.count(name) != 0;
}

// Python's max(a, b): keeps `a` unless `b` compares greater.
double PyMax(double a, double b) { return b > a ? b : a; }

// %.3g as Python's f"{x:.3g}" prints it (identical for finite and inf).
std::string Fmt3g(double x) {
  if (std::isinf(x)) return x > 0 ? "inf" : "-inf";
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.3g", x);
  return buf;
}

// ---------------------------------------------------------------------------
// numpy broadcasting

Shape BroadcastShapes(const std::vector<const Shape*>& shapes) {
  size_t rank = 0;
  for (const auto* s : shapes) rank = std::max(rank, s->size());
  Shape out(rank, 1);
  for (const auto* s : shapes) {
    const size_t off = rank - s->size();
    for (size_t k = 0; k < s->size(); ++k) {
      const int64_t d = (*s)[k];
      int64_t& o = out[off + k];
      if (d == o || d == 1) continue;
      if (o == 1) {
        o = d;
        continue;
      }
      throw std::invalid_argument("operands could not be broadcast together");
    }
  }
  return out;
}

// Calls fn(offsets) for every element of the broadcast of `shapes`, where
// offsets[k] is the flat index into operand k.
void ForEachBroadcast(const Shape& out, const std::vector<const Shape*>& shapes,
                      const std::function<void(const size_t*)>& fn) {
  const size_t rank = out.size();
  const size_t n = shapes.size();
  const int64_t total = NumElements(out);
  if (total == 0) return;
  std::vector<std::vector<int64_t>> strides(n, std::vector<int64_t>(rank, 0));
  for (size_t k = 0; k < n; ++k) {
    const Shape& s = *shapes[k];
    const size_t off = rank - s.size();
    int64_t st = 1;
    for (size_t j = s.size(); j-- > 0;) {
      strides[k][off + j] = s[j] == 1 ? 0 : st;
      st *= s[j];
    }
  }
  std::vector<int64_t> idx(rank, 0);
  std::vector<size_t> offs(n, 0);
  for (int64_t e = 0; e < total; ++e) {
    fn(offs.data());
    for (size_t j = rank; j-- > 0;) {
      ++idx[j];
      for (size_t k = 0; k < n; ++k) offs[k] += strides[k][j];
      if (idx[j] < out[j]) break;
      for (size_t k = 0; k < n; ++k) offs[k] -= strides[k][j] * out[j];
      idx[j] = 0;
    }
  }
}

// An operand as the rules see it: element-wise bounds with a shape.
struct Iv {
  const Shape* shape;
  const double* lo;
  const double* hi;
  size_t size;
};

using Pred1 = std::function<bool(double, double)>;
using Pred2 = std::function<bool(double, double, double, double)>;

int64_t Count1(const Iv& a, const Pred1& p) {
  int64_t c = 0;
  for (size_t k = 0; k < a.size; ++k) c += p(a.lo[k], a.hi[k]) ? 1 : 0;
  return c;
}

int64_t Count2(const Iv& a, const Iv& b, const Pred2& p) {
  const Shape out = BroadcastShapes({a.shape, b.shape});
  int64_t c = 0;
  ForEachBroadcast(out, {a.shape, b.shape}, [&](const size_t* o) {
    c += p(a.lo[o[0]], a.hi[o[0]], b.lo[o[1]], b.hi[o[1]]) ? 1 : 0;
  });
  return c;
}

bool PosInf(double, double hi) { return hi == HUGE_VAL; }
bool NegInf(double lo, double) { return lo == -HUGE_VAL; }
bool Inf(double lo, double hi) { return PosInf(lo, hi) || NegInf(lo, hi); }
bool Zero(double lo, double hi) { return lo <= 0 && hi >= 0; }

double MaxAbs(const Iv& a) {
  // float(max(np.abs(lo).max(initial=0.0), np.abs(hi).max(initial=0.0)))
  double ml = 0.0, mh = 0.0;
  bool nl = false, nh = false;
  for (size_t k = 0; k < a.size && !nl; ++k) {
    const double v = std::fabs(a.lo[k]);
    if (std::isnan(v)) {
      ml = v;
      nl = true;
    } else if (v > ml) {
      ml = v;
    }
  }
  for (size_t k = 0; k < a.size && !nh; ++k) {
    const double v = std::fabs(a.hi[k]);
    if (std::isnan(v)) {
      mh = v;
      nh = true;
    } else if (v > mh) {
      mh = v;
    }
  }
  return PyMax(ml, mh);
}

// ---------------------------------------------------------------------------
// check_nan

const int kFloat = TensorProto::FLOAT;

std::optional<double> FloatMax(int dtype) {
  switch (dtype) {
    case TensorProto::FLOAT16:
      return 65504.0;
    case TensorProto::FLOAT:
      return static_cast<double>(std::numeric_limits<float>::max());
    case TensorProto::DOUBLE:
      return std::numeric_limits<double>::max();
    case TensorProto::BFLOAT16:
      return 3.3895313892515355e38;
    default:
      return std::nullopt;
  }
}

const std::unordered_map<std::string, int>& FixedOut() {
  static const auto* m = [] {
    auto* r = new std::unordered_map<std::string, int>();
    for (const char* op :
         {"Equal", "Less", "Greater", "LessOrEqual", "GreaterOrEqual", "Not",
          "And", "Or", "Xor", "IsNaN", "IsInf"}) {
      (*r)[op] = TensorProto::BOOL;
    }
    for (const char* op : {"Shape", "Size", "ArgMax", "ArgMin", "NonZero"}) {
      (*r)[op] = TensorProto::INT64;
    }
    return r;
  }();
  return *m;
}

const std::unordered_set<std::string>& InfSafe() {
  static const auto* s =
      new std::unordered_set<std::string>{"Abs",
                                          "Acosh",
                                          "Asinh",
                                          "Atan",
                                          "Ceil",
                                          "Clip",
                                          "Concat",
                                          "Constant",
                                          "ConstantOfShape",
                                          "Cosh",
                                          "Celu",
                                          "Compress",
                                          "Dropout",
                                          "DepthToSpace",
                                          "Elu",
                                          "Erf",
                                          "Exp",
                                          "Expand",
                                          "Expm1",
                                          "Flatten",
                                          "Floor",
                                          "Gather",
                                          "GatherElements",
                                          "GatherND",
                                          "HardSigmoid",
                                          "Identity",
                                          "IsInf",
                                          "IsNaN",
                                          "LeakyRelu",
                                          "Max",
                                          "Min",
                                          "Neg",
                                          "NonZero",
                                          "Pad",
                                          "Range",
                                          "ReduceMax",
                                          "ReduceMin",
                                          "Relu",
                                          "Reshape",
                                          "Round",
                                          "Selu",
                                          "Shape",
                                          "Shrink",
                                          "Sigmoid",
                                          "Sign",
                                          "Sinh",
                                          "Size",
                                          "Slice",
                                          "SpaceToDepth",
                                          "Split",
                                          "Squeeze",
                                          "Tanh",
                                          "ThresholdedRelu",
                                          "Tile",
                                          "TopK",
                                          "Transpose",
                                          "Unique",
                                          "Unsqueeze",
                                          "Where",
                                          "ArgMax",
                                          "ArgMin",
                                          "Equal",
                                          "Greater",
                                          "GreaterOrEqual",
                                          "Less",
                                          "LessOrEqual",
                                          "Not",
                                          "And",
                                          "Or",
                                          "Xor",
                                          "Softplus",
                                          "Trilu",
                                          "NonMaxSuppression",
                                          "MaxPool",
                                          "GlobalMaxPool",
                                          "Hardmax"};
  return *s;
}

const std::unordered_set<std::string>& InfNan() {
  static const auto* s = new std::unordered_set<std::string>{
      "Cos",      "LogSoftmax",
      "LRN",      "MeanVarianceNormalization",
      "PRelu",    "ReduceLogSumExp",
      "Sin",      "Softmax",
      "Softsign", "Tan"};
  return *s;
}

const std::unordered_set<std::string>& RuleOps() {
  static const auto* s =
      new std::unordered_set<std::string>{"Sqrt",
                                          "Log",
                                          "Log1p",
                                          "Reciprocal",
                                          "Div",
                                          "Add",
                                          "Sub",
                                          "Mul",
                                          "Pow",
                                          "Mod",
                                          "Asin",
                                          "Acos",
                                          "Acosh",
                                          "Atanh",
                                          "Gelu",
                                          "HardSwish",
                                          "Mish",
                                          "Swish",
                                          "Sum",
                                          "Mean",
                                          "ReduceSum",
                                          "ReduceMean",
                                          "ReduceProd",
                                          "ReduceL1",
                                          "ReduceL2",
                                          "ReduceSumSquare",
                                          "CumSum",
                                          "MatMul",
                                          "Einsum",
                                          "Attention",
                                          "Gemm",
                                          "Conv",
                                          "ConvTranspose",
                                          "AveragePool",
                                          "GlobalAveragePool",
                                          "LayerNormalization",
                                          "InstanceNormalization",
                                          "GroupNormalization",
                                          "BatchNormalization",
                                          "Resize",
                                          "Cast",
                                          "QuantizeLinear",
                                          "DequantizeLinear"};
  return *s;
}

// interval._INT_RANGE
std::optional<std::pair<double, double>> IntRange(int dtype) {
  switch (dtype) {
    case TensorProto::INT8:
      return std::make_pair(-128.0, 127.0);
    case TensorProto::UINT8:
      return std::make_pair(0.0, 255.0);
    case TensorProto::INT16:
      return std::make_pair(-32768.0, 32767.0);
    case TensorProto::UINT16:
      return std::make_pair(0.0, 65535.0);
    case TensorProto::INT32:
      return std::make_pair(-2147483648.0, 2147483647.0);
    case TensorProto::UINT32:
      return std::make_pair(0.0, 4294967295.0);
    default:
      return std::nullopt;
  }
}

struct Hit {
  std::string kind;
  int64_t count;
  std::string detail;
};

struct Ctx {
  const onnx::NodeProto* node;
  std::vector<Iv> ins;
  std::vector<const Shape*> in_shapes;
  Shape out_shape;
  double fmax;
  int in_dtype;
  std::vector<int> positions;

  int64_t size() const { return std::max<int64_t>(1, NumElements(out_shape)); }
  const Iv& in(size_t k) const {
    if (k >= ins.size()) throw std::out_of_range("list index out of range");
    return ins[k];
  }
  const Shape& in_shape(size_t k) const {
    if (k >= in_shapes.size()) {
      throw std::out_of_range("list index out of range");
    }
    return *in_shapes[k];
  }
};

using Hits = std::vector<Hit>;

int64_t Dim(const Shape& s, int64_t k) {
  const int64_t r = static_cast<int64_t>(s.size());
  if (k < 0) k += r;
  if (k < 0 || k >= r) throw std::out_of_range("tuple index out of range");
  return s[k];
}

int64_t ProdFrom(const Shape& s, size_t from) {
  int64_t n = 1;
  for (size_t k = from; k < s.size(); ++k) n *= s[k];
  return n;
}

Hits InfOperand(const Ctx& c) {
  int64_t n = 0;
  for (const auto& x : c.ins) n += Count1(x, Inf);
  return {{"nan", n, "operand may be infinite"}};
}

Hits Overflow(const Ctx& c, double bound, const std::string& detail) {
  if (std::isfinite(bound) && bound > c.fmax) {
    return {{"inf", c.size(), detail + " may overflow past " + Fmt3g(c.fmax)}};
  }
  return {};
}

Hits Concat(Hits a, const Hits& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

bool AnyOf(const Iv& x, const Pred1& p) {
  for (size_t k = 0; k < x.size; ++k) {
    if (p(x.lo[k], x.hi[k])) return true;
  }
  return false;
}

Hits SignSum(const Ctx& c, double bound) {
  bool pos = false, neg = false;
  for (const auto& x : c.ins) pos = pos || AnyOf(x, PosInf);
  for (const auto& x : c.ins) neg = neg || AnyOf(x, NegInf);
  if (pos && neg)
    return {{"nan", c.size(), "+inf and -inf may both reach a sum"}};
  if (pos || neg) return {{"inf", c.size(), "infinite operand"}};
  return Overflow(c, bound, "partial sums");
}

int64_t InSize(const Ctx& c) { return NumElements(c.in_shape(0)); }

int64_t FloorDiv(int64_t a, int64_t b) {
  if (b == 0) throw std::domain_error("integer division or modulo by zero");
  int64_t q = a / b;
  if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
  return q;
}

int64_t PyMod(int64_t a, int64_t b) {
  if (b == 0) throw std::domain_error("integer division or modulo by zero");
  int64_t r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) r += b;
  return r;
}

// interval.einsum_term_count; the product is a Python int, converted to
// float64 when it multiplies a float.
double EinsumTermCount(const std::string& equation,
                       const std::vector<const Shape*>& shapes) {
  if (equation.empty() || equation.find("...") != std::string::npos) {
    // np.prod over a list of Python ints -> int64 (wrapping like numpy).
    uint64_t p = 1;
    for (const auto* s : shapes) {
      const int64_t n = NumElements(*s);
      p *= static_cast<uint64_t>(std::max<int64_t>(1, n));
    }
    return static_cast<double>(std::max<int64_t>(1, static_cast<int64_t>(p)));
  }
  const size_t arrow = equation.find("->");
  const std::string lhs = equation.substr(0, arrow);
  std::vector<std::string> terms;
  {
    size_t start = 0;
    while (true) {
      const size_t comma = lhs.find(',', start);
      terms.push_back(lhs.substr(start, comma - start));
      if (comma == std::string::npos) break;
      start = comma + 1;
    }
  }
  std::vector<std::pair<char, int64_t>> sizes;  // insertion order
  auto find = [&](char l) {
    for (auto& p : sizes) {
      if (p.first == l) return true;
    }
    return false;
  };
  for (size_t t = 0; t < terms.size() && t < shapes.size(); ++t) {
    const auto& term = terms[t];
    const auto& shape = *shapes[t];
    for (size_t k = 0; k < term.size() && k < shape.size(); ++k) {
      if (!find(term[k])) sizes.emplace_back(term[k], shape[k]);
    }
  }
  std::set<char> kept;
  if (arrow != std::string::npos) {
    for (char ch : equation.substr(arrow + 2)) kept.insert(ch);
  } else {
    std::map<char, int> counts;
    for (const auto& term : terms) {
      for (char ch : term) ++counts[ch];
    }
    for (const auto& [ch, n] : counts) {
      if (n == 1) kept.insert(ch);
    }
  }
  // Exact integer product (math.prod), then one rounding to float64.
  uint64_t p = 1;
  bool exact = true;
  double pd = 1.0;
  bool any_zero = false, any_neg = false;
  for (const auto& [l, d] : sizes) {
    if (kept.count(l)) continue;
    if (d == 0) any_zero = true;
    if (d < 0) any_neg = true;
    pd *= static_cast<double>(d);
    if (exact && d >= 0) {
      const uint64_t ud = static_cast<uint64_t>(d);
      if (ud != 0 && p > std::numeric_limits<uint64_t>::max() / ud) {
        exact = false;
      } else {
        p *= ud;
      }
    }
  }
  double prod;
  if (any_zero) {
    prod = 0.0;
  } else if (!any_neg && exact) {
    prod = static_cast<double>(p);
  } else {
    prod = pd;
  }
  return std::max(1.0, prod);
}

Hits RuleSqrt(const Ctx& c) {
  return {{"nan", Count1(c.in(0), [](double lo, double) { return lo < 0; }),
           "argument may be negative"}};
}

Hits RuleLog(const Ctx& c) {
  const auto& a = c.in(0);
  return {{"nan", Count1(a, [](double lo, double) { return lo < 0; }),
           "argument may be negative"},
          {"inf", Count1(a, [](double lo, double) { return lo <= 0; }),
           "argument may be zero"}};
}

Hits RuleLog1p(const Ctx& c) {
  const auto& a = c.in(0);
  return {{"nan", Count1(a, [](double lo, double) { return lo < -1; }),
           "argument may be below -1"},
          {"inf",
           Count1(a, [](double lo, double hi) { return lo <= -1 && hi >= -1; }),
           "argument may be -1"}};
}

Hits RuleReciprocal(const Ctx& c) {
  return {{"inf", Count1(c.in(0), Zero), "argument may be zero"}};
}

Hits RuleDiv(const Ctx& c) {
  const auto &a = c.in(0), &b = c.in(1);
  return {{"nan",
           Count2(a, b,
                  [](double al, double ah, double bl, double bh) {
                    return (Zero(al, ah) && Zero(bl, bh)) ||
                           (Inf(al, ah) && Inf(bl, bh));
                  }),
           "0/0 or inf/inf"},
          {"inf",
           Count2(a, b,
                  [](double al, double ah, double bl, double bh) {
                    return Zero(bl, bh) || Inf(al, ah);
                  }),
           "division by zero or by infinity"}};
}

Hits InfAny2(const Iv& a, const Iv& b) {
  return {{"inf",
           Count2(a, b,
                  [](double al, double ah, double bl, double bh) {
                    return Inf(al, ah) || Inf(bl, bh);
                  }),
           "infinite operand"}};
}

Hits RuleAdd(const Ctx& c) {
  const auto &a = c.in(0), &b = c.in(1);
  Hits h = {{"nan",
             Count2(a, b,
                    [](double al, double ah, double bl, double bh) {
                      return (PosInf(al, ah) && NegInf(bl, bh)) ||
                             (NegInf(al, ah) && PosInf(bl, bh));
                    }),
             "inf + -inf"}};
  return Concat(h, InfAny2(a, b));
}

Hits RuleSub(const Ctx& c) {
  const auto &a = c.in(0), &b = c.in(1);
  Hits h = {{"nan",
             Count2(a, b,
                    [](double al, double ah, double bl, double bh) {
                      return (PosInf(al, ah) && PosInf(bl, bh)) ||
                             (NegInf(al, ah) && NegInf(bl, bh));
                    }),
             "inf - inf"}};
  return Concat(h, InfAny2(a, b));
}

Hits RuleMul(const Ctx& c) {
  const auto &a = c.in(0), &b = c.in(1);
  Hits h = {{"nan",
             Count2(a, b,
                    [](double al, double ah, double bl, double bh) {
                      return (Zero(al, ah) && Inf(bl, bh)) ||
                             (Inf(al, ah) && Zero(bl, bh));
                    }),
             "0 * inf"}};
  return Concat(h, InfAny2(a, b));
}

Hits RulePow(const Ctx& c) {
  const auto &a = c.in(0), &b = c.in(1);
  auto y_int = [](double bl, double bh) {
    return bl == bh && bl == std::nearbyint(bl) && std::isfinite(bl);
  };
  return {{"nan",
           Count2(a, b,
                  [&](double al, double, double bl, double bh) {
                    return al < 0 && !y_int(bl, bh);
                  }),
           "negative base with a non-integer exponent"},
          {"inf",
           Count2(a, b,
                  [](double al, double ah, double bl, double bh) {
                    return (Zero(al, ah) && bl < 0) || Inf(al, ah) ||
                           Inf(bl, bh);
                  }),
           "zero base or infinite operand"}};
}

Hits RuleMod(const Ctx& c) {
  return {{"nan",
           Count2(c.in(0), c.in(1),
                  [](double al, double ah, double bl, double bh) {
                    return Inf(al, ah) || Zero(bl, bh);
                  }),
           "fmod(x, 0) or fmod(inf, y)"}};
}

Hits RuleAsin(const Ctx& c) {
  return {
      {"nan",
       Count1(c.in(0), [](double lo, double hi) { return lo < -1 || hi > 1; }),
       "argument outside [-1, 1]"}};
}

Hits RuleAcosh(const Ctx& c) {
  return {{"nan", Count1(c.in(0), [](double lo, double) { return lo < 1; }),
           "argument may be below 1"}};
}

Hits RuleAtanh(const Ctx& c) {
  const auto& a = c.in(0);
  return {
      {"nan", Count1(a, [](double lo, double hi) { return lo < -1 || hi > 1; }),
       "argument outside [-1, 1]"},
      {"inf",
       Count1(a,
              [](double lo, double hi) {
                return (lo <= -1 && hi >= -1) || (lo <= 1 && hi >= 1);
              }),
       "argument may be +-1"}};
}

Hits NegInfNan(const Ctx& c, const char* detail) {
  return {{"nan", Count1(c.in(0), NegInf), detail}};
}

Hits RuleSum(const Ctx& c) {
  double bound = 0;
  for (const auto& x : c.ins) bound += MaxAbs(x);
  return SignSum(c, bound);
}

Hits RuleReduceSum(const Ctx& c) {
  const int64_t n = FloorDiv(InSize(c), c.size());
  return SignSum(c, static_cast<double>(n) * MaxAbs(c.in(0)));
}

Hits RuleReduceProd(const Ctx& c) {
  const auto& a = c.in(0);
  const bool zero_any = AnyOf(a, Zero);
  const bool inf_any = AnyOf(a, Inf);
  if (zero_any && inf_any)
    return {{"nan", c.size(), "0 * inf may occur in a product"}};
  if (inf_any) return {{"inf", c.size(), "infinite operand"}};
  const double m = MaxAbs(a);
  const int64_t n = FloorDiv(InSize(c), c.size());
  if (m > 1 && static_cast<double>(n) * std::log(m) > std::log(c.fmax)) {
    return {{"inf", c.size(),
             "partial products may overflow past " + Fmt3g(c.fmax)}};
  }
  return {};
}

Hits RuleCumSum(const Ctx& c) {
  return SignSum(c, static_cast<double>(InSize(c)) * MaxAbs(c.in(0)));
}

Hits RuleReduceL1(const Ctx& c) {
  const int64_t n = FloorDiv(InSize(c), c.size());
  return Overflow(c, static_cast<double>(n) * MaxAbs(c.in(0)), "absolute sums");
}

Hits RuleReduceSquareSum(const Ctx& c) {
  const int64_t n = FloorDiv(InSize(c), c.size());
  const double m = MaxAbs(c.in(0));
  return Overflow(c, static_cast<double>(n) * m * m, "sums of squares");
}

Hits RuleMatMul(const Ctx& c) {
  const Shape& s0 = c.in_shape(0);
  const int64_t k = s0.empty() ? 1 : s0.back();
  const double bound =
      static_cast<double>(k) * MaxAbs(c.in(0)) * MaxAbs(c.in(1));
  return Concat(InfOperand(c), Overflow(c, bound, "dot products"));
}

Hits RuleEinsum(const Ctx& c) {
  const std::string eq = AttrStr(*c.node, "equation", "");
  double prod = 1;
  for (const auto& x : c.ins) prod *= MaxAbs(x);
  const double bound = EinsumTermCount(eq, c.in_shapes) * prod;
  return Concat(InfOperand(c),
                Overflow(c, bound, "products summed into one output"));
}

Hits RuleAttention(const Ctx& c) {
  // role = {pos: i for i, pos in enumerate(c.positions)}, in insertion order
  std::vector<std::pair<int, size_t>> role;
  for (size_t i = 0; i < c.positions.size(); ++i) {
    bool dup = false;
    for (auto& r : role) {
      if (r.first == c.positions[i]) {
        r.second = i;
        dup = true;
      }
    }
    if (!dup) role.emplace_back(c.positions[i], i);
  }
  auto has = [&](int p) {
    for (auto& r : role) {
      if (r.first == p) return true;
    }
    return false;
  };
  auto at = [&](int p) -> size_t {
    for (auto& r : role) {
      if (r.first == p) return r.second;
    }
    throw std::out_of_range("KeyError: " + std::to_string(p));
  };
  const Shape& s0 = c.in_shape(0);
  const int64_t head = s0.empty() ? 1 : s0.back();
  double scale;
  if (FindAttr(*c.node, "scale") != nullptr) {
    scale = std::fabs(AttrNum(*c.node, "scale", 0));
  } else {
    scale = s0.size() == 4 ? 1.0 / std::sqrt(static_cast<double>(head)) : 1.0;
  }
  std::vector<size_t> keys = {at(1)};
  if (has(4)) keys.push_back(at(4));
  double kmax = MaxAbs(c.ins[keys[0]]);
  for (size_t k = 1; k < keys.size(); ++k)
    kmax = PyMax(kmax, MaxAbs(c.ins[keys[k]]));
  bool any_extra = false;
  double emax = 0.0;
  for (auto& r : role) {
    if (r.first < 3) continue;
    const double v = MaxAbs(c.ins[r.second]);
    emax = any_extra ? PyMax(emax, v) : v;
    any_extra = true;
  }
  const double logits =
      static_cast<double>(head) * MaxAbs(c.ins[at(0)]) * kmax * scale + emax;
  Hits hits = InfOperand(c);
  const double fmax = FloatMax(c.in_dtype).value_or(c.fmax);
  if (AttrNum(*c.node, "softcap", 0.0) <= 0 && std::isfinite(logits) &&
      logits > fmax) {
    hits.push_back({"nan", c.size(),
                    "attention logits may overflow past " + Fmt3g(fmax) +
                        " before softmax"});
  }
  if (has(6)) {
    hits.push_back(
        {"nan", c.size(), "nonpad_kv_seqlen may mask every key of a row"});
  }
  return hits;
}

Hits RuleGemm(const Ctx& c) {
  const Shape& a = c.in_shape(0);
  const int64_t trans_a = static_cast<int64_t>(AttrNum(*c.node, "transA", 0));
  const int64_t k = trans_a ? Dim(a, 0) : Dim(a, 1);
  const double alpha = std::fabs(AttrNum(*c.node, "alpha", 1.0));
  const double beta = std::fabs(AttrNum(*c.node, "beta", 1.0));
  double bound =
      alpha * static_cast<double>(k) * MaxAbs(c.in(0)) * MaxAbs(c.in(1));
  if (c.ins.size() > 2) bound += beta * MaxAbs(c.ins[2]);
  return Concat(InfOperand(c), Overflow(c, bound, "dot products"));
}

Hits RuleConv(const Ctx& c) {
  const int64_t k = ProdFrom(c.in_shape(1), 1);
  double bound = static_cast<double>(k) * MaxAbs(c.in(0)) * MaxAbs(c.in(1));
  if (c.ins.size() > 2) bound += MaxAbs(c.ins[2]);
  return Concat(InfOperand(c), Overflow(c, bound, "convolution sums"));
}

Hits RuleConvTranspose(const Ctx& c) {
  const Shape& w = c.in_shape(1);
  const int64_t k = Dim(w, 0) * ProdFrom(w, 2);
  const double bound =
      static_cast<double>(k) * MaxAbs(c.in(0)) * MaxAbs(c.in(1));
  return Concat(InfOperand(c),
                Overflow(c, bound, "transposed convolution sums"));
}

Hits RuleAveragePool(const Ctx& c) {
  int64_t k = 1;
  const auto* a = FindAttr(*c.node, "kernel_shape");
  if (a != nullptr && a->ints_size() > 0) {
    for (int64_t d : a->ints()) k *= d;
  }
  return Concat(
      InfOperand(c),
      Overflow(c, static_cast<double>(k) * MaxAbs(c.in(0)), "pooling sums"));
}

Hits RuleGlobalAveragePool(const Ctx& c) {
  const int64_t k = ProdFrom(c.in_shape(0), 2);
  return Concat(
      InfOperand(c),
      Overflow(c, static_cast<double>(k) * MaxAbs(c.in(0)), "pooling sums"));
}

Hits CentredSquareSum(const Ctx& c, int64_t n) {
  const double m = MaxAbs(c.in(0));
  const double two_m = 2 * m;
  return Concat(
      InfOperand(c),
      Overflow(c, static_cast<double>(n) * (two_m * two_m), "variance sums"));
}

Hits RuleLayerNorm(const Ctx& c) {
  const Shape& shape = c.in_shape(0);
  if (shape.empty()) return InfOperand(c);
  const int64_t axis = PyMod(static_cast<int64_t>(AttrNum(*c.node, "axis", -1)),
                             static_cast<int64_t>(shape.size()));
  return CentredSquareSum(c, ProdFrom(shape, static_cast<size_t>(axis)));
}

Hits RuleInstanceNorm(const Ctx& c) {
  return CentredSquareSum(c, ProdFrom(c.in_shape(0), 2));
}

Hits RuleGroupNorm(const Ctx& c) {
  const Shape& shape = c.in_shape(0);
  const auto* g = FindAttr(*c.node, "num_groups");
  const int64_t groups =
      g ? static_cast<int64_t>(AttrNum(*c.node, "num_groups", 0)) : 0;
  const int64_t channels =
      groups ? FloorDiv(Dim(shape, 1), groups) : Dim(shape, 1);
  return CentredSquareSum(c, channels * ProdFrom(shape, 2));
}

Hits RuleBatchNorm(const Ctx& c) {
  if (c.ins.size() < 5) return InfOperand(c);
  const double eps = AttrNum(*c.node, "epsilon", 1e-5);
  const auto& var = c.ins[4];
  Hits h = {
      {"nan", Count1(var, [&](double lo, double) { return lo + eps < 0; }),
       "variance may be below -epsilon"},
      {"inf",
       Count1(var, [&](double lo,
                       double hi) { return lo + eps <= 0 && hi + eps >= 0; }),
       "variance may equal -epsilon"}};
  return Concat(InfOperand(c), h);
}

Hits RuleCast(const Ctx& c) { return Overflow(c, MaxAbs(c.in(0)), "cast"); }

Hits RuleResize(const Ctx& c) {
  return AttrStr(*c.node, "mode", "nearest") == "nearest" ? Hits{}
                                                          : InfOperand(c);
}

Hits RuleQuantizeLinear(const Ctx& c) {
  return {{"nan",
           Count2(c.in(0), c.in(1),
                  [](double xl, double xh, double sl, double sh) {
                    return (Zero(xl, xh) && Zero(sl, sh)) ||
                           (Inf(xl, xh) && Inf(sl, sh));
                  }),
           "0/0 or inf/inf"}};
}

Hits RuleDequantizeLinear(const Ctx& c) {
  const Iv& x = c.in(0);
  const Iv& scale = c.in(1);
  static const Shape kOne = {1};
  static const double kZero[1] = {0.0};
  const Iv zp = c.ins.size() > 2 ? c.ins[2] : Iv{&kOne, kZero, kZero, 1};
  const auto range = IntRange(c.in_dtype);
  const double lo_dt = range ? range->first : -HUGE_VAL;
  const double hi_dt = range ? range->second : HUGE_VAL;
  // diff = (np.maximum(x[0], lo_dt) - zp[1], np.minimum(x[1], hi_dt) - zp[0])
  Shape dshape = BroadcastShapes({x.shape, zp.shape});
  std::vector<double> dlo, dhi;
  ForEachBroadcast(dshape, {x.shape, zp.shape}, [&](const size_t* o) {
    const double xl = x.lo[o[0]], xh = x.hi[o[0]];
    // np.maximum / np.minimum propagate NaN.
    const double mx = std::isnan(xl) ? xl : std::max(xl, lo_dt);
    const double mn = std::isnan(xh) ? xh : std::min(xh, hi_dt);
    dlo.push_back(mx - zp.hi[o[1]]);
    dhi.push_back(mn - zp.lo[o[1]]);
  });
  const Iv diff{&dshape, dlo.data(), dhi.data(), dlo.size()};
  Hits h = {{"nan",
             Count2(diff, scale,
                    [](double dl, double dh, double sl, double sh) {
                      return Zero(dl, dh) && Inf(sl, sh);
                    }),
             "zero times infinite scale"},
            {"inf", Count1(scale, Inf), "infinite scale"}};
  return Concat(h,
                Overflow(c, MaxAbs(diff) * MaxAbs(scale), "dequantized value"));
}

Hits ApplyRule(const std::string& op, const Ctx& c) {
  using F = Hits (*)(const Ctx&);
  static const auto* rules = new std::unordered_map<std::string, F>{
      {"Sqrt", RuleSqrt},
      {"Log", RuleLog},
      {"Log1p", RuleLog1p},
      {"Reciprocal", RuleReciprocal},
      {"Div", RuleDiv},
      {"Add", RuleAdd},
      {"Sub", RuleSub},
      {"Mul", RuleMul},
      {"Pow", RulePow},
      {"Mod", RuleMod},
      {"Asin", RuleAsin},
      {"Acos", RuleAsin},
      {"Acosh", RuleAcosh},
      {"Atanh", RuleAtanh},
      {"Gelu",
       [](const Ctx& c) {
         return NegInfNan(c,
                          "x * erf(x) term with erf(-inf) = -1 gives -inf * 0");
       }},
      {"HardSwish",
       [](const Ctx& c) {
         return NegInfNan(c, "x * clip(x / 6 + 0.5) gives -inf * 0");
       }},
      {"Mish",
       [](const Ctx& c) {
         return NegInfNan(c, "x * tanh(softplus(x)) gives -inf * 0");
       }},
      {"Swish",
       [](const Ctx& c) {
         return NegInfNan(c, "x * sigmoid(x) gives -inf * 0");
       }},
      {"Sum", RuleSum},
      {"Mean", RuleSum},
      {"ReduceSum", RuleReduceSum},
      {"ReduceMean", RuleReduceSum},
      {"ReduceProd", RuleReduceProd},
      {"ReduceL1", RuleReduceL1},
      {"ReduceL2", RuleReduceSquareSum},
      {"ReduceSumSquare", RuleReduceSquareSum},
      {"CumSum", RuleCumSum},
      {"MatMul", RuleMatMul},
      {"Einsum", RuleEinsum},
      {"Attention", RuleAttention},
      {"Gemm", RuleGemm},
      {"Conv", RuleConv},
      {"ConvTranspose", RuleConvTranspose},
      {"AveragePool", RuleAveragePool},
      {"GlobalAveragePool", RuleGlobalAveragePool},
      {"LayerNormalization", RuleLayerNorm},
      {"InstanceNormalization", RuleInstanceNorm},
      {"GroupNormalization", RuleGroupNorm},
      {"BatchNormalization", RuleBatchNorm},
      {"Resize", RuleResize},
      {"Cast", RuleCast},
      {"QuantizeLinear", RuleQuantizeLinear},
      {"DequantizeLinear", RuleDequantizeLinear},
  };
  return rules->at(op)(c);
}

bool IsStandardDomain(const std::string& d) {
  return d.empty() || d == "ai.onnx";
}

// nan_check._dtype_map
std::unordered_map<std::string, int> DtypeMap(const onnx::ModelProto& model) {
  std::unordered_map<std::string, int> dt;
  const auto& g = model.graph();
  auto add_vi = [&](const onnx::ValueInfoProto& vi) {
    const int et = vi.type().tensor_type().elem_type();
    if (et) dt[vi.name()] = et;
  };
  for (const auto& vi : g.input()) add_vi(vi);
  for (const auto& vi : g.value_info()) add_vi(vi);
  for (const auto& vi : g.output()) add_vi(vi);
  for (const auto& t : g.initializer()) dt[t.name()] = t.data_type();
  auto get = [&](const std::string& n, int def) {
    auto it = dt.find(n);
    return it == dt.end() ? def : it->second;
  };
  for (const auto& node : g.node()) {
    int inherited;
    const std::string& op = node.op_type();
    if (op == "Cast") {
      inherited = TensorProto::FLOAT;
      for (const auto& a : node.attribute()) {
        if (a.name() == "to") {
          inherited = static_cast<int>(a.i());
          break;
        }
      }
    } else if (FixedOut().count(op)) {
      inherited = FixedOut().at(op);
    } else if (op == "QuantizeLinear") {
      inherited = node.input_size() > 2 ? get(node.input(2), TensorProto::UINT8)
                                        : TensorProto::UINT8;
    } else if (op == "DequantizeLinear") {
      inherited = node.input_size() > 1 ? get(node.input(1), kFloat) : kFloat;
    } else {
      inherited = node.input_size() > 0 ? get(node.input(0), kFloat) : kFloat;
    }
    for (const auto& o : node.output()) {
      if (!o.empty()) dt.emplace(o, inherited);  // setdefault
    }
  }
  return dt;
}

}  // namespace

// ---------------------------------------------------------------------------
// IntervalTable

IntervalTable ReadIntervalTable(const onnx::ModelProto& intervals_model,
                                const onnx::ModelProto& model) {
  IntervalTable t;
  std::unordered_map<std::string, const TensorProto*> lo, hi;
  const TensorProto* points = nullptr;
  for (const auto& init : intervals_model.graph().initializer()) {
    const std::string& n = init.name();
    if (n.rfind("lo:", 0) == 0) {
      lo[n.substr(3)] = &init;
    } else if (n.rfind("hi:", 0) == 0) {
      hi[n.substr(3)] = &init;
    } else if (n.rfind("ranged:", 0) == 0) {
      const Decoded d = DecodeTensor(init);
      if (d.f.size() != 2) {
        throw std::invalid_argument("intervals: " + n + " must hold [lo, hi]");
      }
      t.ranged[n.substr(7)] = {d.f[0], d.f[1]};
    } else if (n == "points") {
      points = &init;
    } else {
      throw std::invalid_argument("intervals: unexpected initializer " + n);
    }
  }
  for (const auto& [name, lp] : lo) {
    auto it = hi.find(name);
    if (it == hi.end()) {
      throw std::invalid_argument("intervals: lo:" + name + " without hi:");
    }
    Decoded dl = DecodeTensor(*lp), dh = DecodeTensor(*it->second);
    if (dl.shape != dh.shape) {
      throw std::invalid_argument("intervals: lo/hi of " + name +
                                  " differ in shape");
    }
    t.intervals[name] = {dl.shape, std::move(dl.f), std::move(dh.f)};
  }
  for (const auto& [name, hp] : hi) {
    (void)hp;
    if (!lo.count(name)) {
      throw std::invalid_argument("intervals: hi:" + name + " without lo:");
    }
  }
  if (points != nullptr) {
    if (points->data_type() != TensorProto::STRING) {
      throw std::invalid_argument("intervals: points must be a STRING tensor");
    }
    const auto inits = InitializerMap(model.graph());
    for (const auto& name : points->string_data()) {
      auto it = inits.find(name);
      if (it == inits.end()) {
        throw std::invalid_argument("intervals: point " + name +
                                    " is not an initializer of the model");
      }
      Decoded d = DecodeTensor(*it->second);
      t.intervals[name] = {d.shape, d.f, d.f};
    }
  }
  return t;
}

// ---------------------------------------------------------------------------
// CheckNan

NanCheckReport CheckNan(const onnx::ModelProto& model,
                        const IntervalTable& res) {
  const auto dtypes = DtypeMap(model);
  auto dtype_of = [&](const std::string& n) {
    auto it = dtypes.find(n);
    return it == dtypes.end() ? kFloat : it->second;
  };
  static const Shape kScalar;
  auto shape_of = [&](const std::string& n) -> const Shape* {
    const auto* iv = FindInterval(res, n);
    return iv ? &iv->shape : &kScalar;
  };
  NanCheckReport rep;
  for (const auto& node : model.graph().node()) {
    const std::string& op = node.op_type();
    std::vector<std::string> outs;
    for (const auto& o : node.output()) {
      if (!o.empty()) outs.push_back(o);
    }
    const std::string tensor = outs.empty() ? node.name() : outs[0];
    const bool standard = IsStandardDomain(node.domain());
    const bool checked =
        RuleOps().count(op) || InfSafe().count(op) || InfNan().count(op);
    if (!standard || !checked) {
      if (std::find(rep.unmodelled.begin(), rep.unmodelled.end(), op) ==
          rep.unmodelled.end()) {
        rep.unmodelled.push_back(op);
      }
    }
    if (!standard) continue;
    std::vector<std::string> operands;
    for (const auto& n : node.input()) {
      if (!n.empty()) operands.push_back(n);
    }
    bool bad = false;
    for (const auto& n : operands) {
      if (IsRanged(res, n) || FindInterval(res, n) == nullptr) bad = true;
    }
    if (bad) {
      rep.unanalysed.push_back(tensor);
      continue;
    }
    if (operands.empty() || outs.empty()) continue;
    std::optional<double> out_fmax = FloatMax(dtype_of(outs[0]));
    if (!out_fmax) {
      if (op != "QuantizeLinear") continue;
      out_fmax = HUGE_VAL;
    }
    Ctx c;
    c.node = &node;
    for (const auto& n : operands) {
      const auto* iv = FindInterval(res, n);
      c.ins.push_back(
          {&iv->shape, iv->lo.data(), iv->hi.data(), iv->lo.size()});
      c.in_shapes.push_back(&iv->shape);
    }
    c.out_shape = *shape_of(outs[0]);
    c.fmax = *out_fmax;
    c.in_dtype = dtype_of(operands[0]);
    for (int i = 0; i < node.input_size(); ++i) {
      if (!node.input(i).empty()) c.positions.push_back(i);
    }
    Hits hits;
    if (RuleOps().count(op)) {
      hits = ApplyRule(op, c);
    } else if (!InfSafe().count(op)) {
      hits = InfOperand(c);
    }
    bool found_inf = false;
    for (const auto& h : hits) {
      if (!h.count) continue;
      rep.hazards.push_back({tensor, op, h.kind, h.count, h.detail});
      found_inf = found_inf || h.kind == "inf";
    }
    bool inf_operand = false;
    for (const auto& x : c.ins) inf_operand = inf_operand || AnyOf(x, Inf);
    if (found_inf || inf_operand) continue;
    for (const auto& out : outs) {
      const auto* iv = FindInterval(res, out);
      if (iv == nullptr) continue;
      const auto omax = FloatMax(dtype_of(out));
      if (!omax) continue;
      int64_t over = 0;
      for (size_t k = 0; k < iv->lo.size(); ++k) {
        if (std::fabs(iv->lo[k]) > *omax || std::fabs(iv->hi[k]) > *omax)
          ++over;
      }
      if (over) {
        rep.hazards.push_back(
            {out, op, "inf", over, "may overflow past " + Fmt3g(*omax)});
      }
    }
  }
  return rep;
}

// ---------------------------------------------------------------------------
// CertifyNoOverflow

namespace {

// A minimal arbitrary-precision integer: Python ints for the window bounds
// (a field modulus can have hundreds of bits) and the floor/ceil of float64
// bounds, which can exceed 64 bits.
struct BigInt {
  bool neg = false;
  std::vector<uint32_t> mag;  // little-endian limbs, no leading zeros

  void Trim() {
    while (!mag.empty() && mag.back() == 0) mag.pop_back();
    if (mag.empty()) neg = false;
  }
  bool IsZero() const { return mag.empty(); }

  static BigInt FromU64(uint64_t v, bool negative = false) {
    BigInt b;
    b.mag = {static_cast<uint32_t>(v), static_cast<uint32_t>(v >> 32)};
    b.neg = negative;
    b.Trim();
    return b;
  }

  // An integer-valued finite double, exactly.
  static BigInt FromDouble(double d) {
    if (!std::isfinite(d)) {
      throw std::overflow_error("cannot convert float infinity to integer");
    }
    BigInt b;
    const bool negative = d < 0;
    d = std::fabs(d);
    if (d < 1) return b;
    int e;
    const double m = std::frexp(d, &e);  // d = m * 2^e, m in [0.5, 1)
    const uint64_t mant = static_cast<uint64_t>(std::ldexp(m, 53));
    // d = mant * 2^(e - 53)
    b = FromU64(mant);
    if (e >= 53) {
      b = b.Shl(e - 53);
    } else {
      b = b.Shr(53 - e);
    }
    b.neg = negative;
    b.Trim();
    return b;
  }

  static BigInt FromDecimal(const std::string& s) {
    BigInt b;
    size_t k = 0;
    bool negative = false;
    if (k < s.size() && (s[k] == '+' || s[k] == '-')) negative = s[k++] == '-';
    if (k == s.size()) throw std::invalid_argument("invalid integer: " + s);
    for (; k < s.size(); ++k) {
      if (s[k] < '0' || s[k] > '9') {
        throw std::invalid_argument("invalid integer: " + s);
      }
      uint64_t carry = static_cast<uint64_t>(s[k] - '0');
      for (auto& limb : b.mag) {
        const uint64_t v = static_cast<uint64_t>(limb) * 10 + carry;
        limb = static_cast<uint32_t>(v);
        carry = v >> 32;
      }
      if (carry) b.mag.push_back(static_cast<uint32_t>(carry));
    }
    b.neg = negative;
    b.Trim();
    return b;
  }

  BigInt Shl(int n) const {
    BigInt r;
    r.neg = neg;
    const int words = n / 32, bits = n % 32;
    r.mag.assign(words, 0);
    uint32_t carry = 0;
    for (uint32_t limb : mag) {
      r.mag.push_back(bits ? (limb << bits) | carry : limb);
      carry = bits ? limb >> (32 - bits) : 0;
    }
    if (carry) r.mag.push_back(carry);
    r.Trim();
    return r;
  }

  // Magnitude shift (truncates toward zero).
  BigInt Shr(int n) const {
    BigInt r;
    r.neg = neg;
    const size_t words = static_cast<size_t>(n / 32);
    const int bits = n % 32;
    if (words >= mag.size()) return BigInt();
    for (size_t k = words; k < mag.size(); ++k) {
      uint32_t v = mag[k] >> bits;
      if (bits && k + 1 < mag.size()) v |= mag[k + 1] << (32 - bits);
      r.mag.push_back(v);
    }
    r.Trim();
    return r;
  }

  static int CmpMag(const BigInt& a, const BigInt& b) {
    if (a.mag.size() != b.mag.size())
      return a.mag.size() < b.mag.size() ? -1 : 1;
    for (size_t k = a.mag.size(); k-- > 0;) {
      if (a.mag[k] != b.mag[k]) return a.mag[k] < b.mag[k] ? -1 : 1;
    }
    return 0;
  }

  static int Cmp(const BigInt& a, const BigInt& b) {
    if (a.neg != b.neg) return a.neg ? -1 : 1;
    const int m = CmpMag(a, b);
    return a.neg ? -m : m;
  }

  // Magnitude minus one (the magnitude must be non-zero).
  BigInt MagMinusOne() const {
    BigInt r = *this;
    r.neg = false;
    for (auto& limb : r.mag) {
      if (limb-- != 0) break;
    }
    r.Trim();
    return r;
  }

  int BitLength() const {
    if (mag.empty()) return 0;
    int n = static_cast<int>(mag.size() - 1) * 32;
    uint32_t top = mag.back();
    while (top) {
      ++n;
      top >>= 1;
    }
    return n;
  }

  bool IsOdd() const { return !mag.empty() && (mag[0] & 1); }

  std::string ToString() const {
    if (mag.empty()) return "0";
    std::vector<uint32_t> m = mag;
    std::string digits;
    while (!m.empty()) {
      uint64_t rem = 0;
      for (size_t k = m.size(); k-- > 0;) {
        const uint64_t cur = (rem << 32) | m[k];
        m[k] = static_cast<uint32_t>(cur / 10);
        rem = cur % 10;
      }
      digits.push_back(static_cast<char>('0' + rem));
      while (!m.empty() && m.back() == 0) m.pop_back();
    }
    if (neg) digits.push_back('-');
    return std::string(digits.rbegin(), digits.rend());
  }
};

struct Window {
  std::string name;
  BigInt lo, hi;
};

// _required_bits: smallest signed width holding [lo, hi].
int64_t RequiredBits(const BigInt& lo, const BigInt& hi) {
  auto need = [](const BigInt& v) {
    if (!v.neg) return v.BitLength() + 1;
    return v.MagMinusOne().BitLength() + 1;  // (-v - 1).bit_length() + 1
  };
  return std::max(need(lo), need(hi));
}

Window MakeWindow(std::optional<int64_t> bits,
                  std::optional<std::string> field_modulus) {
  if (bits.has_value() == field_modulus.has_value()) {
    throw std::invalid_argument("pass exactly one of bits or field_modulus");
  }
  if (bits) {
    if (*bits < 2 || *bits > 64) {
      throw std::invalid_argument("bits must be in [2, 64], got " +
                                  std::to_string(*bits));
    }
    const BigInt half = BigInt::FromU64(1).Shl(static_cast<int>(*bits - 1));
    BigInt lo = half;
    lo.neg = true;
    return {"int" + std::to_string(*bits), lo, half.MagMinusOne()};
  }
  const BigInt p = BigInt::FromDecimal(*field_modulus);
  if (p.neg || BigInt::Cmp(p, BigInt::FromU64(3)) < 0 || !p.IsOdd()) {
    throw std::invalid_argument(
        "field modulus must be odd and at least 3, got " + p.ToString());
  }
  const BigInt half = p.Shr(1);  // (p - 1) // 2 for odd p
  BigInt lo = half;
  lo.neg = !half.IsZero();
  return {"F_" + p.ToString(), lo, half};
}

// _NATIVE: the full range of each integer dtype a Cast can target.
std::optional<Window> NativeWindow(int64_t to) {
  auto w = [](const char* name, BigInt lo, BigInt hi) {
    return Window{name, std::move(lo), std::move(hi)};
  };
  switch (to) {
    case TensorProto::INT8:
      return w("INT8", BigInt::FromU64(128, true), BigInt::FromU64(127));
    case TensorProto::UINT8:
      return w("UINT8", BigInt(), BigInt::FromU64(255));
    case TensorProto::INT16:
      return w("INT16", BigInt::FromU64(32768, true), BigInt::FromU64(32767));
    case TensorProto::UINT16:
      return w("UINT16", BigInt(), BigInt::FromU64(65535));
    case TensorProto::INT32:
      return w("INT32", BigInt::FromU64(2147483648ULL, true),
               BigInt::FromU64(2147483647ULL));
    case TensorProto::UINT32:
      return w("UINT32", BigInt(), BigInt::FromU64(4294967295ULL));
    case TensorProto::INT64:
      return w("INT64", BigInt::FromU64(9223372036854775808ULL, true),
               BigInt::FromU64(9223372036854775807ULL));
    case TensorProto::UINT64:
      return w("UINT64", BigInt(), BigInt::FromU64(~0ULL));
    default:
      return std::nullopt;
  }
}

bool IsFloatType(int dt) {
  return dt == TensorProto::FLOAT || dt == TensorProto::FLOAT16 ||
         dt == TensorProto::DOUBLE || dt == TensorProto::BFLOAT16;
}

bool IsIntegerOp(const std::string& op) {
  return op == "MatMulInteger" || op == "ConvInteger" ||
         op == "QLinearMatMul" || op == "QLinearConv";
}

bool IsAccumulator(const std::string& op) {
  return op == "MatMul" || op == "Gemm" || op == "Conv" || IsIntegerOp(op);
}

bool IsConvLike(const std::string& op) {
  return op == "Conv" || op == "ConvInteger" || op == "QLinearConv";
}

struct Operands {
  int x, zx, w, zw, b;  // -1: none
};

Operands OperandsOf(const std::string& op) {
  if (op == "MatMul") return {0, -1, 1, -1, -1};
  if (op == "Gemm" || op == "Conv") return {0, -1, 1, -1, 2};
  if (op == "MatMulInteger" || op == "ConvInteger") return {0, 2, 1, 3, -1};
  if (op == "QLinearMatMul") return {0, 2, 3, 5, -1};
  return {0, 2, 3, 5, 8};  // QLinearConv
}

// overflow_certificate._Skip
struct Skip : std::runtime_error {
  using std::runtime_error::runtime_error;
};

const std::string& InputAt(const onnx::NodeProto& node, int k) {
  if (k >= node.input_size())
    throw std::out_of_range("list index out of range");
  return node.input(k);
}

const std::string& OutputAt(const onnx::NodeProto& node, int k) {
  if (k >= node.output_size())
    throw std::out_of_range("list index out of range");
  return node.output(k);
}

// The elem types onnx.shape_inference.infer_shapes reports, plus every
// initializer's own dtype (interval._elem_types).
std::unordered_map<std::string, int> ElemTypes(const onnx::ModelProto& model) {
  onnx::ModelProto inferred = model;
  try {
    onnx::shape_inference::InferShapes(inferred);
  } catch (...) {
    inferred = model;
  }
  std::unordered_map<std::string, int> types;
  const auto& g = inferred.graph();
  auto add = [&](const onnx::ValueInfoProto& vi) {
    const int et = vi.type().tensor_type().elem_type();
    if (et) types[vi.name()] = et;
  };
  for (const auto& vi : g.input()) add(vi);
  for (const auto& vi : g.value_info()) add(vi);
  for (const auto& vi : g.output()) add(vi);
  for (const auto& t : model.graph().initializer())
    types[t.name()] = t.data_type();
  return types;
}

// numpy's pairwise float64 summation of a contiguous run (what add.reduce
// uses when the reduced axis is the innermost one).
double PairwiseSum(const double* a, int64_t n, int64_t stride) {
  if (n < 8) {
    double r = 0.;
    for (int64_t i = 0; i < n; ++i) r += a[i * stride];
    return r;
  }
  if (n <= 128) {
    double r[8];
    for (int j = 0; j < 8; ++j) r[j] = a[j * stride];
    int64_t i = 8;
    for (; i < n - (n % 8); i += 8) {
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

// A.sum(axis=axis).max(initial=0.0) for a C-contiguous float64 array, with
// numpy's summation order: pairwise when nothing but size-1 axes follow the
// reduced axis (it is then the innermost loop), sequential otherwise.
double MaxOfAxisSums(const std::vector<double>& a, const Shape& shape,
                     size_t axis) {
  int64_t outer = 1, inner = 1;
  for (size_t k = 0; k < axis; ++k) outer *= shape[k];
  for (size_t k = axis + 1; k < shape.size(); ++k) inner *= shape[k];
  const int64_t n = shape[axis];
  double best = 0.0;
  bool nan = false;
  auto take = [&](double s) {
    if (nan) return;
    if (std::isnan(s)) {
      best = s;
      nan = true;
    } else if (s > best) {
      best = s;
    }
  };
  for (int64_t o = 0; o < outer; ++o) {
    const double* base = a.data() + o * n * inner;
    for (int64_t i = 0; i < inner; ++i) {
      double s;
      if (inner == 1) {
        s = PairwiseSum(base, n, 1);
      } else {
        s = 0.0;
        for (int64_t k = 0; k < n; ++k) s += base[k * inner + i];
      }
      take(s);
    }
  }
  return best;
}

class OverflowChecker {
 public:
  OverflowChecker(const onnx::ModelProto& model, const IntervalTable& res)
      : res_(res), consts_(InitializerMap(model.graph())) {}

  std::pair<double, double> Hull(const std::string& name) const {
    auto r = res_.ranged.find(name);
    if (r != res_.ranged.end()) return r->second;
    const auto* iv = FindInterval(res_, name);
    if (iv == nullptr) throw Skip("no interval for " + name);
    if (iv->lo.empty()) return {0.0, 0.0};
    // float(np.min(lo)), float(np.max(hi)): NaN propagates.
    double lo = iv->lo[0], hi = iv->hi[0];
    for (double v : iv->lo) {
      if (std::isnan(v) || std::isnan(lo)) {
        lo = std::numeric_limits<double>::quiet_NaN();
      } else if (v < lo) {
        lo = v;
      }
    }
    for (double v : iv->hi) {
      if (std::isnan(v) || std::isnan(hi)) {
        hi = std::numeric_limits<double>::quiet_NaN();
      } else if (v > hi) {
        hi = v;
      }
    }
    return {lo, hi};
  }

  std::pair<double, double> Bounded(const std::string& name) const {
    const auto h = Hull(name);
    if (!(std::isfinite(h.first) && std::isfinite(h.second))) {
      throw Skip("unbounded " + name);
    }
    return h;
  }

  const Shape& ShapeOf(const std::string& name) const {
    const auto* iv = FindInterval(res_, name);
    if (IsRanged(res_, name) || iv == nullptr) {
      throw Skip("dynamic or unknown shape of " + name);
    }
    return iv->shape;
  }

  double ZeroPoint(const onnx::NodeProto& node, int idx) const {
    if (idx < 0 || idx >= node.input_size() || node.input(idx).empty())
      return 0.0;
    const std::string& name = node.input(idx);
    auto it = consts_.find(name);
    if (it == consts_.end())
      throw Skip("zero point " + name + " is not constant");
    const Decoded z = DecodeTensor(*it->second);
    bool any = false;
    for (double v : z.f) any = any || v != 0;  // NaN counts as non-zero
    if (!any) return 0.0;
    if (z.f.size() != 1) throw Skip("per-channel zero point " + name);
    return z.f[0];
  }

  static double CenteredMag(std::pair<double, double> b, double zp) {
    return PyMax(std::fabs(b.first - zp), std::fabs(b.second - zp));
  }

  double AccumulatorBound(const onnx::NodeProto& node) const {
    const std::string& op = node.op_type();
    const Operands ix = OperandsOf(op);
    const bool is_gemm = op == "Gemm";
    const double alpha = is_gemm ? std::fabs(AttrNum(node, "alpha", 1.0)) : 1.0;
    const double zx = ZeroPoint(node, ix.zx);
    const double zw = ZeroPoint(node, ix.zw);
    const double mx = CenteredMag(Bounded(InputAt(node, ix.x)), zx);
    const std::string& wname = InputAt(node, ix.w);
    double acc;
    auto wit = consts_.find(wname);
    if (wit != consts_.end()) {
      Decoded W = DecodeTensor(*wit->second);
      std::vector<double> A(W.f.size());
      for (size_t k = 0; k < A.size(); ++k) A[k] = std::fabs(W.f[k] - zw);
      const Shape& s = W.shape;
      double sum;
      if (is_gemm) {
        if (AttrNum(node, "transB", 0) != 0) {
          // W.T.sum(axis=0): sums over W's last axis, contiguous -> pairwise.
          if (s.empty()) throw std::invalid_argument("axis 0 is out of bounds");
          sum = MaxOfAxisSums(A, s, s.size() - 1);
        } else {
          if (s.empty()) throw std::invalid_argument("axis 0 is out of bounds");
          sum = MaxOfAxisSums(A, s, 0);
        }
      } else if (IsConvLike(op)) {
        if (s.empty()) throw std::out_of_range("tuple index out of range");
        const int64_t rows = s[0];
        const int64_t cols = rows ? static_cast<int64_t>(A.size()) / rows : 0;
        sum = MaxOfAxisSums(A, {rows, cols}, 1);
      } else if (s.size() == 1) {
        sum = PairwiseSum(A.data(), static_cast<int64_t>(A.size()), 1);
      } else {
        if (s.size() < 2)
          throw std::invalid_argument("axis -2 is out of bounds");
        sum = MaxOfAxisSums(A, s, s.size() - 2);
      }
      acc = alpha * sum * mx;
    } else {
      const double mw = CenteredMag(Bounded(wname), zw);
      int64_t depth;
      if (IsConvLike(op)) {
        depth = ProdFrom(ShapeOf(wname), 1);
      } else if (is_gemm) {
        const Shape& a = ShapeOf(InputAt(node, ix.x));
        depth = AttrNum(node, "transA", 0) != 0 ? Dim(a, 0) : Dim(a, 1);
      } else {
        depth = Dim(ShapeOf(InputAt(node, ix.x)), -1);
      }
      acc = alpha * static_cast<double>(depth) * mx * mw;
    }
    if (ix.b >= 0 && ix.b < node.input_size() && !node.input(ix.b).empty()) {
      const auto b = Bounded(node.input(ix.b));
      const double beta = is_gemm ? std::fabs(AttrNum(node, "beta", 1.0)) : 1.0;
      acc += beta * PyMax(std::fabs(b.first), std::fabs(b.second));
    }
    return acc;
  }

 private:
  const IntervalTable& res_;
  std::unordered_map<std::string, const TensorProto*> consts_;
};

OverflowCheckFinding MakeFinding(const std::string& node,
                                 const std::string& tensor,
                                 const std::string& kind, double lo, double hi,
                                 const Window& w) {
  const BigInt ilo = BigInt::FromDouble(std::floor(lo));
  const BigInt ihi = BigInt::FromDouble(std::ceil(hi));
  return {node,
          tensor,
          kind,
          ilo.ToString(),
          ihi.ToString(),
          RequiredBits(ilo, ihi),
          BigInt::Cmp(w.lo, ilo) <= 0 && BigInt::Cmp(ihi, w.hi) <= 0};
}

}  // namespace

OverflowCheckReport CertifyNoOverflow(
    const onnx::ModelProto& model, const IntervalTable& res,
    std::optional<int64_t> bits, std::optional<std::string> field_modulus) {
  const Window window = MakeWindow(bits, field_modulus);
  const bool field = field_modulus.has_value();
  const auto elem = ElemTypes(model);
  OverflowChecker chk(model, res);
  OverflowCheckReport report;
  report.window = window.name;
  auto unanalysed = [&](const std::string& node, const std::string& reason) {
    const std::string entry = node + ": " + reason;
    if (std::find(report.unanalysed.begin(), report.unanalysed.end(), entry) ==
        report.unanalysed.end()) {
      report.unanalysed.push_back(entry);
    }
  };
  auto in_scope = [&](const std::string& name) {
    if (field) return true;
    auto it = elem.find(name);
    return it == elem.end() || !IsFloatType(it->second);
  };
  const auto& nodes = model.graph().node();
  for (int k = 0; k < nodes.size(); ++k) {
    const auto& node = nodes[k];
    const std::string& op = node.op_type();
    const std::string name =
        node.name().empty() ? op + "_" + std::to_string(k) : node.name();
    bool covered = op == "MatMulInteger" || op == "ConvInteger";
    if (op == "Cast" && !InputAt(node, 0).empty()) {
      const int64_t to = static_cast<int64_t>(AttrNum(node, "to", 0));
      const auto native = NativeWindow(to);
      if (native) {
        covered = true;
        const std::string& src = node.input(0);
        try {
          const auto b = chk.Bounded(src);
          report.findings.push_back(
              MakeFinding(name, src, "cast", b.first, b.second, *native));
          if (in_scope(OutputAt(node, 0))) {
            report.findings.push_back(MakeFinding(
                name, node.output(0), "tensor", b.first, b.second, window));
          }
        } catch (const Skip& e) {
          unanalysed(name, e.what());
        }
      }
    }
    if (IsAccumulator(op) && !OutputAt(node, 0).empty()) {
      if (IsIntegerOp(op) || in_scope(node.output(0))) {
        try {
          const double acc = chk.AccumulatorBound(node);
          report.findings.push_back(MakeFinding(
              name, node.output(0), "accumulator", -acc, acc, window));
        } catch (const Skip& e) {
          unanalysed(name, e.what());
        }
      }
    }
    if (covered) continue;
    for (const auto& o : node.output()) {
      if (o.empty() || !in_scope(o)) continue;
      try {
        const auto b = chk.Bounded(o);
        report.findings.push_back(
            MakeFinding(name, o, "tensor", b.first, b.second, window));
      } catch (const Skip& e) {
        unanalysed(name, e.what());
      }
    }
  }
  return report;
}

// ---------------------------------------------------------------------------
// PlanConstantFoldCheck

namespace {

const std::unordered_set<std::string>& NonConstantOps() {
  static const auto* s =
      new std::unordered_set<std::string>{"If",
                                          "Loop",
                                          "Scan",
                                          "RandomUniform",
                                          "RandomNormal",
                                          "RandomUniformLike",
                                          "RandomNormalLike",
                                          "Multinomial",
                                          "Bernoulli"};
  return *s;
}

class FoldPlanner {
 public:
  explicit FoldPlanner(const onnx::ModelProto& model) : model_(model) {
    values_ = InitializerMap(model.graph());
    const auto& nodes = model.graph().node();
    for (int i = 0; i < nodes.size(); ++i) {
      for (const auto& o : nodes[i].output()) {
        if (!o.empty()) producer_[o] = i;
      }
    }
  }

  bool IsValue(const std::string& t) const { return values_.count(t) != 0; }
  const TensorProto& Value(const std::string& t) const {
    return *values_.at(t);
  }
  int Producer(const std::string& t) const { return producer_.at(t); }

  // _Checker._constant_nodes: nodes computing `target` from initializers,
  // pinned inputs and constants, in evaluation order; nullopt when it
  // depends on anything else.
  std::optional<std::vector<int>> ConstantNodes(
      const std::string& target) const {
    std::vector<int> order;
    std::unordered_set<int> emitted;
    std::vector<std::pair<std::string, bool>> stack = {{target, false}};
    const auto& nodes = model_.graph().node();
    while (!stack.empty()) {
      auto [tensor, expanded] = stack.back();
      stack.pop_back();
      if (tensor.empty() || IsValue(tensor)) continue;
      auto it = producer_.find(tensor);
      if (it == producer_.end() ||
          NonConstantOps().count(nodes[it->second].op_type())) {
        return std::nullopt;
      }
      const int idx = it->second;
      if (emitted.count(idx)) continue;
      if (expanded) {
        emitted.insert(idx);
        order.push_back(idx);
        continue;
      }
      stack.emplace_back(tensor, true);
      for (const auto& i : nodes[idx].input()) stack.emplace_back(i, false);
    }
    return order;
  }

 private:
  const onnx::ModelProto& model_;
  std::unordered_map<std::string, const TensorProto*> values_;
  std::unordered_map<std::string, int> producer_;
};

bool ValueEq(const Decoded& a, size_t i, const Decoded& b, size_t j) {
  if (a.is_int && b.is_int) {
    if (a.is_unsigned == b.is_unsigned) {
      return a.is_unsigned ? a.u[i] == b.u[j] : a.i[i] == b.i[j];
    }
    const Decoded& s = a.is_unsigned ? b : a;  // the signed one
    const size_t si = a.is_unsigned ? j : i;
    const uint64_t uv = a.is_unsigned ? a.u[i] : b.u[j];
    return s.i[si] >= 0 && static_cast<uint64_t>(s.i[si]) == uv;
  }
  const double x = a.f[i], y = b.f[j];
  return x == y || (std::isnan(x) && std::isnan(y));
}

// _compare(..., exact=True)
void ExactCompare(const TensorProto& sim_t, const TensorProto& ref_t,
                  FoldCheckEntry& e) {
  const Decoded sim = DecodeTensor(sim_t);
  const Decoded ref = DecodeTensor(ref_t);
  if (sim.shape != ref.shape) {
    e.max_abs = e.max_rel = HUGE_VAL;
    e.ok = false;
    return;
  }
  bool same = true;
  double max_abs = 0.0;
  bool nan = false;
  for (size_t k = 0; k < sim.f.size(); ++k) {
    same = same && ValueEq(sim, k, ref, k);
    const double d = std::fabs(sim.f[k] - ref.f[k]);
    if (nan) continue;
    if (std::isnan(d)) {
      max_abs = d;
      nan = true;
    } else if (d > max_abs) {
      max_abs = d;
    }
  }
  e.max_abs = max_abs;
  e.max_rel = same ? 0.0 : HUGE_VAL;
  e.ok = same;
}

}  // namespace

std::vector<FoldCheckEntry> PlanConstantFoldCheck(
    const onnx::ModelProto& original, const onnx::ModelProto& simplified) {
  FoldPlanner plan(original);
  const auto& nodes = original.graph().node();
  std::vector<FoldCheckEntry> out;
  for (const auto& init : simplified.graph().initializer()) {
    FoldCheckEntry e;
    e.tensor = init.name();
    const std::string& name = init.name();
    if (plan.IsValue(name)) {
      const TensorProto& ref = plan.Value(name);
      if (!Decodable(init.data_type()) || !Decodable(ref.data_type()) ||
          init.data_location() == TensorProto::EXTERNAL ||
          ref.data_location() == TensorProto::EXTERNAL) {
        e.status = "compare";
      } else {
        try {
          ExactCompare(init, ref, e);
          e.status = "finding";
        } catch (const std::exception&) {
          e.status = "unanalysed";  // an undecodable tensor: stay sound
        }
      }
      out.push_back(std::move(e));
      continue;
    }
    auto cn = plan.ConstantNodes(name);
    if (!cn) {
      e.status = "unanalysed";
      out.push_back(std::move(e));
      continue;
    }
    e.status = "evaluate";
    e.nodes = std::move(*cn);
    const auto& producer = nodes[plan.Producer(name)];
    const std::string& op = producer.op_type();
    if (op == "MatMul" || op == "Gemm") {
      bool ok = true;
      std::vector<std::string> operands;
      if (producer.input_size() < 2) {
        ok = false;  // node.input[1] would raise: the Python side reports it
      }
      if (ok && op == "Gemm") {
        try {
          if (AttrNum(producer, "alpha", 1.0) != 1.0 ||
              AttrNum(producer, "beta", 1.0) != 1.0 ||
              AttrNum(producer, "transA", 0) != 0 ||
              AttrNum(producer, "transB", 0) != 0) {
            ok = false;
          }
        } catch (const std::exception&) {
          ok = false;
        }
      }
      if (ok) {
        operands = {producer.input(0), producer.input(1)};
        if (op == "Gemm" && producer.input_size() > 2 &&
            !producer.input(2).empty()) {
          operands.push_back(producer.input(2));
        }
        e.freivalds = true;
        e.operands = operands;
        for (const auto& t : operands) {
          if (plan.IsValue(t)) {
            e.operand_nodes.emplace_back(std::vector<int>{});
          } else {
            e.operand_nodes.push_back(plan.ConstantNodes(t));
          }
        }
      }
    }
    out.push_back(std::move(e));
  }
  return out;
}

// ---------------------------------------------------------------------------
// Registration

namespace {

json::Value StrList(const std::vector<std::string>& v) {
  std::vector<json::Value> items;
  for (const auto& s : v) items.push_back(json::Value::String(s));
  return json::Value::Array(std::move(items));
}

json::Value IntList(const std::vector<int>& v) {
  std::vector<json::Value> items;
  for (int x : v) items.push_back(json::Value::Int(x));
  return json::Value::Array(std::move(items));
}

// Non-finite floats as the strings "inf", "-inf", "nan" (JSON has none).
json::Value Float(double d) {
  if (std::isnan(d)) return json::Value::String("nan");
  if (std::isinf(d)) return json::Value::String(d > 0 ? "inf" : "-inf");
  return json::Value::Double(d);
}

}  // namespace

void RegisterAnalysisChecksPasses() {
  const char* kIntervalsDoc =
      " The second model carries the value bounds (onnxsim.interval.propagate"
      "'s result): DOUBLE initializers \"lo:<tensor>\" / \"hi:<tensor>\" "
      "(element-wise), \"ranged:<tensor>\" ([lo, hi] hull of a tensor with a "
      "data-dependent shape) and an optional STRING \"points\" naming "
      "initializers of the model whose bounds are their own values.";
  {
    PassInfo p;
    p.name = "check_nan";
    p.category = "analysis";
    p.description =
        std::string(
            "Static NaN / Inf hazard detection on value intervals: a node is a "
            "hazard when its operand intervals admit an input for which it "
            "yields NaN (kind \"nan\") or an infinity (\"inf\"), or a float "
            "output may overflow its dtype. info: {hazards: [{tensor, "
            "op_type, kind, count, detail}], unmodelled: [op types whose NaN "
            "behaviour is assumed], unanalysed: [outputs of nodes with an "
            "unbounded operand]}. Port of onnxsim/nan_check.py check_nan.") +
        kIntervalsDoc;
    p.model_inputs = {"model", "intervals"};
    p.returns_model = false;
    p.run = [](const PassArgs& a) {
      const IntervalTable t = ReadIntervalTable(a.model(1), a.model(0));
      const NanCheckReport r = CheckNan(a.model(0), t);
      PassResult out;
      std::vector<json::Value> hz;
      for (const auto& h : r.hazards) {
        hz.push_back(json::Value::Object({
            {"tensor", json::Value::String(h.tensor)},
            {"op_type", json::Value::String(h.op_type)},
            {"kind", json::Value::String(h.kind)},
            {"count", json::Value::Int(h.count)},
            {"detail", json::Value::String(h.detail)},
        }));
      }
      auto& o = out.info.MutableObject();
      o["hazards"] = json::Value::Array(std::move(hz));
      o["unmodelled"] = StrList(r.unmodelled);
      o["unanalysed"] = StrList(r.unanalysed);
      return out;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "certify_no_overflow";
    p.category = "analysis";
    p.description =
        std::string(
            "Overflow / wraparound certificate for integer and fixed-point "
            "graphs: checks every integer tensor (every tensor, for a field), "
            "every MatMul/Gemm/Conv/MatMulInteger/ConvInteger/QLinearMatMul/"
            "QLinearConv accumulator (worst partial sum) and the input of "
            "every Cast to an integer type against a signed `bits`-bit word "
            "or the centred window of an odd `field_modulus` (exactly one). "
            "info: {window, findings: [{node, tensor, kind, lo, hi, "
            "required_bits, fits}] (lo/hi exact integers), unanalysed: "
            "[\"<node>: <reason>\"]}. Port of onnxsim/overflow_certificate.py "
            "certify_no_overflow.") +
        kIntervalsDoc;
    p.model_inputs = {"model", "intervals"};
    p.returns_model = false;
    p.options = {
        Opt("bits", PassOptionType::kInt, "null", "signed word width, 2..64"),
        Opt("field_modulus", PassOptionType::kString, "null",
            "odd field modulus >= 3, as decimal text"),
    };
    p.run = [](const PassArgs& a) {
      const IntervalTable t = ReadIntervalTable(a.model(1), a.model(0));
      const OverflowCheckReport r =
          CertifyNoOverflow(a.model(0), t, a.GetOptionalInt("bits"),
                            a.GetOptionalString("field_modulus"));
      PassResult out;
      std::vector<json::Value> fs;
      for (const auto& f : r.findings) {
        fs.push_back(json::Value::Object({
            {"node", json::Value::String(f.node)},
            {"tensor", json::Value::String(f.tensor)},
            {"kind", json::Value::String(f.kind)},
            {"lo", json::Value::NumberText(f.lo)},
            {"hi", json::Value::NumberText(f.hi)},
            {"required_bits", json::Value::Int(f.required_bits)},
            {"fits", json::Value::Bool(f.fits)},
        }));
      }
      auto& o = out.info.MutableObject();
      o["window"] = json::Value::String(r.window);
      o["findings"] = json::Value::Array(std::move(fs));
      o["unanalysed"] = StrList(r.unanalysed);
      return out;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "check_constant_fold";
    p.category = "analysis";
    p.description =
        "Graph half of the independent constant-folding check: matches each "
        "initializer of `simplified` to what `original` computes for it. "
        "info: {tensors: [{tensor, status, ...}]} in initializer order, "
        "status one of \"finding\" (compared exactly with the original "
        "initializer / pinned input of that name: max_abs, max_rel, ok; "
        "non-finite floats as \"inf\"/\"nan\" strings), \"compare\" (same, "
        "dtype not decoded here), \"unanalysed\" (computed from a "
        "non-constant input or a non-deterministic / control-flow op), or "
        "\"evaluate\" (nodes: indices of the original's nodes computing it "
        "from constants, in order; for a MatMul / plain Gemm producer also "
        "freivalds: {operands, operand_nodes}). Pinned inputs go in as "
        "initializers of `original`. The float64 re-evaluation and the "
        "Freivalds check need a reference evaluator and are done by "
        "onnxsim/exact_fold_check.py check_constant_fold.";
    p.model_inputs = {"original", "simplified"};
    p.returns_model = false;
    p.run = [](const PassArgs& a) {
      const auto entries = PlanConstantFoldCheck(a.model(0), a.model(1));
      PassResult out;
      std::vector<json::Value> ts;
      for (const auto& e : entries) {
        std::map<std::string, json::Value> m = {
            {"tensor", json::Value::String(e.tensor)},
            {"status", json::Value::String(e.status)},
        };
        if (e.status == "finding") {
          m["max_abs"] = Float(e.max_abs);
          m["max_rel"] = Float(e.max_rel);
          m["ok"] = json::Value::Bool(e.ok);
        } else if (e.status == "evaluate") {
          m["nodes"] = IntList(e.nodes);
          if (e.freivalds) {
            std::vector<json::Value> on;
            for (const auto& n : e.operand_nodes) {
              on.push_back(n ? IntList(*n) : json::Value::Null());
            }
            m["freivalds"] = json::Value::Object({
                {"operands", StrList(e.operands)},
                {"operand_nodes", json::Value::Array(std::move(on))},
            });
          }
        }
        ts.push_back(json::Value::Object(std::move(m)));
      }
      out.info.MutableObject()["tensors"] = json::Value::Array(std::move(ts));
      return out;
    };
    RegisterPass(std::move(p));
  }
}

}  // namespace onnxsim
