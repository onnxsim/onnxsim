// SPDX-License-Identifier: Apache-2.0
//
// See ported_full_qdq.h. Comments here note where the C++ mirrors a specific
// detail of the Python original (onnxsim/full_qdq.py) that byte-for-byte
// output parity depends on: which intermediate values numpy computes in
// float32, float64 or float16 (NEP 50 promotion: a Python scalar takes the
// array's dtype, a 0-d array does not), round-half-to-even, numpy's pairwise
// summation, Python's min()/max() argument-order semantics, and the order
// nodes and initializers are emitted in.

#include "ported_full_qdq.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "json_lite.h"
#include "onnx/shape_inference/implementation.h"
#include "pass_registry.h"
#include "raw_data_le.h"

// numpy never fuses a multiply and an add: keep the compiler from contracting
// `a * b - c` into an FMA (the default on targets that have one), which would
// change the float32 results the parity of the weight scales depends on.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace onnxsim {

namespace {

// ---------------------------------------------------------------------------
// Tables (full_qdq.py's module constants)

const std::unordered_set<std::string> kSharedQParamOps = {
    "Reshape",      "Transpose", "Flatten",    "Squeeze",
    "Unsqueeze",    "MaxPool",   "Slice",      "Split",
    "Expand",       "Tile",      "Gather",     "DepthToSpace",
    "SpaceToDepth", "Identity",  "GridSample", "Resize"};

const std::unordered_map<std::string, std::vector<int>>& DataInputSlots() {
  static const std::unordered_map<std::string, std::vector<int>> kMap = {
      {"Reshape", {0}},    {"Expand", {0}},    {"Tile", {0}},
      {"Slice", {0}},      {"Split", {0}},     {"Squeeze", {0}},
      {"Unsqueeze", {0}},  {"Gather", {0}},    {"Resize", {0}},
      {"Pad", {0, 2}},     {"Clip", {0}},      {"TopK", {0}},
      {"ReduceMean", {0}}, {"ReduceSum", {0}}, {"ReduceMax", {0}},
  };
  return kMap;
}

const std::unordered_set<std::string> kNeverQuantized = {
    "QuantizeLinear", "DequantizeLinear",
    "Shape",          "Size",
    "Constant",       "ConstantOfShape",
    "Range",          "NonZero",
    "Cast",           "If",
    "Loop",           "Scan",
    "ArgMax",         "ArgMin"};

const std::unordered_set<std::string> kWeightAxisOps = {"Conv", "ConvTranspose",
                                                        "Gemm", "MatMul"};
const std::unordered_set<std::string> kEltwiseOps = {"Add", "Sub", "Mul",
                                                     "Div", "Min", "Max"};
const std::unordered_set<std::string> kBiasOps = {"Conv", "ConvTranspose",
                                                  "Gemm"};

struct DType {
  int32_t elem;
  int64_t qmin;
  int64_t qmax;
};

const DType* LookupDType(const std::string& name) {
  static const std::map<std::string, DType> kMap = {
      {"uint8", {onnx::TensorProto::UINT8, 0, 255}},
      {"uint16", {onnx::TensorProto::UINT16, 0, 65535}},
      {"int8", {onnx::TensorProto::INT8, -128, 127}},
      {"int16", {onnx::TensorProto::INT16, -32768, 32767}},
  };
  auto it = kMap.find(name);
  return it == kMap.end() ? nullptr : &it->second;
}

const DType& DTypeOf(const std::string& name) {
  const DType* d = LookupDType(name);
  if (d == nullptr) throw std::invalid_argument("unsupported dtype " + name);
  return *d;
}

// _REDUCED_RANGES
std::pair<int64_t, int64_t> ReducedRange(const std::string& dt) {
  if (dt == "int8") return {-64, 64};
  if (dt == "uint8") return {0, 127};
  if (dt == "int16") return {-16384, 16384};
  return {0, 32767};  // uint16
}

bool IsWide(const std::string& dt) { return dt == "uint16" || dt == "int16"; }

const char* kCopDomain = "com.amd.quark";  // quark_fakequant_graph.COP_DOMAIN

// ---------------------------------------------------------------------------
// numpy / Python numerics

constexpr double kTinyF32 = 1.1754943508222875e-38;  // np.finfo(f32).tiny
constexpr double kTinyF16 = 6.103515625e-05;         // np.finfo(f16).tiny

inline float RoundEvenF(float v) { return std::nearbyintf(v); }
inline double RoundEven(double v) { return std::nearbyint(v); }

// Python's min(a, b) / max(a, b): the first argument unless the second
// compares strictly smaller / larger.
inline double PyMin(double a, double b) { return b < a ? b : a; }
inline double PyMax(double a, double b) { return b > a ? b : a; }

// np.minimum / np.maximum (NaN-propagating).
template <typename T>
T NpMinimum(T a, T b) {
  if (std::isnan(a) || std::isnan(b))
    return std::numeric_limits<T>::quiet_NaN();
  return a < b ? a : b;
}
template <typename T>
T NpMaximum(T a, T b) {
  if (std::isnan(a) || std::isnan(b))
    return std::numeric_limits<T>::quiet_NaN();
  return a > b ? a : b;
}

// np.clip(v, lo, hi) (NaN stays NaN).
inline float ClipF(float v, float lo, float hi) {
  if (std::isnan(v)) return v;
  return v < lo ? lo : (v > hi ? hi : v);
}

// IEEE binary16 <-> float, as numpy's npy_half_to_float / npy_double_to_half
// (round to nearest, ties to even, from the exact value).
float HalfToFloat(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu;
  const uint32_t man = h & 0x3ffu;
  if (exp == 0) {
    const float f = std::ldexp(static_cast<float>(man), -24);
    return sign ? -f : f;
  }
  uint32_t bits;
  if (exp == 31) {
    bits = sign | 0x7f800000u | (man << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (man << 13);
  }
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

uint16_t DoubleToHalf(double d) {
  const uint16_t sign = std::signbit(d) ? 0x8000u : 0u;
  if (std::isnan(d)) return static_cast<uint16_t>(sign | 0x7e00u);
  const double a = std::fabs(d);
  if (a >= 65520.0) return static_cast<uint16_t>(sign | 0x7c00u);
  if (a < kTinyF16) {
    const double m = std::nearbyint(a * 16777216.0);  // units of 2^-24
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(m));
  }
  int e = 0;
  std::frexp(a, &e);
  int ex = e - 1;
  double m = std::nearbyint(std::ldexp(a, 10 - ex));
  if (m >= 2048.0) {
    m = 1024.0;
    ++ex;
  }
  if (ex > 15) return static_cast<uint16_t>(sign | 0x7c00u);
  return static_cast<uint16_t>(sign | ((ex + 15) << 10) |
                               (static_cast<uint16_t>(m) - 1024u));
}

// np.float16(x) as a float value.
inline float F16(double x) { return HalfToFloat(DoubleToHalf(x)); }

// numpy's pairwise summation (np.add.reduce of contiguous float32 data in
// float32). Copied from ported_quark_equalization.cpp (file-local there).
float PairwiseSum(const float* a, size_t n) {
  if (n < 8) {
    float res = 0;
    for (size_t i = 0; i < n; ++i) res += a[i];
    return res;
  }
  if (n <= 128) {
    float r[8];
    for (size_t j = 0; j < 8; ++j) r[j] = a[j];
    size_t i = 8;
    for (; i < n - (n % 8); i += 8) {
      for (size_t j = 0; j < 8; ++j) r[j] += a[i + j];
    }
    float res =
        ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) res += a[i];
    return res;
  }
  size_t n2 = n / 2;
  n2 -= n2 % 8;
  return PairwiseSum(a, n2) + PairwiseSum(a + n2, n - n2);
}

// ndarray.min() / .max() of float32 data (NaN-propagating).
float NpMin(const std::vector<float>& v) {
  float r = v.at(0);
  for (float x : v) r = NpMinimum(r, x);
  return r;
}
float NpMax(const std::vector<float>& v) {
  float r = v.at(0);
  for (float x : v) r = NpMaximum(r, x);
  return r;
}
float NpAbsMax(const std::vector<float>& v) {
  float r = std::fabs(v.at(0));
  for (float x : v) r = NpMaximum(r, std::fabs(x));
  return r;
}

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

std::string PyListRepr(const std::vector<std::string>& v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) s += ", ";
    s += PyRepr(v[i]);
  }
  return s + "]";
}

// Python repr() of a float (shortest round-trip form).
std::string PyFloatRepr(double v) {
  if (std::isnan(v)) return "nan";
  if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
  char buf[64];
  for (int p = 1; p <= 17; ++p) {
    std::snprintf(buf, sizeof(buf), "%.*g", p, v);
    if (std::strtod(buf, nullptr) == v) break;
  }
  std::string s = buf;
  if (s.find_first_of(".en") == std::string::npos) s += ".0";
  return s;
}

// ---------------------------------------------------------------------------
// Quantization parameter formulas

// _pof2: the smallest power of two >= scale (with a 1e-9 slack in log2).
double Pof2(double scale) {
  return scale > 0 ? std::pow(2.0, std::ceil(std::log2(scale) - 1e-9)) : scale;
}

// int(np.rint(-np.log2(min(max(scale, 2^-127), 2^127))))
int64_t Pof2Position(double scale) {
  const double s =
      PyMin(PyMax(scale, std::ldexp(1.0, -127)), std::ldexp(1.0, 127));
  return static_cast<int64_t>(RoundEven(-std::log2(s)));
}

struct QP {
  double scale;
  int64_t zp;
  bool operator==(const QP& o) const { return scale == o.scale && zp == o.zp; }
  bool operator!=(const QP& o) const { return !(*this == o); }
};

// _quark_pof2_params
QP QuarkPof2Params(double lo, double hi, int64_t qmin, int64_t qmax,
                   bool symmetric) {
  if (symmetric) {
    if (qmin == -128 && qmax == 127) {
      qmin = -127;
    } else if (qmin == -32768 && qmax == 32767) {
      qmin = -32767;
    }
  }
  float rmin = static_cast<float>(PyMin(lo, 0.0));
  float rmax = static_cast<float>(PyMax(hi, 0.0));
  if (symmetric) {
    const float absmax = NpMaximum(std::fabs(rmin), std::fabs(rmax));
    rmin = -absmax;
    rmax = absmax;
  }
  const double scale =
      static_cast<double>(rmax - rmin) / static_cast<double>(qmax - qmin);
  float scale32;
  int64_t zp;
  if (scale < kTinyF32) {
    scale32 = 1.0f;
    zp = 0;
  } else {
    zp = static_cast<int64_t>(RoundEven(static_cast<double>(qmin) -
                                        static_cast<double>(rmin) / scale));
    scale32 = static_cast<float>(scale);
  }
  const int64_t pos = Pof2Position(static_cast<double>(scale32));
  const float pof2 =
      static_cast<float>(std::ldexp(1.0, static_cast<int>(-pos)));
  const float new_rmin = NpMinimum(
      (static_cast<float>(qmin) - static_cast<float>(zp)) * pof2, 0.0f);
  int64_t new_zp = static_cast<int64_t>(
      RoundEvenF(static_cast<float>(qmin) - new_rmin / pof2));
  if (symmetric && qmin == 0 && qmax == 255 && new_zp == 127) new_zp = 128;
  return {static_cast<double>(pof2), new_zp};
}

// sum(((clip(round(data / s) + zp, qmin, qmax) - zp) * s - data) ** 2) in
// float32 (the MinMSE candidate error).
float CandidateError(const std::vector<float>& data, float s, float zpf,
                     float qmin, float qmax) {
  std::vector<float> e(data.size());
  for (size_t i = 0; i < data.size(); ++i) {
    const float q = ClipF(RoundEvenF(data[i] / s) + zpf, qmin, qmax);
    const float d = (q - zpf) * s - data[i];
    e[i] = d * d;
  }
  return PairwiseSum(e.data(), e.size());
}

// _pof2_minmse_asymmetric
QP Pof2MinmseAsymmetric(const std::vector<float>& data) {
  if (data.empty()) return {1.0, 0};
  const QP base =
      QuarkPof2Params(static_cast<double>(NpMin(data)),
                      static_cast<double>(NpMax(data)), -128, 127, false);
  const int64_t pos = Pof2Position(base.scale);
  float best = std::numeric_limits<float>::infinity();
  float best_s = static_cast<float>(base.scale);
  const float zpf = static_cast<float>(base.zp);
  for (int i = 0; i < 5; ++i) {
    const float cand =
        static_cast<float>(std::ldexp(1.0, static_cast<int>(-(pos + i - 1))));
    const float diff = CandidateError(data, cand, zpf, -127.0f, 127.0f);
    if (diff < best) {
      best = diff;
      best_s = cand;
    }
  }
  return {static_cast<double>(best_s), base.zp};
}

// calibration._pof2_base -> (position, zero point)
std::pair<int64_t, int64_t> Pof2Base(double rmin, double rmax, int64_t qmin,
                                     int64_t qmax) {
  const float lo = static_cast<float>(PyMin(rmin, 0.0));
  const float hi = static_cast<float>(PyMax(rmax, 0.0));
  const float absmax = NpMaximum(std::fabs(lo), std::fabs(hi));
  const double scale =
      static_cast<double>(absmax + absmax) / static_cast<double>(qmax - qmin);
  if (scale < kTinyF32) return {Pof2Position(1.0), 0};
  int64_t zp = static_cast<int64_t>(RoundEven(
      static_cast<double>(qmin) + static_cast<double>(absmax) / scale));
  const int64_t pos =
      Pof2Position(static_cast<double>(static_cast<float>(scale)));
  const float s = static_cast<float>(std::ldexp(1.0, static_cast<int>(-pos)));
  const float a = (static_cast<float>(qmin) - static_cast<float>(zp)) * s;
  const float new_rmin = (0.0f < a) ? 0.0f : a;  // Python min(a, f32(0))
  zp =
      static_cast<int64_t>(RoundEvenF(static_cast<float>(qmin) - new_rmin / s));
  if (qmin == 0 && qmax == 255 && zp == 127) zp = 128;
  return {pos, zp};
}

// calibration.pof2_minmse_weight_scale (qmin = -127, qmax = 127)
double Pof2MinmseWeightScale(const std::vector<float>& data,
                             int64_t qmin = -127, int64_t qmax = 127) {
  if (data.empty()) return 1.0;
  const auto [pos, zp] = Pof2Base(static_cast<double>(NpMin(data)),
                                  static_cast<double>(NpMax(data)), qmin, qmax);
  float best = std::numeric_limits<float>::infinity();
  float best_s = static_cast<float>(std::ldexp(1.0, static_cast<int>(-pos)));
  for (int i = 0; i < 5; ++i) {
    const float s =
        static_cast<float>(std::ldexp(1.0, static_cast<int>(-(pos + i - 1))));
    const float diff =
        CandidateError(data, s, static_cast<float>(zp),
                       static_cast<float>(qmin), static_cast<float>(qmax));
    if (diff < best) {
      best = diff;
      best_s = s;
    }
  }
  return static_cast<double>(best_s);
}

// _qparams
QP QParams(double lo, double hi, int64_t qmin, int64_t qmax, bool symmetric,
           bool power_of_two, bool quark_rounding = false) {
  if (power_of_two && quark_rounding) {
    return QuarkPof2Params(lo, hi, qmin, qmax, symmetric);
  }
  lo = PyMin(lo, 0.0);
  hi = PyMax(hi, 0.0);
  if (symmetric) {
    const double absmax = PyMax(-lo, hi);
    const int64_t half = qmin < 0 ? qmax : (qmax - qmin) / 2;
    if (qmin >= 0 && !power_of_two && absmax > 0) {
      const float a32 = static_cast<float>(absmax);
      const double scale64 =
          static_cast<double>(a32 + a32) / static_cast<double>(qmax - qmin);
      int64_t zp = static_cast<int64_t>(RoundEven(
          static_cast<double>(qmin) + static_cast<double>(a32) / scale64));
      if (qmax - qmin == 255 && zp == 127) zp = 128;
      return {static_cast<double>(static_cast<float>(scale64)), zp};
    }
    const double scale = absmax / static_cast<double>(half);
    const int64_t zp = qmin < 0 ? 0 : half + 1;
    if (scale < kTinyF32) return {1.0, 0};
    return {power_of_two ? Pof2(scale) : scale, zp};
  }
  const float lo32 = static_cast<float>(lo);
  const float hi32 = static_cast<float>(hi);
  double scale =
      static_cast<double>(hi32 - lo32) / static_cast<double>(qmax - qmin);
  if (scale < kTinyF32) return {1.0, 0};
  if (power_of_two) scale = Pof2(scale);
  double z = RoundEven(static_cast<double>(qmin) - lo / scale);
  z = std::min(std::max(z, static_cast<double>(qmin)),
               static_cast<double>(qmax));
  return {scale, static_cast<int64_t>(z)};
}

// _weight_qparams -> (float32 scale, zero point)
std::pair<float, int64_t> WeightQParams(float lo, float hi, int64_t qmin,
                                        int64_t qmax, bool symmetric) {
  float lo32 = NpMinimum(lo, 0.0f);
  float hi32 = NpMaximum(hi, 0.0f);
  if (symmetric) {
    const float a = NpMaximum(std::fabs(lo32), std::fabs(hi32));
    lo32 = -a;
    hi32 = a;
  }
  const double scale =
      static_cast<double>(hi32 - lo32) / static_cast<double>(qmax - qmin);
  if (scale < kTinyF32) return {1.0f, 0};
  int64_t zp = static_cast<int64_t>(
      RoundEven(static_cast<double>(qmin) - static_cast<double>(lo32) / scale));
  if (symmetric && qmin == 0 && qmax == 255 && zp == 127) zp = 128;
  return {static_cast<float>(scale), zp};
}

// _fp16_qparams -> (float16 scale as float, zero point)
std::pair<float, int64_t> Fp16QParams(double lo_in, double hi_in, int64_t qmin,
                                      int64_t qmax, bool symmetric) {
  float lo = NpMinimum(F16(lo_in), 0.0f);
  float hi = NpMaximum(F16(hi_in), 0.0f);
  if (symmetric) {
    const float a = NpMaximum(std::fabs(lo), std::fabs(hi));
    lo = -a;
    hi = a;
    if (qmin < 0) qmin = -qmax;
  }
  // float16 subtraction: computed in float32, rounded to float16
  const float width = F16(static_cast<double>(hi - lo));
  const double scale =
      static_cast<double>(width) / static_cast<double>(qmax - qmin);
  if (scale < kTinyF16) return {1.0f, 0};
  int64_t zp;
  if (symmetric) {
    zp =
        static_cast<int64_t>(RoundEven(static_cast<double>(qmin + qmax) / 2.0));
  } else {
    zp = static_cast<int64_t>(
        RoundEven(static_cast<double>(qmin) - static_cast<double>(lo) / scale));
  }
  if (symmetric && qmin == 0 && qmax == 255 && zp == 127) zp = 128;
  return {F16(scale), zp};
}

// ---------------------------------------------------------------------------
// Tensors

int64_t NumElements(const std::vector<int64_t>& dims) {
  int64_t n = 1;
  for (int64_t d : dims) n *= d;
  return n;
}

std::vector<int64_t> DimsOf(const onnx::TensorProto& t) {
  return std::vector<int64_t>(t.dims().begin(), t.dims().end());
}

// numpy_helper.to_array(t) as doubles, for the numeric types an initializer
// read here can have.
std::vector<double> ReadNumeric(const onnx::TensorProto& t) {
  if (t.data_location() == onnx::TensorProto::EXTERNAL) {
    throw std::invalid_argument("initializer '" + t.name() +
                                "' stores its data externally");
  }
  const int64_t n = NumElements(DimsOf(t));
  std::vector<double> out;
  out.reserve(static_cast<size_t>(n));
  const bool raw = t.has_raw_data();
  auto check = [&](size_t got) {
    if (got != static_cast<size_t>(n)) {
      throw std::invalid_argument("initializer '" + t.name() +
                                  "' has the wrong number of elements");
    }
  };
  switch (t.data_type()) {
    case onnx::TensorProto::FLOAT:
      if (raw) {
        for (float v : DecodeLE<float>(t.raw_data())) out.push_back(v);
      } else {
        for (float v : t.float_data()) out.push_back(v);
      }
      break;
    case onnx::TensorProto::DOUBLE:
      if (raw) {
        for (double v : DecodeLE<double>(t.raw_data())) out.push_back(v);
      } else {
        for (double v : t.double_data()) out.push_back(v);
      }
      break;
    case onnx::TensorProto::FLOAT16:
      if (raw) {
        for (uint16_t v : DecodeLE<uint16_t>(t.raw_data())) {
          out.push_back(HalfToFloat(v));
        }
      } else {
        for (int32_t v : t.int32_data()) {
          out.push_back(HalfToFloat(static_cast<uint16_t>(v)));
        }
      }
      break;
    case onnx::TensorProto::INT64:
      if (raw) {
        for (int64_t v : DecodeLE<int64_t>(t.raw_data())) {
          out.push_back(static_cast<double>(v));
        }
      } else {
        for (int64_t v : t.int64_data()) out.push_back(static_cast<double>(v));
      }
      break;
    case onnx::TensorProto::INT32:
      if (raw) {
        for (int32_t v : DecodeLE<int32_t>(t.raw_data())) out.push_back(v);
      } else {
        for (int32_t v : t.int32_data()) out.push_back(v);
      }
      break;
    case onnx::TensorProto::INT16:
      if (raw) {
        for (int16_t v : DecodeLE<int16_t>(t.raw_data())) out.push_back(v);
      } else {
        for (int32_t v : t.int32_data()) out.push_back(v);
      }
      break;
    case onnx::TensorProto::UINT16:
      if (raw) {
        for (uint16_t v : DecodeLE<uint16_t>(t.raw_data())) out.push_back(v);
      } else {
        for (int32_t v : t.int32_data()) out.push_back(v);
      }
      break;
    case onnx::TensorProto::INT8:
      if (raw) {
        for (char c : t.raw_data()) out.push_back(static_cast<int8_t>(c));
      } else {
        for (int32_t v : t.int32_data()) out.push_back(v);
      }
      break;
    case onnx::TensorProto::UINT8:
    case onnx::TensorProto::BOOL:
      if (raw) {
        for (char c : t.raw_data()) out.push_back(static_cast<uint8_t>(c));
      } else {
        for (int32_t v : t.int32_data()) out.push_back(v);
      }
      break;
    default:
      throw std::invalid_argument("initializer '" + t.name() +
                                  "' has an unsupported data type");
  }
  check(out.size());
  return out;
}

// numpy_helper.to_array(t).astype(np.float32) of a FLOAT / FLOAT16 tensor.
std::vector<float> ReadF32(const onnx::TensorProto& t) {
  const auto d = ReadNumeric(t);
  return std::vector<float>(d.begin(), d.end());
}

onnx::TensorProto RawTensor(const std::string& name,
                            const std::vector<int64_t>& dims, int32_t elem,
                            std::string raw) {
  onnx::TensorProto t;
  for (int64_t d : dims) t.add_dims(d);
  t.set_data_type(elem);
  t.set_name(name);
  t.set_raw_data(std::move(raw));
  return t;
}

// Integer codes of an already clipped array at `elem`'s width.
std::string EncodeInts(int32_t elem, const std::vector<int64_t>& v) {
  switch (elem) {
    case onnx::TensorProto::UINT8:
      return EncodeLE(std::vector<uint8_t>(v.begin(), v.end()));
    case onnx::TensorProto::INT8:
      return EncodeLE(std::vector<int8_t>(v.begin(), v.end()));
    case onnx::TensorProto::UINT16:
      return EncodeLE(std::vector<uint16_t>(v.begin(), v.end()));
    case onnx::TensorProto::INT16:
      return EncodeLE(std::vector<int16_t>(v.begin(), v.end()));
    case onnx::TensorProto::INT32:
      return EncodeLE(std::vector<int32_t>(v.begin(), v.end()));
    default:
      throw std::logic_error("unsupported integer element type");
  }
}

// helper.make_node: the name only when non-empty, the domain when given (an
// explicit "" is serialized, as Python sets the field).
onnx::NodeProto MakeNode(
    const std::string& op_type, const std::vector<std::string>& inputs,
    const std::vector<std::string>& outputs, const std::string& name,
    const std::optional<std::string>& domain = std::nullopt) {
  onnx::NodeProto n;
  n.set_op_type(op_type);
  for (const auto& i : inputs) n.add_input(i);
  for (const auto& o : outputs) n.add_output(o);
  if (!name.empty()) n.set_name(name);
  if (domain) n.set_domain(*domain);
  return n;
}

void AddIntAttr(onnx::NodeProto* n, const std::string& name, int64_t v) {
  auto* a = n->add_attribute();
  a->set_name(name);
  a->set_i(v);
  a->set_type(onnx::AttributeProto::INT);
}

const onnx::AttributeProto* FindAttr(const onnx::NodeProto& node,
                                     const std::string& name) {
  for (const auto& a : node.attribute()) {
    if (a.name() == name) return &a;
  }
  return nullptr;
}

// helper.get_attribute_value of an INT attribute (or `def`).
int64_t AttrInt(const onnx::NodeProto& node, const std::string& name,
                int64_t def) {
  const auto* a = FindAttr(node, name);
  return a == nullptr ? def : a->i();
}

std::string Out0(const onnx::NodeProto& n) {
  return n.output_size() ? n.output(0) : std::string();
}

// _toposort (Python's ValueError message on a cycle / dangling input).
void Toposort(onnx::GraphProto* g) {
  std::unordered_set<std::string> avail = {""};
  for (const auto& i : g->input()) avail.insert(i.name());
  for (const auto& i : g->initializer()) avail.insert(i.name());
  std::vector<onnx::NodeProto> pending(g->node().begin(), g->node().end());
  std::vector<onnx::NodeProto> order;
  order.reserve(pending.size());
  while (!pending.empty()) {
    std::vector<onnx::NodeProto> rest;
    for (auto& n : pending) {
      bool ready = true;
      for (const auto& x : n.input()) {
        if (!avail.count(x)) {
          ready = false;
          break;
        }
      }
      if (ready) {
        for (const auto& o : n.output()) avail.insert(o);
        order.push_back(std::move(n));
      } else {
        rest.push_back(std::move(n));
      }
    }
    if (rest.size() == pending.size()) {
      std::vector<std::string> ins(rest[0].input().begin(),
                                   rest[0].input().end());
      throw std::invalid_argument("graph has a cycle or dangling input at " +
                                  rest[0].name() + ": " + PyListRepr(ins));
    }
    pending = std::move(rest);
  }
  g->clear_node();
  for (auto& n : order) *g->add_node() = std::move(n);
}

// onnx.shape_inference.infer_shapes(m) as the Python onnx package runs it:
// only the standard domains (and the model's own functions) have schemas
// there, while this library may have registered contrib (com.microsoft, ...)
// schemas -- so nodes of other domains are hidden from inference.
void InferShapesLikePython(onnx::ModelProto* m) {
  static const std::unordered_set<std::string> kKnown = {
      "", "ai.onnx", "ai.onnx.ml", "ai.onnx.preview.training"};
  std::unordered_set<std::string> fn_domains;
  for (const auto& f : m->functions()) fn_domains.insert(f.domain());
  // (a masked domain is imported, so a node of it reads as one without a
  // schema -- skipped -- rather than as an unimported domain, an error that
  // ends inference)
  const std::string kMask = "onnxsim.full_qdq.masked.";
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
    // (non-strict Python inference never raises for inference errors)
  }
  while (m->opset_import_size() > num_opsets) {
    m->mutable_opset_import()->RemoveLast();
  }
  for (const auto& [i, d] : masked) g->mutable_node(i)->set_domain(d);
}

// ---------------------------------------------------------------------------
// quark_fakequant_graph's node builders (node_spec / _make_node /
// _make_half_pair)

bool IsHalfDtype(const std::string& dt) {
  return dt == "float16" || dt == "bfloat16";
}

struct AttrValue {
  enum Kind { kInt, kFloat, kString, kInts, kFloats, kStrings } kind;
  int64_t i = 0;
  double f = 0;
  std::string s;
  std::vector<int64_t> ints;
  std::vector<double> floats;
  std::vector<std::string> strings;
};

AttrValue IntVal(int64_t v) {
  AttrValue a{AttrValue::kInt};
  a.i = v;
  return a;
}
AttrValue StrVal(std::string v) {
  AttrValue a{AttrValue::kString};
  a.s = std::move(v);
  return a;
}

// A JSON number literal is a Python float when it has a fraction or exponent.
bool IsFloatLiteral(const json::Value& v) {
  return v.Dump().find_first_of(".eE") != std::string::npos;
}

AttrValue AttrFromJson(const json::Value& v, const std::string& what) {
  if (v.is_bool()) return IntVal(v.AsBool() ? 1 : 0);
  if (v.is_number()) {
    if (IsFloatLiteral(v)) {
      AttrValue a{AttrValue::kFloat};
      a.f = v.AsDouble(what);
      return a;
    }
    return IntVal(v.AsInt(what));
  }
  if (v.is_string()) return StrVal(v.AsString());
  if (v.is_array() && !v.AsArray().empty()) {
    const auto& items = v.AsArray();
    bool all_str = true, any_float = false;
    for (const auto& x : items) {
      if (!x.is_string()) all_str = false;
      if (x.is_number() && IsFloatLiteral(x)) any_float = true;
    }
    if (all_str) {
      AttrValue a{AttrValue::kStrings};
      for (const auto& x : items) a.strings.push_back(x.AsString());
      return a;
    }
    if (any_float) {
      AttrValue a{AttrValue::kFloats};
      for (const auto& x : items) a.floats.push_back(x.AsDouble(what));
      return a;
    }
    AttrValue a{AttrValue::kInts};
    for (const auto& x : items) {
      a.ints.push_back(x.is_bool() ? (x.AsBool() ? 1 : 0) : x.AsInt(what));
    }
    return a;
  }
  throw std::invalid_argument("fake_weight_attributes: unsupported value for " +
                              what);
}

void SetAttr(onnx::NodeProto* n, const std::string& name, const AttrValue& v) {
  auto* a = n->add_attribute();
  a->set_name(name);
  switch (v.kind) {
    case AttrValue::kInt:
      a->set_i(v.i);
      a->set_type(onnx::AttributeProto::INT);
      break;
    case AttrValue::kFloat:
      a->set_f(static_cast<float>(v.f));
      a->set_type(onnx::AttributeProto::FLOAT);
      break;
    case AttrValue::kString:
      a->set_s(v.s);
      a->set_type(onnx::AttributeProto::STRING);
      break;
    case AttrValue::kInts:
      for (int64_t x : v.ints) a->add_ints(x);
      a->set_type(onnx::AttributeProto::INTS);
      break;
    case AttrValue::kFloats:
      for (double x : v.floats) a->add_floats(static_cast<float>(x));
      a->set_type(onnx::AttributeProto::FLOATS);
      break;
    case AttrValue::kStrings:
      for (const auto& x : v.strings) a->add_strings(x);
      a->set_type(onnx::AttributeProto::STRINGS);
      break;
  }
}

// node_spec(dtype, axis)
std::pair<std::string, std::map<std::string, AttrValue>> NodeSpec(
    const std::string& dtype, int64_t axis) {
  std::map<std::string, AttrValue> attrs;
  if (dtype == "bfp16" || dtype == "mx4" || dtype == "mx6" || dtype == "mx9") {
    const bool prime = dtype != "bfp16";
    attrs["bfp_method"] = StrVal(prime ? "to_bfp_prime" : "to_bfp");
    attrs["axis"] = IntVal(axis);
    attrs["bit_width"] = IntVal(dtype == "bfp16" ? 16
                                : dtype == "mx4" ? 11
                                : dtype == "mx6" ? 13
                                                 : 16);
    attrs["block_size"] = IntVal(prime ? 16 : 8);
    attrs["rounding_mode"] = IntVal(2);
    attrs["sub_block_size"] = IntVal(2);
    attrs["sub_block_shift_bits"] = IntVal(1);
    attrs["convert_to_bfloat_before_bfp"] = IntVal(0);
    return {"BFPQuantizeDequantize", attrs};
  }
  if (dtype == "mxint8" || dtype.rfind("mxfp", 0) == 0) {
    const std::string elem =
        dtype == "mxint8" ? "int8" : "fp" + dtype.substr(4);
    attrs["element_dtype"] = StrVal(elem);
    attrs["axis"] = IntVal(axis);
    attrs["block_size"] = IntVal(32);
    attrs["rounding_mode"] = IntVal(2);
    return {"MXQuantizeDequantize", attrs};
  }
  throw std::invalid_argument("not a block format: " + PyRepr(dtype));
}

// ---------------------------------------------------------------------------
// The pass

// _data_inputs (with `inits`: a non-constant Conv / ConvTranspose / Gemm /
// InstanceNormalization bias is left out).
std::vector<std::string> DataInputs(
    const onnx::NodeProto& n,
    const std::unordered_map<std::string, int>* inits) {
  const auto& slots = DataInputSlots();
  auto it = slots.find(n.op_type());
  std::vector<std::string> out;
  for (int i = 0; i < n.input_size(); ++i) {
    const auto& x = n.input(i);
    if (x.empty()) continue;
    if (it != slots.end() && std::find(it->second.begin(), it->second.end(),
                                       i) == it->second.end()) {
      continue;
    }
    out.push_back(x);
  }
  if (inits != nullptr &&
      (kBiasOps.count(n.op_type()) || n.op_type() == "InstanceNormalization") &&
      n.input_size() > 2 && !n.input(2).empty() && !inits->count(n.input(2))) {
    const std::string& b = n.input(2);
    const bool in_first_two = n.input(0) == b || n.input(1) == b;
    std::vector<std::string> kept;
    for (const auto& x : out) {
      if (x != b || in_first_two) kept.push_back(x);
    }
    out = std::move(kept);
  }
  return out;
}

using StrSet = std::unordered_set<std::string>;

bool IsQuantizedNode(const onnx::NodeProto& n,
                     const std::optional<StrSet>& op_types,
                     const StrSet& exclude_op_types,
                     const StrSet& exclude_nodes, const StrSet& skip_nodes,
                     const StrSet& contrib_ops, bool constants) {
  const std::string& d = n.domain();
  if ((d != "" && d != "ai.onnx" &&
       !(d == "com.microsoft" && contrib_ops.count(n.op_type()))) ||
      (kNeverQuantized.count(n.op_type()) &&
       !(constants && n.op_type() == "Constant"))) {
    return false;
  }
  if (op_types && !op_types->count(n.op_type())) return false;
  const std::string o0 = Out0(n);
  if (!skip_nodes.empty() &&
      (skip_nodes.count(n.name()) || skip_nodes.count(o0))) {
    return false;
  }
  return !exclude_op_types.count(n.op_type()) &&
         !exclude_nodes.count(n.name()) && !exclude_nodes.count(o0);
}

StrSet ToSet(const std::vector<std::string>& v) {
  return StrSet(v.begin(), v.end());
}

std::string Join3(const std::string& a, const std::string& b,
                  const std::string& c) {
  std::string k = a;
  k += '\x1f';
  k += b;
  k += '\x1f';
  k += c;
  return k;
}

// A scale array (float32, or float16 values held as floats).
struct Scale {
  std::vector<float> v;
  std::vector<int64_t> dims;
  bool half = false;
};

class FullQdq {
 public:
  FullQdq(const onnx::ModelProto& model, const FullQdqOptions& o) : o_(o) {
    if (o.weight_dtype != "int8" && o.weight_dtype != "int16" &&
        o.weight_dtype != "uint8") {
      throw std::invalid_argument("unsupported weight_dtype: " +
                                  PyRepr(o.weight_dtype));
    }
    if (LookupDType(o.activation_dtype) == nullptr) {
      throw std::invalid_argument("unsupported activation_dtype: " +
                                  PyRepr(o.activation_dtype));
    }
    if (o.reduce_range && o.power_of_two) {
      throw std::invalid_argument("reduce_range with power-of-two weights");
    }
    if (o.pof2_mode != "ceil" && o.pof2_mode != "minmse") {
      throw std::invalid_argument("pof2_mode must be 'ceil' or 'minmse', got " +
                                  PyRepr(o.pof2_mode));
    }
    act_ = DTypeOf(o.activation_dtype);
    sym_ = o.symmetric_activations.value_or(act_.qmin < 0);
    p2_ = o.power_of_two;
    p2_search_ = p2_ && o.pof2_mode == "minmse";

    m_ = model;
    keep_all_ = o.keep_all_constants;
    if (!keep_all_) ConstantsToInitializers(ToSet(o.keep_constant_names));
    InferShapesLikePython(&m_);
    g_ = m_.mutable_graph();
    if (o.op_types) op_types_ = ToSet(*o.op_types);
    exclude_op_types_ = ToSet(o.exclude_op_types);
    exclude_nodes_ = ToSet(o.exclude_nodes);
    skip_ = ToSet(o.skip_nodes);
    contrib_ = ToSet(o.contrib_ops);

    auto add_float = [&](const onnx::ValueInfoProto& vi) {
      const int32_t et = vi.type().tensor_type().elem_type();
      if (et == onnx::TensorProto::FLOAT || et == onnx::TensorProto::FLOAT16) {
        floats_.insert(vi.name());
      }
    };
    for (const auto& vi : g_->input()) add_float(vi);
    for (const auto& vi : g_->value_info()) add_float(vi);
    for (const auto& vi : g_->output()) add_float(vi);
    for (int i = 0; i < g_->initializer_size(); ++i) {
      const auto& t = g_->initializer(i);
      if (t.data_type() == onnx::TensorProto::FLOAT ||
          t.data_type() == onnx::TensorProto::FLOAT16) {
        floats_.insert(t.name());
      }
      inits_[t.name()] = i;
    }
    for (const auto& i : g_->input()) graph_inputs_.insert(i.name());
    for (const auto& o2 : g_->output()) graph_outputs_.insert(o2.name());
    for (int i = 0; i < g_->node_size(); ++i) {
      for (const auto& x : g_->node(i).input()) consumers_[x].push_back(i);
    }
    is_qnode_.assign(g_->node_size(), false);
    for (int i = 0; i < g_->node_size(); ++i) {
      if (IsQuantizedNode(g_->node(i), op_types_, exclude_op_types_,
                          exclude_nodes_, skip_, contrib_,
                          keep_all_ && o.op_types.has_value())) {
        qnodes_.push_back(i);
        is_qnode_[i] = true;
      }
    }
    // Activations to quantize: float, non-constant data inputs and outputs
    for (int i : qnodes_) {
      const auto& n = g_->node(i);
      auto xs = DataInputs(n, &inits_);
      for (const auto& o2 : n.output()) {
        if (!o2.empty()) xs.push_back(o2);
      }
      for (const auto& x : xs) {
        if (floats_.count(x) && !inits_.count(x) && !seen_.count(x)) {
          seen_.insert(x);
          acts_.push_back(x);
        }
      }
    }
    // an explicitly excluded node that would form a QDQ unit stays float
    if (o.excluded_nodes_stay_float) {
      for (int i = 0; i < g_->node_size(); ++i) {
        const auto& n = g_->node(i);
        if (is_qnode_[i] ||
            !IsQuantizedNode(n, op_types_, {}, {}, skip_, contrib_, false)) {
          continue;
        }
        std::vector<std::string> ins, outs;
        for (const auto& x : DataInputs(n, &inits_)) {
          if (floats_.count(x) && !inits_.count(x)) ins.push_back(x);
        }
        for (const auto& o2 : n.output()) {
          if (!o2.empty() && floats_.count(o2)) outs.push_back(o2);
        }
        if (ins.empty() || outs.empty()) continue;
        bool all = true;
        for (const auto& x : ins) all = all && seen_.count(x);
        for (const auto& x : outs) all = all && seen_.count(x);
        if (!all) continue;
        const StrSet out_set(outs.begin(), outs.end());
        for (const auto& x : outs) seen_.erase(x);
        Filter([&](const std::string& a) { return out_set.count(a) == 0; });
      }
    }
  }

  const std::vector<std::string>& acts() const { return acts_; }
  const onnx::ModelProto& model() const { return m_; }

  onnx::ModelProto Run(const FullQdqRanges& given,
                       std::vector<std::string>* warnings);

 private:
  template <typename F>
  void Filter(F keep) {
    std::vector<std::string> out;
    for (auto& a : acts_) {
      if (keep(a)) out.push_back(std::move(a));
    }
    acts_ = std::move(out);
  }

  void ConstantsToInitializers(const StrSet& keep) {
    auto* g = m_.mutable_graph();
    google::protobuf::RepeatedPtrField<onnx::NodeProto> kept;
    for (auto& n : *g->mutable_node()) {
      if (n.op_type() == "Constant" && n.attribute_size() == 1 &&
          n.attribute(0).name() == "value" &&
          !(!keep.empty() && keep.count(Out0(n)))) {
        auto* t = g->add_initializer();
        *t = n.attribute(0).t();
        t->set_name(Out0(n));
      } else {
        *kept.Add() = std::move(n);
      }
    }
    g->mutable_node()->Swap(&kept);
  }

  const onnx::TensorProto& Init(const std::string& name) const {
    return g_->initializer(inits_.at(name));
  }
  size_t NumConsumers(const std::string& x) const {
    auto it = consumers_.find(x);
    return it == consumers_.end() ? 0 : it->second.size();
  }
  const std::vector<int>& Consumers(const std::string& x) const {
    static const std::vector<int> kNone;
    auto it = consumers_.find(x);
    return it == consumers_.end() ? kNone : it->second;
  }

  // _clip_bounds -> nullopt or (lo, hi)
  std::optional<std::pair<double, double>> ClipBounds(
      const onnx::NodeProto& n) const {
    if (n.input_size() != 3 || !inits_.count(n.input(1)) ||
        !inits_.count(n.input(2))) {
      return std::nullopt;
    }
    const auto lo = ReadNumeric(Init(n.input(1)));
    const auto hi = ReadNumeric(Init(n.input(2)));
    if (lo.size() != 1 || hi.size() != 1) return std::nullopt;
    for (const auto& want :
         {std::make_pair(0.0, 6.0), std::make_pair(0.0, 1.0)}) {
      if (std::fabs(lo[0] - want.first) < 1e-6 &&
          std::fabs(hi[0] - want.second) < 1e-6) {
        return want;
      }
    }
    return std::make_pair(lo[0], hi[0]);
  }

  static bool IsClipBound(const std::optional<std::pair<double, double>>& b) {
    return b && b->first == 0.0 && (b->second == 6.0 || b->second == 1.0);
  }

  // _is_clamp
  bool IsClamp(const onnx::NodeProto& n) const {
    const auto& op = n.op_type();
    if (op == "Relu" || op == "LeakyRelu" || op == "PRelu") return true;
    if (op != "Clip") return false;
    std::optional<double> vals[2];
    if (n.input_size() >= 3) {
      for (int k = 0; k < 2; ++k) {
        const auto& x = n.input(k + 1);
        if (inits_.count(x) && Init(x).dims_size() == 0) {
          vals[k] = ReadNumeric(Init(x)).at(0);
        }
      }
    } else {
      // {a.name: a.f for a in n.attribute} (the last of a repeated name)
      for (const auto& a : n.attribute()) {
        if (a.name() == "min") vals[0] = a.f();
        if (a.name() == "max") vals[1] = a.f();
      }
    }
    return vals[0] && *vals[0] == 0.0 && vals[1] &&
           (*vals[1] == 6.0 || *vals[1] == 1.0);
  }

  std::optional<int64_t> WeightAxis(const onnx::NodeProto& n,
                                    size_t rank) const {
    if (n.op_type() == "Conv") return 0;
    if (n.op_type() == "ConvTranspose") return 1;
    if (rank != 2) return std::nullopt;
    if (n.op_type() == "Gemm") {
      int64_t trans_b = 0;
      for (const auto& a : n.attribute()) {
        if (a.name() == "transB") {
          trans_b = a.i();
          break;
        }
      }
      return trans_b ? 0 : 1;
    }
    return 1;
  }

  std::string DomainOf(const std::string& dt) const {
    return IsWide(dt) && opset_ < 21 ? "com.microsoft" : "";
  }

  std::string Fresh(const std::string& base) {
    return base + "/qdq" + std::to_string(++uid_);
  }

  std::pair<int64_t, int64_t> WRange(const std::string& dt) const {
    if (o_.reduce_range) return ReducedRange(dt);
    const DType& d = DTypeOf(dt);
    return {d.qmin, d.qmax};
  }

  // add_init: a float32 array becomes float16 under quark_fp16
  std::string AddF32(const std::string& name, const std::vector<int64_t>& dims,
                     const std::vector<float>& v) {
    if (o_.quark_fp16) {
      std::vector<uint16_t> h(v.size());
      for (size_t i = 0; i < v.size(); ++i) h[i] = DoubleToHalf(v[i]);
      new_inits_.push_back(
          RawTensor(name, dims, onnx::TensorProto::FLOAT16, EncodeLE(h)));
    } else {
      new_inits_.push_back(
          RawTensor(name, dims, onnx::TensorProto::FLOAT, EncodeLE(v)));
    }
    return name;
  }
  std::string AddScale(const std::string& name, const Scale& s) {
    if (!s.half) return AddF32(name, s.dims, s.v);
    std::vector<uint16_t> h(s.v.size());
    for (size_t i = 0; i < s.v.size(); ++i) h[i] = DoubleToHalf(s.v[i]);
    new_inits_.push_back(
        RawTensor(name, s.dims, onnx::TensorProto::FLOAT16, EncodeLE(h)));
    return name;
  }
  std::string AddInts(const std::string& name, const std::vector<int64_t>& dims,
                      int32_t elem, const std::vector<int64_t>& v) {
    new_inits_.push_back(RawTensor(name, dims, elem, EncodeInts(elem, v)));
    return name;
  }

  void SetQp(const std::string& x) {
    auto it = o_.tensor_dtypes.find(x);
    const std::string dt =
        it == o_.tensor_dtypes.end() ? o_.activation_dtype : it->second;
    const DType& d = DTypeOf(dt);
    auto ts = o_.tensor_symmetric.find(x);
    const bool sym = ts == o_.tensor_symmetric.end() ? sym_ : ts->second;
    const auto& r = ranges_.at(x);
    qp_[x] = QParams(r.first, r.second, d.qmin, d.qmax, sym, p2_, p2_search_);
    qdt_[x] = dt;
    if (o_.quark_fp16 && !p2_) {
      const auto [s, z] = Fp16QParams(r.first, r.second, d.qmin, d.qmax, sym);
      qp_[x] = {static_cast<double>(s), z};
    }
  }

  std::optional<double> ActScale(
      std::string x, const std::unordered_map<std::string, QP>& params) const {
    if (!params.count(x) && x.size() >= 3 &&
        x.compare(x.size() - 3, 3, "/dq") == 0) {
      x = x.substr(0, x.size() - 3);
    }
    auto it = params.find(x);
    if (it == params.end()) return std::nullopt;
    return it->second.scale;
  }

  std::string FakeConstant(const std::string& x);
  onnx::NodeProto MakeFakeNode(const std::string& x, const std::string& y,
                               int64_t axis, const std::string& name) const;
  std::pair<std::vector<onnx::NodeProto>, std::vector<onnx::TensorProto>>
  MakeHalfPair(const std::string& x, const std::string& y,
               const std::string& tensor,
               const std::optional<std::string>& share) const;
  std::string Int8TensorDq(const std::string& x, const std::vector<float>& w,
                           const std::vector<int64_t>& dims, bool per_row);
  std::string WeightDq(const std::string& x, const std::vector<float>& w,
                       const std::vector<int64_t>& dims,
                       std::optional<int64_t> axis);
  std::string DqNode(const std::string& base, const std::string& q_name,
                     std::optional<int64_t> axis,
                     const std::optional<std::string>& domain);

  const FullQdqOptions& o_;
  DType act_{};
  bool sym_ = false, p2_ = false, p2_search_ = false, keep_all_ = false;
  onnx::ModelProto m_;
  onnx::GraphProto* g_ = nullptr;
  std::optional<StrSet> op_types_;
  StrSet exclude_op_types_, exclude_nodes_, skip_, contrib_;
  StrSet floats_, graph_inputs_, graph_outputs_, seen_;
  std::unordered_map<std::string, int> inits_;
  std::unordered_map<std::string, std::vector<int>> consumers_;
  std::vector<int> qnodes_;
  std::vector<bool> is_qnode_;
  std::vector<std::string> acts_;

  // Run state
  FullQdqRanges ranges_;
  std::unordered_map<std::string, QP> qp_;
  std::vector<std::string> qp_order_;  // (dict insertion order, for groups)
  std::unordered_map<std::string, std::string> qdt_;
  std::unordered_map<std::string, std::string> share_root_;
  int64_t opset_ = 0;
  int uid_ = 0;
  std::vector<onnx::TensorProto> new_inits_;
  std::vector<onnx::NodeProto> act_nodes_;
  std::unordered_map<std::string, std::string> fake_cache_;
  std::unordered_map<std::string, int64_t> fake_axes_;
  std::map<std::string, std::map<std::string, AttrValue>> fake_attrs_;
};

std::string FullQdq::DqNode(const std::string& base, const std::string& q_name,
                            std::optional<int64_t> axis,
                            const std::optional<std::string>& domain) {
  const std::string out = base + "/dq";
  auto n = MakeNode("DequantizeLinear", {q_name, base + "/scale", base + "/zp"},
                    {out}, out, domain);
  if (axis) AddIntAttr(&n, "axis", *axis);
  act_nodes_.push_back(std::move(n));
  return out;
}

onnx::NodeProto FullQdq::MakeFakeNode(const std::string& x,
                                      const std::string& y, int64_t axis,
                                      const std::string& name) const {
  auto [op, attrs] = NodeSpec(*o_.fake_weight_dtype, axis);
  auto ov = fake_attrs_.find(op);
  if (ov != fake_attrs_.end()) {
    for (const auto& [k, v] : ov->second) {
      if (k != "axis") attrs[k] = v;
    }
  }
  auto n = MakeNode(op, {x}, {y}, name, std::string(kCopDomain));
  for (const auto& [k, v] : attrs) SetAttr(&n, k, v);  // (sorted, as make_node)
  return n;
}

std::pair<std::vector<onnx::NodeProto>, std::vector<onnx::TensorProto>>
FullQdq::MakeHalfPair(const std::string& x, const std::string& y,
                      const std::string& tensor,
                      const std::optional<std::string>& share) const {
  const std::string root = share ? *share : tensor;
  const std::string scale = root + "_scale", zp = root + "_zero_point";
  const std::string qout = tensor + "_QuantizeLinear_Output";
  std::vector<onnx::NodeProto> nodes = {
      MakeNode("ExtendedQuantizeLinear", {x, scale, zp}, {qout},
               tensor + "_QuantizeLinear", std::string(kCopDomain)),
      MakeNode("ExtendedDequantizeLinear", {qout, scale, zp}, {y},
               tensor + "_DequantizeLinear", std::string(kCopDomain)),
  };
  std::vector<onnx::TensorProto> inits;
  if (!share) {
    inits.push_back(RawTensor(scale, {}, onnx::TensorProto::FLOAT,
                              EncodeLE(std::vector<float>{1.0f})));
    // helper.make_tensor(zp, FLOAT16 / BFLOAT16, [], [0.0]): int32_data
    onnx::TensorProto z;
    z.set_data_type(*o_.fake_weight_dtype == "float16"
                        ? onnx::TensorProto::FLOAT16
                        : onnx::TensorProto::BFLOAT16);
    z.set_name(zp);
    z.add_int32_data(0);
    inits.push_back(std::move(z));
  }
  return {std::move(nodes), std::move(inits)};
}

std::string FullQdq::FakeConstant(const std::string& x) {
  auto it = fake_cache_.find(x);
  if (it != fake_cache_.end()) return it->second;
  const std::string base = Fresh(x);
  const std::string out = base + "/dq";
  if (IsHalfDtype(*o_.fake_weight_dtype)) {
    auto [nodes, extra] = MakeHalfPair(x, out, x, std::nullopt);
    for (auto& n : nodes) act_nodes_.push_back(std::move(n));
    for (auto& t : extra) new_inits_.push_back(std::move(t));
    if (o_.fake_int32_bias) AddF32(base + "/scale", {}, {1.0f});
  } else {
    act_nodes_.push_back(MakeFakeNode(x, out, fake_axes_.at(x), base + "/DQ"));
  }
  bool has = false;
  for (const auto& op : m_.opset_import())
    has = has || op.domain() == kCopDomain;
  if (!has) {
    auto* op = m_.add_opset_import();
    op->set_domain(kCopDomain);
    op->set_version(1);
  }
  fake_cache_[x] = out;
  return out;
}

// Channel layout of `axis` in `dims`: (outer, channels, inner).
struct Layout {
  int64_t outer, c, inner;
};
Layout LayoutOf(const std::vector<int64_t>& dims, int64_t axis) {
  Layout l{1, dims.at(static_cast<size_t>(axis)), 1};
  for (int64_t i = 0; i < axis; ++i) l.outer *= dims[i];
  for (size_t i = static_cast<size_t>(axis) + 1; i < dims.size(); ++i) {
    l.inner *= dims[i];
  }
  return l;
}
// np.moveaxis(w, axis, 0)[c].ravel()
std::vector<std::vector<float>> Channels(const std::vector<float>& w,
                                         const Layout& l) {
  std::vector<std::vector<float>> ch(static_cast<size_t>(l.c));
  for (int64_t c = 0; c < l.c; ++c) {
    auto& v = ch[c];
    v.reserve(static_cast<size_t>(l.outer * l.inner));
    for (int64_t o = 0; o < l.outer; ++o) {
      const float* p = w.data() + (o * l.c + c) * l.inner;
      v.insert(v.end(), p, p + l.inner);
    }
  }
  return ch;
}
inline int64_t ChannelOf(size_t idx, const Layout& l) {
  return (static_cast<int64_t>(idx) / l.inner) % l.c;
}

// int8_tensor_dq
std::string FullQdq::Int8TensorDq(const std::string& x,
                                  const std::vector<float>& w,
                                  const std::vector<int64_t>& dims,
                                  bool per_row) {
  if (o_.fake_weight_dtype) return FakeConstant(x);
  const int32_t kI8 = onnx::TensorProto::INT8;
  if (per_row && !dims.empty() && dims[0] > 1) {
    const int64_t qm = WRange("int8").second;
    const float qmf = static_cast<float>(qm);
    const Layout l = LayoutOf(dims, 0);
    const auto rows = Channels(w, l);
    if (!o_.weight_symmetric && (!p2_ || p2_search_)) {
      std::vector<float> s;
      std::vector<int64_t> z;
      for (const auto& r : rows) {
        if (p2_) {
          const QP sz = Pof2MinmseAsymmetric(r);
          s.push_back(static_cast<float>(sz.scale));
          z.push_back(static_cast<int8_t>(sz.zp));
        } else {
          const auto [a, b] =
              WeightQParams(NpMin(r), NpMax(r), -qm - 1, qm, false);
          s.push_back(a);
          z.push_back(static_cast<int8_t>(b));
        }
      }
      std::vector<int64_t> q(w.size());
      for (size_t i = 0; i < w.size(); ++i) {
        const int64_t c = ChannelOf(i, l);
        q[i] = static_cast<int64_t>(ClipF(
            RoundEvenF(w[i] / s[c]) + static_cast<float>(z[c]), -qmf, qmf));
      }
      const std::string base = Fresh(x);
      AddInts(base + "/int8", dims, kI8, q);
      AddF32(base + "/scale", {l.c}, s);
      AddInts(base + "/zp", {l.c}, kI8, z);
      return DqNode(base, base + "/int8", 0, std::nullopt);
    }
    std::vector<float> s(static_cast<size_t>(l.c));
    for (int64_t c = 0; c < l.c; ++c) {
      if (p2_search_) {
        s[c] = static_cast<float>(Pof2MinmseWeightScale(rows[c]));
      } else {
        const float amax = NpAbsMax(rows[c]);
        float v = NpMaximum(amax, static_cast<float>(1e-12)) / qmf;
        if (p2_) {
          v = std::pow(2.0f, std::ceil(std::log2(v)));  // (float32 log2)
        } else if (!(amax > 0)) {
          v = 1.0f;
        }
        s[c] = v;
      }
    }
    std::vector<int64_t> q(w.size());
    for (size_t i = 0; i < w.size(); ++i) {
      q[i] = static_cast<int64_t>(
          ClipF(RoundEvenF(w[i] / s[ChannelOf(i, l)]), -qmf, qmf));
    }
    const std::string base = Fresh(x);
    AddInts(base + "/int8", dims, kI8, q);
    AddF32(base + "/scale", {l.c}, s);
    AddInts(base + "/zp", {l.c}, kI8, std::vector<int64_t>(s.size(), 0));
    return DqNode(base, base + "/int8", 0, std::nullopt);
  }
  if (p2_search_ && !o_.weight_symmetric && o_.weight_dtype == "int8") {
    const QP sz = Pof2MinmseAsymmetric(w);
    const float s32 = static_cast<float>(sz.scale);
    std::vector<int64_t> q(w.size());
    for (size_t i = 0; i < w.size(); ++i) {
      q[i] = static_cast<int64_t>(ClipF(
          RoundEvenF(w[i] / s32) + static_cast<float>(sz.zp), -127.0f, 127.0f));
    }
    const std::string base = Fresh(x);
    AddInts(base + "/int8", dims, kI8, q);
    AddF32(base + "/scale", {}, {s32});
    AddInts(base + "/zp", {}, kI8, {static_cast<int8_t>(sz.zp)});
    return DqNode(base, base + "/int8", std::nullopt, std::nullopt);
  }
  if (!p2_ && (!o_.weight_symmetric || o_.weight_dtype == "uint8")) {
    const std::string dt = o_.weight_dtype == "uint8" ? "uint8" : "int8";
    const auto [lo, hi] = WRange(dt);
    const auto [s32, z] =
        WeightQParams(NpMin(w), NpMax(w), lo, hi, o_.weight_symmetric);
    const float clo = static_cast<float>(std::max(lo, -hi));
    const float chi = static_cast<float>(hi);
    std::vector<int64_t> q(w.size());
    for (size_t i = 0; i < w.size(); ++i) {
      q[i] = static_cast<int64_t>(
          ClipF(RoundEvenF(w[i] / s32) + static_cast<float>(z), clo, chi));
    }
    const int32_t elem = DTypeOf(dt).elem;
    const std::string base = Fresh(x);
    AddInts(base + "/" + dt, dims, elem, q);
    AddF32(base + "/scale", {}, {s32});
    AddInts(base + "/zp", {}, elem, {z});
    return DqNode(base, base + "/" + dt, std::nullopt, std::nullopt);
  }
  double s;
  if (p2_search_) {
    s = Pof2MinmseWeightScale(w);
  } else {
    const double amax = static_cast<double>(NpAbsMax(w));
    s = PyMax(amax, 1e-12) / static_cast<double>(WRange("int8").second);
    s = p2_ ? Pof2(s) : (amax > 0 ? s : 1.0);
  }
  const float qmf = static_cast<float>(WRange("int8").second);
  const float sf = static_cast<float>(s);
  std::vector<int64_t> q(w.size());
  for (size_t i = 0; i < w.size(); ++i) {
    q[i] = static_cast<int64_t>(ClipF(RoundEvenF(w[i] / sf), -qmf, qmf));
  }
  const std::string base = Fresh(x);
  AddInts(base + "/int8", dims, kI8, q);
  AddF32(base + "/scale", {}, {sf});
  AddInts(base + "/zp", {}, kI8, {0});
  return DqNode(base, base + "/int8", std::nullopt, std::nullopt);
}

// The Conv / ConvTranspose / Gemm / MatMul weight branch.
std::string FullQdq::WeightDq(const std::string& x, const std::vector<float>& w,
                              const std::vector<int64_t>& dims,
                              std::optional<int64_t> axis) {
  const std::string& wdt = o_.weight_dtype;
  const int32_t elem = DTypeOf(wdt).elem;
  const auto [wmin, wmax] = WRange(wdt);
  const int64_t w_max = wmax;
  // codes stored at the weight dtype's width wrap like np.astype
  auto narrow = [&](int64_t v) -> int64_t {
    if (elem == onnx::TensorProto::INT8) return static_cast<int8_t>(v);
    if (elem == onnx::TensorProto::UINT8) return static_cast<uint8_t>(v);
    return static_cast<int16_t>(v);
  };
  Scale s;
  std::vector<int64_t> zp;  // per channel, or one
  std::vector<int64_t> q(w.size());
  const std::optional<Layout> l =
      axis ? std::optional<Layout>(LayoutOf(dims, *axis)) : std::nullopt;
  auto ch = [&](size_t i) -> size_t {
    return l ? static_cast<size_t>(ChannelOf(i, *l)) : 0;
  };
  // q = clip(round(w / s) + zp, lo, hi) in float32
  auto quantize = [&](float lo, float hi) {
    for (size_t i = 0; i < w.size(); ++i) {
      const size_t c = ch(i);
      q[i] = static_cast<int64_t>(
          ClipF(RoundEvenF(w[i] / s.v[c]) + static_cast<float>(zp[c]), lo, hi));
    }
  };
  if (l) s.dims = {l->c};
  if (p2_search_ && !o_.weight_symmetric && wdt == "int8") {
    if (!l) {
      const QP sz = Pof2MinmseAsymmetric(w);
      s.v = {static_cast<float>(sz.scale)};
      zp = {narrow(sz.zp)};
    } else {
      for (const auto& c : Channels(w, *l)) {
        const QP sz = Pof2MinmseAsymmetric(c);
        s.v.push_back(static_cast<float>(sz.scale));
        zp.push_back(narrow(sz.zp));
      }
    }
    quantize(static_cast<float>(-w_max), static_cast<float>(w_max));
  } else if (!o_.weight_symmetric || wdt == "uint8") {
    const float clip_lo = static_cast<float>(std::max(wmin, -w_max));
    if (!l) {
      const auto [s32, z] =
          WeightQParams(NpMin(w), NpMax(w), wmin, wmax, o_.weight_symmetric);
      s.v = {s32};
      zp = {narrow(z)};
    } else {
      for (const auto& c : Channels(w, *l)) {
        const auto [s32, z] =
            WeightQParams(NpMin(c), NpMax(c), wmin, wmax, o_.weight_symmetric);
        s.v.push_back(s32);
        zp.push_back(narrow(z));
      }
    }
    quantize(clip_lo, static_cast<float>(wmax));
  } else if (!l) {
    // max(np.abs(w).max(), 1e-12) / w_max: a float32 quotient unless the
    // Python float 1e-12 wins the max()
    const float amax = NpAbsMax(w);
    float sv = (static_cast<float>(1e-12) > amax)
                   ? static_cast<float>(1e-12 / static_cast<double>(w_max))
                   : amax / static_cast<float>(w_max);
    if (p2_search_ && wdt == "int8") {
      sv = static_cast<float>(Pof2MinmseWeightScale(w));
    } else if (p2_) {
      sv = static_cast<float>(Pof2(static_cast<double>(sv)));
    }
    s.v = {sv};
    zp = {0};
    quantize(static_cast<float>(-w_max), static_cast<float>(w_max));
  } else {
    const auto chans = Channels(w, *l);
    for (const auto& c : chans) {
      float sv = NpMaximum(NpAbsMax(c), static_cast<float>(1e-12)) /
                 static_cast<float>(w_max);
      if (p2_search_) {
        sv = static_cast<float>(Pof2MinmseWeightScale(c));
      } else if (p2_) {
        sv = std::pow(2.0f, std::ceil(std::log2(sv)));  // (float32 log2)
      }
      s.v.push_back(sv);
    }
    zp.assign(s.v.size(), 0);
    quantize(static_cast<float>(-w_max), static_cast<float>(w_max));
  }
  if (o_.quark_fp16) {
    const float lo = static_cast<float>(std::max(wmin, -wmax));
    const float hi = static_cast<float>(wmax);
    if (!l) {
      if (!p2_) {
        const float hmin = F16(NpMin(w)), hmax = F16(NpMax(w));
        const auto [sc, z] =
            Fp16QParams(hmin, hmax, wmin, wmax, o_.weight_symmetric);
        s.v = {sc};
        zp = {narrow(z)};
      } else {
        s.v = {F16(s.v[0])};
      }
    } else {
      if (!p2_) {
        s.v.clear();
        zp.clear();
        for (const auto& c : Channels(w, *l)) {
          const float hmin = F16(NpMin(c)), hmax = F16(NpMax(c));
          const auto [sc, z] =
              Fp16QParams(hmin, hmax, wmin, wmax, o_.weight_symmetric);
          s.v.push_back(sc);
          zp.push_back(narrow(z));
        }
      } else {
        for (auto& v : s.v) v = F16(v);
      }
    }
    s.half = true;
    quantize(lo, hi);
  }
  for (auto& v : q) v = narrow(v);
  const std::string base = Fresh(x);
  AddInts(base + "/" + wdt, dims, elem, q);
  AddScale(base + "/scale", s);
  AddInts(base + "/zp", s.dims, elem, zp);
  return DqNode(base, base + "/" + wdt, axis, DomainOf(wdt));
}

onnx::ModelProto FullQdq::Run(const FullQdqRanges& given,
                              std::vector<std::string>* warnings) {
  ranges_ = given;
  {
    std::vector<std::string> missing;
    for (const auto& a : acts_) {
      if (!ranges_.count(a)) missing.push_back(a);
    }
    if (!missing.empty()) {
      std::vector<std::string> head(
          missing.begin(),
          missing.begin() + std::min<size_t>(3, missing.size()));
      throw std::invalid_argument("no calibration data and no ranges for " +
                                  std::to_string(missing.size()) +
                                  " tensors, e.g. " + PyListRepr(head));
    }
  }
  auto& g = *g_;
  const int num_nodes = g.node_size();

  if (o_.softmax_unit_range) {
    const StrSet act_set0(acts_.begin(), acts_.end());
    for (int i = 0; i < num_nodes; ++i) {
      if (g.node(i).op_type() == "Softmax" && is_qnode_[i]) {
        for (const auto& o : g.node(i).output()) {
          if (act_set0.count(o)) ranges_[o] = {0.0, 1.0};
        }
      }
    }
  }

  std::vector<bool> removed(num_nodes, false);
  const StrSet unshared = ToSet(o_.unshared_ops);
  const StrSet shared = ToSet(o_.shared_ops);
  StrSet folded;
  bool centred = sym_;
  for (const auto& [k, v] : o_.tensor_symmetric) centred = centred || v;
  const bool quark_rules = o_.remove_qdq_after.has_value();
  const bool fold_node = o_.fold_activation.has_value()
                             ? *o_.fold_activation
                             : (o_.fold_relu && !centred);
  std::unordered_map<std::string, int> producer;
  for (int i = 0; i < num_nodes; ++i) {
    for (const auto& o : g.node(i).output()) producer[o] = i;
  }
  auto producer_of = [&](const std::string& x) -> int {
    auto it = producer.find(x);
    return it == producer.end() ? -1 : it->second;
  };
  if (o_.adjust_activation_ranges) {
    for (int round = 0; round < 2; ++round) {
      for (int i : qnodes_) {
        const auto& r = g.node(i);
        if ((r.op_type() == "Relu" || r.op_type() == "Clip") &&
            r.input_size() > 0 && NumConsumers(r.input(0)) == 1 &&
            ranges_.count(r.input(0)) && ranges_.count(Out0(r))) {
          ranges_[r.input(0)] = ranges_.at(Out0(r));
        }
      }
    }
  }
  if (fold_node && (o_.fold_relu || quark_rules)) {
    std::unordered_map<int, int> folded_into;
    for (int i : qnodes_) {
      const auto& r = g.node(i);
      if (!(r.op_type() == "Relu" || (quark_rules && r.op_type() == "Clip")) ||
          r.input_size() == 0) {
        continue;
      }
      const std::string src = r.input(0);
      int p = producer_of(src);
      while (p >= 0 && folded_into.count(p)) p = folded_into.at(p);
      const std::string rout = Out0(r);
      if (p < 0 || !is_qnode_[p] || NumConsumers(src) != 1 ||
          graph_outputs_.count(src) || !ranges_.count(rout)) {
        continue;
      }
      auto* pn = g.mutable_node(p);
      for (int k = 0; k < pn->output_size(); ++k) {
        if (pn->output(k) == src) pn->set_output(k, rout);
      }
      folded_into[i] = p;
      auto& rr = ranges_.at(rout);
      if (!quark_rules) {
        rr = {0.0, PyMax(rr.second, 0.0)};
      } else if (r.op_type() == "Relu" && rr.first < 0) {
        if (warnings) {
          warnings->push_back(
              "Relu " + PyRepr(r.name()) + " is folded onto the range (" +
              PyFloatRepr(rr.first) + ", " + PyFloatRepr(rr.second) +
              "), which reaches below zero: the quantized model no longer "
              "clamps negative values (as in Quark)");
        }
      }
      removed[i] = true;
      folded.insert(rout);
    }
    Filter([&](const std::string& a) {
      for (int c : Consumers(a)) {
        if (removed[c] && g.node(c).input(0) == a) return false;
      }
      return true;
    });
  }

  if (quark_rules) {
    const StrSet consumer_ops = ToSet(*o_.remove_qdq_after);
    const StrSet producer_ops = ToSet(o_.remove_qdq_producers);
    StrSet skip;
    for (int i = 0; i < num_nodes; ++i) {
      const auto& c = g.node(i);
      if (!consumer_ops.count(c.op_type()) || c.input_size() == 0 ||
          removed[i]) {
        continue;
      }
      const std::string& src = c.input(0);
      const int p = producer_of(src);
      if (p >= 0 && producer_ops.count(g.node(p).op_type()) &&
          Out0(g.node(p)) == src && NumConsumers(src) == 1 &&
          !graph_outputs_.count(src) &&
          (c.op_type() != "Clip" || IsClipBound(ClipBounds(c)))) {
        skip.insert(src);
      }
    }
    for (int i = 0; i < num_nodes; ++i) {
      const auto& c = g.node(i);
      if ((c.op_type() != "AveragePool" &&
           c.op_type() != "GlobalAveragePool") ||
          c.input_size() == 0) {
        continue;
      }
      const int p = producer_of(c.input(0));
      if (p >= 0 && g.node(p).op_type() == "Pad" &&
          Out0(g.node(p)) == c.input(0) && NumConsumers(c.input(0)) == 1 &&
          !graph_outputs_.count(c.input(0))) {
        skip.insert(c.input(0));
      }
    }
    Filter([&](const std::string& a) { return !skip.count(a); });
  } else if (o_.fold_relu && centred) {
    StrSet skip;
    for (int i : qnodes_) {
      const auto& r = g.node(i);
      if (r.op_type() != "Relu" || r.input_size() == 0) continue;
      const std::string& src = r.input(0);
      if (src.empty()) continue;
      if (producer_of(src) >= 0 && NumConsumers(src) == 1 &&
          !graph_outputs_.count(src)) {
        skip.insert(src);
      }
    }
    Filter([&](const std::string& a) { return !skip.count(a); });
  }

  if (o_.float_clamp_input) {
    producer.clear();
    for (int i = 0; i < num_nodes; ++i) {
      for (const auto& o : g.node(i).output()) producer[o] = i;
    }
    StrSet skip;
    for (int i = 0; i < num_nodes; ++i) {
      const auto& r = g.node(i);
      if (is_qnode_[i] || !IsClamp(r) || r.input_size() == 0) continue;
      const std::string& src = r.input(0);
      const int p = producer_of(src);
      if (p >= 0 && is_qnode_[p] && NumConsumers(src) == 1 &&
          !graph_outputs_.count(src)) {
        skip.insert(src);
      }
    }
    Filter([&](const std::string& a) { return !skip.count(a); });
  }

  // Quantization parameters, propagating through data-movement ops
  {
    std::set<std::string> bad;
    for (const auto& [t, d] : o_.tensor_dtypes) {
      if (!LookupDType(d)) bad.insert(d);
    }
    if (!bad.empty()) {
      throw std::invalid_argument("unsupported dtype in tensor_dtypes: " +
                                  PyRepr(*bad.begin()));
    }
  }
  auto set_qp = [&](const std::string& x) {
    if (!qp_.count(x)) qp_order_.push_back(x);
    SetQp(x);
  };
  for (const auto& vi : g.input()) {
    const auto& x = vi.name();
    if (seen_.count(x) && ranges_.count(x)) set_qp(x);
  }
  StrSet override_tensors;
  if (o_.align_eltwise_dtype) {
    for (const auto& n : g.node()) {
      if (kEltwiseOps.count(n.op_type())) {
        for (const auto& x : n.input()) override_tensors.insert(x);
      }
    }
  }
  for (int i = 0; i < num_nodes; ++i) {
    if (removed[i]) continue;
    const auto& n = g.node(i);
    if ((kSharedQParamOps.count(n.op_type()) || shared.count(n.op_type())) &&
        is_qnode_[i] && n.input_size() > 0 && qp_.count(n.input(0))) {
      const std::string& in0 = n.input(0);
      for (const auto& o : n.output()) {
        if (!o.empty() && floats_.count(o) && !o_.tensor_dtypes.count(o) &&
            !folded.count(o) && !unshared.count(n.op_type()) &&
            !override_tensors.count(o) && !override_tensors.count(in0)) {
          if (!qp_.count(o)) qp_order_.push_back(o);
          qp_[o] = qp_.at(in0);
          qdt_[o] = qdt_.at(in0);
          auto r = share_root_.find(in0);
          share_root_[o] = r == share_root_.end() ? in0 : r->second;
        }
      }
    }
    std::vector<std::string> xs(n.input().begin(), n.input().end());
    xs.insert(xs.end(), n.output().begin(), n.output().end());
    for (const auto& x : xs) {
      if (seen_.count(x) && !qp_.count(x) && ranges_.count(x) &&
          !inits_.count(x)) {
        set_qp(x);
      }
    }
  }

  // the activation parameters after every round of Quark's alignment loop
  std::vector<std::unordered_map<std::string, QP>> qp_history = {qp_};
  if (!o_.align_ops.empty()) {
    StrSet has_qdq(acts_.begin(), acts_.end());
    has_qdq.insert(graph_inputs_.begin(), graph_inputs_.end());
    const StrSet ops = ToSet(o_.align_ops);
    std::unordered_map<std::string, std::vector<std::string>> groups;
    auto root_of = [&](const std::string& t) {
      auto it = share_root_.find(t);
      return it == share_root_.end() ? t : it->second;
    };
    for (const auto& t : qp_order_) groups[root_of(t)].push_back(t);
    auto copy = [&](const std::string& src, const std::string& dst) {
      if (!has_qdq.count(src) || !has_qdq.count(dst) || !qp_.count(src) ||
          !qp_.count(dst) || qdt_.at(src) != qdt_.at(dst) ||
          qp_.at(src) == qp_.at(dst)) {
        return false;
      }
      const QP v = qp_.at(src);
      for (const auto& t : groups[root_of(dst)]) qp_[t] = v;
      return true;
    };
    static const std::vector<std::pair<std::vector<std::string>, bool>>
        kPasses = {
            {{"Concat"}, true},
            {{"MaxPool", "AveragePool", "GlobalAveragePool"}, false},
            {{"Pad"}, true},
            {{"Slice"}, false},
            {{"Transpose"}, true},
            {{"Reshape"}, true},
        };
    for (int round = 0; round < 5; ++round) {
      bool changed = false;
      for (const auto& [pass_ops, out_to_in] : kPasses) {
        for (const auto& n : g.node()) {
          if (std::find(pass_ops.begin(), pass_ops.end(), n.op_type()) ==
                  pass_ops.end() ||
              !ops.count(n.op_type())) {
            continue;
          }
          if (out_to_in) {
            if (n.output_size() == 0 || !has_qdq.count(n.output(0))) continue;
            const int count = n.op_type() == "Concat"
                                  ? n.input_size()
                                  : std::min(1, n.input_size());
            for (int k = 0; k < count; ++k) {
              changed = copy(n.output(0), n.input(k)) || changed;
            }
          } else if (n.input_size() && has_qdq.count(n.input(0))) {
            for (const auto& o : n.output()) {
              changed = copy(n.input(0), o) || changed;
            }
          }
        }
      }
      qp_history.push_back(qp_);
      if (!changed) break;
    }
  } else if (o_.adjust_bias_scale.value_or(false)) {
    qp_history.push_back(qp_);
  }
  if (o_.adjust_bias_scale.has_value() && !*o_.adjust_bias_scale) {
    qp_history.resize(1);
  }

  for (const auto& op : m_.opset_import()) {
    if (op.domain() == "" || op.domain() == "ai.onnx") {
      opset_ = op.version();
      break;
    }
  }
  if (o_.per_channel && opset_ < 13) {
    throw std::invalid_argument(
        "Per-Channel support with QDQ format requires onnx opset version 13 "
        "or above.");
  }
  const std::string qdq_domain = DomainOf(o_.activation_dtype);
  {
    bool need = !DomainOf(o_.activation_dtype).empty() ||
                !DomainOf(o_.weight_dtype).empty();
    for (const auto& [t, d] : qdt_) need = need || !DomainOf(d).empty();
    bool has = false;
    for (const auto& op : m_.opset_import()) {
      has = has || op.domain() == "com.microsoft";
    }
    if (need && !has) {
      auto* op = m_.add_opset_import();
      op->set_domain("com.microsoft");
      op->set_version(1);
    }
  }

  // Activation Q -> DQ pairs
  std::unordered_map<std::string, std::string> rename;
  std::unordered_map<std::string, std::pair<std::string, std::string>>
      shared_init_names;
  std::unordered_map<std::string, std::string> fake_roots;
  if (o_.fake_weight_dtype) {
    if (!o_.fake_weight_attributes_json.empty()) {
      const auto parsed = json::Parse(o_.fake_weight_attributes_json);
      for (const auto& [op, attrs] :
           parsed.AsObject("fake_weight_attributes")) {
        auto& dst = fake_attrs_[op];
        for (const auto& [k, v] : attrs.AsObject("fake_weight_attributes")) {
          dst[k] = AttrFromJson(v, op + "." + k);
        }
      }
    }
    // quark_fakequant_graph._refine_axes(m, floats, inits)
    for (const auto& t : floats_) {
      fake_axes_[t] = inits_.count(t) && Init(t).dims_size() <= 1 ? 0 : 1;
    }
    for (const auto& n : g.node()) {
      if (n.op_type() == "MatMul" && n.input_size() == 2) {
        const std::string &a = n.input(0), &b = n.input(1);
        if (floats_.count(a)) {
          const int64_t ax = inits_.count(a) && Init(a).dims_size()
                                 ? Init(a).dims_size() - 1
                                 : -1;
          fake_axes_[a] = ax;
          if (floats_.count(Out0(n))) fake_axes_[Out0(n)] = ax;
        }
        if (floats_.count(b)) {
          fake_axes_[b] = inits_.count(b) && Init(b).dims_size()
                              ? Init(b).dims_size() - 2
                              : -2;
        }
      } else if (n.op_type() == "Gemm" && n.input_size() >= 2) {
        if (floats_.count(n.input(0))) {
          fake_axes_[n.input(0)] = AttrInt(n, "transA", 0) ? 0 : 1;
        }
        if (floats_.count(n.input(1))) {
          fake_axes_[n.input(1)] = AttrInt(n, "transB", 0) ? 1 : 0;
        }
      } else if (n.op_type() == "Softmax" && n.input_size() &&
                 floats_.count(n.input(0))) {
        fake_axes_[n.input(0)] = AttrInt(n, "axis", -1);
      }
    }
    // _Plan.share_roots over the marked tensors, kept when the root is a
    // constant
    StrSet skipped = skip_;
    skipped.insert(exclude_nodes_.begin(), exclude_nodes_.end());
    StrSet qset(acts_.begin(), acts_.end());
    for (int i : qnodes_) {
      for (const auto& x : g.node(i).input()) {
        if (inits_.count(x) && floats_.count(x)) qset.insert(x);
      }
    }
    static const StrSet kSharingOps = {"Reshape",   "Transpose", "Squeeze",
                                       "Unsqueeze", "Resize",    "MaxPool",
                                       "Split",     "Gather"};
    std::unordered_map<std::string, std::string> roots;
    for (const auto& n : g.node()) {
      const std::string key = n.name().empty() ? Out0(n) : n.name();
      if (kSharingOps.count(n.op_type()) && n.input_size() &&
          qset.count(n.input(0)) && !skipped.count(key) &&
          (!op_types_ || op_types_->count(n.op_type()))) {
        for (const auto& o : n.output()) {
          if (qset.count(o)) {
            auto r = roots.find(n.input(0));
            roots[o] = r == roots.end() ? n.input(0) : r->second;
          }
        }
      }
    }
    for (const auto& [t, root] : roots) {
      if (inits_.count(root)) fake_roots[t] = root;
    }
  }
  for (const auto& a : acts_) {
    if (!qp_.count(a)) continue;
    auto fr = fake_roots.find(a);
    if (fr != fake_roots.end()) {
      const std::string source = a + "/f";
      rename[a] = source;
      if (IsHalfDtype(*o_.fake_weight_dtype)) {
        auto [pair, extra] = MakeHalfPair(source, a, a, fr->second);
        for (auto& n : pair) act_nodes_.push_back(std::move(n));
        for (auto& t : extra) new_inits_.push_back(std::move(t));
      } else {
        act_nodes_.push_back(MakeFakeNode(source, a, 1, a + "/DQ"));
      }
      continue;
    }
    const QP v = qp_.at(a);
    const std::string dom = DomainOf(qdt_.at(a));
    auto rit = share_root_.find(a);
    const std::string root = rit == share_root_.end() ? a : rit->second;
    auto root_qp = qp_.find(root);
    const bool same = root_qp != qp_.end() && root_qp->second == v;
    std::string sn, zn;
    if (root != a && same && shared_init_names.count(root)) {
      std::tie(sn, zn) = shared_init_names.at(root);
    } else {
      sn = AddF32(Fresh(a) + "/scale", {}, {static_cast<float>(v.scale)});
      const DType& d = DTypeOf(qdt_.at(a));
      zn = AddInts(Fresh(a) + "/zp", {}, d.elem, {v.zp});
      if (same) shared_init_names.emplace(root, std::make_pair(sn, zn));
    }
    const std::string q_out = a + "/q";
    if (graph_inputs_.count(a)) {
      const std::string dq_out = a + "/dq";
      for (int c : Consumers(a)) {
        auto* cn = g.mutable_node(c);
        for (int k = 0; k < cn->input_size(); ++k) {
          if (cn->input(k) == a) cn->set_input(k, dq_out);
        }
      }
      act_nodes_.push_back(
          MakeNode("QuantizeLinear", {a, sn, zn}, {q_out}, a + "/Q", dom));
      act_nodes_.push_back(MakeNode("DequantizeLinear", {q_out, sn, zn},
                                    {dq_out}, a + "/DQ", dom));
    } else {
      const std::string pre = a + "/f";
      rename[a] = pre;
      act_nodes_.push_back(
          MakeNode("QuantizeLinear", {pre, sn, zn}, {q_out}, a + "/Q", dom));
      act_nodes_.push_back(
          MakeNode("DequantizeLinear", {q_out, sn, zn}, {a}, a + "/DQ", dom));
    }
  }

  // Mixed 8/16-bit activations: re-quantize an input of the other dtype
  std::map<std::pair<std::string, std::string>, std::string> converted;
  StrSet acts_set(acts_.begin(), acts_.end());
  acts_set.insert(graph_inputs_.begin(), graph_inputs_.end());
  std::vector<std::string> act_extra;
  if (o_.convert_inputs) {
    for (int i : qnodes_) {
      if (removed[i]) continue;
      auto* n = g.mutable_node(i);
      const std::string* out0 = nullptr;
      for (const auto& o : n->output()) {
        if (qdt_.count(o)) {
          out0 = &o;
          break;
        }
      }
      if (out0 == nullptr) continue;
      const std::string node_dt = qdt_.at(*out0);
      for (int k = 0; k < n->input_size(); ++k) {
        const std::string x = n->input(k);
        std::string src = x;
        if (x.size() >= 3 && x.compare(x.size() - 3, 3, "/dq") == 0 &&
            graph_inputs_.count(x.substr(0, x.size() - 3))) {
          src = x.substr(0, x.size() - 3);
        }
        if (!qdt_.count(src) || !acts_set.count(src) ||
            qdt_.at(src) == node_dt ||
            (n->op_type() == "GridSample" && k == 1)) {
          continue;
        }
        const auto ckey = std::make_pair(src, node_dt);
        if (!converted.count(ckey)) {
          const std::string c = src + "/as_" + node_dt;
          const DType& d = DTypeOf(node_dt);
          const auto& r = ranges_.at(src);
          const QP cv =
              QParams(r.first, r.second, d.qmin, d.qmax, sym_, p2_, p2_search_);
          if (!qp_.count(c)) qp_order_.push_back(c);
          qp_[c] = cv;
          qdt_[c] = node_dt;
          const std::string sn =
              AddF32(Fresh(c) + "/scale", {}, {static_cast<float>(cv.scale)});
          const std::string zn = AddInts(Fresh(c) + "/zp", {}, d.elem, {cv.zp});
          const std::string dom = DomainOf(node_dt);
          act_nodes_.push_back(MakeNode("QuantizeLinear", {x, sn, zn},
                                        {c + "/q"}, c + "/Q", dom));
          act_nodes_.push_back(MakeNode("DequantizeLinear", {c + "/q", sn, zn},
                                        {c}, c + "/DQ", dom));
          converted[ckey] = c;
          act_extra.push_back(c);
        }
        n->set_input(k, converted.at(ckey));
      }
    }
  }

  // Constant inputs of quantized nodes that form a real QDQ unit
  std::unordered_map<std::string, std::string> cache;
  StrSet act_set(acts_.begin(), acts_.end());
  act_set.insert(act_extra.begin(), act_extra.end());
  std::unordered_map<int, std::vector<std::string>> before;
  for (int i : qnodes_) {
    before[i] = std::vector<std::string>(g.node(i).input().begin(),
                                         g.node(i).input().end());
  }
  for (int i : qnodes_) {
    if (removed[i]) continue;
    auto* n = g.mutable_node(i);
    const std::string op = n->op_type();
    double gemm_beta = 1.0;
    if (o_.ort_gemm_beta && op == "Gemm" && n->input_size() == 3 &&
        inits_.count(n->input(2))) {
      for (auto& a : *n->mutable_attribute()) {
        if (a.name() == "beta") {
          gemm_beta = static_cast<double>(a.f());
          a.set_f(1.0f);
        }
      }
    }
    bool slope_only = false;
    {
      bool all = true;
      for (const auto& x : DataInputs(*n, &inits_)) {
        if (floats_.count(x) && !inits_.count(x) &&
            !(act_set.count(x) && qp_.count(x))) {
          all = false;
          break;
        }
      }
      if (!all) {
        if (!(o_.quantize_prelu_slope && op == "PRelu")) continue;
        slope_only = true;
      }
    }
    const auto data_list = DataInputs(*n, &inits_);
    const StrSet data(data_list.begin(), data_list.end());
    const std::vector<std::string> inputs(n->input().begin(), n->input().end());
    const bool bias_op = kBiasOps.count(op) ||
                         (op == "InstanceNormalization" && o_.int8_constants);
    for (int k = 0; k < static_cast<int>(inputs.size()); ++k) {
      const std::string& x = inputs[k];
      if (slope_only && k != 1) continue;
      if (quark_rules && !o_.quantize_prelu_slope && op == "PRelu" && k == 1) {
        continue;
      }
      if (!o_.quantize_bias && k == 2 && bias_op) continue;
      if (!inits_.count(x) || !data.count(x)) continue;
      const auto& t = Init(x);
      if (t.data_type() != onnx::TensorProto::FLOAT &&
          t.data_type() != onnx::TensorProto::FLOAT16) {
        continue;
      }
      const std::vector<float> w = ReadF32(t);
      const std::vector<int64_t> dims = DimsOf(t);
      if (o_.fake_weight_dtype &&
          !(o_.fake_int32_bias && k == 2 &&
            (kBiasOps.count(op) || op == "InstanceNormalization"))) {
        n->set_input(k, FakeConstant(x));
        continue;
      }
      if (kWeightAxisOps.count(op) && k == 1) {
        const std::optional<int64_t> axis =
            o_.per_channel ? WeightAxis(*n, dims.size()) : std::nullopt;
        const std::string key =
            Join3("w", x, axis ? std::to_string(*axis) : "None");
        if (!cache.count(key)) cache[key] = WeightDq(x, w, dims, axis);
        n->set_input(k, cache.at(key));
      } else if (bias_op && k == 2 && dims.size() == 1 && o_.int8_bias) {
        const std::string key = Join3("b8", x, "None");
        if (!cache.count(key)) {
          cache[key] = Int8TensorDq(x, w, dims, o_.per_channel);
        }
        n->set_input(k, cache.at(key));
      } else if (bias_op && k == 2 && dims.size() == 1) {
        const std::string bkey = Join3("b32", x, "");
        if (cache.count(bkey)) {
          n->set_input(k, cache.at(bkey));
          continue;
        }
        const std::string w_dq = n->input(1);
        const auto sx = ActScale(n->input(0), qp_history[0]);
        std::optional<std::string> w_scale_name;
        if (w_dq.size() >= 3 && w_dq.compare(w_dq.size() - 3, 3, "/dq") == 0) {
          w_scale_name = w_dq.substr(0, w_dq.size() - 3) + "/scale";
        }
        const onnx::TensorProto* ws_t = nullptr;
        if (w_scale_name) {
          for (const auto& nt : new_inits_) {
            if (nt.name() == *w_scale_name) {
              ws_t = &nt;
              break;
            }
          }
        }
        if (!sx || ws_t == nullptr) continue;
        const bool ws_half = ws_t->data_type() == onnx::TensorProto::FLOAT16;
        const std::vector<float> ws_raw = ReadF32(*ws_t);
        const bool per_tensor = ws_raw.size() == 1;
        if (!per_tensor && ws_raw.size() != w.size()) {
          throw std::invalid_argument(
              "operands could not be broadcast together (bias " + x + ")");
        }
        std::vector<float> ws(w.size());
        for (size_t j = 0; j < w.size(); ++j)
          ws[j] = ws_raw[per_tensor ? 0 : j];
        std::vector<float> s(w.size());
        for (size_t j = 0; j < w.size(); ++j) {
          // a Python float times a float32 (float16) array: computed in the
          // array's dtype
          s[j] = ws_half ? F16(static_cast<double>(F16(*sx) * ws[j]))
                         : static_cast<float>(*sx) * ws[j];
          if (gemm_beta != 1.0) s[j] = s[j] * static_cast<float>(gemm_beta);
          s[j] = NpMaximum(s[j], static_cast<float>(1e-30));
        }
        std::vector<int64_t> q(w.size());
        for (size_t j = 0; j < w.size(); ++j) {
          double v =
              RoundEven(static_cast<double>(w[j]) / static_cast<double>(s[j]));
          v = std::min(std::max(v, -2147483648.0), 2147483647.0);
          q[j] = static_cast<int32_t>(v);
        }
        for (size_t h = 1; h < qp_history.size(); ++h) {
          const auto sxi = ActScale(n->input(0), qp_history[h]);
          if (!sxi) break;
          std::vector<float> prod(w.size());
          bool all_differ = true;
          for (size_t j = 0; j < w.size(); ++j) {
            prod[j] = o_.quark_fp16
                          ? F16(static_cast<double>(F16(*sxi) * F16(ws[j])))
                          : static_cast<float>(*sxi) * ws[j];
            all_differ = all_differ && prod[j] != s[j];
          }
          if (all_differ) {
            for (size_t j = 0; j < w.size(); ++j) {
              const float ratio = prod[j] / s[j];
              q[j] = static_cast<int32_t>(static_cast<double>(q[j]) /
                                          static_cast<double>(ratio));
            }
            s = prod;
          }
        }
        const std::string base = Fresh(x);
        AddInts(base + "/int32", dims, onnx::TensorProto::INT32, q);
        if (per_tensor) {
          AddF32(base + "/scale", {1}, {s[0]});
          AddInts(base + "/zp", {}, onnx::TensorProto::INT32, {0});
        } else {
          AddF32(base + "/scale", dims, s);
          AddInts(base + "/zp", dims, onnx::TensorProto::INT32,
                  std::vector<int64_t>(s.size(), 0));
        }
        const std::string out =
            DqNode(base, base + "/int32",
                   per_tensor ? std::nullopt : std::optional<int64_t>(0),
                   std::nullopt);
        cache[bkey] = out;
        n->set_input(k, out);
      } else if (o_.int8_constants &&
                 !(o_.align_eltwise_dtype && kEltwiseOps.count(op))) {
        const std::string key = Join3("c8", x, "None");
        if (!cache.count(key)) {
          cache[key] =
              Int8TensorDq(x, w, dims,
                           o_.per_channel && o_.prelu_slope_per_row && !p2_ &&
                               op == "PRelu" && dims.size() > 1);
        }
        n->set_input(k, cache.at(key));
      } else {
        const std::string key = Join3("c", x, "None");
        if (!cache.count(key)) {
          const QP cv = QParams(static_cast<double>(NpMin(w)),
                                static_cast<double>(NpMax(w)), act_.qmin,
                                act_.qmax, o_.weight_symmetric, p2_);
          const float sf = static_cast<float>(cv.scale);
          const float lo = static_cast<float>(std::max(act_.qmin, -act_.qmax));
          const float hi = static_cast<float>(act_.qmax);
          std::vector<int64_t> q(w.size());
          for (size_t j = 0; j < w.size(); ++j) {
            q[j] = static_cast<int64_t>(ClipF(
                RoundEvenF(w[j] / sf) + static_cast<float>(cv.zp), lo, hi));
          }
          const std::string base = Fresh(x);
          AddInts(base + "/q", dims, act_.elem, q);
          AddF32(base + "/scale", {}, {sf});
          AddInts(base + "/zp", {}, act_.elem, {cv.zp});
          cache[key] = DqNode(base, base + "/q", std::nullopt, qdq_domain);
        }
        n->set_input(k, cache.at(key));
      }
    }
  }

  // a quantized constant is replaced by its DQ in every node that reads it
  std::unordered_map<std::string, std::string> const_dq;
  for (int i : qnodes_) {
    const auto& b = before.at(i);
    const auto& n = g.node(i);
    for (size_t k = 0; k < b.size(); ++k) {
      if (inits_.count(b[k]) && n.input(static_cast<int>(k)) != b[k]) {
        const_dq.emplace(b[k], n.input(static_cast<int>(k)));
      }
    }
  }
  if (!const_dq.empty()) {
    for (auto& n : *g.mutable_node()) {
      for (int k = 0; k < n.input_size(); ++k) {
        auto it = const_dq.find(n.input(k));
        if (it != const_dq.end()) n.set_input(k, it->second);
      }
    }
  }
  for (auto& n : *g.mutable_node()) {
    for (int k = 0; k < n.output_size(); ++k) {
      auto it = rename.find(n.output(k));
      if (it != rename.end()) n.set_output(k, it->second);
    }
  }
  google::protobuf::RepeatedPtrField<onnx::NodeProto> nodes;
  for (int i = 0; i < num_nodes; ++i) {
    if (!removed[i]) *nodes.Add() = std::move(*g.mutable_node(i));
  }
  for (auto& n : act_nodes_) *nodes.Add() = std::move(n);
  g.mutable_node()->Swap(&nodes);
  for (auto& t : new_inits_) *g.add_initializer() = std::move(t);
  StrSet used(graph_outputs_.begin(), graph_outputs_.end());
  for (const auto& n : g.node())
    used.insert(n.input().begin(), n.input().end());
  google::protobuf::RepeatedPtrField<onnx::TensorProto> kept;
  for (auto& t : *g.mutable_initializer()) {
    if (used.count(t.name())) *kept.Add() = std::move(t);
  }
  g.mutable_initializer()->Swap(&kept);
  g.clear_value_info();
  Toposort(&g);
  return std::move(m_);
}

}  // namespace

onnx::ModelProto QuantizeFullQdq(const onnx::ModelProto& model,
                                 const FullQdqRanges& ranges,
                                 const FullQdqOptions& options,
                                 std::vector<std::string>* warnings) {
  FullQdq q(model, options);
  return q.Run(ranges, warnings);
}

std::vector<std::string> ListFullQdqActivations(const onnx::ModelProto& model,
                                                const FullQdqOptions& options,
                                                onnx::ModelProto* prepared) {
  FullQdq q(model, options);
  if (prepared) *prepared = q.model();
  return q.acts();
}

// ---------------------------------------------------------------------------
// quantized_io / sampling_coordinate_tensors

namespace {

std::string NpDtypeName(int32_t elem) {
  switch (elem) {
    case onnx::TensorProto::UINT8:
      return "uint8";
    case onnx::TensorProto::INT8:
      return "int8";
    case onnx::TensorProto::UINT16:
      return "uint16";
    case onnx::TensorProto::INT16:
      return "int16";
    case onnx::TensorProto::INT32:
      return "int32";
    case onnx::TensorProto::UINT32:
      return "uint32";
    case onnx::TensorProto::INT64:
      return "int64";
    case onnx::TensorProto::UINT64:
      return "uint64";
    case onnx::TensorProto::FLOAT:
      return "float32";
    case onnx::TensorProto::FLOAT16:
      return "float16";
    case onnx::TensorProto::DOUBLE:
      return "float64";
    case onnx::TensorProto::BOOL:
      return "bool";
    default:
      throw std::invalid_argument("quantized_io: unsupported zero point type");
  }
}

// helper.make_tensor_type_proto(elem, dims) with dims the original dims
// (dim_value if set, else dim_param -- "" when neither)
void SetTensorType(onnx::ValueInfoProto* vi, int32_t elem,
                   const std::vector<onnx::TensorShapeProto_Dimension>& dims) {
  onnx::TypeProto t;
  auto* tt = t.mutable_tensor_type();
  tt->set_elem_type(elem);
  auto* shape = tt->mutable_shape();
  for (const auto& d : dims) {
    auto* nd = shape->add_dim();
    if (d.has_dim_value()) {
      nd->set_dim_value(d.dim_value());
    } else {
      nd->set_dim_param(d.dim_param());
    }
  }
  *vi->mutable_type() = std::move(t);
}

}  // namespace

onnx::ModelProto QuantizedIo(
    const onnx::ModelProto& model,
    const std::optional<std::vector<std::string>>& inputs,
    const std::optional<std::vector<std::string>>& outputs,
    const std::vector<std::string>& nhwc_inputs,
    std::vector<QuantizedIoEntry>* info) {
  onnx::ModelProto m = model;
  auto* g = m.mutable_graph();
  std::unordered_map<std::string, int> inits;
  for (int i = 0; i < g->initializer_size(); ++i) {
    inits[g->initializer(i).name()] = i;
  }
  auto init = [&](const std::string& name) -> const onnx::TensorProto& {
    auto it = inits.find(name);
    if (it == inits.end()) {
      throw std::invalid_argument("quantized_io: " + PyRepr(name) +
                                  " is not an initializer");
    }
    return g->initializer(it->second);
  };
  std::unordered_map<std::string, std::vector<int>> consumers;
  std::unordered_map<std::string, int> producer;
  for (int i = 0; i < g->node_size(); ++i) {
    for (const auto& x : g->node(i).input()) consumers[x].push_back(i);
    for (const auto& o : g->node(i).output()) producer[o] = i;
  }
  const StrSet nhwc = ToSet(nhwc_inputs);
  std::vector<QuantizedIoEntry> entries;
  std::vector<bool> remove(g->node_size(), false);
  std::vector<onnx::NodeProto> extra_nodes;
  auto wanted = [](const std::optional<std::vector<std::string>>& l,
                   const std::string& n) {
    return !l || std::find(l->begin(), l->end(), n) != l->end();
  };
  for (auto& vi : *g->mutable_input()) {
    if (!wanted(inputs, vi.name())) continue;
    const auto& cs = consumers[vi.name()];
    if (cs.size() != 1 || g->node(cs[0]).op_type() != "QuantizeLinear")
      continue;
    const int qi = cs[0];
    const auto q = g->node(qi);
    const auto& zt = init(q.input(2));
    QuantizedIoEntry e;
    e.tensor = vi.name();
    const auto sv = ReadNumeric(init(q.input(1)));
    const auto zv = ReadNumeric(zt);
    if (sv.size() != 1 || zv.size() != 1) {
      throw std::invalid_argument(
          "quantized_io: only size-1 arrays can be converted to Python "
          "scalars");
    }
    e.scale = sv[0];
    e.zero_point = static_cast<int64_t>(zv[0]);
    e.dtype = NpDtypeName(zt.data_type());
    remove[qi] = true;
    std::vector<onnx::TensorShapeProto_Dimension> dims(
        vi.type().tensor_type().shape().dim().begin(),
        vi.type().tensor_type().shape().dim().end());
    if (nhwc.count(vi.name())) {
      if (dims.size() != 4) throw std::invalid_argument(vi.name());
      e.nhwc = true;
      dims = {dims[0], dims[2], dims[3], dims[1]};
      auto t = MakeNode("Transpose", {vi.name()}, {q.output(0)},
                        vi.name() + "/to_nchw");
      auto* a = t.add_attribute();
      a->set_name("perm");
      for (int64_t p : {0, 3, 1, 2}) a->add_ints(p);
      a->set_type(onnx::AttributeProto::INTS);
      extra_nodes.push_back(std::move(t));
    } else {
      for (int c : consumers[q.output(0)]) {
        auto* cn = g->mutable_node(c);
        for (int k = 0; k < cn->input_size(); ++k) {
          if (cn->input(k) == q.output(0)) cn->set_input(k, vi.name());
        }
      }
    }
    SetTensorType(&vi, zt.data_type(), dims);
    entries.push_back(e);
  }
  for (auto& vi : *g->mutable_output()) {
    if (!wanted(outputs, vi.name())) continue;
    auto pit = producer.find(vi.name());
    if (pit == producer.end()) continue;
    const int di = pit->second;
    if (g->node(di).op_type() != "DequantizeLinear" ||
        !consumers[vi.name()].empty()) {
      continue;
    }
    const auto dq = g->node(di);
    const auto& zt = init(dq.input(2));
    if (zt.dims_size() != 0) continue;
    QuantizedIoEntry e;
    e.tensor = vi.name();
    const auto sv = ReadNumeric(init(dq.input(1)));
    if (sv.size() != 1) {
      throw std::invalid_argument(
          "quantized_io: only size-1 arrays can be converted to Python "
          "scalars");
    }
    e.scale = sv[0];
    e.zero_point = static_cast<int64_t>(ReadNumeric(zt).at(0));
    e.dtype = NpDtypeName(zt.data_type());
    remove[di] = true;
    const std::string q_out = dq.input(0);
    for (int i = 0; i < g->node_size(); ++i) {
      auto* n = g->mutable_node(i);
      for (int k = 0; k < n->output_size(); ++k) {
        if (n->output(k) == q_out) n->set_output(k, vi.name());
      }
      for (int k = 0; k < n->input_size(); ++k) {
        if (n->input(k) == q_out && i != di) n->set_input(k, vi.name());
      }
    }
    std::vector<onnx::TensorShapeProto_Dimension> dims(
        vi.type().tensor_type().shape().dim().begin(),
        vi.type().tensor_type().shape().dim().end());
    SetTensorType(&vi, zt.data_type(), dims);
    entries.push_back(e);
  }
  google::protobuf::RepeatedPtrField<onnx::NodeProto> nodes;
  for (int i = 0; i < g->node_size(); ++i) {
    if (!remove[i]) *nodes.Add() = std::move(*g->mutable_node(i));
  }
  for (auto& n : extra_nodes) *nodes.Add() = std::move(n);
  g->mutable_node()->Swap(&nodes);
  Toposort(g);
  if (info) *info = std::move(entries);
  return m;
}

std::vector<std::string> SamplingCoordinateTensors(
    const onnx::ModelProto& model,
    const std::vector<std::string>& stop_op_types) {
  const auto& g = model.graph();
  std::unordered_map<std::string, int> producer;
  for (int i = 0; i < g.node_size(); ++i) {
    for (const auto& o : g.node(i).output()) producer[o] = i;
  }
  StrSet inits;
  for (const auto& t : g.initializer()) inits.insert(t.name());
  const StrSet stop = ToSet(stop_op_types);
  std::vector<std::string> out;
  std::vector<std::string> todo;
  for (const auto& n : g.node()) {
    if (n.op_type() == "GridSample") todo.push_back(n.input(1));
  }
  while (!todo.empty()) {
    const std::string t = todo.back();
    todo.pop_back();
    if (std::find(out.begin(), out.end(), t) != out.end() || inits.count(t) ||
        t.empty()) {
      continue;
    }
    out.push_back(t);
    auto it = producer.find(t);
    if (it == producer.end()) continue;
    const auto& p = g.node(it->second);
    if (stop.count(p.op_type()) || kNeverQuantized.count(p.op_type())) continue;
    for (const auto& x : DataInputs(p, nullptr)) todo.push_back(x);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Registration

namespace {

const char* kQuarkProducersJson =
    "[\"Conv\",\"Add\",\"MaxPool\",\"AveragePool\",\"GlobalAveragePool\","
    "\"MatMul\",\"Gemm\",\"ConvTranspose\"]";

std::vector<PassOptionSpec> FullQdqOptionSpecs() {
  using T = PassOptionType;
  return {
      OptString("activation_dtype", "uint8",
                "\"uint8\", \"uint16\", \"int8\" or \"int16\""),
      OptBool("per_channel", true, "per-output-channel weights"),
      Opt("op_types", T::kStringList, "null",
          "only quantize nodes of these op types (null: all)"),
      Opt("exclude_op_types", T::kStringList, "[]", "never quantized op types"),
      Opt("exclude_nodes", T::kStringList, "[]",
          "node names (or first-output names) kept in float"),
      Opt("skip_nodes", T::kStringList, "[]",
          "node names (or first-output names) treated as outside op_types"),
      OptBool("fold_relu", true, "fold a Relu into its producer's output Q"),
      Opt("tensor_dtypes", T::kStringPairList, "[]",
          "per-activation dtype overrides [[tensor, dtype], ...]"),
      Opt("symmetric_activations", T::kBool, "null",
          "centred zero points (null: on for signed dtypes)"),
      OptBool("power_of_two", false, "power-of-two scales"),
      OptString("weight_dtype", "int8", "\"int8\", \"int16\" or \"uint8\""),
      OptBool("convert_inputs", true,
              "re-quantize an input of the other 8/16-bit dtype"),
      OptString("pof2_mode", "ceil", "\"ceil\" or \"minmse\""),
      OptBool("int8_bias", false, "int8 per-tensor biases instead of int32"),
      OptBool("int8_constants", false,
              "other constants as symmetric int8 like weights"),
      OptBool("reduce_range", false, "Quark's reduced weight code range"),
      OptBool("softmax_unit_range", false, "Softmax outputs get (0, 1)"),
      OptBool("align_eltwise_dtype", false, "Quark's AlignEltwiseQuantType"),
      OptBool("ort_gemm_beta", false, "move a Gemm's beta into its bias scale"),
      OptBool("prelu_slope_per_row", false, "per-row PRelu slope scales"),
      OptBool("excluded_nodes_stay_float", true,
              "an excluded node that would form a QDQ unit stays float"),
      Opt("adjust_bias_scale", T::kBool, "null",
          "Quark's adjust_bias_scale (null: after align_ops rounds only)"),
      Opt("tensor_symmetric", T::kStringPairList, "[]",
          "per-activation symmetric overrides [[tensor, \"true\"|\"false\"]]"),
      Opt("remove_qdq_after", T::kStringList, "null",
          "Quark's remove-Q/DQ-before-activation consumer op types"),
      Opt("remove_qdq_producers", T::kStringList, kQuarkProducersJson,
          "producer op types of remove_qdq_after"),
      Opt("fold_activation", T::kBool, "null",
          "drop a Relu / Clip after a quantized producer"),
      OptBool("adjust_activation_ranges", false,
              "a Relu / Clip input takes its output's range"),
      OptBool("quantize_prelu_slope", false,
              "quantize a PRelu slope even with a float input"),
      Opt("align_ops", T::kStringList, "[]", "Quark's Align* op types"),
      Opt("unshared_ops", T::kStringList, "[]",
          "data-movement ops calibrating their own output"),
      OptBool("quantize_bias", true, "quantize Conv / Gemm biases"),
      OptBool("weight_symmetric", true, "symmetric weights"),
      Opt("shared_ops", T::kStringList, "[]",
          "further ops whose output shares the input's parameters"),
      OptBool("float_clamp_input", false,
              "leave a producer's output float before an unquantized clamp"),
      Opt("contrib_ops", T::kStringList, "[]",
          "com.microsoft op types quantized like the ai.onnx ones"),
      OptBool("keep_constants", false, "keep every Constant node"),
      Opt("keep_constant_names", T::kStringList, "[]",
          "keep the Constant nodes producing these tensors"),
      Opt("fake_weight_dtype", T::kString, "null",
          "Quark fake-quant format of the constants (bfp16, mx6, float16, "
          "...)"),
      OptString("fake_weight_attributes", "",
                "JSON {op_type: {attr: value}} overriding the fake-quant "
                "node attributes"),
      OptBool("fake_int32_bias", false, "int32 biases next to fake weights"),
      OptBool("quark_fp16", false, "Quark's float16 scale arithmetic"),
  };
}

std::optional<bool> OptionalBool(const PassArgs& a, const std::string& name) {
  if (!a.Has(name)) return std::nullopt;
  return a.GetBool(name);
}

FullQdqOptions OptionsFromArgs(const PassArgs& a) {
  FullQdqOptions o;
  o.activation_dtype = a.GetString("activation_dtype");
  o.per_channel = a.GetBool("per_channel");
  if (a.Has("op_types")) o.op_types = a.GetStringList("op_types");
  o.exclude_op_types = a.GetStringList("exclude_op_types");
  o.exclude_nodes = a.GetStringList("exclude_nodes");
  o.skip_nodes = a.GetStringList("skip_nodes");
  o.fold_relu = a.GetBool("fold_relu");
  for (const auto& [k, v] : a.GetStringPairList("tensor_dtypes")) {
    o.tensor_dtypes[k] = v;
  }
  o.symmetric_activations = OptionalBool(a, "symmetric_activations");
  o.power_of_two = a.GetBool("power_of_two");
  o.weight_dtype = a.GetString("weight_dtype");
  o.convert_inputs = a.GetBool("convert_inputs");
  o.pof2_mode = a.GetString("pof2_mode");
  o.int8_bias = a.GetBool("int8_bias");
  o.int8_constants = a.GetBool("int8_constants");
  o.reduce_range = a.GetBool("reduce_range");
  o.softmax_unit_range = a.GetBool("softmax_unit_range");
  o.align_eltwise_dtype = a.GetBool("align_eltwise_dtype");
  o.ort_gemm_beta = a.GetBool("ort_gemm_beta");
  o.prelu_slope_per_row = a.GetBool("prelu_slope_per_row");
  o.excluded_nodes_stay_float = a.GetBool("excluded_nodes_stay_float");
  o.adjust_bias_scale = OptionalBool(a, "adjust_bias_scale");
  for (const auto& [k, v] : a.GetStringPairList("tensor_symmetric")) {
    if (v == "true" || v == "1" || v == "True") {
      o.tensor_symmetric[k] = true;
    } else if (v == "false" || v == "0" || v == "False") {
      o.tensor_symmetric[k] = false;
    } else {
      throw std::invalid_argument("tensor_symmetric: " + PyRepr(v) +
                                  " is not \"true\" or \"false\"");
    }
  }
  if (a.Has("remove_qdq_after")) {
    o.remove_qdq_after = a.GetStringList("remove_qdq_after");
  }
  o.remove_qdq_producers = a.GetStringList("remove_qdq_producers");
  o.fold_activation = OptionalBool(a, "fold_activation");
  o.adjust_activation_ranges = a.GetBool("adjust_activation_ranges");
  o.quantize_prelu_slope = a.GetBool("quantize_prelu_slope");
  o.align_ops = a.GetStringList("align_ops");
  o.unshared_ops = a.GetStringList("unshared_ops");
  o.quantize_bias = a.GetBool("quantize_bias");
  o.weight_symmetric = a.GetBool("weight_symmetric");
  o.shared_ops = a.GetStringList("shared_ops");
  o.float_clamp_input = a.GetBool("float_clamp_input");
  o.contrib_ops = a.GetStringList("contrib_ops");
  o.keep_all_constants = a.GetBool("keep_constants");
  o.keep_constant_names = a.GetStringList("keep_constant_names");
  o.fake_weight_dtype = a.GetOptionalString("fake_weight_dtype");
  o.fake_weight_attributes_json = a.GetString("fake_weight_attributes");
  o.fake_int32_bias = a.GetBool("fake_int32_bias");
  o.quark_fp16 = a.GetBool("quark_fp16");
  return o;
}

json::Value NamesJson(const std::vector<std::string>& names) {
  std::vector<json::Value> arr;
  for (const auto& n : names) arr.push_back(json::Value::String(n));
  return json::Value::Array(std::move(arr));
}

}  // namespace

void RegisterFullQdqPasses() {
  {
    PassInfo p;
    p.name = "quantize_full_qdq";
    p.category = "quantization";
    p.description =
        "Whole-graph static QDQ quantization for NPU backends (QNN HTP, AMD "
        "Quark NPU presets): every float activation touching a quantized "
        "node gets a Q -> DQ pair from its calibrated range, "
        "Conv/ConvTranspose/Gemm/MatMul weights become int8 (per output "
        "channel), biases int32 at input_scale * weight_scale, data-movement "
        "ops share their input's parameters, Relu is folded into the "
        "producer's quantizer, plus AMD Quark's placement options. `ranges` "
        "({tensor: [min, max]}) must cover list_full_qdq_activations "
        "(calibrate the model that pass returns). info: {warnings}. Port of "
        "onnxsim/full_qdq.py quantize_full_qdq.";
    p.options = FullQdqOptionSpecs();
    p.options.insert(p.options.begin(),
                     Opt("ranges", PassOptionType::kRangeMap, "{}",
                         "calibrated {tensor: [min, max]}"));
    p.run = [](const PassArgs& a) {
      const auto opts = OptionsFromArgs(a);
      FullQdqRanges ranges;
      for (const auto& [k, v] : a.GetRangeMapF64("ranges")) ranges[k] = v;
      std::vector<std::string> warnings;
      PassResult r;
      r.model = QuantizeFullQdq(a.model(0), ranges, opts, &warnings);
      r.info.MutableObject()["warnings"] = NamesJson(warnings);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "list_full_qdq_activations";
    p.category = "analysis";
    p.description =
        "The activations quantize_full_qdq (same options) needs a calibrated "
        "range for, in its order. Returns the model as quantize_full_qdq "
        "calibrates it (Constant nodes folded per keep_constants, shapes "
        "inferred). info: {names}. Part of the port of onnxsim/full_qdq.py.";
    p.options = FullQdqOptionSpecs();
    p.run = [](const PassArgs& a) {
      const auto opts = OptionsFromArgs(a);
      PassResult r;
      onnx::ModelProto prepared;
      const auto names = ListFullQdqActivations(a.model(0), opts, &prepared);
      r.model = std::move(prepared);
      r.info.MutableObject()["names"] = NamesJson(names);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quantized_io";
    p.category = "transform";
    p.description =
        "Make a quantize_full_qdq model take / return quantized tensors: a "
        "graph input whose only consumer is its QuantizeLinear becomes that "
        "integer tensor (nhwc_inputs additionally channels-last, transposed "
        "in the graph), a graph output produced by a DequantizeLinear the "
        "integer tensor before it. info: {tensors: {name: {scale, "
        "zero_point, dtype[, layout]}}, order: [names]}. Port of "
        "onnxsim/full_qdq.py quantized_io.";
    p.options = {
        Opt("inputs", PassOptionType::kStringList, "null",
            "inputs to convert (null: every quantized input)"),
        Opt("outputs", PassOptionType::kStringList, "null",
            "outputs to convert (null: every quantized output)"),
        Opt("nhwc_inputs", PassOptionType::kStringList, "[]",
            "inputs taken channels-last"),
    };
    p.run = [](const PassArgs& a) {
      std::optional<std::vector<std::string>> ins, outs;
      if (a.Has("inputs")) ins = a.GetStringList("inputs");
      if (a.Has("outputs")) outs = a.GetStringList("outputs");
      std::vector<QuantizedIoEntry> entries;
      PassResult r;
      r.model = QuantizedIo(a.model(0), ins, outs,
                            a.GetStringList("nhwc_inputs"), &entries);
      std::map<std::string, json::Value> tensors;
      std::vector<std::string> order;
      for (const auto& e : entries) {
        std::map<std::string, json::Value> d;
        d["scale"] = json::Value::Double(e.scale);
        d["zero_point"] = json::Value::Int(e.zero_point);
        d["dtype"] = json::Value::String(e.dtype);
        if (e.nhwc) d["layout"] = json::Value::String("nhwc");
        tensors[e.tensor] = json::Value::Object(std::move(d));
        order.push_back(e.tensor);
      }
      r.info.MutableObject()["tensors"] =
          json::Value::Object(std::move(tensors));
      r.info.MutableObject()["order"] = NamesJson(order);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "sampling_coordinate_tensors";
    p.category = "analysis";
    p.returns_model = false;
    p.description =
        "The tensors computing GridSample's sampling grid: a backward slice "
        "from every grid input through elementwise / data-movement ops, "
        "stopping at (and including) outputs of stop_op_types and graph "
        "inputs -- the natural 16-bit tensor_dtypes of quantize_full_qdq. "
        "info: {names}. Port of onnxsim/full_qdq.py "
        "sampling_coordinate_tensors.";
    p.options = {
        Opt("stop_op_types", PassOptionType::kStringList,
            "[\"Gemm\",\"MatMul\",\"Conv\"]", "op types the slice stops at"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      r.info.MutableObject()["names"] = NamesJson(SamplingCoordinateTensors(
          a.model(0), a.GetStringList("stop_op_types")));
      return r;
    };
    RegisterPass(std::move(p));
  }
}

}  // namespace onnxsim
