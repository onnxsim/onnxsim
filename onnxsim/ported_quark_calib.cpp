// SPDX-License-Identifier: Apache-2.0
//
// C++ ports of onnxsim/quark_calibration.py (AMD Quark's histogram
// calibrators) and onnxsim/quark_amp_cache.py (AMD Quark AutoMixprecision's
// sensitivity-cache key). See ported_quark_calib.h.
//
// The histogram code reproduces numpy's evaluation exactly: float32
// elementwise arithmetic in the same order as the numpy expressions of the
// original, np.histogram's uniform-bin index computation (with its +-1
// corrections against the edges) and its searchsorted path for explicit
// edges, np.linspace / np.arange edge construction, pairwise np.sum and
// sequential np.cumsum, numpy's float32 floor_divide and its float16 scalar
// arithmetic (float, then rounded to half). Floating-point contraction is
// disabled because an FMA would round differently from numpy's separate
// multiply and add.

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include "ported_quark_calib.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pass_registry.h"
#include "raw_data_le.h"
#include "tensor_pool_hash.h"

namespace onnxsim {

namespace {

// ---------------------------------------------------------------------------
// float16

float HalfToFloat(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu;
  const uint32_t man = h & 0x3ffu;
  float out;
  if (exp == 0) {
    out = std::ldexp(static_cast<float>(man), -24);
    if (sign) out = -out;
    return out;
  }
  uint32_t bits;
  if (exp == 0x1f) {
    bits = sign | 0x7f800000u | (man << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (man << 13);
  }
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

// The float16 value nearest `d` (round half to even; overflow to inf), as
// numpy's npy_double_to_half / npy_float_to_half round. NaN stays NaN.
double RoundF16(double d) {
  if (std::isnan(d) || std::isinf(d)) return d;
  const double a = std::fabs(d);
  double r;
  if (a >= 65520.0) {
    r = std::numeric_limits<double>::infinity();
  } else if (a < 6.103515625e-05) {  // 2^-14: subnormal spacing 2^-24
    r = std::nearbyint(a * 16777216.0) / 16777216.0;
  } else {
    int e = 0;
    std::frexp(a, &e);                               // a in [2^(e-1), 2^e)
    const double quantum = std::ldexp(1.0, e - 11);  // 10 mantissa bits
    r = std::nearbyint(a / quantum) * quantum;
  }
  return std::copysign(r, d);
}

float RoundF16(float f) {
  return static_cast<float>(RoundF16(static_cast<double>(f)));
}

// ---------------------------------------------------------------------------
// numpy reductions

// numpy's pairwise summation (loops_utils.h.src), started from -0.0 as the
// add reduction's initial value.
template <typename T>
T PairwiseSum(const T* a, int64_t n) {
  if (n < 8) {
    T res = -0.0;
    for (int64_t i = 0; i < n; ++i) res += a[i];
    return res;
  }
  if (n <= 128) {
    T r[8];
    for (int j = 0; j < 8; ++j) r[j] = a[j];
    int64_t i = 8;
    for (; i < n - (n % 8); i += 8) {
      for (int j = 0; j < 8; ++j) r[j] += a[i + j];
    }
    T res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) res += a[i];
    return res;
  }
  int64_t n2 = n / 2;
  n2 -= n2 % 8;
  return PairwiseSum(a, n2) + PairwiseSum(a + n2, n - n2);
}

template <typename T>
T NpSum(const std::vector<T>& v) {
  return T(-0.0) + PairwiseSum(v.data(), static_cast<int64_t>(v.size()));
}

// numpy's float32 floor_divide (npy_floor_dividef / npy_divmodf).
float NumpyFloorDivF32(float a, float b) {
  if (b == 0.0f) return a / b;
  float mod = std::fmod(a, b);
  float div = (a - mod) / b;
  if (mod != 0.0f) {
    if ((b < 0.0f) != (mod < 0.0f)) {
      mod += b;
      div -= 1.0f;
    }
  }
  float floordiv;
  if (div != 0.0f) {
    floordiv = std::floor(div);
    if (div - floordiv > 0.5f) floordiv += 1.0f;
  } else {
    floordiv = std::copysign(0.0f, a / b);
  }
  return floordiv;
}

// np.searchsorted(a, v, side) on an ascending array, numpy's NaN ordering
// (NaN sorts last).
bool NanLess(double a, double b) {
  return a < b || (std::isnan(b) && !std::isnan(a));
}

int64_t SearchSortedLeft(const std::vector<double>& a, double v) {
  int64_t lo = 0, hi = static_cast<int64_t>(a.size());
  while (lo < hi) {
    const int64_t mid = lo + (hi - lo) / 2;
    if (NanLess(a[mid], v)) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

std::string F32Text(float v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(v));
  return buf;
}

// ---------------------------------------------------------------------------
// np.histogram

// np.linspace(start, stop, num) for float32 start / stop.
std::vector<float> LinspaceF32(float start, float stop, int64_t num) {
  const int64_t div = num - 1;
  const float delta = stop - start;
  std::vector<float> y(static_cast<size_t>(num));
  for (int64_t i = 0; i < num; ++i) y[i] = static_cast<float>(i);
  if (div > 0) {
    const float fdiv = static_cast<float>(div);
    const float step = delta / fdiv;
    if (step == 0.0f) {
      for (auto& v : y) {
        v = v / fdiv;
        v = v * delta;
      }
    } else {
      for (auto& v : y) v = v * step;
    }
  } else {
    for (auto& v : y) v = v * delta;
  }
  for (auto& v : y) v = v + start;
  if (num > 1) y[num - 1] = stop;
  return y;
}

// _get_outer_edges + the "expand empty range" step.
std::pair<float, float> OuterEdges(float first, float last, bool supplied) {
  if (supplied && first > last) {
    throw std::invalid_argument(
        "max must be larger than min in range parameter.");
  }
  if (!(std::isfinite(first) && std::isfinite(last))) {
    throw std::invalid_argument(
        std::string(supplied ? "supplied" : "autodetected") + " range of [" +
        F32Text(first) + ", " + F32Text(last) + "] is not finite");
  }
  if (first == last) {
    first = first - 0.5f;
    last = last + 0.5f;
  }
  return {first, last};
}

// np.histogram(data, n, range=(first, last)) with outer edges already
// resolved: (counts, edges).
std::pair<std::vector<int64_t>, std::vector<float>> UniformHistogram(
    const std::vector<float>& data, float first, float last, int64_t n) {
  if (n < 1) {
    throw std::invalid_argument("`bins` must be positive, when an integer");
  }
  std::vector<float> edges = LinspaceF32(first, last, n + 1);
  for (int64_t i = 0; i < n; ++i) {
    if (edges[i] >= edges[i + 1]) {
      throw std::invalid_argument(
          "Too many bins for data range. Cannot create " + std::to_string(n) +
          " finite-sized bins.");
    }
  }
  std::vector<int64_t> counts(static_cast<size_t>(n), 0);
  const float denom = last - first;
  const float numer = static_cast<float>(n);
  for (const float x : data) {
    if (!(x >= first && x <= last)) continue;
    const float f = ((x - first) / denom) * numer;
    int64_t idx = static_cast<int64_t>(f);
    if (idx == n) idx -= 1;
    if (x < edges[idx]) idx -= 1;
    if (x >= edges[idx + 1] && idx != n - 1) idx += 1;
    ++counts[idx];
  }
  return {std::move(counts), std::move(edges)};
}

// np.histogram(data, bins=edges) (explicit, ascending edges).
std::vector<int64_t> EdgesHistogram(const std::vector<float>& data,
                                    const std::vector<double>& edges) {
  std::vector<double> sorted;
  sorted.reserve(data.size());
  for (const float x : data) {
    if (!std::isnan(x)) sorted.push_back(x);
  }
  std::sort(sorted.begin(), sorted.end());
  const size_t ne = edges.size();
  for (size_t j = 0; j + 1 < ne; ++j) {
    if (edges[j] > edges[j + 1]) {
      throw std::invalid_argument(
          "`bins` must increase monotonically, when an array");
    }
  }
  std::vector<int64_t> cum(ne);
  for (size_t j = 0; j < ne; ++j) {
    const auto it =
        (j + 1 < ne) ? std::lower_bound(sorted.begin(), sorted.end(), edges[j])
                     : std::upper_bound(sorted.begin(), sorted.end(), edges[j]);
    cum[j] = static_cast<int64_t>(it - sorted.begin());
  }
  std::vector<int64_t> counts(ne - 1);
  for (size_t j = 0; j + 1 < ne; ++j) counts[j] = cum[j + 1] - cum[j];
  return counts;
}

// Python's float(x) of a numpy float32: an exact double.
double D(float v) { return static_cast<double>(v); }

// ---------------------------------------------------------------------------
// QuarkHistogram.add

void AddAbsolute(QuarkHistogramState& h, const std::vector<float>& data,
                 float lo, float hi, bool data_f16) {
  std::vector<float> mag(data.size());
  for (size_t i = 0; i < data.size(); ++i) mag[i] = std::fabs(data[i]);
  if (!h.started()) {
    // np.histogram(mag, bins=num_bins): range = (mag.min(), mag.max()), NaN
    // propagating.
    float first = mag[0], last = mag[0];
    bool has_nan = false;
    for (const float v : mag) {
      if (std::isnan(v)) has_nan = true;
      first = std::min(first, v);
      last = std::max(last, v);
    }
    if (has_nan) first = last = std::numeric_limits<float>::quiet_NaN();
    const auto [f, l] = OuterEdges(first, last, false);
    auto [hist, edges] = UniformHistogram(mag, f, l, h.num_bins);
    if (data_f16) {
      for (auto& e : edges) e = RoundF16(e);
    }
    h.hist = std::move(hist);
    h.edges = std::move(edges);
    h.edges_f16 = data_f16;
    h.rmin = lo;
    h.rmax = hi;
    return;
  }
  // np.arange runs in float64 here (its default integer dtype promoted with
  // the float scalars), so the appended edges -- and the histogram over the
  // stacked edges -- are float64 until the final astype.
  std::vector<double> edges(h.edges.begin(), h.edges.end());
  float top = std::numeric_limits<float>::quiet_NaN();  // np.nanmax
  for (const float v : mag) {
    if (std::isnan(v)) continue;
    if (std::isnan(top) || v > top) top = v;
  }
  if (top > h.edges.back()) {
    // width / edges[-1] + width / start + width are numpy scalar math in the
    // stored dtype (float16 scalar math rounds each result to half).
    float width = h.edges[1] - h.edges[0];
    if (h.edges_f16) width = RoundF16(width);
    float start = h.edges.back() + width;
    if (h.edges_f16) start = RoundF16(start);
    const float stop = top + width;
    // _calc_length: (stop - start) / step in float32 scalar math, ceil
    const float span = stop - start;
    const float val = span / width;
    int64_t len;
    if (val == 0.0f && span != 0.0f) {
      len = std::signbit(val) ? 0 : 1;
    } else {
      const double c = std::ceil(static_cast<double>(val));
      if (std::isnan(c)) {
        throw std::invalid_argument("arange: cannot compute length");
      }
      if (!(c <= 1e9)) {
        throw std::invalid_argument("Maximum allowed size exceeded");
      }
      len = static_cast<int64_t>(c);
    }
    if (len > 0) {
      std::vector<double> extra(static_cast<size_t>(len));
      extra[0] = start;
      if (len > 1) {
        float next = start + width;
        if (h.edges_f16) next = RoundF16(next);
        extra[1] = next;
        // DOUBLE_fill: start + i * (buffer[1] - start)
        const double delta = extra[1] - extra[0];
        for (int64_t i = 2; i < len; ++i) {
          extra[i] = extra[0] + static_cast<double>(i) * delta;
        }
      }
      edges.insert(edges.end(), extra.begin(), extra.end());
    }
  }
  std::vector<int64_t> hist = EdgesHistogram(mag, edges);
  for (size_t i = 0; i < h.hist.size(); ++i) hist[i] += h.hist[i];
  h.edges.resize(edges.size());
  for (size_t i = 0; i < edges.size(); ++i) {
    // astype(orig_dtype) straight from float64
    h.edges[i] = data_f16 ? static_cast<float>(RoundF16(edges[i]))
                          : static_cast<float>(edges[i]);
  }
  h.hist = std::move(hist);
  h.edges_f16 = data_f16;
  if (lo < h.rmin) h.rmin = lo;
  if (hi > h.rmax) h.rmax = hi;
}

void AddSigned(QuarkHistogramState& h, const std::vector<float>& data, float lo,
               float hi) {
  // max(abs(lo), abs(hi)): the first unless the second is larger
  float thr = std::fabs(lo);
  if (std::fabs(hi) > thr) thr = std::fabs(hi);
  if (!h.started()) {
    const auto [f, l] = OuterEdges(-thr, thr, true);
    auto [hist, edges] = UniformHistogram(data, f, l, h.num_bins);
    h.hist = std::move(hist);
    h.edges = std::move(edges);
    h.edges_f16 = false;
    h.rmin = lo;
    h.rmax = hi;
    h.threshold = thr;
    return;
  }
  const int64_t old_n = static_cast<int64_t>(h.hist.size());
  const float old_thr = h.threshold;
  if (thr <= old_thr) {
    const auto [f, l] = OuterEdges(-old_thr, old_thr, true);
    const auto added = UniformHistogram(data, f, l, old_n).first;
    for (int64_t i = 0; i < old_n; ++i) h.hist[i] += added[i];
  } else if (old_thr == 0.0f) {
    const auto [f, l] = OuterEdges(-thr, thr, true);
    auto [hist, edges] = UniformHistogram(data, f, l, old_n);
    for (int64_t i = 0; i < old_n; ++i) hist[i] += h.hist[i];
    h.hist = std::move(hist);
    h.edges = std::move(edges);
    h.threshold = thr;
  } else {
    const float stride = (2.0f * old_thr) / static_cast<float>(old_n);
    const float fh = NumpyFloorDivF32(thr - old_thr, stride) + 1.0f;
    if (!std::isfinite(fh)) {
      throw std::invalid_argument(std::isnan(fh)
                                      ? "cannot convert float NaN to integer"
                                      : "cannot convert float infinity to "
                                        "integer");
    }
    const int64_t half = static_cast<int64_t>(fh);
    const int64_t n = old_n + 2 * half;
    thr = static_cast<float>(half) * stride + old_thr;
    const auto [f, l] = OuterEdges(-thr, thr, true);
    auto [hist, edges] = UniformHistogram(data, f, l, n);
    for (int64_t i = 0; i < old_n; ++i) hist[half + i] += h.hist[i];
    h.hist = std::move(hist);
    h.edges = std::move(edges);
    h.threshold = thr;
  }
  if (lo < h.rmin) h.rmin = lo;
  if (hi > h.rmax) h.rmax = hi;
}

// ---------------------------------------------------------------------------
// ranges

std::pair<double, double> Clip(const QuarkHistogramState& h, float lo,
                               float hi) {
  if (lo < h.rmin) lo = h.rmin;
  if (hi > h.rmax) hi = h.rmax;
  return {D(lo), D(hi)};
}

void RequireStarted(const QuarkHistogramState& h) {
  if (!h.started()) {
    throw std::invalid_argument("the histogram has no data yet");
  }
}

std::vector<double> Cdf(const std::vector<int64_t>& hist) {
  int64_t total = 0;
  for (const int64_t v : hist) total += v;
  const double t = static_cast<double>(total);
  std::vector<double> cdf(hist.size());
  double acc = 0.0;
  for (size_t i = 0; i < hist.size(); ++i) {
    const double p = static_cast<double>(hist[i]) / t;
    acc = (i == 0) ? p : acc + p;
    cdf[i] = acc;
  }
  return cdf;
}

// numpy's float32 log constants (npy_simd_data.h).
constexpr float kLogP0 = 0.000000000000000000000e+00f;
constexpr float kLogP1 = 9.999999999999998702752e-01f;
constexpr float kLogP2 = 2.112677543073053063722e+00f;
constexpr float kLogP3 = 1.480000633576506585156e+00f;
constexpr float kLogP4 = 3.808837741388407920751e-01f;
constexpr float kLogP5 = 2.589979117907922693523e-02f;
constexpr float kLogQ0 = 1.000000000000000000000e+00f;
constexpr float kLogQ1 = 2.612677543073109236779e+00f;
constexpr float kLogQ2 = 2.453006071784736363091e+00f;
constexpr float kLogQ3 = 9.864942958519418960339e-01f;
constexpr float kLogQ4 = 1.546476374983906719538e-01f;
constexpr float kLogQ5 = 5.875095403124574342950e-03f;
constexpr float kLogE2 = 0.693147180559945309417232121458176568f;
constexpr float kSqrt1_2 = 0.707106781186547524400844362104849039f;

// numpy's float32 log, as the AVX2 / AVX512F simd_log_FLOAT computes it
// (frexp mantissa / exponent, a 5/5 rational polynomial evaluated with FMAs).
inline float SimdLogF32(float x) {
  if (std::isnan(x)) return std::numeric_limits<float>::quiet_NaN();
  if (x < 0.0f) return -std::numeric_limits<float>::quiet_NaN();
  if (x == 0.0f) return -std::numeric_limits<float>::infinity();
  if (std::isinf(x)) return std::numeric_limits<float>::infinity();
  int e = 0;
  float m = std::frexp(x, &e);  // [0.5, 1), like getmant / getexp + 1
  float exponent = static_cast<float>(e);
  if (m <= kSqrt1_2) {
    m = m + m;
    exponent = exponent - 1.0f;
  }
  const float t = m - 1.0f;
  float num = std::fma(kLogP5, t, kLogP4);
  num = std::fma(num, t, kLogP3);
  num = std::fma(num, t, kLogP2);
  num = std::fma(num, t, kLogP1);
  num = std::fma(num, t, kLogP0);
  float den = std::fma(kLogQ5, t, kLogQ4);
  den = std::fma(den, t, kLogQ3);
  den = std::fma(den, t, kLogQ2);
  den = std::fma(den, t, kLogQ1);
  den = std::fma(den, t, kLogQ0);
  const float poly = num / den;
  return std::fma(exponent, kLogE2, poly);
}

// t[i] = p[i] * log(p[i] / q[i]). On x86-64 a copy compiled for FMA
// hardware is used when the CPU has it (std::fma is otherwise a libm call);
// an FMA is exact either way, so both give the same bits.
inline void PLogPQGeneric(const float* p, const float* q, float* t, size_t n) {
  for (size_t i = 0; i < n; ++i) t[i] = p[i] * SimdLogF32(p[i] / q[i]);
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && \
    !defined(__FMA__)
#define ONNXSIM_QUARK_CALIB_FMA_DISPATCH 1
__attribute__((target("fma"))) void PLogPQFma(const float* p, const float* q,
                                              float* t, size_t n) {
  PLogPQGeneric(p, q, t, n);
}
#endif

void PLogPQ(const float* p, const float* q, float* t, size_t n) {
#ifdef ONNXSIM_QUARK_CALIB_FMA_DISPATCH
  static const bool kHasFma = __builtin_cpu_supports("fma");
  if (kHasFma) {
    PLogPQFma(p, q, t, n);
    return;
  }
#endif
  PLogPQGeneric(p, q, t, n);
}

// Scratch buffers reused across the entropy search's windows.
struct KlScratch {
  std::vector<int64_t> p, q, qb, norm;
  std::vector<float> ps, qs, t;
};

// _smooth into `out`; false where the original returns None.
bool Smooth(const std::vector<int64_t>& p, std::vector<float>& out,
            double eps = 1e-4) {
  int64_t n_zero_i = 0;
  for (const int64_t v : p) n_zero_i += (v == 0);
  const float n_zero = static_cast<float>(n_zero_i);
  const float n_nonzero = static_cast<float>(p.size()) - n_zero;
  if (n_nonzero == 0.0f) return false;
  const double eps1 =
      eps * static_cast<double>(n_zero) / static_cast<double>(n_nonzero);
  if (eps1 >= 1.0) return false;
  // eps * is_zero + (-eps1) * nonzero, in float32
  const float add_zero =
      static_cast<float>(eps) * 1.0f + static_cast<float>(-eps1) * 0.0f;
  const float add_nonzero =
      static_cast<float>(eps) * 0.0f + static_cast<float>(-eps1) * 1.0f;
  out.resize(p.size());
  bool positive = true;
  for (size_t i = 0; i < p.size(); ++i) {
    out[i] = static_cast<float>(p[i]) + (p[i] == 0 ? add_zero : add_nonzero);
    positive &= out[i] > 0.0f;
  }
  return positive;
}

// sum(p * log(p / q)) of two normalised float32 distributions (_kl);
// normalises ps / qs in place.
float Kl(std::vector<float>& p, std::vector<float>& q, std::vector<float>& t) {
  const size_t n = p.size();
  const float sp = NpSum(p);
  const float sq = NpSum(q);
  for (size_t i = 0; i < n; ++i) p[i] = p[i] / sp;
  for (size_t i = 0; i < n; ++i) q[i] = q[i] / sq;
  t.resize(n);
  PLogPQ(p.data(), q.data(), t.data(), n);
  return NpSum(t);
}

double WindowKl(const std::vector<int64_t>& hist, int64_t start, int64_t end,
                int64_t left_out, int64_t right_out, int64_t num_q,
                KlScratch& s) {
  const int64_t size = end - start;
  const int64_t* window = hist.data() + start;
  s.p.assign(window, window + size);
  s.p[0] += left_out;
  s.p[size - 1] += right_out;
  const int64_t merged = size / num_q;
  const int64_t main = merged * num_q;
  s.q.assign(static_cast<size_t>(size), 0);
  if (merged > 0) {
    s.qb.assign(static_cast<size_t>(num_q), 0);
    s.norm.assign(static_cast<size_t>(num_q), 0);
    for (int64_t k = 0; k < main; ++k) {
      s.qb[k / merged] += window[k];
      s.norm[k / merged] += (s.p[k] != 0);
    }
    for (int64_t k = main; k < size; ++k) s.qb[num_q - 1] += window[k];
    for (int64_t b = 0; b < num_q; ++b) {
      const int64_t per =
          s.norm[b] > 0 ? s.qb[b] / std::max<int64_t>(s.norm[b], 1) : 0;
      for (int64_t k = b * merged; k < (b + 1) * merged; ++k) s.q[k] = per;
    }
  }
  if (!Smooth(s.p, s.ps) || !Smooth(s.q, s.qs)) {
    return std::numeric_limits<double>::infinity();
  }
  return D(Kl(s.ps, s.qs, s.t));
}

const std::map<std::string, std::pair<int64_t, int64_t>>& QRanges() {
  static const auto* const m =
      new std::map<std::string, std::pair<int64_t, int64_t>>{
          {"int8", {-128, 127}},
          {"uint8", {0, 255}},
          {"int16", {-32768, 32767}},
          {"uint16", {0, 65535}},
      };
  return *m;
}

// _affine: (scale, zp) of Quark's plain MinMax grid, r = scale * (q + zp).
std::pair<double, int64_t> Affine(double rmin, double rmax, int64_t qmin,
                                  int64_t qmax) {
  const float lo = std::min(static_cast<float>(rmin), 0.0f);
  const float hi = std::max(static_cast<float>(rmax), 0.0f);
  const double scale =
      static_cast<double>(hi - lo) / static_cast<double>(qmax - qmin);
  if (scale < static_cast<double>(std::numeric_limits<float>::min())) {
    return {1.0, 0};
  }
  const double zp = std::nearbyint(static_cast<double>(qmin) -
                                   static_cast<double>(lo) / scale);
  return {D(static_cast<float>(scale)), -static_cast<int64_t>(zp)};
}

// ---------------------------------------------------------------------------
// tensors

std::vector<int64_t> TensorInts(const onnx::TensorProto& t,
                                const std::string& what) {
  if (t.data_type() != onnx::TensorProto::INT64) {
    throw std::invalid_argument(what + " must be an int64 tensor");
  }
  if (t.has_raw_data()) return DecodeLE<int64_t>(t.raw_data());
  return {t.int64_data().begin(), t.int64_data().end()};
}

// The tensor's values as float32 (numpy's astype(np.float32) for non-float
// dtypes); *is_f16 set for float16 tensors.
std::vector<float> TensorFloats(const onnx::TensorProto& t,
                                const std::string& what, bool* is_f16) {
  *is_f16 = false;
  const bool raw = t.has_raw_data();
  std::vector<float> out;
  auto from = [&](const auto& vec) {
    out.reserve(vec.size());
    for (const auto v : vec) out.push_back(static_cast<float>(v));
  };
  switch (t.data_type()) {
    case onnx::TensorProto::FLOAT:
      if (raw) return DecodeLE<float>(t.raw_data());
      return {t.float_data().begin(), t.float_data().end()};
    case onnx::TensorProto::FLOAT16: {
      *is_f16 = true;
      if (raw) {
        for (const uint16_t v : DecodeLE<uint16_t>(t.raw_data())) {
          out.push_back(HalfToFloat(v));
        }
      } else {
        for (const int32_t v : t.int32_data()) {
          out.push_back(HalfToFloat(static_cast<uint16_t>(v)));
        }
      }
      return out;
    }
    case onnx::TensorProto::DOUBLE:
      if (raw) {
        from(DecodeLE<double>(t.raw_data()));
      } else {
        from(t.double_data());
      }
      return out;
    case onnx::TensorProto::INT64:
      if (raw) {
        from(DecodeLE<int64_t>(t.raw_data()));
      } else {
        from(t.int64_data());
      }
      return out;
    case onnx::TensorProto::UINT64:
    case onnx::TensorProto::UINT32:
      if (raw) {
        if (t.data_type() == onnx::TensorProto::UINT64) {
          from(DecodeLE<uint64_t>(t.raw_data()));
        } else {
          from(DecodeLE<uint32_t>(t.raw_data()));
        }
      } else {
        from(t.uint64_data());
      }
      return out;
    case onnx::TensorProto::INT32:
      if (raw) {
        from(DecodeLE<int32_t>(t.raw_data()));
      } else {
        from(t.int32_data());
      }
      return out;
    case onnx::TensorProto::INT16:
    case onnx::TensorProto::UINT16:
    case onnx::TensorProto::INT8:
    case onnx::TensorProto::UINT8:
    case onnx::TensorProto::BOOL:
      if (raw) {
        switch (t.data_type()) {
          case onnx::TensorProto::INT16:
            from(DecodeLE<int16_t>(t.raw_data()));
            break;
          case onnx::TensorProto::UINT16:
            from(DecodeLE<uint16_t>(t.raw_data()));
            break;
          case onnx::TensorProto::INT8:
            from(DecodeLE<int8_t>(t.raw_data()));
            break;
          default:
            from(DecodeLE<uint8_t>(t.raw_data()));
            break;
        }
      } else {
        from(t.int32_data());
      }
      return out;
    default:
      throw std::invalid_argument(what + ": unsupported tensor data type " +
                                  std::to_string(t.data_type()));
  }
}

// ---------------------------------------------------------------------------
// quark_named_nodes helpers

// re.match(r"^(?P<base>.*)/qdq\d+/", s): the longest newline-free prefix
// followed by "/qdq<digits>/".
std::optional<std::string> QdqBase(const std::string& s) {
  const size_t nl = s.find('\n');
  const size_t limit = (nl == std::string::npos) ? s.size() : nl;
  for (size_t p = limit + 1; p-- > 0;) {
    if (s.compare(p, 4, "/qdq") != 0) continue;
    size_t k = p + 4;
    const size_t digits_begin = k;
    while (k < s.size() && s[k] >= '0' && s[k] <= '9') ++k;
    if (k > digits_begin && k < s.size() && s[k] == '/') return s.substr(0, p);
  }
  return std::nullopt;
}

std::string Plain(const std::string& name) {
  std::string out;
  out.reserve(name.size());
  for (size_t i = 0; i < name.size();) {
    if (name.compare(i, 3, "/f_") == 0) {
      out += '_';
      i += 3;
    } else {
      out += name[i++];
    }
  }
  return out;
}

std::string Join(const std::vector<std::string>& v, const char* sep) {
  std::string out;
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) out += sep;
    out += v[i];
  }
  return out;
}

json::Value StringArray(const std::vector<std::string>& v) {
  std::vector<json::Value> items;
  items.reserve(v.size());
  for (const auto& s : v) items.push_back(json::Value::String(s));
  return json::Value::Array(std::move(items));
}

json::Value Range(const std::pair<double, double>& r) {
  return json::Value::Array(
      {json::Value::Double(r.first), json::Value::Double(r.second)});
}

// ---------------------------------------------------------------------------
// pass plumbing

QuarkHistogramState StateFrom(
    const PassArgs& a,
    const std::unordered_map<std::string, onnx::TensorProto>* b) {
  QuarkHistogramState h;
  h.num_bins = a.Has("num_bins") ? a.GetInt("num_bins") : 0;
  h.absolute = a.GetBool("absolute");
  h.rmin = static_cast<float>(a.GetFloat("rmin"));
  h.rmax = static_cast<float>(a.GetFloat("rmax"));
  h.threshold = static_cast<float>(a.GetFloat("threshold"));
  if (b == nullptr) return h;
  const auto hi = b->find("hist");
  const auto ei = b->find("edges");
  if ((hi == b->end()) != (ei == b->end())) {
    throw std::invalid_argument(
        "the histogram state needs both \"hist\" and \"edges\"");
  }
  if (hi == b->end()) return h;
  h.hist = TensorInts(hi->second, "hist");
  bool f16 = false;
  h.edges = TensorFloats(ei->second, "edges", &f16);
  h.edges_f16 = f16;
  if (!h.hist.empty() && h.edges.size() != h.hist.size() + 1) {
    throw std::invalid_argument("edges must have one more value than hist");
  }
  if (h.hist.empty()) h.edges.clear();
  return h;
}

std::vector<PassOptionSpec> RangeOptions() {
  return {
      OptString("method", "percentile",
                "\"percentile\", \"distribution\", \"entropy\" or "
                "\"layerwise_percentile\""),
      OptFloat("percentile", 99.999, "percentile method: the percentile"),
      OptBool("symmetric", true,
              "percentile / layerwise_percentile: symmetric (absolute "
              "histogram) or asymmetric (signed histogram)"),
      OptInt("num_quantized_bins", 128, "entropy method: quantized bins"),
      Opt("candidates", PassOptionType::kFloatList, "[]",
          "layerwise_percentile: the candidate percentiles"),
      OptString("dtype", "int8",
                "layerwise_percentile: int8 / uint8 / int16 / uint16"),
      OptString("metric", "mae", "layerwise_percentile: \"mae\" or \"mse\""),
  };
}

std::pair<double, double> RangeOf(const QuarkHistogramState& h,
                                  const PassArgs& a) {
  const std::string method = a.GetString("method");
  if (method == "percentile") {
    return QuarkPercentileRange(h, a.GetFloat("percentile"),
                                a.GetBool("symmetric"));
  }
  if (method == "distribution") return QuarkDistributionRange(h);
  if (method == "entropy") {
    return QuarkEntropyRange(h, a.GetInt("num_quantized_bins"));
  }
  if (method == "layerwise_percentile") {
    return QuarkLwpSelect(h, a.GetFloatList("candidates"), a.GetString("dtype"),
                          a.GetString("metric"), a.GetBool("symmetric"));
  }
  throw std::invalid_argument("unknown histogram range method: \"" + method +
                              "\"");
}

json::Value StateInfo(const QuarkHistogramState& h) {
  std::vector<json::Value> hist, edges;
  hist.reserve(h.hist.size());
  edges.reserve(h.edges.size());
  for (const int64_t v : h.hist) hist.push_back(json::Value::Int(v));
  for (const float v : h.edges) edges.push_back(json::Value::Double(D(v)));
  json::Value info = json::Value::Object();
  auto& m = info.MutableObject();
  m["hist"] = json::Value::Array(std::move(hist));
  m["edges"] = json::Value::Array(std::move(edges));
  m["edges_dtype"] = json::Value::String(h.edges_f16 ? "float16" : "float32");
  m["rmin"] = json::Value::Double(D(h.rmin));
  m["rmax"] = json::Value::Double(D(h.rmax));
  m["threshold"] = json::Value::Double(D(h.threshold));
  return info;
}

std::vector<QuarkNamedNode> NodesFromJson(const std::string& text) {
  const json::Value v = json::Parse(text);
  std::vector<QuarkNamedNode> out;
  auto strings = [](const json::Value& x) {
    std::vector<std::string> s;
    for (const auto& e : x.AsArray("nodes_json entry")) {
      s.push_back(e.AsString("nodes_json entry"));
    }
    return s;
  };
  for (const auto& n : v.AsArray("nodes_json")) {
    const auto& f = n.AsArray("nodes_json node");
    if (f.size() != 4) {
      throw std::invalid_argument(
          "nodes_json: each node is [name, op_type, inputs, outputs]");
    }
    out.push_back({f[0].AsString("node name"), f[1].AsString("node op_type"),
                   strings(f[2]), strings(f[3])});
  }
  return out;
}

json::Value NodesJson(const std::vector<QuarkNamedNode>& nodes) {
  std::vector<json::Value> items;
  items.reserve(nodes.size());
  for (const auto& n : nodes) {
    items.push_back(json::Value::Array(
        {json::Value::String(n.name), json::Value::String(n.op_type),
         StringArray(n.inputs), StringArray(n.outputs)}));
  }
  return json::Value::Array(std::move(items));
}

std::vector<PassOptionSpec> KeyOptions(bool required) {
  return {
      Opt("target_config_repr", PassOptionType::kString, required ? "" : "null",
          "the target_layer_config part of the key (Python: "
          "onnxsim.quark_amp_cache.target_config_repr)" +
              std::string(required ? "" : "; null: no key")),
      Opt("target_op_types", PassOptionType::kStringList, "[]",
          "the candidate op types"),
      Opt("include_layers", PassOptionType::kStringList, "[]",
          "include_layers"),
      Opt("exclude_layers", PassOptionType::kStringList, "[]",
          "exclude_layers"),
  };
}

}  // namespace

// ---------------------------------------------------------------------------
// public API

float NumpySimdLogF32(float x) { return SimdLogF32(x); }

void QuarkHistogramAdd(QuarkHistogramState& h, const std::vector<float>& data,
                       bool data_f16) {
  if (data.empty()) return;
  if (h.num_bins < 1) {
    throw std::invalid_argument("`bins` must be positive, when an integer");
  }
  // np.nanmin / np.nanmax (NaN only for all-NaN data)
  float lo = std::numeric_limits<float>::quiet_NaN(), hi = lo;
  for (const float v : data) {
    if (std::isnan(v)) continue;
    if (std::isnan(lo) || v < lo) lo = v;
    if (std::isnan(hi) || v > hi) hi = v;
  }
  if (h.absolute) {
    AddAbsolute(h, data, lo, hi, data_f16);
  } else {
    AddSigned(h, data, lo, hi);
  }
}

std::pair<double, double> QuarkPercentileRange(const QuarkHistogramState& h,
                                               double percentile,
                                               bool symmetric) {
  if (!(0.0 <= percentile && percentile <= 100.0)) {
    throw std::invalid_argument("percentile must be in [0, 100]");
  }
  RequireStarted(h);
  if (symmetric != h.absolute) {
    throw std::invalid_argument(
        "symmetric percentiles need the absolute histogram (and the "
        "asymmetric ones the signed histogram)");
  }
  const std::vector<double> cdf = Cdf(h.hist);
  if (symmetric) {
    const float edge = h.edges[SearchSortedLeft(cdf, percentile / 100.0)];
    return Clip(h, -edge, edge);
  }
  const double cut = (100.0 - percentile) / 200.0;
  return Clip(h, h.edges[SearchSortedLeft(cdf, cut)],
              h.edges[SearchSortedLeft(cdf, 1.0 - cut)]);
}

std::pair<double, double> QuarkDistributionRange(const QuarkHistogramState& h) {
  RequireStarted(h);
  if (h.absolute) {
    throw std::invalid_argument("distribution needs the signed histogram");
  }
  float lo = h.edges[0], hi = h.edges[0];
  for (const float e : h.edges) {
    lo = std::min(lo, e);
    hi = std::max(hi, e);
  }
  return {D(lo), D(hi)};
}

std::pair<double, double> QuarkEntropyRange(const QuarkHistogramState& h,
                                            int64_t num_quantized_bins) {
  RequireStarted(h);
  if (h.absolute) {
    throw std::invalid_argument("entropy needs the signed histogram");
  }
  if (num_quantized_bins < 1) {
    throw std::invalid_argument("num_quantized_bins must be positive");
  }
  const auto& hist = h.hist;
  const int64_t n = static_cast<int64_t>(hist.size());
  const int64_t zero = n / 2;
  const int64_t half_q = num_quantized_bins / 2;
  std::vector<int64_t> cum(static_cast<size_t>(n) + 1, 0);
  for (int64_t k = 0; k < n; ++k) cum[k + 1] = cum[k] + hist[k];
  const int64_t total = cum[n];
  bool have = false;
  double best_kl = 0.0;
  std::pair<float, float> best{h.edges[0], h.edges[0]};
  KlScratch scratch;
  for (int64_t i = half_q; i <= zero; ++i) {
    const int64_t start = zero - i;
    const int64_t end = std::min(zero + i + 1, n);
    const double kl = WindowKl(hist, start, end, cum[start], total - cum[end],
                               num_quantized_bins, scratch);
    if (!have || kl < best_kl) {
      have = true;
      best_kl = kl;
      best = {h.edges[start], h.edges[end]};
    }
  }
  return Clip(h, best.first, best.second);
}

std::pair<double, double> QuarkLwpSelect(const QuarkHistogramState& h,
                                         const std::vector<double>& candidates,
                                         const std::string& dtype,
                                         const std::string& metric,
                                         bool symmetric) {
  if (metric != "mae" && metric != "mse") {
    throw std::invalid_argument("unknown lwp metric '" + metric +
                                "', expected 'mae' or 'mse'");
  }
  const auto qr = QRanges().find(dtype);
  if (qr == QRanges().end()) {
    throw std::invalid_argument("unsupported activation_type: '" + dtype + "'");
  }
  RequireStarted(h);
  if (candidates.empty()) {
    throw std::invalid_argument("lwp_select needs at least one candidate");
  }
  const auto [qmin, qmax] = qr->second;
  const size_t nb = h.hist.size();
  std::vector<double> centres(nb), counts(nb);
  for (size_t i = 0; i < nb; ++i) {
    centres[i] = (D(h.edges[i]) + D(h.edges[i + 1])) / 2;
    counts[i] = static_cast<double>(h.hist[i]);
  }
  const double total = NpSum(counts);
  std::vector<std::pair<double, double>> ranges;
  for (const double p : candidates) {
    ranges.push_back(QuarkPercentileRange(h, p, symmetric));
  }
  if (total == 0) return ranges[0];
  size_t best = 0;
  double best_score = 0.0;
  bool best_nan = false;
  std::vector<double> prod(nb);
  for (size_t r = 0; r < ranges.size(); ++r) {
    const auto [scale, zp] =
        Affine(ranges[r].first, ranges[r].second, qmin, qmax);
    const double dzp = static_cast<double>(zp);
    for (size_t i = 0; i < nb; ++i) {
      double q = std::nearbyint(centres[i] / scale - dzp);
      q = std::min(std::max(q, static_cast<double>(qmin)),
                   static_cast<double>(qmax));
      const double diff = centres[i] - (q + dzp) * scale;
      const double err = metric == "mse" ? diff * diff : std::fabs(diff);
      prod[i] = counts[i] * err;
    }
    const double score = NpSum(prod) / total;
    // np.argmin: the first NaN, else the first minimum
    if (best_nan) continue;
    if (std::isnan(score)) {
      best = r;
      best_nan = true;
    } else if (r == 0 || score < best_score) {
      best = r;
      best_score = score;
    }
  }
  return ranges[best];
}

std::vector<QuarkNamedNode> QuarkNamedNodes(const onnx::ModelProto& model) {
  const auto& g = model.graph();
  const int nn = g.node_size();
  std::unordered_map<std::string, const onnx::TensorProto*> inits;
  for (const auto& t : g.initializer()) inits[t.name()] = &t;
  std::unordered_map<std::string, bool> graph_outs, graph_ins;
  for (const auto& o : g.output()) graph_outs[o.name()] = true;
  for (const auto& i : g.input()) graph_ins[i.name()] = true;
  std::unordered_map<std::string, std::vector<int>> cons;
  for (int k = 0; k < nn; ++k) {
    for (const auto& x : g.node(k).input()) cons[x].push_back(k);
  }

  std::unordered_map<std::string, std::string> tensor;
  std::unordered_map<int, std::string> node_name;
  // init_name in insertion order (setdefault semantics)
  std::vector<std::pair<std::string, std::string>> init_order;
  std::unordered_map<std::string, std::string> init_name;
  auto setdefault = [&](const std::string& k, const std::string& v) {
    if (init_name.emplace(k, v).second) init_order.emplace_back(k, v);
  };

  // activation pairs
  for (int k = 0; k < nn; ++k) {
    const auto& q = g.node(k);
    if (q.op_type() != "QuantizeLinear" || q.input_size() == 0 ||
        inits.count(q.input(0))) {
      continue;
    }
    if (q.output_size() == 0) {
      throw std::invalid_argument("QuantizeLinear node without outputs");
    }
    int dqk = -1;
    const auto ci = cons.find(q.output(0));
    if (ci != cons.end()) {
      for (const int c : ci->second) {
        if (g.node(c).op_type() == "DequantizeLinear") {
          dqk = c;
          break;
        }
      }
    }
    if (dqk < 0) continue;
    const auto& dq = g.node(dqk);
    const std::string& data = q.input(0);
    const bool strip = data.size() >= 2 &&
                       data.compare(data.size() - 2, 2, "/f") == 0 &&
                       !graph_ins.count(data);
    const std::string a = strip ? data.substr(0, data.size() - 2) : data;
    const bool is_out = graph_outs.count(a) > 0;
    if (data != a || is_out) {
      tensor[data] = is_out ? a + "_QuantizeLinear_Input" : a;
    }
    tensor[q.output(0)] = a + "_QuantizeLinear_Output";
    if (dq.output_size() > 0) {
      tensor[dq.output(0)] = is_out ? a : a + "_DequantizeLinear_Output";
    }
    node_name[k] = a + "_QuantizeLinear";
    node_name[dqk] = a + "_DequantizeLinear";
    const std::pair<int, const char*> params[] = {{1, "_scale"},
                                                  {2, "_zero_point"}};
    for (const auto& [idx, suffix] : params) {
      if (q.input_size() > idx) {
        setdefault(q.input(idx), a + suffix);
        // (the original indexes the DequantizeLinear's input unchecked)
        if (dq.input_size() > idx) {
          setdefault(dq.input(idx), init_name.at(q.input(idx)));
        }
      }
    }
  }
  // folded constants: a DequantizeLinear over initializer codes
  for (int k = 0; k < nn; ++k) {
    const auto& n = g.node(k);
    if (n.op_type() != "DequantizeLinear" || n.input_size() == 0 ||
        !inits.count(n.input(0)) || n.output_size() == 0) {
      continue;
    }
    const auto m = QdqBase(n.output(0));
    const std::string base = m ? *m : n.output(0);
    const onnx::TensorProto* zp = nullptr;
    if (n.input_size() > 2) {
      const auto it = inits.find(n.input(2));
      if (it != inits.end()) zp = it->second;
    }
    const bool is_bias =
        zp != nullptr && zp->data_type() == onnx::TensorProto::INT32;
    node_name[k] = base + "_DequantizeLinear";
    if (is_bias) {
      tensor[n.output(0)] = base;
      tensor[n.input(0)] = base + "_quantized";
      if (n.input_size() > 1) tensor[n.input(1)] = base + "_quantized_scale";
      if (n.input_size() > 2) {
        tensor[n.input(2)] = base + "_quantized_zero_point";
      }
    } else {
      tensor[n.output(0)] = base + "_DequantizeLinear_Output";
      tensor[n.input(0)] = base + "_quantized";
      if (n.input_size() > 1) tensor[n.input(1)] = base + "_scale";
      if (n.input_size() > 2) tensor[n.input(2)] = base + "_zero_point";
    }
  }
  for (const auto& [old, nw] : init_order) tensor[old] = nw;

  auto rename = [&](const std::string& x) {
    const auto it = tensor.find(x);
    return it != tensor.end() ? it->second : Plain(x);
  };
  std::vector<QuarkNamedNode> out;
  out.reserve(nn);
  for (int k = 0; k < nn; ++k) {
    const auto& n = g.node(k);
    QuarkNamedNode r;
    const auto ni = node_name.find(k);
    r.name = (ni != node_name.end() && !ni->second.empty()) ? ni->second
                                                            : Plain(n.name());
    r.op_type = n.op_type();
    for (const auto& x : n.input()) r.inputs.push_back(rename(x));
    for (const auto& o : n.output()) r.outputs.push_back(rename(o));
    out.push_back(std::move(r));
  }
  return out;
}

std::string QuarkAmpCacheKey(std::vector<QuarkNamedNode> nodes,
                             std::vector<std::string> target_op_types,
                             const std::string& config_repr,
                             std::vector<std::string> include_layers,
                             std::vector<std::string> exclude_layers) {
  // Python's str ordering is code-point order == UTF-8 byte order, which is
  // what std::string's char_traits compare gives.
  std::stable_sort(nodes.begin(), nodes.end(),
                   [](const QuarkNamedNode& x, const QuarkNamedNode& y) {
                     if (x.name != y.name) return x.name < y.name;
                     return x.op_type < y.op_type;
                   });
  std::sort(target_op_types.begin(), target_op_types.end());
  std::sort(include_layers.begin(), include_layers.end());
  std::sort(exclude_layers.begin(), exclude_layers.end());
  std::vector<std::string> parts;
  parts.reserve(nodes.size() + 4);
  for (const auto& n : nodes) {
    parts.push_back(n.name + "|" + n.op_type + "|" + Join(n.inputs, ",") + "|" +
                    Join(n.outputs, ","));
  }
  parts.push_back("target_op_type:" + Join(target_op_types, ","));
  parts.push_back("target_layer_config:" + config_repr);
  parts.push_back("include_layers:" + Join(include_layers, ","));
  parts.push_back("exclude_layers:" + Join(exclude_layers, ","));
  const std::string digest = tensor_pool::RawDigest(
      tensor_pool::HashAlgorithm::kSha256, Join(parts, "\n"));
  static const char kHex[] = "0123456789abcdef";
  std::string hex;
  hex.reserve(digest.size() * 2);
  for (const unsigned char c : digest) {
    hex += kHex[c >> 4];
    hex += kHex[c & 15];
  }
  return hex;
}

void RegisterQuarkCalibPasses() {
  {
    PassInfo p;
    p.name = "quark_histogram_update";
    p.category = "analysis";
    p.model_inputs = {};
    p.needs_calibration = true;
    p.returns_model = false;
    p.description =
        "Streams batches into one tensor's histogram in AMD Quark's layout "
        "(no model): calibration batches carry the tensor's values as "
        "\"data\"; the first may also carry the previous state as \"hist\" "
        "(int64) and \"edges\" (float32 / float16), with rmin / rmax / "
        "threshold as options. absolute: the symmetric-Percentile layout "
        "(|x| over [min|x|, max|x|] of the first batch, bins appended on the "
        "right); otherwise the signed layout (over [-t, t], grown by whole "
        "bins on both sides). info: {hist, edges, edges_dtype, rmin, rmax, "
        "threshold}. Port of onnxsim/quark_calibration.py "
        "QuarkHistogram.add.";
    p.options = {
        Opt("num_bins", PassOptionType::kInt, "", "bins of the first batch"),
        Opt("absolute", PassOptionType::kBool, "", "absolute layout"),
        OptFloat("rmin", 0.0, "state: observed minimum"),
        OptFloat("rmax", 0.0, "state: observed maximum"),
        OptFloat("threshold", 0.0, "state: signed layout threshold"),
    };
    p.run = [](const PassArgs& a) {
      const auto& calib = a.calibration();
      QuarkHistogramState h = StateFrom(a, &calib[0]);
      for (const auto& batch : calib) {
        const auto it = batch.find("data");
        if (it == batch.end()) {
          throw std::invalid_argument(
              "quark_histogram_update: every batch needs a \"data\" tensor");
        }
        bool f16 = false;
        const auto data = TensorFloats(it->second, "data", &f16);
        QuarkHistogramAdd(h, data, f16);
      }
      PassResult r;
      r.info = StateInfo(h);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quark_histogram_range";
    p.category = "analysis";
    p.model_inputs = {};
    p.needs_calibration = true;
    p.returns_model = false;
    p.description =
        "The calibrated range of one histogram in AMD Quark's layout (no "
        "model): the first calibration batch carries the state "
        "(quark_histogram_update's \"hist\" int64 and \"edges\" tensors), "
        "options its absolute / rmin / rmax. method: percentile "
        "(compute_percentile), distribution (the histogram's extent), "
        "entropy (the KL-minimising symmetric window) or "
        "layerwise_percentile (the candidate percentile with the smallest "
        "quantize-dequantize error). info: {range: [lo, hi]}. Port of "
        "onnxsim/quark_calibration.py QuarkHistogram.percentile_range / "
        "distribution_range / entropy_range and lwp_select.";
    p.options = {
        Opt("absolute", PassOptionType::kBool, "", "absolute layout"),
        OptFloat("rmin", 0.0, "state: observed minimum"),
        OptFloat("rmax", 0.0, "state: observed maximum"),
        OptFloat("threshold", 0.0, "state: signed layout threshold"),
    };
    for (auto& o : RangeOptions()) p.options.push_back(std::move(o));
    p.run = [](const PassArgs& a) {
      const QuarkHistogramState h = StateFrom(a, &a.calibration()[0]);
      PassResult r;
      r.info.MutableObject()["range"] = Range(RangeOf(h, a));
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quark_histogram_ranges";
    p.category = "analysis";
    p.model_inputs = {};
    p.needs_calibration = true;
    p.returns_model = false;
    p.description =
        "AMD Quark's histogram calibration of many tensors at once (no "
        "model): calibration batches map tensor names to their activations; "
        "each tensor's batches are streamed into a histogram in Quark's "
        "layout (quark_histogram_update) and reduced to a range "
        "(quark_histogram_range's methods). info: {ranges: {tensor: [lo, "
        "hi]}}. Port of onnxsim/quark_calibration.py.";
    p.options = {
        Opt("num_bins", PassOptionType::kInt, "", "bins of the first batch"),
        Opt("absolute", PassOptionType::kBool, "", "absolute layout"),
        Opt("tensor_names", PassOptionType::kStringList, "null",
            "only these tensors (null: every tensor in the batches)"),
    };
    for (auto& o : RangeOptions()) p.options.push_back(std::move(o));
    p.run = [](const PassArgs& a) {
      std::optional<std::vector<std::string>> only;
      if (a.Has("tensor_names")) only = a.GetStringList("tensor_names");
      std::map<std::string, QuarkHistogramState> hists;
      for (const auto& batch : a.calibration()) {
        std::map<std::string, const onnx::TensorProto*> sorted;
        for (const auto& [name, t] : batch) sorted[name] = &t;
        for (const auto& [name, t] : sorted) {
          if (only &&
              std::find(only->begin(), only->end(), name) == only->end()) {
            continue;
          }
          auto it = hists.find(name);
          if (it == hists.end()) {
            QuarkHistogramState h;
            h.num_bins = a.GetInt("num_bins");
            h.absolute = a.GetBool("absolute");
            it = hists.emplace(name, std::move(h)).first;
          }
          bool f16 = false;
          QuarkHistogramAdd(it->second, TensorFloats(*t, name, &f16), f16);
        }
      }
      json::Value ranges = json::Value::Object();
      for (const auto& [name, h] : hists) {
        if (!h.started()) continue;
        ranges.MutableObject()[name] = Range(RangeOf(h, a));
      }
      PassResult r;
      r.info.MutableObject()["ranges"] = std::move(ranges);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quark_amp_named_nodes";
    p.category = "analysis";
    p.returns_model = false;
    p.description =
        "Every node of an onnxsim quantized baseline as (name, op_type, "
        "inputs, outputs) with AMD Quark's quantizer naming "
        "(<t>_QuantizeLinear / <t>_DequantizeLinear pairs, <w>_quantized "
        "folded constants, scale / zero point initializers named after "
        "their tensor), and -- when target_config_repr is given -- Quark "
        "AutoMixprecision's sensitivity-cache key over them (SHA-256 hex). "
        "info: {nodes: [[name, op_type, [inputs], [outputs]], ...], key?}. "
        "Port of onnxsim/quark_amp_cache.py quark_named_nodes / "
        "quark_cache_key.";
    p.options = KeyOptions(false);
    p.run = [](const PassArgs& a) {
      auto nodes = QuarkNamedNodes(a.model(0));
      PassResult r;
      auto& m = r.info.MutableObject();
      m["nodes"] = NodesJson(nodes);
      if (a.Has("target_config_repr")) {
        m["key"] = json::Value::String(QuarkAmpCacheKey(
            std::move(nodes), a.GetStringList("target_op_types"),
            a.GetString("target_config_repr"),
            a.GetStringList("include_layers"),
            a.GetStringList("exclude_layers")));
      }
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quark_amp_cache_key";
    p.category = "analysis";
    p.model_inputs = {};
    p.returns_model = false;
    p.description =
        "AMD Quark AutoMixprecision's sensitivity-cache key (no model): the "
        "SHA-256 hex digest of compute_cache_key's text over nodes_json "
        "(a JSON array of [name, op_type, [inputs], [outputs]], sorted by "
        "(name, op_type)), the sorted target op types, the "
        "target_layer_config text and the sorted include / exclude layers. "
        "info: {key}. Port of onnxsim/quark_amp_cache.py cache_key.";
    p.options = {
        Opt("nodes_json", PassOptionType::kString, "", "the nodes, as JSON")};
    for (auto& o : KeyOptions(true)) p.options.push_back(std::move(o));
    p.run = [](const PassArgs& a) {
      PassResult r;
      r.info.MutableObject()["key"] = json::Value::String(QuarkAmpCacheKey(
          NodesFromJson(a.GetString("nodes_json")),
          a.GetStringList("target_op_types"), a.GetString("target_config_repr"),
          a.GetStringList("include_layers"),
          a.GetStringList("exclude_layers")));
      return r;
    };
    RegisterPass(std::move(p));
  }
}

}  // namespace onnxsim
