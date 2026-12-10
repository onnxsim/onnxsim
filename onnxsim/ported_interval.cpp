// SPDX-License-Identifier: Apache-2.0
//
// C++ port of onnxsim/interval.py and onnxsim/shape_ranges.py; see
// ported_interval.h for the API and the numerics contract.

// Bounds must reproduce the Python float64 arithmetic: no fused multiply-add.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include "ported_interval.h"

#include <onnx/defs/schema.h>
#include <onnx/shape_inference/implementation.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

#include "json_lite.h"
#include "pass_registry.h"
#include "raw_data_le.h"

namespace onnxsim {

using onnx::TensorProto;

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// Python-style indexing / slicing on vectors (negative indices wrap, slices
// clamp), so out-of-range accesses throw where the Python raises IndexError.
template <class T>
const T& PyAt(const std::vector<T>& v, int64_t i) {
  const int64_t n = static_cast<int64_t>(v.size());
  if (i < 0) i += n;
  if (i < 0 || i >= n) throw std::out_of_range("index out of range");
  return v[static_cast<size_t>(i)];
}

int64_t PyClampIndex(int64_t i, int64_t n) {
  if (i < 0) {
    i += n;
    if (i < 0) i = 0;
  }
  return std::min(i, n);
}

template <class T>
std::vector<T> PySlice(const std::vector<T>& v, std::optional<int64_t> b,
                       std::optional<int64_t> e) {
  const int64_t n = static_cast<int64_t>(v.size());
  const int64_t s = b ? PyClampIndex(*b, n) : 0;
  const int64_t t = e ? PyClampIndex(*e, n) : n;
  if (t <= s) return {};
  return std::vector<T>(v.begin() + s, v.begin() + t);
}

int64_t NormAxis(int64_t axis, int64_t rank) {
  const int64_t a = axis < 0 ? axis + rank : axis;
  if (a < 0 || a >= rank) {
    throw std::invalid_argument("axis " + std::to_string(axis) +
                                " out of range for rank " +
                                std::to_string(rank));
  }
  return a;
}

std::optional<int64_t> AddHi(std::optional<int64_t> a,
                             std::optional<int64_t> b) {
  if (!a || !b) return std::nullopt;
  int64_t r;
  if (__builtin_add_overflow(*a, *b, &r)) return std::nullopt;
  return r;
}

int64_t SatAdd(int64_t a, int64_t b) {
  int64_t r;
  if (__builtin_add_overflow(a, b, &r)) {
    return std::numeric_limits<int64_t>::max();
  }
  return r;
}

int64_t SatMul(int64_t a, int64_t b) {
  int64_t r;
  if (__builtin_mul_overflow(a, b, &r)) {
    return std::numeric_limits<int64_t>::max();
  }
  return r;
}

std::optional<int64_t> MulHi(std::optional<int64_t> ahi,
                             std::optional<int64_t> bhi) {
  // 0 * unbounded is 0, not unbounded: a dimension of exactly 0 empties the
  // tensor.
  if ((ahi && *ahi == 0) || (bhi && *bhi == 0)) return 0;
  if (!ahi || !bhi) return std::nullopt;
  int64_t r;
  if (__builtin_mul_overflow(*ahi, *bhi, &r)) return std::nullopt;
  return r;
}

std::optional<int64_t> MinHi(std::optional<int64_t> a,
                             std::optional<int64_t> b) {
  if (!a) return b;
  if (!b) return a;
  return std::min(*a, *b);
}

// Python int(math.floor(x)) / int(math.ceil(x)) for a finite double; throws
// (as math.floor raises) for inf/nan.
int64_t FloorInt(double x) {
  if (!std::isfinite(x)) throw std::overflow_error("cannot convert to int");
  const double f = std::floor(x);
  if (f >= 9.2233720368547758e18) return std::numeric_limits<int64_t>::max();
  if (f < -9.2233720368547758e18) return std::numeric_limits<int64_t>::min();
  return static_cast<int64_t>(f);
}

int64_t CeilInt(double x) {
  if (!std::isfinite(x)) throw std::overflow_error("cannot convert to int");
  const double f = std::ceil(x);
  if (f >= 9.2233720368547758e18) return std::numeric_limits<int64_t>::max();
  if (f < -9.2233720368547758e18) return std::numeric_limits<int64_t>::min();
  return static_cast<int64_t>(f);
}

// Python floor division on 128-bit ints.
__int128 FloorDiv(__int128 a, __int128 b) {
  __int128 q = a / b;
  if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
  return q;
}

}  // namespace

// ===========================================================================
// shape_ranges
// ===========================================================================
namespace sr {

Dim::Dim(int64_t lo_, std::optional<int64_t> hi_,
         std::optional<std::string> sym_)
    : lo(lo_ < 0 ? 0 : lo_), hi(hi_), sym(std::move(sym_)) {
  if (hi && *hi < lo) {
    throw std::invalid_argument("empty dimension range [" + std::to_string(lo) +
                                ", " + std::to_string(*hi) + "]");
  }
}

int64_t Dim::value() const {
  if (!exact()) throw std::invalid_argument(str() + " is not a single value");
  return lo;
}

std::string Dim::str() const {
  const std::string name = sym ? *sym + ":" : "";
  if (exact()) return name + std::to_string(lo);
  return name + "[" + std::to_string(lo) + "," +
         (hi ? std::to_string(*hi) : std::string("inf")) + "]";
}

Dim operator+(const Dim& a, const Dim& b) {
  return Dim(SatAdd(a.lo, b.lo), AddHi(a.hi, b.hi));
}

Dim operator*(const Dim& a, const Dim& b) {
  return Dim(SatMul(a.lo, b.lo), MulHi(a.hi, b.hi));
}

Dim Exact(int64_t n, std::optional<std::string> sym) {
  return Dim(n, n, std::move(sym));
}

Dim Rng(int64_t lo, std::optional<int64_t> hi, std::optional<std::string> sym) {
  return Dim(lo, hi, std::move(sym));
}

Shape FromInts(const std::vector<int64_t>& dims) {
  Shape s;
  s.reserve(dims.size());
  for (int64_t d : dims) s.push_back(Exact(d));
  return s;
}

bool IsStatic(const Shape& s) {
  return std::all_of(s.begin(), s.end(),
                     [](const Dim& d) { return d.exact(); });
}

std::vector<int64_t> StaticDims(const Shape& s) {
  std::vector<int64_t> out;
  out.reserve(s.size());
  for (const auto& d : s) out.push_back(d.value());
  return out;
}

std::string ShapeStr(const Shape& s) {
  std::string out = "[";
  for (size_t k = 0; k < s.size(); ++k) {
    if (k) out += ", ";
    out += s[k].str();
  }
  return out + "]";
}

bool ContainsShape(const Shape& s, const std::vector<int64_t>& actual) {
  if (s.size() != actual.size()) return false;
  for (size_t k = 0; k < s.size(); ++k) {
    if (!s[k].contains(actual[k])) return false;
  }
  return true;
}

std::optional<Dim> Intersect(const Dim& a, const Dim& b) {
  const int64_t lo = std::max(a.lo, b.lo);
  const auto hi = MinHi(a.hi, b.hi);
  if (hi && *hi < lo) return std::nullopt;
  return Dim(lo, hi, a.sym ? a.sym : b.sym);
}

Dim Hull(const Dim& a, const Dim& b) {
  std::optional<int64_t> hi;
  if (a.hi && b.hi) hi = std::max(*a.hi, *b.hi);
  return Dim(std::min(a.lo, b.lo), hi,
             a.sym == b.sym ? a.sym : std::optional<std::string>());
}

Dim Numel(const Shape& s) {
  Dim out = Exact(1);
  for (const auto& d : s) out = out * d;
  return out;
}

Shape DimsFromVector(const std::vector<double>& lo,
                     const std::vector<double>& hi) {
  Shape out;
  const size_t n = std::min(lo.size(), hi.size());
  for (size_t k = 0; k < n; ++k) {
    const double a = lo[k], b = hi[k];
    const int64_t lo_i =
        !std::isfinite(a) ? 0 : std::max<int64_t>(0, FloorInt(a));
    std::optional<int64_t> hi_i;
    if (std::isfinite(b)) hi_i = std::max(lo_i, CeilInt(b));
    out.emplace_back(lo_i, hi_i);
  }
  return out;
}

std::optional<Shape> Broadcast2(const Shape& a, const Shape& b) {
  const size_t n = std::max(a.size(), b.size());
  Shape pa(n - a.size(), Exact(1)), pb(n - b.size(), Exact(1));
  pa.insert(pa.end(), a.begin(), a.end());
  pb.insert(pb.end(), b.begin(), b.end());
  Shape out;
  for (size_t k = 0; k < n; ++k) {
    const Dim& da = pa[k];
    const Dim& db = pb[k];
    std::vector<Dim> cases;
    if (da.contains(1)) cases.push_back(db);
    if (db.contains(1)) cases.push_back(da);
    if (auto both = Intersect(da, db)) cases.push_back(*both);
    if (cases.empty()) return std::nullopt;
    Dim d = cases[0];
    for (size_t c = 1; c < cases.size(); ++c) d = Hull(d, cases[c]);
    out.push_back(d);
  }
  return out;
}

std::optional<Shape> Broadcast(const std::vector<Shape>& shapes) {
  std::optional<Shape> out = PyAt(shapes, 0);
  for (size_t k = 1; k < shapes.size(); ++k) {
    if (!out) return std::nullopt;
    out = Broadcast2(*out, shapes[k]);
  }
  return out;
}

std::optional<Shape> Concat(const std::vector<Shape>& shapes, int64_t axis) {
  const int64_t rank = static_cast<int64_t>(PyAt(shapes, 0).size());
  for (const auto& s : shapes) {
    if (static_cast<int64_t>(s.size()) != rank) return std::nullopt;
  }
  const int64_t ax = NormAxis(axis, rank);
  Shape out;
  for (int64_t i = 0; i < rank; ++i) {
    if (i == ax) {
      Dim tot = Exact(0);
      for (const auto& s : shapes) tot = tot + s[i];
      out.push_back(tot);
    } else {
      std::optional<Dim> d = shapes[0][i];
      for (size_t k = 1; k < shapes.size(); ++k) {
        d = d ? Intersect(*d, shapes[k][i]) : std::nullopt;
      }
      if (!d) return std::nullopt;
      out.push_back(*d);
    }
  }
  return out;
}

Shape Gather(const Shape& data, const Shape& indices, int64_t axis) {
  const int64_t ax = NormAxis(axis, static_cast<int64_t>(data.size()));
  Shape out(data.begin(), data.begin() + ax);
  out.insert(out.end(), indices.begin(), indices.end());
  out.insert(out.end(), data.begin() + ax + 1, data.end());
  return out;
}

std::optional<Shape> GatherNd(const Shape& data, const Shape& indices,
                              int64_t batch_dims) {
  if (batch_dims != 0 || indices.empty() || !indices.back().exact()) {
    return std::nullopt;
  }
  const int64_t k = indices.back().value();
  if (k > static_cast<int64_t>(data.size())) return std::nullopt;
  Shape out(indices.begin(), indices.end() - 1);
  auto rest = PySlice(data, k, std::nullopt);
  out.insert(out.end(), rest.begin(), rest.end());
  return out;
}

std::optional<Shape> Squeeze(const Shape& s,
                             const std::optional<std::vector<int64_t>>& axes) {
  const int64_t rank = static_cast<int64_t>(s.size());
  Shape out;
  if (!axes) {
    // Which dims are 1 must be known exactly, otherwise the output rank is
    // unknown.
    for (const auto& d : s) {
      if (d.contains(1) && !d.exact()) return std::nullopt;
    }
    for (const auto& d : s) {
      if (!(d.exact() && d.value() == 1)) out.push_back(d);
    }
    return out;
  }
  std::set<int64_t> drop;
  for (int64_t a : *axes) drop.insert(NormAxis(a, rank));
  for (int64_t i = 0; i < rank; ++i) {
    if (!drop.count(i)) out.push_back(s[i]);
  }
  return out;
}

Shape Unsqueeze(const Shape& s, const std::vector<int64_t>& axes) {
  const int64_t rank = static_cast<int64_t>(s.size() + axes.size());
  std::set<int64_t> ax;
  for (int64_t a : axes) ax.insert(NormAxis(a, rank));
  Shape out;
  size_t it = 0;
  for (int64_t i = 0; i < rank; ++i) {
    if (ax.count(i)) {
      out.push_back(Exact(1));
    } else {
      if (it >= s.size()) throw std::invalid_argument("StopIteration");
      out.push_back(s[it++]);
    }
  }
  return out;
}

Shape Transpose(const Shape& s,
                const std::optional<std::vector<int64_t>>& perm) {
  Shape out;
  if (perm && !perm->empty()) {
    for (int64_t i : *perm) out.push_back(PyAt(s, i));
  } else {
    for (auto it = s.rbegin(); it != s.rend(); ++it) out.push_back(*it);
  }
  return out;
}

Shape Flatten(const Shape& s, int64_t axis) {
  const int64_t ax = axis < 0 ? axis + static_cast<int64_t>(s.size()) : axis;
  return {Numel(PySlice(s, std::nullopt, ax)),
          Numel(PySlice(s, ax, std::nullopt))};
}

std::optional<Shape> Expand(const Shape& s, const Shape& target) {
  return Broadcast2(s, target);
}

std::optional<Shape> Tile(const Shape& s, const Shape& repeats) {
  if (repeats.size() != s.size()) return std::nullopt;
  Shape out;
  for (size_t k = 0; k < s.size(); ++k) out.push_back(s[k] * repeats[k]);
  return out;
}

std::optional<Shape> Reshape(const Shape& s, const std::vector<double>& lo,
                             const std::vector<double>& hi, bool allowzero) {
  std::vector<std::optional<Dim>> out;
  int64_t infer_at = -1;
  const size_t n_t = std::min(lo.size(), hi.size());
  for (size_t i = 0; i < n_t; ++i) {
    const double a = lo[i], b = hi[i];
    if (a == b && a == -1) {
      if (infer_at >= 0) return std::nullopt;
      infer_at = static_cast<int64_t>(i);
      out.emplace_back(std::nullopt);
    } else if (a == b && a == 0 && !allowzero) {
      if (i >= s.size()) return std::nullopt;
      out.emplace_back(s[i]);
    } else if (a < 0 || (a <= 0 && 0 <= b && !allowzero && !(a == b))) {
      return std::nullopt;  // a ranged entry that may be 0 or -1: cannot say
    } else {
      const int64_t l = std::max<int64_t>(0, FloorInt(a));
      std::optional<int64_t> h;
      if (std::isfinite(b)) h = CeilInt(b);
      out.emplace_back(Dim(l, h));
    }
  }
  const Dim n = Numel(s);
  if (infer_at >= 0) {
    Dim rest = Exact(1);
    for (const auto& d : out) {
      if (d) rest = rest * *d;
    }
    if (rest.lo == 0) {
      // a zero in the product makes the inferred dim ill-defined; allow
      // anything up to numel
      out[infer_at] = Dim(0, n.hi);
    } else {
      std::optional<int64_t> hi_;
      if (n.hi) hi_ = *n.hi / rest.lo;
      int64_t lo_ = 0;
      if (rest.hi) lo_ = (n.lo + *rest.hi - 1) / *rest.hi;  // ceil
      out[infer_at] = Dim(lo_, hi_);
    }
  }
  Shape res;
  for (auto& d : out) {
    if (d) res.push_back(*d);
  }
  return res;
}

namespace {

int64_t SliceLen(int64_t n_, int64_t start_, int64_t end_, int64_t step_) {
  const __int128 n = n_, start = start_, end = end_, step = step_;
  __int128 s, e, len;
  if (step > 0) {
    s = std::min(std::max(start < 0 ? start + n : start, __int128(0)), n);
    e = std::min(std::max(end < 0 ? end + n : end, __int128(0)), n);
    len = -FloorDiv(-(e - s), step);
  } else {
    s = std::min(std::max(start < 0 ? start + n : start, __int128(-1)), n - 1);
    e = std::min(std::max(end < 0 ? end + n : end, __int128(-1)), n - 1);
    len = -FloorDiv(-(s - e), -step);
  }
  return static_cast<int64_t>(std::max(__int128(0), len));
}

}  // namespace

std::optional<Shape> Slice(const Shape& s, const std::vector<int64_t>& starts,
                           const std::vector<int64_t>& ends,
                           const std::optional<std::vector<int64_t>>& axes,
                           const std::optional<std::vector<int64_t>>& steps,
                           int64_t enumerate_limit) {
  const int64_t rank = static_cast<int64_t>(s.size());
  std::vector<int64_t> axes_l, steps_l;
  if (!axes) {
    for (size_t k = 0; k < starts.size(); ++k) {
      axes_l.push_back(static_cast<int64_t>(k));
    }
  } else {
    for (int64_t a : *axes) axes_l.push_back(NormAxis(a, rank));
  }
  if (!steps) {
    steps_l.assign(starts.size(), 1);
  } else {
    steps_l = *steps;
  }
  Shape out = s;
  const size_t n = std::min(std::min(starts.size(), ends.size()),
                            std::min(axes_l.size(), steps_l.size()));
  for (size_t k = 0; k < n; ++k) {
    const int64_t st = starts[k], en = ends[k], ax = axes_l[k], sp = steps_l[k];
    const Dim& d = PyAt(s, ax);
    if (sp == 0) return std::nullopt;
    if (!d.hi || *d.hi - d.lo > enumerate_limit) {
      out[ax] = Dim(0, sp == 1 && d.hi ? d.hi : std::nullopt);
      continue;
    }
    int64_t mn = std::numeric_limits<int64_t>::max(),
            mx = std::numeric_limits<int64_t>::min();
    for (int64_t len_n = d.lo; len_n <= *d.hi; ++len_n) {
      const int64_t l = SliceLen(len_n, st, en, sp);
      mn = std::min(mn, l);
      mx = std::max(mx, l);
    }
    out[ax] = Dim(mn, mx);
  }
  return out;
}

namespace {
std::set<int64_t> ReducedAxes(int64_t rank,
                              const std::optional<std::vector<int64_t>>& axes) {
  std::set<int64_t> red;
  if (!axes) {
    for (int64_t i = 0; i < rank; ++i) red.insert(i);
  } else {
    for (int64_t a : *axes) red.insert(NormAxis(a, rank));
  }
  return red;
}
}  // namespace

Shape Reduce(const Shape& s, const std::optional<std::vector<int64_t>>& axes,
             bool keepdims) {
  const int64_t rank = static_cast<int64_t>(s.size());
  const auto red = ReducedAxes(rank, axes);
  Shape out;
  for (int64_t i = 0; i < rank; ++i) {
    if (keepdims) {
      out.push_back(red.count(i) ? Exact(1) : s[i]);
    } else if (!red.count(i)) {
      out.push_back(s[i]);
    }
  }
  return out;
}

Dim ReducedCount(const Shape& s,
                 const std::optional<std::vector<int64_t>>& axes) {
  const int64_t rank = static_cast<int64_t>(s.size());
  const auto red = ReducedAxes(rank, axes);
  Shape sub;
  for (int64_t i = 0; i < rank; ++i) {
    if (red.count(i)) sub.push_back(s[i]);
  }
  return Numel(sub);
}

std::optional<Shape> MatMul(const Shape& a, const Shape& b) {
  if (a.empty() || b.empty()) return std::nullopt;
  Shape a2 = a, b2 = b;
  if (a.size() == 1) a2.insert(a2.begin(), Exact(1));
  if (b.size() == 1) b2.push_back(Exact(1));
  auto batch = Broadcast2(Shape(a2.begin(), a2.end() - 2),
                          Shape(b2.begin(), b2.end() - 2));
  if (!batch) return std::nullopt;
  Shape out = *batch;
  out.push_back(a2[a2.size() - 2]);
  out.push_back(b2.back());
  if (a.size() == 1) out.erase(out.end() - 2);
  if (b.size() == 1) out.pop_back();
  return out;
}

Shape NonZero(const Shape& s, std::optional<int64_t> definitely,
              std::optional<int64_t> possibly,
              std::optional<std::pair<double, double>> value_hull) {
  const Dim n = Numel(s);
  const Dim rank = Exact(static_cast<int64_t>(s.size()));
  if (possibly && definitely) return {rank, Dim(*definitely, *possibly)};
  if (value_hull) {
    const double lo = value_hull->first, hi = value_hull->second;
    if (lo > 0 || hi < 0) return {rank, Dim(n.lo, n.hi)};
    if (lo == 0 && hi == 0) return {rank, Exact(0)};
  }
  return {rank, Dim(0, n.hi)};
}

Shape TopK(const Shape& s, int64_t axis, const Dim& k) {
  const int64_t ax = NormAxis(axis, static_cast<int64_t>(s.size()));
  const Dim& d = s[ax];
  const auto hi = MinHi(k.hi, d.hi);
  const int64_t lo = hi ? std::min(k.lo, *hi) : k.lo;
  Shape out = s;
  out[ax] = Dim(lo, hi);
  return out;
}

Shape Compress(const Shape& s, std::optional<int64_t> axis, const Dim& cond_len,
               std::optional<int64_t> definitely,
               std::optional<int64_t> possibly) {
  Dim d;
  int64_t ax = 0;
  if (!axis) {
    d = Numel(s);
  } else {
    ax = NormAxis(*axis, static_cast<int64_t>(s.size()));
    d = s[ax];
  }
  auto hi = MinHi(d.hi, cond_len.hi);
  int64_t lo = 0;
  if (definitely && possibly) {
    lo = *definitely;
    hi = MinHi(hi, *possibly);
    if (hi && lo > *hi) lo = *hi;
  }
  const Dim kept(lo, hi);
  if (!axis) return {kept};
  Shape out = s;
  out[ax] = kept;
  return out;
}

std::vector<Shape> Unique(const Shape& s, std::optional<int64_t> axis) {
  if (!axis) {
    const Dim n = Numel(s);
    const Dim nu(std::min<int64_t>(1, n.lo), n.hi);
    return {{nu}, {nu}, {Dim(n.lo, n.hi)}, {nu}};
  }
  const int64_t ax = NormAxis(*axis, static_cast<int64_t>(s.size()));
  const Dim& d = s[ax];
  const Dim nu(std::min<int64_t>(1, d.lo), d.hi);
  Shape y = s;
  y[ax] = nu;
  return {y, {nu}, {Dim(d.lo, d.hi)}, {nu}};
}

std::optional<Shape> Nms(const Shape& boxes, const Shape& scores,
                         const Dim& max_per_class) {
  if (boxes.size() != 3 || scores.size() != 3) return std::nullopt;
  const Dim& b = boxes[0];
  const Dim& c = scores[1];
  const Dim& n = boxes[1];
  const Dim per(0, MinHi(max_per_class.hi, n.hi));
  const Dim total = b * c * per;
  return Shape{Dim(0, total.hi), Exact(3)};
}

Dim RangeCount(std::pair<double, double> start, std::pair<double, double> limit,
               std::pair<double, double> delta) {
  const double s0 = start.first, s1 = start.second, l0 = limit.first,
               l1 = limit.second, d0 = delta.first, d1 = delta.second;
  for (double v : {s0, s1, l0, l1, d0, d1}) {
    if (!std::isfinite(v)) return Dim(0, std::nullopt);
  }
  if (d0 > 0) {
    return Dim(std::max<int64_t>(0, CeilInt((l0 - s1) / d1)),
               std::max<int64_t>(0, CeilInt((l1 - s0) / d0)));
  }
  if (d1 < 0) {
    return Dim(std::max<int64_t>(0, CeilInt((l1 - s0) / d0)),
               std::max<int64_t>(0, CeilInt((l0 - s1) / d1)));
  }
  return Dim(0, std::nullopt);  // delta may be 0 or change sign
}

Shape ConstantOfShape(const std::vector<double>& lo,
                      const std::vector<double>& hi) {
  return DimsFromVector(lo, hi);
}

}  // namespace sr

// ===========================================================================
// Host arrays
// ===========================================================================
namespace interval {

namespace {

bool IsFloatType(int32_t t) {
  return t == TensorProto::FLOAT || t == TensorProto::DOUBLE ||
         t == TensorProto::FLOAT16 || t == TensorProto::BFLOAT16;
}

bool IsIntType(int32_t t) {
  switch (t) {
    case TensorProto::INT8:
    case TensorProto::INT16:
    case TensorProto::INT32:
    case TensorProto::INT64:
    case TensorProto::UINT8:
    case TensorProto::UINT16:
    case TensorProto::UINT32:
    case TensorProto::UINT64:
    case TensorProto::BOOL:
      return true;
    default:
      return false;
  }
}

int64_t Prod(const std::vector<int64_t>& s) {
  int64_t n = 1;
  for (int64_t d : s) n *= d;
  return n;
}

std::vector<int64_t> Strides(const std::vector<int64_t>& s) {
  std::vector<int64_t> st(s.size(), 1);
  for (int64_t k = static_cast<int64_t>(s.size()) - 2; k >= 0; --k) {
    st[k] = st[k + 1] * s[k + 1];
  }
  return st;
}

// IEEE half / bfloat16 (round to nearest even, from double).
uint16_t DoubleToHalf(double d) {
  if (std::isnan(d)) return 0x7e00;
  const uint16_t sign = std::signbit(d) ? 0x8000 : 0;
  double a = std::fabs(d);
  if (a >= 65520.0) return sign | 0x7c00;  // rounds to inf
  if (a < std::ldexp(1.0, -25)) {
    // below half the smallest subnormal (ties at exactly 2^-25 go to 0)
    return sign;
  }
  int e;
  std::frexp(a, &e);  // a = m * 2^e, m in [0.5, 1)
  int exp = e - 1;    // a = 1.xxx * 2^exp
  if (exp < -14) {
    // subnormal: value = n * 2^-24
    const double n = std::nearbyint(std::ldexp(a, 24));
    return sign | static_cast<uint16_t>(n);
  }
  double m = std::ldexp(a, -exp);  // [1, 2)
  double frac = std::nearbyint((m - 1.0) * 1024.0);
  if (frac >= 1024.0) {
    frac = 0;
    ++exp;
  }
  if (exp > 15) return sign | 0x7c00;
  return sign | static_cast<uint16_t>(((exp + 15) << 10) |
                                      static_cast<uint16_t>(frac));
}

double HalfToDouble(uint16_t h) {
  const int sign = (h >> 15) & 1, exp = (h >> 10) & 0x1f, frac = h & 0x3ff;
  double v;
  if (exp == 0) {
    v = std::ldexp(static_cast<double>(frac), -24);
  } else if (exp == 31) {
    v = frac ? kNaN : kInf;
  } else {
    v = std::ldexp(1.0 + frac / 1024.0, exp - 15);
  }
  return sign ? -v : v;
}

uint16_t FloatToBF16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if (std::isnan(f)) return static_cast<uint16_t>((u >> 16) | 0x40);
  const uint32_t lsb = (u >> 16) & 1;
  u += 0x7fff + lsb;
  return static_cast<uint16_t>(u >> 16);
}

double BF16ToDouble(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// Round a float64 value to a float dtype's grid (numpy astype).
double RoundToFloatType(double v, int32_t t) {
  switch (t) {
    case TensorProto::FLOAT:
      return static_cast<double>(static_cast<float>(v));
    case TensorProto::FLOAT16:
      return HalfToDouble(DoubleToHalf(v));
    case TensorProto::BFLOAT16:
      return BF16ToDouble(FloatToBF16(static_cast<float>(v)));
    default:
      return v;
  }
}

// numpy's result dtype for a binary op on two arrays, when it is a float
// type narrower than float64 (0 otherwise: the op runs in float64).
int32_t NarrowPromote(int32_t a, int32_t b) {
  auto narrow = [](int32_t t) {
    return t == TensorProto::FLOAT || t == TensorProto::FLOAT16 ||
           t == TensorProto::BFLOAT16;
  };
  if (!narrow(a) || !narrow(b)) return 0;
  if (a == b) return a;
  return TensorProto::FLOAT;
}

// Round a float64 result onto a narrow float dtype the way numpy computes
// it: half/bfloat16 arithmetic runs in float32 and then rounds again.
double RoundNarrow(double v, int32_t t) {
  if (t == TensorProto::FLOAT) return RoundToFloatType(v, t);
  return RoundToFloatType(RoundToFloatType(v, TensorProto::FLOAT), t);
}

// Wrap an int64 to an integer dtype's width (numpy astype from int64).
int64_t WrapInt(int64_t v, int32_t t) {
  switch (t) {
    case TensorProto::INT8:
      return static_cast<int8_t>(v);
    case TensorProto::INT16:
      return static_cast<int16_t>(v);
    case TensorProto::INT32:
      return static_cast<int32_t>(v);
    case TensorProto::UINT8:
      return static_cast<uint8_t>(v);
    case TensorProto::UINT16:
      return static_cast<uint16_t>(v);
    case TensorProto::UINT32:
      return static_cast<uint32_t>(v);
    case TensorProto::BOOL:
      return v != 0;
    default:
      return v;
  }
}

// numpy astype(int) of a float64 (C cast; out of range / NaN -> INT64_MIN as
// x86 cvttsd2si gives).
int64_t DoubleToInt64(double v) {
  if (std::isnan(v) || v >= 9.2233720368547758e18 ||
      v < -9.2233720368547758e18) {
    return std::numeric_limits<int64_t>::min();
  }
  return static_cast<int64_t>(v);
}

int64_t DoubleToIntType(double v, int32_t t) {
  if (t == TensorProto::BOOL) return v != 0 || std::isnan(v);
  if (t == TensorProto::UINT64) {
    if (std::isnan(v) || v < 0 || v >= 1.8446744073709552e19) {
      return std::numeric_limits<int64_t>::min();
    }
    return static_cast<int64_t>(static_cast<uint64_t>(v));
  }
  if (t == TensorProto::INT32 || t == TensorProto::INT16 ||
      t == TensorProto::INT8) {
    if (std::isnan(v) || v >= 2147483648.0 || v < -2147483648.0) {
      return WrapInt(std::numeric_limits<int32_t>::min(), t);
    }
    return WrapInt(static_cast<int32_t>(v), t);
  }
  return WrapInt(DoubleToInt64(v), t);
}

}  // namespace

bool Array::is_float() const { return IsFloatType(dtype); }

int64_t Array::size() const { return Prod(shape); }

std::vector<double> Array::AsDouble() const {
  if (is_float()) return f;
  std::vector<double> out(i.size());
  if (dtype == TensorProto::UINT64) {
    for (size_t k = 0; k < i.size(); ++k) {
      out[k] = static_cast<double>(static_cast<uint64_t>(i[k]));
    }
  } else {
    for (size_t k = 0; k < i.size(); ++k) out[k] = static_cast<double>(i[k]);
  }
  return out;
}

Array Array::Double(std::vector<int64_t> shape, std::vector<double> v) {
  Array a;
  a.shape = std::move(shape);
  a.dtype = TensorProto::DOUBLE;
  a.f = std::move(v);
  return a;
}

Array Array::Full(std::vector<int64_t> shape, double v) {
  const int64_t n = Prod(shape);
  return Double(std::move(shape), std::vector<double>(n, v));
}

namespace {

bool SameValues(const Array& a, const Array& b) {
  // np.array_equal: same shape and every element equal (NaN != NaN)
  if (a.shape != b.shape) return false;
  if (a.is_float() || b.is_float()) {
    const auto x = a.AsDouble(), y = b.AsDouble();
    for (size_t k = 0; k < x.size(); ++k) {
      if (!(x[k] == y[k])) return false;
    }
    return true;
  }
  return a.i == b.i;
}

}  // namespace

bool Interval::IsPoint() const {
  return lo.get() == hi.get() || SameValues(*lo, *hi);
}

Interval Interval::Point(Array a) {
  auto p = std::make_shared<const Array>(std::move(a));
  return Interval{p, p};
}

Interval Interval::Of(Array lo, Array hi) {
  return Interval{std::make_shared<const Array>(std::move(lo)),
                  std::make_shared<const Array>(std::move(hi))};
}

Array ArrayFromTensor(const TensorProto& t) {
  if (t.data_location() == TensorProto::EXTERNAL) {
    throw std::invalid_argument("tensor " + t.name() + " has external data");
  }
  Array a;
  a.shape.assign(t.dims().begin(), t.dims().end());
  a.dtype = t.data_type();
  const int64_t n = Prod(a.shape);
  const bool raw = t.has_raw_data();
  const std::string& rd = t.raw_data();
  auto check = [&](size_t got) {
    if (static_cast<int64_t>(got) != n) {
      throw std::invalid_argument("tensor " + t.name() +
                                  ": element count does not match its dims");
    }
  };
  switch (t.data_type()) {
    case TensorProto::FLOAT: {
      if (raw) {
        for (float x : DecodeLE<float>(rd)) a.f.push_back(x);
      } else {
        for (float x : t.float_data()) a.f.push_back(x);
      }
      break;
    }
    case TensorProto::DOUBLE: {
      if (raw) {
        a.f = DecodeLE<double>(rd);
      } else {
        a.f.assign(t.double_data().begin(), t.double_data().end());
      }
      break;
    }
    case TensorProto::FLOAT16:
    case TensorProto::BFLOAT16: {
      std::vector<uint16_t> bits;
      if (raw) {
        bits = DecodeLE<uint16_t>(rd);
      } else {
        for (int32_t x : t.int32_data())
          bits.push_back(static_cast<uint16_t>(x));
      }
      const bool half = t.data_type() == TensorProto::FLOAT16;
      for (uint16_t b : bits)
        a.f.push_back(half ? HalfToDouble(b) : BF16ToDouble(b));
      break;
    }
    case TensorProto::INT8:
    case TensorProto::UINT8:
    case TensorProto::BOOL:
    case TensorProto::INT16:
    case TensorProto::UINT16:
    case TensorProto::INT32: {
      if (raw) {
        switch (t.data_type()) {
          case TensorProto::INT8:
            for (int8_t x : DecodeLE<int8_t>(rd)) a.i.push_back(x);
            break;
          case TensorProto::UINT8:
            for (uint8_t x : DecodeLE<uint8_t>(rd)) a.i.push_back(x);
            break;
          case TensorProto::BOOL:
            for (uint8_t x : DecodeLE<uint8_t>(rd)) a.i.push_back(x != 0);
            break;
          case TensorProto::INT16:
            for (int16_t x : DecodeLE<int16_t>(rd)) a.i.push_back(x);
            break;
          case TensorProto::UINT16:
            for (uint16_t x : DecodeLE<uint16_t>(rd)) a.i.push_back(x);
            break;
          default:
            for (int32_t x : DecodeLE<int32_t>(rd)) a.i.push_back(x);
        }
      } else {
        for (int32_t x : t.int32_data()) a.i.push_back(WrapInt(x, a.dtype));
      }
      break;
    }
    case TensorProto::INT64: {
      if (raw) {
        a.i = DecodeLE<int64_t>(rd);
      } else {
        a.i.assign(t.int64_data().begin(), t.int64_data().end());
      }
      break;
    }
    case TensorProto::UINT32:
    case TensorProto::UINT64: {
      if (raw) {
        if (t.data_type() == TensorProto::UINT32) {
          for (uint32_t x : DecodeLE<uint32_t>(rd)) a.i.push_back(x);
        } else {
          for (uint64_t x : DecodeLE<uint64_t>(rd))
            a.i.push_back(static_cast<int64_t>(x));
        }
      } else {
        for (uint64_t x : t.uint64_data()) {
          a.i.push_back(t.data_type() == TensorProto::UINT32
                            ? static_cast<int64_t>(static_cast<uint32_t>(x))
                            : static_cast<int64_t>(x));
        }
      }
      break;
    }
    default:
      throw std::invalid_argument("tensor " + t.name() +
                                  ": unsupported data type " +
                                  std::to_string(t.data_type()));
  }
  check(a.is_float() ? a.f.size() : a.i.size());
  return a;
}

TensorProto TensorFromArray(const Array& a, const std::string& name) {
  TensorProto t;
  t.set_name(name);
  t.set_data_type(a.dtype);
  for (int64_t d : a.shape) t.add_dims(d);
  switch (a.dtype) {
    case TensorProto::DOUBLE:
      t.set_raw_data(EncodeLE(a.f));
      break;
    case TensorProto::FLOAT: {
      std::vector<float> v(a.f.begin(), a.f.end());
      t.set_raw_data(EncodeLE(v));
      break;
    }
    case TensorProto::FLOAT16:
    case TensorProto::BFLOAT16: {
      std::vector<uint16_t> v;
      for (double x : a.f) {
        v.push_back(a.dtype == TensorProto::FLOAT16
                        ? DoubleToHalf(x)
                        : FloatToBF16(static_cast<float>(x)));
      }
      t.set_raw_data(EncodeLE(v));
      break;
    }
    case TensorProto::INT8: {
      std::vector<int8_t> v(a.i.begin(), a.i.end());
      t.set_raw_data(EncodeLE(v));
      break;
    }
    case TensorProto::UINT8:
    case TensorProto::BOOL: {
      std::vector<uint8_t> v(a.i.begin(), a.i.end());
      t.set_raw_data(EncodeLE(v));
      break;
    }
    case TensorProto::INT16: {
      std::vector<int16_t> v(a.i.begin(), a.i.end());
      t.set_raw_data(EncodeLE(v));
      break;
    }
    case TensorProto::UINT16: {
      std::vector<uint16_t> v(a.i.begin(), a.i.end());
      t.set_raw_data(EncodeLE(v));
      break;
    }
    case TensorProto::INT32: {
      std::vector<int32_t> v(a.i.begin(), a.i.end());
      t.set_raw_data(EncodeLE(v));
      break;
    }
    case TensorProto::UINT32: {
      std::vector<uint32_t> v(a.i.begin(), a.i.end());
      t.set_raw_data(EncodeLE(v));
      break;
    }
    case TensorProto::INT64:
      t.set_raw_data(EncodeLE(a.i));
      break;
    case TensorProto::UINT64: {
      std::vector<uint64_t> v(a.i.begin(), a.i.end());
      t.set_raw_data(EncodeLE(v));
      break;
    }
    default:
      throw std::invalid_argument("cannot encode data type " +
                                  std::to_string(a.dtype));
  }
  return t;
}

void Widen(std::vector<double>* lo, std::vector<double>* hi) {
  const double eps = 64 * std::numeric_limits<double>::epsilon();
  for (double& v : *lo) {
    if (std::isfinite(v)) v = v - eps * std::fabs(v);
  }
  for (double& v : *hi) {
    if (std::isfinite(v)) v = v + eps * std::fabs(v);
  }
}

// ===========================================================================
// Single-node evaluator (interval.py's _Runner over onnx.reference)
// ===========================================================================
namespace {

struct EvalError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

[[noreturn]] void Fail(const std::string& what) { throw EvalError(what); }

class NodeCtx {
 public:
  NodeCtx(const onnx::NodeProto& n, int64_t opset,
          const std::map<std::string, double>& ov)
      : node(n), opset(opset), ov_(ov) {}

  const onnx::AttributeProto* Find(const std::string& name) const {
    for (const auto& a : node.attribute()) {
      if (a.name() == name) return &a;
    }
    return nullptr;
  }
  bool Has(const std::string& name) const {
    return ov_.count(name) || Find(name) != nullptr;
  }
  int64_t I(const std::string& name, int64_t def) const {
    auto it = ov_.find(name);
    if (it != ov_.end()) return static_cast<int64_t>(it->second);
    const auto* a = Find(name);
    return a ? a->i() : def;
  }
  double F(const std::string& name, double def) const {
    auto it = ov_.find(name);
    if (it != ov_.end()) return it->second;
    const auto* a = Find(name);
    return a ? static_cast<double>(a->f()) : def;
  }
  std::string S(const std::string& name, const std::string& def) const {
    const auto* a = Find(name);
    return a ? a->s() : def;
  }
  std::optional<std::vector<int64_t>> Ints(const std::string& name) const {
    const auto* a = Find(name);
    if (!a) return std::nullopt;
    return std::vector<int64_t>(a->ints().begin(), a->ints().end());
  }
  std::optional<std::vector<double>> Floats(const std::string& name) const {
    const auto* a = Find(name);
    if (!a) return std::nullopt;
    return std::vector<double>(a->floats().begin(), a->floats().end());
  }

  const onnx::NodeProto& node;
  int64_t opset;

 private:
  const std::map<std::string, double>& ov_;
};

Array Promote(const Array& a) {
  if (!a.is_float() || a.dtype == TensorProto::DOUBLE) return a;
  Array b = a;
  b.dtype = TensorProto::DOUBLE;
  return b;
}

Array MakeLike(const Array& proto, std::vector<int64_t> shape) {
  Array a;
  a.shape = std::move(shape);
  a.dtype = proto.dtype;
  const int64_t n = Prod(a.shape);
  if (a.is_float()) {
    a.f.assign(n, 0.0);
  } else {
    a.i.assign(n, 0);
  }
  return a;
}

Array IntArray(std::vector<int64_t> shape, std::vector<int64_t> v,
               int32_t dtype = TensorProto::INT64) {
  Array a;
  a.shape = std::move(shape);
  a.dtype = dtype;
  a.i = std::move(v);
  return a;
}

// numpy broadcasting of shapes; throws when incompatible.
std::vector<int64_t> BroadcastShapes(
    const std::vector<std::vector<int64_t>>& shapes) {
  size_t rank = 0;
  for (const auto& s : shapes) rank = std::max(rank, s.size());
  std::vector<int64_t> out(rank, 1);
  for (const auto& s : shapes) {
    const size_t off = rank - s.size();
    for (size_t k = 0; k < s.size(); ++k) {
      const int64_t d = s[k];
      int64_t& o = out[off + k];
      if (d == o || d == 1) continue;
      if (o == 1) {
        o = d;
      } else {
        Fail("shapes do not broadcast");
      }
    }
  }
  return out;
}

// For each element of `out` (C order), the flat index of the element of an
// array of shape `in` broadcast to it.
std::vector<int64_t> BroadcastIndex(const std::vector<int64_t>& in,
                                    const std::vector<int64_t>& out) {
  const int64_t n = Prod(out);
  std::vector<int64_t> idx(n);
  const size_t rank = out.size(), off = rank - in.size();
  std::vector<int64_t> in_st(rank, 0);
  {
    const auto st = Strides(in);
    for (size_t k = 0; k < in.size(); ++k) {
      in_st[off + k] = in[k] == 1 ? 0 : st[k];
    }
  }
  std::vector<int64_t> pos(rank, 0);
  int64_t cur = 0;
  for (int64_t e = 0; e < n; ++e) {
    idx[e] = cur;
    for (int64_t k = static_cast<int64_t>(rank) - 1; k >= 0; --k) {
      if (++pos[k] < out[k]) {
        cur += in_st[k];
        break;
      }
      cur -= in_st[k] * (out[k] - 1);
      pos[k] = 0;
    }
  }
  return idx;
}

// out[k] = a[idx[k]] (idx < 0: `fill`).
Array Remap(const Array& a, std::vector<int64_t> shape,
            const std::vector<int64_t>& idx, double fill = 0.0) {
  Array o;
  o.shape = std::move(shape);
  o.dtype = a.dtype;
  if (a.is_float()) {
    o.f.resize(idx.size());
    for (size_t k = 0; k < idx.size(); ++k) {
      o.f[k] = idx[k] < 0 ? fill : a.f[idx[k]];
    }
  } else {
    o.i.resize(idx.size());
    const int64_t fi = DoubleToIntType(fill, a.dtype);
    for (size_t k = 0; k < idx.size(); ++k) {
      o.i[k] = idx[k] < 0 ? fi : a.i[idx[k]];
    }
  }
  return o;
}

Array Reshaped(Array a, std::vector<int64_t> shape) {
  if (Prod(shape) != a.size()) Fail("cannot reshape");
  a.shape = std::move(shape);
  return a;
}

std::vector<int64_t> TransposeIndex(const std::vector<int64_t>& shape,
                                    const std::vector<int64_t>& perm,
                                    std::vector<int64_t>* out_shape) {
  const size_t r = shape.size();
  if (perm.size() != r) Fail("perm rank mismatch");
  std::vector<int64_t> os(r), seen(r, 0);
  for (size_t k = 0; k < r; ++k) {
    int64_t p = perm[k];
    if (p < 0) p += static_cast<int64_t>(r);
    if (p < 0 || p >= static_cast<int64_t>(r) || seen[p]++) Fail("bad perm");
    os[k] = shape[p];
  }
  const auto st = Strides(shape);
  std::vector<int64_t> pst(r);
  for (size_t k = 0; k < r; ++k) {
    int64_t p = perm[k] < 0 ? perm[k] + static_cast<int64_t>(r) : perm[k];
    pst[k] = st[p];
  }
  const int64_t n = Prod(os);
  std::vector<int64_t> idx(n);
  std::vector<int64_t> pos(r, 0);
  int64_t cur = 0;
  for (int64_t e = 0; e < n; ++e) {
    idx[e] = cur;
    for (int64_t k = static_cast<int64_t>(r) - 1; k >= 0; --k) {
      if (++pos[k] < os[k]) {
        cur += pst[k];
        break;
      }
      cur -= pst[k] * (os[k] - 1);
      pos[k] = 0;
    }
  }
  *out_shape = os;
  return idx;
}

Array TransposeArr(const Array& a, const std::vector<int64_t>& perm) {
  std::vector<int64_t> os;
  auto idx = TransposeIndex(a.shape, perm, &os);
  return Remap(a, os, idx);
}

std::vector<int64_t> ToInts(const Array& a) {
  if (a.is_float()) {
    std::vector<int64_t> v;
    for (double x : a.f) v.push_back(DoubleToInt64(x));
    return v;
  }
  return a.i;
}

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

enum class RedKind { kSum, kMax, kMin, kProd };

// numpy ufunc.reduce over `axes` (sorted, unique) of a C-contiguous float64
// array: a contiguous trailing block of reduced axes is summed pairwise,
// outer reduced axes accumulate sequentially (numpy's iteration order).
std::vector<double> ReduceF(const std::vector<double>& x,
                            const std::vector<int64_t>& shape,
                            const std::set<int64_t>& axes, RedKind kind,
                            std::vector<int64_t>* out_shape_keep) {
  const int64_t r = static_cast<int64_t>(shape.size());
  std::vector<int64_t> oshape(r);
  for (int64_t k = 0; k < r; ++k) oshape[k] = axes.count(k) ? 1 : shape[k];
  *out_shape_keep = oshape;
  const int64_t on = Prod(oshape);
  // trailing contiguous reduced block (dims of size 1 do not matter)
  int64_t inner = 1;
  int64_t k = r - 1;
  for (; k >= 0 && (axes.count(k) || shape[k] == 1); --k) inner *= shape[k];
  const bool trailing_reduced = inner > 1 || k < r - 1;
  // when nothing trailing is reduced, inner = 1
  const int64_t outer_end = k + 1;  // axes [0, outer_end) are "outer"
  std::vector<int64_t> outer_shape(shape.begin(), shape.begin() + outer_end);
  const int64_t outer_n = Prod(outer_shape);
  std::vector<double> out(on);
  std::vector<bool> init(on, false);
  const auto ost = Strides(oshape);
  std::vector<int64_t> pos(outer_end, 0);
  for (int64_t e = 0; e < outer_n; ++e) {
    int64_t o = 0;
    for (int64_t d = 0; d < outer_end; ++d) {
      if (!axes.count(d)) o += pos[d] * ost[d];
    }
    const double* p = x.data() + e * inner;
    if (inner == 0) {
      if (kind == RedKind::kMax || kind == RedKind::kMin) {
        Fail("zero-size reduction");
      }
      for (int64_t d = outer_end - 1; d >= 0; --d) {
        if (++pos[d] < outer_shape[d]) break;
        pos[d] = 0;
      }
      continue;
    }
    double v;
    if (kind == RedKind::kSum) {
      v = trailing_reduced ? PairwiseSum(p, inner, 1) : p[0];
    } else {
      v = p[0];
      for (int64_t q = 1; q < inner; ++q) {
        const double w = p[q];
        if (kind == RedKind::kProd) {
          v = v * w;
        } else if (std::isnan(v) || std::isnan(w)) {
          v = kNaN;
        } else {
          v = kind == RedKind::kMax ? std::max(v, w) : std::min(v, w);
        }
      }
    }
    if (!init[o]) {
      out[o] = v;
      init[o] = true;
    } else if (kind == RedKind::kSum) {
      out[o] = out[o] + v;
    } else if (kind == RedKind::kProd) {
      out[o] = out[o] * v;
    } else if (std::isnan(out[o]) || std::isnan(v)) {
      out[o] = kNaN;
    } else {
      out[o] =
          kind == RedKind::kMax ? std::max(out[o], v) : std::min(out[o], v);
    }
    for (int64_t d = outer_end - 1; d >= 0; --d) {
      if (++pos[d] < outer_shape[d]) break;
      pos[d] = 0;
    }
  }
  {
    for (int64_t q = 0; q < on; ++q) {
      if (!init[q]) {
        if (kind == RedKind::kMax || kind == RedKind::kMin) {
          Fail("zero-size reduction");
        }
        out[q] = kind == RedKind::kSum ? 0.0 : 1.0;
      }
    }
  }
  return out;
}

std::vector<int64_t> ReduceI(const std::vector<int64_t>& x,
                             const std::vector<int64_t>& shape,
                             const std::set<int64_t>& axes, RedKind kind,
                             std::vector<int64_t>* out_shape_keep) {
  const int64_t r = static_cast<int64_t>(shape.size());
  std::vector<int64_t> oshape(r);
  for (int64_t k = 0; k < r; ++k) oshape[k] = axes.count(k) ? 1 : shape[k];
  *out_shape_keep = oshape;
  const int64_t on = Prod(oshape);
  std::vector<int64_t> out(on);
  std::vector<bool> init(on, false);
  const auto ost = Strides(oshape);
  const int64_t n = Prod(shape);
  std::vector<int64_t> pos(r, 0);
  for (int64_t e = 0; e < n; ++e) {
    int64_t o = 0;
    for (int64_t d = 0; d < r; ++d) {
      if (!axes.count(d)) o += pos[d] * ost[d];
    }
    const int64_t v = x[e];
    if (!init[o]) {
      out[o] = v;
      init[o] = true;
    } else if (kind == RedKind::kSum) {
      out[o] = static_cast<int64_t>(static_cast<uint64_t>(out[o]) +
                                    static_cast<uint64_t>(v));
    } else if (kind == RedKind::kProd) {
      out[o] = static_cast<int64_t>(static_cast<uint64_t>(out[o]) *
                                    static_cast<uint64_t>(v));
    } else {
      out[o] =
          kind == RedKind::kMax ? std::max(out[o], v) : std::min(out[o], v);
    }
    for (int64_t d = r - 1; d >= 0; --d) {
      if (++pos[d] < shape[d]) break;
      pos[d] = 0;
    }
  }
  for (int64_t q = 0; q < on; ++q) {
    if (!init[q]) {
      if (kind == RedKind::kMax || kind == RedKind::kMin) {
        Fail("zero-size reduction");
      }
      out[q] = kind == RedKind::kSum ? 0 : 1;
    }
  }
  return out;
}

double NanMax(double a, double b) {
  return (std::isnan(a) || std::isnan(b)) ? kNaN : std::max(a, b);
}
double NanMin(double a, double b) {
  return (std::isnan(a) || std::isnan(b)) ? kNaN : std::min(a, b);
}

double NpSign(double x) {
  if (std::isnan(x)) return kNaN;
  return x > 0 ? 1.0 : x < 0 ? -1.0 : 0.0;
}

double Sigmoid(double x) {
  // onnx reference: where(x > 0, 1 / (1 + exp(-x)), exp(x) / (1 + exp(x)))
  if (x > 0) return 1.0 / (1.0 + std::exp(-x));
  const double e = std::exp(x);
  return e / (1.0 + e);
}

// Unary float function of an op, or nullptr.
using UFn = double (*)(double, const NodeCtx&);

UFn UnaryFloatFn(const std::string& t) {
  static const std::map<std::string, UFn> fns = {
      {"Relu", [](double x, const NodeCtx&) { return NanMax(x, 0.0); }},
      {"Sigmoid", [](double x, const NodeCtx&) { return Sigmoid(x); }},
      {"Tanh", [](double x, const NodeCtx&) { return std::tanh(x); }},
      {"Exp", [](double x, const NodeCtx&) { return std::exp(x); }},
      {"Log", [](double x, const NodeCtx&) { return std::log(x); }},
      {"Sqrt", [](double x, const NodeCtx&) { return std::sqrt(x); }},
      {"Erf",
       [](double x, const NodeCtx&) {
         // np.vectorize(math.erf, otypes=["f"]): float32 results
         return static_cast<double>(static_cast<float>(std::erf(x)));
       }},
      {"Floor", [](double x, const NodeCtx&) { return std::floor(x); }},
      {"Ceil", [](double x, const NodeCtx&) { return std::ceil(x); }},
      {"Round", [](double x, const NodeCtx&) { return std::nearbyint(x); }},
      {"Sign", [](double x, const NodeCtx&) { return NpSign(x); }},
      {"Abs", [](double x, const NodeCtx&) { return std::fabs(x); }},
      {"Neg", [](double x, const NodeCtx&) { return -x; }},
      {"Reciprocal", [](double x, const NodeCtx&) { return 1.0 / x; }},
      {"Sin", [](double x, const NodeCtx&) { return std::sin(x); }},
      {"Cos", [](double x, const NodeCtx&) { return std::cos(x); }},
      {"Tan", [](double x, const NodeCtx&) { return std::tan(x); }},
      {"Asin", [](double x, const NodeCtx&) { return std::asin(x); }},
      {"Acos", [](double x, const NodeCtx&) { return std::acos(x); }},
      {"Atan", [](double x, const NodeCtx&) { return std::atan(x); }},
      {"Sinh", [](double x, const NodeCtx&) { return std::sinh(x); }},
      {"Cosh", [](double x, const NodeCtx&) { return std::cosh(x); }},
      {"Asinh", [](double x, const NodeCtx&) { return std::asinh(x); }},
      {"Acosh", [](double x, const NodeCtx&) { return std::acosh(x); }},
      {"Atanh", [](double x, const NodeCtx&) { return std::atanh(x); }},
      {"Softplus",
       [](double x, const NodeCtx&) {
         double t = std::exp(x);
         t += 1;
         return std::log(t);
       }},
      {"Softsign",
       [](double x, const NodeCtx&) {
         double t = std::fabs(x);
         t += 1;
         return x / t;
       }},
      {"HardSigmoid",
       [](double x, const NodeCtx& c) {
         const double a = c.F("alpha", 0.2), b = c.F("beta", 0.5);
         return NanMax(0.0, NanMin(1.0, x * a + b));
       }},
      {"Elu",
       [](double x, const NodeCtx& c) {
         const double a = c.F("alpha", 1.0);
         return x > 0 ? x : a * (std::exp(x) - 1);
       }},
      {"Celu",
       [](double x, const NodeCtx& c) {
         const double a = c.F("alpha", 1.0);
         return NanMax(0.0, x) + NanMin(0.0, a * (std::exp(x / a) - 1));
       }},
      {"Selu",
       [](double x, const NodeCtx& c) {
         const double a = c.F("alpha", 1.67326319217681884765625);
         const double g = c.F("gamma", 1.05070102214813232421875);
         return (x > 0 ? x : std::exp(x) * a - a) * g;
       }},
      {"LeakyRelu",
       [](double x, const NodeCtx& c) {
         const double a = c.F("alpha", 0.01);
         double sign = x > 0 ? 1.0 : 0.0;
         sign -= (sign - 1) * a;
         return x * sign;
       }},
      {"ThresholdedRelu",
       [](double x, const NodeCtx& c) {
         const double a = c.F("alpha", 1.0);
         return x > a ? x : 0.0;
       }},
      {"HardSwish",
       [](double x, const NodeCtx&) {
         return x * NanMax(0.0, NanMin(1.0, x * (1.0 / 6) + 0.5));
       }},
  };
  auto it = fns.find(t);
  return it == fns.end() ? nullptr : it->second;
}

// Elementwise binary on same-dtype operands (OpRunBinary's dtype check).
Array Binary(const std::string& t, const Array& a, const Array& b) {
  if (a.dtype != b.dtype) Fail("input type mismatch");
  const auto os = BroadcastShapes({a.shape, b.shape});
  const auto ia = BroadcastIndex(a.shape, os), ib = BroadcastIndex(b.shape, os);
  const int64_t n = Prod(os);
  const bool cmp = t == "Equal" || t == "Less" || t == "Greater" ||
                   t == "LessOrEqual" || t == "GreaterOrEqual";
  const bool logic = t == "And" || t == "Or" || t == "Xor";
  Array o;
  o.shape = os;
  if (cmp || logic) {
    o.dtype = TensorProto::BOOL;
    o.i.resize(n);
    for (int64_t k = 0; k < n; ++k) {
      bool r;
      if (a.is_float()) {
        const double x = a.f[ia[k]], y = b.f[ib[k]];
        if (t == "Equal")
          r = x == y;
        else if (t == "Less")
          r = x < y;
        else if (t == "Greater")
          r = x > y;
        else if (t == "LessOrEqual")
          r = x <= y;
        else if (t == "GreaterOrEqual")
          r = x >= y;
        else if (t == "And")
          r = (x != 0) && (y != 0);
        else if (t == "Or")
          r = (x != 0) || (y != 0);
        else
          r = (x != 0) != (y != 0);
      } else {
        const int64_t x = a.i[ia[k]], y = b.i[ib[k]];
        if (t == "Equal")
          r = x == y;
        else if (t == "Less")
          r = x < y;
        else if (t == "Greater")
          r = x > y;
        else if (t == "LessOrEqual")
          r = x <= y;
        else if (t == "GreaterOrEqual")
          r = x >= y;
        else if (t == "And")
          r = (x != 0) && (y != 0);
        else if (t == "Or")
          r = (x != 0) || (y != 0);
        else
          r = (x != 0) != (y != 0);
      }
      o.i[k] = r;
    }
    return o;
  }
  o.dtype = a.dtype;
  if (a.is_float()) {
    o.f.resize(n);
    for (int64_t k = 0; k < n; ++k) {
      const double x = a.f[ia[k]], y = b.f[ib[k]];
      double r;
      if (t == "Add")
        r = x + y;
      else if (t == "Sub")
        r = x - y;
      else if (t == "Mul")
        r = x * y;
      else if (t == "Div")
        r = x / y;
      else if (t == "Max")
        r = NanMax(x, y);
      else if (t == "Min")
        r = NanMin(x, y);
      else
        Fail("binary " + t);
      o.f[k] = r;
    }
    return o;
  }
  if (a.dtype == TensorProto::BOOL) Fail("arithmetic on bool");
  o.i.resize(n);
  for (int64_t k = 0; k < n; ++k) {
    const int64_t x = a.i[ia[k]], y = b.i[ib[k]];
    const uint64_t ux = static_cast<uint64_t>(x), uy = static_cast<uint64_t>(y);
    int64_t r;
    if (t == "Add")
      r = static_cast<int64_t>(ux + uy);
    else if (t == "Sub")
      r = static_cast<int64_t>(ux - uy);
    else if (t == "Mul")
      r = static_cast<int64_t>(ux * uy);
    else if (t == "Div") {
      // truncation toward zero; numpy's x // 0 == 0
      if (y == 0)
        r = 0;
      else if (x == std::numeric_limits<int64_t>::min() && y == -1)
        r = x;
      else
        r = x / y;
    } else if (t == "Max")
      r = std::max(x, y);
    else if (t == "Min")
      r = std::min(x, y);
    else
      Fail("binary " + t);
    o.i[k] = WrapInt(r, o.dtype);
  }
  return o;
}

// numpy result type of mixed-dtype data (np.concatenate / np.maximum chain).
int32_t PromoteTypes(int32_t a, int32_t b) {
  if (a == b) return a;
  if (IsFloatType(a) || IsFloatType(b)) return TensorProto::DOUBLE;
  if (a == TensorProto::BOOL) return b;
  if (b == TensorProto::BOOL) return a;
  return TensorProto::INT64;
}

Array CastArr(const Array& a, int32_t to) {
  Array o;
  o.shape = a.shape;
  o.dtype = to;
  if (IsFloatType(to)) {
    const auto v = a.AsDouble();
    o.f.resize(v.size());
    for (size_t k = 0; k < v.size(); ++k) o.f[k] = RoundToFloatType(v[k], to);
  } else if (IsIntType(to)) {
    o.i.resize(static_cast<size_t>(a.size()));
    if (a.is_float()) {
      for (size_t k = 0; k < a.f.size(); ++k)
        o.i[k] = DoubleToIntType(a.f[k], to);
    } else {
      for (size_t k = 0; k < a.i.size(); ++k) {
        o.i[k] = to == TensorProto::BOOL ? (a.i[k] != 0) : WrapInt(a.i[k], to);
      }
    }
  } else {
    Fail("cast to unsupported type");
  }
  return o;
}

Array ConcatArr(const std::vector<Array>& ins, int64_t axis) {
  if (ins.empty()) Fail("concat of nothing");
  const int64_t r = static_cast<int64_t>(ins[0].shape.size());
  if (r == 0) Fail("concat of scalars");
  const int64_t ax = axis < 0 ? axis + r : axis;
  if (ax < 0 || ax >= r) Fail("concat axis");
  int32_t dt = ins[0].dtype;
  std::vector<int64_t> os = ins[0].shape;
  os[ax] = 0;
  for (const auto& a : ins) {
    if (static_cast<int64_t>(a.shape.size()) != r) Fail("concat rank");
    for (int64_t k = 0; k < r; ++k) {
      if (k != ax && a.shape[k] != os[k]) Fail("concat dims");
    }
    os[ax] += a.shape[ax];
    dt = PromoteTypes(dt, a.dtype);
  }
  Array o;
  o.shape = os;
  o.dtype = dt;
  const int64_t outer = Prod(std::vector<int64_t>(os.begin(), os.begin() + ax));
  const int64_t inner =
      Prod(std::vector<int64_t>(os.begin() + ax + 1, os.end()));
  for (int64_t p = 0; p < outer; ++p) {
    for (const auto& a : ins) {
      const int64_t chunk = a.shape[ax] * inner;
      if (IsFloatType(dt)) {
        const auto v = a.AsDouble();
        o.f.insert(o.f.end(), v.begin() + p * chunk,
                   v.begin() + (p + 1) * chunk);
      } else {
        o.i.insert(o.i.end(), a.i.begin() + p * chunk,
                   a.i.begin() + (p + 1) * chunk);
      }
    }
  }
  return o;
}

// numpy-style slice of one axis: [start, stop) by step after clamping.
std::vector<int64_t> SliceAxisIndices(int64_t dim, int64_t start, int64_t end,
                                      int64_t step) {
  std::vector<int64_t> v;
  if (step == 0) Fail("slice step 0");
  const __int128 n = dim;
  __int128 s = start, e = end;
  if (step > 0) {
    if (s < 0) s += n;
    if (e < 0) e += n;
    s = std::clamp<__int128>(s, 0, n);
    e = std::clamp<__int128>(e, 0, n);
    for (__int128 q = s; q < e; q += step) v.push_back(static_cast<int64_t>(q));
  } else {
    if (s < 0) s += n;
    if (e < 0) e += n;
    s = std::clamp<__int128>(s, -1, n - 1);
    e = std::clamp<__int128>(e, -1, n - 1);
    for (__int128 q = s; q > e; q += step) v.push_back(static_cast<int64_t>(q));
  }
  return v;
}

// Select per-axis index lists (outer product) -> Remap index.
Array SelectAxes(const Array& a, const std::vector<std::vector<int64_t>>& sel) {
  const size_t r = a.shape.size();
  std::vector<int64_t> os(r);
  for (size_t k = 0; k < r; ++k) os[k] = static_cast<int64_t>(sel[k].size());
  const auto st = Strides(a.shape);
  const int64_t n = Prod(os);
  std::vector<int64_t> idx(n), pos(r, 0);
  for (int64_t e = 0; e < n; ++e) {
    int64_t off = 0;
    for (size_t k = 0; k < r; ++k) off += sel[k][pos[k]] * st[k];
    idx[e] = off;
    for (int64_t k = static_cast<int64_t>(r) - 1; k >= 0; --k) {
      if (++pos[k] < os[k]) break;
      pos[k] = 0;
    }
  }
  return Remap(a, os, idx);
}

std::set<int64_t> NormAxes(const std::vector<int64_t>& axes, int64_t r) {
  std::set<int64_t> s;
  for (int64_t a : axes) {
    const int64_t x = a < 0 ? a + r : a;
    if (x < 0 || x >= r) Fail("axis out of range");
    if (!s.insert(x).second) Fail("repeated axis");
  }
  return s;
}

Array ReduceOp(const NodeCtx& c, const std::vector<Array>& ins) {
  const std::string& t = c.node.op_type();
  const Array& x = ins[0];
  const int64_t r = static_cast<int64_t>(x.shape.size());
  std::optional<std::vector<int64_t>> axes;
  const bool input_axes = (t == "ReduceSum" && c.opset >= 13) || c.opset >= 18;
  if (input_axes) {
    if (ins.size() > 1) axes = ToInts(ins[1]);
  } else {
    axes = c.Ints("axes");
  }
  const bool keep = c.I("keepdims", 1) != 0;
  std::set<int64_t> ax;
  if (!axes || axes->empty()) {
    if (input_axes && c.I("noop_with_empty_axes", 0)) return x;
    for (int64_t k = 0; k < r; ++k) ax.insert(k);
  } else {
    ax = NormAxes(*axes, r);
  }
  RedKind kind;
  if (t == "ReduceSum" || t == "ReduceMean")
    kind = RedKind::kSum;
  else if (t == "ReduceMax")
    kind = RedKind::kMax;
  else if (t == "ReduceMin")
    kind = RedKind::kMin;
  else if (t == "ReduceProd")
    kind = RedKind::kProd;
  else
    Fail(t);
  std::vector<int64_t> ks;
  Array o;
  o.dtype = x.dtype;
  if (x.is_float()) {
    o.f = ReduceF(x.f, x.shape, ax, kind, &ks);
    if (t == "ReduceMean") {
      const double cnt =
          static_cast<double>(x.size() / std::max<int64_t>(1, Prod(ks)));
      for (double& v : o.f) v = v / cnt;
    }
  } else {
    if (t == "ReduceMean") Fail("integer mean");
    o.i = ReduceI(x.i, x.shape, ax, kind, &ks);
  }
  if (keep) {
    o.shape = ks;
  } else {
    for (int64_t k = 0; k < r; ++k) {
      if (!ax.count(k)) o.shape.push_back(x.shape[k]);
    }
  }
  return o;
}

// MatMul of float64 arrays (numpy broadcasting of batch dims).
Array MatMulArr(const Array& a0, const Array& b0) {
  if (a0.dtype != b0.dtype) Fail("matmul dtype");
  if (!a0.is_float()) Fail("integer matmul");
  if (a0.shape.empty() || b0.shape.empty()) Fail("matmul of a scalar");
  std::vector<int64_t> as = a0.shape, bs = b0.shape;
  if (as.size() == 1) as.insert(as.begin(), 1);
  if (bs.size() == 1) bs.push_back(1);
  const int64_t M = as[as.size() - 2], K = as.back(), K2 = bs[bs.size() - 2],
                N = bs.back();
  if (K != K2) Fail("matmul inner dims");
  std::vector<int64_t> ab(as.begin(), as.end() - 2),
      bb(bs.begin(), bs.end() - 2);
  const auto batch = BroadcastShapes({ab, bb});
  const auto ia = BroadcastIndex(ab, batch), ib = BroadcastIndex(bb, batch);
  const int64_t nb = Prod(batch);
  std::vector<double> out(nb * M * N);
  for (int64_t q = 0; q < nb; ++q) {
    const double* A = a0.f.data() + ia[q] * M * K;
    const double* B = b0.f.data() + ib[q] * K * N;
    double* C = out.data() + q * M * N;
    for (int64_t m = 0; m < M; ++m) {
      for (int64_t n = 0; n < N; ++n) {
        double s = 0;
        for (int64_t k = 0; k < K; ++k) s += A[m * K + k] * B[k * N + n];
        C[m * N + n] = s;
      }
    }
  }
  std::vector<int64_t> os = batch;
  if (a0.shape.size() > 1) os.push_back(M);
  if (b0.shape.size() > 1) os.push_back(N);
  return Array::Double(os, std::move(out));
}

Array GemmArr(const NodeCtx& c, const std::vector<Array>& ins) {
  Array A = ins[0], B = ins[1];
  if (!A.is_float() || A.dtype != B.dtype) Fail("gemm dtype");
  if (A.shape.size() != 2 || B.shape.size() != 2) Fail("gemm rank");
  if (c.I("transA", 0)) A = TransposeArr(A, {1, 0});
  if (c.I("transB", 0)) B = TransposeArr(B, {1, 0});
  const double alpha = c.F("alpha", 1.0), beta = c.F("beta", 1.0);
  Array o = MatMulArr(A, B);
  for (double& v : o.f) v = v * alpha;
  if (ins.size() > 2 && beta != 0) {
    const Array& C = ins[2];
    const auto ic = BroadcastIndex(C.shape, o.shape);
    if (BroadcastShapes({o.shape, C.shape}) != o.shape) Fail("gemm C shape");
    const auto cv = C.AsDouble();
    for (size_t k = 0; k < o.f.size(); ++k) o.f[k] += cv[ic[k]] * beta;
  }
  return o;
}

struct ConvGeom {
  std::vector<int64_t> kernel, strides, dil, pads_begin, pads_end, out;
};

ConvGeom ConvGeometry(const NodeCtx& c, const std::vector<int64_t>& xs,
                      const std::vector<int64_t>& wshape) {
  const size_t sp = xs.size() - 2;
  ConvGeom g;
  g.kernel =
      c.Ints("kernel_shape")
          .value_or(std::vector<int64_t>(wshape.begin() + 2, wshape.end()));
  g.strides = c.Ints("strides").value_or(std::vector<int64_t>(sp, 1));
  g.dil = c.Ints("dilations").value_or(std::vector<int64_t>(sp, 1));
  auto pads = c.Ints("pads").value_or(std::vector<int64_t>(2 * sp, 0));
  if (g.kernel.size() != sp || g.strides.size() != sp || g.dil.size() != sp ||
      pads.size() != 2 * sp) {
    Fail("conv attribute rank");
  }
  const std::string ap = c.S("auto_pad", "NOTSET");
  g.pads_begin.assign(pads.begin(), pads.begin() + sp);
  g.pads_end.assign(pads.begin() + sp, pads.end());
  for (size_t i = 0; i < sp; ++i) {
    const int64_t ek = (g.kernel[i] - 1) * g.dil[i] + 1;
    if (ap == "SAME_UPPER" || ap == "SAME_LOWER" || ap == "VALID") {
      // onnx reference: pads from X.shape[i] -- the batch/channel dims, not
      // the spatial ones (a quirk of the reference kept for parity)
      const int64_t d = xs[i];
      const int64_t target = (d + g.strides[i] - 1) / g.strides[i];
      const int64_t need = (target - 1) * g.strides[i] + ek - d;
      // (VALID gets SAME_UPPER's padding there too)
      const int64_t head = static_cast<int64_t>(
          ap == "SAME_LOWER" ? FloorDiv(need + 1, 2) : FloorDiv(need, 2));
      g.pads_begin[i] = head;
      g.pads_end[i] = need - head;
    } else if (ap != "NOTSET") {
      Fail("auto_pad");
    }
    const int64_t o =
        (xs[2 + i] + g.pads_begin[i] + g.pads_end[i] - ek) / g.strides[i] + 1;
    if (o < 0) Fail("conv output size");
    g.out.push_back(o);
  }
  return g;
}

Array ConvArr(const NodeCtx& c, const std::vector<Array>& ins) {
  const Array& X = ins[0];
  const Array& W = ins[1];
  if (!X.is_float() || X.dtype != W.dtype) Fail("conv dtype");
  if (X.shape.size() < 3 || W.shape.size() != X.shape.size()) Fail("conv rank");
  const int64_t group = c.I("group", 1);
  const int64_t N = X.shape[0], C = X.shape[1], M = W.shape[0], Cg = W.shape[1];
  if (C != Cg * group || M % group != 0) Fail("conv shapes");
  const ConvGeom g = ConvGeometry(c, X.shape, W.shape);
  const size_t sp = X.shape.size() - 2;
  std::vector<int64_t> os = {N, M};
  os.insert(os.end(), g.out.begin(), g.out.end());
  const int64_t opix = Prod(g.out), kpix = Prod(g.kernel);
  const std::vector<int64_t> xsp(X.shape.begin() + 2, X.shape.end());
  const int64_t ipix = Prod(xsp);
  const auto xst = Strides(xsp);
  const auto kst = Strides(g.kernel);
  const auto ost = Strides(g.out);
  std::vector<double> out(N * M * opix, 0.0);
  const int64_t mg = M / group;
  std::vector<double> bias;
  if (ins.size() > 2) bias = ins[2].AsDouble();
  std::vector<int64_t> opos(sp), kpos(sp);
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t m = 0; m < M; ++m) {
      const int64_t gi = m / mg;
      for (int64_t op = 0; op < opix; ++op) {
        int64_t rem = op;
        for (size_t s = 0; s < sp; ++s) {
          opos[s] = rem / ost[s];
          rem %= ost[s];
        }
        // the reference starts from the bias (group 1) or adds it last
        double acc = 0;
        if (ins.size() > 2 && group == 1) acc = bias.at(m);
        for (int64_t cc = 0; cc < Cg; ++cc) {
          const int64_t ch = gi * Cg + cc;
          double s_acc = 0;
          for (int64_t kp = 0; kp < kpix; ++kp) {
            int64_t r2 = kp, off = 0;
            bool inside = true;
            for (size_t s = 0; s < sp; ++s) {
              kpos[s] = r2 / kst[s];
              r2 %= kst[s];
              const int64_t ip =
                  opos[s] * g.strides[s] - g.pads_begin[s] + kpos[s] * g.dil[s];
              if (ip < 0 || ip >= xsp[s]) {
                inside = false;
                break;
              }
              off += ip * xst[s];
            }
            if (!inside) continue;
            s_acc +=
                X.f[(n * C + ch) * ipix + off] * W.f[(m * Cg + cc) * kpix + kp];
          }
          acc += s_acc;
        }
        if (ins.size() > 2 && group != 1) acc = acc + bias.at(m);
        out[(n * M + m) * opix + op] = acc;
      }
    }
  }
  return Array::Double(os, std::move(out));
}

Array ConvTransposeArr(const NodeCtx& c, const std::vector<Array>& ins) {
  const Array& X = ins[0];
  const Array& W = ins[1];
  if (!X.is_float() || X.dtype != W.dtype) Fail("convtranspose dtype");
  if (X.shape.size() < 3 || W.shape.size() != X.shape.size()) Fail("rank");
  if (c.Has("output_shape")) Fail("convtranspose output_shape");
  const std::string ap = c.S("auto_pad", "NOTSET");
  if (ap != "NOTSET") Fail("convtranspose auto_pad");
  const int64_t group = c.I("group", 1);
  const size_t sp = X.shape.size() - 2;
  const int64_t N = X.shape[0], C = X.shape[1], Mg = W.shape[1];
  if (W.shape[0] != C || C % group != 0) Fail("convtranspose shapes");
  const int64_t M = Mg * group, Cg = C / group;
  const std::vector<int64_t> kernel =
      c.Ints("kernel_shape")
          .value_or(std::vector<int64_t>(W.shape.begin() + 2, W.shape.end()));
  const auto strides = c.Ints("strides").value_or(std::vector<int64_t>(sp, 1));
  const auto dil = c.Ints("dilations").value_or(std::vector<int64_t>(sp, 1));
  const auto pads = c.Ints("pads").value_or(std::vector<int64_t>(2 * sp, 0));
  const auto opad =
      c.Ints("output_padding").value_or(std::vector<int64_t>(sp, 0));
  std::vector<int64_t> xsp(X.shape.begin() + 2, X.shape.end()), osp(sp);
  for (size_t s = 0; s < sp; ++s) {
    osp[s] = strides[s] * (xsp[s] - 1) + opad[s] +
             ((kernel[s] - 1) * dil[s] + 1) - pads[s] - pads[sp + s];
    if (osp[s] < 0) Fail("convtranspose output size");
  }
  std::vector<int64_t> os = {N, M};
  os.insert(os.end(), osp.begin(), osp.end());
  const int64_t ipix = Prod(xsp), opix = Prod(osp), kpix = Prod(kernel);
  const auto xst = Strides(xsp), ost = Strides(osp), kst = Strides(kernel);
  std::vector<double> out(N * M * opix, 0.0);
  std::vector<int64_t> ipos(sp), kpos(sp);
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t ch = 0; ch < C; ++ch) {
      const int64_t gi = ch / Cg;
      for (int64_t ip = 0; ip < ipix; ++ip) {
        int64_t rem = ip;
        for (size_t s = 0; s < sp; ++s) {
          ipos[s] = rem / xst[s];
          rem %= xst[s];
        }
        const double xv = X.f[(n * C + ch) * ipix + ip];
        for (int64_t mm = 0; mm < Mg; ++mm) {
          for (int64_t kp = 0; kp < kpix; ++kp) {
            int64_t r2 = kp, off = 0;
            bool inside = true;
            for (size_t s = 0; s < sp; ++s) {
              kpos[s] = r2 / kst[s];
              r2 %= kst[s];
              const int64_t o =
                  ipos[s] * strides[s] + kpos[s] * dil[s] - pads[s];
              if (o < 0 || o >= osp[s]) {
                inside = false;
                break;
              }
              off += o * ost[s];
            }
            if (!inside) continue;
            const int64_t m = gi * Mg + mm;
            out[(n * M + m) * opix + off] +=
                xv * W.f[(ch * Mg + mm) * kpix + kp];
          }
        }
      }
    }
  }
  if (ins.size() > 2) {
    const auto b = ins[2].AsDouble();
    for (int64_t n = 0; n < N; ++n) {
      for (int64_t m = 0; m < M; ++m) {
        for (int64_t q = 0; q < opix; ++q)
          out[(n * M + m) * opix + q] += b.at(m);
      }
    }
  }
  return Array::Double(os, std::move(out));
}

// onnx reference CommonPool (AVG / MAX).
Array PoolArr(const NodeCtx& c, const Array& X, bool is_max) {
  if (!X.is_float()) Fail("integer pool");
  if (X.shape.size() < 3) Fail("pool rank");
  const size_t sp = X.shape.size() - 2;
  const auto kernel = c.Ints("kernel_shape");
  if (!kernel || kernel->size() != sp) Fail("kernel_shape");
  auto strides = c.Ints("strides").value_or(std::vector<int64_t>(sp, 1));
  if (strides.empty()) strides.assign(sp, 1);
  auto dil = c.Ints("dilations").value_or(std::vector<int64_t>(sp, 1));
  auto pads = c.Ints("pads").value_or(std::vector<int64_t>(2 * sp, 0));
  if (pads.empty()) pads.assign(2 * sp, 0);
  if (strides.size() != sp || dil.size() != sp || pads.size() != 2 * sp) {
    Fail("pool attribute rank");
  }
  const int64_t cip = is_max ? 0 : c.I("count_include_pad", 0);
  const bool ceil_mode = c.I("ceil_mode", 0) != 0;
  const std::string ap = c.S("auto_pad", "NOTSET");
  const std::vector<int64_t> xsp(X.shape.begin() + 2, X.shape.end());
  std::vector<int64_t> out(sp), extra(2 * sp);
  if (ap == "SAME_UPPER" || ap == "SAME_LOWER" || ap == "VALID") {
    if (ceil_mode) Fail("ceil_mode with auto_pad");
    for (size_t i = 0; i < sp; ++i) {
      if (ap == "VALID") {
        out[i] = static_cast<int64_t>(std::floor(
                     static_cast<double>(xsp[i] - (*kernel)[i]) / strides[i])) +
                 1;
      } else {
        out[i] = static_cast<int64_t>(
                     std::floor(static_cast<double>(xsp[i] - 1) / strides[i])) +
                 1;
      }
    }
    std::vector<int64_t> ps(sp, 0);
    if (ap != "VALID") {
      for (size_t i = 0; i < sp; ++i) {
        ps[i] = (out[i] - 1) * strides[i] + (*kernel)[i] - xsp[i];
      }
    }
    for (size_t i = 0; i < sp; ++i) {
      if (ap == "SAME_UPPER") {
        extra[i] = FloorDiv(ps[i], 2);
        extra[sp + i] = ps[i] - FloorDiv(ps[i], 2);
      } else if (ap == "SAME_LOWER") {
        extra[i] = ps[i] - FloorDiv(ps[i], 2);
        extra[sp + i] = FloorDiv(ps[i], 2);
      } else {
        extra[i] = extra[sp + i] = 0;
      }
    }
    pads = extra;
  } else if (ap == "NOTSET") {
    for (size_t i = 0; i < sp; ++i) {
      const double ds = static_cast<double>(xsp[i] + pads[i] + pads[sp + i] -
                                            dil[i] * ((*kernel)[i] - 1) - 1) /
                            static_cast<double>(strides[i]) +
                        1;
      if (ceil_mode) {
        out[i] = static_cast<int64_t>(std::ceil(ds));
        if ((out[i] - 1) * strides[i] >= xsp[i] + pads[i]) --out[i];
      } else {
        out[i] = static_cast<int64_t>(std::floor(ds));
      }
    }
    extra = pads;
    for (size_t i = 0; i < sp; ++i) {
      const int64_t sw = ((*kernel)[i] - 1) * dil[i] + 1;
      const int64_t need = (out[i] - 1) * strides[i] + sw;
      const int64_t e = need - xsp[i] - pads[i] - pads[sp + i];
      if (e > 0) {
        extra[i] += e / 2;
        extra[sp + i] += e - e / 2;
      }
    }
  } else {
    Fail("auto_pad");
  }
  // padded input
  std::vector<int64_t> psz(sp);
  for (size_t i = 0; i < sp; ++i) {
    psz[i] = xsp[i] + extra[i] + extra[sp + i];
    if (extra[i] < 0 || extra[sp + i] < 0) Fail("negative pad");
  }
  const double pad_value = (is_max || cip == 0) ? kNaN : 0.0;
  const int64_t N = X.shape[0], C = X.shape[1];
  const int64_t xp = Prod(xsp), pp = Prod(psz);
  const auto xst = Strides(xsp), pst = Strides(psz);
  std::vector<double> padded(N * C * pp, pad_value);
  {
    std::vector<int64_t> pos(sp, 0);
    for (int64_t q = 0; q < xp; ++q) {
      int64_t off = 0, rem = q;
      for (size_t s = 0; s < sp; ++s) {
        pos[s] = rem / xst[s];
        rem %= xst[s];
        off += (pos[s] + extra[s]) * pst[s];
      }
      for (int64_t nc = 0; nc < N * C; ++nc)
        padded[nc * pp + off] = X.f[nc * xp + q];
    }
  }
  // iteration ranges as the reference computes them (pads_required = extra)
  std::vector<int64_t> iters(sp);
  for (size_t i = 0; i < sp; ++i) {
    iters[i] = static_cast<int64_t>(
        static_cast<double>(xsp[i] + extra[i] + extra[sp + i] -
                            (1 + ((*kernel)[i] - 1) * dil[i])) /
            strides[i] +
        1);
    if (iters[i] < 0) iters[i] = 0;
  }
  std::vector<int64_t> os = {N, C};
  os.insert(os.end(), out.begin(), out.end());
  const int64_t opix = Prod(out);
  std::vector<double> y(N * C * opix, 0.0);
  const auto ost = Strides(out);
  const int64_t itn = Prod(iters);
  const auto itst = Strides(iters);
  std::vector<std::vector<int64_t>> pix(sp);
  std::vector<int64_t> ipos(sp);
  std::vector<double> vals;
  for (int64_t nc = 0; nc < N * C; ++nc) {
    for (int64_t it = 0; it < itn; ++it) {
      int64_t rem = it, oo = 0;
      bool in_out = true;
      for (size_t s = 0; s < sp; ++s) {
        ipos[s] = rem / itst[s];
        rem %= itst[s];
        if (ipos[s] >= out[s]) in_out = false;
        oo += ipos[s] * ost[s];
        pix[s].clear();
        const int64_t b = strides[s] * ipos[s];
        const int64_t e = b + (1 + ((*kernel)[s] - 1) * dil[s]);
        for (int64_t p = b; p < e; p += dil[s]) {
          if (p < xsp[s] + pads[s] + pads[sp + s]) pix[s].push_back(p);
        }
      }
      if (!in_out) Fail("pool output index");
      vals.clear();
      int64_t wn = 1;
      for (size_t s = 0; s < sp; ++s) wn *= static_cast<int64_t>(pix[s].size());
      std::vector<size_t> wp(sp, 0);
      for (int64_t w = 0; w < wn; ++w) {
        int64_t off = 0;
        for (size_t s = 0; s < sp; ++s) {
          if (pix[s][wp[s]] >= psz[s]) Fail("pool window out of bounds");
          off += pix[s][wp[s]] * pst[s];
        }
        vals.push_back(padded[nc * pp + off]);
        for (int64_t s = static_cast<int64_t>(sp) - 1; s >= 0; --s) {
          if (++wp[s] < pix[s].size()) break;
          wp[s] = 0;
        }
      }
      if (!(cip == 1 && !is_max)) {
        vals.erase(std::remove_if(vals.begin(), vals.end(),
                                  [](double v) { return std::isnan(v); }),
                   vals.end());
      }
      double r;
      if (is_max) {
        if (vals.empty()) Fail("max of an empty window");
        r = vals[0];
        for (double v : vals) r = NanMax(r, v);
      } else {
        if (vals.empty()) {
          r = kNaN;
        } else {
          r = PairwiseSum(vals.data(), static_cast<int64_t>(vals.size()), 1) /
              static_cast<double>(vals.size());
        }
      }
      y[nc * opix + oo] = r;
    }
  }
  return Array::Double(os, std::move(y));
}

Array PadArr(const NodeCtx& c, const std::vector<Array>& ins) {
  const Array& x = ins[0];
  std::vector<int64_t> pads;
  double cv = 0.0;
  std::optional<std::vector<int64_t>> axes;
  if (c.opset < 11) {
    pads = c.Ints(c.opset < 2 ? "paddings" : "pads")
               .value_or(std::vector<int64_t>{});
    cv = c.F("value", 0.0);
  } else {
    if (ins.size() < 2) Fail("pad without pads");
    pads = ToInts(ins[1]);
    if (ins.size() > 2) {
      if (ins[2].size() < 1) Fail("pad value");
      cv = ins[2].at(0);
    }
    if (ins.size() > 3) axes = ToInts(ins[3]);
  }
  const std::string mode = c.S("mode", "constant");
  const int64_t r = static_cast<int64_t>(x.shape.size());
  std::vector<int64_t> ax;
  if (axes) {
    for (int64_t a : *axes) ax.push_back(a >= 0 ? a : a + r);
  } else {
    for (int64_t k = 0; k < r; ++k) ax.push_back(k);
  }
  if (static_cast<int64_t>(ax.size() * 2) !=
      static_cast<int64_t>(pads.size())) {
    Fail("pads length");
  }
  std::vector<int64_t> pb(r, 0), pe(r, 0);
  for (size_t k = 0; k < ax.size(); ++k) {
    if (ax[k] < 0 || ax[k] >= r) Fail("pad axis");
    pb[ax[k]] = pads[k];
    pe[ax[k]] = pads[ax.size() + k];
  }
  std::vector<std::vector<int64_t>> sel(r);
  std::vector<int64_t> os(r);
  for (int64_t k = 0; k < r; ++k) {
    if (pb[k] < 0 || pe[k] < 0) Fail("negative pads");
    const int64_t d = x.shape[k];
    os[k] = d + pb[k] + pe[k];
    for (int64_t q = 0; q < os[k]; ++q) {
      int64_t src = q - pb[k];
      if (src < 0 || src >= d) {
        if (mode == "constant") {
          src = -1;
        } else if (mode == "edge") {
          if (d == 0) Fail("edge pad of empty");
          src = std::clamp<int64_t>(src, 0, d - 1);
        } else if (mode == "reflect") {
          if (d == 1) {
            src = 0;
          } else if (d == 0) {
            Fail("reflect pad of empty");
          } else {
            const int64_t period = 2 * (d - 1);
            int64_t m = ((src % period) + period) % period;
            src = m < d ? m : period - m;
          }
        } else if (mode == "wrap") {
          if (d == 0) Fail("wrap pad of empty");
          src = ((src % d) + d) % d;
        } else {
          Fail("pad mode " + mode);
        }
      }
      sel[k].push_back(src);
    }
  }
  // outer product with -1 = fill
  const auto st = Strides(x.shape);
  const int64_t n = Prod(os);
  std::vector<int64_t> idx(n), pos(r, 0);
  for (int64_t e = 0; e < n; ++e) {
    int64_t off = 0;
    bool fill = false;
    for (int64_t k = 0; k < r; ++k) {
      const int64_t s = sel[k][pos[k]];
      if (s < 0) fill = true;
      off += s * st[k];
    }
    idx[e] = fill ? -1 : off;
    for (int64_t k = r - 1; k >= 0; --k) {
      if (++pos[k] < os[k]) break;
      pos[k] = 0;
    }
  }
  Array o = Remap(x, os, idx, cv);
  if (o.is_float()) {
    for (auto& v : o.f) v = RoundToFloatType(v, o.dtype);
  }
  return o;
}

Array SoftmaxArr(const NodeCtx& c, const Array& x, bool log) {
  if (!x.is_float()) Fail("integer softmax");
  if (x.size() == 0) return x;
  const int64_t r = static_cast<int64_t>(x.shape.size());
  const int64_t axis = c.I("axis", c.opset >= 13 ? -1 : 1);
  if (c.opset < 13) Fail("softmax opset < 13 (2-D coercion)");
  const int64_t ax = axis < 0 ? axis + r : axis;
  if (ax < 0 || ax >= r) Fail("softmax axis");
  std::vector<int64_t> ks;
  const auto mx = ReduceF(x.f, x.shape, {ax}, RedKind::kMax, &ks);
  const auto im = BroadcastIndex(ks, x.shape);
  std::vector<double> y(x.f.size());
  for (size_t k = 0; k < y.size(); ++k) y[k] = std::exp(x.f[k] - mx[im[k]]);
  const auto sm = ReduceF(y, x.shape, {ax}, RedKind::kSum, &ks);
  for (size_t k = 0; k < y.size(); ++k) {
    y[k] = y[k] / sm[im[k]];
    if (log) y[k] = std::log(y[k]);
  }
  return Array::Double(x.shape, std::move(y));
}

}  // namespace

std::vector<Array> EvalNode(const onnx::NodeProto& node,
                            const std::vector<Array>& raw_inputs, int64_t opset,
                            const std::map<std::string, double>& ov) {
  // float operands are promoted to float64, as _Runner does
  std::vector<Array> ins;
  ins.reserve(raw_inputs.size());
  for (const auto& a : raw_inputs) ins.push_back(Promote(a));
  const NodeCtx c(node, opset, ov);
  const std::string& t = node.op_type();
  auto need = [&](size_t n) {
    if (ins.size() < n) Fail(t + ": missing inputs");
  };
  // (_Runner renames the operands it is given to i0, i1, ...: every given
  // operand is present, positionally)
  auto present = [&](size_t k) { return k < ins.size(); };
  // ---- unary elementwise
  if (UFn fn = UnaryFloatFn(t)) {
    need(1);
    const Array& x = ins[0];
    if (x.is_float()) {
      Array o = x;
      for (double& v : o.f) v = fn(v, c);
      return {o};
    }
    if (x.dtype == TensorProto::BOOL) Fail(t + " on bool");
    Array o = x;
    if (t == "Abs" || t == "Neg" || t == "Relu" || t == "Sign") {
      for (auto& v : o.i) {
        if (t == "Abs")
          v = v < 0 ? -v : v;
        else if (t == "Neg")
          v = -v;
        else if (t == "Relu")
          v = std::max<int64_t>(v, 0);
        else
          v = v > 0 ? 1 : v < 0 ? -1 : 0;
        v = WrapInt(v, o.dtype);
      }
      return {o};
    }
    Fail(t + " on integers");
  }
  if (t == "Identity") {
    need(1);
    return {ins[0]};
  }
  if (t == "Not") {
    need(1);
    if (ins[0].dtype != TensorProto::BOOL) Fail("Not of non-bool");
    Array o = ins[0];
    for (auto& v : o.i) v = !v;
    return {o};
  }
  if (t == "IsNaN" || t == "IsInf") {
    need(1);
    if (!ins[0].is_float()) Fail(t);
    const int64_t pos = c.I("detect_positive", 1),
                  neg = c.I("detect_negative", 1);
    Array o = IntArray(ins[0].shape, {}, TensorProto::BOOL);
    for (double v : ins[0].f) {
      o.i.push_back(t == "IsNaN"
                        ? std::isnan(v)
                        : std::isinf(v) && ((v > 0 && pos) || (v < 0 && neg)));
    }
    return {o};
  }
  if (t == "Clip") {
    need(1);
    const Array& x = ins[0];
    std::optional<double> lo, hi;
    if (opset < 11) {
      // Clip_6 defaults are +-FLT_MAX
      lo = c.F("min", -3.4028234663852886e38);
      hi = c.F("max", 3.4028234663852886e38);
    } else {
      if (present(1)) {
        if (ins[1].size() != 1) Fail("Clip min");
        lo = ins[1].at(0);
      }
      if (present(2)) {
        if (ins[2].size() != 1) Fail("Clip max");
        hi = ins[2].at(0);
      }
    }
    Array o = x;
    if (x.is_float()) {
      for (double& v : o.f) {
        if (lo) v = NanMax(v, *lo);
        if (hi) v = NanMin(v, *hi);
      }
    } else {
      for (auto& v : o.i) {
        if (lo) v = std::max<int64_t>(v, DoubleToInt64(*lo));
        if (hi) v = std::min<int64_t>(v, DoubleToInt64(*hi));
      }
    }
    return {o};
  }
  // ---- binary / variadic elementwise
  if (t == "Add" || t == "Sub" || t == "Mul" || t == "Div" || t == "Equal" ||
      t == "Less" || t == "Greater" || t == "LessOrEqual" ||
      t == "GreaterOrEqual" || t == "And" || t == "Or" || t == "Xor") {
    if (ins.size() != 2) Fail(t + " arity");
    return {Binary(t, ins[0], ins[1])};
  }
  if (t == "Max" || t == "Min") {
    if (ins.empty()) Fail(t);
    if (ins.size() == 1) return {ins[0]};
    if (ins.size() == 2) return {Binary(t, ins[0], ins[1])};
    // np.maximum chain: dtype promotion, no check
    Array a = ins[0];
    for (size_t k = 1; k < ins.size(); ++k) {
      const int32_t dt = PromoteTypes(a.dtype, ins[k].dtype);
      Array x = CastArr(a, dt), y = CastArr(ins[k], dt);
      a = Binary(t, x, y);
    }
    return {a};
  }
  if (t == "Sum" || t == "Mean") {
    if (ins.empty()) Fail(t);
    // Python sum(args) starts from int 0; then astype(args[0].dtype)
    for (const auto& a : ins) {
      if (!a.is_float()) Fail(t + " on integers");
    }
    std::vector<std::vector<int64_t>> shapes;
    for (const auto& a : ins) shapes.push_back(a.shape);
    const auto os = BroadcastShapes(shapes);
    std::vector<double> acc(Prod(os), 0.0);
    for (size_t k = 0; k < ins.size(); ++k) {
      const auto ix = BroadcastIndex(ins[k].shape, os);
      for (size_t q = 0; q < acc.size(); ++q) {
        acc[q] = (k == 0 && t == "Mean") ? ins[k].f[ix[q]]
                                         : acc[q] + ins[k].f[ix[q]];
      }
    }
    if (t == "Mean") {
      for (double& v : acc) v = v / static_cast<double>(ins.size());
    }
    return {Array::Double(os, std::move(acc))};
  }
  if (t == "Pow") {
    need(2);
    const Array& a = ins[0];
    const Array& b = ins[1];
    const auto os = BroadcastShapes({a.shape, b.shape});
    const auto ia = BroadcastIndex(a.shape, os),
               ib = BroadcastIndex(b.shape, os);
    if (a.is_float()) {
      const auto bv = b.AsDouble();
      std::vector<double> r(Prod(os));
      for (size_t q = 0; q < r.size(); ++q)
        r[q] = std::pow(a.f[ia[q]], bv[ib[q]]);
      return {Array::Double(os, std::move(r))};
    }
    Fail("integer Pow");
  }
  if (t == "Mod") {
    need(2);
    if (ins[0].dtype != ins[1].dtype) Fail("Mod dtype");
    const Array& a = ins[0];
    const Array& b = ins[1];
    const auto os = BroadcastShapes({a.shape, b.shape});
    const auto ia = BroadcastIndex(a.shape, os),
               ib = BroadcastIndex(b.shape, os);
    const bool fmod = c.I("fmod", 0) != 0;
    Array o = MakeLike(a, os);
    for (int64_t q = 0; q < Prod(os); ++q) {
      if (a.is_float()) {
        double r = std::fmod(a.f[ia[q]], b.f[ib[q]]);
        if (!fmod) {
          // np.nan_to_num(np.fmod(a, b))
          if (std::isnan(r)) r = 0.0;
        }
        o.f[q] = r;
      } else {
        const int64_t x = a.i[ia[q]], y = b.i[ib[q]];
        int64_t r;
        if (y == 0) {
          r = 0;
        } else if (fmod) {
          r = x % y;
        } else {
          r = x % y;
          if (r != 0 && ((r < 0) != (y < 0))) r += y;
        }
        o.i[q] = r;
      }
    }
    return {o};
  }
  if (t == "Where") {
    need(3);
    const Array& cnd = ins[0];
    const Array& x = ins[1];
    const Array& y = ins[2];
    if (x.dtype != y.dtype) Fail("Where dtype");
    const auto os = BroadcastShapes({cnd.shape, x.shape, y.shape});
    const auto ic = BroadcastIndex(cnd.shape, os),
               ix = BroadcastIndex(x.shape, os),
               iy = BroadcastIndex(y.shape, os);
    Array o = MakeLike(x, os);
    const auto cv = cnd.AsDouble();
    for (int64_t q = 0; q < Prod(os); ++q) {
      const bool take = cv[ic[q]] != 0;
      if (x.is_float()) {
        o.f[q] = take ? x.f[ix[q]] : y.f[iy[q]];
      } else {
        o.i[q] = take ? x.i[ix[q]] : y.i[iy[q]];
      }
    }
    return {o};
  }
  if (t == "Cast" || t == "CastLike") {
    need(t == "Cast" ? 1 : 2);
    const int32_t to =
        t == "Cast" ? static_cast<int32_t>(c.I("to", 0)) : raw_inputs[1].dtype;
    return {CastArr(ins[0], to)};
  }
  // ---- shape / layout
  if (t == "Shape") {
    need(1);
    const int64_t r = static_cast<int64_t>(ins[0].shape.size());
    std::optional<int64_t> start, end;
    if (c.Has("start")) start = c.I("start", 0);
    if (c.Has("end")) end = c.I("end", 0);
    int64_t s0 = 0, e0 = r;
    if (opset >= 15 && (start || end)) {
      const int64_t st = start.value_or(0);
      if (st == 0) {
        s0 = 0;
        e0 = end ? (*end < 0 ? r + *end : *end) : r;
      } else {
        s0 = st;
        e0 = end ? (*end < 0 ? r + *end : *end) : r;
      }
    }
    auto v = PySlice(ins[0].shape, s0, e0);
    const int64_t len = static_cast<int64_t>(v.size());
    return {IntArray({len}, v)};
  }
  if (t == "Size") {
    need(1);
    return {IntArray({}, {ins[0].size()})};
  }
  if (t == "Reshape") {
    need(opset >= 5 ? 2 : 1);
    std::vector<int64_t> target =
        opset >= 5 ? ToInts(ins[1])
                   : c.Ints("shape").value_or(std::vector<int64_t>{});
    const bool allowzero = c.I("allowzero", 0) != 0;
    const Array& x = ins[0];
    int64_t infer = -1, known = 1;
    for (size_t k = 0; k < target.size(); ++k) {
      if (target[k] == 0 && !allowzero) {
        if (k >= x.shape.size()) Fail("reshape 0 out of range");
        target[k] = x.shape[k];
      }
      if (target[k] == -1) {
        if (infer >= 0) Fail("two -1");
        infer = static_cast<int64_t>(k);
      } else if (target[k] < 0) {
        Fail("negative reshape dim");
      } else {
        known *= target[k];
      }
    }
    if (infer >= 0) {
      if (known == 0 || x.size() % known != 0) Fail("cannot infer -1");
      target[infer] = x.size() / known;
    }
    return {Reshaped(x, target)};
  }
  if (t == "Flatten") {
    need(1);
    const Array& x = ins[0];
    const int64_t r = static_cast<int64_t>(x.shape.size());
    int64_t ax = c.I("axis", 1);
    if (ax < 0) ax += r;
    if (ax < 0 || ax > r) Fail("flatten axis");
    const int64_t a =
        Prod(std::vector<int64_t>(x.shape.begin(), x.shape.begin() + ax));
    return {Reshaped(x, {a, a == 0 ? 0 : x.size() / a})};
  }
  if (t == "Transpose") {
    need(1);
    const Array& x = ins[0];
    auto perm = c.Ints("perm");
    std::vector<int64_t> p;
    if (perm && !perm->empty()) {
      p = *perm;
    } else {
      for (int64_t k = static_cast<int64_t>(x.shape.size()) - 1; k >= 0; --k)
        p.push_back(k);
    }
    return {TransposeArr(x, p)};
  }
  if (t == "Squeeze") {
    need(1);
    const Array& x = ins[0];
    const int64_t r = static_cast<int64_t>(x.shape.size());
    auto axes =
        opset >= 13
            ? (present(1) ? std::optional<std::vector<int64_t>>(ToInts(ins[1]))
                          : std::nullopt)
            : c.Ints("axes");
    std::vector<int64_t> os;
    if (!axes || (opset < 13 && axes->empty())) {
      for (int64_t d : x.shape) {
        if (d != 1) os.push_back(d);
      }
    } else {
      const auto ax = NormAxes(*axes, r);
      for (int64_t k = 0; k < r; ++k) {
        if (ax.count(k)) {
          if (x.shape[k] != 1) Fail("squeeze of a non-1 dim");
        } else {
          os.push_back(x.shape[k]);
        }
      }
    }
    return {Reshaped(x, os)};
  }
  if (t == "Unsqueeze") {
    need(1);
    const Array& x = ins[0];
    auto axes =
        opset >= 13
            ? (present(1) ? std::optional<std::vector<int64_t>>(ToInts(ins[1]))
                          : std::nullopt)
            : c.Ints("axes");
    if (!axes) Fail("unsqueeze without axes");
    const int64_t r = static_cast<int64_t>(x.shape.size() + axes->size());
    const auto ax = NormAxes(*axes, r);
    std::vector<int64_t> os;
    size_t it = 0;
    for (int64_t k = 0; k < r; ++k)
      os.push_back(ax.count(k) ? 1 : x.shape.at(it++));
    return {Reshaped(x, os)};
  }
  if (t == "Concat") {
    if (ins.empty()) Fail("Concat");
    if (!c.Has("axis")) Fail("Concat axis");
    return {ConcatArr(ins, c.I("axis", 0))};
  }
  if (t == "Split") {
    need(1);
    const Array& x = ins[0];
    const int64_t r = static_cast<int64_t>(x.shape.size());
    int64_t ax = c.I("axis", 0);
    if (ax < 0) ax += r;
    if (ax < 0 || ax >= r) Fail("split axis");
    std::optional<std::vector<int64_t>> split;
    if (opset >= 13) {
      if (present(1)) split = ToInts(ins[1]);
    } else {
      split = c.Ints("split");
      if (split && split->empty()) split.reset();
    }
    const int64_t nout = c.Has("num_outputs")
                             ? c.I("num_outputs", 0)
                             : static_cast<int64_t>(node.output_size());
    const int64_t d = x.shape[ax];
    if (!split) {
      if (nout <= 0) Fail("split count");
      if (d % nout == 0) {
        split = std::vector<int64_t>(nout, d / nout);
      } else {
        split = std::vector<int64_t>(nout, d / nout + 1);
        int64_t tot = 0;
        for (int64_t v : *split) tot += v;
        split->back() += d - tot;
      }
    }
    std::vector<Array> outs;
    int64_t pos = 0;
    for (int64_t s : *split) {
      std::vector<std::vector<int64_t>> sel(r);
      for (int64_t k = 0; k < r; ++k) {
        if (k == ax) {
          sel[k] = SliceAxisIndices(x.shape[k], pos, pos + s, 1);
        } else {
          for (int64_t q = 0; q < x.shape[k]; ++q) sel[k].push_back(q);
        }
      }
      pos += s;
      outs.push_back(SelectAxes(x, sel));
    }
    return outs;
  }
  if (t == "Slice") {
    need(1);
    const Array& x = ins[0];
    const int64_t r = static_cast<int64_t>(x.shape.size());
    std::vector<int64_t> starts, ends, axes, steps;
    if (opset < 10) {
      starts = c.Ints("starts").value_or(std::vector<int64_t>{});
      ends = c.Ints("ends").value_or(std::vector<int64_t>{});
      auto a = c.Ints("axes");
      if (a) axes = *a;
    } else {
      need(3);
      starts = ToInts(ins[1]);
      ends = ToInts(ins[2]);
      if (present(3)) axes = ToInts(ins[3]);
      if (present(4)) steps = ToInts(ins[4]);
    }
    if (axes.empty()) {
      for (size_t k = 0; k < starts.size(); ++k)
        axes.push_back(static_cast<int64_t>(k));
    }
    if (steps.empty()) steps.assign(starts.size(), 1);
    if (starts.size() != ends.size() || axes.size() != starts.size() ||
        steps.size() != starts.size()) {
      Fail("slice argument lengths");
    }
    std::vector<std::vector<int64_t>> sel(r);
    std::vector<bool> done(r, false);
    for (size_t k = 0; k < starts.size(); ++k) {
      int64_t a = axes[k] < 0 ? axes[k] + r : axes[k];
      if (a < 0 || a >= r) Fail("slice axis");
      sel[a] = SliceAxisIndices(x.shape[a], starts[k], ends[k], steps[k]);
      done[a] = true;
    }
    for (int64_t k = 0; k < r; ++k) {
      if (!done[k]) {
        for (int64_t q = 0; q < x.shape[k]; ++q) sel[k].push_back(q);
      }
    }
    return {SelectAxes(x, sel)};
  }
  if (t == "Gather") {
    need(2);
    const Array& x = ins[0];
    const Array& ind = ins[1];
    if (ind.is_float()) Fail("float indices");
    const int64_t r = static_cast<int64_t>(x.shape.size());
    int64_t ax = c.I("axis", 0);
    if (ax < 0) ax += r;
    if (ax < 0 || ax >= r) Fail("gather axis");
    if (ind.size() == 0) {
      // onnx reference quirk: an empty index tensor gives shape (0,)
      return {MakeLike(x, {0})};
    }
    const int64_t d = x.shape[ax];
    const int64_t outer =
        Prod(std::vector<int64_t>(x.shape.begin(), x.shape.begin() + ax));
    const int64_t inner =
        Prod(std::vector<int64_t>(x.shape.begin() + ax + 1, x.shape.end()));
    std::vector<int64_t> os(x.shape.begin(), x.shape.begin() + ax);
    os.insert(os.end(), ind.shape.begin(), ind.shape.end());
    os.insert(os.end(), x.shape.begin() + ax + 1, x.shape.end());
    std::vector<int64_t> idx;
    idx.reserve(Prod(os));
    for (int64_t p = 0; p < outer; ++p) {
      for (int64_t j : ind.i) {
        const int64_t jj = j < 0 ? j + d : j;
        if (jj < 0 || jj >= d) Fail("gather index out of range");
        for (int64_t q = 0; q < inner; ++q)
          idx.push_back((p * d + jj) * inner + q);
      }
    }
    return {Remap(x, os, idx)};
  }
  if (t == "GatherElements") {
    need(2);
    const Array& x = ins[0];
    const Array& ind = ins[1];
    if (ind.is_float()) Fail("float indices");
    const int64_t r = static_cast<int64_t>(x.shape.size());
    int64_t ax = c.I("axis", 0);
    if (ax < 0) ax += r;
    if (ax < 0 || ax >= r || ind.shape.size() != x.shape.size())
      Fail("gather_elements");
    const auto xst = Strides(x.shape), ist = Strides(ind.shape);
    std::vector<int64_t> idx(ind.size());
    for (int64_t e = 0; e < ind.size(); ++e) {
      int64_t rem = e, off = 0;
      for (int64_t k = 0; k < r; ++k) {
        int64_t p = rem / ist[k];
        rem %= ist[k];
        if (k == ax) {
          p = ind.i[e] < 0 ? ind.i[e] + x.shape[k] : ind.i[e];
        }
        if (p < 0 || p >= x.shape[k]) Fail("gather_elements index");
        off += p * xst[k];
      }
      idx[e] = off;
    }
    return {Remap(x, ind.shape, idx)};
  }
  if (t == "Expand") {
    need(2);
    const Array& x = ins[0];
    const auto target = ToInts(ins[1]);
    const auto os = BroadcastShapes({x.shape, target});
    Array o = Remap(x, os, BroadcastIndex(x.shape, os));
    if (o.is_float()) {
      for (double& v : o.f) v = v * 1.0;  // data * ones
    }
    return {o};
  }
  if (t == "Tile") {
    need(2);
    const Array& x = ins[0];
    const auto rep = ToInts(ins[1]);
    if (rep.size() != x.shape.size())
      Fail("tile repeats");  // np.tile pads; ONNX requires equal
    const int64_t r = static_cast<int64_t>(x.shape.size());
    std::vector<std::vector<int64_t>> sel(r);
    for (int64_t k = 0; k < r; ++k) {
      if (rep[k] < 0) Fail("negative repeats");
      for (int64_t q = 0; q < rep[k]; ++q) {
        for (int64_t p = 0; p < x.shape[k]; ++p) sel[k].push_back(p);
      }
    }
    return {SelectAxes(x, sel)};
  }
  if (t == "Pad") {
    need(1);
    return {PadArr(c, ins)};
  }
  if (t == "Range") {
    need(3);
    const Array& s = raw_inputs[0];
    if (ins[0].size() != 1 || ins[1].size() != 1 || ins[2].size() != 1)
      Fail("Range scalars");
    if (s.is_float()) {
      const double a = ins[0].f[0], b = ins[1].at(0), d = ins[2].at(0);
      // np.arange(start, stop, step): length ceil((stop - start) / step)
      const double len_d = std::ceil((b - a) / d);
      if (std::isnan(len_d)) Fail("arange length");
      const int64_t len = len_d > 0 ? static_cast<int64_t>(len_d) : 0;
      if (len > (int64_t(1) << 31)) Fail("arange too long");
      // numpy's arange fills start, start + step, then start + i * delta
      // with delta = (start + step) - start
      std::vector<double> v(len);
      const double delta = (a + d) - a;
      for (int64_t q = 0; q < len; ++q) {
        v[q] = q == 0 ? a : q == 1 ? a + d : a + static_cast<double>(q) * delta;
      }
      Array o = Array::Double({len}, std::move(v));
      return {o};
    }
    const int64_t a = ins[0].i[0], b = ins[1].i[0], d = ins[2].i[0];
    if (d == 0) Fail("arange step 0");
    std::vector<int64_t> v;
    if (d > 0) {
      for (int64_t q = a; q < b; q += d) v.push_back(q);
    } else {
      for (int64_t q = a; q > b; q += d) v.push_back(q);
    }
    const int64_t len = static_cast<int64_t>(v.size());
    return {IntArray({len}, std::move(v), s.dtype)};
  }
  if (t == "ConstantOfShape") {
    need(1);
    const auto dims = ToInts(ins[0]);
    for (int64_t d : dims) {
      if (d < 0) Fail("negative dims");
    }
    const auto* va = c.Find("value");
    if (!va) {
      Array o;
      o.shape = dims;
      o.dtype = TensorProto::FLOAT;
      o.f.assign(Prod(dims), 0.0);
      return {o};
    }
    const Array v = ArrayFromTensor(va->t());
    if (v.size() != 1) Fail("ConstantOfShape value");
    Array o;
    o.shape = dims;
    o.dtype = v.dtype;
    if (v.is_float()) {
      o.f.assign(Prod(dims), v.f[0]);
    } else {
      o.i.assign(Prod(dims), v.i[0]);
    }
    return {o};
  }
  if (t == "Constant") {
    const auto* va = c.Find("value");
    if (va && va->has_t()) return {ArrayFromTensor(va->t())};
    if (const auto* a = c.Find("value_float"))
      return {Array{{}, TensorProto::FLOAT, {a->f()}, {}}};
    if (const auto* a = c.Find("value_floats")) {
      Array o{{a->floats_size()}, TensorProto::FLOAT, {}, {}};
      for (float x : a->floats()) o.f.push_back(x);
      return {o};
    }
    if (const auto* a = c.Find("value_int")) return {IntArray({}, {a->i()})};
    if (const auto* a = c.Find("value_ints")) {
      return {
          IntArray({a->ints_size()},
                   std::vector<int64_t>(a->ints().begin(), a->ints().end()))};
    }
    Fail("Constant kind");
  }
  if (t == "Dropout") {
    need(1);
    bool training = false;
    double ratio = opset < 12 ? c.F("ratio", 0.5) : 0.5;
    if (opset >= 12 && present(1)) ratio = ins[1].at(0);
    if (opset >= 12 && present(2)) training = ins[2].at(0) != 0;
    if (training && ratio != 0) Fail("Dropout in training mode");
    std::vector<Array> outs = {ins[0]};
    if (node.output_size() == 2) {
      Array m = IntArray(ins[0].shape, std::vector<int64_t>(ins[0].size(), 1),
                         TensorProto::BOOL);
      outs.push_back(m);
    }
    return outs;
  }
  if (t == "DepthToSpace" || t == "SpaceToDepth") {
    need(1);
    const Array& x = ins[0];
    if (x.shape.size() != 4) Fail(t + " rank");
    const int64_t bs = c.I("blocksize", 0);
    if (bs <= 0) Fail("blocksize");
    const int64_t b = x.shape[0], C = x.shape[1], H = x.shape[2],
                  W = x.shape[3];
    if (t == "DepthToSpace") {
      if (C % (bs * bs) != 0) Fail("DepthToSpace channels");
      const std::string mode = c.S("mode", "DCR");
      Array y;
      if (mode == "DCR") {
        y = TransposeArr(Reshaped(x, {b, bs, bs, C / (bs * bs), H, W}),
                         {0, 3, 4, 1, 5, 2});
      } else {
        y = TransposeArr(Reshaped(x, {b, C / (bs * bs), bs, bs, H, W}),
                         {0, 1, 4, 2, 5, 3});
      }
      return {Reshaped(y, {b, C / (bs * bs), H * bs, W * bs})};
    }
    if (H % bs != 0 || W % bs != 0) Fail("SpaceToDepth dims");
    Array y = TransposeArr(Reshaped(x, {b, C, H / bs, bs, W / bs, bs}),
                           {0, 3, 5, 1, 2, 4});
    return {Reshaped(y, {b, C * bs * bs, H / bs, W / bs})};
  }
  // ---- reductions / pooling
  if (t == "ReduceSum" || t == "ReduceMean" || t == "ReduceMax" ||
      t == "ReduceMin" || t == "ReduceProd") {
    need(1);
    return {ReduceOp(c, ins)};
  }
  if (t == "GlobalAveragePool") {
    need(1);
    const Array& x = ins[0];
    if (!x.is_float()) Fail("integer pool");
    const int64_t r = static_cast<int64_t>(x.shape.size());
    std::set<int64_t> ax;
    for (int64_t k = 2; k < r; ++k) ax.insert(k);
    std::vector<int64_t> ks;
    auto s = ReduceF(x.f, x.shape, ax, RedKind::kSum, &ks);
    const double cnt =
        static_cast<double>(x.size() / std::max<int64_t>(1, Prod(ks)));
    if (cnt == 0) Fail("empty average");
    for (double& v : s) v = v / cnt;
    return {Array::Double(ks, std::move(s))};
  }
  if (t == "GlobalMaxPool") {
    need(1);
    const Array& x = ins[0];
    if (!x.is_float()) Fail("integer pool");
    const int64_t r = static_cast<int64_t>(x.shape.size());
    if (r < 2) Fail("GlobalMaxPool rank");
    // onnx reference reduces the last two axes, then appends ndim-2 unit dims
    std::vector<int64_t> ks;
    auto s = ReduceF(x.f, x.shape, {r - 2, r - 1}, RedKind::kMax, &ks);
    std::vector<int64_t> os(x.shape.begin(), x.shape.end() - 2);
    for (int64_t k = 0; k < r - 2; ++k) os.push_back(1);
    return {Array::Double(os, std::move(s))};
  }
  if (t == "MaxPool" || t == "AveragePool") {
    need(1);
    if (t == "MaxPool" && node.output_size() > 1 && !node.output(1).empty()) {
      Fail("MaxPool indices");
    }
    if (t == "MaxPool" && c.I("storage_order", 0) != 0) Fail("storage_order");
    return {PoolArr(c, ins[0], t == "MaxPool")};
  }
  if (t == "MatMul") {
    need(2);
    return {MatMulArr(ins[0], ins[1])};
  }
  if (t == "Gemm") {
    need(2);
    return {GemmArr(c, ins)};
  }
  if (t == "Conv") {
    need(2);
    return {ConvArr(c, ins)};
  }
  if (t == "ConvTranspose") {
    need(2);
    return {ConvTransposeArr(c, ins)};
  }
  if (t == "Softmax" || t == "LogSoftmax") {
    need(1);
    return {SoftmaxArr(c, ins[0], t == "LogSoftmax")};
  }
  if (t == "NonZero") {
    need(1);
    const Array& x = ins[0];
    const int64_t r = static_cast<int64_t>(x.shape.size());
    const auto v = x.AsDouble();
    std::vector<int64_t> hits;
    for (int64_t e = 0; e < x.size(); ++e) {
      if (v[e] != 0) hits.push_back(e);
    }
    const auto st = Strides(x.shape);
    const int64_t n = static_cast<int64_t>(hits.size());
    const int64_t rows = std::max<int64_t>(r, 1);
    std::vector<int64_t> out(rows * n);
    for (int64_t q = 0; q < n; ++q) {
      int64_t rem = hits[q];
      for (int64_t k = 0; k < r; ++k) {
        out[k * n + q] = rem / st[k];
        rem %= st[k];
      }
      if (r == 0) out[q] = 0;
    }
    return {IntArray({rows, n}, std::move(out))};
  }
  Fail("no evaluator for " + t);
}

// ===========================================================================
// Propagation (interval.propagate)
// ===========================================================================
namespace {

// An operand is unbounded: the output is too, which is a result, not an
// unsupported op (interval.py `_Unbounded`).
struct UnboundedError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

using Hull = std::pair<double, double>;
const Hull kFull = {-kInf, kInf};
const Hull kBoolHull = {0.0, 1.0};

// Python builtins min()/max() (the first argument wins unless the second is
// strictly smaller/larger -- so NaN handling depends on order).
double PyMin2(double a, double b) { return b < a ? b : a; }
double PyMax2(double a, double b) { return b > a ? b : a; }
double PyMinL(const std::vector<double>& v) {
  double r = v.at(0);
  for (size_t k = 1; k < v.size(); ++k) r = PyMin2(r, v[k]);
  return r;
}
double PyMaxL(const std::vector<double>& v) {
  double r = v.at(0);
  for (size_t k = 1; k < v.size(); ++k) r = PyMax2(r, v[k]);
  return r;
}

// np.min / np.max of a non-empty array (NaN-propagating).
double NpMin(const std::vector<double>& v) {
  if (v.empty()) Fail("min of an empty array");
  double r = v[0];
  for (double x : v) r = NanMin(r, x);
  return r;
}
double NpMax(const std::vector<double>& v) {
  if (v.empty()) Fail("max of an empty array");
  double r = v[0];
  for (double x : v) r = NanMax(r, x);
  return r;
}

double Mul0(double a, double b) { return (a == 0.0 || b == 0.0) ? 0.0 : a * b; }

Hull HullUnion(const Hull& a, const Hull& b) {
  return {PyMin2(a.first, b.first), PyMax2(a.second, b.second)};
}

Hull HullMul(const Hull& a, const Hull& b) {
  std::vector<double> p;
  for (double x : {a.first, a.second}) {
    for (double y : {b.first, b.second}) p.push_back(Mul0(x, y));
  }
  return {PyMinL(p), PyMaxL(p)};
}

Hull SumHull(const sr::Dim& n, const Hull& h) {
  std::vector<double> lo_c = {Mul0(static_cast<double>(n.lo), h.first)};
  std::vector<double> hi_c = {Mul0(static_cast<double>(n.lo), h.second)};
  if (n.hi) {
    lo_c.push_back(Mul0(static_cast<double>(*n.hi), h.first));
    hi_c.push_back(Mul0(static_cast<double>(*n.hi), h.second));
  } else {
    lo_c.push_back(h.first < 0 ? -kInf : lo_c[0]);
    hi_c.push_back(h.second > 0 ? kInf : hi_c[0]);
  }
  return {PyMinL(lo_c), PyMaxL(hi_c)};
}

Hull ScalarArith(const std::string& t, const Hull& a, const Hull& b,
                 bool widen_int) {
  double lo, hi;
  if (t == "Add") {
    lo = a.first + b.first;
    hi = a.second + b.second;
  } else if (t == "Sub") {
    lo = a.first - b.second;
    hi = a.second - b.first;
  } else if (t == "Mul") {
    std::tie(lo, hi) = HullMul(a, b);
  } else {
    if (b.first > 0 || b.second < 0) {
      std::tie(lo, hi) = HullMul(a, {1.0 / b.second, 1.0 / b.first});
      if (widen_int && std::isfinite(lo) && std::isfinite(hi)) {
        lo = std::floor(lo);
        hi = std::ceil(hi);
      }
    } else {
      return kFull;
    }
  }
  return {std::isnan(lo) ? -kInf : lo, std::isnan(hi) ? kInf : hi};
}

Hull HullOf(const Interval& iv) {
  if (iv.lo->size() == 0) return {0.0, 0.0};
  return {NpMin(iv.lo->AsDouble()), NpMax(iv.hi->AsDouble())};
}

bool Finite(const Interval& iv) {
  for (double v : iv.lo->AsDouble()) {
    if (!std::isfinite(v)) return false;
  }
  for (double v : iv.hi->AsDouble()) {
    if (!std::isfinite(v)) return false;
  }
  return true;
}

// interval.py `_ints`: a constant integer vector, or nullopt when ranged.
std::optional<std::vector<int64_t>> PointInts(const Interval& iv) {
  if (!iv.IsPoint()) return std::nullopt;
  const Array& a = *iv.lo;
  if (!a.is_float()) return a.i;
  std::vector<int64_t> v;
  for (double x : a.f) {
    if (!std::isfinite(x)) Fail("cannot convert to int");
    v.push_back(static_cast<int64_t>(x));  // int() truncates
  }
  return v;
}

sr::Dim DimFromInterval(const Interval& iv) {
  const double lo = NpMin(iv.lo->AsDouble()), hi = NpMax(iv.hi->AsDouble());
  return sr::Dim(
      std::isfinite(lo) ? std::max<int64_t>(0, FloorInt(lo)) : 0,
      std::isfinite(hi) ? std::optional<int64_t>(CeilInt(hi)) : std::nullopt);
}

const std::set<std::string>& DataMove() {
  static const std::set<std::string> s = {
      "Reshape", "Flatten",       "Transpose",    "Squeeze",      "Unsqueeze",
      "Slice",   "Concat",        "Identity",     "Expand",       "Tile",
      "Pad",     "MaxPool",       "Split",        "ReduceMax",    "ReduceMin",
      "Dropout", "GlobalMaxPool", "DepthToSpace", "SpaceToDepth", "Max",
      "Min"};
  return s;
}
const std::set<std::string>& Monotone() {
  static const std::set<std::string> s = {
      "Relu",        "Sigmoid", "Tanh",  "Exp",  "Erf",   "Sqrt",
      "Softplus",    "Clip",    "Floor", "Ceil", "Round", "Log",
      "HardSigmoid", "Atan",    "Elu",   "Celu", "Selu",  "Sign"};
  return s;
}
const std::set<std::string>& ExactOps() {
  static const std::set<std::string> s = {"Relu", "Clip",  "Floor",
                                          "Ceil", "Round", "Sign"};
  return s;
}
const std::map<std::string, Hull>& Codomain() {
  static const std::map<std::string, Hull> m = {
      {"Sigmoid", {0.0, 1.0}}, {"Tanh", {-1.0, 1.0}},     {"Relu", {0.0, kInf}},
      {"Exp", {0.0, kInf}},    {"Softplus", {0.0, kInf}}, {"Sqrt", {0.0, kInf}},
      {"Erf", {-1.0, 1.0}}};
  return m;
}
const std::set<std::string>& LinearAvg() {
  static const std::set<std::string> s = {"AveragePool", "GlobalAveragePool",
                                          "ReduceMean", "ReduceSum"};
  return s;
}
const std::set<std::string>& Bilinear() {
  static const std::set<std::string> s = {"MatMul", "Gemm", "Conv",
                                          "ConvTranspose"};
  return s;
}
const std::set<std::string>& Generators() {
  static const std::set<std::string> s = {"NonZero", "TopK", "Unique",
                                          "NonMaxSuppression", "Compress"};
  return s;
}
const std::set<std::string>& CompareOps() {
  static const std::set<std::string> s = {
      "Equal", "Greater", "Less", "GreaterOrEqual", "LessOrEqual", "Not",
      "And",   "Or",      "Xor"};
  return s;
}
const std::set<int32_t>& IntCast() {
  static const std::set<int32_t> s = {TensorProto::INT8,   TensorProto::INT16,
                                      TensorProto::INT32,  TensorProto::INT64,
                                      TensorProto::UINT8,  TensorProto::UINT16,
                                      TensorProto::UINT32, TensorProto::UINT64};
  return s;
}
const std::map<int32_t, Hull>& FloatRounding() {
  static const std::map<int32_t, Hull> m = {
      {TensorProto::FLOAT16, {std::ldexp(1.0, -10), std::ldexp(1.0, -24)}},
      {TensorProto::BFLOAT16, {std::ldexp(1.0, -7), std::ldexp(1.0, -133)}},
      {TensorProto::FLOAT, {std::ldexp(1.0, -22), std::ldexp(1.0, -149)}},
      {TensorProto::DOUBLE, {0.0, 0.0}}};
  return m;
}
const std::map<int32_t, Hull>& IntRange() {
  static const std::map<int32_t, Hull> m = {
      {TensorProto::INT8, {-128.0, 127.0}},
      {TensorProto::UINT8, {0.0, 255.0}},
      {TensorProto::INT16, {-32768.0, 32767.0}},
      {TensorProto::UINT16, {0.0, 65535.0}},
      {TensorProto::INT32, {-2147483648.0, 2147483647.0}},
      {TensorProto::UINT32, {0.0, 4294967295.0}}};
  return m;
}

// Elementwise op over broadcast double arrays.
template <class F>
Array Ew(const std::vector<const Array*>& in, F f) {
  std::vector<std::vector<int64_t>> shapes;
  for (const auto* a : in) shapes.push_back(a->shape);
  const auto os = BroadcastShapes(shapes);
  std::vector<std::vector<int64_t>> idx;
  std::vector<std::vector<double>> vals;
  for (const auto* a : in) {
    idx.push_back(BroadcastIndex(a->shape, os));
    vals.push_back(a->AsDouble());
  }
  const int64_t n = Prod(os);
  std::vector<double> out(n);
  std::vector<double> args(in.size());
  for (int64_t e = 0; e < n; ++e) {
    for (size_t k = 0; k < in.size(); ++k) args[k] = vals[k][idx[k][e]];
    out[e] = f(args);
  }
  return Array::Double(os, std::move(out));
}

Interval WidenIv(const Array& lo, const Array& hi) {
  auto l = lo.AsDouble(), h = hi.AsDouble();
  Widen(&l, &h);
  return Interval::Of(Array::Double(lo.shape, std::move(l)),
                      Array::Double(hi.shape, std::move(h)));
}

std::string AttrStr(const onnx::NodeProto& n, const std::string& name,
                    const std::string& def) {
  for (const auto& a : n.attribute()) {
    if (a.name() == name) return a.s();
  }
  return def;
}
const onnx::AttributeProto* FindAttr(const onnx::NodeProto& n,
                                     const std::string& name) {
  for (const auto& a : n.attribute()) {
    if (a.name() == name) return &a;
  }
  return nullptr;
}
int64_t AttrInt(const onnx::NodeProto& n, const std::string& name,
                int64_t def) {
  const auto* a = FindAttr(n, name);
  return a ? a->i() : def;
}
double AttrFloat(const onnx::NodeProto& n, const std::string& name,
                 double def) {
  const auto* a = FindAttr(n, name);
  return a ? static_cast<double>(a->f()) : def;
}
std::optional<std::vector<int64_t>> AttrInts(const onnx::NodeProto& n,
                                             const std::string& name) {
  const auto* a = FindAttr(n, name);
  if (!a) return std::nullopt;
  return std::vector<int64_t>(a->ints().begin(), a->ints().end());
}

// Sorted ascending with NaN last (np.sort) along `ax`, first `k` kept.
Array SortTake(const Array& a, int64_t ax, int64_t k, bool descending) {
  const auto v = a.AsDouble();
  const int64_t r = static_cast<int64_t>(a.shape.size());
  const int64_t d = a.shape.at(ax);
  const int64_t outer =
      Prod(std::vector<int64_t>(a.shape.begin(), a.shape.begin() + ax));
  const int64_t inner =
      Prod(std::vector<int64_t>(a.shape.begin() + ax + 1, a.shape.end()));
  const int64_t kk = std::clamp<int64_t>(k, 0, d);
  std::vector<int64_t> os = a.shape;
  os[ax] = kk;
  (void)r;
  std::vector<double> out(outer * kk * inner);
  std::vector<double> col(d);
  for (int64_t p = 0; p < outer; ++p) {
    for (int64_t q = 0; q < inner; ++q) {
      for (int64_t j = 0; j < d; ++j) {
        const double x = v[(p * d + j) * inner + q];
        col[j] = descending ? -x : x;
      }
      std::stable_sort(col.begin(), col.end(), [](double x, double y) {
        if (std::isnan(y)) return !std::isnan(x);
        if (std::isnan(x)) return false;
        return x < y;
      });
      for (int64_t j = 0; j < kk; ++j) {
        out[(p * kk + j) * inner + q] = descending ? -col[j] : col[j];
      }
    }
  }
  return Array::Double(os, std::move(out));
}

// Parse a JSON range bound (number, string such as "inf", null, or nested
// lists) as np.asarray(v, dtype=np.float64) does.
void FlattenJsonBound(const json::Value& v, std::vector<double>* out,
                      std::vector<int64_t>* shape, size_t depth,
                      std::vector<bool>* seen_depth) {
  if (v.is_array()) {
    const auto& items = v.AsArray();
    if (seen_depth->size() <= depth) {
      seen_depth->resize(depth + 1, false);
    }
    if (!(*seen_depth)[depth]) {
      if (shape->size() != depth) {
        throw std::invalid_argument("ragged range annotation");
      }
      shape->push_back(static_cast<int64_t>(items.size()));
      (*seen_depth)[depth] = true;
    } else if (shape->size() <= depth ||
               (*shape)[depth] != static_cast<int64_t>(items.size())) {
      throw std::invalid_argument("ragged range annotation");
    }
    for (const auto& it : items) {
      FlattenJsonBound(it, out, shape, depth + 1, seen_depth);
    }
    return;
  }
  if (shape->size() > depth)
    throw std::invalid_argument("ragged range annotation");
  if (v.is_null()) {
    out->push_back(kNaN);
  } else if (v.is_string()) {
    const std::string& s = v.AsString();
    char* end = nullptr;
    const double d = std::strtod(s.c_str(), &end);
    if (end == s.c_str()) {
      throw std::invalid_argument("malformed range annotation value " + s);
    }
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
  FlattenJsonBound(*v, &vals, &shape, 0, &seen);
  return Array::Double(shape, std::move(vals));
}

constexpr const char* kRangeKeyPrefix = "onnxsim.range.";

// ranges.get_ranges(model)
std::map<std::string, std::pair<Array, Array>> GetRanges(
    const onnx::ModelProto& model) {
  std::map<std::string, std::pair<Array, Array>> out;
  const std::string prefix = kRangeKeyPrefix;
  for (const auto& p : model.metadata_props()) {
    if (p.key().rfind(prefix, 0) != 0) continue;
    try {
      const json::Value d = json::Parse(p.value());
      const auto& obj = d.AsObject();
      auto mn = obj.find("min");
      auto mx = obj.find("max");
      out[p.key().substr(prefix.size())] = {
          DecodeBound(mn == obj.end() ? nullptr : &mn->second, -kInf),
          DecodeBound(mx == obj.end() ? nullptr : &mx->second, kInf)};
    } catch (const std::exception& e) {
      throw std::invalid_argument("malformed range annotation '" + p.key() +
                                  "': " + p.value());
    }
  }
  return out;
}

// np.broadcast_to(a, shape).astype(np.float64)
Array BroadcastTo(const Array& a, const std::vector<int64_t>& shape) {
  if (a.shape.size() > shape.size()) Fail("cannot broadcast");
  const size_t off = shape.size() - a.shape.size();
  for (size_t k = 0; k < a.shape.size(); ++k) {
    if (a.shape[k] != 1 && a.shape[k] != shape[off + k]) {
      throw std::invalid_argument(
          "input range does not broadcast to the input shape");
    }
  }
  const auto v = a.AsDouble();
  const auto idx = BroadcastIndex(a.shape, shape);
  std::vector<double> o(idx.size());
  for (size_t k = 0; k < idx.size(); ++k) o[k] = v[idx[k]];
  return Array::Double(shape, std::move(o));
}

// onnx.shape_inference.infer_shapes(m) as the Python package runs it: only
// the standard domains have schemas there, so other domains are hidden.
void InferShapesLikePython(onnx::ModelProto* m) {
  static const std::unordered_set<std::string> kKnown = {
      "", "ai.onnx", "ai.onnx.ml", "ai.onnx.preview.training"};
  std::unordered_set<std::string> fn_domains;
  for (const auto& f : m->functions()) fn_domains.insert(f.domain());
  const std::string kMask = "onnxsim.interval.masked.";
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

// interval.declare_input_dims
onnx::ModelProto DeclareInputDims(
    const onnx::ModelProto& model,
    const std::unordered_map<std::string, std::vector<DimSpec>>& specs) {
  onnx::ModelProto m = model;
  bool stale = false;
  for (const auto& vi : m.graph().input()) {
    auto it = specs.find(vi.name());
    if (it == specs.end() || !vi.type().has_tensor_type()) continue;
    const auto& dims = vi.type().tensor_type().shape().dim();
    if (dims.size() != static_cast<int>(it->second.size())) {
      stale = true;
      continue;
    }
    for (int k = 0; k < dims.size(); ++k) {
      const auto& d = dims[k];
      const bool declared = d.has_dim_value() && d.dim_value() > 0;
      if (declared) {
        const DimSpec& s = it->second[k];
        if (!(s.exact && s.lo == d.dim_value())) stale = true;
      }
    }
  }
  if (stale) {
    m.mutable_graph()->clear_value_info();
    for (auto& vo : *m.mutable_graph()->mutable_output()) {
      if (vo.type().has_tensor_type()) {
        vo.mutable_type()->mutable_tensor_type()->clear_shape();
      }
    }
  }
  for (auto& vi : *m.mutable_graph()->mutable_input()) {
    auto it = specs.find(vi.name());
    if (it == specs.end()) continue;
    auto* shape = vi.mutable_type()->mutable_tensor_type()->mutable_shape();
    shape->clear_dim();
    for (size_t k = 0; k < it->second.size(); ++k) {
      auto* d = shape->add_dim();
      if (it->second[k].exact) {
        d->set_dim_value(it->second[k].lo);
      } else {
        d->set_dim_param("__override_" + vi.name() + "_" + std::to_string(k));
      }
    }
  }
  return m;
}

int64_t DefaultOpset(const onnx::ModelProto& m) {
  int64_t v = -1;
  for (const auto& o : m.opset_import()) {
    if (o.domain().empty() || o.domain() == "ai.onnx")
      v = std::max(v, o.version());
  }
  if (v < 0) Fail("model imports no default-domain opset");
  return v;
}

class Engine {
 public:
  Engine(const onnx::ModelProto& model, const Options& opts)
      : model_(model), opts_(opts) {}

  Result Run();

 private:
  // dict-like assignment keeping first-insertion order
  void Set(const std::string& name, Interval v) {
    auto it = res_.intervals.find(name);
    if (it == res_.intervals.end()) {
      res_.order.push_back(name);
      res_.intervals.emplace(name, std::move(v));
    } else {
      it->second = std::move(v);
    }
  }
  void SetRanged(const std::string& name, RangedTensor r) {
    auto it = res_.ranged.find(name);
    if (it == res_.ranged.end()) {
      res_.ranged_order.push_back(name);
      res_.ranged.emplace(name, std::move(r));
    } else {
      it->second = std::move(r);
    }
  }
  const Interval* Iv(const std::string& name) const {
    auto it = res_.intervals.find(name);
    return it == res_.intervals.end() ? nullptr : &it->second;
  }
  bool InRanged(const std::string& n) const { return res_.ranged.count(n) > 0; }

  std::vector<Array> Run1(const onnx::NodeProto& node,
                          const std::vector<Array>& ins,
                          const std::map<std::string, double>& ov = {}) const {
    return EvalNode(node, ins, opset_, ov);
  }

  void StaticNode(const onnx::NodeProto& node,
                  const std::vector<std::optional<Interval>>& ins,
                  const std::vector<std::string>& outs);
  void RangedNode(const onnx::NodeProto& node,
                  const std::vector<std::optional<Interval>>& ins);
  bool WantsRanged(const onnx::NodeProto& node,
                   const std::vector<std::optional<Interval>>& ins) const;
  Interval BilinearIv(const onnx::NodeProto& node,
                      const std::vector<Interval>& ins) const;
  Interval NormalizedAffine(
      const Interval& x, Interval s, std::optional<Interval> b, double n,
      const std::optional<std::vector<int64_t>>& view) const;
  void ApplyShapeFallback(const onnx::NodeProto& node, int index);

  const onnx::ModelProto& model_;
  const Options& opts_;
  int64_t opset_ = 0;
  Result res_;
  std::unordered_map<std::string, std::vector<int64_t>> shapes_;
  std::unordered_map<std::string, int32_t> elem_types_;
  std::unordered_set<std::string> derived_;
};

const Interval& Need(const std::optional<Interval>& v) {
  if (!v) Fail("operand is None");
  return *v;
}

}  // namespace

namespace {

Interval Engine::BilinearIv(const onnx::NodeProto& node,
                            const std::vector<Interval>& ins) const {
  // MatMul/Gemm/Conv(/ConvTranspose) of intervals: centre op(c1, c2), radius
  // from |c|, r (interval.py `_bilinear`)
  const Interval& x = ins[0];
  const Interval& w = ins[1];
  const Interval* bias = ins.size() > 2 ? &ins[2] : nullptr;
  auto midrad = [](const Interval& iv) {
    const auto lo = iv.lo->AsDouble(), hi = iv.hi->AsDouble();
    std::vector<double> c(lo.size()), r(lo.size());
    for (size_t k = 0; k < lo.size(); ++k) {
      c[k] = (lo[k] + hi[k]) / 2.0;
      r[k] = (hi[k] - lo[k]) / 2.0;
    }
    return std::make_pair(Array::Double(iv.lo->shape, std::move(c)),
                          Array::Double(iv.lo->shape, std::move(r)));
  };
  const auto [c1, r1] = midrad(x);
  const auto [c2, r2] = midrad(w);
  std::vector<Array> cargs = {c1, c2};
  if (bias) cargs.push_back(midrad(*bias).first);
  const Array centre = Run1(node, cargs).at(0);
  std::map<std::string, double> ov;
  const bool gemm = node.op_type() == "Gemm";
  if (gemm) {
    // make_attribute stores the overrides as float32
    ov = {{"alpha", static_cast<double>(static_cast<float>(
                        std::fabs(AttrFloat(node, "alpha", 1.0))))},
          {"beta", 0.0}};
  }
  auto nb = [&](const Array& a, const Array& b) {
    return Run1(node, {a, b}, ov).at(0);
  };
  auto absv = [](const Array& a) {
    Array o = a;
    for (double& v : o.f) v = std::fabs(v);
    return o;
  };
  const Array t1 = nb(absv(c1), r2), t2 = nb(r1, absv(c2)), t3 = nb(r1, r2);
  Array rad =
      Ew({&t1, &t2}, [](const std::vector<double>& a) { return a[0] + a[1]; });
  rad =
      Ew({&rad, &t3}, [](const std::vector<double>& a) { return a[0] + a[1]; });
  if (bias) {
    Array rb = midrad(*bias).second;
    if (gemm) {
      const double beta = std::fabs(AttrFloat(node, "beta", 1.0));
      for (double& v : rb.f) v = v * beta;
    } else {
      std::vector<int64_t> s = {1, rb.size()};
      for (size_t k = 2; k < rad.shape.size(); ++k) s.push_back(1);
      if (rad.shape.size() < 2) Fail("bias reshape");
      rb = Reshaped(rb, s);
    }
    rad = Ew({&rad, &rb},
             [](const std::vector<double>& a) { return a[0] + a[1]; });
  }
  const Array lo = Ew({&centre, &rad},
                      [](const std::vector<double>& a) { return a[0] - a[1]; });
  const Array hi = Ew({&centre, &rad},
                      [](const std::vector<double>& a) { return a[0] + a[1]; });
  return WidenIv(lo, hi);
}

Interval Engine::NormalizedAffine(
    const Interval& x, Interval s, std::optional<Interval> b, double n,
    const std::optional<std::vector<int64_t>>& view) const {
  if (!(Finite(x) && Finite(s) && (!b || Finite(*b)))) {
    throw UnboundedError("normalization");
  }
  Array slo = *s.lo, shi = *s.hi;
  Array blo, bhi;
  if (b) {
    blo = *b->lo;
    bhi = *b->hi;
  }
  if (view) {
    slo = Reshaped(slo, *view);
    shi = Reshaped(shi, *view);
    if (b) {
      blo = Reshaped(blo, *view);
      bhi = Reshaped(bhi, *view);
    }
  }
  const double z = std::sqrt(n) * (1 + 1e-6);
  const Array a1 =
      Ew({&slo}, [&](const std::vector<double>& v) { return v[0] * -z; });
  const Array a2 =
      Ew({&slo}, [&](const std::vector<double>& v) { return v[0] * z; });
  const Array a3 =
      Ew({&shi}, [&](const std::vector<double>& v) { return v[0] * -z; });
  const Array a4 =
      Ew({&shi}, [&](const std::vector<double>& v) { return v[0] * z; });
  Array lo = Ew({&a1, &a2, &a3, &a4}, [](const std::vector<double>& v) {
    return NanMin(NanMin(NanMin(v[0], v[1]), v[2]), v[3]);
  });
  Array hi = Ew({&a1, &a2, &a3, &a4}, [](const std::vector<double>& v) {
    return NanMax(NanMax(NanMax(v[0], v[1]), v[2]), v[3]);
  });
  if (b) {
    lo = Ew({&lo, &blo},
            [](const std::vector<double>& v) { return v[0] + v[1]; });
    hi = Ew({&hi, &bhi},
            [](const std::vector<double>& v) { return v[0] + v[1]; });
  }
  const auto os = BroadcastShapes({lo.shape, hi.shape, x.lo->shape});
  return WidenIv(BroadcastTo(lo, os), BroadcastTo(hi, os));
}

void Engine::StaticNode(const onnx::NodeProto& node,
                        const std::vector<std::optional<Interval>>& ins,
                        const std::vector<std::string>& outs) {
  const std::string& t = node.op_type();
  std::vector<Interval> present;
  for (const auto& i : ins) {
    if (i) present.push_back(*i);
  }
  auto in_derived = [&]() {
    for (const auto& x : node.input()) {
      if (derived_.count(x)) return true;
    }
    return false;
  };
  auto out0 = [&]() -> const std::string& {
    if (outs.empty()) Fail("no outputs");
    return outs[0];
  };
  auto lo_of = [&](size_t k) -> const Array& { return *Need(ins.at(k)).lo; };
  auto hi_of = [&](size_t k) -> const Array& { return *Need(ins.at(k)).hi; };
  auto full2 = [&](const std::vector<int64_t>& shape, double a, double b) {
    return Interval::Of(Array::Full(shape, a), Array::Full(shape, b));
  };

  if (t == "Shape") {
    // (start/end honoured: the Python ignored them here, claiming the full
    // shape as the value of a sliced Shape)
    const auto& s = lo_of(0).shape;
    const int64_t r = static_cast<int64_t>(s.size());
    std::optional<int64_t> st, en;
    if (FindAttr(node, "start")) st = AttrInt(node, "start", 0);
    if (FindAttr(node, "end")) en = AttrInt(node, "end", r);
    auto v = PySlice(s, st.value_or(0), en.value_or(r));
    const int64_t n = static_cast<int64_t>(v.size());
    Set(out0(), Interval::Point(IntArray({n}, v)));
    return;
  }
  if ((t == "Add" || t == "Sub" || t == "Mul" || t == "Div") &&
      ins.size() == 2) {
    const Array &a0 = lo_of(0), &a1 = hi_of(0), &b0 = lo_of(1), &b1 = hi_of(1);
    // numpy evaluates these in the operands' common dtype: a float32 (or
    // narrower) initializer meeting another one stays float32, and
    // `1.0 / b` of a float32 b is a float32 reciprocal (NEP 50 weak scalar).
    const int32_t rt = NarrowPromote(a0.dtype, b0.dtype);
    const int32_t bt = NarrowPromote(b0.dtype, b0.dtype);
    auto rnd = [rt](double x) { return rt ? RoundNarrow(x, rt) : x; };
    Array lo, hi;
    if (t == "Add") {
      lo = Ew({&a0, &b0},
              [&](const std::vector<double>& v) { return rnd(v[0] + v[1]); });
      hi = Ew({&a1, &b1},
              [&](const std::vector<double>& v) { return rnd(v[0] + v[1]); });
    } else if (t == "Sub") {
      lo = Ew({&a0, &b1},
              [&](const std::vector<double>& v) { return rnd(v[0] - v[1]); });
      hi = Ew({&a1, &b0},
              [&](const std::vector<double>& v) { return rnd(v[0] - v[1]); });
    } else {
      // products of the four corners (Div: of 1/b where b excludes 0)
      const bool div = t == "Div";
      auto corner = [&](const std::vector<double>& v, bool want_max) {
        // v = a0, a1, b0, b1
        double b0 = v[2], b1 = v[3];
        bool ok = true;
        if (div) {
          ok = (b0 > 0) || (b1 < 0);
          double nb0 = ok ? 1.0 / b1 : kNaN, nb1 = ok ? 1.0 / b0 : kNaN;
          if (bt) {
            nb0 = RoundNarrow(nb0, bt);
            nb1 = RoundNarrow(nb1, bt);
          }
          b0 = nb0;
          b1 = nb1;
        }
        const double p[4] = {rnd(v[0] * b0), rnd(v[0] * b1), rnd(v[1] * b0),
                             rnd(v[1] * b1)};
        // np.nanmin / np.nanmax over the four (all-NaN -> NaN)
        double r = kNaN;
        for (double x : p) {
          if (std::isnan(x)) continue;
          if (std::isnan(r)) {
            r = x;
          } else {
            r = want_max ? std::max(r, x) : std::min(r, x);
          }
        }
        if (div && !ok) r = want_max ? kInf : -kInf;
        return r;
      };
      lo = Ew({&a0, &a1, &b0, &b1},
              [&](const std::vector<double>& v) { return corner(v, false); });
      hi = Ew({&a0, &a1, &b0, &b1},
              [&](const std::vector<double>& v) { return corner(v, true); });
    }
    for (double& v : lo.f) {
      if (std::isnan(v)) v = -kInf;
    }
    for (double& v : hi.f) {
      if (std::isnan(v)) v = kInf;
    }
    if (t == "Div" && in_derived()) {
      // element counts are integers and ONNX integer Div truncates: a
      // superset of both the real and the truncated quotient
      for (double& v : lo.f) v = std::floor(v);
      for (double& v : hi.f) v = std::ceil(v);
    }
    Set(out0(), WidenIv(lo, hi));
    return;
  }
  if (t == "Neg") {
    const Array &lo = lo_of(0), &hi = hi_of(0);
    auto neg = [](const Array& a) {
      Array o = a;
      for (double& v : o.f) v = -v;
      for (auto& v : o.i) v = WrapInt(-v, o.dtype);
      return o;
    };
    Set(out0(), Interval::Of(neg(hi), neg(lo)));
    return;
  }
  if (Bilinear().count(t) && present.size() >= 2) {
    for (const auto& i : present) {
      if (!Finite(i)) throw UnboundedError(t);
    }
    Set(out0(), BilinearIv(node, present));
    return;
  }
  if (t == "BatchNormalization") {
    const auto scale = lo_of(1).AsDouble(), bias = lo_of(2).AsDouble(),
               mean = lo_of(3).AsDouble(), var = lo_of(4).AsDouble();
    const double eps = AttrFloat(node, "epsilon", 1e-5);
    const Array& xl = lo_of(0);
    const Array& xh = hi_of(0);
    if (var.size() != scale.size()) {
      // numpy broadcasting of var + eps against scale
      if (var.size() != 1 && scale.size() != 1) Fail("batchnorm shapes");
    }
    const size_t nc = std::max(var.size(), scale.size());
    std::vector<double> s(nc);
    for (size_t k = 0; k < nc; ++k) {
      s[k] = scale[scale.size() == 1 ? 0 : k] /
             std::sqrt(var[var.size() == 1 ? 0 : k] + eps);
    }
    std::vector<int64_t> shp = {1, static_cast<int64_t>(nc)};
    for (size_t k = 2; k < xl.shape.size(); ++k) shp.push_back(1);
    if (xl.shape.size() < 2) Fail("batchnorm rank");
    const Array S = Array::Double(shp, s);
    if (static_cast<int64_t>(bias.size()) != Prod(shp) ||
        static_cast<int64_t>(mean.size()) != Prod(shp)) {
      Fail("batchnorm reshape");
    }
    const Array B0 = Array::Double(shp, bias), MU = Array::Double(shp, mean);
    const Array a = Ew({&xl, &MU, &S, &B0}, [](const std::vector<double>& v) {
      return (v[0] - v[1]) * v[2] + v[3];
    });
    const Array b = Ew({&xh, &MU, &S, &B0}, [](const std::vector<double>& v) {
      return (v[0] - v[1]) * v[2] + v[3];
    });
    const Array lo = Ew({&a, &b}, [](const std::vector<double>& v) {
      return NanMin(v[0], v[1]);
    });
    const Array hi = Ew({&a, &b}, [](const std::vector<double>& v) {
      return NanMax(v[0], v[1]);
    });
    Set(out0(), WidenIv(lo, hi));
    return;
  }
  if (LinearAvg().count(t)) {
    if (!Finite(Need(ins.at(0)))) throw UnboundedError(t);
    // non-negative weights: apply to lo and hi. (The Python ran the op on the
    // data operand alone, dropping an `axes` input -- ReduceSum-13 /
    // ReduceMean-18 then reduced every axis, an unsound bound for the real
    // axes; the constant axes are passed through here.)
    std::vector<Array> extra;
    for (size_t k = 1; k < ins.size(); ++k) {
      const Interval& e = Need(ins[k]);
      if (!e.IsPoint()) Fail(t + " with ranged axes");
      extra.push_back(*e.lo);
    }
    auto run = [&](const Array& a) {
      std::vector<Array> args = {Array::Double(a.shape, a.AsDouble())};
      args.insert(args.end(), extra.begin(), extra.end());
      return Run1(node, args).at(0);
    };
    Set(out0(), WidenIv(run(lo_of(0)), run(hi_of(0))));
    return;
  }
  if (t == "Einsum") {
    std::string eq = AttrStr(node, "equation", "");
    std::vector<std::vector<int64_t>> shapes;
    for (size_t k = 0; k < ins.size(); ++k) shapes.push_back(lo_of(k).shape);
    if (eq.empty()) Fail("Einsum without an equation");
    const bool ellipsis = eq.find("...") != std::string::npos;
    std::string eq2;
    for (char ch : eq) {
      if (ch != ' ') eq2 += ch;
    }
    auto arrow = eq2.find("->");
    std::string lhs = eq2.substr(0, arrow);
    std::vector<std::string> terms;
    {
      std::string cur;
      for (char ch : lhs) {
        if (ch == ',') {
          terms.push_back(cur);
          cur.clear();
        } else {
          cur += ch;
        }
      }
      terms.push_back(cur);
    }
    if (terms.size() != shapes.size()) Fail("einsum operand count");
    if (ellipsis) {
      // Spell each operand's "..." as right-aligned private labels (chars
      // 1..31, never valid einsum letters) so numpy's broadcasting of the
      // ellipsis dims falls out of the per-label size merge below.
      size_t ell = 0;
      std::vector<size_t> ell_rank(terms.size(), 0);
      for (size_t k = 0; k < terms.size(); ++k) {
        const auto pos = terms[k].find("...");
        if (pos == std::string::npos) continue;
        const int64_t named = static_cast<int64_t>(terms[k].size()) - 3;
        const int64_t er = static_cast<int64_t>(shapes[k].size()) - named;
        if (er < 0 || er > 31) Fail("einsum rank");
        ell_rank[k] = static_cast<size_t>(er);
        ell = std::max(ell, ell_rank[k]);
      }
      auto labels = [&](size_t r) {
        std::string o;
        for (size_t q = ell - r; q < ell; ++q) o += static_cast<char>(1 + q);
        return o;
      };
      for (size_t k = 0; k < terms.size(); ++k) {
        const auto pos = terms[k].find("...");
        if (pos != std::string::npos)
          terms[k].replace(pos, 3, labels(ell_rank[k]));
      }
      std::string rhs_e;
      if (arrow != std::string::npos) {
        rhs_e = eq2.substr(arrow + 2);
        const auto pos = rhs_e.find("...");
        if (pos != std::string::npos) {
          rhs_e.replace(pos, 3, labels(ell));
        } else if (ell > 0) {
          Fail("einsum output without an ellipsis");
        }
      } else {
        // implicit output: the broadcast ellipsis dims, then the labels seen
        // once in sorted order
        std::map<char, int> counts;
        for (const auto& tm : terms) {
          for (char l : tm) {
            if (static_cast<unsigned char>(l) >= 32) counts[l]++;
          }
        }
        rhs_e = labels(ell);
        for (const auto& [l, c] : counts) {
          if (c == 1) rhs_e += l;
        }
      }
      lhs.clear();
      for (size_t k = 0; k < terms.size(); ++k)
        lhs += (k ? "," : "") + terms[k];
      eq2 = lhs + "->" + rhs_e;
      arrow = lhs.size();
    }
    std::map<char, int64_t> sizes;
    std::vector<char> first_order;
    for (size_t k = 0; k < terms.size(); ++k) {
      if (terms[k].size() != shapes[k].size()) Fail("einsum rank");
      for (size_t q = 0; q < terms[k].size(); ++q) {
        const char l = terms[k][q];
        const int64_t d = shapes[k][q];
        auto it = sizes.find(l);
        if (it == sizes.end()) {
          sizes[l] = d;
          first_order.push_back(l);
        } else if (it->second != d) {
          if (it->second == 1) {
            it->second = d;
          } else if (d != 1) {
            Fail("einsum dims");
          }
        }
      }
    }
    std::string rhs;
    if (arrow != std::string::npos) {
      rhs = eq2.substr(arrow + 2);
    } else {
      std::map<char, int> counts;
      for (const auto& tm : terms) {
        for (char l : tm) counts[l]++;
      }
      for (const auto& [l, n] : counts) {
        if (n == 1) rhs += l;  // sorted, as numpy's implicit output
      }
    }
    std::vector<int64_t> shape;
    for (char l : rhs) {
      if (!sizes.count(l)) Fail("einsum output label");
      shape.push_back(sizes[l]);
    }
    // einsum_term_count: first-seen sizes (setdefault)
    std::map<char, int64_t> sizes0;
    for (size_t k = 0; k < terms.size(); ++k) {
      for (size_t q = 0; q < terms[k].size(); ++q)
        sizes0.emplace(terms[k][q], shapes[k][q]);
    }
    std::set<char> kept;
    if (arrow != std::string::npos) {
      kept.insert(rhs.begin(), rhs.end());
    } else {
      std::map<char, int> counts;
      for (const auto& tm : terms) {
        for (char l : tm) counts[l]++;
      }
      for (const auto& [l, n] : counts) {
        if (n == 1) kept.insert(l);
      }
    }
    int64_t n = 1;
    if (ellipsis) {
      // einsum_term_count's fallback: the product of every operand's size
      for (const auto& sh : shapes) n *= std::max<int64_t>(1, Prod(sh));
    } else {
      for (const auto& [l, d] : sizes0) {
        if (!kept.count(l)) n *= d;
      }
    }
    n = std::max<int64_t>(1, n);
    double p = 1.0;
    for (size_t k = 0; k < ins.size(); ++k) {
      const auto lo = lo_of(k).AsDouble(), hi = hi_of(k).AsDouble();
      std::vector<double> m(lo.size());
      for (size_t q = 0; q < lo.size(); ++q)
        m[q] = NanMax(std::fabs(lo[q]), std::fabs(hi[q]));
      p = p * NpMax(m);
    }
    const double nd = static_cast<double>(n);
    Set(out0(),
        WidenIv(Array::Full(shape, -nd * p), Array::Full(shape, nd * p)));
    return;
  }
  if (t == "Attention") {
    // softmax weights are a convex combination of the value rows (V and
    // past_value); a -inf mask entry may empty a row
    auto opt = [&](size_t k) -> const std::optional<Interval>& {
      static const std::optional<Interval> none;
      return k < ins.size() ? ins[k] : none;
    };
    const auto& mask = opt(3);
    const auto& past_value = opt(5);
    const auto& nonpad = opt(6);
    if (nonpad) throw UnboundedError(t);
    if (mask) {
      for (double v : mask->lo->AsDouble()) {
        if (v == -kInf) throw UnboundedError(t);
      }
    }
    std::vector<const Interval*> values = {&Need(ins.at(2))};
    if (past_value) values.push_back(&*past_value);
    std::vector<int64_t> shape = lo_of(0).shape;
    if (shape.empty() || lo_of(2).shape.empty()) Fail("attention rank");
    shape.back() = lo_of(2).shape.back();
    std::vector<double> los, his;
    for (const auto* v : values) {
      los.push_back(NpMin(v->lo->AsDouble()));
      his.push_back(NpMax(v->hi->AsDouble()));
    }
    Set(out0(), WidenIv(Array::Full(shape, PyMinL(los)),
                        Array::Full(shape, PyMaxL(his))));
    return;
  }
  if (t == "Softmax" || t == "Hardmax") {
    Set(out0(), full2(lo_of(0).shape, 0.0, 1.0));
    return;
  }
  if (t == "Gelu") {
    // x * Phi(x) with 0 <= Phi <= 1: |Gelu(x)| <= |x|; global min -0.16997
    const Array &l = lo_of(0), &h = hi_of(0);
    const Array m = Ew({&l, &h}, [](const std::vector<double>& v) {
      return NanMax(std::fabs(v[0]), std::fabs(v[1])) * (1 + 1e-6);
    });
    const Array lo = Ew({&m}, [](const std::vector<double>& v) {
      return NanMax(-v[0], -0.1701);
    });
    Set(out0(), Interval::Of(lo, m));
    return;
  }
  if (t == "Sum" || t == "Mean") {
    std::vector<const Array*> los, his;
    for (size_t k = 0; k < ins.size(); ++k) {
      los.push_back(&lo_of(k));
      his.push_back(&hi_of(k));
    }
    const double cnt = static_cast<double>(ins.size());
    const bool mean = t == "Mean";
    auto sum = [&](const std::vector<double>& v) {
      double s = 0.0;  // Python sum() starts from 0
      for (double x : v) s = s + x;
      return mean ? s / cnt : s;
    };
    Set(out0(), WidenIv(Ew(los, sum), Ew(his, sum)));
    return;
  }
  if (t == "Cast" &&
      FloatRounding().count(static_cast<int32_t>(AttrInt(node, "to", 0)))) {
    const auto [rel, tiny] =
        FloatRounding().at(static_cast<int32_t>(AttrInt(node, "to", 0)));
    const Array &l = lo_of(0), &h = hi_of(0);
    const Array lo = Ew({&l}, [&](const std::vector<double>& v) {
      return v[0] - rel * std::fabs(v[0]) - tiny;
    });
    const Array hi = Ew({&h}, [&](const std::vector<double>& v) {
      return v[0] + rel * std::fabs(v[0]) + tiny;
    });
    Set(out0(), WidenIv(lo, hi));
    return;
  }
  if (t == "Sin" || t == "Cos") {
    Set(out0(), full2(lo_of(0).shape, -1.0, 1.0));
    return;
  }
  if (t == "Reciprocal") {
    const auto lo = lo_of(0).AsDouble(), hi = hi_of(0).AsDouble();
    if (lo.size() != hi.size()) Fail("lo/hi shapes");
    for (size_t k = 0; k < lo.size(); ++k) {
      if (lo[k] <= 0 && hi[k] >= 0) throw UnboundedError(t);
    }
    const Array &l = lo_of(0), &h = hi_of(0);
    Set(out0(),
        WidenIv(
            Ew({&h}, [](const std::vector<double>& v) { return 1.0 / v[0]; }),
            Ew({&l}, [](const std::vector<double>& v) { return 1.0 / v[0]; })));
    return;
  }
  if (t == "Pow" && Need(ins.at(1)).IsPoint() && [&] {
        for (double v : lo_of(0).AsDouble()) {
          if (!(v >= 0)) return false;
        }
        return true;
      }()) {
    const Array &l = lo_of(0), &h = hi_of(0), &p = lo_of(1);
    const Array a = Ew({&l, &p}, [](const std::vector<double>& v) {
      return std::pow(v[0], v[1]);
    });
    const Array b = Ew({&h, &p}, [](const std::vector<double>& v) {
      return std::pow(v[0], v[1]);
    });
    for (double v : a.f) {
      if (std::isnan(v)) throw UnboundedError(t);
    }
    for (double v : b.f) {
      if (std::isnan(v)) throw UnboundedError(t);
    }
    Set(out0(), WidenIv(Ew({&a, &b},
                           [](const std::vector<double>& v) {
                             return NanMin(v[0], v[1]);
                           }),
                        Ew({&a, &b}, [](const std::vector<double>& v) {
                          return NanMax(v[0], v[1]);
                        })));
    return;
  }
  if (t == "Softsign") {
    auto f = [](const std::vector<double>& v) {
      const double x = v[0];
      return std::isinf(x) ? NpSign(x) : x / (1 + std::fabs(x));
    };
    Set(out0(), WidenIv(Ew({&lo_of(0)}, f), Ew({&hi_of(0)}, f)));
    return;
  }
  if (t == "QuantizeLinear" && ins.size() >= 2) {
    const std::string zp_name = node.input_size() > 2 ? node.input(2) : "";
    int32_t zp_type = TensorProto::UINT8;
    if (!zp_name.empty()) {
      auto it = elem_types_.find(zp_name);
      if (it != elem_types_.end()) zp_type = it->second;
    }
    Hull q = kFull;
    auto it = IntRange().find(zp_type);
    if (it != IntRange().end()) q = it->second;
    const auto shape = BroadcastShapes({lo_of(0).shape, lo_of(1).shape});
    Set(out0(), full2(shape, q.first, q.second));
    return;
  }
  if (t == "DequantizeLinear" && ins.size() >= 2) {
    Hull xr = kFull;
    {
      auto et = elem_types_.find(node.input(0));
      if (et != elem_types_.end()) {
        auto it = IntRange().find(et->second);
        if (it != IntRange().end()) xr = it->second;
      }
    }
    Array zl = Array::Double({1}, {0.0}), zh = Array::Double({1}, {0.0});
    if (ins.size() > 2 && ins[2]) {
      zl = *ins[2]->lo;
      zh = *ins[2]->hi;
    }
    const Array d0 = Ew({&lo_of(0), &zh}, [&](const std::vector<double>& v) {
      return NanMax(v[0], xr.first) - v[1];
    });
    const Array d1 = Ew({&hi_of(0), &zl}, [&](const std::vector<double>& v) {
      return NanMin(v[0], xr.second) - v[1];
    });
    if (!Finite(Need(ins[1])) || !Finite(Interval::Of(d0, d1)))
      throw UnboundedError(t);
    const Array &s0 = lo_of(1), &s1 = hi_of(1);
    const Array p1 = Ew(
        {&d0, &s0}, [](const std::vector<double>& v) { return v[0] * v[1]; });
    const Array p2 = Ew(
        {&d0, &s1}, [](const std::vector<double>& v) { return v[0] * v[1]; });
    const Array p3 = Ew(
        {&d1, &s0}, [](const std::vector<double>& v) { return v[0] * v[1]; });
    const Array p4 = Ew(
        {&d1, &s1}, [](const std::vector<double>& v) { return v[0] * v[1]; });
    const Array lo = Ew({&p1, &p2, &p3, &p4}, [](const std::vector<double>& v) {
      return NanMin(NanMin(NanMin(v[0], v[1]), v[2]), v[3]);
    });
    const Array hi = Ew({&p1, &p2, &p3, &p4}, [](const std::vector<double>& v) {
      return NanMax(NanMax(NanMax(v[0], v[1]), v[2]), v[3]);
    });
    Set(out0(), WidenIv(lo, hi));
    return;
  }
  if (t == "LogSoftmax") {
    const Array &l = lo_of(0), &h = hi_of(0);
    const int64_t nd = static_cast<int64_t>(l.shape.size());
    if (nd == 0) Fail("LogSoftmax of a scalar");
    int64_t axis = AttrInt(node, "axis", -1) % nd;
    if (axis < 0) axis += nd;  // Python modulo
    const double n = static_cast<double>(l.shape[axis]);
    std::vector<int64_t> ks;
    const auto mn = ReduceF(l.AsDouble(), l.shape, {axis}, RedKind::kMin, &ks);
    const auto mx = ReduceF(h.AsDouble(), h.shape, {axis}, RedKind::kMax, &ks);
    const double logn = std::log(n);
    std::vector<double> fl(mn.size());
    for (size_t k = 0; k < fl.size(); ++k) fl[k] = mn[k] - mx[k] - logn;
    const Array floor = BroadcastTo(Array::Double(ks, fl), l.shape);
    Set(out0(), WidenIv(floor, Array::Full(l.shape, 0.0)));
    return;
  }
  if (t == "Resize") {
    const std::string mode = AttrStr(node, "mode", "nearest");
    const std::string coord =
        AttrStr(node, "coordinate_transformation_mode", "half_pixel");
    auto it = shapes_.find(out0());
    if ((mode != "nearest" && mode != "linear") ||
        coord == "tf_crop_and_resize" || it == shapes_.end()) {
      throw UnboundedError(t);
    }
    // nearest and (multi)linear outputs are convex combinations of the input
    const double lo_all = NpMin(lo_of(0).AsDouble()),
                 hi_all = NpMax(hi_of(0).AsDouble());
    Set(out0(), full2(it->second, lo_all, hi_all));
    return;
  }
  if (t == "LayerNormalization" && (ins.size() == 2 || ins.size() == 3)) {
    const Interval& x = Need(ins[0]);
    const Interval& s = Need(ins[1]);
    std::optional<Interval> b;
    if (ins.size() == 3 && ins[2]) b = *ins[2];
    const int64_t axis = AttrInt(node, "axis", -1);
    const int64_t rank = static_cast<int64_t>(x.lo->shape.size());
    if (rank == 0) Fail("LayerNormalization of a scalar");
    int64_t a = axis % rank;
    if (a < 0) a += rank;
    int64_t n = 1;
    for (int64_t k = a; k < rank; ++k) n *= x.lo->shape[k];
    Set(out0(),
        NormalizedAffine(x, s, b, static_cast<double>(n), std::nullopt));
    return;
  }
  if ((t == "InstanceNormalization" || t == "GroupNormalization") &&
      ins.size() == 3) {
    const Interval& x = Need(ins[0]);
    const auto& xs = x.lo->shape;
    if (xs.size() < 2) Fail(t + " rank");
    int64_t n = 1;
    for (size_t k = 2; k < xs.size(); ++k) n *= xs[k];
    if (t == "GroupNormalization") {
      const auto* g = FindAttr(node, "num_groups");
      if (!g) Fail("num_groups");
      if (g->i() == 0) Fail("num_groups 0");
      n = FloorDiv(xs[1], g->i()) * n;
    }
    std::vector<int64_t> view = {1, xs[1]};
    for (size_t k = 2; k < xs.size(); ++k) view.push_back(1);
    Set(out0(), NormalizedAffine(x, Need(ins[1]), Need(ins[2]),
                                 static_cast<double>(n), view));
    return;
  }
  if (Monotone().count(t) ||
      (t == "LeakyRelu" && AttrFloat(node, "alpha", 0.01) >= 0)) {
    std::vector<Array> extra;
    for (size_t k = 1; k < ins.size(); ++k) extra.push_back(lo_of(k));
    std::vector<Array> a1 = {lo_of(0)}, a2 = {hi_of(0)};
    a1.insert(a1.end(), extra.begin(), extra.end());
    a2.insert(a2.end(), extra.begin(), extra.end());
    Array lo = Run1(node, a1).at(0);
    Array hi = Run1(node, a2).at(0);
    Interval r = Interval::Of(lo, hi);
    if (!ExactOps().count(t)) r = WidenIv(lo, hi);  // transcendental
    auto cod = Codomain().find(t);
    if (cod != Codomain().end()) {
      const double c0 = cod->second.first, c1 = cod->second.second;
      const Array l2 = Ew({r.lo.get()}, [&](const std::vector<double>& v) {
        return NanMax(v[0], c0);
      });
      const Array h2 = Ew({r.hi.get()}, [&](const std::vector<double>& v) {
        return NanMin(v[0], c1);
      });
      r = Interval::Of(l2, h2);
    }
    Set(out0(), r);
    return;
  }
  if (DataMove().count(t)) {
    std::vector<Array> lo, hi;
    if (t == "Concat" || t == "Max" || t == "Min") {
      std::vector<Array> a1, a2;
      for (size_t k = 0; k < ins.size(); ++k) {
        a1.push_back(lo_of(k));
        a2.push_back(hi_of(k));
      }
      lo = Run1(node, a1);
      hi = Run1(node, a2);
    } else {
      bool idx_point = true;
      for (size_t k = 1; k < ins.size(); ++k) {
        if (!Need(ins[k]).IsPoint()) idx_point = false;
      }
      if (!idx_point) Fail(t);
      std::vector<Array> a1 = {lo_of(0)}, a2 = {hi_of(0)};
      for (size_t k = 1; k < ins.size(); ++k) {
        a1.push_back(lo_of(k));
        a2.push_back(lo_of(k));
      }
      lo = Run1(node, a1);
      hi = Run1(node, a2);
    }
    for (size_t k = 0; k < outs.size() && k < lo.size() && k < hi.size(); ++k) {
      Set(outs[k], Interval::Of(lo[k], hi[k]));
    }
    return;
  }
  if (t == "Gather") {
    if (!Need(ins.at(1)).IsPoint()) Fail(t);
    const Array lo = Run1(node, {lo_of(0), lo_of(1)}).at(0);
    const Array hi = Run1(node, {hi_of(0), lo_of(1)}).at(0);
    Set(out0(), Interval::Of(lo, hi));
    return;
  }
  Fail(t);
}

}  // namespace

namespace {

bool Engine::WantsRanged(
    const onnx::NodeProto& node,
    const std::vector<std::optional<Interval>>& ins) const {
  const std::string& t = node.op_type();
  if (Generators().count(t)) return true;
  if ((t == "Gather" || t == "GatherND") && ins.size() > 1 && ins[1]) {
    // indices produced by a data-dependent op (e.g. NonZero): any index
    // selects some element of the data, so the data hull is exact
    return derived_.count(node.input(1)) && !ins[1]->IsPoint();
  }
  if (t == "Cast" || t == "Abs" || CompareOps().count(t)) {
    for (const auto& x : node.input()) {
      if (!x.empty() && derived_.count(x)) return true;
    }
    return false;
  }
  if (t == "Range") {
    for (const auto& i : ins) {
      if (i && !i->IsPoint()) return true;
    }
    return false;
  }
  int pos = -1;
  if (t == "Reshape" || t == "Expand" || t == "Tile") pos = 1;
  if (t == "ConstantOfShape") pos = 0;
  return pos >= 0 && pos < static_cast<int>(ins.size()) && ins[pos] &&
         !ins[pos]->IsPoint();
}

void Engine::RangedNode(const onnx::NodeProto& node,
                        const std::vector<std::optional<Interval>>& ins) {
  const std::string& t = node.op_type();
  std::vector<std::string> outs(node.output().begin(), node.output().end());

  auto R = [&](int k) -> RangedTensor {
    if (k >= node.input_size()) throw std::out_of_range("input index");
    const std::string& name = node.input(k);
    auto it = res_.ranged.find(name);
    if (it != res_.ranged.end()) return it->second;
    const Interval* iv = Iv(name);
    if (!iv) Fail("KeyError " + name);
    return RangedTensor{sr::FromInts(iv->lo->shape), HullOf(*iv)};
  };
  auto emit = [&](size_t k, const std::optional<sr::Shape>& shape,
                  const Hull& hull) {
    if (k >= outs.size() || outs[k].empty() || !shape) return;
    if (sr::IsStatic(*shape)) {
      const auto dims = sr::StaticDims(*shape);
      Set(outs[k], Interval::Of(Array::Full(dims, hull.first),
                                Array::Full(dims, hull.second)));
    } else {
      SetRanged(outs[k], RangedTensor{*shape, hull});
    }
  };
  auto static_in = [&](int k) -> const Interval& {
    const std::string name = k < node.input_size() ? node.input(k) : "";
    if (name.empty() || InRanged(name)) Fail("KeyError " + t);
    const Interval* iv = Iv(name);
    if (!iv) Fail("KeyError " + t);
    return *iv;
  };
  auto axes_of = [&](size_t pos) -> std::optional<std::vector<int64_t>> {
    if (auto a = AttrInts(node, "axes")) return a;
    if (ins.size() > pos && ins[pos]) {
      auto got = PointInts(*ins[pos]);
      if (!got) Fail("ranged axes");
      return got;
    }
    return std::nullopt;
  };
  auto has_input = [&](int k) {
    return k < node.input_size() && !node.input(k).empty();
  };

  // ---- shape/size of a ranged tensor become ordinary interval tensors
  if (t == "Shape") {
    const sr::Shape shp = R(0).shape;
    std::vector<double> lo, hi;
    for (const auto& d : shp) {
      lo.push_back(static_cast<double>(d.lo));
      hi.push_back(d.hi ? static_cast<double>(*d.hi) : kInf);
    }
    const int64_t s = AttrInt(node, "start", 0);
    std::optional<int64_t> e;
    if (FindAttr(node, "end")) e = AttrInt(node, "end", 0);
    lo = PySlice(lo, s, e);
    hi = PySlice(hi, s, e);
    const int64_t n = static_cast<int64_t>(lo.size());
    Set(outs.at(0),
        Interval::Of(Array::Double({n}, lo), Array::Double({n}, hi)));
    return;
  }
  if (t == "Size") {
    const sr::Dim n = sr::Numel(R(0).shape);
    Set(outs.at(0),
        Interval::Of(
            Array::Double({}, {static_cast<double>(n.lo)}),
            Array::Double({}, {n.hi ? static_cast<double>(*n.hi) : kInf})));
    return;
  }
  auto top_of = [](const std::vector<sr::Dim>& dims) {
    double m = -kInf;
    for (const auto& d : dims)
      m = PyMax2(m, d.hi ? static_cast<double>(*d.hi) : kInf);
    return m;
  };

  // ---- data-dependent generators
  if (t == "NonZero") {
    const std::string& name = node.input(0);
    sr::Shape shape;
    auto rit = res_.ranged.find(name);
    if (rit != res_.ranged.end()) {
      shape = sr::NonZero(rit->second.shape, std::nullopt, std::nullopt,
                          rit->second.hull);
    } else {
      const Interval* iv = Iv(name);
      if (!iv) Fail("KeyError");
      const auto lo = iv->lo->AsDouble(), hi = iv->hi->AsDouble();
      if (lo.size() != hi.size()) Fail("lo/hi shapes");
      int64_t definitely = 0, possibly = 0;
      for (size_t k = 0; k < lo.size(); ++k) {
        if (lo[k] > 0 || hi[k] < 0) ++definitely;
        if (!(lo[k] == 0 && hi[k] == 0)) ++possibly;
      }
      shape = sr::NonZero(sr::FromInts(iv->lo->shape), definitely, possibly);
    }
    const sr::Shape in_shape = R(0).shape;
    const double top = in_shape.empty() ? 0.0 : top_of(in_shape) - 1;
    emit(0, shape, {0.0, PyMax2(top, 0.0)});
    return;
  }
  if (t == "TopK") {
    const RangedTensor xk = R(0);
    const int64_t axis = AttrInt(node, "axis", -1);
    const Interval& k_iv = static_in(1);
    const sr::Dim kd = DimFromInterval(k_iv);
    const sr::Shape shape = sr::TopK(xk.shape, axis, kd);
    const int64_t ax =
        axis < 0 ? axis + static_cast<int64_t>(xk.shape.size()) : axis;
    const sr::Dim& d_axis = PyAt(xk.shape, ax);
    const double idx_hi =
        d_axis.hi ? static_cast<double>(std::max<int64_t>(*d_axis.hi - 1, 0))
                  : kInf;
    const std::string& name = node.input(0);
    if (!InRanged(name) && k_iv.IsPoint()) {
      // static input, constant K: per-position bounds from order statistics
      const Interval* iv = Iv(name);
      const bool largest = AttrInt(node, "largest", 1) != 0;
      const Array v_lo = SortTake(*iv->lo, ax, kd.lo, largest);
      const Array v_hi = SortTake(*iv->hi, ax, kd.lo, largest);
      Set(outs.at(0), Interval::Of(v_lo, v_hi));
      if (outs.size() > 1 && !outs[1].empty()) {
        Set(outs[1], Interval::Of(Array::Full(v_lo.shape, 0.0),
                                  Array::Full(v_lo.shape, idx_hi)));
      }
      return;
    }
    emit(0, shape, xk.hull);
    emit(1, shape, {0.0, idx_hi});
    return;
  }
  if (t == "Unique") {
    const RangedTensor xk = R(0);
    std::optional<int64_t> axis;
    if (FindAttr(node, "axis")) axis = AttrInt(node, "axis", 0);
    const auto u = sr::Unique(xk.shape, axis);
    const auto n_hi = sr::Numel(xk.shape).hi;
    const double top =
        n_hi ? static_cast<double>(std::max<int64_t>(*n_hi - 1, 0)) : kInf;
    emit(0, u[0], xk.hull);
    emit(1, u[1], {0.0, top});
    emit(2, u[2], {0.0, top});
    emit(3, u[3],
         {1.0, n_hi ? static_cast<double>(std::max<int64_t>(*n_hi, 1)) : kInf});
    return;
  }
  if (t == "NonMaxSuppression") {
    const RangedTensor boxes = R(0), scores = R(1);
    sr::Dim mpc = sr::Exact(0);  // default max_output_boxes_per_class 0
    if (has_input(2)) mpc = DimFromInterval(static_in(2));
    const auto shape = sr::Nms(boxes.shape, scores.shape, mpc);
    const std::vector<sr::Dim> dims = {
        PyAt(boxes.shape, 0), PyAt(scores.shape, 1), PyAt(boxes.shape, 1)};
    const double top = top_of(dims) - 1;
    emit(0, shape, {0.0, PyMax2(top, 0.0)});
    return;
  }
  if (t == "Compress") {
    const RangedTensor xk = R(0);
    std::optional<int64_t> axis;
    if (FindAttr(node, "axis")) axis = AttrInt(node, "axis", 0);
    if (node.input_size() < 2) throw std::out_of_range("input index");
    const std::string& cname = node.input(1);
    const sr::Dim cond_len = sr::Numel(R(1).shape);
    std::optional<int64_t> definitely, possibly;
    if (!InRanged(cname)) {
      const Interval* iv = Iv(cname);
      if (!iv) Fail("KeyError");
      int64_t d = 0, p = 0;
      for (double v : iv->lo->AsDouble()) d += v > 0;
      for (double v : iv->hi->AsDouble()) p += v > 0;
      definitely = d;
      possibly = p;
    }
    emit(0, sr::Compress(xk.shape, axis, cond_len, definitely, possibly),
         xk.hull);
    return;
  }
  if (t == "Range") {
    std::vector<Hull> h;
    for (int k = 0; k < 3; ++k) h.push_back(HullOf(static_in(k)));
    const sr::Dim n = sr::RangeCount(h[0], h[1], h[2]);
    Hull vh;
    if (h[2].first > 0) {
      vh = {h[0].first, h[1].second};
    } else if (h[2].second < 0) {
      vh = {h[1].first, h[0].second};
    } else {
      vh = kFull;
    }
    emit(0, sr::Shape{n}, vh);
    return;
  }
  if (t == "ConstantOfShape") {
    const Interval& s = static_in(0);
    double v = 0.0;
    if (const auto* va = FindAttr(node, "value")) {
      const Array a = ArrayFromTensor(va->t());
      if (a.size() < 1) Fail("ConstantOfShape value");
      v = a.at(0);
    }
    emit(0, sr::ConstantOfShape(s.lo->AsDouble(), s.hi->AsDouble()), {v, v});
    return;
  }

  // ---- everything below needs R(k) for its operands
  if (Monotone().count(t) ||
      (t == "LeakyRelu" && AttrFloat(node, "alpha", 0.01) >= 0)) {
    std::vector<Array> extra;
    for (int k = 1; k < node.input_size(); ++k) {
      if (node.input(k).empty()) continue;
      const Interval& e = static_in(k);
      if (!e.IsPoint()) Fail(t);
      extra.push_back(*e.lo);
    }
    const RangedTensor x = R(0);
    auto run = [&](double v) {
      std::vector<Array> args = {Array::Double({}, {v})};
      args.insert(args.end(), extra.begin(), extra.end());
      const Array r = Run1(node, args).at(0);
      if (r.size() != 1) Fail("only size-1 arrays convert to a Python scalar");
      return r.at(0);
    };
    std::vector<double> lo = {run(x.hull.first)}, hi = {run(x.hull.second)};
    if (!ExactOps().count(t)) Widen(&lo, &hi);
    double l = lo[0], h = hi[0];
    auto cod = Codomain().find(t);
    if (cod != Codomain().end()) {
      l = PyMax2(l, cod->second.first);
      h = PyMin2(h, cod->second.second);
    }
    emit(0, x.shape, {l, h});
    return;
  }
  if (t == "Identity" || t == "Dropout") {
    int n = 0;
    for (const auto& o : outs) n += !o.empty();
    if (n > 1) Fail(t);
    const RangedTensor x = R(0);
    emit(0, x.shape, x.hull);
    return;
  }
  if (t == "Neg") {
    const RangedTensor x = R(0);
    emit(0, x.shape, {-x.hull.second, -x.hull.first});
    return;
  }
  if (t == "Abs") {
    const RangedTensor x = R(0);
    const double lo = x.hull.first, hi = x.hull.second;
    emit(0, x.shape,
         {(lo <= 0 && 0 <= hi) ? 0.0 : PyMin2(std::fabs(lo), std::fabs(hi)),
          PyMax2(std::fabs(lo), std::fabs(hi))});
    return;
  }
  if (t == "Softmax") {
    emit(0, R(0).shape, {0.0, 1.0});
    return;
  }
  if (t == "Cast") {
    const RangedTensor x = R(0);
    const auto* to_a = FindAttr(node, "to");
    if (!to_a) Fail("KeyError to");
    const int32_t to = static_cast<int32_t>(to_a->i());
    Hull h;
    if (IntCast().count(to)) {
      h = {std::trunc(x.hull.first), std::trunc(x.hull.second)};
    } else if (to == TensorProto::BOOL) {
      if (x.hull.first > 0 || x.hull.second < 0) {
        h = {1.0, 1.0};
      } else if (x.hull.first == 0.0 && x.hull.second == 0.0) {
        h = {0.0, 0.0};
      } else {
        h = kBoolHull;
      }
    } else {
      h = x.hull;
    }
    emit(0, x.shape, h);
    return;
  }
  if (CompareOps().count(t)) {
    std::vector<sr::Shape> shapes;
    for (int k = 0; k < node.input_size(); ++k) shapes.push_back(R(k).shape);
    emit(0, sr::Broadcast(shapes), kBoolHull);
    return;
  }
  if ((t == "Add" || t == "Sub" || t == "Mul" || t == "Div") &&
      node.input_size() == 2) {
    const RangedTensor a = R(0), b = R(1);
    bool widen = t == "Div";
    if (widen) {
      for (double v :
           {a.hull.first, a.hull.second, b.hull.first, b.hull.second}) {
        if (std::isfinite(v) && std::floor(v) != v) widen = false;
      }
    }
    emit(0, sr::Broadcast({a.shape, b.shape}),
         ScalarArith(t, a.hull, b.hull, widen));
    return;
  }
  if (t == "Where") {
    const RangedTensor c = R(0), x = R(1), y = R(2);
    emit(0, sr::Broadcast({c.shape, x.shape, y.shape}),
         HullUnion(x.hull, y.hull));
    return;
  }
  if (t == "Max" || t == "Min" || t == "Concat") {
    std::vector<RangedTensor> rs;
    for (int k = 0; k < node.input_size(); ++k) rs.push_back(R(k));
    Hull h = PyAt(rs, 0).hull;
    for (size_t k = 1; k < rs.size(); ++k) h = HullUnion(h, rs[k].hull);
    std::vector<sr::Shape> shapes;
    for (const auto& r : rs) shapes.push_back(r.shape);
    if (t == "Concat") {
      const auto* ax = FindAttr(node, "axis");
      if (!ax) Fail("KeyError axis");
      emit(0, sr::Concat(shapes, ax->i()), h);
    } else {
      emit(0, sr::Broadcast(shapes), h);
    }
    return;
  }

  // ---- layout ops: the value hull is unchanged, only the shape moves
  if (t == "Reshape") {
    const RangedTensor x = R(0);
    const Interval& tv = static_in(1);
    emit(0,
         sr::Reshape(x.shape, tv.lo->AsDouble(), tv.hi->AsDouble(),
                     AttrInt(node, "allowzero", 0) != 0),
         x.hull);
    return;
  }
  if (t == "Flatten") {
    const RangedTensor x = R(0);
    emit(0, sr::Flatten(x.shape, AttrInt(node, "axis", 1)), x.hull);
    return;
  }
  if (t == "Transpose") {
    const RangedTensor x = R(0);
    emit(0, sr::Transpose(x.shape, AttrInts(node, "perm")), x.hull);
    return;
  }
  if (t == "Squeeze") {
    const RangedTensor x = R(0);
    emit(0, sr::Squeeze(x.shape, axes_of(1)), x.hull);
    return;
  }
  if (t == "Unsqueeze") {
    const RangedTensor x = R(0);
    const auto axes = axes_of(1);
    if (!axes) Fail(t);
    emit(0, sr::Unsqueeze(x.shape, *axes), x.hull);
    return;
  }
  if (t == "Expand" || t == "Tile") {
    const RangedTensor x = R(0);
    const Interval& v = static_in(1);
    const sr::Shape target =
        sr::DimsFromVector(v.lo->AsDouble(), v.hi->AsDouble());
    emit(
        0,
        t == "Expand" ? sr::Expand(x.shape, target) : sr::Tile(x.shape, target),
        x.hull);
    return;
  }
  if (t == "Slice") {
    const RangedTensor x = R(0);
    std::vector<std::optional<std::vector<int64_t>>> vals;
    for (int k = 1; k <= 4; ++k) {
      if (has_input(k)) {
        auto got = PointInts(static_in(k));
        if (!got) Fail(t);
        vals.push_back(got);
      } else {
        vals.emplace_back(std::nullopt);
      }
    }
    if (!vals[0] || !vals[1]) Fail(t);
    emit(0, sr::Slice(x.shape, *vals[0], *vals[1], vals[2], vals[3]), x.hull);
    return;
  }
  if (t == "Pad") {
    const RangedTensor x = R(0);
    if (has_input(3)) Fail(t);  // explicit axes
    const auto pads = PointInts(static_in(1));
    if (!pads) Fail(t);
    const int64_t rank = static_cast<int64_t>(x.shape.size());
    sr::Shape shape;
    for (int64_t i = 0; i < rank; ++i) {
      shape.push_back(x.shape[i] +
                      sr::Exact(PyAt(*pads, i) + PyAt(*pads, i + rank)));
    }
    Hull h = x.hull;
    if (AttrStr(node, "mode", "constant") == "constant") {
      Hull cv = {0.0, 0.0};
      if (has_input(2)) cv = HullOf(static_in(2));
      h = HullUnion(h, cv);
    }
    emit(0, shape, h);
    return;
  }
  if (t == "Gather") {
    const RangedTensor x = R(0), idx = R(1);
    emit(0, sr::Gather(x.shape, idx.shape, AttrInt(node, "axis", 0)), x.hull);
    return;
  }
  if (t == "GatherND") {
    const RangedTensor x = R(0), idx = R(1);
    emit(0, sr::GatherNd(x.shape, idx.shape, AttrInt(node, "batch_dims", 0)),
         x.hull);
    return;
  }

  // ---- reductions: a ranged reduced dim becomes a ranged element count
  if (t == "ReduceSum" || t == "ReduceMean" || t == "ReduceMax" ||
      t == "ReduceMin") {
    const RangedTensor x = R(0);
    const auto axes = axes_of(1);
    const bool keep = AttrInt(node, "keepdims", 1) != 0;
    const sr::Shape shape = sr::Reduce(x.shape, axes, keep);
    const sr::Dim count = sr::ReducedCount(x.shape, axes);
    Hull h;
    if (t == "ReduceSum") {
      h = SumHull(count, x.hull);
    } else if (count.lo >= 1) {
      h = x.hull;
    } else {
      h = kFull;
    }
    emit(0, shape, h);
    return;
  }
  if (t == "MatMul") {
    const RangedTensor a = R(0), b = R(1);
    const auto shape = sr::MatMul(a.shape, b.shape);
    const sr::Dim ka = PyAt(a.shape, -1);
    const sr::Dim kb =
        b.shape.size() > 1 ? PyAt(b.shape, -2) : PyAt(b.shape, 0);
    const auto k = sr::Intersect(ka, kb);
    emit(0, shape, SumHull(k ? *k : ka, HullMul(a.hull, b.hull)));
    return;
  }
  Fail(t);
}

void Engine::ApplyShapeFallback(const onnx::NodeProto& node, int index) {
  std::vector<std::optional<sr::Shape>> in_shapes;
  for (const auto& x : node.input()) {
    if (x.empty()) {
      in_shapes.emplace_back(std::nullopt);
    } else if (InRanged(x)) {
      in_shapes.emplace_back(res_.ranged.at(x).shape);
    } else if (const Interval* iv = Iv(x)) {
      in_shapes.emplace_back(sr::FromInts(iv->lo->shape));
    } else {
      in_shapes.emplace_back(std::nullopt);
    }
  }
  res_.failed.push_back(FailedNode{index, in_shapes});
  for (const auto& o : node.output()) {
    if (o.empty() || Iv(o) || InRanged(o)) continue;
    auto it = opts_.shape_overrides.find(o);
    if (it != opts_.shape_overrides.end())
      SetRanged(o, RangedTensor{it->second, kFull});
  }
  if (!opts_.shape_fallback) return;
  std::vector<std::optional<sr::Shape>> out_shapes;
  try {
    out_shapes = opts_.shape_fallback(node, in_shapes, res_.intervals);
  } catch (const std::exception&) {
    return;  // a rule that cannot say leaves the outputs unknown
  }
  for (int k = 0;
       k < node.output_size() && k < static_cast<int>(out_shapes.size()); ++k) {
    const std::string& o = node.output(k);
    if (!o.empty() && out_shapes[k] && !Iv(o) && !InRanged(o)) {
      SetRanged(o, RangedTensor{*out_shapes[k], kFull});
    }
  }
}

Result Engine::Run() {
  const auto& g = model_.graph();
  try {
    opset_ = DefaultOpset(model_);
  } catch (const std::exception&) {
    opset_ =
        -1;  // every evaluation then fails, as the reference evaluator does
  }
  {
    onnx::ModelProto inferred = model_;
    InferShapesLikePython(&inferred);
    const auto& ig = inferred.graph();
    for (const auto* list : {&ig.input(), &ig.value_info(), &ig.output()}) {
      for (const auto& vi : *list) {
        if (vi.type().has_tensor_type() &&
            vi.type().tensor_type().elem_type()) {
          elem_types_[vi.name()] = vi.type().tensor_type().elem_type();
        }
      }
    }
    for (const auto& t : g.initializer()) elem_types_[t.name()] = t.data_type();
  }
  auto annotated = GetRanges(model_);
  for (const auto& [k, v] : opts_.input_ranges) annotated[k] = v;
  for (const auto& t : g.initializer()) {
    if (t.data_type() == TensorProto::STRING) continue;
    Set(t.name(), Interval::Point(ArrayFromTensor(t)));
  }
  {
    onnx::ModelProto sm = opts_.input_shapes.empty()
                              ? model_
                              : DeclareInputDims(model_, opts_.input_shapes);
    InferShapesLikePython(&sm);
    const auto& ig = sm.graph();
    for (const auto* list : {&ig.input(), &ig.value_info(), &ig.output()}) {
      for (const auto& vi : *list) {
        if (!(vi.type().has_tensor_type() &&
              vi.type().tensor_type().has_shape()))
          continue;
        std::vector<int64_t> dims;
        bool ok = true;
        for (const auto& d : vi.type().tensor_type().shape().dim()) {
          if (d.has_dim_value() && d.dim_value() > 0) {
            dims.push_back(d.dim_value());
          } else {
            ok = false;
          }
        }
        if (ok) shapes_[vi.name()] = dims;  // later entries win, as the dict
      }
    }
  }
  for (const auto& vi : g.input()) {
    if (Iv(vi.name())) continue;
    std::optional<std::vector<int64_t>> shape;
    if (auto it = shapes_.find(vi.name()); it != shapes_.end())
      shape = it->second;
    const std::vector<DimSpec>* spec = nullptr;
    if (auto it = opts_.input_shapes.find(vi.name());
        it != opts_.input_shapes.end()) {
      spec = &it->second;
    }
    std::optional<sr::Shape> in_dims;
    if (spec) {
      sr::Shape s;
      for (const auto& d : *spec) {
        if (d.unbounded) {
          s.emplace_back(0, std::nullopt);
        } else if (d.exact) {
          s.push_back(sr::Exact(d.lo));
        } else {
          s.push_back(sr::Rng(d.lo, d.hi));
        }
      }
      in_dims = s;
    } else if (vi.type().has_tensor_type() &&
               vi.type().tensor_type().has_shape()) {
      sr::Shape s;
      for (const auto& d : vi.type().tensor_type().shape().dim()) {
        if (d.has_dim_value() && d.dim_value() > 0) {
          s.push_back(sr::Exact(d.dim_value()));
        } else {
          std::optional<std::string> sym;
          if (d.has_dim_param() && !d.dim_param().empty()) sym = d.dim_param();
          s.emplace_back(0, std::nullopt, sym);
        }
      }
      in_dims = s;
    }
    std::pair<Array, Array> range = {Array::Double({}, {-kInf}),
                                     Array::Double({}, {kInf})};
    if (auto it = annotated.find(vi.name()); it != annotated.end())
      range = it->second;
    if (in_dims && !sr::IsStatic(*in_dims)) {
      SetRanged(vi.name(), RangedTensor{*in_dims,
                                        {NpMin(range.first.AsDouble()),
                                         NpMax(range.second.AsDouble())}});
      continue;
    }
    if (in_dims && spec) shape = sr::StaticDims(*in_dims);
    if (!shape) continue;
    Set(vi.name(), Interval::Of(BroadcastTo(range.first, *shape),
                                BroadcastTo(range.second, *shape)));
  }

  for (int ni = 0; ni < g.node_size(); ++ni) {
    const auto& node = g.node(ni);
    std::vector<std::optional<Interval>> ins;
    for (const auto& x : node.input()) {
      const Interval* iv = x.empty() ? nullptr : Iv(x);
      ins.push_back(iv ? std::optional<Interval>(*iv) : std::nullopt);
    }
    std::vector<std::string> outs;
    for (const auto& o : node.output()) {
      if (!o.empty()) outs.push_back(o);
    }
    bool in_ranged = false, mark = false, skip = false;
    for (const auto& x : node.input()) {
      if (x.empty()) continue;
      if (InRanged(x)) in_ranged = true;
      if (derived_.count(x) || InRanged(x)) mark = true;
      if (!Iv(x) && !InRanged(x)) skip = true;
    }
    if (mark) derived_.insert(outs.begin(), outs.end());
    if (skip) continue;  // an operand has no known interval/shape
    const std::string& t = node.op_type();
    try {
      if (!(node.domain().empty() || node.domain() == "ai.onnx")) Fail(t);
      if (in_ranged) {
        RangedNode(node, ins);
        continue;
      }
      std::vector<Array> present;
      bool all_point = true, has_empty = false;
      for (const auto& i : ins) {
        if (i) {
          present.push_back(*i->lo);
          if (!i->IsPoint()) all_point = false;
        }
      }
      for (const auto& x : node.input()) has_empty |= x.empty();
      if ((!present.empty() && all_point && !has_empty) ||
          node.input_size() == 0) {
        auto r = Run1(node, present);
        for (size_t k = 0; k < outs.size() && k < r.size(); ++k) {
          Set(outs[k], Interval::Point(std::move(r[k])));
        }
        continue;
      }
      if (WantsRanged(node, ins)) {
        RangedNode(node, ins);
        derived_.insert(outs.begin(), outs.end());
        continue;
      }
      StaticNode(node, ins, outs);
    } catch (const std::exception& e) {
      // unbounded operand, unsupported op, or an evaluator limitation: stay
      // sound
      if (!dynamic_cast<const UnboundedError*>(&e) &&
          std::find(res_.unsupported.begin(), res_.unsupported.end(), t) ==
              res_.unsupported.end()) {
        res_.unsupported.push_back(t);
      }
      for (const auto& o : outs) {
        auto it = shapes_.find(o);
        if (it != shapes_.end()) {
          Set(o, Interval::Of(Array::Full(it->second, -kInf),
                              Array::Full(it->second, kInf)));
        }
      }
      bool unknown = false;
      for (const auto& o : outs) unknown |= !Iv(o) && !InRanged(o);
      if (unknown) ApplyShapeFallback(node, ni);
    }
  }
  return std::move(res_);
}

}  // namespace

const Interval* Result::Find(const std::string& name) const {
  auto it = intervals.find(name);
  return it == intervals.end() ? nullptr : &it->second;
}

std::pair<double, double> Result::HullOf(const std::string& name) const {
  auto r = ranged.find(name);
  if (r != ranged.end()) return r->second.hull;
  const Interval* iv = Find(name);
  if (!iv) throw std::out_of_range("no interval for " + name);
  return {NpMin(iv->lo->AsDouble()), NpMax(iv->hi->AsDouble())};
}

Result Propagate(const onnx::ModelProto& model, const Options& options) {
  return Engine(model, options).Run();
}

// ===========================================================================
// quantization_bounds
// ===========================================================================

std::vector<LayerQuantBound> QuantizationBounds(const onnx::ModelProto& model,
                                                const Result& result,
                                                int weight_bits, int act_bits) {
  std::unordered_map<std::string, const TensorProto*> consts;
  for (const auto& t : model.graph().initializer()) consts[t.name()] = &t;
  const double qw = std::ldexp(1.0, weight_bits - 1) - 1;
  const double qa = std::ldexp(1.0, act_bits) - 1;
  std::vector<LayerQuantBound> out;
  for (int k = 0; k < model.graph().node_size(); ++k) {
    const auto& node = model.graph().node(k);
    const std::string& t = node.op_type();
    if ((t != "Conv" && t != "MatMul" && t != "Gemm") || node.input_size() < 2)
      continue;
    const std::string& x = node.input(0);
    const std::string& wname = node.input(1);
    auto cit = consts.find(wname);
    if (cit == consts.end() || !result.Find(x) || node.output_size() < 1 ||
        !result.Find(node.output(0))) {
      continue;
    }
    const Interval& xi = *result.Find(x);
    if (!Finite(xi)) continue;
    const Array w = ArrayFromTensor(*cit->second);
    const auto wv = w.AsDouble();
    // the weights as (out_channels, K); `contiguous` says whether numpy's row
    // sums run pairwise (a C-contiguous row) or sequentially (a transposed
    // view, summed column by column)
    int64_t rows = 0, K = 0;
    std::vector<double> W;
    bool contiguous = true;
    if (t == "Conv") {
      if (w.shape.empty()) Fail("conv weight rank");
      rows = w.shape[0];
      K = rows == 0 ? 0 : w.size() / rows;
      W = wv;
    } else if (t == "MatMul") {
      if (w.shape.size() != 2) continue;
      rows = w.shape[1];
      K = w.shape[0];
      W.resize(wv.size());
      for (int64_t i = 0; i < K; ++i) {
        for (int64_t j = 0; j < rows; ++j) W[j * K + i] = wv[i * rows + j];
      }
      contiguous = false;
    } else {
      if (w.shape.size() != 2) Fail("gemm weight rank");
      if (AttrInt(node, "transB", 0)) {
        rows = w.shape[0];
        K = w.shape[1];
        W = wv;
      } else {
        rows = w.shape[1];
        K = w.shape[0];
        W.resize(wv.size());
        for (int64_t i = 0; i < K; ++i) {
          for (int64_t j = 0; j < rows; ++j) W[j * K + i] = wv[i * rows + j];
        }
        contiguous = false;
      }
    }
    auto row_sum = [&](const std::vector<double>& m, int64_t r) {
      if (contiguous) return PairwiseSum(m.data() + r * K, K, 1);
      double s = m[r * K];
      for (int64_t q = 1; q < K; ++q) s = s + m[r * K + q];
      return s;
    };
    const double lo = PyMin2(NpMin(xi.lo->AsDouble()), 0.0);
    const double hi = PyMax2(NpMax(xi.hi->AsDouble()), 0.0);
    const double scale_x = hi > lo ? (hi - lo) / qa : 1.0;
    const double zpf = std::nearbyint(-lo / scale_x);  // round half to even
    if (!std::isfinite(zpf)) Fail("zero point");
    const int64_t zp = static_cast<int64_t>(zpf);
    const int64_t xq_max = std::max<int64_t>(zp, static_cast<int64_t>(qa) - zp);
    std::vector<double> absW(W.size());
    for (size_t q = 0; q < W.size(); ++q) absW[q] = std::fabs(W[q]);
    std::vector<double> s_w(rows), wq(W.size());
    for (int64_t r = 0; r < rows; ++r) {
      if (K == 0) Fail("zero-size reduction");
      double m = absW[r * K];
      for (int64_t q = 1; q < K; ++q) m = NanMax(m, absW[r * K + q]);
      s_w[r] = NanMax(m, 1e-30) / qw;
      for (int64_t q = 0; q < K; ++q) {
        wq[r * K + q] = std::fabs(std::nearbyint(W[r * K + q] / s_w[r]));
      }
    }
    double accf = -kInf;
    std::vector<double> err(rows);
    const double eps_x = scale_x / 2.0;
    const double max_x = PyMax2(std::fabs(lo), std::fabs(hi));
    for (int64_t r = 0; r < rows; ++r) {
      accf = NanMax(accf, row_sum(wq, r));
      const double eps_w = s_w[r] / 2.0;
      err[r] = eps_x * row_sum(absW, r) +
               eps_w * static_cast<double>(K) * max_x +
               static_cast<double>(K) * eps_x * eps_w;
    }
    if (rows == 0) Fail("zero-size reduction");
    accf = accf * static_cast<double>(xq_max);
    if (!std::isfinite(accf)) Fail("cannot convert float to integer");
    const int64_t acc = accf >= 9.2233720368547758e18
                            ? std::numeric_limits<int64_t>::max()
                            : static_cast<int64_t>(accf);
    const Interval& oi = *result.Find(node.output(0));
    const double width =
        Finite(oi) ? NpMax(oi.hi->AsDouble()) - NpMin(oi.lo->AsDouble()) : kInf;
    LayerQuantBound b;
    b.node = node.name().empty() ? t + "_" + std::to_string(k) : node.name();
    b.op_type = t;
    b.reduction_depth = K;
    b.act_range = {lo, hi};
    b.act_scale = scale_x;
    b.act_zero_point = zp;
    b.acc_bound = acc;
    b.acc_bound_full_range =
        K * static_cast<int64_t>(qw) * static_cast<int64_t>(qa);
    b.int32_safe = acc <= 2147483647;
    b.fp32_cast_exact = acc <= (int64_t(1) << 24);
    b.max_abs_error = NpMax(err);
    b.output_width = width;
    out.push_back(b);
  }
  return out;
}

}  // namespace interval

// ===========================================================================
// Registry passes
// ===========================================================================
namespace {

using interval::Array;
using interval::Interval;

json::Value DimJson(const sr::Dim& d) {
  std::vector<json::Value> v = {
      json::Value::Int(d.lo),
      d.hi ? json::Value::Int(*d.hi) : json::Value::Null(),
      d.sym ? json::Value::String(*d.sym) : json::Value::Null()};
  return json::Value::Array(std::move(v));
}

json::Value ShapeJson(const std::optional<sr::Shape>& s) {
  if (!s) return json::Value::Null();
  std::vector<json::Value> v;
  for (const auto& d : *s) v.push_back(DimJson(d));
  return json::Value::Array(std::move(v));
}

sr::Shape ShapeFromJson(const json::Value& v) {
  sr::Shape s;
  for (const auto& d : v.AsArray("shape")) {
    const auto& a = d.AsArray("dim");
    if (a.size() < 2) throw std::invalid_argument("a dim is [lo, hi(, sym)]");
    std::optional<int64_t> hi;
    if (!a[1].is_null()) hi = a[1].AsInt("dim hi");
    std::optional<std::string> sym;
    if (a.size() > 2 && !a[2].is_null()) sym = a[2].AsString("dim sym");
    s.emplace_back(a[0].AsInt("dim lo"), hi, sym);
  }
  return s;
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
        if (a.size() != 2)
          throw std::invalid_argument("a dim range is [lo, hi]");
        s.lo = a[0].AsInt("dim lo");
        if (!a[1].is_null()) s.hi = a[1].AsInt("dim hi");
      }
      specs.push_back(s);
    }
    out[name] = std::move(specs);
  }
  return out;
}

interval::Options OptionsFromArgs(const PassArgs& a) {
  interval::Options o;
  for (const auto& [name, r] : a.GetRangeMapF64("input_ranges")) {
    o.input_ranges[name] = {Array::Double({}, {r.first}),
                            Array::Double({}, {r.second})};
  }
  o.input_shapes = InputShapesFromJson(a.GetString("input_shapes"));
  const std::string ov = a.GetString("shape_overrides");
  if (!ov.empty()) {
    const json::Value parsed = json::Parse(ov);
    for (const auto& [name, s] : parsed.AsObject("shape_overrides")) {
      o.shape_overrides[name] = ShapeFromJson(s);
    }
  }
  return o;
}

// The result as an "intervals" model: a point interval is `pt:<name>` in its
// own dtype (omitted, and listed in info.init_points, when it is still the
// model's initializer of that name), any other `lo:<name>` / `hi:<name>`;
// the hull of a ranged tensor is `ranged:<name>` ([lo, hi], DOUBLE).
PassResult PackResult(const onnx::ModelProto& model, const interval::Result& r,
                      bool skip_initializers) {
  std::unordered_map<std::string, const TensorProto*> inits;
  for (const auto& t : model.graph().initializer()) inits[t.name()] = &t;
  onnx::ModelProto out;
  out.set_ir_version(model.ir_version());
  *out.mutable_opset_import() = model.opset_import();
  auto* g = out.mutable_graph();
  g->set_name("intervals");
  std::vector<json::Value> order, init_points, ranged, failed, unsupported;
  for (const auto& name : r.order) {
    const Interval& iv = r.intervals.at(name);
    order.push_back(json::Value::String(name));
    if (iv.lo.get() == iv.hi.get()) {
      auto it = inits.find(name);
      if (skip_initializers && it != inits.end() &&
          it->second->data_type() == iv.lo->dtype) {
        // still the initializer's own value (nothing reassigned it)?
        const Array a = interval::ArrayFromTensor(*it->second);
        if (a.shape == iv.lo->shape && a.f.size() == iv.lo->f.size() &&
            a.i == iv.lo->i &&
            std::memcmp(a.f.data(), iv.lo->f.data(),
                        a.f.size() * sizeof(double)) == 0) {
          init_points.push_back(json::Value::String(name));
          continue;
        }
      }
      *g->add_initializer() = interval::TensorFromArray(*iv.lo, "pt:" + name);
    } else {
      *g->add_initializer() = interval::TensorFromArray(*iv.lo, "lo:" + name);
      *g->add_initializer() = interval::TensorFromArray(*iv.hi, "hi:" + name);
    }
  }
  for (const auto& name : r.ranged_order) {
    const auto& rt = r.ranged.at(name);
    *g->add_initializer() = interval::TensorFromArray(
        Array::Double({2}, {rt.hull.first, rt.hull.second}), "ranged:" + name);
    ranged.push_back(
        json::Value::Array({json::Value::String(name), ShapeJson(rt.shape)}));
  }
  for (const auto& f : r.failed) {
    std::vector<json::Value> shapes;
    for (const auto& s : f.input_shapes) shapes.push_back(ShapeJson(s));
    failed.push_back(
        json::Value::Array({json::Value::Int(f.node_index),
                            json::Value::Array(std::move(shapes))}));
  }
  for (const auto& u : r.unsupported)
    unsupported.push_back(json::Value::String(u));
  PassResult res;
  res.model = std::move(out);
  res.info = json::Value::Object({
      {"order", json::Value::Array(std::move(order))},
      {"init_points", json::Value::Array(std::move(init_points))},
      {"ranged", json::Value::Array(std::move(ranged))},
      {"failed", json::Value::Array(std::move(failed))},
      {"unsupported", json::Value::Array(std::move(unsupported))},
  });
  return res;
}

// Read an "intervals" model (as PackResult writes it; init points come from
// the model's initializers) back into a Result.
interval::Result ReadIntervals(const onnx::ModelProto& intervals,
                               const onnx::ModelProto& model,
                               const std::vector<std::string>& init_points) {
  interval::Result r;
  std::unordered_map<std::string, const TensorProto*> lo, hi;
  auto add = [&](const std::string& name, Interval iv) {
    if (!r.intervals.count(name)) r.order.push_back(name);
    r.intervals[name] = std::move(iv);
  };
  for (const auto& t : intervals.graph().initializer()) {
    const std::string& n = t.name();
    if (n.rfind("pt:", 0) == 0) {
      add(n.substr(3), Interval::Point(interval::ArrayFromTensor(t)));
    } else if (n.rfind("lo:", 0) == 0) {
      lo[n.substr(3)] = &t;
    } else if (n.rfind("hi:", 0) == 0) {
      hi[n.substr(3)] = &t;
    } else if (n.rfind("ranged:", 0) == 0) {
      // only the hull is carried here; shapes are not needed by the readers
      const Array a = interval::ArrayFromTensor(t);
      if (a.size() != 2)
        throw std::invalid_argument("intervals: " + n + " must hold [lo, hi]");
      r.ranged[n.substr(7)] = interval::RangedTensor{{}, {a.at(0), a.at(1)}};
      r.ranged_order.push_back(n.substr(7));
    } else {
      throw std::invalid_argument("intervals: unexpected initializer " + n);
    }
  }
  for (const auto& [name, lp] : lo) {
    auto it = hi.find(name);
    if (it == hi.end())
      throw std::invalid_argument("intervals: lo:" + name + " without hi:");
    add(name, Interval::Of(interval::ArrayFromTensor(*lp),
                           interval::ArrayFromTensor(*it->second)));
  }
  for (const auto& [name, hp] : hi) {
    (void)hp;
    if (!lo.count(name))
      throw std::invalid_argument("intervals: hi:" + name + " without lo:");
  }
  if (!init_points.empty()) {
    std::unordered_map<std::string, const TensorProto*> inits;
    for (const auto& t : model.graph().initializer()) inits[t.name()] = &t;
    for (const auto& name : init_points) {
      auto it = inits.find(name);
      if (it == inits.end()) {
        throw std::invalid_argument("intervals: point " + name +
                                    " is not an initializer");
      }
      add(name, Interval::Point(interval::ArrayFromTensor(*it->second)));
    }
  }
  return r;
}

json::Value Num(double v) {
  // JSON has no inf/nan: those travel as strings
  if (std::isfinite(v)) return json::Value::Double(v);
  return json::Value::String(std::isnan(v) ? "nan" : (v > 0 ? "inf" : "-inf"));
}

std::vector<PassOptionSpec> PropagateOptions() {
  return {
      Opt("input_ranges", PassOptionType::kRangeMap, "{}",
          "{input: [lo, hi]} scalar boxes, merged over the model's "
          "onnxsim.range.* annotations (which may hold per-element arrays)"),
      OptString("input_shapes", "",
                "JSON {input: [dim, ...]} overriding input shapes; a dim is an "
                "int, [lo, hi] (hi null = unbounded) or null"),
      OptString("shape_overrides", "",
                "JSON {tensor: [[lo, hi, sym], ...]}: ranged shapes given to "
                "outputs of failed nodes that stay unknown (how a shape "
                "fallback is replayed)"),
  };
}

}  // namespace

void RegisterIntervalPasses() {
  {
    PassInfo p;
    p.name = "interval_propagate";
    p.category = "analysis";
    p.description =
        "Interval bound propagation: for every tensor an elementwise [lo, hi] "
        "enclosing every value it can take for inputs inside the given box "
        "(input_ranges over the model's onnxsim.range.* annotations), in "
        "float64 with a small relative widening; tensors with data-dependent "
        "(ranged) shapes get a ranged shape and a scalar hull. Returns the "
        "intervals as a model of initializers: pt:<name> (a constant, in its "
        "dtype), lo:<name>/hi:<name> (DOUBLE), ranged:<name> ([lo, hi]). "
        "info: {order, init_points (constants that are the model's own "
        "initializers, not repeated), ranged: [[name, [[lo, hi, sym], ...]]], "
        "failed: [[node_index, input shapes]], unsupported}. Port of "
        "onnxsim/interval.py propagate.";
    p.options = PropagateOptions();
    p.options.push_back(OptBool("skip_initializers", true,
                                "list unchanged initializer constants in "
                                "info.init_points instead of repeating them"));
    p.run = [](const PassArgs& a) {
      const auto opts = OptionsFromArgs(a);
      const auto r = interval::Propagate(a.model(0), opts);
      return PackResult(a.model(0), r, a.GetBool("skip_initializers"));
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "interval_quant_bounds";
    p.category = "analysis";
    p.description =
        "Per-layer int-quantization bounds from interval analysis "
        "(MatMul/Gemm/Conv with constant weights): worst-case int32 "
        "accumulator from the reachable activation range, int32 / float32-"
        "cast safety, certified rounding error and the implied activation "
        "scale / zero point. Takes the model and its intervals (as "
        "interval_propagate returns them; init_points lists constants taken "
        "from the model). info: {layers: [{node, op_type, reduction_depth, "
        "act_range, act_scale, act_zero_point, acc_bound, "
        "acc_bound_full_range, int32_safe, fp32_cast_exact, max_abs_error, "
        "output_width}]} (non-finite numbers as strings). Port of "
        "onnxsim/interval.py quantization_bounds.";
    p.model_inputs = {"model", "intervals"};
    p.returns_model = false;
    p.options = {
        OptInt("weight_bits", 8, "symmetric per-output-channel weight bits"),
        OptInt("act_bits", 8, "asymmetric activation bits"),
        Opt("init_points", PassOptionType::kStringList, "[]",
            "intervals that are the model's own initializers"),
    };
    p.run = [](const PassArgs& a) {
      const auto r =
          ReadIntervals(a.model(1), a.model(0), a.GetStringList("init_points"));
      const auto bounds = interval::QuantizationBounds(
          a.model(0), r, static_cast<int>(a.GetInt("weight_bits")),
          static_cast<int>(a.GetInt("act_bits")));
      std::vector<json::Value> layers;
      for (const auto& b : bounds) {
        layers.push_back(json::Value::Object({
            {"node", json::Value::String(b.node)},
            {"op_type", json::Value::String(b.op_type)},
            {"reduction_depth", json::Value::Int(b.reduction_depth)},
            {"act_range", json::Value::Array({Num(b.act_range.first),
                                              Num(b.act_range.second)})},
            {"act_scale", Num(b.act_scale)},
            {"act_zero_point", json::Value::Int(b.act_zero_point)},
            {"acc_bound", json::Value::Int(b.acc_bound)},
            {"acc_bound_full_range", json::Value::Int(b.acc_bound_full_range)},
            {"int32_safe", json::Value::Bool(b.int32_safe)},
            {"fp32_cast_exact", json::Value::Bool(b.fp32_cast_exact)},
            {"max_abs_error", Num(b.max_abs_error)},
            {"output_width", Num(b.output_width)},
        }));
      }
      PassResult res;
      res.info = json::Value::Object(
          {{"layers", json::Value::Array(std::move(layers))}});
      return res;
    };
    RegisterPass(std::move(p));
  }
}

}  // namespace onnxsim
