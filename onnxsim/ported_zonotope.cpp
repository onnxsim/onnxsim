// SPDX-License-Identifier: Apache-2.0
//
// C++ port of onnxsim/zonotope.py and of the graph-building half of
// onnxsim/backward_diff.py; see ported_zonotope.h. The Python modules now
// delegate to the passes registered here.
//
// Floating-point contraction is disabled: the Python numpy code multiplies
// and adds in separate, rounded steps, and an FMA would round differently.

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include "ported_zonotope.h"

#include <onnx/shape_inference/implementation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "json_lite.h"
#include "pass_registry.h"

namespace onnxsim {

namespace {

using onnx::AttributeProto;
using onnx::ModelProto;
using onnx::NodeProto;
using onnx::TensorProto;
using zonotope::Array;

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// zonotope.py `_Failed`: a rule could not be applied (the caller boxes the
// node by intervals).
struct Failed : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// numpy_helper.to_array for an initializer. interval::ArrayFromTensor has no
// INT4/UINT4 (weight-only int4 models carry them into DequantizeLinear), so
// those are unpacked here -- two per byte, low nibble first -- into an
// INT8/UINT8 Array holding the same values; everything else is delegated.
Array TensorToArray(const TensorProto& t) {
  if (t.data_type() != TensorProto::INT4 &&
      t.data_type() != TensorProto::UINT4) {
    return interval::ArrayFromTensor(t);
  }
  const bool sgn = t.data_type() == TensorProto::INT4;
  Array a;
  a.dtype = sgn ? TensorProto::INT8 : TensorProto::UINT8;
  a.shape.assign(t.dims().begin(), t.dims().end());
  int64_t n = 1;
  for (int64_t d : a.shape) n *= d;
  std::vector<uint8_t> bytes;
  if (t.has_raw_data()) {
    bytes.assign(t.raw_data().begin(), t.raw_data().end());
  } else {
    for (int32_t x : t.int32_data()) bytes.push_back(uint8_t(x & 0xFF));
  }
  if (int64_t(bytes.size()) != (n + 1) / 2) {
    throw std::invalid_argument(
        "tensor " + t.name() + ": expected " + std::to_string((n + 1) / 2) +
        " packed int4 bytes, got " + std::to_string(bytes.size()));
  }
  a.i.reserve(n);
  for (int64_t k = 0; k < n; ++k) {
    int v = (bytes[k / 2] >> (4 * (k % 2))) & 0xF;
    if (sgn && v >= 8) v -= 16;
    a.i.push_back(v);
  }
  return a;
}

// The reference DequantizeLinear on constant operands, after the Python
// callers' promotion of float operands to float64 (interval::EvalNode has no
// DequantizeLinear). x is an integer Array; dx = float32(x) - zero_point (in
// float32, or float64 for a 32/64-bit zero point, as numpy promotes), times
// the (float64) scale, broadcast per tensor, per axis or per block as
// onnx.reference's reshape_input. Returns nullopt for what it does not cover
// (float8/float4 x, a float16/bfloat16 output_dtype); the caller then defers
// to interval::EvalNode.
std::optional<Array> DequantizeConst(const NodeProto& node,
                                     const std::vector<Array>& in) {
  if (in.size() < 2 || in[0].is_float()) return std::nullopt;
  int64_t axis = 1, block = 0, out_dtype = 0;
  for (const auto& a : node.attribute()) {
    if (a.name() == "axis") axis = a.i();
    if (a.name() == "block_size") block = a.i();
    if (a.name() == "output_dtype") out_dtype = a.i();
  }
  if (out_dtype != 0 && out_dtype != TensorProto::FLOAT &&
      out_dtype != TensorProto::DOUBLE) {
    return std::nullopt;
  }
  const Array& x = in[0];
  const Array& scale = in[1];
  const Array* zp = in.size() > 2 ? &in[2] : nullptr;
  if (zp != nullptr && !zp->is_float() && zp->dtype != x.dtype) {
    throw std::invalid_argument("Type mismatch " + std::to_string(x.dtype) +
                                " != " + std::to_string(zp->dtype) +
                                " in DequantizeLinear.");
  }
  const int64_t nd = static_cast<int64_t>(x.shape.size());
  const int64_t ax = axis < 0 ? axis + nd : axis;
  std::vector<int64_t> xs(nd, 1);
  for (int64_t d = nd - 2; d >= 0; --d) xs[d] = xs[d + 1] * x.shape[d + 1];
  // index of x's element k in a scale-shaped operand v
  auto index = [&](const Array& v, int64_t k) -> int64_t {
    if (v.shape.empty() || v.size() == 1) return 0;
    if (ax < 0 || ax >= nd) {
      throw std::out_of_range("axis is out of boundary, axis=" +
                              std::to_string(axis));
    }
    const int64_t c = (k / xs[ax]) % x.shape[ax];
    if (block == 0) return c;
    int64_t j = 0, stride = 1;
    for (int64_t d = nd - 1; d >= 0; --d) {
      const int64_t cd = d == ax ? c / block : (k / xs[d]) % x.shape[d];
      j += cd * stride;
      stride *= v.shape[d];
    }
    return j;
  };
  auto check = [&](const Array& v) {
    if (v.shape.empty() || v.size() == 1) return;
    if (block < 0) throw std::invalid_argument("block_size must be positive");
    if (block == 0) {
      if (v.shape.size() != 1 || ax < 0 || ax >= nd ||
          (v.shape[0] != x.shape[ax])) {
        throw std::invalid_argument(
            "DequantizeLinear: scale/zero point does not broadcast");
      }
      return;
    }
    bool ok = static_cast<int64_t>(v.shape.size()) == nd && ax >= 0 && ax < nd;
    for (int64_t d = 0; ok && d < nd; ++d) {
      ok = d == ax ? v.shape[d] * block >= x.shape[d] &&
                         (v.shape[d] - 1) * block < x.shape[d]
                   : v.shape[d] == x.shape[d];
    }
    if (!ok) {
      throw std::invalid_argument(
          "Invalid shapes for Blocked Quantization. Input 2 shape should "
          "identical to Input 1 shape, except for one dimension, in which "
          "blocking is performed");
    }
  };
  check(scale);
  if (zp != nullptr) check(*zp);
  const bool wide_zp =
      zp != nullptr && !zp->is_float() &&
      (zp->dtype == TensorProto::INT32 || zp->dtype == TensorProto::UINT32 ||
       zp->dtype == TensorProto::INT64 || zp->dtype == TensorProto::UINT64);
  Array y;
  y.dtype = out_dtype == TensorProto::FLOAT ? TensorProto::FLOAT
                                            : TensorProto::DOUBLE;
  y.shape = x.shape;
  const int64_t n = x.size();
  y.f.reserve(n);
  for (int64_t k = 0; k < n; ++k) {
    double dx = static_cast<float>(x.i[k]);
    if (zp != nullptr) {
      const double z = zp->at(index(*zp, k));
      dx = wide_zp ? dx - z : static_cast<float>(dx - z);
    }
    double v = dx * scale.at(index(scale, k));
    if (y.dtype == TensorProto::FLOAT) v = static_cast<float>(v);
    y.f.push_back(v);
  }
  return y;
}

int64_t Prod(const std::vector<int64_t>& s) {
  int64_t p = 1;
  for (int64_t d : s) p *= d;
  return p;
}

std::vector<int64_t> Strides(const std::vector<int64_t>& s) {
  std::vector<int64_t> st(s.size(), 1);
  for (int64_t k = static_cast<int64_t>(s.size()) - 2; k >= 0; --k) {
    st[k] = st[k + 1] * s[k + 1];
  }
  return st;
}

// Python repr() of a str.
std::string PyRepr(const std::string& s) {
  const bool has_sq = s.find('\'') != std::string::npos;
  const bool has_dq = s.find('"') != std::string::npos;
  const char q = (has_sq && !has_dq) ? '"' : '\'';
  std::string out(1, q);
  for (char ch : s) {
    if (ch == '\\') {
      out += "\\\\";
    } else if (ch == q) {
      out += '\\';
      out += ch;
    } else if (ch == '\n') {
      out += "\\n";
    } else if (ch == '\t') {
      out += "\\t";
    } else if (ch == '\r') {
      out += "\\r";
    } else {
      out += ch;
    }
  }
  out += q;
  return out;
}

// Python repr() of a tuple of ints: "()", "(3,)", "(2, 3)".
std::string PyTuple(const std::vector<int64_t>& s) {
  std::string out = "(";
  for (size_t k = 0; k < s.size(); ++k) {
    if (k) out += ", ";
    out += std::to_string(s[k]);
  }
  if (s.size() == 1) out += ",";
  return out + ")";
}

// Python repr() of a list of str.
std::string PyStrList(const std::vector<std::string>& v) {
  std::string out = "[";
  for (size_t k = 0; k < v.size(); ++k) {
    if (k) out += ", ";
    out += PyRepr(v[k]);
  }
  return out + "]";
}

std::vector<int64_t> BroadcastShape(const std::vector<int64_t>& a,
                                    const std::vector<int64_t>& b) {
  const size_t n = std::max(a.size(), b.size());
  std::vector<int64_t> out(n);
  for (size_t k = 0; k < n; ++k) {
    const int64_t da = k < n - a.size() ? 1 : a[k - (n - a.size())];
    const int64_t db = k < n - b.size() ? 1 : b[k - (n - b.size())];
    if (da == db || db == 1) {
      out[k] = da;
    } else if (da == 1) {
      out[k] = db;
    } else {
      throw std::invalid_argument(
          "operands could not be broadcast together with shapes " + PyTuple(a) +
          " " + PyTuple(b));
    }
  }
  return out;
}

// For each element of `out` (row-major), the flat index of the element of
// an array of shape `in` broadcast to it.
std::vector<int64_t> BroadcastIdx(const std::vector<int64_t>& in,
                                  const std::vector<int64_t>& out) {
  if (in.size() > out.size()) throw std::invalid_argument("cannot broadcast");
  const size_t off = out.size() - in.size();
  for (size_t k = 0; k < in.size(); ++k) {
    if (in[k] != 1 && in[k] != out[off + k]) {
      throw std::invalid_argument("cannot broadcast " + PyTuple(in) + " to " +
                                  PyTuple(out));
    }
  }
  const int64_t n = Prod(out);
  std::vector<int64_t> idx(n);
  if (in == out) {
    std::iota(idx.begin(), idx.end(), 0);
    return idx;
  }
  const auto ist = Strides(in);
  std::vector<int64_t> step(out.size(), 0);
  for (size_t k = 0; k < in.size(); ++k) {
    step[off + k] = in[k] == 1 ? 0 : ist[k];
  }
  std::vector<int64_t> pos(out.size(), 0);
  int64_t cur = 0;
  for (int64_t e = 0; e < n; ++e) {
    idx[e] = cur;
    for (int64_t d = static_cast<int64_t>(out.size()) - 1; d >= 0; --d) {
      if (++pos[d] < out[d]) {
        cur += step[d];
        break;
      }
      cur -= step[d] * (out[d] - 1);
      pos[d] = 0;
    }
  }
  return idx;
}

std::vector<double> Gather(const std::vector<double>& v,
                           const std::vector<int64_t>& idx) {
  std::vector<double> o(idx.size());
  for (size_t k = 0; k < idx.size(); ++k) o[k] = v[idx[k]];
  return o;
}

double NpMaximum(double a, double b) {
  if (std::isnan(a) || std::isnan(b)) return kNaN;
  return a < b ? b : a;
}

double NpMinimum(double a, double b) {
  if (std::isnan(a) || std::isnan(b)) return kNaN;
  return b < a ? b : a;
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

// np.add.reduce over `axes` of a C-contiguous float64 array, in numpy's
// order: the output starts at 0, a contiguous trailing block of reduced axes
// is added as one pairwise sum, outer reduced axes accumulate sequentially.
// Returns the keepdims-shaped result.
std::vector<double> ReduceSum(const std::vector<double>& x,
                              const std::vector<int64_t>& shape,
                              const std::set<int64_t>& axes,
                              std::vector<int64_t>* out_shape_keep) {
  const int64_t r = static_cast<int64_t>(shape.size());
  std::vector<int64_t> oshape(r);
  for (int64_t k = 0; k < r; ++k) oshape[k] = axes.count(k) ? 1 : shape[k];
  *out_shape_keep = oshape;
  const int64_t on = Prod(oshape);
  std::vector<double> out(on, 0.0);
  int64_t inner = 1;
  int64_t k = r - 1;
  for (; k >= 0 && (axes.count(k) || shape[k] == 1); --k) inner *= shape[k];
  const int64_t outer_end = k + 1;
  std::vector<int64_t> outer_shape(shape.begin(), shape.begin() + outer_end);
  const int64_t outer_n = Prod(outer_shape);
  if (inner == 0 || outer_n == 0) return out;
  const auto ost = Strides(oshape);
  std::vector<int64_t> pos(outer_end, 0);
  for (int64_t e = 0; e < outer_n; ++e) {
    int64_t o = 0;
    for (int64_t d = 0; d < outer_end; ++d) {
      if (!axes.count(d)) o += pos[d] * ost[d];
    }
    const double* p = x.data() + e * inner;
    out[o] = out[o] + (inner > 1 ? PairwiseSum(p, inner, 1) : p[0]);
    for (int64_t d = outer_end - 1; d >= 0; --d) {
      if (++pos[d] < outer_shape[d]) break;
      pos[d] = 0;
    }
  }
  return out;
}

const AttributeProto* FindAttr(const NodeProto& n, const std::string& name) {
  const AttributeProto* found = nullptr;
  for (const auto& a : n.attribute()) {
    if (a.name() == name) found = &a;  // the last one wins, as in a dict
  }
  return found;
}

int64_t AttrInt(const NodeProto& n, const std::string& name, int64_t def) {
  const auto* a = FindAttr(n, name);
  if (a == nullptr) return def;
  if (a->type() == AttributeProto::FLOAT) {
    return static_cast<int64_t>(a->f());
  }
  return a->i();
}

double AttrFloat(const NodeProto& n, const std::string& name, double def) {
  const auto* a = FindAttr(n, name);
  if (a == nullptr) return def;
  if (a->type() == AttributeProto::INT) return static_cast<double>(a->i());
  return static_cast<double>(a->f());
}

std::vector<int64_t> AttrInts(const NodeProto& n, const std::string& name,
                              std::vector<int64_t> def) {
  const auto* a = FindAttr(n, name);
  if (a == nullptr) return def;
  return std::vector<int64_t>(a->ints().begin(), a->ints().end());
}

int64_t DefaultOpset(const ModelProto& m) {
  for (const auto& op : m.opset_import()) {
    if (op.domain().empty() || op.domain() == "ai.onnx") return op.version();
  }
  return 1;
}

// onnx.shape_inference.infer_shapes(m) as the Python package runs it: only
// the standard domains have schemas there, so other domains are hidden.
void InferShapesLikePython(ModelProto* m) {
  static const std::unordered_set<std::string> kKnown = {
      "", "ai.onnx", "ai.onnx.ml", "ai.onnx.preview.training"};
  std::unordered_set<std::string> fn_domains;
  for (const auto& f : m->functions()) fn_domains.insert(f.domain());
  const std::string kMask = "onnxsim.zonotope.masked.";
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

// np.broadcast_to(a, shape).astype(np.float64) (copied)
std::vector<double> BroadcastValues(const Array& a,
                                    const std::vector<int64_t>& shape) {
  return Gather(a.AsDouble(), BroadcastIdx(a.shape, shape));
}

// ---- ranges.get_ranges ----------------------------------------------------

void FlattenJsonBound(const json::Value& v, std::vector<double>* out,
                      std::vector<int64_t>* shape, size_t depth,
                      std::vector<bool>* seen_depth) {
  if (v.is_array()) {
    const auto& items = v.AsArray();
    if (seen_depth->size() <= depth) seen_depth->resize(depth + 1, false);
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
  if (shape->size() > depth) {
    throw std::invalid_argument("ragged range annotation");
  }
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

}  // namespace

// ===========================================================================
// zonotope
// ===========================================================================

namespace zonotope {

Ranges GetRanges(const ModelProto& model) {
  Ranges out;
  const std::string prefix = "onnxsim.range.";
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
    } catch (const std::exception&) {
      throw std::invalid_argument("malformed range annotation " +
                                  PyRepr(p.key()) + ": " + PyRepr(p.value()));
    }
  }
  return out;
}

namespace {

// fnmatch: does name[i:] match pattern[j:]?
bool FnMatchAt(const std::string& s, size_t i, const std::string& p, size_t j) {
  while (j < p.size()) {
    const char pc = p[j];
    if (pc == '*') {
      while (j < p.size() && p[j] == '*') ++j;
      if (j == p.size()) return true;
      for (size_t k = i; k <= s.size(); ++k) {
        if (FnMatchAt(s, k, p, j)) return true;
      }
      return false;
    }
    if (i >= s.size()) return false;
    if (pc == '?') {
      ++i;
      ++j;
      continue;
    }
    if (pc == '[') {
      // fnmatch.translate: a set runs to the first ']' after the (possibly
      // negated) first character; without one, '[' is a literal
      size_t k = j + 1;
      if (k < p.size() && p[k] == '!') ++k;
      if (k < p.size() && p[k] == ']') ++k;
      while (k < p.size() && p[k] != ']') ++k;
      if (k >= p.size()) {
        if (s[i] != '[') return false;
        ++i;
        ++j;
        continue;
      }
      std::string stuff = p.substr(j + 1, k - (j + 1));
      const bool negate = !stuff.empty() && stuff[0] == '!';
      if (negate) stuff = stuff.substr(1);
      const unsigned char ch = static_cast<unsigned char>(s[i]);
      bool hit = false;
      for (size_t q = 0; q < stuff.size();) {
        if (q + 2 < stuff.size() && stuff[q + 1] == '-') {
          const auto lo = static_cast<unsigned char>(stuff[q]);
          const auto hi = static_cast<unsigned char>(stuff[q + 2]);
          if (lo <= ch && ch <= hi) hit = true;
          q += 3;
        } else {
          if (ch == static_cast<unsigned char>(stuff[q])) hit = true;
          ++q;
        }
      }
      if (hit == negate) return false;
      ++i;
      j = k + 1;
      continue;
    }
    if (s[i] != pc) return false;
    ++i;
    ++j;
  }
  return i == s.size();
}

}  // namespace

bool FnMatch(const std::string& name, const std::string& pattern) {
  return FnMatchAt(name, 0, pattern, 0);
}

// ---- Zonotope ---------------------------------------------------------------

std::vector<double> Zonotope::Box() const {
  return r ? *r : std::vector<double>(c.size(), 0.0);
}

std::vector<double> Zonotope::Radius() const {
  const int64_t n = size();
  const int64_t k = num_symbols();
  std::vector<double> rad(n, 0.0);
  if (k > 0) {
    if (n == 1) {
      // a size-1 tensor: numpy reduces the k generators as one contiguous
      // run (pairwise)
      std::vector<double> a(k);
      for (int64_t q = 0; q < k; ++q) a[q] = std::fabs(G[q]);
      rad[0] = 0.0 + PairwiseSum(a.data(), k, 1);
    } else {
      for (int64_t q = 0; q < k; ++q) {
        const double* g = G.data() + q * n;
        for (int64_t e = 0; e < n; ++e) rad[e] = rad[e] + std::fabs(g[e]);
      }
    }
  }
  if (r) {
    for (int64_t e = 0; e < n; ++e) rad[e] = rad[e] + (*r)[e];
  }
  return rad;
}

void Zonotope::Bounds(std::vector<double>* lo, std::vector<double>* hi,
                      double rel_slack) const {
  const auto rad = Radius();
  const size_t n = c.size();
  lo->resize(n);
  hi->resize(n);
  for (size_t e = 0; e < n; ++e) {
    const double pad = rel_slack * (std::fabs(c[e]) + rad[e]);
    (*lo)[e] = c[e] - rad[e] - pad;
    (*hi)[e] = c[e] + rad[e] + pad;
  }
}

Zonotope Zonotope::Make(std::vector<int64_t> shape, std::vector<double> c,
                        std::vector<int64_t> ids, std::vector<double> G,
                        std::optional<std::vector<double>> r,
                        const std::vector<int64_t>* r_shape) {
  Zonotope z;
  const int64_t n = Prod(shape);
  if (static_cast<int64_t>(c.size()) != n ||
      static_cast<int64_t>(G.size()) != static_cast<int64_t>(ids.size()) * n) {
    throw std::invalid_argument("zonotope: inconsistent sizes");
  }
  if (r) {
    if (r_shape != nullptr && *r_shape != shape) {
      *r = Gather(*r, BroadcastIdx(*r_shape, shape));
    } else if (static_cast<int64_t>(r->size()) != n) {
      throw std::invalid_argument("zonotope: box radius size");
    }
    bool any_pos = false;
    bool bad = false;
    for (double v : *r) {
      if (v > 0) any_pos = true;
      if (v < 0 || std::isnan(v)) bad = true;
    }
    if (!any_pos) {
      r.reset();  // an all-zero box is no box
    } else if (bad) {
      throw std::invalid_argument("box radius must be non-negative");
    }
  }
  z.shape = std::move(shape);
  z.c = std::move(c);
  z.ids = std::move(ids);
  z.G = std::move(G);
  z.r = std::move(r);
  return z;
}

Zonotope Zonotope::Constant(std::vector<int64_t> shape, std::vector<double> c) {
  return Make(std::move(shape), std::move(c), {}, {});
}

// ---- algebra ----------------------------------------------------------------

Zonotope Add(const Zonotope& a, const Zonotope& b, double sign) {
  const auto shape = BroadcastShape(a.shape, b.shape);
  const auto ia = BroadcastIdx(a.shape, shape);
  const auto ib = BroadcastIdx(b.shape, shape);
  const int64_t n = static_cast<int64_t>(ia.size());
  std::vector<double> c(n);
  for (int64_t e = 0; e < n; ++e) c[e] = a.c[ia[e]] + sign * b.c[ib[e]];
  // np.union1d(a.ids, b.ids), the generators placed on it (zeros elsewhere)
  std::vector<int64_t> ids;
  std::vector<int64_t> ra, rb;  // row of each union id in a / b, or -1
  size_t p = 0, q = 0;
  while (p < a.ids.size() || q < b.ids.size()) {
    int64_t id;
    int64_t xa = -1, xb = -1;
    if (q >= b.ids.size() || (p < a.ids.size() && a.ids[p] < b.ids[q])) {
      id = a.ids[p];
      xa = static_cast<int64_t>(p++);
    } else if (p >= a.ids.size() || b.ids[q] < a.ids[p]) {
      id = b.ids[q];
      xb = static_cast<int64_t>(q++);
    } else {
      id = a.ids[p];
      xa = static_cast<int64_t>(p++);
      xb = static_cast<int64_t>(q++);
    }
    // (np.union1d drops duplicates within one operand too)
    if (!ids.empty() && ids.back() == id) {
      if (xa >= 0) ra.back() = xa;
      if (xb >= 0) rb.back() = xb;
      continue;
    }
    ids.push_back(id);
    ra.push_back(xa);
    rb.push_back(xb);
  }
  const int64_t na = a.size(), nb = b.size();
  std::vector<double> g(ids.size() * n);
  for (size_t k = 0; k < ids.size(); ++k) {
    double* out = g.data() + k * n;
    const double* ga = ra[k] >= 0 ? a.G.data() + ra[k] * na : nullptr;
    const double* gb = rb[k] >= 0 ? b.G.data() + rb[k] * nb : nullptr;
    for (int64_t e = 0; e < n; ++e) {
      const double x = ga ? ga[ia[e]] : 0.0;
      const double y = gb ? gb[ib[e]] : 0.0;
      out[e] = x + sign * y;
    }
  }
  std::optional<std::vector<double>> r;
  if (a.r || b.r) {
    const auto ba = a.Box(), bb = b.Box();
    std::vector<double> rr(n);
    for (int64_t e = 0; e < n; ++e) rr[e] = ba[ia[e]] + bb[ib[e]];
    r = std::move(rr);
  }
  return Zonotope::Make(shape, std::move(c), std::move(ids), std::move(g),
                        std::move(r));
}

Zonotope Scale(const Zonotope& z, const Array& karr) {
  const auto kv = karr.AsDouble();
  const auto shape = BroadcastShape(z.shape, karr.shape);
  const auto iz = BroadcastIdx(z.shape, shape);
  const auto ik = BroadcastIdx(karr.shape, shape);
  const int64_t n = static_cast<int64_t>(iz.size());
  const int64_t zn = z.size();
  std::vector<double> c(n);
  for (int64_t e = 0; e < n; ++e) c[e] = z.c[iz[e]] * kv[ik[e]];
  std::vector<double> g(z.ids.size() * n);
  for (size_t q = 0; q < z.ids.size(); ++q) {
    const double* gz = z.G.data() + q * zn;
    double* out = g.data() + q * n;
    for (int64_t e = 0; e < n; ++e) out[e] = gz[iz[e]] * kv[ik[e]];
  }
  std::optional<std::vector<double>> r;
  if (z.r) {
    std::vector<double> rr(n);
    for (int64_t e = 0; e < n; ++e)
      rr[e] = (*z.r)[iz[e]] * std::fabs(kv[ik[e]]);
    r = std::move(rr);
  }
  return Zonotope::Make(shape, std::move(c), z.ids, std::move(g), std::move(r));
}

namespace {

// `_new_symbols`: fresh diagonal symbols, one per element with radius > 0.
void NewSymbols(Space* space, const std::vector<double>& radius,
                std::vector<int64_t>* ids, std::vector<double>* g) {
  const int64_t n = static_cast<int64_t>(radius.size());
  std::vector<int64_t> idx;
  for (int64_t e = 0; e < n; ++e) {
    if (radius[e] > 0) idx.push_back(e);
  }
  const size_t base = g->size();
  g->resize(base + idx.size() * n, 0.0);
  for (size_t q = 0; q < idx.size(); ++q) {
    ids->push_back(space->next + static_cast<int64_t>(q));
    (*g)[base + q * n + idx[q]] = radius[idx[q]];
  }
  space->next += static_cast<int64_t>(idx.size());
}

// `_with_new`: `ids`' symbols plus an independent per-element error of
// radius `new_radius` (fresh dense symbols, or the box part when `box`).
Zonotope WithNew(const std::vector<int64_t>& ids,
                 const std::vector<int64_t>& shape, std::vector<double> c,
                 std::vector<double> g, const std::vector<double>& new_radius,
                 Space* space, std::optional<std::vector<double>> r, bool box) {
  if (box) {
    std::vector<double> extra = new_radius;
    if (r) {
      for (size_t e = 0; e < extra.size(); ++e) extra[e] = (*r)[e] + extra[e];
    }
    return Zonotope::Make(shape, std::move(c), ids, std::move(g),
                          std::move(extra));
  }
  std::vector<int64_t> all = ids;
  NewSymbols(space, new_radius, &all, &g);
  return Zonotope::Make(shape, std::move(c), std::move(all), std::move(g),
                        std::move(r));
}

// G * lam (per row), lam elementwise over the tensor
std::vector<double> ScaleRows(const Zonotope& z,
                              const std::vector<double>& lam) {
  const int64_t n = z.size();
  std::vector<double> g(z.G.size());
  for (size_t q = 0; q < z.ids.size(); ++q) {
    for (int64_t e = 0; e < n; ++e) g[q * n + e] = z.G[q * n + e] * lam[e];
  }
  return g;
}

std::optional<std::vector<double>> ScaleBox(const Zonotope& z,
                                            const std::vector<double>& lam) {
  if (!z.r) return std::nullopt;
  std::vector<double> r(lam.size());
  for (size_t e = 0; e < lam.size(); ++e) r[e] = lam[e] * (*z.r)[e];
  return r;
}

double SigmoidF(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double SigmoidD(double x) {
  const double s = SigmoidF(x);
  return s * (1.0 - s);
}
double TanhF(double x) { return std::tanh(x); }
double TanhD(double x) {
  const double t = std::tanh(x);
  return 1.0 - t * t;
}

using Fn = double (*)(double);

// `_unimodal`: Sigmoid / Tanh relaxation.
Zonotope Unimodal(const Zonotope& z, Space* space, Fn f, Fn df, bool box) {
  std::vector<double> lo, hi;
  z.Bounds(&lo, &hi);
  const size_t n = lo.size();
  std::vector<double> lam(n), c(n), rad(n);
  for (size_t e = 0; e < n; ++e) {
    lam[e] = NpMinimum(df(lo[e]), df(hi[e]));
    const double band_lo = f(lo[e]) - lam[e] * lo[e];
    const double band_hi = f(hi[e]) - lam[e] * hi[e];
    const double mid = (band_lo + band_hi) / 2.0;
    rad[e] = (band_hi - band_lo) / 2.0 + 1e-12;
    c[e] = lam[e] * z.c[e] + mid;
  }
  return WithNew(z.ids, z.shape, std::move(c), ScaleRows(z, lam), rad, space,
                 ScaleBox(z, lam), box);
}

// `_consolidate`: past `max_symbols` generators, the smallest ones become one
// fresh diagonal symbol per element (sum of their magnitudes).
ZonotopePtr Consolidate(const ZonotopePtr& z, Space* space,
                        int64_t max_symbols) {
  const int64_t k = z->num_symbols();
  if (k <= max_symbols) return z;
  const int64_t n = z->size();
  const int64_t ndrop = std::min(k, std::max<int64_t>(1, k - max_symbols + n));
  std::vector<double> mag(k);
  std::vector<double> row(n);
  for (int64_t q = 0; q < k; ++q) {
    for (int64_t e = 0; e < n; ++e) row[e] = std::fabs(z->G[q * n + e]);
    mag[q] = 0.0 + PairwiseSum(row.data(), n, 1);
  }
  std::vector<int64_t> order(k);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int64_t x, int64_t y) {
    // np.argsort: NaN sorts last
    const double a = mag[x], b = mag[y];
    if (std::isnan(a)) return false;
    if (std::isnan(b)) return true;
    return a < b;
  });
  std::vector<int64_t> drop(order.begin(), order.begin() + ndrop);
  std::vector<int64_t> keep(order.begin() + ndrop, order.end());
  std::sort(keep.begin(), keep.end());
  std::vector<double> resid(n, 0.0);
  if (n == 1) {
    std::vector<double> a(ndrop);
    for (int64_t q = 0; q < ndrop; ++q) a[q] = std::fabs(z->G[drop[q]]);
    resid[0] = 0.0 + PairwiseSum(a.data(), ndrop, 1);
  } else {
    for (int64_t q : drop) {
      for (int64_t e = 0; e < n; ++e) {
        resid[e] = resid[e] + std::fabs(z->G[q * n + e]);
      }
    }
  }
  std::vector<int64_t> ids;
  std::vector<double> g;
  ids.reserve(keep.size());
  g.reserve(keep.size() * n);
  for (int64_t q : keep) {
    ids.push_back(z->ids[q]);
    g.insert(g.end(), z->G.begin() + q * n, z->G.begin() + (q + 1) * n);
  }
  NewSymbols(space, resid, &ids, &g);
  return std::make_shared<const Zonotope>(
      Zonotope::Make(z->shape, z->c, std::move(ids), std::move(g), z->r));
}

using SlopeFn =
    std::function<void(const std::vector<double>&, const std::vector<double>&,
                       std::vector<double>*, std::vector<double>*)>;

void ReluSlopes(const std::vector<double>& lo, const std::vector<double>& hi,
                std::vector<double>* s_lo, std::vector<double>* s_hi) {
  s_lo->resize(lo.size());
  s_hi->resize(lo.size());
  for (size_t e = 0; e < lo.size(); ++e) {
    (*s_lo)[e] = lo[e] >= 0 ? 1.0 : 0.0;
    (*s_hi)[e] = hi[e] <= 0 ? 0.0 : 1.0;
  }
}

SlopeFn UnimodalSlopes(Fn df) {
  return [df](const std::vector<double>& lo, const std::vector<double>& hi,
              std::vector<double>* s_lo, std::vector<double>* s_hi) {
    s_lo->resize(lo.size());
    s_hi->resize(lo.size());
    for (size_t e = 0; e < lo.size(); ++e) {
      // np.clip(0.0, lo, hi)
      double near0 = 0.0;
      if (std::isnan(lo[e]) || std::isnan(hi[e])) {
        near0 = kNaN;
      } else {
        near0 = std::min(std::max(0.0, lo[e]), hi[e]);
      }
      (*s_lo)[e] = NpMinimum(df(lo[e]), df(hi[e]));
      (*s_hi)[e] = df(near0);
    }
  };
}

// `_slope_apply`: f(a) - f(b) from an enclosure dx of a - b and f's slope
// range (mean-value theorem).
Zonotope SlopeApply(const Zonotope& dx, const std::vector<double>& s_lo,
                    const std::vector<double>& s_hi, Space* space, bool box) {
  const size_t n = s_lo.size();
  std::vector<double> mid(n), half(n);
  for (size_t e = 0; e < n; ++e) {
    mid[e] = (s_lo[e] + s_hi[e]) / 2.0;
    half[e] = (s_hi[e] - s_lo[e]) / 2.0;
  }
  std::vector<double> lo, hi;
  dx.Bounds(&lo, &hi);
  std::vector<double> rad(n);
  for (size_t e = 0; e < n; ++e) {
    rad[e] =
        half[e] * NpMaximum(std::fabs(lo[e]), std::fabs(hi[e])) * (1.0 + 1e-12);
  }
  const Zonotope out = Scale(dx, Array::Double(dx.shape, mid));
  return WithNew(out.ids, out.shape, out.c, out.G, rad, space, out.r, box);
}

}  // namespace

Zonotope BoxZonotope(const std::vector<int64_t>& shape,
                     const std::vector<double>& lo,
                     const std::vector<double>& hi, Space* space, bool box) {
  const size_t n = lo.size();
  std::vector<double> c(n), r(n);
  for (size_t e = 0; e < n; ++e) {
    c[e] = (lo[e] + hi[e]) / 2.0;
    r[e] = (hi[e] - lo[e]) / 2.0;
  }
  if (box) return Zonotope::Make(shape, std::move(c), {}, {}, std::move(r));
  std::vector<int64_t> ids;
  std::vector<double> g;
  NewSymbols(space, r, &ids, &g);
  return Zonotope::Make(shape, std::move(c), std::move(ids), std::move(g));
}

Zonotope Relu(const Zonotope& z, Space* space, bool box) {
  std::vector<double> lo, hi;
  z.Bounds(&lo, &hi);
  const size_t n = lo.size();
  std::vector<double> lam(n), mu(n), c(n);
  for (size_t e = 0; e < n; ++e) {
    const bool pos = lo[e] >= 0, neg = hi[e] <= 0;
    lam[e] = pos ? 1.0 : (neg ? 0.0 : hi[e] / (hi[e] - lo[e]));
    mu[e] = !(pos || neg) ? -lam[e] * lo[e] / 2.0 : 0.0;
    c[e] = lam[e] * z.c[e] + mu[e];
  }
  return WithNew(z.ids, z.shape, std::move(c), ScaleRows(z, lam), mu, space,
                 ScaleBox(z, lam), box);
}

std::vector<double> Conv2D(const std::vector<double>& x,
                           const std::vector<int64_t>& xs,
                           const std::vector<double>& w,
                           const std::vector<int64_t>& ws,
                           const std::vector<int64_t>& strides,
                           const std::vector<int64_t>& pads,
                           const std::vector<int64_t>& dil, int64_t group,
                           std::vector<int64_t>* out_shape) {
  if (xs.size() != 4 || ws.size() != 4 || strides.size() != 2 ||
      pads.size() != 4 || dil.size() != 2) {
    throw std::invalid_argument("conv2d: expects 4-D input / weights");
  }
  const int64_t B = xs[0], C = xs[1], H = xs[2], W = xs[3];
  const int64_t M = ws[0], CG = ws[1], KH = ws[2], KW = ws[3];
  for (int64_t p : pads) {
    if (p < 0) throw std::invalid_argument("conv2d: negative pads");
  }
  if (strides[0] <= 0 || strides[1] <= 0 || dil[0] <= 0 || dil[1] <= 0) {
    throw std::invalid_argument("conv2d: non-positive stride / dilation");
  }
  if (group <= 0 || M % group != 0 || C != CG * group) {
    throw std::invalid_argument("conv2d: channels do not match group");
  }
  const int64_t Hp = H + pads[0] + pads[2], Wp = W + pads[1] + pads[3];
  const int64_t eh = dil[0] * (KH - 1) + 1, ew = dil[1] * (KW - 1) + 1;
  if (KH < 1 || KW < 1 || Hp < eh || Wp < ew) {
    throw std::invalid_argument(
        "window shape cannot be larger than input array shape");
  }
  const int64_t OH = (Hp - eh) / strides[0] + 1;
  const int64_t OW = (Wp - ew) / strides[1] + 1;
  *out_shape = {B, M, OH, OW};
  std::vector<double> out(B * M * OH * OW, 0.0);
  const int64_t mg = M / group;
  for (int64_t b = 0; b < B; ++b) {
    for (int64_t m = 0; m < M; ++m) {
      const int64_t g = m / mg;
      for (int64_t oy = 0; oy < OH; ++oy) {
        for (int64_t ox = 0; ox < OW; ++ox) {
          double s = 0.0;
          for (int64_t cc = 0; cc < CG; ++cc) {
            const int64_t ch = g * CG + cc;
            const double* xc = x.data() + (b * C + ch) * H * W;
            const double* wc = w.data() + (m * CG + cc) * KH * KW;
            for (int64_t i = 0; i < KH; ++i) {
              const int64_t y = oy * strides[0] + i * dil[0] - pads[0];
              for (int64_t j = 0; j < KW; ++j) {
                const int64_t xx = ox * strides[1] + j * dil[1] - pads[1];
                const double v = (y >= 0 && y < H && xx >= 0 && xx < W)
                                     ? xc[y * W + xx]
                                     : 0.0;
                s += v * wc[i * KW + j];
              }
            }
          }
          out[((b * M + m) * OH + oy) * OW + ox] = s;
        }
      }
    }
  }
  return out;
}

// ---- values -----------------------------------------------------------------

Value Value::Const(Array a) {
  Value v;
  v.kind = Kind::kConst;
  v.a = std::move(a);
  return v;
}

Value Value::Zono(ZonotopePtr z) {
  Value v;
  v.kind = Kind::kZono;
  v.z = std::move(z);
  return v;
}

Value Value::Top(std::optional<std::vector<int64_t>> shape) {
  Value v;
  v.kind = Kind::kTop;
  v.top_shape = std::move(shape);
  return v;
}

namespace {

// numpy matmul of x (..., m) by a 2-D w (m, p): (..., p), summing over m in
// order (numpy uses BLAS).
std::vector<double> MatMulRight(const std::vector<double>& x,
                                const std::vector<int64_t>& xs,
                                const std::vector<double>& w,
                                const std::vector<int64_t>& wsh,
                                std::vector<int64_t>* os) {
  const int64_t m = xs.back();
  if (wsh[0] != m) {
    throw std::invalid_argument("matmul: mismatch in core dimension");
  }
  const int64_t p = wsh[1];
  const int64_t rows =
      m == 0 ? Prod(std::vector<int64_t>(xs.begin(), xs.end() - 1))
             : static_cast<int64_t>(x.size()) / m;
  *os = xs;
  os->back() = p;
  std::vector<double> out(rows * p, 0.0);
  for (int64_t i = 0; i < rows; ++i) {
    for (int64_t j = 0; j < p; ++j) {
      double s = 0.0;
      for (int64_t q = 0; q < m; ++q) s += x[i * m + q] * w[q * p + j];
      out[i * p + j] = s;
    }
  }
  return out;
}

// numpy matmul of a 2-D w (n, m) by x (..., m, p): (..., n, p).
std::vector<double> MatMulLeft(const std::vector<double>& w,
                               const std::vector<int64_t>& wsh,
                               const std::vector<double>& x,
                               const std::vector<int64_t>& xs,
                               std::vector<int64_t>* os) {
  const size_t r = xs.size();
  const int64_t m = xs[r - 2], p = xs[r - 1];
  if (wsh[1] != m) {
    throw std::invalid_argument("matmul: mismatch in core dimension");
  }
  const int64_t n = wsh[0];
  const int64_t batch = Prod(std::vector<int64_t>(xs.begin(), xs.end() - 2));
  *os = xs;
  (*os)[r - 2] = n;
  std::vector<double> out(batch * n * p, 0.0);
  for (int64_t b = 0; b < batch; ++b) {
    const double* xb = x.data() + b * m * p;
    double* ob = out.data() + b * n * p;
    for (int64_t i = 0; i < n; ++i) {
      for (int64_t j = 0; j < p; ++j) {
        double s = 0.0;
        for (int64_t q = 0; q < m; ++q) s += w[i * m + q] * xb[q * p + j];
        ob[i * p + j] = s;
      }
    }
  }
  return out;
}

// Applies an element map (out flat index -> in flat index) to c, every
// generator row and the box part.
Zonotope Remap(const Zonotope& z, const std::vector<int64_t>& shape,
               const std::vector<int64_t>& idx) {
  const int64_t n = static_cast<int64_t>(idx.size());
  const int64_t zn = z.size();
  std::vector<double> c = Gather(z.c, idx);
  std::vector<double> g(z.ids.size() * n);
  for (size_t q = 0; q < z.ids.size(); ++q) {
    for (int64_t e = 0; e < n; ++e) g[q * n + e] = z.G[q * zn + idx[e]];
  }
  std::optional<std::vector<double>> r;
  if (z.r) r = Gather(*z.r, idx);
  return Zonotope::Make(shape, std::move(c), z.ids, std::move(g), std::move(r));
}

Zonotope Reshaped(const Zonotope& z, const std::vector<int64_t>& shape) {
  if (Prod(shape) != z.size()) {
    throw std::invalid_argument("cannot reshape array of size " +
                                std::to_string(z.size()) + " into shape " +
                                PyTuple(shape));
  }
  return Zonotope::Make(shape, z.c, z.ids, z.G, z.r);
}

std::vector<int64_t> TransposeIdx(const std::vector<int64_t>& shape,
                                  const std::vector<int64_t>& perm,
                                  std::vector<int64_t>* out_shape) {
  const size_t r = shape.size();
  std::vector<bool> seen(r, false);
  if (perm.size() != r) throw std::invalid_argument("axes don't match array");
  for (int64_t p : perm) {
    if (p < 0 || p >= static_cast<int64_t>(r) || seen[p]) {
      throw std::invalid_argument("axes don't match array");
    }
    seen[p] = true;
  }
  std::vector<int64_t> os(r);
  for (size_t k = 0; k < r; ++k) os[k] = shape[perm[k]];
  *out_shape = os;
  const auto ist = Strides(shape);
  const int64_t n = Prod(os);
  std::vector<int64_t> idx(n);
  std::vector<int64_t> pos(r, 0);
  for (int64_t e = 0; e < n; ++e) {
    int64_t src = 0;
    for (size_t k = 0; k < r; ++k) src += pos[k] * ist[perm[k]];
    idx[e] = src;
    for (int64_t d = static_cast<int64_t>(r) - 1; d >= 0; --d) {
      if (++pos[d] < os[d]) break;
      pos[d] = 0;
    }
  }
  return idx;
}

// A reduction (sum or mean) of c, each generator row and the box part over
// `axes` (normalized, unique) -- the same order numpy uses on (k, ...).
Zonotope ReduceZ(const Zonotope& z, const std::set<int64_t>& axes, bool keep,
                 bool mean) {
  std::vector<int64_t> ks;
  const int64_t n = z.size();
  auto red = [&](const std::vector<double>& v) {
    auto o = ReduceSum(v, z.shape, axes, &ks);
    if (mean) {
      int64_t cnt = 1;
      for (int64_t a : axes) cnt *= z.shape[a];
      for (double& x : o) x = x / static_cast<double>(cnt);
    }
    return o;
  };
  std::vector<double> c = red(z.c);
  std::vector<double> g;
  for (size_t q = 0; q < z.ids.size(); ++q) {
    std::vector<double> row(z.G.begin() + q * n, z.G.begin() + (q + 1) * n);
    auto o = red(row);
    g.insert(g.end(), o.begin(), o.end());
  }
  std::optional<std::vector<double>> r;
  if (z.r) r = red(*z.r);
  std::vector<int64_t> shape;
  if (keep) {
    shape = ks;
  } else {
    for (size_t k = 0; k < z.shape.size(); ++k) {
      if (!axes.count(static_cast<int64_t>(k))) shape.push_back(z.shape[k]);
    }
  }
  return Zonotope::Make(shape, std::move(c), z.ids, std::move(g), std::move(r));
}

struct RecordEntry {
  std::string kind;
  ZonotopePtr x, out;
};
using Record = std::vector<RecordEntry>;

// `_Evaluator`: one model's graph on zonotopes, sharing a Space.
class Evaluator {
 public:
  Evaluator(const ModelProto& model, Space* space, int64_t max_symbols,
            Record* record, const Record* pair, bool box_fresh)
      : model_(model),
        space_(space),
        max_symbols_(max_symbols),
        box_fresh_(box_fresh),
        record_(record),
        pair_(pair),
        opset_(DefaultOpset(model)) {
    ModelProto inferred = model;
    InferShapesLikePython(&inferred);
    const auto& g = inferred.graph();
    auto add = [&](const onnx::ValueInfoProto& vi) {
      if (!vi.type().has_tensor_type()) return;
      const auto& tt = vi.type().tensor_type();
      if (!tt.has_shape()) return;
      std::vector<int64_t> dims;
      for (const auto& d : tt.shape().dim()) {
        dims.push_back(d.has_dim_value() ? d.dim_value() : 0);
      }
      for (int64_t d : dims) {
        if (d <= 0) return;
      }
      shapes_[vi.name()] = dims;
    };
    for (const auto& vi : g.input()) add(vi);
    for (const auto& vi : g.value_info()) add(vi);
    for (const auto& vi : g.output()) add(vi);
  }

  std::vector<std::string> notes;
  Stats stats;
  std::vector<std::string> order;
  std::unordered_map<std::string, Value> values;
  std::unordered_set<std::string> initializer_values;  // still the init

  void Run(const std::vector<std::pair<std::string, ZonotopePtr>>& inputs) {
    const auto& g = model_.graph();
    for (const auto& t : g.initializer()) {
      Set(t.name(), Value::Const(TensorToArray(t)));
      initializer_values.insert(t.name());
    }
    for (const auto& [name, z] : inputs) Set(name, Value::Zono(z));
    for (const auto& node : g.node()) {
      std::vector<const Value*> args;
      bool missing = false;
      bool top = false;
      bool has_empty = false;
      for (const auto& x : node.input()) {
        if (x.empty()) {
          args.push_back(nullptr);
          has_empty = true;
          continue;
        }
        auto it = values.find(x);
        if (it == values.end()) {
          args.push_back(nullptr);
          missing = true;
          continue;
        }
        args.push_back(&it->second);
        if (it->second.kind == Value::Kind::kTop) top = true;
      }
      std::vector<std::string> outs;
      for (const auto& o : node.output()) {
        if (!o.empty()) outs.push_back(o);
      }
      if (missing) {
        for (const auto& o : outs) Set(o, Value::Top(ShapeOf(o)));
        continue;
      }
      if (top) {
        Note("unbounded operand reaches " + node.op_type());
        for (const auto& o : outs) Set(o, Value::Top(ShapeOf(o)));
        continue;
      }
      std::vector<Value> res;
      try {
        res = Apply(node, args, has_empty);
      } catch (const std::exception& e) {
        res = Fallback(node, args, e.what());
      }
      for (size_t k = 0; k < outs.size() && k < res.size(); ++k) {
        Set(outs[k], std::move(res[k]));
      }
    }
  }

 private:
  void Set(const std::string& name, Value v) {
    auto it = values.find(name);
    if (it == values.end()) {
      order.push_back(name);
      values.emplace(name, std::move(v));
    } else {
      it->second = std::move(v);
    }
    initializer_values.erase(name);
  }

  std::optional<std::vector<int64_t>> ShapeOf(const std::string& name) const {
    auto it = shapes_.find(name);
    if (it == shapes_.end()) return std::nullopt;
    return it->second;
  }

  void Note(const std::string& msg) {
    if (std::find(notes.begin(), notes.end(), msg) == notes.end()) {
      notes.push_back(msg);
    }
  }

  static bool IsConst(const Value* v) {
    return v != nullptr && v->kind == Value::Kind::kConst;
  }

  static ZonotopePtr AsZ(const Value* v) {
    if (v != nullptr && v->kind == Value::Kind::kZono) return v->z;
    if (v != nullptr && v->kind == Value::Kind::kConst) {
      return std::make_shared<const Zonotope>(
          Zonotope::Constant(v->a.shape, v->a.AsDouble()));
    }
    throw Failed("unbounded operand");
  }

  static const Value* Arg(const std::vector<const Value*>& args, size_t k) {
    if (k >= args.size()) throw std::out_of_range("list index out of range");
    return args[k];
  }

  ZonotopePtr Post(ZonotopePtr z) {
    ZonotopePtr out = Consolidate(z, space_, max_symbols_);
    stats.tensors += 1;
    stats.max_symbols = std::max(stats.max_symbols, out->num_symbols());
    stats.max_generator_elements = std::max(stats.max_generator_elements,
                                            out->num_symbols() * out->size());
    if (out->r) {
      stats.max_box_elements = std::max(stats.max_box_elements, out->size());
    }
    if (out != z) {
      Note("symbol cap (" + std::to_string(max_symbols_) +
           ") reached: generators were merged into boxes, so correlation "
           "with the other model is lost and bounds may be loose (raise "
           "max_symbols)");
    }
    return out;
  }

  std::vector<Value> RefRun(const NodeProto& node,
                            const std::vector<Array>& arrays) {
    NodeProto n = node;
    n.clear_input();
    for (size_t k = 0; k < arrays.size(); ++k) {
      n.add_input("i" + std::to_string(k));
    }
    if (node.op_type() == "DequantizeLinear" && node.domain().empty() &&
        node.input_size() == static_cast<int>(arrays.size())) {
      if (auto y = DequantizeConst(node, arrays)) return {Value::Const(*y)};
    }
    auto outs = interval::EvalNode(n, arrays, opset_);
    std::vector<Value> res;
    for (auto& a : outs) res.push_back(Value::Const(std::move(a)));
    return res;
  }

  std::vector<Value> Apply(const NodeProto& node,
                           const std::vector<const Value*>& args,
                           bool has_empty) {
    if (!node.domain().empty() && node.domain() != "ai.onnx") {
      throw Failed("domain " + PyRepr(node.domain()));
    }
    std::vector<Array> present;
    bool all_const = true;
    for (const Value* a : args) {
      if (a == nullptr) continue;
      if (a->kind != Value::Kind::kConst) {
        all_const = false;
      } else {
        present.push_back(a->a);
      }
    }
    const bool any_present =
        std::any_of(args.begin(), args.end(), [](auto* a) { return a; });
    if (any_present && all_const && !has_empty) return RefRun(node, present);
    if (node.input_size() == 0) return RefRun(node, {});
    const std::string& op = node.op_type();
    std::vector<Value> res = Rule(node, args);
    for (auto& v : res) {
      if (v.kind == Value::Kind::kZono) v.z = Post(v.z);
    }
    if (record_ != nullptr &&
        (op == "Relu" || op == "Sigmoid" || op == "Tanh") && !args.empty() &&
        args[0] != nullptr && args[0]->kind == Value::Kind::kZono &&
        !res.empty() && res[0].kind == Value::Kind::kZono) {
      record_->push_back({op, args[0]->z, res[0].z});
    }
    return res;
  }

  std::vector<Value> Fallback(const NodeProto& node,
                              const std::vector<const Value*>& args,
                              const std::string& why) {
    std::vector<std::string> outs;
    for (const auto& o : node.output()) {
      if (!o.empty()) outs.push_back(o);
    }
    auto box = IntervalBox(node, args);
    Note("precision lost at " + node.op_type() + " (" + why + ")");
    std::vector<Value> res;
    if (!box) {
      for (const auto& o : outs) res.push_back(Value::Top(ShapeOf(o)));
      return res;
    }
    for (auto& [shape, lo, hi] : *box) {
      res.push_back(Value::Zono(std::make_shared<const Zonotope>(
          BoxZonotope(shape, lo, hi, space_, box_fresh_))));
    }
    if (res.size() > outs.size()) res.resize(outs.size());
    return res;
  }

  using Box3 = std::tuple<std::vector<int64_t>, std::vector<double>,
                          std::vector<double>>;

  // `_interval_box`: interval enclosure of the node's outputs.
  std::optional<std::vector<Box3>> IntervalBox(
      const NodeProto& node, const std::vector<const Value*>& args) {
    ModelProto m;
    auto* g = m.mutable_graph();
    g->set_name("fb");
    interval::Options opts;
    NodeProto n = node;
    n.clear_input();
    for (size_t k = 0; k < args.size(); ++k) {
      const Value* a = args[k];
      if (a == nullptr) {
        n.add_input("");
        continue;
      }
      const std::string nm = "i" + std::to_string(k);
      n.add_input(nm);
      if (a->kind == Value::Kind::kConst) {
        *g->add_initializer() = interval::TensorFromArray(a->a, nm);
      } else {
        if (a->kind != Value::Kind::kZono) return std::nullopt;
        std::vector<double> lo, hi;
        a->z->Bounds(&lo, &hi);
        auto* vi = g->add_input();
        vi->set_name(nm);
        auto* tt = vi->mutable_type()->mutable_tensor_type();
        tt->set_elem_type(TensorProto::DOUBLE);
        auto* sh = tt->mutable_shape();
        for (int64_t d : a->z->shape) sh->add_dim()->set_dim_value(d);
        opts.input_ranges[nm] = {Array::Double(a->z->shape, std::move(lo)),
                                 Array::Double(a->z->shape, std::move(hi))};
      }
    }
    n.clear_output();
    std::vector<std::string> outs;
    for (int k = 0; k < node.output_size(); ++k) {
      outs.push_back("o" + std::to_string(k));
      n.add_output(outs.back());
      g->add_output()->set_name(outs.back());
    }
    *g->add_node() = n;
    for (const auto& op : model_.opset_import()) *m.add_opset_import() = op;
    m.set_ir_version(8);
    interval::Result res;
    try {
      res = interval::Propagate(m, opts);
    } catch (const std::exception&) {
      return std::nullopt;
    }
    std::vector<Box3> boxes;
    for (int k = 0; k < node.output_size(); ++k) {
      if (node.output(k).empty()) continue;
      const interval::Interval* iv = res.Find(outs[k]);
      if (iv == nullptr) return std::nullopt;
      auto lo = iv->lo->AsDouble();
      auto hi = iv->hi->AsDouble();
      for (size_t e = 0; e < lo.size(); ++e) {
        if (!std::isfinite(lo[e]) || !std::isfinite(hi[e])) {
          return std::nullopt;
        }
      }
      boxes.emplace_back(iv->lo->shape, std::move(lo), std::move(hi));
    }
    return boxes;
  }

  // ---- rules
  std::vector<Value> Rule(const NodeProto& node,
                          const std::vector<const Value*>& args) {
    const std::string& op = node.op_type();
    auto one = [](Zonotope z) {
      return std::vector<Value>{
          Value::Zono(std::make_shared<const Zonotope>(std::move(z)))};
    };
    if (op == "Identity" || op == "Dropout") {
      const Value* a = Arg(args, 0);
      if (a == nullptr) throw Failed("unbounded operand");
      return {*a};
    }
    if (op == "Neg") {
      auto z = AsZ(Arg(args, 0));
      std::vector<double> c(z->c.size()), g(z->G.size());
      for (size_t e = 0; e < c.size(); ++e) c[e] = -z->c[e];
      for (size_t e = 0; e < g.size(); ++e) g[e] = -z->G[e];
      return one(
          Zonotope::Make(z->shape, std::move(c), z->ids, std::move(g), z->r));
    }
    if (op == "Add" || op == "Sub") {
      const double sign = op == "Add" ? 1.0 : -1.0;
      const Value* a = Arg(args, 0);
      const Value* b = Arg(args, 1);
      return one(Add(*AsZ(a), *AsZ(b), sign));
    }
    if (op == "Mul") {
      const Value* a = Arg(args, 0);
      const Value* b = Arg(args, 1);
      if (IsConst(b)) return one(Scale(*AsZ(a), b->a));
      if (IsConst(a)) return one(Scale(*AsZ(b), a->a));
      throw Failed("product of two non-constant tensors");
    }
    if (op == "Relu" || op == "Sigmoid" || op == "Tanh") {
      auto z = AsZ(Arg(args, 0));
      SlopeFn slopes = op == "Relu"      ? SlopeFn(ReluSlopes)
                       : op == "Sigmoid" ? UnimodalSlopes(SigmoidD)
                                         : UnimodalSlopes(TanhD);
      auto paired = Paired(op, *z, slopes);
      if (paired) return one(std::move(*paired));
      if (op == "Relu") return one(Relu(*z, space_, box_fresh_));
      if (op == "Sigmoid") {
        return one(Unimodal(*z, space_, SigmoidF, SigmoidD, box_fresh_));
      }
      return one(Unimodal(*z, space_, TanhF, TanhD, box_fresh_));
    }
    if (op == "MatMul") return one(MatMul(Arg(args, 0), Arg(args, 1)));
    if (op == "Gemm") return one(Gemm(node, args));
    if (op == "BatchNormalization") return one(BatchNorm(node, args));
    if (op == "Conv") return one(Conv(node, args));
    if (op == "Flatten") {
      auto z = AsZ(Arg(args, 0));
      const int64_t nd = static_cast<int64_t>(z->shape.size());
      int64_t axis = AttrInt(node, "axis", 1);
      axis = axis < 0 ? axis + nd : axis;
      // Python slicing of the shape tuple (shape[:axis])
      const int64_t cut =
          axis < 0 ? std::max<int64_t>(0, axis + nd) : std::min(axis, nd);
      int64_t rows = 1, cols = 1;
      for (int64_t k = 0; k < nd; ++k) (k < cut ? rows : cols) *= z->shape[k];
      return one(Reshaped(*z, {rows, cols}));
    }
    if (op == "Reshape") {
      auto z = AsZ(Arg(args, 0));
      const Value* s = Arg(args, 1);
      if (!IsConst(s)) throw Failed("non-constant Reshape target");
      if (AttrInt(node, "allowzero", 0)) throw Failed("allowzero");
      std::vector<int64_t> shape;
      for (double v : s->a.AsDouble()) shape.push_back(static_cast<int64_t>(v));
      int64_t infer = -1;
      int64_t known = 1;
      for (size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] == 0) {
          if (i >= z->shape.size()) {
            throw std::out_of_range("tuple index out of range");
          }
          shape[i] = z->shape[i];
        }
        if (shape[i] == -1) {
          if (infer >= 0) {
            throw std::invalid_argument(
                "can only specify one unknown dimension");
          }
          infer = static_cast<int64_t>(i);
        } else if (shape[i] < 0) {
          throw std::invalid_argument("negative dimensions not allowed");
        } else {
          known *= shape[i];
        }
      }
      if (infer >= 0) {
        if (known == 0 || z->size() % known != 0) {
          throw std::invalid_argument("cannot reshape array of size " +
                                      std::to_string(z->size()) +
                                      " into shape " + PyTuple(shape));
        }
        shape[infer] = z->size() / known;
      }
      return one(Reshaped(*z, shape));
    }
    if (op == "Transpose") {
      auto z = AsZ(Arg(args, 0));
      std::vector<int64_t> perm = AttrInts(node, "perm", {});
      if (perm.empty()) {
        for (int64_t k = static_cast<int64_t>(z->shape.size()) - 1; k >= 0;
             --k) {
          perm.push_back(k);
        }
      }
      std::vector<int64_t> os;
      const auto idx = TransposeIdx(z->shape, perm, &os);
      return one(Remap(*z, os, idx));
    }
    if (op == "Squeeze") {
      auto z = AsZ(Arg(args, 0));
      const int64_t nd = static_cast<int64_t>(z->shape.size());
      auto axes = Axes(node, args, nd);
      if (axes.empty()) {
        for (int64_t k = 0; k < nd; ++k) {
          if (z->shape[k] == 1) axes.push_back(k);
        }
      }
      std::set<int64_t> ax;
      for (int64_t a : axes) {
        if (a < 0 || a >= nd) throw std::invalid_argument("axis out of bounds");
        if (!ax.insert(a).second) {
          throw std::invalid_argument("repeated axis");
        }
        if (z->shape[a] != 1) {
          throw std::invalid_argument(
              "cannot select an axis to squeeze out which has size not "
              "equal to one");
        }
      }
      std::vector<int64_t> shape;
      for (int64_t k = 0; k < nd; ++k) {
        if (!ax.count(k)) shape.push_back(z->shape[k]);
      }
      return one(Reshaped(*z, shape));
    }
    if (op == "Unsqueeze") {
      auto z = AsZ(Arg(args, 0));
      const auto raw = RawAxes(node, args);
      const int64_t out_nd = static_cast<int64_t>(z->shape.size() + raw.size());
      std::set<int64_t> ax;
      for (int64_t a : raw) {
        const int64_t b = a < 0 ? a + out_nd : a;
        // np.expand_dims normalizes again against the output rank
        const int64_t c = b < 0 ? b + out_nd : b;
        if (c < 0 || c >= out_nd) {
          throw std::invalid_argument("axis out of bounds");
        }
        if (!ax.insert(c).second) throw std::invalid_argument("repeated axis");
      }
      std::vector<int64_t> shape;
      size_t src = 0;
      for (int64_t k = 0; k < out_nd; ++k) {
        shape.push_back(ax.count(k) ? 1 : z->shape[src++]);
      }
      return one(Reshaped(*z, shape));
    }
    if (op == "Concat") return one(Concat(node, args));
    if (op == "GlobalAveragePool") {
      auto z = AsZ(Arg(args, 0));
      std::set<int64_t> ax;
      for (size_t k = 2; k < z->shape.size(); ++k) {
        ax.insert(static_cast<int64_t>(k));
      }
      return one(ReduceZ(*z, ax, true, true));
    }
    if (op == "ReduceMean" || op == "ReduceSum") {
      auto z = AsZ(Arg(args, 0));
      const int64_t nd = static_cast<int64_t>(z->shape.size());
      auto axes = Axes(node, args, nd);
      if (axes.empty()) {
        for (int64_t k = 0; k < nd; ++k) axes.push_back(k);
      }
      std::set<int64_t> ax;
      for (int64_t a : axes) {
        if (a < 0 || a >= nd) throw std::invalid_argument("axis out of bounds");
        if (!ax.insert(a).second) {
          throw std::invalid_argument("duplicate value in 'axis'");
        }
      }
      const bool keep = AttrInt(node, "keepdims", 1) != 0;
      return one(ReduceZ(*z, ax, keep, op == "ReduceMean"));
    }
    throw Failed("no zonotope rule for " + op);
  }

  std::vector<int64_t> RawAxes(const NodeProto& node,
                               const std::vector<const Value*>& args) {
    if (args.size() > 1 && args[1] != nullptr && IsConst(args[1])) {
      std::vector<int64_t> v;
      for (double x : args[1]->a.AsDouble()) {
        v.push_back(static_cast<int64_t>(x));
      }
      return v;
    }
    return AttrInts(node, "axes", {});
  }

  std::vector<int64_t> Axes(const NodeProto& node,
                            const std::vector<const Value*>& args, int64_t nd) {
    auto v = RawAxes(node, args);
    for (auto& a : v) a = a < 0 ? a + nd : a;
    return v;
  }

  // `_paired`: the second model's nonlinearity as out_a - (f(x_a) - f(x_b)).
  std::optional<Zonotope> Paired(const std::string& kind, const Zonotope& z,
                                 const SlopeFn& slopes) {
    if (pair_ == nullptr) return std::nullopt;
    const int64_t j = nl_count_[kind]++;
    int64_t seen = 0;
    const RecordEntry* rec = nullptr;
    for (const auto& r : *pair_) {
      if (r.kind != kind) continue;
      if (seen++ == j) {
        rec = &r;
        break;
      }
    }
    if (rec == nullptr || rec->x->shape != z.shape) return std::nullopt;
    const Zonotope dx = Add(*rec->x, z, -1.0);
    std::vector<double> lo_a, hi_a, lo_b, hi_b;
    rec->x->Bounds(&lo_a, &hi_a);
    z.Bounds(&lo_b, &hi_b);
    const size_t n = lo_a.size();
    std::vector<double> lo(n), hi(n);
    for (size_t e = 0; e < n; ++e) {
      lo[e] = NpMinimum(lo_a[e], lo_b[e]);
      hi[e] = NpMaximum(hi_a[e], hi_b[e]);
    }
    std::vector<double> s_lo, s_hi;
    slopes(lo, hi, &s_lo, &s_hi);
    return Add(*rec->out, SlopeApply(dx, s_lo, s_hi, space_, box_fresh_), -1.0);
  }

  Zonotope MatMul(const Value* a, const Value* b) {
    if (IsConst(b) && !IsConst(a)) {
      auto z = AsZ(a);
      const Array& w = b->a;
      if (z->shape.size() < 2 || w.shape.size() != 2) {
        throw Failed("MatMul rank");
      }
      const auto wv = w.AsDouble();
      std::vector<int64_t> cs;
      auto c = MatMulRight(z->c, z->shape, wv, w.shape, &cs);
      std::vector<double> g;
      std::vector<int64_t> gs;
      for (size_t q = 0; q < z->ids.size(); ++q) {
        std::vector<double> row(z->G.begin() + q * z->size(),
                                z->G.begin() + (q + 1) * z->size());
        auto o = MatMulRight(row, z->shape, wv, w.shape, &gs);
        g.insert(g.end(), o.begin(), o.end());
      }
      std::optional<std::vector<double>> r;
      if (z->r) {
        std::vector<double> aw(wv.size());
        for (size_t e = 0; e < wv.size(); ++e) aw[e] = std::fabs(wv[e]);
        r = MatMulRight(*z->r, z->shape, aw, w.shape, &gs);
      }
      return Zonotope::Make(cs, std::move(c), z->ids, std::move(g),
                            std::move(r));
    }
    if (IsConst(a) && !IsConst(b)) {
      auto z = AsZ(b);
      const Array& w = a->a;
      if (z->shape.size() < 2 || w.shape.size() != 2) {
        throw Failed("MatMul rank");
      }
      const auto wv = w.AsDouble();
      std::vector<int64_t> cs, gs;
      auto c = MatMulLeft(wv, w.shape, z->c, z->shape, &cs);
      std::vector<double> g;
      for (size_t q = 0; q < z->ids.size(); ++q) {
        std::vector<double> row(z->G.begin() + q * z->size(),
                                z->G.begin() + (q + 1) * z->size());
        auto o = MatMulLeft(wv, w.shape, row, z->shape, &gs);
        g.insert(g.end(), o.begin(), o.end());
      }
      std::optional<std::vector<double>> r;
      if (z->r) {
        std::vector<double> aw(wv.size());
        for (size_t e = 0; e < wv.size(); ++e) aw[e] = std::fabs(wv[e]);
        r = MatMulLeft(aw, w.shape, *z->r, z->shape, &gs);
      }
      return Zonotope::Make(cs, std::move(c), z->ids, std::move(g),
                            std::move(r));
    }
    throw Failed("MatMul of two non-constant tensors");
  }

  // maybe_t of op_Gemm: a transposed copy of an operand.
  static Value Transposed(const Value* v) {
    if (v == nullptr) throw Failed("unbounded operand");
    std::vector<int64_t> perm;
    const auto& shape =
        v->kind == Value::Kind::kConst ? v->a.shape : v->z->shape;
    for (int64_t k = static_cast<int64_t>(shape.size()) - 1; k >= 0; --k) {
      perm.push_back(k);
    }
    std::vector<int64_t> os;
    const auto idx = TransposeIdx(shape, perm, &os);
    if (v->kind == Value::Kind::kConst) {
      Array t = v->a;
      t.shape = os;
      if (t.is_float()) {
        t.f = Gather(v->a.f, idx);
      } else {
        for (size_t e = 0; e < idx.size(); ++e) t.i[e] = v->a.i[idx[e]];
      }
      return Value::Const(std::move(t));
    }
    if (v->kind != Value::Kind::kZono) throw Failed("unbounded operand");
    if (shape.size() != 2) {
      // (the Python swaps generator axes 1 and 2, which only agrees with
      // c.T for a matrix)
      throw std::invalid_argument("Gemm operand is not a matrix");
    }
    return Value::Zono(std::make_shared<const Zonotope>(Remap(*v->z, os, idx)));
  }

  Zonotope Gemm(const NodeProto& node, const std::vector<const Value*>& args) {
    const Value* a = Arg(args, 0);
    const Value* b = Arg(args, 1);
    Value ta, tb;
    if (AttrInt(node, "transA", 0)) {
      ta = Transposed(a);
      a = &ta;
    }
    if (AttrInt(node, "transB", 0)) {
      tb = Transposed(b);
      b = &tb;
    }
    Zonotope y = MatMul(a, b);
    const double alpha = AttrFloat(node, "alpha", 1.0);
    const double beta = AttrFloat(node, "beta", 1.0);
    if (alpha != 1.0) y = Scale(y, Array::Double({}, {alpha}));
    if (args.size() > 2 && args[2] != nullptr) {
      const Value* c = args[2];
      if (IsConst(c)) {
        // np.asarray(c) * beta keeps a float32 constant in float32
        Array cb = c->a;
        std::vector<double> v = cb.AsDouble();
        if (cb.dtype == TensorProto::FLOAT) {
          const double bf = static_cast<double>(static_cast<float>(beta));
          for (double& x : v)
            x = static_cast<double>(static_cast<float>(x * bf));
        } else {
          for (double& x : v) x = x * beta;
        }
        y = Add(y, Zonotope::Constant(cb.shape, std::move(v)));
      } else {
        y = Add(y, Scale(*AsZ(c), Array::Double({}, {beta})));
      }
    }
    return y;
  }

  Zonotope BatchNorm(const NodeProto& node,
                     const std::vector<const Value*>& args) {
    if (AttrInt(node, "training_mode", 0)) throw Failed("training_mode");
    auto z = AsZ(Arg(args, 0));
    for (size_t k = 1; k < 5 && k < args.size(); ++k) {
      if (!IsConst(args[k])) {
        throw Failed("non-constant BatchNormalization parameters");
      }
    }
    if (args.size() < 5) throw std::out_of_range("not enough values");
    const double eps = AttrFloat(node, "epsilon", 1e-5);
    auto scale = args[1]->a.AsDouble(), bias = args[2]->a.AsDouble(),
         mean = args[3]->a.AsDouble(), var = args[4]->a.AsDouble();
    // s = scale / np.sqrt(var + eps), all 1-D (broadcasting)
    const auto ss = BroadcastShape(args[1]->a.shape, args[4]->a.shape);
    const auto i1 = BroadcastIdx(args[1]->a.shape, ss);
    const auto i4 = BroadcastIdx(args[4]->a.shape, ss);
    std::vector<double> s(i1.size());
    for (size_t e = 0; e < s.size(); ++e) {
      s[e] = scale[i1[e]] / std::sqrt(var[i4[e]] + eps);
    }
    const int64_t nd = static_cast<int64_t>(z->shape.size());
    if (nd < 2) throw std::invalid_argument("BatchNormalization rank");
    auto chan = [&](size_t len) {
      std::vector<int64_t> shp = {1, static_cast<int64_t>(len)};
      for (int64_t k = 2; k < nd; ++k) shp.push_back(1);
      return shp;
    };
    const auto s_shape = chan(s.size()), b_shape = chan(bias.size()),
               m_shape = chan(mean.size());
    // (z.c - mean) * s + bias
    const auto t1 = BroadcastShape(z->shape, m_shape);
    const auto t2 = BroadcastShape(t1, s_shape);
    const auto shape = BroadcastShape(t2, b_shape);
    if (shape != z->shape) {
      throw std::invalid_argument("BatchNormalization parameter shape");
    }
    const auto im = BroadcastIdx(m_shape, shape);
    const auto is = BroadcastIdx(s_shape, shape);
    const auto ib = BroadcastIdx(b_shape, shape);
    const int64_t n = z->size();
    std::vector<double> c(n), sv(n);
    for (int64_t e = 0; e < n; ++e) {
      sv[e] = s[is[e]];
      c[e] = (z->c[e] - mean[im[e]]) * sv[e] + bias[ib[e]];
    }
    std::optional<std::vector<double>> r;
    if (z->r) {
      std::vector<double> rr(n);
      for (int64_t e = 0; e < n; ++e) rr[e] = (*z->r)[e] * std::fabs(sv[e]);
      r = std::move(rr);
    }
    return Zonotope::Make(shape, std::move(c), z->ids, ScaleRows(*z, sv),
                          std::move(r));
  }

  Zonotope Conv(const NodeProto& node, const std::vector<const Value*>& args) {
    auto z = AsZ(Arg(args, 0));
    const Value* wv = Arg(args, 1);
    if (!IsConst(wv)) throw Failed("non-constant Conv weights");
    const auto w = wv->a.AsDouble();
    std::optional<std::vector<double>> bias;
    if (args.size() > 2 && args[2] != nullptr) {
      if (!IsConst(args[2])) throw Failed("non-constant Conv bias");
      bias = args[2]->a.AsDouble();
    }
    const auto* ap = FindAttr(node, "auto_pad");
    if (z->shape.size() != 4 || (ap != nullptr && ap->s() != "NOTSET")) {
      throw Failed("Conv form");
    }
    const auto strides = AttrInts(node, "strides", {1, 1});
    const auto dil = AttrInts(node, "dilations", {1, 1});
    const auto pads = AttrInts(node, "pads", {0, 0, 0, 0});
    const int64_t group = AttrInt(node, "group", 1);
    std::vector<int64_t> cs;
    auto c =
        Conv2D(z->c, z->shape, w, wv->a.shape, strides, pads, dil, group, &cs);
    const int64_t on = Prod(cs);
    std::vector<double> g;
    g.reserve(z->ids.size() * on);
    std::vector<int64_t> gs;
    for (size_t q = 0; q < z->ids.size(); ++q) {
      std::vector<double> row(z->G.begin() + q * z->size(),
                              z->G.begin() + (q + 1) * z->size());
      auto o =
          Conv2D(row, z->shape, w, wv->a.shape, strides, pads, dil, group, &gs);
      g.insert(g.end(), o.begin(), o.end());
    }
    if (bias) {
      const int64_t M = cs[1];
      const int64_t nbias = static_cast<int64_t>(bias->size());
      if (nbias != M && nbias != 1) {
        throw std::invalid_argument("Conv bias size");
      }
      const int64_t hw = cs[2] * cs[3];
      for (int64_t e = 0; e < on; ++e) {
        c[e] = c[e] + (*bias)[nbias == 1 ? 0 : (e / hw) % M];
      }
    }
    std::optional<std::vector<double>> r;
    if (z->r) {
      std::vector<double> aw(w.size());
      for (size_t e = 0; e < w.size(); ++e) aw[e] = std::fabs(w[e]);
      r = Conv2D(*z->r, z->shape, aw, wv->a.shape, strides, pads, dil, group,
                 &gs);
    }
    return Zonotope::Make(cs, std::move(c), z->ids, std::move(g), std::move(r));
  }

  Zonotope Concat(const NodeProto& node,
                  const std::vector<const Value*>& args) {
    std::vector<ZonotopePtr> zs;
    for (const Value* a : args) {
      if (a != nullptr) zs.push_back(AsZ(a));
    }
    if (zs.empty()) {
      throw std::invalid_argument("need at least one array to concatenate");
    }
    const int64_t nd = static_cast<int64_t>(zs[0]->shape.size());
    int64_t axis = AttrInt(node, "axis", 0);
    axis = axis < 0 ? axis + nd : axis;
    if (axis < 0 || axis >= nd)
      throw std::invalid_argument("axis out of bounds");
    std::vector<int64_t> shape = zs[0]->shape;
    shape[axis] = 0;
    for (const auto& z : zs) {
      if (static_cast<int64_t>(z->shape.size()) != nd) {
        throw std::invalid_argument(
            "all the input array dimensions must match");
      }
      for (int64_t k = 0; k < nd; ++k) {
        if (k != axis && z->shape[k] != zs[0]->shape[k]) {
          throw std::invalid_argument(
              "all the input array dimensions except for the concatenation "
              "axis must match exactly");
        }
      }
      shape[axis] += z->shape[axis];
    }
    std::set<int64_t> idset;
    for (const auto& z : zs) idset.insert(z->ids.begin(), z->ids.end());
    std::vector<int64_t> ids(idset.begin(), idset.end());
    const int64_t outer =
        Prod(std::vector<int64_t>(shape.begin(), shape.begin() + axis));
    const int64_t tail =
        Prod(std::vector<int64_t>(shape.begin() + axis + 1, shape.end()));
    const int64_t n = Prod(shape);
    auto cat = [&](const std::function<const double*(size_t)>& part) {
      std::vector<double> out(n, 0.0);
      int64_t off = 0;
      const int64_t row = shape[axis] * tail;
      for (size_t i = 0; i < zs.size(); ++i) {
        const int64_t chunk = zs[i]->shape[axis] * tail;
        const double* src = part(i);
        if (src != nullptr) {
          for (int64_t o = 0; o < outer; ++o) {
            std::copy(src + o * chunk, src + (o + 1) * chunk,
                      out.begin() + o * row + off);
          }
        }
        off += chunk;
      }
      return out;
    };
    std::vector<double> c = cat([&](size_t i) { return zs[i]->c.data(); });
    std::vector<double> g;
    g.reserve(ids.size() * n);
    for (int64_t id : ids) {
      auto rowv = cat([&](size_t i) -> const double* {
        const auto& zi = *zs[i];
        auto it = std::lower_bound(zi.ids.begin(), zi.ids.end(), id);
        if (it == zi.ids.end() || *it != id) return nullptr;
        return zi.G.data() + (it - zi.ids.begin()) * zi.size();
      });
      g.insert(g.end(), rowv.begin(), rowv.end());
    }
    std::optional<std::vector<double>> r;
    bool any_r = false;
    for (const auto& z : zs) any_r = any_r || z->r.has_value();
    if (any_r) {
      std::vector<std::vector<double>> boxes;
      for (const auto& z : zs) boxes.push_back(z->Box());
      r = cat([&](size_t i) { return boxes[i].data(); });
    }
    return Zonotope::Make(shape, std::move(c), std::move(ids), std::move(g),
                          std::move(r));
  }

  const ModelProto& model_;
  Space* space_;
  int64_t max_symbols_;
  bool box_fresh_;
  Record* record_;
  const Record* pair_;
  int64_t opset_;
  std::unordered_map<std::string, int64_t> nl_count_;
  std::unordered_map<std::string, std::vector<int64_t>> shapes_;
};

bool IsBoxInput(const std::string& name,
                const std::vector<std::string>& patterns) {
  for (const auto& p : patterns) {
    if (FnMatch(name, p)) return true;
  }
  return false;
}

// `_input_zonotopes`.
std::vector<std::pair<std::string, ZonotopePtr>> InputZonotopes(
    const ModelProto& ref, const Ranges& input_ranges, Space* space,
    const std::vector<std::string>& box_inputs) {
  std::unordered_set<std::string> inits;
  for (const auto& t : ref.graph().initializer()) inits.insert(t.name());
  Ranges ranges = GetRanges(ref);
  for (const auto& [k, v] : input_ranges) ranges[k] = v;
  std::vector<std::pair<std::string, ZonotopePtr>> out;
  for (const auto& vi : ref.graph().input()) {
    if (inits.count(vi.name())) continue;
    std::vector<int64_t> dims;
    for (const auto& d : vi.type().tensor_type().shape().dim()) {
      dims.push_back(d.has_dim_value() ? d.dim_value() : 0);
    }
    bool bad = dims.empty();
    for (int64_t d : dims) bad = bad || d <= 0;
    if (bad) {
      throw std::invalid_argument("input " + PyRepr(vi.name()) +
                                  " needs a fully static shape");
    }
    auto it = ranges.find(vi.name());
    if (it == ranges.end()) {
      throw std::invalid_argument("input " + PyRepr(vi.name()) +
                                  " has no finite range; pass input_ranges");
    }
    const auto lo = BroadcastValues(it->second.first, dims);
    const auto hi = BroadcastValues(it->second.second, dims);
    for (size_t e = 0; e < lo.size(); ++e) {
      if (!std::isfinite(lo[e]) || !std::isfinite(hi[e])) {
        throw std::invalid_argument("input " + PyRepr(vi.name()) +
                                    " has an unbounded range");
      }
    }
    for (size_t e = 0; e < lo.size(); ++e) {
      if (lo[e] > hi[e]) {
        throw std::invalid_argument("input " + PyRepr(vi.name()) +
                                    " has an empty range");
      }
    }
    out.emplace_back(vi.name(), std::make_shared<const Zonotope>(BoxZonotope(
                                    dims, lo, hi, space,
                                    IsBoxInput(vi.name(), box_inputs))));
  }
  return out;
}

}  // namespace

void PropagateResult::Bounds(const std::string& name, std::vector<double>* lo,
                             std::vector<double>* hi,
                             std::vector<int64_t>* shape) const {
  const Value& v = tensors.at(name);
  if (v.kind == Value::Kind::kZono) {
    v.z->Bounds(lo, hi);
    *shape = v.z->shape;
  } else if (v.kind == Value::Kind::kTop) {
    *shape = v.top_shape.value_or(std::vector<int64_t>{});
    lo->assign(Prod(*shape), -kInf);
    hi->assign(Prod(*shape), kInf);
  } else {
    *lo = v.a.AsDouble();
    *hi = *lo;
    *shape = v.a.shape;
  }
}

PropagateResult Propagate(const ModelProto& model,
                          const PropagateOptions& options) {
  Space space;
  const bool fresh = options.box_fresh.value_or(!options.box_inputs.empty());
  Evaluator ev(model, &space, options.max_symbols, nullptr, nullptr, fresh);
  ev.Run(
      InputZonotopes(model, options.input_ranges, &space, options.box_inputs));
  PropagateResult res;
  res.order = ev.order;
  res.tensors = std::move(ev.values);
  res.notes = ev.notes;
  res.stats = ev.stats;
  return res;
}

double DifferenceBound::Worst() const {
  if (max_abs.empty()) return 0.0;
  // Python max() over each output's np.max (0.0 for an empty one)
  double worst = 0.0;
  bool first = true;
  for (const auto& o : outputs) {
    auto it = max_abs.find(o);
    if (it == max_abs.end()) continue;
    const auto v = it->second.AsDouble();
    double m = 0.0;
    if (!v.empty()) {
      m = v[0];
      for (double x : v) m = NpMaximum(m, x);
    }
    if (first || m > worst) worst = m;
    first = false;
  }
  return worst;
}

bool DifferenceBound::Bounded() const { return std::isfinite(Worst()); }

bool DifferenceBound::Within(double atol, double rtol) const {
  for (const auto& o : outputs) {
    auto it = max_abs.find(o);
    if (it == max_abs.end()) continue;
    const auto d = it->second.AsDouble();
    for (double x : d) {
      if (!std::isfinite(x)) return false;
    }
    const Array& ref = ref_min_abs.at(o);
    const auto shape = BroadcastShape(it->second.shape, ref.shape);
    const auto id = BroadcastIdx(it->second.shape, shape);
    const auto ir = BroadcastIdx(ref.shape, shape);
    const auto rv = ref.AsDouble();
    for (size_t e = 0; e < id.size(); ++e) {
      if (!(d[id[e]] <= atol + rtol * rv[ir[e]])) return false;
    }
  }
  return true;
}

namespace {

std::vector<std::string> RealInputNames(const ModelProto& m) {
  std::unordered_set<std::string> inits;
  for (const auto& t : m.graph().initializer()) inits.insert(t.name());
  std::vector<std::string> out;
  for (const auto& vi : m.graph().input()) {
    if (!inits.count(vi.name())) out.push_back(vi.name());
  }
  return out;
}

}  // namespace

DifferenceBound BoundDifference(const ModelProto& orig,
                                const ModelProto& simplified,
                                const DifferenceOptions& options) {
  {
    auto a = RealInputNames(orig), b = RealInputNames(simplified);
    std::set<std::string> sa(a.begin(), a.end()), sb(b.begin(), b.end());
    if (sa != sb) {
      throw std::invalid_argument(
          "graph inputs differ: " +
          PyStrList(std::vector<std::string>(sa.begin(), sa.end())) + " vs " +
          PyStrList(std::vector<std::string>(sb.begin(), sb.end())));
    }
  }
  DifferenceBound res;
  for (const auto& o : orig.graph().output()) res.outputs.push_back(o.name());
  {
    std::vector<std::string> ob;
    for (const auto& o : simplified.graph().output()) ob.push_back(o.name());
    if (ob != res.outputs) throw std::invalid_argument("graph outputs differ");
  }
  Space space;
  std::vector<std::pair<std::string, ZonotopePtr>> inputs;
  try {
    inputs =
        InputZonotopes(orig, options.input_ranges, &space, options.box_inputs);
  } catch (const std::invalid_argument& e) {
    for (const auto& o : res.outputs) {
      res.max_abs[o] = Array::Double({}, {kInf});
      res.ref_min_abs[o] = Array::Double({}, {0.0});
    }
    res.notes.push_back(std::string("unbounded input: ") + e.what());
    return res;
  }
  Record log;
  Evaluator ev_a(orig, &space, options.max_symbols, &log, nullptr,
                 options.box_fresh_orig);
  ev_a.Run(inputs);
  Evaluator ev_b(simplified, &space, options.max_symbols, nullptr,
                 options.pair ? &log : nullptr,
                 options.box_fresh.value_or(!options.box_inputs.empty()));
  ev_b.Run(inputs);
  for (const auto& n : ev_a.notes) res.notes.push_back("orig: " + n);
  for (const auto& n : ev_b.notes) res.notes.push_back("simplified: " + n);
  auto as_z = [](const Value& v) -> ZonotopePtr {
    if (v.kind == Value::Kind::kZono) return v.z;
    return std::make_shared<const Zonotope>(
        Zonotope::Constant(v.a.shape, v.a.AsDouble()));
  };
  for (const auto& o : res.outputs) {
    auto ia = ev_a.values.find(o);
    auto ib = ev_b.values.find(o);
    if (ia == ev_a.values.end() || ib == ev_b.values.end()) {
      throw std::out_of_range("output " + PyRepr(o) + " is not computed");
    }
    if (ia->second.kind == Value::Kind::kTop ||
        ib->second.kind == Value::Kind::kTop) {
      res.max_abs[o] = Array::Double({}, {kInf});
      res.ref_min_abs[o] = Array::Double({}, {0.0});
      continue;
    }
    const ZonotopePtr za = as_z(ia->second), zb = as_z(ib->second);
    if (za->shape != zb->shape) {
      res.max_abs[o] = Array::Double({}, {kInf});
      res.ref_min_abs[o] = Array::Double({}, {0.0});
      res.notes.push_back("output " + o + ": shapes differ " +
                          PyTuple(za->shape) + " vs " + PyTuple(zb->shape));
      continue;
    }
    std::vector<double> lo, hi, blo, bhi;
    Add(*za, *zb, -1.0).Bounds(&lo, &hi);
    std::vector<double> m(lo.size());
    for (size_t e = 0; e < lo.size(); ++e) {
      m[e] = NpMaximum(std::fabs(lo[e]), std::fabs(hi[e]));
    }
    zb->Bounds(&blo, &bhi);
    std::vector<double> ref(blo.size());
    for (size_t e = 0; e < blo.size(); ++e) {
      ref[e] = NpMaximum(0.0, NpMaximum(blo[e], -bhi[e]));
    }
    res.max_abs[o] = Array::Double(za->shape, std::move(m));
    res.ref_min_abs[o] = Array::Double(zb->shape, std::move(ref));
  }
  res.has_stats = true;
  res.orig_stats = ev_a.stats;
  res.simplified_stats = ev_b.stats;
  return res;
}

}  // namespace zonotope

// ===========================================================================
// backward_diff: the difference network
// ===========================================================================

namespace backward_diff {

namespace {

using zonotope::Ranges;
using zonotope::SigmoidD;
using zonotope::TanhD;
using zonotope::TransposeIdx;

constexpr double kSlack = 1e-9;

// backward_diff.py `_Lost`: alignment of one node failed.
struct Lost : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// A float64 numpy array.
struct Nd {
  std::vector<int64_t> shape;
  std::vector<double> v;
};

Nd NdOf(const Array& a) { return {a.shape, a.AsDouble()}; }
Nd Scalar(double x) { return {{}, {x}}; }
Array ToArray(const Nd& a) { return Array::Double(a.shape, a.v); }

template <class F>
Nd Map1(const Nd& a, F f) {
  Nd o{a.shape, std::vector<double>(a.v.size())};
  for (size_t e = 0; e < a.v.size(); ++e) o.v[e] = f(a.v[e]);
  return o;
}

template <class F>
Nd Map2(const Nd& a, const Nd& b, F f) {
  const auto s = BroadcastShape(a.shape, b.shape);
  const auto ia = BroadcastIdx(a.shape, s);
  const auto ib = BroadcastIdx(b.shape, s);
  Nd o{s, std::vector<double>(ia.size())};
  for (size_t e = 0; e < ia.size(); ++e) o.v[e] = f(a.v[ia[e]], b.v[ib[e]]);
  return o;
}

template <class F>
Nd Map3(const Nd& a, const Nd& b, const Nd& c, F f) {
  const auto s = BroadcastShape(BroadcastShape(a.shape, b.shape), c.shape);
  const auto ia = BroadcastIdx(a.shape, s);
  const auto ib = BroadcastIdx(b.shape, s);
  const auto ic = BroadcastIdx(c.shape, s);
  Nd o{s, std::vector<double>(ia.size())};
  for (size_t e = 0; e < ia.size(); ++e) {
    o.v[e] = f(a.v[ia[e]], b.v[ib[e]], c.v[ic[e]]);
  }
  return o;
}

Nd Plus(const Nd& a, const Nd& b) {
  return Map2(a, b, [](double x, double y) { return x + y; });
}
Nd Minus(const Nd& a, const Nd& b) {
  return Map2(a, b, [](double x, double y) { return x - y; });
}
Nd Times(const Nd& a, const Nd& b) {
  return Map2(a, b, [](double x, double y) { return x * y; });
}
Nd Neg(const Nd& a) {
  return Map1(a, [](double x) { return -x; });
}
Nd Abs(const Nd& a) {
  return Map1(a, [](double x) { return std::fabs(x); });
}
Nd Max(const Nd& a, const Nd& b) { return Map2(a, b, NpMaximum); }
Nd Min(const Nd& a, const Nd& b) { return Map2(a, b, NpMinimum); }
Nd BroadcastNd(const Nd& a, const std::vector<int64_t>& shape) {
  return {shape, Gather(a.v, BroadcastIdx(a.shape, shape))};
}
template <class P>
bool AnyOf(const Nd& a, P p) {
  return std::any_of(a.v.begin(), a.v.end(), p);
}
bool AnyNonZero(const Nd& a) {
  return AnyOf(a, [](double x) { return x != 0; });
}
bool AllFinite(const Nd& a) {
  return std::all_of(a.v.begin(), a.v.end(),
                     [](double x) { return std::isfinite(x); });
}
Nd Transpose2(const Nd& a) {
  std::vector<int64_t> perm;
  for (int64_t k = static_cast<int64_t>(a.shape.size()) - 1; k >= 0; --k) {
    perm.push_back(k);
  }
  std::vector<int64_t> os;
  const auto idx = TransposeIdx(a.shape, perm, &os);
  return {os, Gather(a.v, idx)};
}
Nd Reshape(const Nd& a, std::vector<int64_t> shape) {
  int64_t infer = -1, known = 1;
  for (size_t k = 0; k < shape.size(); ++k) {
    if (shape[k] == -1) {
      infer = static_cast<int64_t>(k);
    } else {
      known *= shape[k];
    }
  }
  if (infer >= 0) {
    if (known == 0 || static_cast<int64_t>(a.v.size()) % known != 0) {
      throw std::invalid_argument("cannot reshape");
    }
    shape[infer] = static_cast<int64_t>(a.v.size()) / known;
  }
  if (Prod(shape) != static_cast<int64_t>(a.v.size())) {
    throw std::invalid_argument("cannot reshape array of size " +
                                std::to_string(a.v.size()) + " into shape " +
                                PyTuple(shape));
  }
  return {shape, a.v};
}

// np.matmul (1-D promotion and broadcast batch dimensions), summing the core
// dimension in order (numpy uses BLAS).
Nd MatMulNd(const Nd& a0, const Nd& b0) {
  for (int k = 0; k < 2; ++k) {
    if ((k == 0 ? a0 : b0).shape.empty()) {
      throw std::invalid_argument(
          "matmul: Input operand " + std::to_string(k) +
          " does not have enough dimensions (has 0, gufunc core with "
          "signature (n?,k),(k,m?)->(n?,m?) requires 1)");
    }
  }
  Nd a = a0, b = b0;
  const bool a1 = a.shape.size() == 1, b1 = b.shape.size() == 1;
  if (a1) a.shape.insert(a.shape.begin(), 1);
  if (b1) b.shape.push_back(1);
  const size_t ra = a.shape.size(), rb = b.shape.size();
  const int64_t n = a.shape[ra - 2], m = a.shape[ra - 1];
  const int64_t m2 = b.shape[rb - 2], p = b.shape[rb - 1];
  if (m != m2) {
    throw std::invalid_argument("matmul: mismatch in core dimension");
  }
  const std::vector<int64_t> ba(a.shape.begin(), a.shape.end() - 2);
  const std::vector<int64_t> bb(b.shape.begin(), b.shape.end() - 2);
  const auto bs = BroadcastShape(ba, bb);
  const auto ia = BroadcastIdx(ba, bs);
  const auto ib = BroadcastIdx(bb, bs);
  std::vector<int64_t> os = bs;
  if (!a1) os.push_back(n);
  if (!b1) os.push_back(p);
  Nd o{os, std::vector<double>(ia.size() * n * p)};
  for (size_t q = 0; q < ia.size(); ++q) {
    const double* pa = a.v.data() + ia[q] * n * m;
    const double* pb = b.v.data() + ib[q] * m * p;
    double* po = o.v.data() + q * n * p;
    for (int64_t i = 0; i < n; ++i) {
      for (int64_t j = 0; j < p; ++j) {
        double s = 0.0;
        for (int64_t k = 0; k < m; ++k) s += pa[i * m + k] * pb[k * p + j];
        po[i * p + j] = s;
      }
    }
  }
  return o;
}

std::string TypeName(const std::exception& e) {
  if (dynamic_cast<const std::invalid_argument*>(&e)) return "ValueError";
  if (dynamic_cast<const std::out_of_range*>(&e)) return "IndexError";
  if (dynamic_cast<const Lost*>(&e)) return "_Lost";
  return "RuntimeError";
}

struct Chain {
  std::string name;
  Nd lo, hi;
};
using ChainPtr = std::shared_ptr<Chain>;
using Iv = std::pair<Nd, Nd>;

// _attr_sig
std::vector<std::pair<std::string, std::string>> AttrSig(const NodeProto& n) {
  std::vector<std::pair<std::string, std::string>> v;
  for (const auto& a : n.attribute()) {
    v.emplace_back(a.name(), a.SerializeAsString());
  }
  std::sort(v.begin(), v.end());
  return v;
}

// onnx.helper.get_attribute_value, comparable with Python ==.
struct AttrVal {
  enum Kind { kInt, kFloat, kStr, kNums, kOther } kind = kOther;
  int64_t i = 0;
  double f = 0;
  std::string s;
  std::vector<double> nums;
  std::vector<bool> nums_int;

  bool operator==(const AttrVal& o) const {
    const bool num = kind == kInt || kind == kFloat;
    const bool onum = o.kind == kInt || o.kind == kFloat;
    if (num && onum) {
      if (kind == kInt && o.kind == kInt) return i == o.i;
      return (kind == kInt ? static_cast<double>(i) : f) ==
             (o.kind == kInt ? static_cast<double>(o.i) : o.f);
    }
    if (kind != o.kind) return false;
    if (kind == kNums) return nums == o.nums;
    return s == o.s;
  }
};

AttrVal ValueOf(const AttributeProto& a) {
  AttrVal v;
  switch (a.type()) {
    case AttributeProto::INT:
      v.kind = AttrVal::kInt;
      v.i = a.i();
      break;
    case AttributeProto::FLOAT:
      v.kind = AttrVal::kFloat;
      v.f = a.f();
      break;
    case AttributeProto::STRING:
      v.kind = AttrVal::kStr;
      v.s = a.s();
      break;
    case AttributeProto::INTS:
      v.kind = AttrVal::kNums;
      for (int64_t x : a.ints()) v.nums.push_back(static_cast<double>(x));
      break;
    case AttributeProto::FLOATS:
      v.kind = AttrVal::kNums;
      for (float x : a.floats()) v.nums.push_back(x);
      break;
    default:
      v.kind = AttrVal::kOther;
      v.s = std::to_string(a.type()) + ":" + a.SerializeAsString();
  }
  return v;
}

std::map<std::string, AttrVal> AttrDict(const NodeProto& n) {
  std::map<std::string, AttrVal> d;
  for (const auto& a : n.attribute()) d[a.name()] = ValueOf(a);
  return d;
}

std::string Key(const std::string& op, const std::vector<bool>& is_const,
                const std::vector<std::string>& names) {
  std::string k = std::to_string(op.size()) + ":" + op;
  for (size_t i = 0; i < is_const.size() && i < names.size(); ++i) {
    if (is_const[i]) {
      k += "|C";
    } else {
      k += "|" + std::to_string(names[i].size()) + ":" + names[i];
    }
  }
  return k;
}

std::vector<std::string> RealInputs(const ModelProto& m) {
  std::unordered_set<std::string> init;
  for (const auto& t : m.graph().initializer()) init.insert(t.name());
  std::vector<std::string> out;
  for (const auto& i : m.graph().input()) {
    if (!init.count(i.name())) out.push_back(i.name());
  }
  return out;
}

std::unordered_set<std::string> UsedInputs(const ModelProto& m) {
  std::unordered_set<std::string> s;
  for (const auto& n : m.graph().node()) {
    for (const auto& x : n.input()) {
      if (!x.empty()) s.insert(x);
    }
  }
  return s;
}

// _interval._Runner(model).run(node, inputs)
std::vector<Array> RunNode(const NodeProto& node,
                           const std::vector<Array>& inputs, int64_t opset) {
  if (node.op_type() == "Flatten" && node.domain().empty() &&
      inputs.size() == 1) {
    // the reference Flatten: reshape(prod(shape[:axis]), -1), which also
    // accepts a rank below axis (interval::EvalNode does not)
    Array o = inputs[0];
    if (o.is_float()) o.dtype = TensorProto::DOUBLE;
    const int64_t nd = static_cast<int64_t>(o.shape.size());
    const int64_t axis = AttrInt(node, "axis", 1);
    // np.prod(shape[:axis]), Python slicing
    const int64_t cut =
        axis < 0 ? std::max<int64_t>(0, nd + axis) : std::min(axis, nd);
    int64_t rows = 1;
    for (int64_t k = 0; k < cut; ++k) rows *= o.shape[k];
    const int64_t n = o.size();
    if (axis == 0) rows = 1;
    o.shape = {rows, rows == 0 ? 0 : n / rows};
    return {o};
  }
  if (node.op_type() == "DequantizeLinear" && node.domain().empty()) {
    if (auto y = DequantizeConst(node, inputs)) return {*y};
  }
  NodeProto n = node;
  n.clear_input();
  for (size_t k = 0; k < inputs.size(); ++k) {
    n.add_input("i" + std::to_string(k));
  }
  return interval::EvalNode(n, inputs, opset);
}

// _consts
std::unordered_map<std::string, Array> Consts(const ModelProto& model) {
  std::unordered_map<std::string, Array> out;
  for (const auto& t : model.graph().initializer()) {
    out[t.name()] = TensorToArray(t);
  }
  const int64_t opset = DefaultOpset(model);
  for (const auto& node : model.graph().node()) {
    std::vector<std::string> ins;
    bool has_empty = false;
    for (const auto& x : node.input()) {
      if (x.empty()) {
        has_empty = true;
      } else {
        ins.push_back(x);
      }
    }
    if (node.op_type() == "Constant" && node.domain().empty()) {
      for (const auto& a : node.attribute()) {
        if (a.name() == "value" && node.output_size() > 0) {
          out[node.output(0)] = TensorToArray(a.t());
        }
      }
      continue;
    }
    if (ins.empty() || has_empty) continue;
    bool all = true;
    for (const auto& x : ins) all = all && out.count(x);
    if (!all) continue;
    std::vector<Array> args;
    for (const auto& x : ins) args.push_back(out.at(x));
    std::vector<Array> res;
    try {
      res = RunNode(node, args, opset);
    } catch (const std::exception&) {
      continue;
    }
    for (int k = 0; k < node.output_size() && k < static_cast<int>(res.size());
         ++k) {
      if (!node.output(k).empty()) out[node.output(k)] = std::move(res[k]);
    }
  }
  return out;
}

bool ArrayEqual(const Array& a, const Array& b) {
  if (a.shape != b.shape) return false;
  const auto x = a.AsDouble(), y = b.AsDouble();
  for (size_t e = 0; e < x.size(); ++e) {
    if (!(x[e] == y[e])) return false;
  }
  return true;
}

class Builder {
 public:
  Builder(const ModelProto& orig, const ModelProto& conv, const Ranges& ranges,
          std::vector<std::string>* notes)
      : A(orig), B(conv), ranges_(ranges), notes_(notes) {
    interval::Options opts;
    for (const auto& [k, v] : ranges) opts.input_ranges[k] = v;
    ia = interval::Propagate(orig, opts);
    ib = interval::Propagate(conv, opts);
    ca = Consts(orig);
    cb = Consts(conv);
    opset_ = DefaultOpset(orig);
    const auto used_a = UsedInputs(orig);
    for (const auto& n : RealInputs(orig)) {
      if (used_a.count(n)) real.push_back(n);
    }
    const auto used_b = UsedInputs(conv);
    for (const auto& n : RealInputs(conv)) {
      if (!used_a.count(n) && used_b.count(n)) noise.insert(n);
    }
    for (const auto& n : real) {
      amap[n] = n;
      delta[n] = nullptr;
    }
    for (const auto& node : orig.graph().node()) {
      if (node.op_type() == "Identity" && node.input_size() == 1 &&
          node.output_size() == 1 && !ca.count(node.input(0))) {
        alias_[node.output(0)] = node.input(0);
      }
    }
    for (const auto& node : orig.graph().node()) {
      std::vector<bool> isc;
      std::vector<std::string> names;
      for (const auto& i : node.input()) {
        isc.push_back(ca.count(i) > 0);
        names.push_back(Canon(i));
      }
      a_index_[Key(node.op_type(), isc, names)].push_back(&node);
    }
    for (const auto& node : conv.graph().node()) {
      for (const auto& x : node.input()) {
        if (!x.empty()) b_consumers_[x].push_back(node.op_type());
      }
    }
    Fuse(orig);
  }

  const ModelProto& A;
  const ModelProto& B;
  interval::Result ia, ib;
  std::unordered_map<std::string, Array> ca, cb;
  std::vector<NodeProto> nodes;
  std::vector<TensorProto> inits;
  struct Extra {
    std::string name;
    std::vector<int64_t> shape;
    Nd lo, hi;
  };
  std::vector<Extra> extra_inputs;
  std::set<std::string> refs;
  std::unordered_map<std::string, std::string> amap;
  std::unordered_map<std::string, ChainPtr> delta;
  std::vector<std::string> lost;
  std::vector<std::string> real;
  std::set<std::string> noise;

  std::string Canon(std::string name) const {
    for (auto it = alias_.find(name); it != alias_.end();
         it = alias_.find(name)) {
      name = it->second;
    }
    return name;
  }

  void Run() {
    for (const auto& nb : B.graph().node()) {
      std::vector<std::string> outs, ins;
      bool has_empty = false;
      for (const auto& o : nb.output()) {
        if (!o.empty()) outs.push_back(o);
      }
      for (const auto& x : nb.input()) {
        if (x.empty()) {
          has_empty = true;
        } else {
          ins.push_back(x);
        }
      }
      if ((!nb.domain().empty() && nb.domain() != "ai.onnx") ||
          outs.size() != 1) {
        std::string s = nb.op_type() + " " + (outs.empty() ? "" : outs[0]);
        while (!s.empty() &&
               std::isspace(static_cast<unsigned char>(s.back()))) {
          s.pop_back();
        }
        lost.push_back(s);
        continue;
      }
      if (nb.op_type() == "Constant" && nb.domain().empty()) continue;
      if (!ins.empty() && !has_empty) {
        bool all = true;
        for (const auto& x : ins) all = all && cb.count(x);
        if (all) continue;
      }
      try {
        NodeB(nb);
      } catch (const Lost& e) {
        lost.push_back(nb.op_type() + " " + outs[0] + ": " + e.what());
      }
    }
  }

  std::optional<Iv> IvOf(const interval::Result& r,
                         const std::string& name) const {
    const interval::Interval* v = r.Find(name);
    if (v == nullptr) return std::nullopt;
    return Iv{NdOf(*v->lo), NdOf(*v->hi)};
  }

 private:
  void Note(const std::string& msg) {
    if (std::find(notes_->begin(), notes_->end(), msg) == notes_->end()) {
      notes_->push_back(msg);
    }
  }

  // ---- virtual fused nodes of the original
  void Fuse(const ModelProto& orig) {
    std::unordered_map<std::string, std::vector<const NodeProto*>> consumers;
    std::unordered_map<std::string, const NodeProto*> producer;
    for (const auto& n : orig.graph().node()) {
      for (const auto& x : n.input()) {
        if (!x.empty()) consumers[x].push_back(&n);
      }
      for (const auto& o : n.output()) {
        if (!o.empty()) producer[o] = &n;
      }
    }
    for (const auto& n : orig.graph().node()) {
      const NodeProto* first = nullptr;
      if (n.input_size() > 0) {
        auto it = producer.find(n.input(0));
        if (it != producer.end()) first = it->second;
      }
      if (first == nullptr) continue;
      auto ct = consumers.find(first->output(0));
      if (ct == consumers.end() || ct->second.size() != 1) continue;
      std::optional<NodeProto> fused;
      const std::string& fop = first->op_type();
      const bool linear = fop == "Conv" || fop == "Gemm" || fop == "MatMul";
      if (n.op_type() == "BatchNormalization" && linear) {
        fused = FuseBn(*first, n);
      } else if (n.op_type() == "Add" && fop == "MatMul") {
        fused = FuseMatMulAdd(*first, n);
      }
      if (!fused) continue;
      virtual_store_.push_back(std::move(*fused));
      const NodeProto* fp = &virtual_store_.back();
      std::vector<bool> isc;
      std::vector<std::string> names;
      for (const auto& i : fp->input()) {
        isc.push_back(ca.count(i) > 0);
        names.push_back(Canon(i));
      }
      a_index_[Key(fp->op_type(), isc, names)].push_back(fp);
      virtual_.insert(fp);
    }
  }

  static NodeProto Virtual(const std::string& op,
                           const std::vector<std::string>& ins,
                           const std::string& out,
                           const std::vector<AttributeProto>& attrs) {
    NodeProto node;
    node.set_op_type(op);
    for (const auto& i : ins) node.add_input(i);
    node.add_output(out);
    for (const auto& a : attrs) *node.add_attribute() = a;
    return node;
  }

  const Array* CA(const std::string& name) const {
    auto it = ca.find(name);
    return it == ca.end() ? nullptr : &it->second;
  }
  const Array* CB(const std::string& name) const {
    auto it = cb.find(name);
    return it == cb.end() ? nullptr : &it->second;
  }

  std::optional<NodeProto> FuseBn(const NodeProto& lin, const NodeProto& bn) {
    const Array* w = lin.input_size() > 1 ? CA(lin.input(1)) : nullptr;
    std::vector<const Array*> params;
    for (int k = 1; k < 5 && k < bn.input_size(); ++k) {
      params.push_back(CA(bn.input(k)));
    }
    if (w == nullptr ||
        std::any_of(params.begin(), params.end(),
                    [](const Array* p) { return p == nullptr; }) ||
        AttrInt(bn, "training_mode", 0)) {
      return std::nullopt;
    }
    if (params.size() != 4) {
      throw std::invalid_argument("not enough values to unpack");
    }
    const Nd scale = NdOf(*params[0]), beta = NdOf(*params[1]),
             mean = NdOf(*params[2]), var = NdOf(*params[3]);
    const double eps = AttrFloat(bn, "epsilon", 1e-5);
    const Nd s = Map2(scale, var, [eps](double sc, double v) {
      return sc / std::sqrt(v + eps);
    });
    const Nd wd = NdOf(*w);
    const int64_t nd = static_cast<int64_t>(wd.shape.size());
    Nd wf;
    int64_t nout = 0;
    const std::string& op = lin.op_type();
    const bool trans_b = AttrInt(lin, "transB", 0) != 0;
    if (op == "Conv") {
      std::vector<int64_t> shp = {-1};
      for (int64_t k = 1; k < nd; ++k) shp.push_back(1);
      wf = Times(wd, Reshape(s, shp));
      if (nd == 0) throw std::out_of_range("tuple index out of range");
      nout = wd.shape[0];
    } else if (op == "Gemm") {
      if (nd != 2) return std::nullopt;
      wf = Times(wd, Reshape(s, trans_b ? std::vector<int64_t>{-1, 1}
                                        : std::vector<int64_t>{1, -1}));
      nout = trans_b ? wd.shape[0] : wd.shape[1];
    } else {
      if (nd != 2) return std::nullopt;
      wf = Times(wd, Reshape(s, {1, -1}));
      nout = wd.shape[1];
    }
    Nd b{{nout}, std::vector<double>(nout, 0.0)};
    if (op == "Conv" && lin.input_size() > 2 && !lin.input(2).empty()) {
      if (const Array* bias = CA(lin.input(2))) b = NdOf(*bias);
    }
    if (op == "Gemm" && lin.input_size() > 2 && !lin.input(2).empty()) {
      Nd c = b;
      if (const Array* cc = CA(lin.input(2))) c = NdOf(*cc);
      const double gb = AttrFloat(lin, "beta", 1.0);
      b = BroadcastNd(Map1(c, [gb](double x) { return x * gb; }), {nout});
    }
    // (b - mean) * s + beta
    const Nd bf = Plus(Times(Minus(b, mean), s), beta);
    const std::string wn = bn.output(0) + "__fw", bnn = bn.output(0) + "__fb";
    ca[wn] = ToArray(wf);
    ca[bnn] = ToArray(bf);
    std::vector<AttributeProto> attrs;
    for (const auto& a : lin.attribute()) {
      if (a.name() != "beta") attrs.push_back(a);
    }
    if (op == "Gemm") {
      AttributeProto a;
      a.set_name("beta");
      a.set_type(AttributeProto::FLOAT);
      a.set_f(1.0f);
      attrs.push_back(a);
    }
    return Virtual(op == "MatMul" ? "Gemm" : op, {lin.input(0), wn, bnn},
                   bn.output(0), attrs);
  }

  std::optional<NodeProto> FuseMatMulAdd(const NodeProto& mm,
                                         const NodeProto& add) {
    if (mm.input_size() < 2 || add.input_size() < 2) {
      throw std::out_of_range("list index out of range");
    }
    const Array* w = CA(mm.input(1));
    const std::string other =
        add.input(0) == mm.output(0) ? add.input(1) : add.input(0);
    const Array* c = CA(other);
    if (w == nullptr || c == nullptr || w->shape.size() != 2 ||
        c->shape.size() > 1) {
      return std::nullopt;
    }
    return Virtual("Gemm", {mm.input(0), mm.input(1), other}, add.output(0),
                   {});
  }

  // ---- plumbing
  std::string Name(const std::string& tag) {
    ++k_;
    return "bd" + std::to_string(k_) + "_" + tag;
  }

  std::string Init(const Nd& arr, const std::string& tag) {
    const std::string name = Name(tag);
    inits.push_back(interval::TensorFromArray(ToArray(arr), name));
    return name;
  }

  std::string Input(const std::vector<int64_t>& shape, const Nd& lo,
                    const Nd& hi, const std::string& tag) {
    const std::string name = Name(tag);
    extra_inputs.push_back(
        {name, shape, BroadcastNd(lo, shape), BroadcastNd(hi, shape)});
    return name;
  }

  std::string Node(const std::string& op, const std::vector<std::string>& ins,
                   const std::string& tag,
                   const std::vector<AttributeProto>& attrs = {}) {
    const std::string out = Name(tag);
    NodeProto n;
    n.set_op_type(op);
    for (const auto& i : ins) n.add_input(i);
    n.add_output(out);
    for (const auto& a : attrs) *n.add_attribute() = a;
    nodes.push_back(std::move(n));
    return out;
  }

  static Iv Widen(const Nd& lo, const Nd& hi) {
    const Nd pad = Map2(lo, hi, [](double l, double h) {
      return kSlack * (std::fabs(l) + std::fabs(h)) + 1e-300;
    });
    return {Minus(lo, pad), Plus(hi, pad)};
  }

  // ---- interval arithmetic on the difference chain
  static Nd Fwd(const NodeProto& node, const Nd& x, const Nd& w) {
    const std::string& op = node.op_type();
    if (op == "Conv") {
      if (static_cast<int64_t>(x.shape.size()) - 2 != 2) {
        throw Lost("Conv with non-2D spatial dims");
      }
      Nd o;
      o.v = zonotope::Conv2D(x.v, x.shape, w.v, w.shape,
                             AttrInts(node, "strides", {1, 1}),
                             AttrInts(node, "pads", {0, 0, 0, 0}),
                             AttrInts(node, "dilations", {1, 1}),
                             AttrInt(node, "group", 1), &o.shape);
      return o;
    }
    if (op == "Gemm") {
      const Nd xa = AttrInt(node, "transA", 0) ? Transpose2(x) : x;
      const Nd wb = AttrInt(node, "transB", 0) ? Transpose2(w) : w;
      const double alpha = AttrFloat(node, "alpha", 1.0);
      return Map1(MatMulNd(xa, wb), [alpha](double v) { return alpha * v; });
    }
    return MatMulNd(x, w);
  }

  static Iv LinIv(const NodeProto& node, const Iv& iv, const Nd& w) {
    const Nd c = Map2(iv.first, iv.second,
                      [](double l, double h) { return (l + h) / 2.0; });
    const Nd r = Map2(iv.first, iv.second,
                      [](double l, double h) { return (h - l) / 2.0; });
    const Nd oc = Fwd(node, c, w);
    const Nd orad = Abs(Fwd(node, r, Abs(w)));
    return Widen(Minus(oc, orad), Plus(oc, orad));
  }

  // ---- chain emission
  ChainPtr AddTerms(const std::vector<std::pair<std::string, Iv>>& terms) {
    if (terms.empty()) return nullptr;
    std::string name = terms[0].first;
    Iv iv = terms[0].second;
    for (size_t t = 1; t < terms.size(); ++t) {
      name = Node("Add", {name, terms[t].first}, "sum");
      iv = {Plus(iv.first, terms[t].second.first),
            Plus(iv.second, terms[t].second.second)};
    }
    return std::make_shared<Chain>(Chain{name, iv.first, iv.second});
  }

  ChainPtr Linear(const NodeProto& nb, const NodeProto& na) {
    const std::string& op = nb.op_type();
    const std::string& xb = nb.input(0);
    const Array* wbp = CB(nb.input(1));
    const Array* wap = na.input_size() > 1 ? CA(na.input(1)) : nullptr;
    if (wbp == nullptr || wap == nullptr || wbp->shape != wap->shape) {
      throw Lost(op + " weights are not matching constants");
    }
    const Nd wb = NdOf(*wbp), wa = NdOf(*wap);
    auto dit = delta.find(xb);
    const ChainPtr d_in = dit == delta.end() ? nullptr : dit->second;
    const std::string a_in = amap.at(xb);
    std::vector<std::pair<std::string, Iv>> terms;
    std::vector<AttributeProto> attrs;
    for (const auto& a : na.attribute()) {
      if (op != "Gemm" || a.name() != "beta") attrs.push_back(a);
    }
    if (d_in) {
      const std::string wn = Init(wb, "W");
      const std::string out = Node(op, {d_in->name, wn}, "lin_d", attrs);
      terms.emplace_back(out, LinIv(na, {d_in->lo, d_in->hi}, wb));
    }
    const Nd dw = Minus(wa, wb);
    if (AnyNonZero(dw)) {
      auto ai = IvOf(ia, a_in);
      if (!ai) throw Lost("no interval for " + PyRepr(a_in));
      refs.insert(a_in);
      const std::string wn = Init(dw, "dW");
      const std::string out = Node(op, {a_in, wn}, "lin_w", attrs);
      terms.emplace_back(out, LinIv(na, *ai, dw));
    }
    std::optional<Nd> db;
    auto opt_in = [](const NodeProto& n, int k) -> std::string {
      return n.input_size() > k ? n.input(k) : std::string();
    };
    if (op == "Conv") {
      const std::string an = opt_in(na, 2), bnm = opt_in(nb, 2);
      const Array* ba = an.empty() ? nullptr : CA(an);
      const Array* bb = bnm.empty() ? nullptr : CB(bnm);
      if (ba != nullptr || bb != nullptr) {
        const int64_t m = wa.shape.at(0);
        const Nd z{{m}, std::vector<double>(m, 0.0)};
        Nd d = Minus(ba ? NdOf(*ba) : z, bb ? NdOf(*bb) : z);
        std::vector<int64_t> shp = {1, -1};
        for (size_t k = 2; k < wa.shape.size(); ++k) shp.push_back(1);
        db = Reshape(d, shp);
      }
    } else if (op == "Gemm") {
      const std::string an = opt_in(na, 2), bnm = opt_in(nb, 2);
      const Array* ca_ = an.empty() ? nullptr : CA(an);
      const Array* cb_ = bnm.empty() ? nullptr : CB(bnm);
      if (ca_ != nullptr || cb_ != nullptr) {
        std::vector<int64_t> shape;
        if (ca_ && cb_) {
          shape = BroadcastShape(ca_->shape, cb_->shape);
        } else {
          shape = ca_ ? ca_->shape : cb_->shape;
        }
        const Nd z{shape, std::vector<double>(Prod(shape), 0.0)};
        const double beta = AttrFloat(na, "beta", 1.0);
        db = Map1(Minus(ca_ ? NdOf(*ca_) : z, cb_ ? NdOf(*cb_) : z),
                  [beta](double v) { return beta * v; });
      }
    }
    if (db && AnyNonZero(*db)) {
      const std::string cn = Init(*db, "db");
      if (!terms.empty()) {
        std::string name = terms[0].first;
        Iv iv = terms[0].second;
        for (size_t t = 1; t < terms.size(); ++t) {
          name = Node("Add", {name, terms[t].first}, "sum");
          iv = {Plus(iv.first, terms[t].second.first),
                Plus(iv.second, terms[t].second.second)};
        }
        const std::string shifted = Node("Add", {name, cn}, "bias");
        const Nd d =
            BroadcastNd(*db, BroadcastShape(iv.first.shape, db->shape));
        return std::make_shared<Chain>(
            Chain{shifted, Plus(iv.first, d), Plus(iv.second, d)});
      }
      return ConstChain(*db, na.output(0));
    }
    return AddTerms(terms);
  }

  ChainPtr ConstChain(const Nd& arr, const std::string& a_out) {
    auto iv = IvOf(ia, a_out);
    if (!iv) throw Lost("no shape for " + PyRepr(a_out));
    const Nd full = BroadcastNd(arr, iv->first.shape);
    return std::make_shared<Chain>(Chain{Init(full, "const"), full, full});
  }

  void Slopes(const std::string& kind, const NodeProto& node, const Nd& lo,
              const Nd& hi, Nd* m_lo, Nd* m_hi) const {
    if (kind == "Relu") {
      *m_lo = Map1(lo, [](double l) { return l >= 0 ? 1.0 : 0.0; });
      *m_hi = Map2(hi, lo, [](double h, double) { return h <= 0 ? 0.0 : 1.0; });
      return;
    }
    if (kind == "Clip") {
      const Array* lo_c = node.input_size() > 1 && !node.input(1).empty()
                              ? CA(node.input(1))
                              : nullptr;
      const Array* hi_c = node.input_size() > 2 && !node.input(2).empty()
                              ? CA(node.input(2))
                              : nullptr;
      auto first = [](const Array* a) {
        const auto v = a->AsDouble();
        if (v.empty()) throw std::out_of_range("index 0 is out of bounds");
        return v[0];
      };
      const double mn = lo_c == nullptr ? -kInf : first(lo_c);
      const double mx = hi_c == nullptr ? kInf : first(hi_c);
      *m_lo = Map2(lo, hi, [mn, mx](double l, double h) {
        return (l >= mn && h <= mx) ? 1.0 : 0.0;
      });
      *m_hi = Map2(lo, hi, [mn, mx](double l, double h) {
        return (h <= mn || l >= mx) ? 0.0 : 1.0;
      });
      return;
    }
    double (*d)(double) = kind == "Sigmoid" ? SigmoidD : TanhD;
    const double peak = d(0.0);
    const Nd dl = Map1(lo, d), dh = Map1(hi, d);
    *m_hi = Map3(lo, hi, Max(dl, dh), [peak](double l, double h, double m) {
      return (l < 0 && h > 0) ? peak : m;
    });
    *m_lo = Min(dl, dh);
  }

  ChainPtr Paired(const NodeProto& nb, const NodeProto& na) {
    const std::string& op = nb.op_type();
    const std::string& xb = nb.input(0);
    auto dit = delta.find(xb);
    const ChainPtr d = dit == delta.end() ? nullptr : dit->second;
    const std::string a_pre = amap.at(xb);
    if (!d) return nullptr;
    auto ia_ = IvOf(ia, a_pre), ib_ = IvOf(ib, xb);
    if (!ia_ || !ib_) throw Lost("no interval for a pre-activation");
    const Nd &la = ia_->first, &ua = ia_->second;
    const Nd &lb = ib_->first, &ub = ib_->second;
    Nd la2 = Max(la, Plus(lb, d->lo)), ua2 = Min(ua, Plus(ub, d->hi));
    Nd lb2 = Max(lb, Minus(la, d->hi)), ub2 = Min(ub, Minus(ua, d->lo));
    const auto gt = [](double x, double y) { return x > y ? 1.0 : 0.0; };
    if (AnyNonZero(Map2(la2, ua2, gt)) || AnyNonZero(Map2(lb2, ub2, gt))) {
      la2 = la;
      ua2 = ua;
      lb2 = lb;
      ub2 = ub;
    }
    const Nd lo_u = Min(la2, lb2), hi_u = Max(ua2, ub2);
    Nd m_lo, m_hi;
    Slopes(op, na, lo_u, hi_u, &m_lo, &m_hi);
    const Nd mid =
        Map2(m_lo, m_hi, [](double l, double h) { return (l + h) / 2.0; });
    const Nd w =
        Map2(m_lo, m_hi, [](double l, double h) { return (h - l) / 2.0; });
    const Nd dmax = Max(Abs(d->lo), Abs(d->hi));
    const Nd rad = Map2(w, dmax, [](double ww, double dm) {
      return ww * dm * (1.0 + kSlack) + 1e-300 * (ww > 0 ? 1.0 : 0.0);
    });
    const std::string mn = Init(mid, "m");
    std::string scaled = Node("Mul", {d->name, mn}, "pair_m");
    const Nd mlo = Times(mid, d->lo), mhi = Times(mid, d->hi);
    Nd lo = Min(mlo, mhi), hi = Max(mlo, mhi);
    if (AnyOf(rad, [](double x) { return x > 0; })) {
      const std::string en = Input(rad.shape, Neg(rad), rad, "pair_e");
      scaled = Node("Add", {scaled, en}, "pair_x");
      lo = Minus(lo, rad);
      hi = Plus(hi, rad);
    }
    auto wd = Widen(lo, hi);
    return std::make_shared<Chain>(Chain{scaled, wd.first, wd.second});
  }

  ChainPtr BoxChain(const std::string& a_out, const std::string& b_out,
                    const std::string& why) {
    auto ia_ = IvOf(ia, a_out), ib_ = IvOf(ib, b_out);
    if (!ia_ || !ib_) throw Lost("no interval for the box fallback");
    const Nd lo = Minus(ia_->first, ib_->second);
    const Nd hi = Minus(ia_->second, ib_->first);
    Note("precision lost at " + why + ": independent interval box");
    const std::string name = Input(lo.shape, lo, hi, "box");
    return std::make_shared<Chain>(Chain{name, lo, hi});
  }

  // ---- main loop
  void NodeB(const NodeProto& nb) {
    const std::string& out_b = nb.output(0);
    std::vector<std::string> ins(nb.input().begin(), nb.input().end());
    std::vector<std::string> noise_ins;
    for (const auto& x : ins) {
      if (noise.count(x)) noise_ins.push_back(x);
    }
    if (nb.op_type() == "Add" && noise_ins.size() == 1) {
      if (ins.size() < 2) throw std::out_of_range("list index out of range");
      const std::string other = ins[1] == noise_ins[0] ? ins[0] : ins[1];
      if (!amap.count(other)) throw Lost("noise added to an unaligned tensor");
      const std::string& e = noise_ins[0];
      const ChainPtr d = delta.at(other);
      auto rit = ranges_.find(e);
      if (rit == ranges_.end()) throw Lost("noise input without a range");
      const Nd elo = NdOf(rit->second.first), ehi = NdOf(rit->second.second);
      const auto shape = BroadcastShape(elo.shape, ehi.shape);
      std::string name;
      Nd lo, hi;
      if (!d) {
        name = Node("Neg", {e}, "noise");
        lo = Neg(BroadcastNd(ehi, shape));
        hi = Neg(BroadcastNd(elo, shape));
      } else {
        name = Node("Sub", {d->name, e}, "noise");
        lo = Minus(d->lo, ehi);
        hi = Minus(d->hi, elo);
      }
      amap[out_b] = amap.at(other);
      delta[out_b] = std::make_shared<Chain>(Chain{name, lo, hi});
      return;
    }
    if (nb.op_type() == "Identity") {
      if (ins.empty()) throw std::out_of_range("list index out of range");
      if (!amap.count(ins[0])) throw Lost("Identity of an unaligned tensor");
      amap[out_b] = amap.at(ins[0]);
      delta[out_b] = delta.at(ins[0]);
      return;
    }
    std::vector<bool> is_const;
    for (const auto& x : ins) is_const.push_back(cb.count(x) > 0);
    for (size_t i = 0; i < ins.size(); ++i) {
      if (!ins[i].empty() && !is_const[i] && !amap.count(ins[i])) {
        throw Lost("input is not aligned");
      }
    }
    std::vector<std::string> key_names;
    for (const auto& x : ins) {
      auto it = amap.find(x);
      key_names.push_back(x.empty() || it == amap.end() ? x : it->second);
    }
    const auto key = Key(nb.op_type(), is_const, key_names);
    auto kit = a_index_.find(key);
    const NodeProto* na = Pick(
        kit == a_index_.end() ? std::vector<const NodeProto*>{} : kit->second,
        nb);
    if (na == nullptr) throw Lost("no matching node in the original graph");
    const std::string& out_a = na->output(0);
    ChainPtr chain = Rule(nb, *na, is_const);
    if (chain) {
      auto ia_ = IvOf(ia, out_a), ib_ = IvOf(ib, out_b);
      if (ia_ && ib_ && ia_->first.shape == chain->lo.shape) {
        chain->lo = Max(chain->lo, Minus(ia_->first, ib_->second));
        chain->hi = Min(chain->hi, Minus(ia_->second, ib_->first));
        chain->hi = Max(chain->hi, chain->lo);
      }
    }
    amap[out_b] = out_a;
    delta[out_b] = chain;
  }

  const NodeProto* Pick(const std::vector<const NodeProto*>& cands,
                        const NodeProto& nb) const {
    std::vector<const NodeProto*> real_c, fused;
    for (const auto* c : cands) {
      (virtual_.count(c) ? fused : real_c).push_back(c);
    }
    bool keeps_split = false;
    auto it = b_consumers_.find(nb.output(0));
    if (it != b_consumers_.end()) {
      for (const auto& op : it->second) {
        keeps_split = keeps_split || op == "BatchNormalization" || op == "Add";
      }
    }
    std::vector<const NodeProto*> order;
    if (keeps_split || fused.empty()) {
      order = real_c;
      order.insert(order.end(), fused.begin(), fused.end());
    } else {
      order = fused;
      order.insert(order.end(), real_c.begin(), real_c.end());
    }
    for (const auto* c : order) {
      if (SameAttrs(*c, nb)) return c;
    }
    return nullptr;
  }

  bool SameAttrs(const NodeProto& na, const NodeProto& nb) const {
    if (!virtual_.count(&na)) return AttrSig(na) == AttrSig(nb);
    std::map<std::string, AttrVal> defaults;
    if (nb.op_type() == "Gemm") {
      AttrVal one, zero;
      one.kind = AttrVal::kFloat;
      one.f = 1.0;
      zero.kind = AttrVal::kInt;
      zero.i = 0;
      defaults = {
          {"alpha", one}, {"beta", one}, {"transA", zero}, {"transB", zero}};
    }
    const auto da = AttrDict(na), db = AttrDict(nb);
    std::set<std::string> keys;
    for (const auto& [k, v] : da) keys.insert(k);
    for (const auto& [k, v] : db) keys.insert(k);
    auto get = [&](const std::map<std::string, AttrVal>& d,
                   const std::string& k) -> std::optional<AttrVal> {
      auto it = d.find(k);
      if (it != d.end()) return it->second;
      auto dt = defaults.find(k);
      if (dt != defaults.end()) return dt->second;
      return std::nullopt;
    };
    for (const auto& k : keys) {
      const auto x = get(da, k), y = get(db, k);
      if (x.has_value() != y.has_value()) return false;
      if (x && !(*x == *y)) return false;
    }
    return true;
  }

  ChainPtr Rule(const NodeProto& nb, const NodeProto& na,
                const std::vector<bool>& is_const) {
    const std::string& op = nb.op_type();
    const std::vector<std::string> ins(nb.input().begin(), nb.input().end());
    const std::string& out_b = nb.output(0);
    const std::string& out_a = na.output(0);
    // identical op on identical tensors with identical constants
    bool same = true;
    for (size_t i = 0; i < ins.size(); ++i) {
      if (!ins[i].empty() && !is_const[i]) {
        auto it = delta.find(ins[i]);
        if (it != delta.end() && it->second) same = false;
      }
    }
    if (same) {
      bool consts_equal = true;
      const size_t n = std::min<size_t>(ins.size(), na.input_size());
      for (size_t i = 0; i < n; ++i) {
        if (ins[i].empty() || !is_const[i]) continue;
        const Array* a = CA(na.input(static_cast<int>(i)));
        if (a == nullptr || !ArrayEqual(*a, cb.at(ins[i]))) {
          consts_equal = false;
          break;
        }
      }
      if (consts_equal) return nullptr;
    }
    auto c0 = [&]() {
      if (is_const.empty()) throw std::out_of_range("list index out of range");
      return static_cast<bool>(is_const[0]);
    };
    if ((op == "Conv" || op == "Gemm" || op == "MatMul") && ins.size() >= 2 &&
        is_const[1] && !c0()) {
      return Linear(nb, na);
    }
    if ((op == "Relu" || op == "Clip" || op == "Sigmoid" || op == "Tanh") &&
        !c0()) {
      return Paired(nb, na);
    }
    if ((op == "Add" || op == "Sub") && ins.size() == 2) {
      return AddSub(nb, na, is_const);
    }
    if (op == "Mul" && ins.size() == 2 &&
        std::count(is_const.begin(), is_const.end(), true) == 1) {
      return Mul(nb, na, is_const);
    }
    if (op == "MaxPool" && !c0()) {
      const ChainPtr d = delta.at(ins[0]);
      if (!d) return nullptr;
      const Nd dmax = Max(Abs(d->lo), Abs(d->hi));
      const Nd m = NdOf(RunNode(na, {ToArray(dmax)}, opset_).at(0));
      const std::string name = Input(m.shape, Neg(m), m, "pool");
      return std::make_shared<Chain>(Chain{name, Neg(m), m});
    }
    static const std::set<std::string> kStructural = {
        "Flatten",   "Reshape",     "Transpose",         "Squeeze",
        "Unsqueeze", "AveragePool", "GlobalAveragePool", "Slice"};
    if (kStructural.count(op) && !c0()) {
      const ChainPtr d = delta.at(ins[0]);
      if (!d) return nullptr;
      std::vector<std::string> extra;
      for (size_t i = 1; i < ins.size(); ++i) {
        if (!ins[i].empty()) extra.push_back(ins[i]);
      }
      for (const auto& x : extra) {
        if (!cb.count(x)) throw Lost("shape operand is not constant");
      }
      std::vector<Array> arrs;
      for (const auto& x : extra) arrs.push_back(cb.at(x));
      std::vector<Array> in_lo = {ToArray(d->lo)}, in_hi = {ToArray(d->hi)};
      in_lo.insert(in_lo.end(), arrs.begin(), arrs.end());
      in_hi.insert(in_hi.end(), arrs.begin(), arrs.end());
      const Nd lo = NdOf(RunNode(na, in_lo, opset_).at(0));
      const Nd hi = NdOf(RunNode(na, in_hi, opset_).at(0));
      std::vector<std::string> names = {d->name};
      for (const auto& a : arrs) {
        const std::string nm = Name("shape");
        inits.push_back(interval::TensorFromArray(a, nm));
        names.push_back(nm);
      }
      std::vector<AttributeProto> attrs(na.attribute().begin(),
                                        na.attribute().end());
      return std::make_shared<Chain>(
          Chain{Node(op, names, "str", attrs), lo, hi});
    }
    return BoxChain(out_a, out_b, op);
  }

  ChainPtr AddSub(const NodeProto& nb, const NodeProto& na,
                  const std::vector<bool>& is_const) {
    const std::string& op = nb.op_type();
    const std::string &x0 = nb.input(0), &x1 = nb.input(1);
    if (!is_const[0] && !is_const[1]) {
      const ChainPtr d0 = delta.at(x0), d1 = delta.at(x1);
      if (!d0 && !d1) return nullptr;
      if (!d1) return d0;
      if (!d0) {
        if (op == "Add") return d1;
        const std::string name = Node("Neg", {d1->name}, "neg");
        return std::make_shared<Chain>(Chain{name, Neg(d1->hi), Neg(d1->lo)});
      }
      std::string lower = op == "Add" ? "add" : "sub";
      const std::string name = Node(op, {d0->name, d1->name}, lower);
      if (op == "Add") {
        return std::make_shared<Chain>(
            Chain{name, Plus(d0->lo, d1->lo), Plus(d0->hi, d1->hi)});
      }
      return std::make_shared<Chain>(
          Chain{name, Minus(d0->lo, d1->hi), Minus(d0->hi, d1->lo)});
    }
    if (is_const[0] && is_const[1]) throw Lost("constant node");
    const int t = is_const[1] ? 0 : 1, c = is_const[1] ? 1 : 0;
    const std::string& xt = nb.input(t);
    const std::string& xc = nb.input(c);
    const Array* ac = na.input_size() > c ? CA(na.input(c)) : nullptr;
    const Array* bc = CB(xc);
    if (ac == nullptr || bc == nullptr) {
      throw Lost("constant operand missing in one model");
    }
    const ChainPtr d = delta.at(xt);
    const Nd dc = Minus(NdOf(*ac), NdOf(*bc));
    Nd shift;
    double dsign = 1.0;
    if (t == 0) {
      shift = op == "Add" ? dc : Neg(dc);
    } else {
      shift = dc;
      dsign = op == "Add" ? 1.0 : -1.0;
    }
    const bool has_shift = AnyNonZero(shift);
    if (!d && !has_shift) return nullptr;
    if (!d) return ConstChain(shift, na.output(0));
    std::string name = d->name;
    Nd lo = d->lo, hi = d->hi;
    if (dsign < 0) {
      name = Node("Neg", {name}, "neg");
      lo = Neg(d->hi);
      hi = Neg(d->lo);
    }
    if (has_shift) {
      const std::string cn = Init(shift, "c");
      name = Node("Add", {name, cn}, "shift");
      lo = Plus(lo, shift);
      hi = Plus(hi, shift);
    }
    return std::make_shared<Chain>(Chain{name, lo, hi});
  }

  ChainPtr Mul(const NodeProto& nb, const NodeProto& na,
               const std::vector<bool>& is_const) {
    const int t = is_const[1] ? 0 : 1, c = is_const[1] ? 1 : 0;
    const std::string& xt = nb.input(t);
    const Array* cbp = CB(nb.input(c));
    const Array* cap = na.input_size() > c ? CA(na.input(c)) : nullptr;
    if (cbp == nullptr || cap == nullptr) {
      throw Lost("Mul constant missing in one model");
    }
    const ChainPtr d = delta.at(xt);
    const Nd cbv = NdOf(*cbp), cav = NdOf(*cap);
    std::vector<std::pair<std::string, Iv>> terms;
    if (d) {
      const std::string cn = Init(cbv, "c");
      const std::string name = Node("Mul", {d->name, cn}, "mul_d");
      const Nd p = Times(d->lo, cbv), q = Times(d->hi, cbv);
      terms.emplace_back(name, Iv{Min(p, q), Max(p, q)});
    }
    const Nd dc = Minus(cav, cbv);
    if (AnyNonZero(dc)) {
      const std::string a_in = amap.at(xt);
      auto ai = IvOf(ia, a_in);
      if (!ai) throw Lost("no interval for " + PyRepr(a_in));
      refs.insert(a_in);
      const std::string dn = Init(dc, "dc");
      const std::string name = Node("Mul", {a_in, dn}, "mul_c");
      const Nd p = Times(ai->first, dc), q = Times(ai->second, dc);
      terms.emplace_back(name, Iv{Min(p, q), Max(p, q)});
    }
    return AddTerms(terms);
  }

  const Ranges& ranges_;
  std::vector<std::string>* notes_;
  int64_t opset_ = 1;
  int64_t k_ = 0;
  std::unordered_map<std::string, std::string> alias_;
  std::deque<NodeProto> virtual_store_;
  std::set<const NodeProto*> virtual_;
  std::unordered_map<std::string, std::vector<const NodeProto*>> a_index_;
  std::unordered_map<std::string, std::vector<std::string>> b_consumers_;
};

onnx::ValueInfoProto DoubleInfo(const std::string& name,
                                const std::vector<int64_t>& shape) {
  onnx::ValueInfoProto vi;
  vi.set_name(name);
  auto* tt = vi.mutable_type()->mutable_tensor_type();
  tt->set_elem_type(TensorProto::DOUBLE);
  auto* sh = tt->mutable_shape();
  for (int64_t d : shape) sh->add_dim()->set_dim_value(d);
  return vi;
}

// _model_graph: the float graph (only what the chain reads) plus the chain.
ModelProto ModelGraph(const Builder& b, const ModelProto& orig,
                      const std::vector<ChainPtr>& chains,
                      const Ranges& ranges) {
  const auto& g = orig.graph();
  std::unordered_map<std::string, const NodeProto*> prod;
  for (const auto& n : g.node()) {
    for (const auto& o : n.output()) {
      if (!o.empty()) prod[o] = &n;
    }
  }
  std::vector<const NodeProto*> need;
  std::unordered_set<std::string> seen;
  std::set<std::string> consts_needed;
  std::function<void(const std::string&)> visit = [&](const std::string& t) {
    if (seen.count(t)) return;
    seen.insert(t);
    auto it = prod.find(t);
    if (it == prod.end()) {
      consts_needed.insert(t);
      return;
    }
    for (const auto& x : it->second->input()) {
      if (!x.empty()) visit(x);
    }
    need.push_back(it->second);
  };
  for (const auto& t : b.refs) visit(t);
  std::unordered_map<std::string, const TensorProto*> inits;
  for (const auto& t : g.initializer()) inits[t.name()] = &t;
  std::unordered_map<std::string, const onnx::ValueInfoProto*> a_inputs;
  for (const auto& i : g.input()) a_inputs[i.name()] = &i;
  std::set<std::string> init_names = consts_needed;
  for (const auto* n : need) {
    for (const auto& x : n->input()) {
      if (!x.empty() && inits.count(x)) init_names.insert(x);
    }
  }
  ModelProto model;
  auto* mg = model.mutable_graph();
  mg->set_name("backward_diff");
  for (const auto* n : need) *mg->add_node() = *n;
  for (const auto& n : b.nodes) *mg->add_node() = n;
  std::vector<TensorProto> new_inits;
  for (const auto& name : init_names) {
    auto it = inits.find(name);
    if (it == inits.end()) continue;
    Array arr = TensorToArray(*it->second);
    if (arr.is_float()) arr.dtype = TensorProto::DOUBLE;
    new_inits.push_back(interval::TensorFromArray(arr, name));
  }
  std::set<std::string> have;
  auto input_dims = [](const onnx::ValueInfoProto& vi) {
    std::vector<int64_t> s;
    for (const auto& d : vi.type().tensor_type().shape().dim()) {
      s.push_back(d.dim_value());
    }
    return s;
  };
  for (const auto& name : consts_needed) {
    auto it = a_inputs.find(name);
    if (it != a_inputs.end() && !inits.count(name)) {
      *mg->add_input() = DoubleInfo(name, input_dims(*it->second));
      have.insert(name);
    }
  }
  for (const auto& e : b.extra_inputs) {
    *mg->add_input() = DoubleInfo(e.name, e.shape);
    have.insert(e.name);
  }
  std::unordered_set<std::string> used_chain;
  for (const auto& n : b.nodes) {
    for (const auto& x : n.input()) used_chain.insert(x);
  }
  for (const auto& vi : g.input()) {
    const std::string& name = vi.name();
    if ((used_chain.count(name) || consts_needed.count(name)) &&
        !inits.count(name) && !have.count(name)) {
      *mg->add_input() = DoubleInfo(name, input_dims(vi));
      have.insert(name);
    }
  }
  for (const auto& name : b.noise) {
    if (used_chain.count(name) && !have.count(name)) {
      const auto& r = ranges.at(name);
      *mg->add_input() =
          DoubleInfo(name, BroadcastShape(r.first.shape, r.second.shape));
      have.insert(name);
    }
  }
  for (const auto& ch : chains)
    *mg->add_output() = DoubleInfo(ch->name, ch->lo.shape);
  for (auto& t : new_inits) *mg->add_initializer() = std::move(t);
  for (const auto& t : b.inits) *mg->add_initializer() = t;
  for (const auto& op : orig.opset_import()) *model.add_opset_import() = op;
  model.set_ir_version(orig.ir_version());
  return model;
}

// _interval_difference
std::optional<Nd> IntervalDifference(const interval::Result& ia,
                                     const interval::Result& ib,
                                     const std::string& name) {
  const interval::Interval* a = ia.Find(name);
  const interval::Interval* b = ib.Find(name);
  if (a == nullptr || b == nullptr) return std::nullopt;
  const Nd a0 = NdOf(*a->lo), a1 = NdOf(*a->hi);
  const Nd b0 = NdOf(*b->lo), b1 = NdOf(*b->hi);
  return Max(Abs(Minus(a0, b1)), Abs(Minus(a1, b0)));
}

Nd RefMin(const interval::Result& ib, const std::string& o) {
  const interval::Interval* iv = ib.Find(o);
  if (iv == nullptr) return Scalar(0.0);
  return Max(Scalar(0.0), Max(NdOf(*iv->lo), Neg(NdOf(*iv->hi))));
}

}  // namespace

GraphResult BuildGraph(const ModelProto& orig, const ModelProto& converted,
                       const Ranges& ranges,
                       const std::optional<std::vector<std::string>>& outputs) {
  GraphResult res;
  std::vector<std::string> names;
  for (const auto& o : orig.graph().output()) names.push_back(o.name());
  {
    std::vector<std::string> nb;
    for (const auto& o : converted.graph().output()) nb.push_back(o.name());
    if (names != nb) throw std::invalid_argument("graph outputs differ");
  }
  if (outputs) names = *outputs;
  res.outputs = names;
  auto all_unbounded = [&](const std::string& note) {
    for (const auto& o : names) {
      res.max_abs[o] = Array::Double({}, {kInf});
      res.ref_min_abs[o] = Array::Double({}, {0.0});
    }
    res.notes.push_back(note);
    return res;
  };
  const auto used = UsedInputs(orig);
  std::vector<std::string> missing;
  for (const auto& n : RealInputs(orig)) {
    if (!ranges.count(n) && used.count(n)) missing.push_back(n);
  }
  if (!missing.empty()) {
    return all_unbounded("unbounded input: " + PyStrList(missing) +
                         " have no range");
  }
  {
    const auto rb = RealInputs(converted);
    const std::set<std::string> in_b(rb.begin(), rb.end());
    for (const auto& n : RealInputs(orig)) {
      if (!in_b.count(n)) continue;
      auto it = ranges.find(n);
      if (it == ranges.end()) {
        throw std::invalid_argument("input " + PyRepr(n) + " has no range");
      }
      if (!AllFinite(NdOf(it->second.first)) ||
          !AllFinite(NdOf(it->second.second))) {
        return all_unbounded("unbounded input: " + n);
      }
    }
  }
  std::vector<std::string>& notes = res.notes;
  std::unique_ptr<Builder> bp;
  try {
    bp = std::make_unique<Builder>(orig, converted, ranges, &notes);
    bp->Run();
  } catch (const std::exception& e) {
    notes.push_back("backward engine failed (" + TypeName(e) + ": " + e.what() +
                    "); interval difference used");
    interval::Options opts;
    for (const auto& [k, v] : ranges) opts.input_ranges[k] = v;
    const auto ia = interval::Propagate(orig, opts);
    const auto ib = interval::Propagate(converted, opts);
    for (const auto& o : names) {
      auto d = IntervalDifference(ia, ib, o);
      res.max_abs[o] = d ? ToArray(*d) : Array::Double({}, {kInf});
      res.ref_min_abs[o] = ToArray(RefMin(ib, o));
    }
    return res;
  }
  Builder& b = *bp;
  for (const auto& item : b.lost) notes.push_back("alignment lost at " + item);
  std::vector<ChainPtr> chains;
  for (const auto& o : names) {
    const Nd ref = RefMin(b.ib, o);
    res.ref_min_abs[o] = ToArray(ref);
    auto dit = b.delta.find(o);
    auto ait = b.amap.find(o);
    if (ait != b.amap.end() && ait->second == b.Canon(o) &&
        dit != b.delta.end()) {
      const ChainPtr& ch = dit->second;
      if (!ch) {
        res.max_abs[o] = ToArray(Map1(ref, [](double) { return 0.0; }));
        continue;
      }
      if (!AllFinite(ch->lo) || !AllFinite(ch->hi)) {
        res.max_abs[o] = ToArray(Map1(ch->lo, [](double) { return kInf; }));
        continue;
      }
      chains.push_back(ch);
      res.aligned.emplace_back(o, ch->name);
      res.chain_bounds[o] = {ToArray(ch->lo), ToArray(ch->hi)};
      continue;
    }
    auto d = IntervalDifference(b.ia, b.ib, o);
    res.max_abs[o] = d ? ToArray(*d) : Array::Double({}, {kInf});
    notes.push_back("output " + o +
                    ": not aligned, independent interval difference used");
  }
  for (const auto& name : b.ia.order) {
    const interval::Interval* v = b.ia.Find(name);
    if (v != nullptr) {
      res.max_interval_elements =
          std::max(res.max_interval_elements, v->lo->size());
    }
  }
  if (!chains.empty()) {
    res.model = ModelGraph(b, orig, chains, ranges);
    for (const auto& e : b.extra_inputs) {
      res.extra_ranges.push_back({e.name, {ToArray(e.lo), ToArray(e.hi)}});
    }
  }
  return res;
}

}  // namespace backward_diff

// ===========================================================================
// registration
// ===========================================================================

namespace {

// Ranges: the first model's annotations, then the scalar input_ranges option.
zonotope::Ranges OptionRanges(const PassArgs& a) {
  zonotope::Ranges r;
  for (const auto& [k, v] : a.GetRangeMapF64("input_ranges")) {
    r[k] = {Array::Double({}, {v.first}), Array::Double({}, {v.second})};
  }
  return r;
}

void ZonotopeOptions(const PassArgs& a, zonotope::PropagateOptions* o) {
  o->input_ranges = OptionRanges(a);
  o->max_symbols = a.GetInt("max_symbols");
  o->box_inputs = a.GetStringList("box_inputs");
  if (a.Has("box_fresh")) o->box_fresh = a.GetBool("box_fresh");
}

std::vector<PassOptionSpec> CommonOptions() {
  return {
      Opt("input_ranges", PassOptionType::kRangeMap, "{}",
          "{input: [lo, hi]} scalar boxes, merged over the (first) model's "
          "onnxsim.range.* annotations (which may hold per-element arrays)"),
      OptInt("max_symbols", zonotope::kDefaultMaxSymbols,
             "generator cap per tensor before the sound consolidation step"),
      Opt("box_inputs", PassOptionType::kStringList, "[]",
          "graph inputs (names or fnmatch patterns) carried as per-element "
          "radii (the box part) instead of dense symbols"),
      Opt("box_fresh", PassOptionType::kBool, "null",
          "put relaxation errors / interval fallbacks into the box part "
          "(default: box_inputs is non-empty)"),
  };
}

TensorProto Named(const Array& a, const std::string& name) {
  return interval::TensorFromArray(a, name);
}

json::Value StatsJson(const zonotope::Stats& s) {
  return json::Value::Object({
      {"max_symbols", json::Value::Int(s.max_symbols)},
      {"max_generator_elements", json::Value::Int(s.max_generator_elements)},
      {"max_box_elements", json::Value::Int(s.max_box_elements)},
      {"tensors", json::Value::Int(s.tensors)},
  });
}

json::Value StrList(const std::vector<std::string>& v) {
  std::vector<json::Value> out;
  for (const auto& s : v) out.push_back(json::Value::String(s));
  return json::Value::Array(std::move(out));
}

json::Value IntList(const std::vector<int64_t>& v) {
  std::vector<json::Value> out;
  for (int64_t x : v) out.push_back(json::Value::Int(x));
  return json::Value::Array(std::move(out));
}

}  // namespace

void RegisterZonotopePasses() {
  {
    PassInfo p;
    p.name = "zonotope_propagate";
    p.category = "analysis";
    p.description =
        "Zonotope (affine-arithmetic, DeepZ) propagation of the input box "
        "through the model: every tensor an affine form over shared noise "
        "symbols, so correlated structure stays exact; Relu / Sigmoid / Tanh "
        "are relaxed soundly, an op without a rule is boxed by interval "
        "propagation. Every graph input needs a finite range with a static "
        "shape. Returns a model of initializers: c:<name> / rad:<name> (DOUBLE "
        "centre and radius of a zonotope tensor: bounds are c -+ (rad + "
        "1e-9*(|c| + rad))) and pt:<name> (a constant, in its dtype). info: "
        "{tensors: [[name, kind, meta]] in order (kind const / init (the "
        "model's own initializer, not repeated) / zono (meta {symbols, box}) "
        "/ top (meta: shape or null)), notes, stats}. Port of "
        "onnxsim/zonotope.py propagate.";
    p.options = CommonOptions();
    p.run = [](const PassArgs& a) {
      zonotope::PropagateOptions o;
      ZonotopeOptions(a, &o);
      const auto r = zonotope::Propagate(a.model(0), o);
      PassResult res;
      ModelProto out;
      out.set_ir_version(8);
      auto* g = out.mutable_graph();
      g->set_name("zonotope");
      std::unordered_set<std::string> inits;
      for (const auto& t : a.model(0).graph().initializer()) {
        inits.insert(t.name());
      }
      std::vector<json::Value> tensors;
      for (const auto& name : r.order) {
        const auto& v = r.tensors.at(name);
        json::Value meta = json::Value::Null();
        std::string kind;
        if (v.kind == zonotope::Value::Kind::kZono) {
          kind = "zono";
          *g->add_initializer() =
              Named(Array::Double(v.z->shape, v.z->c), "c:" + name);
          *g->add_initializer() =
              Named(Array::Double(v.z->shape, v.z->Radius()), "rad:" + name);
          meta = json::Value::Object(
              {{"symbols", json::Value::Int(v.z->num_symbols())},
               {"box", json::Value::Bool(v.z->r.has_value())}});
        } else if (v.kind == zonotope::Value::Kind::kTop) {
          kind = "top";
          if (v.top_shape) meta = IntList(*v.top_shape);
        } else {
          // an initializer that was never overwritten travels by name
          bool own = false;
          if (inits.count(name)) {
            for (const auto& t : a.model(0).graph().initializer()) {
              if (t.name() == name) {
                own = backward_diff::ArrayEqual(TensorToArray(t), v.a) &&
                      TensorToArray(t).dtype == v.a.dtype;
              }
            }
          }
          kind = own ? "init" : "const";
          if (!own) *g->add_initializer() = Named(v.a, "pt:" + name);
        }
        tensors.push_back(json::Value::Array(
            {json::Value::String(name), json::Value::String(kind), meta}));
      }
      res.model = std::move(out);
      res.info = json::Value::Object({
          {"tensors", json::Value::Array(std::move(tensors))},
          {"notes", StrList(r.notes)},
          {"stats", StatsJson(r.stats)},
      });
      return res;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "zonotope_bound_difference";
    p.category = "analysis";
    p.description =
        "Certified per-output bound on |orig(x) - simplified(x)| over the "
        "input box: both models run on the same input zonotope (shared noise "
        "symbols) and the second model's nonlinearities are paired with the "
        "first's (mean-value theorem on the pre-activation difference), so "
        "everything the two share cancels. Inputs and outputs must have the "
        "same names. Returns a model of DOUBLE initializers max_abs:<output> "
        "(upper bound on |orig - simplified|) and ref_min:<output> (lower "
        "bound on |simplified|). info: {outputs, notes, stats: {orig, "
        "simplified} (absent when an input was unbounded)}. Port of "
        "onnxsim/zonotope.py bound_difference.";
    p.model_inputs = {"orig", "simplified"};
    p.options = CommonOptions();
    p.options.push_back(OptBool(
        "pair", true,
        "pair the second model's nonlinearities with the first's (false: "
        "independent relaxations, for comparison)"));
    p.options.push_back(OptBool(
        "box_fresh_orig", false,
        "also box the FIRST model's fresh symbols (an experiment: loses the "
        "cancellation the pairing relies on)"));
    p.run = [](const PassArgs& a) {
      zonotope::DifferenceOptions o;
      ZonotopeOptions(a, &o);
      o.pair = a.GetBool("pair");
      o.box_fresh_orig = a.GetBool("box_fresh_orig");
      const auto d = zonotope::BoundDifference(a.model(0), a.model(1), o);
      PassResult res;
      ModelProto out;
      out.set_ir_version(8);
      auto* g = out.mutable_graph();
      g->set_name("zonotope_bound_difference");
      for (const auto& o2 : d.outputs) {
        *g->add_initializer() = Named(d.max_abs.at(o2), "max_abs:" + o2);
        *g->add_initializer() = Named(d.ref_min_abs.at(o2), "ref_min:" + o2);
      }
      res.model = std::move(out);
      std::map<std::string, json::Value> info = {
          {"outputs", StrList(d.outputs)},
          {"notes", StrList(d.notes)},
      };
      if (d.has_stats) {
        info["stats"] = json::Value::Object({
            {"orig", StatsJson(d.orig_stats)},
            {"simplified", StatsJson(d.simplified_stats)},
        });
      }
      res.info = json::Value::Object(std::move(info));
      return res;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "backward_diff_graph";
    p.category = "analysis";
    p.description =
        "The difference network of backward_diff.bound_difference: aligns "
        "the converted model's nodes with the original's (fused BatchNorm / "
        "MatMul+Add included), tracks D = a - b explicitly (linear layers "
        "through W_B D + (W_A - W_B) a, paired nonlinearities by the "
        "mean-value theorem, rounding-noise inputs, shape ops; anything else "
        "boxed by intervals) and emits one float64 ONNX graph -- the "
        "original's tensors the chain reads plus the chain -- whose outputs "
        "are the D of the aligned model outputs, for a backward (CROWN) "
        "bound. Ranges are the original's onnxsim.range.* annotations "
        "(explicit ranges travel as appended annotations) plus input_ranges. "
        "Returns that model with extra initializers the caller strips: "
        "__bd__/lo/<input>, __bd__/hi/<input> (ranges of the graph's "
        "relaxation-error / box inputs), __bd__/chain_lo/<output>, "
        "__bd__/chain_hi/<output> (each chain's forward interval), "
        "__bd__/max_abs/<output> (outputs already decided) and "
        "__bd__/ref_min/<output> (every output). info: {outputs, notes, "
        "aligned: [[output, chain]], extra_inputs, has_graph, "
        "max_interval_elements}. Port of onnxsim/backward_diff.py (the final "
        "crown.bounds call stays in Python).";
    p.model_inputs = {"orig", "converted"};
    p.options = {
        Opt("input_ranges", PassOptionType::kRangeMap, "{}",
            "{input: [lo, hi]} scalar boxes over the original's annotations"),
        Opt("outputs", PassOptionType::kStringList, "null",
            "restrict to these output names (default: all)"),
    };
    p.run = [](const PassArgs& a) {
      zonotope::Ranges ranges = zonotope::GetRanges(a.model(0));
      for (const auto& [k, v] : OptionRanges(a)) ranges[k] = v;
      std::optional<std::vector<std::string>> outputs;
      if (a.Has("outputs")) outputs = a.GetStringList("outputs");
      const auto r =
          backward_diff::BuildGraph(a.model(0), a.model(1), ranges, outputs);
      ModelProto out;
      if (r.model) {
        out = *r.model;
      } else {
        out.set_ir_version(8);
        out.mutable_graph()->set_name("backward_diff");
      }
      auto* g = out.mutable_graph();
      const std::string pre = "__bd__/";
      std::vector<json::Value> extra;
      for (const auto& [name, lh] : r.extra_ranges) {
        *g->add_initializer() = Named(lh.first, pre + "lo/" + name);
        *g->add_initializer() = Named(lh.second, pre + "hi/" + name);
        extra.push_back(json::Value::String(name));
      }
      std::vector<json::Value> aligned;
      for (const auto& [o, ch] : r.aligned) {
        const auto& cbnd = r.chain_bounds.at(o);
        *g->add_initializer() = Named(cbnd.first, pre + "chain_lo/" + o);
        *g->add_initializer() = Named(cbnd.second, pre + "chain_hi/" + o);
        aligned.push_back(json::Value::Array(
            {json::Value::String(o), json::Value::String(ch)}));
      }
      for (const auto& [o, v] : r.max_abs) {
        *g->add_initializer() = Named(v, pre + "max_abs/" + o);
      }
      for (const auto& [o, v] : r.ref_min_abs) {
        *g->add_initializer() = Named(v, pre + "ref_min/" + o);
      }
      PassResult res;
      res.model = std::move(out);
      res.info = json::Value::Object({
          {"outputs", StrList(r.outputs)},
          {"notes", StrList(r.notes)},
          {"aligned", json::Value::Array(std::move(aligned))},
          {"extra_inputs", json::Value::Array(std::move(extra))},
          {"has_graph", json::Value::Bool(r.model.has_value())},
          {"max_interval_elements", json::Value::Int(r.max_interval_elements)},
      });
      return res;
    };
    RegisterPass(std::move(p));
  }
}

}  // namespace onnxsim
