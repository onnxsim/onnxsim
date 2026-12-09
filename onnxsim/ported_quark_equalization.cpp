// SPDX-License-Identifier: Apache-2.0
//
// See ported_quark_equalization.h. Comments here note where the C++ mirrors a
// specific detail of the Python/numpy original that output parity depends on
// (float32 intermediates, numpy's pairwise summation, NaN propagation of
// np.max, Quark's quirks that the original deliberately reproduces).

#include "ported_quark_equalization.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "onnx/shape_inference/implementation.h"
#include "pass_registry.h"
#include "raw_data_le.h"

namespace onnxsim {

namespace {

// ---------------------------------------------------------------------------
// Attributes

const onnx::AttributeProto* FindAttr(const onnx::NodeProto& node,
                                     const std::string& name) {
  for (const auto& a : node.attribute()) {
    if (a.name() == name) return &a;
  }
  return nullptr;
}

// _attr(node, "group"): the first `group` attribute, or nullopt.
std::optional<int64_t> GroupAttr(const onnx::NodeProto& node) {
  const auto* a = FindAttr(node, "group");
  if (a == nullptr) return std::nullopt;
  return a->i();
}

int64_t AttrIntOr(const onnx::NodeProto& node, const std::string& name,
                  int64_t def) {
  const auto* a = FindAttr(node, name);
  return a != nullptr ? a->i() : def;
}

// ---------------------------------------------------------------------------
// Tensors

int64_t NumElements(const onnx::TensorProto& t) {
  int64_t n = 1;
  for (int64_t d : t.dims()) n *= d;
  return n;
}

void RequireInlineData(const onnx::TensorProto& t) {
  if (t.data_location() == onnx::TensorProto::EXTERNAL) {
    throw std::runtime_error("tensor '" + t.name() +
                             "' uses external data; load it first");
  }
}

float HalfToFloat(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000) << 16;
  uint32_t exp = (h >> 10) & 0x1F;
  uint32_t mant = h & 0x3FF;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {  // subnormal: normalise
      exp = 127 - 15 + 1;
      while ((mant & 0x400) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3FF;
      bits = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 0x1F) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

float BFloat16ToFloat(uint16_t h) {
  const uint32_t bits = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

// A float32 array (numpy_helper.to_array of a FLOAT tensor).
struct F32 {
  std::vector<int64_t> shape;
  std::vector<float> v;
  size_t ndim() const { return shape.size(); }
};
using ArrPtr = std::shared_ptr<const F32>;

F32 ReadF32(const onnx::TensorProto& t) {
  RequireInlineData(t);
  F32 a;
  a.shape.assign(t.dims().begin(), t.dims().end());
  const int64_t n = NumElements(t);
  a.v.resize(static_cast<size_t>(n));
  if (t.has_raw_data()) {
    if (t.raw_data().size() != static_cast<size_t>(n) * 4) {
      throw std::runtime_error("tensor '" + t.name() +
                               "' raw_data size mismatch");
    }
    a.v = DecodeLE<float>(t.raw_data());
  } else {
    if (t.float_data_size() != n) {
      throw std::runtime_error("tensor '" + t.name() +
                               "' float_data size mismatch");
    }
    for (int64_t i = 0; i < n; ++i)
      a.v[static_cast<size_t>(i)] = t.float_data(i);
  }
  return a;
}

// numpy_helper.to_array(t) of a numeric tensor, as doubles; nullopt for an
// element type this port does not read (strings, complex, 8/4-bit floats).
std::optional<std::vector<double>> ReadNumeric(const onnx::TensorProto& t) {
  RequireInlineData(t);
  const size_t n = static_cast<size_t>(NumElements(t));
  std::vector<double> out(n);
  const bool raw = t.has_raw_data();
  const std::string& r = t.raw_data();
  auto raw_ok = [&](size_t elem) { return r.size() == n * elem; };
  using TP = onnx::TensorProto;
  switch (t.data_type()) {
    case TP::FLOAT: {
      const F32 a = ReadF32(t);
      for (size_t i = 0; i < n; ++i) out[i] = a.v[i];
      return out;
    }
    case TP::DOUBLE:
      if (raw) {
        if (!raw_ok(8)) return std::nullopt;
        for (size_t i = 0; i < n; ++i) out[i] = LoadLE<double>(&r[i * 8]);
      } else {
        if (static_cast<size_t>(t.double_data_size()) != n) return std::nullopt;
        for (size_t i = 0; i < n; ++i)
          out[i] = t.double_data(static_cast<int>(i));
      }
      return out;
    case TP::INT64:
      if (raw) {
        if (!raw_ok(8)) return std::nullopt;
        for (size_t i = 0; i < n; ++i) {
          out[i] = static_cast<double>(LoadLE<int64_t>(&r[i * 8]));
        }
      } else {
        if (static_cast<size_t>(t.int64_data_size()) != n) return std::nullopt;
        for (size_t i = 0; i < n; ++i)
          out[i] = static_cast<double>(t.int64_data(static_cast<int>(i)));
      }
      return out;
    case TP::UINT32:
    case TP::UINT64: {
      const size_t elem = t.data_type() == TP::UINT32 ? 4 : 8;
      if (raw) {
        if (!raw_ok(elem)) return std::nullopt;
        for (size_t i = 0; i < n; ++i) {
          const uint64_t x = elem == 4 ? LoadLE<uint32_t>(&r[i * elem])
                                       : LoadLE<uint64_t>(&r[i * elem]);
          out[i] = static_cast<double>(x);
        }
      } else {
        if (static_cast<size_t>(t.uint64_data_size()) != n) return std::nullopt;
        for (size_t i = 0; i < n; ++i)
          out[i] = static_cast<double>(t.uint64_data(static_cast<int>(i)));
      }
      return out;
    }
    case TP::INT32:
    case TP::INT16:
    case TP::INT8:
    case TP::UINT16:
    case TP::UINT8:
    case TP::BOOL:
    case TP::FLOAT16:
    case TP::BFLOAT16: {
      const int dt = t.data_type();
      const size_t elem =
          (dt == TP::INT32)                                       ? 4
          : (dt == TP::INT8 || dt == TP::UINT8 || dt == TP::BOOL) ? 1
                                                                  : 2;
      auto convert = [&](uint32_t bits) -> double {
        switch (dt) {
          case TP::INT32:
            return static_cast<int32_t>(bits);
          case TP::INT16:
            return static_cast<int16_t>(bits);
          case TP::INT8:
            return static_cast<int8_t>(bits);
          case TP::UINT16:
            return static_cast<uint16_t>(bits);
          case TP::UINT8:
            return static_cast<uint8_t>(bits);
          case TP::BOOL:
            return (bits & 0xFF) != 0 ? 1.0 : 0.0;
          case TP::FLOAT16:
            return HalfToFloat(static_cast<uint16_t>(bits));
          default:
            return BFloat16ToFloat(static_cast<uint16_t>(bits));
        }
      };
      if (raw) {
        if (!raw_ok(elem)) return std::nullopt;
        for (size_t i = 0; i < n; ++i) {
          // little-endian element bytes -> the same value an int32_data
          // entry would hold (int32_data is host-order already)
          const uint32_t bits = elem == 4   ? LoadLE<uint32_t>(&r[i * elem])
                                : elem == 2 ? LoadLE<uint16_t>(&r[i * elem])
                                            : static_cast<uint8_t>(r[i * elem]);
          out[i] = convert(bits);
        }
      } else {
        if (static_cast<size_t>(t.int32_data_size()) != n) return std::nullopt;
        for (size_t i = 0; i < n; ++i)
          out[i] =
              convert(static_cast<uint32_t>(t.int32_data(static_cast<int>(i))));
      }
      return out;
    }
    default:
      return std::nullopt;
  }
}

// numpy_helper.from_array(a.astype(np.float32), name) into `t`: a fresh
// TensorProto with only dims, data_type, name and raw_data.
void WriteF32(onnx::TensorProto* t, const std::vector<int64_t>& shape,
              const std::vector<float>& values) {
  const std::string name = t->name();
  t->Clear();
  for (int64_t d : shape) t->add_dims(d);
  t->set_data_type(onnx::TensorProto::FLOAT);
  t->set_name(name);
  t->set_raw_data(EncodeLE(values));
}

// ---------------------------------------------------------------------------
// numpy reductions

// numpy's pairwise summation (the inner loop of np.add.reduce for float32 /
// float64 contiguous data, accumulating in the element type).
template <typename T>
T PairwiseSum(const T* a, size_t n) {
  if (n < 8) {
    T res = 0;
    for (size_t i = 0; i < n; ++i) res += a[i];
    return res;
  }
  if (n <= 128) {
    T r[8];
    for (size_t j = 0; j < 8; ++j) r[j] = a[j];
    size_t i = 8;
    for (; i < n - (n % 8); i += 8) {
      for (size_t j = 0; j < 8; ++j) r[j] += a[i + j];
    }
    T res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) res += a[i];
    return res;
  }
  size_t n2 = n / 2;
  n2 -= n2 % 8;
  return PairwiseSum(a, n2) + PairwiseSum(a + n2, n - n2);
}

// np.mean of a float32 array: float32 pairwise sum, then the division done in
// float64 (the count is an np.intp) and rounded back to float32.
float MeanF32(const std::vector<float>& v) {
  const float s = PairwiseSum(v.data(), v.size());
  return static_cast<float>(static_cast<double>(s) /
                            static_cast<double>(v.size()));
}

// np.median of a float32 array (NaN if any element is NaN).
float MedianF32(std::vector<float> v) {
  if (v.empty()) return std::numeric_limits<float>::quiet_NaN();
  for (float x : v) {
    if (std::isnan(x)) return x;
  }
  const size_t n = v.size();
  std::sort(v.begin(), v.end());
  if (n % 2 == 1) return v[n / 2];
  const float s = v[n / 2 - 1] + v[n / 2];
  return static_cast<float>(static_cast<double>(s) / 2.0);
}

// np.max: NaN-propagating; -inf for no elements (callers guard).
struct MaxAcc {
  float m = -std::numeric_limits<float>::infinity();
  bool nan = false;
  void Add(float x) {
    if (std::isnan(x)) {
      nan = true;
    } else if (x > m) {
      m = x;
    }
  }
  float Get() const {
    return nan ? std::numeric_limits<float>::quiet_NaN() : m;
  }
};

// ---------------------------------------------------------------------------
// The graph plus Quark's node-selection filters (quark_equalization._Eq).

class EqGraph {
 public:
  EqGraph(onnx::ModelProto* m, const std::vector<std::string>& op_types,
          const std::vector<std::string>& only,
          const std::vector<std::string>& exclude)
      : g_(m->mutable_graph()),
        op_types_(op_types.begin(), op_types.end()),
        only_(only.begin(), only.end()),
        exclude_(exclude.begin(), exclude.end()) {}

  bool Should(const onnx::NodeProto& n) const {
    if (!only_.empty() && only_.count(n.name()) == 0) return false;
    if (op_types_.count(n.op_type()) == 0) return false;
    return exclude_.count(n.name()) == 0;
  }

  // {name: initializer}, the last of duplicate names winning (a dict
  // comprehension).
  std::unordered_map<std::string, onnx::TensorProto*> Inits() const {
    std::unordered_map<std::string, onnx::TensorProto*> out;
    for (auto& t : *g_->mutable_initializer()) out[t.name()] = &t;
    return out;
  }

  onnx::GraphProto* graph() const { return g_; }

 private:
  onnx::GraphProto* g_;
  std::unordered_set<std::string> op_types_, only_, exclude_;
};

// Initializer inputs of `node` in input order (repeats included).
std::vector<const onnx::TensorProto*> WeightsOf(
    const onnx::NodeProto& node,
    const std::unordered_map<std::string, onnx::TensorProto*>& inits) {
  std::vector<const onnx::TensorProto*> out;
  for (const auto& i : node.input()) {
    const auto it = inits.find(i);
    if (it != inits.end()) out.push_back(it->second);
  }
  return out;
}

// quark_equalization._dw_ok. (A weight of rank < 2 raises IndexError in the
// original; here it is simply not depthwise.)
bool DwOk(const onnx::NodeProto& node,
          const std::unordered_map<std::string, onnx::TensorProto*>& inits) {
  const auto w = WeightsOf(node, inits);
  const auto g = GroupAttr(node);
  return !w.empty() && g.has_value() && w[0]->dims_size() >= 2 &&
         w[0]->dims(1) == 1 && *g == w[0]->dims(0);
}

// Quark's check_conv_layers_support, `break`-only-leaves-the-attribute-loop
// quirk included: the last layer with a verdict decides.
bool PairSupported(
    const std::vector<const onnx::NodeProto*>& pair,
    const std::unordered_map<std::string, onnx::TensorProto*>& inits) {
  bool ok = true;
  for (const auto* n : pair) {
    if (n->op_type() == "Conv") {
      for (const auto& a : n->attribute()) {
        if (a.name() == "group") {
          if (a.i() == 1) {
            ok = true;
          } else if (DwOk(*n, inits)) {
            ok = true;
          } else {
            ok = false;
            break;
          }
        }
      }
    } else if (n->op_type() == "Gemm") {
      ok = true;
    } else {
      return false;
    }
  }
  return ok;
}

struct Pattern {
  bool triple;
  int n[3];
  size_t len() const { return triple ? 4 : 3; }  // the Python tuple length
};

std::vector<Pattern> FindPatterns(const EqGraph& eq) {
  const onnx::GraphProto& g = *eq.graph();
  const auto inits = eq.Inits();
  std::unordered_set<std::string> graph_out;
  for (const auto& o : g.output()) graph_out.insert(o.name());
  std::unordered_map<std::string, std::vector<int>> readers;
  for (int i = 0; i < g.node_size(); ++i) {
    for (const auto& x : g.node(i).input()) readers[x].push_back(i);
  }
  // _Eq.consumers: nodes reading any non-empty output, in graph order.
  auto consumers = [&](int idx) {
    std::vector<int> out;
    for (const auto& o : g.node(idx).output()) {
      if (o.empty()) continue;
      const auto it = readers.find(o);
      if (it != readers.end())
        out.insert(out.end(), it->second.begin(), it->second.end());
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
  };
  // an intermediate that is also a graph output ends a pattern
  auto single = [&](int idx) -> std::vector<int> {
    for (const auto& o : g.node(idx).output()) {
      if (graph_out.count(o) != 0) return {};
    }
    return consumers(idx);
  };
  static const std::set<std::string> kPassThrough = {"Relu", "ReduceMean",
                                                     "Pad", "LeakyRelu"};
  auto is_target = [](const std::string& op) {
    return op == "Conv" || op == "Gemm";
  };

  std::vector<Pattern> found;
  for (int i = 0; i < g.node_size(); ++i) {
    const auto& node = g.node(i);
    if (!is_target(node.op_type()) || !eq.Should(node)) continue;
    auto nxt = single(i);
    while (nxt.size() == 1) {
      const auto& c = g.node(nxt[0]);
      if (kPassThrough.count(c.op_type()) != 0) {
        nxt = single(nxt[0]);
      } else if (is_target(c.op_type())) {
        if (eq.Should(c) && PairSupported({&node, &c}, inits)) {
          found.push_back(Pattern{false, {i, nxt[0], -1}});
        }
        break;
      } else {
        break;
      }
    }
  }

  for (int i = 0; i < g.node_size(); ++i) {
    const auto& node = g.node(i);
    if (node.op_type() != "Conv" || !eq.Should(node)) continue;
    std::vector<int> chain = {i};
    auto nxt = single(i);
    while (nxt.size() == 1) {
      const int ci = nxt[0];
      const auto& c = g.node(ci);
      if (c.op_type() == "Relu") {
        nxt = single(ci);
      } else if (c.op_type() == "Conv") {
        if (!eq.Should(c)) break;
        chain.push_back(ci);
        nxt = single(ci);
        if (chain.size() == 3) {
          const auto& c1 = g.node(chain[1]);
          const auto w1 = WeightsOf(c1, inits);
          const auto g0 = GroupAttr(g.node(chain[0]));
          const auto g1 = GroupAttr(c1);
          const auto g2 = GroupAttr(g.node(chain[2]));
          if (g0 == 1 && g2 == 1 && g1.has_value() && *g1 > 1 && !w1.empty() &&
              w1[0]->dims_size() >= 2 &&
              w1[0]->dims(0) == w1[0]->dims(1) * *g1) {
            found.push_back(Pattern{true, {chain[0], chain[1], chain[2]}});
          }
          break;
        }
      } else {
        break;
      }
    }
  }

  // Quark's visiting order: the first pattern is listed twice, later ones are
  // inserted in front of the previous one unless it is a triple.
  std::vector<Pattern> order;
  for (int i = 0; i < g.node_size(); ++i) {
    for (const auto& p : found) {
      if (p.n[0] != i) continue;
      if (order.empty()) order.push_back(p);
      if (order.back().len() > p.len()) {
        order.push_back(p);
      } else {
        order.insert(order.end() - 1, p);
      }
    }
  }
  return order;
}

// ---------------------------------------------------------------------------
// The two equalization kernels

using ArrMap = std::unordered_map<std::string, ArrPtr>;

// Inputs of `n` that are float32 initializers (keys of `arr`), in order.
std::vector<std::string> ArrInputs(const onnx::NodeProto& n,
                                   const ArrMap& arr) {
  std::vector<std::string> out;
  for (const auto& i : n.input()) {
    if (arr.count(i) != 0) out.push_back(i);
  }
  return out;
}

// _combine_bias: head weights [rows, cols] with the (shrunk) bias appended as
// an extra column -> [rows, cols + 1]. All float32, as in numpy.
std::vector<float> CombineBias(const std::vector<float>& w, size_t rows,
                               size_t cols, const std::vector<float>& bias) {
  std::vector<float> b = bias;
  std::vector<float> wc = w;
  const bool any_zero =
      std::any_of(w.begin(), w.end(), [](float x) { return x == 0.0f; });
  if (any_zero) {
    for (size_t c = 0; c < rows; ++c) {
      float* row = &wc[c * cols];
      size_t nz = 0;
      for (size_t k = 0; k < cols; ++k) nz += row[k] != 0.0f ? 1 : 0;
      if (nz == 0) {
        b[c] = 0.0f;
        for (size_t k = 0; k < cols; ++k) row[k] = 1e-7f;
      } else if (nz != cols) {
        // np.fabs(masked_where(row == 0, row)).min(), NaN-propagating
        float m = std::numeric_limits<float>::infinity();
        bool nan = false;
        for (size_t k = 0; k < cols; ++k) {
          if (row[k] == 0.0f) continue;
          const float a = std::fabs(row[k]);
          if (std::isnan(a)) {
            nan = true;
          } else if (a < m) {
            m = a;
          }
        }
        if (nan) m = std::numeric_limits<float>::quiet_NaN();
        for (size_t k = 0; k < cols; ++k) {
          if (row[k] == 0.0f) row[k] = -m;
        }
      }
    }
  }
  for (float& x : wc) {
    if (std::fabs(x) < 1e-7f) x = 1e-7f;
  }
  std::vector<float> factor(rows * cols);
  MaxAcc wc_max;
  for (size_t c = 0; c < rows; ++c) {
    for (size_t k = 0; k < cols; ++k) {
      factor[c * cols + k] = std::fabs(b[c]) / std::fabs(wc[c * cols + k]);
      wc_max.Add(std::fabs(wc[c * cols + k]));
    }
  }
  MaxAcc bias_max;
  for (float x : bias) bias_max.Add(std::fabs(x));
  const float bmax = bias_max.Get();
  const float median = MedianF32(factor);
  const float mean = MeanF32(factor);
  float shrink;
  if (bmax < 10.0f && bmax / wc_max.Get() < 20.0f) {
    shrink = (median > 100.0f || mean > 1000.0f) ? 5.0f : 2.0f;
  } else if (median > 30.0f || mean > 500.0f) {
    shrink = 20.0f;
  } else if (median > 15.0f || mean > 100.0f) {
    shrink = 10.0f;
  } else {
    shrink = 5.0f;
  }
  std::vector<float> out(rows * (cols + 1));
  for (size_t c = 0; c < rows; ++c) {
    for (size_t k = 0; k < cols; ++k) out[c * (cols + 1) + k] = w[c * cols + k];
    out[c * (cols + 1) + cols] = b[c] / shrink;
  }
  return out;
}

// Per-row NaN-propagating max |x| of a [rows, cols] matrix.
std::vector<float> RowAbsMax(const std::vector<float>& m, size_t rows,
                             size_t cols) {
  std::vector<float> r(rows);
  for (size_t c = 0; c < rows; ++c) {
    MaxAcc acc;
    for (size_t k = 0; k < cols; ++k) acc.Add(std::fabs(m[c * cols + k]));
    r[c] = acc.Get();
  }
  return r;
}

// Per-channel NaN-propagating max |x| along `axis` of an array (the other
// axes reduced).
std::vector<float> AxisAbsMax(const F32& a, size_t axis) {
  const int64_t ch = a.shape[axis];
  int64_t inner = 1;
  for (size_t d = axis + 1; d < a.ndim(); ++d) inner *= a.shape[d];
  std::vector<MaxAcc> acc(static_cast<size_t>(ch));
  for (size_t i = 0; i < a.v.size(); ++i) {
    acc[static_cast<size_t>((static_cast<int64_t>(i) / inner) % ch)].Add(
        std::fabs(a.v[i]));
  }
  std::vector<float> r(static_cast<size_t>(ch));
  for (int64_t c = 0; c < ch; ++c)
    r[static_cast<size_t>(c)] = acc[static_cast<size_t>(c)].Get();
  return r;
}

// Multiplies `a` by f[channel] along `axis` (numpy broadcasting of a
// reshaped per-channel vector).
F32 ScaleAxis(const F32& a, size_t axis, const std::vector<float>& f) {
  F32 out = a;
  const int64_t ch = a.shape[axis];
  int64_t inner = 1;
  for (size_t d = axis + 1; d < a.ndim(); ++d) inner *= a.shape[d];
  for (size_t i = 0; i < out.v.size(); ++i) {
    out.v[i] *= f[static_cast<size_t>((static_cast<int64_t>(i) / inner) % ch)];
  }
  return out;
}

std::vector<float> Reciprocal(const std::vector<float>& s) {
  std::vector<float> r(s.size());
  for (size_t i = 0; i < s.size(); ++i) r[i] = 1.0f / s[i];
  return r;
}

int64_t Product(const std::vector<int64_t>& v, size_t from) {
  int64_t p = 1;
  for (size_t i = from; i < v.size(); ++i) p *= v[i];
  return p;
}

// _pair_step.
void PairStep(const onnx::NodeProto& head, const onnx::NodeProto& tail,
              ArrMap* arr,
              const std::unordered_map<std::string, onnx::TensorProto*>& inits,
              double threshold, bool append_bias, bool use_threshold) {
  auto ok = [&](const onnx::NodeProto& n) {
    if (n.op_type() == "Gemm") return true;
    const auto g = GroupAttr(n);
    return g == 1 || (g.has_value() && DwOk(n, inits));
  };
  // Quark reads an absent `group` attribute as "unsupported"
  if (head.op_type() == "Conv" && !GroupAttr(head)) return;
  if (tail.op_type() == "Conv" && !GroupAttr(tail)) return;
  if (!(ok(head) && ok(tail))) return;
  const auto hw = ArrInputs(head, *arr);
  const auto tw = ArrInputs(tail, *arr);
  if (hw.empty() || tw.empty() || head.input_size() < 2 ||
      tail.input_size() < 2 || hw[0] != head.input(1) ||
      tw[0] != tail.input(1)) {
    return;
  }
  const ArrPtr w_h = arr->at(hw[0]);
  const ArrPtr b_h = hw.size() > 1 ? arr->at(hw[1]) : nullptr;
  const ArrPtr w_t = arr->at(tw[0]);
  const bool head_gemm = head.op_type() == "Gemm";
  const bool tail_gemm = tail.op_type() == "Gemm";
  const bool head_tb = head_gemm && AttrIntOr(head, "transB", 0) != 0;
  const bool tail_tb = tail_gemm && AttrIntOr(tail, "transB", 0) != 0;
  // (Gemm weights of another rank would be broadcast into a different shape
  // by the original; they are skipped here.)
  if (w_h->ndim() == 0 || (head_gemm && w_h->ndim() != 2)) return;
  if (tail_gemm && w_t->ndim() != 2) return;

  // head_w = w_h.reshape(oc, -1) (.T for a Gemm without transB)
  const size_t oc = static_cast<size_t>(w_h->shape[0]);
  const size_t rest = oc == 0 ? 0 : w_h->v.size() / oc;
  size_t rows = oc, cols = rest;
  std::vector<float> head_w;
  if (head_gemm && !head_tb) {
    rows = rest;
    cols = oc;
    head_w.resize(w_h->v.size());
    for (size_t r = 0; r < oc; ++r) {
      for (size_t c = 0; c < rest; ++c)
        head_w[c * oc + r] = w_h->v[r * rest + c];
    }
  } else {
    head_w = w_h->v;
  }
  if (b_h && b_h->v.size() != rows) return;
  if (rows == 0 || cols == 0) return;  // numpy raises on an empty max
  std::vector<float> head_eff;
  size_t head_cols = cols;
  if (append_bias && b_h) {
    head_eff = CombineBias(head_w, rows, cols, b_h->v);
    head_cols = cols + 1;
  } else {
    head_eff = std::move(head_w);
  }

  const int64_t tgroup = AttrIntOr(tail, "group", 1);
  std::vector<float> r1;
  size_t tail_axis = 0;  // the axis of w_t holding the shared channels
  if (!tail_gemm) {
    if (tgroup == 1) {
      if (w_t->ndim() != 4 && w_t->ndim() != 5) return;
      tail_axis = 1;
    } else {
      // depthwise: (1 / s).reshape(-1, 1, 1, 1) only broadcasts per channel
      // against a 4-D weight; the original corrupts other ranks' shapes.
      if (w_t->ndim() != 4) return;
      tail_axis = 0;
    }
  } else {
    tail_axis = tail_tb ? 1 : 0;
  }
  if (static_cast<size_t>(w_t->shape[tail_axis]) != rows) return;
  if (Product(w_t->shape, 0) == 0) return;
  r1 = AxisAbsMax(*w_t, tail_axis);

  // _scale
  const std::vector<float> r0 = RowAbsMax(head_eff, rows, head_cols);
  const float thr = static_cast<float>(threshold);
  std::vector<float> s(rows);
  for (size_t c = 0; c < rows; ++c) {
    const float root = std::sqrt(r0[c] * r1[c]);
    s[c] = root != 0.0f ? r1[c] / root : 1.0f;
    if (use_threshold && (r0[c] + r1[c]) < thr) s[c] = 1.0f;
  }

  const size_t head_axis = (head_gemm && !head_tb) ? 1 : 0;
  auto new_wh = std::make_shared<F32>(ScaleAxis(*w_h, head_axis, s));
  (*arr)[hw[0]] = new_wh;
  if (b_h) {
    auto nb = std::make_shared<F32>(*b_h);
    for (size_t c = 0; c < rows; ++c) nb->v[c] *= s[c];
    (*arr)[hw[1]] = nb;
  }
  (*arr)[tw[0]] =
      std::make_shared<F32>(ScaleAxis(*w_t, tail_axis, Reciprocal(s)));
}

// ---------------------------------------------------------------------------
// numpy's float32 np.power, bit for bit
//
// The depthwise-triple scale is np.power(m0 * m1 * m2, 1.0 / 3) in float32
// (in the original and in Quark). numpy computes that with libm powf, except
// on Linux x86-64 CPUs with AVX-512 (F/CD/BW/DQ/VL, numpy's AVX512_SKX /
// X86_V4 dispatch target), where it calls Intel SVML's __svml_powf16
// (numpy/_core/src/umath/svml/linux/avx512/svml_z0_pow_s_la.s), whose
// results differ from powf by an ulp for ~20% of inputs. NumpyPowF32 makes
// the same choice and emulates the SVML kernel in portable scalar code: the
// AVX-512 instructions' explicit rounding modes are reproduced exactly from
// error-free double transformations, and vrcp14ps (whose result the kernel
// immediately rounds to 2^-5) is replaced by the 32 mantissa thresholds where
// that rounded value steps (measured exhaustively on hardware). Checked
// bit-exact against numpy on every positive float32 for y = float32(1/3).
//
// The kernel's lookup tables and constants below are taken from Intel SVML as
// vendored by numpy 2.5.5, which carries this notice:
//
//   Copyright (C) 2023 Intel Corporation
//   SPDX-License-Identifier: BSD-3-Clause
//
//   Redistribution and use in source and binary forms, with or without
//   modification, are permitted provided that the following conditions are
//   met:
//   1. Redistributions of source code must retain the above copyright
//      notice, this list of conditions and the following disclaimer.
//   2. Redistributions in binary form must reproduce the above copyright
//      notice, this list of conditions and the following disclaimer in the
//      documentation and/or other materials provided with the distribution.
//   3. Neither the name of the copyright holder nor the names of its
//      contributors may be used to endorse or promote products derived from
//      this software without specific prior written permission.
//
//   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS
//   IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
//   THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
//   PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
//   CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
//   EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
//   PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
//   PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
//   LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
//   NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
//   SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

enum class Rnd { kNear, kZero, kDown };

float BitsToF(uint32_t b) {
  float f;
  std::memcpy(&f, &b, 4);
  return f;
}
uint32_t FToBits(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4);
  return b;
}

// The exact value hi + lo (|lo| <= ulp(hi) / 2, e.g. from TwoSum) rounded to
// float in `mode`.
float RoundToFloat(double hi, double lo, Rnd mode) {
  const float f = static_cast<float>(hi);
  if (!std::isfinite(f)) return f;
  const double d = hi - static_cast<double>(f);  // exact
  const double r = d + lo;                       // has the sign of exact - f
  if (mode == Rnd::kNear) {
    if (d != 0.0 && lo != 0.0) {  // hi on a midpoint: lo decides
      const float g = std::nextafter(f, d > 0 ? INFINITY : -INFINITY);
      const double half =
          (static_cast<double>(g) - static_cast<double>(f)) / 2.0;
      if (d == half && (lo > 0) == (d > 0)) return g;
    }
    return f;
  }
  if (r == 0.0) return f;
  if (mode == Rnd::kDown) return r < 0 ? std::nextafter(f, -INFINITY) : f;
  if ((f > 0 && r < 0) || (f < 0 && r > 0)) return std::nextafter(f, 0.0f);
  return f;
}

void TwoSum(double a, double b, double* s, double* e) {
  *s = a + b;
  const double bb = *s - a;
  *e = (a - (*s - bb)) + (b - bb);
}

// a * b + c with one rounding (a float product is exact in double).
float FmaR(float a, float b, float c, Rnd m = Rnd::kNear) {
  double s, e;
  TwoSum(static_cast<double>(a) * static_cast<double>(b),
         static_cast<double>(c), &s, &e);
  return RoundToFloat(s, e, m);
}
float AddR(float a, float b, Rnd m = Rnd::kNear) {
  double s, e;
  TwoSum(static_cast<double>(a), static_cast<double>(b), &s, &e);
  return RoundToFloat(s, e, m);
}
float MulR(float a, float b, Rnd m = Rnd::kNear) {
  return RoundToFloat(static_cast<double>(a) * static_cast<double>(b), 0.0, m);
}

// mantissa thresholds where rndscale(rcp14(m), 2^-5) steps down by 1/32
constexpr uint32_t kRcpSteps[32] = {
    0x3f010300u, 0x3f031380u, 0x3f053500u, 0x3f076800u, 0x3f09ae80u,
    0x3f0c0780u, 0x3f0e7900u, 0x3f10fe80u, 0x3f139b00u, 0x3f164f80u,
    0x3f192000u, 0x3f1c0900u, 0x3f1f1280u, 0x3f223700u, 0x3f257f00u,
    0x3f28e900u, 0x3f2c7780u, 0x3f302b80u, 0x3f340b80u, 0x3f381680u,
    0x3f3c5280u, 0x3f40c100u, 0x3f456680u, 0x3f4a4500u, 0x3f4f6580u,
    0x3f54c780u, 0x3f5a7480u, 0x3f607000u, 0x3f66c400u, 0x3f6d7300u,
    0x3f748a80u, 0x3f7c1180u};
constexpr uint32_t kLogTh[32] = {
    0x0,        0xbd35d000, 0xbdb32000, 0xbe046400, 0xbe2e0000, 0xbe567c00,
    0xbe7de000, 0xbe922000, 0xbea4d400, 0xbeb71200, 0xbec8de00, 0xbeda4000,
    0xbeeb3a00, 0xbefbd400, 0xbf060800, 0xbf0dfa00, 0x3ed48000, 0x3ec54400,
    0x3eb65800, 0x3ea7b800, 0x3e996000, 0x3e8b4e00, 0x3e7b0000, 0x3e5fe400,
    0x3e454400, 0x3e2b2000, 0x3e116c00, 0x3df05800, 0x3dbeb000, 0x3d8dd800,
    0x3d3ba000, 0x3cba2000};
constexpr uint32_t kLogTl[32] = {
    0x0,        0xb6d3758f, 0x3510536f, 0x369dcc96, 0xb651cfdf, 0x3687492c,
    0xb635c813, 0xb5f561c1, 0x35f6865d, 0x36f19318, 0x35aedc1d, 0x36a0463c,
    0xb69f0197, 0xb5ad1961, 0xb6201ac7, 0x36ee16a3, 0xb5d1cfdf, 0x36c055fe,
    0x3676865d, 0xb589a627, 0xb48e4789, 0x33a6c7e3, 0xb69d5be7, 0xb642c000,
    0x364055fe, 0xb68f5801, 0x36b70aad, 0x35d74798, 0x3492d9f7, 0x364a9801,
    0xb6566c4d, 0xb48bcf06};
constexpr uint32_t kExp2[16] = {0x3f800000, 0x3f85aac3, 0x3f8b95c2, 0x3f91c3d3,
                                0x3f9837f0, 0x3f9ef532, 0x3fa5fed7, 0x3fad583f,
                                0x3fb504f3, 0x3fbd08a4, 0x3fc5672a, 0x3fce248c,
                                0x3fd744fd, 0x3fe0ccdf, 0x3feac0c7, 0x3ff5257d};

// One lane of __svml_powf16 for x > 0 finite and finite y; nullopt where
// SVML takes its scalar "rare" path.
std::optional<float> SvmlPowfMain(float x, float y) {
  if (!(x > 0) || !std::isfinite(x) || !std::isfinite(y)) return std::nullopt;
  int ex;
  const float m =
      static_cast<float>(std::frexp(static_cast<double>(x), &ex));  // [0.5, 1)
  float expon = static_cast<float>(ex - 1);                         // getexp
  const uint32_t mb = FToBits(m);
  int steps = 0;
  while (steps < 32 && mb >= kRcpSteps[steps]) ++steps;
  const float rcp = static_cast<float>(64 - steps) / 32.0f;
  const float one = 1.0f;
  const float R = FmaR(rcp, m, -one);
  float p = FmaR(R, BitsToF(0x3e93c705), BitsToF(0xbeb8b3ed));
  p = FmaR(R, p, BitsToF(0x3ef6384f));
  if (rcp < 1.5f) expon = AddR(expon, one);
  const uint32_t idx = (FToBits(rcp) >> 18) & 31;
  const float th = BitsToF(kLogTh[idx]);
  float tl = BitsToF(kLogTl[idx]);
  const float th_e = AddR(expon, th);
  p = FmaR(R, p, BitsToF(0xbf38aa3b));
  const float poly_low = FmaR(R, p, BitsToF(0x32a570cc));
  const float c1h = BitsToF(0x3fb8aa3b);
  const float high1 = FmaR(R, c1h, th_e);
  tl = FmaR(R, poly_low, tl);
  const float rc1h_hi = AddR(high1, -th_e);
  const float high = AddR(high1, tl);
  const float rc1h_lo = FmaR(c1h, R, -rc1h_hi);
  const float yh = MulR(y, high, Rnd::kZero);
  const float tlh = AddR(high, -high1);
  const float yh_lo = FmaR(y, high, -yh, Rnd::kZero);
  float tll = AddR(tl, -tlh);
  float zl = AddR(tll, rc1h_lo);
  zl = FmaR(y, zl, yh_lo, Rnd::kZero);
  const float z = AddR(yh, zl, Rnd::kZero);
  const float zh_part = AddR(z, -yh);
  const float shifted = AddR(z, BitsToF(0x494007f0), Rnd::kDown);
  if (!(std::fabs(z) <= BitsToF(0x42fb0000))) return std::nullopt;  // rare path
  // vreduceps(z, imm 0x41): z - floor(16 z) / 16, exact
  const float red = RoundToFloat(
      static_cast<double>(z) - std::floor(static_cast<double>(z) * 16.0) / 16.0,
      0.0, Rnd::kDown);
  const float zl2 = AddR(zl, -zh_part);
  const uint32_t sb = FToBits(shifted);
  const float the = BitsToF(kExp2[sb & 15]);
  float r2 = AddR(red, zl2);
  r2 = BitsToF(FToBits(r2) & 0xbfffffffu);
  const float scale = BitsToF((sb << 19) & 0x7f800000u);
  const float r_the = MulR(r2, the);
  float q = FmaR(r2, BitsToF(0x3d6854cb), BitsToF(0x3e75f16c));
  q = FmaR(r2, q, BitsToF(0x3f317222));
  q = FmaR(r_the, q, the);
  return MulR(scale, q);
}

bool NumpyUsesSvml() {
#if defined(__linux__) && defined(__x86_64__) && \
    (defined(__GNUC__) || defined(__clang__))
  static const bool svml =
      __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512cd") &&
      __builtin_cpu_supports("avx512bw") &&
      __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl");
  return svml;
#else
  return false;
#endif
}

// np.power(float32 x, float32 y) as numpy computes it on this host.
float NumpyPowF32(float x, float y) {
  if (NumpyUsesSvml()) {
    if (const auto r = SvmlPowfMain(x, y)) return *r;
  }
  // libm powf (also SVML's scalar path for 0 / inf / NaN / negative x)
  return std::pow(x, y);
}

// _triple_step: Conv -> depthwise Conv -> pointwise Conv cube-root balance.
void TripleStep(const onnx::NodeProto& conv, const onnx::NodeProto& dw,
                const onnx::NodeProto& pw, ArrMap* arr) {
  struct Parts {
    std::string w, b;
  };
  auto parts = [&](const onnx::NodeProto& n) -> std::optional<Parts> {
    const auto w = ArrInputs(n, *arr);
    if (w.empty() || n.input_size() < 2 || w[0] != n.input(1)) {
      return std::nullopt;
    }
    if (arr->at(w[0])->ndim() != 4) return std::nullopt;
    return Parts{w[0], w.size() > 1 ? w[1] : std::string()};
  };
  const auto pc = parts(conv), pd = parts(dw), pp = parts(pw);
  if (!pc || !pd || !pp) return;
  const ArrPtr w0 = arr->at(pc->w), w1 = arr->at(pd->w), w2 = arr->at(pp->w);
  if (!(w0->shape[0] == w1->shape[0] && w1->shape[0] == w2->shape[1])) return;
  const size_t ch = static_cast<size_t>(w0->shape[0]);
  const ArrPtr b0 = pc->b.empty() ? nullptr : arr->at(pc->b);
  const ArrPtr b1 = pd->b.empty() ? nullptr : arr->at(pd->b);
  // (A bias that does not hold one value per channel makes the original
  // raise or broadcast into another shape; the triple is skipped here.)
  if ((b0 && b0->v.size() != ch) || (b1 && b1->v.size() != ch)) return;
  if (ch == 0 || Product(w0->shape, 0) == 0 || Product(w1->shape, 0) == 0 ||
      Product(w2->shape, 0) == 0) {
    return;
  }
  const auto m0 = AxisAbsMax(*w0, 0);
  const auto m1 = AxisAbsMax(*w1, 0);
  const auto m2 = AxisAbsMax(*w2, 1);
  const float third = static_cast<float>(1.0 / 3);
  auto nan_to_one = [](float x) {
    if (std::isnan(x)) return 1.0f;
    if (std::isinf(x)) return x > 0 ? 1.0f : -std::numeric_limits<float>::max();
    return x == 0.0f ? 1.0f : x;
  };
  std::vector<float> s12(ch), s23(ch);
  for (size_t c = 0; c < ch; ++c) {
    const float cube = NumpyPowF32(m0[c] * m1[c] * m2[c], third);
    s12[c] = nan_to_one(m0[c] / cube);
    s23[c] = nan_to_one(cube / m2[c]);
  }
  const auto inv12 = Reciprocal(s12), inv23 = Reciprocal(s23);
  (*arr)[pc->w] = std::make_shared<F32>(ScaleAxis(*w0, 0, inv12));
  (*arr)[pd->w] =
      std::make_shared<F32>(ScaleAxis(ScaleAxis(*w1, 0, s12), 0, inv23));
  (*arr)[pp->w] = std::make_shared<F32>(ScaleAxis(*w2, 1, s23));
  if (b0) {
    auto nb = std::make_shared<F32>(*b0);
    for (size_t c = 0; c < ch; ++c) nb->v[c] *= inv12[c];
    (*arr)[pc->b] = nb;
  }
  if (b1) {
    auto nb = std::make_shared<F32>(*b1);
    for (size_t c = 0; c < ch; ++c) nb->v[c] *= inv23[c];
    (*arr)[pd->b] = nb;
  }
}

// ---------------------------------------------------------------------------
// In-place drivers

// np.allclose(to_array(t), target) with the default rtol / atol.
bool AllClose(const onnx::TensorProto& t, double target) {
  const auto v = ReadNumeric(t);
  if (!v) return false;
  const double tol = 1e-8 + 1e-5 * std::fabs(target);
  for (double x : *v) {
    if (std::isfinite(x)) {
      if (!(std::fabs(x - target) <= tol)) return false;
    } else if (x != target) {
      return false;
    }
  }
  return true;
}

bool ReplaceClip6InPlace(onnx::GraphProto* g) {
  std::unordered_map<std::string, const onnx::TensorProto*> inits;
  for (const auto& t : g->initializer()) inits[t.name()] = &t;
  std::vector<std::string> drop;
  bool changed = false;
  for (int i = 0; i < g->node_size(); ++i) {
    onnx::NodeProto* n = g->mutable_node(i);
    if (n->op_type() != "Clip" || n->input_size() < 3) continue;
    const auto lo = inits.find(n->input(1));
    const auto hi = inits.find(n->input(2));
    if (lo == inits.end() || hi == inits.end()) continue;
    if (AllClose(*lo->second, 0.0) && AllClose(*hi->second, 6.0)) {
      // onnx.helper.make_node("Relu", [x], outputs, name=name), CopyFrom'd
      onnx::NodeProto relu;
      relu.add_input(n->input(0));
      for (const auto& o : n->output()) relu.add_output(o);
      if (!n->name().empty()) relu.set_name(n->name());
      relu.set_op_type("Relu");
      drop.push_back(lo->second->name());
      drop.push_back(hi->second->name());
      *n = std::move(relu);
      changed = true;
    }
  }
  std::unordered_set<std::string> used;
  for (const auto& n : g->node()) {
    for (const auto& x : n.input()) used.insert(x);
  }
  std::unordered_set<std::string> seen;
  for (const auto& name : drop) {
    if (!seen.insert(name).second || used.count(name) != 0) continue;
    auto* list = g->mutable_initializer();
    for (int i = list->size() - 1; i >= 0; --i) {
      if (list->Get(i).name() == name) list->DeleteSubrange(i, 1);
    }
  }
  return changed;
}

bool EqualizeInPlace(onnx::ModelProto* m, int64_t steps,
                     double weight_threshold, bool scale_append_bias,
                     bool scale_use_threshold,
                     double total_layer_diff_threshold,
                     const std::vector<std::string>& op_types,
                     const std::vector<std::string>& nodes_to_quantize,
                     const std::vector<std::string>& nodes_to_exclude,
                     bool replace_clip6) {
  bool changed = false;
  if (replace_clip6) changed = ReplaceClip6InPlace(m->mutable_graph());
  EqGraph eq(m, op_types, nodes_to_quantize, nodes_to_exclude);
  const auto patterns = FindPatterns(eq);
  const auto inits = eq.Inits();
  const onnx::GraphProto& g = *m->mutable_graph();
  ArrMap arr;
  for (const auto& kv : inits) {
    if (kv.second->data_type() == onnx::TensorProto::FLOAT) {
      arr[kv.first] = std::make_shared<F32>(ReadF32(*kv.second));
    }
  }
  const ArrMap original = arr;
  std::vector<const onnx::NodeProto*> nodes;
  for (const auto& n : g.node()) {
    if (n.op_type() == "Conv" || n.op_type() == "Gemm") nodes.push_back(&n);
  }

  double diff = 10.0;
  int count = 0;
  int64_t done = 0;
  while (diff > total_layer_diff_threshold && count < 20) {
    if (steps >= 0 && done >= steps) break;
    const ArrMap prev = arr;
    for (const auto& p : patterns) {
      if (!p.triple) {
        PairStep(g.node(p.n[0]), g.node(p.n[1]), &arr, inits, weight_threshold,
                 scale_append_bias, scale_use_threshold);
      } else {
        TripleStep(g.node(p.n[0]), g.node(p.n[1]), g.node(p.n[2]), &arr);
      }
    }
    // sum over Conv/Gemm nodes of mean(|float64(prev - cur)|) of the weight
    double tmp = 0.0;
    for (const auto* n : nodes) {
      const auto fit =
          std::find_if(n->input().begin(), n->input().end(),
                       [&](const std::string& i) { return inits.count(i); });
      if (fit == n->input().end()) continue;
      const std::string& first = *fit;
      const auto a = arr.find(first);
      if (a == arr.end()) continue;
      const auto& pv = prev.at(first)->v;
      const auto& cv = a->second->v;
      std::vector<double> d(cv.size());
      for (size_t k = 0; k < d.size(); ++k) {
        d[k] = std::fabs(static_cast<double>(pv[k] - cv[k]));
      }
      tmp += PairwiseSum(d.data(), d.size()) / static_cast<double>(d.size());
    }
    if (std::fabs(diff - tmp) > 1e-9) {
      count = 0;
      diff = tmp;
    } else {
      ++count;
    }
    ++done;
  }

  for (const auto& kv : arr) {
    const auto it = inits.find(kv.first);
    if (it == inits.end()) continue;
    const F32& old = *original.at(kv.first);
    const F32& cur = *kv.second;
    bool equal = old.shape == cur.shape && old.v.size() == cur.v.size();
    for (size_t k = 0; equal && k < cur.v.size(); ++k) {
      equal = old.v[k] == cur.v[k];  // NaN != NaN, as np.array_equal
    }
    if (!equal) {
      // (a NaN-holding tensor is rewritten even when nothing moved, as in
      // the original; `changed` only reports a byte-level difference)
      const std::string before = it->second->SerializeAsString();
      WriteF32(it->second, cur.shape, cur.v);
      if (it->second->SerializeAsString() != before) changed = true;
    }
  }
  return changed;
}

// _channels: static channel count (dim 1) from value_info / inputs / outputs.
int64_t Channels(const onnx::GraphProto& g, const std::string& name) {
  auto check = [&](const onnx::ValueInfoProto& vi) -> int64_t {
    if (vi.name() != name) return -1;
    const auto& dims = vi.type().tensor_type().shape().dim();
    if (dims.size() >= 2 && dims.Get(1).dim_value() > 0) {
      return dims.Get(1).dim_value();
    }
    return -1;
  };
  for (const auto& vi : g.value_info()) {
    if (int64_t c = check(vi); c > 0) return c;
  }
  for (const auto& vi : g.input()) {
    if (int64_t c = check(vi); c > 0) return c;
  }
  for (const auto& vi : g.output()) {
    if (int64_t c = check(vi); c > 0) return c;
  }
  return -1;
}

bool PadIsZero(
    const onnx::NodeProto& node,
    const std::unordered_map<std::string, onnx::TensorProto*>& inits) {
  if (const auto* mode = FindAttr(node, "mode")) {
    if (mode->type() != onnx::AttributeProto::STRING ||
        mode->s() != "constant") {
      return false;
    }
  }
  if (const auto* value = FindAttr(node, "value")) {
    double v;
    if (value->type() == onnx::AttributeProto::FLOAT) {
      v = value->f();
    } else if (value->type() == onnx::AttributeProto::INT) {
      v = static_cast<double>(value->i());
    } else {
      return false;
    }
    if (v != 0.0) return false;
  }
  if (node.input_size() >= 3 && !node.input(2).empty()) {
    const auto it = inits.find(node.input(2));
    if (it == inits.end()) return false;
    const auto v = ReadNumeric(*it->second);
    if (!v) return false;
    for (double x : *v) {
      if (x != 0.0) return false;
    }
  }
  return true;
}

int64_t ConcatOffset(const onnx::GraphProto& g, const onnx::NodeProto& node,
                     const std::string& tensor) {
  if (AttrIntOr(node, "axis", 1) != 1) return -1;
  int64_t offset = 0;
  for (const auto& x : node.input()) {
    if (x == tensor) return offset;
    const int64_t ch = Channels(g, x);
    if (ch < 0) return -1;
    offset += ch;
  }
  return -1;
}

struct StemPlan {
  int stem = -1;
  int64_t cout = 0;
  std::vector<std::pair<int, int64_t>> groups;  // (BatchNorm node, offset)
};

std::optional<StemPlan> StemGroups(const EqGraph& eq) {
  const onnx::GraphProto& g = *eq.graph();
  const auto inits = eq.Inits();
  std::unordered_set<std::string> graph_in;
  for (const auto& i : g.input()) graph_in.insert(i.name());
  StemPlan plan;
  for (int i = 0; i < g.node_size(); ++i) {
    const auto& n = g.node(i);
    if (n.op_type() != "Conv" || !eq.Should(n)) continue;
    const bool fed = std::any_of(
        n.input().begin(), n.input().end(),
        [&](const std::string& x) { return graph_in.count(x) != 0; });
    if (fed && AttrIntOr(n, "group", 1) == 1) {
      plan.stem = i;
      break;
    }
  }
  if (plan.stem < 0) return std::nullopt;
  const auto& stem = g.node(plan.stem);
  const onnx::TensorProto* w = nullptr;
  for (const auto& x : stem.input()) {
    const auto it = inits.find(x);
    if (it != inits.end()) {
      w = it->second;
      break;
    }
  }
  if (w == nullptr || w->dims_size() == 0) return std::nullopt;
  plan.cout = w->dims(0);
  std::unordered_map<std::string, std::vector<int>> consumers;
  for (int i = 0; i < g.node_size(); ++i) {
    for (const auto& x : g.node(i).input()) consumers[x].push_back(i);
  }
  static const std::set<std::string> kHomogeneous = {
      "Relu", "MaxPool", "AveragePool", "GlobalAveragePool", "Identity"};
  std::set<std::tuple<int, std::string, int64_t>> seen;
  std::deque<std::pair<std::string, int64_t>> queue;
  for (const auto& o : stem.output()) queue.emplace_back(o, 0);
  while (!queue.empty()) {
    const auto [tensor, off] = queue.front();
    queue.pop_front();
    const auto cit = consumers.find(tensor);
    if (cit == consumers.end()) continue;
    for (int idx : cit->second) {
      if (!seen.emplace(idx, tensor, off).second) continue;
      const auto& n = g.node(idx);
      if (n.op_type() == "BatchNormalization") {
        if (n.input_size() < 2) return std::nullopt;
        const auto gi = inits.find(n.input(1));
        if (gi == inits.end() || gi->second->dims_size() == 0 ||
            gi->second->dims(0) < off + plan.cout) {
          return std::nullopt;
        }
        plan.groups.emplace_back(idx, off);
        continue;
      }
      int64_t delta = 0;
      if (kHomogeneous.count(n.op_type()) != 0) {
        // positively homogeneous: passes the scale through
      } else if (n.op_type() == "Pad") {
        if (!PadIsZero(n, inits)) return std::nullopt;
      } else if (n.op_type() == "Concat") {
        delta = ConcatOffset(g, n, tensor);
        if (delta < 0) return std::nullopt;
      } else {
        return std::nullopt;
      }
      for (const auto& o : n.output()) queue.emplace_back(o, off + delta);
    }
  }
  if (plan.groups.empty()) return std::nullopt;
  return plan;
}

std::vector<float> ToF32(const std::vector<double>& v) {
  std::vector<float> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = static_cast<float>(v[i]);
  return out;
}

bool StemEqualizeInPlace(onnx::ModelProto* m,
                         const std::vector<std::string>& op_types,
                         const std::vector<std::string>& nodes_to_quantize,
                         const std::vector<std::string>& nodes_to_exclude) {
  EqGraph eq(m, op_types, nodes_to_quantize, nodes_to_exclude);
  const auto plan = StemGroups(eq);
  if (!plan) return false;
  const onnx::GraphProto& g = *m->mutable_graph();
  const auto inits = eq.Inits();
  const auto& stem = g.node(plan->stem);
  std::vector<std::string> given;
  for (const auto& x : stem.input()) {
    if (inits.count(x) != 0) given.push_back(x);
  }
  const std::string w_name = given[0];
  const std::string b_name = given.size() > 1 ? given[1] : std::string();
  const size_t cout = static_cast<size_t>(plan->cout);
  onnx::TensorProto* wt = inits.at(w_name);
  const auto wd = ReadNumeric(*wt);
  if (!wd || wd->empty()) return false;
  const std::vector<int64_t> w_shape(wt->dims().begin(), wt->dims().end());
  const std::vector<float> w = ToF32(*wd);
  const size_t per = w.size() / cout;

  // Validate everything the original would raise on before writing anything
  // (a bias without one value per channel, a BatchNormalization whose mean is
  // missing / not a 1-D constant long enough): those are left unchanged here.
  if (!b_name.empty()) {
    const auto b = ReadNumeric(*inits.at(b_name));
    if (!b || b->size() != cout) return false;
  }
  for (const auto& [bn_idx, off] : plan->groups) {
    const auto& bn = g.node(bn_idx);
    if (bn.input_size() < 4) return false;
    const auto gi = inits.find(bn.input(1));
    const auto mi = inits.find(bn.input(3));
    if (gi == inits.end() || mi == inits.end()) return false;
    if (gi->second->dims_size() != 1 || mi->second->dims_size() != 1 ||
        mi->second->dims(0) < off + plan->cout) {
      return false;
    }
    if (!ReadNumeric(*gi->second) || !ReadNumeric(*mi->second)) return false;
  }

  std::vector<float> absmax(cout);
  for (size_t c = 0; c < cout; ++c) {
    MaxAcc acc;
    for (size_t k = 0; k < per; ++k) acc.Add(std::fabs(w[c * per + k]));
    absmax[c] = acc.Get();
  }
  bool any_live = false;
  float target = -std::numeric_limits<float>::infinity();
  for (float a : absmax) {
    if (a > 1e-6f) {
      any_live = true;
      target = std::max(target, a);
    }
  }
  if (!any_live) return false;
  std::vector<float> s(cout, 1.0f);
  for (size_t c = 0; c < cout; ++c) {
    if (!(absmax[c] > 1e-6f)) continue;
    const float q = target / absmax[c];
    s[c] = std::isnan(q) ? q : std::min(std::max(q, 1.0f), 16.0f);
  }

  // w * s per output channel. (The original's s[:, None, None, None] only
  // broadcasts that way for a 4-D weight; any rank is scaled per channel
  // here.)
  // `changed` reports a byte-level difference: the original re-encodes the
  // tensors even when every scale is 1.
  std::unordered_map<const onnx::TensorProto*, std::string> before;
  auto put = [&](onnx::TensorProto* t, const std::vector<int64_t>& shape,
                 const std::vector<float>& values) {
    before.emplace(t, t->SerializeAsString());
    WriteF32(t, shape, values);
  };
  std::vector<float> nw = w;
  for (size_t i = 0; i < nw.size(); ++i) nw[i] *= s[i / per];
  put(wt, w_shape, nw);
  if (!b_name.empty()) {
    onnx::TensorProto* bt = inits.at(b_name);
    const std::vector<int64_t> shape(bt->dims().begin(), bt->dims().end());
    std::vector<float> b = ToF32(*ReadNumeric(*bt));
    for (size_t c = 0; c < cout; ++c) b[c] *= s[c];
    put(bt, shape, b);
  }
  for (const auto& [bn_idx, off] : plan->groups) {
    const auto& bn = g.node(bn_idx);
    // re-read: a tensor shared by several BatchNorms sees earlier updates
    onnx::TensorProto* gt = inits.at(bn.input(1));
    std::vector<float> gamma = ToF32(*ReadNumeric(*gt));
    onnx::TensorProto* mt = inits.at(bn.input(3));
    std::vector<float> mean = ToF32(*ReadNumeric(*mt));
    for (size_t c = 0; c < cout; ++c) {
      const size_t k = static_cast<size_t>(off) + c;
      gamma[k] = gamma[k] / s[c];
      mean[k] = mean[k] * s[c];
    }
    put(gt, {static_cast<int64_t>(gamma.size())}, gamma);
    put(mt, {static_cast<int64_t>(mean.size())}, mean);
  }
  for (const auto& [t, bytes] : before) {
    if (t->SerializeAsString() != bytes) return true;
  }
  return false;
}

void CheckBalanceMethod(const std::string& balance_method) {
  if (balance_method != "max") {
    throw std::invalid_argument("unknown CLE balance method '" +
                                balance_method + "'");
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Public API

onnx::ModelProto ReplaceClip6WithRelu(const onnx::ModelProto& model,
                                      bool* changed) {
  onnx::ModelProto m = model;
  const bool c = ReplaceClip6InPlace(m.mutable_graph());
  if (changed != nullptr) *changed = c;
  return m;
}

onnx::ModelProto QuarkEqualize(
    const onnx::ModelProto& model, int64_t steps,
    const std::string& balance_method, double weight_threshold,
    bool scale_append_bias, bool scale_use_threshold,
    double total_layer_diff_threshold, const std::vector<std::string>& op_types,
    const std::vector<std::string>& nodes_to_quantize,
    const std::vector<std::string>& nodes_to_exclude, bool replace_clip6,
    bool* changed) {
  CheckBalanceMethod(balance_method);
  onnx::ModelProto m = model;
  const bool c =
      EqualizeInPlace(&m, steps, weight_threshold, scale_append_bias,
                      scale_use_threshold, total_layer_diff_threshold, op_types,
                      nodes_to_quantize, nodes_to_exclude, replace_clip6);
  if (changed != nullptr) *changed = c;
  return m;
}

onnx::ModelProto QuarkStemEqualize(
    const onnx::ModelProto& model, const std::vector<std::string>& op_types,
    const std::vector<std::string>& nodes_to_quantize,
    const std::vector<std::string>& nodes_to_exclude, bool* changed) {
  onnx::ModelProto m = model;
  const bool c =
      StemEqualizeInPlace(&m, op_types, nodes_to_quantize, nodes_to_exclude);
  if (changed != nullptr) *changed = c;
  return m;
}

onnx::ModelProto ApplyCleConfig(const onnx::ModelProto& model, int64_t steps,
                                const std::string& balance_method,
                                double weight_threshold, bool scale_append_bias,
                                bool scale_use_threshold,
                                double total_layer_diff_threshold,
                                bool replace_clip6,
                                const std::vector<std::string>& exclude,
                                const std::vector<std::string>& op_types,
                                bool* changed) {
  CheckBalanceMethod(balance_method);
  onnx::ModelProto m = model;
  // the stem search reads static channel counts from value_info (best
  // effort, like the original's try/except around infer_shapes)
  try {
    onnx::ModelProto inferred = m;
    onnx::shape_inference::InferShapes(inferred);
    m = std::move(inferred);
  } catch (const std::exception&) {
  }
  const bool stem = StemEqualizeInPlace(&m, op_types, {}, exclude);
  const bool eq = EqualizeInPlace(
      &m, steps, weight_threshold, scale_append_bias, scale_use_threshold,
      total_layer_diff_threshold, op_types, {}, exclude, replace_clip6);
  if (changed != nullptr) *changed = stem || eq;
  return m;
}

// ---------------------------------------------------------------------------
// Registration

namespace {

PassResult WithChanged(onnx::ModelProto model, bool changed) {
  PassResult r;
  r.model = std::move(model);
  r.info.MutableObject()["changed"] = json::Value::Bool(changed);
  return r;
}

std::vector<PassOptionSpec> CleOptions() {
  return {
      OptInt("steps", 1,
             "CLESteps: sweeps over all patterns; -1 repeats until the summed "
             "weight change falls below total_layer_diff_threshold"),
      OptString("balance_method", "max",
                "CLEBalanceMethod; only \"max\" exists (as in Quark)"),
      OptFloat("weight_threshold", 0.5,
               "CLEWeightThreshold: channels whose two ranges sum to less "
               "than this keep scale 1 (with scale_use_threshold)"),
      OptBool("scale_append_bias", true,
              "CLEScaleAppendBias: the head's (shrunk) bias joins its range"),
      OptBool("scale_use_threshold", true,
              "CLEScaleUseThreshold: apply weight_threshold"),
      OptFloat("total_layer_diff_threshold", 1.9e-7,
               "CLETotalLayerDiffThreshold: convergence threshold when "
               "steps < 0"),
  };
}

}  // namespace

void RegisterQuarkEqualizationPasses() {
  {
    PassInfo p;
    p.name = "replace_clip6_with_relu";
    p.category = "transform";
    p.description =
        "Rewrites Clip(x, lo, hi) whose bounds are constant initializers "
        "allclose to 0 and 6 into Relu(x) (Quark's ReplaceClip6Relu) and "
        "drops bound initializers left unused. info: {changed}. Port of "
        "onnxsim/quark_equalization.py replace_clip6_with_relu.";
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m = ReplaceClip6WithRelu(a.model(0), &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quark_equalize";
    p.category = "transform";
    p.description =
        "Quark-faithful cross-layer equalization (Quark's cle_transforms / "
        "CLEConfig): Conv|Gemm -> [Relu|LeakyRelu|Pad|ReduceMean]* -> "
        "Conv|Gemm pairs get the sqrt(r_tail / r_head) per-channel scale, "
        "Conv -> [Relu] -> depthwise Conv -> [Relu] -> Conv triples one "
        "cube-root balance; float32 constant weights only. info: {changed}. "
        "Port of onnxsim/quark_equalization.py equalize.";
    p.options = CleOptions();
    p.options.push_back(Opt("op_types", PassOptionType::kStringList,
                            "[\"Conv\",\"Gemm\"]",
                            "op types eligible as pattern layers"));
    p.options.push_back(Opt("nodes_to_quantize", PassOptionType::kStringList,
                            "[]", "if non-empty, only these node names"));
    p.options.push_back(Opt("nodes_to_exclude", PassOptionType::kStringList,
                            "[]", "node names never touched"));
    p.options.push_back(OptBool("replace_clip6", false,
                                "ReplaceClip6Relu: Clip(0, 6) -> Relu first"));
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m = QuarkEqualize(
          a.model(0), a.GetInt("steps"), a.GetString("balance_method"),
          a.GetFloat("weight_threshold"), a.GetBool("scale_append_bias"),
          a.GetBool("scale_use_threshold"),
          a.GetFloat("total_layer_diff_threshold"), a.GetStringList("op_types"),
          a.GetStringList("nodes_to_quantize"),
          a.GetStringList("nodes_to_exclude"), a.GetBool("replace_clip6"),
          &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quark_stem_equalize";
    p.category = "transform";
    p.description =
        "Quark's stem equalization (stem_equalize_transforms): the first "
        "Conv fed by a graph input has its weak output channels scaled up by "
        "clip(max_absmax / absmax_c, 1, 16) and the inverse folded into the "
        "BatchNormalizations it reaches through Relu / pooling / Identity / "
        "zero Pad / channel Concat (exact in float). info: {changed}. Port "
        "of onnxsim/quark_equalization.py stem_equalize.";
    p.options = {
        Opt("op_types", PassOptionType::kStringList,
            "[\"Conv\",\"Gemm\",\"MatMul\"]",
            "op types eligible (the stem must be a Conv among them)"),
        Opt("nodes_to_quantize", PassOptionType::kStringList, "[]",
            "if non-empty, only these node names"),
        Opt("nodes_to_exclude", PassOptionType::kStringList, "[]",
            "node names never touched"),
    };
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m = QuarkStemEqualize(a.model(0), a.GetStringList("op_types"),
                                 a.GetStringList("nodes_to_quantize"),
                                 a.GetStringList("nodes_to_exclude"), &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "apply_cle_config";
    p.category = "transform";
    p.description =
        "Quark's pre-quantization CLE stage for a CLEConfig: best-effort "
        "shape inference, stem equalization (quark_stem_equalize), then "
        "quark_equalize, with a CLEConfig's options / extra_options "
        "(CLESteps, CLEWeightThreshold, ..., ReplaceClip6Relu) flattened "
        "into typed options. info: {changed}. Port of "
        "onnxsim/quark_equalization.py apply_cle_config (whose Python "
        "wrapper resolves the params / extra_options dicts).";
    p.options = CleOptions();
    p.options.push_back(OptBool("replace_clip6", false,
                                "ReplaceClip6Relu: Clip(0, 6) -> Relu first"));
    p.options.push_back(Opt("exclude", PassOptionType::kStringList, "[]",
                            "node names never touched"));
    p.options.push_back(Opt("op_types", PassOptionType::kStringList,
                            "[\"Conv\",\"Gemm\",\"MatMul\"]",
                            "op types eligible as pattern layers"));
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m = ApplyCleConfig(
          a.model(0), a.GetInt("steps"), a.GetString("balance_method"),
          a.GetFloat("weight_threshold"), a.GetBool("scale_append_bias"),
          a.GetBool("scale_use_threshold"),
          a.GetFloat("total_layer_diff_threshold"), a.GetBool("replace_clip6"),
          a.GetStringList("exclude"), a.GetStringList("op_types"), &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
}

}  // namespace onnxsim
