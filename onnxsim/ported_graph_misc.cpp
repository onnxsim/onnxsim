// SPDX-License-Identifier: Apache-2.0
//
// See ported_graph_misc.h. Comments here note where the C++ mirrors a
// specific detail of the Python original that output parity depends on
// (numpy's float32 arithmetic, ml_dtypes' FP8 rounding, numpy_helper's
// raw_data encoding, Python's str()/repr() of protobuf fields, the order names
// are taken in).

// Bit parity with numpy's separate float32 multiply and add: no FMA.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include "ported_graph_misc.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "onnx/defs/schema.h"
#include "onnx/shape_inference/implementation.h"
#include "pass_registry.h"
#include "qat_graph_builder.h"
#include "raw_data_le.h"

namespace onnxsim {

namespace {

// ---------------------------------------------------------------------------
// Shared helpers

// numpy_helper.from_array of a little-endian array: dims + raw_data.
template <typename T>
onnx::TensorProto FromArray(const std::string& name, int32_t data_type,
                            const std::vector<int64_t>& dims,
                            const std::vector<T>& values) {
  onnx::TensorProto t;
  for (int64_t d : dims) t.add_dims(d);
  t.set_data_type(data_type);
  t.set_raw_data(EncodeLE(values));
  t.set_name(name);
  return t;
}

// ---------------------------------------------------------------------------
// gridsample_plan.grid_sample_plan
//
// Every quantity is float32 as numpy computes it: the grid is float32 and the
// Python ints it is combined with (1, 2, dim, dim - 1, the corner offsets)
// are weak scalars that do not widen it.

std::string ShapeStr(const std::vector<int64_t>& s) {
  std::string out = "[";
  for (size_t i = 0; i < s.size(); ++i) {
    if (i) out += ", ";
    out += std::to_string(s[i]);
  }
  return out + "]";
}

// np.clip(c, 0, dim - 1).astype(np.int32). A NaN coordinate (whose numpy
// cast is platform-defined) maps to 0.
int32_t ClampIndex(float c, int64_t dim) {
  if (std::isnan(c)) return 0;
  const float hi = static_cast<float>(dim - 1);
  float v = c < 0.0f ? 0.0f : c;
  if (v > hi) v = hi;
  return static_cast<int32_t>(v);
}

// ---------------------------------------------------------------------------
// rfs.py

constexpr double kPi = 3.141592653589793;  // math.pi

double RfsMaxAmplitude() { return 1.0 / (std::sqrt(2.0) * kPi); }

std::string FormatFixed4(double v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.4f", v);
  return buf;
}

std::string Repr(double v);  // Python repr(float), below.

double CheckRfsAmplitude(double amplitude) {
  if (!(0.0 <= amplitude && amplitude < RfsMaxAmplitude())) {
    // DEFAULT_AMPLITUDE = amplitude_for_condition_number(10.0).
    const double def = RfsMaxAmplitude() * (10.0 - 1.0) / (10.0 + 1.0);
    throw std::invalid_argument(
        "rfs_amplitude must be in [0, " + FormatFixed4(RfsMaxAmplitude()) +
        ") (0 is the plain straight-through estimator; the paper's default "
        "is " +
        FormatFixed4(def) + "), got " + Repr(amplitude));
  }
  return amplitude;
}

// rfs._COS_COEFFS: (-1)**k / (2k)! for k = 6 .. 0.
std::vector<double> CosCoeffs() {
  std::vector<double> out;
  for (int k = 6; k >= 0; --k) {
    double fact = 1.0;
    for (int i = 2; i <= 2 * k; ++i) fact *= static_cast<double>(i);
    out.push_back((k % 2 == 0 ? 1.0 : -1.0) / fact);
  }
  return out;
}

// The builder-fragment protocol, as in ported_graph_grad.cpp.
void NormalizeDomains(onnx::GraphProto* graph) {
  for (onnx::NodeProto& node : *graph->mutable_node()) {
    if (!node.has_domain()) node.set_domain("");
  }
}

onnx::ModelProto DeltaModel(const GraphBuilder& b) {
  onnx::ModelProto model;
  model.set_ir_version(kStepGraphIrVersion);
  onnx::OperatorSetIdProto* opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(kStepGraphOpset);
  onnx::GraphProto* graph = model.mutable_graph();
  graph->set_name("rfs_fragment");
  for (const auto& n : b.nodes()) *graph->add_node() = n;
  for (const auto& t : b.initializer()) *graph->add_initializer() = t;
  NormalizeDomains(graph);
  return model;
}

void ResumeBuilder(GraphBuilder& b, const PassArgs& a) {
  b.ResumeNumbering(a.GetInt("counter"));
  const std::vector<double> values = a.GetFloatList("shared_const_values");
  const std::vector<std::string> names = a.GetStringList("shared_const_names");
  if (values.size() != names.size()) {
    throw std::invalid_argument(
        "shared_const_values and shared_const_names differ in length");
  }
  for (size_t i = 0; i < values.size(); ++i) {
    b.InternSharedConst(static_cast<float>(values[i]), names[i]);
  }
}

json::Value NewSharedConsts(const GraphBuilder& b,
                            const std::set<std::string>& before) {
  std::vector<std::pair<std::string, uint32_t>> fresh;
  for (const auto& entry : b.shared_consts()) {
    if (before.count(entry.second) == 0) {
      fresh.emplace_back(entry.second, entry.first);
    }
  }
  std::sort(fresh.begin(), fresh.end());
  std::vector<json::Value> out;
  for (const auto& entry : fresh) {
    float value = 0.0f;
    std::memcpy(&value, &entry.second, sizeof(value));
    out.push_back(
        json::Value::Array({json::Value::String(entry.first),
                            json::Value::Double(static_cast<double>(value))}));
  }
  return json::Value::Array(std::move(out));
}

// ---------------------------------------------------------------------------
// deepseek_fp8.py

constexpr double kFp8Max = 448.0;  // deepseek_fp8._FP8_MAX

// bias_correction._unique_name.
std::string UniqueName(const std::string& base,
                       std::unordered_set<std::string>& taken) {
  std::string name = base;
  int64_t i = 0;
  while (taken.count(name) != 0) {
    ++i;
    name = base + "_" + std::to_string(i);
  }
  taken.insert(name);
  return name;
}

// bias_correction._all_names.
std::unordered_set<std::string> AllNames(const onnx::GraphProto& g) {
  std::unordered_set<std::string> names;
  for (const auto& t : g.initializer()) names.insert(t.name());
  for (const auto& vi : g.input()) names.insert(vi.name());
  for (const auto& vi : g.output()) names.insert(vi.name());
  for (const auto& vi : g.value_info()) names.insert(vi.name());
  for (const auto& n : g.node()) {
    if (!n.name().empty()) names.insert(n.name());
    for (const auto& i : n.input()) names.insert(i);
    for (const auto& o : n.output()) names.insert(o);
  }
  return names;
}

// llm_int8._match_matmul_like: {x, w, weight_transposed}. Attributes are
// looked up as a dict, i.e. the last one of a given name wins.
struct MatMulLike {
  std::string x;
  std::string w;
  bool weight_transposed = false;
};

bool MatchMatMulLike(const onnx::NodeProto& node, MatMulLike* out) {
  std::unordered_map<std::string, const onnx::AttributeProto*> attrs;
  for (const auto& a : node.attribute()) attrs[a.name()] = &a;
  auto get = [&](const char* name) -> const onnx::AttributeProto* {
    auto it = attrs.find(name);
    return it == attrs.end() ? nullptr : it->second;
  };
  if (node.op_type() == "MatMul") {
    if (node.input_size() != 2) return false;
    *out = {node.input(0), node.input(1), false};
    return true;
  }
  if (node.op_type() == "Gemm") {
    const int n = node.input_size();
    if (n != 2 && n != 3) return false;
    const auto* trans_a = get("transA");
    if (trans_a != nullptr && trans_a->i() != 0) return false;
    const auto* alpha = get("alpha");
    if (alpha != nullptr && alpha->f() != 1.0f) return false;
    if (n == 3) {
      const auto* beta = get("beta");
      if (beta != nullptr && beta->f() != 1.0f) return false;
    }
    const auto* trans_b = get("transB");
    *out = {node.input(0), node.input(1),
            trans_b != nullptr && trans_b->i() != 0};
    return true;
  }
  return false;
}

// numpy_helper.to_array of a FLOAT tensor.
std::vector<float> ReadFloats(const onnx::TensorProto& t) {
  if (t.data_location() == onnx::TensorProto::EXTERNAL) {
    throw std::invalid_argument("tensor '" + t.name() +
                                "' uses external data; load it first");
  }
  int64_t n = 1;
  for (int64_t d : t.dims()) n *= d;
  std::vector<float> v;
  if (t.has_raw_data()) {
    v = DecodeLE<float>(t.raw_data());
  } else {
    v.assign(t.float_data().begin(), t.float_data().end());
  }
  if (static_cast<int64_t>(v.size()) != n) {
    throw std::invalid_argument("tensor '" + t.name() +
                                "': data size does not match its shape");
  }
  return v;
}

// Python's max(a, b): a unless b > a (so a NaN `a` survives).
double PyMax(double a, double b) { return b > a ? b : a; }

// np.max(np.abs(block)): NaN-propagating.
double NpMaxAbs(double acc, double v) {
  if (std::isnan(acc)) return acc;
  const double a = std::fabs(v);
  if (std::isnan(a)) return a;
  return a > acc ? a : acc;
}

// deepseek_fp8.quantize_dequantize_block_fp8 over the logical [N, K] view
// `at(n, k)` of a float32 weight; returns the float32 result in the same
// storage order.
std::vector<float> BlockFp8(const std::vector<float>& data, int64_t rows,
                            int64_t cols, bool weight_transposed,
                            int64_t block) {
  const int64_t n_ext = weight_transposed ? rows : cols;
  const int64_t k_ext = weight_transposed ? cols : rows;
  auto idx = [&](int64_t n, int64_t k) {
    return weight_transposed ? n * cols + k : k * cols + n;
  };
  std::vector<float> out(data.size());
  for (int64_t r = 0; r < n_ext; r += block) {
    for (int64_t c = 0; c < k_ext; c += block) {
      const int64_t re = std::min(n_ext, r + block);
      const int64_t ce = std::min(k_ext, c + block);
      // Starting from 0 is the same max (every |v| >= 0), and also what the
      // Python's zero padding of a ragged tile contributes.
      double m = 0.0;
      for (int64_t i = r; i < re; ++i) {
        for (int64_t j = c; j < ce; ++j) {
          m = NpMaxAbs(m, static_cast<double>(data[idx(i, j)]));
        }
      }
      const double scale = PyMax(m, 1e-12) / kFp8Max;
      for (int64_t i = r; i < re; ++i) {
        for (int64_t j = c; j < ce; ++j) {
          const double v = static_cast<double>(data[idx(i, j)]) / scale;
          double clipped = v;
          if (!std::isnan(v))
            clipped = std::min(std::max(v, -kFp8Max), kFp8Max);
          out[idx(i, j)] =
              static_cast<float>(Fp8E4M3FNRoundTripF64(clipped) * scale);
        }
      }
    }
  }
  return out;
}

onnx::AttributeProto IntAttr(const std::string& name, int64_t v) {
  onnx::AttributeProto a;
  a.set_name(name);
  a.set_type(onnx::AttributeProto::INT);
  a.set_i(v);
  return a;
}

// ---------------------------------------------------------------------------
// onnxnet_encoder.py: Python's str()/repr() of protobuf field values.

// repr(float): the shortest round-tripping digits, fixed notation for a
// decimal exponent in [-4, 16), else scientific with a 2+-digit exponent.
std::string Repr(double v) {
  if (std::isnan(v)) return "nan";
  if (std::isinf(v)) return v < 0 ? "-inf" : "inf";
  char buf[64];
  auto res =
      std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::scientific);
  std::string s(buf, res.ptr);
  std::string sign;
  if (s[0] == '-') {
    sign = "-";
    s = s.substr(1);
  }
  const size_t e = s.find('e');
  std::string digits = s.substr(0, e);
  const int exp10 = std::stoi(s.substr(e + 1));
  digits.erase(std::remove(digits.begin(), digits.end(), '.'), digits.end());
  const int decpt = exp10 + 1;
  const int nd = static_cast<int>(digits.size());
  std::string out;
  if (decpt <= -4 || decpt > 16) {
    out = digits.substr(0, 1);
    if (nd > 1) out += "." + digits.substr(1);
    char eb[16];
    std::snprintf(eb, sizeof(eb), "e%c%02d", exp10 < 0 ? '-' : '+',
                  exp10 < 0 ? -exp10 : exp10);
    out += eb;
  } else if (decpt <= 0) {
    out = "0." + std::string(static_cast<size_t>(-decpt), '0') + digits;
  } else if (decpt >= nd) {
    out = digits + std::string(static_cast<size_t>(decpt - nd), '0') + ".0";
  } else {
    out = digits.substr(0, static_cast<size_t>(decpt)) + "." +
          digits.substr(static_cast<size_t>(decpt));
  }
  return sign + out;
}

// repr(bytes).
std::string BytesRepr(const std::string& b) {
  const bool has_single = b.find('\'') != std::string::npos;
  const bool has_double = b.find('"') != std::string::npos;
  const char quote = (has_single && !has_double) ? '"' : '\'';
  std::string out = "b";
  out += quote;
  for (unsigned char c : b) {
    if (c == static_cast<unsigned char>(quote) || c == '\\') {
      out += '\\';
      out += static_cast<char>(c);
    } else if (c == '\t') {
      out += "\\t";
    } else if (c == '\n') {
      out += "\\n";
    } else if (c == '\r') {
      out += "\\r";
    } else if (c < 0x20 || c >= 0x7f) {
      char hb[8];
      std::snprintf(hb, sizeof(hb), "\\x%02x", c);
      out += hb;
    } else {
      out += static_cast<char>(c);
    }
  }
  out += quote;
  return out;
}

template <typename Seq, typename F>
std::string ListRepr(const Seq& seq, F item, const char* sep) {
  std::string out = "[";
  bool first = true;
  for (const auto& v : seq) {
    if (!first) out += sep;
    first = false;
    out += item(v);
  }
  return out + "]";
}

std::string RemoveSpaces(std::string s) {
  s.erase(std::remove(s.begin(), s.end(), ' '), s.end());
  return s;
}

// onnxnet_encoder._attribute_to_str, upstream's scalar/list field mix-up
// included (a scalar FLOAT/INT/STRING reads its *list* field).
std::string AttributeToStr(const onnx::AttributeProto& a) {
  auto flt = [](float f) { return Repr(static_cast<double>(f)); };
  auto i64 = [](int64_t i) { return std::to_string(i); };
  auto byt = [](const std::string& s) { return BytesRepr(s); };
  switch (a.type()) {
    case onnx::AttributeProto::FLOAT:
      return ListRepr(a.floats(), flt, ", ");
    case onnx::AttributeProto::FLOATS:
      return RemoveSpaces(ListRepr(a.floats(), flt, ", "));
    case onnx::AttributeProto::INT:
      return ListRepr(a.ints(), i64, ", ");
    case onnx::AttributeProto::INTS: {
      std::set<int64_t> distinct(a.ints().begin(), a.ints().end());
      if (distinct.size() == 1) return std::to_string(a.ints(0));
      return RemoveSpaces(ListRepr(a.ints(), i64, ", "));
    }
    case onnx::AttributeProto::STRING:
      return ListRepr(a.strings(), byt, ", ");
    case onnx::AttributeProto::STRINGS:
      return RemoveSpaces(ListRepr(a.strings(), byt, ", "));
    case onnx::AttributeProto::TENSOR:
    case onnx::AttributeProto::GRAPH:
    case onnx::AttributeProto::SPARSE_TENSOR:
      return "<BLOB>";
    case onnx::AttributeProto::TENSORS:
    case onnx::AttributeProto::GRAPHS:
    case onnx::AttributeProto::SPARSE_TENSORS:
      return "<BLOB,...>";
    case onnx::AttributeProto::TYPE_PROTO:
      return "<TYPE>";
    case onnx::AttributeProto::TYPE_PROTOS:
      return "<TYPE,...>";
    case onnx::AttributeProto::UNDEFINED:
      return "undefined";
    default:
      throw std::invalid_argument("Unknown attribute type: " +
                                  std::to_string(static_cast<int>(a.type())));
  }
}

std::string FormatAttrs(const onnx::NodeProto& node) {
  std::string out;
  bool first = true;
  for (const auto& a : node.attribute()) {
    const std::string s = AttributeToStr(a);
    if (s == "[]") continue;
    if (!first) out += ",";
    first = false;
    out += a.name() + "=" + s;
  }
  return out;
}

// "x".join(str(d.dim_value) for d in vi.type.tensor_type.shape.dim).
std::string DimsStr(const onnx::ValueInfoProto& vi) {
  std::string out;
  const auto& dims = vi.type().tensor_type().shape().dim();
  for (int i = 0; i < dims.size(); ++i) {
    if (i) out += "x";
    out += std::to_string(dims.Get(i).dim_value());
  }
  return out;
}

std::string Join(const std::vector<std::string>& v, const std::string& sep) {
  std::string out;
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) out += sep;
    out += v[i];
  }
  return out;
}

// name_map[key] for a key the Python indexes unguarded (a KeyError there).
const std::string& MustGet(
    const std::unordered_map<std::string, std::string>& m,
    const std::string& key) {
  auto it = m.find(key);
  if (it == m.end()) {
    throw std::invalid_argument("onnxnet_chain_slim: no name for tensor '" +
                                key + "' (KeyError in the Python original)");
  }
  return it->second;
}

const std::string& FirstOutput(const onnx::NodeProto& node) {
  if (node.output_size() == 0) {
    throw std::invalid_argument("onnxnet_chain_slim: node '" + node.name() +
                                "' (" + node.op_type() + ") has no outputs");
  }
  return node.output(0);
}

}  // namespace

// ---------------------------------------------------------------------------
// GridSamplePlan

std::vector<GridSampleTap> GridSamplePlan(
    const std::vector<int64_t>& x_shape, const std::vector<int64_t>& grid_shape,
    const std::vector<float>& grid, const std::string& mode,
    const std::string& padding_mode, bool align_corners) {
  const int64_t xd = static_cast<int64_t>(x_shape.size()) - 2;
  if (xd != 2 && xd != 3) {
    throw std::invalid_argument("GridSample supports 2-D/3-D only, got rank " +
                                std::to_string(x_shape.size()));
  }
  if (grid_shape.empty() || grid_shape.back() != xd ||
      static_cast<int64_t>(grid_shape.size()) != xd + 2) {
    throw std::invalid_argument(
        "GridSample grid shape " + ShapeStr(grid_shape) + " does not match " +
        std::to_string(xd) + "-D input of shape " + ShapeStr(x_shape));
  }
  if (padding_mode != "zeros" && padding_mode != "border") {
    throw std::invalid_argument("unsupported GridSample padding_mode '" +
                                padding_mode + "'");
  }
  if (mode != "bilinear" && mode != "linear" && mode != "nearest") {
    throw std::invalid_argument("unsupported GridSample mode '" + mode + "'");
  }
  const int64_t n = x_shape[0];
  const std::vector<int64_t> dims(x_shape.begin() + 2, x_shape.end());
  int64_t flat = 1;
  for (size_t i = 1; i + 1 < grid_shape.size(); ++i) flat *= grid_shape[i];
  const int64_t rows = n * flat;
  if (n < 0 || flat < 0 || static_cast<int64_t>(grid.size()) != rows * xd) {
    throw std::invalid_argument(
        "cannot reshape a grid of size " + std::to_string(grid.size()) +
        " into N * prod(out) * xd = " + std::to_string(rows * xd));
  }

  // _source_coordinates: spatial axis j reads grid coordinate xd - 1 - j.
  std::vector<std::vector<float>> scoord(static_cast<size_t>(xd),
                                         std::vector<float>(rows));
  for (int64_t j = 0; j < xd; ++j) {
    const float dim = static_cast<float>(dims[j]);
    const float dim_m1 = static_cast<float>(dims[j] - 1);
    for (int64_t r = 0; r < rows; ++r) {
      const float c = grid[r * xd + (xd - 1 - j)];
      float s;
      if (align_corners) {
        s = (c + 1.0f) / 2.0f * dim_m1;
      } else {
        s = ((c + 1.0f) * dim - 1.0f) / 2.0f;
      }
      scoord[j][r] = s;
    }
  }

  const bool bilinear = mode != "nearest";
  std::vector<std::vector<float>> base(static_cast<size_t>(xd),
                                       std::vector<float>(rows));
  std::vector<std::vector<float>> frac;
  for (int64_t j = 0; j < xd; ++j) {
    for (int64_t r = 0; r < rows; ++r) {
      // np.rint: round half to even (the default rounding mode).
      base[j][r] =
          bilinear ? std::floor(scoord[j][r]) : std::nearbyint(scoord[j][r]);
    }
  }
  if (bilinear) {
    frac.assign(static_cast<size_t>(xd), std::vector<float>(rows));
    for (int64_t j = 0; j < xd; ++j) {
      for (int64_t r = 0; r < rows; ++r) frac[j][r] = scoord[j][r] - base[j][r];
    }
  }
  // itertools.product([0, 1], repeat=xd): the last axis varies fastest.
  const int64_t num_taps = bilinear ? (int64_t{1} << xd) : 1;
  std::vector<GridSampleTap> plan;
  for (int64_t t = 0; t < num_taps; ++t) {
    std::vector<int> combo(static_cast<size_t>(xd), 0);
    if (bilinear) {
      for (int64_t j = 0; j < xd; ++j) combo[j] = (t >> (xd - 1 - j)) & 1;
    }
    GridSampleTap tap;
    tap.indices.assign(static_cast<size_t>(rows * (xd + 1)), 0);
    tap.gather_weight.assign(static_cast<size_t>(rows), 1.0f);
    tap.valid.assign(static_cast<size_t>(rows), 1);
    for (int64_t r = 0; r < rows; ++r) {
      float w = 1.0f;
      if (bilinear) {
        for (int64_t j = 0; j < xd; ++j) {
          const float f = combo[j] ? frac[j][r] : 1.0f - frac[j][r];
          w = w * f;
        }
      }
      tap.gather_weight[r] = w;
      tap.indices[r * (xd + 1)] = static_cast<int32_t>(r / flat);
      bool valid = true;
      for (int64_t j = 0; j < xd; ++j) {
        const float corner = base[j][r] + static_cast<float>(combo[j]);
        if (padding_mode == "zeros") {
          valid =
              valid && corner >= 0.0f && corner < static_cast<float>(dims[j]);
        }
        tap.indices[r * (xd + 1) + 1 + j] = ClampIndex(corner, dims[j]);
      }
      tap.valid[r] = valid ? 1 : 0;
    }
    plan.push_back(std::move(tap));
  }
  return plan;
}

// ---------------------------------------------------------------------------
// EmitRfsGradient. Every nested Python call is sequenced in the Python's own
// left-to-right evaluation order: the names are what differ otherwise.

std::string EmitRfsGradient(GraphBuilder& b, const std::string& x,
                            const std::string& x_q, double amplitude,
                            bool normalized) {
  const double c = std::sqrt(2.0) * kPi * CheckRfsAmplitude(amplitude);
  const std::string diff = b.Sub(x, x_q);
  const std::string d = b.Clip(diff, -0.5f, 0.5f);
  const std::string pi = b.SharedConst(static_cast<float>(kPi), "pi");
  const std::string u = b.Mul(d, pi);
  const std::string u2 = b.Mul(u, u);
  const std::vector<double> coeffs = CosCoeffs();
  std::string acc = b.SharedConst(static_cast<float>(coeffs[0]), "cos_c");
  for (size_t i = 1; i < coeffs.size(); ++i) {
    const std::string scaled = b.Mul(acc, u2);
    const std::string k = b.SharedConst(static_cast<float>(coeffs[i]), "cos_c");
    acc = b.Add(scaled, k);
  }
  const std::string rfs_c = b.SharedConst(static_cast<float>(c), "rfs_c");
  const std::string c_cos = b.Mul(acc, rfs_c);
  const std::string one = b.SharedConst(1.0f, "one");
  const std::string num = b.Sub(one, c_cos);
  const std::string den = b.Add(one, c_cos);
  const std::string g = b.Div(num, den);
  if (!normalized) return g;
  const std::string mean =
      b.Op("ReduceMean", {g}, {IntAttr("keepdims", 1)}, "rfs_mean");
  return b.Div(g, mean);
}

// ---------------------------------------------------------------------------
// Fp8E4M3FNRoundTripF64

double Fp8E4M3FNRoundTripF64(double v) {
  if (std::isnan(v) || std::isinf(v)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const double a = std::fabs(v);
  if (a == 0.0) return v;
  int e = 0;
  std::frexp(a, &e);                         // a in [2^(e-1), 2^e)
  const int exponent = std::max(e - 1, -6);  // -6: the smallest normal
  const double quantum = std::ldexp(1.0, exponent - 3);  // 3 mantissa bits
  // a / quantum is exact (a power-of-two scaling); nearbyint rounds half to
  // even, so this is one correctly rounded step straight from the double.
  const double r = std::nearbyint(a / quantum) * quantum;
  if (r > kFp8Max) return std::numeric_limits<double>::quiet_NaN();
  return std::copysign(r, v);
}

// ---------------------------------------------------------------------------
// ApplyDeepSeekFp8W8A8

onnx::ModelProto ApplyDeepSeekFp8W8A8(
    const onnx::ModelProto& model, int64_t weight_block_size,
    int64_t act_group_size, const std::vector<std::string>& skip_names,
    bool* changed) {
  if (changed) *changed = false;
  if (weight_block_size <= 0 || act_group_size <= 0) {
    throw std::invalid_argument(
        "apply_deepseek_fp8: weight_block_size and act_group_size must be "
        "positive");
  }
  onnx::ModelProto out = model;
  bool opset_ge_19 = false;
  for (const auto& o : out.opset_import()) {
    if ((o.domain().empty() || o.domain() == "ai.onnx") && o.version() >= 19) {
      opset_ge_19 = true;
    }
  }
  if (!opset_ge_19) return out;

  onnx::GraphProto* graph = out.mutable_graph();
  std::unordered_map<std::string, int> init_index;
  for (int i = 0; i < graph->initializer_size(); ++i) {
    init_index[graph->initializer(i).name()] = i;
  }
  const std::set<std::string> skip(skip_names.begin(), skip_names.end());
  struct Candidate {
    int node;
    MatMulLike m;
    int init;
  };
  std::vector<Candidate> candidates;
  for (int i = 0; i < graph->node_size(); ++i) {
    MatMulLike m;
    if (!MatchMatMulLike(graph->node(i), &m)) continue;
    if (skip.count(m.w) != 0) continue;
    auto it = init_index.find(m.w);
    if (it == init_index.end()) continue;
    const auto& w = graph->initializer(it->second);
    if (w.data_type() != onnx::TensorProto::FLOAT || w.dims_size() != 2) {
      continue;
    }
    candidates.push_back({i, m, it->second});
  }
  if (candidates.empty()) return out;
  if (changed) *changed = true;

  std::unordered_set<std::string> taken = AllNames(*graph);
  // Nodes to insert before each original node (the Python inserts them just
  // before the matched node, so they end up in candidate order right ahead
  // of it).
  std::vector<std::vector<onnx::NodeProto>> before(
      static_cast<size_t>(graph->node_size()));
  for (const Candidate& cand : candidates) {
    // Copied: appending initializers may reallocate.
    const onnx::TensorProto w_init = graph->initializer(cand.init);
    const int64_t rows = w_init.dims(0);
    const int64_t cols = w_init.dims(1);
    const std::vector<float> w = ReadFloats(w_init);
    const std::vector<float> wq =
        BlockFp8(w, rows, cols, cand.m.weight_transposed, weight_block_size);
    const std::string new_w =
        UniqueName(w_init.name() + "_deepseek_fp8", taken);
    *graph->add_initializer() =
        FromArray(new_w, onnx::TensorProto::FLOAT, {rows, cols}, wq);
    onnx::NodeProto* node = graph->mutable_node(cand.node);
    node->set_input(1, new_w);
    if (node->output_size() == 0) {
      throw std::invalid_argument("apply_deepseek_fp8: node '" + node->name() +
                                  "' has no outputs");
    }

    const std::string prefix =
        UniqueName(node->output(0) + "_deepseek_fp8", taken);
    const int64_t k = cand.m.weight_transposed ? cols : rows;
    const int64_t num_groups = (k + act_group_size - 1) / act_group_size;
    if (k % act_group_size != 0) continue;

    std::vector<onnx::NodeProto>& new_nodes = before[cand.node];
    auto op = [&](const std::string& op_type,
                  const std::vector<std::string>& inputs,
                  const std::string& tag,
                  const std::vector<onnx::AttributeProto>& attrs = {}) {
      const std::string out_name = UniqueName(prefix + "_" + tag, taken);
      const std::string node_name =
          UniqueName(prefix + "_" + tag + "_node", taken);
      onnx::NodeProto n;
      n.set_op_type(op_type);
      for (const auto& i : inputs) n.add_input(i);
      n.add_output(out_name);
      n.set_name(node_name);
      for (const auto& a : attrs) *n.add_attribute() = a;
      new_nodes.push_back(std::move(n));
      return out_name;
    };
    auto const_i64 = [&](const std::vector<int64_t>& v,
                         const std::string& tag) {
      const std::string name = UniqueName(prefix + "_" + tag, taken);
      *graph->add_initializer() = FromArray(
          name, onnx::TensorProto::INT64, {static_cast<int64_t>(v.size())}, v);
      return name;
    };
    auto const_f32 = [&](float v, const std::string& tag) {
      const std::string name = UniqueName(prefix + "_" + tag, taken);
      *graph->add_initializer() =
          FromArray(name, onnx::TensorProto::FLOAT, {}, std::vector<float>{v});
      return name;
    };

    const std::string shape_grouped =
        const_i64({-1, num_groups, act_group_size}, "shape_grp");
    const std::string shape_flat = const_i64({-1, k}, "shape_flat");
    const std::string eps = const_f32(1e-12f, "eps");
    const std::string fp8_max =
        const_f32(static_cast<float>(kFp8Max), "fp8_max");
    const std::string axes = const_i64({-1}, "axes");

    const std::string grouped =
        op("Reshape", {cand.m.x, shape_grouped}, "grouped");
    const std::string abs_grouped = op("Abs", {grouped}, "abs");
    const std::string max_grouped =
        op("ReduceMax", {abs_grouped, axes}, "max", {IntAttr("keepdims", 1)});
    const std::string safe_max = op("Clip", {max_grouped, eps}, "safe_max");
    const std::string act_scale = op("Div", {safe_max, fp8_max}, "scale");
    const std::string scaled = op("Div", {grouped, act_scale}, "scaled");
    const std::string fp8 =
        op("Cast", {scaled}, "fp8",
           {IntAttr("to", onnx::TensorProto::FLOAT8E4M3FN)});
    const std::string dequant_fp8 =
        op("Cast", {fp8}, "dequant_fp8",
           {IntAttr("to", onnx::TensorProto::FLOAT)});
    const std::string dequant_grouped =
        op("Mul", {dequant_fp8, act_scale}, "dequant_grouped");
    const std::string dequant_flat =
        op("Reshape", {dequant_grouped, shape_flat}, "dequant_flat");
    graph->mutable_node(cand.node)->set_input(0, dequant_flat);
  }

  google::protobuf::RepeatedPtrField<onnx::NodeProto> nodes;
  for (int i = 0; i < graph->node_size(); ++i) {
    for (auto& n : before[i]) *nodes.Add() = std::move(n);
    *nodes.Add() = graph->node(i);
  }
  graph->mutable_node()->Swap(&nodes);
  return out;
}

// ---------------------------------------------------------------------------
// OnnxNetChainSlim

std::string OnnxNetChainSlim(const onnx::ModelProto& model_in, bool base) {
  onnx::ModelProto model = model_in;
  onnx::shape_inference::InferShapes(model, onnx::OpSchemaRegistry::Instance(),
                                     onnx::ShapeInferenceOptions{});
  const onnx::GraphProto& g = model.graph();
  std::unordered_set<std::string> graph_inputs;
  for (const auto& i : g.input()) graph_inputs.insert(i.name());
  std::unordered_set<std::string> params;
  for (const auto& t : g.initializer()) params.insert(t.name());
  auto is_external = [&](const std::string& n) {
    return graph_inputs.count(n) != 0 || params.count(n) != 0;
  };

  std::unordered_map<std::string, std::string> name_map;
  std::string text;
  bool open = false;
  std::string open_output;

  if (base) {
    for (const auto& o : g.output()) name_map[o.name()] = "Out";
    for (const auto& node : g.node()) {
      std::vector<std::string> node_inputs;
      for (const auto& i : node.input()) {
        if (!is_external(i)) node_inputs.push_back(i);
      }
      const bool chain = node_inputs.size() == 1 && node.output_size() == 1;
      if (chain) {
        if (open && open_output != node_inputs[0]) {
          name_map[open_output] = "Value";
          text += "Value\n";
        }
        text += node.op_type() + " --> ";
        open = true;
        open_output = node.output(0);
      } else {
        if (open) {
          name_map[open_output] = "Value";
          text += "Value\n";
        }
        text += node.op_type() + " --> ";
        std::vector<std::string> outs;
        for (const auto& o : node.output()) {
          if (name_map.count(o) == 0) name_map[o] = "Value";
          outs.push_back(name_map[o]);
        }
        text += Join(outs, ", ") + "\n";
        open = false;
      }
    }
    if (open) text += MustGet(name_map, open_output);
    return text;
  }

  // _output_shapes: value_info, then graph outputs (later entries win). A
  // dim_param reads as dim_value 0, as upstream. Where upstream indexes a
  // branch point's shape unguarded, shape_or_empty renders an unresolved one
  // as "" (the Python port's own choice, kept).
  std::unordered_map<std::string, std::string> shapes;
  for (const auto& vi : g.value_info()) shapes[vi.name()] = DimsStr(vi);
  for (const auto& vi : g.output()) shapes[vi.name()] = DimsStr(vi);
  auto shape_or_empty = [&](const std::string& n) -> std::string {
    auto it = shapes.find(n);
    return it == shapes.end() ? std::string() : it->second;
  };

  for (const auto& i : g.input()) name_map[i.name()] = DimsStr(i);
  for (const auto& t : g.initializer()) {
    std::string s = "Param[";
    for (int d = 0; d < t.dims_size(); ++d) {
      if (d) s += ",";
      s += std::to_string(t.dims(d));
    }
    name_map[t.name()] = s + "]";
  }
  for (const auto& o : g.output()) name_map[o.name()] = "Out";

  int64_t value_index = 1;
  auto close_value = [&]() {
    name_map[open_output] = "Value" + std::to_string(value_index);
    ++value_index;
  };
  for (const auto& node : g.node()) {
    std::vector<std::string> node_inputs;
    std::vector<std::string> other_inputs;
    for (const auto& i : node.input()) {
      if (!is_external(i)) {
        node_inputs.push_back(i);
      } else {
        other_inputs.push_back(MustGet(name_map, i));
      }
    }
    const std::string attrs = FormatAttrs(node);
    const std::string& op_type = node.op_type();
    auto head = [&]() {
      auto it = name_map.find(node_inputs[0]);
      return it == name_map.end() ? std::string("prev") : it->second;
    };

    if (node_inputs.size() == 1 && node.output_size() == 1) {
      if (!open) {
        text += op_type + "(";
        if (!other_inputs.empty()) {
          text += head() + ", " + Join(other_inputs, ", ") + ")";
        } else {
          auto it = name_map.find(node_inputs[0]);
          text += it != name_map.end() ? it->second + ")" : "prev)";
        }
      } else if (open_output == node_inputs[0]) {
        text += op_type + "(";
        text += other_inputs.empty()
                    ? "prev)"
                    : "prev, " + Join(other_inputs, ", ") + ")";
      } else {
        close_value();
        auto it = shapes.find(open_output);
        text += name_map[open_output] +
                (it != shapes.end() ? ":" + it->second : std::string()) + "\n";
        text += op_type + "(";
        if (!other_inputs.empty()) {
          text += head() + ", " + Join(other_inputs, ", ") + ")";
        } else {
          text += ")";
        }
      }
      text += attrs.empty() ? " --> " : "(" + attrs + ") --> ";
      open = true;
      open_output = node.output(0);
    } else {
      if (open) {
        close_value();
        text +=
            name_map[open_output] + ":" + shape_or_empty(open_output) + "\n";
      }
      text += op_type + "(";
      std::vector<std::string> ins;
      for (const auto& i : node.input()) {
        auto it = name_map.find(i);
        ins.push_back(it == name_map.end() ? "prev" : it->second);
      }
      text += Join(ins, ", ");
      text += attrs.empty() ? ") --> " : ")(" + attrs + ") --> ";
      std::vector<std::string> outs;
      for (const auto& o : node.output()) {
        if (name_map.count(o) == 0) {
          name_map[o] = "Value" + std::to_string(value_index);
          ++value_index;
        }
        outs.push_back(name_map[o]);
      }
      text += Join(outs, ", ");
      text += ":" + shape_or_empty(FirstOutput(node)) + "\n";
      open = false;
    }
  }
  if (open) text += MustGet(name_map, open_output);
  return text;
}

// ---------------------------------------------------------------------------
// Registration

void RegisterGraphMiscPasses() {
  {
    PassInfo p;
    p.name = "grid_sample_plan";
    p.category = "analysis";
    p.description =
        "The host-side plan for a GridSample whose grid is a constant "
        "initializer and whose input X has a static shape: the corner taps "
        "(4 for 2-D bilinear, 8 for 3-D trilinear, 1 for nearest), each with "
        "(N, flat, 1 + xd) int32 gather_nd indices (batch index first), an "
        "(N, flat) float32 bilinear weight and an (N, flat) bool validity mask "
        "(padding_mode zeros) -- what an exporter without a grid-sample kernel "
        "lowers to gathers. Returns a model whose initializers are "
        "tap<i>_indices, tap<i>_gather_weight and tap<i>_valid. info: "
        "{num_taps, node}. Port of onnxsim/gridsample_plan.py "
        "grid_sample_plan.";
    p.options = {
        OptString("node", "",
                  "the GridSample node's name (empty: the graph's only "
                  "GridSample)"),
    };
    p.run = [](const PassArgs& a) {
      const onnx::GraphProto& g = a.model(0).graph();
      const std::string want = a.GetString("node");
      const onnx::NodeProto* node = nullptr;
      for (const auto& n : g.node()) {
        if (n.op_type() != "GridSample") continue;
        if (!want.empty() && n.name() != want) continue;
        if (node != nullptr) {
          throw std::invalid_argument(
              "grid_sample_plan: several GridSample nodes; name one with the "
              "`node` option");
        }
        node = &n;
      }
      if (node == nullptr || node->input_size() < 2) {
        throw std::invalid_argument(
            "grid_sample_plan: no GridSample node" +
            (want.empty() ? std::string() : " named '" + want + "'"));
      }
      // X's static shape, from the graph's inputs / value_info / outputs.
      const onnx::ValueInfoProto* x_vi = nullptr;
      for (const auto* list : {&g.input(), &g.value_info(), &g.output()}) {
        for (const auto& vi : *list) {
          if (x_vi == nullptr && vi.name() == node->input(0)) x_vi = &vi;
        }
      }
      if (x_vi == nullptr || !x_vi->type().tensor_type().has_shape()) {
        throw std::invalid_argument("grid_sample_plan: input '" +
                                    node->input(0) + "' has no known shape");
      }
      std::vector<int64_t> x_shape;
      for (const auto& d : x_vi->type().tensor_type().shape().dim()) {
        if (!d.has_dim_value()) {
          throw std::invalid_argument("grid_sample_plan: input '" +
                                      node->input(0) +
                                      "' has a symbolic dimension");
        }
        x_shape.push_back(d.dim_value());
      }
      const onnx::TensorProto* grid_t = nullptr;
      for (const auto& t : g.initializer()) {
        if (t.name() == node->input(1)) grid_t = &t;
      }
      if (grid_t == nullptr ||
          grid_t->data_type() != onnx::TensorProto::FLOAT) {
        throw std::invalid_argument("grid_sample_plan: grid '" +
                                    node->input(1) +
                                    "' is not a float32 initializer");
      }
      const std::vector<int64_t> grid_shape(grid_t->dims().begin(),
                                            grid_t->dims().end());
      const std::vector<float> grid = ReadFloats(*grid_t);
      std::string mode = "bilinear";
      std::string padding_mode = "zeros";
      bool align_corners = false;
      for (const auto& at : node->attribute()) {
        if (at.name() == "mode") mode = at.s();
        if (at.name() == "padding_mode") padding_mode = at.s();
        if (at.name() == "align_corners") align_corners = at.i() != 0;
      }
      const auto plan = GridSamplePlan(x_shape, grid_shape, grid, mode,
                                       padding_mode, align_corners);
      const int64_t n = x_shape[0];
      const int64_t xd = static_cast<int64_t>(x_shape.size()) - 2;
      int64_t flat = 1;
      for (size_t i = 1; i + 1 < grid_shape.size(); ++i) flat *= grid_shape[i];
      onnx::ModelProto m;
      m.set_ir_version(kStepGraphIrVersion);
      m.add_opset_import()->set_version(kStepGraphOpset);
      onnx::GraphProto* graph = m.mutable_graph();
      graph->set_name("grid_sample_plan");
      for (size_t t = 0; t < plan.size(); ++t) {
        const std::string tag = "tap" + std::to_string(t);
        *graph->add_initializer() =
            FromArray(tag + "_indices", onnx::TensorProto::INT32,
                      {n, flat, xd + 1}, plan[t].indices);
        *graph->add_initializer() =
            FromArray(tag + "_gather_weight", onnx::TensorProto::FLOAT,
                      {n, flat}, plan[t].gather_weight);
        *graph->add_initializer() = FromArray(
            tag + "_valid", onnx::TensorProto::BOOL, {n, flat}, plan[t].valid);
      }
      PassResult r;
      r.model = std::move(m);
      r.info.MutableObject()["num_taps"] =
          json::Value::Int(static_cast<int64_t>(plan.size()));
      r.info.MutableObject()["node"] = json::Value::String(node->name());
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "rfs_gradient";
    p.category = "training";
    p.description =
        "Emits the first-order Rotated Fourier Surrogate (arXiv:2612.00568) "
        "for d round(x)/dx against x's integer code x_q, using only "
        "Sub/Clip/Mul/Add/Div (cos(pi (x - x_q)) as a degree-12 polynomial), "
        "optionally divided by its ReduceMean (normalized: Equation 10, the "
        "activation variant). Takes no model; returns the new nodes and "
        "initializers of a qat_graph.GraphBuilder resumed at (prefix, "
        "counter, shared constants). info: {output, counter, shared_consts}. "
        "Port of onnxsim/rfs.py emit_rfs_gradient / "
        "emit_normalized_rfs_gradient.";
    p.model_inputs = {};
    p.options = {
        Opt("x", PassOptionType::kString, "", "the un-rounded tensor"),
        Opt("x_q", PassOptionType::kString, "", "its integer code"),
        Opt("amplitude", PassOptionType::kFloat, "",
            "the surrogate amplitude A, in [0, 1 / (sqrt(2) pi))"),
        OptBool("normalized", false, "divide by the mean (Equation 10)"),
        OptString("prefix", "", "the builder's name prefix"),
        OptInt("counter", 0, "the builder's name counter before this call"),
        Opt("shared_const_values", PassOptionType::kFloatList, "[]",
            "values of the builder's interned scalar constants"),
        Opt("shared_const_names", PassOptionType::kStringList, "[]",
            "names of the builder's interned scalar constants, same order"),
    };
    p.run = [](const PassArgs& a) {
      GraphBuilder b(a.GetString("prefix"));
      ResumeBuilder(b, a);
      std::set<std::string> before;
      for (const auto& e : b.shared_consts()) before.insert(e.second);
      const std::string out =
          EmitRfsGradient(b, a.GetString("x"), a.GetString("x_q"),
                          a.GetFloat("amplitude"), a.GetBool("normalized"));
      PassResult r;
      r.model = DeltaModel(b);
      r.info.MutableObject()["output"] = json::Value::String(out);
      r.info.MutableObject()["counter"] = json::Value::Int(b.counter());
      r.info.MutableObject()["shared_consts"] = NewSharedConsts(b, before);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "apply_deepseek_fp8_w8a8";
    p.category = "quantization";
    p.description =
        "DeepSeek-V3-style block FP8 E4M3 W8A8: every MatMul / vanilla Gemm "
        "with a constant 2-D float32 weight gets that weight replaced (under "
        "a new initializer) by its FP8 round trip with one scale per "
        "weight_block_size^2 tile, and its activation routed through a "
        "Reshape/Abs/ReduceMax/Clip/Div/Cast(FLOAT8E4M3FN)/Cast/Mul/Reshape "
        "round trip with one scale per token per act_group_size channels "
        "(skipped when that does not divide K). Opset >= 19 only. Data-free. "
        "info: {changed}. Port of onnxsim/deepseek_fp8.py apply_deepseek_fp8 "
        "(the apply_deepseek_fp8 pass is its weight-only half).";
    p.options = {
        OptInt("weight_block_size", 128, "weight tile size along both axes"),
        OptInt("act_group_size", 128, "activation channel-group size"),
        Opt("skip_names", PassOptionType::kStringList, "[]",
            "weight initializer names left unquantized"),
    };
    p.run = [](const PassArgs& a) {
      bool changed = false;
      PassResult r;
      r.model = ApplyDeepSeekFp8W8A8(a.model(0), a.GetInt("weight_block_size"),
                                     a.GetInt("act_group_size"),
                                     a.GetStringList("skip_names"), &changed);
      r.info.MutableObject()["changed"] = json::Value::Bool(changed);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "onnxnet_chain_slim";
    p.category = "analysis";
    p.description =
        "ONNX-Net's (arXiv:2510.04938) chain_slim text encoding of a graph "
        "(or, with mode chain_slim_base, its op-types-only ablation "
        "baseline), after ONNX shape inference, byte-identical to upstream's "
        "encoder including its quirks. info: {text}. Port of "
        "onnxsim/onnxnet_encoder.py chain_slim / chain_slim_base.";
    p.returns_model = false;
    p.options = {
        OptString("mode", "chain_slim", "chain_slim or chain_slim_base"),
    };
    p.run = [](const PassArgs& a) {
      const std::string mode = a.GetString("mode");
      if (mode != "chain_slim" && mode != "chain_slim_base") {
        throw std::invalid_argument(
            "onnxnet_chain_slim: mode must be chain_slim or chain_slim_base, "
            "got '" +
            mode + "'");
      }
      PassResult r;
      r.info.MutableObject()["text"] = json::Value::String(
          OnnxNetChainSlim(a.model(0), mode != "chain_slim"));
      return r;
    };
    RegisterPass(std::move(p));
  }
}

}  // namespace onnxsim
