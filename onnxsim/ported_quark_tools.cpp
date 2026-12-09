// SPDX-License-Identifier: Apache-2.0
//
// See ported_quark_tools.h. Comments here note where the C++ mirrors a
// specific detail of the Python original (onnxsim/quark_tools.py) that
// byte-for-byte output parity depends on.

#include "ported_quark_tools.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "onnx/defs/schema.h"
#include "onnx/shape_inference/implementation.h"
#include "onnx/version_converter/convert.h"
#include "pass_registry.h"
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
#include "onnxsim.h"
#endif

namespace onnxsim {

namespace {

using onnx::TensorProto;

// ---------------------------------------------------------------------------
// Shared helpers

// quark_tools._QDQ_DOMAINS / _is().
bool IsQdqDomain(const std::string& d) {
  return d.empty() || d == "ai.onnx" || d == "com.microsoft";
}
bool IsQ(const onnx::NodeProto& n) {
  return n.op_type() == "QuantizeLinear" && IsQdqDomain(n.domain());
}
bool IsDQ(const onnx::NodeProto& n) {
  return n.op_type() == "DequantizeLinear" && IsQdqDomain(n.domain());
}

bool Differs(const onnx::ModelProto& a, const onnx::ModelProto& b) {
  return a.SerializeAsString() != b.SerializeAsString();
}

void SetChanged(bool* changed, const onnx::ModelProto& in,
                const onnx::ModelProto& out) {
  if (changed != nullptr) *changed = Differs(in, out);
}

// Python's `{t.name: t for t in g.initializer}`: the last duplicate wins.
std::unordered_map<std::string, int> InitIndex(const onnx::GraphProto& g) {
  std::unordered_map<std::string, int> m;
  for (int i = 0; i < g.initializer_size(); ++i) m[g.initializer(i).name()] = i;
  return m;
}

// ---------------------------------------------------------------------------
// numpy_helper.to_array(t).astype(np.float32), and numpy_helper.from_array.

uint32_t FloatBits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
float BitsFloat(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// numpy's npy_halfbits_to_floatbits (exact; NaN payloads are kept).
float HalfToFloat(uint16_t h) {
  const uint32_t h_exp = h & 0x7c00u;
  const uint32_t f_sgn = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  if (h_exp == 0) {
    uint32_t h_sig = h & 0x03ffu;
    if (h_sig == 0) return BitsFloat(f_sgn);
    uint32_t e = 0;
    h_sig <<= 1;
    while ((h_sig & 0x0400u) == 0) {
      h_sig <<= 1;
      ++e;
    }
    const uint32_t f_exp = (127u - 15u - e) << 23;
    const uint32_t f_sig = (h_sig & 0x03ffu) << 13;
    return BitsFloat(f_sgn + f_exp + f_sig);
  }
  if (h_exp == 0x7c00u) {
    return BitsFloat(f_sgn + 0x7f800000u + ((h & 0x03ffu) << 13));
  }
  return BitsFloat(f_sgn + (((h & 0x7fffu) + 0x1c000u) << 13));
}

float Bf16ToFloat(uint16_t b) {
  return BitsFloat(static_cast<uint32_t>(b) << 16);
}

// ml_dtypes' float8 / float4 -> float32 (NaN as the canonical quiet NaN with
// the code's sign, which is what ml_dtypes produces).
float QuietNan(bool negative) {
  return BitsFloat(negative ? 0xffc00000u : 0x7fc00000u);
}

float DecodeMinifloat(uint8_t code, int exp_bits, int man_bits, int bias) {
  const bool neg = ((code >> (exp_bits + man_bits)) & 1) != 0;
  const int e = (code >> man_bits) & ((1 << exp_bits) - 1);
  const int m = code & ((1 << man_bits) - 1);
  double v;
  if (e == 0) {
    v = std::ldexp(static_cast<double>(m), 1 - bias - man_bits);
  } else {
    v = std::ldexp(static_cast<double>(m + (1 << man_bits)),
                   e - bias - man_bits);
  }
  return static_cast<float>(neg ? -v : v);
}

float Float8ToFloat(int32_t type, uint8_t c) {
  switch (type) {
    case TensorProto::FLOAT8E4M3FN:
      if ((c & 0x7f) == 0x7f) return QuietNan(c & 0x80);
      return DecodeMinifloat(c, 4, 3, 7);
    case TensorProto::FLOAT8E4M3FNUZ:
      if (c == 0x80) return QuietNan(true);
      return DecodeMinifloat(c, 4, 3, 8);
    case TensorProto::FLOAT8E5M2:
      if ((c & 0x7f) > 0x7c) return QuietNan(c & 0x80);
      if ((c & 0x7f) == 0x7c) {
        return (c & 0x80) ? -INFINITY : INFINITY;
      }
      return DecodeMinifloat(c, 5, 2, 15);
    case TensorProto::FLOAT8E5M2FNUZ:
      if (c == 0x80) return QuietNan(true);
      return DecodeMinifloat(c, 5, 2, 16);
    case TensorProto::FLOAT8E8M0:
      if (c == 0xff) return QuietNan(false);
      return static_cast<float>(std::ldexp(1.0, static_cast<int>(c) - 127));
    case TensorProto::FLOAT4E2M1:
      return DecodeMinifloat(c & 0x0f, 2, 1, 1);
    default:
      break;
  }
  throw std::runtime_error("unsupported minifloat type");
}

int64_t NumElements(const std::vector<int64_t>& dims) {
  int64_t n = 1;
  for (int64_t d : dims) n *= d;
  return n;
}

std::vector<int64_t> Dims(const TensorProto& t) {
  return {t.dims().begin(), t.dims().end()};
}

void CheckReadable(const TensorProto& t) {
  if (t.has_segment()) {
    throw std::invalid_argument("Currently not supporting loading segments.");
  }
  if (t.data_location() == TensorProto::EXTERNAL) {
    throw std::runtime_error("tensor '" + t.name() +
                             "' uses external data; load it first");
  }
  if (t.data_type() == TensorProto::UNDEFINED) {
    throw std::invalid_argument(
        "The element type in the input tensor is UNDEFINED.");
  }
}

[[noreturn]] void SizeMismatch(const TensorProto& t) {
  throw std::invalid_argument("tensor '" + t.name() +
                              "': data size does not match its shape");
}

// Python float_data access goes through a C double, which quiets a
// signalling NaN; mirror that for typed float fields.
float QuietIfNan(float f) {
  if (std::isnan(f)) return BitsFloat(FloatBits(f) | 0x00400000u);
  return f;
}

// The stored element codes of a sub-byte tensor (unpacked, low bits first),
// as numpy_helper._unpack_4bit / _unpack_2bit produce them.
std::vector<uint8_t> UnpackSubByte(const TensorProto& t,
                                   const std::vector<uint8_t>& packed, int bits,
                                   int64_t n) {
  const int per = 8 / bits;
  std::vector<uint8_t> out;
  out.reserve(packed.size() * per);
  for (uint8_t b : packed) {
    for (int k = 0; k < per; ++k) {
      out.push_back(
          static_cast<uint8_t>((b >> (k * bits)) & ((1 << bits) - 1)));
    }
  }
  const int64_t got = static_cast<int64_t>(out.size());
  if (bits == 4) {
    if (got == n + 1) out.pop_back();
  } else if (got > n) {
    out.resize(static_cast<size_t>(n));
  }
  if (static_cast<int64_t>(out.size()) != n) SizeMismatch(t);
  return out;
}

// numpy_helper.to_array(t).astype(np.float32), for every numeric type.
std::vector<float> ToFloat32(const TensorProto& t) {
  CheckReadable(t);
  const int32_t type = t.data_type();
  const int64_t n = NumElements(Dims(t));
  std::vector<float> out;
  out.reserve(static_cast<size_t>(n > 0 ? n : 0));

  auto sub_byte = [&](const std::vector<uint8_t>& packed, int bits) {
    for (uint8_t c : UnpackSubByte(t, packed, bits, n)) {
      if (type == TensorProto::INT4) {
        out.push_back(static_cast<float>(c >= 8 ? c - 16 : c));
      } else if (type == TensorProto::INT2) {
        out.push_back(static_cast<float>(c >= 2 ? c - 4 : c));
      } else if (type == TensorProto::FLOAT4E2M1) {
        out.push_back(Float8ToFloat(type, c));
      } else {
        out.push_back(static_cast<float>(c));
      }
    }
  };
  const bool is_sub_byte =
      type == TensorProto::INT4 || type == TensorProto::UINT4 ||
      type == TensorProto::FLOAT4E2M1 || type == TensorProto::INT2 ||
      type == TensorProto::UINT2;
  const int sub_bits =
      (type == TensorProto::INT2 || type == TensorProto::UINT2) ? 2 : 4;

  if (t.has_raw_data()) {
    const std::string& raw = t.raw_data();
    const auto* p = reinterpret_cast<const uint8_t*>(raw.data());
    if (is_sub_byte) {
      sub_byte(std::vector<uint8_t>(p, p + raw.size()), sub_bits);
      return out;
    }
    size_t item = 0;
    switch (type) {
      case TensorProto::FLOAT:
      case TensorProto::INT32:
      case TensorProto::UINT32:
        item = 4;
        break;
      case TensorProto::DOUBLE:
      case TensorProto::INT64:
      case TensorProto::UINT64:
        item = 8;
        break;
      case TensorProto::FLOAT16:
      case TensorProto::BFLOAT16:
      case TensorProto::INT16:
      case TensorProto::UINT16:
        item = 2;
        break;
      case TensorProto::INT8:
      case TensorProto::UINT8:
      case TensorProto::BOOL:
      case TensorProto::FLOAT8E4M3FN:
      case TensorProto::FLOAT8E4M3FNUZ:
      case TensorProto::FLOAT8E5M2:
      case TensorProto::FLOAT8E5M2FNUZ:
      case TensorProto::FLOAT8E8M0:
        item = 1;
        break;
      default:
        throw std::invalid_argument("tensor '" + t.name() +
                                    "': unsupported data type " +
                                    std::to_string(type));
    }
    if (raw.size() % item != 0 ||
        static_cast<int64_t>(raw.size() / item) != n) {
      SizeMismatch(t);
    }
    for (int64_t i = 0; i < n; ++i) {
      const uint8_t* e = p + i * item;
      switch (type) {
        case TensorProto::FLOAT: {
          float v;
          std::memcpy(&v, e, 4);
          out.push_back(v);
          break;
        }
        case TensorProto::INT32: {
          int32_t v;
          std::memcpy(&v, e, 4);
          out.push_back(static_cast<float>(v));
          break;
        }
        case TensorProto::UINT32: {
          uint32_t v;
          std::memcpy(&v, e, 4);
          out.push_back(static_cast<float>(v));
          break;
        }
        case TensorProto::DOUBLE: {
          double v;
          std::memcpy(&v, e, 8);
          out.push_back(static_cast<float>(v));
          break;
        }
        case TensorProto::INT64: {
          int64_t v;
          std::memcpy(&v, e, 8);
          out.push_back(static_cast<float>(v));
          break;
        }
        case TensorProto::UINT64: {
          uint64_t v;
          std::memcpy(&v, e, 8);
          out.push_back(static_cast<float>(v));
          break;
        }
        case TensorProto::FLOAT16:
        case TensorProto::BFLOAT16:
        case TensorProto::INT16:
        case TensorProto::UINT16: {
          uint16_t v;
          std::memcpy(&v, e, 2);
          if (type == TensorProto::FLOAT16) {
            out.push_back(HalfToFloat(v));
          } else if (type == TensorProto::BFLOAT16) {
            out.push_back(Bf16ToFloat(v));
          } else if (type == TensorProto::INT16) {
            out.push_back(static_cast<float>(static_cast<int16_t>(v)));
          } else {
            out.push_back(static_cast<float>(v));
          }
          break;
        }
        case TensorProto::INT8:
          out.push_back(static_cast<float>(static_cast<int8_t>(*e)));
          break;
        case TensorProto::UINT8:
          out.push_back(static_cast<float>(*e));
          break;
        case TensorProto::BOOL:
          out.push_back(*e != 0 ? 1.0f : 0.0f);
          break;
        default:
          out.push_back(Float8ToFloat(type, *e));
          break;
      }
    }
    return out;
  }

  // Typed fields (numpy_helper.to_array's non-raw branches).
  auto check = [&](int64_t got) {
    if (got != n) SizeMismatch(t);
  };
  if (is_sub_byte) {
    std::vector<uint8_t> packed;
    for (int32_t v : t.int32_data()) packed.push_back(static_cast<uint8_t>(v));
    sub_byte(packed, sub_bits);
    return out;
  }
  switch (type) {
    case TensorProto::FLOAT:
      check(t.float_data_size());
      for (float v : t.float_data()) out.push_back(QuietIfNan(v));
      break;
    case TensorProto::DOUBLE:
      check(t.double_data_size());
      for (double v : t.double_data()) out.push_back(static_cast<float>(v));
      break;
    case TensorProto::INT64:
      check(t.int64_data_size());
      for (int64_t v : t.int64_data()) out.push_back(static_cast<float>(v));
      break;
    case TensorProto::UINT64:
      check(t.uint64_data_size());
      for (uint64_t v : t.uint64_data()) out.push_back(static_cast<float>(v));
      break;
    case TensorProto::UINT32:
      check(t.uint64_data_size());
      for (uint64_t v : t.uint64_data()) {
        out.push_back(static_cast<float>(static_cast<uint32_t>(v)));
      }
      break;
    case TensorProto::INT32:
      check(t.int32_data_size());
      for (int32_t v : t.int32_data()) out.push_back(static_cast<float>(v));
      break;
    case TensorProto::INT8:
      check(t.int32_data_size());
      for (int32_t v : t.int32_data()) {
        out.push_back(static_cast<float>(static_cast<int8_t>(v)));
      }
      break;
    case TensorProto::UINT8:
      check(t.int32_data_size());
      for (int32_t v : t.int32_data()) {
        out.push_back(static_cast<float>(static_cast<uint8_t>(v)));
      }
      break;
    case TensorProto::FLOAT16:
    case TensorProto::BFLOAT16:
    case TensorProto::INT16:
    case TensorProto::UINT16:
      check(t.int32_data_size());
      for (int32_t v32 : t.int32_data()) {
        const auto v = static_cast<uint16_t>(v32);
        if (type == TensorProto::FLOAT16) {
          out.push_back(HalfToFloat(v));
        } else if (type == TensorProto::BFLOAT16) {
          out.push_back(Bf16ToFloat(v));
        } else if (type == TensorProto::INT16) {
          out.push_back(static_cast<float>(static_cast<int16_t>(v)));
        } else {
          out.push_back(static_cast<float>(v));
        }
      }
      break;
    case TensorProto::BOOL:
    case TensorProto::FLOAT8E4M3FN:
    case TensorProto::FLOAT8E4M3FNUZ:
    case TensorProto::FLOAT8E5M2:
    case TensorProto::FLOAT8E5M2FNUZ:
    case TensorProto::FLOAT8E8M0:
      check(t.int32_data_size());
      for (int32_t v32 : t.int32_data()) {
        const auto v = static_cast<uint8_t>(v32);
        if (type == TensorProto::BOOL) {
          out.push_back(v != 0 ? 1.0f : 0.0f);
        } else {
          out.push_back(Float8ToFloat(type, v));
        }
      }
      break;
    default:
      throw std::invalid_argument("tensor '" + t.name() +
                                  "': unsupported data type " +
                                  std::to_string(type));
  }
  return out;
}

// numpy_helper.to_array for a DOUBLE tensor.
std::vector<double> ToDoubles(const TensorProto& t) {
  CheckReadable(t);
  const int64_t n = NumElements(Dims(t));
  std::vector<double> out;
  if (t.has_raw_data()) {
    if (t.raw_data().size() != static_cast<size_t>(n) * 8) SizeMismatch(t);
    out.resize(static_cast<size_t>(n));
    if (n > 0) std::memcpy(out.data(), t.raw_data().data(), n * 8);
    return out;
  }
  if (t.double_data_size() != n) SizeMismatch(t);
  return {t.double_data().begin(), t.double_data().end()};
}

// numpy_helper.from_array(arr, name): dims, data_type, name (only if
// non-empty) and raw_data (always set, even when empty) -- nothing else.
TensorProto FromRaw(const std::string& name, const std::vector<int64_t>& dims,
                    int32_t data_type, std::string raw) {
  TensorProto t;
  for (int64_t d : dims) t.add_dims(d);
  if (!name.empty()) t.set_name(name);
  t.set_data_type(data_type);
  t.set_raw_data(std::move(raw));
  return t;
}

TensorProto FromFloat32(const std::string& name,
                        const std::vector<int64_t>& dims,
                        const std::vector<float>& v) {
  std::string raw(v.size() * 4, '\0');
  if (!v.empty()) std::memcpy(&raw[0], v.data(), v.size() * 4);
  return FromRaw(name, dims, TensorProto::FLOAT, std::move(raw));
}

// ---------------------------------------------------------------------------
// numpy broadcasting for _dequantize.

struct Array {
  std::vector<int64_t> shape;
  std::vector<float> data;
};

std::vector<int64_t> BroadcastShape(const std::vector<int64_t>& a,
                                    const std::vector<int64_t>& b) {
  const size_t nd = std::max(a.size(), b.size());
  std::vector<int64_t> out(nd);
  for (size_t i = 0; i < nd; ++i) {
    const int64_t da = i < nd - a.size() ? 1 : a[i - (nd - a.size())];
    const int64_t db = i < nd - b.size() ? 1 : b[i - (nd - b.size())];
    if (da != db && da != 1 && db != 1) {
      throw std::invalid_argument("operands could not be broadcast together");
    }
    out[i] = da == 1 ? db : da;
  }
  return out;
}

template <typename F>
Array Broadcast2(const Array& a, const Array& b, F f) {
  Array r;
  r.shape = BroadcastShape(a.shape, b.shape);
  const size_t nd = r.shape.size();
  const int64_t n = NumElements(r.shape);
  auto strides = [&](const std::vector<int64_t>& s) {
    std::vector<int64_t> st(nd, 0);
    int64_t acc = 1;
    for (size_t k = 0; k < s.size(); ++k) {
      const size_t i = s.size() - 1 - k;
      const size_t o = nd - 1 - k;
      st[o] = s[i] == 1 ? 0 : acc;
      acc *= s[i];
    }
    return st;
  };
  const auto sa = strides(a.shape);
  const auto sb = strides(b.shape);
  r.data.resize(static_cast<size_t>(n));
  std::vector<int64_t> idx(nd, 0);
  for (int64_t lin = 0; lin < n; ++lin) {
    int64_t ia = 0, ib = 0;
    for (size_t d = 0; d < nd; ++d) {
      ia += idx[d] * sa[d];
      ib += idx[d] * sb[d];
    }
    r.data[static_cast<size_t>(lin)] =
        f(a.data[static_cast<size_t>(ia)], b.data[static_cast<size_t>(ib)]);
    for (size_t d = nd; d-- > 0;) {
      if (++idx[d] < r.shape[d]) break;
      idx[d] = 0;
    }
  }
  return r;
}

// quark_tools._dequantize: ((x - z) * s) in float32, per-axis scale/zero
// point reshaped onto `axis` when the scale is a 1-D tensor of size > 1.
Array Dequantize(Array x, Array s, std::optional<Array> zp, int64_t axis) {
  Array z = zp ? std::move(*zp) : Array{{}, {0.0f}};
  if (s.shape.size() == 1 && s.data.size() > 1) {
    const auto nd = static_cast<int64_t>(x.shape.size());
    if (nd == 0) throw std::invalid_argument("integer modulo by zero");
    int64_t ax = axis % nd;
    if (ax < 0) ax += nd;  // Python's modulo is non-negative
    std::vector<int64_t> shape(static_cast<size_t>(nd), 1);
    shape[static_cast<size_t>(ax)] = static_cast<int64_t>(s.data.size());
    s.shape = shape;
    if (z.shape.size() == 1 && z.data.size() > 1) {
      shape[static_cast<size_t>(ax)] = static_cast<int64_t>(z.data.size());
      z.shape = shape;
    }
  }
  const Array d = Broadcast2(x, z, [](float a, float b) { return a - b; });
  return Broadcast2(d, s, [](float a, float b) { return a * b; });
}

Array AsArray(const TensorProto& t) { return {Dims(t), ToFloat32(t)}; }

}  // namespace

// ---------------------------------------------------------------------------
// remove_qdq

onnx::ModelProto RemoveQdq(const onnx::ModelProto& model, bool fold_weights,
                           bool* changed) {
  onnx::ModelProto m = model;
  onnx::GraphProto* g = m.mutable_graph();
  const auto inits = InitIndex(*g);
  std::unordered_set<std::string> graph_outputs;
  for (const auto& o : g->output()) graph_outputs.insert(o.name());
  std::vector<std::string> removed_inputs;
  std::set<int> drop;
  std::unordered_map<std::string, std::string> replace_with;
  std::map<int, onnx::NodeProto> identities;
  std::vector<TensorProto> new_inits;

  const int num_nodes = g->node_size();
  std::unordered_map<std::string, std::vector<int>> consumers;
  for (int i = 0; i < num_nodes; ++i) {
    for (const auto& x : g->node(i).input()) consumers[x].push_back(i);
  }

  if (fold_weights) {
    for (int i = 0; i < num_nodes; ++i) {
      const auto& n = g->node(i);
      if (!IsDQ(n) || n.output_size() == 0 ||
          graph_outputs.count(n.output(0)) != 0) {
        continue;
      }
      std::vector<std::string> ins(n.input().begin(), n.input().end());
      while (ins.size() < 3) ins.emplace_back();
      const std::string& x = ins[0];
      const std::string& s = ins[1];
      const std::string& z = ins[2];
      if (inits.count(x) == 0 || inits.count(s) == 0 ||
          (!z.empty() && inits.count(z) == 0)) {
        continue;
      }
      bool blocked = false;
      for (const auto& a : n.attribute()) {
        if (a.name() == "block_size" && a.i() > 0) blocked = true;
      }
      if (blocked) continue;
      int64_t axis = 1;
      for (const auto& a : n.attribute()) {
        if (a.name() == "axis") {
          axis = a.i();
          break;
        }
      }
      std::optional<Array> zp;
      if (!z.empty()) zp = AsArray(g->initializer(inits.at(z)));
      const Array w =
          Dequantize(AsArray(g->initializer(inits.at(x))),
                     AsArray(g->initializer(inits.at(s))), std::move(zp), axis);
      new_inits.push_back(FromFloat32(n.output(0), w.shape, w.data));
      drop.insert(i);
      for (const auto* v : {&x, &s, &z}) {
        if (!v->empty()) removed_inputs.push_back(*v);
      }
    }
  }

  for (int qi = 0; qi < num_nodes; ++qi) {
    const auto& q = g->node(qi);
    if (!IsQ(q) || q.output_size() == 0 ||
        graph_outputs.count(q.output(0)) != 0) {
      continue;
    }
    auto it = consumers.find(q.output(0));
    if (it == consumers.end() || it->second.empty()) continue;
    const std::vector<int> users = it->second;
    bool all_dq = true;
    for (int u : users) {
      if (!IsDQ(g->node(u)) || drop.count(u) != 0) all_dq = false;
    }
    if (!all_dq) continue;
    drop.insert(qi);
    for (int k = 1; k < q.input_size(); ++k) {
      if (!q.input(k).empty()) removed_inputs.push_back(q.input(k));
    }
    for (int u : users) {
      const auto& dq = g->node(u);
      drop.insert(u);
      for (int k = 1; k < dq.input_size(); ++k) {
        if (!dq.input(k).empty()) removed_inputs.push_back(dq.input(k));
      }
      if (graph_outputs.count(dq.output(0)) != 0) {
        onnx::NodeProto id;
        id.set_op_type("Identity");
        id.add_input(q.input(0));
        id.add_output(dq.output(0));
        identities[u] = std::move(id);
      } else {
        replace_with[dq.output(0)] = q.input(0);
      }
    }
  }

  auto resolve = [&](std::string name) {
    // Bounded: a cyclic chain (an invalid graph) would hang the Python.
    for (size_t guard = 0; guard <= replace_with.size(); ++guard) {
      auto r = replace_with.find(name);
      if (r == replace_with.end()) break;
      name = r->second;
    }
    return name;
  };

  std::vector<onnx::NodeProto> kept;
  for (int i = 0; i < num_nodes; ++i) {
    auto idn = identities.find(i);
    if (idn != identities.end()) {
      kept.push_back(idn->second);
    } else if (drop.count(i) == 0) {
      onnx::NodeProto n = g->node(i);
      for (int k = 0; k < n.input_size(); ++k) {
        if (replace_with.count(n.input(k)) != 0) {
          n.set_input(k, resolve(n.input(k)));
        }
      }
      kept.push_back(std::move(n));
    }
  }
  g->clear_node();
  for (auto& n : kept) *g->add_node() = std::move(n);
  for (auto& t : new_inits) *g->add_initializer() = std::move(t);

  std::unordered_set<std::string> referenced = graph_outputs;
  for (const auto& n : g->node()) {
    for (const auto& x : n.input()) referenced.insert(x);
  }
  std::unordered_set<std::string> unused;
  for (const auto& r : removed_inputs) {
    if (referenced.count(r) == 0) unused.insert(r);
  }
  if (!unused.empty()) {
    google::protobuf::RepeatedPtrField<TensorProto> keep;
    for (auto& t : *g->mutable_initializer()) {
      if (unused.count(t.name()) == 0) *keep.Add() = std::move(t);
    }
    g->mutable_initializer()->Swap(&keep);
  }
  SetChanged(changed, model, m);
  return m;
}

// ---------------------------------------------------------------------------
// convert_shared_initializer_to_unique

onnx::ModelProto ConvertSharedInitializerToUnique(const onnx::ModelProto& model,
                                                  bool* changed) {
  onnx::ModelProto m = model;
  onnx::GraphProto* g = m.mutable_graph();
  const auto inits = InitIndex(*g);
  // Snapshot of the tensors being copied (the graph's initializer list grows
  // while we go, which may move them).
  std::unordered_map<std::string, int64_t> seen;
  std::vector<TensorProto> dups;
  for (auto& n : *g->mutable_node()) {
    std::unordered_map<std::string, std::string> renamed;
    for (int i = 0; i < n.input_size(); ++i) {
      const std::string x = n.input(i);
      if (inits.count(x) == 0) continue;
      auto r = renamed.find(x);
      if (r != renamed.end()) {
        n.set_input(i, r->second);
        continue;
      }
      const int64_t k = seen[x]++;
      if (k == 0) {
        renamed[x] = x;
        continue;
      }
      const std::string new_name = x + "_copy" + std::to_string(k);
      TensorProto dup = g->initializer(inits.at(x));
      dup.set_name(new_name);
      dups.push_back(std::move(dup));
      renamed[x] = new_name;
      n.set_input(i, new_name);
    }
  }
  for (auto& t : dups) *g->add_initializer() = std::move(t);
  SetChanged(changed, model, m);
  return m;
}

// ---------------------------------------------------------------------------
// convert_dynamic_to_fixed

namespace {

// onnx.shape_inference.infer_shapes(m) with its defaults (check_type=False,
// strict_mode=False, data_prop=False).
void InferShapesInPlace(onnx::ModelProto* m) {
  onnx::ShapeInferenceOptions options{false, 0, false};
  onnx::shape_inference::InferShapes(*m, onnx::OpSchemaRegistry::Instance(),
                                     options);
}

}  // namespace

onnx::ModelProto ConvertDynamicToFixed(
    const onnx::ModelProto& model,
    const std::vector<std::pair<std::string, std::vector<int64_t>>>&
        input_shapes,
    bool* changed) {
  onnx::ModelProto m = model;
  onnx::GraphProto* g = m.mutable_graph();
  std::unordered_map<std::string, int> by_name;
  for (int i = 0; i < g->input_size(); ++i) by_name[g->input(i).name()] = i;
  for (const auto& [name, dims] : input_shapes) {
    auto it = by_name.find(name);
    if (it == by_name.end()) {
      throw std::invalid_argument("'" + name + "' is not a graph input");
    }
    const auto& shape = g->input(it->second).type().tensor_type().shape();
    if (static_cast<size_t>(shape.dim_size()) != dims.size()) {
      throw std::invalid_argument("'" + name + "' has rank " +
                                  std::to_string(shape.dim_size()) + ", got " +
                                  std::to_string(dims.size()) + " dims");
    }
    if (dims.empty()) continue;
    auto* mshape = g->mutable_input(it->second)
                       ->mutable_type()
                       ->mutable_tensor_type()
                       ->mutable_shape();
    for (size_t k = 0; k < dims.size(); ++k) {
      auto* d = mshape->mutable_dim(static_cast<int>(k));
      d->clear_dim_param();
      d->set_dim_value(dims[k]);
    }
  }
  g->clear_value_info();
  for (auto& o : *g->mutable_output()) {
    if (!o.type().has_tensor_type() || !o.type().tensor_type().has_shape()) {
      continue;
    }
    for (auto& d : *o.mutable_type()
                        ->mutable_tensor_type()
                        ->mutable_shape()
                        ->mutable_dim()) {
      d.Clear();
    }
  }
  InferShapesInPlace(&m);
  SetChanged(changed, model, m);
  return m;
}

// ---------------------------------------------------------------------------
// replace_inf_weights

onnx::ModelProto ReplaceInfWeights(const onnx::ModelProto& model,
                                   double max_value, bool* changed) {
  onnx::ModelProto m = model;
  for (auto& t : *m.mutable_graph()->mutable_initializer()) {
    const bool is_f32 = t.data_type() == TensorProto::FLOAT;
    if (!is_f32 && t.data_type() != TensorProto::DOUBLE) continue;
    const std::vector<int64_t> dims = Dims(t);
    std::string raw;
    if (is_f32) {
      // Kept as floats so every non-inf element keeps its exact bits.
      std::vector<float> arr = ToFloat32(t);
      bool any_inf = false;
      for (float v : arr) any_inf = any_inf || std::isinf(v);
      if (!any_inf) continue;
      // np.where(..., max_value, arr).astype(float32): one double -> float
      // rounding of +-max_value.
      const float pos = static_cast<float>(max_value);
      const float neg = static_cast<float>(-max_value);
      for (float& v : arr) {
        if (std::isinf(v)) v = v > 0 ? pos : neg;
      }
      raw.assign(arr.size() * 4, '\0');
      if (!arr.empty()) std::memcpy(&raw[0], arr.data(), arr.size() * 4);
    } else {
      std::vector<double> arr = ToDoubles(t);
      bool any_inf = false;
      for (double v : arr) any_inf = any_inf || std::isinf(v);
      if (!any_inf) continue;
      for (double& v : arr) {
        if (std::isinf(v)) v = v > 0 ? max_value : -max_value;
      }
      raw.assign(arr.size() * 8, '\0');
      if (!arr.empty()) std::memcpy(&raw[0], arr.data(), arr.size() * 8);
    }
    t = FromRaw(t.name(), dims, t.data_type(), std::move(raw));
  }
  SetChanged(changed, model, m);
  return m;
}

// ---------------------------------------------------------------------------
// convert_s8s8_to_u8s8

onnx::ModelProto ConvertS8S8ToU8S8(const onnx::ModelProto& model,
                                   bool* changed) {
  onnx::ModelProto m = model;
  onnx::GraphProto* g = m.mutable_graph();
  const auto inits = InitIndex(*g);
  std::unordered_set<std::string> graph_outputs;
  for (const auto& o : g->output()) graph_outputs.insert(o.name());
  const int num_nodes = g->node_size();
  std::unordered_map<std::string, std::vector<int>> consumers;
  for (int i = 0; i < num_nodes; ++i) {
    for (const auto& x : g->node(i).input()) consumers[x].push_back(i);
  }
  auto is_int8_const = [&](const std::string& name) {
    if (name.empty()) return false;
    auto it = inits.find(name);
    return it != inits.end() &&
           g->initializer(it->second).data_type() == TensorProto::INT8;
  };

  std::set<int> convert;
  for (int qi = 0; qi < num_nodes; ++qi) {
    const auto& q = g->node(qi);
    if (!IsQ(q) || q.input_size() < 3 || inits.count(q.input(0)) != 0) {
      continue;
    }
    if (!is_int8_const(q.input(2))) continue;
    if (q.output_size() == 0) continue;
    std::vector<int> users;
    auto cit = consumers.find(q.output(0));
    if (cit != consumers.end()) users = cit->second;
    std::vector<int> dqs;
    for (int u : users) {
      const auto& un = g->node(u);
      if (IsDQ(un) && un.input_size() > 0 && un.input(0) == q.output(0)) {
        dqs.push_back(u);
      }
    }
    if (users.empty() || dqs.size() != users.size() ||
        graph_outputs.count(q.output(0)) != 0) {
      continue;
    }
    bool ok = true;
    for (int d : dqs) {
      const auto& dn = g->node(d);
      if (dn.input_size() < 3 || !is_int8_const(dn.input(2))) ok = false;
    }
    if (!ok) continue;
    convert.insert(qi);
    for (int d : dqs) convert.insert(d);
  }

  std::unordered_map<std::string, std::vector<int>> users_of_zp;
  for (int i = 0; i < num_nodes; ++i) {
    const auto& n = g->node(i);
    if (n.input_size() >= 3 && inits.count(n.input(2)) != 0) {
      users_of_zp[n.input(2)].push_back(i);
    }
  }

  std::unordered_map<std::string, std::string> shifted;
  std::vector<TensorProto> appended;
  for (int i = 0; i < num_nodes; ++i) {
    if (convert.count(i) == 0) continue;
    const std::string zp = g->node(i).input(2);
    if (shifted.count(zp) == 0) {
      const int zi = inits.at(zp);
      const std::vector<float> arr = ToFloat32(g->initializer(zi));
      const std::vector<int64_t> dims = Dims(g->initializer(zi));
      std::string raw(arr.size(), '\0');
      for (size_t k = 0; k < arr.size(); ++k) {
        raw[k] = static_cast<char>(
            static_cast<uint8_t>(static_cast<int>(arr[k]) + 128));
      }
      bool all_converted = true;
      for (int u : users_of_zp[zp]) {
        if (convert.count(u) == 0) all_converted = false;
      }
      const std::string name = all_converted ? zp : zp + "_u8";
      TensorProto tensor =
          FromRaw(name, dims, TensorProto::UINT8, std::move(raw));
      if (all_converted) {
        *g->mutable_initializer(zi) = std::move(tensor);
      } else {
        appended.push_back(std::move(tensor));
      }
      shifted[zp] = name;
    }
    auto* n = g->mutable_node(i);
    n->set_input(2, shifted[zp]);
    if (IsQ(*n)) {
      for (auto& a : *n->mutable_attribute()) {
        if (a.name() == "output_dtype") a.set_i(TensorProto::UINT8);
      }
    }
  }
  // g.initializer.append(...) happens in node order in the Python; appending
  // after the loop keeps that order (the in-place replacements above do not
  // touch appended tensors).
  for (auto& t : appended) *g->add_initializer() = std::move(t);
  SetChanged(changed, model, m);
  return m;
}

// ---------------------------------------------------------------------------
// convert_fp16_to_fp32 / convert_bf16_to_fp32
// (quark_tools._convert_half_to_fp32)

namespace {

onnx::ModelProto ConvertHalfToFp32(const onnx::ModelProto& model, int32_t half,
                                   bool* changed) {
  onnx::ModelProto m = model;
  onnx::GraphProto* g = m.mutable_graph();
  constexpr int32_t f32 = TensorProto::FLOAT;

  auto fix_tensor = [&](TensorProto* t) {
    if (t->data_type() == half) {
      *t = FromFloat32(t->name(), Dims(*t), ToFloat32(*t));
    }
  };
  auto fix_value_info = [&](onnx::ValueInfoProto* vi) {
    if (vi->type().has_tensor_type() &&
        vi->type().tensor_type().elem_type() == half) {
      vi->mutable_type()->mutable_tensor_type()->set_elem_type(f32);
    }
  };

  for (auto& t : *g->mutable_initializer()) fix_tensor(&t);
  for (auto& vi : *g->mutable_input()) fix_value_info(&vi);
  for (auto& vi : *g->mutable_output()) fix_value_info(&vi);
  for (auto& vi : *g->mutable_value_info()) fix_value_info(&vi);
  for (auto& n : *g->mutable_node()) {
    for (auto& a : *n.mutable_attribute()) {
      if (a.type() == onnx::AttributeProto::TENSOR) {
        fix_tensor(a.mutable_t());
      } else if (a.name() == "to" && a.i() == half) {
        a.set_i(f32);
      }
    }
  }

  onnx::ModelProto inferred = m;
  InferShapesInPlace(&inferred);
  std::unordered_map<std::string, int32_t> elem;
  for (const auto& vi : inferred.graph().input()) {
    elem[vi.name()] = vi.type().tensor_type().elem_type();
  }
  for (const auto& vi : inferred.graph().value_info()) {
    elem[vi.name()] = vi.type().tensor_type().elem_type();
  }
  for (const auto& vi : inferred.graph().output()) {
    elem[vi.name()] = vi.type().tensor_type().elem_type();
  }
  for (const auto& t : g->initializer()) elem[t.name()] = t.data_type();

  std::unordered_set<std::string> outputs;
  for (const auto& o : g->output()) outputs.insert(o.name());
  std::vector<onnx::NodeProto> nodes(g->node().begin(), g->node().end());
  std::unordered_map<std::string, size_t> producer;
  for (size_t i = 0; i < nodes.size(); ++i) {
    for (const auto& o : nodes[i].output()) producer[o] = i;
  }
  std::unordered_map<std::string, int64_t> uses;
  for (const auto& n : nodes) {
    for (const auto& x : n.input()) ++uses[x];
  }
  std::unordered_map<std::string, std::string> rename;
  std::vector<size_t> kept;
  std::unordered_set<size_t> kept_set;
  for (size_t i = 0; i < nodes.size(); ++i) {
    auto& n = nodes[i];
    for (int k = 0; k < n.input_size(); ++k) {
      std::string x = n.input(k);
      for (size_t guard = 0; guard <= rename.size(); ++guard) {
        auto r = rename.find(x);
        if (r == rename.end()) break;
        x = r->second;
      }
      n.set_input(k, x);
    }
    bool to_f32 = false;
    for (const auto& a : n.attribute()) {
      if (a.name() == "to" && a.i() == f32) to_f32 = true;
    }
    bool noop_cast = false;
    if (n.op_type() == "Cast" &&
        (n.domain().empty() || n.domain() == "ai.onnx") && to_f32 &&
        n.input_size() > 0) {
      auto e = elem.find(n.input(0));
      noop_cast = e != elem.end() && e->second == f32;
    }
    if (noop_cast && n.output_size() > 0 && outputs.count(n.output(0)) == 0) {
      rename[n.output(0)] = n.input(0);
      continue;
    }
    if (noop_cast && n.output_size() > 0) {
      // Produces a graph output: let the node feeding it produce that name
      // directly, if nothing else uses the intermediate tensor.
      const std::string src = n.input(0);
      auto p = producer.find(src);
      if (p != producer.end() && uses[src] == 1 && outputs.count(src) == 0 &&
          kept_set.count(p->second) != 0) {
        auto& prod = nodes[p->second];
        for (int k = 0; k < prod.output_size(); ++k) {
          if (prod.output(k) == src) {
            prod.set_output(k, n.output(0));
            break;
          }
        }
        continue;
      }
    }
    kept.push_back(i);
    kept_set.insert(i);
  }
  g->clear_node();
  for (size_t i : kept) *g->add_node() = std::move(nodes[i]);
  SetChanged(changed, model, m);
  return m;
}

}  // namespace

onnx::ModelProto ConvertFp16ToFp32(const onnx::ModelProto& model,
                                   bool* changed) {
  return ConvertHalfToFp32(model, TensorProto::FLOAT16, changed);
}

onnx::ModelProto ConvertBf16ToFp32(const onnx::ModelProto& model,
                                   bool* changed) {
  return ConvertHalfToFp32(model, TensorProto::BFLOAT16, changed);
}

#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
onnx::ModelProto ConvertFp32ToFp16(const onnx::ModelProto& model,
                                   bool keep_io_types, bool* changed) {
  onnx::ModelProto m = QuantizeFp16(model, keep_io_types);
  SetChanged(changed, model, m);
  return m;
}

onnx::ModelProto ConvertFp32ToBf16(const onnx::ModelProto& model,
                                   bool keep_io_types, bool* changed) {
  onnx::ModelProto m = QuantizeBf16(model, keep_io_types);
  SetChanged(changed, model, m);
  return m;
}
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES

// ---------------------------------------------------------------------------
// convert_opset_version

onnx::ModelProto ConvertOpsetVersion(const onnx::ModelProto& model,
                                     int64_t target, bool* changed) {
  onnx::ModelProto m;
  try {
    if (target < INT32_MIN || target > INT32_MAX) {
      throw std::out_of_range("target opset out of range");
    }
    onnx::ModelProto in = model;
    m = onnx::version_conversion::ConvertVersion(in, static_cast<int>(target));
  } catch (const std::exception& e) {
    // The Python wraps every converter error the same way.
    throw std::invalid_argument("cannot convert to opset " +
                                std::to_string(target) + ": " + e.what());
  }
  SetChanged(changed, model, m);
  return m;
}

// ---------------------------------------------------------------------------
// remove_initializer_from_input (onnx_simplifier.remove_initializer_from_input)

onnx::ModelProto RemoveInitializerFromInput(const onnx::ModelProto& model,
                                            bool* changed) {
  // onnx_simplifier._MIN_OPSET_FOR_INITIALIZER_FOLD.
  constexpr int64_t kMinOpsetForInitializerFold = 6;
  onnx::ModelProto m = model;
  int64_t opset = 0;  // _default_domain_opset: the first default-domain entry
  for (const auto& imp : m.opset_import()) {
    if (imp.domain().empty() || imp.domain() == "ai.onnx") {
      opset = imp.version();
      break;
    }
  }
  if (m.ir_version() < 4 && opset < kMinOpsetForInitializerFold) {
    if (changed != nullptr) *changed = false;
    return m;
  }
  std::unordered_set<std::string> init_names;
  for (const auto& t : m.graph().initializer()) init_names.insert(t.name());
  google::protobuf::RepeatedPtrField<onnx::ValueInfoProto> keep;
  bool removed_any = false;
  for (auto& vi : *m.mutable_graph()->mutable_input()) {
    if (init_names.count(vi.name()) != 0) {
      removed_any = true;
    } else {
      *keep.Add() = std::move(vi);
    }
  }
  m.mutable_graph()->mutable_input()->Swap(&keep);
  if (removed_any && m.ir_version() < 4) m.set_ir_version(4);
  if (changed != nullptr) *changed = removed_any;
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

// "name:d0,d1,..." (split at the last ':'; "name:" is a rank-0 shape).
std::vector<std::pair<std::string, std::vector<int64_t>>> ParseInputShapes(
    const std::vector<std::string>& specs) {
  std::vector<std::pair<std::string, std::vector<int64_t>>> out;
  for (const auto& spec : specs) {
    const size_t colon = spec.rfind(':');
    if (colon == std::string::npos) {
      throw std::invalid_argument("input_shapes entry '" + spec +
                                  "' is not of the form name:d0,d1,...");
    }
    std::vector<int64_t> dims;
    const std::string rest = spec.substr(colon + 1);
    size_t pos = 0;
    while (!rest.empty() && pos <= rest.size()) {
      const size_t comma = rest.find(',', pos);
      const std::string tok = rest.substr(
          pos, comma == std::string::npos ? std::string::npos : comma - pos);
      size_t used = 0;
      int64_t v = 0;
      try {
        v = std::stoll(tok, &used);
      } catch (const std::exception&) {
        used = 0;
      }
      if (tok.empty() || used != tok.size()) {
        throw std::invalid_argument("input_shapes entry '" + spec +
                                    "': bad dimension '" + tok + "'");
      }
      dims.push_back(v);
      if (comma == std::string::npos) break;
      pos = comma + 1;
    }
    // A repeated name overrides the earlier entry, like a dict key would.
    bool replaced = false;
    for (auto& e : out) {
      if (e.first == spec.substr(0, colon)) {
        e.second = dims;
        replaced = true;
      }
    }
    if (!replaced) out.emplace_back(spec.substr(0, colon), std::move(dims));
  }
  return out;
}

PassInfo Simple(std::string name, std::string category,
                std::string description) {
  PassInfo p;
  p.name = std::move(name);
  p.category = std::move(category);
  p.description = std::move(description);
  return p;
}

}  // namespace

void RegisterQuarkToolsPasses() {
  for (const char* name : {"remove_qdq", "convert_quant_to_float"}) {
    PassInfo p = Simple(
        name, "quantization",
        "Strips quantization from a QDQ model: Q -> DQ pairs are removed and "
        "their consumers rewired to the float input (an Identity keeps a "
        "graph-output name), and with fold_weights a DequantizeLinear over "
        "constant initializers becomes a float32 initializer named after its "
        "output. info: {changed}. Port of onnxsim/quark_tools.py remove_qdq "
        "(convert_quant_to_float is Quark's name for the same function).");
    p.options = {OptBool("fold_weights", true,
                         "fold DequantizeLinear over constant initializers "
                         "into float32 initializers")};
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m = RemoveQdq(a.model(0), a.GetBool("fold_weights"), &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p = Simple(
        "convert_shared_initializer_to_unique", "transform",
        "Gives each node its own copy of an initializer that several nodes "
        "use (the first consumer keeps the original name; the others get "
        "<name>_copy<k>). info: {changed}. Port of onnxsim/quark_tools.py "
        "convert_shared_initializer_to_unique.");
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m = ConvertSharedInitializerToUnique(a.model(0), &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p = Simple(
        "convert_dynamic_to_fixed", "transform",
        "Fixes graph input shapes, drops stale intermediate and output shape "
        "info, and re-runs ONNX shape inference so static shapes propagate. "
        "info: {changed}. Port of onnxsim/quark_tools.py "
        "convert_dynamic_to_fixed.");
    p.options = {Opt("input_shapes", PassOptionType::kStringList, "",
                     "one \"name:d0,d1,...\" entry per graph input to fix "
                     "(split at the last ':'; \"name:\" is a scalar)")};
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m = ConvertDynamicToFixed(
          a.model(0), ParseInputShapes(a.GetStringList("input_shapes")),
          &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p = Simple(
        "replace_inf_weights", "transform",
        "Clamps +-inf in float/double initializers to +-max_value (NaN is "
        "kept). info: {changed}. Port of onnxsim/quark_tools.py "
        "replace_inf_weights.");
    p.options = {OptFloat("max_value", 3.0e38, "replacement magnitude")};
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m = ReplaceInfWeights(a.model(0), a.GetFloat("max_value"), &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p = Simple(
        "convert_s8s8_to_u8s8", "quantization",
        "Re-expresses int8 activation Q/DQ pairs as uint8 (zero point + 128; "
        "exact), leaving weights int8; a zero point shared with an "
        "unconverted node is copied as <name>_u8. info: {changed}. Port of "
        "onnxsim/quark_tools.py convert_s8s8_to_u8s8.");
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m = ConvertS8S8ToU8S8(a.model(0), &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p = Simple(
        "convert_fp16_to_fp32", "transform",
        "float16 -> float32: initializers, Constant values, graph and "
        "intermediate types and Cast targets; casts that become float32 -> "
        "float32 are removed. info: {changed}. Port of onnxsim/quark_tools.py "
        "convert_fp16_to_fp32.");
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m = ConvertFp16ToFp32(a.model(0), &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p = Simple(
        "convert_bf16_to_fp32", "transform",
        "bfloat16 -> float32, like convert_fp16_to_fp32. info: {changed}. "
        "Port of onnxsim/quark_tools.py convert_bf16_to_fp32.");
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m = ConvertBf16ToFp32(a.model(0), &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p = Simple(
        "convert_fp32_to_fp16", "quantization",
        "float32 -> float16 (the quantize_fp16 pass under Quark's name). "
        "info: {changed}. Port of onnxsim/quark_tools.py "
        "convert_fp32_to_fp16.");
    p.options = {OptBool("keep_io_types", true,
                         "keep graph inputs/outputs float32 via boundary "
                         "Casts")};
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m =
          ConvertFp32ToFp16(a.model(0), a.GetBool("keep_io_types"), &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p = Simple(
        "convert_fp32_to_bf16", "quantization",
        "float32 -> bfloat16 (the quantize_bf16 pass under Quark's name). "
        "info: {changed}. Port of onnxsim/quark_tools.py "
        "convert_fp32_to_bf16.");
    p.options = {OptBool("keep_io_types", true,
                         "keep graph inputs/outputs float32 via boundary "
                         "Casts")};
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m =
          ConvertFp32ToBf16(a.model(0), a.GetBool("keep_io_types"), &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p = Simple(
        "convert_opset_version", "transform",
        "Converts the default-domain opset with ONNX's version converter; "
        "an error if the converter cannot do it. info: {changed}. Port of "
        "onnxsim/quark_tools.py convert_opset_version.");
    p.options = {Opt("target", PassOptionType::kInt, "", "target opset")};
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m = ConvertOpsetVersion(a.model(0), a.GetInt("target"), &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p = Simple(
        "remove_initializer_from_input", "transform",
        "Drops graph inputs that merely mirror an initializer; a model with "
        "IR version < 4 is bumped to IR 4 (unless its default opset is < 6, "
        "in which case it is returned unchanged). info: {changed}. Port of "
        "onnxsim/quark_tools.py remove_initializer_from_input.");
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m = RemoveInitializerFromInput(a.model(0), &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
}

}  // namespace onnxsim
