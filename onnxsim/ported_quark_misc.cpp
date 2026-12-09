// SPDX-License-Identifier: Apache-2.0
//
// See ported_quark_misc.h. Comments here note where the C++ mirrors a
// specific detail of the Python original that output parity depends on
// (numpy's float32 arithmetic and round-half-to-even, numpy_helper's
// raw_data encoding, helper.make_tensor's typed-field encoding, the order
// nodes and initializers are emitted in).

#include "ported_quark_misc.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pass_registry.h"
#include "raw_data_le.h"

namespace onnxsim {

namespace {

// ---------------------------------------------------------------------------
// Shared helpers

bool IsDefaultDomain(const std::string& domain) {
  return domain.empty() || domain == "ai.onnx";
}

const onnx::AttributeProto* FindAttr(const onnx::NodeProto& node,
                                     const std::string& name) {
  for (const auto& a : node.attribute()) {
    if (a.name() == name) return &a;
  }
  return nullptr;
}

// helper.get_attribute_value of the first attribute called `name`, as a
// number (FLOAT -> f, INT -> i), or `def` when there is none.
double AttrNum(const onnx::NodeProto& node, const std::string& name,
               double def) {
  const auto* a = FindAttr(node, name);
  if (a == nullptr) return def;
  if (a->type() == onnx::AttributeProto::FLOAT) return a->f();
  return static_cast<double>(a->i());
}

onnx::AttributeProto MakeIntAttr(const std::string& name, int64_t v) {
  onnx::AttributeProto a;
  a.set_name(name);
  a.set_type(onnx::AttributeProto::INT);
  a.set_i(v);
  return a;
}

onnx::AttributeProto MakeIntsAttr(const std::string& name,
                                  const std::vector<int64_t>& v) {
  onnx::AttributeProto a;
  a.set_name(name);
  a.set_type(onnx::AttributeProto::INTS);
  for (int64_t x : v) a.add_ints(x);
  return a;
}

// helper.make_node(op_type, inputs, outputs, name=name): the name is only set
// when non-empty, the domain never.
onnx::NodeProto MakeNode(const std::string& op_type,
                         const std::vector<std::string>& inputs,
                         const std::vector<std::string>& outputs,
                         const std::string& name = "") {
  onnx::NodeProto n;
  n.set_op_type(op_type);
  for (const auto& i : inputs) n.add_input(i);
  for (const auto& o : outputs) n.add_output(o);
  if (!name.empty()) n.set_name(name);
  return n;
}

int64_t NumElements(const onnx::TensorProto& t) {
  int64_t n = 1;
  for (int64_t d : t.dims()) n *= d;
  return n;
}

// ---------------------------------------------------------------------------
// Generic tensor element access, following numpy_helper.to_array /
// from_array. Elements are kept as raw_data bytes, i.e. little-endian on
// every host (raw_data_le.h); typed fields are encoded into that layout.

// Bits per element of every numeric TensorProto type (0: unsupported, i.e.
// STRING / UNDEFINED).
int ElemBits(int32_t dt) {
  switch (dt) {
    case onnx::TensorProto::FLOAT:
    case onnx::TensorProto::INT32:
    case onnx::TensorProto::UINT32:
      return 32;
    case onnx::TensorProto::UINT8:
    case onnx::TensorProto::INT8:
    case onnx::TensorProto::BOOL:
    case 17:  // FLOAT8E4M3FN
    case 18:  // FLOAT8E4M3FNUZ
    case 19:  // FLOAT8E5M2
    case 20:  // FLOAT8E5M2FNUZ
    case 24:  // FLOAT8E8M0
      return 8;
    case onnx::TensorProto::UINT16:
    case onnx::TensorProto::INT16:
    case onnx::TensorProto::FLOAT16:
    case onnx::TensorProto::BFLOAT16:
      return 16;
    case onnx::TensorProto::INT64:
    case onnx::TensorProto::UINT64:
    case onnx::TensorProto::DOUBLE:
    case onnx::TensorProto::COMPLEX64:
      return 64;
    case onnx::TensorProto::COMPLEX128:
      return 128;
    case 21:  // UINT4
    case 22:  // INT4
    case 23:  // FLOAT4E2M1
      return 4;
    case 25:  // UINT2
    case 26:  // INT2
      return 2;
    case 27:  // FLOAT6E2M3
    case 28:  // FLOAT6E3M2
      return 6;
    default:
      return 0;
  }
}

// The elements of a tensor: bits / 8 little-endian bytes each (raw_data
// layout, whatever the host's byte order), or, for a
// sub-byte type, one byte per element holding its bit pattern.
struct Elements {
  int bits = 0;
  int64_t count = 0;
  std::vector<uint8_t> data;
  size_t ElemSize() const { return bits >= 8 ? bits / 8 : 1; }
};

[[noreturn]] void SizeMismatch(const onnx::TensorProto& t) {
  throw std::invalid_argument("tensor '" + t.name() +
                              "': data size does not match its shape");
}

// Unpacks a little-endian stream of `bits`-bit elements (element i at bit
// offset i * bits; numpy_helper's _unpack_4bit / _unpack_2bit /
// _unpack_6bit).
std::vector<uint8_t> UnpackBits(const uint8_t* packed, size_t packed_size,
                                int bits, int64_t count,
                                const onnx::TensorProto& t) {
  const size_t need = (static_cast<size_t>(count) * bits + 7) / 8;
  if (packed_size < need) SizeMismatch(t);
  std::vector<uint8_t> out(static_cast<size_t>(count));
  const unsigned mask = (1u << bits) - 1u;
  for (int64_t i = 0; i < count; ++i) {
    const size_t bit = static_cast<size_t>(i) * bits;
    unsigned v = packed[bit / 8];
    if (bit / 8 + 1 < packed_size)
      v |= static_cast<unsigned>(packed[bit / 8 + 1]) << 8;
    out[static_cast<size_t>(i)] = static_cast<uint8_t>((v >> (bit % 8)) & mask);
  }
  return out;
}

std::string PackBits(const std::vector<uint8_t>& elems, int bits) {
  std::string out((elems.size() * bits + 7) / 8, '\0');
  const unsigned mask = (1u << bits) - 1u;
  for (size_t i = 0; i < elems.size(); ++i) {
    const size_t bit = i * bits;
    const unsigned v = (elems[i] & mask) << (bit % 8);
    out[bit / 8] =
        static_cast<char>(static_cast<uint8_t>(out[bit / 8]) | (v & 0xFF));
    if ((v >> 8) != 0) {
      out[bit / 8 + 1] =
          static_cast<char>(static_cast<uint8_t>(out[bit / 8 + 1]) | (v >> 8));
    }
  }
  return out;
}

// numpy_helper.to_array, as raw element bytes. Throws for external data and
// for a data size that does not match the shape (numpy's reshape error).
Elements ReadElements(const onnx::TensorProto& t) {
  if (t.data_location() == onnx::TensorProto::EXTERNAL) {
    throw std::invalid_argument("tensor '" + t.name() +
                                "' uses external data; load it first");
  }
  Elements e;
  e.bits = ElemBits(t.data_type());
  if (e.bits == 0) {
    throw std::invalid_argument("tensor '" + t.name() +
                                "': unsupported element type");
  }
  e.count = NumElements(t);
  const size_t n = static_cast<size_t>(e.count);
  const size_t es = e.ElemSize();
  if (t.has_raw_data()) {
    const auto* raw = reinterpret_cast<const uint8_t*>(t.raw_data().data());
    if (e.bits < 8) {
      e.data = UnpackBits(raw, t.raw_data().size(), e.bits, e.count, t);
    } else {
      if (t.raw_data().size() != n * es) SizeMismatch(t);
      e.data.assign(raw, raw + n * es);
    }
    return e;
  }
  e.data.resize(n * es);
  // Typed-field values are host-order scalars: store them little-endian.
  uint8_t* dst = e.data.data();
  switch (t.data_type()) {
    case onnx::TensorProto::FLOAT:
    case onnx::TensorProto::COMPLEX64: {
      const size_t per = t.data_type() == onnx::TensorProto::FLOAT ? 1 : 2;
      if (static_cast<size_t>(t.float_data_size()) != n * per) SizeMismatch(t);
      for (size_t i = 0; i < n * per; ++i) {
        StoreLE<float>(dst + i * 4, t.float_data(static_cast<int>(i)));
      }
      break;
    }
    case onnx::TensorProto::DOUBLE:
    case onnx::TensorProto::COMPLEX128: {
      const size_t per = t.data_type() == onnx::TensorProto::DOUBLE ? 1 : 2;
      if (static_cast<size_t>(t.double_data_size()) != n * per) SizeMismatch(t);
      for (size_t i = 0; i < n * per; ++i) {
        StoreLE<double>(dst + i * 8, t.double_data(static_cast<int>(i)));
      }
      break;
    }
    case onnx::TensorProto::INT64: {
      if (static_cast<size_t>(t.int64_data_size()) != n) SizeMismatch(t);
      for (size_t i = 0; i < n; ++i) {
        StoreLE<int64_t>(dst + i * 8, t.int64_data(static_cast<int>(i)));
      }
      break;
    }
    case onnx::TensorProto::UINT64:
    case onnx::TensorProto::UINT32: {
      if (static_cast<size_t>(t.uint64_data_size()) != n) SizeMismatch(t);
      for (size_t i = 0; i < n; ++i) {
        const uint64_t v = t.uint64_data(static_cast<int>(i));
        if (es == 8) {
          StoreLE<uint64_t>(dst + i * 8, v);
        } else {  // UINT32: the low half (astype(np.uint32))
          StoreLE<uint32_t>(dst + i * 4, static_cast<uint32_t>(v));
        }
      }
      break;
    }
    default: {
      // Everything else is stored in int32_data: one element per entry
      // (truncated to the element width), except 4- and 2-bit types, whose
      // entries are the packed bytes.
      if (e.bits == 4 || e.bits == 2) {
        std::vector<uint8_t> packed;
        packed.reserve(static_cast<size_t>(t.int32_data_size()));
        for (int32_t v : t.int32_data())
          packed.push_back(static_cast<uint8_t>(v));
        e.data = UnpackBits(packed.data(), packed.size(), e.bits, e.count, t);
        break;
      }
      if (static_cast<size_t>(t.int32_data_size()) != n) SizeMismatch(t);
      for (size_t i = 0; i < n; ++i) {
        // (fp16 / bf16 / int16 bit patterns, int8, fp8, ...: the entry's low
        // `es` bytes, truncated as numpy's astype does)
        uint32_t v = static_cast<uint32_t>(t.int32_data(static_cast<int>(i)));
        if (e.bits == 6) v &= 0x3F;
        if (es == 4) {
          StoreLE<uint32_t>(dst + i * 4, v);
        } else if (es == 2) {
          StoreLE<uint16_t>(dst + i * 2, static_cast<uint16_t>(v));
        } else {
          dst[i] = static_cast<uint8_t>(v);
        }
      }
      break;
    }
  }
  return e;
}

// numpy_helper.from_array: a fresh tensor holding only the name (when
// non-empty), dims, data type and raw_data.
onnx::TensorProto MakeRawTensor(const std::string& name, int32_t data_type,
                                const std::vector<int64_t>& dims,
                                std::string raw) {
  onnx::TensorProto t;
  for (int64_t d : dims) t.add_dims(d);
  t.set_data_type(data_type);
  if (!name.empty()) t.set_name(name);
  t.set_raw_data(std::move(raw));
  return t;
}

onnx::TensorProto ElementsToTensor(const std::string& name, int32_t data_type,
                                   const std::vector<int64_t>& dims,
                                   const Elements& e) {
  if (e.bits < 8)
    return MakeRawTensor(name, data_type, dims, PackBits(e.data, e.bits));
  return MakeRawTensor(name, data_type, dims,
                       std::string(e.data.begin(), e.data.end()));
}

std::vector<int64_t> DimsOf(const onnx::TensorProto& t) {
  return {t.dims().begin(), t.dims().end()};
}

// numpy's float16 -> float32 (npy_halfbits_to_floatbits; NaN payloads kept).
float HalfToFloat(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {  // subnormal: normalize
      int shift = 0;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        ++shift;
      }
      mant &= 0x3FFu;
      bits = sign | ((127u - 15u + 1u - static_cast<uint32_t>(shift)) << 23) |
             (mant << 13);
    }
  } else if (exp == 0x1F) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

// numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float32),
// t.name) for a FLOAT16 tensor.
onnx::TensorProto Fp16ToFp32(const onnx::TensorProto& t) {
  const Elements e = ReadElements(t);
  std::vector<float> f(static_cast<size_t>(e.count));
  for (size_t i = 0; i < f.size(); ++i) {
    f[i] = HalfToFloat(LoadLE<uint16_t>(e.data.data() + i * 2));
  }
  return MakeRawTensor(t.name(), onnx::TensorProto::FLOAT, DimsOf(t),
                       EncodeLE(f));
}

// ---------------------------------------------------------------------------
// quantize_dynamic_integer

struct FloatArray {
  std::vector<int64_t> dims;
  std::vector<float> v;
};

struct WeightParams {
  std::vector<uint8_t> q;  // int8 or uint8 bytes
  float scale;
  uint8_t zp;
  int32_t dtype;
};

// quark_dynamic._weight_params. numpy 2 promotion: `w / scale` with a Python
// float scale is a float32 division, np.round is round-half-to-even.
WeightParams ComputeWeightParams(const std::vector<float>& w,
                                 const std::string& weight_dtype) {
  if (w.empty()) {
    throw std::invalid_argument(
        "zero-size weight: cannot compute quantization parameters");
  }
  WeightParams p;
  p.q.resize(w.size());
  if (weight_dtype == "int8") {
    float amax = std::fabs(w[0]);
    for (float x : w) amax = std::max(amax, std::fabs(x));
    const double absmax = std::max(static_cast<double>(amax), 1e-12);
    const double scale = absmax / 127.0;
    const float fs = static_cast<float>(scale);
    for (size_t i = 0; i < w.size(); ++i) {
      float r = std::nearbyint(w[i] / fs);
      r = std::min(std::max(r, -127.0f), 127.0f);
      p.q[i] = static_cast<uint8_t>(static_cast<int8_t>(r));
    }
    p.scale = fs;
    p.zp = 0;
    p.dtype = onnx::TensorProto::INT8;
    return p;
  }
  float wmin = w[0], wmax = w[0];
  for (float x : w) {
    wmin = std::min(wmin, x);
    wmax = std::max(wmax, x);
  }
  const float lo = static_cast<float>(std::min(static_cast<double>(wmin), 0.0));
  const float hi = static_cast<float>(std::max(static_cast<double>(wmax), 0.0));
  float scale = (hi - lo) / 255.0f;  // float32 arithmetic throughout
  if (!(scale > 0)) scale = 1.0f;
  float zr = std::nearbyint(-lo / scale);
  zr = std::min(std::max(zr, 0.0f), 255.0f);
  const int zp = static_cast<int>(zr);
  for (size_t i = 0; i < w.size(); ++i) {
    float r = std::nearbyint(w[i] / scale) + static_cast<float>(zp);
    r = std::min(std::max(r, 0.0f), 255.0f);
    p.q[i] = static_cast<uint8_t>(r);
  }
  p.scale = scale;
  p.zp = static_cast<uint8_t>(zp);
  p.dtype = onnx::TensorProto::UINT8;
  return p;
}

// helper.make_tensor(name, FLOAT, [], [value]): float_data, not raw_data.
onnx::TensorProto MakeScalarFloatTensor(const std::string& name, float value) {
  onnx::TensorProto t;
  t.set_name(name);
  t.set_data_type(onnx::TensorProto::FLOAT);
  t.add_float_data(value);
  return t;
}

}  // namespace

onnx::ModelProto QuantizeDynamicInteger(
    const onnx::ModelProto& model, const std::string& weight_dtype,
    const std::vector<std::string>& exclude_nodes,
    const std::optional<std::vector<std::string>>& op_types, bool* changed) {
  if (weight_dtype != "uint8" && weight_dtype != "int8") {
    throw std::invalid_argument("weight_dtype must be 'uint8' or 'int8'");
  }
  int64_t opset = 0;
  for (const auto& o : model.opset_import()) {
    if (IsDefaultDomain(o.domain())) {
      opset = o.version();
      break;
    }
  }
  // Below opset 11 there is no DynamicQuantizeLinear: ONNX Runtime's
  // quantizer (and Quark's) compute the scale and zero point with ordinary
  // operators.
  const bool fused = opset >= 11;
  const std::set<std::string> allowed =
      op_types ? std::set<std::string>(op_types->begin(), op_types->end())
               : std::set<std::string>{"MatMul", "Conv", "Gemm"};
  const std::unordered_set<std::string> skip(exclude_nodes.begin(),
                                             exclude_nodes.end());

  // The input model's initializers (last one wins for a repeated name, as in
  // the Python dict comprehension).
  std::unordered_map<std::string, const onnx::TensorProto*> inits;
  for (const auto& t : model.graph().initializer()) inits[t.name()] = &t;

  auto const_float = [&](const std::string& name) -> std::optional<FloatArray> {
    auto it = inits.find(name);
    if (it == inits.end() ||
        it->second->data_type() != onnx::TensorProto::FLOAT) {
      return std::nullopt;
    }
    const Elements e = ReadElements(*it->second);
    FloatArray a;
    a.dims = DimsOf(*it->second);
    a.v = DecodeLE<float>(e.data.data(), static_cast<size_t>(e.count) * 4);
    return a;
  };

  std::vector<onnx::TensorProto> new_inits;
  std::unordered_set<std::string> dead;
  std::vector<onnx::NodeProto> out_nodes;
  struct Names {
    std::string q, s, z;
  };
  std::unordered_map<std::string, Names> done_weights;

  auto quantized_weight = [&](const std::string& wname,
                              const FloatArray& w) -> Names {
    auto it = done_weights.find(wname);
    if (it != done_weights.end()) return it->second;
    const WeightParams p = ComputeWeightParams(w.v, weight_dtype);
    new_inits.push_back(MakeRawTensor(wname + "_quantized", p.dtype, w.dims,
                                      std::string(p.q.begin(), p.q.end())));
    new_inits.push_back(MakeRawTensor(wname + "_scale",
                                      onnx::TensorProto::FLOAT, {},
                                      EncodeLE(std::vector<float>{p.scale})));
    new_inits.push_back(MakeRawTensor(wname + "_zero_point", p.dtype, {},
                                      std::string(1, static_cast<char>(p.zp))));
    Names n{wname + "_quantized", wname + "_scale", wname + "_zero_point"};
    done_weights.emplace(wname, n);
    return n;
  };

  bool unfused_consts = false;
  // ONNX Runtime's _get_dynamic_input_quantization_params_uint8:
  // scale = (max - min) / 255, zero_point = cast(floor((0 - min) / scale)).
  auto unfused_scale_and_zero_point = [&](const std::string& x) {
    if (!unfused_consts) {
      unfused_consts = true;
      new_inits.push_back(
          MakeScalarFloatTensor("fixed_quantization_range_uint8", 255.0f));
      new_inits.push_back(MakeScalarFloatTensor("fixed_zero", 0.0f));
    }
    const std::string scale = x + "_scale", zero_point = x + "_zero_point";
    const std::string rmin = x + "_ReduceMin", rmax = x + "_ReduceMax";
    const std::string scale_sub = x + "_scale_Sub",
                      zp_sub = x + "_zero_point_Sub";
    const std::string zp_div = x + "_zero_point_Div",
                      zp_floor = x + "_zero_point_Floor";
    auto n = MakeNode("ReduceMin", {x}, {rmin + ":0"}, rmin);
    *n.add_attribute() = MakeIntAttr("keepdims", 0);
    out_nodes.push_back(n);
    n = MakeNode("ReduceMax", {x}, {rmax + ":0"}, rmax);
    *n.add_attribute() = MakeIntAttr("keepdims", 0);
    out_nodes.push_back(n);
    out_nodes.push_back(MakeNode("Sub", {rmax + ":0", rmin + ":0"},
                                 {scale_sub + ":0"}, scale_sub));
    out_nodes.push_back(
        MakeNode("Div", {scale_sub + ":0", "fixed_quantization_range_uint8"},
                 {scale}, x + "_scale_Div"));
    out_nodes.push_back(
        MakeNode("Sub", {"fixed_zero", rmin + ":0"}, {zp_sub + ":0"}, zp_sub));
    out_nodes.push_back(
        MakeNode("Div", {zp_sub + ":0", scale}, {zp_div + ":0"}, zp_div));
    out_nodes.push_back(
        MakeNode("Floor", {zp_div + ":0"}, {zp_floor + ":0"}, zp_floor));
    n = MakeNode("Cast", {zp_floor + ":0"}, {zero_point},
                 x + "_zero_point_Cast");
    *n.add_attribute() = MakeIntAttr("to", onnx::TensorProto::UINT8);
    out_nodes.push_back(n);
  };

  std::unordered_map<std::string, Names> cache;
  auto dynamic_input = [&](const std::string& x) -> Names {
    auto it = cache.find(x);
    if (it != cache.end()) return it->second;
    Names names{x + "_quantized", x + "_scale", x + "_zero_point"};
    if (fused) {
      out_nodes.push_back(MakeNode("DynamicQuantizeLinear", {x},
                                   {names.q, names.s, names.z},
                                   x + "_QuantizeLinear"));
    } else {
      unfused_scale_and_zero_point(x);
      out_nodes.push_back(MakeNode("QuantizeLinear", {x, names.s, names.z},
                                   {names.q}, x + "_QuantizeLinear"));
    }
    cache.emplace(x, names);
    return names;
  };

  bool any = false;
  for (const auto& n : model.graph().node()) {
    const std::string label =
        !n.name().empty() ? n.name()
                          : (n.output_size() > 0 ? n.output(0) : std::string());
    if (allowed.count(n.op_type()) == 0 || !IsDefaultDomain(n.domain()) ||
        skip.count(label) != 0 ||
        (n.output_size() > 0 && skip.count(n.output(0)) != 0)) {
      out_nodes.push_back(n);
      continue;
    }
    if (n.output_size() == 0) {
      throw std::invalid_argument("node '" + n.name() + "' has no outputs");
    }
    const std::string& y = n.output(0);
    std::optional<FloatArray> w =
        n.input_size() > 1 ? const_float(n.input(1)) : std::nullopt;
    std::string wname, x, kind, main_out;
    std::optional<std::string> bias;
    Names wq;
    if (n.op_type() == "Gemm") {
      if (!w || w->dims.size() != 2 || AttrNum(n, "alpha", 1.0) != 1.0 ||
          AttrNum(n, "beta", 1.0) != 1.0 || AttrNum(n, "transA", 0) != 0) {
        out_nodes.push_back(n);
        continue;
      }
      const bool trans_b = AttrNum(n, "transB", 0) != 0;
      if (trans_b) {
        const int64_t r = w->dims[0], c = w->dims[1];
        std::vector<float> t(w->v.size());
        for (int64_t i = 0; i < r; ++i) {
          for (int64_t j = 0; j < c; ++j) {
            t[static_cast<size_t>(j * r + i)] =
                w->v[static_cast<size_t>(i * c + j)];
          }
        }
        w->v = std::move(t);
        w->dims = {c, r};
      }
      wname = n.input(1) + (trans_b ? "_T" : "");
      if (n.input_size() > 2 && !n.input(2).empty()) bias = n.input(2);
      x = n.input(0);
      kind = "MatMulInteger";
      wq = quantized_weight(wname, *w);
      // Bug fix: the Python original always wrote the product to
      // `<y>_MatMul`, so a Gemm without a bias left `y` unproduced.
      main_out = bias ? y + "_MatMul" : y;
    } else if (n.op_type() == "MatMul") {
      if (!w || w->dims.size() < 2) {
        out_nodes.push_back(n);
        continue;
      }
      wname = n.input(1);
      x = n.input(0);
      kind = "MatMulInteger";
      wq = quantized_weight(wname, *w);
      main_out = y;
    } else {  // Conv
      if (!w || AttrNum(n, "group", 1) != 1) {
        out_nodes.push_back(n);
        continue;
      }
      wname = n.input(1);
      x = n.input(0);
      if (n.input_size() > 2 && !n.input(2).empty()) bias = n.input(2);
      kind = "ConvInteger";
      wq = quantized_weight(wname, *w);
      main_out = bias ? y + "quant_scaled_output" : y;
    }

    const Names xn = dynamic_input(x);
    const std::string acc = y + "_quantized";
    auto int_node = MakeNode(kind, {xn.q, wq.q, xn.z, wq.z}, {acc},
                             n.name().empty() ? "" : n.name() + "_quant");
    if (kind == "ConvInteger") {
      // strides, pads, dilations, kernel_shape, auto_pad (and group)
      for (const auto& a : n.attribute()) *int_node.add_attribute() = a;
    }
    const std::string cast_out = acc + "_cast_output";
    const std::string scale_prod = xn.s + "_" + wq.s + "_mul:0";
    out_nodes.push_back(int_node);
    auto cast = MakeNode("Cast", {acc}, {cast_out});
    *cast.add_attribute() = MakeIntAttr("to", onnx::TensorProto::FLOAT);
    out_nodes.push_back(cast);
    out_nodes.push_back(MakeNode("Mul", {xn.s, wq.s}, {scale_prod}));
    out_nodes.push_back(MakeNode("Mul", {cast_out, scale_prod}, {main_out}));
    if (bias) {
      if (n.op_type() == "Conv") {
        if (!const_float(*bias)) {
          throw std::invalid_argument(label + ": Conv bias must be constant");
        }
        const std::string shape_name = y + "_bias_reshape_shape";
        const int64_t rank = static_cast<int64_t>(w->dims.size());
        std::vector<int64_t> shape{1, -1};
        for (int64_t i = 2; i < rank; ++i) shape.push_back(1);
        new_inits.push_back(MakeRawTensor(shape_name, onnx::TensorProto::INT64,
                                          {static_cast<int64_t>(shape.size())},
                                          EncodeLE(shape)));
        const std::string reshaped = y + "_bias_reshape_output";
        out_nodes.push_back(
            MakeNode("Reshape", {*bias, shape_name}, {reshaped}));
        out_nodes.push_back(MakeNode("Add", {main_out, reshaped}, {y}));
      } else {
        out_nodes.push_back(MakeNode("Add", {main_out, *bias}, {y}));
      }
    }
    dead.insert(n.input(1));
    any = true;
  }

  onnx::ModelProto m = model;
  auto* g = m.mutable_graph();
  // A weight read by an untouched node must stay.
  std::unordered_set<std::string> still_used;
  for (const auto& n : out_nodes) {
    for (const auto& i : n.input()) still_used.insert(i);
  }
  google::protobuf::RepeatedPtrField<onnx::TensorProto> kept;
  for (auto& t : *g->mutable_initializer()) {
    if (dead.count(t.name()) != 0 && still_used.count(t.name()) == 0) continue;
    *kept.Add() = std::move(t);
  }
  for (auto& t : new_inits) *kept.Add() = std::move(t);
  g->mutable_initializer()->Swap(&kept);
  g->clear_node();
  for (auto& n : out_nodes) *g->add_node() = std::move(n);
  if (changed != nullptr) *changed = any;
  return m;
}

// ---------------------------------------------------------------------------
// convert_fp16_scale_to_fp32

namespace {

// quark_marking._order_indices: ONNX Runtime's ONNXModel.topological_sort
// (nodes without inputs first, then the nodes the graph inputs and
// initializers release in alphabetical order of their names, then a
// breadth-first sweep over the outputs). nullopt when not a DAG.
std::optional<std::vector<int>> QuarkOrderIndices(const onnx::GraphProto& g) {
  const int count = g.node_size();
  std::vector<int> deps(static_cast<size_t>(count), 0);
  std::unordered_map<std::string, std::vector<int>> deps_to_nodes;
  std::vector<int> ordered;
  for (int idx = 0; idx < count; ++idx) {
    const auto& node = g.node(idx);
    for (const auto& x : node.input()) {
      if (!x.empty()) ++deps[static_cast<size_t>(idx)];
    }
    if (deps[static_cast<size_t>(idx)] == 0) {
      ordered.push_back(idx);
      continue;
    }
    for (const auto& x : node.input()) {
      if (!x.empty()) deps_to_nodes[x].push_back(idx);
    }
  }
  std::set<std::string> names;  // sorted (byte order == code point order)
  for (const auto& t : g.initializer()) names.insert(t.name());
  for (const auto& v : g.input()) names.insert(v.name());
  for (const auto& name : names) {
    auto it = deps_to_nodes.find(name);
    if (it == deps_to_nodes.end()) continue;
    for (int idx : it->second) {
      if (--deps[static_cast<size_t>(idx)] == 0) ordered.push_back(idx);
    }
  }
  for (size_t start = 0; start < ordered.size(); ++start) {
    for (const auto& out : g.node(ordered[start]).output()) {
      auto it = deps_to_nodes.find(out);
      if (it == deps_to_nodes.end()) continue;
      for (int idx : it->second) {
        if (--deps[static_cast<size_t>(idx)] == 0) ordered.push_back(idx);
      }
    }
  }
  if (static_cast<int>(ordered.size()) != count) return std::nullopt;
  return ordered;
}

int32_t ElemType(const onnx::ValueInfoProto& v) {
  return v.type().tensor_type().elem_type();
}

onnx::NodeProto MakeCast(const std::string& in, const std::string& out,
                         const std::string& name, int64_t to) {
  auto n = MakeNode("Cast", {in}, {out}, name);
  *n.add_attribute() = MakeIntAttr("to", to);
  return n;
}

}  // namespace

onnx::ModelProto ConvertFp16ScaleToFp32(const onnx::ModelProto& model,
                                        const std::vector<std::string>& include,
                                        const std::vector<std::string>& exclude,
                                        bool* changed) {
  constexpr int32_t kF16 = onnx::TensorProto::FLOAT16;
  constexpr int32_t kF32 = onnx::TensorProto::FLOAT;
  onnx::ModelProto m = model;
  auto* g = m.mutable_graph();
  bool any = false;
  const int count = g->node_size();
  std::unordered_set<std::string> by_name;
  for (const auto& n : g->node()) {
    if (!n.name().empty()) by_name.insert(n.name());
  }
  std::unordered_set<std::string> excluded, included;
  for (const auto& e : exclude) {
    if (by_name.count(e) != 0) excluded.insert(e);
  }
  for (const auto& e : include) {
    if (by_name.count(e) != 0) included.insert(e);
  }
  std::vector<int> converted;
  for (int i = 0; i < count; ++i) {
    const auto& n = g->node(i);
    if (!n.name().empty() && excluded.count(n.name()) == 0)
      converted.push_back(i);
  }
  // Node indices; a node reading a value twice is listed twice, as in Python.
  std::unordered_map<std::string, std::vector<int>> readers;
  std::unordered_map<std::string, int> producers;
  for (int i = 0; i < count; ++i) {
    for (const auto& y : g->node(i).output()) producers[y] = i;
  }
  for (int i = 0; i < count; ++i) {
    for (const auto& x : g->node(i).input()) readers[x].push_back(i);
  }
  std::unordered_set<std::string> inputs;
  for (const auto& v : g->input()) inputs.insert(v.name());
  std::unordered_map<std::string, onnx::ValueInfoProto*> values;
  for (auto& v : *g->mutable_input()) values[v.name()] = &v;
  for (auto& v : *g->mutable_value_info()) values[v.name()] = &v;
  for (auto& v : *g->mutable_output()) values[v.name()] = &v;
  std::unordered_set<std::string> init_names;
  for (int i : converted) {
    for (const auto& x : g->node(i).input()) init_names.insert(x);
  }
  for (auto& t : *g->mutable_initializer()) {
    if (init_names.count(t.name()) != 0 && t.data_type() == kF16) {
      t = Fp16ToFp32(t);
      any = true;
    }
  }
  for (int i : converted) {
    auto* n = g->mutable_node(i);
    for (auto& a : *n->mutable_attribute()) {
      if (a.name() == "to" && a.i() == kF16) {
        a.set_i(kF32);
        any = true;
      }
      if (a.name() == "value" && a.t().data_type() == kF16) {
        *a.mutable_t() = Fp16ToFp32(a.t());
        any = true;
      }
    }
    for (const auto& x : n->input()) {
      auto it = values.find(x);
      if (inputs.count(x) == 0 && it != values.end() &&
          ElemType(*it->second) == kF16) {
        it->second->mutable_type()->mutable_tensor_type()->set_elem_type(kF32);
        any = true;
      }
    }
  }
  std::vector<onnx::NodeProto> appended;
  auto rewire_input = [&](int node, const std::string& from,
                          const std::string& to) {
    auto* n = g->mutable_node(node);
    for (auto& x : *n->mutable_input()) {
      if (x == from) x = to;
    }
  };
  for (const auto& v : g->input()) {
    if (ElemType(v) != kF16) continue;
    auto it = readers.find(v.name());
    if (it == readers.end()) continue;
    for (size_t i = 0; i < it->second.size(); ++i) {
      const int r = it->second[i];
      if (excluded.count(g->node(r).name()) != 0) continue;
      const std::string name = v.name() + "_Cast_" + std::to_string(i);
      const std::string out = name + "_output";
      rewire_input(r, v.name(), out);
      appended.push_back(MakeCast(v.name(), out, name, kF32));
    }
  }
  if (included.empty() && excluded.empty()) {
    for (const auto& v : g->output()) {
      auto pit = producers.find(v.name());
      if (ElemType(v) != kF16 || pit == producers.end()) continue;
      const std::string name = v.name() + "_Cast";
      const std::string src = name + "_input";
      for (auto& y : *g->mutable_node(pit->second)->mutable_output()) {
        if (y == v.name()) y = src;
      }
      appended.push_back(MakeCast(src, v.name(), name, kF16));
    }
  } else {
    for (int idx : converted) {
      const auto& n = g->node(idx);
      if (included.count(n.name()) == 0 && n.op_type() != "DequantizeLinear" &&
          n.op_type() != "ExtendedDequantizeLinear") {
        continue;
      }
      const std::vector<std::string> outs(n.output().begin(), n.output().end());
      for (const auto& y : outs) {
        auto vit = values.find(y);
        if (vit != values.end() && ElemType(*vit->second) != kF16) continue;
        auto it = readers.find(y);
        if (it == readers.end()) continue;
        for (size_t i = 0; i < it->second.size(); ++i) {
          const int child = it->second[i];
          if (!excluded.empty() && excluded.count(g->node(child).name()) == 0) {
            continue;
          }
          const std::string name = y + "_Cast_" + std::to_string(i);
          const std::string out = name + "_output";
          rewire_input(child, y, out);
          appended.push_back(MakeCast(y, out, name, kF16));
        }
      }
    }
  }
  if (!appended.empty()) any = true;
  for (auto& n : appended) *g->add_node() = std::move(n);

  // quark_marking.quark_sorted
  if (auto order = QuarkOrderIndices(*g)) {
    google::protobuf::RepeatedPtrField<onnx::NodeProto> sorted;
    for (size_t i = 0; i < order->size(); ++i) {
      if ((*order)[i] != static_cast<int>(i)) any = true;
      *sorted.Add() = std::move(*g->mutable_node((*order)[i]));
    }
    g->mutable_node()->Swap(&sorted);
  }
  if (changed != nullptr) *changed = any;
  return m;
}

// ---------------------------------------------------------------------------
// workaround_ort_matmul_nbits_axis0_bug

namespace {

// bias_correction._all_names
std::unordered_set<std::string> AllNames(const onnx::GraphProto& g) {
  std::unordered_set<std::string> names;
  for (const auto& t : g.initializer()) names.insert(t.name());
  for (const auto& v : g.input()) names.insert(v.name());
  for (const auto& v : g.output()) names.insert(v.name());
  for (const auto& v : g.value_info()) names.insert(v.name());
  for (const auto& n : g.node()) {
    if (!n.name().empty()) names.insert(n.name());
    for (const auto& x : n.input()) names.insert(x);
    for (const auto& y : n.output()) names.insert(y);
  }
  return names;
}

// bias_correction._unique_name: base, base_1, base_2, ...
std::string UniqueName(const std::string& base,
                       std::unordered_set<std::string>* taken) {
  std::string name = base;
  for (int64_t i = 1; taken->count(name) != 0; ++i) {
    name = base + "_" + std::to_string(i);
  }
  taken->insert(name);
  return name;
}

// _match_plain_weight_dequantize_linear: the weight input of a MatMul, or of
// a Gemm with transA=0, alpha=1, beta=1 (if biased) and transB=0.
const std::string* MatchPlainWeight(const onnx::NodeProto& node) {
  // {a.name: a} keeps the last attribute of a name.
  std::map<std::string, const onnx::AttributeProto*> attrs;
  for (const auto& a : node.attribute()) attrs[a.name()] = &a;
  auto get = [&](const char* name) -> const onnx::AttributeProto* {
    auto it = attrs.find(name);
    return it == attrs.end() ? nullptr : it->second;
  };
  if (node.op_type() == "MatMul") {
    if (node.input_size() != 2) return nullptr;
    return &node.input(1);
  }
  if (node.op_type() == "Gemm") {
    const int num_inputs = node.input_size();
    if (num_inputs != 2 && num_inputs != 3) return nullptr;
    if (const auto* a = get("transA"); a != nullptr && a->i() != 0)
      return nullptr;
    if (const auto* a = get("alpha"); a != nullptr && a->f() != 1.0f)
      return nullptr;
    if (num_inputs == 3) {
      if (const auto* a = get("beta"); a != nullptr && a->f() != 1.0f) {
        return nullptr;
      }
    }
    if (const auto* a = get("transB"); a != nullptr && a->i() != 0) {
      return nullptr;  // already axis=1; not affected
    }
    return &node.input(1);
  }
  return nullptr;
}

// numpy_helper.from_array(np.ascontiguousarray(to_array(t).T), name) for a
// 2-D tensor.
onnx::TensorProto Transpose2D(const onnx::TensorProto& t,
                              const std::string& name) {
  const Elements e = ReadElements(t);
  const int64_t r = t.dims(0), c = t.dims(1);
  const size_t es = e.ElemSize();
  Elements out = e;
  for (int64_t i = 0; i < r; ++i) {
    for (int64_t j = 0; j < c; ++j) {
      std::memcpy(out.data.data() + static_cast<size_t>(j * r + i) * es,
                  e.data.data() + static_cast<size_t>(i * c + j) * es, es);
    }
  }
  return ElementsToTensor(name, t.data_type(), {c, r}, out);
}

}  // namespace

onnx::ModelProto WorkaroundOrtMatMulNBitsAxis0Bug(const onnx::ModelProto& model,
                                                  bool* changed) {
  onnx::ModelProto out = model;
  auto* graph = out.mutable_graph();
  const onnx::GraphProto& src = model.graph();
  std::unordered_map<std::string, const onnx::TensorProto*> initializer_map;
  for (const auto& t : src.initializer()) initializer_map[t.name()] = &t;
  auto taken = AllNames(src);
  std::unordered_map<std::string, const onnx::NodeProto*> dq_by_output;
  for (const auto& n : src.node()) {
    if (n.op_type() == "DequantizeLinear") {
      if (n.output_size() == 0) {
        throw std::invalid_argument("DequantizeLinear without outputs");
      }
      dq_by_output[n.output(0)] = &n;
    }
  }
  bool any = false;
  google::protobuf::RepeatedPtrField<onnx::NodeProto> nodes;
  for (const auto& node_in : src.node()) {
    onnx::NodeProto node = node_in;
    const std::string* w = MatchPlainWeight(node_in);
    const onnx::NodeProto* dq = nullptr;
    if (w != nullptr) {
      auto it = dq_by_output.find(*w);
      if (it != dq_by_output.end()) dq = it->second;
    }
    std::optional<int64_t> axis, block_size;
    if (dq != nullptr) {
      for (const auto& a : dq->attribute()) {
        if (a.name() == "axis" && !axis) axis = a.i();
        if (a.name() == "block_size" && !block_size) block_size = a.i();
      }
    }
    if (dq == nullptr || (dq->input_size() != 2 && dq->input_size() != 3) ||
        axis != 0 || !block_size || *block_size == 0) {
      *nodes.Add() = std::move(node);
      continue;
    }
    const std::string w_name = *w;
    std::vector<std::string> transposed_inputs;
    for (const auto& inp : dq->input()) {
      auto it = initializer_map.find(inp);
      if (it == initializer_map.end() || it->second->dims_size() != 2) break;
      const std::string new_name = UniqueName(inp + "_axis1", &taken);
      // (appended before the remaining inputs are checked, as in Python: a
      // later failure leaves the earlier transposed copies behind)
      *graph->add_initializer() = Transpose2D(*it->second, new_name);
      any = true;
      transposed_inputs.push_back(new_name);
    }
    if (transposed_inputs.size() != static_cast<size_t>(dq->input_size())) {
      *nodes.Add() = std::move(node);
      continue;  // a required initializer was missing or not 2-D; skip
    }
    const std::string dq_out_nk = UniqueName(w_name + "_axis1_dq", &taken);
    auto new_dq = MakeNode("DequantizeLinear", transposed_inputs, {dq_out_nk},
                           UniqueName(w_name + "_axis1_dq_node", &taken));
    *new_dq.add_attribute() = MakeIntAttr("axis", 1);
    *new_dq.add_attribute() = MakeIntAttr("block_size", *block_size);
    const std::string transposed_out =
        UniqueName(w_name + "_axis1_transposed", &taken);
    auto transpose =
        MakeNode("Transpose", {dq_out_nk}, {transposed_out},
                 UniqueName(w_name + "_axis1_transpose_node", &taken));
    *transpose.add_attribute() = MakeIntsAttr("perm", {1, 0});
    *nodes.Add() = std::move(new_dq);
    *nodes.Add() = std::move(transpose);
    for (auto& x : *node.mutable_input()) {
      if (x == w_name) x = transposed_out;
    }
    *nodes.Add() = std::move(node);
  }
  graph->mutable_node()->Swap(&nodes);
  if (changed != nullptr) *changed = any;
  return out;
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

}  // namespace

void RegisterQuarkMiscPasses() {
  {
    PassInfo p;
    p.name = "quantize_dynamic_integer";
    p.category = "quantization";
    p.description =
        "Dynamic-activation integer quantization as Quark's "
        "UINT8_DYNAMIC_QUANT preset emits it (ONNX Runtime's quantize_dynamic "
        "pattern): constant-weight MatMul, Conv (group 1) and Gemm (alpha = "
        "beta = 1, transA = 0, split into MatMul + Add) become "
        "DynamicQuantizeLinear + MatMulInteger/ConvInteger + Cast + Mul + "
        "Mul; below opset 11 the activation scale/zero point are computed by "
        "ReduceMin/ReduceMax/Sub/Div/Floor/Cast + QuantizeLinear. Per-tensor "
        "weights. info: {changed}. Port of onnxsim/quark_dynamic.py "
        "quantize_dynamic_integer.";
    p.options = {
        OptString("weight_dtype", "uint8",
                  "\"uint8\" (asymmetric) or \"int8\" (symmetric)"),
        Opt("exclude_nodes", PassOptionType::kStringList, "[]",
            "node names (or first-output names) kept in float"),
        Opt("op_types", PassOptionType::kStringList, "null",
            "restrict to these of MatMul / Conv / Gemm (null: all three)"),
    };
    p.run = [](const PassArgs& a) {
      bool changed = false;
      std::optional<std::vector<std::string>> op_types;
      if (a.Has("op_types")) op_types = a.GetStringList("op_types");
      auto m = QuantizeDynamicInteger(a.model(0), a.GetString("weight_dtype"),
                                      a.GetStringList("exclude_nodes"),
                                      op_types, &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "convert_fp16_scale_to_fp32";
    p.category = "quantization";
    p.description =
        "Quark's UseFP32Scale conversion of a quantized FP16 graph: the FP16 "
        "initializers, Cast targets, Constant values and value types of the "
        "selected named nodes become FP32, Casts keep the FP16 graph "
        "interface, and the nodes are put in Quark's topological order. "
        "info: {changed}. Port of onnxsim/quark_fp16.py "
        "convert_fp16_scale_to_fp32.";
    p.options = {
        Opt("include", PassOptionType::kStringList, "[]",
            "node names whose FP16 outputs are cast back to FP16"),
        Opt("exclude", PassOptionType::kStringList, "[]",
            "node names left in FP16"),
    };
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m = ConvertFp16ScaleToFp32(a.model(0), a.GetStringList("include"),
                                      a.GetStringList("exclude"), &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "workaround_ort_matmul_nbits_axis0_bug";
    p.category = "quantization";
    p.description =
        "Rewrites every axis=0 block-quantized DequantizeLinear feeding a "
        "plain (not transB=1) MatMul/Gemm into a transposed "
        "DequantizeLinear(axis=1) + Transpose(perm=[1, 0]) -- an exact "
        "re-indexing of the stored codes, scales and zero points -- so ONNX "
        "Runtime's MatMulNBitsFusion (which ignores axis) no longer "
        "miscomputes it. The original nodes and initializers are kept. info: "
        "{changed}. Port of onnxsim/ort_matmul_nbits_workaround.py "
        "workaround_ort_matmul_nbits_axis0_bug.";
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m = WorkaroundOrtMatMulNBitsAxis0Bug(a.model(0), &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
}

}  // namespace onnxsim
