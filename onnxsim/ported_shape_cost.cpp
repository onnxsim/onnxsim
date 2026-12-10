// SPDX-License-Identifier: Apache-2.0
//
// C++ port of onnxsim/shape_cost.py and onnxsim/index_facts.py; see
// ported_shape_cost.h.

#include "ported_shape_cost.h"

#include <onnx/defs/schema.h>
#include <onnx/shape_inference/implementation.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "json_lite.h"
#include "memory_planning.h"
#include "model_info.h"
#include "pass_registry.h"

namespace onnxsim {
namespace shape_cost {

namespace {

using interval::Array;
using interval::DimSpec;
using interval::Interval;
using onnx::AttributeProto;
using onnx::NodeProto;
using onnx::TensorProto;
using sr::Dim;
using sr::Shape;
using OptShape = std::optional<Shape>;
using IvMap = std::unordered_map<std::string, Interval>;

constexpr double kInf = std::numeric_limits<double>::infinity();

[[noreturn]] void Fail(const std::string& what) {
  throw std::invalid_argument(what);
}

// ---------------------------------------------------------------------------
// Python integer / sequence semantics

int64_t FloorDiv(int64_t a, int64_t b) {
  if (b == 0) Fail("integer division by zero");
  int64_t q = a / b;
  if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
  return q;
}

int64_t CeilDiv(int64_t a, int64_t b) {  // -((-a) // b)
  return -FloorDiv(-a, b);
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
    return a > 0 ? std::numeric_limits<int64_t>::max()
                 : std::numeric_limits<int64_t>::min();
  }
  return r;
}

int64_t SatMul(int64_t a, int64_t b) {
  int64_t r;
  if (__builtin_mul_overflow(a, b, &r)) {
    return ((a < 0) != (b < 0)) ? std::numeric_limits<int64_t>::min()
                                : std::numeric_limits<int64_t>::max();
  }
  return r;
}

std::optional<int64_t> MulOpt(std::optional<int64_t> a, int64_t k) {
  if (!a) return std::nullopt;
  int64_t r;
  if (__builtin_mul_overflow(*a, k, &r)) return std::nullopt;
  return r;
}

// Python `seq[i]`.
template <typename T>
const T& PyAt(const std::vector<T>& v, int64_t i) {
  const int64_t n = static_cast<int64_t>(v.size());
  const int64_t k = i < 0 ? i + n : i;
  if (k < 0 || k >= n) throw std::out_of_range("index out of range");
  return v[k];
}

// Python `seq[a:b]` (step 1); nullopt ends are open.
template <typename T>
std::vector<T> PySlice(const std::vector<T>& v, std::optional<int64_t> a,
                       std::optional<int64_t> b) {
  const int64_t n = static_cast<int64_t>(v.size());
  auto clamp = [n](int64_t i) {
    if (i < 0) i += n;
    return std::min(std::max<int64_t>(i, 0), n);
  };
  const int64_t s = a ? clamp(*a) : 0;
  const int64_t e = b ? clamp(*b) : n;
  if (e <= s) return {};
  return std::vector<T>(v.begin() + s, v.begin() + e);
}

Shape Cat(std::initializer_list<Shape> parts) {
  Shape out;
  for (const auto& p : parts) out.insert(out.end(), p.begin(), p.end());
  return out;
}

// Python repr() of a str.
std::string PyRepr(const std::string& s) {
  const bool has_sq = s.find('\'') != std::string::npos;
  const bool has_dq = s.find('"') != std::string::npos;
  const char q = (has_sq && !has_dq) ? '"' : '\'';
  std::string out(1, q);
  for (unsigned char c : s) {
    if (c == '\\') {
      out += "\\\\";
    } else if (c == static_cast<unsigned char>(q)) {
      out += '\\';
      out += static_cast<char>(c);
    } else if (c == '\n') {
      out += "\\n";
    } else if (c == '\r') {
      out += "\\r";
    } else if (c == '\t') {
      out += "\\t";
    } else if (c < 0x20 || c == 0x7f) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\x%02x", c);
      out += buf;
    } else {
      out += static_cast<char>(c);
    }
  }
  out += q;
  return out;
}

// Python f"{x:g}".
std::string FmtG(double x) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%g", x);
  return buf;
}

// ---------------------------------------------------------------------------
// Attributes (onnx.helper.get_attribute_value semantics)

const AttributeProto* FindAttr(const NodeProto& node, const std::string& n) {
  const AttributeProto* found = nullptr;
  for (const auto& a : node.attribute()) {
    if (a.name() == n) found = &a;  // the dict keeps the last
  }
  return found;
}

bool HasAttr(const NodeProto& node, const std::string& n) {
  return FindAttr(node, n) != nullptr;
}

int64_t AttrToInt(const AttributeProto& a) {
  switch (a.type()) {
    case AttributeProto::INT:
      return a.i();
    case AttributeProto::FLOAT: {
      const double f = a.f();
      if (!std::isfinite(f)) Fail("cannot convert float to integer");
      return static_cast<int64_t>(std::trunc(f));
    }
    default:
      Fail("attribute " + a.name() + " is not a number");
  }
}

int64_t AttrInt(const NodeProto& node, const std::string& n, int64_t def) {
  const AttributeProto* a = FindAttr(node, n);
  return a ? AttrToInt(*a) : def;
}

// a[n] for a required attribute (KeyError when missing).
int64_t AttrIntReq(const NodeProto& node, const std::string& n) {
  const AttributeProto* a = FindAttr(node, n);
  if (!a) Fail("missing attribute " + n);
  return AttrToInt(*a);
}

std::vector<int64_t> AttrToInts(const AttributeProto& a) {
  std::vector<int64_t> v;
  if (a.type() == AttributeProto::INTS) {
    v.assign(a.ints().begin(), a.ints().end());
  } else if (a.type() == AttributeProto::FLOATS) {
    for (float f : a.floats()) {
      if (!std::isfinite(f)) Fail("cannot convert float to integer");
      v.push_back(static_cast<int64_t>(std::trunc(static_cast<double>(f))));
    }
  } else {
    Fail("attribute " + a.name() + " is not a list");
  }
  return v;
}

std::vector<int64_t> AttrInts(const NodeProto& node, const std::string& n,
                              const std::vector<int64_t>& def) {
  const AttributeProto* a = FindAttr(node, n);
  return a ? AttrToInts(*a) : def;
}

std::vector<int64_t> AttrIntsReq(const NodeProto& node, const std::string& n) {
  const AttributeProto* a = FindAttr(node, n);
  if (!a) Fail("missing attribute " + n);
  return AttrToInts(*a);
}

std::string AttrStr(const NodeProto& node, const std::string& n,
                    const std::string& def) {
  const AttributeProto* a = FindAttr(node, n);
  if (!a) return def;
  if (a->type() != AttributeProto::STRING) Fail("attribute is not a string");
  return a->s();
}

// ---------------------------------------------------------------------------
// Small helpers

bool StdDomain(const NodeProto& node) {
  return node.domain().empty() || node.domain() == "ai.onnx";
}

// shape_cost._const: the constant value of an operand (a point interval).
const Array* Const(const IvMap& iv, const NodeProto& node, int idx) {
  if (idx >= node.input_size() || node.input(idx).empty()) return nullptr;
  auto it = iv.find(node.input(idx));
  if (it == iv.end() || !it->second.IsPoint()) return nullptr;
  return it->second.lo.get();
}

// shape_cost._ints
std::optional<std::vector<int64_t>> Ints(const Array* a) {
  if (a == nullptr) return std::nullopt;
  if (!a->is_float()) return a->i;
  std::vector<int64_t> v;
  for (double x : a->f) {
    if (!std::isfinite(x)) return std::nullopt;
  }
  for (double x : a->f) v.push_back(static_cast<int64_t>(std::trunc(x)));
  return v;
}

// shape_cost._mono: a non-decreasing integer function applied to a range.
template <typename F>
Dim Mono(const Dim& d, F f) {
  std::optional<int64_t> hi;
  if (d.hi) hi = std::max<int64_t>(0, f(*d.hi));
  return Dim(std::max<int64_t>(0, f(d.lo)), hi);
}

// Dim(lo // k, None if hi is None else ceil(hi / k))
Dim DivDim(const Dim& d, int64_t k) {
  std::optional<int64_t> hi;
  if (d.hi) hi = CeilDiv(*d.hi, k);
  return Dim(FloorDiv(d.lo, k), hi);
}

std::optional<int> Bits(int32_t et) {
  switch (et) {
    case TensorProto::UINT4:
    case TensorProto::INT4:
    case TensorProto::FLOAT4E2M1:
      return 4;
    case TensorProto::UINT2:
    case TensorProto::INT2:
      return 2;
    case TensorProto::BOOL:
    case TensorProto::UINT8:
    case TensorProto::INT8:
    case TensorProto::FLOAT8E4M3FN:
    case TensorProto::FLOAT8E4M3FNUZ:
    case TensorProto::FLOAT8E5M2:
    case TensorProto::FLOAT8E5M2FNUZ:
    case TensorProto::FLOAT8E8M0:
      return 8;
    case TensorProto::UINT16:
    case TensorProto::INT16:
    case TensorProto::FLOAT16:
    case TensorProto::BFLOAT16:
      return 16;
    case TensorProto::FLOAT:
    case TensorProto::INT32:
    case TensorProto::UINT32:
      return 32;
    case TensorProto::DOUBLE:
    case TensorProto::INT64:
    case TensorProto::UINT64:
    case TensorProto::COMPLEX64:
      return 64;
    case TensorProto::COMPLEX128:
      return 128;
    default:
      return std::nullopt;  // STRING, UNDEFINED, unknown
  }
}

const Bound kZero{0, 0};
const Bound kUnbounded{0, std::nullopt};

Bound Add(const Bound& a, const Bound& b) {
  return Bound{SatAdd(a.lo, b.lo), AddHi(a.hi, b.hi)};
}

Bound BytesOf(const Bound& numel, std::optional<int> bits) {
  if (!bits) return kUnbounded;
  std::optional<int64_t> hi;
  if (numel.hi) {
    if (auto p = MulOpt(numel.hi, *bits)) hi = CeilDiv(*p, 8);
  }
  return Bound{FloorDiv(SatMul(numel.lo, *bits), 8), hi};
}

Bound NumelBound(const OptShape& shape) {
  if (!shape) return kUnbounded;
  const Dim n = sr::Numel(*shape);
  return Bound{n.lo, n.hi};
}

Bound DimBound(const Dim& d) { return Bound{d.lo, d.hi}; }

Dim ProdDims(const Shape& ds) {
  Dim out = sr::Exact(1);
  for (const auto& d : ds) out = out * d;
  return out;
}

// ---------------------------------------------------------------------------
// Interval shape rules (shape_cost._RULES)

using Ins = std::vector<OptShape>;
using Outs = std::vector<OptShape>;
using Rule = Outs (*)(const NodeProto&, const Ins&, const IvMap&);

const OptShape& In(const Ins& ins, int64_t i) { return PyAt(ins, i); }

// `ins[i] if len(ins) > i else None`
OptShape InOpt(const Ins& ins, size_t i) {
  return ins.size() > i ? ins[i] : std::nullopt;
}

Outs Nones(const NodeProto& node) { return Outs(node.output_size()); }

Outs RSame(const NodeProto& node, const Ins& ins, const IvMap&) {
  Outs out{In(ins, 0)};
  for (int k = 1; k < node.output_size(); ++k) out.emplace_back(std::nullopt);
  return out;
}

Outs RDropout(const NodeProto& node, const Ins& ins, const IvMap&) {
  Outs out{In(ins, 0)};
  for (int k = 1; k < node.output_size(); ++k) out.push_back(ins[0]);
  return out;
}

Outs RDql(const NodeProto&, const Ins& ins, const IvMap&) {
  return {In(ins, 0), Shape{}, Shape{}};
}

Outs RLayerNorm(const NodeProto& node, const Ins& ins, const IvMap&) {
  const OptShape& x = In(ins, 0);
  if (!x) return Nones(node);
  int64_t axis = AttrInt(node, "axis", -1);
  const int64_t r = static_cast<int64_t>(x->size());
  if (axis < 0) axis += r;
  Shape stat = PySlice(*x, std::nullopt, axis);
  for (size_t k = 0; k < PySlice(*x, axis, std::nullopt).size(); ++k) {
    stat.push_back(sr::Exact(1));
  }
  Outs all{x, stat, stat};
  all.resize(std::min<size_t>(3, node.output_size()));
  return all;
}

Outs RBroadcast(const NodeProto& node, const Ins& ins, const IvMap&) {
  std::vector<Shape> present;
  bool any_none = false;
  for (size_t k = 0; k < ins.size() && k < size_t(node.input_size()); ++k) {
    if (node.input(k).empty()) continue;
    if (!ins[k]) {
      any_none = true;
    } else {
      present.push_back(*ins[k]);
    }
  }
  if ((present.empty() && !any_none) || any_none) return {std::nullopt};
  return {sr::Broadcast(present)};
}

struct ConvParams {
  std::vector<int64_t> strides, dil, pads;
  std::string auto_pad;
};

ConvParams ConvLikeParams(const NodeProto& node, const Shape& x) {
  const int64_t n = static_cast<int64_t>(x.size()) - 2;
  ConvParams p;
  p.strides = AttrInts(node, "strides",
                       std::vector<int64_t>(std::max<int64_t>(n, 0), 1));
  p.dil = AttrInts(node, "dilations",
                   std::vector<int64_t>(std::max<int64_t>(n, 0), 1));
  p.pads = AttrInts(node, "pads",
                    std::vector<int64_t>(std::max<int64_t>(2 * n, 0), 0));
  p.auto_pad = AttrStr(node, "auto_pad", "NOTSET");
  return p;
}

Shape SpatialOut(const Shape& dims, const std::vector<int64_t>& kernel,
                 const ConvParams& p, bool ceil_mode) {
  const int64_t n = static_cast<int64_t>(dims.size());
  Shape out;
  for (int64_t i = 0; i < n; ++i) {
    const int64_t k_eff =
        SatAdd(SatMul(PyAt(p.dil, i), SatAdd(PyAt(kernel, i), -1)), 1);
    const int64_t s = std::max<int64_t>(1, PyAt(p.strides, i));
    if (p.auto_pad == "SAME_UPPER" || p.auto_pad == "SAME_LOWER") {
      out.push_back(Mono(dims[i], [s](int64_t v) { return CeilDiv(v, s); }));
      continue;
    }
    const int64_t total = p.auto_pad == "VALID"
                              ? 0
                              : SatAdd(PyAt(p.pads, i), PyAt(p.pads, i + n));
    const int64_t offset = SatAdd(total, -k_eff);
    if (ceil_mode) {
      out.push_back(Mono(dims[i], [offset, s](int64_t v) {
        return SatAdd(CeilDiv(SatAdd(v, offset), s), 1);
      }));
    } else {
      out.push_back(Mono(dims[i], [offset, s](int64_t v) {
        return SatAdd(FloorDiv(SatAdd(v, offset), s), 1);
      }));
    }
  }
  return out;
}

Outs RConv(const NodeProto& node, const Ins& ins, const IvMap&) {
  const size_t w_idx = node.op_type() == "QLinearConv" ? 3 : 1;
  const OptShape& x = In(ins, 0);
  const OptShape w = InOpt(ins, w_idx);
  if (!x || !w || x->size() < 3 || w->size() != x->size())
    return {std::nullopt};
  const Shape wk(w->begin() + 2, w->end());
  if (!sr::IsStatic(wk)) return {std::nullopt};
  const auto kernel = sr::StaticDims(wk);
  const auto p = ConvLikeParams(node, *x);
  const Shape sp =
      SpatialOut(Shape(x->begin() + 2, x->end()), kernel, p, false);
  return {Cat({Shape{(*x)[0], (*w)[0]}, sp})};
}

Outs RConvT(const NodeProto& node, const Ins& ins, const IvMap&) {
  const OptShape& x = In(ins, 0);
  const OptShape w = InOpt(ins, 1);
  if (!x || !w || x->size() < 3 || w->size() != x->size())
    return {std::nullopt};
  const Shape wk(w->begin() + 2, w->end());
  if (!sr::IsStatic(wk)) return {std::nullopt};
  const int64_t group = AttrInt(node, "group", 1);
  const auto kernel = sr::StaticDims(wk);
  const int64_t n = static_cast<int64_t>(x->size()) - 2;
  const auto p = ConvLikeParams(node, *x);
  Shape sp;
  if (HasAttr(node, "output_shape")) {
    for (int64_t v : AttrIntsReq(node, "output_shape"))
      sp.push_back(sr::Exact(v));
  } else {
    const auto opad =
        AttrInts(node, "output_padding",
                 std::vector<int64_t>(std::max<int64_t>(n, 0), 0));
    for (int64_t i = 0; i < n; ++i) {
      const int64_t st = PyAt(p.strides, i), op = PyAt(opad, i),
                    k = PyAt(kernel, i), dl = PyAt(p.dil, i),
                    pa = PyAt(p.pads, i), pb = PyAt(p.pads, i + n);
      sp.push_back(Mono((*x)[2 + i], [=](int64_t v) {
        int64_t r = SatMul(st, SatAdd(v, -1));
        r = SatAdd(r, op);
        r = SatAdd(r, SatMul(SatAdd(k, -1), dl));
        r = SatAdd(r, 1);
        r = SatAdd(r, -pa);
        return SatAdd(r, -pb);
      }));
    }
  }
  if (!(*w)[1].exact()) return {std::nullopt};
  return {Cat({Shape{(*x)[0], sr::Exact(SatMul((*w)[1].value(), group))}, sp})};
}

Outs RPool(const NodeProto& node, const Ins& ins, const IvMap&) {
  const OptShape& x = In(ins, 0);
  if (!x || x->size() < 3) return Nones(node);
  const auto kernel = AttrIntsReq(node, "kernel_shape");
  const auto p = ConvLikeParams(node, *x);
  const Shape sp = SpatialOut(Shape(x->begin() + 2, x->end()), kernel, p,
                              AttrInt(node, "ceil_mode", 0) != 0);
  const Shape y = Cat({Shape{(*x)[0], (*x)[1]}, sp});
  Outs out{y};
  for (int k = 1; k < node.output_size(); ++k) out.push_back(y);
  return out;
}

Outs RGPool(const NodeProto&, const Ins& ins, const IvMap&) {
  const OptShape& x = In(ins, 0);
  if (!x || x->size() < 2) return {std::nullopt};
  Shape y{(*x)[0], (*x)[1]};
  for (size_t k = 2; k < x->size(); ++k) y.push_back(sr::Exact(1));
  return {y};
}

Outs RGemm(const NodeProto& node, const Ins& ins, const IvMap&) {
  const OptShape& a = In(ins, 0);
  const OptShape b = InOpt(ins, 1);
  if (!a || !b || a->size() != 2 || b->size() != 2) return {std::nullopt};
  const Dim m = AttrInt(node, "transA", 0) ? (*a)[1] : (*a)[0];
  const Dim n = AttrInt(node, "transB", 0) ? (*b)[0] : (*b)[1];
  return {Shape{m, n}};
}

Outs RMatMul(const NodeProto&, const Ins& ins, const IvMap&) {
  const OptShape& a = In(ins, 0);
  const OptShape& b = In(ins, 1);
  if (!a || !b) return {std::nullopt};
  return {sr::MatMul(*a, *b)};
}

Outs RGather(const NodeProto& node, const Ins& ins, const IvMap&) {
  if (!In(ins, 0) || ins.size() < 2 || !ins[1]) return {std::nullopt};
  return {sr::Gather(*ins[0], *ins[1], AttrInt(node, "axis", 0))};
}

Outs RGatherNd(const NodeProto& node, const Ins& ins, const IvMap&) {
  if (!In(ins, 0) || ins.size() < 2 || !ins[1]) return {std::nullopt};
  return {sr::GatherNd(*ins[0], *ins[1], AttrInt(node, "batch_dims", 0))};
}

Outs RTranspose(const NodeProto& node, const Ins& ins, const IvMap&) {
  if (!In(ins, 0)) return {std::nullopt};
  std::optional<std::vector<int64_t>> perm;
  if (const AttributeProto* a = FindAttr(node, "perm")) {
    auto v = AttrToInts(*a);
    if (!v.empty()) perm = v;
  }
  return {sr::Transpose(*ins[0], perm)};
}

Outs RConcat(const NodeProto& node, const Ins& ins, const IvMap&) {
  std::vector<Shape> present;
  bool any_none = false;
  for (size_t k = 0; k < ins.size() && k < size_t(node.input_size()); ++k) {
    if (node.input(k).empty()) continue;
    if (!ins[k]) {
      any_none = true;
    } else {
      present.push_back(*ins[k]);
    }
  }
  if ((present.empty() && !any_none) || any_none) return {std::nullopt};
  return {sr::Concat(present, AttrIntReq(node, "axis"))};
}

Outs RFlatten(const NodeProto& node, const Ins& ins, const IvMap&) {
  if (!In(ins, 0)) return {std::nullopt};
  return {sr::Flatten(*ins[0], AttrInt(node, "axis", 1))};
}

Outs RSqueeze(const NodeProto& node, const Ins& ins, const IvMap& iv) {
  if (!In(ins, 0)) return {std::nullopt};
  std::optional<std::vector<int64_t>> axes;
  if (node.input_size() > 1 && !node.input(1).empty()) {
    axes = Ints(Const(iv, node, 1));
  }
  if (!axes && HasAttr(node, "axes")) axes = AttrIntsReq(node, "axes");
  if (node.op_type() == "Unsqueeze") {
    if (!axes) return {std::nullopt};
    return {sr::Unsqueeze(*ins[0], *axes)};
  }
  return {sr::Squeeze(*ins[0], axes)};
}

Outs RQlmm(const NodeProto&, const Ins& ins, const IvMap&) {
  const OptShape& a = In(ins, 0);
  const OptShape b = InOpt(ins, 3);
  if (!a || !b) return {std::nullopt};
  return {sr::MatMul(*a, *b)};
}

Outs RResize(const NodeProto& node, const Ins& ins, const IvMap& iv) {
  const OptShape& x = In(ins, 0);
  if (!x || HasAttr(node, "axes")) return {std::nullopt};
  const size_t n = x->size();
  std::optional<std::vector<int64_t>> sizes;
  if (node.input_size() > 3) sizes = Ints(Const(iv, node, 3));
  if (sizes && sizes->size() == n) {
    Shape out;
    for (int64_t s : *sizes) out.push_back(sr::Exact(s));
    return {out};
  }
  const int scales_idx =
      (node.op_type() == "Upsample" || node.input_size() == 2) ? 1 : 2;
  const Array* sc = Const(iv, node, scales_idx);
  if (sc == nullptr || static_cast<size_t>(sc->size()) != n) {
    return {std::nullopt};
  }
  const auto s_all = sc->AsDouble();
  Shape out;
  for (size_t k = 0; k < n; ++k) {
    const Dim& d = (*x)[k];
    const double s = s_all[k];
    if (s < 0 || !std::isfinite(s)) return {std::nullopt};
    if (s == std::trunc(s)) {
      if (std::fabs(s) >= 9.2e18) Fail("scale too large");
      const int64_t kk = static_cast<int64_t>(s);
      std::optional<int64_t> hi;
      if (d.hi) {
        auto p = MulOpt(d.hi, kk);
        hi = p ? std::max<int64_t>(0, *p) : std::optional<int64_t>();
      }
      out.emplace_back(std::max<int64_t>(0, SatMul(d.lo, kk)), hi);
    } else {  // float32 rounding of floor(in * scale): widen by one
      const double flo = std::floor(static_cast<double>(d.lo) * s);
      std::optional<int64_t> hi;
      if (d.hi) {
        const double fhi = std::floor(static_cast<double>(*d.hi) * s);
        if (fhi < 9.2e18) hi = static_cast<int64_t>(fhi) + 1;
      }
      out.emplace_back(std::max<int64_t>(0, static_cast<int64_t>(flo) - 1), hi);
    }
  }
  return {out};
}

Outs RSplit(const NodeProto& node, const Ins& ins, const IvMap& iv) {
  const OptShape& x = In(ins, 0);
  const int nout = node.output_size();
  if (!x) return Outs(nout);
  int64_t axis = AttrInt(node, "axis", 0);
  if (axis < 0) axis += static_cast<int64_t>(x->size());
  std::optional<std::vector<int64_t>> sizes;
  if (node.input_size() > 1) sizes = Ints(Const(iv, node, 1));
  if (!sizes && HasAttr(node, "split")) sizes = AttrIntsReq(node, "split");
  Outs outs;
  if (sizes && sizes->size() == static_cast<size_t>(nout)) {
    for (int64_t s : *sizes) {
      outs.push_back(Cat({PySlice(*x, std::nullopt, axis), Shape{sr::Exact(s)},
                          PySlice(*x, axis + 1, std::nullopt)}));
    }
    return outs;
  }
  const int64_t n = AttrInt(node, "num_outputs", nout);
  const Dim& d = PyAt(*x, axis);
  const Dim each = DivDim(d, n);
  const Shape y = Cat({PySlice(*x, std::nullopt, axis), Shape{each},
                       PySlice(*x, axis + 1, std::nullopt)});
  return Outs(nout, y);
}

Outs RReduce(const NodeProto& node, const Ins& ins, const IvMap& iv) {
  const OptShape& x = In(ins, 0);
  if (!x) return {std::nullopt};
  const bool keep = AttrInt(node, "keepdims", 1) != 0;
  std::optional<std::vector<int64_t>> axes;
  if (node.input_size() > 1 && !node.input(1).empty()) {
    axes = Ints(Const(iv, node, 1));
    if (!axes) return {std::nullopt};
  } else if (HasAttr(node, "axes")) {
    axes = AttrIntsReq(node, "axes");
  }
  if (axes && axes->empty() && AttrInt(node, "noop_with_empty_axes", 0)) {
    return {x};
  }
  return {sr::Reduce(*x, axes, keep)};
}

Outs RArgMax(const NodeProto& node, const Ins& ins, const IvMap&) {
  const OptShape& x = In(ins, 0);
  if (!x) return {std::nullopt};
  return {sr::Reduce(*x, std::vector<int64_t>{AttrInt(node, "axis", 0)},
                     AttrInt(node, "keepdims", 1) != 0)};
}

Outs RScatter(const NodeProto&, const Ins& ins, const IvMap&) {
  return {In(ins, 0)};
}

Outs RGatherElements(const NodeProto&, const Ins& ins, const IvMap&) {
  return {InOpt(ins, 1)};
}

Outs RD2S(const NodeProto& node, const Ins& ins, const IvMap&) {
  const OptShape& x = In(ins, 0);
  if (!x || x->size() != 4) return {std::nullopt};
  const int64_t b = AttrIntReq(node, "blocksize");
  const int64_t bb = SatMul(b, b);
  const Dim c = DivDim((*x)[1], bb);
  return {Shape{(*x)[0], c,
                Mono((*x)[2], [b](int64_t v) { return SatMul(v, b); }),
                Mono((*x)[3], [b](int64_t v) { return SatMul(v, b); })}};
}

Outs RS2D(const NodeProto& node, const Ins& ins, const IvMap&) {
  const OptShape& x = In(ins, 0);
  if (!x || x->size() != 4) return {std::nullopt};
  const int64_t b = AttrIntReq(node, "blocksize");
  return {
      Shape{(*x)[0],
            Mono((*x)[1], [b](int64_t v) { return SatMul(SatMul(v, b), b); }),
            DivDim((*x)[2], b), DivDim((*x)[3], b)}};
}

Outs ROneHot(const NodeProto& node, const Ins& ins, const IvMap& iv) {
  const OptShape& idx = In(ins, 0);
  const auto depth = Ints(Const(iv, node, 1));
  if (!idx || !depth || depth->size() != 1) return {std::nullopt};
  const int64_t axis = AttrInt(node, "axis", -1);
  const int64_t pos =
      axis < 0 ? axis + static_cast<int64_t>(idx->size()) + 1 : axis;
  return {Cat({PySlice(*idx, std::nullopt, pos), Shape{sr::Exact((*depth)[0])},
               PySlice(*idx, pos, std::nullopt)})};
}

Outs RGridSample(const NodeProto&, const Ins& ins, const IvMap&) {
  const OptShape& x = In(ins, 0);
  const OptShape g = InOpt(ins, 1);
  if (!x || !g || x->size() != 4 || g->size() != 4) return {std::nullopt};
  return {Shape{(*x)[0], (*x)[1], (*g)[1], (*g)[2]}};
}

Outs RRoiAlign(const NodeProto& node, const Ins& ins, const IvMap&) {
  const OptShape& x = In(ins, 0);
  const OptShape rois = InOpt(ins, 1);
  if (!x || !rois || x->size() != 4 || rois->size() != 2) return {std::nullopt};
  return {Shape{(*rois)[0], (*x)[1],
                sr::Exact(AttrInt(node, "output_height", 1)),
                sr::Exact(AttrInt(node, "output_width", 1))}};
}

// Split a UTF-8 string into code points (Python iterates str characters).
std::vector<std::string> Chars(const std::string& s) {
  std::vector<std::string> out;
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = s[i];
    size_t len = 1;
    if (c >= 0xF0) {
      len = 4;
    } else if (c >= 0xE0) {
      len = 3;
    } else if (c >= 0xC0) {
      len = 2;
    }
    len = std::min(len, s.size() - i);
    out.push_back(s.substr(i, len));
    i += len;
  }
  return out;
}

std::vector<std::string> SplitStr(const std::string& s, char sep) {
  std::vector<std::string> out;
  size_t start = 0;
  while (true) {
    const size_t p = s.find(sep, start);
    if (p == std::string::npos) {
      out.push_back(s.substr(start));
      return out;
    }
    out.push_back(s.substr(start, p - start));
    start = p + 1;
  }
}

Outs REinsum(const NodeProto& node, const Ins& ins, const IvMap&) {
  std::string eq;
  for (char c : AttrStr(node, "equation", "")) {
    if (c != ' ') eq += c;
  }
  if (eq.find("...") != std::string::npos) return {std::nullopt};
  for (size_t k = 0; k < ins.size() && k < size_t(node.input_size()); ++k) {
    if (!ins[k]) return {std::nullopt};
  }
  const size_t arrow = eq.find("->");
  const std::string lhs = arrow == std::string::npos ? eq : eq.substr(0, arrow);
  const std::string rhs =
      arrow == std::string::npos ? "" : eq.substr(arrow + 2);
  const auto terms = SplitStr(lhs, ',');
  if (terms.size() != ins.size() || rhs.empty()) return {std::nullopt};
  std::map<std::string, Dim> size;
  for (size_t t = 0; t < terms.size(); ++t) {
    const OptShape& shp = ins[t];
    const auto chars = Chars(terms[t]);
    if (!shp || chars.size() != shp->size()) return {std::nullopt};
    for (size_t k = 0; k < chars.size(); ++k) {
      auto it = size.find(chars[k]);
      if (it == size.end()) {
        size.emplace(chars[k], (*shp)[k]);
      } else {
        it->second = sr::Hull(it->second, (*shp)[k]);
      }
    }
  }
  Shape out;
  for (const auto& ch : Chars(rhs)) {
    auto it = size.find(ch);
    if (it == size.end()) Fail("einsum output label not in inputs");
    out.push_back(it->second);
  }
  return {out};
}

const std::unordered_map<std::string, Rule>& Rules() {
  static const auto* rules = [] {
    auto* r = new std::unordered_map<std::string, Rule>();
    const char* same[] = {"Relu",
                          "LeakyRelu",
                          "PRelu",
                          "Elu",
                          "Selu",
                          "Celu",
                          "Gelu",
                          "Sigmoid",
                          "Tanh",
                          "Softplus",
                          "Softsign",
                          "HardSigmoid",
                          "HardSwish",
                          "Mish",
                          "Swish",
                          "Erf",
                          "Exp",
                          "Log",
                          "Sqrt",
                          "Reciprocal",
                          "Neg",
                          "Abs",
                          "Sign",
                          "Ceil",
                          "Floor",
                          "Round",
                          "Sin",
                          "Cos",
                          "Tan",
                          "Asin",
                          "Acos",
                          "Atan",
                          "Sinh",
                          "Cosh",
                          "Asinh",
                          "Acosh",
                          "Atanh",
                          "Not",
                          "IsNaN",
                          "IsInf",
                          "Shrink",
                          "ThresholdedRelu",
                          "Clip",
                          "Cast",
                          "CastLike",
                          "Identity",
                          "Softmax",
                          "LogSoftmax",
                          "Hardmax",
                          "BatchNormalization",
                          "InstanceNormalization",
                          "GroupNormalization",
                          "LpNormalization",
                          "LRN",
                          "MeanVarianceNormalization",
                          "QuantizeLinear",
                          "DequantizeLinear",
                          "CumSum",
                          "Trilu",
                          "Bernoulli",
                          "RandomNormalLike",
                          "RandomUniformLike",
                          "SimplifiedLayerNormalization",
                          "RMSNormalization",
                          "BiasGelu",
                          "FastGelu"};
    for (const char* o : same) (*r)[o] = RSame;
    (*r)["Dropout"] = RDropout;
    (*r)["DynamicQuantizeLinear"] = RDql;
    (*r)["LayerNormalization"] = RLayerNorm;
    const char* bcast[] = {"Pow",
                           "Mod",
                           "BitShift",
                           "BitwiseAnd",
                           "BitwiseOr",
                           "BitwiseXor",
                           "Xor",
                           "And",
                           "Or",
                           "Equal",
                           "Greater",
                           "Less",
                           "GreaterOrEqual",
                           "LessOrEqual",
                           "Sum",
                           "Mean",
                           "Where"};
    for (const char* o : bcast) (*r)[o] = RBroadcast;
    for (const char* o : {"Conv", "ConvInteger", "QLinearConv"})
      (*r)[o] = RConv;
    (*r)["ConvTranspose"] = RConvT;
    for (const char* o : {"MaxPool", "AveragePool", "LpPool"}) (*r)[o] = RPool;
    for (const char* o : {"GlobalAveragePool", "GlobalMaxPool", "GlobalLpPool"})
      (*r)[o] = RGPool;
    (*r)["Gemm"] = RGemm;
    (*r)["MatMul"] = RMatMul;
    (*r)["MatMulInteger"] = RMatMul;
    (*r)["Gather"] = RGather;
    (*r)["GatherND"] = RGatherNd;
    (*r)["Transpose"] = RTranspose;
    (*r)["Concat"] = RConcat;
    (*r)["Flatten"] = RFlatten;
    (*r)["Squeeze"] = RSqueeze;
    (*r)["Unsqueeze"] = RSqueeze;
    (*r)["QLinearMatMul"] = RQlmm;
    (*r)["Resize"] = RResize;
    (*r)["Upsample"] = RResize;
    (*r)["Split"] = RSplit;
    for (const char* o : {"ReduceProd", "ReduceL1", "ReduceL2", "ReduceLogSum",
                          "ReduceLogSumExp", "ReduceSumSquare", "ReduceSum",
                          "ReduceMean", "ReduceMax", "ReduceMin"})
      (*r)[o] = RReduce;
    (*r)["ArgMax"] = RArgMax;
    (*r)["ArgMin"] = RArgMax;
    for (const char* o : {"ScatterND", "ScatterElements", "Scatter"})
      (*r)[o] = RScatter;
    (*r)["GatherElements"] = RGatherElements;
    (*r)["DepthToSpace"] = RD2S;
    (*r)["SpaceToDepth"] = RS2D;
    (*r)["OneHot"] = ROneHot;
    (*r)["GridSample"] = RGridSample;
    (*r)["RoiAlign"] = RRoiAlign;
    (*r)["Einsum"] = REinsum;
    return r;
  }();
  return *rules;
}

// ---------------------------------------------------------------------------
// MACs

const std::unordered_set<std::string> kMacOps = {
    "Conv",   "ConvInteger",   "QLinearConv",   "ConvTranspose", "Gemm",
    "MatMul", "MatMulInteger", "QLinearMatMul", "Attention"};

Bound MacsAttention(const NodeProto& node, const OptShape& q, const OptShape& k,
                    const OptShape& v) {
  if (!q || !k || !v) return kUnbounded;
  Dim batch, heads, sq, dq, skv, dv;
  if (q->size() == 4 && k->size() == 4 && v->size() == 4) {
    batch = (*q)[0];
    heads = (*q)[1];
    sq = (*q)[2];
    dq = (*q)[3];
    skv = (*k)[2];
    dv = (*v)[3];
  } else if (q->size() == 3 && k->size() == 3 && v->size() == 3) {
    const int64_t qh = AttrInt(node, "q_num_heads", 0);
    const int64_t kvh = AttrInt(node, "kv_num_heads", 0);
    if (qh <= 0 || kvh <= 0 || !(*k)[2].exact() || !(*v)[2].exact()) {
      return kUnbounded;
    }
    batch = (*q)[0];
    sq = (*q)[1];
    heads = sr::Exact(qh);
    skv = (*k)[1];
    dq = sr::Exact(FloorDiv((*k)[2].value(), kvh));
    dv = sr::Exact(FloorDiv((*v)[2].value(), kvh));
  } else {
    return kUnbounded;
  }
  const Dim base = batch * heads * sq * skv;
  return DimBound(base * dq + base * dv);
}

std::optional<Bound> NodeMacsImpl(const NodeProto& node,
                                  const ShapeOf& shape_of) {
  const std::string& t = node.op_type();
  if (!kMacOps.count(t)) return std::nullopt;
  if (!StdDomain(node)) return std::nullopt;
  auto sh = [&](int i) -> OptShape {
    if (i < node.input_size() && !node.input(i).empty()) {
      return shape_of(node.input(i));
    }
    return std::nullopt;
  };
  const OptShape out = (node.output_size() > 0 && !node.output(0).empty())
                           ? shape_of(node.output(0))
                           : std::nullopt;
  try {
    if (t == "Conv" || t == "ConvInteger" || t == "QLinearConv") {
      const OptShape w = sh(t == "QLinearConv" ? 3 : 1);
      if (!w || !out || w->size() < 2) return kUnbounded;
      return DimBound(ProdDims(*out) * (*w)[1] *
                      ProdDims(Shape(w->begin() + 2, w->end())));
    }
    if (t == "ConvTranspose") {
      const OptShape x = sh(0), w = sh(1);
      if (!x || !w || w->size() < 2) return kUnbounded;
      return DimBound(ProdDims(*x) * (*w)[1] *
                      ProdDims(Shape(w->begin() + 2, w->end())));
    }
    if (t == "Gemm") {
      const OptShape a = sh(0), b = sh(1);
      if (!a || !b || a->size() != 2 || b->size() != 2) return kUnbounded;
      const bool ta = AttrInt(node, "transA", 0) != 0;
      const Dim m = ta ? (*a)[1] : (*a)[0];
      const Dim k = ta ? (*a)[0] : (*a)[1];
      const Dim n = AttrInt(node, "transB", 0) ? (*b)[0] : (*b)[1];
      return DimBound(m * n * k);
    }
    if (t == "MatMul" || t == "MatMulInteger" || t == "QLinearMatMul") {
      const OptShape a = sh(0);
      if (!a || !out || a->empty()) return kUnbounded;
      return DimBound(ProdDims(*out) * a->back());
    }
    if (t == "Attention") return MacsAttention(node, sh(0), sh(1), sh(2));
  } catch (const std::exception&) {
    return kUnbounded;
  }
  return kUnbounded;
}

// ---------------------------------------------------------------------------
// Arena verification

const std::unordered_set<std::string> kUnaryInplace = {
    "Relu",     "Sigmoid",  "Tanh",        "LeakyRelu",  "Elu",      "Selu",
    "Softplus", "Softsign", "HardSigmoid", "Clip",       "Neg",      "Abs",
    "Sqrt",     "Exp",      "Log",         "Reciprocal", "Identity", "Erf",
    "Celu",     "Round",    "Ceil",        "Floor",      "Sign"};
const std::unordered_set<std::string> kViewOps = {"Reshape", "Flatten",
                                                  "Squeeze", "Unsqueeze"};
const std::unordered_set<std::string> kBinaryInplace = {
    "Add", "Sub", "Mul", "Div", "Max", "Min", "And", "Or", "Xor", "Mod"};
const char* const kNoInplacePrefix = "NoInplace_";

bool SameStaticShape(const OptShape& a, const OptShape& b) {
  return a && b && sr::IsStatic(*a) && sr::IsStatic(*b) &&
         sr::StaticDims(*a) == sr::StaticDims(*b);
}

// ---------------------------------------------------------------------------
// ONNX shape inference as the Python package runs it

void InferLikePython(onnx::ModelProto* m, bool data_prop) {
  static const std::unordered_set<std::string> kKnown = {
      "", "ai.onnx", "ai.onnx.ml", "ai.onnx.preview.training"};
  std::unordered_set<std::string> fn_domains;
  for (const auto& f : m->functions()) fn_domains.insert(f.domain());
  const std::string kMask = "onnxsim.shape_cost.masked.";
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
  std::exception_ptr err;
  try {
    onnx::ShapeInferenceOptions opts(false, 0, data_prop);
    onnx::shape_inference::InferShapes(*m, onnx::OpSchemaRegistry::Instance(),
                                       opts);
  } catch (...) {
    err = std::current_exception();
  }
  while (m->opset_import_size() > num_opsets) {
    m->mutable_opset_import()->RemoveLast();
  }
  for (const auto& [i, d] : masked) g->mutable_node(i)->set_domain(d);
  if (err) std::rethrow_exception(err);
}

// interval.declare_input_dims
onnx::ModelProto DeclareInputDims(
    const onnx::ModelProto& model,
    const std::map<std::string, std::vector<DimSpec>>& specs) {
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
      if (d.has_dim_value() && d.dim_value() > 0) {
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

using StaticDimsMap =
    std::unordered_map<std::string, std::vector<std::optional<int64_t>>>;

// shape_cost._onnx_static_dims
StaticDimsMap OnnxStaticDims(
    const onnx::ModelProto& model,
    const std::map<std::string, std::vector<DimSpec>>& overridden) {
  onnx::ModelProto m =
      overridden.empty() ? model : DeclareInputDims(model, overridden);
  try {
    InferLikePython(&m, true);
  } catch (const std::exception&) {
    return {};
  }
  StaticDimsMap out;
  const auto& g = m.graph();
  for (const auto* list : {&g.value_info(), &g.output()}) {
    for (const auto& vi : *list) {
      if (!(vi.type().has_tensor_type() && vi.type().tensor_type().has_shape()))
        continue;
      std::vector<std::optional<int64_t>> dims;
      for (const auto& d : vi.type().tensor_type().shape().dim()) {
        if (d.has_dim_value() && d.dim_value() > 0) {
          dims.emplace_back(d.dim_value());
        } else {
          dims.emplace_back(std::nullopt);
        }
      }
      out[vi.name()] = dims;
    }
  }
  return out;
}

// shape_cost._elem_types
std::unordered_map<std::string, int32_t> ElemTypes(
    const onnx::ModelProto& model) {
  onnx::ModelProto m = model;
  bool ok = true;
  try {
    InferLikePython(&m, false);
  } catch (const std::exception&) {
    ok = false;
  }
  const auto& g = ok ? m.graph() : model.graph();
  std::unordered_map<std::string, int32_t> types;
  for (const auto* list : {&g.input(), &g.value_info(), &g.output()}) {
    for (const auto& vi : *list) {
      if (vi.type().has_tensor_type() && vi.type().tensor_type().elem_type()) {
        types[vi.name()] = vi.type().tensor_type().elem_type();
      }
    }
  }
  for (const auto& t : model.graph().initializer()) {
    types[t.name()] = t.data_type();
  }
  return types;
}

// shape_cost._tighten
OptShape Tighten(const OptShape& shape,
                 const std::vector<std::optional<int64_t>>* stat) {
  if (!shape || stat == nullptr || stat->size() != shape->size()) return shape;
  Shape out;
  for (size_t k = 0; k < shape->size(); ++k) {
    const Dim& d = (*shape)[k];
    if (!(*stat)[k]) {
      out.push_back(d);
      continue;
    }
    auto j = sr::Intersect(d, sr::Exact(*(*stat)[k]));
    out.push_back(j ? *j : d);  // contradiction: keep the interval shape
  }
  return out;
}

bool HasSubgraph(const NodeProto& node) {
  for (const auto& a : node.attribute()) {
    if (a.has_g() || a.graphs_size() > 0) return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// Arena planning

std::optional<ArenaPlan> PlanArena(
    const onnx::ModelProto& model, const std::vector<TensorBound>& tensors,
    const std::unordered_map<std::string, size_t>& index,
    const std::set<std::string>& in_names,
    const std::set<std::string>& out_names, std::vector<std::string>* notes,
    bool complete) {
  if (!complete) {
    notes->push_back("arena not planned: control-flow subgraph");
    return std::nullopt;
  }
  for (const auto& t : tensors) {
    if (t.kind == "weight") continue;
    bool bad = !t.shape || !t.bytes.bounded();
    if (!bad) {
      for (const auto& d : *t.shape) bad |= !d.hi.has_value();
    }
    if (bad) {
      notes->push_back("arena not planned: a tensor has no finite upper bound");
      return std::nullopt;
    }
  }
  auto find = [&](const std::string& n) -> const TensorBound* {
    auto it = index.find(n);
    return it == index.end() ? nullptr : &tensors[it->second];
  };
  onnx::ModelProto m2 = model;
  auto* g2 = m2.mutable_graph();
  g2->clear_value_info();
  auto hi_dims = [&](const std::string& n) {
    std::vector<int64_t> v;
    for (const auto& d : *find(n)->shape) {
      if (d.hi) v.push_back(*d.hi);
    }
    if (v.empty()) v.push_back(1);  // a scalar planned as shape [1]
    return v;
  };
  auto set_type = [&](onnx::ValueInfoProto* vi, const std::string& n,
                      int32_t et) {
    auto* tt = vi->mutable_type()->mutable_tensor_type();
    tt->set_elem_type(et);
    tt->mutable_shape()->clear_dim();
    for (int64_t v : hi_dims(n))
      tt->mutable_shape()->add_dim()->set_dim_value(v);
  };
  for (auto& node : *g2->mutable_node()) {
    if (kBinaryInplace.count(node.op_type()) && StdDomain(node) &&
        node.output_size() > 0) {
      const TensorBound* out_t = find(node.output(0));
      bool risky = false;
      for (const auto& x : node.input()) {
        const TensorBound* xt = x.empty() ? nullptr : find(x);
        if (!xt || !out_t) continue;
        if (xt->bytes.hi == out_t->bytes.hi &&
            !SameStaticShape(xt->shape, out_t->shape)) {
          risky = true;
        }
      }
      if (risky) node.set_op_type(kNoInplacePrefix + node.op_type());
    }
  }
  const auto etypes = ElemTypes(model);
  for (auto& vi : *g2->mutable_input()) {
    const TensorBound* t = find(vi.name());
    auto et = etypes.find(vi.name());
    if (t && t->kind == "input" && et != etypes.end()) {
      set_type(&vi, vi.name(), et->second);
    }
  }
  for (auto& vi : *g2->mutable_output()) {
    auto et = etypes.find(vi.name());
    if (find(vi.name()) && et != etypes.end()) {
      set_type(&vi, vi.name(), et->second);
    }
  }
  std::set<std::string> produced = out_names;
  produced.insert(in_names.begin(), in_names.end());
  const int num_nodes = g2->node_size();
  for (int i = 0; i < num_nodes; ++i) {
    const NodeProto node = g2->node(i);
    for (const auto& o : node.output()) {
      auto et = etypes.find(o);
      if (!o.empty() && !produced.count(o) && find(o) && et != etypes.end()) {
        auto* vi = g2->add_value_info();
        set_type(vi, o, et->second);
        vi->set_name(o);
      }
    }
  }
  MemoryPlan plan;
  try {
    const GraphView view = GetGraphView(m2, false);
    plan = ComputeActivationMemoryPlan(view, true);
  } catch (const std::exception& e) {
    notes->push_back(std::string("arena not planned: planner failed (") +
                     e.what() + ")");
    return std::nullopt;
  }
  if (!plan.unplanned.empty()) {
    notes->push_back("arena not planned: planner left " +
                     std::to_string(plan.unplanned.size()) +
                     " tensor(s) unplanned");
    return std::nullopt;
  }
  auto [ok, why] = VerifyPlan(model, plan.offsets, plan.arena_bytes, tensors,
                              in_names, out_names);
  if (!ok) {
    notes->push_back("arena plan dropped: verification failed (" + why + ")");
    return std::nullopt;
  }
  ArenaPlan a;
  a.arena_bytes = plan.arena_bytes;
  a.naive_bytes = plan.naive_bytes;
  a.tensor_offsets = plan.offsets;
  a.verified = true;
  return a;
}

// ---------------------------------------------------------------------------
// index_facts

constexpr const char* kInRange = "in_range";
constexpr const char* kOutOfRange = "out_of_range";
constexpr const char* kUnknown = "unknown";

bool Known(const interval::Result& res, const std::string& name) {
  return res.Find(name) != nullptr || res.ranged.count(name) > 0;
}

std::optional<std::pair<double, double>> HullFact(const interval::Result& res,
                                                  const std::string& name) {
  if (!Known(res, name)) return std::nullopt;
  if (const Interval* iv = res.Find(name)) {
    if (!res.ranged.count(name) && iv->lo->size() == 0) {
      return std::make_pair(kInf, -kInf);
    }
  }
  return res.HullOf(name);
}

Shape ResShape(const interval::Result& res, const std::string& name) {
  auto r = res.ranged.find(name);
  if (r != res.ranged.end()) return r->second.shape;
  const Interval* iv = res.Find(name);
  if (!iv) throw std::out_of_range(name);
  return sr::FromInts(iv->lo->shape);
}

std::optional<std::vector<int64_t>> StaticInts(const interval::Result& res,
                                               const std::string& name) {
  const Interval* iv = res.Find(name);
  if (!iv) return std::nullopt;
  const Array& lo = *iv->lo;
  const Array& hi = *iv->hi;
  if (lo.shape != hi.shape) return std::nullopt;
  if (!lo.is_float() && !hi.is_float()) {
    if (lo.i != hi.i) return std::nullopt;
    return lo.i;
  }
  const auto a = lo.AsDouble(), b = hi.AsDouble();
  std::vector<int64_t> out;
  for (size_t k = 0; k < a.size(); ++k) {
    if (!(a[k] == b[k])) return std::nullopt;
    if (!std::isfinite(a[k]) || std::fmod(a[k], 1.0) != 0) return std::nullopt;
  }
  for (double v : a) out.push_back(static_cast<int64_t>(v));
  return out;
}

std::optional<int64_t> NormalizeAxis(int64_t axis, int64_t rank) {
  const int64_t a = axis < 0 ? axis + rank : axis;
  if (a >= 0 && a < rank) return a;
  return std::nullopt;
}

IndexFact MakeFact(const std::string& out, const std::string& op, int64_t axis,
                   const char* verdict,
                   std::optional<std::pair<double, double>> hull,
                   std::optional<Dim> size, std::string detail) {
  return IndexFact{
      out, op, axis, verdict, hull, std::move(size), std::move(detail)};
}

IndexFact Judge(const std::string& op, const std::string& out, int64_t axis,
                const Dim& dim, std::optional<std::pair<double, double>> hull,
                const std::string& what) {
  if (!hull) {
    return MakeFact(out, op, axis, kUnknown, std::nullopt, dim,
                    what + " has no interval");
  }
  const double lo = hull->first, hi = hull->second;
  if (lo > hi) {
    return MakeFact(out, op, axis, kInRange, std::nullopt, dim,
                    what + " is empty");
  }
  if (!(std::isfinite(lo) && std::isfinite(hi))) {
    return MakeFact(out, op, axis, kUnknown, hull, dim, what + " is unbounded");
  }
  const int64_t n_lo = dim.lo;
  const double nl = static_cast<double>(n_lo);
  if (lo >= -nl && hi <= nl - 1) {
    return MakeFact(out, op, axis, kInRange, hull, dim,
                    what + " in [" + FmtG(lo) + ", " + FmtG(hi) +
                        "] is valid for axis size >= " + std::to_string(n_lo));
  }
  if (dim.hi && *dim.hi == dim.lo) {
    const int64_t n = dim.lo;
    const double nd = static_cast<double>(n);
    if (lo > nd - 1 || hi < -nd) {
      return MakeFact(out, op, axis, kOutOfRange, hull, dim,
                      "every " + what + " lies outside [-" + std::to_string(n) +
                          ", " + std::to_string(n - 1) + "]");
    }
  }
  return MakeFact(out, op, axis, kUnknown, hull, dim,
                  what + " in [" + FmtG(lo) + ", " + FmtG(hi) +
                      "] is not inside [-" + std::to_string(n_lo) + ", " +
                      std::to_string(n_lo - 1) + "] for axis size " +
                      dim.str());
}

IndexFact GatherFact(const interval::Result& res, const NodeProto& node) {
  const std::string& out = node.output(0);
  const int64_t axis_attr = AttrInt(node, "axis", 0);
  const std::string& data = node.input(0);
  const std::string& idx = node.input(1);
  if (!Known(res, data)) {
    return MakeFact(out, node.op_type(), axis_attr, kUnknown, std::nullopt,
                    std::nullopt, "data has no interval");
  }
  const Shape shape = ResShape(res, data);
  const int64_t rank = static_cast<int64_t>(shape.size());
  const auto axis = NormalizeAxis(axis_attr, rank);
  if (!axis) {
    return MakeFact(out, node.op_type(), axis_attr, kUnknown, std::nullopt,
                    std::nullopt,
                    "axis " + std::to_string(axis_attr) +
                        " is out of range for rank " + std::to_string(rank));
  }
  return Judge(node.op_type(), out, *axis, shape[*axis], HullFact(res, idx),
               "index");
}

std::vector<IndexFact> SliceFacts(const interval::Result& res,
                                  const NodeProto& node) {
  const std::string& out = node.output(0);
  const std::string& data = node.input(0);
  const std::string starts = node.input_size() > 1 ? node.input(1) : "";
  const std::string axes_name =
      node.input_size() > 3 && !node.input(3).empty() ? node.input(3) : "";
  if (!(Known(res, data) && !starts.empty() && Known(res, starts))) {
    return {MakeFact(out, "Slice", -1, kUnknown, std::nullopt, std::nullopt,
                     "operands have no interval")};
  }
  const Interval* siv = res.Find(starts);
  if (siv == nullptr || res.ranged.count(starts)) {
    return {MakeFact(out, "Slice", -1, kUnknown, std::nullopt, std::nullopt,
                     "starts has a ranged shape")};
  }
  const Shape shape = ResShape(res, data);
  const int64_t rank = static_cast<int64_t>(shape.size());
  const auto s_lo = siv->lo->AsDouble();
  const auto s_hi = siv->hi->AsDouble();
  const size_t count = s_lo.size();
  std::vector<int64_t> axes;
  if (!axes_name.empty()) {
    auto a = StaticInts(res, axes_name);
    if (!a || a->size() != count) {
      return {MakeFact(out, "Slice", -1, kUnknown, std::nullopt, std::nullopt,
                       "axes is not a static list matching starts")};
    }
    axes = *a;
  } else {
    for (size_t k = 0; k < count; ++k) axes.push_back(static_cast<int64_t>(k));
  }
  std::vector<IndexFact> facts;
  const size_t n = std::min({axes.size(), s_lo.size(), s_hi.size()});
  for (size_t i = 0; i < n; ++i) {
    const int64_t ax = axes[i];
    const auto axis = NormalizeAxis(ax, rank);
    if (!axis) {
      facts.push_back(
          MakeFact(out, "Slice", ax, kUnknown, std::nullopt, std::nullopt,
                   "axis " + std::to_string(ax) + " is out of range for rank " +
                       std::to_string(rank)));
      continue;
    }
    facts.push_back(Judge("Slice", out, *axis, shape[*axis],
                          std::make_pair(s_lo[i], s_hi[i]),
                          "start[" + std::to_string(i) + "]"));
  }
  return facts;
}

// ---------------------------------------------------------------------------
// JSON

json::Value DimJson(const Dim& d) {
  return json::Value::Array(
      {json::Value::Int(d.lo), d.hi ? json::Value::Int(*d.hi) : json::Value(),
       d.sym ? json::Value::String(*d.sym) : json::Value()});
}

json::Value ShapeJson(const OptShape& s) {
  if (!s) return json::Value();
  std::vector<json::Value> v;
  for (const auto& d : *s) v.push_back(DimJson(d));
  return json::Value::Array(std::move(v));
}

json::Value BoundJson(const Bound& b) {
  return json::Value::Array(
      {json::Value::Int(b.lo), b.hi ? json::Value::Int(*b.hi) : json::Value()});
}

// A float for JSON; non-finite values as the strings Python's float() parses.
json::Value NumJson(double v) {
  if (std::isfinite(v)) return json::Value::Double(v);
  if (std::isnan(v)) return json::Value::String("nan");
  return json::Value::String(v > 0 ? "inf" : "-inf");
}

std::optional<int64_t> OptIntJson(const json::Value& v) {
  if (v.is_null()) return std::nullopt;
  return v.AsInt();
}

Dim DimFromJson(const json::Value& v) {
  const auto& a = v.AsArray("dim");
  if (a.empty() || a.size() > 3) Fail("a dim is [lo, hi, sym]");
  std::optional<std::string> sym;
  if (a.size() > 2 && !a[2].is_null()) sym = a[2].AsString();
  return Dim(a[0].AsInt(), a.size() > 1 ? OptIntJson(a[1]) : std::nullopt, sym);
}

OptShape ShapeFromJson(const json::Value& v) {
  if (v.is_null()) return std::nullopt;
  Shape s;
  for (const auto& d : v.AsArray("shape")) s.push_back(DimFromJson(d));
  return s;
}

// One input_shapes dim: an int, [lo, hi] or null.
DimSpec SpecFromJson(const json::Value& v) {
  DimSpec s;
  if (v.is_null()) {
    s.unbounded = true;
  } else if (v.is_number()) {
    s.lo = v.AsInt();
    s.hi = s.lo;
    s.exact = true;
  } else {
    const auto& a = v.AsArray("dim spec");
    if (a.size() != 2) Fail("a dim range is [lo, hi]");
    s.lo = a[0].AsInt();
    s.hi = OptIntJson(a[1]);
  }
  return s;
}

std::map<std::string, std::vector<DimSpec>> InputShapesFromJson(
    const std::string& text) {
  std::map<std::string, std::vector<DimSpec>> out;
  if (text.empty()) return out;
  const json::Value v = json::Parse(text);
  for (const auto& [k, dims] : v.AsObject("input_shapes")) {
    std::vector<DimSpec> specs;
    for (const auto& d : dims.AsArray("input_shapes entry")) {
      specs.push_back(SpecFromJson(d));
    }
    out[k] = specs;
  }
  return out;
}

std::map<std::string, DimRange> DimRangesFromJson(const std::string& text) {
  std::map<std::string, DimRange> out;
  if (text.empty()) return out;
  const json::Value v = json::Parse(text);
  for (const auto& [k, r] : v.AsObject("dim_ranges")) {
    DimRange d;
    if (r.is_number()) {
      d.lo = r.AsInt();
      d.hi = d.lo;
      d.exact = true;
    } else {
      const auto& a = r.AsArray("dim range");
      if (a.size() != 2) Fail("a dim range is [lo, hi]");
      d.lo = a[0].AsInt();
      d.hi = OptIntJson(a[1]);
    }
    out[k] = d;
  }
  return out;
}

double BoundNumber(const json::Value& v) {
  if (v.is_string()) {
    const std::string& s = v.AsString();
    if (s == "inf" || s == "Infinity") return kInf;
    if (s == "-inf" || s == "-Infinity") return -kInf;
    if (s == "nan" || s == "NaN") return std::nan("");
    Fail("bad range number " + s);
  }
  return v.AsDouble();
}

void FlattenBound(const json::Value& v, const std::vector<int64_t>& shape,
                  size_t depth, std::vector<double>* vals) {
  if (!v.is_array()) {
    if (depth != shape.size()) Fail("ragged range bound");
    vals->push_back(BoundNumber(v));
    return;
  }
  const auto& a = v.AsArray();
  if (depth >= shape.size() || shape[depth] != static_cast<int64_t>(a.size())) {
    Fail("ragged range bound");
  }
  for (const auto& x : a) FlattenBound(x, shape, depth + 1, vals);
}

// np.asarray(bound, float64) of a number or nested list.
Array BoundFromJson(const json::Value* v, double def) {
  if (v == nullptr || v->is_null()) return Array::Double({}, {def});
  std::vector<int64_t> shape;
  for (const json::Value* cur = v; cur->is_array();) {
    const auto& a = cur->AsArray();
    shape.push_back(static_cast<int64_t>(a.size()));
    if (a.empty()) break;
    cur = &a[0];
  }
  std::vector<double> vals;
  FlattenBound(*v, shape, 0, &vals);
  return Array::Double(shape, std::move(vals));
}

// {name: {"min": bound, "max": bound}} -- the onnxsim.range.* encoding.
std::map<std::string, std::pair<Array, Array>> RangesFromJson(
    const std::string& text) {
  std::map<std::string, std::pair<Array, Array>> out;
  if (text.empty()) return out;
  const json::Value v = json::Parse(text);
  for (const auto& [k, r] : v.AsObject("input_ranges")) {
    const auto& o = r.AsObject("input range");
    auto mn = o.find("min");
    auto mx = o.find("max");
    out.emplace(
        k, std::make_pair(
               BoundFromJson(mn == o.end() ? nullptr : &mn->second, -kInf),
               BoundFromJson(mx == o.end() ? nullptr : &mx->second, kInf)));
  }
  return out;
}

json::Value TensorJson(const TensorBound& t) {
  std::map<std::string, json::Value> o;
  o["name"] = json::Value::String(t.name);
  o["kind"] = json::Value::String(t.kind);
  o["shape"] = ShapeJson(t.shape);
  o["bits"] = t.bits_per_element ? json::Value::Int(*t.bits_per_element)
                                 : json::Value();
  o["numel"] = BoundJson(t.numel);
  o["bytes"] = BoundJson(t.bytes);
  o["note"] = json::Value::String(t.note);
  return json::Value::Object(std::move(o));
}

json::Value BoundsJson(const CostBounds& cb) {
  std::map<std::string, json::Value> o;
  std::vector<json::Value> tensors, nodes, unbounded, notes;
  for (const auto& t : cb.tensors) tensors.push_back(TensorJson(t));
  for (const auto& n : cb.nodes) {
    nodes.push_back(json::Value::Object(
        {{"name", json::Value::String(n.name)},
         {"op_type", json::Value::String(n.op_type)},
         {"macs", n.macs ? BoundJson(*n.macs) : json::Value()},
         {"mem_access", BoundJson(n.mem_access)}}));
  }
  for (const auto& n : cb.unbounded_tensors) {
    unbounded.push_back(json::Value::String(n));
  }
  for (const auto& n : cb.notes) notes.push_back(json::Value::String(n));
  o["tensors"] = json::Value::Array(std::move(tensors));
  o["nodes"] = json::Value::Array(std::move(nodes));
  o["weight_bytes"] = json::Value::Int(cb.weight_bytes);
  o["peak_live_bytes"] = BoundJson(cb.peak_live_bytes);
  o["peak_activation_bytes"] = BoundJson(cb.peak_activation_bytes);
  o["macs"] = BoundJson(cb.macs);
  o["mem_access_bytes"] = BoundJson(cb.mem_access_bytes);
  if (cb.arena) {
    std::vector<json::Value> offs;
    for (const auto& [k, v] : cb.arena->tensor_offsets) {
      offs.push_back(
          json::Value::Array({json::Value::String(k), json::Value::Int(v.first),
                              json::Value::Int(v.second)}));
    }
    o["arena"] = json::Value::Object(
        {{"arena_bytes", json::Value::Int(cb.arena->arena_bytes)},
         {"naive_bytes", json::Value::Int(cb.arena->naive_bytes)},
         {"tensor_offsets", json::Value::Array(std::move(offs))},
         {"verified", json::Value::Bool(cb.arena->verified)}});
  } else {
    o["arena"] = json::Value();
  }
  o["unbounded_tensors"] = json::Value::Array(std::move(unbounded));
  o["notes"] = json::Value::Array(std::move(notes));
  o["complete"] = json::Value::Bool(cb.complete);
  return json::Value::Object(std::move(o));
}

json::Value FactJson(const IndexFact& f) {
  json::Value hull;
  if (f.index_hull) {
    hull = json::Value::Array(
        {NumJson(f.index_hull->first), NumJson(f.index_hull->second)});
  }
  return json::Value::Object(
      {{"node", json::Value::String(f.node)},
       {"op_type", json::Value::String(f.op_type)},
       {"axis", json::Value::Int(f.axis)},
       {"verdict", json::Value::String(f.verdict)},
       {"index_hull", hull},
       {"size", f.size ? DimJson(*f.size) : json::Value()},
       {"detail", json::Value::String(f.detail)}});
}

}  // namespace

// ===========================================================================
// Public API

std::vector<std::optional<sr::Shape>> ShapeFallback(
    const NodeProto& node, const std::vector<std::optional<sr::Shape>>& ins,
    const IvMap& iv) {
  if (!StdDomain(node)) return Nones(node);
  const auto& rules = Rules();
  auto it = rules.find(node.op_type());
  if (it == rules.end()) return Nones(node);
  Outs out = it->second(node, ins, iv);
  while (out.size() < static_cast<size_t>(node.output_size())) {
    out.emplace_back(std::nullopt);
  }
  return out;
}

std::optional<Bound> NodeMacs(const NodeProto& node, const ShapeOf& shape_of) {
  return NodeMacsImpl(node, shape_of);
}

bool AliasAllowed(const NodeProto& node, const std::string& x,
                  const std::string& o, const ShapeOf& shape_of) {
  const std::string& t = node.op_type();
  if (!StdDomain(node)) return false;
  const std::string first = node.input_size() > 0 ? node.input(0) : "";
  if (kUnaryInplace.count(t) || kViewOps.count(t)) {
    return x == first &&
           o == (node.output_size() > 0 ? node.output(0) : std::string());
  }
  if (kBinaryInplace.count(t)) return SameStaticShape(shape_of(x), shape_of(o));
  return false;
}

std::pair<bool, std::string> VerifyPlan(
    const onnx::ModelProto& model,
    const std::map<std::string, std::pair<int64_t, int64_t>>& offsets,
    int64_t arena_bytes, const std::vector<TensorBound>& tensors,
    const std::set<std::string>& in_names,
    const std::set<std::string>& out_names) {
  const auto& g = model.graph();
  std::unordered_set<std::string> inits;
  for (const auto& t : g.initializer()) inits.insert(t.name());
  std::unordered_map<std::string, int64_t> first, last;
  for (const auto& n : in_names) first[n] = -1;
  for (int i = 0; i < g.node_size(); ++i) {
    const auto& node = g.node(i);
    for (const auto& o : node.output()) {
      if (!o.empty() && !inits.count(o)) first.emplace(o, i);
    }
    for (const auto& x : node.input()) {
      if (!x.empty()) last[x] = i;
    }
  }
  const int64_t end = g.node_size();
  for (const auto& o : out_names) last[o] = end;
  std::unordered_map<std::string, const TensorBound*> by_name;
  for (const auto& t : tensors)
    by_name[t.name] = &t;  // the dict keeps the last
  std::vector<std::string> names;
  {
    std::unordered_set<std::string> seen;
    for (const auto& t : tensors) {
      if (seen.insert(t.name).second && by_name[t.name]->kind != "weight") {
        names.push_back(t.name);
      }
    }
  }
  auto shape_of = [&](const std::string& n) -> OptShape {
    auto it = by_name.find(n);
    return it == by_name.end() ? std::nullopt : it->second->shape;
  };
  std::unordered_map<std::string, std::pair<int64_t, int64_t>> spans;
  for (const auto& n : names) {
    auto it = offsets.find(n);
    if (it == offsets.end())
      return {false, "tensor " + PyRepr(n) + " has no slot"};
    const auto [off, size] = it->second;
    const auto need = by_name[n]->bytes.hi;
    if (!need || size < *need) {
      return {false, "slot of " + PyRepr(n) + " (" + std::to_string(size) +
                         ") is smaller than its upper bound (" +
                         (need ? std::to_string(*need) : "None") + ")"};
    }
    if (off < 0 || SatAdd(off, size) > arena_bytes) {
      return {false, "slot of " + PyRepr(n) + " leaves the arena"};
    }
    auto f = first.find(n);
    auto l = last.find(n);
    spans[n] = {f == first.end() ? 0 : f->second,
                l == last.end() ? end : l->second};
  }
  std::set<std::pair<std::string, std::string>> inplace;
  for (int i = 0; i < g.node_size(); ++i) {
    const auto& node = g.node(i);
    for (const auto& x : node.input()) {
      auto l = last.find(x);
      if (x.empty() || l == last.end() || l->second != i || !spans.count(x)) {
        continue;
      }
      for (const auto& o : node.output()) {
        if (!o.empty() && spans.count(o) &&
            AliasAllowed(node, x, o, shape_of)) {
          inplace.emplace(x, o);
        }
      }
    }
  }
  std::vector<std::string> order = names;
  std::stable_sort(order.begin(), order.end(),
                   [&](const std::string& a, const std::string& b) {
                     return spans[a].first < spans[b].first;
                   });
  for (size_t ai = 0; ai < order.size(); ++ai) {
    const std::string& a = order[ai];
    const auto sa = spans[a];
    for (size_t bi = ai + 1; bi < order.size(); ++bi) {
      const std::string& b = order[bi];
      const auto sb = spans[b];
      if (sb.first > sa.second) break;
      if (sa.first <= sb.second && sb.first <= sa.second) {
        const auto [oa, za] = offsets.at(a);
        const auto [ob, zb] = offsets.at(b);
        if (oa < SatAdd(ob, zb) && ob < SatAdd(oa, za)) {
          if (oa == ob && (inplace.count({a, b}) || inplace.count({b, a}))) {
            continue;
          }
          return {false, PyRepr(a) + " and " + PyRepr(b) +
                             " are live together and overlap"};
        }
      }
    }
  }
  return {true, ""};
}

CostBounds Bounds(const onnx::ModelProto& model, const BoundsOptions& opts) {
  CostBounds cb;
  std::vector<std::string>& notes = cb.notes;
  const auto& g = model.graph();
  std::unordered_map<std::string, const TensorProto*> inits;
  std::vector<std::string> init_order;
  for (const auto& t : g.initializer()) {
    if (!inits.count(t.name())) init_order.push_back(t.name());
    inits[t.name()] = &t;
  }

  // _input_specs
  std::unordered_map<std::string, std::vector<DimSpec>> specs;
  {
    std::set<std::string> unconstrained;
    for (const auto& vi : g.input()) {
      if (inits.count(vi.name())) continue;
      auto ov = opts.input_shapes.find(vi.name());
      if (ov != opts.input_shapes.end()) {
        specs[vi.name()] = ov->second;
        continue;
      }
      if (!(vi.type().has_tensor_type() &&
            vi.type().tensor_type().has_shape())) {
        notes.push_back("input " + PyRepr(vi.name()) +
                        " has no declared shape: its tensors are unbounded");
        continue;
      }
      std::vector<DimSpec> dims;
      int i = 0;
      for (const auto& d : vi.type().tensor_type().shape().dim()) {
        DimSpec s;
        auto r = opts.dim_ranges.find(d.dim_param());
        if (d.has_dim_value() && d.dim_value() > 0) {
          s.lo = d.dim_value();
          s.hi = s.lo;
          s.exact = true;
        } else if (!d.dim_param().empty() && r != opts.dim_ranges.end()) {
          s.lo = r->second.lo;
          s.hi = r->second.hi;
          s.exact = r->second.exact;
        } else {
          s.unbounded = true;
          unconstrained.insert(!d.dim_param().empty()
                                   ? d.dim_param()
                                   : vi.name() + "[" + std::to_string(i) + "]");
        }
        dims.push_back(s);
        ++i;
      }
      specs[vi.name()] = dims;
    }
    if (!unconstrained.empty()) {
      std::string joined;
      for (const auto& u : unconstrained) {
        if (!joined.empty()) joined += ", ";
        joined += u;
      }
      notes.push_back("dimension(s) without a range, treated as unbounded: " +
                      joined);
    }
  }

  // value ranges: unbounded unless given
  interval::Options io;
  for (const auto& vi : g.input()) {
    if (!inits.count(vi.name())) {
      io.input_ranges[vi.name()] = {Array::Double({}, {-kInf}),
                                    Array::Double({}, {kInf})};
    }
  }
  for (const auto& [k, v] : opts.input_ranges) io.input_ranges[k] = v;
  io.input_shapes = specs;
  io.shape_fallback = ShapeFallback;
  const interval::Result res = interval::Propagate(model, io);
  const StaticDimsMap stat = OnnxStaticDims(model, opts.input_shapes);
  const auto etypes = ElemTypes(model);

  for (const auto& node : g.node()) {
    if (HasSubgraph(node)) {
      cb.complete = false;
      notes.push_back(node.op_type() + " " + node.name() +
                      " has a control-flow subgraph: it is not analysed, so "
                      "totals are unbounded");
    }
  }
  std::unordered_map<std::string, std::string> producer;
  for (const auto& node : g.node()) {
    for (const auto& o : node.output()) {
      if (!o.empty()) producer[o] = node.op_type();
    }
  }
  auto shape_of = [&](const std::string& name) -> OptShape {
    auto st = stat.find(name);
    const auto* sdims = st == stat.end() ? nullptr : &st->second;
    auto it = inits.find(name);
    if (it != inits.end()) {
      return Tighten(sr::FromInts(std::vector<int64_t>(
                         it->second->dims().begin(), it->second->dims().end())),
                     sdims);
    }
    OptShape s;
    auto r = res.ranged.find(name);
    if (r != res.ranged.end()) {
      s = r->second.shape;
    } else if (const Interval* iv = res.Find(name)) {
      s = sr::FromInts(iv->lo->shape);
    }
    return Tighten(s, sdims);
  };

  std::set<std::string> out_names, in_names;
  std::vector<std::string> out_order, in_order;
  for (const auto& o : g.output()) {
    if (out_names.insert(o.name()).second) out_order.push_back(o.name());
  }
  for (const auto& i : g.input()) {
    if (!inits.count(i.name()) && in_names.insert(i.name()).second) {
      in_order.push_back(i.name());
    }
  }
  std::unordered_map<std::string, size_t> index;
  auto add = [&](const std::string& name, const char* kind) {
    if (name.empty() || index.count(name)) return;
    TensorBound t;
    t.name = name;
    t.kind = kind;
    t.shape = shape_of(name);
    auto et = etypes.find(name);
    if (et != etypes.end()) t.bits_per_element = Bits(et->second);
    t.numel = NumelBound(t.shape);
    t.bytes = BytesOf(t.numel, t.bits_per_element);
    if (!t.shape) {
      t.note = "shape unknown";
      auto p = producer.find(name);
      if (p != producer.end()) t.note += " (output of " + p->second + ")";
    } else if (et == etypes.end()) {
      t.note = "element type unknown";
    } else if (!t.bits_per_element) {
      t.note = "element type has no fixed width";
    }
    index[name] = cb.tensors.size();
    if (!t.bytes.bounded()) cb.unbounded_tensors.push_back(name);
    cb.tensors.push_back(std::move(t));
  };
  for (const auto& n : init_order) add(n, "weight");
  for (const auto& n : in_order) add(n, "input");
  for (const auto& node : g.node()) {
    for (const auto& o : node.output()) {
      if (!o.empty()) add(o, out_names.count(o) ? "output" : "activation");
    }
  }
  for (const auto& n : out_order) add(n, "output");
  if (!cb.unbounded_tensors.empty()) {
    std::vector<std::string> reasons;
    std::map<std::string, std::vector<std::string>> by_reason;
    for (const auto& n : cb.unbounded_tensors) {
      const auto& t = cb.tensors[index[n]];
      const std::string why = t.note.empty() ? "unbounded dimension" : t.note;
      if (!by_reason.count(why)) reasons.push_back(why);
      by_reason[why].push_back(n);
    }
    for (const auto& why : reasons) {
      const auto& names = by_reason[why];
      std::string shown;
      for (size_t k = 0; k < names.size() && k < 6; ++k) {
        if (k) shown += ", ";
        shown += PyRepr(names[k]);
      }
      const std::string more =
          names.size() > 6
              ? " and " + std::to_string(names.size() - 6) + " more"
              : "";
      notes.push_back(std::to_string(names.size()) + " tensor(s) unbounded (" +
                      why + "): " + shown + more);
    }
  }

  int64_t weight_bytes = 0;
  for (const auto& n : init_order) {
    weight_bytes = SatAdd(weight_bytes, cb.tensors[index[n]].bytes.lo);
  }
  cb.weight_bytes = weight_bytes;

  // liveness peak, model_info convention
  std::unordered_map<std::string, int64_t> last_use;
  for (int i = 0; i < g.node_size(); ++i) {
    for (const auto& x : g.node(i).input()) {
      if (!x.empty()) last_use[x] = i;
    }
  }
  const int64_t end = g.node_size();
  for (const auto& o : out_names) last_use[o] = end;
  // Python sums float64 (exact below 2**53); an unbounded size makes it inf.
  auto peak = [&](bool hi) -> std::optional<int64_t> {
    auto pv = [&](const std::string& n) -> double {
      const Bound& b = cb.tensors[index.at(n)].bytes;
      if (!hi) return static_cast<double>(b.lo);
      return b.hi ? static_cast<double>(*b.hi) : kInf;
    };
    std::vector<std::string> live(in_order.begin(), in_order.end());
    std::unordered_set<std::string> live_set(live.begin(), live.end());
    double best = 0;
    for (const auto& n : live) best += pv(n);
    for (int i = 0; i < g.node_size(); ++i) {
      for (const auto& o : g.node(i).output()) {
        if (!o.empty() && !inits.count(o) && live_set.insert(o).second) {
          live.push_back(o);
        }
      }
      double cur = 0;
      for (const auto& n : live) cur += pv(n);
      best = std::max(best, cur);
      std::vector<std::string> keep;
      for (const auto& n : live) {
        auto l = last_use.find(n);
        if (l != last_use.end() && l->second == i) {
          live_set.erase(n);
        } else {
          keep.push_back(n);
        }
      }
      live.swap(keep);
    }
    if (std::isinf(best)) return std::nullopt;
    if (best >= 9.2233720368547758e18) return std::nullopt;
    return static_cast<int64_t>(best);
  };
  const int64_t peak_lo = peak(false).value_or(0);
  const std::optional<int64_t> peak_hi =
      cb.complete ? peak(true) : std::nullopt;
  cb.peak_activation_bytes = Bound{peak_lo, peak_hi};
  cb.peak_live_bytes =
      Bound{SatAdd(peak_lo, weight_bytes), AddHi(peak_hi, weight_bytes)};

  // MACs and bytes moved
  Bound macs = kZero, mem = kZero;
  for (const auto& node : g.node()) {
    const auto m = NodeMacsImpl(node, shape_of);
    Bound access = kZero;
    auto touch = [&](const std::string& x) {
      if (x.empty()) return;
      auto it = index.find(x);
      access = Add(access, it != index.end() ? cb.tensors[it->second].bytes
                                             : kUnbounded);
    };
    for (const auto& x : node.input()) touch(x);
    for (const auto& x : node.output()) touch(x);
    const std::string label =
        !node.name().empty()
            ? node.name()
            : (node.output_size() > 0 ? node.output(0) : std::string());
    cb.nodes.push_back(NodeCost{label, node.op_type(), m, access});
    mem = Add(mem, access);
    if (m) macs = Add(macs, *m);
  }
  if (!cb.complete) {
    macs.hi.reset();
    mem.hi.reset();
  }
  cb.macs = macs;
  cb.mem_access_bytes = mem;

  if (opts.plan_arena) {
    cb.arena = PlanArena(model, cb.tensors, index, in_names, out_names, &notes,
                         cb.complete);
  }
  return cb;
}

std::vector<IndexFact> IndexFacts(
    const onnx::ModelProto& model,
    const std::unordered_map<std::string, std::pair<Array, Array>>&
        input_ranges) {
  interval::Options io;
  io.input_ranges = input_ranges;
  const interval::Result res = interval::Propagate(model, io);
  std::vector<IndexFact> facts;
  for (const auto& node : model.graph().node()) {
    if (node.op_type() == "Gather" || node.op_type() == "GatherElements") {
      facts.push_back(GatherFact(res, node));
    } else if (node.op_type() == "Slice") {
      for (auto& f : SliceFacts(res, node)) facts.push_back(std::move(f));
    }
  }
  return facts;
}

}  // namespace shape_cost

// ===========================================================================
// Registration

namespace {

using shape_cost::TensorBound;

PassResult InfoOnly(json::Value info) {
  PassResult r;
  r.info = std::move(info);
  return r;
}

PassResult RunBounds(const PassArgs& a) {
  shape_cost::BoundsOptions o;
  o.dim_ranges = shape_cost::DimRangesFromJson(a.GetString("dim_ranges"));
  o.input_shapes = shape_cost::InputShapesFromJson(a.GetString("input_shapes"));
  o.input_ranges = shape_cost::RangesFromJson(a.GetString("input_ranges"));
  o.plan_arena = a.GetBool("plan_arena");
  return InfoOnly(shape_cost::BoundsJson(shape_cost::Bounds(a.model(0), o)));
}

PassResult RunNode(const PassArgs& a) {
  const auto& m = a.model(0);
  if (m.graph().node_size() != 1) {
    throw std::invalid_argument(
        "shape_cost_node: the graph must hold one node");
  }
  const auto& node = m.graph().node(0);
  std::unordered_map<std::string, std::optional<sr::Shape>> shapes;
  const std::string st = a.GetString("shapes");
  if (!st.empty()) {
    const json::Value parsed = json::Parse(st);
    for (const auto& [k, v] : parsed.AsObject("shapes")) {
      shapes[k] = shape_cost::ShapeFromJson(v);
    }
  }
  auto shape_of = [&](const std::string& n) -> std::optional<sr::Shape> {
    auto it = shapes.find(n);
    return it == shapes.end() ? std::nullopt : it->second;
  };
  std::unordered_map<std::string, interval::Interval> iv;
  for (const auto& t : m.graph().initializer()) {
    iv[t.name()] = interval::Interval::Point(interval::ArrayFromTensor(t));
  }
  std::vector<std::optional<sr::Shape>> ins;
  for (const auto& x : node.input()) {
    ins.push_back(x.empty() ? std::nullopt : shape_of(x));
  }
  std::map<std::string, json::Value> info;
  try {
    std::vector<json::Value> outs;
    for (const auto& s : shape_cost::ShapeFallback(node, ins, iv)) {
      outs.push_back(shape_cost::ShapeJson(s));
    }
    info["outputs"] = json::Value::Array(std::move(outs));
    info["error"] = json::Value();
  } catch (const std::exception& e) {
    info["outputs"] = json::Value();
    info["error"] = json::Value::String(e.what());
  }
  const auto macs = shape_cost::NodeMacs(node, shape_of);
  info["macs"] = macs ? shape_cost::BoundJson(*macs) : json::Value();
  std::vector<json::Value> alias;
  const std::string ap = a.GetString("alias_pairs");
  if (!ap.empty()) {
    const json::Value parsed = json::Parse(ap);
    for (const auto& p : parsed.AsArray("alias_pairs")) {
      const auto& xo = p.AsArray("alias pair");
      if (xo.size() != 2) throw std::invalid_argument("alias pair is [x, o]");
      alias.push_back(json::Value::Bool(shape_cost::AliasAllowed(
          node, xo[0].AsString(), xo[1].AsString(), shape_of)));
    }
  }
  info["alias"] = json::Value::Array(std::move(alias));
  return InfoOnly(json::Value::Object(std::move(info)));
}

PassResult RunVerify(const PassArgs& a) {
  std::map<std::string, std::pair<int64_t, int64_t>> offsets;
  const json::Value offsets_json = json::Parse(a.GetString("offsets"));
  for (const auto& [k, v] : offsets_json.AsObject("offsets")) {
    const auto& p = v.AsArray("offset");
    if (p.size() != 2) throw std::invalid_argument("an offset is [off, size]");
    offsets[k] = {p[0].AsInt(), p[1].AsInt()};
  }
  std::vector<TensorBound> tensors;
  const json::Value tensors_json = json::Parse(a.GetString("tensors"));
  for (const auto& v : tensors_json.AsArray("tensors")) {
    const auto& o = v.AsObject("tensor");
    TensorBound t;
    t.name = o.at("name").AsString();
    t.kind = o.at("kind").AsString();
    auto sh = o.find("shape");
    if (sh != o.end()) t.shape = shape_cost::ShapeFromJson(sh->second);
    auto bh = o.find("bytes_hi");
    if (bh != o.end() && !bh->second.is_null()) t.bytes.hi = bh->second.AsInt();
    tensors.push_back(std::move(t));
  }
  const auto ins = a.GetStringList("inputs");
  const auto outs = a.GetStringList("outputs");
  auto [ok, why] = shape_cost::VerifyPlan(
      a.model(0), offsets, a.GetInt("arena_bytes"), tensors,
      std::set<std::string>(ins.begin(), ins.end()),
      std::set<std::string>(outs.begin(), outs.end()));
  return InfoOnly(json::Value::Object(
      {{"ok", json::Value::Bool(ok)}, {"why", json::Value::String(why)}}));
}

PassResult RunIndexFacts(const PassArgs& a) {
  std::unordered_map<std::string, std::pair<interval::Array, interval::Array>>
      ranges;
  for (auto& [k, v] : shape_cost::RangesFromJson(a.GetString("input_ranges"))) {
    ranges.emplace(k, v);
  }
  std::vector<json::Value> facts;
  for (const auto& f : shape_cost::IndexFacts(a.model(0), ranges)) {
    facts.push_back(shape_cost::FactJson(f));
  }
  return InfoOnly(
      json::Value::Object({{"facts", json::Value::Array(std::move(facts))}}));
}

}  // namespace

void RegisterShapeCostPasses() {
  const std::string kRanges =
      "JSON object {input: {\"min\": bound, \"max\": bound}} in the "
      "onnxsim.range.* annotation encoding (a bound is a number or nested "
      "list; \"inf\"/\"-inf\"/\"nan\" strings for non-finite values)";
  {
    PassInfo p;
    p.name = "shape_cost_bounds";
    p.category = "analysis";
    p.returns_model = false;
    p.description =
        "Certified memory and compute bounds for every shape allowed by the "
        "dim ranges: per-tensor element/byte ranges, liveness peak, MACs, "
        "bytes moved and a static arena plan at the upper bounds verified "
        "against liveness. info: {tensors: [{name, kind, shape: [[lo, hi, "
        "sym]...] | null, bits, numel: [lo, hi], bytes: [lo, hi], note}], "
        "nodes: [{name, op_type, macs: [lo, hi] | null, mem_access}], "
        "weight_bytes, peak_live_bytes, peak_activation_bytes, macs, "
        "mem_access_bytes, arena: {arena_bytes, naive_bytes, tensor_offsets: "
        "[[name, off, size]...], verified} | null, unbounded_tensors, notes, "
        "complete} (hi null = unbounded). Port of onnxsim/shape_cost.py "
        "bounds.";
    p.options = {
        OptString("dim_ranges", "",
                  "JSON object {dim_param: n | [lo, hi | null]}"),
        OptString("input_shapes", "",
                  "JSON object {input: [n | [lo, hi | null] | null, ...]} "
                  "overriding the declared dims"),
        OptString("input_ranges", "",
                  kRanges + "; other inputs are unbounded (-inf, inf)"),
        OptBool("plan_arena", true,
                "also compute and verify the static arena plan"),
    };
    p.run = RunBounds;
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "shape_cost_node";
    p.category = "analysis";
    p.returns_model = false;
    p.description =
        "shape_cost's per-node rules for the single node of the model's "
        "graph (constant operands as initializers): the interval shape rule "
        "(shape_fallback), the MAC count (_node_macs) and in-place aliasing "
        "decisions (_alias_allowed), given tensor shapes. info: {outputs: "
        "[shape | null] | null, error: string | null, macs: [lo, hi] | null, "
        "alias: [bool...]}. Port of onnxsim/shape_cost.py.";
    p.options = {
        OptString("shapes", "",
                  "JSON object {tensor: [[lo, hi, sym]...] | null}"),
        OptString("alias_pairs", "", "JSON list [[input, output], ...]"),
    };
    p.run = RunNode;
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "shape_cost_verify_arena";
    p.category = "analysis";
    p.returns_model = false;
    p.description =
        "Check a static arena plan against the model's liveness, "
        "independently of the planner: every activation's slot holds its "
        "upper-bound size inside the arena and tensors live together do not "
        "overlap (except valid in-place pairs). info: {ok, why}. Port of "
        "onnxsim/shape_cost.py _verify_plan.";
    p.options = {
        OptString("offsets", "{}", "JSON object {tensor: [offset, size]}"),
        OptInt("arena_bytes", 0),
        OptString("tensors", "[]",
                  "JSON list [{name, kind, shape, bytes_hi}] (dict order)"),
        Opt("inputs", PassOptionType::kStringList, "[]", "graph input names"),
        Opt("outputs", PassOptionType::kStringList, "[]", "graph output names"),
    };
    p.run = RunVerify;
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "index_facts";
    p.category = "analysis";
    p.returns_model = false;
    p.description =
        "Index-in-range facts for Gather, GatherElements and Slice starts, "
        "proved over the input box by interval propagation. info: {facts: "
        "[{node, op_type, axis, verdict (in_range | out_of_range | unknown), "
        "index_hull: [lo, hi] | null, size: [lo, hi, sym] | null, detail}]}. "
        "Port of onnxsim/index_facts.py.";
    p.options = {
        OptString("input_ranges", "",
                  kRanges + ", merged over the model's own annotations"),
    };
    p.run = RunIndexFacts;
    RegisterPass(std::move(p));
  }
}

}  // namespace onnxsim
