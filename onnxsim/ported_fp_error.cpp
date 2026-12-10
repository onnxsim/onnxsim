// SPDX-License-Identifier: Apache-2.0
//
// See ported_fp_error.h. Port of the forward analysis of onnxsim/fp_error.py.
//
// Every rule below mirrors the numpy expression of the Python rule in the
// same operation order (numpy evaluates `a * b + c` left to right, a Python
// scalar times a scalar first when written first), so the float64 results
// are identical. Floating-point contraction is disabled for that reason (an
// FMA rounds differently from numpy's separate multiply and add).

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include "ported_fp_error.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "json_lite.h"
#include "pass_registry.h"

namespace onnxsim {
namespace fp_error {

namespace {

using interval::Array;
using interval::Interval;
using onnx::NodeProto;
using onnx::TensorProto;

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// `ranges="auto"` / the tight pass limits live with the Python (they gate
// the zonotope parts, which are still Python).

// Ops whose float result is the real result of the computed inputs (no
// rounding of their own); fp_error._EXACT_OPS.
const std::unordered_set<std::string>& ExactOps() {
  static const auto* s = new std::unordered_set<std::string>{
      "Neg",           "Identity",     "Relu",
      "Abs",           "Clip",         "Max",
      "Min",           "Constant",     "ConstantOfShape",
      "Reshape",       "Flatten",      "Transpose",
      "Squeeze",       "Unsqueeze",    "Slice",
      "Gather",        "Expand",       "Tile",
      "DepthToSpace",  "SpaceToDepth", "MaxPool",
      "GlobalMaxPool", "ReduceMax",    "ReduceMin",
      "Split",         "Dropout",      "Pad",
      "Concat",        "Cast"};
  return *s;
}

// No sound roundoff rule for a node: its error is reported inf with this
// message (fp_error._NoRule).
struct NoRule : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// A missing LibmModel entry (the Python raises KeyError).
struct KeyError : std::out_of_range {
  using std::out_of_range::out_of_range;
};

// The Python exception type name a C++ failure corresponds to, for the
// "internal limitation (...)" note.
std::string PyTypeName(const std::exception& e) {
  if (dynamic_cast<const KeyError*>(&e)) return "KeyError";
  if (dynamic_cast<const std::invalid_argument*>(&e)) return "ValueError";
  if (dynamic_cast<const std::out_of_range*>(&e)) return "IndexError";
  return "RuntimeError";
}

// numpy's float kinds as fp_error._is_float sees them (bfloat16 / float8
// arrays have dtype kind 'V' in numpy, not 'f').
bool IsFloatPy(int32_t dtype) {
  return dtype == TensorProto::FLOAT || dtype == TensorProto::DOUBLE ||
         dtype == TensorProto::FLOAT16;
}

int StoredBits(int32_t dtype) {
  switch (dtype) {
    case TensorProto::FLOAT16:
      return 11;
    case TensorProto::FLOAT:
      return 24;
    case TensorProto::DOUBLE:
      return 53;
    default:
      return 99;
  }
}

int64_t Prod(const std::vector<int64_t>& s, size_t from = 0) {
  int64_t p = 1;
  for (size_t k = from; k < s.size(); ++k) p *= s[k];
  return p;
}

std::string ShapeStr(const std::vector<int64_t>& s) {
  std::string out = "(";
  for (size_t k = 0; k < s.size(); ++k) {
    if (k) out += ", ";
    out += std::to_string(s[k]);
  }
  return out + ")";
}

// ---------------------------------------------------------------------------
// float64 ndarray arithmetic with numpy broadcasting

Tensor Full(std::vector<int64_t> shape, double v) {
  Tensor t;
  t.v.assign(static_cast<size_t>(Prod(shape)), v);
  t.shape = std::move(shape);
  return t;
}

Tensor Scalar(double v) { return Full({}, v); }

std::vector<int64_t> BroadcastShape(const std::vector<int64_t>& a,
                                    const std::vector<int64_t>& b) {
  const size_t n = std::max(a.size(), b.size());
  std::vector<int64_t> out(n);
  for (size_t k = 0; k < n; ++k) {
    const int64_t da = k < n - a.size() ? 1 : a[k - (n - a.size())];
    const int64_t db = k < n - b.size() ? 1 : b[k - (n - b.size())];
    if (da != db && da != 1 && db != 1) {
      throw std::invalid_argument(
          "operands could not be broadcast together "
          "with shapes " +
          ShapeStr(a) + " " + ShapeStr(b));
    }
    out[k] = da == 1 ? db : da;
  }
  return out;
}

// Strides of `s` (right-aligned in `out`) with 0 for broadcast dims.
std::vector<int64_t> BStrides(const std::vector<int64_t>& s,
                              const std::vector<int64_t>& out) {
  std::vector<int64_t> st(out.size(), 0);
  int64_t acc = 1;
  for (size_t k = s.size(); k-- > 0;) {
    const size_t o = k + (out.size() - s.size());
    st[o] = s[k] == 1 ? 0 : acc;
    acc *= s[k];
  }
  return st;
}

template <typename F>
Tensor Bin(const Tensor& a, const Tensor& b, F f) {
  if (a.shape == b.shape) {
    Tensor o;
    o.shape = a.shape;
    o.v.resize(a.v.size());
    for (size_t k = 0; k < a.v.size(); ++k) o.v[k] = f(a.v[k], b.v[k]);
    return o;
  }
  Tensor o;
  o.shape = BroadcastShape(a.shape, b.shape);
  const int64_t n = Prod(o.shape);
  o.v.resize(static_cast<size_t>(n));
  const auto sa = BStrides(a.shape, o.shape), sb = BStrides(b.shape, o.shape);
  const size_t nd = o.shape.size();
  std::vector<int64_t> idx(nd, 0);
  int64_t ia = 0, ib = 0;
  for (int64_t k = 0; k < n; ++k) {
    o.v[static_cast<size_t>(k)] =
        f(a.v[static_cast<size_t>(ia)], b.v[static_cast<size_t>(ib)]);
    for (size_t d = nd; d-- > 0;) {
      if (++idx[d] < o.shape[d]) {
        ia += sa[d];
        ib += sb[d];
        break;
      }
      ia -= sa[d] * (o.shape[d] - 1);
      ib -= sb[d] * (o.shape[d] - 1);
      idx[d] = 0;
    }
  }
  return o;
}

template <typename F>
Tensor Map(const Tensor& a, F f) {
  Tensor o = a;
  for (double& x : o.v) x = f(x);
  return o;
}

Tensor operator+(const Tensor& a, const Tensor& b) {
  return Bin(a, b, [](double x, double y) { return x + y; });
}
Tensor operator-(const Tensor& a, const Tensor& b) {
  return Bin(a, b, [](double x, double y) { return x - y; });
}
Tensor operator*(const Tensor& a, const Tensor& b) {
  return Bin(a, b, [](double x, double y) { return x * y; });
}
Tensor operator/(const Tensor& a, const Tensor& b) {
  return Bin(a, b, [](double x, double y) { return x / y; });
}
Tensor operator+(const Tensor& a, double s) {
  return Map(a, [s](double x) { return x + s; });
}
Tensor operator*(double s, const Tensor& a) {
  return Map(a, [s](double x) { return s * x; });
}
Tensor operator*(const Tensor& a, double s) {
  return Map(a, [s](double x) { return x * s; });
}
Tensor operator/(double s, const Tensor& a) {
  return Map(a, [s](double x) { return s / x; });
}

// np.maximum / np.minimum (a NaN operand propagates).
double NpMax(double x, double y) {
  if (std::isnan(x)) return x;
  if (std::isnan(y)) return y;
  return x >= y ? x : y;
}
double NpMin(double x, double y) {
  if (std::isnan(x)) return x;
  if (std::isnan(y)) return y;
  return x <= y ? x : y;
}
Tensor Maximum(const Tensor& a, const Tensor& b) { return Bin(a, b, NpMax); }
Tensor Abs(const Tensor& a) {
  return Map(a, [](double x) { return std::fabs(x); });
}
Tensor NanToInf(const Tensor& a) {
  return Map(a, [](double x) { return std::isnan(x) ? kInf : x; });
}

Tensor BroadcastTo(const Tensor& a, const std::vector<int64_t>& shape) {
  if (a.shape == shape) return a;
  if (BroadcastShape(a.shape, shape) != shape) {
    throw std::invalid_argument("cannot broadcast " + ShapeStr(a.shape) +
                                " to " + ShapeStr(shape));
  }
  return Bin(a, Full(shape, 0.0), [](double x, double) { return x; });
}

// np.max / np.min over one axis, keepdims (NaN propagates).
Tensor ReduceKeep(const Tensor& a, int64_t axis, bool is_max) {
  const int64_t nd = static_cast<int64_t>(a.shape.size());
  if (axis < -nd || axis >= nd) {
    throw std::out_of_range("axis " + std::to_string(axis) +
                            " is out of bounds");
  }
  if (axis < 0) axis += nd;
  const int64_t outer =
      Prod(std::vector<int64_t>(a.shape.begin(), a.shape.begin() + axis));
  const int64_t len = a.shape[static_cast<size_t>(axis)];
  const int64_t inner = Prod(a.shape, static_cast<size_t>(axis) + 1);
  if (len == 0) throw std::invalid_argument("zero-size array to reduction");
  Tensor o;
  o.shape = a.shape;
  o.shape[static_cast<size_t>(axis)] = 1;
  o.v.resize(static_cast<size_t>(outer * inner));
  for (int64_t p = 0; p < outer; ++p) {
    for (int64_t q = 0; q < inner; ++q) {
      double r = a.v[static_cast<size_t>(p * len * inner + q)];
      for (int64_t k = 1; k < len; ++k) {
        const double x = a.v[static_cast<size_t>((p * len + k) * inner + q)];
        r = is_max ? NpMax(r, x) : NpMin(r, x);
      }
      o.v[static_cast<size_t>(p * inner + q)] = r;
    }
  }
  return o;
}

Tensor FromArray(const Array& a) {
  Tensor t;
  t.shape = a.shape;
  t.v = a.AsDouble();
  return t;
}

Array ToArray(const Tensor& t) { return Array::Double(t.shape, t.v); }

// numpy float16 rounding of a float32 value (round half to even).
double RoundHalf(float f) {
  const double x = f;
  if (!std::isfinite(x) || x == 0) return x;
  const double ax = std::fabs(x);
  int e = 0;
  std::frexp(ax, &e);  // ax in [2^(e-1), 2^e)
  // quantum: 2^(e-1-10) for normals, 2^-24 for subnormals (e-1 < -14)
  const int qexp = std::max(e - 1, -14) - 10;
  const double r = std::ldexp(std::nearbyint(std::ldexp(ax, -qexp)), qexp);
  const double out = r >= 65520.0 ? kInf : r;
  return x < 0 ? -out : out;
}

// ---------------------------------------------------------------------------
// attributes

const onnx::AttributeProto* FindAttr(const NodeProto& n, const char* name) {
  for (const auto& a : n.attribute())
    if (a.name() == name) return &a;
  return nullptr;
}
int64_t AttrInt(const NodeProto& n, const char* name, int64_t def) {
  const auto* a = FindAttr(n, name);
  return a ? a->i() : def;
}
double AttrFloat(const NodeProto& n, const char* name, double def) {
  const auto* a = FindAttr(n, name);
  return a ? static_cast<double>(a->f()) : def;
}

double Gamma(double n, double u) {
  const double nu = n * u;
  return nu < 1.0 ? nu / (1.0 - nu) : kInf;
}

// ---------------------------------------------------------------------------
// the analysis (fp_error._Analyzer)

class Analyzer {
 public:
  Analyzer(const onnx::ModelProto& model, const Options& o)
      : model_(model),
        lib_(o.lib),
        bn_ulps_(o.bn_ulps),
        weights_exact_(o.weights_exact),
        input_exact_(o.input_exact) {
    const Precision* p = FindPrecision(o.precision);
    if (!p) {
      throw std::invalid_argument("unknown precision '" + o.precision +
                                  "'; expected one of ['bf16', 'fp16', "
                                  "'fp32']");
    }
    prec_ = *p;
    real_ = interval::Propagate(model, o.interval);
    ApplyHints(o.range_hints);
    for (const auto& op : model.opset_import()) {
      if (op.domain().empty() || op.domain() == "ai.onnx")
        opset_ = std::max(opset_, op.version());
    }
  }

  Result Run() {
    const auto& g = model_.graph();
    std::unordered_set<std::string> inits;
    for (const auto& t : g.initializer()) {
      inits.insert(t.name());
      if (!Iv(t.name())) continue;
      Array a;
      try {
        a = interval::ArrayFromTensor(t);
      } catch (const std::exception&) {  // e.g. strings: carry no roundoff
        a.shape.assign(t.dims().begin(), t.dims().end());
        a.dtype = TensorProto::STRING;
      }
      SetErr(t.name(), ConstError(a));
    }
    for (const auto& vi : g.input()) {
      if (inits.count(vi.name()) || !Iv(vi.name())) continue;
      const auto& shape = Iv(vi.name())->lo->shape;
      SetErr(vi.name(), input_exact_ ? Full(shape, 0.0)
                                     : prec_.u * Mag(vi.name()) + prec_.eta);
    }
    for (const auto& node : g.node()) RunNode(node);

    Result r;
    r.precision = prec_.name;
    r.order = order_;
    r.errors = err_;
    r.local_order = local_order_;
    r.local = local_;
    r.notes = notes_;
    r.unsupported = unsupported_;
    r.interval_unsupported = real_.unsupported;
    r.tight_ok = tight_ok_;
    r.overflowed = overflowed_;
    for (const auto& o : g.output()) {
      if (err_.count(o.name())) {
        r.outputs.push_back(o.name());
      } else {
        r.missing_outputs.push_back(o.name());
        r.output_notes.push_back("output " + o.name() +
                                 ": no shape/interval information; no bound");
      }
    }
    if (!real_.unsupported.empty()) {
      std::string s = "interval fallback (unbounded) used for: ";
      for (size_t k = 0; k < real_.unsupported.size(); ++k)
        s += (k ? ", " : "") + real_.unsupported[k];
      r.output_notes.push_back(s);
    }
    for (const auto& vi : g.input()) {
      const Interval* iv = Iv(vi.name());
      if (!iv) continue;
      r.n_input_elements += Prod(iv->lo->shape);
      if (!inits.count(vi.name()))
        r.n_free_input_elements += Prod(iv->lo->shape);
    }
    return r;
  }

 private:
  using Handler = std::vector<Tensor> (Analyzer::*)(const NodeProto&);

  // ---- helpers ------------------------------------------------------------
  const Interval* Iv(const std::string& name) const { return real_.Find(name); }
  const Interval& IvAt(const std::string& name) const {
    const Interval* iv = Iv(name);
    if (!iv) throw KeyError(name);
    return *iv;
  }
  const Tensor& Err(const std::string& name) const {
    auto it = err_.find(name);
    if (it == err_.end()) throw KeyError(name);
    return it->second;
  }
  void SetErr(const std::string& name, Tensor t) {
    if (!err_.count(name)) order_.push_back(name);
    err_[name] = std::move(t);
  }
  double LibRel(const std::string& op) const {
    auto it = lib_.rel.find(op);
    if (it == lib_.rel.end()) throw KeyError(op);
    return it->second;
  }
  double LibAbs(const std::string& op) const {
    auto it = lib_.abs.find(op);
    if (it == lib_.abs.end()) throw KeyError(op);
    return it->second;
  }

  void Note(const NodeProto& node, const std::string& msg) {
    const std::string who = !node.name().empty()     ? node.name()
                            : node.output_size() > 0 ? node.output(0)
                                                     : std::string();
    notes_.push_back(node.op_type() + " " + who + ": " + msg);
  }

  // max(|lo|, |hi|) as float64
  Tensor Mag(const std::string& name) const {
    const Interval& iv = IvAt(name);
    return Bin(FromArray(*iv.lo), FromArray(*iv.hi), [](double l, double h) {
      return NpMax(std::fabs(l), std::fabs(h));
    });
  }

  // Representation error of a stored constant analysed at prec_.
  Tensor ConstError(const Array& arr) const {
    if (!IsFloatPy(arr.dtype)) return Full(arr.shape, 0.0);
    const bool exact = weights_exact_.has_value()
                           ? *weights_exact_
                           : StoredBits(arr.dtype) <= prec_.mantissa_bits;
    if (exact) return Full(arr.shape, 0.0);
    return prec_.u * Abs(FromArray(arr)) + prec_.eta;
  }

  void Local(const NodeProto& node, Tensor radius) {
    const std::string& o = node.output(0);
    if (!local_.count(o)) local_order_.push_back(o);
    local_[o] = std::move(radius);
  }

  // Intersect the interval ranges with sound enclosures from elsewhere
  // (fp_error._Analyzer._tighten_with_zonotopes, after its zonotope run).
  // Unlike the Python, which promoted every intersected tensor to float64, a
  // tensor keeps its dtype: a constant's point interval is unchanged by the
  // intersection (both enclose it), and a float32 Constant must stay
  // "stored in float32" (exact) for op_Constant -- under ranges="auto" the
  // Python reported it inexact (u*|c| + eta) only because of the promotion.
  void ApplyHints(
      const std::unordered_map<std::string, std::pair<Tensor, Tensor>>& hints) {
    if (hints.empty()) return;
    for (const auto& name : real_.order) {
      auto h = hints.find(name);
      if (h == hints.end()) continue;
      Interval& iv = real_.intervals.at(name);
      if (!IsFloatPy(iv.lo->dtype)) continue;
      const Tensor& zl = h->second.first;
      const Tensor& zh = h->second.second;
      if (zl.shape != iv.lo->shape) continue;
      const Tensor il = FromArray(*iv.lo), ih = FromArray(*iv.hi);
      const Tensor lo = Bin(il, zl, NpMax), hi = Bin(ih, zh, NpMin);
      Array nl = *iv.lo, nh = *iv.hi;
      for (size_t k = 0; k < lo.v.size(); ++k) {
        const bool ok = lo.v[k] <= hi.v[k];
        nl.f[k] = ok ? lo.v[k] : il.v[k];
        nh.f[k] = ok ? hi.v[k] : ih.v[k];
      }
      if (iv.lo.get() == iv.hi.get() && nl.f == iv.lo->f && nh.f == iv.hi->f)
        continue;  // a constant: unchanged
      iv = Interval::Of(std::move(nl), std::move(nh));
    }
  }

  // Broadcast to the tensor's shape, NaN -> inf, overflow guard.
  Tensor Finish(const NodeProto& node, const std::string& name,
                const Tensor& e_in) {
    const Interval& iv = IvAt(name);
    Tensor e = NanToInf(BroadcastTo(e_in, iv.lo->shape));
    if (IsFloatPy(iv.lo->dtype)) {
      auto am = absmag_.find(name);
      const Tensor peak =
          Maximum(Mag(name), am != absmag_.end() ? am->second : Scalar(0.0));
      const Tensor sum = peak + e;
      if (sum.shape != e.shape) {
        throw std::out_of_range("boolean index did not match indexed array");
      }
      bool any = false;
      for (size_t k = 0; k < e.v.size(); ++k) {
        const bool over = sum.v[k] > prec_.fmax;
        if (over && std::isfinite(e.v[k])) any = true;
        if (over) e.v[k] = kInf;
      }
      if (any) {
        Note(node,
             "value may exceed the largest finite number: error reported inf");
        overflowed_ = true;
      }
    }
    return e;
  }

  // Run `node` on host arrays as interval._Runner does (operands renamed
  // i0, i1, ...; float operands promoted to float64).
  std::vector<Tensor> Eval(const NodeProto& node,
                           const std::vector<Array>& inputs,
                           const std::map<std::string, double>& ov = {}) const {
    NodeProto n = node;
    n.clear_input();
    for (size_t k = 0; k < inputs.size(); ++k)
      n.add_input("i" + std::to_string(k));
    const int nout = std::max(1, node.output_size());
    n.clear_output();
    for (int k = 0; k < nout; ++k) n.add_output("o" + std::to_string(k));
    std::vector<Tensor> out;
    for (const auto& a : interval::EvalNode(n, inputs, opset_, ov))
      out.push_back(FromArray(a));
    return out;
  }

  // ---- driver ---------------------------------------------------------------
  static const std::map<std::string, Handler>& Handlers();

  void RunNode(const NodeProto& node) {
    std::vector<std::string> outs, ins;
    for (const auto& o : node.output())
      if (!o.empty()) outs.push_back(o);
    for (const auto& x : node.input())
      if (!x.empty()) ins.push_back(x);
    for (const auto& o : outs)
      if (!Iv(o)) return;  // no shape/interval for an output
    for (const auto& x : ins)
      if (!Iv(x) || !err_.count(x)) return;
    bool all_int = true;
    for (const auto& o : outs)
      if (IsFloatPy(Iv(o)->lo->dtype)) all_int = false;
    if (all_int) {  // integer/bool tensors (shapes, indices) carry no roundoff
      for (const auto& o : outs) SetErr(o, Full(Iv(o)->lo->shape, 0.0));
      return;
    }
    std::vector<Tensor> results;
    const auto& hs = Handlers();
    auto it = hs.find(node.op_type());
    auto unsupported = [&] {
      if (std::find(unsupported_.begin(), unsupported_.end(), node.op_type()) ==
          unsupported_.end())
        unsupported_.push_back(node.op_type());
      results.clear();
      for (const auto& o : outs)
        results.push_back(Full(Iv(o)->lo->shape, kInf));
    };
    try {
      if ((!node.domain().empty() && node.domain() != "ai.onnx") ||
          it == hs.end())
        throw NoRule("no roundoff rule for " + node.op_type());
      results = (this->*(it->second))(node);
    } catch (const NoRule& e) {
      Note(node, std::string(e.what()) + "; error reported inf");
      unsupported();
    } catch (const std::exception& e) {  // an evaluator limitation: stay sound
      Note(node,
           "internal limitation (" + PyTypeName(e) + "); error reported inf");
      unsupported();
    }
    const bool exact_op = ExactOps().count(node.op_type()) > 0;
    for (size_t k = 0; k < outs.size() && k < results.size(); ++k) {
      const std::string& o = outs[k];
      const Interval& iv = *Iv(o);
      if (!IsFloatPy(iv.lo->dtype)) {
        SetErr(o, Full(iv.lo->shape, 0.0));  // integer tensors are exact
      } else {
        SetErr(o, Finish(node, o, results[k]));
        if (!exact_op && !local_.count(o)) tight_ok_ = false;
      }
    }
  }

  // ---- constants and casts --------------------------------------------------
  std::vector<Tensor> OpConstant(const NodeProto& node) {
    return {ConstError(*IvAt(node.output(0)).lo)};
  }

  std::vector<Tensor> OpCast(const NodeProto& node) {
    const std::string& x = node.input(0);
    const auto* to_attr = FindAttr(node, "to");
    if (!to_attr) throw KeyError("to");
    const int64_t to = to_attr->i();
    if (!IsFloatPy(IvAt(x).lo->dtype)) {
      // integer -> float: exact below 2**mantissa_bits, else one rounding
      Tensor loc = prec_.u * Mag(x) + prec_.eta;
      Local(node, loc);
      return {loc};
    }
    if ((to == TensorProto::FLOAT || to == TensorProto::DOUBLE) &&
        prec_.name == "fp32")
      return {Err(x)};  // float32 -> float32/float64: no further rounding
    throw NoRule("Cast to a narrower float is not modelled");
  }

  // ---- elementwise
  // ------------------------------------------------------------
  std::vector<Tensor> OpAdd(const NodeProto& node) {
    const Tensor e = Err(node.input(0)) + Err(node.input(1));
    Tensor loc = prec_.u * (Mag(node.output(0)) + e);
    Local(node, loc);
    return {e + loc};
  }

  std::vector<Tensor> OpMul(const NodeProto& node) {
    const Tensor ma = Mag(node.input(0)), mb = Mag(node.input(1));
    const Tensor &ea = Err(node.input(0)), &eb = Err(node.input(1));
    const double u = prec_.u;
    const Tensor mbe = mb + eb;
    Tensor loc = u * (ma + ea) * mbe + prec_.eta;
    Local(node, loc);
    return {ea * mbe + ma * eb + loc};
  }

  // where(lo > 0, lo, where(hi < 0, -hi, 0))
  Tensor DMin(const std::string& name) const {
    const Interval& iv = IvAt(name);
    return Bin(FromArray(*iv.lo), FromArray(*iv.hi), [](double l, double h) {
      return l > 0 ? l : (h < 0 ? -h : 0.0);
    });
  }

  static Tensor Safe(const Tensor& gap) {
    return Map(gap, [](double g) { return g > 0 ? g : kNaN; });
  }

  std::vector<Tensor> OpDiv(const NodeProto& node) {
    const Tensor ma = Mag(node.input(0)), mb = Mag(node.input(1));
    const Tensor &ea = Err(node.input(0)), &eb = Err(node.input(1));
    const Tensor dmin = DMin(node.input(1));
    const Tensor gap = dmin - eb;
    for (double g : gap.v) {
      if (g <= 0) {
        Note(node, "denominator range (widened by its error) may contain 0");
        break;
      }
    }
    const Tensor safe = Safe(gap);
    const Tensor loc = prec_.u * (ma + ea) / safe + prec_.eta;
    Tensor e = ea / safe + ma * eb / (dmin * safe) + loc;
    Local(node, NanToInf(loc));
    return {e};
  }

  std::vector<Tensor> OpReciprocal(const NodeProto& node) {
    const std::string& x = node.input(0);
    const Tensor dmin = DMin(x);
    const Tensor safe = Safe(dmin - Err(x));
    const Tensor loc = prec_.u / safe + prec_.eta;
    Tensor e = Err(x) / (dmin * safe) + loc;
    Local(node, NanToInf(loc));
    return {e};
  }

  std::vector<Tensor> OpNeg(const NodeProto& node) {
    return {Err(node.input(0))};
  }

  std::vector<Tensor> OpMax(const NodeProto& node) {
    Tensor e = Err(node.input(0));
    for (int k = 1; k < node.input_size(); ++k)
      e = Maximum(e, Err(node.input(k)));
    return {e};
  }

  std::vector<Tensor> OpLeakyRelu(const NodeProto& node) {
    const double alpha = AttrFloat(node, "alpha", 0.01);
    const std::string& x = node.input(0);
    const Tensor& e = Err(x);
    Tensor loc = (prec_.u * std::fabs(alpha)) * (Mag(x) + e);
    Local(node, loc);
    return {std::max(1.0, std::fabs(alpha)) * e + loc};
  }

  std::vector<Tensor> OpPow(const NodeProto& node) {
    const std::string& x = node.input(0);
    const Interval* ex = node.input_size() > 1 ? Iv(node.input(1)) : nullptr;
    bool ok = ex != nullptr;
    if (ok) {
      const auto lo = ex->lo->AsDouble(), hi = ex->hi->AsDouble();
      ok = ex->lo->shape == ex->hi->shape && lo == hi && lo.size() == 1 &&
           lo[0] == 2.0;
    }
    if (!ok) throw NoRule("only Pow with the constant exponent 2");
    const Tensor m = Mag(x);
    const Tensor& e = Err(x);
    const Tensor me = m + e;
    Tensor loc = prec_.u * (me * me) + prec_.eta;
    Local(node, loc);
    return {e * (2.0 * m + e) + loc};
  }

  // ---- data movement: apply the op to the error array ---------------------
  std::vector<Tensor> OpMove(const NodeProto& node) {
    std::vector<Array> in = {ToArray(Err(node.input(0)))};
    for (int k = 1; k < node.input_size(); ++k)
      if (!node.input(k).empty()) in.push_back(*IvAt(node.input(k)).lo);
    return Eval(node, in);
  }

  std::vector<Tensor> OpPad(const NodeProto& node) {
    // pad value 0 is exact: drop constant_value (and axes) as the Python does
    std::vector<Array> in = {ToArray(Err(node.input(0)))};
    if (node.input_size() > 1 && !node.input(1).empty())
      in.push_back(*IvAt(node.input(1)).lo);
    return Eval(node, in);
  }

  std::vector<Tensor> OpConcat(const NodeProto& node) {
    std::vector<Array> in;
    for (const auto& x : node.input()) in.push_back(ToArray(Err(x)));
    return Eval(node, in);
  }

  // ---- library functions --------------------------------------------------
  static double F(const std::string& op, double z) {
    if (op == "Sigmoid") return 1.0 / (1.0 + std::exp(-z));
    if (op == "Tanh") return std::tanh(z);
    if (op == "Exp") return std::exp(z);
    if (op == "Erf") return std::erf(z);
    if (op == "Sqrt") return std::sqrt(NpMax(z, 0.0));
    if (op == "Log") return std::log(z);
    if (op == "Softplus") return std::log1p(std::exp(z));
    throw NoRule(op);
  }

  std::vector<Tensor> OpElementary(const NodeProto& node) {
    const std::string& op = node.op_type();
    const std::string& x = node.input(0);
    const Tensor& e = Err(x);
    const Interval& iv = IvAt(x);
    Tensor lo_h = FromArray(*iv.lo) - e;
    const Tensor hi_h = FromArray(*iv.hi) + e;
    Tensor lip;
    if (op == "Sigmoid") {
      lip = Full(e.shape, 0.25);
    } else if (op == "Tanh" || op == "Softplus") {
      lip = Full(e.shape, 1.0);
    } else if (op == "Exp") {
      lip = Map(hi_h, [](double v) { return std::exp(v); });
    } else if (op == "Erf") {
      lip = Full(e.shape, 2.0 / std::sqrt(3.141592653589793));  // math.pi
    } else if (op == "Sqrt") {
      lip =
          Map(lo_h, [](double v) { return v > 0 ? 0.5 / std::sqrt(v) : kInf; });
    } else if (op == "Log") {
      lip = Map(lo_h, [](double v) { return v > 0 ? 1.0 / v : kInf; });
    } else {
      throw NoRule(op);
    }
    if (op == "Sqrt" || op == "Log") {
      const double floor =
          op == "Sqrt" ? 0.0 : std::numeric_limits<double>::min();
      lo_h = Map(lo_h, [floor](double v) { return NpMax(v, floor); });
    }
    // all increasing: the largest |f| over the computed range is at an end
    const Tensor flo = Map(lo_h, [&op](double v) { return F(op, v); });
    const Tensor fhi = Map(hi_h, [&op](double v) { return F(op, v); });
    const Tensor mf = NanToInf(Bin(flo, fhi,
                                   [](double a, double b) {
                                     return NpMax(std::fabs(a), std::fabs(b));
                                   }) *
                               (1 + 1e-12));
    const double u = prec_.u;
    const Tensor lib = (LibRel(op) * u) * mf + LibAbs(op) * u;
    const Tensor loc = lib + prec_.eta;
    const Tensor le =
        Bin(e, lip, [](double ev, double l) { return ev == 0 ? 0.0 : l * ev; });
    Tensor out = le + loc;
    Local(node, NanToInf(loc));
    return {out};
  }

  // ---- linear / bilinear ----------------------------------------------------
  int64_t Depth(const NodeProto& node, const std::vector<int64_t>& a,
                const std::vector<int64_t>& b) const {
    const std::string& t = node.op_type();
    auto at = [](const std::vector<int64_t>& s, int64_t k) {
      if (k < 0) k += static_cast<int64_t>(s.size());
      if (k < 0 || k >= static_cast<int64_t>(s.size()))
        throw std::out_of_range("tuple index out of range");
      return s[static_cast<size_t>(k)];
    };
    if (t == "MatMul") return a.empty() ? 1 : at(a, -1);
    if (t == "Gemm") return AttrInt(node, "transA", 0) ? at(a, 0) : at(a, 1);
    const int64_t g = AttrInt(node, "group", 1);
    if (t == "Conv") return Prod(b, 1);
    if (t == "ConvTranspose") {
      if (g == 0) throw std::invalid_argument("integer division by zero");
      const int64_t q =
          at(b, 0) / g - ((at(b, 0) % g != 0) && ((at(b, 0) < 0) != (g < 0)));
      return q * Prod(b, 2);
    }
    throw NoRule(t);
  }

  std::vector<Tensor> OpBilinear(const NodeProto& node) {
    const std::string& t = node.op_type();
    const std::string &a = node.input(0), &b = node.input(1);
    const bool has_c = node.input_size() > 2 && !node.input(2).empty();
    const Tensor ma = Mag(a), mb = Mag(b);
    const Tensor &ea = Err(a), &eb = Err(b);
    const int64_t n = Depth(node, ma.shape, mb.shape);
    const double u = prec_.u, eta = prec_.eta;
    std::map<std::string, double> ov;
    if (t == "Gemm") ov = {{"alpha", 1.0}, {"beta", 0.0}};
    auto op = [&](const Tensor& x, const Tensor& y) {
      return Eval(node, {ToArray(x), ToArray(y)}, ov).at(0);
    };
    const Tensor mbe = mb + eb;
    // |sum a^b^ - sum ab| <= sum ea(|b|+eb) + |a| eb
    const Tensor prop = op(ea, mbe) + op(ma, eb);
    const Tensor mag = op(ma + ea, mbe);  // sum |a^||b^|
    const double alpha = AttrFloat(node, "alpha", 1.0),
                 beta = AttrFloat(node, "beta", 1.0);
    const bool scaled = t == "Gemm" && (alpha != 1.0 || beta != 1.0);
    const std::string& out = node.output(0);
    if (!has_c || scaled) {
      Tensor loc =
          Gamma(static_cast<double>(n), u) * mag + static_cast<double>(n) * eta;
      Tensor e = prop + loc;
      SetAbsmag(out, mag);
      if (!has_c && !scaled) {
        Local(node, loc);
        return {e};
      }
      // Gemm with non-unit alpha/beta: scale dot and bias separately, add
      const Tensor mreal = op(ma, mb);
      if (alpha != 1.0) {
        e = std::fabs(alpha) * e + (u * std::fabs(alpha)) * (mreal + e) + eta;
      }
      if (!has_c) return {e};
      const Tensor mc = Mag(node.input(2));
      Tensor ec = Err(node.input(2));
      if (beta != 1.0) {
        ec = std::fabs(beta) * ec + (u * std::fabs(beta)) * (mc + ec) + eta;
      }
      return {(e + ec) * (1 + u) + u * Mag(out)};
    }
    // fused bias: one more term in the same accumulation
    Tensor mc = Mag(node.input(2));
    Tensor ec = Err(node.input(2));
    if ((t == "Conv" || t == "ConvTranspose") && mc.shape.size() == 1) {
      std::vector<int64_t> shp = {1, mc.shape[0]};
      for (size_t k = 2; k < mag.shape.size(); ++k) shp.push_back(1);
      mc.shape = shp;
      ec.shape = shp;
    }
    const Tensor total = mag + mc + ec;
    Tensor loc = Gamma(static_cast<double>(n + 1), u) * total +
                 static_cast<double>(n + 1) * eta;
    Local(node, loc);
    SetAbsmag(out, total);
    return {prop + ec + loc};
  }

  void SetAbsmag(const std::string& name, Tensor t) {
    absmag_[name] = std::move(t);
  }

  std::vector<Tensor> OpBatchNormalization(const NodeProto& node) {
    if (AttrInt(node, "training_mode", 0)) throw NoRule("training_mode=1");
    const std::string& x = node.input(0);
    std::vector<Tensor> consts;
    for (int k = 1; k < 5 && k < node.input_size(); ++k) {
      const Interval& iv = IvAt(node.input(k));
      const Tensor lo = FromArray(*iv.lo), hi = FromArray(*iv.hi);
      if (lo.shape != hi.shape || lo.v != hi.v)  // NaN never equal
        throw NoRule("BatchNormalization parameters must be constants");
      bool nan = false;
      for (double v : lo.v) nan = nan || std::isnan(v);
      if (nan) throw NoRule("BatchNormalization parameters must be constants");
      consts.push_back(lo);
    }
    if (consts.size() != 4)
      throw std::invalid_argument("not enough values to unpack");
    const double eps = AttrFloat(node, "epsilon", 1e-5);
    Tensor s = consts[0] /
               Map(consts[3], [eps](double v) { return std::sqrt(v + eps); });
    Tensor beta = consts[1], mu = consts[2];
    const Tensor magx = Mag(x);
    auto reshape = [&](Tensor& t) {
      std::vector<int64_t> shp = {1, t.size()};
      for (size_t k = 2; k < magx.shape.size(); ++k) shp.push_back(1);
      t.shape = shp;
    };
    reshape(s);
    reshape(beta);
    reshape(mu);
    const double u = prec_.u, eta = prec_.eta;
    const double rho = bn_ulps_ * u;
    auto am = absmag_.find(x);
    const Tensor mx = am != absmag_.end() ? am->second : magx;
    const Tensor& ex = Err(x);
    const Tensor mx_hat = Maximum(mx, magx) + ex;
    const Tensor as = Abs(s);
    const Tensor tau = rho * (Abs(beta) + Abs(mu * s));
    const Tensor l1 =
        (rho * as) * mx_hat + ((u * as) * (1 + rho)) * mx_hat + eta + tau;
    const Tensor e1 = as * ex + l1;
    Tensor loc = l1 + u * (Mag(node.output(0)) + e1);
    Local(node, loc);
    return {as * ex + loc};
  }

  // ---- reductions / pooling -------------------------------------------------
  std::vector<Tensor> Avg(const NodeProto& node, double n, bool sum_only) {
    const std::string& x = node.input(0);
    std::vector<Array> extra;
    for (int k = 1; k < node.input_size(); ++k)
      if (!node.input(k).empty()) extra.push_back(*IvAt(node.input(k)).lo);
    std::vector<Array> in1 = {ToArray(Err(x))};
    in1.insert(in1.end(), extra.begin(), extra.end());
    std::vector<Array> in2 = {ToArray(Mag(x) + Err(x))};
    in2.insert(in2.end(), extra.begin(), extra.end());
    const Tensor ex = Eval(node, in1).at(0);
    const Tensor mx = Eval(node, in2).at(0);
    const double g = Gamma(sum_only ? n : n + 1, prec_.u);
    Tensor loc = g * mx + n * prec_.eta;
    Local(node, loc);
    return {ex + loc};
  }

  double ReducedN(const NodeProto& node) const {
    const double total =
        static_cast<double>(Prod(IvAt(node.input(0)).lo->shape));
    const int64_t osize = Prod(IvAt(node.output(0)).lo->shape);
    return total / static_cast<double>(std::max<int64_t>(1, osize));
  }

  std::vector<Tensor> OpReduceSum(const NodeProto& node) {
    return Avg(node, ReducedN(node), true);
  }
  std::vector<Tensor> OpReduceMean(const NodeProto& node) {
    return Avg(node, ReducedN(node), false);
  }
  std::vector<Tensor> OpGlobalAveragePool(const NodeProto& node) {
    return Avg(node,
               static_cast<double>(Prod(IvAt(node.input(0)).lo->shape, 2)),
               false);
  }
  std::vector<Tensor> OpAveragePool(const NodeProto& node) {
    const auto* ks = FindAttr(node, "kernel_shape");
    if (!ks) throw KeyError("kernel_shape");
    int64_t p = 1;
    for (int64_t k : ks->ints()) p *= k;
    return Avg(node, static_cast<double>(p), false);
  }

  // ---- softmax --------------------------------------------------------------
  std::vector<Tensor> OpSoftmax(const NodeProto& node) {
    if (opset_ < 13)
      throw NoRule("Softmax before opset 13 flattens to 2-D (not modelled)");
    const std::string& x = node.input(0);
    const Interval& iv = IvAt(x);
    const int64_t ax = AttrInt(node, "axis", -1);
    const auto& shape = iv.lo->shape;
    const int64_t nd = static_cast<int64_t>(shape.size());
    if (ax < -nd || ax >= nd)
      throw std::out_of_range("tuple index out of range");
    const int64_t n = shape[static_cast<size_t>(ax < 0 ? ax + nd : ax)];
    const Tensor e_inf = ReduceKeep(Err(x), ax, true);
    // max(hi) - min(lo) in the interval's own dtype (a float32 / float16
    // constant subtracts in that precision in numpy), then float64
    const Tensor hmax = ReduceKeep(FromArray(*iv.hi), ax, true);
    const Tensor lmin = ReduceKeep(FromArray(*iv.lo), ax, false);
    const int32_t dt = iv.lo->dtype;
    const Tensor diff = Bin(hmax, lmin, [dt](double h, double l) {
      if (dt == TensorProto::FLOAT)
        return static_cast<double>(static_cast<float>(h) -
                                   static_cast<float>(l));
      if (dt == TensorProto::FLOAT16)
        return RoundHalf(static_cast<float>(h) - static_cast<float>(l));
      return h - l;
    });
    const Tensor spread = diff + 2.0 * e_inf;
    const double u = prec_.u;
    const double rel_exp = LibRel("Exp") * u;
    // input sensitivity: |y^_i - y_i| <= expm1(2 e_inf)
    const Tensor e_in =
        Map(e_inf, [](double v) { return std::expm1(2.0 * v); });
    // computation: argument rounding, exp error, n-term sum, division
    const Tensor eps1 = Map(spread, [u, rel_exp](double s) {
      return (1 + std::expm1(u * s)) * (1 + rel_exp) - 1;
    });
    const double g = Gamma(static_cast<double>(std::max<int64_t>(n - 1, 0)), u);
    const Tensor rel_c = Map(eps1, [g, u](double e1) {
      const double denom = (1 - e1) * (1 - g);
      return denom > 0 ? (1 + e1) * (1 + u) / denom - 1 : kInf;
    });
    const double eta = prec_.eta;
    const Tensor loc = Bin(rel_c, e_inf, [eta](double r, double v) {
      return r * std::exp(2.0 * v) + eta;
    });
    Tensor e = e_in + loc;
    Local(node, NanToInf(loc));
    return {e};
  }

  const onnx::ModelProto& model_;
  Precision prec_;
  LibmModel lib_;
  double bn_ulps_;
  std::optional<bool> weights_exact_;
  bool input_exact_;
  interval::Result real_;
  int64_t opset_ = 0;
  std::vector<std::string> order_, local_order_;
  std::unordered_map<std::string, Tensor> err_, local_, absmag_;
  std::vector<std::string> notes_, unsupported_;
  bool tight_ok_ = true;
  bool overflowed_ = false;
};

const std::map<std::string, Analyzer::Handler>& Analyzer::Handlers() {
  static const auto* m = [] {
    auto* h = new std::map<std::string, Handler>;
    auto& r = *h;
    r["Constant"] = r["ConstantOfShape"] = &Analyzer::OpConstant;
    r["Cast"] = &Analyzer::OpCast;
    r["Add"] = r["Sub"] = &Analyzer::OpAdd;
    r["Mul"] = &Analyzer::OpMul;
    r["Div"] = &Analyzer::OpDiv;
    r["Reciprocal"] = &Analyzer::OpReciprocal;
    for (const char* op : {"Neg", "Identity", "Relu", "Abs", "Clip"})
      r[op] = &Analyzer::OpNeg;
    r["Max"] = r["Min"] = &Analyzer::OpMax;
    r["LeakyRelu"] = &Analyzer::OpLeakyRelu;
    r["Pow"] = &Analyzer::OpPow;
    for (const char* op :
         {"Reshape", "Flatten", "Transpose", "Squeeze", "Unsqueeze", "Slice",
          "Gather", "Expand", "Tile", "DepthToSpace", "SpaceToDepth", "MaxPool",
          "GlobalMaxPool", "ReduceMax", "ReduceMin", "Split", "Dropout"})
      r[op] = &Analyzer::OpMove;
    r["Pad"] = &Analyzer::OpPad;
    r["Concat"] = &Analyzer::OpConcat;
    for (const char* op :
         {"Sigmoid", "Tanh", "Exp", "Erf", "Sqrt", "Log", "Softplus"})
      r[op] = &Analyzer::OpElementary;
    for (const char* op : {"MatMul", "Gemm", "Conv", "ConvTranspose"})
      r[op] = &Analyzer::OpBilinear;
    r["BatchNormalization"] = &Analyzer::OpBatchNormalization;
    r["ReduceSum"] = &Analyzer::OpReduceSum;
    r["ReduceMean"] = &Analyzer::OpReduceMean;
    r["GlobalAveragePool"] = &Analyzer::OpGlobalAveragePool;
    r["AveragePool"] = &Analyzer::OpAveragePool;
    r["Softmax"] = &Analyzer::OpSoftmax;
    return h;
  }();
  return *m;
}

// ---------------------------------------------------------------------------
// registry glue

double JsonNumber(const json::Value& v, const std::string& what) {
  if (v.is_string()) {
    const std::string& s = v.AsString(what);
    if (s == "inf" || s == "Infinity") return kInf;
    if (s == "-inf" || s == "-Infinity") return -kInf;
    if (s == "nan" || s == "NaN") return kNaN;
    throw std::invalid_argument(what + ": not a number: " + s);
  }
  return v.AsDouble(what);
}

std::map<std::string, double> LibMap(const std::string& text,
                                     const std::map<std::string, double>& def,
                                     const std::string& what) {
  if (text.empty()) return def;
  std::map<std::string, double> out;
  const json::Value parsed = json::Parse(text);
  for (const auto& [k, v] : parsed.AsObject(what))
    out[k] = JsonNumber(v, what + "." + k);
  return out;
}

json::Value StrList(const std::vector<std::string>& v) {
  std::vector<json::Value> out;
  for (const auto& s : v) out.push_back(json::Value::String(s));
  return json::Value::Array(std::move(out));
}

}  // namespace

const Precision* FindPrecision(const std::string& name) {
  static const auto* table = new std::map<std::string, Precision>{
      {"fp32",
       {"fp32", std::ldexp(1.0, -24), 3.4028234663852886e38,
        std::ldexp(1.0, -150), 24}},
      {"fp16",
       {"fp16", std::ldexp(1.0, -11), 65504.0, std::ldexp(1.0, -25), 11}},
      {"bf16",
       {"bf16", std::ldexp(1.0, -8), 3.3895313892515355e38,
        std::ldexp(1.0, -134), 8}},
  };
  auto it = table->find(name);
  return it == table->end() ? nullptr : &it->second;
}

LibmModel LibmModel::Default() {
  LibmModel m;
  m.rel = {{"Sigmoid", 12.0}, {"Tanh", 16.0}, {"Exp", 4.0},      {"Erf", 4.0},
           {"Sqrt", 2.0},     {"Log", 12.0},  {"Softplus", 16.0}};
  m.abs = {{"Sigmoid", 8.0}, {"Tanh", 0.0}, {"Exp", 0.0},     {"Erf", 0.0},
           {"Sqrt", 0.0},    {"Log", 4.0},  {"Softplus", 4.0}};
  return m;
}

Result RoundoffBound(const onnx::ModelProto& model, const Options& options) {
  return Analyzer(model, options).Run();
}

}  // namespace fp_error

void RegisterFpErrorPasses() {
  PassInfo p;
  p.name = "fp_roundoff_bound";
  p.category = "analysis";
  p.description =
      "Certified floating-point roundoff bound: for every input in the box "
      "(input_ranges over the model's onnxsim.range.* annotations), an "
      "elementwise bound on |execution in `precision` - real semantics| per "
      "tensor, by first-order error propagation (fl(a op b) = (a op b)(1+d), "
      "|d| <= u; Higham's gamma_n for n-term dot products) over the "
      "interval-analysis ranges, optionally intersected with the enclosures "
      "of the second model (`range_hints`: lo:<name>/hi:<name> initializers, "
      "e.g. zonotope ranges; an empty model for none). Library functions "
      "follow the LibmModel assumption (lib_rel/lib_abs). Returns a model of "
      "DOUBLE initializers err:<name> (every analysed tensor) and "
      "local:<name> (rounding-noise radius each node adds). info: {order, "
      "local_order, outputs, missing_outputs, notes, output_notes, "
      "unsupported, interval_unsupported, tight_ok, overflowed, "
      "n_input_elements, n_free_input_elements}. The forward pass of "
      "onnxsim/fp_error.py roundoff_bound (the zonotope range tightening and "
      "the correlation-aware tight pass stay in Python).";
  p.model_inputs = {"model", "range_hints"};
  p.options = {
      OptString("precision", "fp32", "\"fp32\", \"fp16\" or \"bf16\""),
      OptString("lib_rel", "",
                "JSON {op: rel} of the elementary-function error model "
                "(\"\": the default LibmModel)"),
      OptString("lib_abs", "",
                "JSON {op: abs} of the elementary-function error model "
                "(\"\": the default LibmModel)"),
      OptFloat("bn_ulps", 8.0,
               "relative error, in units of u, of BatchNorm's re-derived "
               "constants"),
      Opt("weights_exact", PassOptionType::kBool, "null",
          "force constants exact (true) or rounded (false); null: from the "
          "stored dtype"),
      OptBool("input_exact", true,
              "the box holds numbers already representable in precision"),
      Opt("input_ranges", PassOptionType::kRangeMap, "{}",
          "{input: [lo, hi]} scalar boxes, merged over the model's "
          "onnxsim.range.* annotations"),
  };
  p.run = [](const PassArgs& a) {
    fp_error::Options o;
    o.precision = a.GetString("precision");
    const auto def = fp_error::LibmModel::Default();
    o.lib.rel = fp_error::LibMap(a.GetString("lib_rel"), def.rel, "lib_rel");
    o.lib.abs = fp_error::LibMap(a.GetString("lib_abs"), def.abs, "lib_abs");
    o.bn_ulps = a.GetFloat("bn_ulps");
    if (a.Has("weights_exact")) o.weights_exact = a.GetBool("weights_exact");
    o.input_exact = a.GetBool("input_exact");
    for (const auto& [name, r] : a.GetRangeMapF64("input_ranges")) {
      o.interval.input_ranges[name] = {interval::Array::Double({}, {r.first}),
                                       interval::Array::Double({}, {r.second})};
    }
    std::unordered_map<std::string, fp_error::Tensor> hlo, hhi;
    for (const auto& t : a.model(1).graph().initializer()) {
      const std::string& n = t.name();
      fp_error::Tensor v;
      const auto arr = interval::ArrayFromTensor(t);
      v.shape = arr.shape;
      v.v = arr.AsDouble();
      if (n.rfind("lo:", 0) == 0) {
        hlo[n.substr(3)] = std::move(v);
      } else if (n.rfind("hi:", 0) == 0) {
        hhi[n.substr(3)] = std::move(v);
      } else {
        throw std::invalid_argument("range_hints: unexpected initializer " + n);
      }
    }
    for (auto& [name, lo] : hlo) {
      auto it = hhi.find(name);
      if (it == hhi.end() || it->second.shape != lo.shape) {
        throw std::invalid_argument("range_hints: lo:" + name +
                                    " needs a hi: of the same shape");
      }
      o.range_hints[name] = {std::move(lo), std::move(it->second)};
    }
    for (const auto& [name, hi] : hhi) {
      (void)hi;
      if (!hlo.count(name))
        throw std::invalid_argument("range_hints: hi:" + name + " without lo:");
    }
    const auto r = fp_error::RoundoffBound(a.model(0), o);

    onnx::ModelProto out;
    out.set_ir_version(a.model(0).ir_version());
    *out.mutable_opset_import() = a.model(0).opset_import();
    auto* g = out.mutable_graph();
    g->set_name("fp_roundoff_bound");
    for (const auto& name : r.order) {
      const auto& t = r.errors.at(name);
      *g->add_initializer() = interval::TensorFromArray(
          interval::Array::Double(t.shape, t.v), "err:" + name);
    }
    for (const auto& name : r.local_order) {
      const auto& t = r.local.at(name);
      *g->add_initializer() = interval::TensorFromArray(
          interval::Array::Double(t.shape, t.v), "local:" + name);
    }
    PassResult res;
    res.model = std::move(out);
    res.info = json::Value::Object({
        {"precision", json::Value::String(r.precision)},
        {"order", fp_error::StrList(r.order)},
        {"local_order", fp_error::StrList(r.local_order)},
        {"outputs", fp_error::StrList(r.outputs)},
        {"missing_outputs", fp_error::StrList(r.missing_outputs)},
        {"notes", fp_error::StrList(r.notes)},
        {"output_notes", fp_error::StrList(r.output_notes)},
        {"unsupported", fp_error::StrList(r.unsupported)},
        {"interval_unsupported", fp_error::StrList(r.interval_unsupported)},
        {"tight_ok", json::Value::Bool(r.tight_ok)},
        {"overflowed", json::Value::Bool(r.overflowed)},
        {"n_input_elements", json::Value::Int(r.n_input_elements)},
        {"n_free_input_elements", json::Value::Int(r.n_free_input_elements)},
    });
    return res;
  };
  RegisterPass(std::move(p));
}

}  // namespace onnxsim
