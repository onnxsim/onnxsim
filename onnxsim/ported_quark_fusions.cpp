// SPDX-License-Identifier: Apache-2.0
//
// See ported_quark_fusions.h. Comments here note where the C++ mirrors a
// specific detail of the Python original (onnxsim/quark_fusions.py) that
// output parity depends on: graph-order walks, "last child wins" lookups,
// numpy's dtype rules for the constant checks, the node-name counters and
// Quark's own topological sort.

#include "ported_quark_fusions.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pass_registry.h"
#include "raw_data_le.h"

namespace onnxsim {

namespace {

using onnx::AttributeProto;
using onnx::GraphProto;
using onnx::ModelProto;
using onnx::NodeProto;
using onnx::TensorProto;

// ---------------------------------------------------------------------------
// Scalars with numpy's arithmetic
//
// The matchers compare a size-1 constant with an expected value as numpy does
// it, `np.abs(v - expected) < delta`, in the constant's own dtype (NEP 50: a
// Python float or int is cast to the array's dtype; an integer array with a
// Python float is computed in float64).

uint16_t DoubleToHalfBits(double x) {
  // numpy's npy_double_to_half: one round-to-nearest-even from double.
  const uint16_t sign = std::signbit(x) ? 0x8000 : 0;
  if (std::isnan(x)) return sign | 0x7E00;
  const double a = std::fabs(x);
  if (a >= 65520.0) return sign | 0x7C00;  // (65520 ties to even: inf)
  if (a < std::ldexp(1.0, -14)) {
    // subnormal, in units of 2^-24 (1024 is the smallest normal, 0x0400)
    const double m = std::nearbyint(std::ldexp(a, 24));
    return sign | static_cast<uint16_t>(m);
  }
  int e = 0;
  std::frexp(a, &e);
  int exp = e - 1;                                     // a = 1.f * 2^exp
  double m = std::nearbyint(std::ldexp(a, 10 - exp));  // in [1024, 2048]
  if (m >= 2048.0) {
    m = 1024.0;
    ++exp;
  }
  if (exp > 15) return sign | 0x7C00;
  return sign | static_cast<uint16_t>(((exp + 15) << 10) |
                                      (static_cast<int>(m) - 1024));
}

float HalfBitsToFloat(uint16_t h) {
  const uint32_t sign = (h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1F;
  const uint32_t man = h & 0x3FF;
  float f = 0.0f;
  if (exp == 0) {
    f = std::ldexp(static_cast<float>(man), -24);
  } else if (exp == 31) {
    f = man == 0 ? INFINITY : NAN;
  } else {
    f = std::ldexp(static_cast<float>(man + 1024), static_cast<int>(exp) - 25);
  }
  uint32_t bits = 0;
  std::memcpy(&bits, &f, 4);
  bits |= sign;
  std::memcpy(&f, &bits, 4);
  return f;
}

// float32 rounded to half and back (numpy's float16 ufunc loops compute in
// float32 and round the result).
float RoundHalf(double x) { return HalfBitsToFloat(DoubleToHalfBits(x)); }

uint16_t FloatToBf16Bits(float f) {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, 4);
  if (std::isnan(f)) return static_cast<uint16_t>((bits >> 16) | 0x40);
  bits += 0x7FFF + ((bits >> 16) & 1);
  return static_cast<uint16_t>(bits >> 16);
}

float Bf16BitsToFloat(uint16_t b) {
  const uint32_t bits = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &bits, 4);
  return f;
}

// ml_dtypes' bfloat16: a Python float goes through float32.
float RoundBf16(double x) {
  return Bf16BitsToFloat(FloatToBf16Bits(static_cast<float>(x)));
}

enum class NumKind { kFloat, kHalf, kBf16, kDouble, kSigned, kUnsigned, kBool };

struct Scalar {
  NumKind kind = NumKind::kFloat;
  int width = 0;     // bits, for kSigned / kUnsigned
  double value = 0;  // the element's value (what float(v) gives)
  int64_t s = 0;     // kSigned
  uint64_t u = 0;    // kUnsigned / kBool (0 or 1)
};

struct ConstValue {
  int64_t numel = 0;
  std::optional<Scalar> first;  // set when numel >= 1
};

int64_t SignExtend(uint64_t v, int width) {
  if (width >= 64) return static_cast<int64_t>(v);
  const uint64_t mask = (uint64_t{1} << width) - 1;
  v &= mask;
  if (v & (uint64_t{1} << (width - 1))) v |= ~mask;
  return static_cast<int64_t>(v);
}

uint64_t Truncate(uint64_t v, int width) {
  return width >= 64 ? v : v & ((uint64_t{1} << width) - 1);
}

// numpy_helper.to_array(t) reduced to what the matchers look at: the element
// count and the first element. nullopt where to_array raises (external data,
// segments, inconsistent data) and for the dtypes whose arithmetic is not
// reproduced here (string, complex, float8, int4, ...).
std::optional<ConstValue> ReadConst(const TensorProto& t) {
  if (t.data_location() == TensorProto::EXTERNAL || t.has_segment()) {
    return std::nullopt;
  }
  int64_t numel = 1;
  for (int64_t d : t.dims()) {
    if (d < 0) return std::nullopt;
    numel *= d;
  }
  NumKind kind;
  int esz = 0;
  int width = 0;
  int count = 0;  // the typed field's element count
  switch (t.data_type()) {
    case TensorProto::FLOAT:
      kind = NumKind::kFloat, esz = 4, count = t.float_data_size();
      break;
    case TensorProto::DOUBLE:
      kind = NumKind::kDouble, esz = 8, count = t.double_data_size();
      break;
    case TensorProto::FLOAT16:
      kind = NumKind::kHalf, esz = 2, count = t.int32_data_size();
      break;
    case TensorProto::BFLOAT16:
      kind = NumKind::kBf16, esz = 2, count = t.int32_data_size();
      break;
    case TensorProto::INT8:
      kind = NumKind::kSigned, esz = 1, count = t.int32_data_size();
      break;
    case TensorProto::INT16:
      kind = NumKind::kSigned, esz = 2, count = t.int32_data_size();
      break;
    case TensorProto::INT32:
      kind = NumKind::kSigned, esz = 4, count = t.int32_data_size();
      break;
    case TensorProto::INT64:
      kind = NumKind::kSigned, esz = 8, count = t.int64_data_size();
      break;
    case TensorProto::UINT8:
      kind = NumKind::kUnsigned, esz = 1, count = t.int32_data_size();
      break;
    case TensorProto::UINT16:
      kind = NumKind::kUnsigned, esz = 2, count = t.int32_data_size();
      break;
    case TensorProto::UINT32:
      kind = NumKind::kUnsigned, esz = 4, count = t.uint64_data_size();
      break;
    case TensorProto::UINT64:
      kind = NumKind::kUnsigned, esz = 8, count = t.uint64_data_size();
      break;
    case TensorProto::BOOL:
      kind = NumKind::kBool, esz = 1, count = t.int32_data_size();
      break;
    default:
      return std::nullopt;
  }
  width = esz * 8;
  ConstValue out;
  out.numel = numel;
  // the first element's bits, zero-extended
  uint64_t raw = 0;
  float f = 0;
  double d = 0;
  if (t.has_raw_data()) {
    if (t.raw_data().size() != static_cast<size_t>(numel) * esz) {
      return std::nullopt;
    }
    if (numel == 0) return out;
    const char* p = t.raw_data().data();
    // (raw_data is little-endian on every host)
    if (kind == NumKind::kFloat) {
      f = LoadLE<float>(p);
    } else if (kind == NumKind::kDouble) {
      d = LoadLE<double>(p);
    } else if (esz == 1) {
      raw = LoadLE<uint8_t>(p);
    } else if (esz == 2) {
      raw = LoadLE<uint16_t>(p);
    } else if (esz == 4) {
      raw = LoadLE<uint32_t>(p);
    } else {
      raw = LoadLE<uint64_t>(p);
    }
  } else {
    if (count != numel) return std::nullopt;
    if (numel == 0) return out;
    switch (t.data_type()) {
      case TensorProto::FLOAT:
        f = t.float_data(0);
        break;
      case TensorProto::DOUBLE:
        d = t.double_data(0);
        break;
      case TensorProto::INT64:
        raw = static_cast<uint64_t>(t.int64_data(0));
        break;
      case TensorProto::UINT32:
      case TensorProto::UINT64:
        raw = t.uint64_data(0);
        break;
      default:
        raw = static_cast<uint64_t>(static_cast<int64_t>(t.int32_data(0)));
        break;
    }
  }
  Scalar s;
  s.kind = kind;
  s.width = width;
  switch (kind) {
    case NumKind::kFloat:
      s.value = f;
      break;
    case NumKind::kDouble:
      s.value = d;
      break;
    case NumKind::kHalf:
      s.value = HalfBitsToFloat(static_cast<uint16_t>(raw));
      break;
    case NumKind::kBf16:
      s.value = Bf16BitsToFloat(static_cast<uint16_t>(raw));
      break;
    case NumKind::kSigned:
      s.s = SignExtend(raw, width);
      s.value = static_cast<double>(s.s);
      break;
    case NumKind::kUnsigned:
      s.u = Truncate(raw, width);
      s.value = static_cast<double>(s.u);
      break;
    case NumKind::kBool:
      s.u = Truncate(raw, 8) != 0 ? 1 : 0;
      s.value = static_cast<double>(s.u);
      break;
  }
  out.first = s;
  return out;
}

// np.abs(v - expected) < delta, `expected` a Python int when `expected_int`.
bool NearlyEquals(const Scalar& v, double expected, bool expected_int,
                  double delta) {
  switch (v.kind) {
    case NumKind::kFloat: {
      const float d =
          static_cast<float>(v.value) - static_cast<float>(expected);
      return std::fabs(d) < static_cast<float>(delta);
    }
    case NumKind::kHalf: {
      const float d = static_cast<float>(v.value) - RoundHalf(expected);
      return std::fabs(RoundHalf(d)) < RoundHalf(delta);
    }
    case NumKind::kBf16: {
      const float d = static_cast<float>(v.value) - RoundBf16(expected);
      return std::fabs(RoundBf16(d)) < RoundBf16(delta);
    }
    case NumKind::kDouble:
      return std::fabs(v.value - expected) < delta;
    case NumKind::kSigned:
      if (expected_int) {
        // wrapping integer arithmetic; abs(INT_MIN) stays negative
        const int64_t e = static_cast<int64_t>(expected);
        const int64_t r = SignExtend(
            static_cast<uint64_t>(v.s) - static_cast<uint64_t>(e), v.width);
        const int64_t min = SignExtend(uint64_t{1} << (v.width - 1), v.width);
        const int64_t a = r == min ? r : (r < 0 ? -r : r);
        return static_cast<double>(a) < delta;
      }
      return std::fabs(v.value - expected) < delta;
    case NumKind::kUnsigned:
      if (expected_int) {
        const uint64_t r = Truncate(
            v.u - static_cast<uint64_t>(static_cast<int64_t>(expected)),
            v.width);
        return static_cast<double>(r) < delta;
      }
      return std::fabs(v.value - expected) < delta;
    case NumKind::kBool:
      if (expected_int) {
        // bool - int is computed in int64
        const int64_t r =
            static_cast<int64_t>(v.u) - static_cast<int64_t>(expected);
        return static_cast<double>(r < 0 ? -r : r) < delta;
      }
      return std::fabs(v.value - expected) < delta;
  }
  return false;
}

// np.all(v <= 0)
bool LessEqualZero(const Scalar& v) { return v.value <= 0; }

// np.all(v > threshold), the Python float cast to the dtype
bool Greater(const Scalar& v, double threshold) {
  switch (v.kind) {
    case NumKind::kFloat:
      return static_cast<float>(v.value) > static_cast<float>(threshold);
    case NumKind::kHalf:
      return static_cast<float>(v.value) > RoundHalf(threshold);
    case NumKind::kBf16:
      return static_cast<float>(v.value) > RoundBf16(threshold);
    default:
      return v.value > threshold;
  }
}

// ---------------------------------------------------------------------------
// Graph helpers

void WalkGraphInputs(const GraphProto& g,
                     std::unordered_set<std::string>* names);

void AttrGraphInputs(const NodeProto& node,
                     std::unordered_set<std::string>* names) {
  for (const auto& a : node.attribute()) {
    if (a.type() == AttributeProto::GRAPH) {
      WalkGraphInputs(a.g(), names);
    } else if (a.type() == AttributeProto::GRAPHS) {
      for (const auto& sub : a.graphs()) WalkGraphInputs(sub, names);
    }
  }
}

void WalkGraphInputs(const GraphProto& g,
                     std::unordered_set<std::string>* names) {
  for (const auto& n : g.node()) {
    for (const auto& x : n.input()) {
      if (!x.empty()) names->insert(x);
    }
    AttrGraphInputs(n, names);
  }
}

// _clean_initializers: drop the initializers (and graph inputs of the same
// name) nothing reads. Returns whether anything was dropped.
bool CleanInitializers(GraphProto* g) {
  std::unordered_set<std::string> used;
  for (const auto& n : g->node()) {
    for (const auto& x : n.input()) {
      if (!x.empty()) used.insert(x);
    }
  }
  for (const auto& n : g->node()) AttrGraphInputs(n, &used);
  for (const auto& o : g->output()) {
    if (!o.name().empty()) used.insert(o.name());
  }
  std::unordered_set<std::string> drop;
  for (const auto& t : g->initializer()) {
    if (used.count(t.name()) == 0) drop.insert(t.name());
  }
  if (drop.empty()) return false;
  google::protobuf::RepeatedPtrField<TensorProto> keep;
  for (auto& t : *g->mutable_initializer()) {
    if (drop.count(t.name()) == 0) keep.Add(std::move(t));
  }
  g->mutable_initializer()->Swap(&keep);
  google::protobuf::RepeatedPtrField<onnx::ValueInfoProto> inputs;
  for (auto& i : *g->mutable_input()) {
    if (drop.count(i.name()) == 0) inputs.Add(std::move(i));
  }
  g->mutable_input()->Swap(&inputs);
  return true;
}

// quark_marking.quark_sort_inplace: Quark's (ONNX Runtime's)
// ONNXModel.topological_sort -- nodes without inputs first, then the nodes
// released by the initializers and graph inputs in alphabetical order of
// their names, then a breadth-first sweep. A graph that is not a DAG is left
// as it is. Returns whether the order changed.
bool QuarkSortInPlace(GraphProto* g) {
  const int n = g->node_size();
  std::vector<int> deps_count(n, 0);
  std::unordered_map<std::string, std::vector<int>> deps_to_nodes;
  std::vector<int> ordered;
  for (int idx = 0; idx < n; ++idx) {
    const auto& node = g->node(idx);
    for (const auto& x : node.input()) {
      if (!x.empty()) ++deps_count[idx];
    }
    if (deps_count[idx] == 0) {
      ordered.push_back(idx);
      continue;
    }
    for (const auto& x : node.input()) {
      if (!x.empty()) deps_to_nodes[x].push_back(idx);
    }
  }
  std::vector<std::string> names;
  {
    std::unordered_set<std::string> seen;
    for (const auto& t : g->initializer()) {
      if (seen.insert(t.name()).second) names.push_back(t.name());
    }
    for (const auto& i : g->input()) {
      if (seen.insert(i.name()).second) names.push_back(i.name());
    }
  }
  // (UTF-8 byte order is code-point order: Python's sorted())
  std::sort(names.begin(), names.end());
  auto release = [&](const std::string& name) {
    auto it = deps_to_nodes.find(name);
    if (it == deps_to_nodes.end()) return;
    for (int idx : it->second) {
      if (--deps_count[idx] == 0) ordered.push_back(idx);
    }
  };
  for (const auto& name : names) release(name);
  for (size_t start = 0; start < ordered.size(); ++start) {
    // (copy: `ordered` grows while we walk)
    const int cur = ordered[start];
    for (const auto& o : g->node(cur).output()) release(o);
  }
  if (static_cast<int>(ordered.size()) != n) return false;
  bool same = true;
  for (int i = 0; i < n; ++i) same = same && ordered[i] == i;
  if (same) return false;
  google::protobuf::RepeatedPtrField<NodeProto> nodes;
  for (int i : ordered) *nodes.Add() = g->node(i);
  g->mutable_node()->Swap(&nodes);
  return true;
}

// Python's int(s) for the ASCII strings a node name suffix can be: surrounding
// whitespace, a sign, digits with single underscores between them.
bool ParsePyInt(const std::string& s, int64_t* out) {
  auto is_space = [](char c) {
    return c == ' ' || (c >= '\t' && c <= '\r') || (c >= '\x1c' && c <= '\x1f');
  };
  size_t b = 0, e = s.size();
  while (b < e && is_space(s[b])) ++b;
  while (e > b && is_space(s[e - 1])) --e;
  if (b == e) return false;
  bool neg = false;
  if (s[b] == '+' || s[b] == '-') {
    neg = s[b] == '-';
    ++b;
  }
  if (b == e) return false;
  if (!std::isdigit(static_cast<unsigned char>(s[b])) ||
      !std::isdigit(static_cast<unsigned char>(s[e - 1]))) {
    return false;
  }
  int64_t v = 0;
  for (size_t i = b; i < e; ++i) {
    const char c = s[i];
    if (c == '_') {
      if (!std::isdigit(static_cast<unsigned char>(s[i + 1]))) return false;
      continue;
    }
    if (!std::isdigit(static_cast<unsigned char>(c))) return false;
    if (v > (INT64_MAX - 9) / 10) return false;  // (beyond int64: ignored)
    v = v * 10 + (c - '0');
  }
  *out = neg ? -v : v;
  return true;
}

// ONNX Runtime's create_node_name: <prefix>_<n>, n one past the highest
// suffix an existing (original) node with that prefix has.
std::string NewName(const std::vector<NodeProto>& nodes,
                    std::map<std::string, int64_t>* counters,
                    std::string prefix) {
  if (prefix.empty() || prefix.back() != '_') prefix += "_";
  auto it = counters->find(prefix);
  if (it != counters->end()) {
    ++it->second;
  } else {
    int64_t suffix = 0;
    for (const auto& n : nodes) {
      if (!n.name().empty() &&
          n.name().compare(0, prefix.size(), prefix) == 0) {
        int64_t v = 0;
        if (ParsePyInt(n.name().substr(prefix.size()), &v)) {
          suffix = std::max(v + 1, suffix);
        }
      }
    }
    it = counters->emplace(prefix, suffix).first;
  }
  return prefix + std::to_string(it->second);
}

NodeProto MakeNode(const std::string& op_type,
                   const std::vector<std::string>& inputs,
                   const std::vector<std::string>& outputs,
                   const std::string& name) {
  NodeProto n;
  n.set_op_type(op_type);
  for (const auto& i : inputs) n.add_input(i);
  for (const auto& o : outputs) n.add_output(o);
  if (!name.empty()) n.set_name(name);
  return n;
}

void AddFloatAttr(NodeProto* n, const std::string& name, double v) {
  auto* a = n->add_attribute();
  a->set_name(name);
  a->set_f(static_cast<float>(v));
  a->set_type(AttributeProto::FLOAT);
}

void AddIntAttr(NodeProto* n, const std::string& name, int64_t v) {
  auto* a = n->add_attribute();
  a->set_name(name);
  a->set_i(v);
  a->set_type(AttributeProto::INT);
}

void AddStringAttr(NodeProto* n, const std::string& name,
                   const std::string& v) {
  auto* a = n->add_attribute();
  a->set_name(name);
  a->set_s(v);
  a->set_type(AttributeProto::STRING);
}

bool Contains(const std::vector<int>& v, int x) {
  return std::find(v.begin(), v.end(), x) != v.end();
}

// list(inputs)[1 - list(inputs).index(name)] with Python's negative indexing;
// nullopt for its ValueError / IndexError.
std::optional<std::string> OtherInput(const NodeProto& n,
                                      const std::string& name) {
  int idx = -1;
  for (int i = 0; i < n.input_size(); ++i) {
    if (n.input(i) == name) {
      idx = i;
      break;
    }
  }
  if (idx < 0) return std::nullopt;
  int i = 1 - idx;
  if (i < 0) i += n.input_size();
  if (i < 0 || i >= n.input_size()) return std::nullopt;
  return n.input(i);
}

// ---------------------------------------------------------------------------
// _View: ONNX Runtime's OnnxModel lookups over a copy of the top-level nodes,
// computed once per pass. Nodes are addressed by index into `nodes`.

class View {
 public:
  explicit View(const GraphProto& g) : nodes(g.node().begin(), g.node().end()) {
    for (const auto& o : g.output()) graph_outputs.insert(o.name());
    for (int i = 0; i < static_cast<int>(nodes.size()); ++i) {
      const auto& n = nodes[i];
      for (const auto& x : n.input()) {
        if (!x.empty()) consumers[x].push_back(i);
      }
      for (const auto& o : n.output()) {
        if (!o.empty()) producer[o] = i;
      }
      if (n.op_type() == "Constant" && n.output_size() > 0) {
        for (const auto& a : n.attribute()) {
          if (a.name() == "value") tensors_.emplace(n.output(0), &a.t());
        }
      }
    }
    for (const auto& t : g.initializer()) tensors_.emplace(t.name(), &t);
  }

  const NodeProto& node(int i) const { return nodes[i]; }

  const std::vector<int>* Consumers(const std::string& name) const {
    auto it = consumers.find(name);
    return it == consumers.end() ? nullptr : &it->second;
  }

  std::vector<int> Children(int n) const {
    std::vector<int> out;
    for (const auto& o : nodes[n].output()) {
      if (const auto* c = Consumers(o))
        out.insert(out.end(), c->begin(), c->end());
    }
    return out;
  }

  int Parent(int n, int i) const {
    if (nodes[n].input_size() <= i) return -1;
    auto it = producer.find(nodes[n].input(i));
    return it == producer.end() ? -1 : it->second;
  }

  int MatchParent(int n, const std::string& op_type, int i) const {
    const int p = Parent(n, i);
    return p >= 0 && nodes[p].op_type() == op_type ? p : -1;
  }

  bool MatchParentPath(int n, const std::vector<std::string>& op_types,
                       const std::vector<int>& indices,
                       std::vector<int>* out) const {
    out->clear();
    int cur = n;
    for (size_t k = 0; k < op_types.size() && k < indices.size(); ++k) {
      const int p = MatchParent(cur, op_types[k], indices[k]);
      if (p < 0) return false;
      out->push_back(p);
      cur = p;
    }
    return true;
  }

  // (ONNX Runtime pops its work list from the right: the last child wins)
  int FirstChildOfType(int n, const std::string& op_type) const {
    const auto kids = Children(n);
    for (auto it = kids.rbegin(); it != kids.rend(); ++it) {
      if (nodes[*it].op_type() == op_type) return *it;
    }
    return -1;
  }

  bool MatchChildPath(int n, const std::vector<std::string>& op_types,
                      std::vector<int>* out) const {
    out->clear();
    int cur = n;
    for (const auto& op : op_types) {
      int nxt = -1;
      for (int c : Children(cur)) {
        if (nodes[c].op_type() == op) {
          nxt = c;
          break;
        }
      }
      if (nxt < 0) return false;
      out->push_back(nxt);
      cur = nxt;
    }
    return true;
  }

  // The first input that is a Constant node's output or an initializer, and
  // its value; nullopt when there is none or its value cannot be read.
  struct IndexedConst {
    int index;
    ConstValue value;
  };
  std::optional<IndexedConst> ConstantInput(int n) const {
    const auto& node = nodes[n];
    for (int i = 0; i < node.input_size(); ++i) {
      auto it = tensors_.find(node.input(i));
      if (it == tensors_.end()) continue;
      auto v = Value(node.input(i), *it->second);
      if (!v) return std::nullopt;
      return IndexedConst{i, *v};
    }
    return std::nullopt;
  }

  int FindConstantInput(int n, double expected, bool expected_int = false,
                        double delta = 1e-6) const {
    const auto c = ConstantInput(n);
    if (c && c->value.numel == 1 &&
        NearlyEquals(*c->value.first, expected, expected_int, delta)) {
      return c->index;
    }
    return -1;
  }

  bool HasConstantInput(int n, double expected, bool expected_int = false,
                        double delta = 1e-6) const {
    return FindConstantInput(n, expected, expected_int, delta) >= 0;
  }

  bool IsVectorConstant(const std::string& name) const {
    auto it = tensors_.find(name);
    return it != tensors_.end() && it->second->dims_size() == 1;
  }

  // Every output of the removed nodes (but `keep`) is read by removed nodes
  // only, and none of them is a graph output.
  bool SafeToFuse(const std::vector<int>& remove,
                  const std::vector<std::string>& keep) const {
    std::unordered_set<int> ids(remove.begin(), remove.end());
    for (int n : remove) {
      for (const auto& o : nodes[n].output()) {
        if (std::find(keep.begin(), keep.end(), o) != keep.end()) continue;
        if (graph_outputs.count(o) != 0) return false;
        if (const auto* cs = Consumers(o)) {
          for (int c : *cs) {
            if (ids.count(c) == 0) return false;
          }
        }
      }
    }
    return true;
  }

  std::vector<NodeProto> nodes;
  std::unordered_set<std::string> graph_outputs;
  std::unordered_map<std::string, std::vector<int>> consumers;
  std::unordered_map<std::string, int> producer;

 private:
  std::optional<ConstValue> Value(const std::string& name,
                                  const TensorProto& t) const {
    auto it = values_.find(name);
    if (it == values_.end()) it = values_.emplace(name, ReadConst(t)).first;
    return it->second;
  }

  // (a Constant node's tensor first, else the first initializer of the name)
  std::unordered_map<std::string, const TensorProto*> tensors_;
  mutable std::unordered_map<std::string, std::optional<ConstValue>> values_;
};

// ONNX Runtime's Fusion.apply tail: remove, append the new nodes at the end
// and, when anything changed, update_graph (initializers nothing reads and
// Constant nodes nothing reads go). Returns whether anything changed.
bool FinishTransformersPass(ModelProto* model, const View& v,
                            const std::vector<int>& remove,
                            std::vector<NodeProto>* add) {
  if (remove.empty() && add->empty()) return false;
  std::unordered_set<int> gone(remove.begin(), remove.end());
  GraphProto* g = model->mutable_graph();
  google::protobuf::RepeatedPtrField<NodeProto> nodes;
  for (int i = 0; i < static_cast<int>(v.nodes.size()); ++i) {
    if (gone.count(i) == 0) *nodes.Add() = v.nodes[i];
  }
  for (auto& n : *add) *nodes.Add() = std::move(n);
  g->mutable_node()->Swap(&nodes);

  std::unordered_set<std::string> read;
  for (const auto& n : g->node()) {
    if (n.op_type() != "Constant") {
      for (const auto& x : n.input()) {
        if (!x.empty()) read.insert(x);
      }
    }
    AttrGraphInputs(n, &read);
  }
  std::unordered_set<std::string> outs;
  for (const auto& o : g->output()) outs.insert(o.name());
  google::protobuf::RepeatedPtrField<TensorProto> keep;
  for (auto& t : *g->mutable_initializer()) {
    if (read.count(t.name()) != 0 || outs.count(t.name()) != 0) {
      keep.Add(std::move(t));
    }
  }
  g->mutable_initializer()->Swap(&keep);

  // (the second read set: what is left after the nodes above are gone)
  std::unordered_set<std::string> still = outs;
  for (const auto& n : g->node()) {
    for (const auto& x : n.input()) {
      if (!x.empty()) still.insert(x);
    }
    AttrGraphInputs(n, &still);
  }
  bool any_unused = false;
  std::vector<bool> unused(g->node_size(), false);
  for (int i = 0; i < g->node_size(); ++i) {
    const auto& n = g->node(i);
    if (n.op_type() == "Constant" && n.output_size() > 0 &&
        still.count(n.output(0)) == 0) {
      unused[i] = true;
      any_unused = true;
    }
  }
  if (any_unused) {
    google::protobuf::RepeatedPtrField<NodeProto> kept;
    for (int i = 0; i < g->node_size(); ++i) {
      if (!unused[i]) kept.Add(std::move(*g->mutable_node(i)));
    }
    g->mutable_node()->Swap(&kept);
  }
  return true;
}

// ---------------------------------------------------------------------------
// fuse_layer_norm

bool FuseLayerNormInPlace(ModelProto* out, const std::string& style) {
  const bool ort = style == "ort";
  View v(out->graph());
  std::vector<int> remove;
  std::vector<NodeProto> add;
  std::map<std::string, int64_t> counters;
  const int num_nodes = static_cast<int>(v.nodes.size());
  for (int ni = 0; ni < num_nodes; ++ni) {
    const NodeProto& node = v.node(ni);
    if (node.op_type() != "ReduceMean") continue;
    const std::vector<int> children = v.Children(ni);
    if (children.empty() || children.size() > 2) continue;
    if (node.input_size() == 0) continue;
    const std::string& root = node.input(0);
    auto sub_of_root = [&](int c) {
      return v.node(c).op_type() == "Sub" && v.node(c).input(0) == root;
    };
    if (!sub_of_root(children[0])) continue;
    if (children.size() == 2 && !sub_of_root(children[1])) continue;
    int div = -1;
    for (int child : children) {
      const int d = v.FirstChildOfType(child, "Div");
      if (d >= 0) {
        div = d;
        break;
      }
      std::vector<int> path;
      if (v.MatchChildPath(child, {"Cast", "Div"}, &path)) {
        div = path.back();
        break;
      }
    }
    if (div < 0) continue;
    std::vector<int> parents;
    bool matched = false;
    // (ONNX Runtime's own fusion also takes `eps + variance`)
    for (int k = 0; k < (ort ? 2 : 1) && !matched; ++k) {
      matched =
          v.MatchParentPath(div, {"Sqrt", "Add", "ReduceMean", "Pow", "Sub"},
                            {1, 0, k, 0, 0}, &parents) ||
          v.MatchParentPath(div,
                            {"Sqrt", "Add", "ReduceMean", "Pow", "Cast", "Sub"},
                            {1, 0, k, 0, 0, 0}, &parents);
    }
    if (!matched) continue;
    const int sub_node = parents.back();
    if (!Contains(children, sub_node)) continue;
    const auto eps = v.ConstantInput(parents[1]);
    if (!eps || eps->value.numel != 1) continue;
    const Scalar& e = *eps->value.first;
    // (Quark: 0 < eps <= 1e-4; ONNX Runtime's own fusion takes any positive)
    if (LessEqualZero(e) || (!ort && Greater(e, 1.0e-4))) continue;
    const double epsilon = e.value;
    if (v.FindConstantInput(parents[3], 2.0) != 1) continue;
    if (v.node(div).output_size() == 0) continue;
    const auto* div_consumers = v.Consumers(v.node(div).output(0));
    if (div_consumers == nullptr) continue;
    // (as in Python, `subgraph` is not reset between the Div's consumers)
    std::vector<int> subgraph;
    const std::vector<int> temps = *div_consumers;
    for (int temp : temps) {
      const bool is_cast = v.node(temp).op_type() == "Cast";
      int mul = temp;
      if (is_cast) {
        subgraph.push_back(temp);
        if (v.node(temp).output_size() == 0) continue;
        const auto* cc = v.Consumers(v.node(temp).output(0));
        if (cc == nullptr) continue;
        mul = cc->front();
      }
      const NodeProto& mul_node = v.node(mul);
      if (mul_node.op_type() != "Mul" || mul_node.output_size() == 0) continue;
      const auto* mc = v.Consumers(mul_node.output(0));
      if (mc == nullptr) continue;
      const int last_add = mc->front();
      const NodeProto& add_node = v.node(last_add);
      if (add_node.op_type() != "Add") continue;
      subgraph.push_back(ni);
      subgraph.insert(subgraph.end(), children.begin(), children.end());
      subgraph.insert(subgraph.end(), parents.begin(), parents.end() - 1);
      subgraph.push_back(last_add);
      subgraph.push_back(mul);
      subgraph.push_back(div);
      const NodeProto& before = v.node(is_cast ? temp : div);
      const auto weight = OtherInput(mul_node, before.output(0));
      if (!weight) continue;
      const auto bias = OtherInput(add_node, mul_node.output(0));
      if (!bias) continue;
      if (!v.IsVectorConstant(*weight) || !v.IsVectorConstant(*bias)) continue;
      const std::vector<std::string> keep(add_node.output().begin(),
                                          add_node.output().end());
      if (keep.empty()) continue;
      if (!v.SafeToFuse(subgraph, keep)) continue;
      remove.insert(remove.end(), subgraph.begin(), subgraph.end());
      std::string name;
      if (ort) {
        // (ONNX Runtime names it after the scale Mul; an unnamed one is
        // named after its output so that the names stay unique)
        name =
            (mul_node.name().empty() ? mul_node.output(0) : mul_node.name()) +
            "/LayerNormFusion/";
      } else {
        name = NewName(v.nodes, &counters, "LayerNorm");
      }
      NodeProto fused =
          MakeNode("LayerNormalization", {node.input(0), *weight, *bias},
                   {keep[0]}, name);
      // (helper.make_node writes the attributes sorted by name)
      if (ort) {
        AddIntAttr(&fused, "axis", -1);
        AddFloatAttr(&fused, "epsilon", epsilon);
        AddIntAttr(&fused, "stash_type", 1);
      } else {
        AddFloatAttr(&fused, "epsilon", epsilon);
      }
      add.push_back(std::move(fused));
    }
  }
  return FinishTransformersPass(out, v, remove, &add);
}

// ---------------------------------------------------------------------------
// fuse_gelu

struct GeluMatch {
  std::vector<int> nodes;
  std::string src, dst;
};

int OnlyChild(const View& v, int n, const std::string& op_type) {
  if (v.node(n).output_size() == 0) return -1;
  const auto* kids = v.Consumers(v.node(n).output(0));
  if (kids == nullptr || kids->size() != 1 ||
      v.node(kids->front()).op_type() != op_type) {
    return -1;
  }
  return kids->front();
}

bool HasInput(const NodeProto& n, const std::string& name) {
  return std::find(n.input().begin(), n.input().end(), name) != n.input().end();
}

// erf -> Add (+1) -> Mul: the two nodes after the Erf ({-1, -1} or
// {add, -1} when the chain breaks).
std::pair<int, int> GeluErfChain(const View& v, int erf) {
  const int add = OnlyChild(v, erf, "Add");
  if (add < 0 || !v.HasConstantInput(add, 1, /*expected_int=*/true)) {
    return {-1, -1};
  }
  return {add, OnlyChild(v, add, "Mul")};
}

std::optional<GeluMatch> FuseGeluPytorch(const View& v, int erf) {
  // x -> Div(sqrt 2) -> Erf -> Add(1) -> Mul(x or x * 0.5) [-> Mul(0.5)]
  const auto [add, mul_after] = GeluErfChain(v, erf);
  if (add < 0 || mul_after < 0) return std::nullopt;
  const int div = v.MatchParent(erf, "Div", 0);
  if (div < 0 || v.FindConstantInput(div, 1.4142, false, 0.001) != 1) {
    return std::nullopt;
  }
  const std::string& src = v.node(div).input(0);
  const NodeProto& ma = v.node(mul_after);
  const int another = ma.input(0) == v.node(add).output(0) ? 1 : 0;
  if (ma.input_size() <= another) return std::nullopt;
  int mul_half = -1;
  std::string dst;
  if (src == ma.input(another)) {
    mul_half = OnlyChild(v, mul_after, "Mul");
    if (mul_half < 0 || !v.HasConstantInput(mul_half, 0.5)) {
      return std::nullopt;
    }
    dst = v.node(mul_half).output(0);
  } else {
    mul_half = v.MatchParent(mul_after, "Mul", another);
    if (mul_half < 0 || !v.HasConstantInput(mul_half, 0.5)) {
      return std::nullopt;
    }
    if (!HasInput(v.node(mul_half), src)) return std::nullopt;
    dst = ma.output(0);
  }
  return GeluMatch{{div, erf, add, mul_after, mul_half}, src, dst};
}

std::optional<GeluMatch> FuseGeluKeras(const View& v, int erf) {
  // root -> Div(sqrt 2 or Sqrt(2)) -> Erf -> Add(1) -> Mul(0.5) -> Mul(root)
  const auto [add, mul_after] = GeluErfChain(v, erf);
  if (add < 0 || mul_after < 0 || !v.HasConstantInput(mul_after, 0.5)) {
    return std::nullopt;
  }
  const int mul = OnlyChild(v, mul_after, "Mul");
  if (mul < 0) return std::nullopt;
  const int div = v.MatchParent(erf, "Div", 0);
  if (div < 0) return std::nullopt;
  int sqrt = -1;
  if (v.FindConstantInput(div, 1.4142, false, 0.001) != 1) {
    sqrt = v.MatchParent(div, "Sqrt", 1);
    if (sqrt < 0 || !v.HasConstantInput(sqrt, 2.0)) return std::nullopt;
  }
  const int root = v.Parent(div, 0);
  if (root < 0 || !HasInput(v.node(mul), v.node(root).output(0))) {
    return std::nullopt;
  }
  GeluMatch m{{div, erf, add, mul_after, mul},
              v.node(root).output(0),
              v.node(mul).output(0)};
  if (sqrt >= 0) m.nodes.push_back(sqrt);
  return m;
}

std::optional<GeluMatch> FuseGeluTf(const View& v, int erf) {
  // root -> Mul(1/sqrt 2) -> Erf -> Add(1) -> Mul(0.5) -> Mul(root)
  const int add = OnlyChild(v, erf, "Add");
  if (add < 0 || !v.HasConstantInput(add, 1, /*expected_int=*/true)) {
    return std::nullopt;
  }
  const int mul_half = OnlyChild(v, add, "Mul");
  if (mul_half < 0 || !v.HasConstantInput(mul_half, 0.5)) return std::nullopt;
  const int first = v.MatchParent(erf, "Mul", 0);
  if (first < 0) return std::nullopt;
  const int i = v.FindConstantInput(first, 0.7071067690849304, false, 0.001);
  if (i < 0) return std::nullopt;
  const int root = v.Parent(first, i == 1 ? 0 : 1);
  if (root < 0) return std::nullopt;
  const int last = OnlyChild(v, mul_half, "Mul");
  if (last < 0 || !HasInput(v.node(last), v.node(root).output(0))) {
    return std::nullopt;
  }
  return GeluMatch{{first, erf, add, mul_half, last},
                   v.node(root).output(0),
                   v.node(last).output(0)};
}

bool FuseGeluInPlace(ModelProto* out, const std::string& style) {
  const bool ort = style == "ort";
  View v(out->graph());
  std::vector<int> remove;
  std::vector<NodeProto> add;
  std::map<std::string, int64_t> counters;
  const int num_nodes = static_cast<int>(v.nodes.size());
  for (int erf = 0; erf < num_nodes; ++erf) {
    if (v.node(erf).op_type() != "Erf") continue;
    auto found = FuseGeluPytorch(v, erf);
    if (!found && !ort) {
      // (ONNX Runtime's own fusion knows the PyTorch shape only)
      found = FuseGeluKeras(v, erf);
      if (!found) found = FuseGeluTf(v, erf);
    }
    if (!found) continue;
    if (!v.SafeToFuse(found->nodes, {found->dst})) continue;
    remove.insert(remove.end(), found->nodes.begin(), found->nodes.end());
    NodeProto fused = MakeNode("Gelu", {found->src}, {found->dst},
                               NewName(v.nodes, &counters, "Gelu"));
    if (ort) {
      AddStringAttr(&fused, "approximate", "none");
    } else {
      fused.set_domain("com.microsoft");
    }
    add.push_back(std::move(fused));
  }
  const bool any = !add.empty();
  const bool changed = FinishTransformersPass(out, v, remove, &add);
  if (any && !ort) {
    bool has = false;
    for (const auto& o : out->opset_import())
      has = has || o.domain() == "com.microsoft";
    if (!has) {
      // (the contrib op needs its domain imported; Quark's quantizer adds it)
      auto* o = out->add_opset_import();
      o->set_domain("com.microsoft");
      o->set_version(1);
    }
  }
  return changed;
}

// ---------------------------------------------------------------------------
// Quark's own matchers: fuse_instance_norm / fuse_l2_norm
//
// These look nodes up with plain dicts over a copy of the nodes: the producer
// of a name is the LAST node writing it (empty names included), consumers
// include empty-name inputs.

struct PlainIndex {
  explicit PlainIndex(const GraphProto& g)
      : nodes(g.node().begin(), g.node().end()) {
    for (const auto& o : g.output()) graph_outputs.insert(o.name());
    for (int i = 0; i < static_cast<int>(nodes.size()); ++i) {
      for (const auto& o : nodes[i].output()) prod[o] = i;
      for (const auto& x : nodes[i].input()) consumers[x].push_back(i);
    }
  }

  // prod[node.input[k]]: -1 for an IndexError or a KeyError
  int Prod(int n, int k) const {
    if (k >= nodes[n].input_size()) return -1;
    auto it = prod.find(nodes[n].input(k));
    return it == prod.end() ? -1 : it->second;
  }

  const std::string& Op(int n) const { return nodes[n].op_type(); }

  // No output of the chain (but the first node's) is a graph output or read
  // outside the chain.
  bool ChainIsClosed(const std::vector<int>& chain) const {
    std::unordered_set<int> ids(chain.begin(), chain.end());
    for (int n : chain) {
      if (n == chain.front()) continue;
      for (const auto& o : nodes[n].output()) {
        if (graph_outputs.count(o) != 0) return false;
        auto it = consumers.find(o);
        if (it == consumers.end()) continue;
        for (int c : it->second) {
          if (ids.count(c) == 0) return false;
        }
      }
    }
    return true;
  }

  std::vector<NodeProto> nodes;
  std::unordered_map<std::string, int> prod;
  std::unordered_map<std::string, std::vector<int>> consumers;
  std::unordered_set<std::string> graph_outputs;
};

// The tail both Quark matchers share: new node list, the dropped
// initializers, _clean_initializers and Quark's sort.
bool FinishQuarkPass(ModelProto* out, PlainIndex* idx,
                     const std::vector<int>& remove,
                     const std::unordered_set<std::string>& remove_inits,
                     std::vector<NodeProto>* add) {
  GraphProto* g = out->mutable_graph();
  bool changed = !add->empty();
  std::unordered_set<int> gone(remove.begin(), remove.end());
  google::protobuf::RepeatedPtrField<NodeProto> nodes;
  for (int i = 0; i < static_cast<int>(idx->nodes.size()); ++i) {
    if (gone.count(i) == 0) nodes.Add(std::move(idx->nodes[i]));
  }
  for (auto& n : *add) nodes.Add(std::move(n));
  g->mutable_node()->Swap(&nodes);
  if (!remove_inits.empty()) {
    google::protobuf::RepeatedPtrField<TensorProto> keep;
    for (auto& t : *g->mutable_initializer()) {
      if (remove_inits.count(t.name()) == 0) {
        keep.Add(std::move(t));
      } else {
        changed = true;
      }
    }
    g->mutable_initializer()->Swap(&keep);
  }
  changed = CleanInitializers(g) || changed;
  changed = QuarkSortInPlace(g) || changed;
  return changed;
}

bool FuseInstanceNormInPlace(ModelProto* out) {
  GraphProto* g = out->mutable_graph();
  PlainIndex x(*g);
  // (name -> the last initializer of that name, mutated in place)
  std::unordered_map<std::string, int> inits;
  for (int i = 0; i < g->initializer_size(); ++i) {
    inits[g->initializer(i).name()] = i;
  }
  auto init_of = [&](const std::string& name) {
    auto it = inits.find(name);
    return it == inits.end() ? -1 : it->second;
  };
  std::vector<int> remove;
  std::unordered_set<std::string> remove_inits;
  std::vector<NodeProto> add;
  const int num_nodes = static_cast<int>(x.nodes.size());
  for (int node = 0; node < num_nodes; ++node) {
    if (x.Op(node) != "Add") continue;
    const int a0 = x.Prod(node, 0);
    if (a0 < 0) continue;
    const int a1 = x.Prod(node, 1);
    if (a1 < 0) continue;
    if (!(x.Op(a0) == "Mul" && x.Op(a1) == "Sub")) continue;
    const int sub0 = a1;
    const int mul0 = x.Prod(sub0, 1);
    if (mul0 < 0 || x.Op(mul0) != "Mul") continue;
    const int gap_mean = x.Prod(mul0, 0);
    if (gap_mean < 0) continue;
    const int mul1 = x.Prod(mul0, 1);
    if (mul1 < 0) continue;
    if (!(x.Op(gap_mean) == "GlobalAveragePool" && x.Op(mul1) == "Mul")) {
      continue;
    }
    const int rec = x.Prod(mul1, 0);
    if (rec < 0 || x.Op(rec) != "Reciprocal") continue;
    const int sqrt = x.Prod(rec, 0);
    if (sqrt < 0 || x.Op(sqrt) != "Sqrt") continue;
    const int add1 = x.Prod(sqrt, 0);
    if (add1 < 0 || x.Op(add1) != "Add") continue;
    const int gap_var = x.Prod(add1, 0);
    if (gap_var < 0 || x.Op(gap_var) != "GlobalAveragePool") continue;
    const int mul2 = x.Prod(gap_var, 0);
    if (mul2 < 0 || x.Op(mul2) != "Mul") continue;
    const int sub1 = x.Prod(mul2, 0);
    if (sub1 < 0 || x.Op(sub1) != "Sub") continue;
    const int gap_in = x.Prod(sub1, 1);
    if (gap_in < 0 || x.Op(gap_in) != "GlobalAveragePool") continue;
    const std::vector<int> chain = {node, a0,   a1,   mul0,    gap_mean, mul1,
                                    rec,  sqrt, add1, gap_var, mul2,     sub1};
    // (Quark would write a graph with a missing tensor)
    if (!x.ChainIsClosed(chain)) continue;
    // Every lookup is done before the scale / bias are reshaped (the Python
    // original reshaped the bias first and could then give up on a missing
    // scale or eps, leaving a [C] bias on the unfused graph).
    const NodeProto& sub0n = x.nodes[sub0];
    const NodeProto& mul1n = x.nodes[mul1];
    const NodeProto& add1n = x.nodes[add1];
    if (mul1n.input_size() < 2 || add1n.input_size() < 2) continue;
    const int bias = init_of(sub0n.input(0));
    const int weight = init_of(mul1n.input(1));
    const int eps = init_of(add1n.input(1));
    if (bias < 0 || weight < 0 || eps < 0 || bias == weight) continue;
    if (g->initializer(bias).dims_size() < 2 ||
        g->initializer(weight).dims_size() < 2) {
      continue;
    }
    const auto eps_value = ReadConst(g->initializer(eps));
    if (!eps_value || eps_value->numel != 1) continue;
    for (int t : {bias, weight}) {
      TensorProto* tp = g->mutable_initializer(t);
      const int64_t c = tp->dims(1);
      tp->clear_dims();
      tp->add_dims(c);
    }
    NodeProto fused =
        MakeNode("InstanceNormalization",
                 {x.nodes[sub1].input(0), mul1n.input(1), sub0n.input(0)},
                 std::vector<std::string>(x.nodes[node].output().begin(),
                                          x.nodes[node].output().end()),
                 x.nodes[node].name());
    AddFloatAttr(&fused, "epsilon", eps_value->first->value);
    add.push_back(std::move(fused));
    remove.insert(remove.end(), chain.begin(), chain.end());
    remove_inits.insert(g->initializer(eps).name());
  }
  return FinishQuarkPass(out, &x, remove, remove_inits, &add);
}

bool FuseL2NormInPlace(ModelProto* out) {
  GraphProto* g = out->mutable_graph();
  PlainIndex x(*g);
  std::unordered_set<std::string> inits;
  for (const auto& t : g->initializer()) inits.insert(t.name());
  std::vector<int> remove;
  std::unordered_set<std::string> remove_inits;
  std::vector<NodeProto> add;
  const int num_nodes = static_cast<int>(x.nodes.size());
  for (int node = 0; node < num_nodes; ++node) {
    if (x.Op(node) != "Mul") continue;
    const int p0 = x.Prod(node, 0);
    if (p0 < 0 || x.Op(p0) != "Unsqueeze") continue;
    const int rec = x.Prod(node, 1);
    if (rec < 0 || x.Op(rec) != "Reciprocal") continue;
    const int sqrt = x.Prod(rec, 0);
    if (sqrt < 0 || x.Op(sqrt) != "Sqrt") continue;
    const int mx = x.Prod(sqrt, 0);
    if (mx < 0 || x.Op(mx) != "Max") continue;
    const int red = x.Prod(mx, 0);
    if (red < 0 || x.Op(red) != "ReduceSum") continue;
    const int sq = x.Prod(red, 0);
    if (sq < 0 || x.Op(sq) != "Mul") continue;
    const int uns = x.Prod(sq, 0);
    if (uns < 0 || x.Op(uns) != "Unsqueeze") continue;
    const std::vector<int> chain = {node, rec, sqrt, mx, red, sq};
    if (!x.ChainIsClosed(chain)) continue;
    // (the Python original removed the chain before reading the Max's second
    // input, so a one-input Max lost the chain without a replacement)
    if (x.nodes[mx].input_size() < 2) continue;
    if (x.nodes[uns].output_size() == 0 || x.nodes[node].output_size() == 0) {
      continue;
    }
    remove.insert(remove.end(), chain.begin(), chain.end());
    if (inits.count(x.nodes[mx].input(1)) != 0) {
      remove_inits.insert(x.nodes[mx].input(1));
    }
    NodeProto fused = MakeNode("LpNormalization", {x.nodes[uns].output(0)},
                               {x.nodes[node].output(0)}, x.nodes[node].name());
    AddIntAttr(&fused, "p", 2);
    add.push_back(std::move(fused));
  }
  return FinishQuarkPass(out, &x, remove, remove_inits, &add);
}

// _opset: the ai.onnx opset when exactly one entry names it.
std::optional<int64_t> DefaultOpset(const ModelProto& model) {
  std::optional<int64_t> v;
  int count = 0;
  for (const auto& o : model.opset_import()) {
    if (o.domain().empty() || o.domain() == "ai.onnx") {
      ++count;
      v = o.version();
    }
  }
  return count == 1 ? v : std::nullopt;
}

PassResult WithChanged(ModelProto model, bool changed) {
  PassResult r;
  r.model = std::move(model);
  r.info.MutableObject()["changed"] = json::Value::Bool(changed);
  return r;
}

void SetChanged(bool* out, bool v) {
  if (out != nullptr) *out = v;
}

}  // namespace

onnx::ModelProto QuarkFuseLayerNorm(const onnx::ModelProto& model,
                                    const std::string& style, bool* changed) {
  ModelProto out = model;
  SetChanged(changed, FuseLayerNormInPlace(&out, style));
  return out;
}

onnx::ModelProto QuarkFuseGelu(const onnx::ModelProto& model,
                               const std::string& style, bool* changed) {
  ModelProto out = model;
  SetChanged(changed, FuseGeluInPlace(&out, style));
  return out;
}

onnx::ModelProto QuarkFuseInstanceNorm(const onnx::ModelProto& model,
                                       bool* changed) {
  ModelProto out = model;
  SetChanged(changed, FuseInstanceNormInPlace(&out));
  return out;
}

onnx::ModelProto QuarkFuseL2Norm(const onnx::ModelProto& model, bool* changed) {
  ModelProto out = model;
  SetChanged(changed, FuseL2NormInPlace(&out));
  return out;
}

onnx::ModelProto QuarkApplyFusions(const onnx::ModelProto& model,
                                   bool instance_norm, bool l2_norm,
                                   bool layer_norm, bool gelu,
                                   const std::string& style, bool* changed) {
  const auto opset = DefaultOpset(model);
  const bool run_ln =
      layer_norm && opset.has_value() && *opset >= kQuarkLayerNormMinOpset;
  const bool run_gelu =
      gelu && opset.has_value() && *opset >= kQuarkGeluMinOpset;
  ModelProto out = model;
  bool any = false;
  if (instance_norm) any = FuseInstanceNormInPlace(&out) || any;
  if (l2_norm) any = FuseL2NormInPlace(&out) || any;
  if (run_ln) any = FuseLayerNormInPlace(&out, style) || any;
  if (run_gelu) any = FuseGeluInPlace(&out, style) || any;
  SetChanged(changed, any);
  return out;
}

void RegisterQuarkFusionsPasses() {
  const char* kStyleDoc =
      "\"quark\": the node Quark writes; \"ort\": the node ONNX Runtime's "
      "basic optimizer writes (any other value behaves as \"quark\")";
  {
    PassInfo p;
    p.name = "fuse_layer_norm";
    p.category = "fusion";
    p.description =
        "Fuses the decomposed LayerNorm (ReduceMean / Sub / Pow / ReduceMean "
        "/ Add / Sqrt / Div / Mul / Add) into LayerNormalization, as Quark "
        "runs ONNX Runtime's FusionLayerNormalization (0 < eps <= 1e-4 for "
        "style quark). Needs ai.onnx opset >= 17 (not checked here; "
        "apply_fusions checks). info: {changed}. Port of "
        "onnxsim/quark_fusions.py fuse_layer_norm.";
    p.options = {OptString("style", "quark", kStyleDoc)};
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m = QuarkFuseLayerNorm(a.model(0), a.GetString("style"), &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "fuse_gelu";
    p.category = "fusion";
    p.description =
        "Fuses the Erf form of Gelu (PyTorch, Keras and TensorFlow shapes; "
        "PyTorch only for style ort) into one Gelu: com.microsoft Gelu for "
        "style quark (the domain is imported), ai.onnx Gelu approximate=none "
        "for style ort. Needs ai.onnx opset >= 20 (not checked here; "
        "apply_fusions checks). info: {changed}. Port of "
        "onnxsim/quark_fusions.py fuse_gelu.";
    p.options = {OptString("style", "quark", kStyleDoc)};
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m = QuarkFuseGelu(a.model(0), a.GetString("style"), &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "fuse_instance_norm";
    p.category = "fusion";
    p.description =
        "Fuses the TensorFlow-style InstanceNorm (GlobalAveragePool / Sub / "
        "Mul / Add / Sqrt / Reciprocal chain) into InstanceNormalization, "
        "reshaping the [1, C, 1, 1] scale / bias initializers to [C] (Quark's "
        "fuse_instance_norm); the graph is then sorted in Quark's topological "
        "order. info: {changed}. Port of onnxsim/quark_fusions.py "
        "fuse_instance_norm.";
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m = QuarkFuseInstanceNorm(a.model(0), &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "fuse_l2_norm";
    p.category = "fusion";
    p.description =
        "Fuses the L2 normalization built from Unsqueeze / Mul / ReduceSum / "
        "Max / Sqrt / Reciprocal / Mul into LpNormalization(p=2) (Quark's "
        "fuse_l2_norm); the graph is then sorted in Quark's topological "
        "order. info: {changed}. Port of onnxsim/quark_fusions.py "
        "fuse_l2_norm.";
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m = QuarkFuseL2Norm(a.model(0), &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "apply_fusions";
    p.category = "fusion";
    p.description =
        "Quark's float-model operator fusions in Quark's order: "
        "fuse_instance_norm, fuse_l2_norm, fuse_layer_norm (ai.onnx opset >= "
        "17 only) and fuse_gelu (opset >= 20 only). info: {changed}. Port of "
        "onnxsim/quark_fusions.py apply_fusions.";
    p.options = {
        OptBool("instance_norm", true, "run fuse_instance_norm"),
        OptBool("l2_norm", true, "run fuse_l2_norm"),
        OptBool("layer_norm", true, "run fuse_layer_norm (opset >= 17)"),
        OptBool("gelu", true, "run fuse_gelu (opset >= 20)"),
        OptString("style", "quark", kStyleDoc),
    };
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m =
          QuarkApplyFusions(a.model(0), a.GetBool("instance_norm"),
                            a.GetBool("l2_norm"), a.GetBool("layer_norm"),
                            a.GetBool("gelu"), a.GetString("style"), &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
}

}  // namespace onnxsim
