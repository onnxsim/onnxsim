// SPDX-License-Identifier: Apache-2.0
//
// See ported_passes.h. Comments here note where the C++ mirrors a specific
// detail of the Python original that output parity depends on.

#include "ported_passes.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pass_registry.h"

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

int64_t AttrInt(const onnx::NodeProto& node, const std::string& name,
                int64_t def) {
  const auto* a = FindAttr(node, name);
  return a != nullptr ? a->i() : def;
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

onnx::NodeProto MakeNode(const std::string& op_type,
                         const std::vector<std::string>& inputs,
                         const std::vector<std::string>& outputs,
                         const std::string& name = "",
                         const std::string& domain = "") {
  onnx::NodeProto n;
  n.set_op_type(op_type);
  for (const auto& i : inputs) n.add_input(i);
  for (const auto& o : outputs) n.add_output(o);
  if (!name.empty()) n.set_name(name);
  if (!domain.empty()) n.set_domain(domain);
  return n;
}

// Every name a graph's values, initializers and node inputs/outputs use
// (bitwise_decompose._used_names / einsum_decompose._used_tensor_names).
std::unordered_set<std::string> UsedNames(const onnx::GraphProto& g) {
  std::unordered_set<std::string> names;
  for (const auto& v : g.input()) names.insert(v.name());
  for (const auto& v : g.output()) names.insert(v.name());
  for (const auto& v : g.value_info()) names.insert(v.name());
  for (const auto& t : g.initializer()) names.insert(t.name());
  for (const auto& n : g.node()) {
    for (const auto& i : n.input()) {
      if (!i.empty()) names.insert(i);
    }
    for (const auto& o : n.output()) {
      if (!o.empty()) names.insert(o);
    }
  }
  return names;
}

// The Python modules' shared `fresh(tag)` closure: f"{base}_{tag}_{counter}",
// bumping the shared counter until the name is unused.
class FreshNamer {
 public:
  explicit FreshNamer(std::unordered_set<std::string>* used) : used_(used) {}
  std::string Fresh(const std::string& base, const std::string& tag) {
    std::string name;
    do {
      ++counter_;
      name = base + "_" + tag + "_" + std::to_string(counter_);
    } while (used_->count(name) != 0);
    used_->insert(name);
    return name;
  }

 private:
  std::unordered_set<std::string>* used_;
  int64_t counter_ = 0;
};

// ---------------------------------------------------------------------------
// Raw tensor access (little-endian hosts; the same assumption numpy_helper's
// raw_data path makes on the Python side).

bool HasExternalData(const onnx::TensorProto& t) {
  return t.data_location() == onnx::TensorProto::EXTERNAL;
}

int64_t NumElements(const onnx::TensorProto& t) {
  int64_t n = 1;
  for (int64_t d : t.dims()) n *= d;
  return n;
}

// float32 tensor -> doubles (numpy_helper.to_array(...).astype(np.float64)).
std::vector<double> ReadFloat32(const onnx::TensorProto& t) {
  if (HasExternalData(t)) {
    throw std::runtime_error("tensor '" + t.name() +
                             "' uses external data; load it first");
  }
  const int64_t n = NumElements(t);
  std::vector<double> out(static_cast<size_t>(n));
  if (t.has_raw_data()) {
    if (t.raw_data().size() != static_cast<size_t>(n) * 4) {
      throw std::runtime_error("tensor '" + t.name() +
                               "' raw_data size mismatch");
    }
    for (int64_t i = 0; i < n; ++i) {
      float f;
      std::memcpy(&f, t.raw_data().data() + i * 4, 4);
      out[static_cast<size_t>(i)] = f;
    }
  } else {
    if (t.float_data_size() != n) {
      throw std::runtime_error("tensor '" + t.name() +
                               "' float_data size mismatch");
    }
    for (int64_t i = 0; i < n; ++i)
      out[static_cast<size_t>(i)] = t.float_data(i);
  }
  return out;
}

// numpy_helper.from_array(arr.astype(np.float32), name) into `t`, keeping
// `dims`: a fresh TensorProto holding only name, dims, type and raw_data.
void WriteFloat32(onnx::TensorProto* t, const std::vector<int64_t>& dims,
                  const std::vector<double>& values) {
  const std::string name = t->name();
  t->Clear();
  t->set_name(name);
  for (int64_t d : dims) t->add_dims(d);
  t->set_data_type(onnx::TensorProto::FLOAT);
  std::string raw(values.size() * 4, '\0');
  for (size_t i = 0; i < values.size(); ++i) {
    const float f = static_cast<float>(values[i]);
    std::memcpy(&raw[i * 4], &f, 4);
  }
  t->set_raw_data(std::move(raw));
}

// Elements of a 4-bit tensor, as int32: INT4 sign-extended to [-8, 7], UINT4
// in [0, 15]. Both raw_data and int32_data hold the packed bytes, element 2i
// in the low nibble.
std::optional<std::vector<int32_t>> ReadInt4(const onnx::TensorProto& t) {
  if (HasExternalData(t)) return std::nullopt;
  const bool is_signed = t.data_type() == onnx::TensorProto::INT4;
  const int64_t n = NumElements(t);
  std::vector<uint8_t> packed;
  if (t.has_raw_data()) {
    packed.assign(t.raw_data().begin(), t.raw_data().end());
  } else {
    for (int32_t v : t.int32_data()) packed.push_back(static_cast<uint8_t>(v));
  }
  if (packed.size() < static_cast<size_t>((n + 1) / 2)) return std::nullopt;
  std::vector<int32_t> out(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) {
    const uint8_t byte = packed[static_cast<size_t>(i / 2)];
    int32_t v = (i % 2 == 0) ? (byte & 0x0F) : (byte >> 4);
    if (is_signed && v >= 8) v -= 16;
    out[static_cast<size_t>(i)] = v;
  }
  return out;
}

// The raw little-endian element bytes of a FLOAT/FLOAT16/BFLOAT16 tensor.
std::optional<std::string> ReadFloatishBytes(const onnx::TensorProto& t,
                                             size_t elem_size) {
  if (HasExternalData(t)) return std::nullopt;
  const size_t n = static_cast<size_t>(NumElements(t));
  if (t.has_raw_data()) {
    if (t.raw_data().size() != n * elem_size) return std::nullopt;
    return t.raw_data();
  }
  std::string out(n * elem_size, '\0');
  if (t.data_type() == onnx::TensorProto::FLOAT) {
    if (static_cast<size_t>(t.float_data_size()) != n) return std::nullopt;
    for (size_t i = 0; i < n; ++i) {
      const float f = t.float_data(static_cast<int>(i));
      std::memcpy(&out[i * 4], &f, 4);
    }
  } else {
    // FLOAT16 / BFLOAT16 store one uint16 bit pattern per int32_data entry.
    if (static_cast<size_t>(t.int32_data_size()) != n) return std::nullopt;
    for (size_t i = 0; i < n; ++i) {
      const uint16_t bits =
          static_cast<uint16_t>(t.int32_data(static_cast<int>(i)));
      std::memcpy(&out[i * 2], &bits, 2);
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// DecomposeBitwiseXor (bitwise_decompose.py)

bool IsIntegerElemType(int32_t t) {
  switch (t) {
    case onnx::TensorProto::UINT8:
    case onnx::TensorProto::INT8:
    case onnx::TensorProto::UINT16:
    case onnx::TensorProto::INT16:
    case onnx::TensorProto::UINT32:
    case onnx::TensorProto::INT32:
    case onnx::TensorProto::UINT64:
    case onnx::TensorProto::INT64:
      return true;
    default:
      return false;
  }
}

// bitwise_decompose._elem_types.
std::unordered_map<std::string, int32_t> ElemTypes(const onnx::GraphProto& g) {
  std::unordered_map<std::string, int32_t> types;
  auto add_values = [&](const auto& values) {
    for (const auto& v : values) {
      const int32_t et = v.type().tensor_type().elem_type();
      if (et != 0) types[v.name()] = et;
    }
  };
  add_values(g.value_info());
  add_values(g.input());
  add_values(g.output());
  for (const auto& t : g.initializer()) types[t.name()] = t.data_type();
  static const std::set<std::string> kSameType = {
      "BitwiseXor", "BitwiseAnd", "BitwiseOr", "Not", "Neg", "Abs", "Identity"};
  for (const auto& node : g.node()) {
    for (const auto& name : node.output()) {
      if (name.empty() || types.count(name) != 0) continue;
      if (kSameType.count(node.op_type()) != 0 && node.input_size() > 0) {
        const auto it = types.find(node.input(0));
        if (it != types.end()) types[name] = it->second;
      }
    }
  }
  return types;
}

}  // namespace

onnx::ModelProto DecomposeBitwiseXor(const onnx::ModelProto& model,
                                     bool* changed) {
  if (changed != nullptr) *changed = false;
  const auto is_xor = [](const onnx::NodeProto& n) {
    return n.op_type() == "BitwiseXor" && IsDefaultDomain(n.domain());
  };
  if (std::none_of(model.graph().node().begin(), model.graph().node().end(),
                   is_xor)) {
    return model;
  }
  onnx::ModelProto out = model;
  onnx::GraphProto* graph = out.mutable_graph();
  const auto types = ElemTypes(*graph);
  auto used = UsedNames(*graph);
  FreshNamer namer(&used);
  std::vector<onnx::NodeProto> new_nodes;
  std::vector<std::pair<std::string, std::string>> derived;  // name, source
  bool rewritten = false;

  for (const auto& node : graph->node()) {
    if (!is_xor(node)) {
      new_nodes.push_back(node);
      continue;
    }
    bool integer = true;
    for (int i = 0; i < std::min(2, node.input_size()); ++i) {
      const auto it = types.find(node.input(i));
      if (it == types.end() || !IsIntegerElemType(it->second)) integer = false;
    }
    if (!integer || node.input_size() != 2 || node.output_size() != 1 ||
        FindAttr(node, "direction") != nullptr || node.output(0).empty()) {
      new_nodes.push_back(node);
      continue;
    }
    const std::string& a = node.input(0);
    const std::string& b = node.input(1);
    const std::string& y = node.output(0);
    const std::string base = node.name().empty() ? y : node.name();
    const std::string or_name = namer.Fresh(base, "bor");
    const std::string and_name = namer.Fresh(base, "band");
    new_nodes.push_back(MakeNode("BitwiseOr", {a, b}, {or_name}, base + "_or"));
    new_nodes.push_back(
        MakeNode("BitwiseAnd", {a, b}, {and_name}, base + "_and"));
    new_nodes.push_back(MakeNode("Sub", {or_name, and_name}, {y}, base));
    derived.emplace_back(or_name, a);
    derived.emplace_back(and_name, b);
    rewritten = true;
  }
  if (!rewritten) return model;

  graph->clear_node();
  for (auto& n : new_nodes) *graph->add_node() = std::move(n);

  // _rebuild_value_info: later sources win (value_info < input < output).
  std::unordered_map<std::string, const onnx::ValueInfoProto*> by_name;
  for (const auto& v : graph->value_info()) by_name[v.name()] = &v;
  for (const auto& v : graph->input()) by_name[v.name()] = &v;
  for (const auto& v : graph->output()) by_name[v.name()] = &v;
  std::unordered_set<std::string> existing;
  for (const auto& v : graph->value_info()) existing.insert(v.name());
  std::vector<onnx::ValueInfoProto> added;
  for (const auto& d : derived) {
    const auto it = by_name.find(d.second);
    if (it == by_name.end() || existing.count(d.first) != 0) continue;
    onnx::ValueInfoProto v = *it->second;
    v.set_name(d.first);
    added.push_back(std::move(v));
  }
  for (auto& v : added) *graph->add_value_info() = std::move(v);
  if (changed != nullptr) *changed = true;
  return out;
}

// ---------------------------------------------------------------------------
// DecomposeEinsum (einsum_decompose.py, two-operand path)

namespace {

std::string EinsumEquation(const onnx::NodeProto& node) {
  const auto* a = FindAttr(node, "equation");
  if (a == nullptr) return "";
  std::string eq;
  for (char c : a->s()) {
    if (!std::isspace(static_cast<unsigned char>(c))) eq += c;
  }
  return eq;
}

bool IsLabelRun(const std::string& term) {
  if (term.empty()) return false;
  std::set<char> seen;
  for (char c : term) {
    if (c < 'a' || c > 'z' || !seen.insert(c).second) return false;
  }
  return true;
}

std::set<char> Labels(const std::string& s) { return {s.begin(), s.end()}; }

bool Contains(const std::set<char>& s, char c) { return s.count(c) != 0; }

struct MatMulParts {
  char m;
  char n;
  std::string batch_seq;  // batch ++ broadcast axes, MatMul order
  std::vector<int64_t> perm1;
  std::vector<int64_t> perm2;
};

// einsum_decompose._matmul_parts.
std::optional<MatMulParts> EinsumMatMulParts(const std::string& term1,
                                             const std::string& term2,
                                             const std::string& out) {
  if (!IsLabelRun(term1) || !IsLabelRun(term2) || !IsLabelRun(out)) {
    return std::nullopt;
  }
  const auto left = Labels(term1), right = Labels(term2), result = Labels(out);
  std::vector<char> contracted;
  for (char c : left) {
    if (Contains(right, c) && !Contains(result, c)) contracted.push_back(c);
  }
  if (contracted.size() != 1) return std::nullopt;
  const char k = contracted[0];

  std::set<char> m_only, n_only;
  for (char c : left) {
    if (!Contains(right, c) && Contains(result, c)) m_only.insert(c);
  }
  for (char c : right) {
    if (!Contains(left, c) && Contains(result, c)) n_only.insert(c);
  }
  char m, n;
  if (m_only.size() != 1 || n_only.size() != 1) {
    std::vector<char> m_cands, n_cands;
    for (char c : term1) {
      if (Contains(m_only, c)) m_cands.push_back(c);
    }
    for (char c : term2) {
      if (Contains(n_only, c)) n_cands.push_back(c);
    }
    if (m_cands.empty() || n_cands.empty()) return std::nullopt;
    const auto pos1 = static_cast<long>(term1.find(k));
    const auto pos2 = static_cast<long>(term2.find(k));
    // min() keeps the first of equal keys, as Python's does.
    auto key1 = [&](char c) {
      const long i = static_cast<long>(term1.find(c));
      return std::make_pair(std::labs(i - pos1), -i);
    };
    auto key2 = [&](char c) {
      const long i = static_cast<long>(term2.find(c));
      return std::make_pair(std::labs(i - pos2), i);
    };
    m = m_cands[0];
    for (char c : m_cands) {
      if (key1(c) < key1(m)) m = c;
    }
    n = n_cands[0];
    for (char c : n_cands) {
      if (key2(c) < key2(n)) n = c;
    }
  } else {
    m = *m_only.begin();
    n = *n_only.begin();
  }
  if (!Contains(left, m) || !Contains(right, n)) return std::nullopt;

  std::set<char> batch;
  for (char c : left) {
    if (Contains(right, c) && Contains(result, c)) batch.insert(c);
  }
  // left - {m} - {k} - batch - (result & left)
  for (char c : left) {
    if (c != m && c != k && !Contains(batch, c) && !Contains(result, c)) {
      return std::nullopt;
    }
  }
  for (char c : right) {
    if (c != n && c != k && !Contains(batch, c) && !Contains(result, c)) {
      return std::nullopt;
    }
  }
  for (char c : result) {
    if (!Contains(batch, c) && c != m && c != n && !Contains(left, c) &&
        !Contains(right, c)) {
      return std::nullopt;
    }
  }
  std::string batch_seq, batch_seq2, out_batch;
  for (char c : term1) {
    if (Contains(batch, c)) batch_seq += c;
  }
  for (char c : term2) {
    if (Contains(batch, c)) batch_seq2 += c;
  }
  if (batch_seq != batch_seq2) return std::nullopt;
  for (char c : out) {
    if (Contains(batch, c)) out_batch += c;
  }
  {
    std::string a = batch_seq, b = out_batch;
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    if (a != b) return std::nullopt;
  }
  std::string bcast1, bcast2;
  for (char c : term1) {
    if (Contains(result, c) && !Contains(batch, c) && c != m) bcast1 += c;
  }
  for (char c : term2) {
    if (Contains(result, c) && !Contains(batch, c) && c != n) bcast2 += c;
  }
  std::string bcast = bcast1;
  for (char c : bcast2) {
    if (bcast1.find(c) == std::string::npos) bcast += c;
  }

  auto operand_perm =
      [&](const std::string& term, const std::string& own,
          const std::string& matrix) -> std::optional<std::vector<int64_t>> {
    for (char c : bcast) {
      if (term.find(c) == std::string::npos && term.size() != 2) {
        return std::nullopt;
      }
    }
    std::vector<int64_t> perm;
    for (char c : batch_seq + own + matrix) {
      const auto i = term.find(c);
      if (i == std::string::npos) return std::nullopt;
      perm.push_back(static_cast<int64_t>(i));
    }
    return perm;
  };
  auto perm1 = operand_perm(term1, bcast1, std::string{m, k});
  auto perm2 = operand_perm(term2, bcast2, std::string{k, n});
  if (!perm1 || !perm2) return std::nullopt;
  return MatMulParts{m, n, batch_seq + bcast, *perm1, *perm2};
}

bool IsIdentityPerm(const std::vector<int64_t>& perm) {
  for (size_t i = 0; i < perm.size(); ++i) {
    if (perm[i] != static_cast<int64_t>(i)) return false;
  }
  return true;
}

// einsum_decompose._rewrite_einsum.
std::optional<std::vector<onnx::NodeProto>> RewriteEinsum(
    const onnx::NodeProto& node, FreshNamer* namer) {
  const std::string eq = EinsumEquation(node);
  const auto arrow = eq.find("->");
  if (arrow == std::string::npos ||
      eq.find("->", arrow + 1) != std::string::npos) {
    return std::nullopt;
  }
  const std::string lhs = eq.substr(0, arrow), out = eq.substr(arrow + 2);
  const auto comma = lhs.find(',');
  if (comma == std::string::npos ||
      lhs.find(',', comma + 1) != std::string::npos) {
    return std::nullopt;  // not exactly two terms
  }
  if (node.input_size() < 2) return std::nullopt;
  const auto parts =
      EinsumMatMulParts(lhs.substr(0, comma), lhs.substr(comma + 1), out);
  if (!parts) return std::nullopt;
  const std::string mm_out = parts->batch_seq + parts->m + parts->n;
  std::optional<std::vector<int64_t>> out_perm;
  if (mm_out != out) {
    std::vector<int64_t> p;
    for (char c : out) p.push_back(static_cast<int64_t>(mm_out.find(c)));
    out_perm = p;
  }
  const std::string base =
      !node.name().empty()
          ? node.name()
          : (node.output_size() > 0 ? node.output(0) : node.op_type());
  std::vector<onnx::NodeProto> nodes;
  auto operand = [&](const std::string& source,
                     const std::vector<int64_t>& perm,
                     const std::string& tag) -> std::string {
    if (IsIdentityPerm(perm)) return source;
    const std::string name = namer->Fresh(base, tag);
    auto t = MakeNode("Transpose", {source}, {name});
    *t.add_attribute() = MakeIntsAttr("perm", perm);
    nodes.push_back(std::move(t));
    return name;
  };
  const std::string a = operand(node.input(0), parts->perm1, "einsum_a");
  const std::string b = operand(node.input(1), parts->perm2, "einsum_b");
  std::vector<std::string> outputs(node.output().begin(), node.output().end());
  if (!out_perm) {
    nodes.push_back(MakeNode("MatMul", {a, b}, outputs));
  } else {
    const std::string mm = namer->Fresh(base, "einsum_mm");
    nodes.push_back(MakeNode("MatMul", {a, b}, {mm}));
    auto t = MakeNode("Transpose", {mm}, outputs);
    *t.add_attribute() = MakeIntsAttr("perm", *out_perm);
    nodes.push_back(std::move(t));
  }
  return nodes;
}

}  // namespace

onnx::ModelProto DecomposeEinsum(const onnx::ModelProto& model, bool* changed) {
  if (changed != nullptr) *changed = false;
  const auto is_einsum = [](const onnx::NodeProto& n) {
    return n.op_type() == "Einsum" && IsDefaultDomain(n.domain());
  };
  if (std::none_of(model.graph().node().begin(), model.graph().node().end(),
                   is_einsum)) {
    return model;
  }
  onnx::ModelProto out = model;
  auto used = UsedNames(out.graph());
  FreshNamer namer(&used);
  std::vector<onnx::NodeProto> new_nodes;
  bool rewritten = false;
  for (const auto& node : out.graph().node()) {
    if (is_einsum(node)) {
      auto replacement = RewriteEinsum(node, &namer);
      if (replacement) {
        for (auto& n : *replacement) new_nodes.push_back(std::move(n));
        rewritten = true;
        continue;
      }
    }
    new_nodes.push_back(node);
  }
  if (!rewritten) return model;
  auto* graph = out.mutable_graph();
  graph->clear_node();
  for (auto& n : new_nodes) *graph->add_node() = std::move(n);
  if (changed != nullptr) *changed = true;
  return out;
}

// ---------------------------------------------------------------------------
// FuseDequantizeMatMulNBits (dequantize_matmul_nbits.py)

namespace {

struct NBitsWeight {
  // Row-major [N, K] / [N, nb] unsigned 4-bit codes and zero points.
  std::vector<uint8_t> codes_nk;
  std::vector<uint8_t> zp_nb;
  bool zp_all_eight = true;
  // Scales as [N * nb] (s.T flattened), raw element bytes of `scale_type`.
  std::string scales;
  int32_t scale_type = 0;
  int64_t k = 0, n = 0, block = 0;
  std::string weight_name;
  std::pair<std::string, bool> key;
};

size_t FloatElemSize(int32_t t) {
  switch (t) {
    case onnx::TensorProto::FLOAT:
      return 4;
    case onnx::TensorProto::FLOAT16:
    case onnx::TensorProto::BFLOAT16:
      return 2;
    default:
      return 0;
  }
}

// MatMulNBits codes uint8 [N, nb, block/2] and packed zero points uint8
// [N * ceil(nb/2)] (dequantize_matmul_nbits.pack_matmul_nbits).
void PackMatMulNBits(const NBitsWeight& w, std::string* q, std::string* zpp) {
  const int64_t nb = (w.k + w.block - 1) / w.block;
  const int64_t half = w.block / 2;
  q->assign(static_cast<size_t>(w.n * nb * half), '\0');
  for (int64_t ni = 0; ni < w.n; ++ni) {
    for (int64_t b = 0; b < nb; ++b) {
      const uint8_t pad = w.zp_nb[static_cast<size_t>(ni * nb + b)];
      for (int64_t j = 0; j < half; ++j) {
        const int64_t k0 = b * w.block + 2 * j;
        const uint8_t lo =
            k0 < w.k ? w.codes_nk[static_cast<size_t>(ni * w.k + k0)] : pad;
        const uint8_t hi =
            k0 + 1 < w.k ? w.codes_nk[static_cast<size_t>(ni * w.k + k0 + 1)]
                         : pad;
        (*q)[static_cast<size_t>((ni * nb + b) * half + j)] =
            static_cast<char>((lo & 0x0F) | ((hi & 0x0F) << 4));
      }
    }
  }
  const int64_t zp_cols = (nb + 1) / 2;
  zpp->assign(static_cast<size_t>(w.n * zp_cols), '\0');
  for (int64_t ni = 0; ni < w.n; ++ni) {
    for (int64_t i = 0; i < zp_cols; ++i) {
      const int64_t b0 = 2 * i, b1 = 2 * i + 1;
      const uint8_t lo =
          b0 < nb ? w.zp_nb[static_cast<size_t>(ni * nb + b0)] : 8;
      const uint8_t hi =
          b1 < nb ? w.zp_nb[static_cast<size_t>(ni * nb + b1)] : 8;
      (*zpp)[static_cast<size_t>(ni * zp_cols + i)] =
          static_cast<char>((lo & 0x0F) | ((hi & 0x0F) << 4));
    }
  }
}

std::vector<int64_t> IntsAttr(const onnx::NodeProto& node,
                              const std::string& name) {
  const auto* a = FindAttr(node, name);
  if (a == nullptr) return {};
  return {a->ints().begin(), a->ints().end()};
}

}  // namespace

onnx::ModelProto FuseDequantizeMatMulNBits(const onnx::ModelProto& model,
                                           bool* changed) {
  if (changed != nullptr) *changed = false;
  onnx::ModelProto out = model;
  onnx::GraphProto* g = out.mutable_graph();

  std::unordered_map<std::string, const onnx::TensorProto*> inits;
  for (const auto& t : g->initializer()) inits[t.name()] = &t;
  std::unordered_map<std::string, const onnx::NodeProto*> producer;
  for (const auto& n : g->node()) {
    for (const auto& o : n.output()) producer[o] = &n;
  }
  auto cnst = [&](const std::string& name) -> const onnx::TensorProto* {
    const auto it = inits.find(name);
    return it == inits.end() ? nullptr : it->second;
  };

  auto weight = [&](const std::string& name) -> std::optional<NBitsWeight> {
    auto pit = producer.find(name);
    const onnx::NodeProto* t = pit == producer.end() ? nullptr : pit->second;
    bool transposed = false;
    if (t != nullptr && t->op_type() == "Transpose" &&
        IntsAttr(*t, "perm") == std::vector<int64_t>{1, 0}) {
      transposed = true;
      pit = t->input_size() > 0 ? producer.find(t->input(0)) : producer.end();
      t = pit == producer.end() ? nullptr : pit->second;
    }
    if (t == nullptr || t->op_type() != "DequantizeLinear" ||
        !IsDefaultDomain(t->domain()) || t->input_size() < 2) {
      return std::nullopt;
    }
    const onnx::TensorProto* w = cnst(t->input(0));
    const onnx::TensorProto* s = cnst(t->input(1));
    const bool has_z = t->input_size() > 2 && !t->input(2).empty();
    const onnx::TensorProto* z = has_z ? cnst(t->input(2)) : nullptr;
    if (w == nullptr || s == nullptr || (has_z && z == nullptr)) {
      return std::nullopt;
    }
    if ((w->data_type() != onnx::TensorProto::INT4 &&
         w->data_type() != onnx::TensorProto::UINT4) ||
        FloatElemSize(s->data_type()) == 0 || w->dims_size() != 2 ||
        s->dims_size() != 2) {
      return std::nullopt;
    }
    if (z != nullptr && z->data_type() != w->data_type()) return std::nullopt;
    const int64_t block = AttrInt(*t, "block_size", 0);
    int64_t axis = AttrInt(*t, "axis", 1);
    if (axis < 0) axis += 2;
    if (block < 16 || (block & (block - 1)) != 0 ||
        axis != (transposed ? 1 : 0)) {
      return std::nullopt;
    }
    // [K, N] (or [N, K] when transposed) codes; [nb, N] (or [N, nb]) scales.
    const int64_t d0 = w->dims(0), d1 = w->dims(1);
    const int64_t k = transposed ? d1 : d0;
    const int64_t n = transposed ? d0 : d1;
    const int64_t nb = (k + block - 1) / block;
    const int64_t s0 = transposed ? n : nb, s1 = transposed ? nb : n;
    if (s->dims(0) != s0 || s->dims(1) != s1) return std::nullopt;
    if (z != nullptr &&
        (z->dims_size() != 2 || z->dims(0) != s0 || z->dims(1) != s1)) {
      return std::nullopt;
    }
    const auto wv = ReadInt4(*w);
    if (!wv) return std::nullopt;
    std::optional<std::vector<int32_t>> zv;
    if (z != nullptr) {
      zv = ReadInt4(*z);
      if (!zv) return std::nullopt;
    }
    const size_t es = FloatElemSize(s->data_type());
    const auto sv = ReadFloatishBytes(*s, es);
    if (!sv) return std::nullopt;

    const int32_t offset = w->data_type() == onnx::TensorProto::INT4 ? 8 : 0;
    NBitsWeight r;
    r.k = k;
    r.n = n;
    r.block = block;
    r.scale_type = s->data_type();
    r.weight_name = t->input(0);
    r.key = {t->output(0), transposed};
    r.codes_nk.resize(static_cast<size_t>(n * k));
    r.zp_nb.resize(static_cast<size_t>(n * nb));
    r.scales.assign(static_cast<size_t>(n * nb) * es, '\0');
    for (int64_t ni = 0; ni < n; ++ni) {
      for (int64_t ki = 0; ki < k; ++ki) {
        const int64_t src = transposed ? ni * k + ki : ki * n + ni;
        r.codes_nk[static_cast<size_t>(ni * k + ki)] =
            static_cast<uint8_t>((*wv)[static_cast<size_t>(src)] + offset);
      }
      for (int64_t b = 0; b < nb; ++b) {
        const int64_t src = transposed ? ni * nb + b : b * n + ni;
        const int32_t zz = zv ? (*zv)[static_cast<size_t>(src)] : 0;
        const auto zp = static_cast<uint8_t>(zz + offset);
        r.zp_nb[static_cast<size_t>(ni * nb + b)] = zp;
        if (zp != 8) r.zp_all_eight = false;
        std::memcpy(&r.scales[static_cast<size_t>(ni * nb + b) * es],
                    sv->data() + static_cast<size_t>(src) * es, es);
      }
    }
    return r;
  };

  std::map<std::pair<std::string, bool>, std::vector<std::string>> packed;
  std::vector<onnx::TensorProto> new_inits;
  bool used_ms = false;
  std::vector<onnx::NodeProto> new_nodes;
  for (const auto& node : g->node()) {
    std::optional<NBitsWeight> m;
    if (node.op_type() == "MatMul" && IsDefaultDomain(node.domain()) &&
        node.input_size() >= 2) {
      m = weight(node.input(1));
    }
    if (!m) {
      new_nodes.push_back(node);
      continue;
    }
    if (packed.count(m->key) == 0) {
      const std::string base = m->weight_name + "_nbits";
      std::vector<std::string> names = {base, base + "_scales"};
      std::string q, zpp;
      PackMatMulNBits(*m, &q, &zpp);
      const int64_t nb = (m->k + m->block - 1) / m->block;
      onnx::TensorProto qt;
      qt.set_name(names[0]);
      qt.set_data_type(onnx::TensorProto::UINT8);
      qt.add_dims(m->n);
      qt.add_dims(nb);
      qt.add_dims(m->block / 2);
      qt.set_raw_data(q);
      new_inits.push_back(std::move(qt));
      onnx::TensorProto st;
      st.set_name(names[1]);
      st.set_data_type(m->scale_type);
      st.add_dims(m->n * nb);
      st.set_raw_data(m->scales);
      new_inits.push_back(std::move(st));
      if (!m->zp_all_eight) {
        names.push_back(base + "_zp");
        onnx::TensorProto zt;
        zt.set_name(names[2]);
        zt.set_data_type(onnx::TensorProto::UINT8);
        zt.add_dims(static_cast<int64_t>(zpp.size()));
        zt.set_raw_data(zpp);
        new_inits.push_back(std::move(zt));
      }
      packed[m->key] = names;
    }
    std::vector<std::string> inputs = {node.input(0)};
    for (const auto& nm : packed[m->key]) inputs.push_back(nm);
    onnx::NodeProto mm = MakeNode("MatMulNBits", inputs,
                                  {node.output().begin(), node.output().end()},
                                  node.name(), "com.microsoft");
    // helper.make_node sorts keyword attributes: K, N, bits, block_size.
    *mm.add_attribute() = MakeIntAttr("K", m->k);
    *mm.add_attribute() = MakeIntAttr("N", m->n);
    *mm.add_attribute() = MakeIntAttr("bits", 4);
    *mm.add_attribute() = MakeIntAttr("block_size", m->block);
    new_nodes.push_back(std::move(mm));
    used_ms = true;
  }
  if (!used_ms) return out;

  g->clear_node();
  for (auto& n : new_nodes) *g->add_node() = std::move(n);
  for (auto& t : new_inits) *g->add_initializer() = std::move(t);

  // Names read by the graph's nodes, its outputs and (one level of) control
  // flow subgraphs.
  auto read_names = [&]() {
    std::unordered_set<std::string> read;
    for (const auto& n : g->node()) {
      for (const auto& i : n.input()) read.insert(i);
      for (const auto& a : n.attribute()) {
        if (a.type() == onnx::AttributeProto::GRAPH) {
          for (const auto& sn : a.g().node()) {
            for (const auto& i : sn.input()) read.insert(i);
          }
        } else if (a.type() == onnx::AttributeProto::GRAPHS) {
          for (const auto& sg : a.graphs()) {
            for (const auto& sn : sg.node()) {
              for (const auto& i : sn.input()) read.insert(i);
            }
          }
        }
      }
    }
    for (const auto& o : g->output()) read.insert(o.name());
    return read;
  };
  // Drop the DequantizeLinear / Transpose nodes nothing reads any more.
  while (true) {
    const auto read = read_names();
    std::vector<onnx::NodeProto> keep;
    bool removed = false;
    for (const auto& n : g->node()) {
      const bool candidate =
          n.op_type() == "DequantizeLinear" || n.op_type() == "Transpose";
      const bool live =
          std::any_of(n.output().begin(), n.output().end(),
                      [&](const std::string& o) { return read.count(o) != 0; });
      if (candidate && !live) {
        removed = true;
      } else {
        keep.push_back(n);
      }
    }
    if (!removed) break;
    g->clear_node();
    for (auto& n : keep) *g->add_node() = std::move(n);
  }
  // Drop initializers nothing reads. Unlike the Python original this also
  // counts reads from control-flow subgraphs, so an initializer only a
  // subgraph uses is kept rather than leaving a dangling reference.
  {
    const auto read = read_names();
    std::vector<onnx::TensorProto> keep;
    for (const auto& t : g->initializer()) {
      if (read.count(t.name()) != 0) keep.push_back(t);
    }
    if (static_cast<int>(keep.size()) != g->initializer_size()) {
      g->clear_initializer();
      for (auto& t : keep) *g->add_initializer() = std::move(t);
    }
  }
  {
    std::unordered_set<std::string> defined;
    for (const auto& t : g->initializer()) defined.insert(t.name());
    for (const auto& n : g->node()) {
      for (const auto& o : n.output()) defined.insert(o);
    }
    for (const auto& i : g->input()) defined.insert(i.name());
    std::vector<onnx::ValueInfoProto> vi;
    for (const auto& v : g->value_info()) {
      if (defined.count(v.name()) != 0) vi.push_back(v);
    }
    g->clear_value_info();
    for (auto& v : vi) *g->add_value_info() = std::move(v);
  }
  if (std::none_of(out.opset_import().begin(), out.opset_import().end(),
                   [](const onnx::OperatorSetIdProto& o) {
                     return o.domain() == "com.microsoft";
                   })) {
    auto* op = out.add_opset_import();
    op->set_domain("com.microsoft");
    op->set_version(1);
  }
  if (changed != nullptr) *changed = true;
  return out;
}

// ---------------------------------------------------------------------------
// EqualizeLinearLayers (quark_cle.py)

namespace {

// (in_axis, out_axis) of a MatMul/Gemm constant weight
// (quark_cle._weight_axes).
std::optional<std::pair<int, int>> WeightAxes(const onnx::NodeProto& n) {
  if (n.op_type() == "MatMul") return std::make_pair(0, 1);
  if (n.op_type() == "Gemm") {
    if (AttrInt(n, "transA", 0) != 0) return std::nullopt;
    return AttrInt(n, "transB", 0) != 0 ? std::make_pair(1, 0)
                                        : std::make_pair(0, 1);
  }
  return std::nullopt;
}

double Median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  if (n == 0) return std::nan("");
  return n % 2 == 1 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

// quark_cle._head_ranges: `w` is [out, in] row-major.
std::vector<double> HeadRanges(const std::vector<double>& w, int64_t out_ch,
                               int64_t in_ch, const std::vector<double>* bias) {
  std::vector<double> r(static_cast<size_t>(out_ch), 0.0);
  auto at = [&](const std::vector<double>& m, int64_t c, int64_t i) {
    return m[static_cast<size_t>(c * in_ch + i)];
  };
  if (bias == nullptr) {
    for (int64_t c = 0; c < out_ch; ++c) {
      for (int64_t i = 0; i < in_ch; ++i) {
        r[static_cast<size_t>(c)] =
            std::max(r[static_cast<size_t>(c)], std::fabs(at(w, c, i)));
      }
    }
    return r;
  }
  std::vector<double> bias_col = *bias;
  std::vector<double> wc = w;
  const bool any_zero =
      std::any_of(wc.begin(), wc.end(), [](double x) { return x == 0.0; });
  if (any_zero) {
    for (int64_t c = 0; c < out_ch; ++c) {
      bool any_nz = false, all_nz = true;
      double min_abs_nz = 0.0;
      bool first = true;
      for (int64_t i = 0; i < in_ch; ++i) {
        const double x = at(wc, c, i);
        if (x != 0.0) {
          any_nz = true;
          if (first || std::fabs(x) < min_abs_nz) min_abs_nz = std::fabs(x);
          first = false;
        } else {
          all_nz = false;
        }
      }
      if (!any_nz) {
        bias_col[static_cast<size_t>(c)] = 0.0;
        for (int64_t i = 0; i < in_ch; ++i) {
          wc[static_cast<size_t>(c * in_ch + i)] = 1e-7;
        }
      } else if (!all_nz) {
        for (int64_t i = 0; i < in_ch; ++i) {
          double& x = wc[static_cast<size_t>(c * in_ch + i)];
          if (x == 0.0) x = -min_abs_nz;
        }
      }
    }
  }
  for (double& x : wc) {
    if (std::fabs(x) < 1e-7) x = 1e-7;
  }
  std::vector<double> factor(wc.size());
  double sum = 0.0, wc_absmax = 0.0;
  for (int64_t c = 0; c < out_ch; ++c) {
    for (int64_t i = 0; i < in_ch; ++i) {
      const size_t idx = static_cast<size_t>(c * in_ch + i);
      factor[idx] =
          std::fabs(bias_col[static_cast<size_t>(c)]) / std::fabs(wc[idx]);
      sum += factor[idx];
      wc_absmax = std::max(wc_absmax, std::fabs(wc[idx]));
    }
  }
  const double mean =
      factor.empty() ? std::nan("") : sum / static_cast<double>(factor.size());
  const double median = Median(factor);
  double bmax = 0.0;
  for (double b : *bias) bmax = std::max(bmax, std::fabs(b));
  double shrink;
  if (bmax < 10 && bmax / wc_absmax < 20) {
    shrink = (median > 100 || mean > 1000) ? 5 : 2;
  } else if (median > 30 || mean > 500) {
    shrink = 20;
  } else if (median > 15 || mean > 100) {
    shrink = 10;
  } else {
    shrink = 5;
  }
  for (int64_t c = 0; c < out_ch; ++c) {
    double m = std::fabs(bias_col[static_cast<size_t>(c)] / shrink);
    for (int64_t i = 0; i < in_ch; ++i) m = std::max(m, std::fabs(at(w, c, i)));
    r[static_cast<size_t>(c)] = m;
  }
  return r;
}

}  // namespace

onnx::ModelProto EqualizeLinearLayers(const onnx::ModelProto& model,
                                      int64_t steps, double tolerance,
                                      double weight_threshold, bool* changed) {
  if (changed != nullptr) *changed = false;
  onnx::ModelProto m = model;
  onnx::GraphProto* g = m.mutable_graph();
  std::unordered_map<std::string, onnx::TensorProto*> inits;
  for (auto& t : *g->mutable_initializer()) inits[t.name()] = &t;
  std::unordered_map<std::string, std::vector<const onnx::NodeProto*>>
      consumers;
  for (const auto& n : g->node()) {
    for (const auto& x : n.input()) consumers[x].push_back(&n);
  }
  std::unordered_set<std::string> graph_outputs;
  for (const auto& o : g->output()) graph_outputs.insert(o.name());

  auto init = [&](const std::string& name) -> onnx::TensorProto* {
    const auto it = inits.find(name);
    return it == inits.end() ? nullptr : it->second;
  };
  auto weight_of = [&](const onnx::NodeProto& n) -> std::optional<std::string> {
    if (!WeightAxes(n) || n.input_size() < 2) return std::nullopt;
    const auto* t = init(n.input(1));
    if (t == nullptr || t->data_type() != onnx::TensorProto::FLOAT ||
        t->dims_size() != 2) {
      return std::nullopt;
    }
    return n.input(1);
  };
  auto bias_of = [](const onnx::NodeProto& n) -> std::optional<std::string> {
    if (n.op_type() == "Gemm" && n.input_size() > 2 && !n.input(2).empty()) {
      return n.input(2);
    }
    return std::nullopt;
  };

  static const std::set<std::string> kHomogeneous = {"Relu", "LeakyRelu",
                                                     "PRelu"};
  std::vector<std::pair<const onnx::NodeProto*, const onnx::NodeProto*>> pairs;
  for (const auto& n1 : g->node()) {
    if (!weight_of(n1) || n1.output_size() == 0) continue;
    const auto b = bias_of(n1);
    if (b) {
      const auto* bt = init(*b);
      if (bt == nullptr || bt->data_type() != onnx::TensorProto::FLOAT ||
          bt->dims_size() != 1) {
        continue;
      }
    }
    const onnx::NodeProto* cur = &n1;
    while (true) {
      const auto cit = consumers.find(cur->output(0));
      if (cit == consumers.end() || cit->second.size() != 1 ||
          graph_outputs.count(cur->output(0)) != 0) {
        break;
      }
      const onnx::NodeProto* c = cit->second[0];
      if (kHomogeneous.count(c->op_type()) != 0 && c->input_size() > 0 &&
          c->input(0) == cur->output(0)) {
        if (c->op_type() == "PRelu") {  // slope must be channel-independent
          const auto* s = c->input_size() > 1 ? init(c->input(1)) : nullptr;
          if (s == nullptr || s->data_type() != onnx::TensorProto::FLOAT ||
              NumElements(*s) != 1) {
            break;
          }
        }
        if (c->output_size() == 0) break;
        cur = c;
        continue;
      }
      if (weight_of(*c) && c->input(0) == cur->output(0)) {
        pairs.emplace_back(&n1, c);
      }
      break;
    }
  }
  if (pairs.empty()) return m;

  std::unordered_map<std::string, int64_t> uses;
  for (const auto& n : g->node()) {
    for (const auto& x : n.input()) ++uses[x];
  }
  {
    decltype(pairs) kept;
    for (const auto& p : pairs) {
      if (uses[*weight_of(*p.first)] == 1 && uses[*weight_of(*p.second)] == 1) {
        kept.push_back(p);
      }
    }
    pairs = std::move(kept);
  }
  if (pairs.empty()) return m;
  // Quark's visiting order (quark_cle.py builds it with list.insert(-1, ...)):
  // every pair in order, then the first pair once more.
  auto order = pairs;
  order.push_back(pairs.front());

  auto dims_of = [&](const std::string& name) {
    const auto* t = init(name);
    return std::vector<int64_t>(t->dims().begin(), t->dims().end());
  };
  const int64_t limit = steps >= 0 ? steps : 20;
  bool any_write = false;
  for (int64_t step = 0; step < limit; ++step) {
    double worst = 0.0;
    for (const auto& pr : order) {
      const std::string w1n = *weight_of(*pr.first);
      const std::string w2n = *weight_of(*pr.second);
      const auto d1 = dims_of(w1n), d2 = dims_of(w2n);
      const auto w1 = ReadFloat32(*init(w1n));
      const auto w2 = ReadFloat32(*init(w2n));
      const auto axes1 = *WeightAxes(*pr.first);
      const int in1 = axes1.first, out1 = axes1.second;
      const int in2 = WeightAxes(*pr.second)->first;
      const int64_t channels = d1[static_cast<size_t>(out1)];
      if (channels != d2[static_cast<size_t>(in2)]) continue;
      const auto b = bias_of(*pr.first);
      std::optional<std::vector<double>> bias;
      if (b) {
        bias = ReadFloat32(*init(*b));
        if (static_cast<int64_t>(bias->size()) != channels) continue;
      }
      // w1 moved to [out, in].
      const int64_t in_ch = d1[static_cast<size_t>(in1)];
      std::vector<double> w1_oi(static_cast<size_t>(channels * in_ch));
      for (int64_t c = 0; c < channels; ++c) {
        for (int64_t i = 0; i < in_ch; ++i) {
          const int64_t src = out1 == 0 ? c * d1[1] + i : i * d1[1] + c;
          w1_oi[static_cast<size_t>(c * in_ch + i)] =
              w1[static_cast<size_t>(src)];
        }
      }
      const auto r1 =
          HeadRanges(w1_oi, channels, in_ch, bias ? &*bias : nullptr);
      // r2: |w2| max over the axis other than in2, per in2 channel.
      std::vector<double> r2(static_cast<size_t>(channels), 0.0);
      for (int64_t r = 0; r < d2[0]; ++r) {
        for (int64_t c = 0; c < d2[1]; ++c) {
          const int64_t ch = in2 == 0 ? r : c;
          double& slot = r2[static_cast<size_t>(ch)];
          slot =
              std::max(slot, std::fabs(w2[static_cast<size_t>(r * d2[1] + c)]));
        }
      }
      std::vector<double> s(static_cast<size_t>(channels), 1.0);
      for (int64_t c = 0; c < channels; ++c) {
        const double a = r1[static_cast<size_t>(c)],
                     bb = r2[static_cast<size_t>(c)];
        if (a > 0 && bb > 0 && a + bb >= weight_threshold) {
          s[static_cast<size_t>(c)] = std::sqrt(a / bb);
        }
        worst = std::max(worst, std::fabs(s[static_cast<size_t>(c)] - 1.0));
      }
      std::vector<double> nw1 = w1, nw2 = w2;
      for (int64_t r = 0; r < d1[0]; ++r) {
        for (int64_t c = 0; c < d1[1]; ++c) {
          const int64_t ch = out1 == 0 ? r : c;
          nw1[static_cast<size_t>(r * d1[1] + c)] /= s[static_cast<size_t>(ch)];
        }
      }
      for (int64_t r = 0; r < d2[0]; ++r) {
        for (int64_t c = 0; c < d2[1]; ++c) {
          const int64_t ch = in2 == 0 ? r : c;
          nw2[static_cast<size_t>(r * d2[1] + c)] *= s[static_cast<size_t>(ch)];
        }
      }
      WriteFloat32(init(w1n), d1, nw1);
      WriteFloat32(init(w2n), d2, nw2);
      if (b) {
        std::vector<double> nb = *bias;
        for (int64_t c = 0; c < channels; ++c) {
          nb[static_cast<size_t>(c)] /= s[static_cast<size_t>(c)];
        }
        WriteFloat32(init(*b), dims_of(*b), nb);
      }
      any_write = true;
    }
    if (steps < 0 && worst < tolerance) break;
  }
  if (changed != nullptr) *changed = any_write;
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

}  // namespace

void RegisterPortedPasses() {
  {
    PassInfo p;
    p.name = "decompose_bitwise_xor";
    p.category = "legalization";
    p.description =
        "Rewrites integer BitwiseXor as (a | b) - (a & b) (BitwiseOr, "
        "BitwiseAnd, Sub) for backends with no XOR kernel. Exact for every "
        "integer width. info: {changed}. Port of "
        "onnxsim/bitwise_decompose.py decompose_bitwise_xor.";
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m = DecomposeBitwiseXor(a.model(0), &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "decompose_einsum";
    p.category = "legalization";
    p.description =
        "Rewrites two-operand batched-matmul Einsum nodes (e.g. ij,jk->ik, "
        "bij,bjk->bik) into Transpose + MatMul (+ an output Transpose when "
        "the einsum's output order differs). Anything else is left in place. "
        "info: {changed}. Port of onnxsim/einsum_decompose.py decompose_einsum "
        "(its N-operand opt_einsum path remains Python-only).";
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m = DecomposeEinsum(a.model(0), &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "fuse_dequantize_matmul_nbits";
    p.category = "quantization";
    p.description =
        "Fuses an int4/uint4 block-quantized DequantizeLinear (+ optional "
        "Transpose) feeding MatMul into com.microsoft::MatMulNBits, repacking "
        "the existing codes, scales and zero points without re-quantizing. "
        "info: {changed}. Port of onnxsim/dequantize_matmul_nbits.py "
        "fuse_dequantize_matmul_nbits.";
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m = FuseDequantizeMatMulNBits(a.model(0), &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "equalize_linear_layers";
    p.category = "transform";
    p.description =
        "Cross-layer equalization for Gemm/constant-weight MatMul chains "
        "joined by Relu/LeakyRelu/PRelu (Quark's CLE rule, bias-aware), the "
        "fully-connected counterpart of cross_layer_equalize. info: "
        "{changed}. Port of onnxsim/quark_cle.py equalize_linear_layers.";
    p.options = {
        OptInt("steps", 1,
               "sweeps over all pairs; negative repeats until the scales "
               "settle (at most 20)"),
        OptFloat("tolerance", 1e-7, "convergence threshold when steps < 0"),
        OptFloat("weight_threshold", 0.5,
                 "channels whose two ranges sum to less than this are left "
                 "alone"),
    };
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m = EqualizeLinearLayers(a.model(0), a.GetInt("steps"),
                                    a.GetFloat("tolerance"),
                                    a.GetFloat("weight_threshold"), &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
}

}  // namespace onnxsim
