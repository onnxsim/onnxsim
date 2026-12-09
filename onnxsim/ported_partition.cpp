// SPDX-License-Identifier: Apache-2.0
//
// See ported_partition.h. Comments here note where the C++ mirrors a specific
// detail of the Python original that output parity depends on (dict/set
// iteration orders, numpy's random number generation and reduction order,
// numpy_helper's raw_data encoding, helper.make_* field presence).

#include "ported_partition.h"

#include <onnx/defs/schema.h>
#include <onnx/shape_inference/implementation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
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

// {a.name: a for a in node.attribute}: the LAST attribute of a name wins.
const onnx::AttributeProto* FindAttrLast(const onnx::NodeProto& node,
                                         const std::string& name) {
  const onnx::AttributeProto* found = nullptr;
  for (const auto& a : node.attribute()) {
    if (a.name() == name) found = &a;
  }
  return found;
}

float HalfToFloat(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x3ffu;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 127 - 15 + 1;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3ffu;
      bits = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 0x1f) {
    bits = sign | 0x7f800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

float BFloat16ToFloat(uint16_t h) {
  const uint32_t bits = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

// numpy_helper.to_array of a numeric tensor, as doubles. nullopt for element
// types this does not decode (and for external data).
std::optional<std::vector<double>> TensorAsDoubles(const onnx::TensorProto& t) {
  using TP = onnx::TensorProto;
  if (t.data_location() == TP::EXTERNAL) return std::nullopt;
  std::vector<double> out;
  const bool raw = t.has_raw_data();
  const std::string& r = t.raw_data();
  auto from_raw = [&](auto tag) {
    using T = decltype(tag);
    for (T v : DecodeLE<T>(r)) out.push_back(static_cast<double>(v));
  };
  switch (t.data_type()) {
    case TP::FLOAT:
      if (raw)
        from_raw(float{});
      else
        for (float v : t.float_data()) out.push_back(v);
      break;
    case TP::DOUBLE:
      if (raw)
        from_raw(double{});
      else
        for (double v : t.double_data()) out.push_back(v);
      break;
    case TP::FLOAT16:
    case TP::BFLOAT16: {
      auto conv = t.data_type() == TP::FLOAT16 ? HalfToFloat : BFloat16ToFloat;
      if (raw) {
        for (uint16_t v : DecodeLE<uint16_t>(r)) out.push_back(conv(v));
      } else {
        for (int32_t v : t.int32_data())
          out.push_back(conv(static_cast<uint16_t>(v)));
      }
      break;
    }
    case TP::INT8:
      if (raw)
        from_raw(int8_t{});
      else
        for (int32_t v : t.int32_data()) out.push_back(static_cast<int8_t>(v));
      break;
    case TP::UINT8:
    case TP::BOOL:
      if (raw)
        from_raw(uint8_t{});
      else
        for (int32_t v : t.int32_data()) out.push_back(static_cast<uint8_t>(v));
      break;
    case TP::INT16:
      if (raw)
        from_raw(int16_t{});
      else
        for (int32_t v : t.int32_data()) out.push_back(static_cast<int16_t>(v));
      break;
    case TP::UINT16:
      if (raw)
        from_raw(uint16_t{});
      else
        for (int32_t v : t.int32_data())
          out.push_back(static_cast<uint16_t>(v));
      break;
    case TP::INT32:
      if (raw)
        from_raw(int32_t{});
      else
        for (int32_t v : t.int32_data()) out.push_back(v);
      break;
    case TP::INT64:
      if (raw)
        from_raw(int64_t{});
      else
        for (int64_t v : t.int64_data()) out.push_back(static_cast<double>(v));
      break;
    case TP::UINT32:
      if (raw)
        from_raw(uint32_t{});
      else
        for (uint64_t v : t.uint64_data())
          out.push_back(static_cast<uint32_t>(v));
      break;
    case TP::UINT64:
      if (raw)
        from_raw(uint64_t{});
      else
        for (uint64_t v : t.uint64_data())
          out.push_back(static_cast<double>(v));
      break;
    default:
      return std::nullopt;
  }
  return out;
}

// ---------------------------------------------------------------------------
// graph_partition: device op tables and hazard checks

const std::set<std::string>& WebnnOps() {
  static const std::set<std::string> ops = {"Abs",
                                            "Add",
                                            "And",
                                            "ArgMax",
                                            "ArgMin",
                                            "AveragePool",
                                            "BatchNormalization",
                                            "Cast",
                                            "Ceil",
                                            "Clip",
                                            "Concat",
                                            "Constant",
                                            "Conv",
                                            "ConvTranspose",
                                            "Cos",
                                            "Div",
                                            "Elu",
                                            "Equal",
                                            "Erf",
                                            "Exp",
                                            "Expand",
                                            "Flatten",
                                            "Floor",
                                            "Gather",
                                            "Gelu",
                                            "Gemm",
                                            "GlobalAveragePool",
                                            "GlobalMaxPool",
                                            "Greater",
                                            "GreaterOrEqual",
                                            "HardSigmoid",
                                            "HardSwish",
                                            "Identity",
                                            "InstanceNormalization",
                                            "LayerNormalization",
                                            "LeakyRelu",
                                            "Less",
                                            "LessOrEqual",
                                            "Log",
                                            "MatMul",
                                            "Max",
                                            "MaxPool",
                                            "Min",
                                            "Mul",
                                            "Neg",
                                            "Not",
                                            "Or",
                                            "PRelu",
                                            "Pad",
                                            "Pow",
                                            "Reciprocal",
                                            "ReduceL1",
                                            "ReduceL2",
                                            "ReduceLogSum",
                                            "ReduceLogSumExp",
                                            "ReduceMax",
                                            "ReduceMean",
                                            "ReduceMin",
                                            "ReduceProd",
                                            "ReduceSum",
                                            "ReduceSumSquare",
                                            "Relu",
                                            "Reshape",
                                            "Round",
                                            "Sigmoid",
                                            "Sign",
                                            "Sin",
                                            "Slice",
                                            "Softmax",
                                            "Softplus",
                                            "Softsign",
                                            "Split",
                                            "Sqrt",
                                            "Squeeze",
                                            "Sub",
                                            "Sum",
                                            "Tan",
                                            "Tanh",
                                            "Transpose",
                                            "Unsqueeze",
                                            "Where",
                                            "Xor"};
  return ops;
}

const std::set<std::string>& WebgpuOps() {
  static const std::set<std::string> ops = [] {
    std::set<std::string> s = WebnnOps();
    for (const char* op : {"MatMul", "Attention", "MultiHeadAttention", "Erf",
                           "Sqrt", "Pow", "Neg", "Shape"})
      s.insert(op);
    return s;
  }();
  return ops;
}

const std::set<std::string>& HeavyOps() {
  static const std::set<std::string> ops = {"Conv",      "ConvTranspose",
                                            "MatMul",    "Gemm",
                                            "Attention", "MultiHeadAttention"};
  return ops;
}

// model_info._KERNEL_ELEMENTWISE_OPS.
const std::set<std::string>& KernelElementwiseOps() {
  static const std::set<std::string> ops = {
      "Abs",         "Add",        "And",       "Cast",
      "Ceil",        "Clip",       "Cos",       "Div",
      "Elu",         "Equal",      "Erf",       "Exp",
      "Floor",       "Gelu",       "Greater",   "GreaterOrEqual",
      "HardSigmoid", "HardSwish",  "LeakyRelu", "Less",
      "LessOrEqual", "Log",        "Max",       "Min",
      "Mul",         "Neg",        "Not",       "Or",
      "Pow",         "Reciprocal", "Relu",      "Round",
      "Sigmoid",     "Sin",        "Sqrt",      "Sub",
      "Tanh",        "Where"};
  return ops;
}

const char* const kCpu = "cpu";

bool DeviceSupports(const std::string& device, const onnx::NodeProto& node) {
  if (device == kCpu) return true;
  const std::set<std::string>* ops = nullptr;
  if (device == "webnn")
    ops = &WebnnOps();
  else if (device == "webgpu")
    ops = &WebgpuOps();
  if (ops == nullptr) {
    throw std::invalid_argument("unknown device '" + device +
                                "'; known: ['webgpu', 'webnn'] and 'cpu'");
  }
  if (IsDefaultDomain(node.domain())) return ops->count(node.op_type()) > 0;
  // _CONTRIB_OPS: only WebGPU runs com.microsoft attention.
  return device == "webgpu" && node.domain() == "com.microsoft" &&
         (node.op_type() == "Attention" ||
          node.op_type() == "MultiHeadAttention");
}

std::set<int64_t> FlaggedReshapeExpand(const onnx::GraphProto& g) {
  std::unordered_set<std::string> consts;
  for (const auto& t : g.initializer()) consts.insert(t.name());
  for (const auto& n : g.node()) {
    if (n.op_type() == "Constant" && n.output_size() > 0)
      consts.insert(n.output(0));
  }
  std::set<int64_t> flagged;
  for (int i = 0; i < g.node_size(); ++i) {
    const auto& n = g.node(i);
    if ((n.op_type() == "Reshape" || n.op_type() == "Expand") &&
        n.input_size() >= 2 && !n.input(1).empty() &&
        consts.count(n.input(1)) == 0)
      flagged.insert(i);
  }
  return flagged;
}

std::set<int64_t> FlaggedAttention(const onnx::GraphProto& g) {
  std::set<int64_t> flagged;
  for (int i = 0; i < g.node_size(); ++i) {
    const auto& n = g.node(i);
    if (n.domain() != "com.microsoft" || n.op_type() != "Attention") continue;
    const bool has_mask = n.input_size() > 3 && !n.input(3).empty();
    const bool has_past = n.input_size() > 4 && !n.input(4).empty();
    if (has_mask || has_past) flagged.insert(i);
  }
  return flagged;
}

std::unordered_map<std::string, const onnx::TensorProto*> InitMap(
    const onnx::GraphProto& g) {
  std::unordered_map<std::string, const onnx::TensorProto*> m;
  for (const auto& t : g.initializer()) m[t.name()] = &t;  // last wins
  return m;
}

std::set<int64_t> FlaggedConv3d(const onnx::GraphProto& g) {
  const auto inits = InitMap(g);
  std::set<int64_t> flagged;
  for (int i = 0; i < g.node_size(); ++i) {
    const auto& n = g.node(i);
    if (!IsDefaultDomain(n.domain()) ||
        (n.op_type() != "Conv" && n.op_type() != "ConvTranspose"))
      continue;
    std::optional<int64_t> rank;
    if (const auto* a = FindAttr(n, "kernel_shape")) rank = a->ints_size();
    if (!rank && n.input_size() > 1) {
      auto it = inits.find(n.input(1));
      if (it != inits.end())
        rank = std::max<int64_t>(it->second->dims_size() - 2, 0);
    }
    if (rank && *rank == 3) flagged.insert(i);
  }
  return flagged;
}

std::set<int64_t> FlaggedResizeAlignCornersDownsample(
    const onnx::GraphProto& g) {
  const auto inits = InitMap(g);
  std::set<int64_t> flagged;
  for (int i = 0; i < g.node_size(); ++i) {
    const auto& n = g.node(i);
    if (!IsDefaultDomain(n.domain()) || n.op_type() != "Resize") continue;
    bool align_corners = false;
    if (const auto* a = FindAttr(n, "coordinate_transformation_mode")) {
      align_corners = a->type() == onnx::AttributeProto::STRING &&
                      a->s() == "align_corners";
    }
    if (!align_corners) continue;
    const std::string scales = n.input_size() > 2 ? n.input(2) : "";
    if (scales.empty()) continue;
    auto it = inits.find(scales);
    if (it == inits.end()) continue;
    auto vals = TensorAsDoubles(*it->second);
    if (!vals) continue;
    for (double v : *vals) {
      if (v < 1.0) {
        flagged.insert(i);
        break;
      }
    }
  }
  return flagged;
}

std::set<int64_t> DeviceHazards(const onnx::GraphProto& g,
                                const std::string& device) {
  if (device == "webnn") return FlaggedReshapeExpand(g);
  if (device == "webgpu") {
    std::set<int64_t> s = FlaggedAttention(g);
    for (int64_t i : FlaggedConv3d(g)) s.insert(i);
    for (int64_t i : FlaggedResizeAlignCornersDownsample(g)) s.insert(i);
    return s;
  }
  return {};
}

// ---------------------------------------------------------------------------
// graph_partition: tensor sizes (model_info._collect_shapes/_collect_dtypes)

// helper.tensor_dtype_to_np_dtype(...).itemsize for the element types with a
// fixed-width numpy dtype; the ml_dtypes "V"-kind types report no size there.
std::optional<int64_t> ElemSize(int elem_type) {
  using TP = onnx::TensorProto;
  switch (elem_type) {
    case TP::FLOAT:
      return 4;
    case TP::UINT8:
      return 1;
    case TP::INT8:
      return 1;
    case TP::UINT16:
      return 2;
    case TP::INT16:
      return 2;
    case TP::INT32:
      return 4;
    case TP::INT64:
      return 8;
    case TP::BOOL:
      return 1;
    case TP::FLOAT16:
      return 2;
    case TP::DOUBLE:
      return 8;
    case TP::UINT32:
      return 4;
    case TP::UINT64:
      return 8;
    case TP::COMPLEX64:
      return 8;
    case TP::COMPLEX128:
      return 16;
    case TP::FLOAT8E5M2:
      return 1;
    default:
      return std::nullopt;
  }
}

// A shape whose every dim is a known integer; dim_param and unknown dims are
// nullopt. (The Python original turned a dim_param into a sympy symbol, which
// then made int(size) raise TypeError; here such a tensor is simply unsized.)
using Shape = std::vector<std::optional<int64_t>>;

struct SizeTables {
  std::unordered_map<std::string, Shape> shapes;
  std::unordered_map<std::string, int64_t> dtypes;
};

SizeTables CollectSizes(const onnx::GraphProto& g) {
  SizeTables t;
  auto visit = [&](const onnx::ValueInfoProto& vi) {
    const auto& tt = vi.type().tensor_type();
    if (vi.type().has_tensor_type() && tt.has_shape()) {
      Shape s;
      for (const auto& d : tt.shape().dim()) {
        if (d.has_dim_value())
          s.push_back(d.dim_value());
        else
          s.push_back(std::nullopt);
      }
      t.shapes[vi.name()] = std::move(s);
    }
    if (auto e = ElemSize(vi.type().has_tensor_type() ? tt.elem_type() : 0))
      t.dtypes[vi.name()] = *e;
  };
  for (const auto& v : g.input()) visit(v);
  for (const auto& v : g.output()) visit(v);
  for (const auto& v : g.value_info()) visit(v);
  for (const auto& init : g.initializer()) {
    Shape s(init.dims().begin(), init.dims().end());
    t.shapes[init.name()] = std::move(s);
    if (auto e = ElemSize(init.data_type())) t.dtypes[init.name()] = *e;
  }
  return t;
}

std::optional<int64_t> TensorBytes(const std::string& name,
                                   const SizeTables& t) {
  auto s = t.shapes.find(name);
  auto e = t.dtypes.find(name);
  if (s == t.shapes.end() || e == t.dtypes.end() || s->second.empty())
    return std::nullopt;
  int64_t prod = 1;
  for (const auto& d : s->second) {
    if (!d) return std::nullopt;
    prod *= *d;
  }
  return prod * e->second;
}

// ---------------------------------------------------------------------------
// graph_partition: the plan

struct Topology {
  std::unordered_map<std::string, int64_t> producer;  // last producer wins
  // consumers in first-use order (Python dict insertion order), duplicates
  // kept as a node reading a name twice appends twice.
  std::vector<std::string> consumer_order;
  std::unordered_map<std::string, std::vector<int64_t>> consumers;
};

Topology BuildTopology(const onnx::GraphProto& g) {
  Topology t;
  for (int i = 0; i < g.node_size(); ++i) {
    const auto& n = g.node(i);
    for (const auto& o : n.output())
      if (!o.empty()) t.producer[o] = i;
    for (const auto& in : n.input()) {
      if (in.empty()) continue;
      auto it = t.consumers.find(in);
      if (it == t.consumers.end()) {
        t.consumer_order.push_back(in);
        t.consumers[in].push_back(i);
      } else {
        it->second.push_back(i);
      }
    }
  }
  return t;
}

const std::vector<int64_t>& ConsumersOf(const Topology& t,
                                        const std::string& name) {
  static const std::vector<int64_t> kEmpty;
  auto it = t.consumers.find(name);
  return it == t.consumers.end() ? kEmpty : it->second;
}

bool IsConvex(const std::set<int64_t>& members,
              const std::vector<std::set<int64_t>>& successors) {
  std::set<int64_t> outside;
  std::vector<int64_t> stack;
  for (int64_t m : members)
    for (int64_t s : successors[m])
      if (members.count(s) == 0) stack.push_back(s);
  while (!stack.empty()) {
    const int64_t cur = stack.back();
    stack.pop_back();
    if (outside.count(cur)) continue;
    outside.insert(cur);
    for (int64_t nxt : successors[cur]) {
      if (members.count(nxt)) return false;
      stack.push_back(nxt);
    }
  }
  return true;
}

}  // namespace

DevicePartitionPlan PartitionGraph(const onnx::ModelProto& model,
                                   const std::string& primary,
                                   const std::vector<std::string>& fallback,
                                   bool compute_transfer) {
  std::vector<std::string> devices = {primary};
  for (const auto& d : fallback)
    if (d != primary) devices.push_back(d);
  if (std::find(devices.begin(), devices.end(), kCpu) == devices.end())
    devices.push_back(kCpu);

  const onnx::GraphProto& g = model.graph();
  const int64_t n = g.node_size();
  const Topology topo = BuildTopology(g);
  std::unordered_set<std::string> graph_outputs;
  for (const auto& o : g.output()) graph_outputs.insert(o.name());

  std::map<std::string, std::set<int64_t>> hazards_by_device;
  for (const auto& d : devices)
    if (d != kCpu) hazards_by_device[d] = DeviceHazards(g, d);

  auto supported = [&](const std::string& device, int64_t i) {
    if (!DeviceSupports(device, g.node(static_cast<int>(i)))) return false;
    auto it = hazards_by_device.find(device);
    return it == hazards_by_device.end() || it->second.count(i) == 0;
  };

  std::vector<std::optional<std::string>> assign(n);
  DevicePartitionPlan plan;
  auto place = [&](int64_t i, const std::string& d) {
    assign[i] = d;
    plan.assignment.emplace_back(i, d);
  };

  // 1. Heavy ops: the first device in priority order that supports them.
  std::vector<int64_t> heavy_placed;
  for (int64_t i = 0; i < n; ++i) {
    const auto& node = g.node(static_cast<int>(i));
    const bool std_or_contrib =
        IsDefaultDomain(node.domain()) ||
        (node.domain() == "com.microsoft" && HeavyOps().count(node.op_type()));
    if (HeavyOps().count(node.op_type()) && std_or_contrib) {
      for (const auto& d : devices) {
        if (supported(d, i)) {
          place(i, d);
          heavy_placed.push_back(i);
          break;
        }
      }
    }
  }

  // 2. Activation fusion down the chain of sole elementwise readers.
  for (int64_t i : heavy_placed) {
    int64_t cur = i;
    while (true) {
      std::vector<std::string> outs;
      for (const auto& o : g.node(static_cast<int>(cur)).output())
        if (!o.empty()) outs.push_back(o);
      if (outs.size() != 1 || graph_outputs.count(outs[0])) break;
      const auto& readers = ConsumersOf(topo, outs[0]);
      if (readers.size() != 1) break;
      const int64_t nxt = readers[0];
      const auto& nn = g.node(static_cast<int>(nxt));
      if (assign[nxt] || !IsDefaultDomain(nn.domain()) ||
          KernelElementwiseOps().count(nn.op_type()) == 0)
        break;
      if (!supported(*assign[i], nxt)) break;
      place(nxt, *assign[i]);
      cur = nxt;
    }
  }

  // 3. Everything else in graph order: stay with producers, then consumers.
  for (int64_t i = 0; i < n; ++i) {
    if (assign[i]) continue;
    std::vector<std::string> candidates;
    for (const auto& d : devices)
      if (supported(d, i)) candidates.push_back(d);
    if (candidates.empty()) candidates.push_back(kCpu);
    const auto& node = g.node(static_cast<int>(i));
    std::vector<std::string> neighbours;
    for (const auto& in : node.input()) {
      auto p = topo.producer.find(in);
      if (p != topo.producer.end() && assign[p->second])
        neighbours.push_back(*assign[p->second]);
    }
    for (const auto& o : node.output())
      for (int64_t c : ConsumersOf(topo, o))
        if (assign[c]) neighbours.push_back(*assign[c]);
    std::string chosen = candidates[0];
    for (const auto& d : neighbours) {
      if (std::find(candidates.begin(), candidates.end(), d) !=
          candidates.end()) {
        chosen = d;
        break;
      }
    }
    place(i, chosen);
  }

  // Partitions: connected same-device regions (union-find over producer
  // edges), ordered by their first node.
  std::vector<int64_t> parent(n);
  std::iota(parent.begin(), parent.end(), 0);
  std::function<int64_t(int64_t)> find = [&](int64_t x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  for (int64_t i = 0; i < n; ++i) {
    for (const auto& in : g.node(static_cast<int>(i)).input()) {
      auto p = topo.producer.find(in);
      if (p != topo.producer.end() && *assign[p->second] == *assign[i])
        parent[find(p->second)] = find(i);
    }
  }
  std::vector<std::set<int64_t>> successors(n);
  for (int64_t i = 0; i < n; ++i)
    for (const auto& o : g.node(static_cast<int>(i)).output())
      for (int64_t c : ConsumersOf(topo, o)) successors[i].insert(c);
  std::map<int64_t, std::vector<int64_t>> groups;
  for (int64_t i = 0; i < n; ++i) groups[find(i)].push_back(i);
  for (auto& kv : groups) {
    DevicePartition p;
    p.node_indices = kv.second;  // already ascending
    p.device = *assign[p.node_indices[0]];
    std::set<int64_t> members(p.node_indices.begin(), p.node_indices.end());
    p.convex = IsConvex(members, successors);
    plan.partitions.push_back(std::move(p));
  }
  std::sort(plan.partitions.begin(), plan.partitions.end(),
            [](const DevicePartition& a, const DevicePartition& b) {
              return a.node_indices[0] < b.node_indices[0];
            });

  // Boundaries, in the first-use order of the consumed names.
  std::optional<SizeTables> sizes;
  if (compute_transfer) {
    // model_info._kernel_graph: onnx shape inference (no data propagation)
    // on a copy, falling back to the model as-is when inference throws.
    onnx::ModelProto inferred = model;
    try {
      onnx::shape_inference::InferShapes(inferred);
      sizes = CollectSizes(inferred.graph());
    } catch (const std::exception&) {
      sizes = CollectSizes(g);
    }
    plan.transfer_bytes = 0;
  }
  for (const auto& name : topo.consumer_order) {
    auto p = topo.producer.find(name);
    if (p == topo.producer.end()) continue;
    const std::string& src = *assign[p->second];
    std::set<std::string> seen;
    for (int64_t c : topo.consumers.at(name)) {
      const std::string& dst = *assign[c];
      if (dst == src || seen.count(dst)) continue;
      seen.insert(dst);
      plan.boundary_tensors.emplace_back(name, src, dst);
      if (compute_transfer) {
        auto size = TensorBytes(name, *sizes);
        if (!size || !plan.transfer_bytes)
          plan.transfer_bytes.reset();
        else
          *plan.transfer_bytes += *size;
      }
    }
  }

  for (int64_t i = 0; i < n; ++i) {
    if (!HeavyOps().count(g.node(static_cast<int>(i)).op_type())) continue;
    ++plan.heavy_total;
    if (*assign[i] == primary) ++plan.heavy_on_primary;
  }
  auto ph = hazards_by_device.find(primary);
  if (ph != hazards_by_device.end())
    for (int64_t i : ph->second)
      if (i < n) plan.hazards.push_back(i);
  return plan;
}

// ---------------------------------------------------------------------------
// partition_export

namespace {

const char* const kExportDomain = "onnxsim.partition";
constexpr int64_t kMinIrVersionForFunctions = 8;

struct Region {
  const DevicePartition* partition;
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
  std::string name;
};

bool HasSubgraph(const onnx::NodeProto& n) {
  for (const auto& a : n.attribute())
    if (a.has_g() || a.graphs_size() > 0) return true;
  return false;
}

struct OrderEntry {
  int64_t key;
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
  onnx::NodeProto node;
};

// partition_export._order: a topological sort keeping the original order
// where possible; nullopt on a cycle.
std::optional<std::vector<onnx::NodeProto>> Order(
    const std::vector<OrderEntry>& entries) {
  const size_t m = entries.size();
  std::unordered_map<std::string, size_t> producer;
  for (size_t idx = 0; idx < m; ++idx)
    for (const auto& o : entries[idx].outputs)
      if (!o.empty()) producer[o] = idx;
  std::vector<size_t> remaining(m, 0);
  std::vector<std::vector<size_t>> dependents(m);
  for (size_t idx = 0; idx < m; ++idx) {
    std::set<size_t> src;
    for (const auto& in : entries[idx].inputs) {
      auto it = producer.find(in);
      if (it != producer.end() && it->second != idx) src.insert(it->second);
    }
    remaining[idx] = src.size();
    for (size_t s : src) dependents[s].push_back(idx);
  }
  using Item = std::pair<int64_t, size_t>;
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap;
  for (size_t idx = 0; idx < m; ++idx)
    if (remaining[idx] == 0) heap.emplace(entries[idx].key, idx);
  std::vector<onnx::NodeProto> out;
  while (!heap.empty()) {
    const size_t idx = heap.top().second;
    heap.pop();
    out.push_back(entries[idx].node);
    for (size_t nxt : dependents[idx])
      if (--remaining[nxt] == 0) heap.emplace(entries[nxt].key, nxt);
  }
  if (out.size() != m) return std::nullopt;
  return out;
}

std::optional<std::vector<onnx::NodeProto>> Assemble(
    const std::vector<Region>& regions, const onnx::GraphProto& g) {
  std::unordered_map<int64_t, const Region*> in_region;
  for (const auto& r : regions)
    for (int64_t i : r.partition->node_indices) in_region[i] = &r;
  std::vector<OrderEntry> entries;
  for (int i = 0; i < g.node_size(); ++i) {
    const auto& node = g.node(i);
    auto it = in_region.find(i);
    if (it == in_region.end()) {
      entries.push_back({i,
                         {node.input().begin(), node.input().end()},
                         {node.output().begin(), node.output().end()},
                         node});
    } else if (i == it->second->partition->node_indices[0]) {
      const Region& r = *it->second;
      // helper.make_node(name, inputs, outputs, name=..., domain=...,
      // doc_string=...).
      onnx::NodeProto call;
      call.set_op_type(r.name);
      for (const auto& s : r.inputs) call.add_input(s);
      for (const auto& s : r.outputs) call.add_output(s);
      call.set_name(r.name + "_call");
      call.set_doc_string("device=" + r.partition->device);
      call.set_domain(kExportDomain);
      entries.push_back({i, r.inputs, r.outputs, std::move(call)});
    }
  }
  return Order(entries);
}

std::optional<int64_t> OpsetForDomain(const onnx::ModelProto& m,
                                      const std::string& domain) {
  const std::string wanted = IsDefaultDomain(domain) ? "" : domain;
  for (const auto& o : m.opset_import()) {
    const std::string norm = IsDefaultDomain(o.domain()) ? "" : o.domain();
    if (norm == wanted) return o.version();
  }
  return std::nullopt;
}

}  // namespace

PartitionExportResult ExportPartitionedModel(
    const onnx::ModelProto& model, const std::string& primary,
    const std::vector<std::string>& fallback, int64_t min_nodes) {
  const DevicePartitionPlan plan =
      PartitionGraph(model, primary, fallback, /*compute_transfer=*/false);
  const onnx::GraphProto& g = model.graph();
  std::unordered_set<std::string> graph_outputs;
  for (const auto& o : g.output()) graph_outputs.insert(o.name());
  std::unordered_map<std::string, std::set<int64_t>> readers;
  for (int i = 0; i < g.node_size(); ++i)
    for (const auto& in : g.node(i).input())
      if (!in.empty()) readers[in].insert(i);

  PartitionExportResult result;
  std::vector<Region> candidates;
  for (const auto& part : plan.partitions) {
    const auto& members = part.node_indices;
    std::string reason;
    if (!part.convex) {
      reason = "non-convex region";
    } else if (static_cast<int64_t>(members.size()) < min_nodes) {
      reason = "fewer than " + std::to_string(min_nodes) + " nodes";
    } else if (std::any_of(members.begin(), members.end(), [&](int64_t i) {
                 return HasSubgraph(g.node(static_cast<int>(i)));
               })) {
      reason = "contains a subgraph attribute";
    } else {
      // _region_io: external inputs and exported outputs, first-use order.
      std::set<int64_t> member_set(members.begin(), members.end());
      std::unordered_set<std::string> produced;
      for (int64_t i : members)
        for (const auto& o : g.node(static_cast<int>(i)).output())
          if (!o.empty()) produced.insert(o);
      Region r;
      r.partition = &part;
      std::unordered_set<std::string> seen;
      for (int64_t i : members) {
        for (const auto& in : g.node(static_cast<int>(i)).input()) {
          if (!in.empty() && !produced.count(in) && !seen.count(in)) {
            seen.insert(in);
            r.inputs.push_back(in);
          }
        }
      }
      for (int64_t i : members) {
        for (const auto& o : g.node(static_cast<int>(i)).output()) {
          if (o.empty() || std::find(r.outputs.begin(), r.outputs.end(), o) !=
                               r.outputs.end())
            continue;
          bool used_outside = false;
          auto it = readers.find(o);
          if (it != readers.end())
            for (int64_t rd : it->second)
              if (!member_set.count(rd)) used_outside = true;
          if (used_outside || graph_outputs.count(o)) r.outputs.push_back(o);
        }
      }
      if (r.outputs.empty()) {
        reason = "region has no outputs";
      } else {
        candidates.push_back(std::move(r));
        continue;
      }
    }
    result.skipped.push_back({part.device, members, reason});
  }

  // Drop the highest-ordered region until the collapsed graph is acyclic.
  std::optional<std::vector<onnx::NodeProto>> new_nodes;
  while (true) {
    for (size_t k = 0; k < candidates.size(); ++k)
      candidates[k].name =
          candidates[k].partition->device + "_partition_" + std::to_string(k);
    new_nodes = Assemble(candidates, g);
    if (new_nodes) break;
    if (candidates.empty())
      throw std::runtime_error(
          "export_partitioned_model: the graph has a cycle");
    const Region dropped = candidates.back();
    candidates.pop_back();
    result.skipped.push_back({dropped.partition->device,
                              dropped.partition->node_indices,
                              "would create a cycle"});
  }

  result.model = model;
  if (candidates.empty()) {
    result.inline_nodes = g.node_size();
    return result;
  }

  std::vector<onnx::FunctionProto> functions;
  for (const auto& r : candidates) {
    // _build_function: helper.make_function(EXPORT_DOMAIN, name, inputs,
    // outputs, body, opset_imports) with one opset import per distinct body
    // domain, in sorted order.
    onnx::FunctionProto f;
    f.set_domain(kExportDomain);
    f.set_name(r.name);
    for (const auto& s : r.inputs) f.add_input(s);
    for (const auto& s : r.outputs) f.add_output(s);
    std::set<std::string> domains;
    for (int64_t i : r.partition->node_indices) {
      *f.add_node() = g.node(static_cast<int>(i));
      domains.insert(g.node(static_cast<int>(i)).domain());
    }
    for (const auto& d : domains) {
      auto v = OpsetForDomain(model, d);
      if (!v)
        throw std::invalid_argument("model has no opset import for domain '" +
                                    d + "' used by the region");
      auto* op = f.add_opset_import();
      op->set_domain(d == "ai.onnx" ? "" : d);
      op->set_version(*v);
    }
    functions.push_back(std::move(f));
  }

  std::unordered_set<std::string> internal;
  std::unordered_set<std::string> region_outputs;
  for (const auto& r : candidates)
    for (const auto& o : r.outputs) region_outputs.insert(o);
  for (const auto& r : candidates)
    for (int64_t i : r.partition->node_indices)
      for (const auto& o : g.node(static_cast<int>(i)).output())
        if (!o.empty() && !region_outputs.count(o)) internal.insert(o);

  onnx::GraphProto* og = result.model.mutable_graph();
  og->clear_node();
  for (auto& node : *new_nodes) *og->add_node() = std::move(node);
  og->clear_value_info();
  for (const auto& vi : g.value_info())
    if (!internal.count(vi.name())) *og->add_value_info() = vi;
  for (auto& f : functions) *result.model.add_functions() = std::move(f);
  bool has_domain = false;
  for (const auto& o : result.model.opset_import())
    if (o.domain() == kExportDomain) has_domain = true;
  if (!has_domain) {
    auto* op = result.model.add_opset_import();
    op->set_domain(kExportDomain);
    op->set_version(1);
  }
  result.model.set_ir_version(
      std::max<int64_t>(result.model.ir_version(), kMinIrVersionForFunctions));

  for (const auto& r : candidates) {
    result.functions.push_back(
        {r.name, r.partition->device,
         static_cast<int64_t>(r.partition->node_indices.size()),
         r.partition->node_indices});
  }
  result.inline_nodes = static_cast<int64_t>(og->node_size()) -
                        static_cast<int64_t>(candidates.size());
  return result;
}

// ---------------------------------------------------------------------------
// drop_by_drop

namespace {

// 64x64 -> 128 bit multiply, portable (no __int128).
void Mul64(uint64_t a, uint64_t b, uint64_t* hi, uint64_t* lo) {
  const uint64_t a_lo = a & 0xffffffffu, a_hi = a >> 32;
  const uint64_t b_lo = b & 0xffffffffu, b_hi = b >> 32;
  const uint64_t p0 = a_lo * b_lo;
  const uint64_t p1 = a_lo * b_hi;
  const uint64_t p2 = a_hi * b_lo;
  const uint64_t p3 = a_hi * b_hi;
  const uint64_t mid = (p0 >> 32) + (p1 & 0xffffffffu) + (p2 & 0xffffffffu);
  *lo = (mid << 32) | (p0 & 0xffffffffu);
  *hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
}

struct U128 {
  uint64_t hi = 0, lo = 0;
};

U128 Add128(U128 a, U128 b) {
  U128 r;
  r.lo = a.lo + b.lo;
  r.hi = a.hi + b.hi + (r.lo < a.lo ? 1 : 0);
  return r;
}

U128 MulLow128(U128 a, U128 b) {
  U128 r;
  Mul64(a.lo, b.lo, &r.hi, &r.lo);
  r.hi += a.lo * b.hi + a.hi * b.lo;
  return r;
}

// numpy's SeedSequence(seed).generate_state(4, uint64), then PCG64 (XSL-RR
// 128/64) as numpy.random.default_rng(seed) builds it, with numpy's
// Generator bounded-integer and choice(replace=False) algorithms on top.
class NumpyPcg64 {
 public:
  explicit NumpyPcg64(uint64_t seed) {
    // SeedSequence: entropy words (little-endian 32-bit chunks; 0 -> [0]).
    std::vector<uint32_t> entropy;
    if (seed == 0) entropy.push_back(0);
    for (uint64_t s = seed; s > 0; s >>= 32)
      entropy.push_back(static_cast<uint32_t>(s & 0xffffffffu));
    constexpr uint32_t kInitA = 0x43b0d7e5u, kMultA = 0x931e8875u;
    constexpr uint32_t kInitB = 0x8b51f9ddu, kMultB = 0x58f38dedu;
    constexpr uint32_t kMixL = 0xca01f9ddu, kMixR = 0x4973f715u;
    constexpr int kPool = 4;
    uint32_t hash_const = kInitA;
    auto hashmix = [&](uint32_t value) {
      value ^= hash_const;
      hash_const *= kMultA;
      value *= hash_const;
      value ^= value >> 16;
      return value;
    };
    auto mix = [](uint32_t x, uint32_t y) {
      uint32_t r = kMixL * x - kMixR * y;
      r ^= r >> 16;
      return r;
    };
    uint32_t pool[kPool];
    for (int i = 0; i < kPool; ++i)
      pool[i] = hashmix(i < static_cast<int>(entropy.size()) ? entropy[i] : 0);
    for (int s = 0; s < kPool; ++s)
      for (int d = 0; d < kPool; ++d)
        if (s != d) pool[d] = mix(pool[d], hashmix(pool[s]));
    for (size_t s = kPool; s < entropy.size(); ++s)
      for (int d = 0; d < kPool; ++d)
        pool[d] = mix(pool[d], hashmix(entropy[s]));
    uint32_t words[8];
    uint32_t hc = kInitB;
    for (int i = 0; i < 8; ++i) {
      uint32_t v = pool[i % kPool];
      v ^= hc;
      hc *= kMultB;
      v *= hc;
      v ^= v >> 16;
      words[i] = v;
    }
    uint64_t st[4];
    for (int i = 0; i < 4; ++i)
      st[i] = static_cast<uint64_t>(words[2 * i]) |
              (static_cast<uint64_t>(words[2 * i + 1]) << 32);
    // pcg64_set_seed: seed = (st[0] << 64) | st[1], inc = (st[2] << 64) | st[3]
    const U128 initstate{st[0], st[1]};
    const U128 initseq{st[2], st[3]};
    state_ = U128{};
    inc_.hi = (initseq.hi << 1) | (initseq.lo >> 63);
    inc_.lo = (initseq.lo << 1) | 1u;
    Step();
    state_ = Add128(state_, initstate);
    Step();
  }

  uint64_t NextU64() {
    Step();
    const uint64_t x = state_.hi ^ state_.lo;
    const unsigned rot = static_cast<unsigned>(state_.hi >> 58);
    return (x >> rot) | (x << ((64 - rot) & 63));
  }

  uint32_t NextU32() {
    if (has_u32_) {
      has_u32_ = false;
      return u32_;
    }
    const uint64_t next = NextU64();
    has_u32_ = true;
    u32_ = static_cast<uint32_t>(next >> 32);
    return static_cast<uint32_t>(next & 0xffffffffu);
  }

  // random_bounded_uint64(off=0, rng, mask=0, use_masked=false).
  uint64_t Bounded(uint64_t rng) {
    if (rng == 0) return 0;
    if (rng <= 0xffffffffull) {
      if (rng == 0xffffffffull) return NextU32();
      const uint32_t rng_excl = static_cast<uint32_t>(rng) + 1;
      uint64_t m = static_cast<uint64_t>(NextU32()) * rng_excl;
      uint32_t leftover = static_cast<uint32_t>(m & 0xffffffffu);
      if (leftover < rng_excl) {
        const uint32_t threshold =
            (0xffffffffu - static_cast<uint32_t>(rng)) % rng_excl;
        while (leftover < threshold) {
          m = static_cast<uint64_t>(NextU32()) * rng_excl;
          leftover = static_cast<uint32_t>(m & 0xffffffffu);
        }
      }
      return m >> 32;
    }
    if (rng == 0xffffffffffffffffull) return NextU64();
    const uint64_t rng_excl = rng + 1;
    uint64_t hi, lo;
    Mul64(NextU64(), rng_excl, &hi, &lo);
    if (lo < rng_excl) {
      const uint64_t threshold = (0xffffffffffffffffull - rng) % rng_excl;
      while (lo < threshold) Mul64(NextU64(), rng_excl, &hi, &lo);
    }
    return hi;
  }

  // Generator.choice(pop, size, replace=False) (shuffle=True, p=None).
  std::vector<int64_t> Choice(int64_t pop, int64_t size) {
    std::vector<int64_t> idx;
    if (pop > 10000 && size > pop / 50) {
      // Tail shuffle of arange(pop), keep the last `size`.
      std::vector<int64_t> all(pop);
      std::iota(all.begin(), all.end(), 0);
      ShuffleInt(all.data(), pop, std::max<int64_t>(pop - size, 1));
      idx.assign(all.end() - size, all.end());
      return idx;
    }
    // Floyd's algorithm; the open-addressing hash set in numpy only decides
    // membership, so an unordered_set gives the same values.
    idx.resize(size);
    std::unordered_set<uint64_t> set;
    for (int64_t j = pop - size; j < pop; ++j) {
      const uint64_t val = Bounded(static_cast<uint64_t>(j));
      if (set.insert(val).second) {
        idx[j - pop + size] = static_cast<int64_t>(val);
      } else {
        set.insert(static_cast<uint64_t>(j));
        idx[j - pop + size] = j;
      }
    }
    ShuffleInt(idx.data(), size, 1);
    return idx;
  }

 private:
  void Step() {
    static const U128 kMult{2549297995355413924ull, 4865540595714422341ull};
    state_ = Add128(MulLow128(state_, kMult), inc_);
  }

  void ShuffleInt(int64_t* data, int64_t n, int64_t first) {
    for (int64_t i = n - 1; i >= first; --i) {
      const uint64_t j = Bounded(static_cast<uint64_t>(i));
      std::swap(data[j], data[i]);
    }
  }

  U128 state_, inc_;
  bool has_u32_ = false;
  uint32_t u32_ = 0;
};

// numpy's pairwise summation (the reduction along a contiguous axis).
double PairwiseSum(const double* a, int64_t n, int64_t stride = 1) {
  if (n < 8) {
    double res = 0.;
    for (int64_t i = 0; i < n; ++i) res += a[i * stride];
    return res;
  }
  if (n <= 128) {
    double r[8];
    for (int j = 0; j < 8; ++j) r[j] = a[j * stride];
    int64_t i = 8;
    for (; i < n - (n % 8); i += 8)
      for (int j = 0; j < 8; ++j) r[j] += a[(i + j) * stride];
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

// np.argmin over a row: the first NaN if there is one, else the first min.
int64_t ArgMin(const double* row, int64_t n) {
  int64_t best = 0;
  for (int64_t i = 0; i < n; ++i)
    if (std::isnan(row[i])) return i;
  for (int64_t i = 1; i < n; ++i)
    if (row[i] < row[best]) best = i;
  return best;
}

// drop_by_drop._fit_weighted_kmeans_codebook on `data` [P, D] (row-major).
void FitWeightedKmeans(const std::vector<double>& data, int64_t P, int64_t D,
                       const std::vector<double>& weights, int64_t cs,
                       int64_t iterations, NumpyPcg64& rng,
                       std::vector<double>* centroids_out,
                       std::vector<int64_t>* assignment_out) {
  const int64_t k = std::min(cs, P);
  const std::vector<int64_t> init = rng.Choice(P, k);
  std::vector<double> centroids(cs * D);
  for (int64_t c = 0; c < k; ++c)
    std::copy_n(&data[init[c] * D], D, &centroids[c * D]);
  for (int64_t c = k; c < cs; ++c)
    std::copy_n(&centroids[(k - 1) * D], D, &centroids[c * D]);

  std::vector<int64_t> assignment(P, 0);
  std::vector<double> dist(cs), sq(D);
  auto assign = [&]() {
    for (int64_t p = 0; p < P; ++p) {
      for (int64_t c = 0; c < cs; ++c) {
        for (int64_t d = 0; d < D; ++d) {
          const double diff = data[p * D + d] - centroids[c * D + d];
          sq[d] = diff * diff;
        }
        dist[c] = PairwiseSum(sq.data(), D);
      }
      assignment[p] = ArgMin(dist.data(), cs);
    }
  };
  std::vector<std::vector<int64_t>> members(cs);
  std::vector<double> wsel, col;
  for (int64_t it = 0; it < iterations; ++it) {
    assign();
    for (auto& m : members) m.clear();
    for (int64_t p = 0; p < P; ++p) members[assignment[p]].push_back(p);
    std::vector<double> next = centroids;
    for (int64_t c = 0; c < cs; ++c) {
      const auto& mem = members[c];
      if (mem.empty()) continue;
      const int64_t m = static_cast<int64_t>(mem.size());
      wsel.resize(m);
      for (int64_t i = 0; i < m; ++i) wsel[i] = weights[mem[i]];
      const double wsum = PairwiseSum(wsel.data(), m);
      for (int64_t d = 0; d < D; ++d) {
        // (data[mask] * w[:, None]).sum(axis=0): numpy walks the rows in
        // order, except that a single column collapses to a contiguous
        // (pairwise) reduction.
        double acc;
        if (D == 1) {
          col.resize(m);
          for (int64_t i = 0; i < m; ++i) col[i] = data[mem[i]] * wsel[i];
          acc = PairwiseSum(col.data(), m);
        } else {
          acc = 0.0;
          for (int64_t i = 0; i < m; ++i) acc += data[mem[i] * D + d] * wsel[i];
        }
        next[c * D + d] = acc / wsum;
      }
    }
    centroids = std::move(next);
  }
  assign();
  *centroids_out = std::move(centroids);
  *assignment_out = std::move(assignment);
}

// aqlm._match_matmul_like: (x, w, weight_transposed).
bool MatchMatMulLike(const onnx::NodeProto& node, std::string* w_name,
                     bool* transposed) {
  if (node.op_type() == "MatMul") {
    if (node.input_size() != 2) return false;
    *w_name = node.input(1);
    *transposed = false;
    return true;
  }
  if (node.op_type() == "Gemm") {
    const int n = node.input_size();
    if (n != 2 && n != 3) return false;
    if (const auto* a = FindAttrLast(node, "transA"); a && a->i() != 0)
      return false;
    if (const auto* a = FindAttrLast(node, "alpha");
        a && static_cast<double>(a->f()) != 1.0)
      return false;
    if (n == 3) {
      if (const auto* a = FindAttrLast(node, "beta");
          a && static_cast<double>(a->f()) != 1.0)
        return false;
    }
    const auto* tb = FindAttrLast(node, "transB");
    *w_name = node.input(1);
    *transposed = tb != nullptr && tb->i() != 0;
    return true;
  }
  return false;
}

// bias_correction._unique_name.
std::string UniqueName(const std::string& base,
                       std::unordered_set<std::string>& taken) {
  std::string name = base;
  int64_t i = 0;
  while (taken.count(name)) name = base + "_" + std::to_string(++i);
  taken.insert(name);
  return name;
}

onnx::TensorProto MakeF32Tensor(const std::string& name,
                                const std::vector<int64_t>& dims,
                                const std::vector<float>& values) {
  onnx::TensorProto t;
  for (int64_t d : dims) t.add_dims(d);
  t.set_data_type(onnx::TensorProto::FLOAT);
  t.set_name(name);
  t.set_raw_data(EncodeLE(values));
  return t;
}

onnx::TensorProto MakeI64Tensor(const std::string& name,
                                const std::vector<int64_t>& dims,
                                const std::vector<int64_t>& values) {
  onnx::TensorProto t;
  for (int64_t d : dims) t.add_dims(d);
  t.set_data_type(onnx::TensorProto::INT64);
  t.set_name(name);
  t.set_raw_data(EncodeLE(values));
  return t;
}

onnx::NodeProto MakeNode(const std::string& op_type,
                         const std::vector<std::string>& inputs,
                         const std::vector<std::string>& outputs,
                         const std::string& name) {
  onnx::NodeProto n;
  n.set_op_type(op_type);
  for (const auto& s : inputs) n.add_input(s);
  for (const auto& s : outputs) n.add_output(s);
  if (!name.empty()) n.set_name(name);
  return n;
}

std::vector<double> ReadFloatWeight(const onnx::TensorProto& t) {
  if (t.data_location() == onnx::TensorProto::EXTERNAL)
    throw std::invalid_argument("weight '" + t.name() +
                                "' has external data; load it first");
  std::vector<double> out;
  if (t.has_raw_data()) {
    for (float v : DecodeLE<float>(t.raw_data())) out.push_back(v);
  } else {
    for (float v : t.float_data()) out.push_back(v);
  }
  return out;
}

const char* const kDbdSuffix = "_dbd";

}  // namespace

onnx::ModelProto QuantizeWeightOnlyDropByDrop(
    const onnx::ModelProto& model, int64_t group_dim, int64_t num_codebooks,
    int64_t codebook_size, int64_t num_iterations, uint64_t seed,
    int64_t* num_layers) {
  if (num_layers) *num_layers = 0;
  onnx::ModelProto out = model;
  onnx::GraphProto* g = out.mutable_graph();
  std::unordered_map<std::string, int> init_index;
  for (int i = 0; i < g->initializer_size(); ++i)
    init_index[g->initializer(i).name()] = i;  // last wins
  // bias_correction._all_names.
  std::unordered_set<std::string> taken;
  for (const auto& t : g->initializer()) taken.insert(t.name());
  for (const auto* vis : {&g->input(), &g->output(), &g->value_info()})
    for (const auto& v : *vis) taken.insert(v.name());
  for (const auto& n : g->node()) {
    if (!n.name().empty()) taken.insert(n.name());
    for (const auto& s : n.input()) taken.insert(s);
    for (const auto& s : n.output()) taken.insert(s);
  }

  struct Candidate {
    onnx::NodeProto* node;
    std::string w_name;
    bool transposed;
    int init;
  };
  std::vector<Candidate> candidates;
  for (int i = 0; i < g->node_size(); ++i) {
    onnx::NodeProto* node = g->mutable_node(i);
    std::string w_name;
    bool transposed = false;
    if (!MatchMatMulLike(*node, &w_name, &transposed)) continue;
    auto it = init_index.find(w_name);
    if (it == init_index.end()) continue;
    const auto& w = g->initializer(it->second);
    if (w.data_type() != onnx::TensorProto::FLOAT || w.dims_size() != 2)
      continue;
    candidates.push_back({node, w_name, transposed, it->second});
  }
  if (candidates.empty()) return out;

  NumpyPcg64 rng(seed);
  for (const auto& cand : candidates) {
    // Copy what is needed: appending initializers below may move elements.
    const onnx::TensorProto w_init = g->initializer(cand.init);
    const std::vector<double> w = ReadFloatWeight(w_init);
    const int64_t dim0 = w_init.dims(0), dim1 = w_init.dims(1);
    if (static_cast<int64_t>(w.size()) != dim0 * dim1)
      throw std::invalid_argument("weight '" + cand.w_name +
                                  "' has the wrong number of elements");
    const int64_t n = cand.transposed ? dim0 : dim1;
    const int64_t k = cand.transposed ? dim1 : dim0;
    if (group_dim < 1) throw std::invalid_argument("group_dim must be >= 1");
    if (k % group_dim != 0) continue;
    if (num_codebooks < 1)
      throw std::invalid_argument("num_codebooks must be >= 1");
    if (codebook_size < 1)
      throw std::invalid_argument("codebook_size must be >= 1");
    const int64_t num_groups = n * (k / group_dim);
    if (num_groups == 0)
      throw std::invalid_argument("weight '" + cand.w_name + "' is empty");

    // groups = w_nk.reshape(num_groups, group_dim), w_nk = [N, K].
    std::vector<double> groups(num_groups * group_dim);
    for (int64_t r = 0; r < n; ++r)
      for (int64_t c = 0; c < k; ++c)
        groups[r * k + c] = cand.transposed ? w[r * dim1 + c] : w[c * dim1 + r];

    std::vector<double> importance(num_groups), sq(group_dim);
    for (int64_t gi = 0; gi < num_groups; ++gi) {
      for (int64_t d = 0; d < group_dim; ++d) {
        const double v = groups[gi * group_dim + d];
        sq[d] = v * v;
      }
      importance[gi] = std::sqrt(PairwiseSum(sq.data(), group_dim) /
                                 static_cast<double>(group_dim));
    }
    double imax = importance[0];
    for (double v : importance) {
      if (std::isnan(v)) {
        imax = v;
        break;
      }
      if (v > imax) imax = v;
    }
    const double floor_v = imax * 1e-6 + 1e-12;
    for (double& v : importance) {
      if (std::isnan(v) || std::isnan(floor_v)) {
        v = std::isnan(v) ? v : floor_v;
      } else {
        v = std::max(v, floor_v);
      }
    }

    std::vector<double> residual = groups;
    std::vector<std::vector<double>> codebooks;
    std::vector<std::vector<int64_t>> codes;
    for (int64_t m = 0; m < num_codebooks; ++m) {
      std::vector<double> cents;
      std::vector<int64_t> asg;
      FitWeightedKmeans(residual, num_groups, group_dim, importance,
                        codebook_size, std::max<int64_t>(num_iterations, 0),
                        rng, &cents, &asg);
      for (int64_t p = 0; p < num_groups; ++p)
        for (int64_t d = 0; d < group_dim; ++d)
          residual[p * group_dim + d] -= cents[asg[p] * group_dim + d];
      codebooks.push_back(std::move(cents));
      codes.push_back(std::move(asg));
    }

    const std::string prefix = cand.w_name + kDbdSuffix;
    std::vector<std::string> stage_outputs;
    std::vector<onnx::NodeProto> new_nodes;
    for (int64_t m = 0; m < num_codebooks; ++m) {
      const std::string ms = std::to_string(m);
      const std::string codebook_name =
          UniqueName(prefix + "_codebook" + ms, taken);
      std::vector<float> cb(codebooks[m].size());
      for (size_t i = 0; i < cb.size(); ++i)
        cb[i] = static_cast<float>(codebooks[m][i]);
      *g->add_initializer() =
          MakeF32Tensor(codebook_name, {codebook_size, group_dim}, cb);
      const std::string codes_name = UniqueName(prefix + "_codes" + ms, taken);
      *g->add_initializer() = MakeI64Tensor(codes_name, {num_groups}, codes[m]);
      const std::string stage_out = UniqueName(prefix + "_stage" + ms, taken);
      onnx::NodeProto gather =
          MakeNode("Gather", {codebook_name, codes_name}, {stage_out},
                   UniqueName(prefix + "_gather" + ms + "_node", taken));
      auto* axis = gather.add_attribute();
      axis->set_name("axis");
      axis->set_type(onnx::AttributeProto::INT);
      axis->set_i(0);
      new_nodes.push_back(std::move(gather));
      stage_outputs.push_back(stage_out);
    }
    const std::string partial1 = UniqueName(prefix + "_partial1", taken);
    new_nodes.push_back(MakeNode("Identity", {stage_outputs[0]}, {partial1},
                                 UniqueName(prefix + "_partial1_node", taken)));
    std::string combined = partial1;
    for (int64_t m = 1; m < num_codebooks; ++m) {
      const std::string partial =
          UniqueName(prefix + "_partial" + std::to_string(m + 1), taken);
      new_nodes.push_back(MakeNode(
          "Add", {combined, stage_outputs[m]}, {partial},
          UniqueName(prefix + "_add" + std::to_string(m) + "_node", taken)));
      combined = partial;
    }
    const std::string shape_name = UniqueName(prefix + "_shape", taken);
    *g->add_initializer() = MakeI64Tensor(shape_name, {2}, {n, k});
    const std::string unblocked = UniqueName(prefix + "_unblocked", taken);
    new_nodes.push_back(MakeNode("Reshape", {combined, shape_name}, {unblocked},
                                 UniqueName(prefix + "_reshape_node", taken)));
    std::string final_name = unblocked;
    if (!cand.transposed) {
      final_name = UniqueName(prefix + "_transposed", taken);
      onnx::NodeProto tr =
          MakeNode("Transpose", {unblocked}, {final_name},
                   UniqueName(prefix + "_transpose_node", taken));
      auto* perm = tr.add_attribute();
      perm->set_name("perm");
      perm->set_type(onnx::AttributeProto::INTS);
      perm->add_ints(1);
      perm->add_ints(0);
      new_nodes.push_back(std::move(tr));
    }

    // Insert before the matched node. RepeatedPtrField swaps pointers, so the
    // candidates' NodeProto pointers stay valid.
    int node_idx = -1;
    for (int i = 0; i < g->node_size(); ++i)
      if (g->mutable_node(i) == cand.node) node_idx = i;
    auto* nodes = g->mutable_node();
    for (size_t off = 0; off < new_nodes.size(); ++off) {
      *nodes->Add() = std::move(new_nodes[off]);
      for (int j = nodes->size() - 1; j > node_idx + static_cast<int>(off); --j)
        nodes->SwapElements(j, j - 1);
    }
    for (int i = 0; i < cand.node->input_size(); ++i)
      if (cand.node->input(i) == cand.w_name)
        cand.node->set_input(i, final_name);
    if (num_layers) ++*num_layers;
  }
  return out;
}

onnx::ModelProto SelectDropByDropPrefix(const onnx::ModelProto& model,
                                        int64_t k, int64_t* num_layers) {
  if (k < 1)
    throw std::invalid_argument("k must be >= 1, got " + std::to_string(k));
  if (num_layers) *num_layers = 0;
  onnx::ModelProto out = model;
  onnx::GraphProto* g = out.mutable_graph();
  std::unordered_set<std::string> produced;
  for (const auto& n : g->node())
    for (const auto& o : n.output()) produced.insert(o);
  const std::string suffix = "_reshape_node";
  const std::string marker = std::string(kDbdSuffix) + suffix;
  auto ends_with = [](const std::string& s, const std::string& t) {
    return s.size() >= t.size() &&
           s.compare(s.size() - t.size(), t.size(), t) == 0;
  };
  for (auto& node : *g->mutable_node()) {
    if (node.op_type() != "Reshape" || !ends_with(node.name(), marker))
      continue;
    const std::string prefix =
        node.name().substr(0, node.name().size() - suffix.size());
    int64_t stages = 0;
    while (produced.count(prefix + "_partial" + std::to_string(stages + 1)))
      ++stages;
    if (stages == 0) continue;
    if (k > stages)
      throw std::invalid_argument("k=" + std::to_string(k) + " exceeds " +
                                  prefix + "'s own " + std::to_string(stages) +
                                  " quantized stages");
    // node.input[0] = ...: a Reshape with no inputs raises IndexError in
    // Python; treat it as a malformed layer here too.
    if (node.input_size() == 0)
      throw std::invalid_argument("Reshape node '" + node.name() +
                                  "' has no inputs");
    node.set_input(0, prefix + "_partial" + std::to_string(k));
    if (num_layers) ++*num_layers;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Registration

namespace {

json::Value IntArray(const std::vector<int64_t>& v) {
  std::vector<json::Value> items;
  for (int64_t x : v) items.push_back(json::Value::Int(x));
  return json::Value::Array(std::move(items));
}

}  // namespace

void RegisterPartitionPasses() {
  {
    PassInfo p;
    p.name = "partition_graph";
    p.category = "analysis";
    p.returns_model = false;
    p.description =
        "Advisory placement of the graph's nodes on a primary device "
        "(\"webnn\" or \"webgpu\") with fallbacks (\"cpu\" always last): heavy "
        "ops go to the first device that supports them, their sole "
        "elementwise readers follow them, everything else stays with its "
        "producers or consumers. Reports the same-device regions (and whether "
        "each is convex), the cross-device tensors and their bytes (from onnx "
        "shape inference; null when a size is unknown) and the nodes a "
        "device check flags for the primary device. The model is not "
        "changed. info: {assignment: [[node_index, device], ...] in placement "
        "order, partitions: [{device, node_indices, convex}], "
        "boundary_tensors: [[tensor, from, to]], transfer_bytes, "
        "heavy_on_primary, heavy_total, hazards}. Port of "
        "onnxsim/graph_partition.py partition_graph.";
    p.options = {
        Opt("primary", PassOptionType::kString, "",
            "the preferred device: \"webnn\" or \"webgpu\""),
        Opt("fallback", PassOptionType::kStringList, "[\"cpu\"]",
            "devices tried in order after primary; \"cpu\" is appended when "
            "missing"),
    };
    p.run = [](const PassArgs& a) {
      const auto plan = PartitionGraph(a.model(0), a.GetString("primary"),
                                       a.GetStringList("fallback"));
      PassResult r;
      auto& o = r.info.MutableObject();
      std::vector<json::Value> assignment;
      for (const auto& [i, d] : plan.assignment)
        assignment.push_back(
            json::Value::Array({json::Value::Int(i), json::Value::String(d)}));
      o["assignment"] = json::Value::Array(std::move(assignment));
      std::vector<json::Value> parts;
      for (const auto& part : plan.partitions)
        parts.push_back(
            json::Value::Object({{"device", json::Value::String(part.device)},
                                 {"node_indices", IntArray(part.node_indices)},
                                 {"convex", json::Value::Bool(part.convex)}}));
      o["partitions"] = json::Value::Array(std::move(parts));
      std::vector<json::Value> boundary;
      for (const auto& [t, s, d] : plan.boundary_tensors)
        boundary.push_back(
            json::Value::Array({json::Value::String(t), json::Value::String(s),
                                json::Value::String(d)}));
      o["boundary_tensors"] = json::Value::Array(std::move(boundary));
      o["transfer_bytes"] = plan.transfer_bytes
                                ? json::Value::Int(*plan.transfer_bytes)
                                : json::Value::Null();
      o["heavy_on_primary"] = json::Value::Int(plan.heavy_on_primary);
      o["heavy_total"] = json::Value::Int(plan.heavy_total);
      o["hazards"] = IntArray(plan.hazards);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "export_partitioned_model";
    p.category = "transform";
    p.description =
        "Places the nodes as partition_graph does and outlines every convex "
        "same-device region with at least min_nodes nodes (and no subgraph "
        "attribute) as one call to a model-local function in the "
        "\"onnxsim.partition\" domain, named <device>_partition_<k>; regions "
        "whose collapse would create a cycle are dropped highest-first. "
        "Tensor names are unchanged. info: {functions: [{name, device, "
        "node_count, node_indices}], inline_nodes, skipped: [{device, "
        "node_indices, reason}]}. Port of onnxsim/partition_export.py "
        "export_partitioned_model.";
    p.options = {
        Opt("primary", PassOptionType::kString, "",
            "the preferred device: \"webnn\" or \"webgpu\""),
        Opt("fallback", PassOptionType::kStringList, "[\"cpu\"]",
            "devices tried in order after primary"),
        OptInt("min_nodes", 2, "smallest region to outline"),
    };
    p.run = [](const PassArgs& a) {
      auto res = ExportPartitionedModel(a.model(0), a.GetString("primary"),
                                        a.GetStringList("fallback"),
                                        a.GetInt("min_nodes"));
      PassResult r;
      r.model = std::move(res.model);
      auto& o = r.info.MutableObject();
      std::vector<json::Value> fns;
      for (const auto& f : res.functions)
        fns.push_back(
            json::Value::Object({{"name", json::Value::String(f.name)},
                                 {"device", json::Value::String(f.device)},
                                 {"node_count", json::Value::Int(f.node_count)},
                                 {"node_indices", IntArray(f.node_indices)}}));
      o["functions"] = json::Value::Array(std::move(fns));
      o["inline_nodes"] = json::Value::Int(res.inline_nodes);
      std::vector<json::Value> skipped;
      for (const auto& s : res.skipped)
        skipped.push_back(
            json::Value::Object({{"device", json::Value::String(s.device)},
                                 {"node_indices", IntArray(s.node_indices)},
                                 {"reason", json::Value::String(s.reason)}}));
      o["skipped"] = json::Value::Array(std::move(skipped));
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quantize_weight_only_drop_by_drop";
    p.category = "quantization";
    p.description =
        "Drop-by-Drop successive-refinement additive codebooks: every "
        "MatMul/vanilla Gemm with a constant 2-D float32 weight whose K is "
        "divisible by group_dim is replaced by num_codebooks greedy-residual "
        "importance-weighted k-means stages (Gather lookups) summed by a "
        "running Add chain whose partial sums {W}_dbd_partial1..K are each a "
        "usable reconstruction (see select_drop_by_drop_prefix). Seeding "
        "reproduces numpy.random.default_rng(seed) bit for bit. info: "
        "{layers}. Port of onnxsim/drop_by_drop.py "
        "quantize_weight_only_drop_by_drop (not the same scheme as "
        "apply_drop_by_drop).";
    p.options = {
        OptInt("group_dim", 8, "elements per group"),
        OptInt("num_codebooks", 4, "additive codebook stages K"),
        OptInt("codebook_size", 256, "entries per codebook"),
        OptInt("num_iterations", 10, "weighted Lloyd iterations per stage"),
        Opt("seed", PassOptionType::kUInt, "0",
            "numpy.random.default_rng seed for the centroid seeding"),
    };
    p.run = [](const PassArgs& a) {
      int64_t layers = 0;
      PassResult r;
      r.model = QuantizeWeightOnlyDropByDrop(
          a.model(0), a.GetInt("group_dim"), a.GetInt("num_codebooks"),
          a.GetInt("codebook_size"), a.GetInt("num_iterations"),
          a.GetUInt("seed"), &layers);
      r.info.MutableObject()["layers"] = json::Value::Int(layers);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "select_drop_by_drop_prefix";
    p.category = "quantization";
    p.description =
        "Retargets every quantize_weight_only_drop_by_drop layer to its "
        "first k additive terms by rewiring its {W}_dbd_reshape_node to read "
        "{W}_dbd_partial{k}; no re-quantization, the dropped stages are left "
        "as dead nodes. Errors when k < 1 or k exceeds a layer's stages. "
        "info: {layers}. Port of onnxsim/drop_by_drop.py "
        "select_drop_by_drop_prefix.";
    p.options = {
        Opt("k", PassOptionType::kInt, "", "additive terms to keep (>= 1)"),
    };
    p.run = [](const PassArgs& a) {
      int64_t layers = 0;
      PassResult r;
      r.model = SelectDropByDropPrefix(a.model(0), a.GetInt("k"), &layers);
      r.info.MutableObject()["layers"] = json::Value::Int(layers);
      return r;
    };
    RegisterPass(std::move(p));
  }
}

}  // namespace onnxsim
