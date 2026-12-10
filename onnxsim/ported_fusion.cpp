// SPDX-License-Identifier: Apache-2.0
//
// See ported_fusion.h. Comments here note where the C++ mirrors a detail of
// the Python original that parity depends on (dict insertion order, list
// equality of consumer lists, numpy's NaN propagation, the builtin max()).

// fusion_error_bound sums and compares float64 bounds exactly as the Python
// does: keep a * b + c from being fused into one rounding.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include "ported_fusion.h"

#include <onnx/defs/schema.h>
#include <onnx/shape_inference/implementation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "model_metrics.h"
#include "onnxsim.h"
#include "pass_registry.h"
#include "ported_fp_error.h"
#include "ported_interval.h"
#include "ported_zonotope.h"

namespace onnxsim {
namespace fusion {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

// ---------------------------------------------------------------------------
// model_info helpers (_tensor_shape, _collect_shapes, _collect_dtypes, ...)

// A dimension: a concrete int or a dim_param symbol; nullopt when the size is
// entirely unknown (model_info.Dim).
using Dim = std::optional<SymExpr>;
using Shape = std::vector<Dim>;
using ShapeMap = std::map<std::string, Shape>;
using DTypeMap = std::map<std::string, int>;

bool IsStd(const onnx::NodeProto& node) {
  return node.domain().empty() || node.domain() == "ai.onnx";
}

std::optional<Shape> TensorShape(const onnx::TypeProto& type) {
  if (!type.has_tensor_type() || !type.tensor_type().has_shape())
    return std::nullopt;
  Shape shape;
  for (const auto& d : type.tensor_type().shape().dim()) {
    if (d.has_dim_value()) {
      shape.emplace_back(SymExpr(d.dim_value()));
    } else if (!d.dim_param().empty()) {
      shape.emplace_back(SymExpr::Symbol(d.dim_param()));
    } else {
      shape.emplace_back(std::nullopt);
    }
  }
  return shape;
}

void CollectShapes(const onnx::GraphProto& g, ShapeMap* shapes) {
  auto add = [&](const onnx::ValueInfoProto& vi) {
    auto s = TensorShape(vi.type());
    if (s) (*shapes)[vi.name()] = std::move(*s);
  };
  for (const auto& vi : g.input()) add(vi);
  for (const auto& vi : g.output()) add(vi);
  for (const auto& vi : g.value_info()) add(vi);
  for (const auto& t : g.initializer()) {
    Shape s;
    for (int64_t d : t.dims()) s.emplace_back(SymExpr(d));
    (*shapes)[t.name()] = std::move(s);
  }
}

void CollectDtypes(const onnx::GraphProto& g, DTypeMap* dtypes) {
  auto add = [&](const onnx::ValueInfoProto& vi) {
    auto e = ElemSize(vi.type().tensor_type().elem_type());
    if (e) (*dtypes)[vi.name()] = *e;
  };
  for (const auto& vi : g.input()) add(vi);
  for (const auto& vi : g.output()) add(vi);
  for (const auto& vi : g.value_info()) add(vi);
  for (const auto& t : g.initializer()) {
    auto e = ElemSize(t.data_type());
    if (e) (*dtypes)[t.name()] = *e;
  }
}

// model_info._known: a non-empty shape without unknown dims.
const Shape* Known(const ShapeMap& shapes, const std::string& name) {
  auto it = shapes.find(name);
  if (it == shapes.end() || it->second.empty()) return nullptr;
  for (const auto& d : it->second)
    if (!d) return nullptr;
  return &it->second;
}

std::optional<SymExpr> TensorBytesOf(const std::string& name,
                                     const ShapeMap& shapes,
                                     const DTypeMap& dtypes) {
  const Shape* s = Known(shapes, name);
  auto e = dtypes.find(name);
  if (s == nullptr || e == dtypes.end()) return std::nullopt;
  SymExpr p(1);
  for (const auto& d : *s) p = p * *d;
  return p * SymExpr(e->second);
}

bool SymEq(const SymExpr& a, const SymExpr& b) {
  return a.terms() == b.terms();
}

// model_info.ModelInfo._infer_shapes (onnx.shape_inference without data
// propagation; a failure leaves the model as it was).
onnx::ModelProto InferShapes(const onnx::ModelProto& model,
                             bool data_prop = false, bool raise = false) {
  onnx::ModelProto inferred = model;
  try {
    onnx::shape_inference::InferShapes(
        inferred, onnx::OpSchemaRegistry::Instance(),
        onnx::ShapeInferenceOptions(false, 0, data_prop));
  } catch (...) {
    if (raise) throw;
    return model;
  }
  return inferred;
}

using Consumers = std::unordered_map<std::string, std::vector<int>>;

Consumers ConsumersOf(const onnx::GraphProto& g) {
  Consumers c;
  for (int i = 0; i < g.node_size(); ++i)
    for (const auto& name : g.node(i).input())
      if (!name.empty()) c[name].push_back(i);
  return c;
}

const std::vector<int>& ConsumersFor(const Consumers& c,
                                     const std::string& name) {
  static const std::vector<int> kNone;
  auto it = c.find(name);
  return it == c.end() ? kNone : it->second;
}

std::unordered_map<std::string, int> ProducersOf(const onnx::GraphProto& g) {
  std::unordered_map<std::string, int> p;
  for (int i = 0; i < g.node_size(); ++i)
    for (const auto& name : g.node(i).output())
      if (!name.empty()) p[name] = i;
  return p;
}

std::unordered_set<std::string> GraphOutputs(const onnx::GraphProto& g) {
  std::unordered_set<std::string> out;
  for (const auto& o : g.output()) out.insert(o.name());
  return out;
}

std::vector<const onnx::GraphProto*> Bodies(const onnx::NodeProto& node) {
  std::vector<const onnx::GraphProto*> out;
  for (const auto& a : node.attribute()) {
    if (a.has_g()) out.push_back(&a.g());
    for (const auto& g : a.graphs()) out.push_back(&g);
  }
  return out;
}

// ---------------------------------------------------------------------------
// The per-kernel traffic model (model_info._kernel_groups / _kernel_traffic
// with view_mode, flash_attention, reduction_fusion and stride_aware off).

const std::set<std::string>& ViewOps() {
  static const auto* s =
      new std::set<std::string>{"Reshape",  "Squeeze", "Unsqueeze", "Flatten",
                                "Identity", "Shape",   "Constant"};
  return *s;
}

const std::set<std::string>& ElementwiseOps() {
  static const auto* s = new std::set<std::string>{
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
  return *s;
}

const std::set<std::string>& MultipassOps() {
  static const auto* s =
      new std::set<std::string>{"Softmax", "LogSoftmax", "LayerNormalization",
                                "RMSNormalization", "GroupNormalization"};
  return *s;
}

bool IsElementwise(const onnx::NodeProto& n) {
  return IsStd(n) && ElementwiseOps().count(n.op_type()) > 0;
}

bool IsEpilogueProducer(const onnx::NodeProto& n) {
  return IsStd(n) && (n.op_type() == "Conv" || n.op_type() == "Gemm" ||
                      n.op_type() == "MatMul");
}

std::vector<std::vector<int>> KernelGroups(const onnx::GraphProto& g,
                                           const Consumers& consumers) {
  const auto producer = ProducersOf(g);
  const auto graph_outputs = GraphOutputs(g);
  const int n = g.node_size();
  std::vector<int> parent(n);
  std::vector<int> matmuls(n);
  for (int i = 0; i < n; ++i) {
    parent[i] = i;
    matmuls[i] = IsEpilogueProducer(g.node(i)) ? 1 : 0;
  }
  auto find = [&](int i) {
    while (parent[i] != i) {
      parent[i] = parent[parent[i]];
      i = parent[i];
    }
    return i;
  };
  auto join = [&](const std::vector<int>& members) {
    std::set<int> roots;
    for (int m : members) roots.insert(find(m));
    int total = 0;
    for (int r : roots) total += matmuls[r];
    if (total > 1) return false;
    const int root = find(members[0]);
    for (int r : roots) parent[r] = root;
    matmuls[root] = total;
    return true;
  };

  std::set<int> merged;
  for (int i = 0; i < n; ++i) {
    const auto& node = g.node(i);
    if (!IsElementwise(node)) continue;
    for (const auto& name : node.input()) {
      auto it = producer.find(name);
      if (it == producer.end()) continue;
      const int p = it->second;
      if (p == i || !IsElementwise(g.node(p))) continue;
      if (ConsumersFor(consumers, name).size() == 1 &&
          !graph_outputs.count(name)) {
        join({p, i});
        merged.insert(p);
        merged.insert(i);
      }
    }
  }

  for (int p = 0; p < n; ++p) {
    const auto& node = g.node(p);
    if (!IsEpilogueProducer(node) || node.output_size() == 0 ||
        node.output(0).empty())
      continue;
    const std::string& out = node.output(0);
    const auto& readers = ConsumersFor(consumers, out);
    if (readers.empty() || graph_outputs.count(out)) continue;
    bool all = true;
    for (int c : readers) all = all && IsElementwise(g.node(c));
    if (!all) continue;
    std::vector<int> members{p};
    members.insert(members.end(), readers.begin(), readers.end());
    if (join(members)) merged.insert(members.begin(), members.end());
  }

  // Groups keyed by root (or -(i + 1) for a lone node), in first-seen order.
  std::map<int, size_t> slot;
  std::vector<std::vector<int>> groups;
  for (int i = 0; i < n; ++i) {
    const bool in_group = IsElementwise(g.node(i)) || merged.count(i);
    const int key = in_group ? find(i) : -(i + 1);
    auto it = slot.find(key);
    if (it == slot.end()) {
      it = slot.emplace(key, groups.size()).first;
      groups.emplace_back();
    }
    groups[it->second].push_back(i);
  }
  return groups;
}

// model_info._node_memory_access with attention_tiled=True.
SymExpr NodeMemoryAccess(const onnx::NodeProto& node, const ShapeMap& shapes,
                         const DTypeMap& dtypes) {
  SymExpr total;
  const bool is_gather =
      IsStd(node) &&
      (node.op_type() == "Gather" || node.op_type() == "GatherND" ||
       node.op_type() == "Slice") &&
      node.input_size() > 0;
  int k = 0;
  auto visit = [&](const std::string& name) {
    const int idx = k++;
    if (name.empty()) return;
    if (is_gather && idx == 0) return;
    if (auto b = TensorBytesOf(name, shapes, dtypes)) total += *b;
  };
  for (const auto& name : node.input()) visit(name);
  for (const auto& name : node.output()) visit(name);
  if (is_gather && node.output_size() > 0 && !node.output(0).empty()) {
    if (auto b = TensorBytesOf(node.output(0), shapes, dtypes)) total += *b;
  }
  return total;
}

// model_info._kernel_traffic: returns the graph's total; adds every kernel's
// traffic (subgraph kernels included, at every level) to *breakdown_sum.
SymExpr GraphTraffic(const onnx::GraphProto& g,
                     const ShapeMap& inherited_shapes,
                     const DTypeMap& inherited_dtypes, SymExpr* breakdown_sum) {
  ShapeMap shapes = inherited_shapes;
  DTypeMap dtypes = inherited_dtypes;
  CollectShapes(g, &shapes);
  CollectDtypes(g, &dtypes);
  const Consumers consumers = ConsumersOf(g);
  const auto graph_outputs = GraphOutputs(g);
  auto nbytes = [&](const std::string& name) {
    if (name.empty()) return SymExpr();
    return TensorBytesOf(name, shapes, dtypes).value_or(SymExpr());
  };

  SymExpr total;
  for (const auto& group : KernelGroups(g, consumers)) {
    SymExpr traffic;
    if (group.size() == 1 && !IsElementwise(g.node(group[0]))) {
      const auto& node = g.node(group[0]);
      if (IsStd(node) && ViewOps().count(node.op_type())) {
        traffic = SymExpr();
      } else {
        traffic = NodeMemoryAccess(node, shapes, dtypes);
        if (IsStd(node) && MultipassOps().count(node.op_type()) &&
            node.input_size() > 0)
          traffic = traffic + nbytes(node.input(0));
      }
      for (const auto* body : Bodies(node))
        traffic = traffic + GraphTraffic(*body, shapes, dtypes, breakdown_sum);
    } else {
      std::set<std::string> produced;
      std::set<int> member_set(group.begin(), group.end());
      for (int i : group)
        for (const auto& o : g.node(i).output())
          if (!o.empty()) produced.insert(o);
      std::unordered_set<std::string> seen;
      for (int i : group) {
        for (const auto& name : g.node(i).input()) {
          if (!name.empty() && !produced.count(name) && !seen.count(name)) {
            seen.insert(name);
            traffic = traffic + nbytes(name);
          }
        }
      }
      for (const auto& o : produced) {  // sorted(produced)
        bool leaves = false;
        for (int c : ConsumersFor(consumers, o))
          leaves = leaves || !member_set.count(c);
        if (leaves || graph_outputs.count(o)) traffic = traffic + nbytes(o);
      }
    }
    total = total + traffic;
    *breakdown_sum = *breakdown_sum + traffic;
  }
  return total;
}

}  // namespace

SymExpr KernelTraffic(const onnx::ModelProto& model) {
  const onnx::ModelProto inferred = InferShapes(model);
  SymExpr sum;
  GraphTraffic(inferred.graph(), {}, {}, &sum);
  return sum;
}

namespace {

// ---------------------------------------------------------------------------
// fusion_advisor

constexpr int kFloatBytes = 4;

onnx::ValueInfoProto FloatValueInfo(const std::string& name,
                                    const Shape& shape) {
  onnx::ValueInfoProto vi;
  vi.set_name(name);
  auto* t = vi.mutable_type()->mutable_tensor_type();
  t->set_elem_type(onnx::TensorProto::FLOAT);
  auto* s = t->mutable_shape();
  for (const auto& d : shape) s->add_dim()->set_dim_value(d->to_int());
  return vi;
}

// fusion_advisor._gridsample_fusion_saving.
std::optional<SymExpr> GridSampleSaving(const onnx::NodeProto& node,
                                        const ShapeMap& shapes,
                                        const DTypeMap& dtypes, int64_t opset,
                                        const ModelExecutor* executor) {
  std::vector<std::string> names;
  for (const auto& n : node.input())
    if (!n.empty()) names.push_back(n);
  if (names.empty() || node.output_size() == 0 || node.output(0).empty())
    return std::nullopt;
  std::vector<std::string> tensors = names;
  tensors.push_back(node.output(0));
  for (const auto& n : tensors) {
    const Shape* s = Known(shapes, n);
    if (s == nullptr) return std::nullopt;
    for (const auto& d : *s)
      if (d->is_symbolic()) return std::nullopt;
    auto e = dtypes.find(n);
    if (e == dtypes.end() || e->second != kFloatBytes) return std::nullopt;
  }
  onnx::ModelProto model;
  model.set_ir_version(10);
  auto* g = model.mutable_graph();
  auto* single = g->add_node();
  for (const auto& n : names) single->add_input(n);
  single->add_output(node.output(0));
  single->set_name("gridsample");
  single->set_op_type("GridSample");
  *single->mutable_attribute() = node.attribute();
  g->set_name("gridsample_fusion");
  for (const auto& n : names) *g->add_input() = FloatValueInfo(n, shapes.at(n));
  *g->add_output() = FloatValueInfo(node.output(0), shapes.at(node.output(0)));
  auto* op = model.add_opset_import();
  op->set_domain("");
  op->set_version(opset);

  const onnx::ModelProto decomposed = Simplify(
      *executor, model, std::vector<std::string>{}, /*constant_folding=*/true,
      /*shape_inference=*/true,
      /*tensor_size_threshold=*/static_cast<size_t>(1.5 * 1024 * 1024 * 1024),
      std::nullopt, nullptr, /*initializers_as_constants=*/true,
      /*include_inline_functions=*/false, /*mutable_initializer=*/false,
      std::nullopt, std::nullopt,
      std::vector<std::string>{"rewrite_gridsample_to_gather"});
  for (const auto& n : decomposed.graph().node())
    if (n.op_type() == "GridSample") return std::nullopt;
  return KernelTraffic(decomposed) - KernelTraffic(model);
}

std::optional<SymExpr> Total(const std::vector<std::optional<SymExpr>>& v) {
  SymExpr t;
  for (const auto& x : v) {
    if (!x) return std::nullopt;
    t = t + *x;
  }
  return t;
}

void CollectCandidates(const onnx::GraphProto& g,
                       const ShapeMap& inherited_shapes,
                       const DTypeMap& inherited_dtypes, int64_t opset,
                       const ModelExecutor* executor,
                       std::vector<FusionCandidate>* out,
                       std::vector<std::string>* notes) {
  ShapeMap shapes = inherited_shapes;
  DTypeMap dtypes = inherited_dtypes;
  CollectShapes(g, &shapes);
  CollectDtypes(g, &dtypes);
  const Consumers consumers = ConsumersOf(g);
  const auto producer = ProducersOf(g);
  const auto graph_outputs = GraphOutputs(g);
  auto nbytes = [&](const std::string& name) -> std::optional<SymExpr> {
    if (name.empty()) return std::nullopt;
    return TensorBytesOf(name, shapes, dtypes);
  };
  auto sole_consumer = [&](const std::string& name) {
    return ConsumersFor(consumers, name).size() == 1 &&
           !graph_outputs.count(name);
  };

  for (const auto& group : KernelGroups(g, consumers)) {
    if (group.size() < 2) continue;
    std::set<int> member_set(group.begin(), group.end());
    FusionCandidate c;
    c.kind = "elementwise_chain";
    std::vector<std::optional<SymExpr>> sizes;
    for (int i : group) {
      c.node_names.push_back(g.node(i).name());
      c.op_types.push_back(g.node(i).op_type());
    }
    for (int i : group) {
      for (const auto& o : g.node(i).output()) {
        if (o.empty()) continue;
        const auto& cons = ConsumersFor(consumers, o);
        if (cons.empty() || graph_outputs.count(o)) continue;
        bool inside = true;
        for (int k : cons) inside = inside && member_set.count(k);
        if (!inside) continue;
        c.tensors.push_back(o);
        sizes.push_back(nbytes(o));
      }
    }
    auto total = Total(sizes);
    if (total) c.bytes_saved = SymExpr(2) * *total;
    out->push_back(std::move(c));
  }

  // Residual Add -> norm, then Where -> Softmax: the producer of input 0.
  auto pairs = [&](const std::string& kind,
                   const std::set<std::string>& consumer_ops,
                   const std::string& producer_op) {
    for (const auto& node : g.node()) {
      if (!(IsStd(node) && consumer_ops.count(node.op_type()) &&
            node.input_size() > 0 && !node.input(0).empty()))
        continue;
      const std::string& x = node.input(0);
      auto it = producer.find(x);
      if (it == producer.end()) continue;
      const auto& prod = g.node(it->second);
      if (!(IsStd(prod) && prod.op_type() == producer_op)) continue;
      FusionCandidate c;
      c.kind = kind;
      c.node_names = {prod.name(), node.name()};
      c.op_types = {prod.op_type(), node.op_type()};
      c.tensors = {x};
      if (auto size = nbytes(x))
        c.bytes_saved = SymExpr(sole_consumer(x) ? 3 : 2) * *size;
      out->push_back(std::move(c));
    }
  };
  pairs("residual_add_norm", {"LayerNormalization", "RMSNormalization"}, "Add");
  pairs("masked_softmax", {"Softmax"}, "Where");

  for (const auto& node : g.node()) {
    if (!(IsStd(node) && node.op_type() == "GridSample")) continue;
    if (executor == nullptr) {
      // The decomposition is constant-folded through a runtime.
      notes->push_back("gridsample_fusion of '" + node.name() +
                       "' not measured: no model executor");
      continue;
    }
    auto saved = GridSampleSaving(node, shapes, dtypes, opset, executor);
    if (!saved) continue;
    FusionCandidate c;
    c.kind = "gridsample_fusion";
    c.node_names = {node.name()};
    c.op_types = {node.op_type()};
    for (const auto& n : node.input())
      if (!n.empty()) c.tensors.push_back(n);
    c.bytes_saved = saved;
    out->push_back(std::move(c));
  }

  for (const auto& node : g.node())
    for (const auto* body : Bodies(node))
      CollectCandidates(*body, shapes, dtypes, opset, executor, out, notes);
}

}  // namespace

std::vector<FusionCandidate> FusionCandidates(const onnx::ModelProto& model,
                                              const ModelExecutor* executor,
                                              std::vector<std::string>* notes) {
  std::vector<std::string> ignored;
  if (notes == nullptr) notes = &ignored;
  int64_t opset = 13;
  for (const auto& o : model.opset_import()) {
    if (o.domain().empty() || o.domain() == "ai.onnx") {
      opset = o.version();
      break;
    }
  }
  const onnx::ModelProto inferred = InferShapes(model);
  std::vector<FusionCandidate> out;
  CollectCandidates(inferred.graph(), {}, {}, opset, executor, &out, notes);
  return out;
}

namespace {

// ---------------------------------------------------------------------------
// local_function_fusion

bool HasSubgraph(const onnx::NodeProto& node) {
  for (const auto& a : node.attribute())
    if (a.has_g() || a.graphs_size() > 0) return true;
  return false;
}

int64_t DefaultOpset(const onnx::ModelProto& model) {
  for (const auto& o : model.opset_import())
    if (o.domain().empty() || o.domain() == "ai.onnx") return o.version();
  throw std::invalid_argument("model has no default ONNX opset import");
}

const std::string& At(const google::protobuf::RepeatedPtrField<std::string>& v,
                      int i) {
  if (i >= v.size()) throw std::out_of_range("list index out of range");
  return v.Get(i);
}

onnx::FunctionProto BuildFunction(const std::string& name,
                                  const onnx::NodeProto& norm, int64_t opset) {
  const bool bias = norm.input_size() > 2 && !norm.input(2).empty();
  onnx::FunctionProto f;
  f.set_domain(kLocalDomain);
  f.set_name(name);
  for (const char* i : {"x", "skip", "scale"}) f.add_input(i);
  if (bias) f.add_input("bias");
  std::vector<std::string> body_outputs;
  for (int k = 0; k < norm.output_size(); ++k) {
    if (!norm.output(k).empty()) {
      body_outputs.push_back("out" + std::to_string(k));
      f.add_output("out" + std::to_string(k));
    } else {
      body_outputs.emplace_back();
    }
  }
  auto* add = f.add_node();
  add->add_input("x");
  add->add_input("skip");
  add->add_output("sum");
  add->set_op_type("Add");
  auto* ln = f.add_node();
  ln->add_input("sum");
  ln->add_input("scale");
  if (bias) ln->add_input("bias");
  for (const auto& o : body_outputs) ln->add_output(o);
  ln->set_name("norm");
  ln->set_op_type("LayerNormalization");
  *ln->mutable_attribute() = norm.attribute();
  auto* op = f.add_opset_import();
  op->set_domain("");
  op->set_version(opset);
  return f;
}

std::vector<std::pair<int, int>> EligiblePairs(const onnx::ModelProto& model) {
  const auto& g = model.graph();
  const auto graph_outputs = GraphOutputs(g);
  const auto producer = ProducersOf(g);
  const Consumers consumers = ConsumersOf(g);
  std::vector<std::pair<int, int>> pairs;
  std::set<int> used;
  for (int i = 0; i < g.node_size(); ++i) {
    const auto& norm = g.node(i);
    if (!(IsStd(norm) && norm.op_type() == "LayerNormalization" &&
          norm.input_size() > 0))
      continue;
    const std::string& x = norm.input(0);
    auto it = producer.find(x);
    if (it == producer.end()) continue;
    const int j = it->second;
    if (used.count(j) || used.count(i)) continue;
    const auto& add = g.node(j);
    if (!(IsStd(add) && add.op_type() == "Add" && add.input_size() == 2 &&
          !add.input(0).empty() && !add.input(1).empty()))
      continue;
    if (HasSubgraph(add) || HasSubgraph(norm)) continue;
    if (ConsumersFor(consumers, x) != std::vector<int>{i} ||
        graph_outputs.count(x))
      continue;
    pairs.emplace_back(j, i);
    used.insert(j);
    used.insert(i);
  }
  return pairs;
}

onnx::ModelProto Outline(const onnx::ModelProto& model,
                         const std::vector<std::pair<int, int>>& pairs) {
  onnx::ModelProto out = model;
  if (pairs.empty()) return out;
  const int64_t opset = DefaultOpset(out);
  auto* g = out.mutable_graph();
  std::map<int, int> by_norm;
  std::set<int> removed;
  for (const auto& [j, i] : pairs) {
    by_norm[i] = j;
    removed.insert(j);
  }
  google::protobuf::RepeatedPtrField<onnx::NodeProto> new_nodes;
  std::vector<onnx::FunctionProto> functions;
  for (int i = 0; i < g->node_size(); ++i) {
    if (removed.count(i)) continue;
    auto it = by_norm.find(i);
    if (it == by_norm.end()) {
      *new_nodes.Add() = g->node(i);
      continue;
    }
    const auto& node = g->node(i);
    const auto& add = g->node(it->second);
    const std::string name =
        "ResidualAddNorm_" + std::to_string(functions.size());
    functions.push_back(BuildFunction(name, node, opset));
    auto* call = new_nodes.Add();
    call->add_input(add.input(0));
    call->add_input(add.input(1));
    call->add_input(At(node.input(), 1));
    if (node.input_size() > 2 && !node.input(2).empty())
      call->add_input(node.input(2));
    for (const auto& o : node.output())
      if (!o.empty()) call->add_output(o);
    call->set_name(name + "_call");
    call->set_op_type(name);
    call->set_domain(kLocalDomain);
  }
  std::set<std::string> dropped;
  for (int j : removed) dropped.insert(At(g->node(j).output(), 0));
  *g->mutable_node() = std::move(new_nodes);
  google::protobuf::RepeatedPtrField<onnx::ValueInfoProto> kept;
  for (const auto& v : g->value_info())
    if (!dropped.count(v.name())) *kept.Add() = v;
  *g->mutable_value_info() = std::move(kept);
  for (auto& f : functions) *out.add_functions() = std::move(f);
  bool has_local = false;
  for (const auto& o : out.opset_import())
    has_local = has_local || o.domain() == kLocalDomain;
  if (!has_local) {
    auto* op = out.add_opset_import();
    op->set_domain(kLocalDomain);
    op->set_version(1);
  }
  return out;
}

// local_function_fusion._has_fused_target.
bool HasFusedTarget(const onnx::NodeProto& add, const onnx::NodeProto& norm,
                    const ShapeMap& shapes, const DTypeMap& dtypes,
                    int64_t opset) {
  if (opset < 17) return false;
  const std::string& x = add.input(0);
  const std::string& skip = add.input(1);
  const Shape* sx = Known(shapes, x);
  const Shape* ss = Known(shapes, skip);
  if (sx == nullptr || ss == nullptr || sx->size() != 3 ||
      sx->size() != ss->size())
    return false;
  for (size_t k = 0; k < sx->size(); ++k)
    if (!SymEq(*(*sx)[k], *(*ss)[k])) return false;
  auto dx = dtypes.find(x), ds = dtypes.find(skip);
  if (dx == dtypes.end() || dx->second != kFloatBytes || ds == dtypes.end() ||
      ds->second != kFloatBytes)
    return false;
  for (int k = 1; k < norm.output_size(); ++k)
    if (!norm.output(k).empty()) return false;
  int64_t axis = -1;
  for (const auto& a : norm.attribute()) {
    if (a.name() == "axis") {
      axis = a.i();
      break;
    }
  }
  if (axis != -1 && axis != 2) return false;
  for (int k = 1; k < norm.input_size(); ++k) {
    const std::string& name = norm.input(k);
    if (name.empty()) continue;
    const Shape* s = Known(shapes, name);
    if (s == nullptr || s->size() != 1) return false;
  }
  return true;
}

// `gain >= threshold` with the dims as positive-integer symbols (each
// monomial >= 1), as sympy decides it: true when the smallest value of
// gain - threshold is >= 0, false when its largest is < 0; otherwise
// undecidable (the Python raised sympy's TypeError).
bool AtLeast(const SymExpr& gain, int64_t threshold) {
  if (!gain.is_symbolic()) return gain.to_int() >= threshold;
  const SymExpr d = gain - SymExpr(threshold);
  int64_t lo = 0, hi = 0;
  bool lo_unbounded = false, hi_unbounded = false;
  for (const auto& [mono, coeff] : d.terms()) {
    if (mono.empty()) {
      lo += coeff;
      hi += coeff;
    } else if (coeff > 0) {
      lo += coeff;  // at all dims 1
      hi_unbounded = true;
    } else {
      hi += coeff;
      lo_unbounded = true;
    }
  }
  if (!lo_unbounded && lo >= 0) return true;
  if (!hi_unbounded && hi < 0) return false;
  throw std::invalid_argument("cannot determine truth value of Relational: " +
                              gain.str() + " >= " + std::to_string(threshold));
}

}  // namespace

OutlineResult OutlineResidualAddNorm(const onnx::ModelProto& model,
                                     int64_t min_bytes_saved,
                                     bool require_fused_target) {
  const SymExpr base = KernelTraffic(model);
  std::vector<std::pair<int, int>> accepted;
  OutlineResult result;
  ShapeMap shapes;
  DTypeMap dtypes;
  const int64_t opset = DefaultOpset(model);
  if (require_fused_target) {
    const onnx::ModelProto inferred =
        InferShapes(model, /*data_prop=*/true, /*raise=*/true);
    CollectShapes(inferred.graph(), &shapes);
    CollectDtypes(inferred.graph(), &dtypes);
  }
  for (const auto& [j, i] : EligiblePairs(model)) {
    if (require_fused_target &&
        !HasFusedTarget(model.graph().node(j), model.graph().node(i), shapes,
                        dtypes, opset))
      continue;
    const SymExpr gain = base - KernelTraffic(Outline(model, {{j, i}}));
    if (AtLeast(gain, min_bytes_saved)) {
      accepted.emplace_back(j, i);
      result.saved_bytes.push_back(gain);
    }
  }
  result.model = Outline(model, accepted);
  return result;
}

namespace {

// ---------------------------------------------------------------------------
// fusion_error (and the parts of fp_error.roundoff_bound / tolerance_for it
// runs: zonotope range hints, the tight pass)

constexpr int64_t kZonotopeMaxInputs = 4096;  // fp_error._ZONOTOPE_MAX_INPUTS
constexpr int64_t kTightMaxSymbols = 8192;    // fp_error._TIGHT_MAX_SYMBOLS

// The Python exception class nanobind raises for a C++ exception.
std::string PyTypeName(const std::exception& e) {
  if (dynamic_cast<const std::bad_alloc*>(&e)) return "MemoryError";
  if (dynamic_cast<const std::out_of_range*>(&e)) return "IndexError";
  if (dynamic_cast<const std::overflow_error*>(&e)) return "OverflowError";
  if (dynamic_cast<const std::invalid_argument*>(&e) ||
      dynamic_cast<const std::domain_error*>(&e) ||
      dynamic_cast<const std::length_error*>(&e) ||
      dynamic_cast<const std::range_error*>(&e))
    return "ValueError";
  return "RuntimeError";
}

std::string PyRepr(const std::string& s) {
  const char q =
      (s.find('\'') != std::string::npos && s.find('"') == std::string::npos)
          ? '"'
          : '\'';
  std::string out(1, q);
  for (char c : s) {
    if (c == '\\' || c == q) out += '\\';
    out += c;
  }
  return out + q;
}

std::string PyList(const std::vector<std::string>& v) {
  std::string out = "[";
  for (size_t k = 0; k < v.size(); ++k) out += (k ? ", " : "") + PyRepr(v[k]);
  return out + "]";
}

// np.max: NaN propagates.
double NpMax(const std::vector<double>& v) {
  double m = -kInf;
  for (double x : v) {
    if (std::isnan(x)) return x;
    if (x > m) m = x;
  }
  return m;
}

bool AnyNonzero(const std::vector<double>& v) {
  for (double x : v)
    if (x != 0.0) return true;  // NaN != 0
  return false;
}

struct Roundoff {
  std::map<std::string, fp_error::Tensor> outputs;
  std::vector<std::string> notes;
};

// fp_error._tighten_errors.
void TightenErrors(const onnx::ModelProto& model, fp_error::Result* fw,
                   std::vector<std::string>* notes) {
  const auto& g = model.graph();
  auto& err = fw->errors;
  auto& local = fw->local;
  if (fw->overflowed) {
    notes->push_back("tight pass skipped: a value may overflow the format");
    return;
  }
  if (!fw->tight_ok) {
    notes->push_back(
        "tight pass skipped: a node's rounding is not expressible as noise "
        "(e.g. Gemm alpha/beta)");
    return;
  }
  for (const auto& t : g.initializer()) {
    auto it = err.find(t.name());
    if (it != err.end() && AnyNonzero(it->second.v)) {
      notes->push_back(
          "tight pass skipped: inputs/constants are not exactly representable "
          "in this precision");
      return;
    }
  }
  std::vector<std::string> names;
  for (const auto& t : fw->local_order)
    if (AnyNonzero(local.at(t).v)) names.push_back(t);
  for (const auto& t : names) {
    for (double x : local.at(t).v) {
      if (!std::isfinite(x)) {
        notes->push_back("tight pass skipped: a rounding radius is unbounded");
        return;
      }
    }
  }
  int64_t n_noise = 0;
  for (const auto& t : names) n_noise += local.at(t).size();
  const int64_t n_symbols = fw->n_free_input_elements + n_noise;
  if (n_symbols > kTightMaxSymbols) {
    notes->push_back("tight pass skipped: " + std::to_string(n_symbols) +
                     " noise symbols > " + std::to_string(kTightMaxSymbols));
    return;
  }
  if (names.empty()) return;
  std::map<std::string, std::string> noise_in;
  for (size_t k = 0; k < names.size(); ++k)
    noise_in[names[k]] = "__fp_noise_" + std::to_string(k);

  auto extended = [&](bool noisy) {
    onnx::ModelProto m = model;
    auto* mg = m.mutable_graph();
    mg->clear_value_info();
    for (const auto& t : names) {
      auto* vi = mg->add_input();
      vi->set_name(noise_in.at(t));
      auto* tt = vi->mutable_type()->mutable_tensor_type();
      tt->set_elem_type(onnx::TensorProto::FLOAT);
      auto* s = tt->mutable_shape();
      for (int64_t d : err.at(t).shape) s->add_dim()->set_dim_value(d);
    }
    if (!noisy) return m;
    google::protobuf::RepeatedPtrField<onnx::NodeProto> nodes;
    for (auto& node : *mg->mutable_node()) {
      std::vector<onnx::NodeProto> adds;
      for (int idx = 0; idx < node.output_size(); ++idx) {
        const std::string o = node.output(idx);
        if (!noise_in.count(o)) continue;
        node.set_output(idx, o + "__pre");
        onnx::NodeProto a;
        a.add_input(o + "__pre");
        a.add_input(noise_in.at(o));
        a.add_output(o);
        a.set_name(o + "__noise");
        a.set_op_type("Add");
        adds.push_back(std::move(a));
      }
      *nodes.Add() = node;
      for (auto& a : adds) *nodes.Add() = std::move(a);
    }
    *mg->mutable_node() = std::move(nodes);
    return m;
  };

  zonotope::DifferenceBound diff;
  try {
    zonotope::DifferenceOptions opts;
    for (const auto& t : names) {
      const auto& r = local.at(t);
      std::vector<double> lo(r.v.size());
      for (size_t k = 0; k < lo.size(); ++k) lo[k] = -r.v[k];
      opts.input_ranges[noise_in.at(t)] = {
          interval::Array::Double(r.shape, std::move(lo)),
          interval::Array::Double(r.shape, r.v)};
    }
    diff = zonotope::BoundDifference(extended(false), extended(true), opts);
  } catch (const std::exception& e) {
    notes->push_back("tight pass failed (" + PyTypeName(e) + ": " + e.what() +
                     "); forward bound kept");
    return;
  }
  int improved = 0;
  for (const auto& o : g.output()) {
    auto d = diff.max_abs.find(o.name());
    auto e = err.find(o.name());
    if (d == diff.max_abs.end() || e == err.end() ||
        d->second.shape != e->second.shape)
      continue;
    const std::vector<double> dv = d->second.AsDouble();
    bool any = false;
    for (size_t k = 0; k < dv.size(); ++k) {
      const double a = e->second.v[k], b = dv[k];
      // np.minimum propagates NaN
      const double m = std::isnan(a) ? a : (std::isnan(b) ? b : std::min(a, b));
      any = any || m < a;
      e->second.v[k] = m;
    }
    improved += any ? 1 : 0;
  }
  for (const auto& n : diff.notes)
    notes->push_back("tight pass (zonotope): " + n);
  notes->push_back("tight pass: tightened " + std::to_string(improved) +
                   " of " + std::to_string(g.output_size()) + " outputs");
}

// fp_error.roundoff_bound(model, precision=precision) with its defaults
// (ranges="auto", tight=True); the box is the model's annotations.
Roundoff RoundoffBoundAuto(const onnx::ModelProto& model,
                           const std::string& precision) {
  fp_error::Options options;
  options.precision = precision;
  std::vector<std::string> notes;
  fp_error::Result fw = fp_error::RoundoffBound(model, options);
  const int64_t n_in = fw.n_input_elements;
  if (n_in > kZonotopeMaxInputs) {
    notes.push_back("zonotope ranges skipped: " + std::to_string(n_in) +
                    " input elements > " + std::to_string(kZonotopeMaxInputs));
  } else {
    bool have_hints = false;
    fp_error::Options hinted = options;
    try {
      const auto z = zonotope::Propagate(model);
      for (const auto& name : z.order) {
        fp_error::Tensor lo, hi;
        z.Bounds(name, &lo.v, &hi.v, &lo.shape);
        hi.shape = lo.shape;
        hinted.range_hints[name] = {std::move(lo), std::move(hi)};
      }
      have_hints = true;
    } catch (const std::exception& e) {
      notes.push_back("zonotope ranges unavailable (" + PyTypeName(e) + ": " +
                      e.what() + "); interval ranges used");
    }
    if (have_hints) fw = fp_error::RoundoffBound(model, hinted);
  }
  notes.insert(notes.end(), fw.notes.begin(), fw.notes.end());
  TightenErrors(model, &fw, &notes);
  notes.insert(notes.end(), fw.output_notes.begin(), fw.output_notes.end());
  Roundoff r;
  for (const auto& o : fw.outputs) r.outputs[o] = fw.errors.at(o);
  r.notes = std::move(notes);
  return r;
}

std::set<std::string> FreeInputs(const onnx::GraphProto& g) {
  std::set<std::string> in;
  for (const auto& i : g.input()) in.insert(i.name());
  for (const auto& t : g.initializer()) in.erase(t.name());
  return in;
}

double Magnitude(const interval::Interval* iv) {
  if (iv == nullptr) return kInf;
  const auto lo = iv->lo->AsDouble();
  const auto hi = iv->hi->AsDouble();
  if (lo.empty()) return 0.0;
  double m = -kInf;
  for (size_t k = 0; k < lo.size(); ++k) {
    const double a = std::fabs(lo[k]), b = std::fabs(hi[k]);
    // np.maximum then np.max: NaN propagates
    const double e = std::isnan(a) ? a : (std::isnan(b) ? b : std::max(a, b));
    if (std::isnan(e)) return e;
    if (e > m) m = e;
  }
  return m;
}

double Ulps(double absolute, double u, double magnitude) {
  if (absolute == 0.0) return 0.0;
  if (!std::isfinite(absolute) || !std::isfinite(magnitude) || magnitude == 0.0)
    return kInf;
  return absolute / (u * magnitude);
}

// The builtin max() over floats: keeps the first of incomparable values.
double PyMax(const std::vector<double>& v, double dflt) {
  if (v.empty()) return dflt;
  double m = v[0];
  for (size_t k = 1; k < v.size(); ++k)
    if (v[k] > m) m = v[k];
  return m;
}

}  // namespace

ErrorBound FusionErrorBound(const onnx::ModelProto& original,
                            const onnx::ModelProto& fused,
                            const std::string& precision) {
  const fp_error::Precision* prec = fp_error::FindPrecision(precision);
  if (prec == nullptr) {
    throw std::invalid_argument("unknown precision " + PyRepr(precision) +
                                "; expected one of ['bf16', 'fp16', 'fp32']");
  }
  std::vector<std::string> orig_outputs, fused_outputs;
  for (const auto& o : original.graph().output())
    orig_outputs.push_back(o.name());
  for (const auto& o : fused.graph().output())
    fused_outputs.push_back(o.name());
  if (orig_outputs != fused_outputs) {
    throw std::invalid_argument(
        "graph outputs differ: " + PyList(orig_outputs) + " vs " +
        PyList(fused_outputs));
  }

  // fp_error.tolerance_for
  const auto in_a = FreeInputs(original.graph());
  const auto in_b = FreeInputs(fused.graph());
  if (in_a != in_b) {
    throw std::invalid_argument(
        "graph inputs differ: " +
        PyList(std::vector<std::string>(in_a.begin(), in_a.end())) + " vs " +
        PyList(std::vector<std::string>(in_b.begin(), in_b.end())));
  }
  const auto diff = zonotope::BoundDifference(original, fused);
  const Roundoff ra = RoundoffBoundAuto(original, precision);
  const Roundoff rb = RoundoffBoundAuto(fused, precision);

  ErrorBound out;
  for (const auto& n : diff.notes) out.notes.push_back("zonotope: " + n);
  for (const auto& n : ra.notes) out.notes.push_back("orig: " + n);
  for (const auto& n : rb.notes) out.notes.push_back("simplified: " + n);

  const auto magnitudes = interval::Propagate(original);
  std::map<std::string, double> atol;
  std::vector<double> atol_values, ulps_values;
  for (const auto& name : orig_outputs) {
    OutputBound b;
    auto d = diff.max_abs.find(name);
    if (d == diff.max_abs.end()) {
      b.real_difference = kInf;
    } else {
      const auto v = d->second.AsDouble();
      b.real_difference = v.empty() ? 0.0 : NpMax(v);
    }
    auto a = ra.outputs.find(name);
    b.roundoff_original = a == ra.outputs.end() ? kInf : NpMax(a->second.v);
    auto f = rb.outputs.find(name);
    b.roundoff_fused = f == rb.outputs.end() ? kInf : NpMax(f->second.v);
    b.absolute = b.real_difference + b.roundoff_original + b.roundoff_fused;
    if (!atol.count(name)) atol_values.push_back(b.absolute);
    atol[name] = b.absolute;
    b.ulps = Ulps(b.absolute, prec->u, Magnitude(magnitudes.Find(name)));
    if (!out.outputs.count(name)) {
      out.output_order.push_back(name);
      ulps_values.push_back(b.ulps);
    } else {
      // a repeated name overwrites the dict entry in place
      const auto pos =
          std::find(out.output_order.begin(), out.output_order.end(), name) -
          out.output_order.begin();
      ulps_values[pos] = b.ulps;
    }
    out.outputs[name] = b;
  }
  // Tolerance.worst: max over the atol dict (in first-insertion order).
  atol_values.clear();
  for (const auto& name : out.output_order) atol_values.push_back(atol[name]);
  out.worst_absolute = atol_values.empty() ? kInf : PyMax(atol_values, kInf);
  out.worst_ulps = PyMax(ulps_values, 0.0);
  return out;
}

}  // namespace fusion

namespace {

json::Value StrList(const std::vector<std::string>& v) {
  std::vector<json::Value> out;
  for (const auto& s : v) out.push_back(json::Value::String(s));
  return json::Value::Array(std::move(out));
}

// A size as model_info._poly_to_metric reads it: [[coeff, [dim, ...]], ...].
json::Value Poly(const SymExpr& e) {
  std::vector<json::Value> terms;
  for (const auto& [mono, coeff] : e.terms()) {
    terms.push_back(
        json::Value::Array({json::Value::Int(coeff), StrList(mono)}));
  }
  return json::Value::Array(std::move(terms));
}

// A float64 for JSON: non-finite values as "inf" / "-inf" / "nan".
json::Value Num(double v) {
  if (std::isnan(v)) return json::Value::String("nan");
  if (std::isinf(v)) return json::Value::String(v > 0 ? "inf" : "-inf");
  return json::Value::Double(v);
}

}  // namespace

void RegisterFusionPasses() {
  {
    PassInfo p;
    p.name = "fusion_candidates";
    p.category = "analysis";
    p.returns_model = false;
    p.description =
        "Advisory: the fusions the per-kernel memory-traffic model could "
        "apply and the bytes each would save -- multi-node elementwise "
        "kernel groups (elementwise_chain), a residual Add feeding "
        "Layer/RMSNormalization (residual_add_norm), a Where feeding Softmax "
        "(masked_softmax) and a GridSample's saving over its decomposition "
        "(gridsample_fusion), control-flow bodies included. The GridSample "
        "decomposition is constant-folded through the model executor (the "
        "built-in one when there is one; without any, GridSample nodes are "
        "skipped with a note). info: {candidates: [{kind, node_names, "
        "op_types, tensors, bytes_saved}], notes}, "
        "bytes_saved as [[coeff, [dim_param, ...]], ...] (a polynomial in "
        "the dim_params) or null when a size is unknown. Port of "
        "onnxsim/fusion_advisor.py fusion_candidates.";
    p.options = {
        OptBool("attention_tiled", true,
                "accepted for parity with kernel_traffic_breakdown; no "
                "candidate kind touches an attention score matrix"),
    };
    p.run = [](const PassArgs& a) {
      (void)a.GetBool("attention_tiled");
      const ModelExecutor* executor = nullptr;
      try {
        executor = &a.executor();
      } catch (const std::invalid_argument&) {
      }
#ifdef ONNXSIM_HAS_ORT
      std::shared_ptr<const ModelExecutor> builtin;
      if (executor == nullptr) {
        builtin = GetBuiltinModelExecutor();
        executor = builtin.get();
      }
#endif
      std::vector<std::string> notes;
      const auto cands = fusion::FusionCandidates(a.model(0), executor, &notes);
      std::vector<json::Value> out;
      for (const auto& c : cands) {
        out.push_back(json::Value::Object({
            {"kind", json::Value::String(c.kind)},
            {"node_names", StrList(c.node_names)},
            {"op_types", StrList(c.op_types)},
            {"tensors", StrList(c.tensors)},
            {"bytes_saved",
             c.bytes_saved ? Poly(*c.bytes_saved) : json::Value::Null()},
        }));
      }
      PassResult r;
      r.info = json::Value::Object(
          {{"candidates", json::Value::Array(std::move(out))},
           {"notes", StrList(notes)}});
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "outline_residual_add_norm";
    p.category = "transform";
    p.description =
        "Outline each residual Add -> LayerNormalization pair (the Add's "
        "sum used only by the norm) into a call to a model-local function "
        "(domain onnxsim.local, ResidualAddNorm_<k>) when its measured "
        "saving under the per-kernel traffic model is at least "
        "min_bytes_saved; with require_fused_target, only pairs a fused "
        "skip-layer-norm kernel can take (opset >= 17, rank-3 float operands "
        "of one static shape, last-axis norm, 1-D scale/bias, no extra "
        "outputs). info: {saved_bytes: [[[coeff, [dim_param, ...]], ...], "
        "...]} per outlined pair in graph order. Port of "
        "onnxsim/local_function_fusion.py outline_residual_add_norm.";
    p.options = {
        OptInt("min_bytes_saved", 0,
               "smallest measured traffic saving (bytes) to outline a pair"),
        OptBool("require_fused_target", true,
                "only outline pairs a fused kernel can take"),
    };
    p.run = [](const PassArgs& a) {
      auto res = fusion::OutlineResidualAddNorm(
          a.model(0), a.GetInt("min_bytes_saved"),
          a.GetBool("require_fused_target"));
      std::vector<json::Value> saved;
      for (const auto& s : res.saved_bytes) saved.push_back(Poly(s));
      PassResult r;
      r.model = std::move(res.model);
      r.info = json::Value::Object(
          {{"saved_bytes", json::Value::Array(std::move(saved))}});
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "fusion_error_bound";
    p.category = "analysis";
    p.returns_model = false;
    p.model_inputs = {"original", "fused"};
    p.description =
        "Certified per-output bound on |run(original) - run(fused)| for a "
        "rewrite exact in real arithmetic (BatchNorm folding, constant "
        "folding), over the input box of each model's onnxsim.range.* "
        "annotations: the two roundoff bounds (fp_roundoff_bound with "
        "zonotope ranges and the correlation-aware tight pass) plus the "
        "zonotope bound on the real difference. info: {output_order, "
        "outputs: {name: {absolute, ulps, real_difference, "
        "roundoff_original, roundoff_fused}}, worst_absolute, worst_ulps, "
        "notes}; non-finite numbers as \"inf\" / \"nan\". Port of "
        "onnxsim/fusion_error.py fusion_error_bound.";
    p.options = {
        OptString("precision", "fp32", "\"fp32\", \"fp16\" or \"bf16\""),
    };
    p.run = [](const PassArgs& a) {
      const auto b = fusion::FusionErrorBound(a.model(0), a.model(1),
                                              a.GetString("precision"));
      std::map<std::string, json::Value> outputs;
      for (const auto& [name, o] : b.outputs) {
        outputs[name] = json::Value::Object({
            {"absolute", Num(o.absolute)},
            {"ulps", Num(o.ulps)},
            {"real_difference", Num(o.real_difference)},
            {"roundoff_original", Num(o.roundoff_original)},
            {"roundoff_fused", Num(o.roundoff_fused)},
        });
      }
      PassResult r;
      r.info = json::Value::Object({
          {"output_order", StrList(b.output_order)},
          {"outputs", json::Value::Object(std::move(outputs))},
          {"worst_absolute", Num(b.worst_absolute)},
          {"worst_ulps", Num(b.worst_ulps)},
          {"notes", StrList(b.notes)},
      });
      return r;
    };
    RegisterPass(std::move(p));
  }
}

}  // namespace onnxsim
