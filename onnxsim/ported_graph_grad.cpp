// SPDX-License-Identifier: Apache-2.0
//
// See ported_graph_grad.h. The rules below are transcriptions of the
// same-named rules in onnxsim/graph_grad.py, node for node and in the same
// order -- graph_grad.cpp's two conventions apply here too: every
// sub-expression that emits is hoisted into a named local in Python's
// left-to-right evaluation order (the builder's counter numbers names in
// emission order, and names are part of the parity contract), and a hint
// the Python left implicit (`hint or op_type.lower()`) is spelled out.

#include "ported_graph_grad.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "graph_grad_model.h"
#include "pass_registry.h"
#include "qat_graph_builder.h"

namespace onnxsim {

namespace {

using Shape = std::vector<int64_t>;
using OptStr = std::optional<std::string>;

// ---------------------------------------------------------------------------
// Small helpers

const onnx::AttributeProto* FindAttr(const onnx::NodeProto& node,
                                     const std::string& name) {
  for (const onnx::AttributeProto& a : node.attribute()) {
    if (a.name() == name) return &a;
  }
  return nullptr;
}

onnx::AttributeProto IntAttr(const std::string& name, int64_t value) {
  onnx::AttributeProto a;
  a.set_name(name);
  a.set_type(onnx::AttributeProto::INT);
  a.set_i(value);
  return a;
}

std::string Quoted(const std::string& s) { return "'" + s + "'"; }

// A shape as Python prints a tuple: "(2, 3)", "(3,)", "()".
std::string TupleStr(const Shape& shape, size_t begin = 0) {
  std::string out = "(";
  for (size_t i = begin; i < shape.size(); ++i) {
    if (i != begin) out += ", ";
    out += std::to_string(shape[i]);
  }
  if (shape.size() - begin == 1) out += ",";
  return out + ")";
}

std::string Where(const onnx::NodeProto& node) {
  return "(node " + Quoted(node.output_size() > 0 ? node.output(0) : "") + ")";
}

// _attr(node, "alpha", default) for LeakyRelu/Elu: an INT or FLOAT attribute
// as a finite double; anything else is refused the way the Python refuses a
// non-scalar or non-finite alpha.
double ScalarAlpha(const onnx::NodeProto& node, double fallback) {
  const onnx::AttributeProto* a = FindAttr(node, "alpha");
  double alpha = fallback;
  if (a != nullptr) {
    if (a->type() == onnx::AttributeProto::FLOAT) {
      alpha = a->f();
    } else if (a->type() == onnx::AttributeProto::INT) {
      alpha = static_cast<double>(a->i());
    } else {
      alpha = std::nan("");
    }
  }
  if (!std::isfinite(alpha)) {
    throw UnsupportedOpError(node.op_type() +
                             " alpha must be a finite scalar " + Where(node));
  }
  return alpha;
}

GradList Single(const OptStr& g) { return GradList{g}; }

// ---------------------------------------------------------------------------
// _PYTHON_ONLY_RULES

GradList GradPReluScalar(BackwardContext& ctx, const onnx::NodeProto& node,
                         const GradList& gs) {
  if (node.input_size() != 2 || node.input(0).empty() ||
      node.input(1).empty()) {
    throw UnsupportedOpError("PRelu requires data and slope inputs " +
                             Where(node));
  }
  const std::string& g = *gs[0];
  const std::string& x = node.input(0);
  const std::string& slope = node.input(1);
  const Shape x_shape = ctx.ShapeOf(x);
  const Shape slope_shape = ctx.ShapeOf(slope);
  const Shape y_shape = ctx.ShapeOf(node.output(0));
  if (y_shape != x_shape) {
    throw UnsupportedOpError("PRelu output shape " + TupleStr(y_shape) +
                             " does not match data shape " + TupleStr(x_shape) +
                             " " + Where(node));
  }
  for (int64_t d : slope_shape) {
    if (d != 1) {
      throw UnsupportedOpError(
          "PRelu currently requires a scalar (size-one) slope, got shape " +
          TupleStr(slope_shape) + " " + Where(node));
    }
  }
  GraphBuilder& b = ctx.b();
  const std::string zero = b.Const(0.0f, "prelu_zero");
  const std::string negative = b.Op("Less", {x, zero}, "less");
  const std::string negative_mask =
      b.Op("Cast", {negative}, {IntAttr("to", b.float_type())}, "cast");
  const std::string one = b.Const(1.0f, "prelu_one");
  const std::string nonnegative_mask = b.Sub(one, negative_mask);
  const std::string slope_term = b.Mul(negative_mask, slope);
  const std::string dx_factor = b.Add(nonnegative_mask, slope_term);
  const std::string dx = b.Mul(g, dx_factor);
  const std::string gx = b.Mul(g, x);
  const std::string dslope_full = b.Mul(gx, negative_mask);
  const std::string dslope = ctx.ReduceTo(dslope_full, y_shape, slope_shape);
  return {dx, dslope};
}

GradList GradLeakyRelu(BackwardContext& ctx, const onnx::NodeProto& node,
                       const GradList& gs) {
  if (node.input_size() != 1 || node.input(0).empty()) {
    throw UnsupportedOpError("LeakyRelu requires exactly one data input " +
                             Where(node));
  }
  const double alpha = ScalarAlpha(node, 0.01);
  GraphBuilder& b = ctx.b();
  const std::string zero = b.Const(0.0f, "leaky_zero");
  const std::string gt = b.Op("Greater", {node.input(0), zero}, "greater");
  const std::string positive =
      b.Op("Cast", {gt}, {IntAttr("to", b.float_type())}, "cast");
  const std::string one = b.Const(1.0f, "leaky_one");
  const std::string nonpositive = b.Sub(one, positive);
  const std::string alpha_const =
      b.Const(static_cast<float>(alpha), "leaky_alpha");
  const std::string slope = b.Mul(alpha_const, nonpositive);
  const std::string derivative = b.Add(positive, slope);
  return Single(b.Mul(*gs[0], derivative));
}

GradList GradElu(BackwardContext& ctx, const onnx::NodeProto& node,
                 const GradList& gs) {
  if (node.input_size() != 1 || node.input(0).empty()) {
    throw UnsupportedOpError("Elu requires exactly one data input " +
                             Where(node));
  }
  const double alpha = ScalarAlpha(node, 1.0);
  GraphBuilder& b = ctx.b();
  const std::string zero = b.Const(0.0f, "elu_zero");
  const std::string negative = b.Op("Less", {node.input(0), zero}, "less");
  const std::string negative_mask =
      b.Op("Cast", {negative}, {IntAttr("to", b.float_type())}, "cast");
  const std::string one = b.Const(1.0f, "elu_one");
  const std::string nonnegative_mask = b.Sub(one, negative_mask);
  const std::string alpha_const =
      b.Const(static_cast<float>(alpha), "elu_alpha");
  const std::string negative_derivative = b.Add(node.output(0), alpha_const);
  const std::string negative_term = b.Mul(negative_mask, negative_derivative);
  const std::string derivative = b.Add(nonnegative_mask, negative_term);
  return Single(b.Mul(*gs[0], derivative));
}

GradList GradSoftplus(BackwardContext& ctx, const onnx::NodeProto& node,
                      const GradList& gs) {
  if (node.input_size() != 1 || node.input(0).empty()) {
    throw UnsupportedOpError("Softplus requires exactly one data input " +
                             Where(node));
  }
  GraphBuilder& b = ctx.b();
  const std::string neg_x = b.Op("Neg", {node.input(0)}, "neg");
  const std::string exp_neg_x = b.Op("Exp", {neg_x}, "exp");
  const std::string one = b.Const(1.0f, "softplus_one");
  const std::string denominator = b.Add(one, exp_neg_x);
  return Single(b.Div(*gs[0], denominator));
}

GradList GradGlobalAveragePool(BackwardContext& ctx,
                               const onnx::NodeProto& node,
                               const GradList& gs) {
  if (node.input_size() != 1 || node.input(0).empty()) {
    throw UnsupportedOpError(
        "GlobalAveragePool requires exactly one data input " + Where(node));
  }
  const Shape x_shape = ctx.ShapeOf(node.input(0));
  const Shape y_shape = ctx.ShapeOf(node.output(0));
  const size_t rank = x_shape.size();
  if (rank < 3) {
    throw UnsupportedOpError("GlobalAveragePool requires rank >= 3, got " +
                             TupleStr(x_shape) + " " + Where(node));
  }
  Shape expected(x_shape.begin(), x_shape.begin() + 2);
  expected.resize(rank, 1);
  if (y_shape != expected) {
    throw UnsupportedOpError("GlobalAveragePool output shape " +
                             TupleStr(y_shape) + " does not match expected " +
                             TupleStr(expected) + " " + Where(node));
  }
  int64_t count = 1;
  Shape scale_dims = {1, 1};
  for (size_t i = 2; i < rank; ++i) {
    if (x_shape[i] <= 0) {
      throw UnsupportedOpError(
          "GlobalAveragePool requires known positive spatial dimensions, "
          "got " +
          TupleStr(x_shape, 2) + " " + Where(node));
    }
    count *= x_shape[i];
    scale_dims.push_back(x_shape[i]);
  }
  GraphBuilder& b = ctx.b();
  // np.full(..., 1.0 / float(count), dtype=np.float32): the reciprocal in
  // double, rounded once to float32.
  const std::string scale = b.ConstFill(1.0 / static_cast<double>(count),
                                        scale_dims, "global_avg_pool_scale");
  return Single(b.Mul(*gs[0], scale));
}

GradList GradIsNaN(BackwardContext&, const onnx::NodeProto&, const GradList&) {
  // A boolean output with no gradient; the rule exists so the walk can step
  // over an IsNaN guard (see _grad_is_nan).
  return GradList{std::nullopt};
}

GradList GradDepthToSpace(BackwardContext& ctx, const onnx::NodeProto& node,
                          const GradList& gs) {
  const Shape shape = ctx.ShapeOf(node.input(0));
  if (shape.size() != 4) {
    throw UnsupportedOpError(
        "DepthToSpace with a non-static or non-rank-4 input shape " +
        TupleStr(shape) + " is not differentiated here " + Where(node));
  }
  const int64_t n = shape[0], c = shape[1], h = shape[2], w = shape[3];
  const onnx::AttributeProto* bs_attr = FindAttr(node, "blocksize");
  const int64_t bs = bs_attr == nullptr ? 0 : bs_attr->i();
  if (bs == 0) {
    // The Python divides by zero here (ZeroDivisionError); refuse instead.
    throw UnsupportedOpError("DepthToSpace needs a nonzero blocksize " +
                             Where(node));
  }
  const onnx::AttributeProto* mode_attr = FindAttr(node, "mode");
  const std::string mode = mode_attr == nullptr ? "DCR" : mode_attr->s();
  // Python's floor division, for a (pathological) negative channel count.
  const int64_t sq = bs * bs;
  int64_t q = c / sq;
  if ((c % sq != 0) && ((c < 0) != (sq < 0))) --q;
  Shape tmp_shape;
  std::vector<int64_t> perm;
  if (mode == "CRD") {
    tmp_shape = {n, q, bs, bs, h, w};
    perm = {0, 1, 4, 2, 5, 3};
  } else {
    tmp_shape = {n, bs, bs, q, h, w};
    perm = {0, 3, 4, 1, 5, 2};
  }
  Shape transposed_shape;
  for (int64_t p : perm) transposed_shape.push_back(tmp_shape[p]);
  std::vector<int64_t> inverse(6, 0);
  for (size_t position = 0; position < perm.size(); ++position) {
    inverse[perm[position]] = static_cast<int64_t>(position);
  }
  GraphBuilder& b = ctx.b();
  const std::string t_shape = b.ConstInt64(transposed_shape, "shape");
  const std::string g_t = b.Op("Reshape", {*gs[0], t_shape}, "reshape");
  const std::string g_tmp = b.Transpose(g_t, inverse);
  const std::string x_shape = b.ConstInt64({n, c, h, w}, "shape");
  return Single(b.Op("Reshape", {g_tmp, x_shape}, "reshape"));
}

// Straight-through estimators: a Q/DQ pair differentiates as the identity.
GradList GradStraightThrough(BackwardContext&, const onnx::NodeProto& node,
                             const GradList& gs) {
  GradList grads{gs[0]};
  grads.resize(std::max(node.input_size(), 1), std::nullopt);
  return grads;
}

// ---------------------------------------------------------------------------
// _MULTI_OUTPUT_RULES

GradList GradSplit(BackwardContext& ctx, const onnx::NodeProto& node,
                   const GradList& gs) {
  const std::string& x = node.input(0);
  const Shape in_shape = ctx.ShapeOf(x);
  const int64_t rank = static_cast<int64_t>(in_shape.size());
  const onnx::AttributeProto* axis_attr = FindAttr(node, "axis");
  int64_t axis = axis_attr == nullptr ? 0 : axis_attr->i();
  if (axis < 0) axis += rank;
  if (axis < 0 || axis >= rank) {
    throw UnsupportedOpError("Split's axis " + std::to_string(axis) +
                             " is out of range for a rank-" +
                             std::to_string(rank) + " input " + Where(node));
  }
  bool any = false;
  for (const OptStr& g : gs) any = any || g.has_value();
  if (!any) return GradList(static_cast<size_t>(node.input_size()));

  const int64_t width = in_shape[static_cast<size_t>(axis)];
  std::vector<int64_t> out_sizes;
  int64_t total = 0;
  for (const std::string& out_name : node.output()) {
    const Shape out_shape = ctx.ShapeOf(out_name);
    if (static_cast<int64_t>(out_shape.size()) != rank) {
      throw UnsupportedOpError("Split output " + Quoted(out_name) +
                               " has rank " + std::to_string(out_shape.size()) +
                               ", its input " + Quoted(x) + " has rank " +
                               std::to_string(rank) + " " + Where(node));
    }
    out_sizes.push_back(out_shape[static_cast<size_t>(axis)]);
    total += out_sizes.back();
  }
  if (total != width) {
    throw UnsupportedOpError("Split's outputs sum to " + std::to_string(total) +
                             " along axis " + std::to_string(axis) +
                             ", but its input " + Quoted(x) + " has " +
                             std::to_string(width) + " there " + Where(node));
  }

  std::vector<int64_t> perm;
  for (int64_t i = 0; i < rank; ++i) {
    if (i != axis) perm.push_back(i);
  }
  perm.push_back(axis);
  bool identity_perm = true;
  for (int64_t i = 0; i < rank; ++i) {
    identity_perm = identity_perm && perm[static_cast<size_t>(i)] == i;
  }
  std::vector<int64_t> inv_perm(static_cast<size_t>(rank));
  for (int64_t i = 0; i < rank; ++i) {
    inv_perm[static_cast<size_t>(perm[static_cast<size_t>(i)])] = i;
  }

  GraphBuilder& b = ctx.b();
  OptStr acc;
  int64_t offset = 0;
  for (size_t k = 0; k < gs.size() && k < out_sizes.size(); ++k) {
    const int64_t size = out_sizes[k];
    if (gs[k].has_value()) {
      const std::string g_t =
          identity_perm ? *gs[k] : b.Transpose(*gs[k], perm);
      std::vector<float> selector(static_cast<size_t>(size * width), 0.0f);
      for (int64_t r = 0; r < size; ++r) {
        selector[static_cast<size_t>(r * width + offset + r)] = 1.0f;
      }
      const std::string sel = b.Const(selector, {size, width}, "split_sel");
      const std::string term = b.MatMul(g_t, sel);
      acc = acc.has_value() ? b.Add(*acc, term) : term;
    }
    offset += size;
  }
  const std::string dx = identity_perm ? *acc : b.Transpose(*acc, inv_perm);
  GradList grads{dx};
  grads.resize(static_cast<size_t>(node.input_size()), std::nullopt);
  return grads;
}

GradList GradInferenceDropout(BackwardContext& ctx, const onnx::NodeProto& node,
                              const GradList& gs) {
  if (node.input_size() > 2 && !node.input(2).empty()) {
    const onnx::TensorProto* training = ctx.Constant(node.input(2));
    if (training == nullptr) {
      throw UnsupportedOpError(
          "Dropout training_mode must be a constant false initializer " +
          Where(node));
    }
    int64_t count = 1;
    for (int64_t d : training->dims()) count *= d;
    // numpy_helper.to_array would fail on external or missing data.
    const bool external =
        training->data_location() == onnx::TensorProto::EXTERNAL;
    if (training->data_type() == onnx::TensorProto::BOOL) {
      const int64_t available =
          training->has_raw_data()
              ? static_cast<int64_t>(training->raw_data().size())
              : training->int32_data_size();
      if (external || available != count) {
        throw UnsupportedOpError(
            "Dropout training_mode is not a readable constant " + Where(node));
      }
      const bool value = training->has_raw_data()
                             ? (count > 0 && training->raw_data()[0] != 0)
                             : (count > 0 && training->int32_data(0) != 0);
      if (count != 1 || value) {
        throw UnsupportedOpError("Dropout training_mode must be scalar false " +
                                 Where(node));
      }
    } else {
      if (external) {
        throw UnsupportedOpError(
            "Dropout training_mode is not a readable constant " + Where(node));
      }
      throw UnsupportedOpError("Dropout training_mode must be scalar false " +
                               Where(node));
    }
  }
  GradList grads{gs.empty() ? std::nullopt : gs[0]};
  grads.resize(static_cast<size_t>(std::max(node.input_size(), 1)),
               std::nullopt);
  return grads;
}

// ---------------------------------------------------------------------------
// The builder-fragment protocol

// onnx.helper.make_node(..., domain="") marks the (proto2) domain field as
// present; GraphBuilder::OpInto leaves it unset. Same graph, different
// bytes -- so every node a delta carries gets the explicit empty domain.
void NormalizeDomains(onnx::GraphProto* graph) {
  for (onnx::NodeProto& node : *graph->mutable_node()) {
    if (!node.has_domain()) node.set_domain("");
  }
}

// The delta model: `nodes` and `initializers` from the given offsets on, the
// builder's functions, opset 17 / IR 8 like a step graph.
onnx::ModelProto DeltaModel(const GraphBuilder& b, size_t node_begin,
                            size_t init_begin) {
  onnx::ModelProto model;
  model.set_ir_version(kStepGraphIrVersion);
  onnx::OperatorSetIdProto* opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(kStepGraphOpset);
  std::set<std::string> domains;
  for (const onnx::FunctionProto& fn : b.functions()) {
    *model.add_functions() = fn;
    domains.insert(fn.domain());
  }
  for (const std::string& d : domains) {
    onnx::OperatorSetIdProto* fn_opset = model.add_opset_import();
    fn_opset->set_domain(d);
    fn_opset->set_version(1);
  }
  onnx::GraphProto* graph = model.mutable_graph();
  graph->set_name("graph_grad_fragment");
  for (size_t i = node_begin; i < b.nodes().size(); ++i) {
    *graph->add_node() = b.nodes()[i];
  }
  for (size_t i = init_begin; i < b.initializer().size(); ++i) {
    *graph->add_initializer() = b.initializer()[i];
  }
  NormalizeDomains(graph);
  return model;
}

// Shapes from a model's value_info/input/output, first declaration winning.
std::map<std::string, Shape> ShapesOf(const onnx::GraphProto& graph) {
  std::map<std::string, Shape> shapes;
  const auto take = [&](const onnx::ValueInfoProto& vi) {
    if (!vi.type().has_tensor_type() || !vi.type().tensor_type().has_shape()) {
      return;
    }
    if (shapes.count(vi.name()) != 0) return;
    Shape dims;
    for (const auto& d : vi.type().tensor_type().shape().dim()) {
      if (!d.has_dim_value()) {
        throw std::invalid_argument(
            "graph_grad_build_backward: tensor " + Quoted(vi.name()) +
            " has a symbolic or unknown dimension; only static shapes are "
            "differentiated here");
      }
      dims.push_back(d.dim_value());
    }
    shapes.emplace(vi.name(), std::move(dims));
  };
  for (const auto& vi : graph.value_info()) take(vi);
  for (const auto& vi : graph.input()) take(vi);
  for (const auto& vi : graph.output()) take(vi);
  return shapes;
}

// The marker a binding uses to re-raise graph_grad's own refusal type
// (Python: graph_grad.UnsupportedOpError, a ValueError subclass).
constexpr const char* kUnsupportedMarker = "UnsupportedOpError: ";

json::Value StringArray(const std::vector<std::string>& items) {
  std::vector<json::Value> out;
  for (const std::string& s : items) out.push_back(json::Value::String(s));
  return json::Value::Array(std::move(out));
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

// The shared constants interned since `before`, as [[name, value], ...].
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

std::set<std::string> SharedNames(const GraphBuilder& b) {
  std::set<std::string> names;
  for (const auto& entry : b.shared_consts()) names.insert(entry.second);
  return names;
}

std::vector<PassOptionSpec> BuilderOptions() {
  return {
      OptString("prefix", "", "the builder's name prefix"),
      OptInt("counter", 0, "the builder's name counter before this call"),
      Opt("shared_const_values", PassOptionType::kFloatList, "[]",
          "values of the builder's interned scalar constants"),
      Opt("shared_const_names", PassOptionType::kStringList, "[]",
          "names of the builder's interned scalar constants, same order"),
  };
}

// The value info a step-graph input/output is declared with in `body`.
const onnx::ValueInfoProto* Declared(const onnx::GraphProto& graph,
                                     const std::string& name) {
  for (const auto& vi : graph.input()) {
    if (vi.name() == name) return &vi;
  }
  return nullptr;
}

}  // namespace

const ExtraGradRules& PortedGradRules() {
  static const ExtraGradRules* rules = [] {
    auto* r = new ExtraGradRules();
    r->single_output = {
        {"DepthToSpace", &GradDepthToSpace},
        {"DequantizeLinear", &GradStraightThrough},
        {"Elu", &GradElu},
        {"GlobalAveragePool", &GradGlobalAveragePool},
        {"IsNaN", &GradIsNaN},
        {"LeakyRelu", &GradLeakyRelu},
        {"PRelu", &GradPReluScalar},
        {"QuantizeLinear", &GradStraightThrough},
        {"Softplus", &GradSoftplus},
    };
    r->multi_output = {
        {"Dropout", &GradInferenceDropout},
        {"Split", &GradSplit},
    };
    return r;
  }();
  return *rules;
}

std::vector<std::string> DefaultBackwardOpTypes() {
  std::set<std::string> ops(SupportedOps().begin(), SupportedOps().end());
  for (const auto& e : PortedGradRules().single_output) ops.insert(e.first);
  for (const auto& e : PortedGradRules().multi_output) ops.insert(e.first);
  return std::vector<std::string>(ops.begin(), ops.end());
}

BackwardFragment GraphGradBackward(
    const onnx::ModelProto& slice,
    const std::vector<std::pair<std::string, std::string>>& grad_outputs,
    const std::vector<std::string>& targets, const std::string& prefix,
    int64_t counter, GradRuleSet rules) {
  GraphBuilder b(prefix);
  b.ResumeNumbering(counter);
  for (const onnx::TensorProto& t : slice.graph().initializer()) {
    b.initializer().push_back(t);
  }
  const size_t init_begin = b.initializer().size();
  const std::vector<onnx::NodeProto> nodes(slice.graph().node().begin(),
                                           slice.graph().node().end());
  const std::map<std::string, Shape> shapes = ShapesOf(slice.graph());
  std::map<std::string, std::string> seeds;
  for (const auto& entry : grad_outputs) seeds.insert(entry);

  std::map<std::string, std::string> grads;
  switch (rules) {
    case GradRuleSet::kDefault:
      grads = BuildBackwardWithExtraRules(b, nodes, shapes, seeds, targets,
                                          PortedGradRules());
      break;
    case GradRuleSet::kSupported:
      grads = BuildBackward(b, nodes, shapes, seeds, targets);
      break;
    case GradRuleSet::kHandWritten:
      grads =
          BuildBackwardWithHandWrittenRules(b, nodes, shapes, seeds, targets);
      break;
  }
  BackwardFragment out;
  out.delta = DeltaModel(b, 0, init_begin);
  for (const std::string& t : targets) out.gradients.emplace_back(t, grads[t]);
  out.counter = b.counter();
  return out;
}

void RegisterGraphGradPasses() {
  {
    PassInfo p;
    p.name = "graph_grad_build_backward";
    p.category = "training";
    p.description =
        "Reverse-mode AD over a slice of an ONNX graph, the gradient emitted "
        "as ordinary ONNX nodes from a WebGPU/WebNN/NPU-friendly op set. The "
        "input model's nodes are the forward slice (topologically ordered), "
        "its initializers the constants a rule may read (shape/axes/pads "
        "operands), its value_info/input/output entries the static shape of "
        "every tensor the slice touches. Returns only the new nodes, "
        "initializers and model-local functions, named "
        "<prefix><hint>_<n> from `counter` on, so they append to a "
        "qat_graph.GraphBuilder in place. info: {gradients: [[target, "
        "tensor], ...], counter}. Refusals carry the prefix "
        "'UnsupportedOpError: '. Port of onnxsim/graph_grad.py "
        "build_backward with its default rule table (graph_grad.cpp plus "
        "the Python-only and multi-output rules in ported_graph_grad.cpp).";
    p.model_inputs = {"slice"};
    p.options = {
        Opt("grad_outputs", PassOptionType::kStringPairList, "",
            "[[forward tensor, tensor holding dL/d(it)], ...]: the seeds"),
        Opt("targets", PassOptionType::kStringList, "",
            "tensors to return gradients for"),
        OptString("prefix", "", "the builder's name prefix"),
        OptInt("counter", 0, "the builder's name counter before this call"),
        OptString("rules", "default",
                  "\"default\" (build_backward's table), \"supported\" "
                  "(SUPPORTED_OPS only) or \"hand_written\" (Add/BN/... "
                  "without the onnxscript templates)"),
    };
    p.run = [](const PassArgs& a) {
      const std::string which = a.GetString("rules");
      GradRuleSet rules = GradRuleSet::kDefault;
      if (which == "supported") {
        rules = GradRuleSet::kSupported;
      } else if (which == "hand_written") {
        rules = GradRuleSet::kHandWritten;
      } else if (which != "default") {
        throw std::invalid_argument(
            "graph_grad_build_backward: unknown rules " + Quoted(which));
      }
      BackwardFragment f;
      try {
        f = GraphGradBackward(a.model(0), a.GetStringPairList("grad_outputs"),
                              a.GetStringList("targets"), a.GetString("prefix"),
                              a.GetInt("counter"), rules);
      } catch (const UnsupportedOpError& e) {
        throw std::invalid_argument(std::string(kUnsupportedMarker) + e.what());
      }
      PassResult r;
      r.model = std::move(f.delta);
      std::vector<json::Value> pairs;
      for (const auto& g : f.gradients) {
        pairs.push_back(json::Value::Array(
            {json::Value::String(g.first), json::Value::String(g.second)}));
      }
      r.info.MutableObject()["gradients"] =
          json::Value::Array(std::move(pairs));
      r.info.MutableObject()["counter"] = json::Value::Int(f.counter);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "graph_grad_gradient_model";
    p.category = "training";
    p.description =
        "The gradient of a whole model: the forward nodes a scalar float "
        "`loss` needs, followed by the nodes computing d loss / d wrt[k] "
        "(graph_grad's rules), with one output <prefix>grad_<k> per wrt. "
        "Shapes come from onnx shape inference; a wrt the loss does not "
        "reach gets a zero. Same as the C API's onnxsim_gradient_model "
        "(graph_grad_model.h BuildGradientModel). Refusals carry the prefix "
        "'UnsupportedOpError: '.";
    p.options = {
        Opt("loss", PassOptionType::kString, "", "the scalar loss value"),
        Opt("wrt", PassOptionType::kStringList, "",
            "values to differentiate against"),
        OptString("prefix", "grad_", "prefix of every new tensor name"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      try {
        r.model =
            BuildGradientModel(a.model(0), a.GetString("loss"),
                               a.GetStringList("wrt"), a.GetString("prefix"));
      } catch (const UnsupportedOpError& e) {
        throw std::invalid_argument(std::string(kUnsupportedMarker) + e.what());
      }
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "qat_adam_update";
    p.category = "training";
    p.description =
        "Emits one Adam step (param', m', v') as ONNX nodes, the "
        "bias-correction factors fed as per-step scalars and beta1/beta2/eps "
        "interned as shared constants. Takes no model; returns the new nodes "
        "and initializers of a qat_graph.GraphBuilder resumed at "
        "(prefix, counter, shared constants). info: {outputs: [param', m', "
        "v'], counter, shared_consts: [[name, value], ...] (newly interned)}. "
        "Port of onnxsim/qat_graph.py adam_update.";
    p.model_inputs = {};
    p.options = {
        Opt("param", PassOptionType::kString, "", ""),
        Opt("grad", PassOptionType::kString, "", ""),
        Opt("m", PassOptionType::kString, "", ""),
        Opt("v", PassOptionType::kString, "", ""),
        Opt("lr", PassOptionType::kString, "", ""),
        Opt("m_correction", PassOptionType::kString, "", ""),
        Opt("v_correction", PassOptionType::kString, "", ""),
        OptFloat("eps", static_cast<double>(kAdamEps), "Adam's epsilon"),
    };
    for (PassOptionSpec& o : BuilderOptions()) p.options.push_back(o);
    p.run = [](const PassArgs& a) {
      GraphBuilder b(a.GetString("prefix"));
      ResumeBuilder(b, a);
      const std::set<std::string> before = SharedNames(b);
      const AdamOutputs o = AdamUpdate(
          b, a.GetString("param"), a.GetString("grad"), a.GetString("m"),
          a.GetString("v"), a.GetString("lr"), a.GetString("m_correction"),
          a.GetString("v_correction"), static_cast<float>(a.GetFloat("eps")));
      PassResult r;
      r.model = DeltaModel(b, 0, 0);
      r.info.MutableObject()["outputs"] =
          StringArray({o.param_next, o.m_next, o.v_next});
      r.info.MutableObject()["counter"] = json::Value::Int(b.counter());
      r.info.MutableObject()["shared_consts"] = NewSharedConsts(b, before);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "qat_sgd_momentum_update";
    p.category = "training";
    p.description =
        "Emits one heavy-ball momentum SGD step (param', mom') as ONNX "
        "nodes, `momentum` interned as a shared constant. Takes no model; "
        "returns the new nodes and initializers of a qat_graph.GraphBuilder "
        "resumed at (prefix, counter, shared constants). info: {outputs: "
        "[param', mom'], counter, shared_consts}. Port of "
        "onnxsim/qat_graph.py sgd_momentum_update.";
    p.model_inputs = {};
    p.options = {
        Opt("param", PassOptionType::kString, "", ""),
        Opt("grad", PassOptionType::kString, "", ""),
        Opt("mom", PassOptionType::kString, "", ""),
        Opt("lr", PassOptionType::kString, "", ""),
        OptFloat("momentum", static_cast<double>(kSgdMomentum),
                 "the momentum decay"),
    };
    for (PassOptionSpec& o : BuilderOptions()) p.options.push_back(o);
    p.run = [](const PassArgs& a) {
      GraphBuilder b(a.GetString("prefix"));
      ResumeBuilder(b, a);
      const std::set<std::string> before = SharedNames(b);
      const SgdMomentumOutputs o = SgdMomentumUpdate(
          b, a.GetString("param"), a.GetString("grad"), a.GetString("mom"),
          a.GetString("lr"), static_cast<float>(a.GetFloat("momentum")));
      PassResult r;
      r.model = DeltaModel(b, 0, 0);
      r.info.MutableObject()["outputs"] =
          StringArray({o.param_next, o.mom_next});
      r.info.MutableObject()["counter"] = json::Value::Int(b.counter());
      r.info.MutableObject()["shared_consts"] = NewSharedConsts(b, before);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "qat_make_step_graph";
    p.category = "training";
    p.description =
        "Closes a builder's nodes, initializers and model-local functions "
        "(the input model's graph and functions) into a step graph: inputs "
        "are the constants, state, scalars and per-step inputs in that "
        "order, outputs the next state then the loss; opset 17 / IR 8 plus "
        "one opset per function domain, every function call inlined. The "
        "constants', state's and per-step inputs' types are taken from the "
        "input model's graph inputs of the same name. Port of "
        "onnxsim/qat_graph.py make_step_graph with simplify=False.";
    p.model_inputs = {"body"};
    p.options = {
        Opt("constants", PassOptionType::kStringList, "[]",
            "inputs fixed across steps"),
        Opt("state", PassOptionType::kStringPairList, "[]",
            "[[state input, output carrying its next value], ...]"),
        Opt("scalars", PassOptionType::kStringList, "[]",
            "rank-0 float per-step inputs"),
        Opt("per_step", PassOptionType::kStringList, "[]",
            "other per-step inputs"),
        Opt("loss", PassOptionType::kString, "null", "loss output, if any"),
        Opt("loss_shape", PassOptionType::kIntList, "[]",
            "the loss output's shape, unless the body declares the loss "
            "among its outputs"),
        OptString("graph_name", "onnxsim_step", "graph name"),
    };
    p.run = [](const PassArgs& a) {
      const onnx::ModelProto& body = a.model(0);
      const onnx::GraphProto& g = body.graph();
      const auto declared = [&](const std::string& name) {
        const onnx::ValueInfoProto* vi = Declared(g, name);
        if (vi == nullptr) {
          throw std::invalid_argument("qat_make_step_graph: " + Quoted(name) +
                                      " is not declared as an input of the "
                                      "body model");
        }
        return vi;
      };
      GraphBuilder b;
      for (const auto& n : g.node()) b.nodes().push_back(n);
      for (const auto& t : g.initializer()) b.initializer().push_back(t);
      // Registers each function once, by (domain, name), via a throwaway
      // call whose node is dropped again.
      for (const auto& fn : body.functions()) {
        b.Call(fn, {});
        b.nodes().pop_back();
      }
      StepGraphSpec spec;
      spec.graph_name = a.GetString("graph_name");
      // Placeholders: the declared types (symbolic dims included) are copied
      // over verbatim below.
      for (const std::string& c : a.GetStringList("constants")) {
        declared(c);
        spec.constants.push_back({c, {}, onnx::TensorProto::FLOAT});
      }
      for (const auto& s : a.GetStringPairList("state")) {
        declared(s.first);
        spec.state.push_back({s.first, {}, s.second});
      }
      spec.scalars = a.GetStringList("scalars");
      for (const std::string& ps : a.GetStringList("per_step")) {
        declared(ps);
        spec.per_step.push_back({ps, {}, onnx::TensorProto::FLOAT});
      }
      const std::optional<std::string> loss = a.GetOptionalString("loss");
      if (loss.has_value()) spec.loss_output = *loss;
      StepGraph step = MakeStepGraph(b, spec);
      onnx::GraphProto* out = step.model.mutable_graph();
      // Every input but the scalars takes its declared type; each state
      // output the type of its state input (FLOAT, the state's shape).
      for (onnx::ValueInfoProto& vi : *out->mutable_input()) {
        const onnx::ValueInfoProto* d = Declared(g, vi.name());
        bool scalar = false;
        for (const std::string& s : spec.scalars)
          scalar = scalar || s == vi.name();
        if (d != nullptr && !scalar) *vi.mutable_type() = d->type();
      }
      for (int i = 0; i < out->output_size(); ++i) {
        onnx::ValueInfoProto* vi = out->mutable_output(i);
        if (i < static_cast<int>(spec.state.size())) {
          const onnx::ValueInfoProto* d = declared(spec.state[i].input);
          *vi->mutable_type()->mutable_tensor_type()->mutable_shape() =
              d->type().tensor_type().shape();
        } else {
          // The loss: its declaration among the body's outputs when there is
          // one (symbolic dims and all), `loss_shape` otherwise.
          const onnx::ValueInfoProto* d = nullptr;
          for (const auto& o : g.output()) {
            if (o.name() == vi->name()) d = &o;
          }
          if (d != nullptr) {
            *vi->mutable_type() = d->type();
            continue;
          }
          onnx::TensorShapeProto* shape =
              vi->mutable_type()->mutable_tensor_type()->mutable_shape();
          shape->clear_dim();
          for (int64_t dim : a.GetIntList("loss_shape")) {
            shape->add_dim()->set_dim_value(dim);
          }
        }
      }
      PassResult r;
      r.model = std::move(step.model);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "graph_grad_op_sets";
    p.category = "analysis";
    p.description =
        "The operator sets graph_grad and qat_graph are built around. info: "
        "{backward_ops: graph_grad.BACKWARD_OPS, supported_ops: "
        "graph_grad.SUPPORTED_OPS (the parity-pinned rule table), "
        "default_ops: what build_backward differentiates by default "
        "(graph_grad.supported_ops() without custom registrations), "
        "ep_friendly_ops: qat_graph.EP_FRIENDLY_OPS}, each sorted.";
    p.model_inputs = {};
    p.returns_model = false;
    p.run = [](const PassArgs&) {
      PassResult r;
      const auto sorted = [](const std::set<std::string>& s) {
        return StringArray(std::vector<std::string>(s.begin(), s.end()));
      };
      r.info.MutableObject()["backward_ops"] = sorted(BackwardOps());
      r.info.MutableObject()["supported_ops"] = sorted(SupportedOps());
      r.info.MutableObject()["default_ops"] =
          StringArray(DefaultBackwardOpTypes());
      r.info.MutableObject()["ep_friendly_ops"] = sorted(EpFriendlyOps());
      return r;
    };
    RegisterPass(std::move(p));
  }
}

}  // namespace onnxsim
