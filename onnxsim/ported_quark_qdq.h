// SPDX-License-Identifier: Apache-2.0
//
// C++ ports of onnxsim's formerly Python-only Quark Q/DQ graph modules, so
// they are reachable from every binding through the pass registry
// (pass_registry.h). Each function is a faithful port of the named Python
// function -- same rules, same emitted nodes / initializers / names, same
// node order -- and the Python module now delegates to it.
// tests/test_ported_quark_qdq.py exercises them through the registry.
//
//   QuarkNodeOrder / QuarkSorted   <- onnxsim/quark_marking.py
//                                     quark_node_order / quark_sorted /
//                                     quark_qdq_sorted (_quark_names)
//   QuarkSkippedNodes              <- onnxsim/quark_marking.py skipped_nodes
//   InsertBoundaryQuantNodes       <- onnxsim/quark_boundary_qdq.py
//                                     insert_boundary_quant_nodes
//   ApplyFakeQuantFormat           <- onnxsim/quark_fakequant_graph.py
//                                     apply_fake_quant_format
//
// Every function takes the model by const reference and returns a new model
// (or an analysis result).

#pragma once

#include <onnx/onnx_pb.h>

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace onnxsim {

// ---------------------------------------------------------------------------
// quark_marking

// The node indices of `model` in the order of Quark's (ONNX Runtime's)
// ONNXModel.topological_sort: nodes without inputs first, then the nodes the
// graph inputs and initializers release in *alphabetical* order of those
// names, then a breadth-first sweep over the outputs. `is_dag` is set to
// false (and a partial order returned) on a cycle.
//
// With `qdq_names` the sort is seeded with the names Quark gives the
// scale / zero-point / quantized-data initializers of the Q/DQ pairs (see
// QuarkQdqNames) -- quark_qdq_sorted.
std::vector<int> QuarkNodeOrder(const onnx::ModelProto& model, bool* is_dag,
                                bool qdq_names = false);

// {initializer name: the name Quark gives it} for the Q/DQ parameters of a
// quantized model built by onnxsim.full_qdq (Python's _quark_names).
std::map<std::string, std::string> QuarkQdqNames(const onnx::ModelProto& model);

// A copy of `model` with its nodes in QuarkNodeOrder (unchanged on a cycle).
onnx::ModelProto QuarkSorted(const onnx::ModelProto& model,
                             bool qdq_names = false);

// Ops ONNX Runtime's QDQ quantizers leave alone for the model's default
// opset: MaxPool below 12, Resize below 11.
std::vector<std::string> OpsetUnquantizedOps(const onnx::ModelProto& model);

struct QuarkMarkingOptions {
  // nullopt: every op type
  std::optional<std::vector<std::string>> op_types;
  std::vector<std::string> excluded;
  bool force_no_input_check = true;
  bool direct_pool = false;
  // Visit the nodes in graph order instead of QuarkNodeOrder.
  bool graph_order = false;
  bool npu_registry = true;
  std::vector<std::string> unquantized_ops;
  // The tensors written by Constant nodes (nullopt: the model's own).
  std::optional<std::vector<std::string>> constant_outputs;
};

// skipped_nodes: the keys (name, or first output for an unnamed node) of the
// nodes whose Quark op quantizer marks nothing. `marked_out` (when non-null)
// receives the marked tensors in marking order.
std::set<std::string> QuarkSkippedNodes(const onnx::ModelProto& model,
                                        const QuarkMarkingOptions& options,
                                        std::vector<std::string>* marked_out);

// ---------------------------------------------------------------------------
// quark_boundary_qdq

// A calibrated range as the Python callable returned it: `f16` when it was
// a float16 array (the scale is then computed in float16, as numpy does),
// otherwise the values are already float32. `nan` marks a range with a NaN
// in it (lo / hi are then meaningless): integer boundary pairs on it throw.
struct BoundaryRange {
  double lo = 0.0;
  double hi = 0.0;
  bool f16 = false;
  bool nan = false;
};

// insert_boundary_quant_nodes. `ranges` null = Python's ranges=None.
onnx::ModelProto InsertBoundaryQuantNodes(
    const onnx::ModelProto& model,
    const std::unordered_map<std::string, BoundaryRange>* ranges,
    const std::vector<std::string>& promoted_tensors = {},
    const std::vector<std::string>& promoted_nodes = {},
    const std::vector<std::string>& override_tensors = {},
    const std::vector<std::string>& mixed_nodes = {}, int* inserted = nullptr);

// ---------------------------------------------------------------------------
// quark_fakequant_graph

struct FakeQuantOptions {
  std::string dtype;
  bool activations = true;
  bool fold_weights = false;
  std::vector<std::string> exclude;
  std::optional<std::string> const_dtype;
  bool quantize_all_ops = true;
  // JSON object {op type: {attribute: value}} (integer literal -> INT, other
  // number -> FLOAT, string -> STRING, bool -> INT, list -> INTS / FLOATS /
  // STRINGS, null -> attribute left out); empty = none.
  std::string attr_overrides_json;
  bool marking = false;
  std::optional<std::vector<std::string>> marking_op_types;
  bool force_no_input_check = true;
  std::optional<std::vector<std::string>> remove_after;
};

// apply_fake_quant_format. Folding (fold_weights, or activations=false)
// needs a numpy fake-quantizer, which stays in Python: here the constants to
// fold are left as they are (bfloat16 clipping applied) and listed in
// `fold_out` as (initializer name, block axis), in Python's folding order.
onnx::ModelProto ApplyFakeQuantFormat(
    const onnx::ModelProto& model, const FakeQuantOptions& options,
    std::vector<std::pair<std::string, int64_t>>* fold_out = nullptr);

// Registers "quark_node_order", "quark_sorted", "quark_qdq_sorted",
// "quark_skipped_nodes", "insert_boundary_quant_nodes" and
// "apply_fake_quant_format".
void RegisterQuarkQdqPasses();

}  // namespace onnxsim
