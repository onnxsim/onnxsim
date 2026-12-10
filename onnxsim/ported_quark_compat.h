// SPDX-License-Identifier: Apache-2.0
//
// C++ ports of the graph logic and the pure-data config resolution of
// onnxsim/quark_compat.py (the amd-quark-compatible `quantize_model` front
// end), so they are reachable from every binding through the pass registry
// (pass_registry.h). Each function is a faithful port of the named Python
// helper -- same matching rules, same order, same messages -- and the Python
// module now delegates to it. What stays in Python is the orchestration that
// calls calibration (ONNX Runtime), torch, user callables and other Python
// modules (see the module docstring of quark_compat.py).
//
//   RegisterQuarkDomains        <- _register_domains
//   QdqToMsDomain               <- _qdq_to_ms_domain
//   MatchQuarkNodes             <- _match_nodes
//   QuarkQuantizable            <- _quantizable
//   QuantizedBatchNorms         <- _quantized_batch_norms
//   WithoutBatchNorm            <- _without_batch_norm
//   TransformerScopeSkips       <- ModelQuantizer._transformer_scope
//   MatMulAddConsumers          <- _matmul_add_consumers
//   ResolveLayerOverrides       <- ModelQuantizer._layer_overrides (the graph
//                                  half: which tensors each rule reaches)
//   QuarkActivationRules        <- _activation_rules
//   QuarkBlockAttrOverrides     <- ModelQuantizer._block_attr_overrides
//
// tests/test_ported_quark_compat.py exercises them through the registry.

#pragma once

#include <onnx/onnx_pb.h>

#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "json_lite.h"

namespace onnxsim {

// Registers the com.microsoft and com.amd.quark operator sets (in that order)
// the way Quark's set_parameters_and_domain does: a domain the model already
// imports keeps its place and its version (raised to at least 1), a missing
// one is appended at version 1.
onnx::ModelProto RegisterQuarkDomains(const onnx::ModelProto& model,
                                      bool* changed = nullptr);

// Quark's extended quantizer's _convert_qdq_nodes: every default-domain
// QuantizeLinear / DequantizeLinear whose zero point is an int8 / uint8 /
// int16 / uint16 / int32 initializer moves to the com.microsoft domain, except
// an int32 QuantizeLinear and an int32 DequantizeLinear with a non-zero zero
// point. The operator set itself is not registered.
onnx::ModelProto QdqToMsDomain(const onnx::ModelProto& model,
                               bool* changed = nullptr);

// Node names selected by `patterns`: plain names as given, and Quark's
// "^...*"-style regular expressions (must contain ".*"; searched in every
// non-empty node name, ECMAScript syntax -- the common subset of Python's
// `re`). Throws std::invalid_argument with the Python ValueError's message for
// a malformed pattern or one that matches nothing.
std::vector<std::string> MatchQuarkNodes(
    const onnx::ModelProto& model, const std::vector<std::string>& patterns);

// Quark's check_model_quantizable: whether a node of an op type in `op_types`
// (nullopt or empty = any), not excluded by name or first output, reads or
// writes a float / float16 tensor (by shape inference) that is not an
// initializer.
bool QuarkQuantizable(const onnx::ModelProto& model,
                      const std::optional<std::vector<std::string>>& op_types,
                      const std::vector<std::string>& exclude);

// The BatchNormalization nodes (names, in node order) Quark's BatchNorm
// folding passes leave alone: only when "BatchNormalization" is in `op_types`,
// those not excluded by name or first output.
std::vector<std::string> QuantizedBatchNorms(
    const onnx::ModelProto& model,
    const std::optional<std::vector<std::string>>& op_types,
    const std::vector<std::string>& exclude);

// `op_types` without BatchNormalization (every op type of the model when
// nullopt) if the model still has a BatchNormalization node; `op_types` as
// given otherwise. The result is sorted.
std::optional<std::vector<std::string>> WithoutBatchNorm(
    const onnx::ModelProto& model,
    const std::optional<std::vector<std::string>>& op_types);

// The MatMul nodes Quark's NPU transformer scheme keeps float (name, or first
// output when unnamed): with `matmul_const_b_only`, those whose second operand
// is neither an initializer nor (unless `keep_constants`) a Constant node's
// output.
std::vector<std::string> TransformerScopeSkips(const onnx::ModelProto& model,
                                               bool keep_constants,
                                               bool matmul_const_b_only = true);

// MatMul nodes converted to MatMulNBits (`converted` holds their new
// "<name>_Q4" names) whose only consumer is an Add: the pattern ONNX Runtime
// fuses into a Gemm. Names (or first outputs) in node order.
std::vector<std::string> MatMulAddConsumers(
    const onnx::ModelProto& model, const std::vector<std::string>& converted);

// One rule of ModelQuantizer._layer_overrides: a layer_type_config entry
// (`op_types`) or a specific_layer_config entry (`patterns`, resolved with
// MatchQuarkNodes). `exclude` (layer_type_config's None key) excludes the
// named nodes of those op types instead. `input` / `output` are the
// (activation dtype, symmetric) the rule gives a node's activation inputs
// (those before its first initializer) / its outputs.
struct LayerOverrideRule {
  bool by_type = true;
  std::vector<std::string> op_types;
  std::vector<std::string> patterns;
  // specific_layer_config entries whose node list holds a non-string after
  // `patterns`: matching stops there with a "bad_pattern" event.
  bool bad_pattern_after = false;
  bool exclude = false;
  std::optional<std::pair<std::string, bool>> input;
  std::optional<std::pair<std::string, bool>> output;
};

struct LayerOverrideResult {
  // (tensor, dtype, symmetric) in first-assignment order; later rules win.
  std::vector<std::tuple<std::string, std::string, bool>> tensors;
  std::vector<std::string> excluded;
  // What the Python original does, in its order, so the caller can raise the
  // same errors / record the same approximations at the same point:
  //   ["apply", rule_index, node_name]
  //   ["missing", rule_index, name]     (no node called `name`; stops)
  //   ["error", message]                (a pattern error; stops)
  //   ["bad_pattern", rule_index]       (see bad_pattern_after; stops)
  json::Value events = json::Value::Array();
};

LayerOverrideResult ResolveLayerOverrides(
    const onnx::ModelProto& model, const std::vector<LayerOverrideRule>& rules);

// _activation_rules: the quantize_full_qdq keywords for Quark's Q/DQ removal
// / folding / alignment options. `flags` holds the boolean Quark options the
// caller set (RemoveQDQConvRelu, ..., FoldRelu, QuantizeAllOpTypes, Align*),
// absent ones take Quark's defaults. Returns a JSON object.
json::Value QuarkActivationRules(
    const std::vector<std::pair<std::string, bool>>& flags,
    const std::vector<std::string>& extra_op_types, bool symmetric,
    bool extended, bool npu_cnn);

// _block_attr_overrides: the attributes of the BFPQuantizeDequantize /
// MXQuantizeDequantize nodes Quark emits for an (activation, weight) dtype
// pair. `bfp_attributes` / `mx_attributes` are the BFPAttributes /
// MXAttributes extra options as ordered (key, JSON value) pairs (nullopt =
// not given). Returns {"BFPQuantizeDequantize": [[k, v], ...],
// "MXQuantizeDequantize": [[k, v], ...]} with Python dict.update's key order.
json::Value QuarkBlockAttrOverrides(
    const std::string& act_dtype, const std::string& wt_dtype,
    const std::optional<std::vector<std::pair<std::string, json::Value>>>&
        bfp_attributes,
    const std::optional<std::vector<std::pair<std::string, json::Value>>>&
        mx_attributes);

// Registers the functions above with the pass registry as
// "quark_register_domains", "quark_qdq_to_ms_domain", "quark_match_nodes",
// "quark_quantizable", "quark_quantized_batch_norms",
// "quark_without_batch_norm", "quark_transformer_scope",
// "quark_matmul_add_consumers", "quark_layer_overrides",
// "quark_activation_rules" and "quark_block_attr_overrides".
void RegisterQuarkCompatPasses();

}  // namespace onnxsim
