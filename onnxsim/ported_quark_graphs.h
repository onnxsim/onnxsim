// SPDX-License-Identifier: Apache-2.0
//
// C++ ports of onnxsim's formerly Python-only Quark graph builders, so they
// are reachable from every binding through the pass registry
// (pass_registry.h). Each function is a faithful port of the named Python
// function -- same rules, same emitted nodes / initializers / names, same node
// order, numpy's dtype promotion and rounding -- and the Python module now
// delegates to it. tests/test_ported_quark_graphs.py exercises them through
// the registry.
//
//   SimulateDpu              <- onnxsim/quark_npu.py simulate_dpu
//   AdjustQuantizeInfo       <- onnxsim/quark_npu.py adjust_quantize_info
//   ApplyNpuCnnRewrites      <- onnxsim/quark_npu.py apply_npu_cnn_rewrites
//   QuarkMix                 <- onnxsim/quark_mixing.py QuarkMixer
//   ApplyFakeQuantIntConstants
//                            <- onnxsim/quark_preset_graphs.py
//                               apply_fake_quant_int_constants
//   ApplyMixedBlockFormat    <- quark_preset_graphs.apply_mixed_block_format
//   RequantizeBiasesInt8     <- quark_preset_graphs.requantize_biases_int8
//   DedicateQdqPairs         <- quark_preset_graphs.dedicate_qdq_pairs
//   DedicateDqNodes          <- quark_preset_graphs.dedicate_dq_nodes
//   WithNodeNames            <- quark_preset_graphs._with_node_names
//
// Python callables of the originals (should_simulate, relu_like, ranges) are
// evaluated by the Python wrappers and passed in as data. Every function
// takes the model by const reference and returns a new model.

#pragma once

#include <onnx/onnx_pb.h>

#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace onnxsim {

// ---------------------------------------------------------------------------
// quark_npu

struct DpuSimulateOptions {
  bool leaky_relu = true;      // ConvertLeakyReluToDPUVersion
  bool sigmoid = true;         // ConvertSigmoidToHardSigmoid
  bool hard_sigmoid = true;    // ConvertHardSigmoidToDPUVersion
  bool avg_pool = true;        // ConvertAvgPoolToDPUVersion
  bool reduce_mean = true;     // ConvertReduceMeanToDPUVersion
  bool softmax = false;        // ConvertSoftmaxToDPUVersion
  bool instance_norm = false;  // ConvertInstanceNormToDPUVersion
  bool clip = false;           // ConvertClipToDPUVersion
  // False: shapes are unknown (Quark's extended quantizer)
  bool value_info = true;
  // Indices of the model's nodes for which should_simulate is false.
  std::set<int64_t> unsimulated;
  // nodes_to_skip (HardSigmoid names left without the DPU Mul).
  std::set<std::string> nodes_to_skip;
};

// simulate_dpu (Quark's simulate_transforms) on a copy of `model`.
onnx::ModelProto SimulateDpu(const onnx::ModelProto& model,
                             const DpuSimulateOptions& options);

struct AdjustQuantizeOptions {
  int64_t max_loop_num = 5;
  bool adjust_shift_cut = true;
  bool adjust_shift_bias = true;
  bool adjust_shift_read = true;
  bool adjust_shift_write = true;
  bool adjust_hard_sigmoid = true;
  bool adjust_shift_swish = true;
  bool align_concat = true;
  bool align_pool = true;
  bool align_pad = true;
  bool align_slice = true;
  // Indices of the nodes relu_like holds for.
  std::set<int64_t> relu_like_nodes;
};

// adjust_quantize_info on a copy of `model`.
onnx::ModelProto AdjustQuantizeInfo(const onnx::ModelProto& model,
                                    const AdjustQuantizeOptions& options);

// apply_npu_cnn_rewrites: SimulateDpu (if `simulate`), then
// AdjustQuantizeInfo (if `limitation_check`) with relu_like given by op
// types (`adjust.relu_like_nodes` is ignored).
onnx::ModelProto ApplyNpuCnnRewrites(
    const onnx::ModelProto& model, bool simulate, bool limitation_check,
    const DpuSimulateOptions& simulate_options,
    const AdjustQuantizeOptions& adjust,
    const std::vector<std::string>& relu_like_ops);

// ---------------------------------------------------------------------------
// quark_mixing

struct MixPrecision {
  std::string dtype;
  bool symmetric = false;
  bool pof2 = false;
};

struct MixTargetSpec {
  std::optional<MixPrecision> inputs, weight, bias, outputs;
};

// A calibrated range as the Python callable returned it: float16 when `f16`
// (else float32); `nan_lo` / `nan_hi` mark a NaN end.
struct MixRange {
  double lo = 0.0;
  double hi = 0.0;
  bool f16 = false;
  bool nan_lo = false;
  bool nan_hi = false;
};

struct MixResult {
  onnx::ModelProto model;
  std::vector<std::string> promoted_tensors;  // sorted
  std::vector<std::string> promoted_nodes;    // sorted
  // (kind, quant node name): kind "qdq" or "fn" -- a slot that could not be
  // promoted for lack of a range (the Python wrapper warns).
  std::vector<std::pair<std::string, std::string>> warnings;
};

// QuarkMixer(model, ranges, shared_param_mode), promote_node for each
// (node name, spec) in order, then result().
MixResult QuarkMix(
    const onnx::ModelProto& model,
    const std::vector<std::pair<std::string, MixTargetSpec>>& promotions,
    const std::unordered_map<std::string, MixRange>* ranges,
    const std::string& shared_param_mode = "propagate");

// ---------------------------------------------------------------------------
// quark_preset_graphs

struct IntConstantsOptions {
  std::string act_dtype;
  std::string const_dtype = "int8";
  std::vector<std::string> exclude;
  std::string attr_overrides_json;  // empty: none
  std::optional<bool> weight_symmetric;
  bool int32_bias = true;
  bool quantize_bias = true;
  bool marking = false;
  std::optional<std::vector<std::string>> marking_op_types;
  // marking's "force_no_input_check" (absent: the original's two defaults)
  std::optional<bool> force_no_input_check;
};

onnx::ModelProto ApplyFakeQuantIntConstants(const onnx::ModelProto& model,
                                            const IntConstantsOptions& options);

struct MixedBlockOptions {
  std::string block_dtype;
  std::vector<std::string> exclude;
  std::vector<std::string> target_ops = {"Conv", "ConvTranspose", "Gemm",
                                         "MatMul"};
  std::vector<std::string> include_layers;
  std::vector<std::string> exclude_layers;
  bool dual_nodes = true;
  bool marking = false;
  std::optional<std::vector<std::string>> marking_op_types;
  bool force_no_input_check = true;
  std::optional<std::vector<std::string>> remove_after;
};

onnx::ModelProto ApplyMixedBlockFormat(const onnx::ModelProto& model,
                                       const MixedBlockOptions& options);

struct RequantizeBiasOptions {
  std::vector<std::string> target_ops = {"Conv", "ConvTranspose", "Gemm",
                                         "MatMul"};
  std::vector<std::string> include_layers;
  std::vector<std::string> exclude_layers;
  bool power_of_two = false;
  std::string dtype = "int8";
  bool per_channel = false;
  bool symmetric = true;
};

onnx::ModelProto RequantizeBiasesInt8(const onnx::ModelProto& model,
                                      const onnx::ModelProto& float_model,
                                      const RequantizeBiasOptions& options);

onnx::ModelProto DedicateQdqPairs(
    const onnx::ModelProto& model,
    const std::optional<std::set<std::string>>& receivers,
    const std::optional<std::vector<std::string>>& receiver_order);

onnx::ModelProto DedicateDqNodes(const onnx::ModelProto& model);

// Every unnamed node named "<op_type>_<index>" (made unique with "_").
onnx::ModelProto WithNodeNames(const onnx::ModelProto& model);

// Registers "quark_simulate_dpu", "quark_adjust_quantize_info",
// "apply_npu_cnn_rewrites", "apply_extended_rewrites", "quark_mixer",
// "apply_fake_quant_int_constants", "apply_mixed_block_format",
// "requantize_biases_int8", "dedicate_qdq_pairs", "dedicate_dq_nodes" and
// "quark_with_node_names".
void RegisterQuarkGraphsPasses();

}  // namespace onnxsim
