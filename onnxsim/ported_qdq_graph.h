// SPDX-License-Identifier: Apache-2.0
//
// C++ port of onnxsim/qdq_full_graph.py, the full-graph QDQ scheme for NPUs
// that run whole graphs in integer (e.g. the Qualcomm HTP through ONNX
// Runtime's QNN EP): every float activation gets a QuantizeLinear /
// DequantizeLinear pair, Conv/ConvTranspose/Gemm/MatMul weights become INT8
// symmetric (per output channel by default), Conv/Gemm biases INT32 at
// activation_scale * weight_scale, and other float constants in data
// positions are quantized like an activation of their own range. See the
// Python module's docstring for the full description.
//
//   QuantizeFullGraph          <- quantize_full_graph
//   ListFullGraphActivations   <- list_full_graph_activations
//   BoundedOutputTensors       <- bounded_output_tensors
//
// The port is faithful: same node and tensor names, node order, initializer
// order and encoding (raw_data, as numpy_helper.from_array writes it), and
// the same numpy float32 / float64 intermediate precision and round-half-to-
// even rounding, so the serialized models agree byte for byte. The Python
// module now delegates here; tests/test_ported_qdq_graph.py covers the
// registry passes.
//
// onnxsim/local_function_fusion.py (outline_residual_add_norm) is NOT ported:
// its gate is the Python-only per-kernel traffic model
// (model_info.kernel_traffic_breakdown, with sympy-symbolic sizes and an
// optional third-party symbolic shape inference), which has no C++
// counterpart.

#pragma once

#include <onnx/onnx_pb.h>

#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace onnxsim {

// Calibrated activation ranges, {tensor: (min, max)}.
using ActivationRangeMap =
    std::unordered_map<std::string, std::pair<double, double>>;

// QDQ every float activation of `model` with the calibrated `ranges` (which
// must cover ListFullGraphActivations(model, ...)), with INT8 weights and
// INT32 biases. `activation_type` is "uint8", "int8", "uint16" or "int16"
// (16-bit needs opset >= 21; every type needs opset >= 13). Throws
// std::invalid_argument on a bad activation_type, a too-old opset or a
// missing range. `changed` reports whether any Q/DQ was inserted (the
// returned model is always a new, shape-inferred copy with Constant nodes
// moved into initializers, as the Python original returns).
onnx::ModelProto QuantizeFullGraph(
    const onnx::ModelProto& model, const ActivationRangeMap& ranges,
    bool per_channel = true,
    const std::vector<std::string>& nodes_to_exclude = {},
    const std::vector<std::string>& op_types_to_exclude = {},
    const std::string& activation_type = "uint8", bool* changed = nullptr);

// The float activation tensors QuantizeFullGraph will QDQ, sorted -- what to
// calibrate.
std::vector<std::string> ListFullGraphActivations(
    const onnx::ModelProto& model,
    const std::vector<std::string>& nodes_to_exclude = {},
    const std::vector<std::string>& op_types_to_exclude = {});

// Outputs of Sigmoid/HardSigmoid/Softmax/Tanh (in graph order), whose range
// calibration should never clip.
std::vector<std::string> BoundedOutputTensors(const onnx::ModelProto& model);

// Registers quantize_full_graph, list_full_graph_activations and
// bounded_output_tensors with the pass registry.
void RegisterQdqGraphPasses();

}  // namespace onnxsim
