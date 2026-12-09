// SPDX-License-Identifier: Apache-2.0
//
// C++ ports of three formerly Python-only graph transforms, so they are
// reachable from every binding through the pass registry (pass_registry.h).
// Each function is a faithful port of the named Python function -- same
// matching rules, same emitted nodes, initializer and value names, same node
// order -- and the Python module now delegates to it.
// tests/test_ported_quark_misc.py exercises them through the registry.
//
//   QuantizeDynamicInteger            <- onnxsim/quark_dynamic.py
//                                        quantize_dynamic_integer
//   ConvertFp16ScaleToFp32            <- onnxsim/quark_fp16.py
//                                        convert_fp16_scale_to_fp32
//   WorkaroundOrtMatMulNBitsAxis0Bug  <- onnxsim/ort_matmul_nbits_workaround.py
//                                        workaround_ort_matmul_nbits_axis0_bug
//
// Every function takes the model by const reference and returns a new model;
// `changed` (when non-null) reports whether anything was rewritten.

#pragma once

#include <onnx/onnx_pb.h>

#include <optional>
#include <string>
#include <vector>

namespace onnxsim {

// Dynamic-activation integer quantization (Quark's UINT8_DYNAMIC_QUANT /
// ONNX Runtime's quantize_dynamic pattern): constant-weight MatMul / Conv
// (group 1) / Gemm (alpha = beta = 1, transA = 0) become
// DynamicQuantizeLinear (or, below opset 11, the ReduceMin/ReduceMax/...
// subgraph + QuantizeLinear) + MatMulInteger / ConvInteger + Cast + Mul + Mul
// (+ Add of the bias). `weight_dtype` is "uint8" (asymmetric) or "int8"
// (symmetric); anything else throws std::invalid_argument. `exclude_nodes`
// lists node names (or first-output names) kept in float; `op_types`
// restricts the rewritten op types (nullopt = MatMul, Conv and Gemm).
onnx::ModelProto QuantizeDynamicInteger(
    const onnx::ModelProto& model, const std::string& weight_dtype = "uint8",
    const std::vector<std::string>& exclude_nodes = {},
    const std::optional<std::vector<std::string>>& op_types = std::nullopt,
    bool* changed = nullptr);

// Quark's UseFP32Scale conversion of a quantized FP16 graph: the FP16
// initializers, Cast targets, Constant values and value types of the
// selected (named, not excluded) nodes become FP32, with Casts keeping the
// FP16 interface; the result is in Quark's topological node order.
onnx::ModelProto ConvertFp16ScaleToFp32(
    const onnx::ModelProto& model, const std::vector<std::string>& include = {},
    const std::vector<std::string>& exclude = {}, bool* changed = nullptr);

// Rewrites every axis=0 block-quantized DequantizeLinear feeding a plain (not
// transB=1) MatMul/Gemm into a transposed DequantizeLinear(axis=1) followed
// by Transpose(perm=[1, 0]), working around ONNX Runtime's MatMulNBitsFusion
// miscomputing the axis=0 form. The original DequantizeLinear and its
// initializers are kept.
onnx::ModelProto WorkaroundOrtMatMulNBitsAxis0Bug(const onnx::ModelProto& model,
                                                  bool* changed = nullptr);

// Registers the functions above with the pass registry as
// "quantize_dynamic_integer", "convert_fp16_scale_to_fp32" and
// "workaround_ort_matmul_nbits_axis0_bug".
void RegisterQuarkMiscPasses();

}  // namespace onnxsim
