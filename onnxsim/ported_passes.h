// SPDX-License-Identifier: Apache-2.0
//
// C++ ports of graph transforms that used to exist only as Python modules,
// so they are reachable from every binding through the pass registry
// (pass_registry.h) and not just from `import onnxsim`. Each function is a
// faithful port of the named Python function -- same matching rules, same
// emitted nodes, initializer and value names -- and the Python module now
// delegates to it. tests/test_ported_passes.py checks the two agree.
//
//   DecomposeBitwiseXor        <- onnxsim/bitwise_decompose.py
//                                 decompose_bitwise_xor
//   DecomposeEinsum            <- onnxsim/einsum_decompose.py
//                                 decompose_einsum (two-operand Einsums; the
//                                 N-operand path needs opt_einsum's
//                                 contraction-path search and stays Python)
//   FuseDequantizeMatMulNBits  <- onnxsim/dequantize_matmul_nbits.py
//                                 fuse_dequantize_matmul_nbits
//   EqualizeLinearLayers       <- onnxsim/quark_cle.py equalize_linear_layers
//
// Every function takes the model by const reference and returns a new model;
// `changed` (when non-null) reports whether anything was rewritten, which is
// what lets the Python wrappers keep their "unchanged input is returned by
// identity" contract.

#pragma once

#include <onnx/onnx_pb.h>

#include <cstdint>

namespace onnxsim {

onnx::ModelProto DecomposeBitwiseXor(const onnx::ModelProto& model,
                                     bool* changed = nullptr);

onnx::ModelProto DecomposeEinsum(const onnx::ModelProto& model,
                                 bool* changed = nullptr);

onnx::ModelProto FuseDequantizeMatMulNBits(const onnx::ModelProto& model,
                                           bool* changed = nullptr);

onnx::ModelProto EqualizeLinearLayers(const onnx::ModelProto& model,
                                      int64_t steps = 1,
                                      double tolerance = 1e-7,
                                      double weight_threshold = 0.5,
                                      bool* changed = nullptr);

// Registers the functions above with the pass registry. Called by
// RegisterBuiltinPasses().
void RegisterPortedPasses();

}  // namespace onnxsim
