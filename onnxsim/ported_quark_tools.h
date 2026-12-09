// SPDX-License-Identifier: Apache-2.0
//
// C++ ports of the model -> model functions of onnxsim/quark_tools.py
// (post-quantization graph utilities modelled on quark.onnx.tools), so they
// are reachable from every binding through the pass registry
// (pass_registry.h) and not just from `import onnxsim`. Each function is a
// faithful port of the Python function of the same (snake_case) name -- same
// matching rules, node order, fresh names and initializer encoding -- and the
// Python module now delegates to it. tests/test_ported_quark_tools.py checks
// the registry entries.
//
//   RemoveQdq                          <- remove_qdq / convert_quant_to_float
//   ConvertSharedInitializerToUnique   <- convert_shared_initializer_to_unique
//   ConvertDynamicToFixed              <- convert_dynamic_to_fixed
//   ReplaceInfWeights                  <- replace_inf_weights
//   ConvertS8S8ToU8S8                  <- convert_s8s8_to_u8s8
//   ConvertFp16ToFp32 / ConvertBf16ToFp32
//                                      <- convert_fp16_to_fp32 / bf16_to_fp32
//   ConvertFp32ToFp16 / ConvertFp32ToBf16
//                                      <- convert_fp32_to_fp16 / fp32_to_bf16
//                                         (thin wrappers of QuantizeFp16 /
//                                         QuantizeBf16; only built with
//                                         ONNXSIM_HAS_NON_CORE_FEATURES, like
//                                         those)
//   ConvertOpsetVersion                <- convert_opset_version (uses the
//                                         vendored ONNX converter; the Python
//                                         function keeps the installed onnx
//                                         package's, for Quark parity)
//   RemoveInitializerFromInput         <- remove_initializer_from_input
//
// Every function takes the model by const reference and returns a new model;
// only the top-level graph is rewritten. `changed` (when non-null) reports
// whether the returned model differs from the input.

#pragma once

#include <onnx/onnx_pb.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace onnxsim {

// Strips QuantizeLinear -> DequantizeLinear pairs and (with fold_weights)
// folds DequantizeLinear over constant initializers into float32
// initializers.
onnx::ModelProto RemoveQdq(const onnx::ModelProto& model,
                           bool fold_weights = true, bool* changed = nullptr);

// Gives each node its own copy of an initializer several nodes use (the
// first consumer keeps the name, the others get "<name>_copy<k>").
onnx::ModelProto ConvertSharedInitializerToUnique(const onnx::ModelProto& model,
                                                  bool* changed = nullptr);

// Fixes graph input shapes ({name, dims} in order), drops intermediate and
// output shape info and re-runs ONNX shape inference. Throws
// std::invalid_argument for an unknown input name or a rank mismatch.
onnx::ModelProto ConvertDynamicToFixed(
    const onnx::ModelProto& model,
    const std::vector<std::pair<std::string, std::vector<int64_t>>>&
        input_shapes,
    bool* changed = nullptr);

// Clamps +-inf in float/double initializers to +-max_value (NaN kept).
onnx::ModelProto ReplaceInfWeights(const onnx::ModelProto& model,
                                   double max_value = 3.0e38,
                                   bool* changed = nullptr);

// Re-expresses int8 activation Q/DQ pairs as uint8 (zero point + 128).
onnx::ModelProto ConvertS8S8ToU8S8(const onnx::ModelProto& model,
                                   bool* changed = nullptr);

// float16 / bfloat16 -> float32 (initializers, Constant values, value types,
// Cast targets), dropping Casts that become float32 -> float32.
onnx::ModelProto ConvertFp16ToFp32(const onnx::ModelProto& model,
                                   bool* changed = nullptr);
onnx::ModelProto ConvertBf16ToFp32(const onnx::ModelProto& model,
                                   bool* changed = nullptr);

#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
// float32 -> float16 / bfloat16 (QuantizeFp16 / QuantizeBf16).
onnx::ModelProto ConvertFp32ToFp16(const onnx::ModelProto& model,
                                   bool keep_io_types = true,
                                   bool* changed = nullptr);
onnx::ModelProto ConvertFp32ToBf16(const onnx::ModelProto& model,
                                   bool keep_io_types = true,
                                   bool* changed = nullptr);
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES

// Converts the default-domain opset with onnxsim's vendored ONNX C++ version
// converter (which can differ from the pip onnx package's -- e.g. on
// Upsample -> Resize -- so quark_tools.convert_opset_version, whose contract
// is parity with Quark, does not delegate here). Throws
// std::invalid_argument("cannot convert to opset N: ...") on failure.
onnx::ModelProto ConvertOpsetVersion(const onnx::ModelProto& model,
                                     int64_t target, bool* changed = nullptr);

// Drops graph inputs that mirror an initializer; IR < 4 is bumped to 4 when
// anything is removed (a model with IR < 4 and default opset < 6 is returned
// unchanged).
onnx::ModelProto RemoveInitializerFromInput(const onnx::ModelProto& model,
                                            bool* changed = nullptr);

// Registers the functions above with the pass registry.
void RegisterQuarkToolsPasses();

}  // namespace onnxsim
