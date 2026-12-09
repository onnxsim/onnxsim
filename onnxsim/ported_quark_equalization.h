// SPDX-License-Identifier: Apache-2.0
//
// C++ port of onnxsim/quark_equalization.py: Quark-faithful cross-layer
// equalization (Quark's `cle_transforms`, i.e. `CLEConfig`) and stem-BN
// equalization (`stem_equalize_transforms`) for ONNX graphs, registered in
// the pass registry so every binding (Python, C, Rust, WASM) reaches them:
//
//   ReplaceClip6WithRelu <- replace_clip6_with_relu  (replace_clip6_with_relu)
//   QuarkEqualize        <- equalize                 (quark_equalize)
//   QuarkStemEqualize    <- stem_equalize            (quark_stem_equalize)
//   ApplyCleConfig       <- apply_cle_config         (apply_cle_config)
//
// The arithmetic mirrors the numpy original's float32 order of operations
// (including numpy's pairwise summation for the means that steer the bias
// shrink factor and the adaptive stopping rule), so weights agree to the
// last bit. That includes the depthwise-triple cube root, numpy's float32
// `power`: the port reproduces numpy's choice between libm powf and Intel
// SVML's AVX-512 kernel (see NumpyPowF32 in the .cpp).
//
// Every function takes the model by const reference and returns a new model;
// `changed` (when non-null) reports whether any node or initializer was
// rewritten.

#pragma once

#include <onnx/onnx_pb.h>

#include <cstdint>
#include <string>
#include <vector>

namespace onnxsim {

// `Clip(x, lo, hi)` whose bounds are constant initializers allclose to 0 and
// 6 becomes `Relu(x)` (same name and outputs); bound initializers left
// unused are dropped.
onnx::ModelProto ReplaceClip6WithRelu(const onnx::ModelProto& model,
                                      bool* changed = nullptr);

// Quark's `cle_transforms`: pair (Conv|Gemm -> [Relu|LeakyRelu|Pad|
// ReduceMean]* -> Conv|Gemm) and depthwise-triple (Conv -> [Relu] -> dw Conv
// -> [Relu] -> Conv) equalization of float32 constant weights. `steps < 0`
// repeats until the summed weight change falls below
// `total_layer_diff_threshold`. Throws std::invalid_argument unless
// `balance_method` is "max".
onnx::ModelProto QuarkEqualize(
    const onnx::ModelProto& model, int64_t steps = 1,
    const std::string& balance_method = "max", double weight_threshold = 0.5,
    bool scale_append_bias = true, bool scale_use_threshold = true,
    double total_layer_diff_threshold = 1.9e-7,
    const std::vector<std::string>& op_types = {"Conv", "Gemm"},
    const std::vector<std::string>& nodes_to_quantize = {},
    const std::vector<std::string>& nodes_to_exclude = {},
    bool replace_clip6 = false, bool* changed = nullptr);

// Quark's `stem_equalize_transforms`: the first Conv fed by a graph input has
// its weak output channels scaled up by clip(max_absmax / absmax_c, 1, 16)
// and the inverse folded into the BatchNormalizations it reaches through
// Relu / pooling / Identity / zero Pad / channel Concat.
onnx::ModelProto QuarkStemEqualize(
    const onnx::ModelProto& model,
    const std::vector<std::string>& op_types = {"Conv", "Gemm", "MatMul"},
    const std::vector<std::string>& nodes_to_quantize = {},
    const std::vector<std::string>& nodes_to_exclude = {},
    bool* changed = nullptr);

// Quark's pre-quantization CLE stage: (best-effort) shape inference, stem
// equalization, then QuarkEqualize. The Python wrapper resolves a CLEConfig's
// `params` / `extra_options` dicts into these flat arguments.
onnx::ModelProto ApplyCleConfig(
    const onnx::ModelProto& model, int64_t steps = 1,
    const std::string& balance_method = "max", double weight_threshold = 0.5,
    bool scale_append_bias = true, bool scale_use_threshold = true,
    double total_layer_diff_threshold = 1.9e-7, bool replace_clip6 = false,
    const std::vector<std::string>& exclude = {},
    const std::vector<std::string>& op_types = {"Conv", "Gemm", "MatMul"},
    bool* changed = nullptr);

// Registers "replace_clip6_with_relu", "quark_equalize",
// "quark_stem_equalize" and "apply_cle_config".
void RegisterQuarkEqualizationPasses();

}  // namespace onnxsim
