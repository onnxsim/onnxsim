// SPDX-License-Identifier: Apache-2.0
//
// C++ port of onnxsim/quark_fusions.py: the operator fusions Quark's ONNX
// pre-processing runs on the float model, in Quark's order --
//
//   QuarkFuseInstanceNorm  <- fuse_instance_norm (Quark's own matcher: the
//                             TensorFlow-style GlobalAveragePool/Reciprocal
//                             InstanceNorm -> InstanceNormalization)
//   QuarkFuseL2Norm        <- fuse_l2_norm (ReduceSum/Max/Sqrt/Reciprocal ->
//                             LpNormalization p=2)
//   QuarkFuseLayerNorm     <- fuse_layer_norm (ONNX Runtime's
//                             FusionLayerNormalization -> LayerNormalization)
//   QuarkFuseGelu          <- fuse_gelu (ONNX Runtime's FusionGelu, plus the
//                             Keras / TF shapes -> com.microsoft Gelu)
//   QuarkApplyFusions      <- apply_fusions (the four in Quark's order, with
//                             the opset >= 17 / >= 20 gates of the last two)
//
// The matchers, node names, emitted attributes, node order (fused nodes are
// appended, then the two Quark matchers re-sort the graph with Quark's
// topological sort) and initializer clean-up follow the Python original
// exactly; the module docstring of quark_fusions.py has the details.
// `style` is "quark" (Quark's own output) or "ort" (what ONNX Runtime's basic
// optimizer writes for LayerNorm / Gelu); any other value behaves as "quark",
// as in Python.
//
// Every function takes the model by const reference and returns a new model;
// `changed` (when non-null) reports whether the result differs from the
// input (a fusion, a dropped unused initializer, or -- for the two Quark
// matchers -- a re-sorted node order).

#pragma once

#include <onnx/onnx_pb.h>

#include <cstdint>
#include <string>

namespace onnxsim {

onnx::ModelProto QuarkFuseLayerNorm(const onnx::ModelProto& model,
                                    const std::string& style = "quark",
                                    bool* changed = nullptr);

onnx::ModelProto QuarkFuseGelu(const onnx::ModelProto& model,
                               const std::string& style = "quark",
                               bool* changed = nullptr);

onnx::ModelProto QuarkFuseInstanceNorm(const onnx::ModelProto& model,
                                       bool* changed = nullptr);

onnx::ModelProto QuarkFuseL2Norm(const onnx::ModelProto& model,
                                 bool* changed = nullptr);

// The ai.onnx opset gates of apply_fusions: below them LayerNorm / Gelu are
// never fused (Quark's optimize_model skips the pass).
constexpr int64_t kQuarkLayerNormMinOpset = 17;
constexpr int64_t kQuarkGeluMinOpset = 20;

onnx::ModelProto QuarkApplyFusions(const onnx::ModelProto& model,
                                   bool instance_norm = true,
                                   bool l2_norm = true, bool layer_norm = true,
                                   bool gelu = true,
                                   const std::string& style = "quark",
                                   bool* changed = nullptr);

// Registers fuse_layer_norm, fuse_gelu, fuse_instance_norm, fuse_l2_norm and
// apply_fusions with the pass registry.
void RegisterQuarkFusionsPasses();

}  // namespace onnxsim
