// SPDX-License-Identifier: Apache-2.0
//
// C++ port of onnxsim/fusion_advisor.py (which fusions remove memory
// traffic), onnxsim/local_function_fusion.py (outline a residual Add ->
// LayerNormalization pair into a model-local function, gated by the traffic
// model) and onnxsim/fusion_error.py (certified error bound of a rewrite that
// is exact in real arithmetic), registered in the pass registry
// (pass_registry.h). The Python modules now delegate to these passes and
// rebuild their dataclasses / dicts from the JSON info.
//
// Registry passes (RegisterFusionPasses()):
//
//   fusion_candidates          <- fusion_advisor.fusion_candidates
//   outline_residual_add_norm  <-
//   local_function_fusion.outline_residual_add_norm fusion_error_bound <-
//   fusion_error.fusion_error_bound
//
// The gate of the first two is the per-kernel traffic model of
// onnxsim/model_info.py (`kernel_traffic_breakdown` with its default flags:
// tiled attention, no function decomposition, no view / flash-attention /
// reduction / stride modes). That part of the model is ported here
// (KernelTraffic) on onnxsim::SymExpr, so a dim_param stays symbolic exactly
// as the sympy symbols of the Python do; a size crosses to Python as the
// polynomial form model_info._poly_to_metric reads ([[coeff, [dim, ...]],
// ...]). Shapes come from ONNX shape inference of the vendored onnx (the
// Python uses the pip onnx, or onnx-shape-inference when installed, which
// can resolve shapes this does not).
//
// fusion_error_bound composes the existing ports: fp_error::RoundoffBound
// (with the zonotope range hints and the correlation-aware tight pass that
// fp_error.roundoff_bound runs in Python, here on zonotope::Propagate /
// zonotope::BoundDifference), zonotope::BoundDifference for the real
// difference (fp_error.tolerance_for) and interval::Propagate for the output
// magnitudes. Explicit input ranges travel as onnxsim.range.* annotations on
// the models, exactly as the Python wrappers hand them to those passes.
//
// Element sizes come from onnxsim::ElemSize (model_metrics.h): bfloat16, the
// float8 / 4-bit types have their real width here, where the Python's numpy
// itemsize lookup reported most of them as unknown.

#pragma once

#include <onnx/onnx_pb.h>

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "sym_expr.h"

struct ModelExecutor;

namespace onnxsim {
namespace fusion {

// model_info.kernel_traffic_breakdown(model) summed over its values (default
// flags), on a shape-inferred copy of `model`. A control-flow body's kernels
// count once in their own entries and again inside the owning node's entry,
// as summing the Python breakdown does.
SymExpr KernelTraffic(const onnx::ModelProto& model);

// fusion_advisor.FusionCandidate.
struct FusionCandidate {
  std::string kind;
  std::vector<std::string> node_names;
  std::vector<std::string> op_types;
  std::vector<std::string> tensors;
  std::optional<SymExpr> bytes_saved;  // nullopt: a size is unknown
};

// fusion_advisor.fusion_candidates. `executor` runs the constant folding of
// the GridSample decomposition (onnxsim.simplify with
// rewrite_gridsample_to_gather); without one a GridSample is not measured and
// a note says so.
std::vector<FusionCandidate> FusionCandidates(
    const onnx::ModelProto& model, const ModelExecutor* executor,
    std::vector<std::string>* notes = nullptr);

inline constexpr char kLocalDomain[] = "onnxsim.local";

// local_function_fusion.OutlineResult.
struct OutlineResult {
  onnx::ModelProto model;
  std::vector<SymExpr> saved_bytes;
};

// local_function_fusion.outline_residual_add_norm. Throws
// std::invalid_argument for a model without a default ONNX opset import,
// and when a symbolic saving cannot be compared with `min_bytes_saved` (the
// Python's sympy TypeError).
OutlineResult OutlineResidualAddNorm(const onnx::ModelProto& model,
                                     int64_t min_bytes_saved = 0,
                                     bool require_fused_target = true);

// One output of fusion_error.fusion_error_bound.
struct OutputBound {
  double absolute = 0;
  double ulps = 0;
  double real_difference = 0;
  double roundoff_original = 0;
  double roundoff_fused = 0;
};

struct ErrorBound {
  std::vector<std::string> output_order;
  std::map<std::string, OutputBound> outputs;
  double worst_absolute = 0;
  double worst_ulps = 0;
  std::vector<std::string> notes;
};

// fusion_error.fusion_error_bound, with the input box given as the models'
// onnxsim.range.* annotations. Throws std::invalid_argument for an unknown
// precision or when the graph outputs (or inputs) differ.
ErrorBound FusionErrorBound(const onnx::ModelProto& original,
                            const onnx::ModelProto& fused,
                            const std::string& precision = "fp32");

}  // namespace fusion

// Registers fusion_candidates, outline_residual_add_norm and
// fusion_error_bound.
void RegisterFusionPasses();

}  // namespace onnxsim
