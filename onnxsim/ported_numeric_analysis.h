// SPDX-License-Identifier: Apache-2.0
//
// C++ port of two numeric-analysis modules, registered in the pass registry
// (pass_registry.h) so every binding reaches them:
//
//   onnxsim/ranges.py      -- the onnxsim.range.<tensor> annotations stored in
//                             a model's metadata_props;
//   onnxsim/grad_health.py -- vanishing / imprecise gradients of a training
//                             graph, from interval and roundoff bounds.
//
// Registry passes (RegisterNumericAnalysisPasses()):
//
//   ranges_get            <- ranges.get_ranges
//   ranges_set            <- ranges.set_range
//   ranges_clear          <- ranges.clear_range
//   ranges_check_outputs  <- ranges.check_outputs
//   grad_health_check     <- grad_health.check_gradient_health
//
// What stays in Python: ranges.sample (numpy Generator streams), the ranges
// CLI (argparse), grad_health.check_backward_health's model construction
// from a qat_graph.GraphBuilder (a Python object; it then calls
// check_gradient_health), and onnxsim/quant_error_analysis.py (numpy math on
// raw arrays with no graph, built on LAPACK pinv / spectral norms).
//
// check_gradient_health needs the roundoff bound of fp_error.roundoff_bound
// with its defaults (ranges="auto", tight=True) and input_exact=False. With
// input_exact=False the tight pass is always skipped, so that bound is the
// fp_error forward pass (fp_error::RoundoffBound) on interval ranges
// intersected, when the box is small enough, with zonotope::Propagate ranges
// -- composed here exactly as roundoff_bound composes them.

#pragma once

#include <onnx/onnx_pb.h>

#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "ported_interval.h"

namespace onnxsim {
namespace numeric_analysis {

// ---------------------------------------------------------------------------
// ranges

constexpr const char* kRangeKeyPrefix = "onnxsim.range.";

// {name: (lo, hi)} as float64 arrays, in Python dict order (first appearance
// of a name; the last annotation of a name wins).
using Box = std::vector<
    std::pair<std::string, std::pair<interval::Array, interval::Array>>>;

// ranges.get_ranges: unbounded sides are -inf / +inf scalars. Throws
// std::invalid_argument for a malformed annotation.
Box GetRanges(const onnx::ModelProto& model);

// ranges.set_range: annotate `name` with [lo, hi] (nullopt = unbounded), in
// place. Throws std::invalid_argument for min > max anywhere, non-broadcast-
// able bounds, or a non-finite bound.
void SetRange(onnx::ModelProto* model, const std::string& name,
              const std::optional<interval::Array>& lo,
              const std::optional<interval::Array>& hi);

// ranges.clear_range: remove the annotation of `name`, or every range
// annotation when nullopt, in place.
void ClearRange(onnx::ModelProto* model,
                const std::optional<std::string>& name = std::nullopt);

// ranges.check_outputs: one message per floating-point tensor of `outputs`
// that leaves its annotated range by more than atol + rtol * |v|.
std::vector<std::string> CheckOutputs(
    const Box& ranges,
    const std::vector<std::pair<std::string, interval::Array>>& outputs,
    double rtol = 1e-5, double atol = 1e-6);

// Python's repr() of a float (json.dumps writes floats this way).
std::string PyFloatRepr(double v);

// ---------------------------------------------------------------------------
// grad_health

struct GradFinding {
  std::string tensor;
  std::string kind;  // "dead", "flushed", "subnormal" or "imprecise"
  double magnitude = 0;
  double error = 0;
  std::string detail;
};

struct GradHealthReport {
  std::string precision;
  std::vector<GradFinding> findings;
  std::vector<std::string> unanalysed;
};

// grad_health.check_gradient_health. `input_ranges` are merged over the
// model's onnxsim.range.* annotations; `grads` empty means the graph outputs.
// Throws std::invalid_argument for an unknown precision.
GradHealthReport CheckGradientHealth(
    const onnx::ModelProto& model,
    const std::map<std::string, std::pair<interval::Array, interval::Array>>&
        input_ranges = {},
    const std::vector<std::string>& grads = {},
    const std::string& precision = "fp16", double rel_tol = 1.0);

}  // namespace numeric_analysis

// Registers ranges_get, ranges_set, ranges_clear, ranges_check_outputs and
// grad_health_check.
void RegisterNumericAnalysisPasses();

}  // namespace onnxsim
