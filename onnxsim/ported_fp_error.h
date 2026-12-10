// SPDX-License-Identifier: Apache-2.0
//
// C++ port of the forward analysis of onnxsim/fp_error.py (certified
// floating-point roundoff bounds), registered in the pass registry
// (pass_registry.h) so every binding reaches it.
//
// Registry pass (RegisterFpErrorPasses()):
//
//   fp_roundoff_bound   <- fp_error.roundoff_bound (forward pass)
//
// What is ported and what is not. roundoff_bound has three stages:
//
//   1. real-value ranges: interval.propagate (C++: onnxsim::interval), on
//      ranges="zonotope"/"auto" intersected with zonotope.propagate ranges;
//   2. the forward first-order error recursion (`_Analyzer.run`): every op
//      rule, the constant/input representation errors, the overflow guard,
//      the per-node local rounding radii;
//   3. the optional correlation-aware "tight" pass (`tighten_errors`), which
//      re-runs zonotope.bound_difference on the model with the local radii
//      added as noise inputs.
//
// Stage 2 and the interval part of stage 1 are here. The zonotope parts
// (the range tightening of stage 1 and all of stage 3) need
// onnxsim/zonotope.py, which has no C++ twin yet, so they stay in Python and
// meet this pass through data: the zonotope ranges come in as an optional
// second model of `lo:<name>` / `hi:<name>` initializers ("range_hints",
// intersected with the interval ranges exactly as `_tighten_with_zonotopes`
// does), and the pass returns everything stage 3 reads (the local radii, the
// tight_ok / overflowed flags). fp_error.tolerance_for is a composition of
// roundoff_bound with zonotope.bound_difference and stays in Python.
//
// Numerics follow the Python float64 arithmetic operation by operation
// (floating-point contraction is disabled in the .cpp). Elementary functions
// (exp, expm1, log, log1p, tanh, erf) come from the C library; numpy's SIMD
// float64 kernels can differ from it in the last ulp, so do bounds through
// Sigmoid/Tanh/Exp/Log/Softplus/Softmax (and, through
// interval::EvalNode, MatMul/Gemm/Conv/AveragePool sums, which numpy hands
// to BLAS). Everything else is bit-identical to the Python.

#pragma once

#include <onnx/onnx_pb.h>

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ported_interval.h"

namespace onnxsim {
namespace fp_error {

// A floating-point format (fp_error.Precision).
struct Precision {
  std::string name;
  double u = 0;     // unit roundoff
  double fmax = 0;  // largest finite value
  double eta = 0;   // underflow term of a product
  int mantissa_bits = 0;
};

// "fp32", "fp16" or "bf16"; nullptr otherwise.
const Precision* FindPrecision(const std::string& name);

// fp_error.LibmModel: error rel*u*|f| + abs*u per elementary-function call.
// An op missing from a map makes the rules that read it fail (the node's
// error is then reported inf, as the Python's KeyError does).
struct LibmModel {
  std::map<std::string, double> rel;
  std::map<std::string, double> abs;
  static LibmModel Default();
};

// A float64 ndarray (row-major).
struct Tensor {
  std::vector<int64_t> shape;
  std::vector<double> v;
  int64_t size() const { return static_cast<int64_t>(v.size()); }
};

struct Options {
  std::string precision = "fp32";
  LibmModel lib = LibmModel::Default();
  double bn_ulps = 8.0;
  std::optional<bool> weights_exact;  // nullopt: from the stored dtype
  bool input_exact = true;
  // Passed to interval::Propagate (input boxes over the model's
  // onnxsim.range.* annotations).
  interval::Options interval;
  // Extra sound enclosures {tensor: (lo, hi)} intersected elementwise with
  // the interval ranges of float tensors of the same shape (how the Python
  // hands over zonotope ranges).
  std::unordered_map<std::string, std::pair<Tensor, Tensor>> range_hints;
};

struct Result {
  std::string precision;
  // Elementwise error bound of every analysed tensor, in insertion order
  // (initializers, graph inputs, node outputs).
  std::vector<std::string> order;
  std::unordered_map<std::string, Tensor> errors;
  // Radius of the rounding noise each node adds on top of its real function
  // (`_Analyzer.local`), in insertion order; shaped as the rule computed it.
  std::vector<std::string> local_order;
  std::unordered_map<std::string, Tensor> local;
  // Graph outputs with a bound, and without one.
  std::vector<std::string> outputs, missing_outputs;
  // Notes of the forward pass, then (`output_notes`) the ones roundoff_bound
  // appends after the tight pass: outputs without a bound, interval
  // fallbacks.
  std::vector<std::string> notes, output_notes;
  std::vector<std::string> unsupported;           // op types reported inf
  std::vector<std::string> interval_unsupported;  // interval fallbacks
  bool tight_ok = true;     // every rounding is expressible as noise
  bool overflowed = false;  // a value may exceed the format's range
  // Elements of the graph inputs that have an interval: all of them (the
  // zonotope cost guard) and only the non-initializer ones.
  int64_t n_input_elements = 0;
  int64_t n_free_input_elements = 0;
};

// The forward pass of fp_error.roundoff_bound (tight=False, with the range
// hints standing in for the zonotope ranges). Throws std::invalid_argument
// for an unknown precision.
Result RoundoffBound(const onnx::ModelProto& model, const Options& options);

}  // namespace fp_error

// Registers fp_roundoff_bound.
void RegisterFpErrorPasses();

}  // namespace onnxsim
