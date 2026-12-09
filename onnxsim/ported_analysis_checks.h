// SPDX-License-Identifier: Apache-2.0
//
// C++ ports of onnxsim's formerly Python-only static checks, so they are
// reachable from every binding through the pass registry (pass_registry.h).
// All three are analyses: they return a JSON report and no model.
//
//   CheckNan            <- onnxsim/nan_check.py            check_nan
//   CertifyNoOverflow   <- onnxsim/overflow_certificate.py certify_no_overflow
//   PlanConstantFoldCheck <- onnxsim/exact_fold_check.py   check_constant_fold
//                          (graph part: matching, exact initializer
//                          comparison, constant-subgraph extraction)
//
// The first two consume the element-wise value intervals that
// onnxsim/interval.py's `propagate` computes. Interval propagation itself is
// not part of this port, so the intervals travel as a second model (see
// IntervalTable below) that the Python modules build from an
// interval.IntervalResult; any other binding can build the same model from
// its own bounds.
//
// check_constant_fold's numerical half -- re-running each folded subgraph in
// float64 through ONNX's reference evaluator, and the randomized Freivalds
// check -- needs a float64 evaluator independent of the folding engine and
// stays in Python. The pass returns, per simplified initializer, either a
// finished exact comparison, "unanalysed", or the constant subgraph (node
// indices of the original model) that has to be evaluated.

#pragma once

#include <onnx/onnx_pb.h>

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace onnxsim {

// Element-wise bounds of one tensor (row-major, lo/hi of the same shape).
struct TensorInterval {
  std::vector<int64_t> shape;
  std::vector<double> lo, hi;
};

// The bounds of every tensor of a model, as interval.IntervalResult holds
// them: `intervals` for tensors with a static shape, `ranged` (one scalar
// hull per tensor) for tensors with a data-dependent shape.
struct IntervalTable {
  std::unordered_map<std::string, TensorInterval> intervals;
  std::unordered_map<std::string, std::pair<double, double>> ranged;
};

// Decodes the "intervals" model the analysis passes take. Its graph
// initializers are:
//   "lo:<tensor>", "hi:<tensor>"  DOUBLE, the element-wise bounds;
//   "ranged:<tensor>"             DOUBLE [2], the hull of a ranged tensor;
//   "points"                      STRING [n] (optional): tensors whose bounds
//                                 are exactly the value of `model`'s
//                                 initializer of that name (so large weights
//                                 are not shipped twice).
IntervalTable ReadIntervalTable(const onnx::ModelProto& intervals_model,
                                const onnx::ModelProto& model);

struct NanHazard {
  std::string tensor;  // first output of the node that may produce the value
  std::string op_type;
  std::string kind;  // "nan" or "inf"
  int64_t count;     // elements that may be affected
  std::string detail;
};

struct NanCheckReport {
  std::vector<NanHazard> hazards;
  std::vector<std::string>
      unmodelled;  // op types whose NaN behaviour is assumed
  std::vector<std::string>
      unanalysed;  // outputs of nodes with unbounded operands
};

// Static NaN / Inf hazard detection over the intervals (nan_check.check_nan).
NanCheckReport CheckNan(const onnx::ModelProto& model,
                        const IntervalTable& intervals);

struct OverflowCheckFinding {
  std::string node;
  std::string tensor;
  std::string kind;  // "tensor", "accumulator" or "cast"
  // Integer bounds as exact decimal text (they can exceed 64 bits).
  std::string lo, hi;
  int64_t required_bits;
  bool fits;
};

struct OverflowCheckReport {
  std::string window;
  std::vector<OverflowCheckFinding> findings;
  std::vector<std::string> unanalysed;  // "<node>: <reason>"
};

// Overflow / wraparound certificate against a signed `bits`-bit word or the
// centred window of the odd field modulus given as decimal text
// (overflow_certificate.certify_no_overflow). Exactly one of the two must be
// given; std::invalid_argument otherwise.
OverflowCheckReport CertifyNoOverflow(const onnx::ModelProto& model,
                                      const IntervalTable& intervals,
                                      std::optional<int64_t> bits,
                                      std::optional<std::string> field_modulus);

// One simplified initializer, as PlanConstantFoldCheck classifies it.
struct FoldCheckEntry {
  std::string tensor;
  // "finding": compared exactly with the original initializer (or pinned
  //            input) of the same name; the fields below hold the result.
  // "compare": same, but the dtype is not one this port decodes; the caller
  //            compares the values itself.
  // "unanalysed": the original computes it from a non-constant input or a
  //            non-deterministic / control-flow op.
  // "evaluate": the original computes it from constants through `nodes`.
  std::string status;
  // "finding"
  double max_abs = 0, max_rel = 0;
  bool ok = false;
  // "evaluate": indices into the original graph's nodes, in evaluation order.
  std::vector<int> nodes;
  // "evaluate" with a MatMul / Gemm (alpha = beta = 1, no transposes)
  // producer: the Freivalds operands (A, B[, bias]). `operand_nodes[i]` is
  // nullopt when that operand is not constant, empty when it is an
  // initializer / pinned input of the original.
  bool freivalds = false;
  std::vector<std::string> operands;
  std::vector<std::optional<std::vector<int>>> operand_nodes;
};

// The graph half of exact_fold_check.check_constant_fold. Pinned inputs
// (input_ranges with lo == hi) are expected as initializers of `original`.
std::vector<FoldCheckEntry> PlanConstantFoldCheck(
    const onnx::ModelProto& original, const onnx::ModelProto& simplified);

// Registers "check_nan", "certify_no_overflow" and "check_constant_fold".
void RegisterAnalysisChecksPasses();

}  // namespace onnxsim
