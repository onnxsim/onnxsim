// SPDX-License-Identifier: Apache-2.0
//
// C++ port of onnxsim/range_opt.py: range-driven simplification and safe
// dtype narrowing, built on the interval propagation of ported_interval.h.
// Every range-dependent rewrite is valid only inside the declared input box;
// the rewritten model records that box (`onnxsim.precondition.range.<input>`
// metadata) and a log of the rewrites (`onnxsim.range_opt.log`), exactly as
// the Python module documents.
//
// Registry passes (RegisterRangeOptPasses()):
//
//   range_opt_analyze   <- range_opt.analyze (interval engine; the CROWN
//                          re-check takes the CROWN hulls as an option)
//   range_opt_apply     <- range_opt.apply (interval engine)
//   range_opt_edit      <- one editing step of range_opt.apply (the given
//                          rewrites, as range_opt_analyze reports them)
//   range_opt_stamp     <- range_opt._stamp (precondition + log metadata)
//
// The CROWN engine (onnxsim/crown.py, torch) and the command line stay in
// Python: range_opt.py asks range_opt_analyze for the operands CROWN should
// bound, computes those hulls, and hands them back (`tight_hulls`); its
// apply() loop for engine="crown" drives range_opt_edit / range_opt_stamp.
//
// Output parity: rewritten models are byte-identical to the Python module's
// (same node/initializer order, names, numpy_helper tensor encoding, json.dumps
// metadata text). Bounds come from interval::Propagate, whose transcendental
// and MatMul/Gemm/Conv bounds can differ from the Python ones by a few ulp
// (see ported_interval.h); a decision is only affected when a bound lies
// within those ulp of its threshold.

#pragma once

#include <onnx/onnx_pb.h>

#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "json_lite.h"
#include "ported_interval.h"

namespace onnxsim {
namespace range_opt {

// One proposed (or applied) rewrite with the proof that justifies it
// (range_opt.Rewrite). `proof` keeps the Python dict's key order; non-finite
// floats are the strings "inf" / "-inf" / "nan". `action` is the Python
// action tuple as a JSON array (empty for report-only findings).
struct Rewrite {
  std::string rule, node, op_type, description;
  std::vector<std::pair<std::string, json::Value>> proof;
  bool applies = true;
  bool unconditional = false;
  bool interface_change = false;
  int index = -1;
  std::vector<json::Value> action;
};

// An input box, in the order range_opt._merged_ranges builds it (annotation
// order, then new explicit names), restricted to graph inputs.
using Box = std::vector<
    std::pair<std::string, std::pair<interval::Array, interval::Array>>>;

// A precomputed hull per tensor (range_opt.analyze's `result=`): nullopt for
// a tensor whose hull is unknown / NaN; `is_static` marks tensors of the
// result's `intervals` (CROWN candidates) rather than its `ranged`.
struct GivenHull {
  std::optional<std::pair<double, double>> hull;
  bool is_static = true;
};

struct AnalyzeOptions {
  // Explicit {input: (lo, hi)} in order, merged over the model's
  // onnxsim.range.* annotations.
  Box input_ranges;
  std::unordered_map<std::string, std::vector<interval::DimSpec>> input_shapes;
  // nullopt: ALL_RULES + REPORT_RULES.
  std::optional<std::vector<std::string>> rules;
  bool allow_interface_change = false;
  double margin = 0.0;
  bool check_unconditional = true;
  // CROWN hulls of operands (engine="crown"): when non-empty, the node rules
  // the intervals left undecided are retried with the intersected hulls.
  std::map<std::string, std::pair<double, double>> tight_hulls;
  // Replaces the conditional propagation (analyze's `result=`).
  std::optional<std::map<std::string, GivenHull>> given_hulls;
  int64_t max_crown_elements = 4096;
};

// range_opt._merged_ranges: annotations, then explicit ranges, restricted to
// graph inputs.
Box MergedRanges(const onnx::ModelProto& model, const Box& explicit_ranges);

// range_opt.analyze (interval engine, or the CROWN re-check when
// options.tight_hulls is set). `crown_operands`, when non-null, receives the
// sorted operand names CROWN should bound (what analyze passes to
// crown.bounds). Throws std::invalid_argument for an unknown rule.
std::vector<Rewrite> Analyze(
    const onnx::ModelProto& model, const AnalyzeOptions& options,
    std::vector<std::string>* crown_operands = nullptr);

// One editing step of range_opt.apply: applies `todo` (rewrites of `model`
// with applies && action) in order, skipping a second rewrite of an already
// touched node; `done` receives the positions in `todo` that were applied.
onnx::ModelProto Edit(const onnx::ModelProto& model,
                      const std::vector<Rewrite>& todo,
                      std::vector<size_t>* done = nullptr);

// One entry of apply's log.
struct LogEntry {
  Rewrite rewrite;
  bool applied = false;
  int pass_no = -1;  // -1 for reports
};

// range_opt._stamp: replaces the precondition / log metadata of `model`.
void Stamp(onnx::ModelProto* model, const Box& merged,
           const std::vector<LogEntry>& log);

// range_opt.apply (interval engine). Throws std::invalid_argument when no
// input range is declared. `log` receives the applied rewrites followed by
// the first pass's report-only findings.
onnx::ModelProto Apply(const onnx::ModelProto& model,
                       const AnalyzeOptions& options, int max_passes,
                       std::vector<LogEntry>* log);

// JSON forms used by the passes.
json::Value RewriteJson(const Rewrite& rw);
Rewrite RewriteFromJson(const json::Value& v);

}  // namespace range_opt

// Registers range_opt_analyze, range_opt_apply, range_opt_edit and
// range_opt_stamp.
void RegisterRangeOptPasses();

}  // namespace onnxsim
