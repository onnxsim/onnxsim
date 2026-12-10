// SPDX-License-Identifier: Apache-2.0
//
// C++ port of onnxsim/shape_cost.py (certified memory and compute bounds over
// ranged shapes) and onnxsim/index_facts.py (index-in-range facts for
// Gather / GatherElements / Slice), built on the interval and shape_ranges
// twins in ported_interval.h, registered in the pass registry
// (pass_registry.h). The Python modules now delegate to these passes and
// rebuild their dataclasses from the JSON info.
//
// Registry passes (RegisterShapeCostPasses()):
//
//   shape_cost_bounds         <- shape_cost.bounds
//   shape_cost_node           <- shape_cost.shape_fallback / _node_macs /
//                                _alias_allowed (one node, given shapes)
//   shape_cost_verify_arena   <- shape_cost._verify_plan
//   index_facts               <- index_facts.index_facts
//
// Semantics are those of the Python modules (see their docstrings). Shape and
// byte arithmetic is exact int64; a product that would overflow int64 becomes
// unbounded (Python ints are unbounded), which stays sound.

#pragma once

#include <onnx/onnx_pb.h>

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ported_interval.h"

namespace onnxsim {
namespace shape_cost {

// An inclusive integer range; hi == nullopt means unbounded above.
struct Bound {
  int64_t lo = 0;
  std::optional<int64_t> hi;
  bool bounded() const { return hi.has_value(); }
  bool operator==(const Bound& o) const { return lo == o.lo && hi == o.hi; }
};

struct TensorBound {
  std::string name;
  std::string kind;  // "input" | "weight" | "activation" | "output"
  std::optional<sr::Shape> shape;
  std::optional<int> bits_per_element;
  Bound numel;
  Bound bytes;
  std::string note;
};

struct NodeCost {
  std::string name;
  std::string op_type;
  std::optional<Bound> macs;  // nullopt: not a MAC op
  Bound mem_access;
};

struct ArenaPlan {
  int64_t arena_bytes = 0;
  int64_t naive_bytes = 0;
  // name -> (offset, size at the upper bound)
  std::map<std::string, std::pair<int64_t, int64_t>> tensor_offsets;
  bool verified = false;
};

struct CostBounds {
  std::vector<TensorBound> tensors;  // in the Python dict's insertion order
  std::vector<NodeCost> nodes;
  int64_t weight_bytes = 0;
  Bound peak_live_bytes;
  Bound peak_activation_bytes;
  Bound macs;
  Bound mem_access_bytes;
  std::optional<ArenaPlan> arena;
  std::vector<std::string> unbounded_tensors;
  std::vector<std::string> notes;
  bool complete = true;
};

// One dim_ranges entry: an int (exact) or (lo, hi) with hi unbounded when
// nullopt.
struct DimRange {
  int64_t lo = 0;
  std::optional<int64_t> hi;
  bool exact = false;
};

struct BoundsOptions {
  std::map<std::string, DimRange> dim_ranges;
  // Per-input dim overrides (interval.propagate's input_shapes).
  std::map<std::string, std::vector<interval::DimSpec>> input_shapes;
  // Value ranges; every other non-initializer graph input is (-inf, inf).
  std::map<std::string, std::pair<interval::Array, interval::Array>>
      input_ranges;
  bool plan_arena = true;
};

// shape_cost.bounds.
CostBounds Bounds(const onnx::ModelProto& model,
                  const BoundsOptions& options = {});

// shape_cost.shape_fallback: the interval shape rule for `node` (one shape per
// output, nullopt for "cannot say"). Throws (std::exception) where the Python
// rule raises; interval::Propagate treats that as "cannot say".
std::vector<std::optional<sr::Shape>> ShapeFallback(
    const onnx::NodeProto& node,
    const std::vector<std::optional<sr::Shape>>& in_shapes,
    const std::unordered_map<std::string, interval::Interval>& iv);

using ShapeOf =
    std::function<std::optional<sr::Shape>(const std::string& name)>;

// shape_cost._node_macs: nullopt for a node that is not a MAC op; [0, inf)
// when it is but cannot be bounded.
std::optional<Bound> NodeMacs(const onnx::NodeProto& node,
                              const ShapeOf& shape_of);

// shape_cost._alias_allowed, with tensor shapes from `shape_of` (nullopt
// also for a tensor without a bound).
bool AliasAllowed(const onnx::NodeProto& node, const std::string& x,
                  const std::string& o, const ShapeOf& shape_of);

// shape_cost._verify_plan: (ok, reason).
std::pair<bool, std::string> VerifyPlan(
    const onnx::ModelProto& model,
    const std::map<std::string, std::pair<int64_t, int64_t>>& offsets,
    int64_t arena_bytes, const std::vector<TensorBound>& tensors,
    const std::set<std::string>& in_names,
    const std::set<std::string>& out_names);

// index_facts.IndexFact.
struct IndexFact {
  std::string node;  // the node's first output
  std::string op_type;
  int64_t axis = 0;
  std::string verdict;  // "in_range" | "out_of_range" | "unknown"
  std::optional<std::pair<double, double>> index_hull;
  std::optional<sr::Dim> size;
  std::string detail;
};

// index_facts.index_facts: `input_ranges` are merged over the model's
// onnxsim.range.* annotations.
std::vector<IndexFact> IndexFacts(
    const onnx::ModelProto& model,
    const std::unordered_map<std::string,
                             std::pair<interval::Array, interval::Array>>&
        input_ranges = {});

}  // namespace shape_cost

// Registers shape_cost_bounds, shape_cost_node, shape_cost_verify_arena and
// index_facts.
void RegisterShapeCostPasses();

}  // namespace onnxsim
