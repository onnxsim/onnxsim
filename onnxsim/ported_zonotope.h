// SPDX-License-Identifier: Apache-2.0
//
// C++ port of onnxsim/zonotope.py (zonotope / affine-arithmetic propagation
// and the paired two-model bound on |orig(x) - simplified(x)|) and of the
// graph-building half of onnxsim/backward_diff.py (the alignment of two
// models and the difference network whose outputs the backward CROWN pass
// bounds), registered in the pass registry (pass_registry.h).
//
// Registry passes (RegisterZonotopePasses()):
//
//   zonotope_propagate         <- zonotope.propagate
//   zonotope_bound_difference  <- zonotope.bound_difference
//   backward_diff_graph        <- backward_diff.bound_difference, everything
//                                 up to (not including) the final
//                                 crown.bounds call, which stays in Python
//                                 (numpy / torch backends, onnxsim._device).
//
// Both build on the interval port (ported_interval.h): constant nodes run
// through interval::EvalNode, an op without a zonotope rule is enclosed by
// interval::Propagate of a one-node model, and backward_diff's forward
// intervals are interval::Propagate.
//
// Numerics: float64, the same operation order as the Python numpy code for
// elementwise work, shape ops and reductions (numpy's pairwise summation for
// reductions over a contiguous trailing block, sequential accumulation over
// outer axes), so those results are bit-identical. MatMul / Gemm / Conv sum
// in a fixed order (numpy uses BLAS / einsum) and Sigmoid / Tanh use the C
// library (numpy may use SIMD kernels): through those ops results can differ
// from the Python ones by a few ulp.
//
// Semantics are those of the Python modules (see their docstrings): every
// bound encloses the real-number function over the input box; an op without
// a rule is boxed by intervals (or unbounded), never guessed.

#pragma once

#include <onnx/onnx_pb.h>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ported_interval.h"

namespace onnxsim {

namespace zonotope {

using interval::Array;

constexpr int64_t kDefaultMaxSymbols = 16384;
constexpr double kRelSlack = 1e-9;

// Affine form c + sum_j G[j] * eps_j + e per tensor element (zonotope.py
// `Zonotope`). `G` is ids.size() rows of size() values (row-major); `ids` is
// sorted; `r`, when present, is the box part (non-negative, at least one
// element positive).
struct Zonotope {
  std::vector<int64_t> shape;
  std::vector<double> c;
  std::vector<int64_t> ids;
  std::vector<double> G;
  std::optional<std::vector<double>> r;

  int64_t size() const { return static_cast<int64_t>(c.size()); }
  int64_t num_symbols() const { return static_cast<int64_t>(ids.size()); }
  // The box radius (zeros when there is none).
  std::vector<double> Box() const;
  // sum_j |G[j]| (+ r).
  std::vector<double> Radius() const;
  // Elementwise (lo, hi), widened by rel_slack * (|c| + radius).
  void Bounds(std::vector<double>* lo, std::vector<double>* hi,
              double rel_slack = kRelSlack) const;

  // The Python constructor: broadcasts `r` to `shape`, drops an all-zero box
  // and throws std::invalid_argument for a negative or NaN radius.
  static Zonotope Make(std::vector<int64_t> shape, std::vector<double> c,
                       std::vector<int64_t> ids, std::vector<double> G,
                       std::optional<std::vector<double>> r = std::nullopt,
                       const std::vector<int64_t>* r_shape = nullptr);
  static Zonotope Constant(std::vector<int64_t> shape, std::vector<double> c);
};

using ZonotopePtr = std::shared_ptr<const Zonotope>;

// Allocator of globally unique noise-symbol ids (zonotope.py `_Space`).
struct Space {
  int64_t next = 0;
};

// The algebra of zonotope.py (`_add`, `_scale`, `_box_zonotope`, `_relu`).
Zonotope Add(const Zonotope& a, const Zonotope& b, double sign = 1.0);
Zonotope Scale(const Zonotope& z, const Array& k);
Zonotope BoxZonotope(const std::vector<int64_t>& shape,
                     const std::vector<double>& lo,
                     const std::vector<double>& hi, Space* space,
                     bool box = false);
Zonotope Relu(const Zonotope& z, Space* space, bool box = false);

// zonotope.py `_conv2d`: NCHW x OIHW (grouped, strided, dilated, padded
// [top, left, bottom, right]); returns the output, its shape in *out_shape.
std::vector<double> Conv2D(const std::vector<double>& x,
                           const std::vector<int64_t>& xs,
                           const std::vector<double>& w,
                           const std::vector<int64_t>& ws,
                           const std::vector<int64_t>& strides,
                           const std::vector<int64_t>& pads,
                           const std::vector<int64_t>& dil, int64_t group,
                           std::vector<int64_t>* out_shape);

// One tensor's abstract value: a constant, a zonotope, or unbounded ("Top",
// shape optional).
struct Value {
  enum class Kind { kConst, kZono, kTop };
  Kind kind = Kind::kTop;
  Array a;
  ZonotopePtr z;
  std::optional<std::vector<int64_t>> top_shape;

  static Value Const(Array a);
  static Value Zono(ZonotopePtr z);
  static Value Top(std::optional<std::vector<int64_t>> shape);
};

// Cost diagnostics (zonotope.py `_Evaluator.stats`).
struct Stats {
  int64_t max_symbols = 0;
  int64_t max_generator_elements = 0;
  int64_t max_box_elements = 0;
  int64_t tensors = 0;
};

using Ranges = std::map<std::string, std::pair<Array, Array>>;

// ranges.get_ranges: the model's onnxsim.range.* annotations as float64
// (lo, hi) arrays; the last annotation of a name wins. Throws
// std::invalid_argument for a malformed one.
Ranges GetRanges(const onnx::ModelProto& model);

// fnmatch.fnmatchcase.
bool FnMatch(const std::string& name, const std::string& pattern);

struct PropagateOptions {
  // {input: (lo, hi)}, merged over the (first) model's annotations.
  Ranges input_ranges;
  int64_t max_symbols = kDefaultMaxSymbols;
  // graph inputs (names or fnmatch patterns) carried as a box part
  std::vector<std::string> box_inputs;
  // nullopt: !box_inputs.empty()
  std::optional<bool> box_fresh;
};

struct PropagateResult {
  std::vector<std::string> order;  // insertion order, as the Python dict
  std::unordered_map<std::string, Value> tensors;
  std::vector<std::string> notes;
  Stats stats;
  // ZonotopeResult.bounds; throws std::out_of_range for an unknown name.
  void Bounds(const std::string& name, std::vector<double>* lo,
              std::vector<double>* hi, std::vector<int64_t>* shape) const;
};

// zonotope.propagate. Throws std::invalid_argument for an input without a
// static shape or a finite, non-empty range.
PropagateResult Propagate(const onnx::ModelProto& model,
                          const PropagateOptions& options = {});

struct DifferenceOptions : PropagateOptions {
  // Pair the second model's nonlinearities with the first's (the point of
  // the analysis; false evaluates them independently, for comparisons).
  bool pair = true;
  // Also box the FIRST model's fresh symbols (an experiment, not sound
  // cancellation-wise; zonotope_box_noise_bench.py "box_all").
  bool box_fresh_orig = false;
};

// zonotope.DifferenceBound.
struct DifferenceBound {
  std::vector<std::string> outputs;
  std::map<std::string, Array> max_abs;
  std::map<std::string, Array> ref_min_abs;
  std::vector<std::string> notes;
  bool has_stats = false;
  Stats orig_stats, simplified_stats;

  double Worst() const;
  bool Bounded() const;
  bool Within(double atol = 1e-5, double rtol = 1e-4) const;
};

// zonotope.bound_difference. Throws std::invalid_argument when the graph
// inputs or outputs of the two models differ.
DifferenceBound BoundDifference(const onnx::ModelProto& orig,
                                const onnx::ModelProto& simplified,
                                const DifferenceOptions& options = {});

}  // namespace zonotope

namespace backward_diff {

// What backward_diff.bound_difference computes before its CROWN pass.
struct GraphResult {
  std::vector<std::string> outputs;  // the analysed output names
  // Outputs already decided (exactly equal, unbounded, not aligned, or the
  // whole engine fell back to intervals): max_abs per output.
  std::map<std::string, zonotope::Array> max_abs;
  std::map<std::string, zonotope::Array> ref_min_abs;  // every output
  std::vector<std::string> notes;
  // The CROWN model (float graph + difference chain); set iff `aligned`
  // is non-empty.
  std::optional<onnx::ModelProto> model;
  // (output, chain tensor) for the outputs the CROWN pass bounds, with the
  // chain's own forward interval.
  std::vector<std::pair<std::string, std::string>> aligned;
  std::map<std::string, std::pair<zonotope::Array, zonotope::Array>>
      chain_bounds;
  // Ranges of the CROWN model's extra (relaxation-error / box) inputs, in
  // insertion order.
  std::vector<
      std::pair<std::string, std::pair<zonotope::Array, zonotope::Array>>>
      extra_ranges;
  // largest interval tensor of the original (refine="auto" decides on it)
  int64_t max_interval_elements = 0;
};

// backward_diff.bound_difference up to the CROWN pass. `ranges` are the
// merged input ranges (the original's annotations plus explicit ones);
// `outputs` restricts the analysed outputs (nullopt: all). Throws
// std::invalid_argument when the models' output names differ.
GraphResult BuildGraph(
    const onnx::ModelProto& orig, const onnx::ModelProto& converted,
    const zonotope::Ranges& ranges,
    const std::optional<std::vector<std::string>>& outputs = std::nullopt);

}  // namespace backward_diff

// Registers zonotope_propagate, zonotope_bound_difference and
// backward_diff_graph.
void RegisterZonotopePasses();

}  // namespace onnxsim
