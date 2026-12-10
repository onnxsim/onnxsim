// SPDX-License-Identifier: Apache-2.0
//
// C++ port of onnxsim/interval.py (interval bound propagation) and of
// onnxsim/shape_ranges.py (ranged tensor shapes), registered in the pass
// registry (pass_registry.h) and usable directly by other C++ analyses.
//
// Registry passes (RegisterIntervalPasses()):
//
//   interval_propagate       <- interval.propagate
//   interval_quant_bounds    <- interval.quantization_bounds
//
// Reusable API (for C++ ports of analyses built on intervals -- zonotope,
// range_opt, fp_error, backward_diff, shape_cost, ...):
//
//   namespace onnxsim::sr        -- the shape_ranges twin: `Dim` (an integer
//                                   in [lo, hi], hi unbounded when nullopt,
//                                   with an optional dim_param name), `Shape`,
//                                   and every shape rule of shape_ranges.py
//                                   (Broadcast, Concat, Reshape, Slice,
//                                   NonZero, TopK, ...), same semantics.
//   namespace onnxsim::interval  -- `Array` (a host tensor: float kinds as
//                                   double, integer/bool kinds as int64),
//                                   `Interval` (elementwise [lo, hi]; a point
//                                   when lo and hi are the same object),
//                                   `RangedTensor`, `Result` and
//                                   `Propagate(model, options)`, the port of
//                                   interval.propagate. `EvalNode` evaluates
//                                   one ONNX node on host arrays (float
//                                   operands promoted to float64), as
//                                   interval.py's `_Runner` does with onnx's
//                                   reference evaluator.
//
// Semantics are those of the Python module (see its docstring): every
// interval encloses the real-number function over the input box, computed in
// float64 with a small relative widening; an op without a rule yields an
// unbounded interval, never a wrong one.
//
// Numerics: elementwise and data-movement transfer functions reproduce the
// Python float64 arithmetic bit for bit (same operation order, numpy's
// pairwise summation for reductions over contiguous trailing axes).
// Transcendental functions use the C library (numpy's SIMD kernels may differ
// in the last ulp) and MatMul/Gemm/Conv sum in a fixed order (numpy uses BLAS),
// so bounds through those ops can differ from the Python ones by a few ulp.
// Integer shape arithmetic uses int64 (Python ints are unbounded); a product
// that would overflow becomes unbounded, which stays sound.

#pragma once

#include <onnx/onnx_pb.h>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace onnxsim {

// ---------------------------------------------------------------------------
// shape_ranges twin
namespace sr {

// One dimension: an integer in [lo, hi]; hi == nullopt means unbounded above.
// `sym` optionally names it (an ONNX dim_param); two dims with the same name
// are the same number at run time. The constructor clamps a negative lo to 0
// and throws std::invalid_argument for an empty range (hi < lo).
struct Dim {
  int64_t lo = 0;
  std::optional<int64_t> hi;
  std::optional<std::string> sym;

  Dim() = default;
  Dim(int64_t lo, std::optional<int64_t> hi,
      std::optional<std::string> sym = std::nullopt);

  bool exact() const { return hi.has_value() && lo == *hi; }
  // Throws std::invalid_argument unless exact().
  int64_t value() const;
  bool contains(int64_t n) const { return n >= lo && (!hi || n <= *hi); }
  // "4", "[0,inf]", "batch:[1,8]" -- as Dim.__str__.
  std::string str() const;
  bool operator==(const Dim& o) const {
    return lo == o.lo && hi == o.hi && sym == o.sym;
  }
};

Dim operator+(const Dim& a, const Dim& b);  // drops sym
Dim operator*(const Dim& a, const Dim& b);  // 0 * unbounded == 0

using Shape = std::vector<Dim>;

Dim Exact(int64_t n, std::optional<std::string> sym = std::nullopt);
Dim Rng(int64_t lo, std::optional<int64_t> hi,
        std::optional<std::string> sym = std::nullopt);
Shape FromInts(const std::vector<int64_t>& dims);
bool IsStatic(const Shape& s);
std::vector<int64_t> StaticDims(const Shape& s);  // throws unless static
std::string ShapeStr(const Shape& s);
bool ContainsShape(const Shape& s, const std::vector<int64_t>& actual);
std::optional<Dim> Intersect(const Dim& a, const Dim& b);
Dim Hull(const Dim& a, const Dim& b);
Dim Numel(const Shape& s);
// A shape vector given elementwise as (lo, hi); non-finite ends become
// [0, ...) / unbounded.
Shape DimsFromVector(const std::vector<double>& lo,
                     const std::vector<double>& hi);

// Layout rules. std::nullopt = "no output shape can be stated"; a malformed
// argument (axis out of range, ...) throws, as the Python raises.
std::optional<Shape> Broadcast2(const Shape& a, const Shape& b);
std::optional<Shape> Broadcast(const std::vector<Shape>& shapes);
std::optional<Shape> Concat(const std::vector<Shape>& shapes, int64_t axis);
Shape Gather(const Shape& data, const Shape& indices, int64_t axis = 0);
std::optional<Shape> GatherNd(const Shape& data, const Shape& indices,
                              int64_t batch_dims = 0);
std::optional<Shape> Squeeze(const Shape& s,
                             const std::optional<std::vector<int64_t>>& axes);
Shape Unsqueeze(const Shape& s, const std::vector<int64_t>& axes);
Shape Transpose(const Shape& s,
                const std::optional<std::vector<int64_t>>& perm);
Shape Flatten(const Shape& s, int64_t axis);
std::optional<Shape> Expand(const Shape& s, const Shape& target);
std::optional<Shape> Tile(const Shape& s, const Shape& repeats);
std::optional<Shape> Reshape(const Shape& s, const std::vector<double>& lo,
                             const std::vector<double>& hi,
                             bool allowzero = false);
std::optional<Shape> Slice(
    const Shape& s, const std::vector<int64_t>& starts,
    const std::vector<int64_t>& ends,
    const std::optional<std::vector<int64_t>>& axes = std::nullopt,
    const std::optional<std::vector<int64_t>>& steps = std::nullopt,
    int64_t enumerate_limit = 4096);
Shape Reduce(const Shape& s, const std::optional<std::vector<int64_t>>& axes,
             bool keepdims);
Dim ReducedCount(const Shape& s,
                 const std::optional<std::vector<int64_t>>& axes);
std::optional<Shape> MatMul(const Shape& a, const Shape& b);

// Data-dependent ops.
Shape NonZero(
    const Shape& s, std::optional<int64_t> definitely = std::nullopt,
    std::optional<int64_t> possibly = std::nullopt,
    std::optional<std::pair<double, double>> value_hull = std::nullopt);
Shape TopK(const Shape& s, int64_t axis, const Dim& k);
Shape Compress(const Shape& s, std::optional<int64_t> axis, const Dim& cond_len,
               std::optional<int64_t> definitely = std::nullopt,
               std::optional<int64_t> possibly = std::nullopt);
// (Y, indices, inverse_indices, counts)
std::vector<Shape> Unique(const Shape& s, std::optional<int64_t> axis);
std::optional<Shape> Nms(const Shape& boxes, const Shape& scores,
                         const Dim& max_per_class);
Dim RangeCount(std::pair<double, double> start, std::pair<double, double> limit,
               std::pair<double, double> delta);
Shape ConstantOfShape(const std::vector<double>& lo,
                      const std::vector<double>& hi);

}  // namespace sr

// ---------------------------------------------------------------------------
// interval propagation
namespace interval {

// A host tensor. Float kinds (FLOAT, DOUBLE, FLOAT16, BFLOAT16) keep their
// values -- already rounded to the dtype -- in `f`; integer and BOOL kinds in
// `i` (UINT64 as its bit pattern). `dtype` is an onnx::TensorProto_DataType.
struct Array {
  std::vector<int64_t> shape;
  int32_t dtype = onnx::TensorProto::DOUBLE;
  std::vector<double> f;
  std::vector<int64_t> i;

  bool is_float() const;
  int64_t size() const;
  double at(int64_t k) const { return is_float() ? f[k] : double(i[k]); }
  // The values as float64 (numpy's astype(np.float64)).
  std::vector<double> AsDouble() const;
  static Array Double(std::vector<int64_t> shape, std::vector<double> v);
  static Array Full(std::vector<int64_t> shape, double v);
};

using ArrayPtr = std::shared_ptr<const Array>;

// Elementwise [lo, hi]. A point (constant) interval has lo and hi pointing
// at the same Array -- interval.py's `_point` -- or equal values.
struct Interval {
  ArrayPtr lo, hi;
  bool IsPoint() const;  // interval.py `_is_point`
  static Interval Point(Array a);
  static Interval Of(Array lo, Array hi);
};

// A tensor whose shape is only known to lie in ranges; `hull` encloses every
// element (interval.py `RangedTensor`).
struct RangedTensor {
  sr::Shape shape;
  std::pair<double, double> hull;
};

// One input dim override: exact value, (lo, hi) range, or unbounded.
struct DimSpec {
  int64_t lo = 0;
  std::optional<int64_t> hi;  // nullopt: unbounded above
  bool exact = false;         // an int (lo == hi) rather than a range
  bool unbounded = false;     // None
};

// Called for a node without a rule whose outputs are still unknown, with each
// operand's ranged shape (nullopt for an omitted or unknown operand) and the
// static intervals so far; returns one shape per node output (nullopt: cannot
// say). interval.py's `shape_fallback`.
using ShapeFallback = std::function<std::vector<std::optional<sr::Shape>>(
    const onnx::NodeProto&, const std::vector<std::optional<sr::Shape>>&,
    const std::unordered_map<std::string, Interval>&)>;

struct Options {
  // {input: (lo, hi)}, merged over the model's onnxsim.range.* annotations.
  std::unordered_map<std::string, std::pair<Array, Array>> input_ranges;
  std::unordered_map<std::string, std::vector<DimSpec>> input_shapes;
  ShapeFallback shape_fallback;
  // Ranged shapes forced onto node outputs that end up unknown after their
  // node failed (how the Python wrapper replays a Python shape_fallback).
  std::unordered_map<std::string, sr::Shape> shape_overrides;
};

// A node whose transfer function failed, with its operands' shapes (for
// replaying a shape fallback).
struct FailedNode {
  int node_index = 0;
  std::vector<std::optional<sr::Shape>> input_shapes;
};

struct Result {
  // Insertion-ordered, like the Python dict.
  std::vector<std::string> order;
  std::unordered_map<std::string, Interval> intervals;
  std::vector<std::string> unsupported;  // op types that fell back
  std::vector<std::string> ranged_order;
  std::unordered_map<std::string, RangedTensor> ranged;
  std::vector<FailedNode> failed;

  const Interval* Find(const std::string& name) const;
  // Scalar hull of a tensor (static or ranged); throws if unknown.
  std::pair<double, double> HullOf(const std::string& name) const;
};

// interval.propagate.
Result Propagate(const onnx::ModelProto& model, const Options& options = {});

// Evaluate one ONNX node on host arrays (float operands promoted to float64,
// as interval.py's `_Runner`), with optional attribute overrides (float
// attributes only, e.g. Gemm alpha/beta). `opset` is the model's default
// domain opset. Throws for an op or attribute combination it does not
// implement.
std::vector<Array> EvalNode(
    const onnx::NodeProto& node, const std::vector<Array>& inputs,
    int64_t opset, const std::map<std::string, double>& float_overrides = {});

// interval.py `_widen`: lo - 64*eps*|lo|, hi + 64*eps*|hi| for finite ends.
void Widen(std::vector<double>* lo, std::vector<double>* hi);

// interval.quantization_bounds, one entry per eligible layer.
struct LayerQuantBound {
  std::string node;
  std::string op_type;
  int64_t reduction_depth = 0;
  std::pair<double, double> act_range;
  double act_scale = 0;
  int64_t act_zero_point = 0;
  int64_t acc_bound = 0;
  int64_t acc_bound_full_range = 0;
  bool int32_safe = false;
  bool fp32_cast_exact = false;
  double max_abs_error = 0;
  double output_width = 0;
};

std::vector<LayerQuantBound> QuantizationBounds(const onnx::ModelProto& model,
                                                const Result& result,
                                                int weight_bits = 8,
                                                int act_bits = 8);

// Array <-> TensorProto (little-endian raw_data either way).
Array ArrayFromTensor(const onnx::TensorProto& t);
onnx::TensorProto TensorFromArray(const Array& a, const std::string& name);

}  // namespace interval

// Registers interval_propagate and interval_quant_bounds.
void RegisterIntervalPasses();

}  // namespace onnxsim
