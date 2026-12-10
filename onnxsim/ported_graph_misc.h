// SPDX-License-Identifier: Apache-2.0
//
// C++ ports of four formerly Python-only modules, so they are reachable from
// every binding through the pass registry (pass_registry.h). Each is a
// faithful port of the named Python function -- same matching rules, same
// emitted nodes, initializer and value names, same node order, same numbers
// -- and the Python module now delegates to it.
// tests/test_ported_graph_misc.py exercises them through the registry.
//
//   GridSamplePlan          <- onnxsim/gridsample_plan.py grid_sample_plan
//   EmitRfsGradient         <- onnxsim/rfs.py emit_rfs_gradient /
//                              emit_normalized_rfs_gradient
//   ApplyDeepSeekFp8W8A8    <- onnxsim/deepseek_fp8.py apply_deepseek_fp8
//   OnnxNetChainSlim        <- onnxsim/onnxnet_encoder.py chain_slim /
//                              chain_slim_base
//
// Passes:
//   grid_sample_plan          the plan of a model's GridSample (constant grid,
//                             static input shape); returns a model whose
//                             initializers are the taps (tap<i>_indices int32,
//                             tap<i>_gather_weight float, tap<i>_valid bool)
//   rfs_gradient              builder-fragment pass (see ported_graph_grad.h's
//                             "builder-fragment protocol")
//   apply_deepseek_fp8_w8a8   the full W8A8 rewrite (the pre-existing
//                             "apply_deepseek_fp8" pass is weight-only)
//   onnxnet_chain_slim        analysis: info {text}

#pragma once

#include <onnx/onnx_pb.h>

#include <cstdint>
#include <string>
#include <vector>

class GraphBuilder;

namespace onnxsim {

// One corner tap of a grid sample (gridsample_plan.GridSampleTap), row-major.
struct GridSampleTap {
  std::vector<int32_t> indices;      // (N, flat, 1 + xd)
  std::vector<float> gather_weight;  // (N, flat)
  std::vector<uint8_t> valid;        // (N, flat), 0/1
};

// gridsample_plan.grid_sample_plan: 4 taps for 2-D bilinear, 8 for 3-D
// trilinear, 1 for nearest. `grid` holds the grid's float32 values (its size
// must be N * prod(out) * xd). Throws std::invalid_argument for an
// unsupported rank, mode or padding mode, or a mismatched grid shape.
std::vector<GridSampleTap> GridSamplePlan(
    const std::vector<int64_t>& x_shape, const std::vector<int64_t>& grid_shape,
    const std::vector<float>& grid, const std::string& mode = "bilinear",
    const std::string& padding_mode = "zeros", bool align_corners = false);

// rfs.emit_rfs_gradient (normalized = false) or
// rfs.emit_normalized_rfs_gradient (normalized = true): appends the nodes to
// `b` and returns the surrogate's tensor name. Throws std::invalid_argument
// for an amplitude outside [0, 1 / (sqrt(2) pi)).
std::string EmitRfsGradient(GraphBuilder& b, const std::string& x,
                            const std::string& x_q, double amplitude,
                            bool normalized = false);

// deepseek_fp8.apply_deepseek_fp8: weights replaced by their 128x128-block
// FP8 E4M3 round trip under new initializers, and a Cast-based per-token
// per-group FP8 round trip inserted before each matched activation. A model
// below opset 19 is returned unchanged. Block/group sizes must be positive.
onnx::ModelProto ApplyDeepSeekFp8W8A8(
    const onnx::ModelProto& model, int64_t weight_block_size = 128,
    int64_t act_group_size = 128,
    const std::vector<std::string>& skip_names = {}, bool* changed = nullptr);

// The FP8 E4M3FN round trip of one double, as ml_dtypes'
// astype(float8_e4m3fn).astype(float64) computes it for |v| <= 448 (one
// round-to-nearest-even straight from the double).
double Fp8E4M3FNRoundTripF64(double v);

// onnxnet_encoder.chain_slim (base = false) / chain_slim_base (base = true),
// shape inference included.
std::string OnnxNetChainSlim(const onnx::ModelProto& model, bool base = false);

// Registers "grid_sample_plan", "rfs_gradient", "apply_deepseek_fp8_w8a8" and
// "onnxnet_chain_slim".
void RegisterGraphMiscPasses();

}  // namespace onnxsim
