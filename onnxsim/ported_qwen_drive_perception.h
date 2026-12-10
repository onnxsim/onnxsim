// SPDX-License-Identifier: Apache-2.0
//
// C++ port of the graph builder of onnxsim/qwen_drive_perception_reconstruct.py
// (reconstruct_qwen_drive_perception): Qwen-Drive-1.0's BEV perception head
// -- SimpleFPN adaptors, DepthNet, the depth-weighted voxel-pool view
// transform, the BEVFormer encoder (temporal self-attention + dense masked
// spatial cross-attention on GridSample), and the three task heads (3D
// detection with NMS-free top-k decode, occupancy with its 3D U-Net
// refiner, BEV map segmentation) -- so it is reachable from every binding
// through the pass registry (pass_registry.h). See the Python module's
// docstrings for the architecture and the static-shape design decisions.
//
// The port is faithful: same nodes in the same order, same value,
// initializer and constant names (one counter, constants deduplicated by
// shape, dtype and bytes exactly like gguf_reconstruct._Builder.const), same
// build-time constants bit for bit (the calibration-derived geometry -- the
// voxel-pool indices, the BEV reference points projected into each camera,
// the occupancy and map-slicer sampling grids -- is computed in float64 with
// numpy's operation order and rounded to float32 once).
//
// Inputs. The hyperparameters come as the checkpoint's config.json text; the
// checkpoint's tensors as the initializers of a `weights` model (see
// ported_reconstruct.h: a weight is declared -- copied into the built graph
// in first-use order -- when the architecture needs it; FLOAT is used
// directly, any other dtype through a Cast named "<weight>.f32.<n>"; a
// data-less manifest initializer is fine for those, the caller hydrates the
// declared ones afterwards). The detection decoder's
// nn.MultiheadAttention weights (`*.attn.in_proj_weight` / `in_proj_bias` /
// `out_proj.weight` / `out_proj.bias`) are the exception: they are split
// and baked in as constants, so those four tensors must carry their data.
//
// Camera calibration is build-time static. `ego2img` (num_cams x 4 x 4,
// lidar2img[c] @ inv(lidar2ego)) and `img2ego` (lidar2ego @
// inv(lidar2img[c])), row-major, are what the graph is built from; the
// Python wrapper computes them with numpy exactly as the original did.
// ComposeQwenDriveCalibration computes them in float64 from lidar2img /
// lidar2ego for callers without numpy (results can differ from numpy's
// LAPACK/BLAS path in the last bits).
//
// Errors the Python original raised as UnsupportedArchitectureError are
// thrown as onnxsim::UnsupportedArchitectureError (ported_reconstruct.h)
// with the same message; a missing multi-head-attention tensor throws a
// std::runtime_error starting with "KeyError: " (the original's
// `entries[name]`); malformed configs or arguments throw
// std::invalid_argument.

#pragma once

#include <onnx/onnx_pb.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "ported_reconstruct.h"

namespace onnxsim {

struct QwenDrivePerceptionGeometry {
  int64_t num_cams = 1;
  std::vector<double> ego2img;   // num_cams * 16, row-major 4x4 per camera
  std::vector<double> img2ego;   // num_cams * 16
  double img_h = 0, img_w = 0;   // image (height, width) of the calibration
  int64_t llm_h = 0, llm_w = 0;  // img_llm_feats spatial grid
  int64_t vit_h = 0, vit_w = 0;  // img_vit_feats spatial grid
};

// (ego2img, img2ego) from lidar2img (num_cams * 16) and lidar2ego (16), in
// float64. Throws std::invalid_argument on a singular matrix.
std::pair<std::vector<double>, std::vector<double>> ComposeQwenDriveCalibration(
    const std::vector<double>& lidar2img, const std::vector<double>& lidar2ego,
    int64_t num_cams);

// Inputs img_llm_feats float[num_cams, llm_h, llm_w, llm_dim] and
// img_vit_feats float[num_cams, vit_h, vit_w, vit_dim]; outputs det scores /
// labels / boxes / valid (max_num_boxes candidates), occ_logits and
// map_logits; opset 17, IR 8.
onnx::ModelProto ReconstructQwenDrivePerception(
    const std::string& config_json, const onnx::ModelProto& weights,
    const QwenDrivePerceptionGeometry& geometry,
    std::vector<std::string>* declared = nullptr);

// Registers "reconstruct_qwen_drive_perception". Options: config (JSON
// text), num_cams, img_shape [h, w], llm_feat_hw [h, w], vit_feat_hw [h, w],
// and either ego2img + img2ego or lidar2img + lidar2ego (flat row-major
// float lists). info: {"weights": [declared weight names, in order]}.
void RegisterQwenDrivePerceptionPasses();

}  // namespace onnxsim
