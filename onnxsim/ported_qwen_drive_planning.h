// SPDX-License-Identifier: Apache-2.0
//
// C++ port of the graph builder of onnxsim/qwen_drive_planning_expert_
// reconstruct.py (reconstruct_qwen_drive_planning_expert): Qwen-Drive-1.0's
// planning expert -- the flow-matching diffusion transformer that turns the
// VLM's attention cache into a driving trajectory -- built as one ONNX graph
// with `num_steps` unrolled Euler steps. See the Python module's docstring for
// the architecture and scope; this is a faithful port (same nodes in the same
// order, same value, initializer and constant names, constants bit for bit),
// registered with the pass registry so every binding reaches it. The Python
// module now delegates to it; tests/test_ported_qwen_drive_planning.py
// exercises it through the registry.
//
// Inputs and errors follow ported_reconstruct.h's conventions: the
// checkpoint's config.json comes as JSON text, its tensors as the
// initializers of a `weights` model (a data-less manifest is enough; the
// caller hydrates the declared ones afterwards). Each weight is looked up
// under its own name, then under "planning_expert." + name; it is declared
// (copied into the built graph, in first-use order, once) when first needed:
// a FLOAT weight is used directly, any other dtype through a Cast-to-FLOAT
// node named "<weight>.f32.<n>". `declared` (when non-null) receives the
// declared (resolved) weight names in order. Architecture mismatches and
// missing/undecodable tensors throw onnxsim::UnsupportedArchitectureError;
// malformed configs throw std::invalid_argument -- for the cases the Python
// original raised ZeroDivisionError / IndexError for, with a message that
// starts with that exception's name and ": ", so the Python wrapper re-raises
// the same type.

#pragma once

#include <onnx/onnx_pb.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace onnxsim {

// Inputs: scene_key_<i> / scene_value_<i> float[1, prefix_len,
// num_key_value_heads, head_dim] for i < num_hidden_layers / layers_per_kv,
// position_anchor int64[3, 1], history float[1, num_history_points,
// trajectory_point_dim], history_velocity / history_acceleration float[1,
// num_history_points, history_dynamics_dim], nav_command int64[1],
// ego_status float[1, ego_status_dim], noise float[num_samples,
// num_future_points, trajectory_point_dim]. Output: the denormalized
// trajectories, float[num_samples, num_future_points, trajectory_point_dim].
// `num_steps` defaults to the config's num_inference_steps. Opset 17, IR 8.
onnx::ModelProto ReconstructQwenDrivePlanningExpert(
    const std::string& config_json, const onnx::ModelProto& weights,
    int64_t num_samples, std::optional<int64_t> num_steps = std::nullopt,
    std::vector<std::string>* declared = nullptr);

// Registers the builder above as "reconstruct_qwen_drive_planning_expert".
void RegisterQwenDrivePlanningPasses();

}  // namespace onnxsim
