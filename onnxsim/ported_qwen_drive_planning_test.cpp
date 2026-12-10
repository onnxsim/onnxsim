/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_qwen_drive_planning.cpp:
 * reconstruct_qwen_drive_planning_expert, directly and through the pass
 * registry. Byte parity with the Python original and numerical checks
 * against an independent numpy reference are in
 * tests/test_ported_qwen_drive_planning.py and
 * tests/test_qwen_drive_planning_expert_reconstruct.py.
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_qwen_drive_planning.h"

#include <onnx/onnx_pb.h>

#include <cstdio>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "json_lite.h"
#include "pass_registry.h"
#include "ported_reconstruct.h"
#include "raw_data_le.h"

namespace {

int g_failures = 0;

void Check(bool condition, const std::string& what) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failures;
  }
}

void CheckThrows(const std::function<void()>& fn, const std::string& needle,
                 const std::string& what, bool want_unsupported) {
  try {
    fn();
  } catch (const onnxsim::UnsupportedArchitectureError& e) {
    Check(want_unsupported,
          what + " (unexpected UnsupportedArchitectureError)");
    Check(std::string(e.what()).find(needle) != std::string::npos,
          what + " (message \"" + e.what() + "\" lacks \"" + needle + "\")");
    return;
  } catch (const std::exception& e) {
    Check(!want_unsupported, what +
                                 " (expected UnsupportedArchitectureError, "
                                 "got \"" +
                                 e.what() + "\")");
    Check(std::string(e.what()).find(needle) != std::string::npos,
          what + " (message \"" + e.what() + "\" lacks \"" + needle + "\")");
    return;
  }
  Check(false, what + " (no exception)");
}

const char* kConfig = R"({
  "model_type": "qwen_drive_planning_expert",
  "hidden_size": 4, "intermediate_size": 6, "num_hidden_layers": 2,
  "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
  "layers_per_kv": 1, "time_embed_dim": 4, "fourier_num_features": 2,
  "nav_command_classes": 3, "ego_status_dim": 2, "history_dynamics_dim": 2,
  "partial_rotary_factor": 0.5, "mrope_section": [1, 0, 0],
  "num_future_points": 3, "num_history_points": 3,
  "trajectory_point_dim": 3, "trajectory_scale": [10.0, 5.0, 1.5],
  "num_inference_steps": 2
})";

std::vector<std::string> WeightNames(int layers) {
  std::vector<std::string> names = {
      "trajectory_proj.weight", "trajectory_proj.bias", "waypoint_embed.weight",
      "final_layernorm.weight", "out_proj.weight",      "out_proj.bias"};
  for (const char* p : {"fourier_encoder.net", "time_mlp", "nav_mlp", "ego_mlp",
                        "history_encoder", "history_velocity_encoder",
                        "history_acceleration_encoder", "query_fusion"}) {
    for (const char* s : {".0.weight", ".0.bias", ".2.weight", ".2.bias"}) {
      names.push_back(std::string(p) + s);
    }
  }
  for (int i = 0; i < layers; ++i) {
    const std::string p = "layers." + std::to_string(i) + ".";
    for (const char* s :
         {"input_layernorm.weight", "qkv_proj.weight", "q_norm.weight",
          "k_norm.weight", "o_proj.weight", "post_attention_layernorm.weight",
          "gate_up_proj.weight", "down_proj.weight",
          "adaln_modulation.1.weight", "adaln_modulation.1.bias"}) {
      names.push_back(p + s);
    }
  }
  return names;
}

// A data-less manifest of the checkpoint (name, dims, dtype), as the Python
// wrapper passes it; `dtype_of` overrides individual dtypes, `prefixed` lists
// names stored under "planning_expert.".
onnx::ModelProto Manifest(const std::map<std::string, int32_t>& dtype_of = {},
                          const std::set<std::string>& prefixed = {},
                          const std::set<std::string>& drop = {}) {
  onnx::ModelProto m;
  for (const auto& n : WeightNames(2)) {
    if (drop.count(n)) continue;
    auto* t = m.mutable_graph()->add_initializer();
    t->set_name(prefixed.count(n) ? "planning_expert." + n : n);
    t->add_dims(2);
    auto it = dtype_of.find(n);
    t->set_data_type(it == dtype_of.end() ? onnx::TensorProto::FLOAT
                                          : it->second);
    if (t->data_type() == onnx::TensorProto::UNDEFINED) {
      t->set_doc_string("F8_E4M3");
    }
  }
  return m;
}

int CountOp(const onnx::GraphProto& g, const std::string& op,
            const std::string& prefix = "") {
  int n = 0;
  for (const auto& node : g.node()) {
    if (node.op_type() == op && node.output(0).rfind(prefix, 0) == 0) ++n;
  }
  return n;
}

void TestStructure() {
  std::vector<std::string> declared;
  onnx::ModelProto m = onnxsim::ReconstructQwenDrivePlanningExpert(
      kConfig, Manifest(), 2, std::nullopt, &declared);
  const auto& g = m.graph();
  Check(g.name() == "qwen_drive_planning_expert", "graph name");
  Check(m.ir_version() == 8 && m.opset_import_size() == 1 &&
            m.opset_import(0).version() == 17,
        "ir_version / opset");
  // 2 KV sources (num_hidden_layers / layers_per_kv) x key/value + 7 inputs.
  Check(g.input_size() == 11, "input count");
  Check(g.input(0).name() == "scene_key_0" &&
            g.input(1).name() == "scene_value_0" &&
            g.input(2).name() == "scene_key_1",
        "scene input order");
  const auto& sd = g.input(0).type().tensor_type().shape();
  Check(sd.dim_size() == 4 && sd.dim(1).dim_param() == "prefix_len" &&
            sd.dim(2).dim_value() == 1 && sd.dim(3).dim_value() == 4,
        "scene input shape [1, prefix_len, kv_heads, head_dim]");
  Check(g.input(10).name() == "noise", "noise is the last input");
  Check(
      g.output_size() == 1 && g.output(0).name().rfind("trajectories.", 0) == 0,
      "output named trajectories.<n>");
  const auto& od = g.output(0).type().tensor_type().shape();
  Check(od.dim_size() == 3 && od.dim(0).dim_value() == 2 &&
            od.dim(1).dim_value() == 3 && od.dim(2).dim_value() == 3,
        "output shape [num_samples, num_future_points, point_dim]");

  // Every weight declared exactly once despite being used once per step.
  const std::vector<std::string> all = WeightNames(2);
  Check(declared.size() == all.size(), "every weight declared once");
  Check(!declared.empty() && declared[0] == "history_encoder.0.weight",
        "first declared weight is history_encoder.0.weight");
  std::set<std::string> init_names;
  for (const auto& t : g.initializer()) {
    Check(init_names.insert(t.name()).second,
          "unique initializer name " + t.name());
  }
  // Two Euler steps, each ending in a waypoints_<step> Add.
  Check(CountOp(g, "Add", "waypoints_") == 2, "two Euler steps");
  Check(CountOp(g, "Softmax") == 4, "2 layers x 2 steps attention");
  Check(CountOp(g, "Cast", "nav_onehot.validf") == 1, "one-hot mask cast");

  // Constants are deduplicated by value: the layers' 1.0 shares the
  // (default noise_init_std) noise_scale constant.
  int ones = 0;
  for (const auto& t : g.initializer()) {
    if (t.data_type() == onnx::TensorProto::FLOAT && t.dims_size() == 0 &&
        onnxsim::DecodeLE<float>(t.raw_data()) == std::vector<float>{1.0f}) {
      ++ones;
      Check(t.name().rfind("noise_scale.", 0) == 0, "1.0 named noise_scale");
    }
  }
  Check(ones == 1, "the 1.0 constant is shared");

  // The time-embedding constant of step 0 is sin(0)=0 then cos(0)=1.
  for (const auto& t : g.initializer()) {
    if (t.name().rfind("time_embed_0.", 0) == 0) {
      std::vector<float> v = onnxsim::DecodeLE<float>(t.raw_data());
      Check(v.size() == 4 && v[0] == 0.0f && v[1] == 0.0f && v[2] == 1.0f &&
                v[3] == 1.0f,
            "time embedding of t=0");
    }
  }
}

void TestNumStepsAndDtypes() {
  std::vector<std::string> declared;
  onnx::ModelProto m = onnxsim::ReconstructQwenDrivePlanningExpert(
      kConfig,
      Manifest({{"out_proj.bias", onnx::TensorProto::FLOAT16}},
               {"time_mlp.0.weight"}),
      1, 3, &declared);
  const auto& g = m.graph();
  Check(CountOp(g, "Add", "waypoints_") == 3, "num_steps overrides config");
  Check(CountOp(g, "Cast", "out_proj.bias.f32") == 1,
        "non-FLOAT weight cast once");
  bool prefixed = false;
  for (const auto& n : declared) {
    prefixed = prefixed || n == "planning_expert.time_mlp.0.weight";
  }
  Check(prefixed, "planning_expert. prefix fallback");
}

void TestErrors() {
  CheckThrows(
      [] {
        onnxsim::ReconstructQwenDrivePlanningExpert(
            R"({"model_type": "llama"})", Manifest(), 1);
      },
      "model_type='llama', expected 'qwen_drive_planning_expert'",
      "wrong model_type", true);
  CheckThrows(
      [] {
        onnxsim::ReconstructQwenDrivePlanningExpert(
            kConfig, Manifest({}, {}, {"nav_mlp.2.bias"}), 1);
      },
      "missing required tensor 'nav_mlp.2.bias' (also tried "
      "'planning_expert.nav_mlp.2.bias')",
      "missing tensor", true);
  CheckThrows(
      [] {
        onnxsim::ReconstructQwenDrivePlanningExpert(
            kConfig,
            Manifest({{"ego_mlp.0.bias", onnx::TensorProto::UNDEFINED}}), 1);
      },
      "has safetensors dtype 'F8_E4M3'", "undecodable tensor", true);
  CheckThrows(
      [] {
        onnxsim::ReconstructQwenDrivePlanningExpert(kConfig, Manifest(), 1, 0);
      },
      "ZeroDivisionError: ", "num_steps=0", false);
  CheckThrows(
      [] {
        onnxsim::ReconstructQwenDrivePlanningExpert(
            R"({"model_type": "qwen_drive_planning_expert", "layers_per_kv": 0})",
            Manifest(), 1);
      },
      "ZeroDivisionError: ", "layers_per_kv=0", false);
}

void TestRegistry() {
  onnxsim::ListPassNames();
  if (onnxsim::FindPass("reconstruct_qwen_drive_planning_expert") == nullptr) {
    onnxsim::RegisterQwenDrivePlanningPasses();
  }
  const onnxsim::PassInfo* p =
      onnxsim::FindPass("reconstruct_qwen_drive_planning_expert");
  Check(p != nullptr, "pass registered");
  if (p == nullptr) return;
  Check(p->model_inputs.size() == 1 && p->model_inputs[0] == "weights",
        "model inputs");

  onnxsim::json::Value opts = onnxsim::json::Value::Object({});
  opts.MutableObject()["config"] = onnxsim::json::Value::String(kConfig);
  opts.MutableObject()["num_samples"] = onnxsim::json::Value::Int(2);
  opts.MutableObject()["num_steps"] = onnxsim::json::Value::Int(1);
  onnxsim::PassResult r = onnxsim::RunPass(
      "reconstruct_qwen_drive_planning_expert", {Manifest()}, opts.Dump());
  Check(r.model.has_value(), "pass returns a model");
  if (r.model.has_value()) {
    Check(CountOp(r.model->graph(), "Add", "waypoints_") == 1,
          "num_steps option");
  }
  const auto& w = r.info.AsObject().at("weights").AsArray();
  Check(w.size() == WeightNames(2).size(), "info.weights lists all weights");

  std::vector<std::string> declared;
  onnx::ModelProto direct = onnxsim::ReconstructQwenDrivePlanningExpert(
      kConfig, Manifest(), 2, 1, &declared);
  Check(r.model.has_value() &&
            r.model->SerializeAsString() == direct.SerializeAsString(),
        "registry output equals direct call");
}

}  // namespace

int main() {
  TestStructure();
  TestNumStepsAndDtypes();
  TestErrors();
  TestRegistry();
  if (g_failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("ported_qwen_drive_planning_test: OK\n");
  return 0;
}
