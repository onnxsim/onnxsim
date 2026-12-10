/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_reconstruct.cpp: reconstruct_hf_llama_family,
 * reconstruct_qwen3_5_language_model and reconstruct_qwen3_5_vision_encoder,
 * directly and through the pass registry. Byte parity with the Python
 * originals and numerical checks against numpy references are in
 * tests/test_ported_reconstruct.py and tests/test_hf_reconstruct.py /
 * tests/test_qwen3_5_reconstruct.py.
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_reconstruct.h"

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

// A data-less manifest initializer, as the Python modules pass them.
void AddWeight(onnx::ModelProto* m, const std::string& name,
               int32_t data_type = onnx::TensorProto::FLOAT) {
  auto* t = m->mutable_graph()->add_initializer();
  t->set_name(name);
  t->add_dims(2);
  t->set_data_type(data_type);
}

std::map<std::string, int> OpCounts(const onnx::ModelProto& m) {
  std::map<std::string, int> c;
  for (const auto& n : m.graph().node()) ++c[n.op_type()];
  return c;
}

const onnx::NodeProto* ProducerOf(const onnx::ModelProto& m,
                                  const std::string& out) {
  for (const auto& n : m.graph().node()) {
    for (const auto& o : n.output()) {
      if (o == out) return &n;
    }
  }
  return nullptr;
}

const onnx::TensorProto* FindInit(const onnx::ModelProto& m,
                                  const std::string& name) {
  for (const auto& t : m.graph().initializer()) {
    if (t.name() == name) return &t;
  }
  return nullptr;
}

// Every node input is a graph input, an initializer or an earlier output.
bool Topological(const onnx::ModelProto& m) {
  std::set<std::string> known;
  for (const auto& i : m.graph().input()) known.insert(i.name());
  for (const auto& t : m.graph().initializer()) known.insert(t.name());
  for (const auto& n : m.graph().node()) {
    for (const auto& i : n.input()) {
      if (!known.count(i)) return false;
    }
    for (const auto& o : n.output()) known.insert(o);
  }
  return known.count(m.graph().output(0).name()) > 0;
}

onnx::ModelProto HfWeights(int layers, bool qk_norm, bool lm_head,
                           bool biases) {
  onnx::ModelProto w;
  AddWeight(&w, "model.embed_tokens.weight");
  AddWeight(&w, "model.norm.weight");
  if (lm_head) AddWeight(&w, "lm_head.weight");
  for (int i = 0; i < layers; ++i) {
    const std::string p = "model.layers." + std::to_string(i);
    for (const char* n :
         {".input_layernorm.weight", ".post_attention_layernorm.weight",
          ".mlp.gate_proj.weight", ".mlp.up_proj.weight",
          ".mlp.down_proj.weight", ".self_attn.q_proj.weight",
          ".self_attn.k_proj.weight", ".self_attn.v_proj.weight",
          ".self_attn.o_proj.weight"}) {
      AddWeight(&w, p + n);
    }
    if (qk_norm) {
      AddWeight(&w, p + ".self_attn.q_norm.weight");
      AddWeight(&w, p + ".self_attn.k_norm.weight");
    }
    if (biases) AddWeight(&w, p + ".self_attn.q_proj.bias");
  }
  return w;
}

const char* kHfConfig =
    R"({"model_type": "qwen3", "hidden_size": 8, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 4,
        "vocab_size": 11, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0,
        "attention_bias": true})";

void TestHf() {
  onnx::ModelProto w = HfWeights(2, true, true, true);
  // An int8 weight gets a Cast to FLOAT; float ones are used directly.
  w.mutable_graph()->mutable_initializer(2)->set_data_type(
      onnx::TensorProto::INT8);  // lm_head.weight
  std::vector<std::string> declared;
  auto m = onnxsim::ReconstructHfLlamaFamily(kHfConfig, w, 2, 3, &declared);
  Check(Topological(m), "hf graph is topologically ordered and closed");
  Check(m.ir_version() == 8 && m.opset_import_size() == 1 &&
            m.opset_import(0).version() == 17 && m.opset_import(0).has_domain(),
        "hf model opset 17 / IR 8");
  Check(m.graph().name() == "hf_qwen3", "hf graph name");
  Check(m.graph().input_size() == 2 &&
            m.graph().input(0).name() == "input_ids" &&
            m.graph().input(1).name() == "position_ids",
        "hf graph inputs");
  const auto& out_shape = m.graph().output(0).type().tensor_type().shape();
  Check(out_shape.dim_size() == 3 && out_shape.dim(0).dim_value() == 2 &&
            out_shape.dim(1).dim_value() == 3 &&
            out_shape.dim(2).dim_value() == 11,
        "hf logits shape");
  // 2 layers x 9 + q/k norm x 2 + q bias x 1, plus embed / norm / lm_head.
  Check(declared.size() == 2 * 12 + 3, "hf declared weight count");
  Check(declared.front() == "model.embed_tokens.weight" &&
            declared.back() == "lm_head.weight",
        "hf declaration order");
  auto counts = OpCounts(m);
  Check(counts["Softmax"] == 2, "one Softmax per layer");
  // 4 RMSNorms per layer (attn, q, k, ffn) + the output norm.
  Check(counts["ReduceMean"] == 9, "RMSNorm count with QK-norm");
  Check(counts["Cast"] == 2, "position Cast + int8 lm_head Cast");
  const auto* lm = ProducerOf(m, m.graph().output(0).name());
  Check(lm != nullptr && lm->op_type() == "MatMul", "logits from MatMul");
  bool lm_cast = false;
  for (const auto& n : m.graph().node()) {
    if (n.op_type() == "Cast" && n.input(0) == "lm_head.weight") {
      lm_cast = n.output(0).rfind("lm_head.weight.f32.", 0) == 0;
    }
  }
  Check(lm_cast, "int8 lm_head goes through a Cast node");
  // Only layer 0's q_proj has a bias; k_proj has none.
  int bias_adds = 0;
  for (const auto& n : m.graph().node()) {
    if (n.op_type() == "Add" && n.input_size() == 2 &&
        n.input(1) == "model.layers.0.self_attn.q_proj.bias") {
      ++bias_adds;
    }
  }
  Check(bias_adds == 1, "optional bias used when present");
  // Constants are deduplicated: one inv_sqrt_d, one causal mask.
  int masks = 0;
  for (const auto& t : m.graph().initializer()) {
    if (t.name().rfind("causal_mask.", 0) == 0) {
      ++masks;
      auto v = onnxsim::DecodeLE<float>(t.raw_data());
      Check(v.size() == 9 && v[0] == 0.0f && v[1] == -1e9f && v[3] == 0.0f,
            "causal mask values");
    }
  }
  Check(masks == 1, "causal mask deduplicated");
  // The inverse frequencies: 1 / 1e6 ** (i / 4) for i = 0, 2.
  for (const auto& t : m.graph().initializer()) {
    if (t.name().rfind("inv_freq.", 0) == 0) {
      auto v = onnxsim::DecodeLE<float>(t.raw_data());
      Check(v.size() == 2 && v[0] == 1.0f && v[1] == 1e-3f, "inv_freq values");
    }
  }

  // Tied embeddings: lm_head reuses the token embedding.
  declared.clear();
  auto tied = onnxsim::ReconstructHfLlamaFamily(
      R"({"model_type": "llama", "hidden_size": 8, "num_hidden_layers": 1,
          "num_attention_heads": 2, "vocab_size": 5,
          "tie_word_embeddings": true})",
      HfWeights(1, false, true, false), 1, 1, &declared);
  Check(FindInit(tied, "lm_head.weight") == nullptr,
        "tied embeddings skip lm_head.weight");
  Check(OpCounts(tied)["ReduceMean"] == 3, "no QK-norm for llama");

  CheckThrows(
      [&] {
        onnxsim::ReconstructHfLlamaFamily(R"({"model_type": "gpt2"})", w, 1, 1);
      },
      "model_type='gpt2' has no graph template", "unsupported model_type",
      true);
  CheckThrows(
      [&] {
        onnxsim::ReconstructHfLlamaFamily(
            R"({"model_type": "llama", "hidden_size": 8,
                "num_hidden_layers": 1, "num_attention_heads": 2,
                "vocab_size": 5, "num_local_experts": 4})",
            w, 1, 1);
      },
      "num_local_experts=4", "MoE rejected", true);
  CheckThrows(
      [&] {
        onnxsim::ReconstructHfLlamaFamily(
            R"({"model_type": "llama", "hidden_size": 8,
                "num_hidden_layers": 1, "num_attention_heads": 2,
                "vocab_size": 5})",
            onnx::ModelProto(), 1, 1);
      },
      "missing required tensor 'model.embed_tokens.weight'", "missing tensor",
      true);
  CheckThrows(
      [&] {
        onnxsim::ReconstructHfLlamaFamily(
            R"({"model_type": "llama", "hidden_size": 9,
                "num_hidden_layers": 1, "num_attention_heads": 2,
                "vocab_size": 5})",
            w, 1, 1);
      },
      "not divisible", "indivisible head_dim", true);
  CheckThrows(
      [&] {
        onnxsim::ReconstructHfLlamaFamily(R"({"model_type": "llama"})", w, 1,
                                          1);
      },
      "hidden_size", "missing config key", false);
  // An undecodable manifest entry fails only once declared.
  onnx::ModelProto bad = HfWeights(1, false, false, false);
  auto* t = bad.mutable_graph()->mutable_initializer(0);
  t->set_data_type(onnx::TensorProto::UNDEFINED);
  t->set_doc_string("F8_E4M3");
  CheckThrows(
      [&] {
        onnxsim::ReconstructHfLlamaFamily(
            R"({"model_type": "llama", "hidden_size": 8,
                "num_hidden_layers": 1, "num_attention_heads": 2,
                "vocab_size": 5})",
            bad, 1, 1);
      },
      "safetensors dtype 'F8_E4M3'", "undecodable dtype", true);
}

const char* kTextConfig =
    R"({"hidden_size": 8, "num_hidden_layers": 2, "num_attention_heads": 2,
        "num_key_value_heads": 1, "head_dim": 8, "vocab_size": 7,
        "rope_parameters": {"rope_theta": 10000.0,
                            "partial_rotary_factor": 0.5,
                            "mrope_section": [1, 1, 0]},
        "linear_num_key_heads": 1, "linear_num_value_heads": 2,
        "linear_key_head_dim": 2, "linear_value_head_dim": 2,
        "linear_conv_kernel_dim": 3,
        "layer_types": ["linear_attention", "full_attention"]})";

onnx::ModelProto TextWeights(const std::string& prefix) {
  onnx::ModelProto w;
  for (const char* n : {"embed_tokens.weight", "norm.weight"}) {
    AddWeight(&w, prefix + n);
  }
  AddWeight(&w, "lm_head.weight");
  for (int i = 0; i < 2; ++i) {
    const std::string p = prefix + "layers." + std::to_string(i);
    for (const char* n :
         {".input_layernorm.weight", ".post_attention_layernorm.weight",
          ".mlp.gate_proj.weight", ".mlp.up_proj.weight",
          ".mlp.down_proj.weight"}) {
      AddWeight(&w, p + n);
    }
  }
  const std::string la = prefix + "layers.0.linear_attn.";
  for (const char* n : {"in_proj_qkv.weight", "in_proj_z.weight",
                        "in_proj_b.weight", "in_proj_a.weight", "conv1d.weight",
                        "A_log", "dt_bias", "norm.weight", "out_proj.weight"}) {
    AddWeight(&w, la + n);
  }
  const std::string sa = prefix + "layers.1.self_attn.";
  for (const char* n : {"q_proj.weight", "k_proj.weight", "v_proj.weight",
                        "q_norm.weight", "k_norm.weight", "o_proj.weight"}) {
    AddWeight(&w, sa + n);
  }
  return w;
}

void TestQwenText() {
  std::vector<std::string> declared;
  auto m = onnxsim::ReconstructQwen35LanguageModel(
      kTextConfig, TextWeights("p."), 1, 3, "p.", "lm_head.weight", &declared);
  Check(Topological(m), "text graph is topologically ordered and closed");
  Check(m.graph().name() == "qwen3_5_language_model", "text graph name");
  Check(m.graph().input(1).type().tensor_type().shape().dim(0).dim_value() == 3,
        "position_ids has 3 M-RoPE rows");
  auto counts = OpCounts(m);
  Check(counts["Conv"] == 1, "one causal depthwise conv");
  Check(counts["Tile"] == 2, "q/k repeat_interleave when n_rep > 1");
  // The recurrence is unrolled once per position.
  Check(counts["Exp"] == 1 + 3, "A_log exp + one decay per step");
  Check(counts["Softmax"] == 1, "one full-attention layer");
  Check(declared.back() == "lm_head.weight", "untied lm_head declared last");
  // The zero recurrent state is one shared constant.
  int states = 0;
  for (const auto& t : m.graph().initializer()) {
    if (t.name().find(".state0.") != std::string::npos) ++states;
  }
  Check(states == 1, "zero state constant");
  for (const auto& n : m.graph().node()) {
    if (n.op_type() == "Conv") {
      Check(n.attribute_size() == 3 && n.attribute(0).name() == "group" &&
                n.attribute(0).i() == 8 &&
                n.attribute(1).name() == "kernel_shape" &&
                n.attribute(2).name() == "pads" && n.attribute(2).ints(0) == 2,
            "Conv attributes sorted by name");
    }
  }

  CheckThrows(
      [&] {
        std::string cfg = kTextConfig;
        cfg.replace(cfg.find("\"full_attention\""), 16, "\"mamba\"");
        onnxsim::ReconstructQwen35LanguageModel(cfg, TextWeights("p."), 1, 2,
                                                "p.");
      },
      "unknown layer_types[1]='mamba'", "unknown layer type", true);
  CheckThrows(
      [&] {
        onnxsim::ReconstructQwen35LanguageModel(kTextConfig, TextWeights("q."),
                                                1, 2, "p.");
      },
      "missing required tensor 'p.layers.0.input_layernorm.weight'",
      "text missing tensor", true);
}

void TestQwenVision() {
  const char* cfg =
      R"({"hidden_size": 8, "depth": 1, "num_heads": 2, "patch_size": 2,
          "temporal_patch_size": 1, "in_channels": 3,
          "spatial_merge_size": 2, "out_hidden_size": 5,
          "num_position_embeddings": 16})";
  onnx::ModelProto w;
  for (const char* n :
       {"patch_embed.proj.weight", "patch_embed.proj.bias", "pos_embed.weight",
        "merger.norm.weight", "merger.norm.bias", "merger.linear_fc1.weight",
        "merger.linear_fc1.bias", "merger.linear_fc2.weight",
        "merger.linear_fc2.bias"}) {
    AddWeight(&w, std::string("v.") + n);
  }
  for (const char* n :
       {"norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias",
        "attn.qkv.weight", "attn.qkv.bias", "attn.proj.weight",
        "attn.proj.bias", "mlp.linear_fc1.weight", "mlp.linear_fc1.bias",
        "mlp.linear_fc2.weight", "mlp.linear_fc2.bias"}) {
    AddWeight(&w, std::string("v.blocks.0.") + n);
  }
  std::vector<std::string> declared;
  auto m = onnxsim::ReconstructQwen35VisionEncoder(cfg, w, {1, 4, 2}, "v.",
                                                   &declared);
  Check(Topological(m), "vision graph is topologically ordered and closed");
  Check(declared.size() == 21, "every vision weight declared once");
  const auto& in = m.graph().input(0).type().tensor_type().shape();
  Check(in.dim(0).dim_value() == 8 && in.dim(1).dim_value() == 12,
        "pixel_values shape");
  const auto& out = m.graph().output(0).type().tensor_type().shape();
  Check(out.dim(0).dim_value() == 2 && out.dim(1).dim_value() == 5,
        "image_embeds shape");
  auto counts = OpCounts(m);
  Check(counts["LayerNormalization"] == 3, "norm1 / norm2 / merger norm");
  Check(counts["Tanh"] == 1 && counts["Erf"] == 1, "tanh GELU + erf GELU");
  for (const auto& t : m.graph().initializer()) {
    if (t.name().rfind("pos_interp_idx.", 0) == 0) {
      auto idx = onnxsim::DecodeLE<int64_t>(t.raw_data());
      // Patch 0 is (row 0, col 0): taps rows {0, 1} x cols {0, 1} on a 4x4
      // grid; its weights are {1, 0, 0, 0}.
      Check(idx.size() == 32 && idx[0] == 0 && idx[1] == 1 && idx[2] == 4 &&
                idx[3] == 5,
            "interpolation indices");
    }
    if (t.name().rfind("pos_interp_weight.", 0) == 0) {
      auto wv = onnxsim::DecodeLE<float>(t.raw_data());
      Check(wv.size() == 32 && wv[0] == 1.0f && wv[1] == 0.0f,
            "interpolation weights");
    }
  }
  CheckThrows(
      [&] { onnxsim::ReconstructQwen35VisionEncoder(cfg, w, {2, 4, 4}, "v."); },
      "got t=2", "video rejected", true);
  CheckThrows(
      [&] { onnxsim::ReconstructQwen35VisionEncoder(cfg, w, {1, 3, 4}, "v."); },
      "must both be divisible by spatial_merge_size=2", "grid divisibility",
      true);
}

void TestRegistry() {
  onnxsim::ListPassNames();
  if (onnxsim::FindPass("reconstruct_hf_llama_family") == nullptr) {
    onnxsim::RegisterReconstructPasses();
  }
  for (const char* name :
       {"reconstruct_hf_llama_family", "reconstruct_qwen3_5_language_model",
        "reconstruct_qwen3_5_vision_encoder"}) {
    const auto* info = onnxsim::FindPass(name);
    Check(info != nullptr && info->model_inputs.size() == 1 &&
              info->model_inputs[0] == "weights",
          std::string(name) + " registered with a weights input");
  }
  const std::vector<onnx::ModelProto> models = {HfWeights(2, true, true, true)};
  onnxsim::json::Value opts = onnxsim::json::Value::Object();
  opts.MutableObject()["config"] = onnxsim::json::Value::String(kHfConfig);
  opts.MutableObject()["seq_len"] = onnxsim::json::Value::Int(3);
  auto r = onnxsim::RunPass("reconstruct_hf_llama_family", models, opts.Dump());
  std::vector<std::string> declared;
  auto direct =
      onnxsim::ReconstructHfLlamaFamily(kHfConfig, models[0], 1, 3, &declared);
  Check(r.model.has_value() &&
            r.model->SerializeAsString() == direct.SerializeAsString(),
        "registry result equals the direct call");
  const auto& names = r.info.AsObject().at("weights").AsArray();
  Check(names.size() == declared.size() && names[0].AsString() == declared[0],
        "info.weights lists the declared weights");
  CheckThrows(
      [&] {
        onnxsim::RunPass("reconstruct_hf_llama_family", models,
                         R"({"seq_len": 2})");
      },
      "config", "config option is required", false);
}

}  // namespace

int main() {
  const std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"hf llama family", TestHf},
      {"qwen3.5 text", TestQwenText},
      {"qwen3.5 vision", TestQwenVision},
      {"registry", TestRegistry},
  };
  for (const auto& t : tests) {
    try {
      t.second();
    } catch (const std::exception& e) {
      std::fprintf(stderr, "FAIL: %s threw: %s\n", t.first, e.what());
      ++g_failures;
    }
  }
  if (g_failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("ported_reconstruct_test: all passed\n");
  return 0;
}
