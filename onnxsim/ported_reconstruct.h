// SPDX-License-Identifier: Apache-2.0
//
// C++ ports of the graph builders of two formerly Python-only modules that
// reconstruct a runnable ONNX model from a HuggingFace checkpoint's declared
// architecture, so they are reachable from every binding through the pass
// registry (pass_registry.h). Each builder is a faithful port of the named
// Python function -- same nodes in the same order, same value, initializer and
// constant names, same constants bit for bit -- and the Python module now
// delegates to it. tests/test_ported_reconstruct.py exercises them through
// the registry.
//
//   ReconstructHfLlamaFamily        <- onnxsim/hf_reconstruct.py
//                                      _reconstruct_llama_family_hf
//   ReconstructQwen35LanguageModel  <- onnxsim/qwen3_5_reconstruct.py
//                                      reconstruct_qwen3_5_language_model
//   ReconstructQwen35VisionEncoder  <- onnxsim/qwen3_5_reconstruct.py
//                                      reconstruct_qwen3_5_vision_encoder
//
// Inputs. The architecture's hyperparameters come as the checkpoint's own
// config JSON text (config.json, or its text_config / vision_config); the
// checkpoint's tensors come as the initializers of a `weights` model (only its
// graph's initializer list is read). A weight is declared -- copied into the
// built graph, in first-use order -- when the architecture needs it; a FLOAT
// weight is used directly, any other dtype through a Cast-to-FLOAT node named
// "<weight>.f32.<n>". Reading safetensors files stays with the caller: the
// Python module passes data-less "manifest" initializers (name, dims, dtype)
// and hydrates the declared ones afterwards, reading only those bytes; a
// manifest initializer with data_type UNDEFINED and the safetensors dtype in
// its doc_string marks a tensor the reader cannot decode, and declaring it
// throws. `declared` (when non-null) receives the declared weight names in
// order.
//
// Errors the Python originals raise as UnsupportedArchitectureError are thrown
// as onnxsim::UnsupportedArchitectureError (a std::runtime_error) with the same
// message; malformed configs (missing keys, wrong JSON types) throw
// std::invalid_argument.

#pragma once

#include <onnx/onnx_pb.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace onnxsim {

class UnsupportedArchitectureError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Llama-family decoder (model_type "llama", "mistral", "qwen2", "qwen3"):
// RMSNorm, RoPE, grouped-query attention, SwiGLU FFN, plus Qwen3's per-head
// QK-RMSNorm. Inputs input_ids / position_ids int64[batch_size, seq_len],
// output float logits[batch_size, seq_len, vocab_size]; opset 17, IR 8.
onnx::ModelProto ReconstructHfLlamaFamily(
    const std::string& config_json, const onnx::ModelProto& weights,
    int64_t batch_size, int64_t seq_len,
    std::vector<std::string>* declared = nullptr);

// Qwen3.5 hybrid linear (Gated DeltaNet, unrolled sequential recurrence) /
// full-attention text decoder. Inputs inputs_embeds float[batch_size,
// seq_len, hidden_size] and position_ids int64[3, batch_size, seq_len]
// (M-RoPE T/H/W rows), output logits. Weight names are `key_prefix` + the
// module path, except `lm_head_prefix` itself.
onnx::ModelProto ReconstructQwen35LanguageModel(
    const std::string& text_config_json, const onnx::ModelProto& weights,
    int64_t batch_size, int64_t seq_len,
    const std::string& key_prefix = "model.language_model.",
    const std::string& lm_head_prefix = "lm_head.weight",
    std::vector<std::string>* declared = nullptr);

// Qwen3.5-VL vision tower for one image of `grid_thw` = {t, h, w} patches
// (t must be 1). Input pixel_values float[t*h*w, patch_dim], output
// image_embeds float[t*h*w / spatial_merge_size^2, out_hidden_size].
onnx::ModelProto ReconstructQwen35VisionEncoder(
    const std::string& vision_config_json, const onnx::ModelProto& weights,
    const std::vector<int64_t>& grid_thw = {1, 4, 4},
    const std::string& key_prefix = "model.visual.",
    std::vector<std::string>* declared = nullptr);

// Registers the builders above with the pass registry as
// "reconstruct_hf_llama_family", "reconstruct_qwen3_5_language_model" and
// "reconstruct_qwen3_5_vision_encoder".
void RegisterReconstructPasses();

}  // namespace onnxsim
