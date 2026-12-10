/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_gguf_reconstruct.cpp (the "gguf_reconstruct" pass) on
 * small GGUF files built in memory: the Llama-family and gpt-oss graphs'
 * structure, the hydrated weights, the computed constants, both ways of
 * handing over the GGUF (bytes in a container model / a path) and the
 * error cases. Byte parity with the Python original is checked in
 * tests/test_ported_gguf_reconstruct.py.
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_gguf_reconstruct.h"

#include <onnx/onnx_pb.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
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
                 const std::string& what) {
  try {
    fn();
  } catch (const std::exception& e) {
    Check(std::string(e.what()).find(needle) != std::string::npos,
          what + " (message \"" + e.what() + "\" lacks \"" + needle + "\")");
    return;
  }
  Check(false, what + " (no exception)");
}

// --- a minimal little-endian GGUF v3 writer --------------------------------

void PutU32(std::string& s, uint32_t v) {
  char b[4];
  onnxsim::StoreLE<uint32_t>(b, v);
  s.append(b, 4);
}
void PutU64(std::string& s, uint64_t v) {
  char b[8];
  onnxsim::StoreLE<uint64_t>(b, v);
  s.append(b, 8);
}
void PutF32(std::string& s, float v) {
  char b[4];
  onnxsim::StoreLE<float>(b, v);
  s.append(b, 4);
}
void PutStr(std::string& s, const std::string& v) {
  PutU64(s, v.size());
  s += v;
}

struct Tensor {
  std::string name;
  std::vector<uint64_t> shape;  // ONNX order
  std::vector<float> values;    // F32
};

class GgufWriter {
 public:
  void Str(const std::string& k, const std::string& v) {
    PutStr(kv_, k);
    PutU32(kv_, 8);
    PutStr(kv_, v);
    ++n_kv_;
  }
  void U32(const std::string& k, uint32_t v) {
    PutStr(kv_, k);
    PutU32(kv_, 4);
    PutU32(kv_, v);
    ++n_kv_;
  }
  void F32(const std::string& k, float v) {
    PutStr(kv_, k);
    PutU32(kv_, 6);
    PutF32(kv_, v);
    ++n_kv_;
  }
  // Deterministic F32 tensor: value i is (seed + i) * 0.01.
  void Add(const std::string& name, std::vector<uint64_t> shape, int seed) {
    uint64_t n = 1;
    for (uint64_t d : shape) n *= d;
    Tensor t{name, std::move(shape), {}};
    for (uint64_t i = 0; i < n; ++i) {
      t.values.push_back(static_cast<float>(seed + static_cast<int>(i)) *
                         0.01f);
    }
    tensors_.push_back(std::move(t));
  }
  const std::vector<Tensor>& tensors() const { return tensors_; }

  std::string Bytes() const {
    std::string out;
    PutU32(out, 0x46554747);
    PutU32(out, 3);
    PutU64(out, tensors_.size());
    PutU64(out, n_kv_);
    out += kv_;
    std::vector<std::string> blobs;
    uint64_t off = 0;
    std::vector<uint64_t> offs;
    for (const auto& t : tensors_) {
      PutStr(out, t.name);
      PutU32(out, static_cast<uint32_t>(t.shape.size()));
      for (auto it = t.shape.rbegin(); it != t.shape.rend(); ++it) {
        PutU64(out, *it);
      }
      PutU32(out, 0);  // GGML_TYPE_F32
      PutU64(out, off);
      std::string blob;
      for (float v : t.values) PutF32(blob, v);
      offs.push_back(off);
      off += (blob.size() + 31) / 32 * 32;
      blobs.push_back(std::move(blob));
    }
    out.resize((out.size() + 31) / 32 * 32, '\0');
    const size_t start = out.size();
    for (size_t i = 0; i < blobs.size(); ++i) {
      out.resize(start + offs[i], '\0');
      out += blobs[i];
    }
    return out;
  }

 private:
  std::string kv_;
  uint64_t n_kv_ = 0;
  std::vector<Tensor> tensors_;
};

// A one-layer Llama checkpoint: n_embd=8, 2 heads (head_dim 4), 1 KV head,
// n_ff=16, vocab=5, untied LM head.
GgufWriter TinyLlama() {
  GgufWriter w;
  w.Str("general.architecture", "llama");
  w.U32("llama.embedding_length", 8);
  w.U32("llama.block_count", 1);
  w.U32("llama.feed_forward_length", 16);
  w.U32("llama.attention.head_count", 2);
  w.U32("llama.attention.head_count_kv", 1);
  w.F32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
  w.F32("llama.rope.freq_base", 10000.0f);
  w.Add("token_embd.weight", {5, 8}, 1);
  w.Add("blk.0.attn_norm.weight", {8}, 2);
  w.Add("blk.0.attn_q.weight", {8, 8}, 3);
  w.Add("blk.0.attn_k.weight", {4, 8}, 4);
  w.Add("blk.0.attn_v.weight", {4, 8}, 5);
  w.Add("blk.0.attn_output.weight", {8, 8}, 6);
  w.Add("blk.0.ffn_norm.weight", {8}, 7);
  w.Add("blk.0.ffn_gate.weight", {16, 8}, 8);
  w.Add("blk.0.ffn_up.weight", {16, 8}, 9);
  w.Add("blk.0.ffn_down.weight", {8, 16}, 10);
  w.Add("output_norm.weight", {8}, 11);
  w.Add("output.weight", {5, 8}, 12);
  return w;
}

onnx::ModelProto Container(const std::string& bytes) {
  onnx::ModelProto m;
  auto* t = m.mutable_graph()->add_initializer();
  t->set_name("gguf");
  t->set_data_type(onnx::TensorProto::UINT8);
  t->add_dims(static_cast<int64_t>(bytes.size()));
  t->set_raw_data(bytes);
  return m;
}

onnxsim::PassResult Run(const onnx::ModelProto& container,
                        const std::string& options) {
  return onnxsim::RunPass("gguf_reconstruct", {&container}, options, nullptr,
                          nullptr);
}

const onnx::TensorProto* FindInit(const onnx::ModelProto& m,
                                  const std::string& name) {
  for (const auto& t : m.graph().initializer()) {
    if (t.name() == name) return &t;
  }
  return nullptr;
}

std::vector<float> Floats(const onnx::TensorProto& t) {
  return onnxsim::DecodeLE<float>(t.raw_data().data(), t.raw_data().size());
}

int CountOp(const onnx::ModelProto& m, const std::string& op) {
  int n = 0;
  for (const auto& node : m.graph().node()) n += node.op_type() == op;
  return n;
}

void TestLlama() {
  const GgufWriter w = TinyLlama();
  const auto r =
      Run(Container(w.Bytes()), R"({"batch_size": 2, "seq_len": 3})");
  Check(r.model.has_value(), "llama: model returned");
  const auto& m = *r.model;
  Check(m.ir_version() == 8, "llama: ir_version 8");
  Check(m.opset_import_size() == 2 && m.opset_import(0).domain().empty() &&
            m.opset_import(0).version() == 17 &&
            m.opset_import(1).domain() == "com.microsoft",
        "llama: opsets");
  Check(m.graph().name() == "gguf_llama", "llama: graph name");
  Check(m.graph().input_size() == 2 &&
            m.graph().input(0).name() == "input_ids" &&
            m.graph().input(1).name() == "position_ids",
        "llama: inputs");
  const auto& out = m.graph().output(0);
  const auto& shape = out.type().tensor_type().shape();
  Check(shape.dim_size() == 3 && shape.dim(0).dim_value() == 2 &&
            shape.dim(1).dim_value() == 3 && shape.dim(2).dim_value() == 5,
        "llama: logits [2, 3, 5]");
  Check(out.name().rfind("lm_head.matmul.", 0) == 0, "llama: output name");
  Check(m.graph().node(0).op_type() == "Gather" &&
            m.graph().node(0).output(0) == "embed.1",
        "llama: first node is embed.1");
  Check(CountOp(m, "Softmax") == 1 && CountOp(m, "Sigmoid") == 1 &&
            CountOp(m, "MoE") == 0,
        "llama: one attention + SwiGLU FFN");

  // Every GGUF tensor hydrated with its exact values, same order of
  // declaration (token_embd first).
  Check(m.graph().initializer(0).name() == "token_embd.weight",
        "llama: token_embd is the first initializer");
  for (const auto& t : w.tensors()) {
    const auto* init = FindInit(m, t.name);
    Check(init != nullptr && Floats(*init) == t.values,
          "llama: hydrated " + t.name);
  }
  // Constants: eps, the causal mask, inv_freq and 1/sqrt(head_dim).
  const onnx::TensorProto* eps = nullptr;
  for (const auto& t : m.graph().initializer()) {
    if (t.name().rfind("eps.", 0) == 0) eps = &t;
  }
  Check(eps != nullptr && eps->dims_size() == 0 &&
            Floats(*eps) == std::vector<float>{1e-5f},
        "llama: eps constant");
  const auto* inv = FindInit(m, "inv_freq.2");
  Check(inv != nullptr &&
            Floats(*inv) ==
                std::vector<float>{1.0f, static_cast<float>(1.0 / 100.0)},
        "llama: inv_freq constant");
  bool found_mask = false;
  for (const auto& t : m.graph().initializer()) {
    if (t.name().rfind("causal_mask.", 0) != 0) continue;
    found_mask = true;
    const auto v = Floats(t);
    Check(v.size() == 9 && v[0] == 0.0f && v[1] == -1e9f && v[3] == 0.0f &&
              v[5] == -1e9f && v[8] == 0.0f,
          "llama: causal mask values");
  }
  Check(found_mask, "llama: causal mask present");
  Check(r.info.AsObject("info").at("skipped").AsArray("skipped").empty(),
        "llama: nothing skipped");

  // Tied embeddings: no output.weight -> the LM head reuses token_embd.
  GgufWriter t2;
  t2.Str("general.architecture", "qwen2");
  t2.U32("qwen2.embedding_length", 8);
  t2.U32("qwen2.block_count", 0);
  t2.U32("qwen2.feed_forward_length", 16);
  t2.U32("qwen2.attention.head_count", 2);
  t2.Add("token_embd.weight", {5, 8}, 1);
  t2.Add("output_norm.weight", {8}, 2);
  const auto rt = Run(Container(t2.Bytes()), "");
  const auto& mt = *rt.model;
  const auto& last = mt.graph().node(mt.graph().node_size() - 2);
  Check(last.op_type() == "Transpose" && last.input(0) == "token_embd.weight",
        "tied: LM head transposes token_embd");
  Check(mt.graph().initializer_size() > 0 &&
            FindInit(mt, "output.weight") == nullptr,
        "tied: no output.weight");
}

void TestGptOss() {
  GgufWriter w;
  w.Str("general.architecture", "gpt-oss");
  w.U32("gpt-oss.embedding_length", 6);
  w.U32("gpt-oss.block_count", 2);
  w.U32("gpt-oss.expert_feed_forward_length", 4);
  w.U32("gpt-oss.attention.head_count", 4);
  w.U32("gpt-oss.attention.head_count_kv", 2);
  w.U32("gpt-oss.attention.key_length", 4);
  w.U32("gpt-oss.expert_count", 3);
  w.U32("gpt-oss.expert_used_count", 2);
  w.U32("gpt-oss.attention.sliding_window", 2);
  w.Str("gpt-oss.rope.scaling.type", "yarn");
  w.F32("gpt-oss.rope.scaling.factor", 32.0f);
  w.F32("gpt-oss.rope.freq_base", 150000.0f);
  w.Add("token_embd.weight", {7, 6}, 1);
  int seed = 2;
  for (int i = 0; i < 2; ++i) {
    const std::string p = "blk." + std::to_string(i);
    w.Add(p + ".attn_norm.weight", {6}, seed++);
    w.Add(p + ".attn_q.weight", {16, 6}, seed++);
    w.Add(p + ".attn_k.weight", {8, 6}, seed++);
    w.Add(p + ".attn_v.weight", {8, 6}, seed++);
    w.Add(p + ".attn_output.weight", {6, 16}, seed++);
    w.Add(p + ".attn_sinks.weight", {4}, seed++);
    w.Add(p + ".post_attention_norm.weight", {6}, seed++);
    w.Add(p + ".ffn_gate_inp.weight", {3, 6}, seed++);
    w.Add(p + ".ffn_gate_inp.bias", {3}, seed++);
    w.Add(p + ".ffn_gate_exps.weight", {3, 4, 6}, seed++);
    w.Add(p + ".ffn_up_exps.weight", {3, 4, 6}, seed++);
    w.Add(p + ".ffn_down_exps.weight", {3, 6, 4}, seed++);
    w.Add(p + ".ffn_gate_exps.bias", {3, 4}, seed++);
    w.Add(p + ".ffn_up_exps.bias", {3, 4}, seed++);
    w.Add(p + ".ffn_down_exps.bias", {3, 6}, seed++);
  }
  w.Add("output_norm.weight", {6}, seed++);
  w.Add("output.weight", {7, 6}, seed++);

  const auto r = Run(Container(w.Bytes()), R"({"seq_len": 4})");
  const auto& m = *r.model;
  Check(m.graph().name() == "gguf_gpt-oss", "gpt-oss: graph name");
  Check(CountOp(m, "MoE") == 2 && CountOp(m, "Softmax") == 0 &&
            CountOp(m, "ReduceMax") == 2,
        "gpt-oss: two MoE layers with sink softmax");
  for (const auto& node : m.graph().node()) {
    if (node.op_type() != "MoE") continue;
    Check(node.domain() == "com.microsoft" && node.input_size() == 6,
          "gpt-oss: MoE domain/inputs");
    std::vector<std::string> names;
    for (const auto& a : node.attribute()) names.push_back(a.name());
    Check(names ==
              std::vector<std::string>{
                  "activation_alpha", "activation_beta", "activation_type", "k",
                  "normalize_routing_weights", "swiglu_fusion", "swiglu_limit"},
          "gpt-oss: MoE attributes sorted by name");
    Check(node.attribute(0).f() == 1.702f, "gpt-oss: activation_alpha");
  }
  // Sliding (layer 0, window 2) vs full (layer 1) masks.
  int masks = 0;
  for (const auto& t : m.graph().initializer()) {
    if (t.name().find(".attn_mask.") == std::string::npos) continue;
    ++masks;
    const auto v = Floats(t);
    const bool sliding = t.name().rfind("blk.0.", 0) == 0;
    Check(v.size() == 16 && v[1] == -1e9f && v[4] == 0.0f &&
              v[8] == (sliding ? -1e9f : 0.0f),
          "gpt-oss: mask " + t.name());
  }
  Check(masks == 2, "gpt-oss: one mask per layer type");
  // YaRN magnitude scale: 0.1 * ln(32) + 1.
  bool found_mscale = false;
  for (const auto& t : m.graph().initializer()) {
    if (t.name().rfind("rope.mscale.", 0) != 0) continue;
    found_mscale = true;
    Check(Floats(t) == std::vector<float>{static_cast<float>(
                           0.1 * std::log(32.0) + 1.0)},
          "gpt-oss: mscale");
  }
  Check(found_mscale, "gpt-oss: mscale present");
  for (const auto& t : w.tensors()) {
    const auto* init = FindInit(m, t.name);
    Check(init != nullptr && Floats(*init) == t.values,
          "gpt-oss: hydrated " + t.name);
  }
}

void TestPathAndErrors() {
  const std::string bytes = TinyLlama().Bytes();
  const std::string path = "ported_gguf_reconstruct_test.tmp.gguf";
  {
    std::ofstream f(path, std::ios::binary);
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  }
  const onnx::ModelProto empty;
  const auto from_path = Run(empty, R"({"gguf_path": ")" + path + R"("})");
  const auto from_bytes = Run(Container(bytes), "");
  Check(from_path.model->SerializeAsString() ==
            from_bytes.model->SerializeAsString(),
        "path and bytes give the same model");
  CheckThrows(
      [&] { Run(Container(bytes), R"({"gguf_path": ")" + path + R"("})"); },
      "not both", "path and container together");
  std::remove(path.c_str());

  CheckThrows([&] { Run(empty, ""); }, "exactly one UINT8", "no GGUF given");
  CheckThrows([&] { Run(Container("not a gguf file"), ""); }, "bad magic",
              "garbage bytes");

  GgufWriter gpt2;
  gpt2.Str("general.architecture", "gpt2");
  CheckThrows([&] { Run(Container(gpt2.Bytes()), ""); },
              std::string(onnxsim::kUnsupportedArchitecturePrefix) +
                  "general.architecture='gpt2' has no graph template",
              "unsupported architecture");

  GgufWriter missing;
  missing.Str("general.architecture", "llama");
  missing.U32("llama.embedding_length", 8);
  missing.U32("llama.block_count", 0);
  missing.U32("llama.feed_forward_length", 16);
  missing.U32("llama.attention.head_count", 2);
  CheckThrows([&] { Run(Container(missing.Bytes()), ""); },
              "missing required tensor 'token_embd.weight'",
              "missing token_embd");

  GgufWriter nokey;
  nokey.Str("general.architecture", "mistral");
  CheckThrows([&] { Run(Container(nokey.Bytes()), ""); },
              "KeyError: 'mistral.embedding_length'", "missing key");

  GgufWriter shape;
  shape.Str("general.architecture", "llama");
  shape.U32("llama.embedding_length", 8);
  shape.U32("llama.block_count", 1);
  shape.U32("llama.feed_forward_length", 16);
  shape.U32("llama.attention.head_count", 2);
  shape.Add("token_embd.weight", {5, 8}, 1);
  shape.Add("blk.0.attn_norm.weight", {9}, 1);
  CheckThrows([&] { Run(Container(shape.Bytes()), ""); },
              "has shape [9], expected [8]", "shape mismatch");

  GgufWriter scale = TinyLlama();
  scale.U32("llama.expert_count", 2);
  scale.U32("llama.expert_used_count", 3);
  CheckThrows([&] { Run(Container(scale.Bytes()), ""); },
              "llama.expert_count=2 but llama.expert_used_count=3",
              "expert_used_count > expert_count");
}

}  // namespace

int main() {
  onnxsim::ListPassNames();
  if (onnxsim::FindPass("gguf_reconstruct") == nullptr) {
    onnxsim::RegisterGgufReconstructPasses();
  }
  try {
    TestLlama();
    TestGptOss();
    TestPathAndErrors();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: unexpected exception: %s\n", e.what());
    ++g_failures;
  }
  if (g_failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("ported_gguf_reconstruct_test: OK\n");
  return 0;
}
