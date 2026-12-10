// SPDX-License-Identifier: Apache-2.0
//
// Registrations of onnxsim's built-in passes (see pass_registry.h). Each entry
// mirrors the matching Python binding in cpp2py_export.cc -- same name, same
// option names, same defaults -- so a pass behaves identically whether it is
// called from Python, C, Rust or JavaScript. When adding a C++ feature, add
// its registration here and every binding picks it up with no further code.

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "lora_entry.h"
#include "onnxsim.h"
#include "pass_registry.h"
#include "ported_analysis_checks.h"
#include "ported_calib_correction.h"
#include "ported_fp_error.h"
#include "ported_full_qdq.h"
#include "ported_fusion.h"
#include "ported_gguf_reconstruct.h"
#include "ported_graph_grad.h"
#include "ported_graph_misc.h"
#include "ported_interval.h"
#include "ported_numeric_analysis.h"
#include "ported_partition.h"
#include "ported_passes.h"
#include "ported_qdq_graph.h"
#include "ported_quark_calib.h"
#include "ported_quark_compat.h"
#include "ported_quark_equalization.h"
#include "ported_quark_fusions.h"
#include "ported_quark_graphs.h"
#include "ported_quark_misc.h"
#include "ported_quark_qdq.h"
#include "ported_quark_rotation.h"
#include "ported_quark_tools.h"
#include "ported_qwen_drive_perception.h"
#include "ported_qwen_drive_planning.h"
#include "ported_range_opt.h"
#include "ported_reconstruct.h"
#include "ported_shape_cost.h"
#include "ported_zonotope.h"

namespace onnxsim {

namespace {

json::Value NamesInfo(const std::vector<std::string>& names) {
  std::vector<json::Value> items;
  items.reserve(names.size());
  for (const auto& n : names) items.push_back(json::Value::String(n));
  return json::Value::Object({{"names", json::Value::Array(std::move(items))}});
}

#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
json::Value EmbeddingVocabInfo(const EmbeddingVocabPruningResult& result) {
  std::vector<json::Value> kept;
  kept.reserve(result.kept_token_ids.size());
  for (int64_t id : result.kept_token_ids) kept.push_back(json::Value::Int(id));
  return json::Value::Object(
      {{"matched", json::Value::Bool(result.matched)},
       {"kept_token_ids", json::Value::Array(std::move(kept))},
       {"lm_head_pruned", json::Value::Bool(result.lm_head_pruned)}});
}
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES

// Passes bound 1:1 from the C++ feature entry points.
void RegisterEntryPointPasses() {
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "cross_layer_equalize";
    p.category = "transform";
    p.description =
        "Data-free Cross-Layer Equalization preprocessing (not itself a quantiz"
        "ation scheme) -- see CrossLayerEqualize in onnxsim.h. Pure graph rewri"
        "te: no ModelExecutor or calibration data needed.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = CrossLayerEqualize(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_dynamic";
    p.category = "quantization";
    p.description =
        "Dynamically quantizes MatMul/Gemm weights to INT8 (per output channel,"
        " symmetric) and activations to uint8 at runtime via DynamicQuantizeLin"
        "ear -- see QuantizeDynamic in onnxsim.h. Pure graph rewrite: no ModelE"
        "xecutor or calibration data needed.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = QuantizeDynamic(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_dynamic_matmul_integer_to_float";
    p.category = "quantization";
    p.description =
        "Same rewrite as quantize_dynamic, but the dequantize step is a single "
        "ONNX Runtime \"com.microsoft\" contrib op (MatMulIntegerToFloat) "
        "instead"
        " of quantize_dynamic's separate MatMulInteger+Cast+Mul(+Add) node chai"
        "n -- see QuantizeDynamicMatMulIntegerToFloat in onnxsim.h. Pure graph "
        "rewrite: no ModelExecutor or calibration data needed.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = QuantizeDynamicMatMulIntegerToFloat(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_attention_dynamic";
    p.category = "quantization";
    p.description =
        "Dynamically quantizes an existing \"com.microsoft\" Attention node "
        "(see "
        "fuse_attention.h -- this does not fuse attention itself) into its quan"
        "tized counterpart, QAttention -- see QuantizeAttentionDynamic in onnxs"
        "im.h. Pure graph rewrite: no ModelExecutor or calibration data "
        "needed.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = QuantizeAttentionDynamic(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_ternary";
    p.category = "quantization";
    p.description =
        "Dynamically quantizes MatMul/Gemm nodes whose weight is structurally t"
        "ernary ({-s, 0, +s} per output column, e.g. BitNet b1.58) into the sam"
        "e DynamicQuantizeLinear/MatMulInteger shape as quantize_dynamic, but w"
        "ith a lossless ternary weight encoding instead of a rounded approximat"
        "ion -- see QuantizeTernary in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = QuantizeTernary(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_weight_only";
    p.category = "quantization";
    p.description =
        "Weight-only quantizes MatMul/Gemm/Conv weights to INT8 (per output cha"
        "nnel, symmetric) via a single DequantizeLinear -- activations are neve"
        "r touched, so no calibration data or ModelExecutor is needed. See Quan"
        "tizeWeightOnly in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = QuantizeWeightOnly(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_weight_only_int4";
    p.category = "quantization";
    p.description =
        "Block-wise INT4 weight-only quantizes MatMul/Gemm/Conv weights (one sy"
        "mmetric scale per 32-element block of the reduction dimension, per out"
        "put channel) via a single DequantizeLinear(block_size=32) -- activatio"
        "ns are never touched, so no calibration data or ModelExecutor is neede"
        "d. See QuantizeWeightOnlyInt4 in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = QuantizeWeightOnlyInt4(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_weight_only_matmul_nbits";
    p.category = "quantization";
    p.description =
        "Block-wise INT4 weight-only quantizes MatMul/Gemm weights into ONNX Ru"
        "ntime's own com.microsoft::MatMulNBits contrib op -- a vendor-specific"
        " (ORT-only) counterpart to quantize_weight_only_int4's portable standa"
        "rd- ONNX output. See QuantizeWeightOnlyMatMulNBits in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = QuantizeWeightOnlyMatMulNBits(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_weight_only_int16";
    p.category = "quantization";
    p.description =
        "INT16 weight-only quantizes MatMul/Gemm/Conv weights (one symmetric sc"
        "ale per output channel, INT16's finer step than INT8's) -- activations"
        " are never touched, so no calibration data or ModelExecutor is needed."
        " See QuantizeWeightOnlyInt16 in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = QuantizeWeightOnlyInt16(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_weight_only_int8_block";
    p.category = "quantization";
    p.description =
        "Block-wise INT8 weight-only quantizes MatMul/Gemm/Conv weights (one sy"
        "mmetric scale per 32-element block of the flattened reduction dimensio"
        "n, per output channel) via a single DequantizeLinear(axis=..., block_s"
        "ize=32) -- activations are never touched, so no calibration data or Mo"
        "delExecutor is needed. See QuantizeWeightOnlyInt8Block in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = QuantizeWeightOnlyInt8Block(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_weight_only_mxfp4";
    p.category = "quantization";
    p.description =
        "OCP Microscaling MXFP4 weight-only quantizes every MatMul/vanilla-Gemm"
        " whose weight is a constant float32 tensor whose reduction dimension i"
        "s divisible by 32, via a Gather-a-codebook-then-scale dequant chain (n"
        "o native ONNX MX tensor type). Activations are never touched, so no ca"
        "libration data is needed. See QuantizeWeightOnlyMXFP4 in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = QuantizeWeightOnlyMXFP4(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_double_quantization";
    p.category = "quantization";
    p.description =
        "QLoRA-style double quantization: quantizes every already-present Dequa"
        "ntizeLinear node's own (large enough) constant scale tensor to UINT8 w"
        "ith a per-tensor meta-scale. See ApplyDoubleQuantization in "
        "onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyDoubleQuantization(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "prune_magnitude";
    p.category = "pruning";
    p.description =
        "Magnitude pruning (Han et al., 2015): zeros the least-magnitude entrie"
        "s of every MatMul/vanilla-Gemm/Conv/com.microsoft::Attention layer's c"
        "onstant weight, independently per output row/filter. Data-free. `n`/`m"
        "` are `None` (unstructured, ranked by `sparsity`) or both given togeth"
        "er (N:M semi-structured).";
    p.options = {
        Opt("sparsity", PassOptionType::kFloat, ""),
        Opt("n", PassOptionType::kInt, "null"),
        Opt("m", PassOptionType::kInt, "null"),
        Opt("global_sparsity", PassOptionType::kBool, "false"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      const double sparsity = a.GetFloat("sparsity");
      const std::optional<int64_t> n = a.GetOptionalInt("n");
      const std::optional<int64_t> m = a.GetOptionalInt("m");
      const bool global_sparsity = a.GetBool("global_sparsity");
      auto result = PruneMagnitude(model, sparsity, n, m, global_sparsity);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_structured_pruning";
    p.category = "pruning";
    p.description =
        "Structured (channel) pruning: removes whole output channels from MatMu"
        "l/vanilla-Gemm and Conv layers -- real structural pruning, not just va"
        "lue-only zeroing. See ApplyStructuredPruning in structured_pruning_ent"
        "ry.h.";
    p.options = {
        Opt("sparsity", PassOptionType::kFloat, ""),
        Opt("importance_norm", PassOptionType::kString, "\"l2\""),
        Opt("global_sparsity", PassOptionType::kBool, "false"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      const double sparsity = a.GetFloat("sparsity");
      const std::string importance_norm = a.GetString("importance_norm");
      const bool global_sparsity = a.GetBool("global_sparsity");
      auto result = ApplyStructuredPruning(model, sparsity, importance_norm,
                                           global_sparsity);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_structured_wanda_pruning";
    p.category = "pruning";
    p.description =
        "The calibration-driven (Wanda-style) upgrade of apply_structured_pruni"
        "ng above -- same executor-as-first-argument shape as `simplify`'s own "
        "binding, since this is the first calibration-driven (not purely data-f"
        "ree) structured-pruning entry point: the executor is what actually run"
        "s `model_bytes` over `calibration_data` to capture per-channel activat"
        "ion norms....";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("sparsity", PassOptionType::kFloat, ""),
        Opt("epsilon", PassOptionType::kFloat, "1e-8"),
        Opt("importance_norm", PassOptionType::kString, "\"l2\""),
        Opt("global_sparsity", PassOptionType::kBool, "false"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const double sparsity = a.GetFloat("sparsity");
      const double epsilon = a.GetFloat("epsilon");
      const std::string importance_norm = a.GetString("importance_norm");
      const bool global_sparsity = a.GetBool("global_sparsity");
      auto result = ApplyStructuredWandaPruning(
          model, *executor, calibration_data, sparsity, epsilon,
          importance_norm, global_sparsity);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_attention_head_pruning";
    p.category = "pruning";
    p.description =
        "Attention-head pruning: removes whole attention heads (or, for grouped"
        "-query attention, whole KV groups) from every matched fused self-atten"
        "tion block. See ApplyAttentionHeadPruning in onnxsim.h.";
    p.options = {
        Opt("sparsity", PassOptionType::kFloat, ""),
        Opt("importance_norm", PassOptionType::kString, "\"l2\""),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      const double sparsity = a.GetFloat("sparsity");
      const std::string importance_norm = a.GetString("importance_norm");
      auto result = ApplyAttentionHeadPruning(model, sparsity, importance_norm);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_attention_head_wanda_pruning";
    p.category = "pruning";
    p.description =
        "The calibration-driven (Wanda-style) upgrade of apply_attention_head_p"
        "runing above -- same executor-as-first-argument shape, and the same `c"
        "alibration_data` (List[Dict[str, onnx.TensorProto]]) crossing conventi"
        "on, as apply_structured_wanda_ pruning's own binding above (see that b"
        "inding's own comment for the full calibration-crossing design).";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("sparsity", PassOptionType::kFloat, ""),
        Opt("epsilon", PassOptionType::kFloat, "1e-8"),
        Opt("importance_norm", PassOptionType::kString, "\"l2\""),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const double sparsity = a.GetFloat("sparsity");
      const double epsilon = a.GetFloat("epsilon");
      const std::string importance_norm = a.GetString("importance_norm");
      auto result =
          ApplyAttentionHeadWandaPruning(model, *executor, calibration_data,
                                         sparsity, epsilon, importance_norm);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_sparsegpt_pruning";
    p.category = "pruning";
    p.description =
        "SparseGPT (Frantar & Alistarh, 2023) unstructured/N:M pruning: zeros t"
        "he least-important entries of every matched MatMul/vanilla-Gemm/ com.m"
        "icrosoft::Attention merged-QKV-weight/2-D Conv (ordinary/ depthwise/ge"
        "neral-grouped) layer's constant FLOAT32/FLOAT16/BFLOAT16 weight, using"
        " a sequential, Hessian-error-compensating algorithm (GPTQ's own Choles"
        "ky-factore...";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("sparsity", PassOptionType::kFloat, ""),
        Opt("n", PassOptionType::kInt, "null"),
        Opt("m", PassOptionType::kInt, "null"),
        Opt("percdamp", PassOptionType::kFloat, "0.01"),
        Opt("proc_block_size", PassOptionType::kInt, "128"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const double sparsity = a.GetFloat("sparsity");
      const std::optional<int64_t> n = a.GetOptionalInt("n");
      const std::optional<int64_t> m = a.GetOptionalInt("m");
      const double percdamp = a.GetFloat("percdamp");
      const int64_t proc_block_size = a.GetInt("proc_block_size");
      auto result =
          ApplySparseGptPruning(model, *executor, calibration_data, sparsity, n,
                                m, percdamp, proc_block_size);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_wanda_pruning";
    p.category = "pruning";
    p.description =
        "Wanda pruning (Sun et al., 2023): the calibration-driven upgrade of ma"
        "gnitude pruning's data-free baseline, zeroing the least-important entr"
        "ies of every matched layer's constant 2-D FLOAT32/FLOAT16/BFLOAT16 wei"
        "ght to an unstructured or N:M sparsity pattern using ``|W_ij| * ||X_j|"
        "|_2`` (weight magnitude times its reduction-dimension entry's calibrat"
        "ed activat...";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("sparsity", PassOptionType::kFloat, ""),
        Opt("n", PassOptionType::kInt, "null"),
        Opt("m", PassOptionType::kInt, "null"),
        Opt("epsilon", PassOptionType::kFloat, "1e-8"),
        Opt("global_sparsity", PassOptionType::kBool, "false"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const double sparsity = a.GetFloat("sparsity");
      const std::optional<int64_t> n = a.GetOptionalInt("n");
      const std::optional<int64_t> m = a.GetOptionalInt("m");
      const double epsilon = a.GetFloat("epsilon");
      const bool global_sparsity = a.GetBool("global_sparsity");
      auto result = ApplyWandaPruning(model, *executor, calibration_data,
                                      sparsity, n, m, epsilon, global_sparsity);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_imatrix_quantization";
    p.category = "quantization";
    p.description =
        "llama.cpp's \"importance matrix\" (imatrix): weight-only-quantizes "
        "every"
        " matched MatMul/vanilla-Gemm node's constant 2-D FLOAT32 weight to INT"
        "4 (folded as a float32 quantize-dequantize round trip, no new graph no"
        "des), using real calibration activations to bias each weight block's s"
        "cale search toward minimizing importance-weighted squared error.";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("block_size", PassOptionType::kInt, "32"),
        Opt("num_scale_candidates", PassOptionType::kInt, "41"),
        Opt("scale_lo", PassOptionType::kFloat, "0.4"),
        Opt("scale_hi", PassOptionType::kFloat, "1.6"),
        Opt("skip_names", PassOptionType::kStringList, "[]"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const int64_t block_size = a.GetInt("block_size");
      const int64_t num_scale_candidates = a.GetInt("num_scale_candidates");
      const double scale_lo = a.GetFloat("scale_lo");
      const double scale_hi = a.GetFloat("scale_hi");
      const std::vector<std::string> skip_names = a.GetStringList("skip_names");
      const std::unordered_set<std::string> skip_names_set(skip_names.begin(),
                                                           skip_names.end());
      auto result = ApplyImatrixQuantization(
          model, *executor, calibration_data, block_size, num_scale_candidates,
          scale_lo, scale_hi, skip_names_set);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_outlier_suppression";
    p.category = "quantization";
    p.description =
        "Outlier Suppression Gamma Migration (Wei et al., 2022): folds the Smoo"
        "thQuant-style per-channel migration scale directly into every matched "
        "LayerNormalization's gamma/bias (adding zero runtime nodes), compensat"
        "ed by scaling every downstream MatMul/vanilla-Gemm consumer's weight r"
        "ows by the same scale -- a lossless pre-conditioning transform ahead o"
        "f a separa...";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("alpha", PassOptionType::kFloat, "0.5"),
        Opt("epsilon", PassOptionType::kFloat, "1e-5"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const double alpha = a.GetFloat("alpha");
      const double epsilon = a.GetFloat("epsilon");
      auto result = ApplyOutlierSuppression(model, *executor, calibration_data,
                                            alpha, epsilon);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_llm_int8";
    p.category = "quantization";
    p.description =
        "LLM.int8() (Dettmers et al., 2022): decomposes every matched MatMul/va"
        "nilla-Gemm node into a float32 outlier part plus a vector-wise INT8 pa"
        "rt computed via MatMulInteger (per-row activation scales at runtime, p"
        "er-output-channel weight scales offline, uint8 activation at zero-poin"
        "t 128).";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("outlier_threshold", PassOptionType::kFloat, "6.0"),
        Opt("epsilon", PassOptionType::kFloat, "1e-8"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const double outlier_threshold = a.GetFloat("outlier_threshold");
      const double epsilon = a.GetFloat("epsilon");
      auto result = ApplyLlmInt8(model, *executor, calibration_data,
                                 outlier_threshold, epsilon);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_spqr";
    p.category = "quantization";
    p.description =
        "SpQR (Dettmers et al., 2023): outlier-aware block-wise INT4 quantizati"
        "on -- per-element outliers (by Hessian-diagonal-weighted sensitivity) "
        "are excluded from their own block's scale and stored as an exact spars"
        "e correction. Same executor-as-first-argument, `calibration_data` cros"
        "sing convention as apply_llm_int8's own binding above.";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("block_size", PassOptionType::kInt, "16"),
        Opt("outlier_fraction", PassOptionType::kFloat, "0.01"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const int64_t block_size = a.GetInt("block_size");
      const double outlier_fraction = a.GetFloat("outlier_fraction");
      auto result = ApplySpqr(model, *executor, calibration_data, block_size,
                              outlier_fraction);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_weight_only_pb_llm";
    p.category = "quantization";
    p.description =
        "PB-LLM (Shang et al., 2024): a structured mixed-precision binarizer --"
        " per matched layer, the `salient_ratio` fraction of input channels wit"
        "h the highest Hessian-diagonal-weighted magnitude stay INT8, every oth"
        "er channel is binarized to ~1 bit/element.";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("salient_ratio", PassOptionType::kFloat, "0.15"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const double salient_ratio = a.GetFloat("salient_ratio");
      auto result =
          ApplyPbLlm(model, *executor, calibration_data, salient_ratio);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_weight_only_squeezellm";
    p.category = "quantization";
    p.description =
        "SqueezeLLM (Kim et al., 2023): sensitivity-weighted per-group codebook"
        " (a real GatherND-based graph rewrite, not folded to a single initiali"
        "zer) plus a dense-and-sparse outlier correction. Same executor-as-firs"
        "t-argument, `calibration_data` crossing convention as apply_llm_int8's"
        " own binding above.";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("block_size", PassOptionType::kInt, "32"),
        Opt("bits", PassOptionType::kInt, "4"),
        Opt("outlier_fraction", PassOptionType::kFloat, "0.0045"),
        Opt("num_kmeans_iterations", PassOptionType::kInt, "20"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const int64_t block_size = a.GetInt("block_size");
      const int64_t bits = a.GetInt("bits");
      const double outlier_fraction = a.GetFloat("outlier_fraction");
      const int64_t num_kmeans_iterations = a.GetInt("num_kmeans_iterations");
      auto result =
          ApplySqueezeLlm(model, *executor, calibration_data, block_size, bits,
                          outlier_fraction, num_kmeans_iterations);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_billm";
    p.category = "quantization";
    p.description =
        "BiLLM (Huang et al., 2024, ICML): a genuine ~1-bit-average weight bina"
        "rizer -- Hessian-guided salient-column selection, a two-level binary r"
        "esidual approximation for salient columns, plain flat binary for the r"
        "est, and OBC-style forward error compensation (reusing apply_gptq's ow"
        "n Cholesky-factored-inverse-Hessian mechanism).";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("block_size", PassOptionType::kInt, "128"),
        Opt("percdamp", PassOptionType::kFloat, "0.01"),
        Opt("max_salient_search", PassOptionType::kInt, "30"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const int64_t block_size = a.GetInt("block_size");
      const double percdamp = a.GetFloat("percdamp");
      const int64_t max_salient_search = a.GetInt("max_salient_search");
      auto result = ApplyBillm(model, *executor, calibration_data, block_size,
                               percdamp, max_salient_search);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_kv_cache";
    p.category = "quantization";
    p.description =
        "KV-cache quantization (KIVI/KVQuant): per-channel static INT8 for a ma"
        "tched Concat(past, new, axis=seq) stream's own Key-style values, per-t"
        "oken dynamic INT8 (data-free) for Value-style ones -- see onnxsim.kv_c"
        "ache_quantization's own docstring for the split criterion (present out"
        "put name contains \".value\", or listed explicitly in "
        "`value_output_name"
        "s`).";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("value_output_names", PassOptionType::kStringList, "[]"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const std::vector<std::string> value_output_names =
          a.GetStringList("value_output_names");
      auto result = ApplyKvCacheQuantization(model, *executor, calibration_data,
                                             value_output_names);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_owq";
    p.category = "quantization";
    p.description =
        "OWQ (Lee, Park, Kim, Kim and Sung, 2023, AAAI 2024): rescues the top `"
        "outlier_fraction` OBS-salient columns of an already- quantize_weight_o"
        "nly_int4-quantized layer back to exact float32 precision via an additi"
        "ve Gather/MatMul/Add correction, reusing apply_gptq's own Cholesky-fac"
        "tored-inverse-Hessian mechanism -- `quantized_model`'s own INT4 codes "
        "are never...";
    p.model_inputs = {"float_model", "quantized_model"};
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("outlier_fraction", PassOptionType::kFloat, "0.01"),
        Opt("percdamp", PassOptionType::kFloat, "0.01"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& float_model = a.model(0);
      const onnx::ModelProto& quantized_model = a.model(1);
      const CalibrationData& calibration_data = a.calibration();
      const double outlier_fraction = a.GetFloat("outlier_fraction");
      const double percdamp = a.GetFloat("percdamp");
      auto result = ApplyOwq(float_model, quantized_model, *executor,
                             calibration_data, outlier_fraction, percdamp);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_gear";
    p.category = "quantization";
    p.description =
        "GEAR (Kang et al., 2024): low-rank-plus-sparse residual compensation l"
        "ayered on top of onnxsim.kv_cache_quantization's own static per-channe"
        "l INT8 base quantization, applied only to a freshly-produced KV-cache "
        "token. Same executor-as-first-argument, `calibration_data` crossing co"
        "nvention as apply_llm_int8's own binding above.";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("rank", PassOptionType::kInt, "4"),
        Opt("outlier_fraction", PassOptionType::kFloat, "0.05"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const int64_t rank = a.GetInt("rank");
      const double outlier_fraction = a.GetFloat("outlier_fraction");
      auto result =
          ApplyGear(model, *executor, calibration_data, rank, outlier_fraction);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_rotatekv";
    p.category = "quantization";
    p.description =
        "RotateKV (Su et al., 2025): fits a per-stream orthogonal rotation from"
        " a matched KV-cache stream's own calibration-activation covariance and"
        " applies it to both the stream's fresh Key and its compensating Query,"
        " exact by construction for any orthogonal R.";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      auto result = ApplyRotateKv(model, *executor, calibration_data);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_gptq";
    p.category = "quantization";
    p.description =
        "GPTQ (Frantar et al., 2022): sequential, Hessian-compensated INT4 roun"
        "ding for every quantize_weight_only_int4-quantized MatMul/Gemm layer s"
        "hared (by node output name) between a float model and its quantized co"
        "unterpart, reusing that scheme's own per-block scales and changing onl"
        "y which integer each element rounds to.";
    p.model_inputs = {"float_model", "quantized_model"};
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("percdamp", PassOptionType::kFloat, "0.01"),
        Opt("proc_block_size", PassOptionType::kInt, "128"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& float_model = a.model(0);
      const onnx::ModelProto& quantized_model = a.model(1);
      const CalibrationData& calibration_data = a.calibration();
      const double percdamp = a.GetFloat("percdamp");
      const int64_t proc_block_size = a.GetInt("proc_block_size");
      auto result = ApplyGptq(float_model, quantized_model, *executor,
                              calibration_data, percdamp, proc_block_size);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_gptaq";
    p.category = "quantization";
    p.description =
        "GPTAQ (Li, Yin, Lee, Xiao, Panda, 2025): a small, closed-form asymmetr"
        "ic-calibration correction layered on top of apply_gptq's own binding a"
        "bove -- probes BOTH the float model AND the quantized model at each ca"
        "ndidate layer's own activation input, folding the gap between the two "
        "(the upstream quantization's own accumulated corruption) into GPTQ's o"
        "wn per-col...";
    p.model_inputs = {"float_model", "quantized_model"};
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("percdamp", PassOptionType::kFloat, "0.01"),
        Opt("proc_block_size", PassOptionType::kInt, "128"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& float_model = a.model(0);
      const onnx::ModelProto& quantized_model = a.model(1);
      const CalibrationData& calibration_data = a.calibration();
      const double percdamp = a.GetFloat("percdamp");
      const int64_t proc_block_size = a.GetInt("proc_block_size");
      auto result = ApplyGptaq(float_model, quantized_model, *executor,
                               calibration_data, percdamp, proc_block_size);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_quantease";
    p.category = "quantization";
    p.description =
        "QuantEase (Behdin, Acharya, Gupta, Song, Zhu and Keerthi, 2023): plain"
        " cyclic coordinate descent over the same per-row reconstruction object"
        "ive apply_gptq's own binding above minimizes via a single greedy Hessi"
        "an-compensated sweep -- repeatedly sweeps every column of every quanti"
        "ze_weight_only_int4-quantized MatMul/Gemm layer shared (by node output"
        " name) bet...";
    p.model_inputs = {"float_model", "quantized_model"};
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("num_epochs", PassOptionType::kInt, "4"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& float_model = a.model(0);
      const onnx::ModelProto& quantized_model = a.model(1);
      const CalibrationData& calibration_data = a.calibration();
      const int64_t num_epochs = a.GetInt("num_epochs");
      auto result = ApplyQuantease(float_model, quantized_model, *executor,
                                   calibration_data, num_epochs);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_lqer";
    p.category = "quantization";
    p.description =
        "LQER (Zhang et al., 2024): activation-weighted low-rank correction of "
        "an INT4-quantized MatMul/Gemm layer's own existing reconstruction erro"
        "r -- an activation-weighted generalization of apply_low_rank_compensat"
        "ion's own plain (unweighted) SVD. Same executor-as-first-argument, `ca"
        "libration_data` crossing convention as apply_gptq's own binding "
        "above.";
    p.model_inputs = {"float_model", "quantized_model"};
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("rank", PassOptionType::kInt, "8"),
        Opt("eps", PassOptionType::kFloat, "1e-6"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& float_model = a.model(0);
      const onnx::ModelProto& quantized_model = a.model(1);
      const CalibrationData& calibration_data = a.calibration();
      const int64_t rank = a.GetInt("rank");
      const double eps = a.GetFloat("eps");
      auto result = ApplyLqer(float_model, quantized_model, *executor,
                              calibration_data, rank, eps);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_norm_tweaking";
    p.category = "quantization";
    p.description =
        "Norm Tweaking (Li, Xu, Ni, Chen, Ye, Sun, 2023): recalibrates a LayerN"
        "ormalization node's own scale/bias in place so its output distribution"
        "'s per-channel mean/standard deviation matches the float model's own, "
        "correcting for the distribution shift a quantized upstream layer intro"
        "duces.";
    p.model_inputs = {"float_model", "quantized_model"};
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("eps", PassOptionType::kFloat, "1e-6"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& float_model = a.model(0);
      const onnx::ModelProto& quantized_model = a.model(1);
      const CalibrationData& calibration_data = a.calibration();
      const double eps = a.GetFloat("eps");
      auto result = ApplyNormTweaking(float_model, quantized_model, *executor,
                                      calibration_data, eps);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_dac";
    p.category = "quantization";
    p.description =
        "D2Quant's Deviation-Aware Correction (DAC) (Yan et al., 2026): folds a"
        " measured, quantization-induced per-channel mean-shift deviation direc"
        "tly into the following LayerNormalization's own bias. Same executor-as"
        "-first-argument, `calibration_data` crossing convention as apply_gptq'"
        "s own binding above.";
    p.model_inputs = {"float_model", "quantized_model"};
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("min_expected_error_reduction", PassOptionType::kFloat, "0.5"),
        Opt("correction_threshold", PassOptionType::kFloat, "1e-12"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& float_model = a.model(0);
      const onnx::ModelProto& quantized_model = a.model(1);
      const CalibrationData& calibration_data = a.calibration();
      const double min_expected_error_reduction =
          a.GetFloat("min_expected_error_reduction");
      const double correction_threshold = a.GetFloat("correction_threshold");
      auto result =
          ApplyDac(float_model, quantized_model, *executor, calibration_data,
                   min_expected_error_reduction, correction_threshold);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_awq";
    p.category = "quantization";
    p.description =
        "AWQ (Lin et al., 2023): grid-searched per-channel weight rescaling for"
        " every quantize_weight_only_int4-quantized MatMul/Gemm layer shared (b"
        "y node output name) between a float model and its quantized counterpar"
        "t, re-quantizing from scratch at each grid point and keeping the expon"
        "ent with the lowest reconstruction error.";
    p.model_inputs = {"float_model", "quantized_model"};
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("num_alpha_steps", PassOptionType::kInt, "20"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& float_model = a.model(0);
      const onnx::ModelProto& quantized_model = a.model(1);
      const CalibrationData& calibration_data = a.calibration();
      const int64_t num_alpha_steps = a.GetInt("num_alpha_steps");
      auto result = ApplyAwq(float_model, quantized_model, *executor,
                             calibration_data, num_alpha_steps);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_adaround";
    p.category = "quantization";
    p.description =
        "AdaRound (Nagel et al., 2020): Nagel et al.'s rectified-sigmoid relaxa"
        "tion of each weight element's floor/ceil rounding decision, optimized "
        "by a hand-rolled Adam loop to minimize a layer's own reconstruction er"
        "ror against real calibration activations.";
    p.model_inputs = {"float_model", "quantized_model"};
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("num_iterations", PassOptionType::kInt, "300"),
        Opt("learning_rate", PassOptionType::kFloat, "0.1"),
        Opt("reg_param", PassOptionType::kFloat, "0.01"),
        Opt("warm_start", PassOptionType::kFloat, "0.2"),
        Opt("beta_start", PassOptionType::kFloat, "20.0"),
        Opt("beta_end", PassOptionType::kFloat, "2.0"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& float_model = a.model(0);
      const onnx::ModelProto& quantized_model = a.model(1);
      const CalibrationData& calibration_data = a.calibration();
      const int64_t num_iterations = a.GetInt("num_iterations");
      const double learning_rate = a.GetFloat("learning_rate");
      const double reg_param = a.GetFloat("reg_param");
      const double warm_start = a.GetFloat("warm_start");
      const double beta_start = a.GetFloat("beta_start");
      const double beta_end = a.GetFloat("beta_end");
      auto result =
          ApplyAdaround(float_model, quantized_model, *executor,
                        calibration_data, num_iterations, learning_rate,
                        reg_param, warm_start, beta_start, beta_end);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_adaquant";
    p.category = "quantization";
    p.description =
        "AdaQuant (Hubara, Nahshan, Hanani, Banner, Soudry, 2020/2021): a per-l"
        "ayer joint Adam optimization over the same rectified-sigmoid weight-ro"
        "unding relaxation apply_adaround's own binding above uses, PLUS the ac"
        "tivation's own (scale, zero_point) for onnxsim.quantize_static's W8A8 "
        "QDQ scheme (not quantize_weight_only_int4's blocked-INT4 one).";
    p.model_inputs = {"float_model", "quantized_model"};
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("num_iterations", PassOptionType::kInt, "300"),
        Opt("weight_learning_rate", PassOptionType::kFloat, "0.1"),
        Opt("activation_learning_rate", PassOptionType::kFloat, "0.01"),
        Opt("reg_param", PassOptionType::kFloat, "0.01"),
        Opt("warm_start", PassOptionType::kFloat, "0.2"),
        Opt("beta_start", PassOptionType::kFloat, "20.0"),
        Opt("beta_end", PassOptionType::kFloat, "2.0"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& float_model = a.model(0);
      const onnx::ModelProto& quantized_model = a.model(1);
      const CalibrationData& calibration_data = a.calibration();
      const int64_t num_iterations = a.GetInt("num_iterations");
      const double weight_learning_rate = a.GetFloat("weight_learning_rate");
      const double activation_learning_rate =
          a.GetFloat("activation_learning_rate");
      const double reg_param = a.GetFloat("reg_param");
      const double warm_start = a.GetFloat("warm_start");
      const double beta_start = a.GetFloat("beta_start");
      const double beta_end = a.GetFloat("beta_end");
      auto result = ApplyAdaquant(
          float_model, quantized_model, *executor, calibration_data,
          num_iterations, weight_learning_rate, activation_learning_rate,
          reg_param, warm_start, beta_start, beta_end);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_omniquant";
    p.category = "quantization";
    p.description =
        "OmniQuant (Shao et al., 2023): grid-searched Learnable Weight Clipping"
        " plus a closed-form-shift/grid-searched-scale Learnable Equivalent Tra"
        "nsformation, applied to every quantize_weight_only_int4-quantized MatM"
        "ul/Gemm layer shared (by node output name) between a float model and i"
        "ts quantized counterpart.";
    p.model_inputs = {"float_model", "quantized_model"};
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("num_clip_steps", PassOptionType::kInt, "20"),
        Opt("num_alpha_steps", PassOptionType::kInt, "20"),
        Opt("min_clip_ratio", PassOptionType::kFloat, "0.5"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& float_model = a.model(0);
      const onnx::ModelProto& quantized_model = a.model(1);
      const CalibrationData& calibration_data = a.calibration();
      const int64_t num_clip_steps = a.GetInt("num_clip_steps");
      const int64_t num_alpha_steps = a.GetInt("num_alpha_steps");
      const double min_clip_ratio = a.GetFloat("min_clip_ratio");
      auto result = ApplyOmniquant(float_model, quantized_model, *executor,
                                   calibration_data, num_clip_steps,
                                   num_alpha_steps, min_clip_ratio);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_affinequant";
    p.category = "quantization";
    p.description =
        "AffineQuant (Ma et al., 2024, ICLR): OmniQuant's own LWC plus a block-"
        "diagonal Learnable Equivalent Transformation (a per-block orthogonal r"
        "otation on top of OmniQuant's own diagonal scale/shift). Same shape as"
        " apply_omniquant's own binding above, plus `affine_block_size`.";
    p.model_inputs = {"float_model", "quantized_model"};
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("num_clip_steps", PassOptionType::kInt, "20"),
        Opt("num_alpha_steps", PassOptionType::kInt, "20"),
        Opt("min_clip_ratio", PassOptionType::kFloat, "0.5"),
        Opt("affine_block_size", PassOptionType::kInt, "8"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& float_model = a.model(0);
      const onnx::ModelProto& quantized_model = a.model(1);
      const CalibrationData& calibration_data = a.calibration();
      const int64_t num_clip_steps = a.GetInt("num_clip_steps");
      const int64_t num_alpha_steps = a.GetInt("num_alpha_steps");
      const double min_clip_ratio = a.GetFloat("min_clip_ratio");
      const int64_t affine_block_size = a.GetInt("affine_block_size");
      auto result = ApplyAffinequant(
          float_model, quantized_model, *executor, calibration_data,
          num_clip_steps, num_alpha_steps, min_clip_ratio, affine_block_size);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_brecq";
    p.category = "quantization";
    p.description =
        "BRECQ (Li et al., 2021, ICLR): jointly optimizes every quantize_weight"
        "_only_int4-quantized MatMul/Gemm layer inside a caller-delimited block"
        " against the block's own final output reconstruction error, Fisher-dia"
        "gonal weighted -- extends apply_adaround's own rectified-sigmoid relax"
        "ation and Adam loop to a jointly optimized block of layers.";
    p.model_inputs = {"float_model", "quantized_model"};
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("blocks", PassOptionType::kStringPairList, ""),
        Opt("num_iterations", PassOptionType::kInt, "300"),
        Opt("learning_rate", PassOptionType::kFloat, "0.1"),
        Opt("reg_param", PassOptionType::kFloat, "0.01"),
        Opt("warm_start", PassOptionType::kFloat, "0.2"),
        Opt("beta_start", PassOptionType::kFloat, "20.0"),
        Opt("beta_end", PassOptionType::kFloat, "2.0"),
        Opt("fisher_eps", PassOptionType::kFloat, "1e-3"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& float_model = a.model(0);
      const onnx::ModelProto& quantized_model = a.model(1);
      const std::vector<std::pair<std::string, std::string>> blocks =
          a.GetStringPairList("blocks");
      const CalibrationData& calibration_data = a.calibration();
      const int64_t num_iterations = a.GetInt("num_iterations");
      const double learning_rate = a.GetFloat("learning_rate");
      const double reg_param = a.GetFloat("reg_param");
      const double warm_start = a.GetFloat("warm_start");
      const double beta_start = a.GetFloat("beta_start");
      const double beta_end = a.GetFloat("beta_end");
      const double fisher_eps = a.GetFloat("fisher_eps");
      auto result =
          ApplyBrecq(float_model, quantized_model, *executor, blocks,
                     calibration_data, num_iterations, learning_rate, reg_param,
                     warm_start, beta_start, beta_end, fisher_eps);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_mixed_precision_quantization";
    p.category = "quantization";
    p.description =
        "Sensitivity-based mixed-precision weight quantization: quantizes every"
        " matched MatMul/vanilla-Gemm layer to block-wise INT8 or INT4, chosen "
        "per layer from a calibration-driven Hessian-diagonal (or full-Hessian)"
        " sensitivity score, budgeted so the top `high_bits_fraction` most-sens"
        "itive layers get INT8.";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("high_bits_fraction", PassOptionType::kFloat, "0.2"),
        Opt("block_size", PassOptionType::kInt, "32"),
        Opt("sensitivity_metric", PassOptionType::kString, "\"hessian_diag\""),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const double high_bits_fraction = a.GetFloat("high_bits_fraction");
      const int64_t block_size = a.GetInt("block_size");
      const std::string sensitivity_metric = a.GetString("sensitivity_metric");
      auto result = ApplyMixedPrecisionQuantization(
          model, *executor, calibration_data, high_bits_fraction, block_size,
          sensitivity_metric);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_smooth_attention";
    p.category = "quantization";
    p.description =
        "QoQ's SmoothAttention: migrates Key's per-channel quantization difficu"
        "lty into Query (which stays float) for every decomposed attention subg"
        "raph (MatMul(Q,Kt) -> [Mul/Div] -> [Add] -> Softmax -> MatMul(_,V)) --"
        " a provably-lossless calibrated scale migration, no quantization happe"
        "ns here at all.";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("epsilon", PassOptionType::kFloat, "1e-5"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const double epsilon = a.GetFloat("epsilon");
      auto result =
          ApplySmoothAttention(model, *executor, calibration_data, epsilon);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_ptq4vit_quantization";
    p.category = "quantization";
    p.description =
        "PTQ4ViT's twin uniform quantization: splits a matched Softmax/GELU out"
        "put's value range at a calibration-searched threshold into two indepen"
        "dently-quantized sub-ranges, doubling usable resolution where the real"
        " distribution concentrates its mass. Same executor-as-first- argument,"
        " `calibration_data` crossing convention as apply_llm_int8's own bindin"
        "g above.";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("n_levels", PassOptionType::kInt, "256"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const int64_t n_levels = a.GetInt("n_levels");
      auto result = ApplyPtq4Vit(model, *executor, calibration_data, n_levels);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_autoround";
    p.category = "quantization";
    p.description =
        "AutoRound (Cheng et al., 2023): jointly optimizes AdaRound's own recti"
        "fied-sigmoid rounding relaxation AND a second, per-(output channel, bl"
        "ock) clip-ratio parameter that lets the effective scale move during th"
        "e same Adam optimization -- closing the one gap between apply_adaround"
        "'s own binding above (fixed-scale, rounding-only) and AutoRound proper"
        ".";
    p.model_inputs = {"float_model", "quantized_model"};
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("num_iterations", PassOptionType::kInt, "300"),
        Opt("learning_rate", PassOptionType::kFloat, "0.1"),
        Opt("clip_learning_rate", PassOptionType::kFloat, "0.03"),
        Opt("reg_param", PassOptionType::kFloat, "0.01"),
        Opt("warm_start", PassOptionType::kFloat, "0.2"),
        Opt("beta_start", PassOptionType::kFloat, "20.0"),
        Opt("beta_end", PassOptionType::kFloat, "2.0"),
        Opt("clip_ratio_min", PassOptionType::kFloat, "0.5"),
        Opt("clip_ratio_max", PassOptionType::kFloat, "1.5"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& float_model = a.model(0);
      const onnx::ModelProto& quantized_model = a.model(1);
      const CalibrationData& calibration_data = a.calibration();
      const int64_t num_iterations = a.GetInt("num_iterations");
      const double learning_rate = a.GetFloat("learning_rate");
      const double clip_learning_rate = a.GetFloat("clip_learning_rate");
      const double reg_param = a.GetFloat("reg_param");
      const double warm_start = a.GetFloat("warm_start");
      const double beta_start = a.GetFloat("beta_start");
      const double beta_end = a.GetFloat("beta_end");
      const double clip_ratio_min = a.GetFloat("clip_ratio_min");
      const double clip_ratio_max = a.GetFloat("clip_ratio_max");
      auto result = ApplyAutoround(
          float_model, quantized_model, *executor, calibration_data,
          num_iterations, learning_rate, clip_learning_rate, reg_param,
          warm_start, beta_start, beta_end, clip_ratio_min, clip_ratio_max);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_flexround";
    p.category = "quantization";
    p.description =
        "FlexRound (Lee et al., 2023, ICML): \"learnable-division rounding\" "
        "-- t"
        "he fourth onnxsim-native PTQ technique alongside apply_adaround's own "
        "binding above, apply_gptq's, and apply_awq's, each pulling a different"
        " lever on the same target scheme.";
    p.model_inputs = {"float_model", "quantized_model"};
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("num_iterations", PassOptionType::kInt, "300"),
        Opt("learning_rate", PassOptionType::kFloat, "0.05"),
        Opt("log_clip", PassOptionType::kFloat, "4.0"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& float_model = a.model(0);
      const onnx::ModelProto& quantized_model = a.model(1);
      const CalibrationData& calibration_data = a.calibration();
      const int64_t num_iterations = a.GetInt("num_iterations");
      const double learning_rate = a.GetFloat("learning_rate");
      const double log_clip = a.GetFloat("log_clip");
      auto result = ApplyFlexround(float_model, quantized_model, *executor,
                                   calibration_data, num_iterations,
                                   learning_rate, log_clip);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_foem";
    p.category = "quantization";
    p.description =
        "FOEM (\"First-Order Error Matters\", 2025): extends apply_gptq's own "
        "bin"
        "ding above with an additional first-order-drift compensation term -- a"
        "longside GPTQ's own Hessian-compensated rounding error, also charges f"
        "orward a damped fraction of how far each column's own pre-quantization"
        " value has already drifted from the weight's true original column, due"
        " to every...";
    p.model_inputs = {"float_model", "quantized_model"};
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("percdamp", PassOptionType::kFloat, "0.01"),
        Opt("proc_block_size", PassOptionType::kInt, "128"),
        Opt("foem_beta", PassOptionType::kFloat, "0.005"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& float_model = a.model(0);
      const onnx::ModelProto& quantized_model = a.model(1);
      const CalibrationData& calibration_data = a.calibration();
      const double percdamp = a.GetFloat("percdamp");
      const int64_t proc_block_size = a.GetInt("proc_block_size");
      const double foem_beta = a.GetFloat("foem_beta");
      auto result =
          ApplyFoem(float_model, quantized_model, *executor, calibration_data,
                    percdamp, proc_block_size, foem_beta);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_slim_llm";
    p.category = "quantization";
    p.description =
        "SliM-LLM (Huang, Shao, Dong, Luo, Qiao et al., 2024): salience-driven "
        "mixed-precision quantization picking a bit-width per GROUP within a la"
        "yer's own weight (rather than per whole layer).";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("target_bits", PassOptionType::kFloat, "3.0"),
        Opt("low_bits", PassOptionType::kInt, "2"),
        Opt("high_bits", PassOptionType::kInt, "4"),
        Opt("group_size", PassOptionType::kInt, "32"),
        Opt("percdamp", PassOptionType::kFloat, "0.01"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const double target_bits = a.GetFloat("target_bits");
      const int64_t low_bits = a.GetInt("low_bits");
      const int64_t high_bits = a.GetInt("high_bits");
      const int64_t group_size = a.GetInt("group_size");
      const double percdamp = a.GetFloat("percdamp");
      auto result =
          ApplySlimLlm(model, *executor, calibration_data, target_bits,
                       low_bits, high_bits, group_size, percdamp);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_moequant";
    p.category = "quantization";
    p.description =
        "MoEQuant (Hu, Chen et al., 2025): Expert-Balanced Self-Sampling (EBSS)"
        " plus Affinity-Guided Quantization (AGQ) calibration methodology for c"
        "om.microsoft::MoE nodes' per-expert weights, reusing apply_gptq's own "
        "column-update machinery as-is via a precomputed, per-expert Hessian --"
        " NOT a new quantization algorithm (see this module's own docstring).";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("quant_block_size", PassOptionType::kInt, "32"),
        Opt("percdamp", PassOptionType::kFloat, "0.01"),
        Opt("proc_block_size", PassOptionType::kInt, "128"),
        Opt("ebss", PassOptionType::kBool, "true"),
        Opt("seed", PassOptionType::kUInt, "0"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const int64_t quant_block_size = a.GetInt("quant_block_size");
      const double percdamp = a.GetFloat("percdamp");
      const int64_t proc_block_size = a.GetInt("proc_block_size");
      const bool ebss = a.GetBool("ebss");
      const uint64_t seed = a.GetUInt("seed");
      auto result =
          ApplyMoequant(model, *executor, calibration_data, quant_block_size,
                        percdamp, proc_block_size, ebss, seed);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_qronos";
    p.category = "quantization";
    p.description =
        "Qronos: a sequential, whole-model generalization of apply_gptq that ad"
        "ditionally accounts for the error already baked into a layer's activat"
        "ions because upstream layers were quantized first, not just this layer"
        "'s own rounding -- processes layers in the float model's own node orde"
        "r, re-probing the progressively-corrected quantized model before each "
        "subsequent...";
    p.model_inputs = {"float_model", "quantized_model"};
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("percdamp", PassOptionType::kFloat, "0.01"),
        Opt("proc_block_size", PassOptionType::kInt, "128"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& float_model = a.model(0);
      const onnx::ModelProto& quantized_model = a.model(1);
      const CalibrationData& calibration_data = a.calibration();
      const double percdamp = a.GetFloat("percdamp");
      const int64_t proc_block_size = a.GetInt("proc_block_size");
      auto result = ApplyQronos(float_model, quantized_model, *executor,
                                calibration_data, percdamp, proc_block_size);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_tesseraq";
    p.category = "quantization";
    p.description =
        "TesseraQ: \"Progressive Adaptive Rounding\" (PAR) -- an "
        "AdaRound-style r"
        "ectified-sigmoid rounding relaxation, optimized by a hand-rolled Adam "
        "loop jointly with each weight block's own dequantization scale (in log"
        "-space), with a coarse-to-fine element-by-element hardening schedule a"
        "cross `par_rounds` rounds.";
    p.model_inputs = {"float_model", "quantized_model"};
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("num_bits", PassOptionType::kInt, "4"),
        Opt("num_iterations", PassOptionType::kInt, "400"),
        Opt("par_rounds", PassOptionType::kInt, "4"),
        Opt("learning_rate", PassOptionType::kFloat, "0.1"),
        Opt("scale_learning_rate", PassOptionType::kFloat, "0.01"),
        Opt("reg_param", PassOptionType::kFloat, "0.01"),
        Opt("warm_start", PassOptionType::kFloat, "0.2"),
        Opt("beta_start", PassOptionType::kFloat, "20.0"),
        Opt("beta_end", PassOptionType::kFloat, "2.0"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& float_model = a.model(0);
      const onnx::ModelProto& quantized_model = a.model(1);
      const CalibrationData& calibration_data = a.calibration();
      const int64_t num_bits = a.GetInt("num_bits");
      const int64_t num_iterations = a.GetInt("num_iterations");
      const int64_t par_rounds = a.GetInt("par_rounds");
      const double learning_rate = a.GetFloat("learning_rate");
      const double scale_learning_rate = a.GetFloat("scale_learning_rate");
      const double reg_param = a.GetFloat("reg_param");
      const double warm_start = a.GetFloat("warm_start");
      const double beta_start = a.GetFloat("beta_start");
      const double beta_end = a.GetFloat("beta_end");
      auto result = ApplyTesseraq(
          float_model, quantized_model, *executor, calibration_data, num_bits,
          num_iterations, par_rounds, learning_rate, scale_learning_rate,
          reg_param, warm_start, beta_start, beta_end);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_quarot_gptq";
    p.category = "quantization";
    p.description =
        "QuaRot+GPTQ (Ashkboos et al., 2024): the real QuaRot paper's optional,"
        " tighter weight quantizer -- rotates every matched MatMul/vanilla-Gemm"
        " node's activation by a fresh per-layer random orthogonal matrix and q"
        "uantizes both operands to INT4, the weight via ApplyGptq's own Hessian"
        "-compensated column algorithm (evaluated in the rotated activation spa"
        "ce) instea...";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("seed", PassOptionType::kUInt, "0"),
        Opt("block_size", PassOptionType::kInt, "32"),
        Opt("percdamp", PassOptionType::kFloat, "0.01"),
        Opt("proc_block_size", PassOptionType::kInt, "128"),
        Opt("epsilon", PassOptionType::kFloat, "1e-12"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const uint64_t seed = a.GetUInt("seed");
      const int64_t block_size = a.GetInt("block_size");
      const double percdamp = a.GetFloat("percdamp");
      const int64_t proc_block_size = a.GetInt("proc_block_size");
      const float epsilon = a.GetFloat("epsilon");
      auto result =
          ApplyQuarotGptq(model, *executor, calibration_data, seed, block_size,
                          percdamp, proc_block_size, epsilon);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_gptvq";
    p.category = "quantization";
    p.description =
        "GPTVQ (Van Baalen et al., 2024): a genuine combination of apply_gptq's"
        " own sequential, Hessian-compensated correction with a k-means-fit vec"
        "tor codebook -- small groups of consecutive input-channel columns of e"
        "very matched MatMul/vanilla-Gemm node's constant 2-D FLOAT32 weight ar"
        "e jointly quantized against the codebook, then each group's resulting "
        "per-column...";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("seed", PassOptionType::kUInt, "0"),
        Opt("vector_dim", PassOptionType::kInt, "2"),
        Opt("num_centroids", PassOptionType::kInt, "256"),
        Opt("num_iterations", PassOptionType::kInt, "10"),
        Opt("percdamp", PassOptionType::kFloat, "0.01"),
        Opt("skip_names", PassOptionType::kStringList, "[]"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const uint64_t seed = a.GetUInt("seed");
      const int64_t vector_dim = a.GetInt("vector_dim");
      const int64_t num_centroids = a.GetInt("num_centroids");
      const int64_t num_iterations = a.GetInt("num_iterations");
      const double percdamp = a.GetFloat("percdamp");
      const std::vector<std::string> skip_names = a.GetStringList("skip_names");
      const std::unordered_set<std::string> skip_names_set(skip_names.begin(),
                                                           skip_names.end());
      auto result =
          ApplyGptvq(model, *executor, calibration_data, seed, vector_dim,
                     num_centroids, num_iterations, percdamp, skip_names_set);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_smoothquant";
    p.category = "quantization";
    p.description =
        "SmoothQuant migration (Xiao et al., 2022): rescales every matched MatM"
        "ul/vanilla-Gemm node's constant 2-D FLOAT32 weight columns by the per-"
        "channel migration scale `s` in place and inserts a `Mul` node dividing"
        " that layer's activation input by the same `s` -- a lossless pre-condi"
        "tioning transform ahead of a separate W8A8 quantizer, never a quantiza"
        "tion schem...";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("alpha", PassOptionType::kFloat, "0.5"),
        Opt("epsilon", PassOptionType::kFloat, "1e-5"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const double alpha = a.GetFloat("alpha");
      const double epsilon = a.GetFloat("epsilon");
      auto result =
          ApplySmoothQuant(model, *executor, calibration_data, alpha, epsilon);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_fptq";
    p.category = "quantization";
    p.description =
        "FPTQ (Li, Zhang, Li, Yao, Zhang, Chu, Sun, Du and Xie, 2023): shares a"
        "pply_smoothquant's own binding above core mechanism (rescale a matched"
        " MatMul/vanilla-Gemm layer's weight columns by a per-channel migration"
        " scale `s`, dividing the activation by the same `s` via a new `Mul` no"
        "de), replacing SmoothQuant's own power-law scale with FPTQ's own logar"
        "ithmic-equ...";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("alpha", PassOptionType::kFloat, "0.5"),
        Opt("outlier_ratio_threshold", PassOptionType::kFloat, "10.0"),
        Opt("epsilon", PassOptionType::kFloat, "1e-5"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const double alpha = a.GetFloat("alpha");
      const double outlier_ratio_threshold =
          a.GetFloat("outlier_ratio_threshold");
      const double epsilon = a.GetFloat("epsilon");
      auto result = ApplyFptq(model, *executor, calibration_data, alpha,
                              outlier_ratio_threshold, epsilon);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_easyquant";
    p.category = "quantization";
    p.description =
        "EasyQuant (Wu, Judd, Isaev, Micikevicius, 2020): plain W8A8 (INT8 weig"
        "ht + INT8 activation) quantizer using coordinate-descent GRID SEARCH ("
        "no gradients/Hessian) -- alternates a per-output-channel weight-scale "
        "grid search (independent per channel, minimizing that channel's own qu"
        "antized-output MSE) with a single activation-scale grid search (maximi"
        "zing the w...";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("num_iterations", PassOptionType::kInt, "3"),
        Opt("num_candidates", PassOptionType::kInt, "21"),
        Opt("search_span", PassOptionType::kFloat, "0.5"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const int64_t num_iterations = a.GetInt("num_iterations");
      const int64_t num_candidates = a.GetInt("num_candidates");
      const double search_span = a.GetFloat("search_span");
      auto result = ApplyEasyquant(model, *executor, calibration_data,
                                   num_iterations, num_candidates, search_span);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_rptq_reorder";
    p.category = "quantization";
    p.description =
        "RPTQ (Yuan et al., 2023): clusters every matched MatMul/vanilla-Gemm n"
        "ode's input channels by their own calibration abs-max (a plain Lloyd's"
        "-algorithm k-means) and permutes them -- plus the weight's matching K-"
        "axis rows -- so same-cluster channels sit contiguously, via a new `Gat"
        "her` before the node.";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("seed", PassOptionType::kInt, "0"),
        Opt("num_clusters", PassOptionType::kInt, "4"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const int64_t seed = a.GetInt("seed");
      const int64_t num_clusters = a.GetInt("num_clusters");
      auto result = ApplyRptqReorder(model, *executor, calibration_data, seed,
                                     num_clusters);
      std::vector<json::Value> layers;
      for (const auto& l : result.layers) {
        std::vector<json::Value> perm;
        for (int64_t v : l.permutation) perm.push_back(json::Value::Int(v));
        std::vector<json::Value> bounds;
        for (const auto& cb : l.cluster_bounds) {
          bounds.push_back(json::Value::Array(
              {json::Value::Int(cb.first), json::Value::Int(cb.second)}));
        }
        layers.push_back(json::Value::Object(
            {{"x_name", json::Value::String(l.x_name)},
             {"w_name", json::Value::String(l.w_name)},
             {"gather_output", json::Value::String(l.gather_output)},
             {"permutation", json::Value::Array(std::move(perm))},
             {"cluster_bounds", json::Value::Array(std::move(bounds))}}));
      }
      r.info.MutableObject()["layers"] = json::Value::Array(std::move(layers));
      r.model = std::move(result.model);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "inject_lora";
    p.category = "transform";
    p.description =
        "LoRA adapter injection: splices a trainable low-rank `X @ A @ B` branc"
        "h around every eligible MatMul/Gemm/Conv weight (2-D float32 MatMul/Ge"
        "mm; 4-D float32, kernel_shape==[1,1], group==1 Conv), leaving the base"
        " weight itself untouched -- `A` is Kaiming-normal-initialized from `se"
        "ed`, `B` starts at all zeros, so injection is a numeric no-op until tr"
        "ained.";
    p.options = {
        Opt("rank", PassOptionType::kInt, "8"),
        Opt("alpha", PassOptionType::kFloat, "null"),
        Opt("target_op_types", PassOptionType::kStringList,
            "[\"MatMul\",\"Gemm\",\"Conv\"]"),
        Opt("restrict_target_names", PassOptionType::kBool, "false"),
        Opt("target_names", PassOptionType::kStringList, "[]"),
        Opt("seed", PassOptionType::kInt, "0"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      const int64_t rank = a.GetInt("rank");
      const std::optional<double> alpha = a.GetOptionalFloat("alpha");
      const std::vector<std::string> target_op_types =
          a.GetStringList("target_op_types");
      const bool restrict_target_names = a.GetBool("restrict_target_names");
      const std::vector<std::string> target_names =
          a.GetStringList("target_names");
      const int64_t seed = a.GetInt("seed");
      InjectLoraOptions options;
      options.rank = rank;
      options.has_alpha = alpha.has_value();
      options.alpha = alpha.has_value() ? static_cast<float>(*alpha) : 0.0f;
      options.target_op_types = std::move(target_op_types);
      options.restrict_target_names = restrict_target_names;
      options.target_names = std::move(target_names);
      options.seed = static_cast<uint64_t>(seed);
      auto result = InjectLora(model, options);
      std::vector<json::Value> targets;
      for (const LoraTarget& t : result.adapter.targets) {
        targets.push_back(json::Value::Object(
            {{"weight_name", json::Value::String(t.weight_name)},
             {"node_output", json::Value::String(t.node_output)},
             {"op_type", json::Value::String(t.op_type)},
             {"lora_a_name", json::Value::String(t.lora_a_name)},
             {"lora_b_name", json::Value::String(t.lora_b_name)},
             {"rank", json::Value::Int(t.rank)},
             {"alpha", t.has_alpha ? json::Value::Double(t.alpha)
                                   : json::Value::Null()}}));
      }
      r.info.MutableObject()["targets"] =
          json::Value::Array(std::move(targets));
      r.model = std::move(result.model);
      return r;
    };
    RegisterPass(std::move(p));
  }
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_spinquant";
    p.category = "quantization";
    p.description =
        "SpinQuant (Liu et al., 2024), \"R1-only\" variant: fits a single "
        "dense ["
        "K, K] rotation per matched MatMul/vanilla-Gemm layer as the eigenvecto"
        "r basis of that layer's own calibration-activation covariance (a close"
        "d-form substitute for SpinQuant's own learned, Cayley-manifold-optimiz"
        "ed rotation), conjugates the weight by it, then block-wise INT4-quanti"
        "zes the re...";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("block_size", PassOptionType::kInt, "32"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const int64_t block_size = a.GetInt("block_size");
      auto result =
          ApplySpinquant(model, *executor, calibration_data, block_size);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_paroquant";
    p.category = "quantization";
    p.description =
        "ParoQuant (Liang et al., 2025): combines a SmoothQuant-style per- -cha"
        "nnel scale with many independent, cheap 2x2 (pairwise, Givens) rotatio"
        "ns on fixed adjacent-channel pairs within each quantization block -- e"
        "ach angle grid-searched against its own block's INT4 reconstruction er"
        "ror -- instead of onnxsim.apply_spinquant's single dense rotation, the"
        "n block-wi...";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("block_size", PassOptionType::kInt, "32"),
        Opt("alpha", PassOptionType::kFloat, "0.5"),
        Opt("num_angle_steps", PassOptionType::kInt, "9"),
        Opt("epsilon", PassOptionType::kFloat, "1e-5"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const int64_t block_size = a.GetInt("block_size");
      const double alpha = a.GetFloat("alpha");
      const int64_t num_angle_steps = a.GetInt("num_angle_steps");
      const double epsilon = a.GetFloat("epsilon");
      auto result = ApplyParoquant(model, *executor, calibration_data,
                                   block_size, alpha, num_angle_steps, epsilon);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_duquant";
    p.category = "quantization";
    p.description =
        "DuQuant (Lin et al., 2024): a calibration-ranked permutation that redi"
        "stributes each matched MatMul/vanilla-Gemm layer's worst outlier input"
        " channels one-per-block across the quantization grouping, composed wit"
        "h an independent Haar-random orthogonal rotation applied within each b"
        "lock, then INT4 round-to-nearest quantization of BOTH the weight (offl"
        "ine, block...";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("seed", PassOptionType::kInt, "0"),
        Opt("block_size", PassOptionType::kInt, "32"),
        Opt("outlier_fraction", PassOptionType::kFloat, "0.05"),
        Opt("epsilon", PassOptionType::kFloat, "1e-12"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const int64_t seed = a.GetInt("seed");
      const int64_t block_size = a.GetInt("block_size");
      const double outlier_fraction = a.GetFloat("outlier_fraction");
      const double epsilon = a.GetFloat("epsilon");
      auto result = ApplyDuquant(model, *executor, calibration_data, seed,
                                 block_size, outlier_fraction, epsilon);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_outlier_suppression_plus";
    p.category = "quantization";
    p.description =
        "Outlier Suppression+ (Wei et al., 2023): per-channel shifting ahead of"
        " SmoothQuant's own per-channel scale -- recenters each activation chan"
        "nel around zero, rescales the weight columns in place, inserts a `Sub`"
        "+`Mul` pair before the layer and an `Add` after it restoring the shift"
        "'s constant contribution -- a lossless pre-conditioning transform ahea"
        "d of a sep...";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("alpha", PassOptionType::kFloat, "0.5"),
        Opt("epsilon", PassOptionType::kFloat, "1e-5"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const double alpha = a.GetFloat("alpha");
      const double epsilon = a.GetFloat("epsilon");
      auto result = ApplyOutlierSuppressionPlus(
          model, *executor, calibration_data, alpha, epsilon);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_moe_expert_channel_pruning";
    p.category = "pruning";
    p.description =
        "MoE expert-intermediate-channel pruning: removes intermediate (`inter_"
        "size`) channels from every expert of a matched `com.microsoft::MoE` no"
        "de at once -- real structural pruning, data-free. Whole-expert pruning"
        " (shrinking `num_experts` itself) is NOT ported -- see ApplyMoeExpertC"
        "hannelPruning in structured_pruning_entry.h.";
    p.options = {
        Opt("sparsity", PassOptionType::kFloat, ""),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      const double sparsity = a.GetFloat("sparsity");
      auto result = ApplyMoeExpertChannelPruning(model, sparsity);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_qmoe_expert_channel_pruning";
    p.category = "pruning";
    p.description =
        "QMoE expert-channel pruning: removes intermediate (inter_size) channel"
        "s from every expert of a matched com.microsoft::QMoE node -- the quant"
        "ized-weight counterpart of apply_structured_pruning. See ApplyQMoEExpe"
        "rtChannelPruning in onnxsim.h.";
    p.options = {
        Opt("sparsity", PassOptionType::kFloat, ""),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      const double sparsity = a.GetFloat("sparsity");
      auto result = ApplyQMoEExpertChannelPruning(model, sparsity);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_moe_whole_expert_pruning";
    p.category = "pruning";
    p.description =
        "MoE whole-expert pruning: the calibration-driven complementary techniq"
        "ue to apply_moe_expert_channel_pruning above -- drops whole experts (s"
        "hrinks `num_experts`) ranked by mean router gate weight over `calibrat"
        "ion_data`, same executor-as-first-argument shape as apply_structured_w"
        "anda_pruning (this is likewise NOT purely data-free -- it runs `model_"
        "bytes` ove...";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("sparsity", PassOptionType::kFloat, ""),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const double sparsity = a.GetFloat("sparsity");
      auto result = ApplyMoeWholeExpertPruning(model, *executor,
                                               calibration_data, sparsity);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_qmoe_whole_expert_pruning";
    p.category = "pruning";
    p.description =
        "QMoE whole-expert pruning: the quantized-weight counterpart of apply_m"
        "oe_whole_expert_pruning above -- same calibration-driven ranking (mean"
        " router gate weight, the exact same MoeRouterGateCalibrationStats help"
        "er -- `router_probs` is QMoE's own second input too, upstream of and o"
        "blivious to its quantized fc1/fc2), same executor-as-first-argument sh"
        "ape.";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("sparsity", PassOptionType::kFloat, ""),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const double sparsity = a.GetFloat("sparsity");
      auto result = ApplyQMoEWholeExpertPruning(model, *executor,
                                                calibration_data, sparsity);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_transformer_block_pruning";
    p.category = "pruning";
    p.description =
        "Transformer block (depth) pruning: drops whole redundant pre-norm tran"
        "sformer residual sub-blocks wholesale -- a GENUINELY DIFFERENT KIND of"
        " pass from every calibration-driven binding above (graph surgery: node"
        "s deleted and consumers rewired, not tensors resized in place).";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("sparsity", PassOptionType::kFloat, ""),
        Opt("num_blocks_to_drop", PassOptionType::kInt, "null"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const double sparsity = a.GetFloat("sparsity");
      const std::optional<int64_t> num_blocks_to_drop =
          a.GetOptionalInt("num_blocks_to_drop");
      auto result = ApplyTransformerBlockPruning(
          model, *executor, calibration_data, sparsity, num_blocks_to_drop);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_any_precision_llm";
    p.category = "quantization";
    p.description =
        "Any-Precision LLM (Park et al., 2024, ICML 2024): nested bit-plane wei"
        "ght-only quantization, one quantization pass serving any bit-width up "
        "to max_bits. See ApplyAnyPrecisionLlm in onnxsim.h.";
    p.options = {
        Opt("bits", PassOptionType::kInt, "4"),
        Opt("max_bits", PassOptionType::kInt, "8"),
        Opt("block_size", PassOptionType::kInt, "32"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      const int64_t bits = a.GetInt("bits");
      const int64_t max_bits = a.GetInt("max_bits");
      const int64_t block_size = a.GetInt("block_size");
      auto result = ApplyAnyPrecisionLlm(model, bits, max_bits, block_size);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_quarot";
    p.category = "quantization";
    p.description =
        "QuaRot (Ashkboos et al., 2024): rotation preprocessing plus INT4 round"
        "-to-nearest quantization of both the weight and the activation of ever"
        "y MatMul/vanilla-Gemm layer. Data-free. See ApplyQuarot in onnxsim.h.";
    p.options = {
        Opt("seed", PassOptionType::kUInt, ""),
        Opt("block_size", PassOptionType::kInt, "32"),
        Opt("epsilon", PassOptionType::kFloat, "1e-12"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      const uint64_t seed = a.GetUInt("seed");
      const int64_t block_size = a.GetInt("block_size");
      const float epsilon = a.GetFloat("epsilon");
      auto result = ApplyQuarot(model, seed, block_size, epsilon);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_iq4_nl";
    p.category = "quantization";
    p.description =
        "llama.cpp's IQ4_NL: fixed 16-entry non-uniform-codebook weight-only 4-"
        "bit quantization, one scale per 32-element block. Data-free. See Apply"
        "IQ4NL in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyIQ4NL(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_gguf_q4_0_quantization";
    p.category = "quantization";
    p.description =
        "llama.cpp's legacy GGUF Q4_0/Q4_1 block formats: weight-only 4-bit qua"
        "ntization, one plain 32-element block per scale(/min). Data-free. See "
        "ApplyGgufQ4_0/ApplyGgufQ4_1 in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyGgufQ4_0(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_gguf_q4_1_quantization";
    p.category = "quantization";
    p.description = "apply_gguf_q4_1_quantization";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyGgufQ4_1(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_gguf_q5_0_quantization";
    p.category = "quantization";
    p.description =
        "llama.cpp's legacy GGUF Q5_0/Q5_1 block formats: weight-only 5-bit qua"
        "ntization, one plain 32-element block per scale(/min) -- the same sche"
        "me as Q4_0/Q4_1 above, one bit wider. Data-free. See ApplyGgufQ5_0/App"
        "lyGgufQ5_1 in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyGgufQ5_0(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_gguf_q5_1_quantization";
    p.category = "quantization";
    p.description = "apply_gguf_q5_1_quantization";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyGgufQ5_1(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_gguf_q8_0_quantization";
    p.category = "quantization";
    p.description =
        "llama.cpp's GGUF Q8_0 block format: weight-only signed 8-bit quantizat"
        "ion, one plain 32-element block sharing a single fp16 scale (no bias, "
        "no min). Data-free. See ApplyGgufQ8_0 in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyGgufQ8_0(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_gguf_q2_k_quantization";
    p.category = "quantization";
    p.description =
        "llama.cpp's GGUF Q2_K K-quant format: weight-only 2-bit quantization, "
        "a 256-element super-block split into 16 sub-blocks of 16, each with it"
        "s own asymmetric (scale, min) pair re-quantized to 4-bit codes. Data-f"
        "ree. See ApplyGgufQ2K in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyGgufQ2K(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_gguf_q3_k_quantization";
    p.category = "quantization";
    p.description =
        "llama.cpp's GGUF Q3_K K-quant format: weight-only 3-bit quantization, "
        "a 256-element super-block split into 16 sub-blocks of 16, each with a "
        "6-bit scale code times one shared super-block scale, times the format'"
        "s own asymmetric 3-bit element code. Data-free. See ApplyGgufQ3K in on"
        "nxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyGgufQ3K(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_gguf_q4_k_quantization";
    p.category = "quantization";
    p.description =
        "llama.cpp's GGUF Q4_K K-quant format: weight-only 4-bit quantization, "
        "a 256-element super-block split into 8 sub-blocks of 32, each with its"
        " own asymmetric (scale, min) pair re-quantized to 6-bit codes. Data-fr"
        "ee. See ApplyGgufQ4K in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyGgufQ4K(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_gguf_q5_k_quantization";
    p.category = "quantization";
    p.description =
        "llama.cpp's GGUF Q5_K K-quant format: identical to Q4_K above except a"
        " 5-bit (vs 4-bit) element code. Data-free. See ApplyGgufQ5K in onnxsim"
        ".h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyGgufQ5K(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_gguf_ternary_quantization";
    p.category = "quantization";
    p.description =
        "BitNet b1.58's published absmean ternary weight quantization, as shipp"
        "ed by llama.cpp's GGUF TQ1_0/TQ2_0 tensor types: weight-only, one shar"
        "ed {-1, 0, +1} scale per 256-element block. Data-free. See ApplyGgufTe"
        "rnaryQuant in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyGgufTernaryQuant(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_fp6_llm";
    p.category = "quantization";
    p.description =
        "FP6-LLM's E3M2 6-bit floating-point weight-only quantization, one scal"
        "e per 64-element block. Data-free. See ApplyFp6Llm in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyFp6Llm(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_gguf_q6_k_quantization";
    p.category = "quantization";
    p.description =
        "llama.cpp's Q6_K K-quant format: weight-only, one 8-bit sub-block scal"
        "e (times a shared float16 super-block scale) per 16-element sub-block "
        "of a 256-element super-block. Data-free. See ApplyGgufQ6K in onnxsim.h"
        ".";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyGgufQ6K(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_leptoquant";
    p.category = "quantization";
    p.description =
        "AngelSlim's LeptoQuant: outlier-aware block FP8 weight quantization, o"
        "ne FLOAT8E4M3FN scale per 128x128 tile, grid-searched over an outlier "
        "fraction. Data-free. See ApplyLeptoquant in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyLeptoquant(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_weight_only_nf4";
    p.category = "quantization";
    p.description =
        "bitsandbytes' NF4: weight-only quantization with a fixed 16-value non-"
        "uniform codebook, one scale per 64-element (output-channel, K-block) g"
        "roup. Data-free. See ApplyNF4 in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyNF4(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_weight_only_if4";
    p.category = "quantization";
    p.description =
        "IF4: per (output-channel, 16-element K-block) choice between a plain I"
        "NT4 grid and MXFP4's own E2M1 codebook, whichever reconstructs that bl"
        "ock with lower MSE. Data-free. See ApplyIF4 in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyIF4(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_weight_only_nvfp4";
    p.category = "quantization";
    p.description =
        "NVIDIA's NVFP4: shares MXFP4's E2M1 codebook, with a two-level (per-te"
        "nsor global scale, E4M3-rounded per-block scale) rule. Data-free. See "
        "ApplyNVFP4Quantization in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyNVFP4Quantization(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_deepseek_fp8";
    p.category = "quantization";
    p.description =
        "DeepSeek-V3-style fine-grained block FP8 weight quantization: one real"
        " FLOAT8E4M3FN round trip per 128x128 tile. Weight side only -- see App"
        "lyDeepSeekFp8 in onnxsim.h for the activation-quantization scope-narro"
        "wing note. Data-free.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyDeepSeekFp8(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_kmeans_quantization";
    p.category = "quantization";
    p.description =
        "K-means per-layer codebook weight quantization (Han et al., 2015, "
        "\"Dee"
        "p Compression\"): a 16-centroid codebook fit per layer via Lloyd's "
        "algo"
        "rithm. Data-free. See ApplyKMeansQuantization in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyKMeansQuantization(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_hqq";
    p.category = "quantization";
    p.description =
        "HQQ (Half-Quadratic Quantization): asymmetric affine INT4 with an IRLS"
        "-refined zero-point per (output-channel, 32-element K-block) group. Da"
        "ta-free. See ApplyHQQ in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyHQQ(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_ibert_gelu";
    p.category = "transform";
    p.description =
        "I-BERT's own i-GELU polynomial approximation of Erf: a nonlinear-activ"
        "ation rewrite, not a weight quantizer -- matches any standalone Erf no"
        "de. Data-free. See ApplyIBertGelu in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyIBertGelu(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_ibert_softmax";
    p.category = "transform";
    p.description =
        "I-BERT's own integer-friendly Softmax exp-approximation: matches any s"
        "tandalone Softmax node. Data-free. See ApplyIBertSoftmax in "
        "onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyIBertSoftmax(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_adpq";
    p.category = "quantization";
    p.description =
        "AdpQ: calibration-free salient/non-salient weight split via a median/M"
        "AD-based adaptive threshold. Data-free. See ApplyADPQ in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyADPQ(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_icquant";
    p.category = "quantization";
    p.description =
        "ICQuant: per-block single-outlier exact reconstruction plus a symmetri"
        "c 7-level-per-side grid for the rest. Data-free. See ApplyICQuant in o"
        "nnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyICQuant(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_olive";
    p.category = "quantization";
    p.description =
        "OliVe: outlier-victim pair quantization. Data-free. See ApplyOlive in "
        "onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyOlive(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_aqlm";
    p.category = "quantization";
    p.description =
        "AQLM: additive/residual multi-codebook quantization via greedy residua"
        "l k-means. Data-free. See ApplyAQLM in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyAQLM(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_drop_by_drop";
    p.category = "quantization";
    p.description =
        "Drop-by-Drop: additive multi-bitwidth codebook quantization via 4 impo"
        "rtance-weighted greedy residual k-means stages. Data-free. See ApplyDr"
        "opByDrop in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyDropByDrop(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_lo_bcq";
    p.category = "quantization";
    p.description =
        "LO-BCQ: block-clustered quantization -- blocks are clustered by their "
        "own [mean, std] feature vector, then each cluster fits its own small c"
        "odebook. Data-free. See ApplyLoBcq in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyLoBcq(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_quip_sharp";
    p.category = "quantization";
    p.description =
        "QuIP#: rotation-based incoherence processing plus E8-lattice vector qu"
        "antization, folded into a single replacement weight initializer. Data-"
        "free. See ApplyQuipSharp in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyQuipSharp(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_attention_quantization";
    p.category = "quantization";
    p.description =
        "Attention computation quantization: per-token dynamic INT8 for Q/K/V, "
        "fixed-scale UINT8 for the Softmax output. Data-free. New graph nodes ("
        "not a fold-to-initializer -- no constant weight is involved). See Appl"
        "yAttentionQuantization in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyAttentionQuantization(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_zeroquant";
    p.category = "quantization";
    p.description =
        "ZeroQuant (Yao et al., 2022): group-wise INT8 weight quantization pair"
        "ed with per-token dynamic INT8 activation quantization, executed as a "
        "real int8 x int8 MatMulInteger. Data-free. New graph nodes (not a fold"
        "-to-initializer -- the activation's own per-token scale is a runtime v"
        "alue). See ApplyZeroQuant in onnxsim.h.";
    p.options = {
        Opt("block_size", PassOptionType::kInt, "32"),
        Opt("epsilon", PassOptionType::kFloat, "1e-12"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      const int64_t block_size = a.GetInt("block_size");
      const float epsilon = a.GetFloat("epsilon");
      auto result = ApplyZeroQuant(model, block_size, epsilon);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_intactkv";
    p.category = "quantization";
    p.description =
        "IntactKV (Liu et al., 2024): splits a KV-cache stream's own fixed-leng"
        "th leading pivot prefix into its own always-exact stream. Data-free. C"
        "ompanion pass, not a quantizer -- see ApplyIntactKv in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyIntactKv(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_kbvq_moe";
    p.category = "quantization";
    p.description =
        "KBVQ-MoE (Xu et al., 2026): KLT-shared-basis plus per-expert bias-corr"
        "ected vector quantization for a com.microsoft::MoE router group's own "
        "experts. Data-free. See ApplyKbvqMoe in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyKbvqMoe(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_weight_only_llm_fp4";
    p.category = "quantization";
    p.description =
        "LLM-FP4 (Liu et al., 2023): searched (exponent/mantissa split, per-blo"
        "ck real-valued scale) FP4 weight-only quantization. Data-free. See Qua"
        "ntizeWeightOnlyLlmFp4 in onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = QuantizeWeightOnlyLlmFp4(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_llm_fp4_activation_quantization";
    p.category = "quantization";
    p.description =
        "LLM-FP4 activation quantization, data-free per-token variant (Liu et a"
        "l., 2023): completes W4A4 for every quantize_weight_only_llm_fp4- quan"
        "tized layer by inserting a per-token, data-free FP4 quantize/ dequanti"
        "ze round-trip on that layer's own activation input, reusing that same "
        "layer's own already-baked codebook.";
    p.options = {
        Opt("epsilon", PassOptionType::kFloat, "1e-12"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      const double epsilon = a.GetFloat("epsilon");
      auto result = ApplyLlmFp4ActivationQuantization(model, epsilon);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_llm_fp4_activation_quantization_per_tensor";
    p.category = "quantization";
    p.description =
        "LLM-FP4 activation quantization, calibrated per-tensor variant (Liu et"
        " al., 2023): the paper's own quantizer half (the migration half is the"
        " caller's job, via apply_smoothquant/apply_outlier_suppression run fir"
        "st) -- fits one real-valued per-tensor scale from calibration data and"
        " bakes it into the graph as a constant before inserting a static FP4 q"
        "uantize/de...";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("clip_ratios", PassOptionType::kFloatList, "null"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const std::optional<std::vector<double>> clip_ratios =
          a.GetOptionalFloatList("clip_ratios");
      auto result = ApplyLlmFp4ActivationQuantizationPerTensor(
          model, *executor, calibration_data, clip_ratios);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_bwa_ptq";
    p.category = "quantization";
    p.description =
        "Binary Weight-Activation PTQ (Song et al., 2025, ACL Findings), weight"
        " side only (W(1+1)): binarizes every matched MatMul/vanilla-Gemm layer"
        " to exactly 1 sign bit + 1 group-select bit/element via Hessian- weigh"
        "ted two-scale binary EM. Same executor-as-first-argument, `calibration"
        "_data` crossing convention as apply_llm_int8's own binding above.";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("group_size", PassOptionType::kInt, "128"),
        Opt("max_em_iters", PassOptionType::kInt, "10"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const int64_t group_size = a.GetInt("group_size");
      const int64_t max_em_iters = a.GetInt("max_em_iters");
      auto result = ApplyBwaPtq(model, *executor, calibration_data, group_size,
                                max_em_iters);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_pruning_finetune";
    p.category = "pruning";
    p.description =
        "Pruning-recovery fine-tuning: for every surviving MatMul/vanilla-Gemm "
        "layer present (by node output name) in both `original_model` and `prun"
        "ed_model`, re-solves its weight (and bias) as a closed-form ridge-regr"
        "ession fit against `original_model`'s own real activations.";
    p.model_inputs = {"original_model", "pruned_model"};
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("reg_param", PassOptionType::kFloat, "1e-2"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& original_model = a.model(0);
      const onnx::ModelProto& pruned_model = a.model(1);
      const CalibrationData& calibration_data = a.calibration();
      const double reg_param = a.GetFloat("reg_param");
      auto result = ApplyPruningFinetune(
          original_model, pruned_model, *executor, calibration_data, reg_param);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_qoq";
    p.category = "quantization";
    p.description =
        "QServe's QoQ quantization (Lin et al., 2024): progressive (INT8-then-I"
        "NT4) block-wise weight quantization. Data-free. See ApplyQoq in onnxsi"
        "m.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyQoq(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_dsq";
    p.category = "quantization";
    p.description =
        "D2Quant's Dual-Scale Quantizer (Yan et al., 2026): a per-column auxili"
        "ary scale for SwiGLU/GLU down-projection weights, absorbed into the pa"
        "ired up-projection's own weight. Data-free. See ApplyDsq in "
        "onnxsim.h.";
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      auto result = ApplyDsq(model);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_daq";
    p.category = "quantization";
    p.description =
        "DAQ (Delta-Aware Quantization): data-free, but takes two full model by"
        "te buffers (a base and a fine-tuned checkpoint, matched by node output"
        " name) rather than one -- see ApplyDaq in daq_entry.h.";
    p.model_inputs = {"base_model", "post_trained_model"};
    p.options = {
        Opt("metric", PassOptionType::kString, "\"cosine\""),
        Opt("skip_names", PassOptionType::kStringList, "[]"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& base_model = a.model(0);
      const onnx::ModelProto& post_trained_model = a.model(1);
      const std::string metric = a.GetString("metric");
      const std::vector<std::string> skip_names = a.GetStringList("skip_names");
      const std::unordered_set<std::string> skip_names_set(skip_names.begin(),
                                                           skip_names.end());
      auto result =
          ApplyDaq(base_model, post_trained_model, metric, skip_names_set);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_svdquant";
    p.category = "quantization";
    p.description =
        "SVDQuant / Nunchaku (Li, Lin, Zhang, et al., 2024): an optional Smooth"
        "Quant-style migration (ApplySmoothQuant, reused directly -- see svdqua"
        "nt_entry.h's own top-of-file comment), then for every matched MatMul/v"
        "anilla-Gemm layer a low-rank/residual split of the weight via truncate"
        "d SVD -- keeps the rank-`rank` dominant/outlier structure in a full-pr"
        "ecision lo...";
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        Opt("rank", PassOptionType::kInt, "32"),
        Opt("block_size", PassOptionType::kInt, "32"),
        Opt("smooth_alpha", PassOptionType::kFloat, "0.5"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const ModelExecutor* executor = &a.executor();
      const onnx::ModelProto& model = a.model(0);
      const CalibrationData& calibration_data = a.calibration();
      const int64_t rank = a.GetInt("rank");
      const int64_t block_size = a.GetInt("block_size");
      const std::optional<double> smooth_alpha =
          a.GetOptionalFloat("smooth_alpha");
      auto result = ApplySvdquant(model, *executor, calibration_data, rank,
                                  block_size, smooth_alpha);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_low_rank_compensation";
    p.category = "quantization";
    p.description =
        "Low-Rank Compensation (LoRC): data-free, but takes two full model byte"
        " buffers (a float model and its own INT4-quantized counterpart, matche"
        "d by node output name) rather than one -- see ApplyLowRankCompensation"
        " in low_rank_compensation_entry.h.";
    p.model_inputs = {"float_model", "quantized_model"};
    p.options = {
        Opt("rank", PassOptionType::kInt, "8"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& float_model = a.model(0);
      const onnx::ModelProto& quantized_model = a.model(1);
      const int64_t rank = a.GetInt("rank");
      auto result =
          ApplyLowRankCompensation(float_model, quantized_model, rank);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_embedding_binary";
    p.category = "quantization";
    p.description =
        "Embedding-output binarization: data-free, single-model, no ModelExecut"
        "or -- targets a whole graph OUTPUT declaration rather than a matched n"
        "ode. `output_name` empty stands in for Python's own `output_name=None`"
        " sentinel. See ApplyEmbeddingQuantizationBinary in embedding_quantizat"
        "ion_entry.h.";
    p.options = {
        Opt("output_name", PassOptionType::kString, "\"\""),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      const std::string output_name = a.GetString("output_name");
      auto result = ApplyEmbeddingQuantizationBinary(model, output_name);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "list_quantizable_activations";
    p.category = "analysis";
    p.description =
        "Lists the activation tensor names quantize_static could quantize -- se"
        "e ListQuantizableActivations in onnxsim.h.";
    p.returns_model = false;
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      r.info = NamesInfo(ListQuantizableActivations(model));
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quantize_static";
    p.category = "quantization";
    p.description =
        "Statically (calibration-based) quantizes MatMul/Gemm/Conv: weights to "
        "INT8 (per output channel, symmetric, ahead of time) and activations to"
        " uint8 via a QuantizeLinear/DequantizeLinear pair with a *fixed* scale"
        "/zero-point derived from `activation_ranges` (tensor name -> (min, max"
        "), typically from list_quantizable_activations plus running the float "
        "model over...";
    p.options = {
        Opt("activation_ranges", PassOptionType::kRangeMap, ""),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      const std::unordered_map<std::string, std::pair<float, float>>
          activation_ranges = a.GetRangeMap("activation_ranges");
      auto result = QuantizeStatic(model, activation_ranges);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quantize_static_int16";
    p.category = "quantization";
    p.description =
        "Same as quantize_static, but a \"W8A16\" scheme: the weight stays "
        "INT8, "
        "while the activation is quantized to uint16 instead of uint8 (an 8x fi"
        "ner calibrated affine step) -- see QuantizeStaticInt16 in onnxsim.h.";
    p.options = {
        Opt("activation_ranges", PassOptionType::kRangeMap, ""),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      const std::unordered_map<std::string, std::pair<float, float>>
          activation_ranges = a.GetRangeMap("activation_ranges");
      auto result = QuantizeStaticInt16(model, activation_ranges);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "list_qoperator_quantizable_outputs";
    p.category = "analysis";
    p.description =
        "Lists the *output* tensor names quantize_qoperator could additionally "
        "quantize, on top of list_quantizable_activations' input names -- see L"
        "istQOperatorQuantizableOutputs in onnxsim.h.";
    p.returns_model = false;
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      r.info = NamesInfo(ListQOperatorQuantizableOutputs(model));
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_qoperator";
    p.category = "quantization";
    p.description =
        "Statically (calibration-based) quantizes MatMul/Gemm into the "
        "\"QOperat"
        "or\" format (QLinearMatMul) rather than quantize_static's QDQ format "
        "--"
        " needs a calibrated range for both the activation and the node's own o"
        "utput (see list_qoperator_quantizable_outputs) since QLinearMatMul com"
        "putes directly in int8, with no float intermediate -- see QuantizeQOpe"
        "rator in o...";
    p.options = {
        Opt("activation_ranges", PassOptionType::kRangeMap, ""),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      const std::unordered_map<std::string, std::pair<float, float>>
          activation_ranges = a.GetRangeMap("activation_ranges");
      auto result = QuantizeQOperator(model, activation_ranges);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "list_qoperator_elementwise_quantizable_tensors";
    p.category = "analysis";
    p.description =
        "Lists the tensor names quantize_qoperator_elementwise could quantize -"
        "- both operands and the output of every qualifying Add/Mul node -- see"
        " ListQOperatorElementwiseQuantizableTensors in onnxsim.h.";
    p.returns_model = false;
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      r.info = NamesInfo(ListQOperatorElementwiseQuantizableTensors(model));
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_qoperator_elementwise";
    p.category = "quantization";
    p.description =
        "Statically (calibration-based) quantizes elementwise Add/Mul into ONNX"
        " Runtime's \"com.microsoft\" QLinearAdd/QLinearMul contrib ops -- "
        "needs "
        "a calibrated range for both operands and the node's own output (see li"
        "st_qoperator_elementwise_quantizable_tensors) since these compute dire"
        "ctly in int8, with no float intermediate -- see QuantizeQOperatorEleme"
        "ntwise in...";
    p.options = {
        Opt("activation_ranges", PassOptionType::kRangeMap, ""),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      const std::unordered_map<std::string, std::pair<float, float>>
          activation_ranges = a.GetRangeMap("activation_ranges");
      auto result = QuantizeQOperatorElementwise(model, activation_ranges);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "list_qoperator_activation_quantizable_tensors";
    p.category = "analysis";
    p.description =
        "Lists the tensor names quantize_qoperator_activation could quantize --"
        " the input and output of every qualifying Sigmoid/LeakyRelu node -- se"
        "e ListQOperatorActivationQuantizableTensors in onnxsim.h.";
    p.returns_model = false;
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      r.info = NamesInfo(ListQOperatorActivationQuantizableTensors(model));
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_qoperator_activation";
    p.category = "quantization";
    p.description =
        "Statically (calibration-based) quantizes standalone Sigmoid/LeakyRelu "
        "into ONNX Runtime's \"com.microsoft\" QLinearSigmoid/QLinearLeakyRelu "
        "co"
        "ntrib ops -- needs a calibrated range for both the input and the node'"
        "s own output (see list_qoperator_activation_quantizable_tensors) since"
        " these compute directly in int8, with no float intermediate -- see Qua"
        "ntizeQOper...";
    p.options = {
        Opt("activation_ranges", PassOptionType::kRangeMap, ""),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      const std::unordered_map<std::string, std::pair<float, float>>
          activation_ranges = a.GetRangeMap("activation_ranges");
      auto result = QuantizeQOperatorActivation(model, activation_ranges);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "list_qoperator_concat_quantizable_tensors";
    p.category = "analysis";
    p.description =
        "Lists the tensor names quantize_qoperator_concat could quantize -- eve"
        "ry input plus the output of every qualifying Concat node -- see ListQO"
        "peratorConcatQuantizableTensors in onnxsim.h.";
    p.returns_model = false;
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      r.info = NamesInfo(ListQOperatorConcatQuantizableTensors(model));
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_qoperator_concat";
    p.category = "quantization";
    p.description =
        "Statically (calibration-based) quantizes Concat into ONNX Runtime's "
        "\"c"
        "om.microsoft\" QLinearConcat contrib op -- needs a calibrated range "
        "for"
        " every input and the node's own output (see list_qoperator_concat_quan"
        "tizable_tensors) since this computes directly in int8, with no float i"
        "ntermediate -- see QuantizeQOperatorConcat in onnxsim.h.";
    p.options = {
        Opt("activation_ranges", PassOptionType::kRangeMap, ""),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      const std::unordered_map<std::string, std::pair<float, float>>
          activation_ranges = a.GetRangeMap("activation_ranges");
      auto result = QuantizeQOperatorConcat(model, activation_ranges);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "list_qoperator_softmax_quantizable_tensors";
    p.category = "analysis";
    p.description =
        "Lists the tensor names quantize_qoperator_softmax could quantize -- th"
        "e input and output of every qualifying Softmax node -- see ListQOperat"
        "orSoftmaxQuantizableTensors in onnxsim.h.";
    p.returns_model = false;
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      r.info = NamesInfo(ListQOperatorSoftmaxQuantizableTensors(model));
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_qoperator_softmax";
    p.category = "quantization";
    p.description =
        "Statically (calibration-based) quantizes standalone Softmax into ONNX "
        "Runtime's \"com.microsoft\" QLinearSoftmax contrib op -- needs a "
        "calibra"
        "ted range for both the input and the node's own output (see list_qoper"
        "ator_softmax_quantizable_tensors) since this computes directly in int8"
        ", with no float intermediate -- see QuantizeQOperatorSoftmax in onnxsi"
        "m.h.";
    p.options = {
        Opt("activation_ranges", PassOptionType::kRangeMap, ""),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      const std::unordered_map<std::string, std::pair<float, float>>
          activation_ranges = a.GetRangeMap("activation_ranges");
      auto result = QuantizeQOperatorSoftmax(model, activation_ranges);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "list_qoperator_pool_quantizable_tensors";
    p.category = "analysis";
    p.description =
        "Lists the tensor names quantize_qoperator_pool could quantize -- the i"
        "nput and output of every qualifying AveragePool/GlobalAveragePool node"
        " -- see ListQOperatorPoolQuantizableTensors in onnxsim.h.";
    p.returns_model = false;
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      r.info = NamesInfo(ListQOperatorPoolQuantizableTensors(model));
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_qoperator_pool";
    p.category = "quantization";
    p.description =
        "Statically (calibration-based) quantizes standalone AveragePool/ Globa"
        "lAveragePool into ONNX Runtime's \"com.microsoft\" "
        "QLinearAveragePool/QL"
        "inearGlobalAveragePool contrib ops -- needs a calibrated range for bot"
        "h the input and the node's own output (see list_qoperator_pool_quantiz"
        "able_tensors) since these compute directly in int8, with no float inte"
        "rmediate -...";
    p.options = {
        Opt("activation_ranges", PassOptionType::kRangeMap, ""),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      const std::unordered_map<std::string, std::pair<float, float>>
          activation_ranges = a.GetRangeMap("activation_ranges");
      auto result = QuantizeQOperatorPool(model, activation_ranges);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "list_qoperator_where_quantizable_tensors";
    p.category = "analysis";
    p.description =
        "Lists the tensor names quantize_qoperator_where could quantize -- both"
        " operands and the output of every qualifying Where node -- see ListQOp"
        "eratorWhereQuantizableTensors in onnxsim.h.";
    p.returns_model = false;
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      r.info = NamesInfo(ListQOperatorWhereQuantizableTensors(model));
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_qoperator_where";
    p.category = "quantization";
    p.description =
        "Statically (calibration-based) quantizes Where into ONNX Runtime's "
        "\"co"
        "m.microsoft\" QLinearWhere contrib op -- needs a calibrated range for "
        "b"
        "oth operands and the node's own output (see list_qoperator_where_quant"
        "izable_tensors) since this computes directly in int8, with no float in"
        "termediate -- see QuantizeQOperatorWhere in onnxsim.h.";
    p.options = {
        Opt("activation_ranges", PassOptionType::kRangeMap, ""),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      const std::unordered_map<std::string, std::pair<float, float>>
          activation_ranges = a.GetRangeMap("activation_ranges");
      auto result = QuantizeQOperatorWhere(model, activation_ranges);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "list_qoperator_gemm_quantizable_tensors";
    p.category = "analysis";
    p.description =
        "Lists the tensor names quantize_qoperator_gemm could quantize -- the a"
        "ctivation and output of every qualifying Gemm node -- see ListQOperato"
        "rGemmQuantizableTensors in onnxsim.h.";
    p.returns_model = false;
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      r.info = NamesInfo(ListQOperatorGemmQuantizableTensors(model));
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_qoperator_gemm";
    p.category = "quantization";
    p.description =
        "Statically (calibration-based) quantizes Gemm into ONNX Runtime's "
        "\"com"
        ".microsoft\" QGemm contrib op -- the fully-general analogue of "
        "quantize"
        "_qoperator's QLinearMatMul rewrite (handles any transA/transB/ alpha) "
        "-- needs a calibrated range for the activation and the node's own outp"
        "ut (see list_qoperator_gemm_quantizable_tensors) since this computes d"
        "irectly in...";
    p.options = {
        Opt("activation_ranges", PassOptionType::kRangeMap, ""),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      const std::unordered_map<std::string, std::pair<float, float>>
          activation_ranges = a.GetRangeMap("activation_ranges");
      auto result = QuantizeQOperatorGemm(model, activation_ranges);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_fp16";
    p.category = "quantization";
    p.description =
        "Converts every float32 weight (and, by default, every internal activat"
        "ion) to float16 -- no calibration data needed, since float16 is still "
        "a floating-point format, not an integer scheme. With keep_io_types (th"
        "e default true), the graph's own external input/output types stay floa"
        "t32 via boundary Cast nodes. See QuantizeFp16 in onnxsim.h.";
    p.options = {
        Opt("keep_io_types", PassOptionType::kBool, "true"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      const bool keep_io_types = a.GetBool("keep_io_types");
      auto result = QuantizeFp16(model, keep_io_types);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_bf16";
    p.category = "quantization";
    p.description =
        "Converts every float32 weight (and, by default, every internal activat"
        "ion) to bfloat16 -- the same calibration-free, whole-graph conversion "
        "as quantize_fp16 above, just to a different narrow floating-point form"
        "at (bfloat16 keeps float32's full exponent range, so there is no clamp"
        "ing concern). See QuantizeBf16 in onnxsim.h.";
    p.options = {
        Opt("keep_io_types", PassOptionType::kBool, "true"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      const bool keep_io_types = a.GetBool("keep_io_types");
      auto result = QuantizeBf16(model, keep_io_types);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "quantize_fp8";
    p.category = "quantization";
    p.description =
        "Converts every float32 weight (and, by default, every internal activat"
        "ion) to an 8-bit floating-point format -- the same calibration-free, w"
        "hole-graph conversion as quantize_fp16/quantize_bf16 above, just to a "
        "much narrower floating-point format.";
    p.options = {
        Opt("format", PassOptionType::kString, "\"e4m3\""),
        Opt("keep_io_types", PassOptionType::kBool, "true"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      const onnx::ModelProto& model = a.model(0);
      const std::string format = a.GetString("format");
      const bool keep_io_types = a.GetBool("keep_io_types");
      auto result = QuantizeFp8(model, format, keep_io_types);
      r.model = std::move(result);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  {
    PassInfo p;
    p.name = "apply_embedding_vocab_pruning";
    p.category = "pruning";
    p.description =
        "Prunes an embedding table (and a tied LM head, when present) down to "
        "an explicit set of token ids, remapping the token-id input through a "
        "Gather of the kept ids. Give exactly one of keep_token_ids / "
        "drop_token_ids. info: {matched, kept_token_ids, lm_head_pruned}. See "
        "ApplyEmbeddingVocabPruning in structured_pruning_entry.h.";
    p.options = {
        Opt("keep_token_ids", PassOptionType::kIntList, "null"),
        Opt("drop_token_ids", PassOptionType::kIntList, "null"),
        Opt("input_name", PassOptionType::kString, "null"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      auto result = ApplyEmbeddingVocabPruning(
          a.model(0), a.GetOptionalIntList("keep_token_ids"),
          a.GetOptionalIntList("drop_token_ids"),
          a.GetOptionalString("input_name"));
      r.info = EmbeddingVocabInfo(result);
      r.model = std::move(result.model);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "apply_embedding_vocab_magnitude_pruning";
    p.category = "pruning";
    p.description =
        "Importance-ranked variant of apply_embedding_vocab_pruning: drops the "
        "`sparsity` fraction of embedding rows with the smallest L2 norm, "
        "never "
        "dropping protect_token_ids. info: {matched, kept_token_ids, "
        "lm_head_pruned}. See ApplyEmbeddingVocabMagnitudePruning in "
        "structured_pruning_entry.h.";
    p.options = {
        OptFloat("sparsity", 0.5),
        Opt("protect_token_ids", PassOptionType::kIntList, "null"),
        Opt("input_name", PassOptionType::kString, "null"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      auto result = ApplyEmbeddingVocabMagnitudePruning(
          a.model(0), a.GetFloat("sparsity"),
          a.GetOptionalIntList("protect_token_ids"),
          a.GetOptionalString("input_name"));
      r.info = EmbeddingVocabInfo(result);
      r.model = std::move(result.model);
      return r;
    };
    RegisterPass(std::move(p));
  }
#endif  // ONNXSIM_HAS_NON_CORE_FEATURES
}

}  // namespace

void RegisterBuiltinPasses() {
  RegisterEntryPointPasses();
  RegisterPortedPasses();
  RegisterQuarkCalibPasses();
  RegisterNumericAnalysisPasses();
  RegisterQwenDrivePerceptionPasses();
  RegisterFusionPasses();
  RegisterGraphMiscPasses();
  RegisterQwenDrivePlanningPasses();
  RegisterZonotopePasses();
  RegisterRangeOptPasses();
  RegisterShapeCostPasses();
  RegisterFpErrorPasses();
  RegisterQuarkCompatPasses();
  RegisterGraphGradPasses();
  RegisterIntervalPasses();
  RegisterQuarkGraphsPasses();
  RegisterReconstructPasses();
  RegisterGgufReconstructPasses();
  RegisterFullQdqPasses();
  RegisterQuarkRotationPasses();
  RegisterQuarkQdqPasses();
  RegisterAnalysisChecksPasses();
  RegisterCalibCorrectionPasses();
  RegisterPartitionPasses();
  RegisterQuarkEqualizationPasses();
  RegisterQuarkToolsPasses();
  RegisterQuarkFusionsPasses();
  RegisterQuarkMiscPasses();
  RegisterQdqGraphPasses();
}

}  // namespace onnxsim
