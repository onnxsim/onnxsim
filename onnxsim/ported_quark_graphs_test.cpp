/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_quark_graphs.cpp: the NPU CNN rewrites (quark_npu.py),
 * the AutoMixprecision mixer (quark_mixing.py) and the preset graph builders
 * (quark_preset_graphs.py), directly and through the pass registry. Output
 * parity with the Python originals is checked in
 * tests/test_ported_quark_graphs.py.
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_quark_graphs.h"

#include <onnx/onnx_pb.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "json_lite.h"
#include "onnx/defs/parser.h"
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

void CheckThrows(const std::function<void()>& fn, const std::string& what) {
  try {
    fn();
  } catch (const std::exception&) {
    return;
  }
  Check(false, what + " (no exception)");
}

onnx::ModelProto Parse(const std::string& text) {
  onnx::ModelProto m;
  const auto status = onnx::OnnxParser::Parse(m, text.c_str());
  if (!status.IsOK()) {
    throw std::runtime_error("parse failed: " + status.ErrorMessage());
  }
  return m;
}

onnx::TensorProto FloatTensor(const std::string& name,
                              const std::vector<int64_t>& dims,
                              const std::vector<float>& v) {
  onnx::TensorProto t;
  t.set_name(name);
  t.set_data_type(onnx::TensorProto::FLOAT);
  for (int64_t d : dims) t.add_dims(d);
  t.set_raw_data(onnxsim::EncodeLE(v));
  return t;
}

const onnx::TensorProto* FindInit(const onnx::ModelProto& m,
                                  const std::string& name) {
  for (const auto& t : m.graph().initializer()) {
    if (t.name() == name) return &t;
  }
  return nullptr;
}

const onnx::NodeProto* FindNode(const onnx::ModelProto& m,
                                const std::string& name) {
  for (const auto& n : m.graph().node()) {
    if (n.name() == name) return &n;
  }
  return nullptr;
}

int CountOp(const onnx::ModelProto& m, const std::string& op) {
  int k = 0;
  for (const auto& n : m.graph().node()) k += n.op_type() == op;
  return k;
}

float FloatAttr(const onnx::NodeProto& n, const std::string& name) {
  for (const auto& a : n.attribute()) {
    if (a.name() == name) return a.f();
  }
  throw std::runtime_error("no attribute " + name);
}

std::vector<float> Floats(const onnx::TensorProto& t) {
  if (!t.raw_data().empty()) return onnxsim::DecodeLE<float>(t.raw_data());
  return {t.float_data().begin(), t.float_data().end()};
}

std::vector<int32_t> Int32s(const onnx::TensorProto& t) {
  if (!t.raw_data().empty()) return onnxsim::DecodeLE<int32_t>(t.raw_data());
  return {t.int32_data().begin(), t.int32_data().end()};
}

// LeakyRelu -> Sigmoid -> {Identity, GlobalAveragePool, AveragePool 3x3}.
onnx::ModelProto NpuModel() {
  return Parse(R"(<ir_version: 8, opset_import: ["" : 13]>
g (float[1,4,8,8] X) => (float[1,4,8,8] Y, float[1,4,1,1] Z, float[1,4,4,4] A) {
  L = LeakyRelu<alpha: float = 0.1>(X)
  S = Sigmoid(L)
  Y = Identity(S)
  Z = GlobalAveragePool(S)
  A = AveragePool<kernel_shape: ints = [3,3], strides: ints = [2,2],
                  pads: ints = [1,1,0,0]>(S)
})");
}

// Conv(W, B) -> Relu -> Add(., X), every node named.
onnx::ModelProto ConvModel() {
  auto m = Parse(R"(<ir_version: 8, opset_import: ["" : 13]>
g (float[1,2,4,4] X) => (float[1,2,4,4] Y) {
  [conv] C = Conv<kernel_shape: ints = [1,1]>(X, W, B)
  [relu] R = Relu(C)
  [add] Y = Add(R, X)
})");
  *m.mutable_graph()->add_initializer() =
      FloatTensor("W", {2, 2, 1, 1}, {0.5f, -0.25f, 1.0f, 2.0f});
  *m.mutable_graph()->add_initializer() = FloatTensor("B", {2}, {0.1f, -0.2f});
  return m;
}

void TestSimulateDpu() {
  onnxsim::DpuSimulateOptions o;
  o.value_info = false;
  const auto r = onnxsim::SimulateDpu(NpuModel(), o);
  const onnx::NodeProto* leaky = nullptr;
  for (const auto& n : r.graph().node()) {
    if (n.op_type() == "LeakyRelu") leaky = &n;
  }
  Check(leaky != nullptr && FloatAttr(*leaky, "alpha") == 0.1015625f,
        "LeakyRelu alpha becomes the DPU's 26/256");
  Check(CountOp(r, "Sigmoid") == 0 && CountOp(r, "HardSigmoid") == 1,
        "Sigmoid becomes HardSigmoid");
  Check(CountOp(r, "GlobalAveragePool") == 1,
        "an 8x8 GlobalAveragePool needs no correction");
  bool pool_scale = false;
  for (const auto& n : r.graph().node()) {
    if (n.op_type() == "Constant" && n.output(0) == "A_Scale") {
      pool_scale = Floats(n.attribute(0).t()) == std::vector<float>{0.984375f};
    }
  }
  Check(pool_scale, "a 3x3 AveragePool gets the DPU's 63/64 scale");

  onnxsim::DpuSimulateOptions keep = o;
  keep.unsimulated = {0};
  keep.sigmoid = false;
  const auto k = onnxsim::SimulateDpu(NpuModel(), keep);
  Check(FloatAttr(k.graph().node(0), "alpha") == 0.1f,
        "an unsimulated node keeps its alpha");
  Check(CountOp(k, "Sigmoid") == 1, "convert_sigmoid=false keeps Sigmoid");
}

void TestIntConstants() {
  onnxsim::IntConstantsOptions o;
  o.act_dtype = "bfloat16";
  const auto r = onnxsim::ApplyFakeQuantIntConstants(ConvModel(), o);
  const auto* ws = FindInit(r, "W_scale");
  Check(ws && Floats(*ws) == std::vector<float>{2.0f / 127.0f},
        "symmetric int8 weight scale max|W| / 127");
  const auto* bq = FindInit(r, "B_quantized");
  Check(bq && bq->data_type() == onnx::TensorProto::INT32 &&
            Int32s(*bq) == std::vector<int32_t>{6, -13},
        "int32 bias quantized with input_scale * weight_scale");
  const auto* bdq = FindNode(r, "B_DequantizeLinear");
  Check(bdq && bdq->domain() == "com.microsoft",
        "the int32 bias DQ is com.microsoft's");
  const auto* xq = FindNode(r, "X_QuantizeLinear");
  Check(xq && xq->op_type() == "ExtendedQuantizeLinear" &&
            xq->domain() == "com.amd.quark",
        "bfloat16 activations use Quark's extended Q/DQ");
  onnxsim::IntConstantsOptions bad = o;
  bad.act_dtype = "no_such_dtype";
  CheckThrows([&] { onnxsim::ApplyFakeQuantIntConstants(ConvModel(), bad); },
              "an unknown activation dtype is rejected");
}

void TestMixedBlock() {
  onnxsim::MixedBlockOptions o;
  o.block_dtype = "bfp16";
  const auto r = onnxsim::ApplyMixedBlockFormat(ConvModel(), o);
  const auto* wfn = FindNode(r, "W_DequantizeLinear_Mixed_fn");
  Check(wfn && wfn->op_type() == "BFPQuantizeDequantize" &&
            wfn->domain() == "com.amd.quark",
        "the weight gets a BFP node");
  const auto* conv = FindNode(r, "conv");
  Check(conv && conv->input(2) == "B", "the bias stays float");
  Check(FindNode(r, "X_add_1_add_additional_ExtendedQuantizeLinear") != nullptr,
        "dual_nodes adds the extra pair in front of the second reader");
}

void TestMixerAndBias() {
  onnxsim::IntConstantsOptions o;
  o.act_dtype = "bfloat16";
  const auto q = onnxsim::ApplyFakeQuantIntConstants(ConvModel(), o);
  // Quark's fake_calibration: [0, 1] for every non-constant tensor.
  std::string ranges = "{";
  std::set<std::string> seen;
  std::set<std::string> inits;
  for (const auto& t : q.graph().initializer()) inits.insert(t.name());
  for (const auto& n : q.graph().node()) {
    for (const auto* list : {&n.input(), &n.output()}) {
      for (const auto& x : *list) {
        if (x.empty() || inits.count(x) || !seen.insert(x).second) continue;
        ranges += (ranges.size() > 1 ? ", \"" : "\"") + x + "\": [0, 1]";
      }
    }
  }
  ranges += "}";
  const std::string opts =
      R"({"promotions": "[[\"conv\", {\"inputs\": [\"int8\", true, false], )"
      R"(\"weight\": [\"int8\", true, false], \"bias\": null, )"
      R"(\"outputs\": [\"int8\", true, false]}]]", "ranges": )" +
      ranges + "}";
  auto res = onnxsim::RunPass("quark_mixer", {q}, opts);
  Check(res.model.has_value(), "quark_mixer returns a model");
  const auto& info = res.info.AsObject();
  const auto& tensors = info.at("promoted_tensors").AsArray();
  Check(tensors.size() == 1 && tensors[0].AsString() == "X",
        "the conv's input is the promoted tensor");
  const auto& nodes = info.at("promoted_nodes").AsArray();
  Check(nodes.size() == 1 && nodes[0].AsString() == "conv",
        "the conv is the promoted node");
  const auto& mixed = *res.model;
  const auto* xq = FindNode(mixed, "X_QuantizeLinear");
  Check(xq && xq->op_type() == "QuantizeLinear" && xq->domain().empty(),
        "the input pair becomes a standard int8 Q/DQ");
  const auto* xs = FindInit(mixed, "X_scale");
  Check(xs && std::fabs(Floats(*xs)[0] - 1.0f / 127.0f) < 1e-7f,
        "the input scale comes from the [0, 1] range");

  onnxsim::RequantizeBiasOptions bo;
  const auto rq = onnxsim::RequantizeBiasesInt8(mixed, ConvModel(), bo);
  const auto* bdq = FindNode(rq, "B_DequantizeLinear");
  Check(
      bdq && bdq->domain().empty() && bdq->input(0) == "B_quantized_quantized",
      "the int32 bias becomes an int8 one");
  const auto* b8 = FindInit(rq, "B_quantized_quantized");
  Check(b8 && b8->data_type() == onnx::TensorProto::INT8,
        "the requantized bias is int8");

  const auto dp = onnxsim::DedicateQdqPairs(mixed, std::nullopt, std::nullopt);
  Check(
      FindNode(dp, "X_QuantizeLinear_1") && FindNode(dp, "X_QuantizeLinear_2"),
      "each reader of X gets its own Q/DQ pair");
  const auto* add = FindNode(dp, "add");
  Check(add && add->input(1) == "X_DequantizeLinear_Output_2",
        "the second reader reads its own pair");
}

void TestDedicateDqAndNames() {
  auto m = Parse(R"(<ir_version: 8, opset_import: ["" : 13]>
g (float[1,2,4,4] X) => (float[1,2,4,4] Y, float[1,2,4,4] Z)
  <float[2,2,1,1] W = {1, 1, 1, 1}, float Ws = {0.5}, int8 Wz = {0}> {
  [q] Wqo = QuantizeLinear(W, Ws, Wz)
  [dq] Wd = DequantizeLinear(Wqo, Ws, Wz)
  [c1] Y = Conv<kernel_shape: ints = [1,1]>(X, Wd)
  [c2] Z = Conv<kernel_shape: ints = [1,1]>(X, Wd)
})");
  const auto r = onnxsim::DedicateDqNodes(m);
  Check(r.graph().node_size() == 6, "a shared weight Q/DQ is copied");
  const auto* c2 = FindNode(r, "c2");
  Check(c2 && c2->input(1) == "Wd_1", "the second reader gets the copy");
  const auto* dq1 = FindNode(r, "dq_1");
  Check(dq1 && dq1->input(0) == "Wqo_1", "the copied DQ reads a copied Q");

  for (auto& n : *m.mutable_graph()->mutable_node()) n.clear_name();
  const auto named = onnxsim::WithNodeNames(m);
  Check(named.graph().node(0).name() == "QuantizeLinear_0" &&
            named.graph().node(3).name() == "Conv_3",
        "unnamed nodes are named <op>_<index>");
}

void TestRegistry() {
  for (const char* n :
       {"quark_simulate_dpu", "quark_adjust_quantize_info",
        "apply_npu_cnn_rewrites", "apply_extended_rewrites", "quark_mixer",
        "apply_fake_quant_int_constants", "apply_mixed_block_format",
        "requantize_biases_int8", "dedicate_qdq_pairs", "dedicate_dq_nodes",
        "quark_with_node_names"}) {
    Check(onnxsim::FindPass(n) != nullptr, std::string("registered ") + n);
  }
  auto sim = onnxsim::RunPass("quark_simulate_dpu", {NpuModel()},
                              R"({"convert_sigmoid": false})");
  Check(sim.model.has_value() && CountOp(*sim.model, "Sigmoid") == 1,
        "quark_simulate_dpu honours convert_sigmoid");
  auto ext = onnxsim::RunPass("apply_extended_rewrites", {NpuModel()},
                              R"({"convert_leaky_relu": true})");
  Check(ext.model.has_value() && CountOp(*ext.model, "Sigmoid") == 1 &&
            FloatAttr(ext.model->graph().node(0), "alpha") == 0.1015625f,
        "apply_extended_rewrites only runs the requested conversions");
  auto fq = onnxsim::RunPass("apply_fake_quant_int_constants", {ConvModel()},
                             R"({"act_dtype": "bfp16"})");
  Check(fq.model.has_value() && CountOp(*fq.model, "BFPQuantizeDequantize") > 0,
        "apply_fake_quant_int_constants with a block activation dtype");
  CheckThrows(
      [] {
        onnxsim::RunPass("apply_mixed_block_format", {ConvModel()},
                         R"({"block_dtype": "bfp16", "no_such_option": 1})");
      },
      "unknown options are rejected");
  auto rq = onnxsim::RunPass("requantize_biases_int8",
                             {ConvModel(), ConvModel()}, "");
  Check(rq.model.has_value(), "requantize_biases_int8 takes two models");
}

}  // namespace

int main() {
  onnxsim::ListPassNames();  // built-ins first
  if (onnxsim::FindPass("quark_mixer") == nullptr) {
    onnxsim::RegisterQuarkGraphsPasses();
  }
  const std::vector<std::pair<const char*, void (*)()>> tests = {
      {"SimulateDpu", TestSimulateDpu},
      {"IntConstants", TestIntConstants},
      {"MixedBlock", TestMixedBlock},
      {"MixerAndBias", TestMixerAndBias},
      {"DedicateDqAndNames", TestDedicateDqAndNames},
      {"Registry", TestRegistry},
  };
  for (const auto& [name, fn] : tests) {
    try {
      fn();
    } catch (const std::exception& e) {
      Check(false, std::string(name) + " threw: " + e.what());
    }
  }
  if (g_failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("ported_quark_graphs_test: all passed\n");
  return 0;
}
