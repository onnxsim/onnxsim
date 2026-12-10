/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_graph_misc.cpp: grid_sample_plan, rfs_gradient,
 * apply_deepseek_fp8_w8a8 and onnxnet_chain_slim, directly and through the
 * pass registry. Output parity with the Python originals is checked in
 * tests/test_ported_graph_misc.py.
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_graph_misc.h"

#include <onnx/onnx_pb.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "json_lite.h"
#include "onnx/defs/parser.h"
#include "pass_registry.h"
#include "qat_graph_builder.h"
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
                              const std::vector<float>& values) {
  onnx::TensorProto t;
  t.set_name(name);
  t.set_data_type(onnx::TensorProto::FLOAT);
  for (int64_t d : dims) t.add_dims(d);
  t.set_raw_data(onnxsim::EncodeLE(values));
  return t;
}

const onnx::TensorProto* FindInit(const onnx::ModelProto& m,
                                  const std::string& name) {
  for (const auto& t : m.graph().initializer()) {
    if (t.name() == name) return &t;
  }
  return nullptr;
}

void TestFp8RoundTrip() {
  using onnxsim::Fp8E4M3FNRoundTripF64;
  Check(Fp8E4M3FNRoundTripF64(448.0) == 448.0, "fp8: max");
  Check(Fp8E4M3FNRoundTripF64(1.0) == 1.0, "fp8: one");
  // 1.0625 is halfway between 1.0 and 1.125: ties to even (1.0).
  Check(Fp8E4M3FNRoundTripF64(1.0625) == 1.0, "fp8: tie to even down");
  // 1.1875 is halfway between 1.125 and 1.25: ties to even (1.25).
  Check(Fp8E4M3FNRoundTripF64(1.1875) == 1.25, "fp8: tie to even up");
  Check(Fp8E4M3FNRoundTripF64(1.0625000001) == 1.125, "fp8: above tie");
  // Smallest subnormal 2^-9; half of it rounds to (signed) zero.
  Check(Fp8E4M3FNRoundTripF64(std::ldexp(1.0, -9)) == std::ldexp(1.0, -9),
        "fp8: smallest subnormal");
  const double z = Fp8E4M3FNRoundTripF64(-std::ldexp(1.0, -10));
  Check(z == 0.0 && std::signbit(z), "fp8: -tiny -> -0");
  Check(Fp8E4M3FNRoundTripF64(-300.0) == -288.0, "fp8: -300 -> -288");
  Check(std::isnan(
            Fp8E4M3FNRoundTripF64(std::numeric_limits<double>::quiet_NaN())),
        "fp8: NaN");
}

void TestGridSamplePlan() {
  // 1x1x2x2 input, one output point at the centre: bilinear, 4 taps of 1/4.
  auto plan = onnxsim::GridSamplePlan({1, 1, 2, 2}, {1, 1, 1, 2}, {0.f, 0.f});
  Check(plan.size() == 4, "grid: 4 taps");
  float total = 0.0f;
  for (const auto& t : plan) {
    Check(t.gather_weight.size() == 1 && t.gather_weight[0] == 0.25f,
          "grid: centre weight 1/4");
    total += t.gather_weight[0];
  }
  Check(total == 1.0f, "grid: weights sum to 1");
  // Corner (0, 0) of the first tap: floor(((0 + 1) * 2 - 1) / 2) = 0.
  Check(plan[0].indices == std::vector<int32_t>({0, 0, 0}), "grid: tap0 idx");
  Check(plan[3].indices == std::vector<int32_t>({0, 1, 1}), "grid: tap3 idx");
  // Out of range under zeros: invalid, clamped index.
  auto far = onnxsim::GridSamplePlan({1, 1, 2, 2}, {1, 1, 1, 2}, {5.f, 5.f},
                                     "nearest", "zeros");
  Check(far.size() == 1 && far[0].valid[0] == 0, "grid: far invalid");
  Check(far[0].indices == std::vector<int32_t>({0, 1, 1}), "grid: clamped");
  auto border = onnxsim::GridSamplePlan({1, 1, 2, 2}, {1, 1, 1, 2}, {5.f, 5.f},
                                        "nearest", "border");
  Check(border[0].valid[0] == 1, "grid: border always valid");
  // 3-D trilinear: 8 taps.
  Check(
      onnxsim::GridSamplePlan({1, 1, 2, 2, 2}, {1, 1, 1, 1, 3}, {0.f, 0.f, 0.f})
              .size() == 8,
      "grid: 8 taps in 3-D");
  CheckThrows(
      [] {
        onnxsim::GridSamplePlan({1, 1, 4, 4}, {1, 2, 2, 2},
                                std::vector<float>(8), "bicubic");
      },
      "mode", "grid: bad mode");
  CheckThrows(
      [] {
        onnxsim::GridSamplePlan({1, 1, 4, 4}, {1, 2, 2, 2},
                                std::vector<float>(8), "bilinear",
                                "reflection");
      },
      "padding_mode", "grid: bad padding");
  CheckThrows([] { onnxsim::GridSamplePlan({1, 1, 4}, {1, 2, 1}, {0.f, 0.f}); },
              "2-D/3-D", "grid: bad rank");

  // Through the registry, on a model.
  onnx::ModelProto m = Parse(R"(
    <ir_version: 9, opset_import: ["": 16]>
    g (float[1,1,2,2] x) => (float[1,1,1,1] y) {
      y = GridSample<mode="bilinear", padding_mode="zeros">(x, grid)
    })");
  *m.mutable_graph()->add_initializer() =
      FloatTensor("grid", {1, 1, 1, 2}, {0.f, 0.f});
  auto r = onnxsim::RunPass("grid_sample_plan", {m});
  Check(r.model.has_value() && r.info.AsObject().at("num_taps").AsInt() == 4,
        "grid pass: 4 taps");
  const auto* w = FindInit(*r.model, "tap2_gather_weight");
  Check(w != nullptr && onnxsim::DecodeLE<float>(w->raw_data()) ==
                            std::vector<float>({0.25f}),
        "grid pass: weight tensor");
  const auto* idx = FindInit(*r.model, "tap1_indices");
  Check(idx != nullptr && idx->dims_size() == 3 && idx->dims(2) == 3,
        "grid pass: indices dims");
}

void TestRfs() {
  GraphBuilder b("t_");
  const std::string out = onnxsim::EmitRfsGradient(b, "x", "xq", 0.1);
  Check(out == "t_div_31", "rfs: output name " + out);
  bool has_cos = false;
  for (const auto& n : b.nodes()) has_cos = has_cos || n.op_type() == "Cos";
  Check(!has_cos, "rfs: no Cos");
  GraphBuilder bn("t_");
  const std::string nout =
      onnxsim::EmitRfsGradient(bn, "x", "xq", 0.1, /*normalized=*/true);
  Check(bn.nodes().back().op_type() == "Div" &&
            bn.nodes()[bn.nodes().size() - 2].op_type() == "ReduceMean",
        "rfs: normalized ends in ReduceMean, Div");
  Check(nout == "t_div_33", "rfs: normalized output " + nout);
  CheckThrows(
      [] {
        GraphBuilder bb;
        onnxsim::EmitRfsGradient(bb, "x", "q", 0.3);
      },
      "rfs_amplitude must be in", "rfs: bad amplitude");

  // Through the registry, resuming a builder with an interned 1.0.
  auto r = onnxsim::RunPass(
      "rfs_gradient", std::vector<onnx::ModelProto>{},
      R"({"x": "x", "x_q": "q", "amplitude": 0.1, "prefix": "p_",
          "counter": 7, "shared_const_values": [1.0],
          "shared_const_names": ["p_one_3"]})");
  Check(r.info.AsObject().at("counter").AsInt() > 7,
        "rfs pass: counter advanced");
  bool reuses_one = false;
  for (const auto& n : r.model->graph().node()) {
    for (const auto& i : n.input()) reuses_one = reuses_one || i == "p_one_3";
  }
  Check(reuses_one, "rfs pass: reuses the interned 1.0");
  for (const auto& n : r.model->graph().node()) {
    Check(n.has_domain() && n.domain().empty(), "rfs pass: explicit domain");
  }
}

void TestDeepSeek() {
  const std::string text = R"(
    <ir_version: 9, opset_import: ["": 19]>
    g (float[2,4] X) => (float[2,2] Y) {
      Y = MatMul(X, W)
    })";
  onnx::ModelProto m = Parse(text);
  *m.mutable_graph()->add_initializer() =
      FloatTensor("W", {4, 2}, {1.f, -2.f, 3.f, 0.1f, 0.f, 448.f, 7.f, -1e-3f});
  bool changed = false;
  auto out = onnxsim::ApplyDeepSeekFp8W8A8(m, 2, 2, {}, &changed);
  Check(changed, "deepseek: changed");
  const auto* w = FindInit(out, "W_deepseek_fp8");
  Check(w != nullptr, "deepseek: new weight");
  // 11 nodes: the 10-node activation round trip, then the MatMul.
  Check(out.graph().node_size() == 11, "deepseek: node count");
  Check(out.graph().node(10).op_type() == "MatMul" &&
            out.graph().node(10).input(0) == "Y_deepseek_fp8_dequant_flat" &&
            out.graph().node(10).input(1) == "W_deepseek_fp8",
        "deepseek: MatMul rewired");
  Check(out.graph().node(0).name() == "Y_deepseek_fp8_grouped_node",
        "deepseek: node names");
  // Block [n0..1] x [k0..1] of the logical [N, K] view holds 1, 3, -2, 0.1:
  // scale 3 / 448; 1 * 448 / 3 = 149.33 -> 144 (quantum 16) -> 144 * 3/448.
  const auto wq = onnxsim::DecodeLE<float>(w->raw_data());
  Check(wq[0] == static_cast<float>(144.0 * (3.0 / 448.0)),
        "deepseek: block value");
  Check(wq[2] == 3.0f, "deepseek: block max exact");

  // Below opset 19: unchanged.
  onnx::ModelProto old = m;
  old.mutable_opset_import(0)->set_version(18);
  auto same = onnxsim::ApplyDeepSeekFp8W8A8(old, 128, 128, {}, &changed);
  Check(!changed && same.SerializeAsString() == old.SerializeAsString(),
        "deepseek: opset 18 unchanged");
  // Skipped weight / non-dividing group: weight only.
  auto skipped = onnxsim::ApplyDeepSeekFp8W8A8(m, 128, 128, {"W"}, &changed);
  Check(!changed, "deepseek: skip_names");
  auto ragged = onnxsim::ApplyDeepSeekFp8W8A8(m, 128, 3, {}, &changed);
  Check(changed && ragged.graph().node_size() == 1 &&
            ragged.graph().initializer_size() == 2,
        "deepseek: K % group != 0 is weight-only");
  CheckThrows([&] { onnxsim::ApplyDeepSeekFp8W8A8(m, 0, 128); }, "positive",
              "deepseek: zero block");
  auto r = onnxsim::RunPass("apply_deepseek_fp8_w8a8", {m},
                            R"({"weight_block_size": 2, "act_group_size": 2})");
  Check(r.model->SerializeAsString() == out.SerializeAsString() &&
            r.info.AsObject().at("changed").AsBool(),
        "deepseek: registry matches");
}

void TestOnnxNet() {
  onnx::ModelProto m = Parse(R"(
    <ir_version: 8, opset_import: ["": 17]>
    g (float[1,8] X) => (float[1,4] Y) {
      A = Gemm<transB=1>(X, W1, B1)
      R = Relu(A)
      Y = Gemm<transB=1>(R, W2, B2)
    })");
  *m.mutable_graph()->add_initializer() =
      FloatTensor("W1", {16, 8}, std::vector<float>(128));
  *m.mutable_graph()->add_initializer() =
      FloatTensor("B1", {16}, std::vector<float>(16));
  *m.mutable_graph()->add_initializer() =
      FloatTensor("W2", {4, 16}, std::vector<float>(64));
  *m.mutable_graph()->add_initializer() =
      FloatTensor("B2", {4}, std::vector<float>(4));
  const std::string text = onnxsim::OnnxNetChainSlim(m);
  // A Gemm with no node-produced input is a "branch point" upstream (it has
  // not exactly one), so it closes as Value1 and the Relu starts afresh.
  Check(text ==
            "Gemm(1x8, Param[16,8], Param[16]) --> Value1:1x16\n"
            "Relu(Value1) --> Gemm(prev, Param[4,16], Param[4]) --> Out",
        "onnxnet: chain_slim \"" + text + "\"");
  const std::string base = onnxsim::OnnxNetChainSlim(m, true);
  Check(base == "Gemm --> Value\nRelu --> Gemm --> Out",
        "onnxnet: chain_slim_base \"" + base + "\"");

  onnx::ModelProto branch = Parse(R"(
    <ir_version: 8, opset_import: ["": 17]>
    g (float[1,3,8,8] X) => (float[1,3,8,8] Y) {
      C = Conv<kernel_shape=[3,3], pads=[1,1,1,1]>(X, Wc)
      R = Relu(C)
      Y = Add(R, X)
    })");
  *branch.mutable_graph()->add_initializer() =
      FloatTensor("Wc", {3, 3, 3, 3}, std::vector<float>(81));
  const std::string bt = onnxsim::OnnxNetChainSlim(branch);
  Check(bt ==
            "Conv(1x3x8x8, Param[3,3,3,3])(kernel_shape=3,pads=1) --> "
            "Value1:1x3x8x8\nRelu(Value1) --> Add(prev, 1x3x8x8) --> Out",
        "onnxnet: branch \"" + bt + "\"");
  auto r = onnxsim::RunPass("onnxnet_chain_slim", {m},
                            R"({"mode": "chain_slim_base"})");
  Check(!r.model.has_value() && r.info.AsObject().at("text").AsString() == base,
        "onnxnet: registry");
  CheckThrows(
      [&] { onnxsim::RunPass("onnxnet_chain_slim", {m}, R"({"mode": "x"})"); },
      "mode", "onnxnet: bad mode");
}

}  // namespace

int main() {
  onnxsim::ListPassNames();
  if (onnxsim::FindPass("onnxnet_chain_slim") == nullptr) {
    onnxsim::RegisterGraphMiscPasses();
  }
  const auto run = [](const char* name, void (*fn)()) {
    try {
      fn();
    } catch (const std::exception& e) {
      Check(false, std::string(name) + " threw: " + e.what());
    }
  };
  run("fp8", TestFp8RoundTrip);
  run("grid", TestGridSamplePlan);
  run("rfs", TestRfs);
  run("deepseek", TestDeepSeek);
  run("onnxnet", TestOnnxNet);
  if (g_failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("ported_graph_misc_test: all passed\n");
  return 0;
}
