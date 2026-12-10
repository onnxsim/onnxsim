/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_fusion.cpp: fusion_candidates, outline_residual_add_norm
 * and fusion_error_bound, directly and through the pass registry. Output
 * parity with the Python originals is checked in tests/test_ported_fusion.py.
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_fusion.h"

#include <onnx/onnx_pb.h>

#include <cmath>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "json_lite.h"
#include "onnx/defs/parser.h"
#include "pass_registry.h"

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

bool IsInt(const onnxsim::SymExpr& e, int64_t v) {
  return !e.is_symbolic() && e.to_int() == v;
}

void TestKernelTraffic() {
  // Add -> Relu is one kernel: reads a and b, writes y (3 * 256 bytes).
  const auto m = Parse(R"(
    <ir_version: 9, opset_import: ["" : 17]>
    g (float[64] a, float[64] b) => (float[64] y) {
      t = Add(a, b)
      y = Relu(t)
    })");
  Check(IsInt(onnxsim::fusion::KernelTraffic(m), 768), "elementwise kernel");
  // LayerNormalization reads its input twice.
  const auto ln = Parse(R"(
    <ir_version: 9, opset_import: ["" : 17]>
    g (float[4, 16] x, float[16] s) => (float[4, 16] y) {
      y = LayerNormalization(x, s)
    })");
  Check(IsInt(onnxsim::fusion::KernelTraffic(ln), 256 + 64 + 256 + 256),
        "multipass norm");
}

void TestCandidates() {
  using onnxsim::fusion::FusionCandidates;
  const auto chain = Parse(R"(
    <ir_version: 9, opset_import: ["" : 20]>
    g (float[64] a, float[64] b) => (float[64] y) {
      t1 = Add(a, b)
      t2 = Mul(t1, a)
      y = Sigmoid(t2)
    })");
  auto c = FusionCandidates(chain, nullptr);
  Check(c.size() == 1 && c[0].kind == "elementwise_chain", "one chain");
  if (c.size() == 1) {
    Check(c[0].op_types == std::vector<std::string>{"Add", "Mul", "Sigmoid"},
          "chain op types");
    Check(c[0].tensors == std::vector<std::string>{"t1", "t2"},
          "chain tensors");
    Check(c[0].bytes_saved && IsInt(*c[0].bytes_saved, 1024), "chain bytes");
  }

  const auto sym = Parse(R"(
    <ir_version: 9, opset_import: ["" : 20]>
    g (float[batch, 64] a, float[batch, 64] b) => (float[batch, 64] y) {
      t1 = Add(a, b)
      y = Relu(t1)
    })");
  c = FusionCandidates(sym, nullptr);
  Check(c.size() == 1 && c[0].bytes_saved && c[0].bytes_saved->is_symbolic(),
        "symbolic saving");
  if (c.size() == 1 && c[0].bytes_saved) {
    const auto& terms = c[0].bytes_saved->terms();
    Check(terms.size() == 1 && terms.begin()->second == 512 &&
              terms.begin()->first == std::vector<std::string>{"batch"},
          "512*batch");
  }

  // A residual sum read only by the norm saves its write and both reads; a
  // sum that is also a graph output saves only the two reads.
  const auto res = Parse(R"(
    <ir_version: 9, opset_import: ["" : 20]>
    g (float[2, 8] x, float[2, 8] skip, float[8] s) => (float[2, 8] y) {
      sum = Add(x, skip)
      y = LayerNormalization(sum, s)
    })");
  c = FusionCandidates(res, nullptr);
  Check(c.size() == 1 && c[0].kind == "residual_add_norm" && c[0].bytes_saved &&
            IsInt(*c[0].bytes_saved, 3 * 64),
        "residual add norm");
  const auto shared = Parse(R"(
    <ir_version: 9, opset_import: ["" : 20]>
    g (float[2, 8] c, float[2, 8] x, bool[2, 8] m) => (float[2, 8] y,
                                                       float[2, 8] w) {
      w = Where(m, c, x)
      y = Softmax(w)
    })");
  c = FusionCandidates(shared, nullptr);
  Check(c.size() == 1 && c[0].kind == "masked_softmax" && c[0].bytes_saved &&
            IsInt(*c[0].bytes_saved, 2 * 64),
        "masked softmax, materialized");

  // Without an executor a GridSample is not measured, with a note.
  const auto gs = Parse(R"(
    <ir_version: 10, opset_import: ["" : 20]>
    g (float[1, 2, 4, 4] X, float[1, 3, 3, 2] grid) => (float[1, 2, 3, 3] Y) {
      Y = GridSample(X, grid)
    })");
  std::vector<std::string> notes;
  c = FusionCandidates(gs, nullptr, &notes);
  Check(c.empty() && notes.size() == 1, "gridsample without executor");
}

void TestOutline() {
  using onnxsim::fusion::OutlineResidualAddNorm;
  const std::string text = R"(
    <ir_version: 9, opset_import: ["" : 17]>
    g (float[2, 4, 8] x, float[2, 4, 8] skip, float[8] s, float[8] b)
        => (float[2, 4, 8] y) {
      sum = Add(x, skip)
      y = LayerNormalization<epsilon = 1e-5>(sum, s, b)
    })";
  const auto m = Parse(text);
  auto r = OutlineResidualAddNorm(m);
  // The sum (256 bytes) is written once and read twice by the norm.
  Check(r.saved_bytes.size() == 1 && IsInt(r.saved_bytes[0], 3 * 256),
        "measured saving");
  Check(r.model.functions_size() == 1 &&
            r.model.functions(0).name() == "ResidualAddNorm_0" &&
            r.model.functions(0).domain() == onnxsim::fusion::kLocalDomain,
        "one local function");
  Check(r.model.graph().node_size() == 1 &&
            r.model.graph().node(0).op_type() == "ResidualAddNorm_0" &&
            r.model.graph().node(0).input_size() == 4,
        "one call node with the bias");
  const auto& body = r.model.functions(0).node(1);
  Check(body.attribute_size() == 1 && body.attribute(0).name() == "epsilon",
        "norm attributes copied");
  bool has_local = false;
  for (const auto& o : r.model.opset_import())
    has_local = has_local || o.domain() == onnxsim::fusion::kLocalDomain;
  Check(has_local, "local opset import");

  // The threshold gates on the measured saving.
  r = OutlineResidualAddNorm(m, 3 * 256 + 1);
  Check(r.saved_bytes.empty() && r.model.functions_size() == 0,
        "threshold above the saving");

  // A non-last-axis norm has no fused target unless the gate is off.
  const auto axis1 = Parse(R"(
    <ir_version: 9, opset_import: ["" : 17]>
    g (float[2, 4, 8] x, float[2, 4, 8] skip, float[4, 8] s)
        => (float[2, 4, 8] y) {
      sum = Add(x, skip)
      y = LayerNormalization<axis = 1>(sum, s)
    })");
  Check(OutlineResidualAddNorm(axis1).saved_bytes.empty(), "axis gate");
  Check(OutlineResidualAddNorm(axis1, 0, false).saved_bytes.size() == 1,
        "axis gate off");

  // A symbolic saving that cannot be compared is an error.
  const auto sym = Parse(R"(
    <ir_version: 9, opset_import: ["" : 17]>
    g (float[n, 4, 8] x, float[n, 4, 8] skip, float[8] s)
        => (float[n, 4, 8] y) {
      sum = Add(x, skip)
      y = LayerNormalization(sum, s)
    })");
  r = OutlineResidualAddNorm(sym, 0, false);
  Check(r.saved_bytes.size() == 1 && r.saved_bytes[0].is_symbolic(),
        "symbolic saving");
  Check(OutlineResidualAddNorm(sym, 100, false).saved_bytes.size() == 1,
        "every n >= 1 clears 100 bytes");
  CheckThrows([&] { OutlineResidualAddNorm(sym, 100000, false); },
              "cannot determine", "undecidable symbolic gate");

  auto no_opset = m;
  no_opset.mutable_opset_import(0)->set_domain("other");
  CheckThrows([&] { OutlineResidualAddNorm(no_opset); }, "no default ONNX",
              "no default opset");
}

void AddRange(onnx::ModelProto* m, const std::string& name, double lo,
              double hi) {
  auto* p = m->add_metadata_props();
  p->set_key("onnxsim.range." + name);
  p->set_value("{\"min\": " + std::to_string(lo) +
               ", \"max\": " + std::to_string(hi) + "}");
}

void TestErrorBound() {
  using onnxsim::fusion::FusionErrorBound;
  // (x * 3) * 0.1 folded to x * 0.3 (stored in fp32).
  auto orig = Parse(R"(
    <ir_version: 8, opset_import: ["" : 15]>
    g (float[4] x) => (float[4] y) <float a = {3.0}, float b = {0.1}> {
      t = Mul(x, a)
      y = Mul(t, b)
    })");
  auto fused = Parse(R"(
    <ir_version: 8, opset_import: ["" : 15]>
    g (float[4] x) => (float[4] y) <float c = {0.3}> {
      y = Mul(x, c)
    })");
  auto unbounded = FusionErrorBound(orig, fused);
  Check(std::isinf(unbounded.worst_absolute), "no box: unbounded");
  AddRange(&orig, "x", -1.0, 1.0);
  AddRange(&fused, "x", -1.0, 1.0);
  const auto b = FusionErrorBound(orig, fused);
  Check(b.output_order == std::vector<std::string>{"y"}, "output order");
  Check(std::isfinite(b.worst_absolute) && b.worst_absolute > 0 &&
            b.worst_absolute < 1e-5,
        "finite, small bound");
  const auto& y = b.outputs.at("y");
  Check(
      y.absolute == y.real_difference + y.roundoff_original + y.roundoff_fused,
      "absolute is the sum of its parts");
  Check(std::isfinite(y.ulps) && y.ulps > 0, "ulps");
  Check(b.worst_ulps == y.ulps, "worst ulps");
  const auto half = FusionErrorBound(orig, fused, "fp16");
  Check(half.worst_absolute > b.worst_absolute, "fp16 is looser");

  CheckThrows([&] { FusionErrorBound(orig, fused, "fp64"); },
              "unknown precision 'fp64'", "unknown precision");
  auto renamed = fused;
  renamed.mutable_graph()->mutable_output(0)->set_name("z");
  renamed.mutable_graph()->mutable_node(0)->set_output(0, "z");
  CheckThrows([&] { FusionErrorBound(orig, renamed); },
              "graph outputs differ: ['y'] vs ['z']", "outputs differ");
}

void TestRegistry() {
  const auto m = Parse(R"(
    <ir_version: 9, opset_import: ["" : 17]>
    g (float[2, 4, 8] x, float[2, 4, 8] skip, float[8] s)
        => (float[2, 4, 8] y) {
      sum = Add(x, skip)
      y = LayerNormalization(sum, s)
    })");
  auto r = onnxsim::RunPass("outline_residual_add_norm", {m},
                            R"({"min_bytes_saved": 0})");
  Check(r.model.has_value() && r.model->functions_size() == 1,
        "registry outline model");
  Check(r.info.Dump() == R"({"saved_bytes":[[[768,[]]]]})",
        "registry outline info: " + r.info.Dump());

  r = onnxsim::RunPass("fusion_candidates", {m});
  Check(!r.model.has_value(), "candidates: analysis only");
  const auto& cands = r.info.AsObject().at("candidates").AsArray();
  Check(cands.size() == 1 &&
            cands[0].AsObject().at("kind").AsString() == "residual_add_norm",
        "registry candidates");

  auto orig = Parse(R"(
    <ir_version: 8, opset_import: ["" : 15]>
    g (float[2] x) => (float[2] y) {
      y = Relu(x)
    })");
  r = onnxsim::RunPass("fusion_error_bound", {orig, orig},
                       R"({"precision": "fp32"})");
  const auto& info = r.info.AsObject();
  // No box: the result is still reported, output by output.
  Check(info.at("output_order").AsArray().size() == 1, "registry error order");
  Check(info.count("worst_absolute") == 1 && info.count("notes") == 1,
        "registry error info");
}

}  // namespace

int main() {
  onnxsim::ListPassNames();
  if (onnxsim::FindPass("outline_residual_add_norm") == nullptr)
    onnxsim::RegisterFusionPasses();
  TestKernelTraffic();
  TestCandidates();
  TestOutline();
  TestErrorBound();
  TestRegistry();
  if (g_failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("ported_fusion_test: OK\n");
  return 0;
}
