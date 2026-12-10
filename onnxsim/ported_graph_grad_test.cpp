/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_graph_grad.cpp: the ported Python-only and multi-output
 * gradient rules, and the graph_grad_* / qat_* passes, directly and through
 * the pass registry. Byte parity with the Python originals is checked in
 * tests/test_ported_graph_grad.py.
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_graph_grad.h"

#include <onnx/onnx_pb.h>

#include <cstdio>
#include <functional>
#include <map>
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

// The slice model for a graph body: inputs/outputs typed, so their shapes
// reach the pass; intermediate shapes via value_info entries the text
// declares itself.
onnx::ModelProto Slice(const std::string& graph) {
  return Parse("<ir_version: 8, opset_import: [\"\" : 17]> " + graph);
}

std::vector<std::string> OpTypes(const onnx::ModelProto& m) {
  std::vector<std::string> ops;
  for (const auto& n : m.graph().node()) ops.push_back(n.op_type());
  return ops;
}

const onnx::TensorProto* Init(const onnx::ModelProto& m,
                              const std::string& name) {
  for (const auto& t : m.graph().initializer()) {
    if (t.name() == name) return &t;
  }
  return nullptr;
}

std::vector<float> Floats(const onnx::TensorProto& t) {
  return onnxsim::DecodeLE<float>(t.raw_data());
}

std::string Grad(const onnxsim::PassResult& r, const std::string& target) {
  for (const auto& pair : r.info.AsObject().at("gradients").AsArray()) {
    if (pair.AsArray()[0].AsString() == target) {
      return pair.AsArray()[1].AsString();
    }
  }
  return "";
}

onnxsim::PassResult Backward(const onnx::ModelProto& slice,
                             const std::string& seed, const std::string& g,
                             const std::vector<std::string>& targets,
                             const std::string& extra = "") {
  std::string t = "[";
  for (size_t i = 0; i < targets.size(); ++i) {
    t += (i ? ",\"" : "\"") + targets[i] + "\"";
  }
  t += "]";
  return onnxsim::RunPass("graph_grad_build_backward", {slice},
                          "{\"grad_outputs\": [[\"" + seed + "\", \"" + g +
                              "\"]], \"targets\": " + t + extra + "}");
}

void TestLeakyRelu() {
  const auto slice = Slice(R"(
    g (float[2, 3] X) => (float[2, 3] Y) { Y = LeakyRelu <alpha = 0.25> (X) })");
  const auto r = Backward(slice, "Y", "gY", {"X"}, ", \"prefix\": \"bw_\"");
  const auto& m = *r.model;
  Check(OpTypes(m) == std::vector<std::string>(
                          {"Greater", "Cast", "Sub", "Mul", "Add", "Mul"}),
        "LeakyRelu emits Greater, Cast, Sub, Mul, Add, Mul");
  Check(m.graph().node(0).input(1) == "bw_leaky_zero_1",
        "LeakyRelu numbering starts at the resumed counter + 1");
  Check(m.graph().node(0).has_domain() && m.graph().node(0).domain().empty(),
        "every delta node carries an explicit empty domain");
  const auto* alpha = Init(m, "bw_leaky_alpha_6");
  Check(alpha != nullptr && Floats(*alpha) == std::vector<float>({0.25f}),
        "LeakyRelu alpha initializer");
  Check(Grad(r, "X") == "bw_mul_9", "LeakyRelu gradient name");
  Check(r.info.AsObject().at("counter").AsInt() == 9, "counter advanced");
}

void TestCounterResume() {
  const auto slice = Slice(R"(
    g (float[4] X) => (float[4] Y) { Y = Softplus (X) })");
  const auto r = Backward(slice, "Y", "gY", {"X"}, ", \"counter\": 41");
  Check(OpTypes(*r.model) ==
            std::vector<std::string>({"Neg", "Exp", "Add", "Div"}),
        "Softplus emits Neg, Exp, Add, Div");
  Check(r.model->graph().node(0).output(0) == "neg_42",
        "numbering resumes after counter");
  Check(Grad(r, "X") == "div_46", "Softplus gradient name");
}

void TestGlobalAveragePool() {
  const auto slice = Slice(R"(
    g (float[1, 2, 2, 5] X) => (float[1, 2, 1, 1] Y) {
      Y = GlobalAveragePool (X)
    })");
  const auto r = Backward(slice, "Y", "gY", {"X"});
  const auto* scale = Init(*r.model, "global_avg_pool_scale_1");
  Check(scale != nullptr && scale->dims_size() == 4 && scale->dims(3) == 5,
        "GlobalAveragePool scale shape (1, 1, 2, 5)");
  if (scale != nullptr) {
    const auto v = Floats(*scale);
    Check(v.size() == 10 && v[0] == static_cast<float>(1.0 / 10.0),
          "GlobalAveragePool scale is 1/N rounded once to float32");
  }
}

void TestSplitAndDropout() {
  const auto slice = Slice(R"(
    g (float[2, 5] X) => (float[2, 2] A, float[2, 3] B) <float[2, 2] a, float[2, 3] b, float[2, 5] d> {
      d = Dropout (X)
      a, b = Split <axis = 1> (d)
      A = Neg (a)
      B = Neg (b)
    })");
  // Only the second Split output carries a gradient.
  const auto r = Backward(slice, "B", "gB", {"X"});
  const auto ops = OpTypes(*r.model);
  bool matmul = false;
  for (const auto& op : ops) matmul = matmul || op == "MatMul";
  Check(matmul, "Split's adjoint is a MatMul against a selection matrix");
  const onnx::TensorProto* sel = nullptr;
  for (const auto& t : r.model->graph().initializer()) {
    if (t.name().rfind("split_sel", 0) == 0) sel = &t;
  }
  Check(sel != nullptr && sel->dims(0) == 3 && sel->dims(1) == 5,
        "selection matrix is (k_i, N)");
  if (sel != nullptr) {
    const auto v = Floats(*sel);
    // Row r selects column offset (2) + r.
    Check(v[2] == 1.0f && v[5 + 3] == 1.0f && v[10 + 4] == 1.0f && v[0] == 0.0f,
          "selection matrix places rows at offset 2");
  }
  Check(!Grad(r, "X").empty(), "Dropout passes the gradient through");
}

void TestRefusals() {
  CheckThrows(
      [] {
        Backward(Slice(R"(
          g (float[2, 3] X, float[3] S) => (float[2, 3] Y) { Y = PRelu (X, S) })"),
                 "Y", "gY", {"X"});
      },
      "UnsupportedOpError: PRelu currently requires a scalar (size-one) slope",
      "PRelu with a vector slope is refused, with the marker");
  CheckThrows(
      [] {
        Backward(Slice(R"(
          g (float[2] X) => (float[2] Y) <bool tm = {1}> { Y = Dropout (X, , tm) })"),
                 "Y", "gY", {"X"});
      },
      "Dropout training_mode must be scalar false",
      "Dropout in training mode is refused");
  CheckThrows(
      [] {
        Backward(Slice(R"(
          g (float[2] X) => (float[2] Y) { Y = Sin (X) })"),
                 "Y", "gY", {"X"});
      },
      "UnsupportedOpError: no gradient rule for op type 'Sin'",
      "an op without a rule is refused");
  CheckThrows(
      [] {
        Backward(Slice(R"(
          g (float[N] X) => (float[N] Y) { Y = Relu (X) })"),
                 "Y", "gY", {"X"});
      },
      "symbolic", "a symbolic dimension is refused");
  CheckThrows(
      [] {
        Backward(Slice(R"(
          g (float[2] X) => (float[2] Y) { Y = Elu (X) })"),
                 "Y", "gY", {"Z"});
      },
      "no gradient reaches 'Z'", "an unreachable target is refused");
}

void TestRuleSets() {
  const auto slice = Slice(R"(
    g (float[2] X) => (float[2] Y) { Y = Elu (X) })");
  CheckThrows(
      [&] { Backward(slice, "Y", "gY", {"X"}, ", \"rules\": \"supported\""); },
      "no gradient rule for op type 'Elu'",
      "rules=supported is SUPPORTED_OPS only");
  const auto add = Slice(R"(
    g (float[2] X, float[2] W) => (float[2] Y) { Y = Add (X, W) })");
  const auto templated = Backward(add, "Y", "gY", {"W"});
  const auto hand =
      Backward(add, "Y", "gY", {"W"}, ", \"rules\": \"hand_written\"");
  Check(templated.model->functions_size() == 1,
        "templated Add calls the GradAdd function");
  Check(
      hand.model->functions_size() == 0 && hand.model->graph().node_size() == 0,
      "hand-written Add is a pure alias");
}

void TestAdamAndSgd() {
  auto r = onnxsim::RunPass(
      "qat_adam_update", std::vector<onnx::ModelProto>{},
      R"({"param": "p", "grad": "g", "m": "m", "v": "v", "lr": "lr",
          "m_correction": "mc", "v_correction": "vc", "counter": 3,
          "shared_const_values": [0.8999999761581421],
          "shared_const_names": ["my_beta1"]})");
  const auto& outs = r.info.AsObject().at("outputs").AsArray();
  Check(outs.size() == 3, "adam returns three outputs");
  bool reused = false;
  for (const auto& n : r.model->graph().node()) {
    for (const auto& in : n.input()) reused = reused || in == "my_beta1";
  }
  Check(reused, "adam reuses an already-interned beta1");
  Check(Init(*r.model, "beta1_4") == nullptr,
        "no duplicate beta1 initializer is created");
  const auto& shared = r.info.AsObject().at("shared_consts").AsArray();
  Check(shared.size() == 4, "beta2, 1-beta1, 1-beta2 and eps newly interned");
  Check(r.info.AsObject().at("counter").AsInt() == 3 + 4 + 14,
        "adam numbering: 4 new constants and 14 nodes after counter 3");

  r = onnxsim::RunPass("qat_sgd_momentum_update",
                       std::vector<onnx::ModelProto>{},
                       R"({"param": "p", "grad": "g", "mom": "mom",
                           "lr": "lr", "momentum": 0.5, "prefix": "s_"})");
  Check(OpTypes(*r.model) ==
            std::vector<std::string>({"Mul", "Add", "Mul", "Sub"}),
        "sgd emits Mul, Add, Mul, Sub");
  const auto* mom = Init(*r.model, "s_momentum_1");
  Check(mom != nullptr && Floats(*mom) == std::vector<float>({0.5f}),
        "sgd momentum constant");
}

void TestMakeStepGraph() {
  const auto body = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    body (float[batch, 3] x, float[3] w) => (float[1, 1] loss) {
      y = Mul (x, w)
      loss = ReduceMean <keepdims = 0> (y)
      w2 = Sub (w, lr)
    })");
  const auto r = onnxsim::RunPass(
      "qat_make_step_graph", {body},
      R"({"constants": ["x"], "state": [["w", "w2"]], "scalars": ["lr"],
          "loss": "loss", "graph_name": "step"})");
  const auto& g = r.model->graph();
  Check(g.name() == "step", "step graph name");
  Check(g.input_size() == 3 && g.input(0).name() == "x" &&
            g.input(1).name() == "w" && g.input(2).name() == "lr",
        "inputs: constants, state, scalars");
  Check(g.input(0).type().tensor_type().shape().dim(0).dim_param() == "batch",
        "a symbolic constant dimension passes through");
  Check(g.input(2).type().tensor_type().shape().dim_size() == 0,
        "scalars are rank 0");
  Check(g.output_size() == 2 && g.output(0).name() == "w2" &&
            g.output(1).type().tensor_type().shape().dim_size() == 2,
        "outputs: next state, then the declared [1, 1] loss");
  Check(r.model->ir_version() == 8 && r.model->opset_import(0).version() == 17,
        "opset 17 / IR 8");
  CheckThrows(
      [&] {
        onnxsim::RunPass("qat_make_step_graph", {body},
                         R"({"constants": ["nope"]})");
      },
      "not declared", "an undeclared constant is refused");
}

void TestGradientModelAndOpSets() {
  const auto forward = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    f (float[2, 3] x, float[3, 4] w) => (float loss) {
      y = MatMul (x, w)
      loss = ReduceSum <keepdims = 0> (y)
    })");
  const auto r = onnxsim::RunPass("graph_grad_gradient_model", {forward},
                                  R"({"loss": "loss", "wrt": ["w"]})");
  Check(r.model->graph().output_size() == 1 &&
            r.model->graph().output(0).name() == "grad_grad_0",
        "gradient model output per wrt");

  const auto sets = onnxsim::RunPass("graph_grad_op_sets",
                                     std::vector<onnx::ModelProto>{}, "{}");
  Check(!sets.model.has_value(), "op sets is analysis-only");
  const auto defaults = sets.info.AsObject().at("default_ops").AsArray();
  bool split = false, sin = false;
  for (const auto& v : defaults) {
    split = split || v.AsString() == "Split";
    sin = sin || v.AsString() == "Sin";
  }
  Check(split && !sin, "default ops include Split, not Sin");
  Check(sets.info.AsObject().at("supported_ops").AsArray().size() ==
            SupportedOps().size(),
        "supported_ops is the parity-pinned table");
}

}  // namespace

int main() {
  onnxsim::ListPassNames();
  if (onnxsim::FindPass("graph_grad_build_backward") == nullptr) {
    onnxsim::RegisterGraphGradPasses();
  }
  const std::vector<std::pair<const char*, void (*)()>> tests = {
      {"LeakyRelu", TestLeakyRelu},
      {"CounterResume", TestCounterResume},
      {"GlobalAveragePool", TestGlobalAveragePool},
      {"SplitAndDropout", TestSplitAndDropout},
      {"Refusals", TestRefusals},
      {"RuleSets", TestRuleSets},
      {"AdamAndSgd", TestAdamAndSgd},
      {"MakeStepGraph", TestMakeStepGraph},
      {"GradientModelAndOpSets", TestGradientModelAndOpSets},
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
  std::printf("ported_graph_grad_test: all passed\n");
  return 0;
}
