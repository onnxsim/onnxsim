/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_analysis_checks.cpp: check_nan, certify_no_overflow and
 * check_constant_fold, directly and through the pass registry. Parity with
 * the Python originals is checked in tests/test_ported_analysis_checks.py.
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_analysis_checks.h"

#include <onnx/onnx_pb.h>

#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "json_lite.h"
#include "onnx/defs/parser.h"
#include "pass_registry.h"
#include "raw_data_le.h"

namespace {

int g_failures = 0;
const double kInf = std::numeric_limits<double>::infinity();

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

template <typename T>
onnx::TensorProto Tensor(const std::string& name, int dtype,
                         const std::vector<int64_t>& dims,
                         const std::vector<T>& v) {
  onnx::TensorProto t;
  t.set_name(name);
  t.set_data_type(dtype);
  for (int64_t d : dims) t.add_dims(d);
  t.set_raw_data(onnxsim::EncodeLE(v));
  return t;
}

onnxsim::TensorInterval Box(const std::vector<int64_t>& shape, double lo,
                            double hi) {
  int64_t n = 1;
  for (int64_t d : shape) n *= d;
  return {shape, std::vector<double>(n, lo), std::vector<double>(n, hi)};
}

// The "intervals" model for uniform boxes.
onnx::ModelProto IntervalModel(
    const std::vector<std::pair<std::string, onnxsim::TensorInterval>>& ivs,
    const std::vector<std::string>& points = {}) {
  onnx::ModelProto m;
  auto* g = m.mutable_graph();
  for (const auto& [name, iv] : ivs) {
    *g->add_initializer() =
        Tensor("lo:" + name, onnx::TensorProto::DOUBLE, iv.shape, iv.lo);
    *g->add_initializer() =
        Tensor("hi:" + name, onnx::TensorProto::DOUBLE, iv.shape, iv.hi);
  }
  if (!points.empty()) {
    auto* t = g->add_initializer();
    t->set_name("points");
    t->set_data_type(onnx::TensorProto::STRING);
    t->add_dims(static_cast<int64_t>(points.size()));
    for (const auto& p : points) t->add_string_data(p);
  }
  return m;
}

void EnsureRegistered() {
  onnxsim::ListPassNames();  // built-ins first
  if (onnxsim::FindPass("check_nan") == nullptr) {
    onnxsim::RegisterAnalysisChecksPasses();
  }
}

void TestNanSqrtLog() {
  const auto m = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    g (float[4] x) => (float[4] y) {
      s = Sqrt(x)
      y = Log(s)
    }
  )");
  onnxsim::IntervalTable t;
  t.intervals["x"] = Box({4}, -1.0, 4.0);
  t.intervals["s"] = Box({4}, 0.0, 2.0);
  t.intervals["y"] = Box({4}, -kInf, std::log(2.0));
  const auto r = onnxsim::CheckNan(m, t);
  Check(r.hazards.size() == 2, "nan: two hazards");
  if (r.hazards.size() == 2) {
    Check(r.hazards[0].op_type == "Sqrt" && r.hazards[0].kind == "nan" &&
              r.hazards[0].count == 4 &&
              r.hazards[0].detail == "argument may be negative",
          "nan: sqrt of a negative range");
    Check(r.hazards[1].op_type == "Log" && r.hazards[1].kind == "inf" &&
              r.hazards[1].tensor == "y",
          "nan: log at zero");
  }
  Check(r.unmodelled.empty() && r.unanalysed.empty(), "nan: complete");

  // No interval for an operand: unanalysed; a custom op: unmodelled.
  const auto m2 = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17, "custom" : 1]>
    g (float[4] x) => (float[4] y) {
      c = custom.Foo(x)
      y = Sqrt(c)
    }
  )");
  onnxsim::IntervalTable t2;
  t2.intervals["x"] = Box({4}, 0.0, 1.0);
  const auto r2 = onnxsim::CheckNan(m2, t2);
  Check(r2.unmodelled == std::vector<std::string>{"Foo"}, "nan: unmodelled");
  Check(r2.unanalysed == std::vector<std::string>{"y"}, "nan: unanalysed");
}

void TestNanBroadcastAndOverflow() {
  // Mask counts follow numpy broadcasting: [2, 3] + [3].
  const auto m = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    g (float[2, 3] a, float[3] b) => (float[2, 3] y) {
      y = Add(a, b)
    }
  )");
  onnxsim::IntervalTable t;
  t.intervals["a"] = Box({2, 3}, 0.0, kInf);
  t.intervals["b"] = {{3}, {-kInf, 0.0, 0.0}, {0.0, 0.0, 1.0}};
  const auto r = onnxsim::CheckNan(m, t);
  Check(r.hazards.size() == 2 && r.hazards[0].kind == "nan" &&
            r.hazards[0].count == 2 && r.hazards[1].kind == "inf" &&
            r.hazards[1].count == 6,
        "nan: broadcast counts");

  // A float16 output beyond 65504 overflows.
  const auto m2 = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    g (float16[2] x) => (float16[2] y) {
      y = Exp(x)
    }
  )");
  onnxsim::IntervalTable t2;
  t2.intervals["x"] = Box({2}, 0.0, 20.0);
  t2.intervals["y"] = Box({2}, 1.0, std::exp(20.0));
  const auto r2 = onnxsim::CheckNan(m2, t2);
  Check(r2.hazards.size() == 1 && r2.hazards[0].kind == "inf" &&
            r2.hazards[0].detail == "may overflow past 6.55e+04",
        "nan: float16 overflow detail");
}

void TestOverflow() {
  auto m = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    g (int8[1, 4] x) => (int32[1, 2] y) {
      y = MatMulInteger(x, w)
    }
  )");
  *m.mutable_graph()->add_initializer() =
      Tensor("w", onnx::TensorProto::INT8, {4, 2}, std::vector<int8_t>(8, 127));
  onnxsim::IntervalTable t;
  t.intervals["x"] = Box({1, 4}, -128, 127);
  t.intervals["w"] = Box({4, 2}, 127, 127);
  t.intervals["y"] = Box({1, 2}, -65024, 65024);
  const auto r = onnxsim::CertifyNoOverflow(m, t, 32, std::nullopt);
  Check(r.window == "int32", "overflow: window name");
  Check(r.findings.size() == 1 && r.findings[0].kind == "accumulator" &&
            r.findings[0].hi == std::to_string(4 * 127 * 128) &&
            r.findings[0].lo == "-" + std::to_string(4 * 127 * 128) &&
            r.findings[0].required_bits == 17 && r.findings[0].fits,
        "overflow: accumulator bound");
  const auto r8 = onnxsim::CertifyNoOverflow(m, t, 8, std::nullopt);
  Check(r8.findings.size() == 1 && !r8.findings[0].fits,
        "overflow: int8 violation");

  // A field window with a 255-bit modulus, and bounds beyond 64 bits.
  const auto mc = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    g (float[2] x) => (int64[2] y) {
      y = Cast<to = 7>(x)
    }
  )");
  onnxsim::IntervalTable tc;
  tc.intervals["x"] = Box({2}, -1e30, 1e30);
  tc.intervals["y"] = Box({2}, -1e30, 1e30);
  const std::string p =
      "57896044618658097711785492504343953926634992332820282019728792003956564"
      "819949";  // 2**255 - 19
  const auto rc = onnxsim::CertifyNoOverflow(mc, tc, std::nullopt, p);
  Check(rc.window == "F_" + p, "overflow: field window name");
  Check(rc.findings.size() == 2, "overflow: cast + tensor findings");
  if (rc.findings.size() == 2) {
    Check(rc.findings[0].kind == "cast" && !rc.findings[0].fits &&
              rc.findings[0].hi == "1000000000000000019884624838656",
          "overflow: cast exceeds int64 (exact bound)");
    Check(rc.findings[1].kind == "tensor" && rc.findings[1].fits &&
              rc.findings[1].required_bits == 101,
          "overflow: fits the field");
  }

  // Unbounded input: unanalysed, never fits.
  onnxsim::IntervalTable tu;
  tu.intervals["x"] = Box({2}, -kInf, 1.0);
  const auto ru = onnxsim::CertifyNoOverflow(mc, tu, 16, std::nullopt);
  Check(ru.findings.empty() &&
            ru.unanalysed == std::vector<std::string>{"Cast_0: unbounded x"},
        "overflow: unanalysed reason");

  CheckThrows(
      [&] { onnxsim::CertifyNoOverflow(mc, tc, std::nullopt, std::nullopt); },
      "exactly one", "overflow: no window");
  CheckThrows([&] { onnxsim::CertifyNoOverflow(mc, tc, 65, std::nullopt); },
              "bits must be in [2, 64]", "overflow: bits range");
  CheckThrows([&] { onnxsim::CertifyNoOverflow(mc, tc, std::nullopt, "4"); },
              "odd and at least 3", "overflow: even modulus");
}

void TestFoldPlan() {
  auto orig = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    g (float[2, 2] x) => (float[2, 2] y) {
      c = MatMul(a, b)
      r = RandomUniform<shape = [2, 2]>()
      d = Add(x, r)
      e = Add(c, d)
      y = Add(e, c)
    }
  )");
  const std::vector<float> ones(4, 1.0f);
  *orig.mutable_graph()->add_initializer() =
      Tensor("a", onnx::TensorProto::FLOAT, {2, 2}, ones);
  *orig.mutable_graph()->add_initializer() =
      Tensor("b", onnx::TensorProto::FLOAT, {2, 2}, ones);
  onnx::ModelProto sim;
  *sim.mutable_graph()->add_initializer() = Tensor(
      "a", onnx::TensorProto::FLOAT, {2, 2}, std::vector<float>{1, 1, 1, 2});
  *sim.mutable_graph()->add_initializer() = Tensor(
      "c", onnx::TensorProto::FLOAT, {2, 2}, std::vector<float>(4, 2.0f));
  *sim.mutable_graph()->add_initializer() =
      Tensor("r", onnx::TensorProto::FLOAT, {2, 2}, ones);
  *sim.mutable_graph()->add_initializer() = Tensor(
      "b", onnx::TensorProto::DOUBLE, {2, 2}, std::vector<double>(4, 1.0));
  const auto plan = onnxsim::PlanConstantFoldCheck(orig, sim);
  Check(plan.size() == 4, "fold: one entry per initializer");
  if (plan.size() != 4) return;
  Check(plan[0].status == "finding" && !plan[0].ok && plan[0].max_abs == 1.0 &&
            std::isinf(plan[0].max_rel),
        "fold: changed initializer");
  Check(plan[1].status == "evaluate" && plan[1].nodes == std::vector<int>{0} &&
            plan[1].freivalds && plan[1].operands.size() == 2 &&
            plan[1].operand_nodes[0] && plan[1].operand_nodes[0]->empty(),
        "fold: folded MatMul");
  Check(plan[2].status == "unanalysed", "fold: random op is not constant");
  Check(plan[3].status == "finding" && plan[3].ok && plan[3].max_abs == 0.0,
        "fold: float64 equal to float32 values");
}

void TestRegistry() {
  EnsureRegistered();
  for (const char* name :
       {"check_nan", "certify_no_overflow", "check_constant_fold"}) {
    const auto* p = onnxsim::FindPass(name);
    Check(p != nullptr && !p->returns_model && p->category == "analysis",
          std::string("registry: ") + name);
  }
  auto m = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    g (float[3] x) => (float[3] y) {
      y = Div(x, w)
    }
  )");
  *m.mutable_graph()->add_initializer() =
      Tensor("w", onnx::TensorProto::FLOAT, {3}, std::vector<float>{0, 1, 2});
  const auto ivs = IntervalModel(
      {{"x", Box({3}, -1, 1)}, {"y", Box({3}, -kInf, kInf)}}, {"w"});
  const auto r = onnxsim::RunPass("check_nan", {m, ivs});
  Check(!r.model.has_value(), "registry: analysis returns no model");
  const auto& hz = r.info.AsObject().at("hazards").AsArray();
  Check(hz.size() == 2, "registry: div hazards");
  if (hz.size() == 2) {
    Check(hz[0].AsObject().at("kind").AsString() == "nan" &&
              hz[0].AsObject().at("count").AsInt() == 1,
          "registry: 0/0 from the point initializer");
    Check(hz[1].AsObject().at("count").AsInt() == 1,
          "registry: division by zero");
  }

  const auto ro = onnxsim::RunPass("certify_no_overflow", {m, ivs},
                                   R"({"field_modulus": "7"})");
  Check(ro.info.AsObject().at("window").AsString() == "F_7",
        "registry: field option");
  CheckThrows([&] { onnxsim::RunPass("certify_no_overflow", {m, ivs}, "{}"); },
              "exactly one", "registry: missing window");
  CheckThrows(
      [&] {
        onnx::ModelProto bad;
        *bad.mutable_graph()->add_initializer() = Tensor(
            "lo:x", onnx::TensorProto::DOUBLE, {1}, std::vector<double>{0});
        onnxsim::RunPass("check_nan", {m, bad});
      },
      "without hi:", "registry: malformed intervals");

  onnx::ModelProto sim;
  *sim.mutable_graph()->add_initializer() =
      Tensor("w", onnx::TensorProto::FLOAT, {3}, std::vector<float>{0, 1, 2});
  const auto rf = onnxsim::RunPass("check_constant_fold", {m, sim});
  const auto& ts = rf.info.AsObject().at("tensors").AsArray();
  Check(ts.size() == 1 &&
            ts[0].AsObject().at("status").AsString() == "finding" &&
            ts[0].AsObject().at("ok").AsBool(),
        "registry: fold check of an unchanged weight");
}

}  // namespace

int main() {
  const std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"nan sqrt/log", TestNanSqrtLog},
      {"nan broadcast/overflow", TestNanBroadcastAndOverflow},
      {"overflow", TestOverflow},
      {"fold plan", TestFoldPlan},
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
  std::printf("ported_analysis_checks_test: all passed\n");
  return 0;
}
