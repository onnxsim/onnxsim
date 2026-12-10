/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_fp_error.cpp: fp_error::RoundoffBound (the forward pass of
 * fp_error.py roundoff_bound) and the fp_roundoff_bound pass through the
 * registry. Output parity with the Python original is checked in
 * tests/test_ported_fp_error.py.
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_fp_error.h"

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

namespace fe = onnxsim::fp_error;
namespace iv = onnxsim::interval;

constexpr double kU = 5.9604644775390625e-08;   // 2**-24
constexpr double kEta = 7.006492321624085e-46;  // 2**-150
const double kInf = std::numeric_limits<double>::infinity();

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

void EnsureRegistered() {
  onnxsim::ListPassNames();  // builtins first
  if (onnxsim::FindPass("fp_roundoff_bound") == nullptr)
    onnxsim::RegisterFpErrorPasses();
}

fe::Options Box(const std::string& input, double lo, double hi) {
  fe::Options o;
  o.interval.input_ranges[input] = {iv::Array::Double({}, {lo}),
                                    iv::Array::Double({}, {hi})};
  return o;
}

double Max(const fe::Tensor& t) {
  double m = 0;
  for (double v : t.v) m = std::max(m, v);
  return m;
}

const char* kMul = R"(
<ir_version: 8, opset_import: ["" : 17]>
g (float[2, 3] x) => (float[2, 3] y) { y = Mul(x, x) }
)";

void TestElementwise() {
  const auto r = fe::RoundoffBound(Parse(kMul), Box("x", -2.0, 2.0));
  // |x| <= 2, ea = eb = 0: the error is the rounding of the product,
  // u*|x|*|x| + eta
  const auto& e = r.errors.at("y");
  Check(e.shape == std::vector<int64_t>({2, 3}), "mul: shape");
  Check(std::fabs(e.v[0] - (kU * 4.0 + kEta)) <= 1e-12 * kU, "mul: value");
  Check(r.errors.at("x").v == std::vector<double>(6, 0.0),
        "mul: exact inputs carry no error");
  Check(r.local.count("y") == 1 && r.local.at("y").v == e.v,
        "mul: local radius recorded");
  Check(r.tight_ok && !r.overflowed, "mul: flags");
  Check(r.outputs == std::vector<std::string>({"y"}), "mul: outputs");
  Check(r.n_input_elements == 6 && r.n_free_input_elements == 6,
        "mul: input elements");

  fe::Options o = Box("x", -2.0, 2.0);
  o.input_exact = false;
  const auto r2 = fe::RoundoffBound(Parse(kMul), o);
  Check(Max(r2.errors.at("x")) > 0 && Max(r2.errors.at("y")) > Max(e),
        "mul: inexact inputs add error");
}

void TestMatMul() {
  auto m = Parse(R"(
<ir_version: 8, opset_import: ["" : 17]>
g (float[1, 3] x) => (float[1, 2] y) { y = MatMul(x, w) }
)");
  *m.mutable_graph()->add_initializer() =
      FloatTensor("w", {3, 2}, {1.0f, -2.0f, 0.5f, 3.0f, -1.0f, 0.25f});
  const auto r = fe::RoundoffBound(m, Box("x", -1.0, 1.0));
  // gamma_3 * sum|w||x| + 3 eta, |x| <= 1 (+ widening)
  const double g3 = 3 * kU / (1 - 3 * kU);
  const auto& e = r.errors.at("y");
  Check(e.size() == 2, "matmul: shape");
  Check(std::fabs(e.v[0] - g3 * 2.5) < 1e-12 * g3 &&
            std::fabs(e.v[1] - g3 * 5.25) < 1e-12 * g3,
        "matmul: gamma_n * sum|w||x|");
  Check(r.errors.at("w").v == std::vector<double>(6, 0.0),
        "matmul: float32 weights exact in fp32");

  fe::Options o = Box("x", -1.0, 1.0);
  o.precision = "fp16";
  const auto r16 = fe::RoundoffBound(m, o);
  Check(Max(r16.errors.at("w")) > 0,
        "matmul: float32 weights are rounded in fp16");
  Check(r16.precision == "fp16", "matmul: precision recorded");
}

void TestUnsupportedAndOverflow() {
  const auto r = fe::RoundoffBound(Parse(R"(
<ir_version: 8, opset_import: ["" : 17]>
g (float[4] x) => (float[4] y, float[4] z) { y = Cos(x) z = Mul(x, x) }
)"),
                                   Box("x", -1e20, 1e20));
  Check(r.errors.at("y").v == std::vector<double>(4, kInf), "unsupported: inf");
  Check(r.unsupported == std::vector<std::string>({"Cos"}),
        "unsupported: listed");
  Check(r.errors.at("z").v == std::vector<double>(4, kInf) && r.overflowed,
        "overflow: inf");
  bool noted = false;
  for (const auto& n : r.notes)
    noted = noted || n.find("largest finite number") != std::string::npos;
  Check(noted, "overflow: noted");
  Check(!r.tight_ok, "unsupported: rounding not expressible as noise");
}

void TestRangeHints() {
  const auto m = Parse(R"(
<ir_version: 8, opset_import: ["" : 17]>
g (float[2] x) => (float[2] y) { t = Sub(x, x) y = Mul(t, t) }
)");
  const auto plain = fe::RoundoffBound(m, Box("x", -1.0, 1.0));
  // x - x is 0 in reals; a hint saying so must tighten the product
  fe::Options o = Box("x", -1.0, 1.0);
  o.range_hints["t"] = {fe::Tensor{{2}, {0.0, 0.0}},
                        fe::Tensor{{2}, {0.0, 0.0}}};
  const auto hinted = fe::RoundoffBound(m, o);
  Check(Max(hinted.errors.at("y")) < Max(plain.errors.at("y")),
        "hints: tighter");
  // a hint of another shape is ignored
  fe::Options bad = Box("x", -1.0, 1.0);
  bad.range_hints["t"] = {fe::Tensor{{1}, {0.0}}, fe::Tensor{{1}, {0.0}}};
  Check(fe::RoundoffBound(m, bad).errors.at("y").v == plain.errors.at("y").v,
        "hints: shape mismatch ignored");

  // a float32 Constant stays exact (stored in float32) under hints
  const auto c = Parse(R"(
<ir_version: 8, opset_import: ["" : 17]>
g (float[2] x) => (float[2] y) {
  c = Constant<value=float[2] {0.1, 3.0}>()
  y = Mul(x, c)
}
)");
  fe::Options ch = Box("x", -1.0, 1.0);
  ch.range_hints["c"] = {fe::Tensor{{2}, {-10.0, -10.0}},
                         fe::Tensor{{2}, {10.0, 10.0}}};
  Check(
      fe::RoundoffBound(c, ch).errors.at("c").v == std::vector<double>(2, 0.0),
      "hints: constant keeps its dtype");
}

void TestSoftmaxAndLib() {
  const auto m = Parse(R"(
<ir_version: 8, opset_import: ["" : 17]>
g (float[2, 5] x) => (float[2, 5] y) { y = Softmax<axis=1>(x) }
)");
  const auto r = fe::RoundoffBound(m, Box("x", -3.0, 3.0));
  const auto& e = r.errors.at("y");
  Check(e.size() == 10 && Max(e) > 0 && Max(e) < 1e-5, "softmax: bounded");
  Check(r.local.at("y").shape == std::vector<int64_t>({2, 1}),
        "softmax: local radius keeps the reduced shape");
  fe::Options o = Box("x", -3.0, 3.0);
  o.lib.rel.erase("Exp");
  const auto r2 = fe::RoundoffBound(m, o);
  Check(r2.errors.at("y").v == std::vector<double>(10, kInf),
        "softmax: missing lib entry reported inf");
  bool noted = false;
  for (const auto& n : r2.notes)
    noted =
        noted || n.find("internal limitation (KeyError)") != std::string::npos;
  Check(noted, "softmax: missing lib entry noted");
  const auto old = Parse(R"(
<ir_version: 8, opset_import: ["" : 11]>
g (float[2, 5] x) => (float[2, 5] y) { y = Softmax<axis=1>(x) }
)");
  Check(fe::RoundoffBound(old, Box("x", -3.0, 3.0)).unsupported ==
            std::vector<std::string>({"Softmax"}),
        "softmax: opset < 13 unsupported");
}

void TestRegistry() {
  EnsureRegistered();
  const auto m = Parse(kMul);
  onnx::ModelProto none;
  auto r = onnxsim::RunPass(
      "fp_roundoff_bound", {m, none},
      R"({"input_ranges": {"x": [-2, 2]}, "lib_rel": "{\"Exp\": \"inf\"}"})");
  Check(r.model.has_value(), "registry: model returned");
  if (!r.model) return;
  const auto& info = r.info.AsObject();
  Check(info.at("outputs").AsArray().size() == 1, "registry: outputs");
  Check(info.at("tight_ok").AsBool(), "registry: tight_ok");
  bool err_y = false, local_y = false;
  for (const auto& t : r.model->graph().initializer()) {
    err_y = err_y ||
            (t.name() == "err:y" && t.data_type() == onnx::TensorProto::DOUBLE);
    local_y = local_y || t.name() == "local:y";
  }
  Check(err_y && local_y, "registry: err:/local: tensors");

  // range hints travel as lo:/hi: initializers of the second model
  onnx::ModelProto hints;
  auto* lo = hints.mutable_graph()->add_initializer();
  *lo = iv::TensorFromArray(
      iv::Array::Double({2, 3}, std::vector<double>(6, -0.5)), "lo:x");
  *hints.mutable_graph()->add_initializer() = iv::TensorFromArray(
      iv::Array::Double({2, 3}, std::vector<double>(6, 0.5)), "hi:x");
  auto h = onnxsim::RunPass("fp_roundoff_bound", {m, hints},
                            R"({"input_ranges": {"x": [-2, 2]}})");
  double plain = 0, hinted = 0;
  for (const auto& t : r.model->graph().initializer())
    if (t.name() == "err:y") plain = iv::ArrayFromTensor(t).f[0];
  for (const auto& t : h.model->graph().initializer())
    if (t.name() == "err:y") hinted = iv::ArrayFromTensor(t).f[0];
  Check(hinted > 0 && hinted < plain, "registry: hints tighten");

  CheckThrows(
      [&] {
        onnxsim::RunPass("fp_roundoff_bound", {m, none},
                         R"({"precision": "fp8"})");
      },
      "registry: unknown precision rejected");
  onnx::ModelProto half;
  *half.mutable_graph()->add_initializer() = iv::TensorFromArray(
      iv::Array::Double({2, 3}, std::vector<double>(6, -0.5)), "lo:x");
  CheckThrows([&] { onnxsim::RunPass("fp_roundoff_bound", {m, half}, ""); },
              "registry: lo: without hi: rejected");
}

}  // namespace

int main() {
  const std::vector<std::pair<const char*, void (*)()>> tests = {
      {"elementwise", TestElementwise},
      {"matmul", TestMatMul},
      {"unsupported", TestUnsupportedAndOverflow},
      {"hints", TestRangeHints},
      {"softmax", TestSoftmaxAndLib},
      {"registry", TestRegistry},
  };
  for (const auto& [name, fn] : tests) {
    try {
      fn();
    } catch (const std::exception& e) {
      Check(false, std::string(name) + ": threw " + e.what());
    }
  }
  if (g_failures) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("ported_fp_error_test: all passed\n");
  return 0;
}
