/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_numeric_analysis.cpp: the range annotations (ranges_get,
 * ranges_set, ranges_clear, ranges_check_outputs) and grad_health_check,
 * directly and through the pass registry. Output parity with the Python
 * originals is checked in tests/test_ported_numeric_analysis.py.
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_numeric_analysis.h"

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

namespace {

using onnxsim::interval::Array;
namespace na = onnxsim::numeric_analysis;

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

onnxsim::PassResult Run(const std::string& name,
                        const std::vector<const onnx::ModelProto*>& models,
                        const std::string& options = "") {
  return onnxsim::RunPass(name, models, options, nullptr, nullptr);
}

std::string MetaValue(const onnx::ModelProto& m, const std::string& key) {
  for (const auto& p : m.metadata_props()) {
    if (p.key() == key) return p.value();
  }
  return "<none>";
}

void TestFloatRepr() {
  const std::vector<std::pair<double, std::string>> cases = {
      {0.0, "0.0"},
      {-0.0, "-0.0"},
      {1.0, "1.0"},
      {-1.5, "-1.5"},
      {0.1, "0.1"},
      {1e-4, "0.0001"},
      {1e-5, "1e-05"},
      {1.5e-7, "1.5e-07"},
      {1e15, "1000000000000000.0"},
      {1e16, "1e+16"},
      {1.5e16, "1.5e+16"},
      {123456.789, "123456.789"},
      {1e22, "1e+22"},
      {5e-324, "5e-324"},
      {1.0 / 3, "0.3333333333333333"},
      {1.7976931348623157e308, "1.7976931348623157e+308"},
  };
  for (const auto& [v, want] : cases) {
    Check(na::PyFloatRepr(v) == want,
          "repr " + want + " got " + na::PyFloatRepr(v));
  }
}

void TestSetGetClear() {
  onnx::ModelProto m;
  auto* other = m.add_metadata_props();
  other->set_key("author");
  other->set_value("me");
  na::SetRange(&m, "image", Array::Double({}, {0.0}), Array::Double({}, {1.0}));
  na::SetRange(&m, "prob", std::nullopt,
               Array::Double({1, 3, 1, 1}, {1.0, 2.5, 1e-5}));
  Check(MetaValue(m, "onnxsim.range.image") == "{\"min\": 0.0, \"max\": 1.0}",
        "scalar payload: " + MetaValue(m, "onnxsim.range.image"));
  Check(MetaValue(m, "onnxsim.range.prob") ==
            "{\"min\": null, \"max\": [[[[1.0]], [[2.5]], [[1e-05]]]]}",
        "nested payload: " + MetaValue(m, "onnxsim.range.prob"));
  // re-setting moves the entry last
  na::SetRange(&m, "image", Array::Double({}, {-1.0}), std::nullopt);
  Check(m.metadata_props_size() == 3 &&
            m.metadata_props(2).key() == "onnxsim.range.image",
        "re-set appends");

  const auto box = na::GetRanges(m);
  Check(box.size() == 2 && box[0].first == "prob" && box[1].first == "image",
        "get order");
  Check(box[0].second.first.shape.empty() &&
            std::isinf(box[0].second.first.f[0]) &&
            box[0].second.first.f[0] < 0,
        "unbounded min is -inf");
  Check((box[0].second.second.shape == std::vector<int64_t>{1, 3, 1, 1}) &&
            box[0].second.second.f[2] == 1e-5,
        "per-element max");

  CheckThrows(
      [&] {
        na::SetRange(&m, "x", Array::Double({2}, {0.0, 3.0}),
                     Array::Double({}, {1.0}));
      },
      "empty range for 'x'", "min > max");
  CheckThrows(
      [&] {
        na::SetRange(&m, "x", Array::Double({}, {std::nan("")}), std::nullopt);
      },
      "use None", "nan bound");
  CheckThrows(
      [&] {
        na::SetRange(&m, "x", Array::Double({2}, {0, 0}),
                     Array::Double({3}, {1, 1, 1}));
      },
      "broadcast", "non-broadcastable bounds");

  na::ClearRange(&m, "prob");
  Check(na::GetRanges(m).size() == 1, "clear one");
  na::ClearRange(&m);
  Check(na::GetRanges(m).empty() && m.metadata_props_size() == 1 &&
            m.metadata_props(0).key() == "author",
        "clear all keeps other metadata");

  // hand-written annotations, as np.asarray(v, float64) reads them
  auto* e = m.add_metadata_props();
  e->set_key("onnxsim.range.s");
  e->set_value("{\"min\": \" -inf \", \"max\": [true, null]}");
  const auto s = na::GetRanges(m);
  Check(s.size() == 1 && std::isinf(s[0].second.first.f[0]) &&
            s[0].second.second.f[0] == 1.0 &&
            std::isnan(s[0].second.second.f[1]),
        "strings / bools / null");
  for (const char* bad : {"[1, 2]", "{\"min\": [1, [2]]}", "{\"min\": \"abc\"}",
                          "{\"min\": {\"a\": 1}}", "nope"}) {
    onnx::ModelProto b;
    auto* p = b.add_metadata_props();
    p->set_key("onnxsim.range.b");
    p->set_value(bad);
    CheckThrows([&] { na::GetRanges(b); }, "malformed range annotation",
                std::string("malformed ") + bad);
  }
}

void TestCheckOutputs() {
  na::Box box = {{"y", {Array::Double({}, {0.0}), Array::Double({}, {1.0})}}};
  std::vector<std::pair<std::string, Array>> outs = {
      {"y", Array::Double({3}, {0.5, 1.5, -0.25})},
      {"z", Array::Double({1}, {9.0})},  // not annotated
  };
  const auto p = na::CheckOutputs(box, outs);
  Check(p.size() == 1 && p[0] ==
                             "y: observed [-0.25, 1.5] leaves the annotated "
                             "range (2 of 3 elements)",
        "check_outputs message: " + (p.empty() ? "" : p[0]));
  outs[0].second = Array::Double({2}, {1.0000001, 0.0});
  Check(na::CheckOutputs(box, outs).empty(), "within slack");
  Array ints;
  ints.shape = {1};
  ints.dtype = onnx::TensorProto::INT64;
  ints.i = {7};
  outs[0].second = ints;
  Check(na::CheckOutputs(box, outs).empty(), "integer outputs are skipped");
}

void TestGradHealth() {
  const auto m = Parse(R"(<ir_version: 8, opset_import: ["" : 17]>
agraph (float[4] dY, float[4] W) => (float[4] dX) {
    dX = Mul(dY, W)
})");
  std::map<std::string, std::pair<Array, Array>> box = {
      {"dY", {Array::Double({}, {1e-9}), Array::Double({}, {1e-8})}},
      {"W", {Array::Double({}, {0.5}), Array::Double({}, {1.0})}},
  };
  const auto r16 = na::CheckGradientHealth(m, box, {}, "fp16");
  // flushed, and (roundoff is about as large as such a value) imprecise
  Check(!r16.findings.empty() && r16.findings[0].kind == "flushed" &&
            r16.findings[0].detail.find("rounds to zero in fp16") !=
                std::string::npos,
        "tiny gradient is flushed in fp16");
  const auto r32 = na::CheckGradientHealth(m, box, {}, "fp32");
  Check(r32.findings.empty() && r32.unanalysed.empty(), "healthy in fp32");
  box["dY"] = {Array::Double({}, {0.0}), Array::Double({}, {0.0})};
  const auto dead = na::CheckGradientHealth(m, box, {"dX", "missing"}, "fp32");
  Check(dead.findings.size() == 1 && dead.findings[0].kind == "dead",
        "zero gradient is dead");
  Check(dead.unanalysed == std::vector<std::string>{"missing"}, "unanalysed");
  CheckThrows([&] { na::CheckGradientHealth(m, box, {}, "fp8"); },
              "unknown precision 'fp8'", "bad precision");

  // cancellation: imprecise in fp16 only (wide margins either way)
  const auto sub = Parse(R"(<ir_version: 8, opset_import: ["" : 17]>
agraph (float[4] A, float[4] B) => (float[4] G) {
    G = Sub(A, B)
})");
  std::map<std::string, std::pair<Array, Array>> cb = {
      {"A", {Array::Double({}, {1000.0}), Array::Double({}, {1000.01})}},
      {"B", {Array::Double({}, {999.99}), Array::Double({}, {1000.0})}},
  };
  const auto c16 = na::CheckGradientHealth(sub, cb, {}, "fp16");
  Check(c16.findings.size() == 1 && c16.findings[0].kind == "imprecise",
        "cancellation imprecise in fp16");
  Check(na::CheckGradientHealth(sub, cb, {}, "fp32").findings.empty(),
        "cancellation fine in fp32");
}

void TestRegistry() {
  const auto m = Parse(R"(<ir_version: 8, opset_import: ["" : 17]>
agraph (float[4] dY, float[4] W) => (float[4] dX) {
    dX = Mul(dY, W)
})");
  auto set = Run("ranges_set", {&m},
                 R"({"tensor": "dY", "min": "1e-9", "max": "[1e-8]"})");
  Check(set.model.has_value() && MetaValue(*set.model, "onnxsim.range.dY") ==
                                     "{\"min\": 1e-09, \"max\": [1e-08]}",
        "ranges_set payload");
  auto set2 = Run("ranges_set", {&*set.model},
                  R"({"tensor": "W", "min": "0.5", "max": "1"})");
  const auto got = Run("ranges_get", {&*set2.model});
  Check(got.info.AsObject().at("names").AsArray().size() == 2,
        "ranges_get names");
  Check(got.model->graph().initializer_size() == 4 &&
            got.model->graph().initializer(0).name() == "lo:dY" &&
            got.model->graph().initializer(0).data_type() ==
                onnx::TensorProto::DOUBLE,
        "ranges_get tensors");

  const auto gh = Run("grad_health_check", {&*set2.model});
  const auto& f = gh.info.AsObject().at("findings").AsArray();
  Check(!f.empty() && f[0].AsObject().at("kind").AsString() == "flushed" &&
            gh.info.AsObject().at("precision").AsString() == "fp16",
        "grad_health_check through the registry");
  const auto gh2 = Run(
      "grad_health_check", {&m},
      R"({"precision": "fp32", "input_ranges": {"dY": [0, 0], "W": [1, 2]}})");
  Check(gh2.info.AsObject()
                .at("findings")
                .AsArray()[0]
                .AsObject()
                .at("kind")
                .AsString() == "dead",
        "grad_health_check input_ranges option");

  auto cleared = Run("ranges_clear", {&*set2.model}, R"({"tensor": "dY"})");
  Check(cleared.model->metadata_props_size() == 1, "ranges_clear one");
  cleared = Run("ranges_clear", {&*set2.model});
  Check(cleared.model->metadata_props_size() == 0, "ranges_clear all");

  onnx::ModelProto outs;
  auto* t = outs.mutable_graph()->add_initializer();
  t->set_name("dY");
  t->set_data_type(onnx::TensorProto::FLOAT);
  t->add_dims(2);
  t->add_float_data(5e-9f);
  t->add_float_data(1.0f);
  const auto chk = Run("ranges_check_outputs", {&*set2.model, &outs});
  const auto& probs = chk.info.AsObject().at("problems").AsArray();
  Check(probs.size() == 1 &&
            probs[0].AsString().find("(1 of 2 elements)") != std::string::npos,
        "ranges_check_outputs");
  CheckThrows([&] { Run("ranges_set", {&m}, R"({"min": "0"})"); }, "tensor",
              "ranges_set needs a tensor");
}

}  // namespace

int main() {
  onnxsim::ListPassNames();
  if (onnxsim::FindPass("grad_health_check") == nullptr) {
    onnxsim::RegisterNumericAnalysisPasses();
  }
  try {
    TestFloatRepr();
    TestSetGetClear();
    TestCheckOutputs();
    TestGradHealth();
    TestRegistry();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: unexpected exception: %s\n", e.what());
    ++g_failures;
  }
  if (g_failures) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("ported_numeric_analysis_test: OK\n");
  return 0;
}
