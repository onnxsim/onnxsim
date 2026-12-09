/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_qdq_graph.{h,cpp}: the C++ port of
 * onnxsim/qdq_full_graph.py (quantize_full_graph, list_full_graph_activations,
 * bounded_output_tensors), directly and through the pass registry. Parity
 * with the Python original is checked by tests/test_ported_qdq_graph.py.
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_qdq_graph.h"

#include <onnx/onnx_pb.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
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

// Runs `fn`, expecting a std::exception whose message contains `needle`.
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

void AddFloatInit(onnx::ModelProto* m, const std::string& name,
                  const std::vector<int64_t>& dims,
                  const std::vector<float>& values) {
  auto* t = m->mutable_graph()->add_initializer();
  t->set_name(name);
  t->set_data_type(onnx::TensorProto::FLOAT);
  for (int64_t d : dims) t->add_dims(d);
  t->set_raw_data(std::string(reinterpret_cast<const char*>(values.data()),
                              values.size() * sizeof(float)));
}

const onnx::TensorProto* FindInit(const onnx::ModelProto& m,
                                  const std::string& name) {
  for (const auto& t : m.graph().initializer()) {
    if (t.name() == name) return &t;
  }
  return nullptr;
}

template <typename T>
std::vector<T> Raw(const onnx::TensorProto& t) {
  std::vector<T> v(t.raw_data().size() / sizeof(T));
  if (!v.empty())
    std::memcpy(v.data(), t.raw_data().data(), t.raw_data().size());
  return v;
}

std::vector<std::string> Names(const onnxsim::json::Value& info) {
  std::vector<std::string> out;
  for (const auto& v : info.AsObject().at("names").AsArray()) {
    out.push_back(v.AsString());
  }
  return out;
}

// Conv(x, w, b) -> Relu -> Sigmoid, opset 17.
onnx::ModelProto ConvModel(int opset = 17) {
  auto m =
      Parse("<ir_version: 8, opset_import: [\"\" : " + std::to_string(opset) +
            "]> g (float[1, 2, 4, 4] x) => (float[1, 2, 4, 4] y) {"
            "  c = Conv(x, w, b)"
            "  r = Relu(c)"
            "  y = Sigmoid(r)"
            "}");
  m.mutable_graph()->mutable_node(0)->set_name("conv");
  AddFloatInit(&m, "w", {2, 2, 1, 1}, {0.5f, -1.0f, 0.25f, 0.125f});
  AddFloatInit(&m, "b", {2}, {0.1f, -0.2f});
  return m;
}

onnxsim::ActivationRangeMap ConvRanges() {
  return {{"x", {-1.0, 3.0}},
          {"c", {-2.0, 2.0}},
          {"r", {0.0, 2.0}},
          {"y", {0.0, 1.0}}};
}

void TestAnalyses() {
  const auto m = ConvModel();
  const auto acts = onnxsim::ListFullGraphActivations(m);
  Check(acts == std::vector<std::string>({"c", "r", "x", "y"}),
        "ListFullGraphActivations sorted");
  Check(onnxsim::ListFullGraphActivations(m, {}, {"Sigmoid"}) ==
            std::vector<std::string>({"c", "r", "x"}),
        "op_types_to_exclude drops the Sigmoid's output");
  Check(onnxsim::ListFullGraphActivations(m, {"conv"}) ==
            std::vector<std::string>({"c", "r", "y"}),
        "nodes_to_exclude drops the excluded node's own inputs");
  Check(onnxsim::BoundedOutputTensors(m) == std::vector<std::string>({"y"}),
        "BoundedOutputTensors");

  auto r = onnxsim::RunPass("list_full_graph_activations", {m},
                            R"({"op_types_to_exclude": ["Sigmoid"]})");
  Check(!r.model.has_value(), "list_full_graph_activations returns no model");
  Check(Names(r.info) == std::vector<std::string>({"c", "r", "x"}),
        "list_full_graph_activations via registry");
  r = onnxsim::RunPass("bounded_output_tensors", {m});
  Check(Names(r.info) == std::vector<std::string>({"y"}),
        "bounded_output_tensors via registry");
}

void TestQuantize() {
  const auto m = ConvModel();
  bool changed = false;
  const auto q = onnxsim::QuantizeFullGraph(m, ConvRanges(), true, {}, {},
                                            "uint8", &changed);
  Check(changed, "QuantizeFullGraph reports a change");
  std::vector<std::string> names;
  for (const auto& n : q.graph().node()) names.push_back(n.name());
  const std::vector<std::string> expected = {
      "x_QuantizeLinear",
      "x_DequantizeLinear",
      "w_w_0_dequantized_DequantizeLinear",
      "b_b_conv_dequantized_DequantizeLinear",
      "conv",
      "c_QuantizeLinear",
      "c_DequantizeLinear",
      "",
      "r_QuantizeLinear",
      "r_DequantizeLinear",
      "",
      "y_QuantizeLinear",
      "y_DequantizeLinear"};
  Check(names == expected, "node order and names");
  Check(q.graph().node(4).input(0) == "x_dequantized" &&
            q.graph().node(4).input(1) == "w_w_0_dequantized" &&
            q.graph().node(4).input(2) == "b_b_conv_dequantized" &&
            q.graph().node(4).output(0) == "c_float",
        "conv rewired to the DQ outputs, output renamed");
  Check(q.graph().value_info_size() == 0, "value_info dropped");

  // x: [-1, 3] on uint8 -> scale 4/255, zero point round(255/4) = 64.
  const auto* xs = FindInit(q, "x_scale");
  const auto* xz = FindInit(q, "x_zero_point");
  Check(xs != nullptr && xz != nullptr, "x scale/zero point present");
  if (xs != nullptr && xz != nullptr) {
    Check(Raw<float>(*xs)[0] == static_cast<float>(4.0 / 255.0), "x scale");
    Check(xz->data_type() == onnx::TensorProto::UINT8 &&
              Raw<uint8_t>(*xz)[0] == 64,
          "x zero point");
  }
  // Per-channel INT8 weight: channel 0 max |w| = 1.0, channel 1 0.25.
  const auto* wq = FindInit(q, "w_w_0_quantized");
  const auto* ws = FindInit(q, "w_w_0_quantized_scale");
  Check(wq != nullptr && ws != nullptr, "weight initializers present");
  if (wq != nullptr && ws != nullptr) {
    Check(Raw<int8_t>(*wq) == std::vector<int8_t>({64, -127, 127, 64}),
          "int8 weight codes (half to even)");
    Check(
        Raw<float>(*ws) == std::vector<float>({1.0f / 127.0f, 0.25f / 127.0f}),
        "per-channel weight scales");
  }
  // INT32 bias at x_scale * w_scale.
  const auto* bq = FindInit(q, "b_b_conv_quantized");
  Check(bq != nullptr && bq->data_type() == onnx::TensorProto::INT32,
        "int32 bias");
  if (bq != nullptr && ws != nullptr) {
    const auto wsv = Raw<float>(*ws);
    const auto bqv = Raw<int32_t>(*bq);
    const double xscale = 4.0 / 255.0;
    for (size_t c = 0; c < 2; ++c) {
      const float s = static_cast<float>(xscale * wsv[c]);
      const double b =
          c == 0 ? static_cast<double>(0.1f) : static_cast<double>(-0.2f);
      Check(bqv[c] == static_cast<int32_t>(std::nearbyint(b / s)),
            "bias code " + std::to_string(c));
    }
  }
  // The original float initializers are gone (only DQ'd copies are read).
  Check(FindInit(q, "w") == nullptr && FindInit(q, "b") == nullptr,
        "unused float initializers dropped");

  // Per-tensor weight.
  const auto qt =
      onnxsim::QuantizeFullGraph(m, ConvRanges(), false, {}, {}, "int8");
  Check(FindInit(qt, "w_w_quantized") != nullptr &&
            FindInit(qt, "w_w_quantized_scale")->dims_size() == 0,
        "per-tensor weight scale is a scalar");
  const auto* xz8 = FindInit(qt, "x_zero_point");
  Check(xz8 != nullptr && xz8->data_type() == onnx::TensorProto::INT8 &&
            Raw<int8_t>(*xz8)[0] == -64,
        "int8 activation zero point");

  // Excluded conv stays float; x is then read by no quantized node.
  const auto qe =
      onnxsim::QuantizeFullGraph(m, ConvRanges(), true, {"conv"}, {});
  for (const auto& n : qe.graph().node()) {
    if (n.name() == "conv") {
      Check(n.input(0) == "x" && n.input(1) == "w",
            "excluded conv reads float input and weight");
    }
  }

  // Value-preserving ops reuse their input's range.
  auto t = Parse(
      "<ir_version: 8, opset_import: [\"\" : 17]> g (float[1, 4] x) => "
      "(float[4, 1] y) { r = Relu(x) y = Transpose<perm = [1, 0]>(r) }");
  const auto qtr = onnxsim::QuantizeFullGraph(
      t, {{"x", {-1.0, 1.0}}, {"r", {0.0, 2.0}}, {"y", {-9.0, 9.0}}});
  Check(Raw<float>(*FindInit(qtr, "y_scale")) ==
            Raw<float>(*FindInit(qtr, "r_scale")),
        "Transpose output shares its input's scale");
}

void TestRegistry() {
  const auto m = ConvModel();
  const std::string opts =
      R"({"ranges": {"x": [-1, 3], "c": [-2, 2], "r": [0, 2], "y": [0, 1]},)"
      R"( "per_channel": true})";
  auto r = onnxsim::RunPass("quantize_full_graph", {m}, opts);
  Check(r.model.has_value(), "quantize_full_graph returns a model");
  Check(r.info.AsObject().at("changed").AsBool(), "info.changed");
  const auto direct = onnxsim::QuantizeFullGraph(m, ConvRanges());
  Check(r.model && r.model->SerializeAsString() == direct.SerializeAsString(),
        "registry == direct call");

  CheckThrows([&] { onnxsim::RunPass("quantize_full_graph", {m}, "{}"); },
              "ranges", "ranges is required");
  CheckThrows(
      [&] {
        onnxsim::RunPass("quantize_full_graph", {m},
                         R"({"ranges": {"x": [0, 1]}})");
      },
      "no calibrated range for 3 tensors, e.g. ['c', 'r', 'y']",
      "missing ranges");
  CheckThrows(
      [&] {
        onnxsim::QuantizeFullGraph(m, ConvRanges(), true, {}, {}, "float8");
      },
      "activation_type must be one of uint8, int8, uint16, int16, got "
      "'float8'",
      "bad activation_type");
  CheckThrows([&] { onnxsim::QuantizeFullGraph(ConvModel(12), ConvRanges()); },
              "needs opset >= 13", "opset 12");
  CheckThrows(
      [&] {
        onnxsim::QuantizeFullGraph(m, ConvRanges(), true, {}, {}, "uint16");
      },
      "uint16 QuantizeLinear/DequantizeLinear needs opset >= 21",
      "uint16 needs opset 21");
  const auto q16 = onnxsim::QuantizeFullGraph(ConvModel(21), ConvRanges(), true,
                                              {}, {}, "int16");
  Check(FindInit(q16, "x_zero_point")->data_type() == onnx::TensorProto::INT16,
        "int16 zero point");
}

}  // namespace

int main() {
  // Once integrated, the built-in registration already covers these passes;
  // a standalone build against an older library registers them itself.
  if (onnxsim::FindPass("quantize_full_graph") == nullptr) {
    onnxsim::RegisterQdqGraphPasses();
  }
  try {
    TestAnalyses();
    TestQuantize();
    TestRegistry();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: unexpected exception: %s\n", e.what());
    ++g_failures;
  }
  if (g_failures != 0) {
    std::fprintf(stderr, "ported_qdq_graph_test: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("ported_qdq_graph_test: all passed\n");
  return 0;
}
