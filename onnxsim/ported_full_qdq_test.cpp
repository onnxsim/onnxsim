// SPDX-License-Identifier: Apache-2.0
//
// Standalone test of the full_qdq.py port (ported_full_qdq.h): the passes
// through the registry on small hand-built models. Returns nonzero on failure.

#include "ported_full_qdq.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "pass_registry.h"
#include "raw_data_le.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK failed: " #cond \
                << "\n";                                                   \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

onnx::TensorProto FloatInit(const std::string& name,
                            const std::vector<int64_t>& dims,
                            const std::vector<float>& v) {
  onnx::TensorProto t;
  t.set_name(name);
  t.set_data_type(onnx::TensorProto::FLOAT);
  for (int64_t d : dims) t.add_dims(d);
  t.set_raw_data(onnxsim::EncodeLE(v));
  return t;
}

void AddValueInfo(onnx::ValueInfoProto* vi, const std::string& name,
                  const std::vector<int64_t>& dims) {
  vi->set_name(name);
  auto* tt = vi->mutable_type()->mutable_tensor_type();
  tt->set_elem_type(onnx::TensorProto::FLOAT);
  for (int64_t d : dims) tt->mutable_shape()->add_dim()->set_dim_value(d);
}

onnx::NodeProto* AddNode(onnx::GraphProto* g, const std::string& op,
                         const std::vector<std::string>& in,
                         const std::vector<std::string>& out) {
  auto* n = g->add_node();
  n->set_op_type(op);
  n->set_name(out[0]);
  for (const auto& i : in) n->add_input(i);
  for (const auto& o : out) n->add_output(o);
  return n;
}

// x -> Conv(W, B) -> Relu -> MaxPool -> y
onnx::ModelProto ConvModel() {
  onnx::ModelProto m;
  m.set_ir_version(8);
  auto* op = m.add_opset_import();
  op->set_domain("");
  op->set_version(17);
  auto* g = m.mutable_graph();
  g->set_name("g");
  AddValueInfo(g->add_input(), "x", {1, 2, 4, 4});
  AddValueInfo(g->add_output(), "y", {1, 3, 2, 2});
  std::vector<float> w(3 * 2);
  for (size_t i = 0; i < w.size(); ++i)
    w[i] = 0.25f * static_cast<float>(i) - 0.6f;
  *g->add_initializer() = FloatInit("W", {3, 2, 1, 1}, w);
  *g->add_initializer() = FloatInit("B", {3}, {0.1f, -0.2f, 0.3f});
  AddNode(g, "Conv", {"x", "W", "B"}, {"c"});
  AddNode(g, "Relu", {"c"}, {"r"});
  auto* mp = AddNode(g, "MaxPool", {"r"}, {"y"});
  auto* a = mp->add_attribute();
  a->set_name("kernel_shape");
  a->set_type(onnx::AttributeProto::INTS);
  a->add_ints(2);
  a->add_ints(2);
  auto* s = mp->add_attribute();
  s->set_name("strides");
  s->set_type(onnx::AttributeProto::INTS);
  s->add_ints(2);
  s->add_ints(2);
  return m;
}

const onnx::NodeProto* Producer(const onnx::GraphProto& g,
                                const std::string& name) {
  for (const auto& n : g.node()) {
    for (const auto& o : n.output()) {
      if (o == name) return &n;
    }
  }
  return nullptr;
}

const onnx::TensorProto* InitOf(const onnx::GraphProto& g,
                                const std::string& name) {
  for (const auto& t : g.initializer()) {
    if (t.name() == name) return &t;
  }
  return nullptr;
}

int Count(const onnx::GraphProto& g, const std::string& op) {
  int n = 0;
  for (const auto& x : g.node()) n += x.op_type() == op;
  return n;
}

void TestListActivations() {
  const auto m = ConvModel();
  auto r = onnxsim::RunPass("list_full_qdq_activations", {m}, "{}");
  std::vector<std::string> names;
  for (const auto& v : r.info.AsObject().at("names").AsArray()) {
    names.push_back(v.AsString());
  }
  CHECK((names == std::vector<std::string>{"x", "c", "r", "y"}));
  CHECK(r.model.has_value());
}

void TestQuantize() {
  const auto m = ConvModel();
  const std::string ranges =
      R"({"ranges": {"x": [-1, 1], "c": [-2, 3], "r": [0, 3], "y": [0, 3]}})";
  auto r = onnxsim::RunPass("quantize_full_qdq", {m}, ranges);
  CHECK(r.model.has_value());
  const auto& g = r.model->graph();
  // the Relu is folded into the Conv's output quantizer, MaxPool shares it
  CHECK(Count(g, "Relu") == 0);
  CHECK(Count(g, "QuantizeLinear") == 3);  // x, r (Conv output), y
  const auto* conv = Producer(g, "r/f");
  CHECK(conv != nullptr && conv->op_type() == "Conv");
  // weight: int8 per output channel, symmetric
  const auto* wdq = Producer(g, conv->input(1));
  CHECK(wdq != nullptr && wdq->op_type() == "DequantizeLinear");
  const auto* wq = InitOf(g, wdq->input(0));
  CHECK(wq != nullptr && wq->data_type() == onnx::TensorProto::INT8);
  const auto* ws = InitOf(g, wdq->input(1));
  CHECK(ws != nullptr && ws->dims_size() == 1 && ws->dims(0) == 3);
  // bias: int32 at x_scale * w_scale
  const auto* bdq = Producer(g, conv->input(2));
  CHECK(bdq != nullptr);
  const auto* bq = InitOf(g, bdq->input(0));
  CHECK(bq != nullptr && bq->data_type() == onnx::TensorProto::INT32);
  const auto xs =
      onnxsim::DecodeLE<float>(InitOf(g, "x/qdq1/scale")->raw_data());
  const auto wsv = onnxsim::DecodeLE<float>(ws->raw_data());
  const auto bs =
      onnxsim::DecodeLE<float>(InitOf(g, bdq->input(1))->raw_data());
  CHECK(xs.size() == 1 && std::fabs(xs[0] - 2.0f / 255.0f) < 1e-9f);
  for (int c = 0; c < 3; ++c) CHECK(bs[c] == xs[0] * wsv[c]);
  // the folded range starts at 0: zero point 0
  const auto* rq = Producer(g, "r/q");
  CHECK(rq != nullptr);
  const auto& zp = InitOf(g, rq->input(2))->raw_data();
  CHECK(zp.size() == 1 && zp[0] == 0);
  CHECK(r.info.AsObject().at("warnings").AsArray().empty());
}

void TestErrors() {
  const auto m = ConvModel();
  bool threw = false;
  try {
    onnxsim::RunPass("quantize_full_qdq", {m}, R"({"ranges": {"x": [0, 1]}})");
  } catch (const std::invalid_argument& e) {
    threw = std::string(e.what()).find(
                "no calibration data and no ranges for 3") != std::string::npos;
  }
  CHECK(threw);
  threw = false;
  try {
    onnxsim::RunPass("quantize_full_qdq", {m}, R"({"weight_dtype": "uint16"})");
  } catch (const std::invalid_argument& e) {
    threw = std::string(e.what()) == "unsupported weight_dtype: 'uint16'";
  }
  CHECK(threw);
}

void TestQuantizedIoAndSampling() {
  const auto m = ConvModel();
  auto q = onnxsim::RunPass(
      "quantize_full_qdq", {m},
      R"({"per_channel": false, "ranges": {"x": [-1, 1], "c": [-2, 3], "r": [0, 3], "y": [0, 3]}})");
  auto io = onnxsim::RunPass("quantized_io", {*q.model}, "{}");
  const auto& g = io.model->graph();
  CHECK(g.input(0).type().tensor_type().elem_type() ==
        onnx::TensorProto::UINT8);
  CHECK(g.output(0).type().tensor_type().elem_type() ==
        onnx::TensorProto::UINT8);
  const auto& order = io.info.AsObject().at("order").AsArray();
  CHECK(order.size() == 2 && order[0].AsString() == "x" &&
        order[1].AsString() == "y");
  const auto& x =
      io.info.AsObject().at("tensors").AsObject().at("x").AsObject();
  CHECK(x.at("dtype").AsString() == "uint8");
  CHECK(x.at("zero_point").AsInt() == 128);

  auto s = onnxsim::RunPass("sampling_coordinate_tensors", {m}, "{}");
  CHECK(s.info.AsObject().at("names").AsArray().empty());
  CHECK(!s.model.has_value());
}

}  // namespace

int main() {
  onnxsim::ListPassNames();
  if (onnxsim::FindPass("quantize_full_qdq") == nullptr) {
    onnxsim::RegisterFullQdqPasses();
  }
  try {
    TestListActivations();
    TestQuantize();
    TestErrors();
    TestQuantizedIoAndSampling();
  } catch (const std::exception& e) {
    std::cerr << "exception: " << e.what() << "\n";
    return 1;
  }
  if (g_failures) {
    std::cerr << g_failures << " failure(s)\n";
    return 1;
  }
  std::cout << "ported_full_qdq_test: OK\n";
  return 0;
}
