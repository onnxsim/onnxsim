/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_quark_qdq.cpp: Quark's node order and marking walk
 * (quark_marking.py), the boundary quantizer pairs (quark_boundary_qdq.py)
 * and the fake-quantization graph (quark_fakequant_graph.py), directly and
 * through the pass registry. Output parity with the Python originals is
 * checked in tests/test_ported_quark_qdq.py.
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_quark_qdq.h"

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

void EnsureRegistered() {
  onnxsim::ListPassNames();  // built-ins first
  if (onnxsim::FindPass("apply_fake_quant_format") == nullptr) {
    onnxsim::RegisterQuarkQdqPasses();
  }
}

// ---------------------------------------------------------------------------

void TestNodeOrder() {
  // Kahn's sort would keep file order; Quark's seeds on the alphabetical
  // order of the graph inputs / initializers: "a" releases n_b first.
  auto m = Parse(R"(
    <ir_version: 8, opset_import: ["": 13]>
    g (float[2] b, float[2] a) => (float[2] y) {
      [n_a] u = Relu(b)
      [n_b] v = Relu(a)
      [n_c] y = Add(u, v)
    })");
  bool ok = false;
  auto order = onnxsim::QuarkNodeOrder(m, &ok);
  Check(ok && order == std::vector<int>({1, 0, 2}), "alphabetical seeding");
  auto sorted = onnxsim::QuarkSorted(m);
  Check(sorted.graph().node(0).name() == "n_b", "QuarkSorted reorders");

  auto cyc = Parse(R"(
    <ir_version: 8, opset_import: ["": 13]>
    g (float[2] x) => (float[2] y) {
      a = Add(x, b)
      b = Relu(a)
      y = Relu(b)
    })");
  onnxsim::QuarkNodeOrder(cyc, &ok);
  Check(!ok, "a cycle is reported");
  Check(onnxsim::QuarkSorted(cyc).SerializeAsString() ==
            cyc.SerializeAsString(),
        "a cycle leaves the model unchanged");
}

void TestQdqNames() {
  auto m = Parse(R"(
    <ir_version: 8, opset_import: ["": 13]>
    g (float[2] x) => (float[2] y) <int8[2] w = {1, 2}, float s = {0.5},
                                     int8 z = {0}, float xs = {0.1},
                                     int8 xz = {0}> {
      q = QuantizeLinear(x, xs, xz)
      d = DequantizeLinear(q, xs, xz)
      wd = DequantizeLinear(w, s, z)
      y = Mul(d, wd)
    })");
  auto names = onnxsim::QuarkQdqNames(m);
  Check(names["xs"] == "x_scale" && names["xz"] == "x_zero_point",
        "activation parameter names");
  Check(names["w"] == "w_quantized" && names["s"] == "w_scale" &&
            names["z"] == "w_zero_point",
        "constant parameter names");
}

void TestSkippedNodes() {
  auto m = Parse(R"(
    <ir_version: 8, opset_import: ["": 13]>
    g (float[1,4,2,2] x) => (float[1,4,2,2] y) <float[4,4,1,1] w = {
        1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1}> {
      [r] t = Relu(x)
      [c] y = Conv(t, w)
    })");
  onnxsim::QuarkMarkingOptions o;
  o.op_types = std::vector<std::string>{"Relu", "Conv"};
  std::vector<std::string> marked;
  auto skipped = onnxsim::QuarkSkippedNodes(m, o, &marked);
  Check(skipped == std::set<std::string>{"r"}, "an unmarked Relu is skipped");
  Check(marked == std::vector<std::string>({"t", "w", "y"}),
        "the Conv marks its input, weight and output");

  // a Conv visited first marks x for the Relu
  auto m2 = Parse(R"(
    <ir_version: 8, opset_import: ["": 13]>
    g (float[1,4,2,2] x) => (float[1,4,2,2] y) <float[4,4,1,1] w = {
        1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1}> {
      [c] u = Conv(x, w)
      [r] t = Relu(x)
      y = Add(u, t)
    })");
  Check(onnxsim::QuarkSkippedNodes(m2, o, nullptr).empty(),
        "a Relu behind a marked input is quantized");
  o.unquantized_ops = {"Conv"};
  Check(onnxsim::QuarkSkippedNodes(m2, o, nullptr) ==
            std::set<std::string>({"c", "r"}),
        "unquantized ops are skipped");
}

const char kBoundary[] = R"(
  <ir_version: 8, opset_import: ["": 13]>
  g (float[2] x) => (float[2] y) <float xs = {0.1}, int8 xz = {0},
                                   float ys = {0.2}, uint8 yz = {128}> {
    [qa] qx = QuantizeLinear(x, xs, xz)
    [da] dx = DequantizeLinear(qx, xs, xz)
    [mm] t = Relu(dx)
    [qb] qt = QuantizeLinear(t, ys, yz)
    [db] y = DequantizeLinear(qt, ys, yz)
  })";

void TestBoundary() {
  auto m = Parse(kBoundary);
  std::unordered_map<std::string, onnxsim::BoundaryRange> ranges;
  ranges["x"] = {-1.0, 3.0, false, false};
  ranges["t"] = {0.0, 2.55, false, false};
  int inserted = 0;
  // the Relu is promoted: its input's (int8) pair is the template, so a copy
  // of it goes in front of its uint8 output pair
  auto out = onnxsim::InsertBoundaryQuantNodes(m, &ranges, {"dx"}, {"mm"}, {},
                                               {}, &inserted);
  Check(inserted == 1, "one boundary pair");
  Check(out.graph().node_size() == 7, "two nodes added");
  const auto* s = FindInit(out, "t_additional_scale");
  const auto* z = FindInit(out, "t_additional_zero_point");
  Check(s != nullptr && z != nullptr, "scale / zero point initializers");
  if (s != nullptr && z != nullptr) {
    const float scale = onnxsim::DecodeLE<float>(s->raw_data())[0];
    // int8 symmetric over [0, 2.55]: 2 * 2.55 / 254
    Check(scale == static_cast<float>(static_cast<double>(2.55f * 2) / 254.0),
          "symmetric int8 scale");
    Check(z->data_type() == onnx::TensorProto::INT8 && z->raw_data() ==
                                                           std::string(1, '\0'),
          "int8 zero point 0");
  }
  bool rewired = false;
  for (const auto& n : out.graph().node()) {
    if (n.name() == "qb") rewired = n.input(0) != "t";
  }
  Check(rewired, "the uint8 quantizer reads the boundary pair");

  // nothing promoted, no overrides: nothing to do
  inserted = -1;
  auto same = onnxsim::InsertBoundaryQuantNodes(m, &ranges, {}, {}, {}, {},
                                                &inserted);
  Check(inserted == 0 &&
            same.SerializeAsString() == m.SerializeAsString(),
        "no promotion, no change");

  ranges["t"].nan = true;
  CheckThrows(
      [&] {
        onnxsim::InsertBoundaryQuantNodes(m, &ranges, {"dx"}, {"mm"});
      },
      "NaN detected", "a NaN range throws");
}

const char kConv[] = R"(
  <ir_version: 8, opset_import: ["": 13]>
  g (float[1,4,8,8] x) => (float[1,4,8,8] y) {
    [c] t = Conv(x, w, b)
    [r] y = Relu(t)
  })";

onnx::ModelProto ConvModel() {
  auto m = Parse(kConv);
  std::vector<float> w(16, 0.25f), b(4, 0.5f);
  *m.mutable_graph()->add_initializer() = FloatTensor("w", {4, 4, 1, 1}, w);
  *m.mutable_graph()->add_initializer() = FloatTensor("b", {4}, b);
  return m;
}

void TestFakeQuantBlock() {
  onnxsim::FakeQuantOptions o;
  o.dtype = "bfp16";
  auto out = onnxsim::ApplyFakeQuantFormat(ConvModel(), o);
  int bfp = 0;
  for (const auto& n : out.graph().node()) {
    if (n.op_type() != "BFPQuantizeDequantize") continue;
    ++bfp;
    Check(n.domain() == "com.amd.quark", "custom domain");
    int64_t axis = -100;
    for (const auto& a : n.attribute()) {
      if (a.name() == "axis") axis = a.i();
    }
    if (n.input(0) == "b") Check(axis == 0, "a 1-D bias uses axis 0");
  }
  // x, w, b, t (y is a pass-through output behind t, also quantized)
  Check(bfp == 5, "five block nodes (got " + std::to_string(bfp) + ")");
  bool cop = false;
  for (const auto& op : out.opset_import()) cop |= op.domain() == "com.amd.quark";
  Check(cop, "com.amd.quark opset added");
  CheckThrows(
      [&] {
        onnxsim::FakeQuantOptions bad;
        bad.dtype = "int3";
        onnxsim::ApplyFakeQuantFormat(ConvModel(), bad);
      },
      "not a block format", "unknown format");
}

void TestFakeQuantHalfAndFold() {
  onnxsim::FakeQuantOptions o;
  o.dtype = "bfloat16";
  auto out = onnxsim::ApplyFakeQuantFormat(ConvModel(), o);
  // the Conv -> Relu tensor goes without a pair (fused activation)
  for (const auto& n : out.graph().node()) {
    Check(n.input_size() == 0 || n.input(0) != "t_QuantizeLinear_Input",
          "no pair on a fused activation input");
  }
  const auto* zp = FindInit(out, "x_zero_point");
  Check(zp != nullptr && zp->data_type() == onnx::TensorProto::BFLOAT16 &&
            zp->int32_data_size() == 1,
        "bfloat16 zero point");

  onnxsim::FakeQuantOptions f;
  f.dtype = "mx6";
  f.fold_weights = true;
  std::vector<std::pair<std::string, int64_t>> fold;
  auto folded = onnxsim::ApplyFakeQuantFormat(ConvModel(), f, &fold);
  Check(fold.size() == 2 && fold[0].first == "w" && fold[0].second == 1 &&
            fold[1].first == "b" && fold[1].second == 0,
        "constants to fold are listed with their axes");
  for (const auto& n : folded.graph().node()) {
    Check(n.input_size() == 0 || (n.input(0) != "w" && n.input(0) != "b"),
          "no node on a folded constant");
  }
}

void TestRegistry() {
  EnsureRegistered();
  for (const char* n :
       {"quark_node_order", "quark_sorted", "quark_qdq_sorted",
        "quark_skipped_nodes", "insert_boundary_quant_nodes",
        "apply_fake_quant_format"}) {
    Check(onnxsim::FindPass(n) != nullptr, std::string("registered ") + n);
  }
  auto m = ConvModel();
  auto r = onnxsim::RunPass("apply_fake_quant_format", {m},
                            R"({"dtype": "mxint8", "attr_overrides":
                               "{\"MXQuantizeDequantize\": {\"rounding_mode\": 0}}"})");
  Check(r.model.has_value(), "apply_fake_quant_format returns a model");
  bool overridden = false;
  for (const auto& n : r.model->graph().node()) {
    for (const auto& a : n.attribute()) {
      if (a.name() == "rounding_mode") overridden = a.i() == 0;
    }
  }
  Check(overridden, "attribute override applied");

  auto order = onnxsim::RunPass("quark_node_order", {m}, "");
  Check(!order.model.has_value() &&
            order.info.AsObject().at("is_dag").AsBool(),
        "quark_node_order is an analysis");
  auto skip = onnxsim::RunPass("quark_skipped_nodes", {m},
                               R"({"op_types": ["Relu"]})");
  const auto& sk = skip.info.AsObject().at("skipped").AsArray();
  Check(sk.size() == 1 && sk[0].AsString() == "r", "skipped via registry");

  auto b = Parse(kBoundary);
  auto rb = onnxsim::RunPass(
      "insert_boundary_quant_nodes", {b},
      R"({"ranges": {"t": [0.0, 2.55]}, "promoted_tensors": ["dx"],
          "promoted_nodes": ["mm"]})");
  Check(rb.info.AsObject().at("inserted").AsInt() == 1,
        "boundary pair via registry");
}

}  // namespace

int main() {
  const std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"node order", TestNodeOrder},
      {"qdq names", TestQdqNames},
      {"skipped nodes", TestSkippedNodes},
      {"boundary", TestBoundary},
      {"fake quant block", TestFakeQuantBlock},
      {"fake quant half / fold", TestFakeQuantHalfAndFold},
      {"registry", TestRegistry},
  };
  for (const auto& [name, fn] : tests) {
    try {
      fn();
    } catch (const std::exception& e) {
      Check(false, std::string(name) + " threw: " + e.what());
    }
  }
  if (g_failures) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("ported_quark_qdq_test: all passed\n");
  return 0;
}
