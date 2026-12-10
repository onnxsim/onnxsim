/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_shape_cost.cpp: shape_cost_bounds, shape_cost_node,
 * shape_cost_verify_arena and index_facts, directly and through the pass
 * registry. Parity with the Python originals is checked in
 * tests/test_ported_shape_cost.py.
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_shape_cost.h"

#include <onnx/onnx_pb.h>

#include <cstdio>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "json_lite.h"
#include "onnx/defs/parser.h"
#include "pass_registry.h"

namespace {

namespace sc = onnxsim::shape_cost;
namespace sr = onnxsim::sr;

int g_failures = 0;

void Check(bool condition, const std::string& what) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failures;
  }
}

onnx::ModelProto Parse(const std::string& text) {
  onnx::ModelProto m;
  const auto status = onnx::OnnxParser::Parse(m, text.c_str());
  if (!status.IsOK()) {
    throw std::runtime_error("parse failed: " + status.ErrorMessage());
  }
  return m;
}

const sc::TensorBound* Find(const sc::CostBounds& cb, const std::string& n) {
  for (const auto& t : cb.tensors) {
    if (t.name == n) return &t;
  }
  return nullptr;
}

onnx::TensorProto FloatTensor(const std::string& name,
                              const std::vector<int64_t>& dims) {
  onnx::TensorProto t;
  t.set_name(name);
  t.set_data_type(onnx::TensorProto::FLOAT);
  int64_t n = 1;
  for (int64_t d : dims) {
    t.add_dims(d);
    n *= d;
  }
  for (int64_t k = 0; k < n; ++k) t.add_float_data(0.01f * float(k % 7));
  return t;
}

const char* kConvNet = R"(
  <ir_version: 8, opset_import: ["" : 17]>
  g (float[N,3,H,W] x) => (float[N,10] y) {
    c1 = Conv <pads = [1, 1, 1, 1]> (x, W1)
    r1 = Relu(c1)
    p1 = MaxPool <kernel_shape = [2, 2], strides = [2, 2]> (r1)
    gp = GlobalAveragePool(p1)
    fl = Flatten(gp)
    y = Gemm <transB = 1> (fl, W3)
  }
)";

onnx::ModelProto ConvNet() {
  auto m = Parse(kConvNet);
  *m.mutable_graph()->add_initializer() = FloatTensor("W1", {8, 3, 3, 3});
  *m.mutable_graph()->add_initializer() = FloatTensor("W3", {10, 8});
  return m;
}

void TestConvNetBounds() {
  sc::BoundsOptions o;
  o.dim_ranges["N"] = sc::DimRange{1, 4, false};
  o.dim_ranges["H"] = sc::DimRange{8, 32, false};
  o.dim_ranges["W"] = sc::DimRange{8, 32, false};
  const auto cb = sc::Bounds(ConvNet(), o);
  const auto* c1 = Find(cb, "c1");
  Check(c1 && c1->kind == "activation", "conv: c1 present");
  Check(c1 && c1->bytes == sc::Bound{1 * 8 * 8 * 8 * 4, 4 * 8 * 32 * 32 * 4},
        "conv: c1 bytes");
  const auto* p1 = Find(cb, "p1");
  Check(p1 && p1->shape && (*p1->shape)[2] == sr::Rng(4, 16),
        "conv: pooled H in [4, 16]");
  Check(cb.complete && cb.notes.empty(), "conv: complete, no notes");
  Check(cb.weight_bytes == (8 * 3 * 3 * 3 + 10 * 8) * 4, "conv: weights");
  // Conv MACs: out numel * C_in * k*k; Gemm M*N*K
  const int64_t lo = 1 * 8 * 8 * 8 * 27 + 1 * 10 * 8;
  const int64_t hi = 4 * 8 * 32 * 32 * 27 + 4 * 10 * 8;
  Check(cb.macs == sc::Bound{lo, hi}, "conv: macs");
  Check(cb.arena.has_value() && cb.arena->verified, "conv: arena verified");
  Check(cb.arena && cb.arena->arena_bytes <= cb.arena->naive_bytes,
        "conv: arena <= naive");
  Check(cb.peak_live_bytes.hi.has_value() &&
            *cb.peak_live_bytes.hi ==
                *cb.peak_activation_bytes.hi + cb.weight_bytes,
        "conv: peak = activations + weights");
}

void TestUnboundedAndNotes() {
  sc::BoundsOptions o;
  o.dim_ranges["N"] = sc::DimRange{1, 4, false};
  const auto cb = sc::Bounds(ConvNet(), o);
  Check(!cb.peak_live_bytes.hi && !cb.arena, "open dims: unbounded, no arena");
  Check(!cb.notes.empty() &&
            cb.notes[0] ==
                "dimension(s) without a range, treated as unbounded: H, W",
        "open dims: note names H and W");
  Check(!cb.unbounded_tensors.empty() && cb.unbounded_tensors[0] == "x",
        "open dims: x is unbounded");
}

void TestControlFlowAndUnknownDomain() {
  auto m = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17, "custom" : 1]>
    g (float[2,3] x, bool c) => (float[2,3] y, float[K,L] z) {
      z = custom.Thing(x)
      y = If(c) <then_branch = g1 () => (float[2,3] t) { t = Relu(x) },
                 else_branch = g2 () => (float[2,3] e) { e = Neg(x) }>
    }
  )");
  const auto cb = sc::Bounds(m);
  Check(!cb.complete, "If: incomplete");
  Check(!cb.macs.hi && !cb.mem_access_bytes.hi, "If: totals unbounded");
  const auto* z = Find(cb, "z");
  Check(z && !z->shape && z->note == "shape unknown (output of Thing)",
        "unknown domain: z unknown");
}

void TestDtypeWidths() {
  auto m = Parse(R"(
    <ir_version: 10, opset_import: ["" : 21]>
    g (bfloat16[4,4] x, int4[8] q, string[3] s) => (bfloat16[4,4] y) {
      y = Relu(x)
    }
  )");
  const auto cb = sc::Bounds(m);
  Check(Find(cb, "x")->bytes == sc::Bound{32, 32}, "bf16: 2 bytes");
  Check(Find(cb, "q")->bytes == sc::Bound{4, 4}, "int4: half a byte");
  Check(!Find(cb, "s")->bytes.bounded() &&
            Find(cb, "s")->note == "element type has no fixed width",
        "string: no fixed width");
}

void TestShapeFallbackRules() {
  onnx::NodeProto conv;
  conv.set_op_type("Conv");
  conv.add_input("x");
  conv.add_input("w");
  conv.add_output("y");
  auto* a = conv.add_attribute();
  a->set_name("strides");
  a->set_type(onnx::AttributeProto::INTS);
  a->add_ints(2);
  a->add_ints(2);
  std::unordered_map<std::string, onnxsim::interval::Interval> iv;
  const sr::Shape x = {sr::Rng(1, 4), sr::Exact(3), sr::Rng(8, 17),
                       sr::Exact(9)};
  const sr::Shape w = sr::FromInts({5, 3, 3, 3});
  const auto out = sc::ShapeFallback(conv, {x, w}, iv);
  Check(out.size() == 1 && out[0] &&
            *out[0] == sr::Shape({sr::Rng(1, 4), sr::Exact(5), sr::Rng(3, 8),
                                  sr::Exact(4)}),
        "fallback: strided conv");
  onnx::NodeProto unk;
  unk.set_op_type("NoSuchOp");
  unk.add_output("a");
  unk.add_output("b");
  const auto none = sc::ShapeFallback(unk, {}, iv);
  Check(none.size() == 2 && !none[0] && !none[1], "fallback: unknown op");
  // Python raises for a missing required attribute: so does the port
  onnx::NodeProto pool;
  pool.set_op_type("MaxPool");
  pool.add_input("x");
  pool.add_output("y");
  bool threw = false;
  try {
    sc::ShapeFallback(pool, {x}, iv);
  } catch (const std::exception&) {
    threw = true;
  }
  Check(threw, "fallback: MaxPool without kernel_shape raises");
}

onnxsim::json::Value Run(const std::string& pass, const onnx::ModelProto& m,
                         const std::string& options) {
  return onnxsim::RunPass(pass, {&m}, options, nullptr, nullptr).info;
}

void TestNodePass() {
  // Resize with a fractional scale: widened by one on both sides
  auto m = Parse(R"(
    <ir_version: 8, opset_import: ["" : 13]>
    g (float[N,2,H,W] x) => (float y) <float[4] sc = {1.0, 1.0, 1.5, 2.0}, float[0] roi = {}> {
      y = Resize <mode = "nearest"> (x, roi, sc)
    }
  )");
  const auto info = Run("shape_cost_node", m,
                        R"({"shapes": "{\"x\": [[1, 3, null], [2, 2, null], )"
                        R"([4, 9, null], [2, 5, null]]}"})");
  const auto& o = info.AsObject();
  const auto& shape = o.at("outputs").AsArray()[0].AsArray();
  Check(shape.size() == 4 && shape[2].AsArray()[0].AsInt() == 5 &&
            shape[2].AsArray()[1].AsInt() == 14 &&
            shape[3].AsArray()[0].AsInt() == 4 &&
            shape[3].AsArray()[1].AsInt() == 10,
        "node pass: Resize scales 1.5 / 2");
  Check(o.at("macs").is_null(), "node pass: Resize is not a MAC op");

  auto mm = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    g (float[B,4] a, float[4,6] b) => (float y) {
      y = MatMul(a, b)
    }
  )");
  const auto mi = Run(
      "shape_cost_node", mm,
      R"({"shapes": "{\"a\": [[1, 3, \"B\"], [4, 4, null]], \"y\": [[1, 3, null], [6, 6, null]]}",)"
      R"( "alias_pairs": "[[\"a\", \"y\"]]"})");
  const auto& macs = mi.AsObject().at("macs").AsArray();
  Check(macs[0].AsInt() == 24 && macs[1].AsInt() == 72, "node pass: MatMul");
  Check(!mi.AsObject().at("alias").AsArray()[0].AsBool(),
        "node pass: MatMul never aliases");
}

void TestVerifyArena() {
  auto m = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    g (float[N,8] a, float[M,8] b) => (float[Q,8] y) {
      r = Relu(a)
      s = Add(r, b)
      y = Relu(s)
    }
  )");
  sc::BoundsOptions o;
  o.dim_ranges["N"] = sc::DimRange{1, 4, false};
  o.dim_ranges["M"] = sc::DimRange{1, 4, false};
  const auto cb = sc::Bounds(m, o);
  Check(cb.arena && cb.arena->verified, "verify: plan found");
  Check(cb.arena && cb.arena->tensor_offsets.at("s").first !=
                        cb.arena->tensor_offsets.at("r").first,
        "verify: binary op not aliased at dynamic shapes");
  std::map<std::string, std::pair<int64_t, int64_t>> bad = {{"a", {0, 128}},
                                                            {"b", {128, 128}},
                                                            {"r", {256, 128}},
                                                            {"s", {256, 128}},
                                                            {"y", {384, 128}}};
  const auto [ok, why] =
      sc::VerifyPlan(m, bad, 1024, cb.tensors, {"a", "b"}, {"y"});
  Check(!ok && why == "'r' and 's' are live together and overlap",
        "verify: overlap rejected (" + why + ")");
  auto good = bad;
  good["s"] = {384, 128};
  good["y"] = {256, 128};
  Check(sc::VerifyPlan(m, good, 1024, cb.tensors, {"a", "b"}, {"y"}).first,
        "verify: good plan accepted");
  auto small = good;
  small["r"] = {256, 1};
  Check(sc::VerifyPlan(m, small, 1024, cb.tensors, {"a", "b"}, {"y"}).second ==
            "slot of 'r' (1) is smaller than its upper bound "
            "(128)",
        "verify: small slot rejected");
}

void TestIndexFacts() {
  auto m = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    g (float[4,5] x, int64[3] i, int64[2] s) => (float y, float z) <int64[2] e = {9, 9}> {
      y = Gather <axis = 0> (x, i)
      z = Slice(x, s, e)
    }
  )");
  const auto info = Run(
      "index_facts", m,
      R"({"input_ranges": "{\"i\": {\"min\": 0, \"max\": 3}, \"s\": {\"min\": [5, -1], \"max\": [7, \"inf\"]}}"})");
  const auto& facts = info.AsObject().at("facts").AsArray();
  Check(facts.size() == 3, "facts: one Gather + two Slice starts");
  if (facts.size() == 3) {
    Check(facts[0].AsObject().at("verdict").AsString() == "in_range",
          "facts: gather in range");
    Check(facts[0].AsObject().at("detail").AsString() ==
              "index in [0, 3] is valid for axis size >= 4",
          "facts: gather detail");
    Check(facts[1].AsObject().at("verdict").AsString() == "out_of_range",
          "facts: slice start 0 out of range");
    Check(facts[2].AsObject().at("verdict").AsString() == "unknown" &&
              facts[2].AsObject().at("index_hull").AsArray()[1].AsString() ==
                  "inf",
          "facts: unbounded start");
  }
}

void TestRegistryBounds() {
  const auto info = Run(
      "shape_cost_bounds", ConvNet(),
      R"({"dim_ranges": "{\"N\": [1, 4], \"H\": 16, \"W\": [8, 16]}", "plan_arena": false})");
  const auto& o = info.AsObject();
  Check(o.at("arena").is_null(), "registry: no arena when not asked");
  Check(o.at("complete").AsBool(), "registry: complete");
  Check(o.at("macs").AsArray()[1].AsInt() == 4 * 8 * 16 * 16 * 27 + 4 * 80,
        "registry: macs hi");
  bool threw = false;
  try {
    Run("shape_cost_bounds", ConvNet(), R"({"dim_ranges": "{\"N\": [1]}"})");
  } catch (const std::exception&) {
    threw = true;
  }
  Check(threw, "registry: malformed dim range rejected");
}

}  // namespace

int main() {
  onnxsim::ListPassNames();
  if (onnxsim::FindPass("shape_cost_bounds") == nullptr) {
    onnxsim::RegisterShapeCostPasses();
  }
  for (const char* p : {"shape_cost_bounds", "shape_cost_node",
                        "shape_cost_verify_arena", "index_facts"}) {
    Check(onnxsim::FindPass(p) != nullptr, std::string("registered: ") + p);
  }
  const std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"ConvNetBounds", TestConvNetBounds},
      {"UnboundedAndNotes", TestUnboundedAndNotes},
      {"ControlFlowAndUnknownDomain", TestControlFlowAndUnknownDomain},
      {"DtypeWidths", TestDtypeWidths},
      {"ShapeFallbackRules", TestShapeFallbackRules},
      {"NodePass", TestNodePass},
      {"VerifyArena", TestVerifyArena},
      {"IndexFacts", TestIndexFacts},
      {"RegistryBounds", TestRegistryBounds},
  };
  for (const auto& [name, fn] : tests) {
    try {
      fn();
    } catch (const std::exception& e) {
      std::fprintf(stderr, "FAIL: %s threw: %s\n", name, e.what());
      ++g_failures;
    }
  }
  if (g_failures) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("ported_shape_cost_test: all passed\n");
  return 0;
}
