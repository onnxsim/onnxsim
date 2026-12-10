/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_range_opt.cpp (range_opt_analyze / range_opt_apply /
 * range_opt_edit / range_opt_stamp), directly and through the pass registry.
 * Output parity with the original Python module is checked in
 * tests/test_ported_range_opt.py.
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_range_opt.h"

#include <onnx/onnx_pb.h>

#include <cstdio>
#include <functional>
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

onnx::ModelProto Parse(const std::string& body) {
  onnx::ModelProto m;
  const std::string text = "<ir_version: 8, opset_import: [\"\" : 15]> " + body;
  const auto status = onnx::OnnxParser::Parse(m, text.c_str());
  if (!status.IsOK()) {
    throw std::runtime_error("parse failed: " + status.ErrorMessage());
  }
  return m;
}

// {"input_ranges": "<ranges>"<rest>}: the range options are JSON strings.
std::string R(const std::string& ranges, const std::string& rest = "") {
  return "{\"input_ranges\": " + onnxsim::json::Quote(ranges) + rest + "}";
}

std::vector<std::string> Ops(const onnx::ModelProto& m) {
  std::vector<std::string> out;
  for (const auto& n : m.graph().node()) out.push_back(n.op_type());
  return out;
}

bool HasOp(const onnx::ModelProto& m, const std::string& op) {
  for (const auto& n : m.graph().node()) {
    if (n.op_type() == op) return true;
  }
  return false;
}

std::string Meta(const onnx::ModelProto& m, const std::string& key) {
  for (const auto& p : m.metadata_props()) {
    if (p.key() == key) return p.value();
  }
  return "<none>";
}

const onnxsim::json::Value* Find(const onnxsim::json::Value& v,
                                 const std::string& key) {
  const auto& o = v.AsObject();
  auto it = o.find(key);
  return it == o.end() ? nullptr : &it->second;
}

std::vector<onnxsim::json::Value> Rewrites(const onnx::ModelProto& m,
                                           const std::string& opts) {
  auto r = onnxsim::RunPass("range_opt_analyze", {m}, opts);
  Check(!r.model.has_value(), "range_opt_analyze returns no model");
  return Find(r.info, "rewrites")->AsArray();
}

std::vector<std::string> Fired(const std::vector<onnxsim::json::Value>& rws) {
  std::vector<std::string> out;
  for (const auto& r : rws) {
    if (Find(r, "applies")->AsBool())
      out.push_back(Find(r, "rule")->AsString());
  }
  return out;
}

bool Contains(const std::vector<std::string>& v, const std::string& s) {
  for (const auto& x : v) {
    if (x == s) return true;
  }
  return false;
}

void TestDeadRelu() {
  const auto m = Parse(
      "m (float[4] x) => (float[4] y) { c = Constant<value = float[4] "
      "{0.5, 0.5, 0.5, 0.5}>()  a = Add(x, c)  y = Relu(a) }");
  const auto rws = Rewrites(m, R(R"([["x", 1.0, 2.0]])"));
  Check(Contains(Fired(rws), "dead_relu"), "dead_relu fires on [1, 2]");
  Check(!Contains(Fired(Rewrites(m, R(R"([["x", -1, 2]])"))), "dead_relu"),
        "dead_relu does not fire on [-1, 2]");
  Check(!Contains(Fired(Rewrites(m, "{}")), "dead_relu"),
        "no range: nothing provable");
  auto r = onnxsim::RunPass("range_opt_apply", {m}, R(R"([["x", 1.0, 2.0]])"));
  Check(!HasOp(*r.model, "Relu"), "apply removes the Relu");
  // the Relu was a graph output: an Identity keeps the name
  Check(
      Ops(*r.model) == std::vector<std::string>{"Constant", "Add", "Identity"},
      "bypassed graph output becomes Identity");
  Check(r.model->graph().node(2).name() == "Relu_2_bypass",
        "Identity named after the node");
  Check(Meta(*r.model, "onnxsim.precondition.range.x") ==
            "{\"min\": 1.0, \"max\": 2.0}",
        "precondition metadata as json.dumps writes it: " +
            Meta(*r.model, "onnxsim.precondition.range.x"));
  Check(Meta(*r.model, "onnxsim.range_opt.log") ==
            "[{\"rule\": \"dead_relu\", \"node\": \"Relu#2\", \"op_type\": "
            "\"Relu\", \"description\": \"Relu(a) is the identity: a in [1.5, "
            "2.5] is non-negative\", \"unconditional\": false, "
            "\"interface_change\": false}]",
        "log metadata: " + Meta(*r.model, "onnxsim.range_opt.log"));
  const auto& log = Find(r.info, "log")->AsArray();
  Check(log.size() == 2, "log: the rewrite and the fp16 report");
  Check(Find(log[0], "applied")->AsBool() &&
            Find(log[0], "pass_no")->AsInt() == 0,
        "applied in pass 0");
  Check(!Find(log[1], "applied")->AsBool() &&
            Find(log[1], "rule")->AsString() == "fp16_risk",
        "report-only fp16_risk");
}

void TestUnconditionalNeedsNoPrecondition() {
  const auto m = Parse(
      "m (float[4] x) => (float[4] y) { s = Sigmoid(x)  t = Relu(s)  y = "
      "Mul(t, t) }");
  auto r = onnxsim::RunPass("range_opt_apply", {m}, R(R"({"x": [-3, 3]})"));
  Check(!HasOp(*r.model, "Relu"), "Relu after Sigmoid removed");
  Check(r.model->graph().node(1).input(0) == "s" &&
            r.model->graph().node(1).input(1) == "s",
        "consumer rewired to the Relu's operand");
  Check(Meta(*r.model, "onnxsim.precondition.range.x") == "<none>",
        "unconditional rewrite needs no precondition");
}

void TestAbsClipWhere() {
  const auto m = Parse(
      "m (float[4] x) => (float[4] y) {"
      " lo = Constant<value = float {0.0}>()"
      " hi = Constant<value = float {6.0}>()"
      " a = Abs(x)  c = Clip(x, lo, hi)  z = Constant<value = float {0.0}>()"
      " b = Greater(x, z)  w = Where(b, a, c)  s = Add(a, c)  y = Add(s, w) }");
  auto rws = Rewrites(m, R(R"([["x", -3.0, -1.0]])"));
  const auto fired = Fired(rws);
  Check(Contains(fired, "dead_abs"), "Abs of a negative operand");
  Check(Contains(fired, "decided_where"), "Where decided False");
  Check(Contains(fired, "dead_clip"), "Clip drops its max bound");
  auto r =
      onnxsim::RunPass("range_opt_apply", {m}, R(R"([["x", -3.0, -1.0]])"));
  Check(HasOp(*r.model, "Neg") && !HasOp(*r.model, "Abs"), "Abs -> Neg");
  Check(!HasOp(*r.model, "Where"), "Where removed");
  for (const auto& n : r.model->graph().node()) {
    if (n.op_type() == "Clip") Check(n.input_size() == 2, "Clip max dropped");
  }
}

void TestNarrowing() {
  const auto m = Parse(
      "m (float[10, 4] x, int64[3] ids) => (float[3, 4] y, float[?, ?] z) {"
      " i = Constant<value = int64[3] {0, 3, 9}>()"
      " g = Gather<axis = 0>(x, i)  h = Gather<axis = 0>(x, ids)"
      " y = Add(g, h)"
      " s = Constant<value = int64[1] {1}>()"
      " e = Constant<value = int64[1] {9223372036854775807}>()"
      " z = Slice(x, s, e) }");
  auto rws = Rewrites(m, R(R"([["ids", 0, 9]])"));
  int narrowed = 0;
  bool input_proposed = false;
  for (const auto& r : rws) {
    const std::string rule = Find(r, "rule")->AsString();
    if (rule == "narrow_const_index") ++narrowed;
    if (rule == "narrow_input") {
      input_proposed = true;
      Check(!Find(r, "applies")->AsBool(), "interface change not allowed");
    }
  }
  Check(narrowed == 3, "three constant index tensors narrowed");
  Check(input_proposed, "int64 input proposed for narrowing");
  auto r = onnxsim::RunPass(
      "range_opt_apply", {m},
      R(R"([["ids", 0, 9]])", ", \"allow_interface_change\": true"));
  Check(r.model->graph().input(1).type().tensor_type().elem_type() ==
            onnx::TensorProto::INT32,
        "graph input retyped");
  for (const auto& n : r.model->graph().node()) {
    if (n.op_type() != "Constant") continue;
    const auto& t = n.attribute(0).t();
    Check(t.data_type() == onnx::TensorProto::INT32, "constant retyped");
    const auto v = onnxsim::DecodeLE<int32_t>(t.raw_data());
    if (n.output(0) == "e") {
      Check(v.size() == 1 && v[0] == 2147483647, "Slice end clamped");
    }
    if (n.output(0) == "i") {
      Check(v == std::vector<int32_t>({0, 3, 9}), "Gather indices kept");
    }
  }
}

void TestSoftmaxAndIf() {
  const auto sm = Parse(
      "m (float[2, 16] x) => (float[2, 16] y) {"
      " m = ReduceMax<axes = [-1], keepdims = 1>(x)  d = Sub(x, m)"
      " e = Exp(d)  ax = Constant<value = int64[1] {1}>()"
      " s = ReduceSum(e, ax)  y = Div(e, s) }");
  auto r = onnxsim::RunPass("range_opt_apply", {sm}, R(R"([["x", -5, 5]])"));
  Check(!HasOp(*r.model, "ReduceMax") && !HasOp(*r.model, "Sub"),
        "softmax max subtraction dropped");
  auto r2 = onnxsim::RunPass("range_opt_apply", {sm}, R(R"([["x", -5, 87]])"));
  Check(HasOp(*r2.model, "ReduceMax"), "kept when exp could overflow");

  const auto im = Parse(
      "m (float[4] x) => (float[4] y) {"
      " c = ReduceMax<keepdims = 0>(x)  t = Constant<value = float {0.0}>()"
      " b = Greater(c, t)"
      " y = If(b) <then_branch = g1 () => (float[4] o1) { o1 = Relu(x) },"
      " else_branch = g2 () => (float[4] o2) { o2 = Neg(x) }> }");
  auto r3 = onnxsim::RunPass("range_opt_apply", {im}, R(R"([["x", -3, -1]])"));
  Check(!HasOp(*r3.model, "If") && HasOp(*r3.model, "Neg"),
        "If inlined to its else branch");
  Check(r3.model->graph().node(r3.model->graph().node_size() - 1).op_type() ==
            "Identity",
        "inlined branch output feeds the graph output through Identity");
}

void TestErrorsAndHelpers() {
  const auto m = Parse("m (float[4] x) => (float[4] y) { y = Relu(x) }");
  CheckThrows([&] { onnxsim::RunPass("range_opt_apply", {m}, "{}"); },
              "needs at least one input range", "apply without ranges");
  CheckThrows(
      [&] {
        onnxsim::RunPass("range_opt_analyze", {m}, R"({"rules": ["x"]})");
      },
      "unknown rule(s): ['x']", "unknown rule");
  // annotations count as ranges; nested bounds and "inf" strings decode
  onnx::ModelProto a = m;
  auto* e = a.add_metadata_props();
  e->set_key("onnxsim.range.x");
  e->set_value(R"({"min": [0.0, 1.0, 2.0, 3.0], "max": null})");
  auto r = onnxsim::RunPass("range_opt_apply", {a}, "{}");
  Check(!HasOp(*r.model, "Relu"), "annotation range is used");
  Check(Meta(*r.model, "onnxsim.precondition.range.x") ==
            "{\"min\": [0.0, 1.0, 2.0, 3.0], \"max\": null}",
        "per-element precondition: " +
            Meta(*r.model, "onnxsim.precondition.range.x"));
  // edit + stamp passes
  auto an =
      onnxsim::RunPass("range_opt_analyze", {m}, R(R"([["x", 1, "inf"]])"));
  const auto& rws = Find(an.info, "rewrites")->AsArray();
  Check(rws.size() >= 1 && Find(rws[0], "proof")
                                   ->AsArray()[1]
                                   .AsArray()[1]
                                   .AsArray()[1]
                                   .AsString() == "inf",
        "non-finite proof floats are strings");
  auto ed = onnxsim::RunPass(
      "range_opt_edit", {m},
      "{\"rewrites\": " +
          onnxsim::json::Quote(onnxsim::json::Value::Array({rws[0]}).Dump()) +
          "}");
  Check(Find(ed.info, "done")->AsArray().size() == 1, "edit applied it");
  Check(ed.model->metadata_props_size() == 0, "edit adds no metadata");
  auto st = onnxsim::RunPass(
      "range_opt_stamp", {*ed.model},
      R(R"([["x", 1, "inf"]])",
        ", \"log\": " +
            onnxsim::json::Quote(
                "[{\"rule\": \"dead_relu\", \"node\": \"n\xc3\xa9\", "
                "\"op_type\": \"Relu\", \"description\": \"d\\\"q\", "
                "\"unconditional\": false}]")));
  Check(Meta(*st.model, "onnxsim.precondition.range.x") ==
            "{\"min\": 1.0, \"max\": null}",
        "stamp precondition");
  Check(Meta(*st.model, "onnxsim.range_opt.log") ==
            "[{\"rule\": \"dead_relu\", \"node\": \"n\\u00e9\", \"op_type\": "
            "\"Relu\", \"description\": \"d\\\"q\", \"unconditional\": false, "
            "\"interface_change\": false}]",
        "stamp log with ensure_ascii escapes: " +
            Meta(*st.model, "onnxsim.range_opt.log"));
}

void TestDirectApi() {
  const auto m = Parse(
      "m (int64[4] x) => (int64[4] y) { a = Cast<to = 1>(x)  y = Cast<to = "
      "7>(a) }");
  onnxsim::range_opt::AnalyzeOptions o;
  o.input_ranges.push_back({"x",
                            {onnxsim::interval::Array::Double({}, {0.0}),
                             onnxsim::interval::Array::Double({}, {100.0})}});
  const auto rws = onnxsim::range_opt::Analyze(m, o);
  bool roundtrip = false;
  for (const auto& rw : rws)
    roundtrip = roundtrip || rw.rule == "cast_roundtrip";
  Check(roundtrip, "int64 -> float -> int64 on [0, 100] is lossless");
  std::vector<onnxsim::range_opt::LogEntry> log;
  const auto out = onnxsim::range_opt::Apply(m, o, 4, &log);
  Check(out.graph().node_size() == 1 &&
            out.graph().node(0).op_type() == "Identity",
        "Cast pair replaced by Identity of the input");
  // 2^40 does not fit float32's 24-bit mantissa
  o.input_ranges[0].second.second =
      onnxsim::interval::Array::Double({}, {1099511627776.0});
  bool again = false;
  for (const auto& rw : onnxsim::range_opt::Analyze(m, o))
    again = again || rw.rule == "cast_roundtrip";
  Check(!again, "not lossless beyond 2^24");
}

}  // namespace

int main() {
  onnxsim::ListPassNames();
  if (onnxsim::FindPass("range_opt_apply") == nullptr) {
    onnxsim::RegisterRangeOptPasses();
  }
  const std::vector<std::pair<const char*, void (*)()>> tests = {
      {"DeadRelu", TestDeadRelu},
      {"UnconditionalNeedsNoPrecondition",
       TestUnconditionalNeedsNoPrecondition},
      {"AbsClipWhere", TestAbsClipWhere},
      {"Narrowing", TestNarrowing},
      {"SoftmaxAndIf", TestSoftmaxAndIf},
      {"ErrorsAndHelpers", TestErrorsAndHelpers},
      {"DirectApi", TestDirectApi},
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
  std::printf("ported_range_opt_test: all passed\n");
  return 0;
}
