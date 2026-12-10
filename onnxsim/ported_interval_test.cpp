/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_interval.cpp: the sr:: ranged-shape arithmetic
 * (shape_ranges.py), interval::Propagate (interval.py propagate) and the
 * interval_propagate / interval_quant_bounds passes through the registry.
 * Output parity with the Python originals is checked in
 * tests/test_ported_interval.py.
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_interval.h"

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

namespace sr = onnxsim::sr;
namespace iv = onnxsim::interval;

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
  onnxsim::ListPassNames();  // built-ins first
  if (onnxsim::FindPass("interval_propagate") == nullptr) {
    onnxsim::RegisterIntervalPasses();
  }
}

iv::Array Scalar(double v) { return iv::Array::Double({}, {v}); }

// [lo, hi] encloses [want_lo, want_hi] and the widening stays tiny
bool Encloses(double lo, double hi, double want_lo, double want_hi) {
  return lo <= want_lo && want_hi <= hi &&
         want_lo - lo <= 1e-9 * (1 + std::fabs(want_lo)) &&
         hi - want_hi <= 1e-9 * (1 + std::fabs(want_hi));
}

void TestDims() {
  const sr::Dim a = sr::Rng(2, 5), b = sr::Exact(3);
  Check(!a.exact() && b.exact() && b.value() == 3, "dim: exact");
  const auto s = a + b;
  Check(s.lo == 5 && s.hi == 8, "dim: add");
  const auto p = a * b;
  Check(p.lo == 6 && p.hi == 15, "dim: mul");
  const auto u = sr::Rng(1, std::nullopt) * sr::Exact(0);
  Check(u.exact() && u.value() == 0, "dim: 0 * unbounded");
  CheckThrows([] { sr::Rng(4, 2); }, "dim: hi < lo throws");
  Check(sr::Rng(-3, 2).lo == 0, "dim: lo clamps at 0");
  // saturating: overflow becomes unbounded instead of wrapping
  const auto big =
      sr::Exact(std::numeric_limits<int64_t>::max() / 2) * sr::Exact(4);
  Check(!big.hi.has_value(), "dim: overflow is unbounded");

  const auto bc = sr::Broadcast2({sr::Exact(1), sr::Rng(2, 4)},
                                 {sr::Exact(3), sr::Exact(1)});
  Check(bc && bc->size() == 2 && (*bc)[0] == sr::Exact(3) && (*bc)[1].lo == 2 &&
            (*bc)[1].hi == 4,
        "shape: broadcast");
  Check(!sr::Broadcast2({sr::Exact(2)}, {sr::Exact(3)}),
        "shape: broadcast mismatch");
  const auto mm =
      sr::MatMul({sr::Rng(1, 8), sr::Exact(4)}, {sr::Exact(4), sr::Exact(5)});
  Check(mm && sr::ShapeStr(*mm) == sr::ShapeStr({sr::Rng(1, 8), sr::Exact(5)}),
        "shape: matmul");
  const auto rs =
      sr::Reshape({sr::Rng(1, 8), sr::Exact(6)}, {0, -1}, {0, -1}, false);
  // 0 copies the dim; -1 divides the element-count range by the rest
  Check(rs && rs->size() == 2 && (*rs)[0].lo == 1 && (*rs)[0].hi == 8 &&
            (*rs)[1].lo == 1 && (*rs)[1].hi == 48,
        "shape: reshape [0, -1]");
  const auto cat = sr::Concat(
      {{sr::Exact(2), sr::Rng(1, 3)}, {sr::Exact(2), sr::Exact(4)}}, 1);
  Check(cat && (*cat)[1].lo == 5 && (*cat)[1].hi == 7, "shape: concat");
  Check(sr::Numel({sr::Exact(2), sr::Rng(3, 4)}).hi == 8, "shape: numel");
  Check(sr::ContainsShape({sr::Rng(1, 4), sr::Exact(2)}, {3, 2}) &&
            !sr::ContainsShape({sr::Rng(1, 4), sr::Exact(2)}, {5, 2}),
        "shape: contains");
  const auto nz = sr::NonZero({sr::Exact(2), sr::Exact(3)});
  Check(
      nz.size() == 2 && nz[0] == sr::Exact(2) && nz[1].lo == 0 && nz[1].hi == 6,
      "shape: nonzero");
}

const char* kMlp = R"(
  <ir_version: 9, opset_import: ["" : 17]>
  g (float[1, 2] x) => (float[1, 2] y) {
    h = MatMul(x, w)
    r = Relu(h)
    y = Add(r, b)
  }
)";

void TestPropagate() {
  auto m = Parse(kMlp);
  *m.mutable_graph()->add_initializer() =
      FloatTensor("w", {2, 2}, {1.0f, -2.0f, 0.5f, 3.0f});
  *m.mutable_graph()->add_initializer() = FloatTensor("b", {2}, {0.25f, -1.0f});
  iv::Options o;
  o.input_ranges["x"] = {Scalar(-1.0), Scalar(1.0)};
  const auto r = iv::Propagate(m, o);
  Check(r.unsupported.empty(), "propagate: everything modelled");
  const auto* h = r.Find("h");
  const auto* y = r.Find("y");
  Check(h != nullptr && y != nullptr, "propagate: tensors present");
  if (h == nullptr || y == nullptr) return;
  // h = x0 * w0j + x1 * w1j: |w0j| + |w1j| = 1.5 and 5
  Check(h->lo->shape == std::vector<int64_t>({1, 2}), "propagate: shape");
  Check(Encloses(h->lo->at(0), h->hi->at(0), -1.5, 1.5),
        "propagate: matmul column 0");
  Check(Encloses(h->lo->at(1), h->hi->at(1), -5.0, 5.0),
        "propagate: matmul column 1");
  Check(Encloses(y->lo->at(0), y->hi->at(0), 0.25, 1.75) &&
            Encloses(y->lo->at(1), y->hi->at(1), -1.0, 4.0),
        "propagate: relu + bias");
  // the order is the Python dict's: initializers, inputs, then node outputs
  Check(r.order.size() == 6 && r.order[0] == "w" && r.order[2] == "x" &&
            r.order[5] == "y",
        "propagate: insertion order");
  const auto hull = r.HullOf("y");
  Check(hull.first <= -1.0 && hull.first > -1.0001 && hull.second >= 4.0 &&
            hull.second < 4.0001,
        "propagate: hull");

  // no input range: x unbounded, MatMul with infinite operands -> unbounded
  const auto free = iv::Propagate(m, {});
  const auto* fy = free.Find("y");
  Check(fy != nullptr && std::isinf(fy->hi->at(0)),
        "propagate: unbounded input");
}

const char* kDynamic = R"(
  <ir_version: 9, opset_import: ["" : 17]>
  g (float[N, 4] x) => (float[N, 2] y) {
    y = MatMul(x, w)
  }
)";

void TestRangedShapes() {
  auto m = Parse(kDynamic);
  std::vector<float> w(8, 0.5f);
  *m.mutable_graph()->add_initializer() = FloatTensor("w", {4, 2}, w);
  iv::Options o;
  o.input_ranges["x"] = {Scalar(0.0), Scalar(2.0)};
  iv::DimSpec n;
  n.lo = 1;
  n.hi = 16;
  iv::DimSpec four;
  four.lo = 4;
  four.hi = 4;
  four.exact = true;
  o.input_shapes["x"] = {n, four};
  const auto r = iv::Propagate(m, o);
  auto it = r.ranged.find("y");
  Check(it != r.ranged.end(), "ranged: output ranged");
  if (it == r.ranged.end()) return;
  Check(it->second.shape.size() == 2 && it->second.shape[0].lo == 1 &&
            it->second.shape[0].hi == 16 && it->second.shape[1] == sr::Exact(2),
        "ranged: [1..16, 2]");
  Check(Encloses(it->second.hull.first, it->second.hull.second, 0.0, 4.0),
        "ranged: hull [0, 4]");
}

void TestUnsupported() {
  auto m = Parse(R"(
    <ir_version: 9, opset_import: ["" : 17]>
    g (float[3] x) => (float[3] y) {
      y = Hardmax(x)
      z = Det(e)
    }
  )");
  // (Det on an unknown input: dropped from the result, not fatal)
  iv::Options o;
  o.input_ranges["x"] = {Scalar(-1.0), Scalar(1.0)};
  const auto r = iv::Propagate(m, o);
  Check(r.Find("y") != nullptr, "unsupported: hardmax bounded");
  Check(r.Find("z") == nullptr, "unsupported: unknown operand stays unknown");
}

void TestWiden() {
  std::vector<double> lo = {1.0, -2.0, -INFINITY}, hi = {1.0, 0.0, INFINITY};
  iv::Widen(&lo, &hi);
  Check(lo[0] < 1.0 && hi[0] > 1.0 && lo[1] < -2.0 && hi[1] == 0.0 &&
            std::isinf(lo[2]) && std::isinf(hi[2]),
        "widen: relative, finite ends only");
}

void TestEvalNode() {
  onnx::NodeProto n;
  n.set_op_type("Add");
  n.add_input("a");
  n.add_input("b");
  n.add_output("c");
  const auto out =
      iv::EvalNode(n, {iv::Array::Double({2}, {1.0, 2.0}), Scalar(0.5)}, 17);
  Check(out.size() == 1 && out[0].size() == 2 && out[0].at(1) == 2.5,
        "evalnode: add");
}

void TestRegistry() {
  EnsureRegistered();
  auto m = Parse(kMlp);
  *m.mutable_graph()->add_initializer() =
      FloatTensor("w", {2, 2}, {1.0f, -2.0f, 0.5f, 3.0f});
  *m.mutable_graph()->add_initializer() = FloatTensor("b", {2}, {0.25f, -1.0f});
  auto r = onnxsim::RunPass("interval_propagate", {m},
                            R"({"input_ranges": {"x": [-1, 1]}})");
  Check(r.model.has_value(), "registry: model returned");
  if (!r.model) return;
  const auto& info = r.info.AsObject();
  Check(info.at("order").AsArray().size() == 6, "registry: order");
  Check(info.at("init_points").AsArray().size() == 2,
        "registry: init points listed");
  bool lo_h = false, hi_y = false;
  for (const auto& t : r.model->graph().initializer()) {
    lo_h = lo_h || t.name() == "lo:h";
    hi_y = hi_y || t.name() == "hi:y";
  }
  Check(lo_h && hi_y, "registry: lo:/hi: tensors");

  auto q = onnxsim::RunPass("interval_quant_bounds", {m, *r.model},
                            R"({"init_points": ["w", "b"]})");
  const auto& layers = q.info.AsObject().at("layers").AsArray();
  Check(layers.size() == 1, "registry: one quantizable layer");
  if (layers.size() == 1) {
    const auto& l = layers[0].AsObject();
    Check(l.at("op_type").AsString() == "MatMul" &&
              l.at("reduction_depth").AsInt() == 2,
          "registry: layer depth");
    Check(l.at("int32_safe").AsBool(), "registry: int32 safe");
  }
  CheckThrows(
      [&] { onnxsim::RunPass("interval_propagate", {m}, R"({"bogus": 1})"); },
      "registry: unknown option rejected");
}

}  // namespace

int main() {
  const std::vector<std::pair<const char*, void (*)()>> tests = {
      {"dims", TestDims},           {"propagate", TestPropagate},
      {"ranged", TestRangedShapes}, {"unsupported", TestUnsupported},
      {"widen", TestWiden},         {"evalnode", TestEvalNode},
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
  std::printf("ported_interval_test: all passed\n");
  return 0;
}
