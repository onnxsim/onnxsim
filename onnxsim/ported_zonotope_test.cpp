/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_zonotope.cpp: the zonotope algebra, zonotope::Propagate
 * and zonotope::BoundDifference (zonotope.py), backward_diff::BuildGraph
 * (backward_diff.py up to its CROWN pass) and the zonotope_propagate /
 * zonotope_bound_difference / backward_diff_graph passes through the
 * registry. Output parity with the Python originals is checked in
 * tests/test_ported_zonotope.py.
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_zonotope.h"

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

namespace zt = onnxsim::zonotope;
namespace bd = onnxsim::backward_diff;
using zt::Array;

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

bool Near(double a, double b, double tol = 1e-9) {
  return std::fabs(a - b) <= tol * (1.0 + std::fabs(b));
}

onnx::ModelProto Parse(const std::string& text) {
  onnx::ModelProto m;
  const auto status = onnx::OnnxParser::Parse(m, text.c_str());
  if (!status.IsOK()) {
    throw std::runtime_error("parse failed: " + status.ErrorMessage());
  }
  return m;
}

zt::Ranges Box(const std::string& name, double lo, double hi) {
  zt::Ranges r;
  r[name] = {Array::Double({}, {lo}), Array::Double({}, {hi})};
  return r;
}

const onnx::TensorProto* FindInit(const onnx::ModelProto& m,
                                  const std::string& name) {
  for (const auto& t : m.graph().initializer()) {
    if (t.name() == name) return &t;
  }
  return nullptr;
}

void TestAlgebra() {
  zt::Space space;
  // x - x is exactly the zero form; x + x doubles
  const auto z = zt::BoxZonotope({2}, {-1.0, 0.0}, {1.0, 3.0}, &space);
  Check(z.num_symbols() == 2 && space.next == 2, "box zonotope symbols");
  std::vector<double> lo, hi;
  zt::Add(z, z, -1.0).Bounds(&lo, &hi, 0.0);
  Check(lo[0] == 0.0 && lo[1] == 0.0 && hi[0] == 0.0 && hi[1] == 0.0,
        "cancellation is exact");
  zt::Add(z, z, 1.0).Bounds(&lo, &hi, 0.0);
  Check(lo[0] == -2.0 && lo[1] == 0.0 && hi[0] == 2.0 && hi[1] == 6.0,
        "doubling");
  // Relu: stable neurons exact, the unstable one gets one fresh symbol
  zt::Space s2;
  const auto x = zt::BoxZonotope({3}, {1.0, -3.0, -1.0}, {2.0, -2.0, 1.0}, &s2);
  const auto r = zt::Relu(x, &s2);
  r.Bounds(&lo, &hi, 0.0);
  Check(Near(lo[0], 1.0) && Near(hi[0], 2.0), "relu positive");
  Check(lo[1] == 0.0 && hi[1] == 0.0, "relu negative");
  Check(lo[2] <= 0.0 && hi[2] >= 1.0, "relu unstable encloses");
  Check(r.num_symbols() == x.num_symbols() + 1, "relu: one fresh symbol");
  // box part: an all-zero box is dropped, a negative radius is rejected
  const auto zb =
      zt::Zonotope::Make({3}, {0, 0, 0}, {}, {}, std::vector<double>{0, 0, 0});
  Check(!zb.r.has_value(), "all-zero box dropped");
  CheckThrows(
      [] {
        zt::Zonotope::Make({2}, {0, 0}, {}, {}, std::vector<double>{1, -1});
      },
      "negative box radius");
  const auto a =
      zt::Zonotope::Make({2}, {0, 0}, {}, {}, std::vector<double>{1.0, 2.0});
  const auto b =
      zt::Zonotope::Make({2}, {1, 1}, {}, {}, std::vector<double>{0.5, 0.5});
  const auto d = zt::Add(a, b, -1.0);
  Check(d.r && (*d.r)[0] == 1.5 && (*d.r)[1] == 2.5, "boxes add, any sign");
  const auto sc = zt::Scale(a, Array::Double({2}, {-3.0, 2.0}));
  Check(sc.r && (*sc.r)[0] == 3.0 && (*sc.r)[1] == 4.0, "box scales by |k|");
  // fnmatch
  Check(zt::FnMatch("__qnoise_3", "__qnoise_*"), "fnmatch *");
  Check(!zt::FnMatch("x", "__qnoise_*"), "fnmatch no match");
  Check(zt::FnMatch("n1", "n?") && zt::FnMatch("b", "[a-c]") &&
            !zt::FnMatch("b", "[!a-c]") && zt::FnMatch("[", "["),
        "fnmatch ? [] [!] literal [");
}

const char* kAffineRelu = R"(
<ir_version: 8, opset_import: ["" : 17]>
m (float[1] x) => (float[1] y) {
  a = Mul(x, two)
  b = Add(a, one)
  y = Relu(b)
}
)";

onnx::ModelProto WithInits(onnx::ModelProto m) {
  // two = 2, one = 1 (float initializers)
  auto add = [&](const std::string& n, float v) {
    auto* t = m.mutable_graph()->add_initializer();
    t->set_name(n);
    t->set_data_type(onnx::TensorProto::FLOAT);
    t->add_dims(1);
    t->add_float_data(v);
  };
  add("two", 2.0f);
  add("one", 1.0f);
  return m;
}

void TestPropagate() {
  const auto m = WithInits(Parse(kAffineRelu));
  zt::PropagateOptions o;
  o.input_ranges = Box("x", -1.0, 1.0);
  const auto r = zt::Propagate(m, o);
  std::vector<double> lo, hi;
  std::vector<int64_t> shape;
  r.Bounds("b", &lo, &hi, &shape);
  Check(Near(lo[0], -1.0, 1e-8) && Near(hi[0], 3.0, 1e-8), "affine exact");
  r.Bounds("y", &lo, &hi, &shape);
  // DeepZ: lam = 3/4, mu = 3/8: [0.75*(-1) + 0.375 - 1.5 ... ]
  Check(Near(lo[0], -0.75, 1e-8) && Near(hi[0], 3.0, 1e-8), "relu DeepZ");
  Check(r.stats.tensors == 3 && r.stats.max_symbols == 2, "stats");
  Check(r.notes.empty(), "no notes");
  // the initializers are constants, in insertion order first
  Check(r.order.size() == 6 && r.order[0] == "two" && r.order[2] == "x",
        "order");
  // no range: ValueError
  CheckThrows([&] { zt::Propagate(m); }, "input without a range");
  // box_inputs: no dense symbols, a box part
  zt::PropagateOptions ob = o;
  ob.box_inputs = {"x*"};
  const auto rb = zt::Propagate(m, ob);
  Check(rb.stats.max_symbols == 0 && rb.stats.max_box_elements == 1,
        "box_inputs + box_fresh by default");
  rb.Bounds("y", &lo, &hi, &shape);
  Check(lo[0] <= 0.0 && hi[0] >= 3.0, "boxed relu still encloses");
}

void TestFallbackAndTop() {
  const auto m = Parse(R"(
<ir_version: 8, opset_import: ["" : 17]>
m (float[1,3] x) => (float[1,3] y, float[1,3] z) {
  y = Softmax(x)
  z = Exp(x)
}
)");
  zt::PropagateOptions o;
  o.input_ranges = Box("x", -1.0, 1.0);
  const auto r = zt::Propagate(m, o);
  Check(r.notes.size() == 2 &&
            r.notes[0].rfind("precision lost at Softmax (no zonotope rule",
                             0) == 0,
        "fallback note");
  std::vector<double> lo, hi;
  std::vector<int64_t> shape;
  r.Bounds("z", &lo, &hi, &shape);
  Check(shape == std::vector<int64_t>({1, 3}) && lo[0] <= std::exp(-1.0) &&
            hi[0] >= std::exp(1.0) && std::isfinite(hi[0]),
        "interval box of Exp");
}

const char* kGemm = R"(
<ir_version: 8, opset_import: ["" : 17]>
m (float[1,2] x) => (float[1,2] y) {
  h = Gemm<transB=1>(x, W, B)
  r = Relu(h)
  y = MatMul(r, V)
}
)";

onnx::ModelProto GemmModel(float bias0) {
  auto m = Parse(kGemm);
  auto add = [&](const std::string& n, std::vector<int64_t> dims,
                 std::vector<float> v) {
    auto* t = m.mutable_graph()->add_initializer();
    t->set_name(n);
    t->set_data_type(onnx::TensorProto::FLOAT);
    for (auto d : dims) t->add_dims(d);
    for (auto x : v) t->add_float_data(x);
  };
  add("W", {2, 2}, {1.0f, -2.0f, 0.5f, 1.5f});
  add("B", {2}, {bias0, -0.25f});
  add("V", {2, 2}, {1.0f, 0.0f, -1.0f, 2.0f});
  return m;
}

void TestBoundDifference() {
  const auto a = GemmModel(0.1f);
  zt::DifferenceOptions o;
  o.input_ranges = Box("x", -1.0, 1.0);
  const auto same = zt::BoundDifference(a, a, o);
  Check(same.has_stats && same.Bounded() && same.Worst() < 1e-9,
        "identical models: tiny bound");
  Check(same.Within(1e-5, 1e-4), "identical models proved equal");
  const auto other = GemmModel(0.6f);
  const auto diff = zt::BoundDifference(a, other, o);
  Check(diff.Worst() >= 0.5 - 1e-6 && !diff.Within(1e-5, 1e-4),
        "a real difference is not proved");
  // unpaired is looser than paired
  zt::DifferenceOptions up = o;
  up.pair = false;
  Check(zt::BoundDifference(a, a, up).Worst() > same.Worst(),
        "pairing tightens");
  // an unbounded input: a note, an infinite bound, no exception
  zt::DifferenceOptions none;
  const auto unb = zt::BoundDifference(a, a, none);
  Check(!unb.Bounded() && unb.notes.size() == 1 &&
            unb.notes[0].rfind("unbounded input: input 'x'", 0) == 0,
        "unbounded input note");
  // outputs must match
  auto renamed = a;
  renamed.mutable_graph()->mutable_output(0)->set_name("q");
  CheckThrows([&] { zt::BoundDifference(a, renamed, o); },
              "graph outputs differ");
  // the symbol cap merges generators and says so
  zt::DifferenceOptions cap = o;
  cap.max_symbols = 1;
  const auto capped = zt::BoundDifference(a, a, cap);
  bool noted = false;
  for (const auto& n : capped.notes) {
    noted = noted || n.find("symbol cap (1) reached") != std::string::npos;
  }
  Check(noted && capped.Bounded(), "symbol cap note");
}

void TestBackwardDiff() {
  const auto a = GemmModel(0.1f);
  const auto r = Box("x", -1.0, 1.0);
  const auto same = bd::BuildGraph(a, a, r);
  Check(!same.model && same.aligned.empty(), "identical: no CROWN graph");
  Check(same.max_abs.count("y") && same.max_abs.at("y").AsDouble()[0] == 0.0,
        "identical: exactly zero");
  const auto other = GemmModel(0.6f);
  const auto g = bd::BuildGraph(a, other, r);
  Check(
      g.model.has_value() && g.aligned.size() == 1 && g.aligned[0].first == "y",
      "perturbed bias: a chain for y");
  if (g.model) {
    Check(g.model->graph().output_size() == 1 &&
              g.model->graph().output(0).name() == g.aligned[0].second,
          "chain graph output");
    const auto& cb = g.chain_bounds.at("y");
    const auto lo = cb.first.AsDouble(), hi = cb.second.AsDouble();
    // the bias differs by 0.5 in the first hidden unit only
    Check(lo.size() == 2 && lo[0] <= -0.5 + 1e-9 && hi[0] >= -1e-12 &&
              lo[0] >= -0.5 - 1e-6,
          "chain interval");
  }
  // no range for a used input: unbounded, with a note
  const auto none = bd::BuildGraph(a, other, {});
  Check(none.notes.size() == 1 &&
            none.notes[0] == "unbounded input: ['x'] have no range",
        "missing range note");
  // a rounding-noise input of the converted model
  const auto noisy = Parse(R"(
<ir_version: 8, opset_import: ["" : 17]>
m (float[1,2] x, float[1,2] e) => (float[1,2] y) {
  h0 = Gemm<transB=1>(x, W, B)
  h = Add(h0, e)
  r = Relu(h)
  y = MatMul(r, V)
}
)");
  auto nm = noisy;
  for (const auto& t : a.graph().initializer()) {
    *nm.mutable_graph()->add_initializer() = t;
  }
  auto rn = r;
  rn["e"] = {Array::Double({}, {-0.01}), Array::Double({}, {0.01})};
  const auto gn = bd::BuildGraph(a, nm, rn);
  bool reads_e = false;
  if (gn.model) {
    for (const auto& i : gn.model->graph().input()) {
      reads_e = reads_e || i.name() == "e";
    }
  }
  Check(gn.aligned.size() == 1 && reads_e, "noise input reaches the chain");
}

void TestRegistry() {
  onnxsim::ListPassNames();
  if (onnxsim::FindPass("zonotope_propagate") == nullptr) {
    onnxsim::RegisterZonotopePasses();
  }
  for (const char* n : {"zonotope_propagate", "zonotope_bound_difference",
                        "backward_diff_graph"}) {
    Check(onnxsim::FindPass(n) != nullptr, std::string("registered ") + n);
  }
  auto m = WithInits(Parse(kAffineRelu));
  auto* p = m.add_metadata_props();
  p->set_key("onnxsim.range.x");
  p->set_value(R"({"min": [-1.0], "max": [1.0]})");
  const auto res = onnxsim::RunPass("zonotope_propagate", {m}, "");
  Check(res.model.has_value(), "propagate returns a model");
  const auto* c = FindInit(*res.model, "c:y");
  const auto* rad = FindInit(*res.model, "rad:y");
  Check(c != nullptr && rad != nullptr, "c:/rad: tensors");
  if (c != nullptr && rad != nullptr) {
    const double cv = onnxsim::interval::ArrayFromTensor(*c).AsDouble()[0];
    const double rv = onnxsim::interval::ArrayFromTensor(*rad).AsDouble()[0];
    Check(Near(cv - rv, -0.75) && Near(cv + rv, 3.0), "c -+ rad");
  }
  const auto& tensors = res.info.AsObject().at("tensors").AsArray();
  Check(tensors.size() == 6 && tensors[0].AsArray()[1].AsString() == "init" &&
            tensors[5].AsArray()[1].AsString() == "zono",
        "tensor kinds");
  // scalar ranges through the option, and an unknown option is an error
  const auto m2 = WithInits(Parse(kAffineRelu));
  const auto d = onnxsim::RunPass(
      "zonotope_bound_difference", {m2, m2},
      R"({"input_ranges": {"x": [-1, 1]}, "max_symbols": 64})");
  const auto* mx = FindInit(*d.model, "max_abs:y");
  Check(mx != nullptr &&
            onnxsim::interval::ArrayFromTensor(*mx).AsDouble()[0] < 1e-9,
        "bound_difference via the registry");
  Check(d.info.AsObject().count("stats") == 1, "stats in info");
  CheckThrows(
      [&] { onnxsim::RunPass("zonotope_propagate", {m2}, R"({"nope": 1})"); },
      "unknown option");
  const auto g = onnxsim::RunPass("backward_diff_graph",
                                  {GemmModel(0.1f), GemmModel(0.6f)},
                                  R"({"input_ranges": {"x": [-1, 1]}})");
  Check(g.info.AsObject().at("has_graph").AsBool() &&
            FindInit(*g.model, "__bd__/chain_lo/y") != nullptr &&
            FindInit(*g.model, "__bd__/ref_min/y") != nullptr,
        "backward_diff_graph via the registry");
}

}  // namespace

int main() {
  try {
    TestAlgebra();
    TestPropagate();
    TestFallbackAndTop();
    TestBoundDifference();
    TestBackwardDiff();
    TestRegistry();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: exception %s\n", e.what());
    ++g_failures;
  }
  if (g_failures) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("ported_zonotope_test: OK\n");
  return 0;
}
