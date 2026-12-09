/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_quark_equalization.{h,cpp}: the C++ port of
 * onnxsim/quark_equalization.py (Quark-faithful CLE, stem equalization,
 * Clip6 -> Relu and the CLEConfig driver), directly and through the pass
 * registry. Bit-level parity with the Python original is checked by
 * tests/test_ported_quark_equalization.py.
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_quark_equalization.h"

#include <onnx/onnx_pb.h>

#include <algorithm>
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

// Deterministic pseudo-random values in [-scale, scale).
std::vector<float> Values(size_t n, uint32_t seed, float scale = 1.0f) {
  std::vector<float> v(n);
  uint32_t s = seed * 2654435761u + 1u;
  for (auto& x : v) {
    s = s * 1664525u + 1013904223u;
    x = (static_cast<float>(s >> 8) / 16777216.0f * 2.0f - 1.0f) * scale;
  }
  return v;
}

void AddInit(onnx::ModelProto* m, const std::string& name,
             const std::vector<int64_t>& dims, const std::vector<float>& v) {
  auto* t = m->mutable_graph()->add_initializer();
  t->set_name(name);
  for (int64_t d : dims) t->add_dims(d);
  t->set_data_type(onnx::TensorProto::FLOAT);
  t->set_raw_data(std::string(reinterpret_cast<const char*>(v.data()),
                              v.size() * sizeof(float)));
}

std::vector<float> Init(const onnx::ModelProto& m, const std::string& name) {
  for (const auto& t : m.graph().initializer()) {
    if (t.name() != name) continue;
    std::vector<float> v;
    if (t.has_raw_data()) {
      v.resize(t.raw_data().size() / 4);
      std::memcpy(v.data(), t.raw_data().data(), t.raw_data().size());
    } else {
      v.assign(t.float_data().begin(), t.float_data().end());
    }
    return v;
  }
  throw std::runtime_error("no initializer " + name);
}

bool HasInit(const onnx::ModelProto& m, const std::string& name) {
  for (const auto& t : m.graph().initializer()) {
    if (t.name() == name) return true;
  }
  return false;
}

std::vector<std::string> OpTypes(const onnx::ModelProto& m) {
  std::vector<std::string> ops;
  for (const auto& n : m.graph().node()) ops.push_back(n.op_type());
  return ops;
}

bool SameInits(const onnx::ModelProto& a, const onnx::ModelProto& b) {
  if (a.graph().initializer_size() != b.graph().initializer_size())
    return false;
  for (int i = 0; i < a.graph().initializer_size(); ++i) {
    if (a.graph().initializer(i).SerializeAsString() !=
        b.graph().initializer(i).SerializeAsString()) {
      return false;
    }
  }
  return true;
}

void NameNodes(onnx::ModelProto* m) {
  int i = 0;
  for (auto& n : *m->mutable_graph()->mutable_node()) {
    n.set_name("n" + std::to_string(i++) + "_" + n.op_type());
  }
}

// Conv(group=1) -> Relu -> Conv(group=1, 1x1) with a bias on the head.
onnx::ModelProto PairModel(const char* head_attrs = "<group=1, pads=[1,1,1,1]>",
                           const char* tail_attrs = "<group=1>") {
  auto m = Parse(std::string(R"(
    <ir_version: 9, opset_import: ["" : 17]>
    g (float[1,3,8,8] x) => (float[1,4,8,8] y) {
      c0 = Conv)") +
                 head_attrs +
                 R"((x, w0, b0)
      r0 = Relu(c0)
      y = Conv)" +
                 tail_attrs +
                 R"((r0, w1)
    })");
  auto w0 = Values(8 * 3 * 3 * 3, 1, 2.0f);
  for (int c = 0; c < 8; ++c) {  // spread the channel ranges
    for (int k = 0; k < 27; ++k) w0[c * 27 + k] *= 0.1f + 0.4f * c;
  }
  AddInit(&m, "w0", {8, 3, 3, 3}, w0);
  AddInit(&m, "b0", {8}, Values(8, 2, 30.0f));
  AddInit(&m, "w1", {4, 8, 1, 1}, Values(32, 3, 1.0f));
  NameNodes(&m);
  return m;
}

void TestRegistration() {
  for (const char* n : {"replace_clip6_with_relu", "quark_equalize",
                        "quark_stem_equalize", "apply_cle_config"}) {
    Check(onnxsim::FindPass(n) != nullptr, std::string("registered: ") + n);
  }
  const auto* p = onnxsim::FindPass("quark_equalize");
  bool saw_steps = false;
  for (const auto& o : p->options) {
    if (o.name == "steps") saw_steps = o.default_json == "1";
  }
  Check(saw_steps, "quark_equalize steps defaults to 1");
}

void TestReplaceClip6() {
  auto m = Parse(R"(
    <ir_version: 9, opset_import: ["" : 17]>
    g (float[1,3] x) => (float[1,3] y) {
      a = Clip(x, lo, hi)
      b = Clip(a, lo, five)
      y = Identity(b)
    })");
  AddInit(&m, "lo", {}, {0.0f});
  AddInit(&m, "hi", {}, {6.0f});
  AddInit(&m, "five", {}, {5.0f});
  m.mutable_graph()->mutable_node(0)->set_name("clip_a");
  bool changed = false;
  const auto out = onnxsim::ReplaceClip6WithRelu(m, &changed);
  Check(changed, "clip6: changed");
  Check(OpTypes(out) == std::vector<std::string>{"Relu", "Clip", "Identity"},
        "clip6: only the Clip(0, 6) becomes Relu");
  const auto& relu = out.graph().node(0);
  Check(relu.name() == "clip_a" && relu.input_size() == 1 &&
            relu.input(0) == "x" && relu.output(0) == "a",
        "clip6: Relu keeps name, input and output");
  Check(!HasInit(out, "hi") && HasInit(out, "lo") && HasInit(out, "five"),
        "clip6: only the now-unused bound is dropped");
  bool again = true;
  onnxsim::ReplaceClip6WithRelu(out, &again);
  Check(!again, "clip6: idempotent");
}

void TestPairEqualization() {
  const auto m = PairModel();
  bool changed = false;
  const auto out =
      onnxsim::QuarkEqualize(m, 1, "max", 0.5, true, true, 1.9e-7,
                             {"Conv", "Gemm"}, {}, {}, false, &changed);
  Check(changed, "pair: changed");
  const auto w0 = Init(m, "w0"), b0 = Init(m, "b0"), w1 = Init(m, "w1");
  const auto n0 = Init(out, "w0"), nb = Init(out, "b0"), n1 = Init(out, "w1");
  // head channel c scaled by s_c, tail input channel c by 1 / s_c
  bool consistent = true, moved = false;
  for (int c = 0; c < 8; ++c) {
    const float s = n0[c * 27] / w0[c * 27];
    if (std::fabs(s - 1.0f) > 1e-3f) moved = true;
    for (int k = 0; k < 27; ++k) {
      consistent &= std::fabs(n0[c * 27 + k] - w0[c * 27 + k] * s) <=
                    1e-5f * std::fabs(w0[c * 27 + k] * s) + 1e-7f;
    }
    consistent &= std::fabs(nb[c] - b0[c] * s) <= 1e-5f * std::fabs(b0[c] * s);
    for (int o = 0; o < 4; ++o) {
      consistent &= std::fabs(n1[o * 8 + c] * s - w1[o * 8 + c]) <=
                    1e-5f * std::fabs(w1[o * 8 + c]) + 1e-7f;
    }
  }
  Check(moved, "pair: scales differ from 1");
  Check(consistent, "pair: head * s, bias * s, tail / s per channel");

  bool c2 = true;
  const auto zero =
      onnxsim::QuarkEqualize(m, 0, "max", 0.5, true, true, 1.9e-7,
                             {"Conv", "Gemm"}, {}, {}, false, &c2);
  Check(!c2 && SameInits(m, zero), "pair: steps=0 is a no-op");
  const auto excl =
      onnxsim::QuarkEqualize(m, 1, "max", 0.5, true, true, 1.9e-7,
                             {"Conv", "Gemm"}, {}, {"n0_Conv"}, false, &c2);
  Check(!c2 && SameInits(m, excl), "pair: excluded head is a no-op");
  const auto thr = onnxsim::QuarkEqualize(m, 1, "max", 1e6, true, true, 1.9e-7,
                                          {"Conv", "Gemm"}, {}, {}, false, &c2);
  Check(!c2, "pair: a huge weight_threshold leaves every channel alone");
  const auto nobias =
      onnxsim::QuarkEqualize(m, 1, "max", 0.5, false, true, 1.9e-7,
                             {"Conv", "Gemm"}, {}, {}, false, &c2);
  Check(c2 && !SameInits(out, nobias), "pair: scale_append_bias matters");
  const auto adaptive =
      onnxsim::QuarkEqualize(m, -1, "max", 0.5, true, true, 1.9e-7,
                             {"Conv", "Gemm"}, {}, {}, false, &c2);
  Check(c2 && !SameInits(out, adaptive), "pair: steps=-1 iterates further");
  CheckThrows([&] { onnxsim::QuarkEqualize(m, 1, "mean"); }, "balance method",
              "pair: unknown balance method");

  // Quark reads a Conv without an explicit group attribute as unsupported
  const auto nog = PairModel("<pads=[1,1,1,1]>", "");
  onnxsim::QuarkEqualize(nog, 1, "max", 0.5, true, true, 1.9e-7,
                         {"Conv", "Gemm"}, {}, {}, false, &c2);
  Check(!c2, "pair: no group attribute -> skipped");
  // an intermediate that is also a graph output must keep its value
  auto shared = PairModel();
  *shared.mutable_graph()->add_output() = shared.graph().output(0);
  shared.mutable_graph()->mutable_output(1)->set_name("r0");
  onnxsim::QuarkEqualize(shared, 1, "max", 0.5, true, true, 1.9e-7,
                         {"Conv", "Gemm"}, {}, {}, false, &c2);
  Check(!c2, "pair: graph-output intermediate -> skipped");
}

void TestGemmPair() {
  auto m = Parse(R"(
    <ir_version: 9, opset_import: ["" : 17]>
    g (float[2,6] x) => (float[2,3] y) {
      h = Gemm<transB=1>(x, w0, b0)
      r = LeakyRelu<alpha=0.1>(h)
      y = Gemm(r, w1)
    })");
  auto w0 = Values(5 * 6, 7, 3.0f);
  for (int c = 0; c < 5; ++c) {
    for (int k = 0; k < 6; ++k) w0[c * 6 + k] *= 0.2f + c;
  }
  AddInit(&m, "w0", {5, 6}, w0);  // transB: [out, in]
  AddInit(&m, "b0", {5}, Values(5, 8, 0.3f));
  AddInit(&m, "w1", {5, 3}, Values(15, 9, 1.0f));  // [in, out]
  NameNodes(&m);
  bool changed = false;
  const auto out =
      onnxsim::QuarkEqualize(m, 1, "max", 0.5, true, true, 1.9e-7,
                             {"Conv", "Gemm"}, {}, {}, false, &changed);
  Check(changed, "gemm: changed");
  const auto n0 = Init(out, "w0"), n1 = Init(out, "w1");
  const auto o1 = Init(m, "w1");
  bool consistent = true;
  for (int c = 0; c < 5; ++c) {
    const float s = n0[c * 6] / w0[c * 6];
    for (int o = 0; o < 3; ++o) {
      consistent &= std::fabs(n1[c * 3 + o] * s - o1[c * 3 + o]) <=
                    1e-5f * std::fabs(o1[c * 3 + o]) + 1e-7f;
    }
  }
  Check(consistent, "gemm: transB head rows and tail rows share the scale");
}

float Spread(const std::vector<std::vector<float>>& ranges) {
  float worst = 1.0f;
  for (size_t c = 0; c < ranges[0].size(); ++c) {
    float lo = INFINITY, hi = 0.0f;
    for (const auto& r : ranges) {
      lo = std::min(lo, r[c]);
      hi = std::max(hi, r[c]);
    }
    worst = std::max(worst, hi / lo);
  }
  return worst;
}

void TestTriple() {
  auto m = Parse(R"(
    <ir_version: 9, opset_import: ["" : 17]>
    g (float[1,3,8,8] x) => (float[1,4,8,8] y) {
      c0 = Conv<group=1, pads=[1,1,1,1]>(x, w0, b0)
      r0 = Relu(c0)
      c1 = Conv<group=8, pads=[1,1,1,1]>(r0, w1, b1)
      r1 = Relu(c1)
      y = Conv<group=1>(r1, w2)
    })");
  AddInit(&m, "w0", {8, 3, 3, 3}, Values(216, 11, 2.0f));
  AddInit(&m, "b0", {8}, Values(8, 12));
  AddInit(&m, "w1", {8, 1, 3, 3}, Values(72, 13, 0.5f));
  AddInit(&m, "b1", {8}, Values(8, 14));
  AddInit(&m, "w2", {4, 8, 1, 1}, Values(32, 15, 0.3f));
  NameNodes(&m);
  auto ranges = [](const onnx::ModelProto& mm) {
    const auto w0 = Init(mm, "w0"), w1 = Init(mm, "w1"), w2 = Init(mm, "w2");
    std::vector<std::vector<float>> r(3, std::vector<float>(8, 0.0f));
    for (int c = 0; c < 8; ++c) {
      for (int k = 0; k < 27; ++k)
        r[0][c] = std::max(r[0][c], std::fabs(w0[c * 27 + k]));
      for (int k = 0; k < 9; ++k)
        r[1][c] = std::max(r[1][c], std::fabs(w1[c * 9 + k]));
      for (int o = 0; o < 4; ++o)
        r[2][c] = std::max(r[2][c], std::fabs(w2[o * 8 + c]));
    }
    return r;
  };
  bool changed = false;
  const auto out =
      onnxsim::QuarkEqualize(m, 1, "max", 0.5, true, true, 1.9e-7,
                             {"Conv", "Gemm"}, {}, {}, false, &changed);
  Check(changed, "triple: changed");
  Check(Spread(ranges(out)) < Spread(ranges(m)),
        "triple: the three per-channel ranges move closer together");
}

onnx::ModelProto StemModel(const char* act = "Relu") {
  auto m = Parse(std::string(R"(
    <ir_version: 9, opset_import: ["" : 17]>
    g (float[1,3,8,8] x) => (float[1,4,8,8] y) {
      c0 = Conv<group=1, pads=[1,1,1,1]>(x, w0, b0)
      r0 = )") + act +
                 R"((c0)
      bn = BatchNormalization(r0, g, be, mu, var)
      y = Conv<group=1>(bn, w1)
    })");
  auto w0 = Values(216, 21);
  for (int c = 0; c < 8; ++c) {
    for (int k = 0; k < 27; ++k) w0[c * 27 + k] *= 0.05f + 0.25f * c;
  }
  AddInit(&m, "w0", {8, 3, 3, 3}, w0);
  AddInit(&m, "b0", {8}, Values(8, 22));
  auto g = Values(8, 23);
  for (auto& x : g) x = std::fabs(x) + 0.5f;
  AddInit(&m, "g", {8}, g);
  AddInit(&m, "be", {8}, Values(8, 24));
  AddInit(&m, "mu", {8}, Values(8, 25));
  AddInit(&m, "var", {8}, g);
  AddInit(&m, "w1", {4, 8, 1, 1}, Values(32, 26));
  NameNodes(&m);
  return m;
}

void TestStem() {
  const auto m = StemModel();
  bool changed = false;
  const auto out = onnxsim::QuarkStemEqualize(m, {"Conv"}, {}, {}, &changed);
  Check(changed, "stem: changed");
  const auto w = Init(m, "w0"), nw = Init(out, "w0");
  const auto g = Init(m, "g"), ng = Init(out, "g");
  const auto mu = Init(m, "mu"), nmu = Init(out, "mu");
  std::vector<float> absmax(8, 0.0f);
  for (int c = 0; c < 8; ++c) {
    for (int k = 0; k < 27; ++k)
      absmax[c] = std::max(absmax[c], std::fabs(w[c * 27 + k]));
  }
  const float target = *std::max_element(absmax.begin(), absmax.end());
  bool ok = true;
  float smax = 0.0f;
  for (int c = 0; c < 8; ++c) {
    const float s = std::min(std::max(target / absmax[c], 1.0f), 16.0f);
    smax = std::max(smax, s);
    ok &= std::fabs(nw[c * 27] - w[c * 27] * s) <=
          1e-6f * std::fabs(w[c * 27] * s);
    ok &= std::fabs(ng[c] * s - g[c]) <= 1e-5f * g[c];
    ok &= std::fabs(nmu[c] - mu[c] * s) <= 1e-5f * std::fabs(mu[c] * s) + 1e-7f;
  }
  Check(ok, "stem: w *= s, gamma /= s, mean *= s");
  Check(smax == 16.0f, "stem: scale clamped to 16");

  onnxsim::QuarkStemEqualize(StemModel("Sigmoid"), {"Conv"}, {}, {}, &changed);
  Check(!changed, "stem: Sigmoid blocks the walk");
  onnxsim::QuarkStemEqualize(m, {"Gemm"}, {}, {}, &changed);
  Check(!changed, "stem: Conv outside op_types is no stem");
  onnxsim::QuarkStemEqualize(m, {"Conv"}, {}, {"n0_Conv"}, &changed);
  Check(!changed, "stem: excluded stem");
}

void TestApplyCleConfig() {
  const auto m = StemModel();
  bool changed = false;
  const auto out =
      onnxsim::ApplyCleConfig(m, 1, "max", 0.5, true, true, 1.9e-7, false, {},
                              {"Conv", "Gemm", "MatMul"}, &changed);
  Check(changed, "cle config: changed");
  Check(out.graph().value_info_size() > 0, "cle config: shapes inferred");
  // stem equalization ran first: its BatchNorm moved
  Check(Init(out, "g") != Init(m, "g"), "cle config: stem step ran");
  std::vector<std::string> all;
  for (const auto& n : m.graph().node()) all.push_back(n.name());
  onnxsim::ApplyCleConfig(m, 1, "max", 0.5, true, true, 1.9e-7, false, all,
                          {"Conv", "Gemm", "MatMul"}, &changed);
  Check(!changed, "cle config: excluding every node is a no-op");
}

void TestThroughRegistry() {
  const auto m = PairModel();
  const auto direct = onnxsim::QuarkEqualize(m, -1, "max", 0.5, false);
  const auto r =
      onnxsim::RunPass("quark_equalize", std::vector<onnx::ModelProto>{m},
                       R"({"steps": -1, "scale_append_bias": false})");
  Check(r.model.has_value() &&
            r.model->SerializeAsString() == direct.SerializeAsString(),
        "registry: quark_equalize matches the direct call");
  Check(r.info.AsObject().at("changed").AsBool(), "registry: info.changed");
  CheckThrows(
      [&] {
        onnxsim::RunPass("quark_equalize", std::vector<onnx::ModelProto>{m},
                         R"({"balance_method": "mean"})");
      },
      "balance method", "registry: balance_method validated");
  const auto r2 = onnxsim::RunPass(
      "apply_cle_config", std::vector<onnx::ModelProto>{StemModel()},
      R"({"exclude": ["n0_Conv", "n3_Conv"], "op_types": ["Conv"]})");
  Check(!r2.info.AsObject().at("changed").AsBool(),
        "registry: apply_cle_config exclude");
  const auto r3 = onnxsim::RunPass(
      "quark_stem_equalize", std::vector<onnx::ModelProto>{StemModel()}, "");
  Check(r3.info.AsObject().at("changed").AsBool(),
        "registry: quark_stem_equalize defaults");
}

}  // namespace

int main() {
  onnxsim::ListPassNames();  // registers the built-in passes
  if (onnxsim::FindPass("quark_equalize") == nullptr) {
    onnxsim::RegisterQuarkEqualizationPasses();
  }
  const std::vector<std::pair<const char*, void (*)()>> tests = {
      {"registration", TestRegistration},
      {"replace_clip6_with_relu", TestReplaceClip6},
      {"pair equalization", TestPairEqualization},
      {"gemm pair", TestGemmPair},
      {"depthwise triple", TestTriple},
      {"stem equalization", TestStem},
      {"apply_cle_config", TestApplyCleConfig},
      {"through the registry", TestThroughRegistry},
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
    std::fprintf(stderr, "ported_quark_equalization_test: %d failure(s)\n",
                 g_failures);
    return 1;
  }
  std::printf("ported_quark_equalization_test: all passed\n");
  return 0;
}
