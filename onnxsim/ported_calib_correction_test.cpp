/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_calib_correction.cpp: correct_bias, correct_spatial_bias
 * and the bn_recovery passes, directly and through the pass registry. The
 * calibration-driven passes run through a tiny in-test ModelExecutor (an
 * interpreter for the handful of float ops these models use), so the test
 * needs no ONNX Runtime; with ONNXSIM_HAS_ORT the same checks also run
 * through the built-in ONNX Runtime executor. Bit-exact output parity with
 * the Python originals is checked separately
 * (tests/test_ported_calib_correction.py).
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_calib_correction.h"

#include <onnx/onnx_pb.h>

#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "dlpack_bridge.h"
#include "json_lite.h"
#include "onnx/defs/parser.h"
#include "onnxsim.h"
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

// --------------------------------------------------------------------------
// Float tensors and a tiny interpreter

struct T {
  std::vector<int64_t> dims;
  std::vector<float> v;
};

int64_t Numel(const std::vector<int64_t>& d) {
  int64_t n = 1;
  for (int64_t x : d) n *= x;
  return n;
}

T FromProto(const onnx::TensorProto& p) {
  T t;
  t.dims.assign(p.dims().begin(), p.dims().end());
  if (p.has_raw_data()) {
    t.v = onnxsim::DecodeLE<float>(p.raw_data());
  } else {
    t.v.assign(p.float_data().begin(), p.float_data().end());
  }
  return t;
}

onnx::TensorProto ToProto(const T& t, const std::string& name) {
  onnx::TensorProto p;
  p.set_name(name);
  p.set_data_type(onnx::TensorProto::FLOAT);
  for (int64_t d : t.dims) p.add_dims(d);
  p.set_raw_data(onnxsim::EncodeLE<float>(t.v));
  return p;
}

// Same-rank numpy broadcasting for Add.
T Add(const T& a, const T& b) {
  T out;
  out.dims.resize(a.dims.size());
  for (size_t i = 0; i < a.dims.size(); ++i)
    out.dims[i] = std::max(a.dims[i], b.dims[i]);
  const int64_t n = Numel(out.dims);
  out.v.resize(static_cast<size_t>(n));
  std::vector<int64_t> idx(out.dims.size(), 0);
  for (int64_t flat = 0; flat < n; ++flat) {
    int64_t ia = 0, ib = 0;
    for (size_t i = 0; i < out.dims.size(); ++i) {
      ia = ia * a.dims[i] + (a.dims[i] == 1 ? 0 : idx[i]);
      ib = ib * b.dims[i] + (b.dims[i] == 1 ? 0 : idx[i]);
    }
    out.v[static_cast<size_t>(flat)] =
        a.v[static_cast<size_t>(ia)] + b.v[static_cast<size_t>(ib)];
    for (size_t i = out.dims.size(); i-- > 0;) {
      if (++idx[i] < out.dims[i]) break;
      idx[i] = 0;
    }
  }
  return out;
}

// Conv with a 1x1(...) kernel, group 1, no pads/strides.
T Conv1x1(const T& x, const T& w, const T* b) {
  const int64_t n = x.dims[0], ci = x.dims[1], co = w.dims[0];
  const int64_t s = Numel(x.dims) / (n * ci);
  T y;
  y.dims = x.dims;
  y.dims[1] = co;
  y.v.assign(static_cast<size_t>(n * co * s), 0.0f);
  for (int64_t bi = 0; bi < n; ++bi)
    for (int64_t o = 0; o < co; ++o)
      for (int64_t p = 0; p < s; ++p) {
        float acc = b ? b->v[static_cast<size_t>(o)] : 0.0f;
        for (int64_t i = 0; i < ci; ++i)
          acc += w.v[static_cast<size_t>(o * ci + i)] *
                 x.v[static_cast<size_t>((bi * ci + i) * s + p)];
        y.v[static_cast<size_t>((bi * co + o) * s + p)] = acc;
      }
  return y;
}

T MatMul(const T& x, const T& w) {
  const int64_t k = w.dims[0], nn = w.dims[1];
  const int64_t rows = Numel(x.dims) / k;
  T y;
  y.dims = x.dims;
  y.dims.back() = nn;
  y.v.assign(static_cast<size_t>(rows * nn), 0.0f);
  for (int64_t r = 0; r < rows; ++r)
    for (int64_t j = 0; j < nn; ++j) {
      float acc = 0.0f;
      for (int64_t i = 0; i < k; ++i)
        acc += x.v[static_cast<size_t>(r * k + i)] *
               w.v[static_cast<size_t>(i * nn + j)];
      y.v[static_cast<size_t>(r * nn + j)] = acc;
    }
  return y;
}

T BatchNorm(const T& x, const T& sc, const T& bi, const T& mean, const T& var,
            float eps) {
  T y = x;
  const int64_t c = x.dims[1];
  const int64_t s = Numel(x.dims) / (x.dims[0] * c);
  for (size_t i = 0; i < y.v.size(); ++i) {
    const size_t ch = static_cast<size_t>((static_cast<int64_t>(i) / s) % c);
    y.v[i] = (x.v[i] - mean.v[ch]) / std::sqrt(var.v[ch] + eps) * sc.v[ch] +
             bi.v[ch];
  }
  return y;
}

struct MiniExecutor : ModelExecutor {
  mutable int calls = 0;
  std::vector<DLManagedTensorPtr> Run(
      const onnx::ModelProto& model,
      const std::vector<const DLManagedTensor*>& inputs) const override {
    ++calls;
    const auto& g = model.graph();
    std::map<std::string, T> env;
    for (const auto& init : g.initializer()) env[init.name()] = FromProto(init);
    for (int i = 0; i < g.input_size(); ++i) {
      env[g.input(i).name()] =
          FromProto(onnxsim::dlpack::ToTensorProto(inputs[i]->dl_tensor));
    }
    for (const auto& n : g.node()) {
      const std::string& op = n.op_type();
      T out;
      if (op == "Conv") {
        out = Conv1x1(env.at(n.input(0)), env.at(n.input(1)),
                      n.input_size() > 2 ? &env.at(n.input(2)) : nullptr);
      } else if (op == "MatMul") {
        out = MatMul(env.at(n.input(0)), env.at(n.input(1)));
      } else if (op == "Add") {
        out = Add(env.at(n.input(0)), env.at(n.input(1)));
      } else if (op == "Relu") {
        out = env.at(n.input(0));
        for (float& v : out.v) v = std::max(v, 0.0f);
      } else if (op == "BatchNormalization") {
        float eps = 1e-5f;
        for (const auto& a : n.attribute())
          if (a.name() == "epsilon") eps = a.f();
        out = BatchNorm(env.at(n.input(0)), env.at(n.input(1)),
                        env.at(n.input(2)), env.at(n.input(3)),
                        env.at(n.input(4)), eps);
      } else {
        throw std::runtime_error("MiniExecutor: unsupported op " + op);
      }
      env[n.output(0)] = std::move(out);
    }
    std::vector<DLManagedTensorPtr> outs;
    for (const auto& o : g.output()) {
      outs.emplace_back(onnxsim::dlpack::FromTensorProtoOwning(
          ToProto(env.at(o.name()), o.name())));
    }
    return outs;
  }
};

// Deterministic pseudo-random floats.
std::vector<float> Rand(size_t n, uint32_t seed, float scale = 1.0f,
                        float offset = 0.0f) {
  std::vector<float> v(n);
  uint32_t s = seed * 2654435761u + 1;
  for (auto& x : v) {
    s = s * 1664525u + 1013904223u;
    x = offset + scale * (static_cast<float>(s >> 8) / 16777216.0f - 0.5f);
  }
  return v;
}

onnx::TensorProto Init(const std::string& name, std::vector<int64_t> dims,
                       const std::vector<float>& v) {
  return ToProto(T{std::move(dims), v}, name);
}

onnxsim::CalibrationData Calib(const std::string& input,
                               std::vector<int64_t> dims, int batches,
                               uint32_t seed, float offset = 0.0f) {
  onnxsim::CalibrationData c;
  for (int b = 0; b < batches; ++b) {
    c.push_back({{input, Init(input, dims,
                              Rand(static_cast<size_t>(Numel(dims)), seed + b,
                                   2.0f, offset))}});
  }
  return c;
}

const onnx::TensorProto* FindInit(const onnx::ModelProto& m,
                                  const std::string& name) {
  for (const auto& t : m.graph().initializer())
    if (t.name() == name) return &t;
  return nullptr;
}

std::vector<std::string> Ops(const onnx::ModelProto& m) {
  std::vector<std::string> v;
  for (const auto& n : m.graph().node()) v.push_back(n.op_type());
  return v;
}

const char* kConvBias = R"(
<ir_version: 8, opset_import: ["": 17]>
g (float[2,2,3,3] x) => (float[2,3,3,3] y, float[2,3,3,3] z) {
  y = Conv(x, W, B)
  z = Relu(y)
}
)";

onnx::ModelProto ConvBiasModel(const std::vector<float>& bias) {
  auto m = Parse(kConvBias);
  *m.mutable_graph()->add_initializer() = Init("W", {3, 2, 1, 1}, Rand(6, 1));
  *m.mutable_graph()->add_initializer() = Init("B", {3}, bias);
  return m;
}

// --------------------------------------------------------------------------

void TestCorrectBias(const ModelExecutor& ex) {
  const auto f = ConvBiasModel({0.5f, -1.0f, 2.0f});
  const auto q =
      ConvBiasModel({0.25f, -1.0f, 2.5f});  // injected per-channel shift
  const auto calib = Calib("x", {2, 2, 3, 3}, 3, 7);
  std::vector<std::string> corrected;
  const auto out = onnxsim::CorrectBias(f, q, ex, calib, 1e-12, &corrected);
  Check(corrected == std::vector<std::string>{"y"}, "correct_bias corrects y");
  Check((Ops(out) == std::vector<std::string>{"Conv", "Add", "Relu"}),
        "correct_bias inserts Add right after the Conv");
  const auto& conv = out.graph().node(0);
  const auto& add = out.graph().node(1);
  Check(conv.output(0) == "y_bias_correction_pre", "producer output renamed");
  Check(add.name() == "y_bias_correction_add" && add.output(0) == "y" &&
            add.input(0) == "y_bias_correction_pre" &&
            add.input(1) == "y_bias_correction",
        "Add node wiring/names");
  const auto* c = FindInit(out, "y_bias_correction");
  Check(c != nullptr, "correction initializer exists");
  if (c) {
    const T ct = FromProto(*c);
    Check((ct.dims == std::vector<int64_t>{1, 3, 1, 1}),
          "correction broadcast shape [1,C,1,1]");
    const float want[3] = {0.25f, 0.0f, -0.5f};
    for (int i = 0; i < 3; ++i) {
      Check(std::fabs(ct.v[i] - want[i]) < 1e-5f,
            "correction value " + std::to_string(i));
    }
  }
  // Identical models: below threshold everywhere -> unchanged.
  corrected.clear();
  const auto same = onnxsim::CorrectBias(f, f, ex, calib, 1e-12, &corrected);
  Check(corrected.empty() && Ops(same) == Ops(f),
        "identical models are a no-op");
  // A large threshold skips the layer too.
  const auto skipped = onnxsim::CorrectBias(f, q, ex, calib, 1.0);
  Check(Ops(skipped) == Ops(q), "threshold skips the correction");
}

void TestCorrectBiasMatMul(const ModelExecutor& ex) {
  const char* text = R"(
<ir_version: 8, opset_import: ["": 17]>
g (float[2,3,4] x) => (float[2,3,5] y) { y = MatMul(x, W) }
)";
  auto f = Parse(text);
  auto q = Parse(text);
  auto w = Rand(20, 3);
  *f.mutable_graph()->add_initializer() = Init("W", {4, 5}, w);
  for (auto& v : w) v = std::round(v * 4.0f) / 4.0f;
  *q.mutable_graph()->add_initializer() = Init("W", {4, 5}, w);
  const auto calib = Calib("x", {2, 3, 4}, 2, 11, 1.0f);
  const auto out = onnxsim::CorrectBias(f, q, ex, calib);
  const auto* c = FindInit(out, "y_bias_correction");
  Check(c != nullptr && FromProto(*c).dims == std::vector<int64_t>({1, 1, 5}),
        "MatMul correction is per last-axis channel, shape [1,1,N]");
}

void TestCorrectSpatialBias(const ModelExecutor& ex) {
  const char* fbody = R"(
<ir_version: 8, opset_import: ["": 17]>
g (float[1,2,4,4] x) => (float[1,2,4,4] y) { y = Conv(x, W) }
)";
  const char* mbody = R"(
<ir_version: 8, opset_import: ["": 17]>
g (float[1,2,4,4] x) => (float[1,2,4,4] y) { t = Conv(x, W)
  y = Add(t, P) }
)";
  auto f = Parse(fbody);
  auto m = Parse(mbody);
  const auto w = Rand(4, 5);
  const auto pattern = Rand(32, 9, 3.0f);
  *f.mutable_graph()->add_initializer() = Init("W", {2, 2, 1, 1}, w);
  *m.mutable_graph()->add_initializer() = Init("W", {2, 2, 1, 1}, w);
  *m.mutable_graph()->add_initializer() = Init("P", {1, 2, 4, 4}, pattern);
  // m's "y" is produced by Add, f's by Conv: a Conv candidate present in both.
  const auto calib = Calib("x", {1, 2, 4, 4}, 5, 13);
  std::vector<std::string> corrected;
  const auto out =
      onnxsim::CorrectSpatialBias(f, m, ex, calib, 8, 0.4, &corrected);
  Check(corrected == std::vector<std::string>{"y"},
        "spatial correction accepted");
  const auto* c = FindInit(out, "y_spatial_correction");
  Check(c != nullptr, "spatial correction initializer exists");
  if (c) {
    const T ct = FromProto(*c);
    Check((ct.dims == std::vector<int64_t>{1, 2, 4, 4}),
          "spatial correction shape [1,C,H,W]");
    float worst = 0.0f;
    for (size_t i = 0; i < ct.v.size(); ++i)
      worst = std::max(worst, std::fabs(ct.v[i] + pattern[i]));
    Check(worst < 1e-4f, "grid >= H/W reproduces the exact per-position error");
  }
  Check(Ops(out) == std::vector<std::string>({"Conv", "Add", "Add"}),
        "spatial Add spliced after producer");
  Check(out.graph().node(2).name() == "y_spatial_correction_add" &&
            out.graph().node(1).output(0) == "y_spatial_correction_pre",
        "spatial correction names");
  // Fewer than two batches: no-op without running anything.
  MiniExecutor counting;
  const auto single = onnxsim::CorrectSpatialBias(f, m, counting, {calib[0]});
  Check(counting.calls == 0 && Ops(single) == Ops(m),
        "single batch is a no-op");
  CheckThrows([&] { onnxsim::CorrectSpatialBias(f, m, ex, calib, 0); },
              "grid_size", "grid_size 0 throws");
  // Coarse grid smoothing: still a valid, full-resolution correction.
  const auto coarse = onnxsim::CorrectSpatialBias(f, m, ex, calib, 2, 0.4);
  const auto* cc = FindInit(coarse, "y_spatial_correction");
  Check(cc == nullptr || FromProto(*cc).v.size() == 32,
        "coarse grid upsampled to H x W");
}

const char* kTwoConvs = R"(
<ir_version: 8, opset_import: ["": 17]>
g (float[N,2,3,3] x, float[2,2,1,1] Wdyn) => (float[N,2,3,3] y, float[N,2,3,3] d) {
  a = Conv(x, W)
  b = Relu(a)
  y = Conv(b, W2)
  d = Conv(x, Wdyn)
  e = Conv(x, W3)
  f = BatchNormalization(e, s, s, s, s)
}
)";

void TestBnRecoveryGraph() {
  auto m = Parse(kTwoConvs);
  auto* g = m.mutable_graph();
  *g->add_initializer() = Init("W", {2, 2, 1, 1}, Rand(4, 1));
  *g->add_initializer() = Init("W2", {2, 2, 1, 1}, Rand(4, 2));
  *g->add_initializer() = Init("W3", {2, 2, 1, 1}, Rand(4, 3));
  *g->add_initializer() = Init("s", {2}, {1.0f, 1.0f});
  Check(
      onnxsim::FindRecoverableConvs(m) == std::vector<std::string>({"a", "y"}),
      "find_recoverable_convs skips dynamic-weight and BN-followed convs");

  std::vector<onnxsim::RecoveredBatchNorm> rec;
  const auto out = onnxsim::InsertIdentityBn(m, std::nullopt, 1e-3, &rec);
  Check(rec.size() == 2, "two nodes recovered");
  if (rec.size() == 2) {
    Check(rec[0].conv_output_name == "a" &&
              rec[0].input_name == "a_pre_bn_recovery" &&
              rec[0].node_name == "a_bn_recovery" &&
              rec[0].scale_name == "a_bn_recovery_scale" &&
              rec[0].var_name == "a_bn_recovery_var" && rec[0].channels == 2,
          "recovered node record");
  }
  Check(Ops(out) ==
            std::vector<std::string>({"Conv", "BatchNormalization", "Relu",
                                      "Conv", "BatchNormalization", "Conv",
                                      "Conv", "BatchNormalization"}),
        "BN spliced right after each recovered conv");
  const auto& bn = out.graph().node(1);
  Check(bn.attribute_size() == 1 && bn.attribute(0).name() == "epsilon" &&
            bn.attribute(0).f() == 1e-3f,
        "epsilon attribute");
  const auto* var = FindInit(out, "a_bn_recovery_var");
  Check(var && FromProto(*var).v == std::vector<float>({1.0f, 1.0f}),
        "identity var");
  const auto again = onnxsim::FindRecoveredBnNodes(out);
  Check(again.size() == 2 && again[1].node_name == "y_bn_recovery",
        "re-discovered by name marker");

  CheckThrows(
      [&] { onnxsim::InsertIdentityBn(m, std::vector<std::string>{"b"}); },
      "'b' is not a Conv/ConvTranspose node's own output in this model",
      "explicit non-conv name throws");
  CheckThrows(
      [&] { onnxsim::InsertIdentityBn(m, std::vector<std::string>{"d"}); },
      "'d''s weight ('Wdyn') is not a graph initializer",
      "dynamic weight throws");
  // Explicit list: de-duplicated, in the given order.
  const auto explicit_out = onnxsim::InsertIdentityBn(
      m, std::vector<std::string>{"y", "a", "y"}, 1e-5, &rec);
  Check(rec.size() == 2 && rec[0].conv_output_name == "y",
        "explicit order kept, dupes dropped");
  // ConvTranspose channels = dims[1] * group.
  auto ct = Parse(R"(
<ir_version: 8, opset_import: ["": 17]>
g (float[1,4,2,2] x) => (float[1,6,4,4] y) { y = ConvTranspose<strides=[2,2], group=2>(x, W) }
)");
  *ct.mutable_graph()->add_initializer() = Init("W", {4, 3, 2, 2}, Rand(48, 4));
  onnxsim::InsertIdentityBn(ct, std::nullopt, 1e-5, &rec);
  Check(rec.size() == 1 && rec[0].channels == 6,
        "ConvTranspose output channels use group");
}

void TestCalibrateRecoveredBn(const ModelExecutor& ex) {
  // Identity 1x1 conv: the recovered node's input equals x, so the fitted
  // statistics are x's own per-channel mean/variance.
  const char* text = R"(
<ir_version: 8, opset_import: ["": 17]>
g (float[2,2,3,3] x) => (float[2,2,3,3] y) { y = Conv(x, W) }
)";
  auto m = Parse(text);
  *m.mutable_graph()->add_initializer() = Init("W", {2, 2, 1, 1}, {1, 0, 0, 1});
  auto target = Parse(text);
  *target.mutable_graph()->add_initializer() =
      Init("W", {2, 2, 1, 1}, {2, 0, 0, 2});
  const auto calib = Calib("x", {2, 2, 3, 3}, 3, 17, 0.5f);

  double sum[2] = {0, 0}, sumsq[2] = {0, 0};
  int64_t n = 0;
  for (const auto& b : calib) {
    const T x = FromProto(b.at("x"));
    for (size_t i = 0; i < x.v.size(); ++i) {
      const size_t ch = (i / 9) % 2;
      sum[ch] += x.v[i];
      sumsq[ch] += static_cast<double>(x.v[i]) * x.v[i];
    }
    n += 18;
  }
  std::vector<onnxsim::RecoveredBatchNorm> rec;
  const auto out = onnxsim::RecoverBatchNorm(m, std::nullopt, 1e-5, ex, calib,
                                             &target, &rec);
  Check(rec.size() == 1, "recover_batch_norm recovers the conv");
  const T mean = FromProto(*FindInit(out, "y_bn_recovery_mean"));
  const T var = FromProto(*FindInit(out, "y_bn_recovery_var"));
  const T scale = FromProto(*FindInit(out, "y_bn_recovery_scale"));
  const T bias = FromProto(*FindInit(out, "y_bn_recovery_bias"));
  for (int c = 0; c < 2; ++c) {
    const double mu = sum[c] / n;
    const double v = sumsq[c] / n - mu * mu;
    Check(std::fabs(mean.v[c] - mu) < 1e-5, "fitted mean " + std::to_string(c));
    Check(std::fabs(var.v[c] - v) < 1e-4, "fitted var " + std::to_string(c));
    Check(std::fabs(bias.v[c] - 2 * mu) < 1e-4,
          "target mean -> bias " + std::to_string(c));
    Check(std::fabs(scale.v[c] - 2 * std::sqrt(v)) < 1e-4,
          "target std -> scale " + std::to_string(c));
  }
  // node_names that match nothing: model returned unchanged, executor unused.
  MiniExecutor counting;
  const auto same = onnxsim::CalibrateRecoveredBn(
      out, counting, calib, nullptr, std::vector<std::string>{"nope"});
  Check(counting.calls == 0 &&
            same.SerializeAsString() == out.SerializeAsString(),
        "unmatched node_names is a no-op");
  // Nothing recoverable: no executor call at all.
  auto plain = Parse(R"(
<ir_version: 8, opset_import: ["": 17]>
g (float[2,2] x) => (float[2,2] y) { y = Relu(x) }
)");
  onnxsim::RecoverBatchNorm(plain, std::nullopt, 1e-5, counting, calib);
  Check(counting.calls == 0, "nothing to recover -> no calibration run");
}

void TestRegistry(const ModelExecutor& ex) {
  const std::vector<std::string> names = {"correct_bias",
                                          "correct_spatial_bias",
                                          "find_recoverable_convs",
                                          "find_recovered_bn_nodes",
                                          "insert_identity_bn",
                                          "calibrate_recovered_bn",
                                          "calibrate_recovered_bn_to_target",
                                          "recover_batch_norm",
                                          "recover_batch_norm_to_target"};
  for (const auto& n : names)
    Check(onnxsim::FindPass(n) != nullptr, "registered: " + n);
  Check(onnxsim::FindPass("correct_bias")->needs_calibration &&
            onnxsim::FindPass("correct_bias")->model_inputs.size() == 2,
        "correct_bias takes two models and calibration");
  Check(!onnxsim::FindPass("find_recoverable_convs")->returns_model,
        "analysis pass");

  const auto f = ConvBiasModel({0.5f, -1.0f, 2.0f});
  const auto q = ConvBiasModel({0.25f, -1.0f, 2.5f});
  const auto calib = Calib("x", {2, 2, 3, 3}, 2, 7);
  auto r = onnxsim::RunPass("correct_bias", std::vector<onnx::ModelProto>{f, q},
                            R"({"correction_threshold": 1e-9})", &calib, &ex);
  Check(r.model.has_value() && r.info.Dump() == R"({"corrected":["y"]})",
        "correct_bias via registry");
  CheckThrows(
      [&] {
        onnxsim::CalibrationData empty;
        onnxsim::RunPass("correct_bias", std::vector<onnx::ModelProto>{f, q},
                         "", &empty, &ex);
      },
      "calibration", "empty calibration rejected");

  r = onnxsim::RunPass("find_recoverable_convs",
                       std::vector<onnx::ModelProto>{f});
  Check(!r.model && r.info.Dump() == R"({"names":["y"]})",
        "find_recoverable_convs info");
  r = onnxsim::RunPass("insert_identity_bn", std::vector<onnx::ModelProto>{f},
                       R"({"epsilon": 0.001})");
  Check(r.model && r.info.AsObject().at("recovered").AsArray().size() == 1,
        "insert_identity_bn via registry");
  const onnx::ModelProto inserted = *r.model;
  r = onnxsim::RunPass("find_recovered_bn_nodes",
                       std::vector<onnx::ModelProto>{inserted});
  Check(r.info.AsObject().at("recovered").AsArray().size() == 1,
        "find_recovered_bn_nodes info");
  r = onnxsim::RunPass("calibrate_recovered_bn_to_target",
                       std::vector<onnx::ModelProto>{inserted, f}, "", &calib,
                       &ex);
  Check(r.model.has_value(), "calibrate_recovered_bn_to_target via registry");
  r = onnxsim::RunPass("recover_batch_norm", std::vector<onnx::ModelProto>{f},
                       R"({"conv_output_names": ["y"]})", &calib, &ex);
  Check(r.model.has_value() && Ops(*r.model).size() == 3,
        "recover_batch_norm via registry");
  CheckThrows(
      [&] {
        onnxsim::RunPass("insert_identity_bn", std::vector<onnx::ModelProto>{f},
                         R"({"conv_output_names": ["z"]})");
      },
      "is not a Conv/ConvTranspose", "registry propagates the error");
}

}  // namespace

int main() {
  onnxsim::ListPassNames();  // built-in passes first (no name collisions)
  if (onnxsim::FindPass("correct_bias") == nullptr) {
    onnxsim::RegisterCalibCorrectionPasses();
  }
  MiniExecutor mini;
  std::vector<std::pair<std::string, const ModelExecutor*>> executors = {
      {"mini", &mini}};
#ifdef ONNXSIM_HAS_ORT
  InitEnv();
  const auto ort = GetBuiltinModelExecutor();
  executors.emplace_back("ort", ort.get());
#endif
  for (const auto& [ename, ex] : executors) {
    const std::vector<std::pair<const char*, std::function<void()>>> tests = {
        {"correct_bias", [&] { TestCorrectBias(*ex); }},
        {"correct_bias matmul", [&] { TestCorrectBiasMatMul(*ex); }},
        {"correct_spatial_bias", [&] { TestCorrectSpatialBias(*ex); }},
        {"bn recovery graph", [] { TestBnRecoveryGraph(); }},
        {"calibrate_recovered_bn", [&] { TestCalibrateRecoveredBn(*ex); }},
        {"registry", [&] { TestRegistry(*ex); }},
    };
    for (const auto& t : tests) {
      try {
        t.second();
      } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: [%s] %s threw: %s\n", ename.c_str(),
                     t.first, e.what());
        ++g_failures;
      }
    }
  }
  if (g_failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("ported_calib_correction_test: all passed\n");
  return 0;
}
