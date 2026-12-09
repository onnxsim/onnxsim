/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_quark_rotation.cpp: Quark's Hadamard (R1) matrices, the
 * QuaRot R1 rotation folded into a model's weights, and the BFP / MX /
 * half-precision fake quantizers, directly and through the pass registry.
 * Output parity with the Python originals is checked in
 * tests/test_ported_quark_rotation.py.
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_quark_rotation.h"

#include <onnx/onnx_pb.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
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

void EnsureRegistered() {
  onnxsim::ListPassNames();  // built-ins first
  if (onnxsim::FindPass("hadamard_rotation") == nullptr) {
    onnxsim::RegisterQuarkRotationPasses();
  }
}

uint32_t Bits(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4);
  return b;
}

float FromBits(uint32_t b) {
  float f;
  std::memcpy(&f, &b, 4);
  return f;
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

std::vector<float> ReadFloats(const onnx::TensorProto& t) {
  if (t.has_raw_data()) return onnxsim::DecodeLE<float>(t.raw_data());
  return std::vector<float>(t.float_data().begin(), t.float_data().end());
}

std::map<std::string, std::vector<float>> Inits(const onnx::ModelProto& m) {
  std::map<std::string, std::vector<float>> out;
  for (const auto& t : m.graph().initializer()) out[t.name()] = ReadFloats(t);
  return out;
}

std::vector<double> InitDoubles(const onnx::ModelProto& m) {
  return onnxsim::DecodeLE<double>(m.graph().initializer(0).raw_data());
}

// -- Hadamard ---------------------------------------------------------------

void TestHadamardTables() {
  const std::vector<int64_t> want = {172, 156, 140, 108, 60, 52,
                                     40,  36,  28,  20,  12};
  Check(onnxsim::KnownHadamardSizes() == want, "known sizes, largest first");
  for (int64_t k : want) {
    int64_t got_k = 0;
    const auto h = onnxsim::HadamardFactor(k, &got_k);
    Check(got_k == k, "factor order of " + std::to_string(k));
    bool ok = static_cast<int64_t>(h.size()) == k * k;
    for (int64_t i = 0; ok && i < k; ++i) {
      for (int64_t j = 0; ok && j < k; ++j) {
        double dot = 0;
        for (int64_t c = 0; c < k; ++c) dot += h[i * k + c] * h[j * k + c];
        ok = dot == (i == j ? static_cast<double>(k) : 0.0);
      }
    }
    Check(ok, "H H^T == K I for K=" + std::to_string(k));
  }
  // Quark's size selection (largest tabulated K first)
  const std::map<int64_t, int64_t> selection = {
      {1, 1},     {2, 1},     {16, 1},    {12, 12},    {24, 12},
      {768, 12},  {144, 36},  {20, 20},   {56, 28},    {72, 36},
      {160, 40},  {104, 52},  {120, 60},  {216, 108},  {280, 140},
      {312, 156}, {344, 172}, {5120, 40}, {11008, 172}};
  for (const auto& [n, k] : selection) {
    Check(onnxsim::HadamardFactorOrder(n) == k, "K of n=" + std::to_string(n));
  }
  for (int64_t n : {0, -12, 3, 6, 14, 30, 44, 100, 176, 1000, 4097}) {
    CheckThrows([&] { onnxsim::HadamardFactorOrder(n); },
                "Could not find an Hadamard matrix for the size n=" +
                    std::to_string(n) + ".",
                "unsupported n=" + std::to_string(n));
  }
  const auto s4 = onnxsim::HadamardMatrix(4);
  const std::vector<double> want4 = {1, 1, 1,  1,  1, -1, 1,  -1,
                                     1, 1, -1, -1, 1, -1, -1, 1};
  Check(s4 == want4, "Sylvester 4");
  // kron(H_12, H_2)
  const auto h24 = onnxsim::HadamardMatrix(24);
  const auto& h12 = onnxsim::HadamardFactor(12);
  bool kron = true;
  for (int i = 0; i < 24; ++i) {
    for (int j = 0; j < 24; ++j) {
      const double s = ((i % 2) & (j % 2)) ? -1.0 : 1.0;
      kron = kron && h24[i * 24 + j] == h12[(i / 2) * 12 + j / 2] * s;
    }
  }
  Check(kron, "kron(H_12, H_2)");
}

void TestHadamardRotation() {
  for (int64_t n : {1, 2, 12, 20, 40, 64}) {
    const auto r = onnxsim::HadamardRotation(n);
    const double c = 1.0 / std::sqrt(static_cast<double>(n));
    const auto h = onnxsim::HadamardMatrix(n);
    bool ok = true;
    for (size_t i = 0; i < r.size(); ++i) ok = ok && r[i] == h[i] * c;
    Check(ok, "rotation = H * (1/sqrt n), n=" + std::to_string(n));
  }
  std::vector<double> signs(12, 1.0);
  signs[3] = -1.0;
  const auto r = onnxsim::HadamardRotation(12, &signs);
  const auto h = onnxsim::HadamardMatrix(12);
  const double s32 = static_cast<double>(std::sqrt(12.0f));
  bool ok = true;
  for (int i = 0; i < 12; ++i) {
    for (int j = 0; j < 12; ++j) {
      ok = ok && r[i * 12 + j] == (signs[i] * h[i * 12 + j]) / s32;
    }
  }
  Check(ok, "random Hadamard divides by the float32 sqrt");
  const auto over = onnxsim::HadamardRotation(4, nullptr, 2.5);
  Check(over[0] == 1.0 / 2.5, "sqrt_n override");
  signs[0] = 2.0;
  CheckThrows([&] { onnxsim::HadamardRotation(12, &signs); },
              "signs must be 12 values of +-1", "bad signs");
  CheckThrows([&] { onnxsim::HadamardRotation(30, &signs); },
              "Could not find an Hadamard matrix", "size error first");

  EnsureRegistered();
  auto res =
      onnxsim::RunPass("hadamard_rotation", std::vector<onnx::ModelProto>{},
                       R"({"n": 24, "part": "factor"})");
  Check(res.info.Dump() == R"({"k":12})", "registry info k");
  Check(res.model->graph().initializer(0).dims(0) == 12, "factor is 12x12");
  res = onnxsim::RunPass("hadamard_rotation", std::vector<onnx::ModelProto>{},
                         R"({"n": 20})");
  Check(InitDoubles(*res.model) == onnxsim::HadamardRotation(20),
        "registry rotation");
  res = onnxsim::RunPass("hadamard_rotation", std::vector<onnx::ModelProto>{},
                         R"({"n": 64, "part": "none"})");
  Check(res.model->graph().initializer_size() == 0 &&
            res.info.Dump() == R"({"k":1})",
        "registry part=none");
  CheckThrows(
      [&] {
        onnxsim::RunPass("hadamard_rotation", std::vector<onnx::ModelProto>{},
                         R"({"n": 18})");
      },
      "Could not find an Hadamard matrix for the size n=18.", "registry error");
}

// -- rotate_model -------------------------------------------------------------

constexpr int kD = 8;

// x -> MatMul(w1 [D, D]) -> Mul(gamma) -> Gemm(w2 [D, 3], b2)
onnx::ModelProto RotModel(bool transb) {
  auto m = Parse(std::string(R"(
    <ir_version: 9, opset_import: ["" : 17]>
    g (float[2, 8] x) => (float[2, 3] y) {
      h = MatMul(x, w1)
      n = Mul(h, gamma)
      y = Gemm<transB=)") +
                 (transb ? "1" : "0") + R"(>(n, w2, b2)
    })");
  const char* names[] = {"mm", "norm", "gemm"};
  for (int i = 0; i < 3; ++i)
    m.mutable_graph()->mutable_node(i)->set_name(names[i]);
  std::vector<float> w1(kD * kD), gamma(kD), w2(kD * 3), b2(3);
  for (int i = 0; i < kD * kD; ++i) w1[i] = std::sin(0.7f * i) * 0.5f;
  for (int i = 0; i < kD; ++i) gamma[i] = 1.0f + 0.1f * i;
  for (int i = 0; i < kD * 3; ++i) w2[i] = std::cos(0.3f * i);
  for (int i = 0; i < 3; ++i) b2[i] = 0.25f * i;
  auto* g = m.mutable_graph();
  *g->add_initializer() = FloatTensor("w1", {kD, kD}, w1);
  *g->add_initializer() = FloatTensor("gamma", {kD}, gamma);
  *g->add_initializer() = FloatTensor(
      "w2", transb ? std::vector<int64_t>{3, kD} : std::vector<int64_t>{kD, 3},
      w2);
  *g->add_initializer() = FloatTensor("b2", {3}, b2);
  return m;
}

const char* kCfg =
    R"({"R1_pairs": [{"prev_nodes": ["mm"], "next_nodes": ["gemm"],
                      "norm_node": "norm"}]})";

// y(x) of RotModel computed in double from the model's initializers.
std::vector<double> Forward(const onnx::ModelProto& m, bool transb,
                            const std::vector<double>& x) {
  auto in = Inits(m);
  std::vector<double> h(kD, 0.0), y(3, 0.0);
  for (int j = 0; j < kD; ++j) {
    for (int i = 0; i < kD; ++i) h[j] += x[i] * in["w1"][i * kD + j];
    h[j] *= in["gamma"][j];
  }
  for (int o = 0; o < 3; ++o) {
    y[o] = in["b2"][o];
    for (int i = 0; i < kD; ++i) {
      y[o] += h[i] * (transb ? in["w2"][o * kD + i] : in["w2"][i * 3 + o]);
    }
  }
  return y;
}

void TestRotateModel() {
  for (bool transb : {false, true}) {
    const auto m = RotModel(transb);
    const auto r = onnxsim::HadamardRotation(kD);
    const auto out = onnxsim::QuarkRotateModel(m, kCfg, r, kD);
    auto in = Inits(out);
    bool ones = true;
    for (float v : in["gamma"]) ones = ones && v == 1.0f;
    Check(ones, "norm scale folded to ones");
    Check(in["w1"] != Inits(m)["w1"], "writer rotated");
    std::vector<double> x(kD);
    for (int i = 0; i < kD; ++i) x[i] = 0.3 * i - 1.0;
    const auto y0 = Forward(m, transb, x);
    const auto y1 = Forward(out, transb, x);
    double err = 0;
    for (int o = 0; o < 3; ++o) err = std::max(err, std::fabs(y0[o] - y1[o]));
    Check(err < 1e-4, "rotation preserves the function (transB=" +
                          std::to_string(transb) + ")");
    // the reader got R^T W: w2'[j, o] = sum_i R[i, j] gamma[i] w2[i, o]
    if (!transb) {
      auto orig = Inits(m);
      double expect = 0;
      for (int i = 0; i < kD; ++i) {
        expect += r[i * kD + 0] *
                  static_cast<float>(orig["w2"][i * 3 + 1] *
                                     static_cast<double>(orig["gamma"][i]));
      }
      Check(std::fabs(in["w2"][1] - expect) < 1e-6, "reader is R^T W");
    }
  }
  const auto m = RotModel(false);
  const auto r = onnxsim::HadamardRotation(kD);
  CheckThrows(
      [&] {
        onnxsim::QuarkRotateModel(
            m, R"({"R1_pairs": [{"prev_nodes": ["nope"]}]})", r, kD);
      },
      "node 'nope' not found in the model", "unknown node");
  CheckThrows(
      [&] {
        onnxsim::QuarkRotateModel(m,
                                  R"({"R1_pairs": [{"prev_nodes": ["mm"]},
                                                   {"prev_nodes": ["mm"]}]})",
                                  r, kD);
      },
      "'mm' is a prev_node of more than one pair", "writer twice");
  CheckThrows(
      [&] {
        onnxsim::QuarkRotateModel(m,
                                  R"({"R1_pairs": [{"next_nodes": ["gemm"]},
                                                   {"next_nodes": ["gemm"]}]})",
                                  r, kD);
      },
      "'gemm' is a next_node of more than one pair", "reader twice");
  const auto r4 = onnxsim::HadamardRotation(4);
  CheckThrows(
      [&] {
        onnxsim::QuarkRotateModel(
            m, R"({"R1_pairs": [{"next_nodes": ["gemm"]}]})", r4, 4);
      },
      "'gemm': input dimension 8 != rotation size 4", "dimension mismatch");
  // no pairs: the model comes back unchanged
  Check(onnxsim::QuarkRotateModel(m, "{}", r, kD).SerializeAsString() ==
            m.SerializeAsString(),
        "empty config is a no-op");

  EnsureRegistered();
  auto res = onnxsim::RunPass(
      "quark_rotate_model", {m},
      std::string(R"({"r_matrix_dim": 8, "rotation_config": )") +
          onnxsim::json::Quote(kCfg) + "}");
  Check(res.model->SerializeAsString() ==
            onnxsim::QuarkRotateModel(m, kCfg, r, kD).SerializeAsString(),
        "registry Hadamard rotation");
  // a custom rotation through an initializer (removed from the result)
  auto with_r = m;
  auto* t = with_r.mutable_graph()->add_initializer();
  t->set_name("R");
  t->set_data_type(onnx::TensorProto::DOUBLE);
  t->add_dims(kD);
  t->add_dims(kD);
  t->set_raw_data(onnxsim::EncodeLE(r));
  res = onnxsim::RunPass(
      "quark_rotate_model", {with_r},
      std::string(R"({"r1_initializer": "R", "rotation_config": )") +
          onnxsim::json::Quote(kCfg) + "}");
  Check(res.model->SerializeAsString() ==
            onnxsim::QuarkRotateModel(m, kCfg, r, kD).SerializeAsString(),
        "registry custom rotation, initializer removed");
  std::vector<double> bad(r);
  bad[0] *= 2;
  t->set_raw_data(onnxsim::EncodeLE(bad));
  CheckThrows(
      [&] {
        onnxsim::RunPass("quark_rotate_model", {with_r},
                         R"({"r1_initializer": "R"})");
      },
      "rotation matrix is not orthogonal", "non-orthogonal r1");
  CheckThrows([&] { onnxsim::RunPass("quark_rotate_model", {m}, "{}"); },
              "pass either r1 or r_matrix_dim", "no rotation");
  CheckThrows(
      [&] {
        onnxsim::RunPass("quark_rotate_model", {m}, R"({"r_matrix_dim": 0})");
      },
      "dim must be >= 1", "dim 0");
}

// -- block formats ------------------------------------------------------------

void TestBlockFormats() {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  // bfp16: max 1.0 -> step 1/64 ; max 100 -> step 1
  auto o = onnxsim::Bfp16({1.0f, 0.1f, 0, 0, 0, 0, 0, 0}, {8}, 16, 8, 0, "py3");
  Check(o[0] == 1.0f && o[1] == 0.09375f, "bfp16 grid follows the block max");
  o = onnxsim::Bfp16({1.999f, 0, 0, 0, 0, 0, 0, 0}, {8}, 16, 8, 0, "py3");
  Check(o[0] == 2.0f - 1.0f / 64, "bfp16 saturates");
  const std::map<std::string, std::pair<float, float>> ties = {
      {"std", {1.0f, -1.0f}}, {"dpu", {1.0f, 0.0f}}, {"py3", {0.0f, 0.0f}}};
  for (const auto& [mode, want] : ties) {
    o = onnxsim::Bfp16({64.0f, 0.5f, -0.5f, 0, 0, 0, 0, 0}, {8}, 16, 8, 0,
                       mode);
    Check(o[1] == want.first && o[2] == want.second, "bfp16 ties " + mode);
  }
  o = onnxsim::Bfp16({1.0f, inf, -inf, nan, 0, 0, 0, 0}, {8}, 16, 8, 0, "py3");
  Check(o[0] == 1.0f && o[1] == inf && o[2] == -inf && std::isnan(o[3]),
        "bfp16 Inf/NaN pass through");
  // padding / axis: blocks of 8 along axis 1 of a [2, 5] tensor
  o = onnxsim::Bfp16({1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, {2, 5}, 16, 8, 1, "py3");
  Check(o == std::vector<float>({1, 2, 3, 4, 5, 6, 7, 8, 9, 10}),
        "bfp16 small integers exact");

  std::vector<float> ones(16, 1.0f), y(16, 1.0f);
  y[2] = y[3] = 0.25f;
  Check(onnxsim::BfpPrime(ones, {16}, 16, 16, 2, 1, 0, "py3") == ones,
        "bfp_prime ones");
  Check(onnxsim::BfpPrime(y, {16}, 16, 16, 2, 1, 0, "py3") == y,
        "bfp_prime microexponent shift");
  ones[3] = inf;
  o = onnxsim::BfpPrime(ones, {16}, 13, 16, 2, 1, 0, "py3");
  bool all_nan = true;
  for (float v : o) all_nan = all_nan && std::isnan(v);
  Check(all_nan, "bfp_prime Inf poisons the block");

  std::vector<float> x(32, 0.0f);
  x[0] = 6.0f, x[1] = 0.7f, x[2] = 5.0f, x[3] = 2.4f, x[4] = -3.4f;
  o = onnxsim::Mx(x, {32}, "fp4_e2m1", 32, 0, "py3");
  Check(o[0] == 6.0f && o[1] == 0.5f && o[2] == 4.0f && o[3] == 2.0f &&
            o[4] == -3.0f,
        "mx fp4 grid and ties to even");
  std::fill(x.begin(), x.end(), 0.0f);
  x[0] = 1.999f, x[1] = 1.5f, x[2] = -0.1f;
  o = onnxsim::Mx(x, {32}, "int8", 32, 0, "py3");
  Check(o[0] == 127.0f / 64 && o[1] == 1.5f && o[2] == -6.0f / 64,
        "mx int8 grid and saturation");
  std::fill(x.begin(), x.end(), 0.0f);
  x[0] = 1000.0f;
  Check(onnxsim::Mx(x, {32}, "fp8_e4m3", 32, 0, "py3")[0] == 896.0f,
        "mx fp8 e4m3 saturates");

  // half precision, NaN payloads as numpy's software conversion keeps them
  o = onnxsim::Fp16Round({0.1f, 1.0f, 65504.0f, 65520.0f, -1e9f,
                          std::ldexp(1.0f, -24), std::ldexp(1.0f, -26),
                          FromBits(0x7f800001u), FromBits(0xffa00001u)});
  Check(o[0] == 0.0999755859375f && o[1] == 1.0f && o[2] == 65504.0f &&
            o[3] == inf && o[4] == -inf && o[5] == std::ldexp(1.0f, -24) &&
            o[6] == 0.0f,
        "fp16_round values");
  Check(Bits(o[7]) == 0x7f802000u && Bits(o[8]) == 0xffa00000u,
        "fp16_round NaN payloads");
  o = onnxsim::Bf16Round({1.0f + std::ldexp(1.0f, -8),
                          1.0f + 3 * std::ldexp(1.0f, -8), 3.4e38f, nan});
  Check(o[0] == 1.0f && o[1] == 1.0f + std::ldexp(1.0f, -6) && o[2] == inf &&
            std::isnan(o[3]),
        "bf16_round ties to even / overflow / NaN");

  CheckThrows([] { onnxsim::Mx({1, 2}, {2}, "fp3", 32, 1, "py3"); },
              "unknown element_dtype 'fp3'; known: ['fp4_e2m1', 'fp6_e2m3', "
              "'fp6_e3m2', 'fp8_e4m3', 'fp8_e5m2', 'int8']",
              "mx element_dtype");
  CheckThrows([] { onnxsim::Bfp16({1, 2}, {2}, 16, 8, 1, "up"); },
              "unknown rounding mode 'up'", "bfp16 rounding");
  CheckThrows([] { onnxsim::BfpPrime({1, 2}, {2}, 13, 16, 3, 1, 1, "py3"); },
              "block_size must be a multiple of sub_block_size", "sub blocks");
  CheckThrows([] { onnxsim::Bfp16({1}, {}, 16, 8, 1, "py3"); },
              "scalar input has no block axis", "scalar");
  // the float element formats never read the rounding mode
  o = onnxsim::Mx({1, 2}, {1, 2}, "fp8_e4m3", 32, 1, "bogus");
  Check(o[0] == 1.0f && o[1] == 2.0f, "mx fp8 ignores rounding");

  // through the registry, on a model's initializers
  EnsureRegistered();
  onnx::ModelProto m;
  *m.mutable_graph()->add_initializer() =
      FloatTensor("a", {1, 8}, {1.0f, 0.1f, 0, 0, 0, 0, 0, 0});
  *m.mutable_graph()->add_initializer() = FloatTensor("s", {}, {0.1f});
  auto res = onnxsim::RunPass("quark_bfp16", {m}, "");
  auto in = Inits(*res.model);
  Check(in["a"][1] == 0.09375f && in["s"][0] == 0.1f,
        "quark_bfp16 on every non-scalar float initializer");
  Check(res.info.Dump() == R"({"tensors":["a"]})", "quark_bfp16 info");
  res = onnxsim::RunPass("quark_bf16_round", {m}, R"({"tensors": ["s"]})");
  in = Inits(*res.model);
  Check(in["a"][1] == 0.1f && in["s"][0] != 0.1f, "quark_bf16_round by name");
  CheckThrows(
      [&] { onnxsim::RunPass("quark_mx", {m}, R"({"tensors": ["zz"]})"); },
      "no initializer named 'zz'", "unknown tensor");
}

}  // namespace

int main() {
  const std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"hadamard tables", TestHadamardTables},
      {"hadamard rotation", TestHadamardRotation},
      {"rotate model", TestRotateModel},
      {"block formats", TestBlockFormats},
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
  std::printf("ported_quark_rotation_test: all passed\n");
  return 0;
}
