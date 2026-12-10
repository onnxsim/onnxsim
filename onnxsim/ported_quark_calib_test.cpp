/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_quark_calib.cpp: the Quark histogram calibrators
 * (quark_histogram_update / _range / _ranges) and the AutoMixprecision cache
 * key (quark_amp_named_nodes / quark_amp_cache_key), directly and through the
 * pass registry. The expected values are what the original Python modules
 * (onnxsim/quark_calibration.py, onnxsim/quark_amp_cache.py) computed;
 * tests/test_ported_quark_calib.py checks parity on more cases.
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_quark_calib.h"

#include <onnx/onnx_pb.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

int g_failures = 0;
const std::vector<const onnx::ModelProto*> kNoModels;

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

uint32_t Bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

onnx::TensorProto FloatTensor(const std::string& name,
                              const std::vector<float>& v) {
  onnx::TensorProto t;
  t.set_name(name);
  t.set_data_type(onnx::TensorProto::FLOAT);
  t.add_dims(static_cast<int64_t>(v.size()));
  t.set_raw_data(onnxsim::EncodeLE(v));
  return t;
}

onnx::TensorProto HalfTensor(const std::string& name,
                             const std::vector<uint16_t>& v) {
  onnx::TensorProto t;
  t.set_name(name);
  t.set_data_type(onnx::TensorProto::FLOAT16);
  t.add_dims(static_cast<int64_t>(v.size()));
  t.set_raw_data(onnxsim::EncodeLE(v));
  return t;
}

std::vector<int64_t> Ints(const onnxsim::json::Value& v) {
  std::vector<int64_t> out;
  for (const auto& x : v.AsArray()) out.push_back(x.AsInt());
  return out;
}

void TestSignedGrowth() {
  onnxsim::QuarkHistogramState h;
  h.num_bins = 8;
  h.absolute = false;
  onnxsim::QuarkHistogramAdd(h, {-1.0f, -0.5f, 0.25f, 1.0f}, false);
  Check(h.hist.size() == 8 && h.edges.back() == 1.0f, "signed: first batch");
  onnxsim::QuarkHistogramAdd(h, {2.5f, -2.5f}, false);
  const std::vector<int64_t> want = {0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0,
                                     0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1};
  Check(h.hist == want, "signed: grown by whole bins on both sides");
  Check(h.edges.front() == -2.75f && h.edges.back() == 2.75f,
        "signed: grown edges");
  Check(h.rmin == -2.5f && h.rmax == 2.5f, "signed: observed range");
  const auto p = onnxsim::QuarkPercentileRange(h, 90, false);
  Check(p.first == -2.5 && p.second == 2.5, "signed: percentile, clipped");
  const auto d = onnxsim::QuarkDistributionRange(h);
  Check(d.first == -2.75 && d.second == 2.75, "signed: distribution");
  const auto e = onnxsim::QuarkEntropyRange(h, 4);
  Check(e.first == -1.0 && e.second == 1.25, "signed: entropy window");
  CheckThrows([&] { onnxsim::QuarkPercentileRange(h, 90, true); },
              "absolute histogram", "signed: symmetric percentile rejected");
  CheckThrows([&] { onnxsim::QuarkPercentileRange(h, 101, false); },
              "percentile must be in [0, 100]", "percentile range checked");
}

void TestAbsoluteAppend() {
  onnxsim::QuarkHistogramState h;
  h.num_bins = 10;
  h.absolute = true;
  onnxsim::QuarkHistogramAdd(h, {0.5f, 0.6f, 0.7f, 1.0f}, false);
  onnxsim::QuarkHistogramAdd(h, {2.0f, 0.1f, -1.5f}, false);
  Check(h.hist.size() == 30, "absolute: bins appended on the right");
  int64_t total = 0;
  for (const int64_t v : h.hist) total += v;
  // 0.1 lies below the first batch's smallest magnitude and 2.0 above the
  // float32 arange's last edge: both dropped, as in Quark
  Check(total == 5, "absolute: out-of-range values dropped");
  Check(h.edges.front() == 0.5f &&
            static_cast<double>(h.edges.back()) == 1.9999990463256836,
        "absolute: float64 arange edges rounded to float32");
  const auto p = onnxsim::QuarkPercentileRange(h, 50);
  Check(p.first == -0.699999988079071 && p.second == 0.699999988079071,
        "absolute: percentile");
  const auto l = onnxsim::QuarkLwpSelect(h, {50, 90, 100}, "int8");
  Check(l.first == -1.4999995231628418 && l.second == 1.4999995231628418,
        "absolute: layerwise percentile");
  CheckThrows([&] { onnxsim::QuarkLwpSelect(h, {50}, "int8", "l1"); },
              "unknown lwp metric", "lwp metric checked");
}

void TestFloat16Edges() {
  onnxsim::QuarkHistogramState h;
  h.num_bins = 4;
  h.absolute = true;
  // float16 0.1, 0.3, 1.0 and 3.3
  onnxsim::QuarkHistogramAdd(h, {0.0999755859375f, 0.300048828125f, 1.0f},
                             true);
  onnxsim::QuarkHistogramAdd(h, {3.30078125f}, true);
  Check(h.edges_f16, "f16: edges stored as float16");
  Check(h.edges.size() == 16 && h.edges[1] == 0.324951171875f &&
            h.edges.back() == 3.470703125f,
        "f16: float16 edge rounding and arithmetic");
  const std::vector<int64_t> want = {2, 0, 0, 1, 0, 0, 0, 0,
                                     0, 0, 0, 0, 0, 0, 1};
  Check(h.hist == want, "f16: counts");
}

void TestNonFinite() {
  onnxsim::QuarkHistogramState h;
  h.num_bins = 8;
  h.absolute = false;
  CheckThrows(
      [&] {
        onnxsim::QuarkHistogramAdd(
            h, {1.0f, std::numeric_limits<float>::infinity()}, false);
      },
      "not finite", "inf rejected like np.histogram");
  onnxsim::QuarkHistogramState a;
  a.num_bins = 8;
  a.absolute = true;
  CheckThrows(
      [&] {
        onnxsim::QuarkHistogramAdd(
            a, {1.0f, std::numeric_limits<float>::quiet_NaN()}, false);
      },
      "not finite", "NaN in the first absolute batch rejected");
}

void TestLog() {
  // np.log(np.float32(x)) on x86-64 (numpy's AVX2 / AVX512F polynomial)
  Check(Bits(onnxsim::NumpySimdLogF32(2.0f)) == 0x3f317218u, "log(2)");
  Check(Bits(onnxsim::NumpySimdLogF32(0.3f)) == 0xbf9a1bc8u, "log(0.3)");
  Check(Bits(onnxsim::NumpySimdLogF32(1e-40f)) == 0xc2b834f2u, "log(denormal)");
  Check(Bits(onnxsim::NumpySimdLogF32(123456.7f)) == 0x413b940eu,
        "log(123456.7)");
  Check(onnxsim::NumpySimdLogF32(1.0f) == 0.0f, "log(1)");
  Check(std::isinf(onnxsim::NumpySimdLogF32(0.0f)), "log(0)");
}

void TestRegistryHistogram() {
  onnxsim::CalibrationData calib(2);
  calib[0]["data"] = FloatTensor("data", {-1.0f, -0.5f, 0.25f, 1.0f});
  calib[1]["data"] = FloatTensor("data", {2.5f, -2.5f});
  auto r = onnxsim::RunPass("quark_histogram_update", kNoModels,
                            R"({"num_bins": 8, "absolute": false})", &calib,
                            nullptr);
  const auto& info = r.info.AsObject();
  Check(!r.model.has_value(), "update: analysis only");
  Check(Ints(info.at("hist")).size() == 22, "update: two batches streamed");
  Check(info.at("edges_dtype").AsString() == "float32", "update: dtype");
  Check(info.at("threshold").AsDouble() == 2.75, "update: threshold");

  // the state round-trips through a second call
  onnxsim::CalibrationData calib2(1);
  calib2[0]["data"] = FloatTensor("data", {0.1f});
  onnx::TensorProto hist;
  hist.set_name("hist");
  hist.set_data_type(onnx::TensorProto::INT64);
  const auto hv = Ints(info.at("hist"));
  hist.add_dims(static_cast<int64_t>(hv.size()));
  hist.set_raw_data(onnxsim::EncodeLE(hv));
  std::vector<float> ev;
  for (const auto& x : info.at("edges").AsArray()) {
    ev.push_back(static_cast<float>(x.AsDouble()));
  }
  calib2[0]["hist"] = hist;
  calib2[0]["edges"] = FloatTensor("edges", ev);
  const std::string state =
      R"("absolute": false, "rmin": -2.5, "rmax": 2.5, "threshold": 2.75)";
  auto r2 =
      onnxsim::RunPass("quark_histogram_update", kNoModels,
                       "{\"num_bins\": 8, " + state + "}", &calib2, nullptr);
  int64_t total = 0;
  for (const int64_t v : Ints(r2.info.AsObject().at("hist"))) total += v;
  Check(total == 7, "update: continues from the given state");

  calib2[0].erase("data");
  auto r3 = onnxsim::RunPass(
      "quark_histogram_range", kNoModels,
      "{\"method\": \"entropy\", \"num_quantized_bins\": 4, " + state + "}",
      &calib2, nullptr);
  const auto& range = r3.info.AsObject().at("range").AsArray();
  Check(range[0].AsDouble() == -1.0 && range[1].AsDouble() == 1.25,
        "range: entropy through the registry");
  CheckThrows(
      [&] {
        onnxsim::RunPass("quark_histogram_range", kNoModels,
                         "{\"method\": \"bogus\", " + state + "}", &calib2,
                         nullptr);
      },
      "unknown histogram range method", "range: unknown method");

  onnxsim::CalibrationData many(2);
  many[0]["a"] = FloatTensor("a", {0.5f, 0.6f, 0.7f, 1.0f});
  many[0]["b"] = HalfTensor("b", {0x3c00, 0xbc00});  // 1, -1
  many[1]["a"] = FloatTensor("a", {2.0f, 0.1f, -1.5f});
  auto r4 = onnxsim::RunPass(
      "quark_histogram_ranges", kNoModels,
      R"({"num_bins": 10, "absolute": true, "percentile": 50})", &many,
      nullptr);
  const auto& ranges = r4.info.AsObject().at("ranges").AsObject();
  Check(ranges.size() == 2, "ranges: one per tensor");
  Check(ranges.at("a").AsArray()[1].AsDouble() == 0.699999988079071,
        "ranges: same as the single-tensor path");
}

void TestAmpCache() {
  const auto m = Parse(R"(
    <ir_version: 8, opset_import: ["": 17]>
    g (float[2] x) => (float[2] y) <float s = {0.5}, uint8 z = {0},
                                    int8 wq = {1, 2}, float ws = {0.1},
                                    int8 wz = {0}> {
      xf = Identity(x)
      q = QuantizeLinear(xf, s, z)
      dq = DequantizeLinear(q, s, z)
      w = DequantizeLinear(wq, ws, wz)
      y = Add(dq, w)
    }
  )");
  auto nodes = onnxsim::QuarkNamedNodes(m);
  Check(nodes.size() == 5, "named nodes: one per node");
  Check(nodes[1].name == "xf_QuantizeLinear" &&
            nodes[1].outputs[0] == "xf_QuantizeLinear_Output" &&
            nodes[1].inputs[1] == "xf_scale" &&
            nodes[1].inputs[2] == "xf_zero_point",
        "named nodes: activation pair");
  Check(nodes[2].name == "xf_DequantizeLinear" &&
            nodes[2].outputs[0] == "xf_DequantizeLinear_Output",
        "named nodes: activation DequantizeLinear");
  Check(nodes[3].name == "w_DequantizeLinear" &&
            nodes[3].inputs[0] == "w_quantized" &&
            nodes[3].outputs[0] == "w_DequantizeLinear_Output",
        "named nodes: folded constant");
  Check(nodes[4].inputs[0] == "xf_DequantizeLinear_Output" &&
            nodes[4].inputs[1] == "w_DequantizeLinear_Output",
        "named nodes: consumers follow the renames");

  const std::string key = onnxsim::QuarkAmpCacheKey(
      {{"a", "Relu", {"x"}, {"y"}}}, {"MatMul", "Add"}, "{}", {}, {});
  Check(
      key == "95e909e80edf1e118ebaef1c429259ae723da215923f6128a33723b06400e991",
      "cache key: hashlib.sha256 of the same text");
  auto r = onnxsim::RunPass(
      "quark_amp_cache_key", kNoModels,
      R"({"nodes_json": "[[\"a\", \"Relu\", [\"x\"], [\"y\"]]]",
          "target_op_types": ["MatMul", "Add"], "target_config_repr": "{}"})",
      nullptr, nullptr);
  Check(r.info.AsObject().at("key").AsString() == key,
        "cache key: through the registry");
  auto r2 =
      onnxsim::RunPass("quark_amp_named_nodes", {&m},
                       R"({"target_config_repr": "{}"})", nullptr, nullptr);
  Check(r2.info.AsObject().at("nodes").AsArray().size() == 5 &&
            r2.info.AsObject().at("key").AsString().size() == 64,
        "named nodes: through the registry, with a key");
  auto r3 =
      onnxsim::RunPass("quark_amp_named_nodes", {&m}, "", nullptr, nullptr);
  Check(r3.info.AsObject().count("key") == 0, "named nodes: no key asked");
}

}  // namespace

int main() {
  onnxsim::ListPassNames();
  if (onnxsim::FindPass("quark_histogram_update") == nullptr) {
    onnxsim::RegisterQuarkCalibPasses();
  }
  const std::function<void()> tests[] = {
      TestSignedGrowth, TestAbsoluteAppend,    TestFloat16Edges, TestNonFinite,
      TestLog,          TestRegistryHistogram, TestAmpCache,
  };
  for (const auto& t : tests) {
    try {
      t();
    } catch (const std::exception& e) {
      Check(false, std::string("unexpected exception: ") + e.what());
    }
  }
  if (g_failures) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("ported_quark_calib_test: all passed\n");
  return 0;
}
