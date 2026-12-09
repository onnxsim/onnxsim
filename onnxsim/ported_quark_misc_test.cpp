/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_quark_misc.cpp: quantize_dynamic_integer,
 * convert_fp16_scale_to_fp32 and workaround_ort_matmul_nbits_axis0_bug,
 * directly and through the pass registry. Output parity with the Python
 * originals is checked in tests/test_ported_quark_misc.py.
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_quark_misc.h"

#include <onnx/onnx_pb.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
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

std::vector<std::string> OpTypes(const onnx::ModelProto& m) {
  std::vector<std::string> ops;
  for (const auto& n : m.graph().node()) ops.push_back(n.op_type());
  return ops;
}

const onnx::TensorProto* FindInit(const onnx::ModelProto& m,
                                  const std::string& name) {
  for (const auto& t : m.graph().initializer()) {
    if (t.name() == name) return &t;
  }
  return nullptr;
}

onnx::TensorProto FloatTensor(const std::string& name,
                              const std::vector<int64_t>& dims,
                              const std::vector<float>& v) {
  onnx::TensorProto t;
  t.set_name(name);
  t.set_data_type(onnx::TensorProto::FLOAT);
  for (int64_t d : dims) t.add_dims(d);
  t.set_raw_data(std::string(reinterpret_cast<const char*>(v.data()),
                             v.size() * sizeof(float)));
  return t;
}

void EnsureRegistered() {
  onnxsim::ListPassNames();  // built-ins first
  if (onnxsim::FindPass("quantize_dynamic_integer") == nullptr) {
    onnxsim::RegisterQuarkMiscPasses();
  }
}

const char* kMatMul = R"(
  <ir_version: 9, opset_import: ["" : 17]>
  g (float[2, 4] x) => (float[2, 3] y) {
    y = MatMul(x, w)
  }
)";

std::vector<float> Weights() {
  return {-1.0f, 0.5f, 0.25f, 2.0f, -0.75f, 1.5f,
          0.0f,  1.0f, -2.0f, 0.3f, 0.6f,   -0.9f};
}

void TestDynamicUint8() {
  auto m = Parse(kMatMul);
  *m.mutable_graph()->add_initializer() = FloatTensor("w", {4, 3}, Weights());
  bool changed = false;
  const auto q =
      onnxsim::QuantizeDynamicInteger(m, "uint8", {}, std::nullopt, &changed);
  Check(changed, "uint8: changed");
  Check(OpTypes(q) == std::vector<std::string>{"DynamicQuantizeLinear",
                                               "MatMulInteger", "Cast", "Mul",
                                               "Mul"},
        "uint8: node pattern");
  Check(FindInit(q, "w") == nullptr, "uint8: float weight removed");
  const auto* wq = FindInit(q, "w_quantized");
  const auto* ws = FindInit(q, "w_scale");
  const auto* wz = FindInit(q, "w_zero_point");
  Check(wq != nullptr && ws != nullptr && wz != nullptr, "uint8: weight inits");
  if (wq == nullptr || ws == nullptr || wz == nullptr) return;
  Check(wq->data_type() == onnx::TensorProto::UINT8, "uint8: codes dtype");
  float scale;
  std::memcpy(&scale, ws->raw_data().data(), 4);
  // range [-2, 2]: scale 4 / 255, zero point round(2 / scale) (float32)
  Check(scale == 4.0f / 255.0f, "uint8: scale");
  const float zp = std::nearbyint(2.0f / scale);
  Check(static_cast<uint8_t>(wz->raw_data()[0]) == static_cast<uint8_t>(zp),
        "uint8: zero point");
  const auto w = Weights();
  for (size_t i = 0; i < w.size(); ++i) {
    const float expect =
        std::fmin(std::fmax(std::nearbyint(w[i] / scale) + zp, 0.0f), 255.0f);
    Check(
        static_cast<uint8_t>(wq->raw_data()[i]) == static_cast<uint8_t>(expect),
        "uint8: code " + std::to_string(i));
  }
  Check(q.graph().node(4).output(0) == "y", "uint8: output kept");
  Check(q.graph().node(4).input(1) == "x_scale_w_scale_mul:0",
        "uint8: scale product name");
}

void TestDynamicInt8AndOptions() {
  auto m = Parse(kMatMul);
  *m.mutable_graph()->add_initializer() = FloatTensor("w", {4, 3}, Weights());
  const auto q = onnxsim::QuantizeDynamicInteger(m, "int8");
  const auto* wq = FindInit(q, "w_quantized");
  Check(wq != nullptr && wq->data_type() == onnx::TensorProto::INT8,
        "int8: codes dtype");
  if (wq != nullptr) {
    // absmax 2 -> code of -2.0 is -127, of 2.0 is 127
    Check(static_cast<int8_t>(wq->raw_data()[3]) == 127, "int8: max code");
    Check(static_cast<int8_t>(wq->raw_data()[8]) == -127, "int8: min code");
  }
  bool changed = true;
  auto kept = onnxsim::QuantizeDynamicInteger(m, "uint8", {"y"}, std::nullopt,
                                              &changed);
  Check(!changed && OpTypes(kept) == std::vector<std::string>{"MatMul"},
        "exclude by output name");
  kept = onnxsim::QuantizeDynamicInteger(
      m, "uint8", {}, std::vector<std::string>{"Conv"}, &changed);
  Check(!changed && OpTypes(kept) == std::vector<std::string>{"MatMul"},
        "op_types restricts");
  CheckThrows([&] { onnxsim::QuantizeDynamicInteger(m, "int4"); },
              "weight_dtype", "invalid weight_dtype");
}

void TestDynamicUnfusedAndGemm() {
  auto m = Parse(kMatMul);
  m.mutable_opset_import(0)->set_version(10);
  *m.mutable_graph()->add_initializer() = FloatTensor("w", {4, 3}, Weights());
  const auto q = onnxsim::QuantizeDynamicInteger(m);
  const std::vector<std::string> head{
      "ReduceMin", "ReduceMax", "Sub",  "Div",           "Sub",
      "Div",       "Floor",     "Cast", "QuantizeLinear"};
  auto ops = OpTypes(q);
  Check(ops.size() > head.size() &&
            std::vector<std::string>(ops.begin(), ops.begin() + 9) == head,
        "opset 10: unfused activation quantization");
  const auto* range = FindInit(q, "fixed_quantization_range_uint8");
  Check(range != nullptr && range->float_data_size() == 1 &&
            range->float_data(0) == 255.0f,
        "opset 10: fixed range constant (float_data)");

  // Gemm without a bias: the product is the node's own output.
  auto g = Parse(R"(
    <ir_version: 9, opset_import: ["" : 17]>
    g (float[2, 4] x) => (float[2, 3] y) {
      y = Gemm <transB = 1> (x, w)
    }
  )");
  *g.mutable_graph()->add_initializer() = FloatTensor("w", {3, 4}, Weights());
  const auto gq = onnxsim::QuantizeDynamicInteger(g);
  Check(gq.graph().node(gq.graph().node_size() - 1).output(0) == "y",
        "bias-less Gemm still produces y");
  Check(FindInit(gq, "w_T_quantized") != nullptr,
        "transB weight named <w>_T_quantized");
}

void TestFp16() {
  auto m = Parse(R"(
    <ir_version: 9, opset_import: ["" : 21]>
    g (float16[3] x) => (float16[3] y) {
      q = QuantizeLinear(x, s, z)
      y = DequantizeLinear(q, s, z)
    }
  )");
  for (int i = 0; i < 2; ++i)
    m.mutable_graph()->mutable_node(i)->set_name(i == 0 ? "q" : "dq");
  onnx::TensorProto s;
  s.set_name("s");
  s.set_data_type(onnx::TensorProto::FLOAT16);
  const uint16_t half = 0x3800;  // 0.5
  s.set_raw_data(std::string(reinterpret_cast<const char*>(&half), 2));
  *m.mutable_graph()->add_initializer() = s;
  onnx::TensorProto z;
  z.set_name("z");
  z.set_data_type(onnx::TensorProto::UINT8);
  z.set_raw_data(std::string(1, '\0'));
  *m.mutable_graph()->add_initializer() = z;
  bool changed = false;
  const auto out = onnxsim::ConvertFp16ScaleToFp32(m, {}, {}, &changed);
  Check(changed, "fp16: changed");
  const auto* sc = FindInit(out, "s");
  Check(sc != nullptr && sc->data_type() == onnx::TensorProto::FLOAT,
        "fp16: scale is float32");
  if (sc != nullptr && sc->raw_data().size() == 4) {
    float f;
    std::memcpy(&f, sc->raw_data().data(), 4);
    Check(f == 0.5f, "fp16: scale value");
  }
  Check(OpTypes(out) == std::vector<std::string>{"Cast", "QuantizeLinear",
                                                 "DequantizeLinear", "Cast"},
        "fp16: input and output casts, Quark order");
  Check(out.graph().node(0).name() == "x_Cast_0" &&
            out.graph().node(3).name() == "y_Cast",
        "fp16: cast names");
  Check(out.graph().output(0).type().tensor_type().elem_type() ==
            onnx::TensorProto::FLOAT16,
        "fp16: interface kept");
}

void TestWorkaround() {
  auto m = Parse(R"(
    <ir_version: 10, opset_import: ["" : 21]>
    g (float[1, 4] x) => (float[1, 2] y) {
      wd = DequantizeLinear <axis = 0, block_size = 2> (w, s)
      y = MatMul(x, wd)
    }
  )");
  onnx::TensorProto w;
  w.set_name("w");
  w.set_data_type(onnx::TensorProto::INT4);
  w.add_dims(4);
  w.add_dims(2);
  // elements [[0, 1], [2, 3], [4, 5], [6, 7]], two per byte (low nibble first)
  w.set_raw_data(std::string("\x10\x32\x54\x76", 4));
  *m.mutable_graph()->add_initializer() = w;
  *m.mutable_graph()->add_initializer() =
      FloatTensor("s", {2, 2}, {0.5f, 1.0f, 2.0f, 4.0f});
  bool changed = false;
  const auto out = onnxsim::WorkaroundOrtMatMulNBitsAxis0Bug(m, &changed);
  Check(changed, "workaround: changed");
  Check(OpTypes(out) == std::vector<std::string>{"DequantizeLinear",
                                                 "DequantizeLinear",
                                                 "Transpose", "MatMul"},
        "workaround: node order");
  Check(out.graph().node(3).input(1) == "wd_axis1_transposed",
        "workaround: MatMul rewired");
  const auto* wt = FindInit(out, "w_axis1");
  Check(wt != nullptr && wt->dims_size() == 2 && wt->dims(0) == 2 &&
            wt->dims(1) == 4 &&
            wt->raw_data() == std::string("\x20\x64\x31\x75", 4),
        "workaround: codes transposed and repacked");
  const auto* st = FindInit(out, "s_axis1");
  Check(st != nullptr && st->dims(0) == 2 && st->dims(1) == 2,
        "workaround: scale transposed");
  bool again = true;
  onnxsim::WorkaroundOrtMatMulNBitsAxis0Bug(Parse(kMatMul), &again);
  Check(!again, "workaround: nothing to do");
}

void TestRegistry() {
  EnsureRegistered();
  for (const char* n :
       {"quantize_dynamic_integer", "convert_fp16_scale_to_fp32",
        "workaround_ort_matmul_nbits_axis0_bug"}) {
    Check(onnxsim::FindPass(n) != nullptr, std::string("registered ") + n);
  }
  auto m = Parse(kMatMul);
  *m.mutable_graph()->add_initializer() = FloatTensor("w", {4, 3}, Weights());
  auto r =
      onnxsim::RunPass("quantize_dynamic_integer", {m},
                       R"({"weight_dtype": "int8", "op_types": ["MatMul"]})");
  Check(r.model.has_value() && r.info.AsObject().at("changed").AsBool(),
        "registry: quantize_dynamic_integer changed");
  r = onnxsim::RunPass("quantize_dynamic_integer", {m},
                       R"({"exclude_nodes": ["y"]})");
  Check(!r.info.AsObject().at("changed").AsBool(),
        "registry: exclude_nodes option");
  CheckThrows(
      [&] {
        onnxsim::RunPass("quantize_dynamic_integer", {m},
                         R"({"weight_dtype": "int4"})");
      },
      "weight_dtype", "registry: invalid weight_dtype");
  r = onnxsim::RunPass("convert_fp16_scale_to_fp32", {m},
                       R"({"include": [], "exclude": ["nope"]})");
  Check(r.model.has_value() && !r.info.AsObject().at("changed").AsBool(),
        "registry: fp32 model unchanged by convert_fp16_scale_to_fp32");
  r = onnxsim::RunPass("workaround_ort_matmul_nbits_axis0_bug", {m});
  Check(!r.info.AsObject().at("changed").AsBool(),
        "registry: workaround unchanged");
}

}  // namespace

int main() {
  const std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"dynamic uint8", TestDynamicUint8},
      {"dynamic int8 / options", TestDynamicInt8AndOptions},
      {"dynamic unfused / gemm", TestDynamicUnfusedAndGemm},
      {"fp16", TestFp16},
      {"workaround", TestWorkaround},
      {"registry", TestRegistry},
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
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("ported_quark_misc_test: all passed\n");
  return 0;
}
