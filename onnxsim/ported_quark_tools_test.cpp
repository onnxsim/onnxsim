/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_quark_tools.cpp: the C++ ports of onnxsim/quark_tools.py's
 * model -> model functions, called directly and through the pass registry.
 * Byte parity with the Python originals is checked separately (see
 * tests/test_ported_quark_tools.py).
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_quark_tools.h"

#include <onnx/onnx_pb.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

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

const onnx::TensorProto* Init(const onnx::ModelProto& m,
                              const std::string& name) {
  for (const auto& t : m.graph().initializer()) {
    if (t.name() == name) return &t;
  }
  return nullptr;
}

std::vector<float> RawFloats(const onnx::TensorProto& t) {
  std::vector<float> v(t.raw_data().size() / 4);
  if (!v.empty()) std::memcpy(v.data(), t.raw_data().data(), v.size() * 4);
  return v;
}

bool Changed(const onnxsim::PassResult& r) {
  return r.info.AsObject().at("changed").AsBool();
}

void TestRegistered() {
  for (const char* name :
       {"remove_qdq", "convert_quant_to_float",
        "convert_shared_initializer_to_unique", "convert_dynamic_to_fixed",
        "replace_inf_weights", "convert_s8s8_to_u8s8", "convert_fp16_to_fp32",
        "convert_bf16_to_fp32", "convert_opset_version",
        "remove_initializer_from_input"
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
        ,
        "convert_fp32_to_fp16", "convert_fp32_to_bf16"
#endif
       }) {
    Check(onnxsim::FindPass(name) != nullptr,
          std::string("registered: ") + name);
  }
}

const char* kQdq = R"(
  <ir_version: 10, opset_import: ["": 21]>
  g (float[N, 4] x) => (float[N, 3] y)
    <int8[3, 4] wq = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
     float[3] ws = {0.5, 0.25, 2.0}, int8[3] wz = {1, 0, -1},
     float s = {0.1}, int8 z = {0}> {
    q = QuantizeLinear(x, s, z)
    dq = DequantizeLinear(q, s, z)
    w = DequantizeLinear <axis = 0> (wq, ws, wz)
    wt = Transpose(w)
    y = MatMul(dq, wt)
  }
)";

void TestRemoveQdq() {
  const auto model = Parse(kQdq);
  bool changed = false;
  const auto out = onnxsim::RemoveQdq(model, true, &changed);
  Check(changed, "remove_qdq changed");
  Check(OpTypes(out) == std::vector<std::string>{"Transpose", "MatMul"},
        "remove_qdq ops");
  Check(out.graph().node(1).input(0) == "x", "remove_qdq rewired to x");
  const auto* w = Init(out, "w");
  Check(w != nullptr && w->data_type() == onnx::TensorProto::FLOAT &&
            w->has_raw_data() && !w->has_doc_string(),
        "folded weight is a raw float32 initializer");
  if (w != nullptr) {
    const auto v = RawFloats(*w);
    // row 0: (q - 1) * 0.5, row 1: q * 0.25, row 2: (q + 1) * 2
    Check(v.size() == 12 && v[0] == 0.0f && v[4] == 1.25f && v[11] == 26.0f,
          "folded weight values (per-axis on axis 0)");
  }
  Check(Init(out, "wq") == nullptr && Init(out, "wz") == nullptr &&
            Init(out, "s") == nullptr,
        "quantized tensors dropped");

  const auto nofold = onnxsim::RemoveQdq(model, false);
  Check(OpTypes(nofold) ==
            std::vector<std::string>{"DequantizeLinear", "Transpose", "MatMul"},
        "remove_qdq fold_weights=false keeps the weight DQ");

  const auto r = onnxsim::RunPass("convert_quant_to_float", {model});
  Check(r.model && r.model->SerializeAsString() == out.SerializeAsString() &&
            Changed(r),
        "convert_quant_to_float == remove_qdq through the registry");

  // A DQ producing a graph output keeps its name through an Identity.
  const auto io = Parse(R"(
    <ir_version: 10, opset_import: ["": 21]>
    g (float[2] x) => (float[2] dq) <float s = {0.1}, int8 z = {0}> {
      q = QuantizeLinear(x, s, z)
      dq = DequantizeLinear(q, s, z)
    }
  )");
  const auto io_out = onnxsim::RemoveQdq(io);
  Check(OpTypes(io_out) == std::vector<std::string>{"Identity"} &&
            io_out.graph().node(0).input(0) == "x" &&
            io_out.graph().node(0).output(0) == "dq" &&
            !io_out.graph().node(0).has_name(),
        "graph-output DQ becomes Identity");

  // Nothing to do: unchanged.
  const auto plain = Parse(R"(
    <ir_version: 10, opset_import: ["": 21]>
    g (float[2] x) => (float[2] y) { y = Relu(x) }
  )");
  Check(!Changed(onnxsim::RunPass("remove_qdq", {plain})),
        "remove_qdq unchanged");
}

void TestSharedInitializer() {
  const auto model = Parse(R"(
    <ir_version: 10, opset_import: ["": 17]>
    g (float[2] x) => (float[2] y) <float[2] c = {1.0, 2.0}> {
      a = Add(x, c)
      b = Mul(a, c)
      y = Sub(b, c)
      z = Add(c, c)
    }
  )");
  bool changed = false;
  const auto out = onnxsim::ConvertSharedInitializerToUnique(model, &changed);
  Check(changed, "shared initializer changed");
  Check(out.graph().node(0).input(1) == "c" &&
            out.graph().node(1).input(1) == "c_copy1" &&
            out.graph().node(2).input(1) == "c_copy2" &&
            out.graph().node(3).input(0) == "c_copy3" &&
            out.graph().node(3).input(1) == "c_copy3",
        "shared initializer renames");
  Check(out.graph().initializer_size() == 4 &&
            out.graph().initializer(3).name() == "c_copy3",
        "copies appended in order");
}

void TestDynamicToFixed() {
  const auto model = Parse(R"(
    <ir_version: 10, opset_import: ["": 17]>
    g (float[N, 4] x) => (float[N, 4] y) { y = Relu(x) }
  )");
  const auto r = onnxsim::RunPass("convert_dynamic_to_fixed", {model},
                                  R"({"input_shapes": ["x:8,4"]})");
  const auto& in = r.model->graph().input(0).type().tensor_type().shape();
  const auto& o = r.model->graph().output(0).type().tensor_type().shape();
  Check(in.dim(0).dim_value() == 8 && !in.dim(0).has_dim_param(),
        "input dim fixed");
  Check(o.dim(0).dim_value() == 8 && o.dim(1).dim_value() == 4,
        "output shape inferred");
  CheckThrows(
      [&] {
        onnxsim::RunPass("convert_dynamic_to_fixed", {model},
                         R"({"input_shapes": ["nope:1,4"]})");
      },
      "'nope' is not a graph input", "unknown input");
  CheckThrows(
      [&] {
        onnxsim::RunPass("convert_dynamic_to_fixed", {model},
                         R"({"input_shapes": ["x:4"]})");
      },
      "has rank 2, got 1 dims", "rank mismatch");
  CheckThrows(
      [&] {
        onnxsim::RunPass("convert_dynamic_to_fixed", {model},
                         R"({"input_shapes": ["x:a,4"]})");
      },
      "bad dimension", "bad dim");
  CheckThrows([&] { onnxsim::RunPass("convert_dynamic_to_fixed", {model}); },
              "input_shapes", "input_shapes is required");
}

void TestReplaceInf() {
  auto model = Parse(R"(
    <ir_version: 10, opset_import: ["": 17]>
    g (float[3] x) => (float[3] y) { y = Add(x, w) }
  )");
  auto* w = model.mutable_graph()->add_initializer();
  w->set_name("w");
  w->add_dims(3);
  w->set_data_type(onnx::TensorProto::FLOAT);
  w->add_float_data(INFINITY);
  w->add_float_data(-INFINITY);
  w->add_float_data(NAN);
  const auto r = onnxsim::RunPass("replace_inf_weights", {model},
                                  R"({"max_value": 1e30})");
  const auto v = RawFloats(*Init(*r.model, "w"));
  Check(Changed(r) && v.size() == 3 && v[0] == 1e30f && v[1] == -1e30f &&
            std::isnan(v[2]),
        "inf clamped, NaN kept");
  Check(!Changed(onnxsim::RunPass("replace_inf_weights", {*r.model})),
        "replace_inf_weights unchanged when finite");
}

void TestS8S8() {
  const auto model = Parse(R"(
    <ir_version: 10, opset_import: ["": 21]>
    g (float[2] x, float[2] x2) => (float[2] y, int8[2] q2)
      <float s = {0.1}, int8 z = {-3}> {
      q = QuantizeLinear(x, s, z)
      y = DequantizeLinear(q, s, z)
      q2 = QuantizeLinear(x2, s, z)
    }
  )");
  bool changed = false;
  const auto out = onnxsim::ConvertS8S8ToU8S8(model, &changed);
  Check(changed, "s8s8 changed");
  Check(out.graph().node(0).input(2) == "z_u8" &&
            out.graph().node(1).input(2) == "z_u8" &&
            out.graph().node(2).input(2) == "z",
        "shared zero point copied");
  const auto* zu = Init(out, "z_u8");
  Check(zu != nullptr && zu->data_type() == onnx::TensorProto::UINT8 &&
            zu->raw_data() == std::string(1, static_cast<char>(125)),
        "zero point shifted by 128");
  Check(Init(out, "z")->data_type() == onnx::TensorProto::INT8,
        "original int8 zero point kept");
}

void TestHalfToFp32() {
  auto model = Parse(R"(
    <ir_version: 10, opset_import: ["": 17]>
    g (float[3] x) => (float[3] y) {
      a = Cast <to = 10> (x)
      b = Add(a, w)
      y = Cast <to = 1> (b)
    }
  )");
  auto* w = model.mutable_graph()->add_initializer();
  w->set_name("w");
  w->add_dims(3);
  w->set_data_type(onnx::TensorProto::FLOAT16);
  for (int bits : {0x3c00, 0x7c00, 0x0001}) w->add_int32_data(bits);  // 1, inf
  const auto r = onnxsim::RunPass("convert_fp16_to_fp32", {model});
  Check(Changed(r), "fp16->fp32 changed");
  Check(OpTypes(*r.model) == std::vector<std::string>{"Add"} &&
            r.model->graph().node(0).input(0) == "x" &&
            r.model->graph().node(0).output(0) == "y",
        "no-op casts removed, producer renamed to graph output");
  const auto v = RawFloats(*Init(*r.model, "w"));
  Check(v.size() == 3 && v[0] == 1.0f && std::isinf(v[1]) &&
            v[2] == std::ldexp(1.0f, -24),
        "fp16 weights widened exactly");

  auto bf = Parse(R"(
    <ir_version: 10, opset_import: ["": 17]>
    g (bfloat16[2] x) => (bfloat16[2] y) { y = Relu(x) }
  )");
  const auto bout = onnxsim::ConvertBf16ToFp32(bf);
  Check(bout.graph().input(0).type().tensor_type().elem_type() ==
                onnx::TensorProto::FLOAT &&
            bout.graph().output(0).type().tensor_type().elem_type() ==
                onnx::TensorProto::FLOAT,
        "bf16 io types widened");
}

void TestOpsetAndInputs() {
  const auto model = Parse(R"(
    <ir_version: 8, opset_import: ["": 17]>
    g (float[2] x, float[2] c) => (float[2] y) <float[2] c = {1.0, 2.0}> {
      y = Add(x, c)
    }
  )");
  const auto r =
      onnxsim::RunPass("convert_opset_version", {model}, R"({"target": 21})");
  Check(r.model->opset_import(0).version() == 21 && Changed(r),
        "opset converted");
  CheckThrows(
      [&] {
        onnxsim::RunPass("convert_opset_version", {model},
                         R"({"target": 1000})");
      },
      "cannot convert to opset 1000", "bad target");

  const auto ri = onnxsim::RunPass("remove_initializer_from_input", {model});
  Check(Changed(ri) && ri.model->graph().input_size() == 1 &&
            ri.model->graph().input(0).name() == "x",
        "initializer input removed");
  auto old = model;
  old.set_ir_version(3);
  old.mutable_opset_import(0)->set_version(5);
  const auto ro = onnxsim::RunPass("remove_initializer_from_input", {old});
  Check(!Changed(ro) && ro.model->graph().input_size() == 2,
        "ancient opset left alone");
  old.mutable_opset_import(0)->set_version(9);
  const auto rb = onnxsim::RunPass("remove_initializer_from_input", {old});
  Check(rb.model->ir_version() == 4 && rb.model->graph().input_size() == 1,
        "IR bumped to 4");
}

#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
void TestFp32ToHalf() {
  const auto model = Parse(R"(
    <ir_version: 10, opset_import: ["": 17]>
    g (float[2] x) => (float[2] y) <float[2] c = {1.0, 2.0}> {
      y = Add(x, c)
    }
  )");
  const auto r = onnxsim::RunPass("convert_fp32_to_fp16", {model});
  bool has_fp16 = false;
  for (const auto& t : r.model->graph().initializer()) {
    has_fp16 = has_fp16 || t.data_type() == onnx::TensorProto::FLOAT16;
  }
  Check(Changed(r) && has_fp16, "fp32 -> fp16");
  const auto back = onnxsim::ConvertFp16ToFp32(*r.model);
  Check(OpTypes(back) == std::vector<std::string>{"Add"},
        "fp16 round trip restores the structure");
  const auto rb = onnxsim::RunPass("convert_fp32_to_bf16", {model},
                                   R"({"keep_io_types": false})");
  Check(rb.model->graph().input(0).type().tensor_type().elem_type() ==
            onnx::TensorProto::BFLOAT16,
        "fp32 -> bf16 without keep_io_types");
}
#endif

}  // namespace

int main() {
  onnxsim::ListPassNames();  // registers the built-in passes first
  if (onnxsim::FindPass("convert_s8s8_to_u8s8") == nullptr) {
    onnxsim::RegisterQuarkToolsPasses();
  }
  const std::vector<std::pair<const char*, void (*)()>> tests = {
      {"registered", TestRegistered},
      {"remove_qdq", TestRemoveQdq},
      {"shared_initializer", TestSharedInitializer},
      {"dynamic_to_fixed", TestDynamicToFixed},
      {"replace_inf", TestReplaceInf},
      {"s8s8", TestS8S8},
      {"half_to_fp32", TestHalfToFp32},
      {"opset_and_inputs", TestOpsetAndInputs},
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
      {"fp32_to_half", TestFp32ToHalf},
#endif
  };
  for (const auto& [name, fn] : tests) {
    try {
      fn();
    } catch (const std::exception& e) {
      Check(false, std::string(name) + " threw: " + e.what());
    }
  }
  if (g_failures != 0) {
    std::fprintf(stderr, "ported_quark_tools_test: %d failure(s)\n",
                 g_failures);
    return 1;
  }
  std::printf("ported_quark_tools_test: all passed\n");
  return 0;
}
