/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises pass_registry.{h,cpp}, json_lite.{h,cpp} and ported_passes.cpp:
 * the JSON reader, option validation and defaulting, the catalogue, and the
 * C++ ports of the formerly Python-only graph transforms. Numeric parity of
 * the ports against their Python originals is checked separately, in
 * tests/test_ported_passes.py.
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "pass_registry.h"

#include <onnx/onnx_pb.h>

#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "json_lite.h"
#include "onnx/checker.h"
#include "onnx/defs/parser.h"
#include "onnxsim.h"
#include "ported_passes.h"
#include "raw_data_le.h"

namespace {

int g_failures = 0;

void Check(bool condition, const std::string& what) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failures;
  }
}

// Runs `fn`, expecting a std::exception whose message contains `needle`.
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

void TestJson() {
  using onnxsim::json::Parse;
  const auto v =
      Parse(R"({"a": [1, -2, 3.5e2, true, null], "s": "xé\n😀",)"
            R"( "big": 18446744073709551615, "neg": -9223372036854775808})");
  Check(v.AsObject().at("a").AsArray().size() == 5, "json array length");
  Check(v.AsObject().at("a").AsArray()[1].AsInt() == -2, "json int");
  Check(v.AsObject().at("a").AsArray()[2].AsDouble() == 350.0, "json double");
  Check(v.AsObject().at("a").AsArray()[2].AsInt() == 350,
        "integral float as int");
  Check(v.AsObject().at("s").AsString() == "x\xc3\xa9\n\xf0\x9f\x98\x80",
        "json string escapes and surrogate pair");
  Check(v.AsObject().at("big").AsUInt() == 18446744073709551615ULL,
        "uint64 max round-trips exactly");
  Check(v.AsObject().at("neg").AsInt() == INT64_MIN,
        "int64 min round-trips exactly");
  Check(Parse(v.Dump()).Dump() == v.Dump(), "dump/parse round trip");
  CheckThrows([] { Parse("{\"a\": 1,}"); }, "invalid JSON", "trailing comma");
  CheckThrows([] { Parse("[1] x"); }, "trailing", "trailing garbage");
  CheckThrows([] { Parse("{\"a\":1,\"a\":2}"); }, "duplicate", "duplicate key");
  CheckThrows([] { Parse("1.5").AsInt("n"); }, "integer", "fractional int");
  CheckThrows([] { Parse("-1").AsUInt("n"); }, "non-negative", "negative uint");
}

void TestCatalogue() {
  const auto names = onnxsim::ListPassNames();
  auto has = [&](const std::string& n) {
    for (const auto& x : names) {
      if (x == n) return true;
    }
    return false;
  };
  Check(names.size() >= 10, "registry has passes");
  for (const char* n : {"quantize_dynamic", "quantize_static", "quantize_fp16",
                        "decompose_bitwise_xor", "decompose_einsum",
                        "fuse_dequantize_matmul_nbits",
                        "equalize_linear_layers", "inject_lora"}) {
    Check(has(n), std::string("registry lists ") + n);
  }
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  for (const char* n : {"apply_gptq", "apply_awq", "prune_magnitude",
                        "apply_embedding_vocab_pruning"}) {
    Check(has(n), std::string("registry lists non-core ") + n);
  }
#endif
  const auto cat = onnxsim::json::Parse(onnxsim::DescribePassesJson());
  Check(cat.AsArray().size() == names.size(), "catalogue covers every pass");
  bool saw_eq = false;
  for (const auto& p : cat.AsArray()) {
    const auto& o = p.AsObject();
    Check(!o.at("description").AsString().empty(),
          "description for " + o.at("name").AsString());
    if (o.at("name").AsString() == "equalize_linear_layers") {
      saw_eq = true;
      const auto& opts = o.at("options").AsArray();
      Check(opts.size() == 3, "equalize_linear_layers has 3 options");
      Check(opts[0].AsObject().at("name").AsString() == "steps" &&
                opts[0].AsObject().at("default").AsInt() == 1,
            "steps default 1");
    }
  }
  Check(saw_eq, "catalogue includes equalize_linear_layers");
}

const char* kGemmModel = R"(
  <ir_version: 8, opset_import: ["" : 17]>
  g (float[2, 4] x) => (float[2, 3] y) {
    y = MatMul(x, w)
  }
)";

onnx::ModelProto GemmModel() {
  auto m = Parse(kGemmModel);
  auto* w = m.mutable_graph()->add_initializer();
  w->set_name("w");
  w->set_data_type(onnx::TensorProto::FLOAT);
  w->add_dims(4);
  w->add_dims(3);
  for (int i = 0; i < 12; ++i) w->add_float_data(0.25f * (i - 6));
  return m;
}

void TestOptionValidation() {
  const auto m = GemmModel();
  CheckThrows([&] { onnxsim::RunPass("no_such_pass", {m}); }, "unknown pass",
              "unknown pass name");
  CheckThrows([&] { onnxsim::RunPass("quantize_dynamic", {m, m}); },
              "takes 1 model", "wrong model count");
  CheckThrows(
      [&] { onnxsim::RunPass("quantize_dynamic", {m}, R"({"bogus": 1})"); },
      "has no option 'bogus'", "unknown option");
  CheckThrows(
      [&] {
        onnxsim::RunPass("equalize_linear_layers", {m}, R"({"steps": "x"})");
      },
      "equalize_linear_layers.steps", "option type mismatch");
  CheckThrows([&] { onnxsim::RunPass("quantize_static", {m}); },
              "missing required option 'activation_ranges'",
              "missing required option");
  CheckThrows([&] { onnxsim::RunPass("quantize_dynamic", {m}, "[1]"); },
              "pass options", "options must be an object");
#ifdef ONNXSIM_HAS_NON_CORE_FEATURES
  CheckThrows([&] { onnxsim::RunPass("apply_smoothquant", {m}); },
              "needs calibration", "calibration required");
#endif
}

void TestCorePassThroughRegistry() {
  const auto m = GemmModel();
  const auto direct = QuantizeDynamic(m);
  const auto via = onnxsim::RunPass("quantize_dynamic", {m});
  Check(via.model.has_value(), "quantize_dynamic returns a model");
  Check(via.model->SerializeAsString() == direct.SerializeAsString(),
        "registry result equals the direct C++ call");

  const auto ranges = onnxsim::RunPass(
      "quantize_static", {m},
      R"({"activation_ranges": {"x": [-1, 1], "y": [-2, 2]}})");
  Check(ranges.model.has_value(), "quantize_static via range_map option");

  const auto listed = onnxsim::RunPass("list_quantizable_activations", {m});
  Check(!listed.model.has_value(), "analysis pass returns no model");
  Check(listed.info.AsObject().count("names") == 1,
        "analysis pass reports names");
}

void TestDecomposeBitwiseXor() {
  const auto m = Parse(R"(
    <ir_version: 8, opset_import: ["" : 18]>
    g (int32[4] a, int32[4] b) => (int32[4] z) {
      t = BitwiseXor(a, b)
      z = BitwiseXor(t, b)
    }
  )");
  const auto r = onnxsim::RunPass("decompose_bitwise_xor", {m});
  Check(r.info.AsObject().at("changed").AsBool(), "xor: changed");
  const std::vector<std::string> want = {"BitwiseOr", "BitwiseAnd", "Sub",
                                         "BitwiseOr", "BitwiseAnd", "Sub"};
  Check(OpTypes(*r.model) == want,
        "xor chain fully rewritten (intermediate type propagated)");
  // Typed from a graph input: both of the first rewrite's intermediates and
  // the second's BitwiseAnd (its operand `b` is an input; `t` is not).
  Check(r.model->graph().value_info_size() == 3,
        "value info for intermediates derived from declared values");
  try {
    onnx::checker::check_model(*r.model);
  } catch (const std::exception& e) {
    Check(false, std::string("xor result passes the checker: ") + e.what());
  }

  const auto f = Parse(R"(
    <ir_version: 8, opset_import: ["" : 18]>
    g (float[4] a, float[4] b) => (float[4] z) { z = BitwiseXor(a, b) }
  )");
  bool changed = true;
  onnxsim::DecomposeBitwiseXor(f, &changed);
  Check(!changed, "float xor left alone");
}

void TestDecomposeEinsum() {
  auto check = [](const std::string& eq, const std::string& a,
                  const std::string& b, const std::string& y,
                  const std::vector<std::string>& want_ops) {
    const auto m = Parse(
        "<ir_version: 8, opset_import: [\"\" : 17]>\n"
        "g (float" +
        a + " a, float" + b + " b) => (float" + y +
        " y) {\n"
        "  y = Einsum<equation = \"" +
        eq + "\">(a, b)\n}");
    bool changed = false;
    const auto out = onnxsim::DecomposeEinsum(m, &changed);
    Check(OpTypes(out) == want_ops, "einsum " + eq + " op sequence");
    Check(changed == (want_ops != std::vector<std::string>{"Einsum"}),
          "einsum " + eq + " changed flag");
  };
  check("ij,jk->ik", "[2,3]", "[3,4]", "[2,4]", {"MatMul"});
  check("bij,bjk->bik", "[5,2,3]", "[5,3,4]", "[5,2,4]", {"MatMul"});
  check("ji,jk->ik", "[3,2]", "[3,4]", "[2,4]", {"Transpose", "MatMul"});
  check("ij,jk->ki", "[2,3]", "[3,4]", "[4,2]", {"MatMul", "Transpose"});
  check("ii->i", "[3,3]", "[3,3]", "[3]", {"Einsum"});
  check("i,i->", "[3]", "[3]", "[]", {"Einsum"});
}

void TestEqualizeLinearLayers() {
  auto m = Parse(R"(
    <ir_version: 8, opset_import: ["" : 17]>
    g (float[1, 2] x) => (float[1, 2] y) {
      h = MatMul(x, w1)
      r = Relu(h)
      y = MatMul(r, w2)
    }
  )");
  auto add = [&](const std::string& name, std::vector<float> v) {
    auto* t = m.mutable_graph()->add_initializer();
    t->set_name(name);
    t->set_data_type(onnx::TensorProto::FLOAT);
    t->add_dims(2);
    t->add_dims(2);
    for (float f : v) t->add_float_data(f);
  };
  add("w1", {4.0f, 0.5f, 2.0f, 0.25f});  // columns = channels: ranges 4, 0.5
  add("w2", {1.0f, 1.0f, 2.0f, 2.0f});   // rows = channels: ranges 1, 2
  bool changed = false;
  const auto out = onnxsim::EqualizeLinearLayers(m, 1, 1e-7, 0.5, &changed);
  Check(changed, "cle changed");
  auto get = [&](const std::string& name) {
    for (const auto& t : out.graph().initializer()) {
      if (t.name() != name) continue;
      // raw_data is little-endian on every host (see raw_data_le.h).
      return onnxsim::DecodeLE<float>(t.raw_data());
    }
    return std::vector<float>{};
  };
  // Two sweeps of channel 0 (Quark's visiting order repeats the first pair):
  // s = sqrt(4/1) = 2 then 1; channel 1: s = sqrt(0.5/2) = 0.5 then 1.
  const auto w1 = get("w1"), w2 = get("w2");
  Check(w1.size() == 4 && std::abs(w1[0] - 2.0f) < 1e-6f &&
            std::abs(w1[1] - 1.0f) < 1e-6f,
        "cle rescaled w1");
  Check(w2.size() == 4 && std::abs(w2[0] - 2.0f) < 1e-6f &&
            std::abs(w2[2] - 1.0f) < 1e-6f,
        "cle rescaled w2");
}

}  // namespace

int main() {
  InitEnv();
  const std::vector<std::pair<const char*, void (*)()>> tests = {
      {"json", TestJson},
      {"catalogue", TestCatalogue},
      {"option validation", TestOptionValidation},
      {"core pass through registry", TestCorePassThroughRegistry},
      {"decompose_bitwise_xor", TestDecomposeBitwiseXor},
      {"decompose_einsum", TestDecomposeEinsum},
      {"equalize_linear_layers", TestEqualizeLinearLayers},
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
  std::printf("pass_registry_test: all passed\n");
  return 0;
}
