/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_quark_compat.cpp (the graph logic and config resolution
 * of onnxsim/quark_compat.py), directly and through the pass registry.
 * Output parity with the Python originals is checked in
 * tests/test_ported_quark_compat.py.
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_quark_compat.h"

#include <onnx/onnx_pb.h>

#include <cstdint>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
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

using Strings = std::vector<std::string>;

void EnsureRegistered() {
  onnxsim::ListPassNames();  // built-ins first
  if (onnxsim::FindPass("quark_register_domains") == nullptr) {
    onnxsim::RegisterQuarkCompatPasses();
  }
}

const char* kNet = R"(
  <ir_version: 9, opset_import: ["" : 17]>
  g (float[2, 4] x, int64[2] s) => (float[2, 4] y, int64[1] k) {
    c = Constant <value = float[4, 4] {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1}> ()
    ["/blk.0/mm"] m1 = MatMul(x, w)
    ["/blk.1/mm"] m2 = MatMul(m1, c)
    ["relu"] r = Relu(m2)
    m3 = MatMul (r, r)
    ["add"] y = Add(m3, w0)
    ["shape"] k = Shape(s)
  }
)";

onnx::ModelProto Net() {
  auto m = Parse(kNet);
  for (const char* name : {"w", "w0"}) {
    auto* t = m.mutable_graph()->add_initializer();
    t->set_name(name);
    t->set_data_type(onnx::TensorProto::FLOAT);
    if (std::string(name) == "w") {
      t->add_dims(4);
    }
    t->add_dims(4);
    const std::vector<float> v(std::string(name) == "w" ? 16 : 4, 1.0f);
    t->set_raw_data(onnxsim::EncodeLE(v));
  }
  return m;
}

void TestRegisterDomains() {
  auto m = Parse(R"(
    <ir_version: 9, opset_import: ["com.amd.quark" : 0, "" : 13]>
    g (float[1] x) => (float[1] y) { y = Relu(x) }
  )");
  bool changed = false;
  auto out = onnxsim::RegisterQuarkDomains(m, &changed);
  Check(changed, "domains: changed");
  Check(out.opset_import_size() == 3, "domains: count");
  Check(out.opset_import(0).domain() == "com.amd.quark" &&
            out.opset_import(0).version() == 1,
        "domains: existing keeps its place, version raised to 1");
  Check(out.opset_import(2).domain() == "com.microsoft" &&
            out.opset_import(2).version() == 1,
        "domains: missing appended");
  auto again = onnxsim::RegisterQuarkDomains(out, &changed);
  Check(!changed, "domains: idempotent");
}

void TestQdqToMsDomain() {
  auto m = Parse(R"(
    <ir_version: 9, opset_import: ["" : 17]>
    g (float[4] x) => (float[4] y, int32[4] q32) {
      ["q8"] q = QuantizeLinear(x, s, z8)
      ["d8"] d = DequantizeLinear(q, s, z8)
      ["q32"] q32 = QuantizeLinear(d, s, z32)
      ["d32"] e = DequantizeLinear(q32, s, z32)
      ["d32nz"] y = DequantizeLinear(q32, s, z32nz)
      ["nozp"] f = DequantizeLinear(q, s)
      ["fzp"] h = com.x.DequantizeLinear(q, s, z8)
    }
  )");
  auto* g = m.mutable_graph();
  auto add = [&](const char* name, int dt, const std::string& raw) {
    auto* t = g->add_initializer();
    t->set_name(name);
    t->set_data_type(dt);
    t->set_raw_data(raw);
  };
  add("s", onnx::TensorProto::FLOAT, onnxsim::EncodeLE(std::vector<float>{1}));
  add("z8", onnx::TensorProto::INT8, std::string(1, '\0'));
  add("z32", onnx::TensorProto::INT32,
      onnxsim::EncodeLE(std::vector<int32_t>{0}));
  auto* nz = g->add_initializer();  // typed int32_data, non-zero
  nz->set_name("z32nz");
  nz->set_data_type(onnx::TensorProto::INT32);
  nz->add_int32_data(3);
  bool changed = false;
  auto out = onnxsim::QdqToMsDomain(m, &changed);
  Check(changed, "ms domain: changed");
  const Strings expect = {
      "com.microsoft", "com.microsoft", "", "com.microsoft", "", "", "com.x"};
  for (int i = 0; i < out.graph().node_size(); ++i) {
    Check(out.graph().node(i).domain() == expect[i],
          "ms domain: node " + out.graph().node(i).name());
  }
}

void TestMatchNodes() {
  const auto m = Net();
  Check(onnxsim::MatchQuarkNodes(m, {"^/blk.*", "plain"}) ==
            Strings({"/blk.0/mm", "/blk.1/mm", "plain"}),
        "match: regex then plain name");
  CheckThrows([&] { onnxsim::MatchQuarkNodes(m, {"^relu"}); },
              "invalid pattern '^relu'", "match: no .*");
  CheckThrows([&] { onnxsim::MatchQuarkNodes(m, {"^zz.*"}); },
              "pattern '^zz.*' matches no node", "match: no hit");
  // Escaped punctuation is matched literally on every standard library
  // (llvm-mingw's libc++ rejects a raw `\.` identity escape).
  Check(onnxsim::MatchQuarkNodes(m, {"^.*\\.1\\/.*"}) == Strings({"/blk.1/mm"}),
        "match: escaped . and /");
  Check(
      onnxsim::MatchQuarkNodes(m, {"^/blk[\\.]0.*"}) == Strings({"/blk.0/mm"}),
      "match: escape inside a class");
  CheckThrows([&] { onnxsim::MatchQuarkNodes(m, {"^/blk\\.\\(.*"}); },
              "matches no node", "match: escaped ( is literal");
  Check(onnxsim::MatchQuarkNodes(m, {"^/blk\\.\\d.*"}) ==
            Strings({"/blk.0/mm", "/blk.1/mm"}),
        "match: class escapes pass through");
}

void TestQuantizable() {
  const auto m = Net();
  Check(onnxsim::QuarkQuantizable(m, std::nullopt, {}), "quantizable: any");
  Check(!onnxsim::QuarkQuantizable(m, Strings{"Shape"}, {}),
        "quantizable: Shape reads / writes int64 only");
  Check(onnxsim::QuarkQuantizable(m, Strings{"Relu"}, {}), "quantizable: Relu");
  Check(!onnxsim::QuarkQuantizable(m, Strings{"Relu"}, {"relu"}),
        "quantizable: excluded by name");
  Check(!onnxsim::QuarkQuantizable(m, Strings{"Relu"}, {"r"}),
        "quantizable: excluded by output");
  Check(onnxsim::QuarkQuantizable(m, Strings{}, {"relu"}),
        "quantizable: empty list means any");
}

void TestBatchNormScopes() {
  auto m = Parse(R"(
    <ir_version: 9, opset_import: ["" : 17]>
    g (float[1, 2, 2, 2] x) => (float[1, 2, 2, 2] z) {
      ["bn0"] y = BatchNormalization(x, s, b, mu, v)
      ["bn1"] z = BatchNormalization(y, s, b, mu, v)
    }
  )");
  Check(onnxsim::QuantizedBatchNorms(m, std::nullopt, {}).empty(),
        "bn: no list");
  Check(onnxsim::QuantizedBatchNorms(m, Strings{"Conv"}, {}).empty(),
        "bn: not listed");
  Check(onnxsim::QuantizedBatchNorms(m, Strings{"BatchNormalization"}, {"z"}) ==
            Strings({"bn0"}),
        "bn: excluded by output");
  Check(*onnxsim::WithoutBatchNorm(m, std::nullopt) == Strings{},
        "without bn: model op types");
  Check(*onnxsim::WithoutBatchNorm(m, Strings{"Relu", "BatchNormalization"}) ==
            Strings({"Relu"}),
        "without bn: removed");
  const auto net = Net();
  Check(!onnxsim::WithoutBatchNorm(net, std::nullopt).has_value(),
        "without bn: none stays none");
}

void TestTransformerScopeAndMatMulAdd() {
  const auto m = Net();
  Check(onnxsim::TransformerScopeSkips(m, false) == Strings({"m3"}),
        "scope: Constant B is constant");
  Check(onnxsim::TransformerScopeSkips(m, true) == Strings({"/blk.1/mm", "m3"}),
        "scope: kept Constant is an activation");
  Check(onnxsim::TransformerScopeSkips(m, false, false).empty(),
        "scope: MatMulConstBOnly off");
  Check(onnxsim::MatMulAddConsumers(m, {"/blk.0/mm_Q4", "relu_Q4"}).empty(),
        "matmul add: consumer is a MatMul");
  auto unnamed = m;
  unnamed.mutable_graph()->mutable_node(4)->set_name("mm");
  Check(onnxsim::MatMulAddConsumers(unnamed, {"mm_Q4"}) == Strings({"mm"}),
        "matmul add: only consumer is an Add");
}

void TestLayerOverrides() {
  const auto m = Net();
  onnxsim::LayerOverrideRule by_type;
  by_type.op_types = {"MatMul"};
  by_type.input = std::make_pair(std::string("int16"), true);
  onnxsim::LayerOverrideRule excl;
  excl.op_types = {"Relu", "Shape"};
  excl.exclude = true;
  onnxsim::LayerOverrideRule named;
  named.by_type = false;
  named.patterns = {"^/blk.1.*"};
  named.input = std::make_pair(std::string("uint8"), false);
  named.output = std::make_pair(std::string("uint16"), false);
  const auto r = onnxsim::ResolveLayerOverrides(m, {by_type, excl, named});
  // /blk.0/mm: x (w is constant); /blk.1/mm: m1, c (c is no initializer);
  // m3: r, r; the named rule then rewrites m1 / c and adds m2
  using T = std::tuple<std::string, std::string, bool>;
  const std::vector<T> expect = {T{"x", "int16", true}, T{"m1", "uint8", false},
                                 T{"c", "uint8", false}, T{"r", "int16", true},
                                 T{"m2", "uint16", false}};
  Check(r.tensors == expect, "overrides: tensors");
  Check(r.excluded == Strings({"relu", "shape"}), "overrides: excluded");
  Check(r.events.AsArray().size() == 4, "overrides: 4 applications");

  onnxsim::LayerOverrideRule missing;
  missing.by_type = false;
  missing.patterns = {"nope"};
  const auto r2 = onnxsim::ResolveLayerOverrides(m, {missing, by_type});
  Check(r2.events.AsArray().size() == 1 &&
            r2.events.AsArray()[0].AsArray()[0].AsString() == "missing",
        "overrides: a missing node stops");
}

void TestConfigResolution() {
  auto rules = onnxsim::QuarkActivationRules(
      {{"RemoveQDQConvClip", false}, {"AlignConcat", true}, {"FoldRelu", true}},
      {"PRelu"}, false, true, false);
  const auto& o = rules.AsObject();
  Check(o.at("remove_qdq_after").Dump() == R"(["Relu","LeakyRelu","PRelu"])",
        "rules: remove after");
  Check(o.at("align_ops").Dump() == R"(["Concat"])", "rules: align");
  Check(o.at("fold_activation").AsBool(), "rules: FoldRelu folds (extended)");
  Check(o.at("shared_ops").Dump() == "[]", "rules: extended shares nothing");
  auto plain = onnxsim::QuarkActivationRules({}, {}, true, false, false);
  Check(plain.AsObject().at("shared_ops").Dump() == R"(["AveragePool"])",
        "rules: plain quantizer shares AveragePool");
  Check(!plain.AsObject().at("quantize_prelu_slope").AsBool(),
        "rules: no PRelu slope");

  auto attrs = onnxsim::QuarkBlockAttrOverrides("mx9", "mx9", std::nullopt,
                                                std::nullopt);
  Check(attrs.AsObject().at("BFPQuantizeDequantize").Dump() ==
            R"([["bfp_method","to_bfp_prime"],["axis",1],["bit_width",16],)"
            R"(["block_size",16],["rounding_mode",2],["sub_block_size",2],)"
            R"(["sub_block_shift_bits",1],["convert_to_bfloat_before_bfp",0]])",
        "attrs: same-format MX9 pair");
  auto custom = onnxsim::QuarkBlockAttrOverrides(
      "bfloat16", "mxint8", std::nullopt,
      std::vector<std::pair<std::string, onnxsim::json::Value>>{
          {"zeta", onnxsim::json::Value::NumberText("1.0")},
          {"axis", onnxsim::json::Value::Int(0)}});
  Check(custom.AsObject().at("MXQuantizeDequantize").Dump() ==
            R"([["element_dtype","int8"],["axis",0],["block_size",32],)"
            R"(["rounding_mode",0],["zeta",1.0]])",
        "attrs: MXAttributes update keeps dict order and number text");
}

void TestRegistry() {
  EnsureRegistered();
  const auto m = Net();
  auto r =
      onnxsim::RunPass("quark_match_nodes", {m}, R"({"patterns":["^/.*"]})");
  Check(!r.model.has_value(), "registry: analysis returns no model");
  Check(r.info.AsObject().at("names").AsArray().size() == 2,
        "registry: match names");
  r = onnxsim::RunPass("quark_register_domains", {m});
  Check(r.model.has_value() && r.model->opset_import_size() == 3,
        "registry: register domains");
  r = onnxsim::RunPass("quark_activation_rules",
                       std::vector<onnx::ModelProto>{},
                       R"({"symmetric":false,"RemoveQDQConvGelu":true})");
  Check(r.info.AsObject().at("remove_qdq_after").AsArray().size() == 5,
        "registry: zero-model activation rules");
  r = onnxsim::RunPass("quark_block_attr_overrides",
                       std::vector<onnx::ModelProto>{},
                       R"({"act_dtype":"bfp16","wt_dtype":"bfp16",)"
                       R"("bfp_attributes_json":"[[\"rounding_mode\",2]]"})");
  Check(r.info.AsObject()
                .at("BFPQuantizeDequantize")
                .AsArray()[4]
                .AsArray()[1]
                .Dump() == "2",
        "registry: block attributes");
  r = onnxsim::RunPass(
      "quark_layer_overrides", {m},
      R"({"rules_json":"[{\"op_types\":[\"Relu\"],\"output\":[\"int8\",true]}]"})");
  Check(r.info.AsObject().at("tensors").Dump() == R"([["r","int8",true]])",
        "registry: layer overrides");
  CheckThrows(
      [&] {
        onnxsim::RunPass("quark_match_nodes", {m}, R"({"patterns":["^q"]})");
      },
      "invalid pattern", "registry: pattern error");
}

}  // namespace

int main() {
  const std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"register domains", TestRegisterDomains},
      {"qdq to ms domain", TestQdqToMsDomain},
      {"match nodes", TestMatchNodes},
      {"quantizable", TestQuantizable},
      {"batch norm scopes", TestBatchNormScopes},
      {"transformer scope / matmul add", TestTransformerScopeAndMatMulAdd},
      {"layer overrides", TestLayerOverrides},
      {"config resolution", TestConfigResolution},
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
  std::printf("ported_quark_compat_test: all passed\n");
  return 0;
}
