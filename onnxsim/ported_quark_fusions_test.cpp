/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_quark_fusions.{h,cpp}: the four fusions of
 * onnxsim/quark_fusions.py (LayerNorm, Gelu, InstanceNorm, L2Norm), their
 * negative cases, the style option, apply_fusions' opset gates and the
 * registry entries. Byte parity against the Python original is checked by
 * tests/test_ported_quark_fusions.py.
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_quark_fusions.h"

#include <onnx/onnx_pb.h>

#include <algorithm>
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

onnx::ModelProto Parse(const std::string& text) {
  onnx::ModelProto m;
  const auto status = onnx::OnnxParser::Parse(m, text.c_str());
  if (!status.IsOK()) {
    throw std::runtime_error("parse failed: " + status.ErrorMessage());
  }
  return m;
}

void AddInit(onnx::ModelProto* m, const std::string& name,
             const std::vector<int64_t>& dims,
             const std::vector<float>& values) {
  auto* t = m->mutable_graph()->add_initializer();
  t->set_name(name);
  t->set_data_type(onnx::TensorProto::FLOAT);
  for (int64_t d : dims) t->add_dims(d);
  std::string raw(values.size() * 4, '\0');
  std::memcpy(&raw[0], values.data(), raw.size());
  t->set_raw_data(raw);
}

std::vector<std::string> OpTypes(const onnx::ModelProto& m) {
  std::vector<std::string> ops;
  for (const auto& n : m.graph().node()) ops.push_back(n.op_type());
  return ops;
}

std::vector<std::string> InitNames(const onnx::ModelProto& m) {
  std::vector<std::string> names;
  for (const auto& t : m.graph().initializer()) names.push_back(t.name());
  return names;
}

const onnx::AttributeProto* Attr(const onnx::NodeProto& n,
                                 const std::string& name) {
  for (const auto& a : n.attribute()) {
    if (a.name() == name) return &a;
  }
  return nullptr;
}

using Strings = std::vector<std::string>;

// The decomposed LayerNorm torch emits (opset 17: ReduceMean axes attribute).
onnx::ModelProto LayerNormModel(int opset = 17, float eps = 1e-5f,
                                bool eps_first = false,
                                bool extra_consumer = false) {
  std::string add_eps = eps_first ? "ve = Add(eps, v)" : "ve = Add(v, eps)";
  std::string last =
      extra_consumer ? "y0 = Add(sc, b)\n y = Add(y0, d)" : "y = Add(sc, b)";
  const std::string axes = opset >= 18 ? "" : "<axes=[-1]>";
  const std::string axin = opset >= 18 ? ", axes" : "";
  auto m =
      Parse("<ir_version: 8, opset_import: [\"\" : " + std::to_string(opset) +
            "]>\n"
            "g (float[2, 4, 16] x) => (float[2, 4, 16] y) {\n"
            " m = ReduceMean" +
            axes + "(x" + axin +
            ")\n"
            " d = Sub(x, m)\n"
            " p = Pow(d, two)\n"
            " v = ReduceMean" +
            axes + "(p" + axin + ")\n " + add_eps +
            "\n"
            " s = Sqrt(ve)\n"
            " n = Div(d, s)\n"
            " sc = Mul(n, w)\n " +
            last + "\n}");
  AddInit(&m, "w", {16}, std::vector<float>(16, 1.5f));
  AddInit(&m, "b", {16}, std::vector<float>(16, 0.25f));
  AddInit(&m, "two", {}, {2.0f});
  AddInit(&m, "eps", {}, {eps});
  if (opset >= 18) {
    auto* t = m.mutable_graph()->add_initializer();
    t->set_name("axes");
    t->set_data_type(onnx::TensorProto::INT64);
    t->add_dims(1);
    t->add_int64_data(-1);
  }
  return m;
}

void TestLayerNorm() {
  bool changed = false;
  auto out = onnxsim::QuarkFuseLayerNorm(LayerNormModel(), "quark", &changed);
  Check(changed, "layer norm: changed");
  Check(OpTypes(out) == Strings{"LayerNormalization"}, "layer norm: one node");
  const auto& n = out.graph().node(0);
  Check(n.name() == "LayerNorm_0", "layer norm: name");
  Check((Strings(n.input().begin(), n.input().end()) == Strings{"x", "w", "b"}),
        "layer norm: inputs");
  Check(n.output(0) == "y", "layer norm: output");
  Check(n.attribute_size() == 1 && n.attribute(0).name() == "epsilon" &&
            n.attribute(0).f() == 1e-5f,
        "layer norm: epsilon only");
  Check((InitNames(out) == Strings{"w", "b"}), "layer norm: unused inits go");

  // style ort: axis / epsilon / stash_type, named after the scale Mul's output
  out = onnxsim::QuarkFuseLayerNorm(LayerNormModel(), "ort", &changed);
  const auto& o = out.graph().node(0);
  Check(o.name() == "sc/LayerNormFusion/", "ort layer norm: name");
  Check(o.attribute_size() == 3 && o.attribute(0).name() == "axis" &&
            o.attribute(1).name() == "epsilon" &&
            o.attribute(2).name() == "stash_type",
        "ort layer norm: sorted attributes");

  // eps bounds: Quark wants 0 < eps <= 1e-4; ONNX Runtime any positive eps
  onnxsim::QuarkFuseLayerNorm(LayerNormModel(17, 1e-4f), "quark", &changed);
  Check(changed, "eps 1e-4 is fused");
  onnxsim::QuarkFuseLayerNorm(LayerNormModel(17, 1.0001e-4f), "quark",
                              &changed);
  Check(!changed, "eps 1.0001e-4 is not fused (quark)");
  onnxsim::QuarkFuseLayerNorm(LayerNormModel(17, 1e-3f), "ort", &changed);
  Check(changed, "eps 1e-3 is fused (ort)");
  onnxsim::QuarkFuseLayerNorm(LayerNormModel(17, 0.0f), "ort", &changed);
  Check(!changed, "eps 0 is never fused");
  // eps + variance: ONNX Runtime's order only
  onnxsim::QuarkFuseLayerNorm(LayerNormModel(17, 1e-5f, true), "quark",
                              &changed);
  Check(!changed, "eps first: not fused (quark)");
  onnxsim::QuarkFuseLayerNorm(LayerNormModel(17, 1e-5f, true), "ort", &changed);
  Check(changed, "eps first: fused (ort)");
  // an intermediate read outside the pattern
  const auto in = LayerNormModel(17, 1e-5f, false, true);
  out = onnxsim::QuarkFuseLayerNorm(in, "quark", &changed);
  Check(!changed && out.SerializeAsString() == in.SerializeAsString(),
        "extra consumer: untouched");
}

onnx::ModelProto GeluModel(const std::string& body, int opset = 20) {
  auto m =
      Parse("<ir_version: 8, opset_import: [\"\" : " + std::to_string(opset) +
            "]>\n"
            "g (float[2, 4, 16] x) => (float[2, 4, 16] y) {\n" +
            body + "\n}");
  AddInit(&m, "half", {}, {0.5f});
  AddInit(&m, "one", {}, {1.0f});
  AddInit(&m, "two", {}, {2.0f});
  AddInit(&m, "rt2", {}, {1.4142135f});
  AddInit(&m, "rrt2", {}, {0.70710677f});
  return m;
}

void TestGelu() {
  const std::map<std::string, std::string> fused = {
      {"torch_mul_half_first",
       "h = Mul(x, half)\nd = Div(x, rt2)\ne = Erf(d)\na = Add(e, one)\n"
       "y = Mul(h, a)"},
      {"torch_mul_half_last",
       "d = Div(x, rt2)\ne = Erf(d)\na = Add(e, one)\nm = Mul(x, a)\n"
       "y = Mul(m, half)"},
      {"keras",
       "r = Relu(x)\nd = Div(r, rt2)\ne = Erf(d)\na = Add(e, one)\n"
       "mh = Mul(a, half)\ny = Mul(mh, r)"},
      {"keras_sqrt",
       "r = Relu(x)\nsq = Sqrt(two)\nd = Div(r, sq)\ne = Erf(d)\n"
       "a = Add(e, one)\nmh = Mul(a, half)\ny = Mul(r, mh)"},
      {"tf",
       "r = Relu(x)\nf = Mul(r, rrt2)\ne = Erf(f)\na = Add(e, one)\n"
       "mh = Mul(a, half)\ny = Mul(mh, r)"},
  };
  for (const auto& [name, body] : fused) {
    bool changed = false;
    auto out = onnxsim::QuarkFuseGelu(GeluModel(body), "quark", &changed);
    Check(changed, "gelu " + name + ": changed");
    const auto& last = out.graph().node(out.graph().node_size() - 1);
    Check(last.op_type() == "Gelu" && last.domain() == "com.microsoft" &&
              last.name() == "Gelu_0" && last.attribute_size() == 0 &&
              last.output(0) == "y",
          "gelu " + name + ": com.microsoft Gelu");
    bool has_ms = false;
    for (const auto& o : out.opset_import()) {
      has_ms = has_ms || (o.domain() == "com.microsoft" && o.version() == 1);
    }
    Check(has_ms, "gelu " + name + ": domain imported");
    // ONNX Runtime's own fusion knows the PyTorch shapes only
    out = onnxsim::QuarkFuseGelu(GeluModel(body), "ort", &changed);
    Check(changed == (name.rfind("torch", 0) == 0),
          "gelu " + name + ": ort style matches PyTorch shapes only");
    if (changed) {
      const auto& g = out.graph().node(0);
      const auto* a = Attr(g, "approximate");
      Check(g.domain().empty() && a != nullptr && a->s() == "none",
            "gelu " + name + ": ort writes ai.onnx Gelu approximate=none");
    }
  }
  // Keras / TF want the input to be a node's output; a shared Add blocks it
  for (const std::string body :
       {"d = Div(x, rt2)\ne = Erf(d)\na = Add(e, one)\nmh = Mul(a, half)\n"
        "y = Mul(mh, x)",
        "h = Mul(x, half)\nd = Div(x, rt2)\ne = Erf(d)\na = Add(e, one)\n"
        "y0 = Mul(h, a)\ny = Add(y0, a)"}) {
    bool changed = true;
    onnxsim::QuarkFuseGelu(GeluModel(body), "quark", &changed);
    Check(!changed, "gelu negative case not fused: " + body);
  }
  // the name counter continues past existing Gelu_<n> nodes
  auto m = GeluModel(fused.at("keras"));
  m.mutable_graph()->mutable_node(0)->set_name("Gelu_4");
  auto out = onnxsim::QuarkFuseGelu(m, "quark");
  Check(out.graph().node(out.graph().node_size() - 1).name() == "Gelu_5",
        "gelu name continues past Gelu_4");
}

onnx::ModelProto InstanceNormModel() {
  auto m = Parse(R"(<ir_version: 8, opset_import: ["" : 13]>
    g (float[2, 3, 6, 6] x) => (float[2, 3, 6, 6] y) {
      mean = GlobalAveragePool(x)
      d = Sub(x, mean)
      sq = Mul(d, d)
      var = GlobalAveragePool(sq)
      ve = Add(var, eps)
      sd = Sqrt(ve)
      rc = Reciprocal(sd)
      s = Mul(rc, scale)
      xs = Mul(x, s)
      ms = Mul(mean, s)
      b2 = Sub(bias, ms)
      y = Add(xs, b2)
    })");
  m.mutable_graph()->mutable_node(11)->set_name("final_add");
  AddInit(&m, "eps", {}, {1e-3f});
  AddInit(&m, "scale", {1, 3, 1, 1}, {1.0f, 2.0f, 3.0f});
  AddInit(&m, "bias", {1, 3, 1, 1}, {0.1f, 0.2f, 0.3f});
  return m;
}

void TestInstanceNorm() {
  bool changed = false;
  auto out = onnxsim::QuarkFuseInstanceNorm(InstanceNormModel(), &changed);
  Check(changed, "instance norm: changed");
  Check(OpTypes(out) == Strings{"InstanceNormalization"},
        "instance norm: one node");
  const auto& n = out.graph().node(0);
  Check(n.name() == "final_add", "instance norm: named after the final Add");
  Check((Strings(n.input().begin(), n.input().end()) ==
         Strings{"x", "scale", "bias"}),
        "instance norm: inputs");
  Check(Attr(n, "epsilon") != nullptr && Attr(n, "epsilon")->f() == 1e-3f,
        "instance norm: epsilon");
  Check((InitNames(out) == Strings{"scale", "bias"}),
        "instance norm: eps initializer dropped");
  for (const auto& t : out.graph().initializer()) {
    Check(t.dims_size() == 1 && t.dims(0) == 3,
          "instance norm: " + t.name() + " reshaped to [C]");
  }
  // the scale is not an initializer: no fusion and (unlike the Python
  // original) the bias keeps its [1, C, 1, 1] shape
  auto m = InstanceNormModel();
  auto* scale = m.mutable_graph()->mutable_initializer(1);
  auto* c = m.mutable_graph()->add_node();
  c->set_op_type("Constant");
  c->add_output("scale");
  auto* a = c->add_attribute();
  a->set_name("value");
  a->set_type(onnx::AttributeProto::TENSOR);
  *a->mutable_t() = *scale;
  m.mutable_graph()->mutable_initializer()->DeleteSubrange(1, 1);
  out = onnxsim::QuarkFuseInstanceNorm(m, &changed);
  const auto ops = OpTypes(out);
  Check(std::count(ops.begin(), ops.end(), "InstanceNormalization") == 0,
        "instance norm: constant-node scale not fused");
  for (const auto& t : out.graph().initializer()) {
    if (t.name() == "bias") {
      Check(t.dims_size() == 4, "instance norm: bias left as it was");
    }
  }
}

void TestL2NormAndSort() {
  auto m = Parse(R"(<ir_version: 8, opset_import: ["" : 13]>
    g (float[3, 8] x) => (float[3, 1, 8] y) {
      u = Unsqueeze(x, ax)
      sq = Mul(u, u)
      rs = ReduceSum<keepdims=1>(sq, rax)
      mx = Max(rs, eps)
      sr = Sqrt(mx)
      rc = Reciprocal(sr)
      y = Mul(u, rc)
    })");
  auto* ax = m.mutable_graph()->add_initializer();
  ax->set_name("ax");
  ax->set_data_type(onnx::TensorProto::INT64);
  ax->add_dims(1);
  ax->add_int64_data(1);
  auto* rax = m.mutable_graph()->add_initializer();
  *rax = *ax;
  rax->set_name("rax");
  rax->set_int64_data(0, 2);
  AddInit(&m, "eps", {1}, {1e-12f});
  bool changed = false;
  auto out = onnxsim::QuarkFuseL2Norm(m, &changed);
  Check(changed, "l2 norm: changed");
  Check((OpTypes(out) == Strings{"Unsqueeze", "LpNormalization"}),
        "l2 norm: Unsqueeze + LpNormalization");
  const auto& n = out.graph().node(1);
  Check(n.input(0) == "u" && n.output(0) == "y" && Attr(n, "p") != nullptr &&
            Attr(n, "p")->i() == 2 && n.attribute_size() == 1,
        "l2 norm: LpNormalization(u, p=2)");
  Check((InitNames(out) == Strings{"ax"}), "l2 norm: unused inits dropped");

  // nothing to fuse, but the nodes are put in Quark's topological order
  auto rev = Parse(R"(<ir_version: 8, opset_import: ["" : 13]>
    g (float[2] x) => (float[2] y) {
      a = Relu(x)
      y = Neg(a)
    })");
  auto* nodes = rev.mutable_graph()->mutable_node();
  nodes->SwapElements(0, 1);
  out = onnxsim::QuarkFuseL2Norm(rev, &changed);
  Check(changed && (OpTypes(out) == Strings{"Relu", "Neg"}),
        "l2 norm: graph re-sorted");
  out = onnxsim::QuarkFuseL2Norm(out, &changed);
  Check(!changed, "l2 norm: sorted graph unchanged");
}

void TestApplyFusionsAndRegistry() {
  // opset gates
  bool changed = false;
  onnxsim::QuarkApplyFusions(LayerNormModel(16), true, true, true, true,
                             "quark", &changed);
  Check(!changed, "apply_fusions: no LayerNorm below opset 17");
  auto out = onnxsim::QuarkApplyFusions(LayerNormModel(18), true, true, true,
                                        true, "quark", &changed);
  Check(changed && OpTypes(out) == Strings{"LayerNormalization"},
        "apply_fusions: LayerNorm at opset 18");
  onnxsim::QuarkApplyFusions(LayerNormModel(18), true, true, false, true,
                             "quark", &changed);
  Check(!changed, "apply_fusions: layer_norm=false");
  const auto gelu = GeluModel(
      "d = Div(x, rt2)\ne = Erf(d)\na = Add(e, one)\nm = Mul(x, a)\n"
      "y = Mul(m, half)",
      17);
  // (the two Quark matchers off: they would drop the unused initializers)
  onnxsim::QuarkApplyFusions(gelu, false, false, true, true, "quark", &changed);
  Check(!changed, "apply_fusions: no Gelu below opset 20");
  onnxsim::QuarkApplyFusions(gelu, true, true, true, true, "quark", &changed);
  Check(changed, "apply_fusions: unused initializers dropped");

  // through the registry
  onnxsim::ListPassNames();
  if (onnxsim::FindPass("apply_fusions") == nullptr) {
    onnxsim::RegisterQuarkFusionsPasses();
  }
  for (const char* name : {"fuse_layer_norm", "fuse_gelu", "fuse_instance_norm",
                           "fuse_l2_norm", "apply_fusions"}) {
    Check(onnxsim::FindPass(name) != nullptr,
          std::string("registry lists ") + name);
  }
  auto r = onnxsim::RunPass("apply_fusions",
                            std::vector<onnx::ModelProto>{LayerNormModel(17)},
                            R"({"style": "ort", "gelu": false})");
  Check(r.model.has_value() && r.info.AsObject().at("changed").AsBool(),
        "registry apply_fusions: changed");
  Check(r.model->graph().node(0).name() == "sc/LayerNormFusion/",
        "registry apply_fusions: style option reaches the pass");
  r = onnxsim::RunPass("fuse_instance_norm",
                       std::vector<onnx::ModelProto>{InstanceNormModel()});
  Check(r.info.AsObject().at("changed").AsBool() &&
            OpTypes(*r.model) == Strings{"InstanceNormalization"},
        "registry fuse_instance_norm");
  bool threw = false;
  try {
    onnxsim::RunPass("fuse_gelu",
                     std::vector<onnx::ModelProto>{LayerNormModel(17)},
                     R"({"stile": "ort"})");
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Check(threw, "registry rejects unknown options");
}

}  // namespace

int main() {
  const std::vector<std::pair<const char*, void (*)()>> tests = {
      {"layer norm", TestLayerNorm},
      {"gelu", TestGelu},
      {"instance norm", TestInstanceNorm},
      {"l2 norm and sort", TestL2NormAndSort},
      {"apply_fusions and registry", TestApplyFusionsAndRegistry},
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
  std::printf("ported_quark_fusions_test: all passed\n");
  return 0;
}
