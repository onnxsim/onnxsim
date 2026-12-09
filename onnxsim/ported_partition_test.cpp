// SPDX-License-Identifier: Apache-2.0
//
// Standalone test for ported_partition.{h,cpp}: the device planner, the
// partition export and the Drop-by-Drop passes, directly and through the
// pass registry. Returns nonzero on failure.

#include "ported_partition.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "pass_registry.h"
#include "raw_data_le.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                    \
  do {                                                                 \
    if (!(cond)) {                                                     \
      std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK failed: " #cond \
                << "\n";                                               \
      ++g_failures;                                                    \
    }                                                                  \
  } while (0)

template <typename F>
bool Throws(F f) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

void AddValue(onnx::ValueInfoProto* v, const std::string& name,
              std::vector<int64_t> dims, int elem = onnx::TensorProto::FLOAT) {
  v->set_name(name);
  auto* tt = v->mutable_type()->mutable_tensor_type();
  tt->set_elem_type(elem);
  auto* shape = tt->mutable_shape();
  for (int64_t d : dims) shape->add_dim()->set_dim_value(d);
}

onnx::NodeProto* AddNode(onnx::GraphProto* g, const std::string& op,
                         std::vector<std::string> in,
                         std::vector<std::string> out,
                         const std::string& domain = "") {
  auto* n = g->add_node();
  n->set_op_type(op);
  for (auto& s : in) n->add_input(s);
  for (auto& s : out) n->add_output(s);
  if (!domain.empty()) n->set_domain(domain);
  return n;
}

void AddIntAttr(onnx::NodeProto* n, const std::string& name, int64_t v) {
  auto* a = n->add_attribute();
  a->set_name(name);
  a->set_type(onnx::AttributeProto::INT);
  a->set_i(v);
}

onnx::TensorProto F32(const std::string& name, std::vector<int64_t> dims,
                      const std::vector<float>& vals) {
  onnx::TensorProto t;
  t.set_name(name);
  t.set_data_type(onnx::TensorProto::FLOAT);
  for (int64_t d : dims) t.add_dims(d);
  t.set_raw_data(onnxsim::EncodeLE(vals));
  return t;
}

// Conv -> Relu -> Mod -> Cast, float[1, 8, 16, 16]: Conv+Relu run on WebNN,
// Mod (not in the WebNN list) and Cast fall back to CPU.
onnx::ModelProto ConvModModel(bool nonconvex = false) {
  onnx::ModelProto m;
  m.set_ir_version(9);
  auto* op = m.add_opset_import();
  op->set_domain("");
  op->set_version(20);
  auto* g = m.mutable_graph();
  g->set_name("g");
  AddValue(g->add_input(), "x", {1, 8, 16, 16});
  AddValue(g->add_input(), "w", {8, 8, 3, 3});
  AddValue(g->add_output(), "y", {1, 8, 16, 16});
  *g->add_initializer() = F32("two", {1}, {2.0f});
  auto* conv = AddNode(g, "Conv", {"x", "w"}, {"c"});
  auto* pads = conv->add_attribute();
  pads->set_name("pads");
  pads->set_type(onnx::AttributeProto::INTS);
  for (int i = 0; i < 4; ++i) pads->add_ints(1);
  if (nonconvex) {
    AddIntAttr(AddNode(g, "Mod", {"c", "two"}, {"m"}), "fmod", 1);
    AddNode(g, "Mul", {"c", "m"}, {"y"});
  } else {
    AddNode(g, "Relu", {"c"}, {"a"});
    AddIntAttr(AddNode(g, "Mod", {"a", "two"}, {"m"}), "fmod", 1);
    AddIntAttr(AddNode(g, "Cast", {"m"}, {"y"}), "to", 1);
  }
  return m;
}

void TestPartitionGraph() {
  const auto m = ConvModModel();
  auto plan = onnxsim::PartitionGraph(m, "webnn");
  CHECK(plan.assignment.size() == 4);
  int webnn = 0, cpu = 0;
  for (const auto& [i, d] : plan.assignment) (d == "webnn" ? webnn : cpu)++;
  CHECK(webnn == 2 && cpu == 2);
  CHECK(plan.heavy_total == 1 && plan.heavy_on_primary == 1);
  CHECK(plan.boundary_tensors.size() == 1);
  CHECK(std::get<0>(plan.boundary_tensors[0]) == "a");
  CHECK(std::get<1>(plan.boundary_tensors[0]) == "webnn");
  CHECK(std::get<2>(plan.boundary_tensors[0]) == "cpu");
  CHECK(plan.transfer_bytes && *plan.transfer_bytes == 1 * 8 * 16 * 16 * 4);
  CHECK(plan.partitions.size() == 2);
  CHECK(plan.partitions[0].convex && plan.partitions[1].convex);

  // Conv -> Mod (CPU) -> Mul(c, m): the WebNN region {Conv, Mul} is left and
  // re-entered, so it is not convex.
  auto nc = onnxsim::PartitionGraph(ConvModModel(true), "webnn");
  int nonconvex = 0;
  for (const auto& p : nc.partitions) nonconvex += p.convex ? 0 : 1;
  CHECK(nonconvex == 1);

  CHECK(Throws([&] { onnxsim::PartitionGraph(m, "tpu"); }));

  // A com.microsoft Attention with a mask is a WebGPU hazard and goes to CPU.
  onnx::ModelProto am;
  am.set_ir_version(9);
  am.add_opset_import()->set_version(20);
  auto* ms = am.add_opset_import();
  ms->set_domain("com.microsoft");
  ms->set_version(1);
  auto* g = am.mutable_graph();
  AddValue(g->add_input(), "x", {1, 4, 8});
  AddValue(g->add_input(), "mask", {1, 4}, onnx::TensorProto::INT32);
  AddValue(g->add_output(), "y", {1, 4, 8});
  AddNode(g, "Attention", {"x", "w", "b", "mask"}, {"y"}, "com.microsoft");
  auto ap = onnxsim::PartitionGraph(am, "webgpu");
  CHECK(ap.hazards == std::vector<int64_t>{0});
  CHECK(ap.assignment.size() == 1 && ap.assignment[0].second == "cpu");
}

void TestExport() {
  const auto m = ConvModModel();
  auto r = onnxsim::ExportPartitionedModel(m, "webnn");
  CHECK(r.functions.size() == 2);
  CHECK(r.functions[0].name == "webnn_partition_0");
  CHECK(r.functions[0].node_count == 2);
  CHECK(r.functions[1].name == "cpu_partition_1");
  CHECK(r.inline_nodes == 0 && r.skipped.empty());
  CHECK(r.model.graph().node_size() == 2);
  CHECK(r.model.graph().node(0).op_type() == "webnn_partition_0");
  CHECK(r.model.graph().node(0).domain() == "onnxsim.partition");
  CHECK(r.model.graph().node(0).doc_string() == "device=webnn");
  CHECK(r.model.functions_size() == 2);
  CHECK(r.model.functions(0).input_size() == 2);  // x, w
  CHECK(r.model.functions(0).output(0) == "a");
  bool has_domain = false;
  for (const auto& o : r.model.opset_import())
    has_domain |= o.domain() == "onnxsim.partition";
  CHECK(has_domain);
  CHECK(r.model.ir_version() == 9);

  auto small = onnxsim::ExportPartitionedModel(m, "webnn", {"cpu"}, 3);
  CHECK(small.functions.empty() && small.inline_nodes == 4);
  CHECK(small.skipped.size() == 2 &&
        small.skipped[0].reason == "fewer than 3 nodes");

  auto nc = onnxsim::ExportPartitionedModel(ConvModModel(true), "webnn",
                                            {"cpu"}, 1);
  CHECK(nc.skipped.size() == 1 && nc.skipped[0].reason == "non-convex region");
  CHECK(nc.skipped[0].node_indices == (std::vector<int64_t>{0, 2}));
  CHECK(nc.functions.size() == 1 && nc.functions[0].device == "cpu");
}

onnx::ModelProto DbdModel() {
  onnx::ModelProto m;
  m.set_ir_version(8);
  m.add_opset_import()->set_version(13);
  auto* g = m.mutable_graph();
  AddValue(g->add_input(), "X", {2, 16});
  AddValue(g->add_output(), "Y", {2, 4});
  std::vector<float> w;
  for (int k = 0; k < 16; ++k)
    for (int n = 0; n < 4; ++n)
      w.push_back(static_cast<float>(((k * 4 + n) * 37) % 23 - 11) / 8.0f);
  *g->add_initializer() = F32("W", {16, 4}, w);
  AddNode(g, "MatMul", {"X", "W"}, {"Y"})->set_name("mm");
  return m;
}

const onnx::TensorProto* Init(const onnx::ModelProto& m,
                              const std::string& name) {
  for (const auto& t : m.graph().initializer())
    if (t.name() == name) return &t;
  return nullptr;
}

std::vector<uint32_t> Bits(const onnx::TensorProto& t) {
  return onnxsim::DecodeLE<uint32_t>(t.raw_data());
}

void TestDropByDrop() {
  const auto m = DbdModel();
  int64_t layers = 0;
  auto q = onnxsim::QuantizeWeightOnlyDropByDrop(m, 4, 2, 4, 3, 42, &layers);
  CHECK(layers == 1);
  // Pinned from the former numpy implementation (default_rng(42)).
  const auto* cb0 = Init(q, "W_dbd_codebook0");
  const auto* cb1 = Init(q, "W_dbd_codebook1");
  const auto* codes0 = Init(q, "W_dbd_codes0");
  const auto* codes1 = Init(q, "W_dbd_codes1");
  const auto* shape = Init(q, "W_dbd_shape");
  CHECK(cb0 && cb1 && codes0 && codes1 && shape);
  if (cb0 && cb1 && codes0 && codes1 && shape) {
    CHECK(Bits(*cb0) ==
          (std::vector<uint32_t>{0x3ea013b1u, 0xbfa7fb14u, 0xbd7f6276u,
                                 0x3f9804ecu, 0xbf89ea5cu, 0x3e30ad20u,
                                 0x3eda20efu, 0xbe4f52e0u, 0xbe711a88u,
                                 0x3f81dcafu, 0xbf1c46a2u, 0x3f23b95eu,
                                 0x3f733ddcu, 0xbf2cc224u, 0x3f133ddcu,
                                 0xbf866112u}));
    CHECK(Bits(*cb1) ==
          (std::vector<uint32_t>{0x3eacb454u, 0x3eacb454u, 0x3eacb454u,
                                 0x3eacb454u, 0xbd2d12a6u, 0xbd2d12a6u,
                                 0x3ed1734au, 0xbd2d12a6u, 0xbe4b32f1u,
                                 0xbe4b32f1u, 0xbe4b32f1u, 0xbe4b32f1u,
                                 0xbf03b95eu, 0xbf03b95eu, 0xbf03b95eu,
                                 0xbf03b95eu}));
    CHECK(onnxsim::DecodeLE<int64_t>(codes0->raw_data()) ==
          (std::vector<int64_t>{1, 3, 2, 2, 0, 2, 1, 3, 2, 3, 3, 2, 3, 0, 2,
                                1}));
    CHECK(onnxsim::DecodeLE<int64_t>(codes1->raw_data()) ==
          (std::vector<int64_t>{1, 2, 0, 3, 1, 2, 1, 1, 3, 0, 2, 1, 1, 2, 2,
                                1}));
    CHECK(onnxsim::DecodeLE<int64_t>(shape->raw_data()) ==
          (std::vector<int64_t>{4, 16}));
  }
  std::vector<std::string> names;
  for (const auto& n : q.graph().node()) names.push_back(n.name());
  CHECK(names == (std::vector<std::string>{
                     "W_dbd_gather0_node", "W_dbd_gather1_node",
                     "W_dbd_partial1_node", "W_dbd_add1_node",
                     "W_dbd_reshape_node", "W_dbd_transpose_node", "mm"}));
  CHECK(q.graph().node(6).input(1) == "W_dbd_transposed");

  // Non-divisible K is left alone.
  int64_t none = -1;
  auto same = onnxsim::QuantizeWeightOnlyDropByDrop(m, 5, 2, 4, 3, 0, &none);
  CHECK(none == 0 && same.SerializeAsString() == m.SerializeAsString());

  auto p1 = onnxsim::SelectDropByDropPrefix(q, 1, &layers);
  CHECK(layers == 1 && p1.graph().node(4).input(0) == "W_dbd_partial1");
  auto p2 = onnxsim::SelectDropByDropPrefix(q, 2);
  CHECK(p2.graph().node(4).input(0) == "W_dbd_partial2");
  CHECK(Throws([&] { onnxsim::SelectDropByDropPrefix(q, 0); }));
  CHECK(Throws([&] { onnxsim::SelectDropByDropPrefix(q, 3); }));
}

void TestRegistry() {
  onnxsim::ListPassNames();  // built-ins first
  if (onnxsim::FindPass("partition_graph") == nullptr) {
    onnxsim::RegisterPartitionPasses();
  }
  for (const char* name :
       {"partition_graph", "export_partitioned_model",
        "quantize_weight_only_drop_by_drop", "select_drop_by_drop_prefix"})
    CHECK(onnxsim::FindPass(name) != nullptr);

  auto plan = onnxsim::RunPass("partition_graph", {ConvModModel()},
                               R"({"primary": "webnn"})");
  CHECK(!plan.model);
  const auto& info = plan.info.AsObject();
  CHECK(info.at("transfer_bytes").AsInt() == 8192);
  CHECK(info.at("boundary_tensors").AsArray().size() == 1);
  CHECK(info.at("partitions").AsArray().size() == 2);

  auto ex = onnxsim::RunPass("export_partitioned_model", {ConvModModel()},
                             R"({"primary": "webnn", "min_nodes": 1})");
  CHECK(ex.model && ex.model->functions_size() == 2);
  CHECK(ex.info.AsObject().at("inline_nodes").AsInt() == 0);

  auto q = onnxsim::RunPass(
      "quantize_weight_only_drop_by_drop", {DbdModel()},
      R"({"group_dim": 4, "num_codebooks": 2, "codebook_size": 4, "num_iterations": 3, "seed": 42})");
  CHECK(q.model && q.info.AsObject().at("layers").AsInt() == 1);
  auto direct = onnxsim::QuantizeWeightOnlyDropByDrop(DbdModel(), 4, 2, 4, 3, 42);
  CHECK(q.model->SerializeAsString() == direct.SerializeAsString());
  auto s = onnxsim::RunPass("select_drop_by_drop_prefix", {*q.model},
                            R"({"k": 1})");
  CHECK(s.model && s.info.AsObject().at("layers").AsInt() == 1);
  CHECK(Throws([&] {
    onnxsim::RunPass("select_drop_by_drop_prefix", {*q.model}, "{}");
  }));
}

}  // namespace

int main() {
  try {
    TestPartitionGraph();
    TestExport();
    TestDropByDrop();
    TestRegistry();
  } catch (const std::exception& e) {
    std::cerr << "unexpected exception: " << e.what() << "\n";
    return 1;
  }
  if (g_failures) {
    std::cerr << g_failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "ported_partition_test: all passed\n";
  return 0;
}
