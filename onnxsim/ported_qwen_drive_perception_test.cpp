/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises ported_qwen_drive_perception.cpp
 * (reconstruct_qwen_drive_perception), directly and through the pass
 * registry. Byte parity with the Python original and end-to-end execution
 * are in tests/test_ported_qwen_drive_perception.py and
 * tests/test_qwen_drive_perception_reconstruct.py.
 *
 * Plain asserts and a failure counter, like the other *_test.cpp files here --
 * this repository vendors no gtest.
 */
#include "ported_qwen_drive_perception.h"

#include <onnx/onnx_pb.h>

#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "json_lite.h"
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
                 const std::string& what, bool want_unsupported) {
  try {
    fn();
  } catch (const onnxsim::UnsupportedArchitectureError& e) {
    Check(
        want_unsupported,
        what + " (unexpected UnsupportedArchitectureError: " + e.what() + ")");
    Check(std::string(e.what()).find(needle) != std::string::npos,
          what + " (message \"" + e.what() + "\" lacks \"" + needle + "\")");
    return;
  } catch (const std::exception& e) {
    Check(!want_unsupported, what +
                                 " (expected UnsupportedArchitectureError, "
                                 "got \"" +
                                 e.what() + "\")");
    Check(std::string(e.what()).find(needle) != std::string::npos,
          what + " (message \"" + e.what() + "\" lacks \"" + needle + "\")");
    return;
  }
  Check(false, what + " (no exception)");
}

const char* kConfig = R"({
  "model_type": "qwen_drive_perception",
  "llm_dim": 8, "vit_dim": 8, "embed_dim": 16,
  "bev_h": 2, "bev_w": 3, "occ_pillar_h": 2, "occ_dim": 4,
  "num_query": 5, "code_size": 10,
  "det_num_classes": 3, "occ_num_classes": 4, "map_num_classes": 2,
  "num_encoder_layers": 1, "num_decoder_layers": 2,
  "det_pc_range": [-4.0, -4.0, -1.0, 4.0, 4.0, 1.0],
  "det_voxel_size": [1.0, 1.0, 2.0],
  "nuscenes_occ_pc_range": [-4.0, -4.0, -1.0, 4.0, 4.0, 1.0],
  "nuscenes_occ_voxel_size": [2.0, 2.0, 1.0],
  "map_xbound": [-4.0, 4.0, 2.0],
  "map_ybound": [-2.0, 2.0, 1.0],
  "frustum_range": [0.0, 0.0, 1.0, 4.0, 4.0, 2.0],
  "frustum_size": [2.0, 2.0, 0.5],
  "max_num_boxes": 7
})";

constexpr int64_t kEmbed = 16;

std::vector<double> Identity4() {
  std::vector<double> m(16, 0.0);
  for (int i = 0; i < 4; ++i) m[static_cast<size_t>(i * 5)] = 1.0;
  return m;
}

onnxsim::QwenDrivePerceptionGeometry Geometry(int64_t num_cams) {
  onnxsim::QwenDrivePerceptionGeometry g;
  g.num_cams = num_cams;
  for (int64_t c = 0; c < num_cams; ++c) {
    auto m = Identity4();
    m[11] = 5.0;  // lidar2img[2, 3]: push points in front of the camera
    g.ego2img.insert(g.ego2img.end(), m.begin(), m.end());
    // img2ego = inv(lidar2img) with lidar2ego = I.
    m[11] = -5.0;
    g.img2ego.insert(g.img2ego.end(), m.begin(), m.end());
  }
  g.img_h = 4;
  g.img_w = 4;
  g.llm_h = 4;
  g.llm_w = 4;
  g.vit_h = 2;
  g.vit_w = 2;
  return g;
}

std::string MissingName(const std::string& msg, const std::string& lead) {
  const auto p = msg.find(lead);
  if (p == std::string::npos) return "";
  const auto s = msg.find('\'', p + lead.size());
  const auto e = msg.find('\'', s + 1);
  return msg.substr(s + 1, e - s - 1);
}

// Builds the weights manifest the architecture asks for by building
// repeatedly and adding whichever tensor the last attempt reported missing:
// data-less FLOAT manifests for declared weights, real data for the
// multi-head attention tensors (in_proj [3E, E] / [3E], out_proj [E, E] /
// [E]) whose values are baked in.
onnx::ModelProto DiscoverWeights(
    const std::string& config, const onnxsim::QwenDrivePerceptionGeometry& g) {
  onnx::ModelProto w;
  for (int iter = 0; iter < 5000; ++iter) {
    try {
      onnxsim::ReconstructQwenDrivePerception(config, w, g);
      return w;
    } catch (const onnxsim::UnsupportedArchitectureError& e) {
      const std::string name = MissingName(e.what(), "missing required tensor");
      if (name.empty()) throw;
      auto* t = w.mutable_graph()->add_initializer();
      t->set_name(name);
      t->add_dims(2);
      t->set_data_type(onnx::TensorProto::FLOAT);
    } catch (const std::runtime_error& e) {
      const std::string name = MissingName(e.what(), "KeyError:");
      if (name.empty()) throw;
      auto* t = w.mutable_graph()->add_initializer();
      t->set_name(name);
      t->set_data_type(onnx::TensorProto::FLOAT);
      const bool in_proj = name.find("in_proj") != std::string::npos;
      const bool is_weight = name.find("weight") != std::string::npos;
      std::vector<float> v;
      if (in_proj) t->add_dims(3 * kEmbed);
      if (!in_proj) t->add_dims(kEmbed);
      if (is_weight) t->add_dims(kEmbed);
      int64_t n = 1;
      for (int64_t d : t->dims()) n *= d;
      for (int64_t i = 0; i < n; ++i) v.push_back(static_cast<float>(i));
      t->set_raw_data(onnxsim::EncodeLE(v));
    }
  }
  throw std::runtime_error("weight discovery did not converge");
}

const onnx::TensorProto* FindInit(const onnx::ModelProto& m,
                                  const std::string& prefix) {
  for (const auto& t : m.graph().initializer()) {
    if (t.name().rfind(prefix + ".", 0) == 0) return &t;
  }
  return nullptr;
}

void TestBuild() {
  const auto geo = Geometry(2);
  const onnx::ModelProto weights = DiscoverWeights(kConfig, geo);
  Check(weights.graph().initializer_size() > 200,
        "architecture declares hundreds of weights");
  std::vector<std::string> declared;
  const auto m =
      onnxsim::ReconstructQwenDrivePerception(kConfig, weights, geo, &declared);
  const auto& g = m.graph();
  Check(m.ir_version() == 8, "ir_version 8");
  Check(m.opset_import_size() == 1 && m.opset_import(0).version() == 17,
        "opset 17");
  Check(g.name() == "qwen_drive_perception", "graph name");
  Check(g.input_size() == 2 && g.input(0).name() == "img_llm_feats" &&
            g.input(1).name() == "img_vit_feats",
        "graph inputs");
  const auto& in0 = g.input(0).type().tensor_type().shape();
  Check(in0.dim_size() == 4 && in0.dim(0).dim_value() == 2 &&
            in0.dim(3).dim_value() == 8,
        "img_llm_feats shape");
  Check(g.output_size() == 6, "six outputs");
  if (g.output_size() == 6) {
    Check(g.output(0).type().tensor_type().shape().dim(0).dim_value() == 7,
          "det_scores length = max_num_boxes");
    Check(g.output(1).type().tensor_type().elem_type() ==
              onnx::TensorProto::INT64,
          "det_labels int64");
    Check(g.output(3).type().tensor_type().elem_type() ==
              onnx::TensorProto::INT32,
          "det_valid int32");
    const auto& occ = g.output(4).type().tensor_type().shape();
    Check(occ.dim_size() == 4 && occ.dim(0).dim_value() == 4 &&
              occ.dim(1).dim_value() == 4 && occ.dim(2).dim_value() == 2 &&
              occ.dim(3).dim_value() == 4,
          "occ_logits [W, H, D, classes]");
    const auto& map = g.output(5).type().tensor_type().shape();
    Check(map.dim_size() == 3 && map.dim(0).dim_value() == 2 &&
              map.dim(1).dim_value() == 4 && map.dim(2).dim_value() == 4,
          "map_logits [classes, map_h, map_w]");
  }

  // Every node input is defined before use; every value is produced once.
  std::set<std::string> defined = {"img_llm_feats", "img_vit_feats"};
  for (const auto& t : g.initializer()) defined.insert(t.name());
  bool topo_ok = true, unique_ok = true;
  std::map<std::string, int> ops;
  for (const auto& n : g.node()) {
    ++ops[n.op_type()];
    for (const auto& i : n.input()) topo_ok = topo_ok && defined.count(i) > 0;
    for (const auto& o : n.output())
      unique_ok = defined.insert(o).second && unique_ok;
  }
  Check(topo_ok, "nodes are topologically ordered");
  Check(unique_ok, "value names are unique");
  for (const auto& o : g.output()) {
    Check(defined.count(o.name()) > 0, "output " + o.name() + " is produced");
  }
  Check(ops["GridSample"] > 0 && ops["ScatterND"] == 1 && ops["TopK"] == 1,
        "GridSample / ScatterND / TopK present");
  Check(ops["LayerNormalization"] == 3 * 1 + 3 * 2 + 2 * 2,
        "LayerNormalization count (encoder 3/layer, decoder 3/layer, cls 2/"
        "layer)");
  Check(ops["Cast"] == 1, "only the det_valid Cast for FLOAT weights");

  // Declared weights: copied into the graph in declaration order, once each.
  std::set<std::string> uniq(declared.begin(), declared.end());
  Check(uniq.size() == declared.size(), "each weight declared once");
  Check(static_cast<int>(declared.size()) ==
            weights.graph().initializer_size() - 4 * 2,
        "every manifest weight but the 4 MHA tensors x 2 layers is declared");
  std::vector<std::string> weight_inits;
  for (const auto& t : g.initializer()) {
    if (uniq.count(t.name()) > 0) weight_inits.push_back(t.name());
  }
  Check(weight_inits == declared, "weights in declaration order");

  // Build-time constants.
  const auto* count = FindInit(m, "sca_count");
  Check(count != nullptr && count->dims_size() == 2 && count->dims(0) == 6,
        "sca_count [bev_h*bev_w, 1]");
  if (count != nullptr) {
    for (float v : onnxsim::DecodeLE<float>(count->raw_data())) {
      Check(v >= 1.0f && v <= 2.0f, "sca_count clamped to [1, num_cams]");
    }
  }
  const auto* grid = FindInit(m, "occ_grid");
  Check(grid != nullptr && grid->dims_size() == 5, "occ_grid 5-D");
  if (grid != nullptr) {
    for (float v : onnxsim::DecodeLE<float>(grid->raw_data())) {
      Check(v >= -1.0f && v <= 1.0f, "occ_grid in [-1, 1]");
    }
  }
  const auto* ref2d = FindInit(
      m, "bev_modeling.head.transformer.encoder.layers.0.attentions.0.ref_2d");
  Check(ref2d != nullptr, "TSA reference points constant");
  if (ref2d != nullptr) {
    const auto v = onnxsim::DecodeLE<float>(ref2d->raw_data());
    Check(v.size() == 12 && v[0] == 0.5f / 3.0f && v[1] == 0.25f &&
              v[10] == 2.5f / 3.0f && v[11] == 0.75f,
          "ref_2d = ((j + 0.5) / bev_w, (i + 0.5) / bev_h)");
  }
  const auto* wq = FindInit(m, "mha_wq");
  const auto* wv = FindInit(m, "mha_wv");
  Check(wq != nullptr && wv != nullptr && wq->dims(0) == kEmbed,
        "in_proj split into Q/K/V constants");
  if (wv != nullptr) {
    const auto v = onnxsim::DecodeLE<float>(wv->raw_data());
    Check(v.size() == kEmbed * kEmbed &&
              v[0] == static_cast<float>(2 * kEmbed * kEmbed),
          "V rows are the last third of in_proj_weight");
  }
  const auto* vp = FindInit(m, "vp_scatter_idx");
  Check(vp != nullptr && vp->data_type() == onnx::TensorProto::INT64 &&
            vp->dims(0) == 2 * 2 * 2 * 2 && vp->dims(1) == 3,
        "voxel-pool scatter indices [num_cams*W*H*D, 3]");

  // A non-FLOAT weight goes through a Cast named "<weight>.f32.<n>".
  onnx::ModelProto w16 = weights;
  for (auto& t : *w16.mutable_graph()->mutable_initializer()) {
    if (t.name() == "bev_modeling.head.bev_embedding.weight") {
      t.set_data_type(onnx::TensorProto::FLOAT16);
    }
  }
  const auto m16 = onnxsim::ReconstructQwenDrivePerception(kConfig, w16, geo);
  bool cast_ok = false;
  for (const auto& n : m16.graph().node()) {
    if (n.op_type() == "Cast" && n.input_size() == 1 &&
        n.input(0) == "bev_modeling.head.bev_embedding.weight") {
      cast_ok = n.output(0).rfind("bev_modeling.head.bev_embedding.weight.f32.",
                                  0) == 0;
    }
  }
  Check(cast_ok, "FLOAT16 weight cast to FLOAT");

  // Deterministic.
  Check(onnxsim::ReconstructQwenDrivePerception(kConfig, weights, geo)
                .SerializeAsString() == m.SerializeAsString(),
        "deterministic");

  // Errors.
  std::string bad_type = kConfig;
  bad_type.replace(bad_type.find("qwen_drive_perception"), 21, "llama");
  CheckThrows(
      [&] { onnxsim::ReconstructQwenDrivePerception(bad_type, weights, geo); },
      "model_type='llama', expected 'qwen_drive_perception'", "model_type",
      true);
  CheckThrows(
      [&] {
        onnxsim::ReconstructQwenDrivePerception(kConfig, onnx::ModelProto(),
                                                geo);
      },
      "checkpoint is missing required tensor "
      "'bev_modeling.adaptor.stages.0.0.weight'",
      "missing weight", true);
  auto bad_geo = geo;
  bad_geo.vit_w = 3;
  CheckThrows(
      [&] {
        onnxsim::ReconstructQwenDrivePerception(kConfig, weights, bad_geo);
      },
      "frustum grid (W=2, H=2, D=2) does not match the feature/depth map "
      "(feat_w=3, feat_h=2, depth_dim=2)",
      "frustum mismatch", true);
  onnx::ModelProto no_data = weights;
  for (auto& t : *no_data.mutable_graph()->mutable_initializer()) {
    if (t.name().find("in_proj_weight") != std::string::npos)
      t.clear_raw_data();
  }
  CheckThrows(
      [&] { onnxsim::ReconstructQwenDrivePerception(kConfig, no_data, geo); },
      "carries no data", "MHA tensor without data", false);
  onnx::ModelProto bad_split = weights;
  for (auto& t : *bad_split.mutable_graph()->mutable_initializer()) {
    if (t.name().find("in_proj_bias") != std::string::npos) {
      t.set_dims(0, 4);
      t.set_raw_data(onnxsim::EncodeLE(std::vector<float>(4, 1.0f)));
    }
  }
  CheckThrows(
      [&] { onnxsim::ReconstructQwenDrivePerception(kConfig, bad_split, geo); },
      "equal division", "in_proj not divisible by 3", false);
  onnx::ModelProto undecodable = weights;
  for (auto& t : *undecodable.mutable_graph()->mutable_initializer()) {
    if (t.name() == "bev_modeling.head.bev_embedding.weight") {
      t.set_data_type(onnx::TensorProto::UNDEFINED);
      t.set_doc_string("F8_E4M3");
    }
  }
  CheckThrows(
      [&] {
        onnxsim::ReconstructQwenDrivePerception(kConfig, undecodable, geo);
      },
      "has safetensors dtype 'F8_E4M3'", "undecodable dtype", true);
  CheckThrows(
      [&] {
        auto g1 = geo;
        g1.ego2img.pop_back();
        onnxsim::ReconstructQwenDrivePerception(kConfig, weights, g1);
      },
      "num_cams * 16", "calibration size", false);

  // Through the registry, with both calibration forms.
  std::vector<onnxsim::json::Value> e2i, i2e, l2i, l2e;
  for (double v : geo.ego2img) e2i.push_back(onnxsim::json::Value::Double(v));
  for (double v : geo.img2ego) i2e.push_back(onnxsim::json::Value::Double(v));
  l2i = e2i;  // lidar2ego = I, so lidar2img = ego2img
  for (double v : Identity4()) l2e.push_back(onnxsim::json::Value::Double(v));
  auto opts = [&](bool composed) {
    onnxsim::json::Value o = onnxsim::json::Value::Object({});
    auto& mo = o.MutableObject();
    mo["config"] = onnxsim::json::Value::String(kConfig);
    mo["num_cams"] = onnxsim::json::Value::Int(2);
    mo["img_shape"] = onnxsim::json::Value::Array(
        {onnxsim::json::Value::Double(4.0), onnxsim::json::Value::Double(4.0)});
    mo["llm_feat_hw"] = onnxsim::json::Value::Array(
        {onnxsim::json::Value::Double(4.0), onnxsim::json::Value::Double(4.0)});
    mo["vit_feat_hw"] = onnxsim::json::Value::Array(
        {onnxsim::json::Value::Int(2), onnxsim::json::Value::Int(2)});
    if (composed) {
      mo["ego2img"] = onnxsim::json::Value::Array(e2i);
      mo["img2ego"] = onnxsim::json::Value::Array(i2e);
    } else {
      mo["lidar2img"] = onnxsim::json::Value::Array(l2i);
      mo["lidar2ego"] = onnxsim::json::Value::Array(l2e);
    }
    return o.Dump();
  };
  const auto r1 = onnxsim::RunPass("reconstruct_qwen_drive_perception",
                                   {weights}, opts(true));
  const auto r2 = onnxsim::RunPass("reconstruct_qwen_drive_perception",
                                   {weights}, opts(false));
  Check(r1.model.has_value() &&
            r1.model->SerializeAsString() == m.SerializeAsString(),
        "registry (ego2img/img2ego) matches the direct call");
  Check(r2.model.has_value() &&
            r2.model->SerializeAsString() == m.SerializeAsString(),
        "registry (lidar2img/lidar2ego) composes the same calibration");
  const auto& names = r1.info.AsObject().at("weights").AsArray();
  Check(names.size() == declared.size() &&
            names.front().AsString() == declared.front(),
        "info.weights lists the declared weights");
  CheckThrows(
      [&] {
        onnxsim::RunPass("reconstruct_qwen_drive_perception", {weights},
                         R"({"config": "{}", "img_shape": [4, 4],
                             "llm_feat_hw": [4, 4]})");
      },
      "vit_feat_hw", "required option", false);
}

void TestCompose() {
  // lidar2ego: translation (1, 2, 3); lidar2img: scale 2 + shift.
  std::vector<double> l2e = Identity4();
  l2e[3] = 1.0;
  l2e[7] = 2.0;
  l2e[11] = 3.0;
  std::vector<double> l2i = Identity4();
  l2i[0] = 2.0;
  l2i[5] = 2.0;
  l2i[11] = 5.0;
  auto [e2i, i2e] = onnxsim::ComposeQwenDriveCalibration(l2i, l2e, 1);
  // ego2img = l2i @ inv(l2e): inv(l2e) translates by (-1, -2, -3).
  Check(e2i[0] == 2.0 && e2i[3] == -2.0 && e2i[7] == -4.0 && e2i[11] == 2.0,
        "ego2img");
  // img2ego = l2e @ inv(l2i): inv(l2i) = diag(0.5, 0.5, 1) with z shift -5.
  Check(i2e[0] == 0.5 && i2e[3] == 1.0 && i2e[7] == 2.0 && i2e[11] == -2.0,
        "img2ego");
  std::vector<double> singular(16, 0.0);
  CheckThrows([&] { onnxsim::ComposeQwenDriveCalibration(l2i, singular, 1); },
              "singular", "singular lidar2ego", false);
}

}  // namespace

int main() {
  onnxsim::ListPassNames();
  if (onnxsim::FindPass("reconstruct_qwen_drive_perception") == nullptr) {
    onnxsim::RegisterQwenDrivePerceptionPasses();
  }
  try {
    TestBuild();
    TestCompose();
  } catch (const std::exception& e) {
    Check(false, std::string("unexpected exception: ") + e.what());
  }
  if (g_failures == 0) {
    std::printf("ported_qwen_drive_perception_test: all passed\n");
    return 0;
  }
  std::fprintf(stderr, "ported_qwen_drive_perception_test: %d failure(s)\n",
               g_failures);
  return 1;
}
