// SPDX-License-Identifier: Apache-2.0
//
// C++ ports of three formerly Python-only modules, so they are reachable from
// every binding through the pass registry (pass_registry.h). Each function is
// a faithful port of the named Python function -- same placement heuristic,
// same emitted nodes, functions, initializers and names, same node order --
// and the Python module now delegates to it. tests/test_ported_partition.py
// exercises them through the registry.
//
//   PartitionGraph               <- onnxsim/graph_partition.py partition_graph
//   ExportPartitionedModel       <- onnxsim/partition_export.py
//                                   export_partitioned_model
//   QuantizeWeightOnlyDropByDrop <- onnxsim/drop_by_drop.py
//                                   quantize_weight_only_drop_by_drop
//   SelectDropByDropPrefix       <- onnxsim/drop_by_drop.py
//                                   select_drop_by_drop_prefix
//
// QuantizeWeightOnlyDropByDrop reproduces numpy bit for bit: the centroid
// seeding is numpy's `default_rng(seed).choice(n, k, replace=False)`
// (SeedSequence -> PCG64 -> Lemire bounded integers -> Floyd's algorithm or
// a tail shuffle), and every sum follows numpy's reduction order (pairwise
// along a contiguous axis, sequential down rows). It is not the same scheme
// as the older "apply_drop_by_drop" pass (passes/drop_by_drop.h), which folds
// the reconstruction into a dense weight with a deterministic seeding.

#pragma once

#include <onnx/onnx_pb.h>

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace onnxsim {

// ---------------------------------------------------------------------------
// graph_partition

struct DevicePartition {
  std::string device;
  std::vector<int64_t> node_indices;  // graph order
  bool convex = true;
};

struct DevicePartitionPlan {
  // (node index, device) in the order the heuristic placed them (heavy ops,
  // then their fused activations, then everything else in graph order).
  std::vector<std::pair<int64_t, std::string>> assignment;
  std::vector<DevicePartition> partitions;
  // (tensor, producer device, consumer device).
  std::vector<std::tuple<std::string, std::string, std::string>>
      boundary_tensors;
  // Bytes moved across the boundaries; nullopt when a boundary tensor's
  // static size is unknown (no inferred shape, a symbolic or unknown dim, a
  // scalar, or an element type without a fixed width).
  std::optional<int64_t> transfer_bytes;
  int64_t heavy_on_primary = 0;
  int64_t heavy_total = 0;
  std::vector<int64_t> hazards;
};

// Places `model`'s nodes on `primary` ("webnn" or "webgpu"), falling back
// through `fallback` in order ("cpu" is appended when missing). Throws
// std::invalid_argument for an unknown device. With `compute_transfer` the
// model is shape-inferred (onnx shape inference) to size the boundary
// tensors; without it `transfer_bytes` is left unset.
DevicePartitionPlan PartitionGraph(const onnx::ModelProto& model,
                                   const std::string& primary,
                                   const std::vector<std::string>& fallback =
                                       {"cpu"},
                                   bool compute_transfer = true);

// ---------------------------------------------------------------------------
// partition_export

struct PartitionFunctionInfo {
  std::string name;
  std::string device;
  int64_t node_count = 0;
  std::vector<int64_t> node_indices;
};

struct PartitionSkip {
  std::string device;
  std::vector<int64_t> node_indices;
  std::string reason;
};

struct PartitionExportResult {
  onnx::ModelProto model;
  std::vector<PartitionFunctionInfo> functions;
  int64_t inline_nodes = 0;
  std::vector<PartitionSkip> skipped;
};

// Every convex same-device region of PartitionGraph's plan with at least
// `min_nodes` nodes and no subgraph attribute becomes one call to a
// model-local function in the "onnxsim.partition" domain.
PartitionExportResult ExportPartitionedModel(
    const onnx::ModelProto& model, const std::string& primary,
    const std::vector<std::string>& fallback = {"cpu"}, int64_t min_nodes = 2);

// ---------------------------------------------------------------------------
// drop_by_drop

// Rewrites every MatMul / vanilla Gemm with a constant 2-D float32 weight
// whose K is divisible by `group_dim` into `num_codebooks` Gather lookups
// summed by a running Add chain ({W}_dbd_partial1 .. partial{K}), reshaped
// (and transposed) back to the weight's shape.
onnx::ModelProto QuantizeWeightOnlyDropByDrop(const onnx::ModelProto& model,
                                              int64_t group_dim = 8,
                                              int64_t num_codebooks = 4,
                                              int64_t codebook_size = 256,
                                              int64_t num_iterations = 10,
                                              uint64_t seed = 0,
                                              int64_t* num_layers = nullptr);

// Rewires every Drop-by-Drop layer's Reshape to read its {W}_dbd_partial{k}
// sum. Throws std::invalid_argument when k < 1 or k exceeds a layer's stages.
onnx::ModelProto SelectDropByDropPrefix(const onnx::ModelProto& model,
                                        int64_t k,
                                        int64_t* num_layers = nullptr);

// Registers "partition_graph", "export_partitioned_model",
// "quantize_weight_only_drop_by_drop" and "select_drop_by_drop_prefix".
void RegisterPartitionPasses();

}  // namespace onnxsim
