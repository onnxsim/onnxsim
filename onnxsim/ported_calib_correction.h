// SPDX-License-Identifier: Apache-2.0
//
// C++ ports of two formerly Python-only, calibration-driven graph
// corrections, so they are reachable from every binding through the pass
// registry (pass_registry.h). Each function is a faithful port of the named
// Python function -- same candidate search, same emitted nodes, initializer
// and value names, same node order, and the same float64 statistics (summed
// in the same order numpy reduces them, so the float32 tensors written back
// are bit-identical given the same executor outputs). The Python modules now
// delegate to them; tests/test_ported_calib_correction.py exercises them
// through the registry.
//
//   CorrectBias           <- onnxsim/bias_correction.py correct_bias
//   CorrectSpatialBias    <- onnxsim/bias_correction.py correct_spatial_bias
//   FindRecoverableConvs  <- onnxsim/bn_recovery.py find_recoverable_convs
//   FindRecoveredBnNodes  <- onnxsim/bn_recovery.py find_recovered_bn_nodes
//   InsertIdentityBn      <- onnxsim/bn_recovery.py insert_identity_bn
//   CalibrateRecoveredBn  <- onnxsim/bn_recovery.py calibrate_recovered_bn
//   RecoverBatchNorm      <- onnxsim/bn_recovery.py recover_batch_norm
//
// Calibration batches are `{graph input name: TensorProto}` maps, the same
// shape every calibration-driven pass uses. A graph input missing from a
// batch throws std::invalid_argument, unless it has an initializer (then the
// initializer's value is used, as onnxruntime does). Generating random
// calibration data when none is given stays in the Python wrappers.

#pragma once

#include <onnx/onnx_pb.h>

#include <optional>
#include <string>
#include <vector>

#include "pass_registry.h"  // CalibrationData

struct ModelExecutor;

namespace onnxsim {

// Empirical Bias Correction: for every Conv/Gemm/MatMul/Resize node present
// (by first-output name) in both models, measures the per-output-channel mean
// of `float_output - quantized_output` over `calibration` and, where its
// largest magnitude exceeds `correction_threshold`, splices
// `Add(<renamed producer output>, correction)` back under the original output
// name in (a copy of) `quantized_model`. `corrected` (when non-null) receives
// the corrected tensor names in application order.
onnx::ModelProto CorrectBias(const onnx::ModelProto& float_model,
                             const onnx::ModelProto& quantized_model,
                             const ModelExecutor& executor,
                             const CalibrationData& calibration,
                             double correction_threshold = 1e-12,
                             std::vector<std::string>* corrected = nullptr);

// Per-position variant for 4-D Conv/Resize outputs: fits a per-channel
// `grid_size` x `grid_size` grid of mean error on the leading part of
// `calibration`, smooths it back to full resolution bilinearly, and applies
// it only where it reduces squared error on the trailing
// `validation_fraction` held out. Fewer than two batches is a no-op.
// `grid_size` < 1 throws std::invalid_argument.
onnx::ModelProto CorrectSpatialBias(
    const onnx::ModelProto& float_model, const onnx::ModelProto& modified_model,
    const ModelExecutor& executor, const CalibrationData& calibration,
    int64_t grid_size = 8, double validation_fraction = 0.3,
    std::vector<std::string>* corrected = nullptr);

struct RecoveredBatchNorm {
  std::string conv_output_name;
  std::string input_name;
  std::string node_name;
  std::string scale_name;
  std::string bias_name;
  std::string mean_name;
  std::string var_name;
  int64_t channels = 0;
};

// Output names of every Conv/ConvTranspose with a static FLOAT weight that is
// not already followed by a BatchNormalization.
std::vector<std::string> FindRecoverableConvs(const onnx::ModelProto& model);

// Every BatchNormalization whose name contains "_bn_recovery".
std::vector<RecoveredBatchNorm> FindRecoveredBnNodes(
    const onnx::ModelProto& model);

// Splices an identity-initialized BatchNormalization after each named
// Conv/ConvTranspose output (nullopt: every FindRecoverableConvs candidate).
// An explicit name that is not a Conv/ConvTranspose output with an
// initializer weight throws std::invalid_argument (same messages as the
// Python original).
onnx::ModelProto InsertIdentityBn(
    const onnx::ModelProto& model,
    const std::optional<std::vector<std::string>>& conv_output_names,
    double epsilon = 1e-5,
    std::vector<RecoveredBatchNorm>* recovered = nullptr);

// Sets each recovered node's mean/var to the per-channel statistics of its
// input over `calibration` and, with `target_model`, its scale/bias to the
// target activation's std/mean at the same tensor name. `node_names`
// restricts the nodes calibrated (nullopt: all).
onnx::ModelProto CalibrateRecoveredBn(
    const onnx::ModelProto& model, const ModelExecutor& executor,
    const CalibrationData& calibration,
    const onnx::ModelProto* target_model = nullptr,
    const std::optional<std::vector<std::string>>& node_names = std::nullopt);

// InsertIdentityBn followed by CalibrateRecoveredBn (skipped -- no executor
// call at all -- when nothing was inserted).
onnx::ModelProto RecoverBatchNorm(
    const onnx::ModelProto& model,
    const std::optional<std::vector<std::string>>& conv_output_names,
    double epsilon, const ModelExecutor& executor,
    const CalibrationData& calibration,
    const onnx::ModelProto* target_model = nullptr,
    std::vector<RecoveredBatchNorm>* recovered = nullptr);

// Registers the functions above with the pass registry as "correct_bias",
// "correct_spatial_bias", "find_recoverable_convs",
// "find_recovered_bn_nodes", "insert_identity_bn", "calibrate_recovered_bn",
// "calibrate_recovered_bn_to_target", "recover_batch_norm" and
// "recover_batch_norm_to_target" (the *_to_target variants take the
// target_model as a second model input).
void RegisterCalibCorrectionPasses();

}  // namespace onnxsim
