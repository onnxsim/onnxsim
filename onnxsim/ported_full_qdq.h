// SPDX-License-Identifier: Apache-2.0
//
// C++ port of onnxsim/full_qdq.py: whole-graph static QDQ quantization for
// NPU backends (QNN HTP, AMD Quark's NPU presets, ...). Every float
// activation touching a quantized node gets a calibrated QuantizeLinear ->
// DequantizeLinear pair, Conv/ConvTranspose/Gemm/MatMul weights become int8
// (per output channel by default), biases int32 at input_scale *
// weight_scale, data-movement ops share their input's parameters, a Relu is
// folded into its producer's output quantizer, and the long list of AMD Quark
// placement / quantizer options is reproduced (see the Python module's
// docstring and quantize_full_qdq's for every rule).
//
//   QuantizeFullQdq           <- quantize_full_qdq (with precomputed ranges)
//   ListFullQdqActivations    <- the activations quantize_full_qdq needs a
//                                range for (what it calibrates)
//   QuantizedIo               <- quantized_io
//   SamplingCoordinateTensors <- sampling_coordinate_tensors
//
// The port is faithful: same node / tensor names, node and initializer order,
// initializer encoding (numpy_helper.from_array's little-endian raw_data,
// helper.make_tensor's typed fields), numpy's float32 / float64 / float16
// intermediate precision, round-half-to-even and pairwise summation, so the
// serialized models agree byte for byte with the Python original.
//
// Calibration stays in Python: quantize_full_qdq's calibration runs
// onnxsim.calibration.calibrate (ONNX Runtime with user-chosen providers and
// a dozen histogram / MSE / entropy / power-of-two methods). The Python
// function asks list_full_qdq_activations what to calibrate, calibrates the
// prepared model it returns, and hands the ranges to quantize_full_qdq.

#pragma once

#include <onnx/onnx_pb.h>

#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace onnxsim {

// quantize_full_qdq's keyword arguments (everything but the calibration
// ones: calibration_data, method, providers, calibrate_options and
// asymmetric_minmse_pof2, which only gate / configure calibration). The
// defaults are the Python defaults.
struct FullQdqOptions {
  std::string activation_dtype = "uint8";
  bool per_channel = true;
  std::optional<std::vector<std::string>> op_types;  // nullopt: all
  std::vector<std::string> exclude_op_types;
  std::vector<std::string> exclude_nodes;
  std::vector<std::string> skip_nodes;
  bool fold_relu = true;
  std::map<std::string, std::string> tensor_dtypes;
  std::optional<bool> symmetric_activations;
  bool power_of_two = false;
  std::string weight_dtype = "int8";
  bool convert_inputs = true;
  std::string pof2_mode = "ceil";
  bool int8_bias = false;
  bool int8_constants = false;
  bool reduce_range = false;
  bool softmax_unit_range = false;
  bool align_eltwise_dtype = false;
  bool ort_gemm_beta = false;
  bool prelu_slope_per_row = false;
  bool excluded_nodes_stay_float = true;
  std::optional<bool> adjust_bias_scale;
  std::map<std::string, bool> tensor_symmetric;
  std::optional<std::vector<std::string>> remove_qdq_after;
  std::vector<std::string> remove_qdq_producers = {
      "Conv",   "Add",  "MaxPool", "AveragePool", "GlobalAveragePool",
      "MatMul", "Gemm", "ConvTranspose"};
  std::optional<bool> fold_activation;
  bool adjust_activation_ranges = false;
  bool quantize_prelu_slope = false;
  std::vector<std::string> align_ops;
  std::vector<std::string> unshared_ops;
  bool quantize_bias = true;
  bool weight_symmetric = true;
  std::vector<std::string> shared_ops;
  bool float_clamp_input = false;
  std::vector<std::string> contrib_ops;
  // keep_constants=True (keep_all_constants) or an iterable of names.
  bool keep_all_constants = false;
  std::vector<std::string> keep_constant_names;
  std::optional<std::string> fake_weight_dtype;
  // fake_weight_attributes as a JSON object {op_type: {attr: value}} ("" =
  // none).
  std::string fake_weight_attributes_json;
  bool fake_int32_bias = false;
  bool quark_fp16 = false;
};

// Calibrated ranges, {tensor: (min, max)}.
using FullQdqRanges =
    std::unordered_map<std::string, std::pair<double, double>>;

// quantize_full_qdq with every activation's range given in `ranges`
// (ListFullQdqActivations says which; extra entries are used too, as the
// Python original uses every calibrated range). Throws std::invalid_argument
// with the Python ValueError's message on bad options or a missing range.
// `warnings` (optional) receives the UserWarning texts the Python original
// emits.
onnx::ModelProto QuantizeFullQdq(const onnx::ModelProto& model,
                                 const FullQdqRanges& ranges,
                                 const FullQdqOptions& options,
                                 std::vector<std::string>* warnings = nullptr);

// The activations quantize_full_qdq needs a range for, in its order. With
// `prepared`, also the model as quantize_full_qdq calibrates it (Constant
// nodes folded into initializers per keep_constants, shapes inferred).
std::vector<std::string> ListFullQdqActivations(
    const onnx::ModelProto& model, const FullQdqOptions& options,
    onnx::ModelProto* prepared = nullptr);

struct QuantizedIoEntry {
  std::string tensor;
  double scale;
  int64_t zero_point;
  std::string dtype;  // numpy dtype name of the zero point ("uint8", ...)
  bool nhwc = false;
};

// quantized_io: graph inputs whose only consumer is their QuantizeLinear and
// graph outputs produced by a DequantizeLinear become the integer tensors.
// nullopt inputs / outputs: every eligible one.
onnx::ModelProto QuantizedIo(
    const onnx::ModelProto& model,
    const std::optional<std::vector<std::string>>& inputs,
    const std::optional<std::vector<std::string>>& outputs,
    const std::vector<std::string>& nhwc_inputs,
    std::vector<QuantizedIoEntry>* info);

// sampling_coordinate_tensors: the backward slice of every GridSample's grid.
std::vector<std::string> SamplingCoordinateTensors(
    const onnx::ModelProto& model,
    const std::vector<std::string>& stop_op_types = {"Gemm", "MatMul",
                                                     "Conv"});

// Registers quantize_full_qdq, list_full_qdq_activations, quantized_io and
// sampling_coordinate_tensors with the pass registry.
void RegisterFullQdqPasses();

}  // namespace onnxsim
