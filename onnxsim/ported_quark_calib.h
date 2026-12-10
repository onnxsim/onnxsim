// SPDX-License-Identifier: Apache-2.0
//
// C++ ports of two formerly Python-only Quark-compatibility modules, so they
// are reachable from every binding through the pass registry
// (pass_registry.h). tests/test_ported_quark_calib.py exercises them through
// the registry and through the Python modules that now delegate to them.
//
//   QuarkHistogram* / QuarkLwpSelect <- onnxsim/quark_calibration.py
//       AMD Quark's histogram calibrators (Entropy, Distribution, Percentile,
//       LayerwisePercentile) in Quark's growing-histogram layout. The
//       arithmetic reproduces numpy's float32 / float64 evaluation order
//       (np.histogram's uniform-bin index computation and edge search,
//       np.linspace / np.arange edge construction, pairwise np.sum,
//       sequential np.cumsum, float16 storage rounding), so histograms,
//       edges and percentile / distribution ranges are bit-identical to the
//       Python original. The Entropy KL search uses numpy's AVX2 / AVX512F
//       float32 log polynomial (the one np.log runs on x86-64), so on any
//       host the window it picks is the one numpy picks on x86-64.
//   QuarkNamedNodes / QuarkAmpCacheKey <- onnxsim/quark_amp_cache.py
//       quark_named_nodes and cache_key: AMD Quark AutoMixprecision's
//       sensitivity-cache key, the SHA-256 (hex) of a text built from the
//       Quark-renamed baseline nodes and the request -- byte-identical to
//       the Python original's hashlib digest.

#pragma once

#include <onnx/onnx_pb.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace onnxsim {

// One tensor's histogram in Quark's layout (see onnxsim/quark_calibration.py).
struct QuarkHistogramState {
  int64_t num_bins = 0;
  bool absolute = false;
  std::vector<int64_t> hist;  // empty until the first non-empty batch
  std::vector<float> edges;   // hist.size() + 1 values
  bool edges_f16 = false;     // edges are stored as float16 (absolute layout)
  float rmin = 0.0f, rmax = 0.0f;
  bool minmax_f16 = false;  // rmin / rmax came from float16 data
  float threshold = 0.0f;   // signed layout only

  bool started() const { return !hist.empty(); }
};

// QuarkHistogram.add: `data` (already float32 values; `data_f16` when the
// batch was float16, which changes how the absolute layout stores its edges).
// Throws std::invalid_argument where numpy raises (non-finite ranges).
void QuarkHistogramAdd(QuarkHistogramState& h, const std::vector<float>& data,
                       bool data_f16);

std::pair<double, double> QuarkPercentileRange(const QuarkHistogramState& h,
                                               double percentile,
                                               bool symmetric = true);
std::pair<double, double> QuarkDistributionRange(const QuarkHistogramState& h);
std::pair<double, double> QuarkEntropyRange(const QuarkHistogramState& h,
                                            int64_t num_quantized_bins = 128);
// lwp_select: dtype int8 / uint8 / int16 / uint16, metric "mae" / "mse".
std::pair<double, double> QuarkLwpSelect(const QuarkHistogramState& h,
                                         const std::vector<double>& candidates,
                                         const std::string& dtype,
                                         const std::string& metric = "mae",
                                         bool symmetric = true);

// numpy's AVX2 / AVX512F float32 log (exposed for the test).
float NumpySimdLogF32(float x);

struct QuarkNamedNode {
  std::string name, op_type;
  std::vector<std::string> inputs, outputs;
};

// quark_named_nodes: every node of `model` with Quark's quantizer naming.
std::vector<QuarkNamedNode> QuarkNamedNodes(const onnx::ModelProto& model);

// cache_key: SHA-256 hex digest of Quark's compute_cache_key text.
std::string QuarkAmpCacheKey(std::vector<QuarkNamedNode> nodes,
                             std::vector<std::string> target_op_types,
                             const std::string& config_repr,
                             std::vector<std::string> include_layers,
                             std::vector<std::string> exclude_layers);

// Registers quark_histogram_update, quark_histogram_range,
// quark_histogram_ranges, quark_amp_named_nodes and quark_amp_cache_key.
void RegisterQuarkCalibPasses();

}  // namespace onnxsim
