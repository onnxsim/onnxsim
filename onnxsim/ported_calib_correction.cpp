// SPDX-License-Identifier: Apache-2.0
//
// See ported_calib_correction.h. Ports of onnxsim/bias_correction.py
// (correct_bias, correct_spatial_bias) and onnxsim/bn_recovery.py.
//
// Numerical parity. The Python originals accumulate their statistics in
// float64 with numpy reductions and cast the result to float32. numpy's
// summation order is not "left to right": an `add.reduce` drops size-1 axes,
// coalesces adjacent axes that are all reduced (or all kept), and then either
// adds whole rows elementwise (innermost coalesced axis kept) or adds a
// pairwise sum of each innermost run (innermost axis reduced). NumpyReduce
// below reproduces exactly that order, so given the same float32 activations
// the float32 corrections/statistics written here are bit-identical to the
// originals'. Floating-point contraction is disabled for the same reason
// (an FMA would round differently from numpy's separate multiply and add).

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include "ported_calib_correction.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "dlpack/dlpack.h"
#include "dlpack_bridge.h"
#include "json_lite.h"
#include "onnxsim.h"
#include "pass_registry.h"
#include "raw_data_le.h"

namespace onnxsim {

namespace {

// ---------------------------------------------------------------------------
// Naming helpers (bias_correction._all_names / _unique_name)

std::unordered_set<std::string> AllNames(const onnx::GraphProto& graph) {
  std::unordered_set<std::string> names;
  for (const auto& t : graph.initializer()) names.insert(t.name());
  for (const auto& vi : graph.input()) names.insert(vi.name());
  for (const auto& vi : graph.output()) names.insert(vi.name());
  for (const auto& vi : graph.value_info()) names.insert(vi.name());
  for (const auto& n : graph.node()) {
    if (!n.name().empty()) names.insert(n.name());
    for (const auto& s : n.input()) names.insert(s);
    for (const auto& s : n.output()) names.insert(s);
  }
  return names;
}

std::string UniqueName(const std::string& base,
                       std::unordered_set<std::string>& taken) {
  std::string name = base;
  int64_t i = 0;
  while (taken.count(name) != 0) {
    ++i;
    name = base + "_" + std::to_string(i);
  }
  taken.insert(name);
  return name;
}

// Python's repr() of a str, for error messages (single quotes unless the
// string contains one and no double quote).
std::string Repr(const std::string& s) {
  const bool has_single = s.find('\'') != std::string::npos;
  const bool has_double = s.find('"') != std::string::npos;
  const char q = (has_single && !has_double) ? '"' : '\'';
  std::string out(1, q);
  for (char c : s) {
    if (c == '\\' || c == q) out += '\\';
    out += c;
  }
  out += q;
  return out;
}

// ---------------------------------------------------------------------------
// numpy-order float64 reductions

// numpy's pairwise_sum (loops_utils.h.src), PW_BLOCKSIZE 128.
double PairwiseSum(const double* a, int64_t n) {
  if (n < 8) {
    double res = -0.0;
    for (int64_t i = 0; i < n; ++i) res += a[i];
    return res;
  }
  if (n <= 128) {
    double r[8];
    for (int j = 0; j < 8; ++j) r[j] = a[j];
    int64_t i = 8;
    for (; i < n - (n % 8); i += 8) {
      for (int j = 0; j < 8; ++j) r[j] += a[i + j];
    }
    double res =
        ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) res += a[i];
    return res;
  }
  int64_t n2 = n / 2;
  n2 -= n2 % 8;
  return PairwiseSum(a, n2) + PairwiseSum(a + n2, n - n2);
}

// `np.add.reduce` of a C-contiguous float64 array of `shape` over every axis
// whose `keep` flag is false, in numpy's own summation order (see the file
// comment). Returns the kept axes' values in C order.
std::vector<double> NumpyReduce(const std::vector<double>& data,
                                const std::vector<int64_t>& shape,
                                const std::vector<bool>& keep) {
  const size_t rank = shape.size();
  int64_t out_size = 1;
  for (size_t i = 0; i < rank; ++i) {
    if (keep[i]) out_size *= shape[i];
  }
  std::vector<double> out(static_cast<size_t>(out_size), 0.0);
  if (data.empty()) return out;

  // Output stride of each input axis (0 for reduced axes).
  std::vector<int64_t> out_stride(rank, 0);
  {
    int64_t s = 1;
    for (size_t i = rank; i-- > 0;) {
      if (keep[i]) {
        out_stride[i] = s;
        s *= shape[i];
      }
    }
  }
  // Coalesced dims (size-1 axes dropped): only the innermost one matters.
  int64_t inner_len = 1;
  bool inner_kept = true;
  bool any = false;
  for (size_t i = 0; i < rank; ++i) {
    if (shape[i] == 1) continue;
    if (any && inner_kept == keep[i]) {
      inner_len *= shape[i];
    } else {
      inner_len = shape[i];
      inner_kept = keep[i];
      any = true;
    }
  }
  if (!any) {
    out[0] = out[0] + data[0];
    return out;
  }

  const int64_t total = static_cast<int64_t>(data.size());
  const int64_t step = inner_kept ? 1 : inner_len;
  std::vector<int64_t> idx(rank, 0);
  int64_t out_index = 0;
  for (int64_t flat = 0; flat < total; flat += step) {
    if (inner_kept) {
      out[static_cast<size_t>(out_index)] += data[static_cast<size_t>(flat)];
    } else {
      out[static_cast<size_t>(out_index)] +=
          PairwiseSum(data.data() + flat, inner_len);
    }
    // Advance the multi-index by `step` elements (step divides the trailing
    // block exactly, so carry from the right).
    int64_t carry = step;
    for (size_t i = rank; i-- > 0 && carry > 0;) {
      const int64_t dim = shape[i];
      const int64_t v = idx[i] + carry;
      const int64_t new_idx = v % dim;
      carry = v / dim;
      out_index += (new_idx - idx[i]) * out_stride[i];
      idx[i] = new_idx;
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Executor plumbing

struct Activation {
  std::vector<int64_t> shape;
  std::vector<double> data;  // C-contiguous, converted to float64
};

double HalfToDouble(uint16_t h) {
  const int sign = (h >> 15) & 1;
  const int exp = (h >> 10) & 0x1f;
  const int mant = h & 0x3ff;
  double v;
  if (exp == 0) {
    v = std::ldexp(static_cast<double>(mant), -24);
  } else if (exp == 31) {
    v = mant ? std::nan("") : INFINITY;
  } else {
    v = std::ldexp(static_cast<double>(mant | 0x400), exp - 25);
  }
  return sign ? -v : v;
}

double Bf16ToDouble(uint16_t b) {
  const uint32_t bits = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

template <typename T>
void DecodeAs(const std::string& raw, std::vector<double>* out) {
  for (const T& v : DecodeLE<T>(raw)) out->push_back(static_cast<double>(v));
}

// np.asarray(x, dtype=np.float64) of an executor output; false for
// non-numeric outputs.
bool ToActivation(const DLManagedTensor* t, Activation* a) {
  const onnx::TensorProto tp = dlpack::ToTensorProto(t->dl_tensor);
  a->shape.assign(tp.dims().begin(), tp.dims().end());
  a->data.clear();
  int64_t numel = 1;
  for (int64_t d : a->shape) numel *= d;
  a->data.reserve(static_cast<size_t>(numel));
  const std::string& raw = tp.raw_data();
  switch (tp.data_type()) {
    case onnx::TensorProto::FLOAT:
      DecodeAs<float>(raw, &a->data);
      break;
    case onnx::TensorProto::DOUBLE:
      DecodeAs<double>(raw, &a->data);
      break;
    case onnx::TensorProto::INT8:
      DecodeAs<int8_t>(raw, &a->data);
      break;
    case onnx::TensorProto::UINT8:
      DecodeAs<uint8_t>(raw, &a->data);
      break;
    case onnx::TensorProto::BOOL:
      DecodeAs<uint8_t>(raw, &a->data);
      break;
    case onnx::TensorProto::INT16:
      DecodeAs<int16_t>(raw, &a->data);
      break;
    case onnx::TensorProto::UINT16:
      DecodeAs<uint16_t>(raw, &a->data);
      break;
    case onnx::TensorProto::INT32:
      DecodeAs<int32_t>(raw, &a->data);
      break;
    case onnx::TensorProto::UINT32:
      DecodeAs<uint32_t>(raw, &a->data);
      break;
    case onnx::TensorProto::INT64:
      DecodeAs<int64_t>(raw, &a->data);
      break;
    case onnx::TensorProto::UINT64:
      DecodeAs<uint64_t>(raw, &a->data);
      break;
    case onnx::TensorProto::FLOAT16:
      for (uint16_t v : DecodeLE<uint16_t>(raw))
        a->data.push_back(HalfToDouble(v));
      break;
    case onnx::TensorProto::BFLOAT16:
      for (uint16_t v : DecodeLE<uint16_t>(raw))
        a->data.push_back(Bf16ToDouble(v));
      break;
    default:
      return false;
  }
  return static_cast<int64_t>(a->data.size()) == numel;
}

// _add_probe_outputs: the model with every name in `names` exposed as an
// extra (untyped) graph output.
onnx::ModelProto AddProbeOutputs(const onnx::ModelProto& model,
                                 const std::vector<std::string>& names) {
  onnx::ModelProto probe = model;
  std::unordered_set<std::string> existing;
  for (const auto& o : probe.graph().output()) existing.insert(o.name());
  for (const auto& name : names) {
    if (existing.insert(name).second) {
      probe.mutable_graph()->add_output()->set_name(name);
    }
  }
  return probe;
}

// Runs `probe` on one calibration batch and returns {output name -> value}
// for the requested `names` (missing / non-numeric outputs are absent).
std::unordered_map<std::string, Activation> RunProbe(
    const ModelExecutor& executor, const onnx::ModelProto& probe,
    const std::unordered_map<std::string, onnx::TensorProto>& batch,
    const std::vector<std::string>& names, const char* fn_name) {
  const auto& graph = probe.graph();
  std::unordered_set<std::string> initializer_names;
  for (const auto& t : graph.initializer()) initializer_names.insert(t.name());
  bool drop_defaulted = false;
  for (const auto& gi : graph.input()) {
    if (batch.count(gi.name()) != 0) continue;
    if (initializer_names.count(gi.name()) == 0) {
      throw std::invalid_argument(std::string(fn_name) +
                                  ": calibration batch is missing required "
                                  "graph input '" +
                                  gi.name() + "'");
    }
    drop_defaulted = true;
  }
  const onnx::ModelProto* to_run = &probe;
  onnx::ModelProto stripped;
  if (drop_defaulted) {
    // An input with an initializer the batch does not feed keeps its
    // initializer value (onnxruntime's behavior for the Python original).
    stripped = probe;
    auto* inputs = stripped.mutable_graph()->mutable_input();
    inputs->Clear();
    for (const auto& gi : graph.input()) {
      if (batch.count(gi.name()) != 0) *inputs->Add() = gi;
    }
    to_run = &stripped;
  }
  std::vector<DLManagedTensorPtr> input_dls;
  std::vector<const DLManagedTensor*> input_ptrs;
  for (const auto& gi : to_run->graph().input()) {
    input_dls.emplace_back(
        dlpack::FromTensorProtoBorrowing(batch.at(gi.name())));
    input_ptrs.push_back(input_dls.back().get());
  }
  std::vector<DLManagedTensorPtr> outputs = executor.Run(*to_run, input_ptrs);

  std::unordered_set<std::string> wanted(names.begin(), names.end());
  std::unordered_map<std::string, Activation> result;
  const int n_out = to_run->graph().output_size();
  for (int i = 0; i < n_out && static_cast<size_t>(i) < outputs.size(); ++i) {
    const std::string& name = to_run->graph().output(i).name();
    if (wanted.count(name) == 0 || result.count(name) != 0 || !outputs[i]) {
      continue;
    }
    Activation a;
    if (ToActivation(outputs[i].get(), &a)) result.emplace(name, std::move(a));
  }
  return result;
}

onnx::TensorProto FloatTensor(const std::string& name,
                              const std::vector<int64_t>& dims,
                              const std::vector<float>& values) {
  // onnx.numpy_helper.from_array(float32 array, name)
  onnx::TensorProto t;
  for (int64_t d : dims) t.add_dims(d);
  t.set_data_type(onnx::TensorProto::FLOAT);
  t.set_name(name);
  t.set_raw_data(EncodeLE<float>(values));
  return t;
}

// _splice_add_correction
void SpliceAddCorrection(onnx::ModelProto* model,
                         const std::string& output_name,
                         const std::vector<int64_t>& dims,
                         const std::vector<float>& correction,
                         const std::string& prefix,
                         std::unordered_set<std::string>& taken) {
  auto* graph = model->mutable_graph();
  int producer_idx = -1;
  int output_index = -1;
  for (int i = 0; i < graph->node_size() && producer_idx < 0; ++i) {
    const auto& n = graph->node(i);
    for (int oi = 0; oi < n.output_size(); ++oi) {
      if (n.output(oi) == output_name) {
        producer_idx = i;
        output_index = oi;
        break;
      }
    }
  }
  if (producer_idx < 0) return;

  const std::string pre =
      UniqueName(output_name + "_" + prefix + "_pre", taken);
  graph->mutable_node(producer_idx)->set_output(output_index, pre);
  const std::string scale = UniqueName(output_name + "_" + prefix, taken);
  *graph->add_initializer() = FloatTensor(scale, dims, correction);

  onnx::NodeProto add;
  add.add_input(pre);
  add.add_input(scale);
  add.add_output(output_name);
  add.set_name(UniqueName(output_name + "_" + prefix + "_add", taken));
  add.set_op_type("Add");
  auto* nodes = graph->mutable_node();
  nodes->Add(std::move(add));
  for (int i = nodes->size() - 1; i > producer_idx + 1; --i) {
    nodes->SwapElements(i, i - 1);
  }
}

int CorrectableAxis(const std::string& op_type, bool* ok) {
  *ok = true;
  if (op_type == "Conv" || op_type == "Resize") return 1;
  if (op_type == "Gemm" || op_type == "MatMul") return -1;
  *ok = false;
  return 0;
}

std::unordered_set<std::string> NodeOutputs(const onnx::GraphProto& g) {
  std::unordered_set<std::string> out;
  for (const auto& n : g.node()) {
    for (const auto& s : n.output()) out.insert(s);
  }
  return out;
}

// Python's float32-vs-Python-float comparison under NEP 50 (numpy 2): the
// threshold is cast to float32 first.
bool AllWithinThreshold(const std::vector<float>& values, double threshold) {
  float max_abs = 0.0f;
  for (float v : values) {
    if (std::isnan(v))
      return false;  // np.max propagates NaN; NaN <= x is false
    max_abs = std::max(max_abs, std::fabs(v));
  }
  return max_abs <= static_cast<float>(threshold);
}

}  // namespace

// ---------------------------------------------------------------------------
// correct_bias

onnx::ModelProto CorrectBias(const onnx::ModelProto& float_model,
                             const onnx::ModelProto& quantized_model,
                             const ModelExecutor& executor,
                             const CalibrationData& calibration,
                             double correction_threshold,
                             std::vector<std::string>* corrected_names) {
  const std::unordered_set<std::string> quantized_outputs =
      NodeOutputs(quantized_model.graph());
  std::vector<std::pair<std::string, int>> candidates;
  for (const auto& n : float_model.graph().node()) {
    bool ok = false;
    const int axis = CorrectableAxis(n.op_type(), &ok);
    if (!ok || n.output_size() == 0 ||
        quantized_outputs.count(n.output(0)) == 0) {
      continue;
    }
    candidates.emplace_back(n.output(0), axis);
  }
  if (candidates.empty()) return quantized_model;

  std::vector<std::string> names;
  for (const auto& c : candidates) names.push_back(c.first);
  const onnx::ModelProto float_probe = AddProbeOutputs(float_model, names);
  const onnx::ModelProto quantized_probe =
      AddProbeOutputs(quantized_model, names);

  std::vector<std::string> order;  // first-seen order of `sums`' keys
  std::unordered_map<std::string, std::vector<double>> sums;
  std::unordered_map<std::string, int64_t> counts;
  std::unordered_map<std::string, int64_t> ranks;
  for (const auto& batch : calibration) {
    auto f_out = RunProbe(executor, float_probe, batch, names, "correct_bias");
    auto q_out =
        RunProbe(executor, quantized_probe, batch, names, "correct_bias");
    for (const auto& [name, axis] : candidates) {
      auto fit = f_out.find(name);
      auto qit = q_out.find(name);
      if (fit == f_out.end() || qit == q_out.end()) continue;
      const Activation& f = fit->second;
      const Activation& q = qit->second;
      if (f.shape != q.shape || f.shape.empty()) continue;
      const int64_t rank = static_cast<int64_t>(f.shape.size());
      const int64_t ch = axis >= 0 ? axis : rank + axis;
      if (ch < 0 || ch >= rank || f.shape[ch] == 0) continue;
      std::vector<double> diff(f.data.size());
      for (size_t i = 0; i < diff.size(); ++i) diff[i] = f.data[i] - q.data[i];
      std::vector<bool> keep(static_cast<size_t>(rank), false);
      keep[static_cast<size_t>(ch)] = true;
      std::vector<double> channel_sum = NumpyReduce(diff, f.shape, keep);
      const int64_t channel_count =
          static_cast<int64_t>(diff.size()) / f.shape[ch];
      auto sit = sums.find(name);
      if (sit != sums.end()) {
        if (sit->second.size() != channel_sum.size()) continue;
        for (size_t c = 0; c < channel_sum.size(); ++c) {
          sit->second[c] = sit->second[c] + channel_sum[c];
        }
        counts[name] += channel_count;
      } else {
        order.push_back(name);
        sums.emplace(name, std::move(channel_sum));
        counts[name] = channel_count;
        ranks[name] = rank;
      }
    }
  }

  onnx::ModelProto corrected = quantized_model;
  std::unordered_set<std::string> taken = AllNames(corrected.graph());
  std::unordered_map<std::string, int> axis_by_name;
  for (const auto& c : candidates)
    axis_by_name[c.first] = c.second;  // last wins

  for (const auto& name : order) {
    const std::vector<double>& total = sums[name];
    const double count = static_cast<double>(counts[name]);
    std::vector<float> correction(total.size());
    for (size_t c = 0; c < total.size(); ++c) {
      correction[c] = static_cast<float>(total[c] / count);
    }
    if (correction.empty() ||
        AllWithinThreshold(correction, correction_threshold)) {
      continue;
    }
    const int64_t rank = ranks[name];
    const int axis = axis_by_name[name];
    const int64_t ch = axis >= 0 ? axis : rank + axis;
    std::vector<int64_t> dims(static_cast<size_t>(rank), 1);
    dims[static_cast<size_t>(ch)] = static_cast<int64_t>(correction.size());
    SpliceAddCorrection(&corrected, name, dims, correction, "bias_correction",
                        taken);
    if (corrected_names) corrected_names->push_back(name);
  }
  return corrected;
}

// ---------------------------------------------------------------------------
// correct_spatial_bias

namespace {

// np.array_split(np.arange(n), sections) -> [start, end) ranges.
std::vector<std::pair<int64_t, int64_t>> ArraySplit(int64_t n,
                                                    int64_t sections) {
  std::vector<std::pair<int64_t, int64_t>> out;
  const int64_t each = n / sections;
  const int64_t extras = n % sections;
  int64_t start = 0;
  for (int64_t i = 0; i < sections; ++i) {
    const int64_t len = each + (i < extras ? 1 : 0);
    out.emplace_back(start, start + len);
    start += len;
  }
  return out;
}

// _block_average: [C, H, W] -> [C, gh, gw].
std::vector<double> BlockAverage(const std::vector<double>& a, int64_t c,
                                 int64_t h, int64_t w, int64_t gh, int64_t gw) {
  const auto rows = ArraySplit(h, gh);
  const auto cols = ArraySplit(w, gw);
  std::vector<double> coarse(static_cast<size_t>(c * gh * gw), 0.0);
  for (int64_t i = 0; i < gh; ++i) {
    for (int64_t j = 0; j < gw; ++j) {
      const int64_t r = rows[i].second - rows[i].first;
      const int64_t k = cols[j].second - cols[j].first;
      // array[:, rows][:, :, cols].mean(axis=(1, 2)). numpy's fancy
      // indexing puts the advanced-index axis outermost in memory and keeps
      // the remaining axes in the source's memory order, so the [C, r, k]
      // block is laid out [k][r][C] -- and reduced in that memory order.
      std::vector<double> block;
      block.reserve(static_cast<size_t>(c * r * k));
      for (int64_t x = cols[j].first; x < cols[j].second; ++x) {
        for (int64_t y = rows[i].first; y < rows[i].second; ++y) {
          for (int64_t ci = 0; ci < c; ++ci) {
            block.push_back(a[static_cast<size_t>((ci * h + y) * w + x)]);
          }
        }
      }
      const std::vector<double> s =
          NumpyReduce(block, {k, r, c}, {false, false, true});
      for (int64_t ci = 0; ci < c; ++ci) {
        coarse[static_cast<size_t>((ci * gh + i) * gw + j)] =
            s[static_cast<size_t>(ci)] / static_cast<double>(r * k);
      }
    }
  }
  return coarse;
}

struct InterpCoords {
  std::vector<int64_t> lo, hi;
  std::vector<double> weight;
};

InterpCoords Interp(int64_t out_n, int64_t grid_n) {
  InterpCoords ic;
  for (int64_t i = 0; i < out_n; ++i) {
    double center = (static_cast<double>(i) + 0.5) *
                        static_cast<double>(grid_n) /
                        static_cast<double>(out_n) -
                    0.5;
    center = std::min(std::max(center, 0.0), static_cast<double>(grid_n - 1));
    const int64_t lo = static_cast<int64_t>(std::floor(center));
    const int64_t hi = std::min(std::max<int64_t>(lo + 1, 0), grid_n - 1);
    ic.lo.push_back(lo);
    ic.hi.push_back(hi);
    ic.weight.push_back(center - static_cast<double>(lo));
  }
  return ic;
}

// _bilinear_upsample: [C, gh, gw] -> [C, out_h, out_w].
std::vector<double> BilinearUpsample(const std::vector<double>& grid, int64_t c,
                                     int64_t gh, int64_t gw, int64_t out_h,
                                     int64_t out_w) {
  if (gh == out_h && gw == out_w) return grid;
  const InterpCoords ys = Interp(out_h, gh);
  const InterpCoords xs = Interp(out_w, gw);
  std::vector<double> out(static_cast<size_t>(c * out_h * out_w));
  auto g = [&](int64_t ci, int64_t y, int64_t x) {
    return grid[static_cast<size_t>((ci * gh + y) * gw + x)];
  };
  for (int64_t ci = 0; ci < c; ++ci) {
    for (int64_t y = 0; y < out_h; ++y) {
      const double wy = ys.weight[y];
      for (int64_t x = 0; x < out_w; ++x) {
        const double wx = xs.weight[x];
        const double top = g(ci, ys.lo[y], xs.lo[x]) * (1 - wx) +
                           g(ci, ys.lo[y], xs.hi[x]) * wx;
        const double bottom = g(ci, ys.hi[y], xs.lo[x]) * (1 - wx) +
                              g(ci, ys.hi[y], xs.hi[x]) * wx;
        out[static_cast<size_t>((ci * out_h + y) * out_w + x)] =
            top * (1 - wy) + bottom * wy;
      }
    }
  }
  return out;
}

}  // namespace

onnx::ModelProto CorrectSpatialBias(const onnx::ModelProto& float_model,
                                    const onnx::ModelProto& modified_model,
                                    const ModelExecutor& executor,
                                    const CalibrationData& calibration,
                                    int64_t grid_size,
                                    double validation_fraction,
                                    std::vector<std::string>* corrected_names) {
  if (grid_size < 1) {
    throw std::invalid_argument("correct_spatial_bias: grid_size must be >= 1");
  }
  const int64_t n = static_cast<int64_t>(calibration.size());
  if (n < 2) return modified_model;
  // round() is Python's round-half-to-even; nearbyint uses the default
  // round-to-nearest-even mode.
  const int64_t n_val = std::min<int64_t>(
      std::max<int64_t>(1, static_cast<int64_t>(std::nearbyint(
                               static_cast<double>(n) * validation_fraction))),
      n - 1);
  const int64_t n_fit = n - n_val;

  const std::unordered_set<std::string> modified_outputs =
      NodeOutputs(modified_model.graph());
  std::vector<std::string> candidates;
  for (const auto& node : float_model.graph().node()) {
    bool ok = false;
    const int axis = CorrectableAxis(node.op_type(), &ok);
    if (ok && axis == 1 && node.output_size() > 0 &&
        modified_outputs.count(node.output(0)) != 0) {
      candidates.push_back(node.output(0));
    }
  }
  if (candidates.empty()) return modified_model;

  const onnx::ModelProto float_probe = AddProbeOutputs(float_model, candidates);
  const onnx::ModelProto modified_probe =
      AddProbeOutputs(modified_model, candidates);

  // _per_position_errors over the fit split.
  std::vector<std::string> order;
  std::unordered_map<std::string, std::vector<double>> sums;
  std::unordered_map<std::string, std::vector<int64_t>> chw;
  std::unordered_map<std::string, int64_t> counts;
  for (int64_t b = 0; b < n_fit; ++b) {
    const auto& batch = calibration[static_cast<size_t>(b)];
    auto f_out = RunProbe(executor, float_probe, batch, candidates,
                          "correct_spatial_bias");
    auto q_out = RunProbe(executor, modified_probe, batch, candidates,
                          "correct_spatial_bias");
    for (const auto& name : candidates) {
      auto fit = f_out.find(name);
      auto qit = q_out.find(name);
      if (fit == f_out.end() || qit == q_out.end()) continue;
      const Activation& f = fit->second;
      const Activation& q = qit->second;
      if (f.shape != q.shape || f.shape.size() != 4) continue;
      std::vector<double> diff(f.data.size());
      for (size_t i = 0; i < diff.size(); ++i) diff[i] = f.data[i] - q.data[i];
      std::vector<double> batch_sum =
          NumpyReduce(diff, f.shape, {false, true, true, true});
      std::vector<int64_t> dims(f.shape.begin() + 1, f.shape.end());
      auto sit = sums.find(name);
      if (sit != sums.end()) {
        if (chw[name] != dims) continue;
        for (size_t i = 0; i < batch_sum.size(); ++i) {
          sit->second[i] = sit->second[i] + batch_sum[i];
        }
        counts[name] += f.shape[0];
      } else {
        order.push_back(name);
        sums.emplace(name, std::move(batch_sum));
        chw[name] = dims;
        counts[name] = f.shape[0];
      }
    }
  }
  if (order.empty()) return modified_model;

  std::unordered_map<std::string, std::vector<float>> corrections;
  for (const auto& name : order) {
    const auto& d = chw[name];
    const int64_t c = d[0], h = d[1], w = d[2];
    std::vector<double> mean = sums[name];
    const double cnt = static_cast<double>(counts[name]);
    for (double& v : mean) v = v / cnt;
    const int64_t gh = std::min(grid_size, h);
    const int64_t gw = std::min(grid_size, w);
    std::vector<float> corr;
    if (c > 0 && h > 0 && w > 0) {
      const std::vector<double> up = BilinearUpsample(
          BlockAverage(mean, c, h, w, gh, gw), c, gh, gw, h, w);
      corr.assign(up.begin(), up.end());
    }
    corrections.emplace(name, std::move(corr));
  }

  std::unordered_map<std::string, double> before, after;
  for (const auto& name : order) before[name] = after[name] = 0.0;
  for (int64_t b = n_fit; b < n; ++b) {
    const auto& batch = calibration[static_cast<size_t>(b)];
    auto f_out = RunProbe(executor, float_probe, batch, candidates,
                          "correct_spatial_bias");
    auto q_out = RunProbe(executor, modified_probe, batch, candidates,
                          "correct_spatial_bias");
    for (const auto& name : order) {
      auto fit = f_out.find(name);
      auto qit = q_out.find(name);
      if (fit == f_out.end() || qit == q_out.end()) continue;
      const Activation& f = fit->second;
      const Activation& q = qit->second;
      if (f.shape != q.shape || f.shape.size() != 4) continue;
      const std::vector<int64_t> dims(f.shape.begin() + 1, f.shape.end());
      if (dims != chw[name]) continue;
      const std::vector<float>& corr = corrections[name];
      const size_t per_sample = corr.size();
      std::vector<double> sq_b(f.data.size()), sq_a(f.data.size());
      for (size_t i = 0; i < f.data.size(); ++i) {
        const double e = f.data[i] - q.data[i];
        sq_b[i] = e * e;
        const double qc = q.data[i] + static_cast<double>(corr[i % per_sample]);
        const double ea = f.data[i] - qc;
        sq_a[i] = ea * ea;
      }
      const std::vector<bool> none(4, false);
      before[name] = before[name] + NumpyReduce(sq_b, f.shape, none)[0];
      after[name] = after[name] + NumpyReduce(sq_a, f.shape, none)[0];
    }
  }

  std::vector<std::string> accepted;
  for (const auto& name : order) {
    if (after[name] < before[name]) accepted.push_back(name);
  }
  if (accepted.empty()) return modified_model;

  onnx::ModelProto corrected = modified_model;
  std::unordered_set<std::string> taken = AllNames(corrected.graph());
  for (const auto& name : accepted) {
    const auto& d = chw[name];
    SpliceAddCorrection(&corrected, name, {1, d[0], d[1], d[2]},
                        corrections[name], "spatial_correction", taken);
    if (corrected_names) corrected_names->push_back(name);
  }
  return corrected;
}

// ---------------------------------------------------------------------------
// bn_recovery

namespace {

int64_t IntAttr(const onnx::NodeProto& node, const std::string& name,
                int64_t def) {
  for (const auto& a : node.attribute()) {
    if (a.name() == name) return a.i();
  }
  return def;
}

// _conv_output_channels; -1 for "None".
int64_t ConvOutputChannels(const onnx::NodeProto& node,
                           const onnx::TensorProto& weight) {
  if (weight.dims_size() < 2) return -1;
  if (node.op_type() == "Conv") return weight.dims(0);
  if (node.op_type() == "ConvTranspose") {
    return weight.dims(1) * IntAttr(node, "group", 1);
  }
  return -1;
}

bool IsConvOp(const std::string& op) {
  return op == "Conv" || op == "ConvTranspose";
}

// {t.name: t for t in graph.initializer} (last wins)
std::unordered_map<std::string, const onnx::TensorProto*> InitializerMap(
    const onnx::GraphProto& g) {
  std::unordered_map<std::string, const onnx::TensorProto*> m;
  for (const auto& t : g.initializer()) m[t.name()] = &t;
  return m;
}

// _insert_bn_after; returns the inserted node's name.
std::string InsertBnAfter(onnx::GraphProto* graph,
                          const std::string& output_name, int64_t channels,
                          double epsilon,
                          std::unordered_set<std::string>& taken) {
  int producer_idx = -1;
  int output_index = -1;
  for (int i = 0; i < graph->node_size() && producer_idx < 0; ++i) {
    const auto& n = graph->node(i);
    for (int oi = 0; oi < n.output_size(); ++oi) {
      if (n.output(oi) == output_name) {
        producer_idx = i;
        output_index = oi;
        break;
      }
    }
  }
  if (producer_idx < 0) {
    throw std::invalid_argument(Repr(output_name) +
                                " is not produced by any node in this graph");
  }
  const std::string pre = UniqueName(output_name + "_pre_bn_recovery", taken);
  graph->mutable_node(producer_idx)->set_output(output_index, pre);
  const std::string scale =
      UniqueName(output_name + "_bn_recovery_scale", taken);
  const std::string bias = UniqueName(output_name + "_bn_recovery_bias", taken);
  const std::string mean = UniqueName(output_name + "_bn_recovery_mean", taken);
  const std::string var = UniqueName(output_name + "_bn_recovery_var", taken);
  const std::vector<float> ones(static_cast<size_t>(channels), 1.0f);
  const std::vector<float> zeros(static_cast<size_t>(channels), 0.0f);
  *graph->add_initializer() = FloatTensor(scale, {channels}, ones);
  *graph->add_initializer() = FloatTensor(bias, {channels}, zeros);
  *graph->add_initializer() = FloatTensor(mean, {channels}, zeros);
  *graph->add_initializer() = FloatTensor(var, {channels}, ones);

  const std::string node_name = UniqueName(output_name + "_bn_recovery", taken);
  onnx::NodeProto bn;
  for (const auto& s : {pre, scale, bias, mean, var}) bn.add_input(s);
  bn.add_output(output_name);
  bn.set_name(node_name);
  bn.set_op_type("BatchNormalization");
  auto* attr = bn.add_attribute();
  attr->set_name("epsilon");
  attr->set_f(static_cast<float>(epsilon));
  attr->set_type(onnx::AttributeProto::FLOAT);
  auto* nodes = graph->mutable_node();
  nodes->Add(std::move(bn));
  for (int i = nodes->size() - 1; i > producer_idx + 1; --i) {
    nodes->SwapElements(i, i - 1);
  }
  return node_name;
}

struct ChannelStats {
  std::vector<double> sum, sumsq;
  int64_t count = 0;
};

// _channel_rows(x) followed by `.sum(axis=0)` and `np.square(.).sum(axis=0)`
// in numpy's order. False when x has rank < 2.
bool ChannelRowSums(const Activation& x, std::vector<double>* sum,
                    std::vector<double>* sumsq, int64_t* rows) {
  const size_t rank = x.shape.size();
  if (rank < 2) return false;
  const int64_t n = x.shape[0];
  const int64_t c = x.shape[1];
  int64_t spatial = 1;
  for (size_t i = 2; i < rank; ++i) spatial *= x.shape[i];
  *rows = c == 0 ? 0 : static_cast<int64_t>(x.data.size()) / c;
  std::vector<double> sq(x.data.size());
  for (size_t i = 0; i < sq.size(); ++i) sq[i] = x.data[i] * x.data[i];
  if (rank > 2 && n == 1 && c > 1 && spatial > 1) {
    // np.moveaxis(x, 1, -1).reshape(-1, C) is a no-copy *view* here (the
    // batch axis has size 1), laid out [C, rows] in memory; numpy reduces it
    // along the memory-contiguous rows axis, pairwise per channel.
    *sum = NumpyReduce(x.data, {c, spatial}, {true, false});
    *sumsq = NumpyReduce(sq, {c, spatial}, {true, false});
    return true;
  }
  // Otherwise the reshape is a contiguous [rows, C] array (a copy when
  // rank > 2).
  std::vector<double> rows_c(x.data.size()), rows_sq(x.data.size());
  if (rank == 2) {
    rows_c = x.data;
    rows_sq = sq;
  } else {
    size_t k = 0;
    for (int64_t b = 0; b < n; ++b) {
      for (int64_t s = 0; s < spatial; ++s) {
        for (int64_t ci = 0; ci < c; ++ci) {
          const size_t src = static_cast<size_t>((b * c + ci) * spatial + s);
          rows_c[k] = x.data[src];
          rows_sq[k] = sq[src];
          ++k;
        }
      }
    }
  }
  *sum = NumpyReduce(rows_c, {*rows, c}, {false, true});
  *sumsq = NumpyReduce(rows_sq, {*rows, c}, {false, true});
  return true;
}

void Accumulate(std::unordered_map<std::string, ChannelStats>* stats,
                const std::string& key, std::vector<double> sum,
                std::vector<double> sumsq, int64_t rows) {
  auto it = stats->find(key);
  if (it == stats->end()) {
    ChannelStats s;
    s.sum = std::move(sum);
    s.sumsq = std::move(sumsq);
    s.count = rows;
    stats->emplace(key, std::move(s));
    return;
  }
  if (it->second.sum.size() != sum.size()) return;
  for (size_t i = 0; i < sum.size(); ++i) {
    it->second.sum[i] = it->second.sum[i] + sum[i];
    it->second.sumsq[i] = it->second.sumsq[i] + sumsq[i];
  }
  it->second.count += rows;
}

// mean, max(sumsq / n - mean**2, 0)
void MeanVar(const ChannelStats& s, std::vector<double>* mean,
             std::vector<double>* var) {
  const double n = static_cast<double>(s.count);
  mean->resize(s.sum.size());
  var->resize(s.sum.size());
  for (size_t i = 0; i < s.sum.size(); ++i) {
    (*mean)[i] = s.sum[i] / n;
    const double v = s.sumsq[i] / n - (*mean)[i] * (*mean)[i];
    // np.maximum propagates NaN.
    (*var)[i] = std::isnan(v) ? v : std::max(v, 0.0);
  }
}

}  // namespace

std::vector<std::string> FindRecoverableConvs(const onnx::ModelProto& model) {
  const auto& g = model.graph();
  const auto inits = InitializerMap(g);
  std::unordered_set<std::string> has_bn_consumer;
  for (const auto& n : g.node()) {
    if (n.op_type() == "BatchNormalization" && n.input_size() > 0) {
      has_bn_consumer.insert(n.input(0));
    }
  }
  std::vector<std::string> result;
  for (const auto& n : g.node()) {
    if (!IsConvOp(n.op_type()) || n.output_size() == 0) continue;
    const std::string& out = n.output(0);
    if (has_bn_consumer.count(out) != 0 || n.input_size() < 2) continue;
    auto it = inits.find(n.input(1));
    if (it == inits.end() ||
        it->second->data_type() != onnx::TensorProto::FLOAT) {
      continue;
    }
    if (ConvOutputChannels(n, *it->second) < 0) continue;
    result.push_back(out);
  }
  return result;
}

std::vector<RecoveredBatchNorm> FindRecoveredBnNodes(
    const onnx::ModelProto& model) {
  const auto& g = model.graph();
  const auto inits = InitializerMap(g);
  std::vector<RecoveredBatchNorm> recovered;
  for (const auto& n : g.node()) {
    if (n.op_type() != "BatchNormalization" ||
        n.name().find("_bn_recovery") == std::string::npos) {
      continue;
    }
    if (n.input_size() < 5 || n.output_size() == 0) continue;
    RecoveredBatchNorm r;
    auto it = inits.find(n.input(1));
    r.channels = (it != inits.end() && it->second->dims_size() > 0)
                     ? it->second->dims(0)
                     : 0;
    r.conv_output_name = n.output(0);
    r.input_name = n.input(0);
    r.node_name = n.name();
    r.scale_name = n.input(1);
    r.bias_name = n.input(2);
    r.mean_name = n.input(3);
    r.var_name = n.input(4);
    recovered.push_back(std::move(r));
  }
  return recovered;
}

onnx::ModelProto InsertIdentityBn(
    const onnx::ModelProto& model,
    const std::optional<std::vector<std::string>>& conv_output_names,
    double epsilon, std::vector<RecoveredBatchNorm>* recovered) {
  std::vector<std::string> targets;
  if (!conv_output_names) {
    targets = FindRecoverableConvs(model);
  } else {
    std::unordered_set<std::string> seen;
    for (const auto& s : *conv_output_names) {
      if (seen.insert(s).second) targets.push_back(s);
    }
  }
  if (recovered) recovered->clear();
  if (targets.empty()) return model;

  const auto& g = model.graph();
  std::unordered_map<std::string, const onnx::NodeProto*> node_by_output;
  for (const auto& n : g.node()) {
    if (n.output_size() > 0) node_by_output[n.output(0)] = &n;
  }
  const auto inits = InitializerMap(g);
  std::vector<int64_t> channels;
  for (const auto& name : targets) {
    auto nit = node_by_output.find(name);
    if (nit == node_by_output.end() || !IsConvOp(nit->second->op_type())) {
      throw std::invalid_argument(
          Repr(name) +
          " is not a Conv/ConvTranspose node's own output in this model");
    }
    const onnx::NodeProto& node = *nit->second;
    if (node.input_size() < 2) {
      throw std::invalid_argument(Repr(name) + "'s node has no weight input");
    }
    auto wit = inits.find(node.input(1));
    if (wit == inits.end()) {
      throw std::invalid_argument(
          Repr(name) + "'s weight (" + Repr(node.input(1)) +
          ") is not a graph initializer -- its output channel count can't be "
          "determined");
    }
    const int64_t c = ConvOutputChannels(node, *wit->second);
    if (c < 0) {
      throw std::invalid_argument("can't determine " + Repr(name) +
                                  "'s own output channel count");
    }
    channels.push_back(c);
  }

  onnx::ModelProto out = model;
  auto* graph = out.mutable_graph();
  std::unordered_set<std::string> taken = AllNames(*graph);
  std::vector<std::string> inserted;
  for (size_t i = 0; i < targets.size(); ++i) {
    inserted.push_back(
        InsertBnAfter(graph, targets[i], channels[i], epsilon, taken));
  }
  if (recovered) {
    std::unordered_map<std::string, RecoveredBatchNorm> by_node;
    for (auto& r : FindRecoveredBnNodes(out)) by_node[r.node_name] = r;
    for (const auto& n : inserted) recovered->push_back(by_node.at(n));
  }
  return out;
}

onnx::ModelProto CalibrateRecoveredBn(
    const onnx::ModelProto& model, const ModelExecutor& executor,
    const CalibrationData& calibration, const onnx::ModelProto* target_model,
    const std::optional<std::vector<std::string>>& node_names) {
  std::vector<RecoveredBatchNorm> recovered = FindRecoveredBnNodes(model);
  if (node_names) {
    const std::unordered_set<std::string> wanted(node_names->begin(),
                                                 node_names->end());
    std::vector<RecoveredBatchNorm> kept;
    for (auto& r : recovered) {
      if (wanted.count(r.node_name) != 0) kept.push_back(std::move(r));
    }
    recovered = std::move(kept);
  }
  if (recovered.empty()) return model;

  std::vector<std::string> input_names, target_names;
  for (const auto& r : recovered) {
    input_names.push_back(r.input_name);
    target_names.push_back(r.conv_output_name);
  }
  const onnx::ModelProto input_probe = AddProbeOutputs(model, input_names);
  std::optional<onnx::ModelProto> target_probe;
  if (target_model) target_probe = AddProbeOutputs(*target_model, target_names);

  std::unordered_map<std::string, ChannelStats> x_stats, t_stats;
  for (const auto& batch : calibration) {
    auto x_out = RunProbe(executor, input_probe, batch, input_names,
                          "calibrate_recovered_bn");
    std::unordered_map<std::string, Activation> t_out;
    if (target_probe) {
      t_out = RunProbe(executor, *target_probe, batch, target_names,
                       "calibrate_recovered_bn");
    }
    for (const auto& r : recovered) {
      auto xit = x_out.find(r.input_name);
      if (xit == x_out.end()) continue;
      std::vector<double> s, sq;
      int64_t rows = 0;
      if (!ChannelRowSums(xit->second, &s, &sq, &rows)) continue;
      const size_t x_channels = s.size();
      Accumulate(&x_stats, r.input_name, std::move(s), std::move(sq), rows);

      if (!target_probe) continue;
      auto tit = t_out.find(r.conv_output_name);
      if (tit == t_out.end()) continue;
      std::vector<double> ts, tsq;
      int64_t trows = 0;
      if (!ChannelRowSums(tit->second, &ts, &tsq, &trows) ||
          ts.size() != x_channels) {
        continue;
      }
      Accumulate(&t_stats, r.conv_output_name, std::move(ts), std::move(tsq),
                 trows);
    }
  }

  onnx::ModelProto calibrated = model;
  auto* graph = calibrated.mutable_graph();
  std::unordered_map<std::string, int> init_index;
  for (int i = 0; i < graph->initializer_size(); ++i) {
    init_index[graph->initializer(i).name()] = i;  // last wins
  }
  auto overwrite = [&](const std::string& name, const std::vector<double>& v) {
    auto it = init_index.find(name);
    if (it == init_index.end()) return;
    std::vector<float> f(v.begin(), v.end());
    *graph->mutable_initializer(it->second) =
        FloatTensor(name, {static_cast<int64_t>(f.size())}, f);
  };
  for (const auto& r : recovered) {
    auto xit = x_stats.find(r.input_name);
    if (xit == x_stats.end()) continue;
    std::vector<double> mean, var;
    MeanVar(xit->second, &mean, &var);
    overwrite(r.mean_name, mean);
    overwrite(r.var_name, var);
    auto tit = t_stats.find(r.conv_output_name);
    if (tit != t_stats.end()) {
      std::vector<double> mean_t, var_t;
      MeanVar(tit->second, &mean_t, &var_t);
      for (double& v : var_t) v = std::sqrt(v);
      overwrite(r.scale_name, var_t);
      overwrite(r.bias_name, mean_t);
    }
  }
  return calibrated;
}

onnx::ModelProto RecoverBatchNorm(
    const onnx::ModelProto& model,
    const std::optional<std::vector<std::string>>& conv_output_names,
    double epsilon, const ModelExecutor& executor,
    const CalibrationData& calibration, const onnx::ModelProto* target_model,
    std::vector<RecoveredBatchNorm>* recovered) {
  std::vector<RecoveredBatchNorm> local;
  onnx::ModelProto inserted =
      InsertIdentityBn(model, conv_output_names, epsilon, &local);
  if (recovered) *recovered = local;
  if (local.empty()) return inserted;
  return CalibrateRecoveredBn(inserted, executor, calibration, target_model);
}

// ---------------------------------------------------------------------------
// Registration

namespace {

json::Value StringArray(const std::vector<std::string>& v) {
  std::vector<json::Value> items;
  for (const auto& s : v) items.push_back(json::Value::String(s));
  return json::Value::Array(std::move(items));
}

json::Value RecoveredJson(const std::vector<RecoveredBatchNorm>& v) {
  std::vector<json::Value> items;
  for (const auto& r : v) {
    items.push_back(json::Value::Object({
        {"conv_output_name", json::Value::String(r.conv_output_name)},
        {"input_name", json::Value::String(r.input_name)},
        {"node_name", json::Value::String(r.node_name)},
        {"scale_name", json::Value::String(r.scale_name)},
        {"bias_name", json::Value::String(r.bias_name)},
        {"mean_name", json::Value::String(r.mean_name)},
        {"var_name", json::Value::String(r.var_name)},
        {"channels", json::Value::Int(r.channels)},
    }));
  }
  return json::Value::Array(std::move(items));
}

std::optional<std::vector<std::string>> OptionalStrings(const PassArgs& a,
                                                        const std::string& k) {
  if (!a.Has(k)) return std::nullopt;
  return a.GetStringList(k);
}

void RegisterCalibrate(bool with_target) {
  PassInfo p;
  p.name = with_target ? "calibrate_recovered_bn_to_target"
                       : "calibrate_recovered_bn";
  p.category = "transform";
  p.description =
      with_target
          ? "calibrate_recovered_bn with a reference model: additionally sets "
            "each recovered node's scale/bias to the per-channel std/mean of "
            "target_model's activation at the recovered node's output name. "
            "Port of onnxsim/bn_recovery.py "
            "calibrate_recovered_bn(target_model=)."
          : "Fits every recovered BatchNormalization (a node whose name "
            "contains \"_bn_recovery\") to the per-channel mean/variance of "
            "its input over the calibration data, in closed form, "
            "overwriting its mean/var initializers in place. Port of "
            "onnxsim/bn_recovery.py calibrate_recovered_bn.";
  p.model_inputs = with_target
                       ? std::vector<std::string>{"model", "target_model"}
                       : std::vector<std::string>{"model"};
  p.needs_calibration = true;
  p.needs_executor = true;
  p.options = {
      Opt("node_names", PassOptionType::kStringList, "null",
          "recovered node names to calibrate (null: all)"),
  };
  p.run = [with_target](const PassArgs& a) {
    PassResult r;
    r.model = CalibrateRecoveredBn(a.model(0), a.executor(), a.calibration(),
                                   with_target ? &a.model(1) : nullptr,
                                   OptionalStrings(a, "node_names"));
    return r;
  };
  RegisterPass(std::move(p));
}

void RegisterRecover(bool with_target) {
  PassInfo p;
  p.name = with_target ? "recover_batch_norm_to_target" : "recover_batch_norm";
  p.category = "transform";
  p.description =
      std::string(
          "insert_identity_bn followed by calibrate_recovered_bn: puts a "
          "data-fit BatchNormalization back after each Conv/ConvTranspose a "
          "BN fold removed. info: {recovered: [...]}. Port of "
          "onnxsim/bn_recovery.py recover_batch_norm") +
      (with_target ? "(target_model=)." : ".");
  p.model_inputs = with_target
                       ? std::vector<std::string>{"model", "target_model"}
                       : std::vector<std::string>{"model"};
  p.needs_calibration = true;
  p.needs_executor = true;
  p.options = {
      Opt("conv_output_names", PassOptionType::kStringList, "null",
          "Conv/ConvTranspose outputs to recover after (null: every "
          "find_recoverable_convs candidate)"),
      OptFloat("epsilon", 1e-5, "the recovered nodes' epsilon"),
  };
  p.run = [with_target](const PassArgs& a) {
    PassResult r;
    std::vector<RecoveredBatchNorm> rec;
    r.model =
        RecoverBatchNorm(a.model(0), OptionalStrings(a, "conv_output_names"),
                         a.GetFloat("epsilon"), a.executor(), a.calibration(),
                         with_target ? &a.model(1) : nullptr, &rec);
    r.info.MutableObject()["recovered"] = RecoveredJson(rec);
    return r;
  };
  RegisterPass(std::move(p));
}

}  // namespace

void RegisterCalibCorrectionPasses() {
  {
    PassInfo p;
    p.name = "correct_bias";
    p.category = "quantization";
    p.description =
        "Empirical Bias Correction (Nagel et al. 2019, AIMET): for every "
        "Conv/Gemm/MatMul/Resize output present in both models, measures the "
        "per-channel mean of float_output - quantized_output over the "
        "calibration data and splices Add(output, correction) under the "
        "original output name in quantized_model. info: {corrected: [...]}. "
        "Port of onnxsim/bias_correction.py correct_bias.";
    p.model_inputs = {"float_model", "quantized_model"};
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        OptFloat("correction_threshold", 1e-12,
                 "skip a layer whose per-channel correction never exceeds "
                 "this in absolute value"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      std::vector<std::string> names;
      r.model =
          CorrectBias(a.model(0), a.model(1), a.executor(), a.calibration(),
                      a.GetFloat("correction_threshold"), &names);
      r.info.MutableObject()["corrected"] = StringArray(names);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "correct_spatial_bias";
    p.category = "quantization";
    p.description =
        "Per-position bias correction for 4-D Conv/Resize outputs: fits a "
        "coarse per-channel grid of mean error on the leading calibration "
        "batches, smooths it bilinearly to full resolution, and applies it "
        "only where it reduces squared error on the held-out trailing "
        "batches. info: {corrected: [...]}. Port of "
        "onnxsim/bias_correction.py correct_spatial_bias.";
    p.model_inputs = {"float_model", "modified_model"};
    p.needs_calibration = true;
    p.needs_executor = true;
    p.options = {
        OptInt("grid_size", 8, "side length of the coarse correction grid"),
        OptFloat("validation_fraction", 0.3,
                 "fraction of the calibration batches held out"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      std::vector<std::string> names;
      r.model = CorrectSpatialBias(a.model(0), a.model(1), a.executor(),
                                   a.calibration(), a.GetInt("grid_size"),
                                   a.GetFloat("validation_fraction"), &names);
      r.info.MutableObject()["corrected"] = StringArray(names);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "find_recoverable_convs";
    p.category = "analysis";
    p.description =
        "Output names of every Conv/ConvTranspose with a static FLOAT weight "
        "not already followed by a BatchNormalization. info: {names}. Port "
        "of onnxsim/bn_recovery.py find_recoverable_convs.";
    p.returns_model = false;
    p.run = [](const PassArgs& a) {
      PassResult r;
      r.info.MutableObject()["names"] =
          StringArray(FindRecoverableConvs(a.model(0)));
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "find_recovered_bn_nodes";
    p.category = "analysis";
    p.description =
        "Every recovered BatchNormalization (name contains \"_bn_recovery\"). "
        "info: {recovered: [{conv_output_name, input_name, node_name, "
        "scale_name, bias_name, mean_name, var_name, channels}]}. Port of "
        "onnxsim/bn_recovery.py find_recovered_bn_nodes.";
    p.returns_model = false;
    p.run = [](const PassArgs& a) {
      PassResult r;
      r.info.MutableObject()["recovered"] =
          RecoveredJson(FindRecoveredBnNodes(a.model(0)));
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "insert_identity_bn";
    p.category = "transform";
    p.description =
        "Splices an identity-initialized BatchNormalization (scale 1, bias 0, "
        "mean 0, var 1) after each Conv/ConvTranspose output, taking over its "
        "name, so a BN fold can be fine-tuned again. info: {recovered: "
        "[...]}. Port of onnxsim/bn_recovery.py insert_identity_bn.";
    p.options = {
        Opt("conv_output_names", PassOptionType::kStringList, "null",
            "Conv/ConvTranspose outputs to recover after (null: every "
            "find_recoverable_convs candidate)"),
        OptFloat("epsilon", 1e-5, "the recovered nodes' epsilon"),
    };
    p.run = [](const PassArgs& a) {
      PassResult r;
      std::vector<RecoveredBatchNorm> rec;
      r.model =
          InsertIdentityBn(a.model(0), OptionalStrings(a, "conv_output_names"),
                           a.GetFloat("epsilon"), &rec);
      r.info.MutableObject()["recovered"] = RecoveredJson(rec);
      return r;
    };
    RegisterPass(std::move(p));
  }
  RegisterCalibrate(false);
  RegisterCalibrate(true);
  RegisterRecover(false);
  RegisterRecover(true);
}

}  // namespace onnxsim
