// SPDX-License-Identifier: Apache-2.0
//
// A name-addressed registry of onnxsim's model transforms and analyses, so
// every binding reaches every C++ feature through ONE generic entry point
// instead of one hand-written wrapper per feature per language.
//
// Before this existed each feature had to be bound separately for Python
// (cpp2py_export.cc), the C ABI (capi/onnxsim_c_api.cpp, and through it Rust)
// and WebAssembly (scripts/convertmodel/interface.cpp), and in practice most
// features only ever reached Python. With the registry a feature is
// registered once, here in C++, with:
//
//   * the names of the models it consumes (most take one; calibration-guided
//     weight-adjustment algorithms take a float model and its quantized
//     counterpart),
//   * whether it needs calibration data and a ModelExecutor to run probe
//     sub-models through,
//   * a typed, documented schema for its scalar/list options (with defaults),
//
// and every binding exposes it through `RunPass(name, models, options_json,
// calibration, executor)`. Options cross FFI boundaries as one JSON object
// (json_lite.h), validated against the schema here (unknown keys and type
// mismatches are errors, missing keys take the registered default), so the
// bindings need no per-feature code at all. `DescribePassesJson()` returns the
// whole catalogue -- names, descriptions, inputs and option schemas -- so a
// binding (or a UI) can discover what is available at runtime.
//
// Passes are registered lazily, on the first call into the registry, from a
// single translation unit (pass_registry_builtin.cpp) rather than by
// per-file static initializers: onnxsim is linked as a static library into
// several consumers, and a static initializer in an otherwise-unreferenced
// object file would be silently dropped by the linker.

#pragma once

#include <onnx/onnx_pb.h>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "json_lite.h"

struct ModelExecutor;

namespace onnxsim {

// The JSON shape an option accepts.
enum class PassOptionType {
  kBool,            // true / false
  kInt,             // signed 64-bit integer
  kUInt,            // unsigned 64-bit integer (seeds)
  kFloat,           // any number
  kString,          // string
  kStringList,      // ["a", "b"]
  kIntList,         // [1, 2]
  kFloatList,       // [0.5, 1.0]
  kStringPairList,  // [["a", "b"], ["c", "d"]]
  kRangeMap,        // {"tensor": [lo, hi], ...}
};

const char* PassOptionTypeName(PassOptionType type);

struct PassOptionSpec {
  std::string name;
  PassOptionType type;
  // JSON text of the default. "null" means "absent" (an optional option whose
  // getter yields std::nullopt). Empty means the option is required.
  std::string default_json;
  std::string doc;
};

// Option-spec helpers for registrations.
PassOptionSpec OptBool(std::string name, bool def, std::string doc = "");
PassOptionSpec OptInt(std::string name, int64_t def, std::string doc = "");
PassOptionSpec OptUInt(std::string name, uint64_t def, std::string doc = "");
PassOptionSpec OptFloat(std::string name, double def, std::string doc = "");
PassOptionSpec OptString(std::string name, std::string def,
                         std::string doc = "");
// An option with the given type and a raw JSON default ("null" = absent,
// "" = required).
PassOptionSpec Opt(std::string name, PassOptionType type,
                   std::string default_json, std::string doc = "");

using CalibrationData =
    std::vector<std::unordered_map<std::string, onnx::TensorProto>>;

// What a pass implementation receives: its input models, the resolved
// options (defaults filled in, types checked), calibration data and executor.
class PassArgs {
 public:
  PassArgs(const std::vector<std::string>& model_names,
           const std::vector<const onnx::ModelProto*>& models,
           std::map<std::string, json::Value> options,
           const CalibrationData* calibration, const ModelExecutor* executor);

  size_t num_models() const { return models_.size(); }
  const onnx::ModelProto& model(size_t i = 0) const;
  // Throws if no executor was supplied.
  const ModelExecutor& executor() const;
  // Empty when no calibration data was supplied.
  const CalibrationData& calibration() const;

  bool Has(const std::string& name) const;  // present and not null
  bool GetBool(const std::string& name) const;
  int64_t GetInt(const std::string& name) const;
  uint64_t GetUInt(const std::string& name) const;
  double GetFloat(const std::string& name) const;
  std::string GetString(const std::string& name) const;
  std::vector<std::string> GetStringList(const std::string& name) const;
  std::vector<int64_t> GetIntList(const std::string& name) const;
  std::vector<double> GetFloatList(const std::string& name) const;
  std::vector<std::pair<std::string, std::string>> GetStringPairList(
      const std::string& name) const;
  std::unordered_map<std::string, std::pair<float, float>> GetRangeMap(
      const std::string& name) const;
  // Same, keeping the JSON numbers' full double precision.
  std::unordered_map<std::string, std::pair<double, double>> GetRangeMapF64(
      const std::string& name) const;

  std::optional<int64_t> GetOptionalInt(const std::string& name) const;
  std::optional<double> GetOptionalFloat(const std::string& name) const;
  std::optional<std::string> GetOptionalString(const std::string& name) const;
  std::optional<std::vector<int64_t>> GetOptionalIntList(
      const std::string& name) const;
  std::optional<std::vector<double>> GetOptionalFloatList(
      const std::string& name) const;

 private:
  const json::Value& Get(const std::string& name) const;

  std::vector<std::string> model_names_;
  std::vector<const onnx::ModelProto*> models_;
  std::map<std::string, json::Value> options_;
  const CalibrationData* calibration_;
  const ModelExecutor* executor_;
};

struct PassResult {
  // The transformed model. Unset for analysis-only passes
  // (PassInfo::returns_model == false).
  std::optional<onnx::ModelProto> model;
  // Extra structured output (always a JSON object, possibly empty), e.g. the
  // token ids an embedding-vocabulary pruning kept, or an analysis report.
  json::Value info = json::Value::Object();
};

struct PassInfo {
  std::string name;
  // One-paragraph description; also where the Python module implementing the
  // same technique (if any) is named.
  std::string description;
  // Category for discovery: "quantization", "pruning", "transform",
  // "analysis", ...
  std::string category;
  // Names of the models the pass consumes, in order, e.g. {"model"} or
  // {"float_model", "quantized_model"}.
  std::vector<std::string> model_inputs = {"model"};
  bool needs_calibration = false;
  bool needs_executor = false;
  bool returns_model = true;
  std::vector<PassOptionSpec> options;
  std::function<PassResult(const PassArgs&)> run;
};

// Registers a pass. Throws std::invalid_argument on a duplicate name or a
// malformed option default. Thread-safe.
void RegisterPass(PassInfo info);

// nullptr if no such pass.
const PassInfo* FindPass(const std::string& name);

// Sorted pass names.
std::vector<std::string> ListPassNames();

// The full catalogue as a JSON array of objects:
//   {"name", "description", "category", "model_inputs", "needs_calibration",
//    "needs_executor", "returns_model",
//    "options": [{"name", "type", "default" (JSON value or absent if
//                 required), "required", "doc"}]}
std::string DescribePassesJson();

// Runs pass `name`.
//
// `models` must have exactly as many entries as the pass's model_inputs.
// `options_json` is a JSON object (an empty string means "{}"); unknown keys,
// type mismatches and missing required options throw std::invalid_argument.
// `calibration` may be null when the pass does not need calibration; when it
// does, null or empty calibration throws. `executor` may be null when the pass
// does not need one.
PassResult RunPass(const std::string& name,
                   const std::vector<const onnx::ModelProto*>& models,
                   const std::string& options_json,
                   const CalibrationData* calibration,
                   const ModelExecutor* executor);

// Convenience overload for value models.
PassResult RunPass(const std::string& name,
                   const std::vector<onnx::ModelProto>& models,
                   const std::string& options_json = "",
                   const CalibrationData* calibration = nullptr,
                   const ModelExecutor* executor = nullptr);

// Defined in pass_registry_builtin.cpp: registers every built-in pass. Called
// exactly once, lazily, by the registry itself.
void RegisterBuiltinPasses();

}  // namespace onnxsim
