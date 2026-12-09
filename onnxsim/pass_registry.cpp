// SPDX-License-Identifier: Apache-2.0

#include "pass_registry.h"

#include <algorithm>
#include <mutex>
#include <stdexcept>

#include "onnxsim.h"

namespace onnxsim {

namespace {

struct Registry {
  std::mutex mu;
  std::map<std::string, std::unique_ptr<PassInfo>> passes;
};

Registry& GetRegistry() {
  static Registry* r = new Registry();  // intentionally leaked
  return *r;
}

// RegisterBuiltinPasses() itself calls RegisterPass(), so the lazy init must
// not hold the registry mutex while it runs.
void EnsureBuiltins() {
  static std::once_flag once;
  std::call_once(once, [] { RegisterBuiltinPasses(); });
}

// Checks `v` against `type`; `what` names it in errors. null is handled by
// the caller.
void CheckType(const json::Value& v, PassOptionType type,
               const std::string& what) {
  switch (type) {
    case PassOptionType::kBool:
      v.AsBool(what);
      return;
    case PassOptionType::kInt:
      v.AsInt(what);
      return;
    case PassOptionType::kUInt:
      v.AsUInt(what);
      return;
    case PassOptionType::kFloat:
      v.AsDouble(what);
      return;
    case PassOptionType::kString:
      v.AsString(what);
      return;
    case PassOptionType::kStringList:
      for (const auto& item : v.AsArray(what)) item.AsString(what + "[]");
      return;
    case PassOptionType::kIntList:
      for (const auto& item : v.AsArray(what)) item.AsInt(what + "[]");
      return;
    case PassOptionType::kFloatList:
      for (const auto& item : v.AsArray(what)) item.AsDouble(what + "[]");
      return;
    case PassOptionType::kStringPairList:
      for (const auto& item : v.AsArray(what)) {
        const auto& pair = item.AsArray(what + "[]");
        if (pair.size() != 2) {
          throw std::invalid_argument(what +
                                      ": each entry must be a [string, "
                                      "string] pair");
        }
        pair[0].AsString(what + "[][0]");
        pair[1].AsString(what + "[][1]");
      }
      return;
    case PassOptionType::kRangeMap:
      for (const auto& kv : v.AsObject(what)) {
        const auto& range = kv.second.AsArray(what + "." + kv.first);
        if (range.size() != 2) {
          throw std::invalid_argument(what + "." + kv.first +
                                      ": expected a [lo, hi] pair");
        }
        range[0].AsDouble(what + "." + kv.first + "[0]");
        range[1].AsDouble(what + "." + kv.first + "[1]");
      }
      return;
  }
}

std::string QuoteDefault(const std::string& s) { return json::Quote(s); }

}  // namespace

const char* PassOptionTypeName(PassOptionType type) {
  switch (type) {
    case PassOptionType::kBool:
      return "bool";
    case PassOptionType::kInt:
      return "int";
    case PassOptionType::kUInt:
      return "uint";
    case PassOptionType::kFloat:
      return "float";
    case PassOptionType::kString:
      return "string";
    case PassOptionType::kStringList:
      return "string_list";
    case PassOptionType::kIntList:
      return "int_list";
    case PassOptionType::kFloatList:
      return "float_list";
    case PassOptionType::kStringPairList:
      return "string_pair_list";
    case PassOptionType::kRangeMap:
      return "range_map";
  }
  return "?";
}

PassOptionSpec OptBool(std::string name, bool def, std::string doc) {
  return {std::move(name), PassOptionType::kBool, def ? "true" : "false",
          std::move(doc)};
}
PassOptionSpec OptInt(std::string name, int64_t def, std::string doc) {
  return {std::move(name), PassOptionType::kInt, std::to_string(def),
          std::move(doc)};
}
PassOptionSpec OptUInt(std::string name, uint64_t def, std::string doc) {
  return {std::move(name), PassOptionType::kUInt, std::to_string(def),
          std::move(doc)};
}
PassOptionSpec OptFloat(std::string name, double def, std::string doc) {
  return {std::move(name), PassOptionType::kFloat,
          json::Value::Double(def).Dump(), std::move(doc)};
}
PassOptionSpec OptString(std::string name, std::string def, std::string doc) {
  return {std::move(name), PassOptionType::kString, QuoteDefault(def),
          std::move(doc)};
}
PassOptionSpec Opt(std::string name, PassOptionType type,
                   std::string default_json, std::string doc) {
  return {std::move(name), type, std::move(default_json), std::move(doc)};
}

// ---------------------------------------------------------------------------
// PassArgs

PassArgs::PassArgs(const std::vector<std::string>& model_names,
                   const std::vector<const onnx::ModelProto*>& models,
                   std::map<std::string, json::Value> options,
                   const CalibrationData* calibration,
                   const ModelExecutor* executor)
    : model_names_(model_names),
      models_(models),
      options_(std::move(options)),
      calibration_(calibration),
      executor_(executor) {}

const onnx::ModelProto& PassArgs::model(size_t i) const {
  if (i >= models_.size()) {
    throw std::out_of_range("pass model index " + std::to_string(i) +
                            " out of range");
  }
  return *models_[i];
}

const ModelExecutor& PassArgs::executor() const {
  if (executor_ == nullptr) {
    throw std::invalid_argument("this pass needs a model executor");
  }
  return *executor_;
}

const CalibrationData& PassArgs::calibration() const {
  static const CalibrationData kEmpty;
  return calibration_ != nullptr ? *calibration_ : kEmpty;
}

const json::Value& PassArgs::Get(const std::string& name) const {
  const auto it = options_.find(name);
  if (it == options_.end()) {
    // A registration bug (implementation reads an option it never declared),
    // not a caller error.
    throw std::logic_error("pass option '" + name + "' is not declared");
  }
  return it->second;
}

bool PassArgs::Has(const std::string& name) const {
  const auto it = options_.find(name);
  return it != options_.end() && !it->second.is_null();
}

bool PassArgs::GetBool(const std::string& name) const {
  return Get(name).AsBool(name);
}
int64_t PassArgs::GetInt(const std::string& name) const {
  return Get(name).AsInt(name);
}
uint64_t PassArgs::GetUInt(const std::string& name) const {
  return Get(name).AsUInt(name);
}
double PassArgs::GetFloat(const std::string& name) const {
  return Get(name).AsDouble(name);
}
std::string PassArgs::GetString(const std::string& name) const {
  return Get(name).AsString(name);
}

std::vector<std::string> PassArgs::GetStringList(
    const std::string& name) const {
  std::vector<std::string> out;
  for (const auto& v : Get(name).AsArray(name)) out.push_back(v.AsString(name));
  return out;
}

std::vector<int64_t> PassArgs::GetIntList(const std::string& name) const {
  std::vector<int64_t> out;
  for (const auto& v : Get(name).AsArray(name)) out.push_back(v.AsInt(name));
  return out;
}

std::vector<double> PassArgs::GetFloatList(const std::string& name) const {
  std::vector<double> out;
  for (const auto& v : Get(name).AsArray(name)) {
    out.push_back(v.AsDouble(name));
  }
  return out;
}

std::vector<std::pair<std::string, std::string>> PassArgs::GetStringPairList(
    const std::string& name) const {
  std::vector<std::pair<std::string, std::string>> out;
  for (const auto& v : Get(name).AsArray(name)) {
    const auto& p = v.AsArray(name);
    out.emplace_back(p.at(0).AsString(name), p.at(1).AsString(name));
  }
  return out;
}

std::unordered_map<std::string, std::pair<float, float>> PassArgs::GetRangeMap(
    const std::string& name) const {
  std::unordered_map<std::string, std::pair<float, float>> out;
  for (const auto& kv : Get(name).AsObject(name)) {
    const auto& r = kv.second.AsArray(name);
    out[kv.first] = {static_cast<float>(r.at(0).AsDouble(name)),
                     static_cast<float>(r.at(1).AsDouble(name))};
  }
  return out;
}

std::unordered_map<std::string, std::pair<double, double>>
PassArgs::GetRangeMapF64(const std::string& name) const {
  std::unordered_map<std::string, std::pair<double, double>> out;
  for (const auto& kv : Get(name).AsObject(name)) {
    const auto& r = kv.second.AsArray(name);
    out[kv.first] = {r.at(0).AsDouble(name), r.at(1).AsDouble(name)};
  }
  return out;
}

std::optional<int64_t> PassArgs::GetOptionalInt(const std::string& name) const {
  if (!Has(name)) return std::nullopt;
  return GetInt(name);
}
std::optional<double> PassArgs::GetOptionalFloat(
    const std::string& name) const {
  if (!Has(name)) return std::nullopt;
  return GetFloat(name);
}
std::optional<std::string> PassArgs::GetOptionalString(
    const std::string& name) const {
  if (!Has(name)) return std::nullopt;
  return GetString(name);
}
std::optional<std::vector<int64_t>> PassArgs::GetOptionalIntList(
    const std::string& name) const {
  if (!Has(name)) return std::nullopt;
  return GetIntList(name);
}
std::optional<std::vector<double>> PassArgs::GetOptionalFloatList(
    const std::string& name) const {
  if (!Has(name)) return std::nullopt;
  return GetFloatList(name);
}

// ---------------------------------------------------------------------------
// Registry

void RegisterPass(PassInfo info) {
  if (info.name.empty()) {
    throw std::invalid_argument("pass name must not be empty");
  }
  if (!info.run) {
    throw std::invalid_argument("pass '" + info.name +
                                "' has no implementation");
  }
  for (const auto& opt : info.options) {
    if (opt.default_json.empty() || opt.default_json == "null") continue;
    const json::Value def = json::Parse(opt.default_json);
    CheckType(def, opt.type, info.name + "." + opt.name + " (default)");
  }
  auto& reg = GetRegistry();
  std::lock_guard<std::mutex> lock(reg.mu);
  const std::string name = info.name;
  if (!reg.passes.emplace(name, std::make_unique<PassInfo>(std::move(info)))
           .second) {
    throw std::invalid_argument("pass '" + name + "' is already registered");
  }
}

const PassInfo* FindPass(const std::string& name) {
  EnsureBuiltins();
  auto& reg = GetRegistry();
  std::lock_guard<std::mutex> lock(reg.mu);
  const auto it = reg.passes.find(name);
  return it == reg.passes.end() ? nullptr : it->second.get();
}

std::vector<std::string> ListPassNames() {
  EnsureBuiltins();
  auto& reg = GetRegistry();
  std::lock_guard<std::mutex> lock(reg.mu);
  std::vector<std::string> names;
  names.reserve(reg.passes.size());
  for (const auto& kv : reg.passes) names.push_back(kv.first);
  return names;  // std::map iteration order is already sorted
}

std::string DescribePassesJson() {
  EnsureBuiltins();
  auto& reg = GetRegistry();
  std::lock_guard<std::mutex> lock(reg.mu);
  std::vector<json::Value> out;
  for (const auto& kv : reg.passes) {
    const PassInfo& p = *kv.second;
    std::map<std::string, json::Value> obj;
    obj["name"] = json::Value::String(p.name);
    obj["description"] = json::Value::String(p.description);
    obj["category"] = json::Value::String(p.category);
    std::vector<json::Value> inputs;
    for (const auto& m : p.model_inputs)
      inputs.push_back(json::Value::String(m));
    obj["model_inputs"] = json::Value::Array(std::move(inputs));
    obj["needs_calibration"] = json::Value::Bool(p.needs_calibration);
    obj["needs_executor"] = json::Value::Bool(p.needs_executor);
    obj["returns_model"] = json::Value::Bool(p.returns_model);
    std::vector<json::Value> opts;
    for (const auto& o : p.options) {
      std::map<std::string, json::Value> oo;
      oo["name"] = json::Value::String(o.name);
      oo["type"] = json::Value::String(PassOptionTypeName(o.type));
      oo["required"] = json::Value::Bool(o.default_json.empty());
      if (!o.default_json.empty()) oo["default"] = json::Parse(o.default_json);
      oo["doc"] = json::Value::String(o.doc);
      opts.push_back(json::Value::Object(std::move(oo)));
    }
    obj["options"] = json::Value::Array(std::move(opts));
    out.push_back(json::Value::Object(std::move(obj)));
  }
  return json::Value::Array(std::move(out)).Dump();
}

PassResult RunPass(const std::string& name,
                   const std::vector<const onnx::ModelProto*>& models,
                   const std::string& options_json,
                   const CalibrationData* calibration,
                   const ModelExecutor* executor) {
  const PassInfo* pass = FindPass(name);
  if (pass == nullptr) {
    throw std::invalid_argument("unknown pass '" + name +
                                "' (see onnxsim's pass list for the available "
                                "names)");
  }
  if (models.size() != pass->model_inputs.size()) {
    std::string expected;
    for (const auto& m : pass->model_inputs) {
      if (!expected.empty()) expected += ", ";
      expected += m;
    }
    throw std::invalid_argument("pass '" + name + "' takes " +
                                std::to_string(pass->model_inputs.size()) +
                                " model(s) (" + expected + "), got " +
                                std::to_string(models.size()));
  }
  for (const auto* m : models) {
    if (m == nullptr) {
      throw std::invalid_argument("pass '" + name + "': null model");
    }
  }
  if (pass->needs_calibration &&
      (calibration == nullptr || calibration->empty())) {
    throw std::invalid_argument("pass '" + name +
                                "' needs calibration data (at least one "
                                "batch of named input tensors)");
  }
  if (pass->needs_executor && executor == nullptr) {
    throw std::invalid_argument(
        "pass '" + name +
        "' needs a model executor to run calibration sub-models; none was "
        "supplied and this build has no built-in one");
  }

  // Resolve options: parse, reject unknown keys, check types, fill defaults.
  json::Value given =
      options_json.empty() ? json::Value::Object() : json::Parse(options_json);
  const auto& given_obj = given.AsObject("pass options");
  std::map<std::string, json::Value> resolved;
  for (const auto& kv : given_obj) {
    const bool known = std::any_of(
        pass->options.begin(), pass->options.end(),
        [&](const PassOptionSpec& o) { return o.name == kv.first; });
    if (!known) {
      std::string valid;
      for (const auto& o : pass->options) {
        if (!valid.empty()) valid += ", ";
        valid += o.name;
      }
      throw std::invalid_argument(
          "pass '" + name + "' has no option '" + kv.first + "'" +
          (valid.empty() ? std::string(" (it takes no options)")
                         : " (valid options: " + valid + ")"));
    }
  }
  for (const auto& opt : pass->options) {
    const std::string what = name + "." + opt.name;
    const auto it = given_obj.find(opt.name);
    if (it != given_obj.end() && !it->second.is_null()) {
      CheckType(it->second, opt.type, what);
      resolved[opt.name] = it->second;
    } else if (opt.default_json.empty()) {
      throw std::invalid_argument(
          "pass '" + name + "' is missing required option '" + opt.name + "'");
    } else {
      resolved[opt.name] = json::Parse(opt.default_json);
    }
  }

  InitEnv();
  PassArgs args(pass->model_inputs, models, std::move(resolved), calibration,
                executor);
  PassResult result = pass->run(args);
  if (pass->returns_model && !result.model.has_value()) {
    throw std::logic_error("pass '" + name + "' produced no model");
  }
  if (!result.info.is_object()) {
    throw std::logic_error("pass '" + name + "' info must be a JSON object");
  }
  return result;
}

PassResult RunPass(const std::string& name,
                   const std::vector<onnx::ModelProto>& models,
                   const std::string& options_json,
                   const CalibrationData* calibration,
                   const ModelExecutor* executor) {
  std::vector<const onnx::ModelProto*> ptrs;
  ptrs.reserve(models.size());
  for (const auto& m : models) ptrs.push_back(&m);
  return RunPass(name, ptrs, options_json, calibration, executor);
}

}  // namespace onnxsim
