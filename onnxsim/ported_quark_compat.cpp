// SPDX-License-Identifier: Apache-2.0
//
// See ported_quark_compat.h. Comments here note where the C++ mirrors a
// specific detail of the Python original that parity depends on (Python's
// dict "last key wins" / insertion order, `in` on a list, repr() in error
// messages).

#include "ported_quark_compat.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "onnx/shape_inference/implementation.h"
#include "pass_registry.h"
#include "raw_data_le.h"

namespace onnxsim {

namespace {

using AttrPairs = std::vector<std::pair<std::string, json::Value>>;

bool IsDefaultDomain(const std::string& domain) {
  return domain.empty() || domain == "ai.onnx";
}

bool Contains(const std::vector<std::string>& v, const std::string& s) {
  return std::find(v.begin(), v.end(), s) != v.end();
}

// Python's repr() of a str (the quoting rules ValueError messages use).
std::string PyRepr(const std::string& s) {
  const bool has_single = s.find('\'') != std::string::npos;
  const bool has_double = s.find('"') != std::string::npos;
  const char quote = (has_single && !has_double) ? '"' : '\'';
  std::string out(1, quote);
  for (unsigned char c : s) {
    if (c == '\\') {
      out += "\\\\";
    } else if (c == static_cast<unsigned char>(quote)) {
      out += '\\';
      out += static_cast<char>(c);
    } else if (c == '\n') {
      out += "\\n";
    } else if (c == '\r') {
      out += "\\r";
    } else if (c == '\t') {
      out += "\\t";
    } else if (c < 0x20 || c == 0x7f) {
      static const char* kHex = "0123456789abcdef";
      out += "\\x";
      out += kHex[c >> 4];
      out += kHex[c & 15];
    } else {
      out += static_cast<char>(c);
    }
  }
  out += quote;
  return out;
}

// A node is excluded by its name or by its first output's name.
bool Excluded(const onnx::NodeProto& n,
              const std::unordered_set<std::string>& excluded) {
  return excluded.count(n.name()) != 0 ||
         (n.output_size() > 0 && excluded.count(n.output(0)) != 0);
}

std::unordered_set<std::string> InitializerNames(const onnx::GraphProto& g) {
  std::unordered_set<std::string> out;
  for (const auto& t : g.initializer()) out.insert(t.name());
  return out;
}

json::Value StringArray(const std::vector<std::string>& v) {
  std::vector<json::Value> items;
  items.reserve(v.size());
  for (const auto& s : v) items.push_back(json::Value::String(s));
  return json::Value::Array(std::move(items));
}

std::vector<std::string> ToStrings(const json::Value& v,
                                   const std::string& what) {
  std::vector<std::string> out;
  for (const auto& x : v.AsArray(what)) out.push_back(x.AsString(what));
  return out;
}

// Python's dict.update on an insertion-ordered list of pairs.
void Update(AttrPairs* dst, const AttrPairs& src) {
  for (const auto& [k, v] : src) {
    auto it = std::find_if(dst->begin(), dst->end(),
                           [&](const auto& p) { return p.first == k; });
    if (it != dst->end()) {
      it->second = v;
    } else {
      dst->emplace_back(k, v);
    }
  }
}

json::Value PairsToJson(const AttrPairs& pairs) {
  std::vector<json::Value> items;
  for (const auto& [k, v] : pairs) {
    items.push_back(json::Value::Array({json::Value::String(k), v}));
  }
  return json::Value::Array(std::move(items));
}

// An attribute dict given as a JSON array of [key, value] pairs (order kept)
// or as a JSON object (keys sorted).
AttrPairs ParseAttrPairs(const std::string& text, const std::string& what) {
  const json::Value v = json::Parse(text);
  AttrPairs out;
  if (v.is_object()) {
    for (const auto& [k, x] : v.AsObject(what)) out.emplace_back(k, x);
    return out;
  }
  for (const auto& item : v.AsArray(what)) {
    const auto& pair = item.AsArray(what);
    if (pair.size() != 2) {
      throw std::invalid_argument(what + ": expected [key, value] pairs");
    }
    Update(&out, {{pair[0].AsString(what), pair[1]}});
  }
  return out;
}

std::vector<std::string> ActivationInputs(
    const onnx::NodeProto& node, const std::unordered_set<std::string>& inits) {
  // _activation_inputs: the inputs before the first constant (or empty one)
  std::vector<std::string> out;
  for (const auto& x : node.input()) {
    if (x.empty() || inits.count(x) != 0) break;
    out.push_back(x);
  }
  return out;
}

PassResult WithChanged(onnx::ModelProto model, bool changed) {
  PassResult r;
  r.model = std::move(model);
  r.info.MutableObject()["changed"] = json::Value::Bool(changed);
  return r;
}

PassResult Info(const std::string& key, json::Value value) {
  PassResult r;
  r.info.MutableObject()[key] = std::move(value);
  return r;
}

std::optional<std::vector<std::string>> OptionalStrings(
    const PassArgs& a, const std::string& name) {
  if (!a.Has(name)) return std::nullopt;
  return a.GetStringList(name);
}

}  // namespace

// ---------------------------------------------------------------------------
// _register_domains

onnx::ModelProto RegisterQuarkDomains(const onnx::ModelProto& model,
                                      bool* changed) {
  onnx::ModelProto out = model;
  bool any = false;
  for (const char* domain : {"com.microsoft", "com.amd.quark"}) {
    bool found = false;
    for (auto& o : *out.mutable_opset_import()) {
      if (o.domain() == domain) {
        if (o.version() < 1) {
          o.set_version(1);
          any = true;
        }
        found = true;
        break;
      }
    }
    if (!found) {
      auto* o = out.add_opset_import();
      o->set_domain(domain);
      o->set_version(1);
      any = true;
    }
  }
  if (changed != nullptr) *changed = any;
  return out;
}

// ---------------------------------------------------------------------------
// _qdq_to_ms_domain

onnx::ModelProto QdqToMsDomain(const onnx::ModelProto& model, bool* changed) {
  onnx::ModelProto out = model;
  // {name: initializer}: a later initializer of the same name wins
  std::unordered_map<std::string, const onnx::TensorProto*> inits;
  for (const auto& t : out.graph().initializer()) inits[t.name()] = &t;
  bool any = false;
  for (auto& n : *out.mutable_graph()->mutable_node()) {
    if (n.op_type() != "QuantizeLinear" && n.op_type() != "DequantizeLinear") {
      continue;
    }
    if (!IsDefaultDomain(n.domain())) continue;
    if (n.input_size() <= 2) continue;
    auto it = inits.find(n.input(2));
    if (it == inits.end()) continue;
    const onnx::TensorProto& zp = *it->second;
    const int dt = zp.data_type();
    if (dt != onnx::TensorProto::INT8 && dt != onnx::TensorProto::UINT8 &&
        dt != onnx::TensorProto::INT16 && dt != onnx::TensorProto::UINT16 &&
        dt != onnx::TensorProto::INT32) {
      continue;
    }
    if (dt == onnx::TensorProto::INT32) {
      if (n.op_type() == "QuantizeLinear") continue;
      // np.count_nonzero(numpy_helper.to_array(zp)) != 0
      bool nonzero = false;
      if (zp.has_raw_data()) {
        for (int32_t v : DecodeLE<int32_t>(zp.raw_data())) {
          if (v != 0) nonzero = true;
        }
      } else {
        for (int32_t v : zp.int32_data()) {
          if (v != 0) nonzero = true;
        }
      }
      if (nonzero) continue;
    }
    n.set_domain("com.microsoft");
    any = true;
  }
  if (changed != nullptr) *changed = any;
  return out;
}

// ---------------------------------------------------------------------------
// _match_nodes

// Rewrite ECMAScript identity escapes of punctuation (\. \/ \( ...) into
// equivalent forms that do not go through the standard library's identity-
// escape check: outside a character class `\.` becomes `[.]`, inside one the
// escape is dropped (`[\.]` -> `[.]`). libc++ as shipped with llvm-mingw
// (the Windows wheel's toolchain) rejects `\.` with error_escape although
// it is valid ECMAScript; libstdc++ and Apple's libc++ accept it. Escapes
// whose meaning a bracket would change (\\ \[ \] \^ \-) and every
// letter/digit escape (\d \w \b \1 ...) are passed through unchanged.
static std::string NormalizeIdentityEscapes(const std::string& p) {
  static const std::string kPunct = ".*+?(){}|/$,:;=!@#%&~'\"<>`_";
  std::string out;
  out.reserve(p.size() + 8);
  bool in_class = false;
  for (size_t i = 0; i < p.size(); ++i) {
    const char c = p[i];
    if (c == '\\' && i + 1 < p.size()) {
      const char e = p[i + 1];
      if (kPunct.find(e) != std::string::npos) {
        if (in_class) {
          out += e;
        } else {
          out += '[';
          out += e;
          out += ']';
        }
      } else {
        out += c;
        out += e;
      }
      ++i;
      continue;
    }
    if (!in_class && c == '[') {
      in_class = true;
      out += c;
      // a leading ^ and a leading ] belong to the class
      if (i + 1 < p.size() && p[i + 1] == '^') out += p[++i];
      if (i + 1 < p.size() && p[i + 1] == ']') out += p[++i];
      continue;
    }
    if (in_class && c == ']') in_class = false;
    out += c;
  }
  return out;
}

std::vector<std::string> MatchQuarkNodes(
    const onnx::ModelProto& model, const std::vector<std::string>& patterns) {
  std::vector<std::string> out;
  for (const auto& p : patterns) {
    if (p.rfind('^', 0) != 0) {
      out.push_back(p);
      continue;
    }
    if (p.find(".*") == std::string::npos) {
      throw std::invalid_argument("invalid pattern " + PyRepr(p) +
                                  ": patterns start with ^ and contain .*");
    }
    std::regex re;
    try {
      re = std::regex(NormalizeIdentityEscapes(p), std::regex::ECMAScript);
    } catch (const std::regex_error& e) {
      throw std::invalid_argument("invalid pattern " + PyRepr(p) + ": " +
                                  e.what());
    }
    bool hit = false;
    for (const auto& n : model.graph().node()) {
      if (!n.name().empty() && std::regex_search(n.name(), re)) {
        out.push_back(n.name());
        hit = true;
      }
    }
    if (!hit) {
      throw std::invalid_argument("pattern " + PyRepr(p) + " matches no node");
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// _quantizable

bool QuarkQuantizable(const onnx::ModelProto& model,
                      const std::optional<std::vector<std::string>>& op_types,
                      const std::vector<std::string>& exclude) {
  // `set(op_types) if op_types else None`: an empty list means every type
  std::optional<std::unordered_set<std::string>> types;
  if (op_types.has_value() && !op_types->empty()) {
    types.emplace(op_types->begin(), op_types->end());
  }
  const std::unordered_set<std::string> excluded(exclude.begin(),
                                                 exclude.end());
  const auto inits = InitializerNames(model.graph());
  // onnx.shape_inference.infer_shapes (non-strict, no type check, no data
  // propagation); a failure falls back to the model as given
  onnx::ModelProto inferred = model;
  try {
    onnx::shape_inference::InferShapes(inferred);
  } catch (...) {
    inferred = model;
  }
  std::unordered_set<std::string> floats;
  auto collect = [&](const onnx::ValueInfoProto& vi) {
    if (!vi.type().has_tensor_type()) return;
    const int et = vi.type().tensor_type().elem_type();
    if (et == onnx::TensorProto::FLOAT || et == onnx::TensorProto::FLOAT16) {
      floats.insert(vi.name());
    }
  };
  for (const auto& vi : inferred.graph().value_info()) collect(vi);
  for (const auto& vi : inferred.graph().output()) collect(vi);
  for (const auto& vi : inferred.graph().input()) collect(vi);
  auto is_float_act = [&](const std::string& x) {
    return floats.count(x) != 0 && inits.count(x) == 0;
  };
  for (const auto& n : model.graph().node()) {
    if (types.has_value() && types->count(n.op_type()) == 0) continue;
    if (Excluded(n, excluded)) continue;
    for (const auto& x : n.input()) {
      if (is_float_act(x)) return true;
    }
    for (const auto& x : n.output()) {
      if (is_float_act(x)) return true;
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// _quantized_batch_norms / _without_batch_norm

std::vector<std::string> QuantizedBatchNorms(
    const onnx::ModelProto& model,
    const std::optional<std::vector<std::string>>& op_types,
    const std::vector<std::string>& exclude) {
  std::vector<std::string> out;
  if (!op_types.has_value() || !Contains(*op_types, "BatchNormalization")) {
    return out;
  }
  const std::unordered_set<std::string> excluded(exclude.begin(),
                                                 exclude.end());
  std::unordered_set<std::string> seen;
  for (const auto& n : model.graph().node()) {
    if (n.op_type() == "BatchNormalization" && !Excluded(n, excluded) &&
        seen.insert(n.name()).second) {
      out.push_back(n.name());
    }
  }
  return out;
}

std::optional<std::vector<std::string>> WithoutBatchNorm(
    const onnx::ModelProto& model,
    const std::optional<std::vector<std::string>>& op_types) {
  bool has_bn = false;
  for (const auto& n : model.graph().node()) {
    if (n.op_type() == "BatchNormalization") has_bn = true;
  }
  std::set<std::string> types;
  if (op_types.has_value()) {
    types.insert(op_types->begin(), op_types->end());
  } else {
    for (const auto& n : model.graph().node()) types.insert(n.op_type());
  }
  if (!has_bn) {
    if (!op_types.has_value()) return std::nullopt;
    return std::vector<std::string>(types.begin(), types.end());
  }
  types.erase("BatchNormalization");
  return std::vector<std::string>(types.begin(), types.end());
}

// ---------------------------------------------------------------------------
// _transformer_scope / _matmul_add_consumers

std::vector<std::string> TransformerScopeSkips(const onnx::ModelProto& model,
                                               bool keep_constants,
                                               bool matmul_const_b_only) {
  std::vector<std::string> skip;
  if (!matmul_const_b_only) return skip;
  auto consts = InitializerNames(model.graph());
  if (!keep_constants) {
    for (const auto& n : model.graph().node()) {
      if (n.op_type() == "Constant" && n.output_size() > 0) {
        consts.insert(n.output(0));
      }
    }
  }
  for (const auto& n : model.graph().node()) {
    if (n.op_type() != "MatMul") continue;
    const std::string b = n.input_size() > 1 ? n.input(1) : "";
    if (consts.count(b) != 0) continue;
    skip.push_back(!n.name().empty()     ? n.name()
                   : n.output_size() > 0 ? n.output(0)
                                         : "");
  }
  return skip;
}

std::vector<std::string> MatMulAddConsumers(
    const onnx::ModelProto& model, const std::vector<std::string>& converted) {
  std::vector<std::string> out;
  const auto& nodes = model.graph().node();
  for (const auto& n : nodes) {
    if (n.op_type() != "MatMul") continue;
    if (!Contains(converted, n.name().empty() ? "" : n.name() + "_Q4")) {
      continue;
    }
    if (n.output_size() == 0) continue;
    const std::string& y = n.output(0);
    int users = 0;
    bool user_is_add = false;
    for (const auto& m : nodes) {
      if (std::find(m.input().begin(), m.input().end(), y) != m.input().end()) {
        ++users;
        user_is_add = m.op_type() == "Add";
      }
    }
    if (users == 1 && user_is_add) {
      out.push_back(n.name().empty() ? y : n.name());
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// _layer_overrides

LayerOverrideResult ResolveLayerOverrides(
    const onnx::ModelProto& model,
    const std::vector<LayerOverrideRule>& rules) {
  LayerOverrideResult r;
  const auto inits = InitializerNames(model.graph());
  // {n.name: n for n in nodes if n.name}: a later node of the same name wins
  std::unordered_map<std::string, const onnx::NodeProto*> by_name;
  for (const auto& n : model.graph().node()) {
    if (!n.name().empty()) by_name[n.name()] = &n;
  }
  std::unordered_map<std::string, size_t> slot;  // tensor -> index in tensors
  auto& events = r.events.MutableArray();
  auto set = [&](const std::string& t, const std::pair<std::string, bool>& s) {
    auto it = slot.find(t);
    if (it == slot.end()) {
      slot.emplace(t, r.tensors.size());
      r.tensors.emplace_back(t, s.first, s.second);
    } else {
      std::get<1>(r.tensors[it->second]) = s.first;
      std::get<2>(r.tensors[it->second]) = s.second;
    }
  };
  auto apply = [&](size_t idx, const onnx::NodeProto& node) {
    const auto& rule = rules[idx];
    events.push_back(
        json::Value::Array({json::Value::String("apply"),
                            json::Value::Int(static_cast<int64_t>(idx)),
                            json::Value::String(node.name())}));
    if (rule.input.has_value()) {
      for (const auto& t : ActivationInputs(node, inits)) set(t, *rule.input);
    }
    if (rule.output.has_value()) {
      for (const auto& t : node.output()) set(t, *rule.output);
    }
  };
  for (size_t idx = 0; idx < rules.size(); ++idx) {
    const auto& rule = rules[idx];
    if (rule.by_type) {
      for (const auto& n : model.graph().node()) {
        if (!Contains(rule.op_types, n.op_type())) continue;
        if (rule.exclude) {
          if (!n.name().empty()) r.excluded.push_back(n.name());
        } else {
          apply(idx, n);
        }
      }
      continue;
    }
    std::vector<std::string> names;
    try {
      names = MatchQuarkNodes(model, rule.patterns);
    } catch (const std::invalid_argument& e) {
      events.push_back(json::Value::Array(
          {json::Value::String("error"), json::Value::String(e.what())}));
      return r;
    }
    if (rule.bad_pattern_after) {
      events.push_back(
          json::Value::Array({json::Value::String("bad_pattern"),
                              json::Value::Int(static_cast<int64_t>(idx))}));
      return r;
    }
    for (const auto& name : names) {
      auto it = by_name.find(name);
      if (it == by_name.end()) {
        events.push_back(
            json::Value::Array({json::Value::String("missing"),
                                json::Value::Int(static_cast<int64_t>(idx)),
                                json::Value::String(name)}));
        return r;
      }
      apply(idx, *it->second);
    }
  }
  return r;
}

// ---------------------------------------------------------------------------
// _activation_rules

namespace {

// (op, Quark option, default) of the Q/DQ removal after a producer
const std::vector<std::tuple<std::string, std::string, bool>>& RemoveAfter() {
  static const std::vector<std::tuple<std::string, std::string, bool>> k = {
      {"Relu", "RemoveQDQConvRelu", true},
      {"Clip", "RemoveQDQConvClip", true},
      {"LeakyRelu", "RemoveQDQConvLeakyRelu", true},
      {"PRelu", "RemoveQDQConvPRelu", true},
      {"Gelu", "RemoveQDQConvGelu", false},
  };
  return k;
}

// Quark's Align* options -> the op types whose parameters they align
const std::vector<std::pair<std::string, std::vector<std::string>>>&
AlignOptions() {
  static const std::vector<std::pair<std::string, std::vector<std::string>>> k =
      {
          {"AlignConcat", {"Concat"}},
          {"AlignPool", {"MaxPool", "AveragePool", "GlobalAveragePool"}},
          {"AlignPad", {"Pad"}},
          {"AlignSlice", {"Slice"}},
          {"AlignTranspose", {"Transpose"}},
          {"AlignReshape", {"Reshape"}},
      };
  return k;
}

// full_qdq.QUARK_QDQ_PRODUCERS
const std::vector<std::string>& QuarkQdqProducers() {
  static const std::vector<std::string> k = {
      "Conv",   "Add",  "MaxPool",      "AveragePool", "GlobalAveragePool",
      "MatMul", "Gemm", "ConvTranspose"};
  return k;
}

// The outputs calibrated on their own: Slice (what ConvertSplitToSlice makes of
// a Split with sizes; a Split that stays a Split shares its input's parameters,
// as ONNX Runtime's QDQSplit does, whichever quantizer), then the ops onnxsim's
// own flows would share parameters across but Quark's default operator
// quantizer (QDQOperatorBase) gives input and output their own ranges.
const std::vector<std::string>& UnsharedOps() {
  static const std::vector<std::string> k = {
      "Slice",    "Flatten",    "Expand",       "Tile",
      "Identity", "GridSample", "DepthToSpace", "SpaceToDepth"};
  return k;
}

const std::vector<std::string>& FlagOptions() {
  static const std::vector<std::string> k = [] {
    std::vector<std::string> v;
    for (const auto& [op, key, def] : RemoveAfter()) v.push_back(key);
    v.push_back("RemoveQDQInstanceNorm");
    v.push_back("FoldRelu");
    v.push_back("QuantizeAllOpTypes");
    for (const auto& [key, ops] : AlignOptions()) v.push_back(key);
    return v;
  }();
  return k;
}

}  // namespace

json::Value QuarkActivationRules(
    const std::vector<std::pair<std::string, bool>>& flags,
    const std::vector<std::string>& extra_op_types, bool symmetric,
    bool extended, bool npu_cnn) {
  auto flag = [&](const std::string& key, bool def) {
    for (const auto& [k, v] : flags) {
      if (k == key) return v;
    }
    return def;
  };
  std::vector<std::string> after;
  for (const auto& [op, key, def] : RemoveAfter()) {
    if (flag(key, def)) after.push_back(op);
  }
  std::vector<std::string> producers = QuarkQdqProducers();
  if (flag("RemoveQDQInstanceNorm", false)) {
    producers.push_back("InstanceNormalization");
  }
  std::vector<std::string> align;
  if (extended) {
    for (const auto& [key, ops] : AlignOptions()) {
      if (flag(key, false)) align.insert(align.end(), ops.begin(), ops.end());
    }
  }
  std::vector<std::string> shared;
  if (!(extended || npu_cnn)) shared.push_back("AveragePool");
  json::Value r = json::Value::Object();
  auto& m = r.MutableObject();
  m["remove_qdq_after"] = StringArray(after);
  m["remove_qdq_producers"] = StringArray(producers);
  m["fold_activation"] = json::Value::Bool(
      !symmetric && (extended ? flag("FoldRelu", false) : true));
  m["adjust_activation_ranges"] = json::Value::Bool(true);
  m["quantize_prelu_slope"] = json::Value::Bool(
      extended || npu_cnn || flag("QuantizeAllOpTypes", false) ||
      Contains(extra_op_types, "PRelu"));
  m["align_ops"] = StringArray(align);
  m["unshared_ops"] = StringArray(UnsharedOps());
  m["shared_ops"] = StringArray(shared);
  return r;
}

// ---------------------------------------------------------------------------
// _block_attr_overrides

json::Value QuarkBlockAttrOverrides(
    const std::string& act_dtype, const std::string& wt_dtype,
    const std::optional<AttrPairs>& bfp_attributes,
    const std::optional<AttrPairs>& mx_attributes) {
  auto I = [](int64_t v) { return json::Value::Int(v); };
  auto S = [](const char* v) { return json::Value::String(v); };
  // Quark's BFP_OP_DEFAULT_ATTRS / MX_OP_DEFAULT_ATTRS
  AttrPairs bfp = {
      {"bfp_method", S("to_bfp")},    {"axis", I(1)},
      {"bit_width", I(16)},           {"block_size", I(8)},
      {"rounding_mode", I(0)},        {"sub_block_size", I(2)},
      {"sub_block_shift_bits", I(1)}, {"convert_to_bfloat_before_bfp", I(0)}};
  AttrPairs mx = {{"element_dtype", S("int8")},
                  {"axis", I(1)},
                  {"block_size", I(32)},
                  {"rounding_mode", I(0)}};
  // DEFAULT_MICROEXPONENTS_PARAMS / DEFAULT_MICROSCALING_PARAMS
  const AttrPairs bfp_prime = {{"bfp_method", S("to_bfp_prime")},
                               {"axis", I(1)},
                               {"bit_width", I(13)},
                               {"block_size", I(16)},
                               {"sub_block_size", I(2)},
                               {"sub_block_shift_bits", I(1)},
                               {"rounding_mode", I(2)}};
  const AttrPairs mx_params = {{"element_dtype", S("int8")},
                               {"axis", I(1)},
                               {"block_size", I(32)},
                               {"rounding_mode", I(2)}};
  static const std::map<std::string, int64_t> kMxBfpBits = {
      {"mx4", 11}, {"mx6", 13}, {"mx9", 16}};
  static const std::map<std::string, std::string> kMxElement = {
      {"mxfp4_e2m1", "fp4_e2m1"}, {"mxfp6_e3m2", "fp6_e3m2"},
      {"mxfp6_e2m3", "fp6_e2m3"}, {"mxfp8_e5m2", "fp8_e5m2"},
      {"mxfp8_e4m3", "fp8_e4m3"}, {"mxint8", "int8"}};
  const bool same = act_dtype == wt_dtype;
  if (bfp_attributes.has_value()) {
    Update(&bfp, *bfp_attributes);
  } else if (same && kMxBfpBits.count(act_dtype) != 0) {
    Update(&bfp, bfp_prime);
    Update(&bfp, {{"bit_width", I(kMxBfpBits.at(act_dtype))}});
  }
  if (mx_attributes.has_value()) {
    Update(&mx, *mx_attributes);
  } else if (same && kMxElement.count(act_dtype) != 0) {
    Update(&mx, mx_params);
    Update(&mx,
           {{"element_dtype", json::Value::String(kMxElement.at(act_dtype))}});
  }
  json::Value r = json::Value::Object();
  r.MutableObject()["BFPQuantizeDequantize"] = PairsToJson(bfp);
  r.MutableObject()["MXQuantizeDequantize"] = PairsToJson(mx);
  return r;
}

// ---------------------------------------------------------------------------
// Registration

void RegisterQuarkCompatPasses() {
  {
    PassInfo p;
    p.name = "quark_register_domains";
    p.category = "quantization";
    p.description =
        "Registers the com.microsoft and com.amd.quark operator sets, in "
        "that order, as Quark's set_parameters_and_domain does on every "
        "model it quantizes: an imported domain keeps its place and version "
        "(at least 1), a missing one is appended at version 1. info: "
        "{changed}. Port of onnxsim/quark_compat.py _register_domains.";
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m = RegisterQuarkDomains(a.model(0), &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quark_qdq_to_ms_domain";
    p.category = "quantization";
    p.description =
        "Quark's extended quantizer's final _convert_qdq_nodes: every "
        "default-domain QuantizeLinear / DequantizeLinear whose zero point "
        "is an int8 / uint8 / int16 / uint16 / int32 initializer moves to "
        "the com.microsoft domain, except an int32 QuantizeLinear and an "
        "int32 DequantizeLinear with a non-zero zero point. The operator set "
        "is not registered (see quark_register_domains). info: {changed}. "
        "Port of onnxsim/quark_compat.py _qdq_to_ms_domain.";
    p.run = [](const PassArgs& a) {
      bool changed = false;
      auto m = QdqToMsDomain(a.model(0), &changed);
      return WithChanged(std::move(m), changed);
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quark_match_nodes";
    p.category = "analysis";
    p.returns_model = false;
    p.description =
        "Node names selected by Quark-style patterns: plain names as given, "
        "and \"^...\" regular expressions that must contain \".*\" (searched "
        "in every non-empty node name; ECMAScript syntax). A malformed "
        "pattern or one matching no node is an error. info: {names}. Port "
        "of onnxsim/quark_compat.py _match_nodes.";
    p.options = {Opt("patterns", PassOptionType::kStringList, "",
                     "node names and ^...-patterns")};
    p.run = [](const PassArgs& a) {
      return Info("names", StringArray(MatchQuarkNodes(
                               a.model(0), a.GetStringList("patterns"))));
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quark_quantizable";
    p.category = "analysis";
    p.returns_model = false;
    p.description =
        "Quark's check_model_quantizable: whether a node of the given op "
        "types (null or empty: any), not excluded by name or first output, "
        "reads or writes a float / float16 tensor (by shape inference) that "
        "is not an initializer. info: {quantizable}. Port of "
        "onnxsim/quark_compat.py _quantizable.";
    p.options = {
        Opt("op_types", PassOptionType::kStringList, "null",
            "op types Quark quantizes (null: every op type)"),
        Opt("exclude", PassOptionType::kStringList, "[]",
            "node names (or first-output names) excluded"),
    };
    p.run = [](const PassArgs& a) {
      return Info("quantizable", json::Value::Bool(QuarkQuantizable(
                                     a.model(0), OptionalStrings(a, "op_types"),
                                     a.GetStringList("exclude"))));
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quark_quantized_batch_norms";
    p.category = "analysis";
    p.returns_model = false;
    p.description =
        "The BatchNormalization nodes Quark's BatchNorm folding passes leave "
        "alone because it is asked to quantize them: none unless "
        "BatchNormalization is in op_types, else every one not excluded by "
        "name or first output. info: {names}. Port of "
        "onnxsim/quark_compat.py _quantized_batch_norms.";
    p.options = {
        Opt("op_types", PassOptionType::kStringList, "null",
            "op types Quark quantizes (null: none listed)"),
        Opt("exclude", PassOptionType::kStringList, "[]",
            "node names (or first-output names) excluded"),
    };
    p.run = [](const PassArgs& a) {
      return Info("names", StringArray(QuantizedBatchNorms(
                               a.model(0), OptionalStrings(a, "op_types"),
                               a.GetStringList("exclude"))));
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quark_without_batch_norm";
    p.category = "analysis";
    p.returns_model = false;
    p.description =
        "op_types without BatchNormalization (every op type of the model "
        "when null) if the model still has a BatchNormalization node -- "
        "Quark quantizes BatchNorms only when it converts them -- else "
        "op_types as given. info: {op_types} (sorted, or null). Port of "
        "onnxsim/quark_compat.py _without_batch_norm.";
    p.options = {Opt("op_types", PassOptionType::kStringList, "null",
                     "op types (null: every op type of the model)")};
    p.run = [](const PassArgs& a) {
      auto types = WithoutBatchNorm(a.model(0), OptionalStrings(a, "op_types"));
      return Info("op_types", types.has_value() ? StringArray(*types)
                                                : json::Value::Null());
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quark_transformer_scope";
    p.category = "analysis";
    p.returns_model = false;
    p.description =
        "The MatMul nodes Quark's NPU transformer scheme keeps float (it "
        "quantizes Gemm and MatMul only): with matmul_const_b_only, those "
        "whose second operand is neither an initializer nor -- unless "
        "keep_constants -- a Constant node's output. info: {skip} (node "
        "names, or first outputs). Port of onnxsim/quark_compat.py "
        "ModelQuantizer._transformer_scope.";
    p.options = {
        OptBool("keep_constants", false,
                "Constant nodes stay activations (OptimizeModel and "
                "SimplifyModel off, or SkipPreprocess)"),
        OptBool("matmul_const_b_only", true, "Quark's MatMulConstBOnly option"),
    };
    p.run = [](const PassArgs& a) {
      return Info("skip", StringArray(TransformerScopeSkips(
                              a.model(0), a.GetBool("keep_constants"),
                              a.GetBool("matmul_const_b_only"))));
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quark_matmul_add_consumers";
    p.category = "analysis";
    p.returns_model = false;
    p.description =
        "MatMul nodes converted to MatMulNBits (converted: their new "
        "\"<name>_Q4\" names) whose only consumer is an Add -- the pattern "
        "ONNX Runtime fuses into a Gemm, which Quark does not quantize. "
        "info: {names}. Port of onnxsim/quark_compat.py "
        "_matmul_add_consumers.";
    p.options = {Opt("converted", PassOptionType::kStringList, "[]",
                     "names of the MatMulNBits nodes")};
    p.run = [](const PassArgs& a) {
      return Info("names", StringArray(MatMulAddConsumers(
                               a.model(0), a.GetStringList("converted"))));
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quark_layer_overrides";
    p.category = "analysis";
    p.returns_model = false;
    p.description =
        "The tensors Quark's layer_type_config / specific_layer_config "
        "reach. rules_json is a JSON array of rules, in Quark's order "
        "(layer_type_config entries, then specific_layer_config ones): "
        "{\"op_types\": [...]} or {\"patterns\": [...], "
        "\"bad_pattern_after\": bool}, with \"exclude\": bool (the None "
        "key: exclude the named nodes of those op types) and \"input\" / "
        "\"output\": [dtype, symmetric] or null, applied to a node's "
        "activation inputs (those before its first initializer) / outputs; "
        "later rules win. info: {tensors: [[tensor, dtype, symmetric], ...], "
        "excluded: [...], events: [[\"apply\", rule, node] | [\"missing\", "
        "rule, name] | [\"error\", message] | [\"bad_pattern\", rule], "
        "...]}. Port of onnxsim/quark_compat.py "
        "ModelQuantizer._layer_overrides.";
    p.options = {Opt("rules_json", PassOptionType::kString, "",
                     "the rules as a JSON array (see the description)")};
    p.run = [](const PassArgs& a) {
      const json::Value spec = json::Parse(a.GetString("rules_json"));
      std::vector<LayerOverrideRule> rules;
      auto side = [](const json::Value& v)
          -> std::optional<std::pair<std::string, bool>> {
        if (v.is_null()) return std::nullopt;
        const auto& pair = v.AsArray("input/output");
        if (pair.size() != 2) {
          throw std::invalid_argument(
              "rules_json: input/output must be [dtype, symmetric]");
        }
        return std::make_pair(pair[0].AsString("dtype"),
                              pair[1].AsBool("symmetric"));
      };
      for (const auto& item : spec.AsArray("rules_json")) {
        const auto& o = item.AsObject("rule");
        LayerOverrideRule rule;
        auto get = [&](const char* k) -> const json::Value* {
          auto it = o.find(k);
          return it == o.end() ? nullptr : &it->second;
        };
        if (const auto* v = get("op_types")) {
          rule.op_types = ToStrings(*v, "op_types");
        } else if (const auto* v = get("patterns")) {
          rule.by_type = false;
          rule.patterns = ToStrings(*v, "patterns");
        } else {
          throw std::invalid_argument(
              "rules_json: a rule needs \"op_types\" or \"patterns\"");
        }
        if (const auto* v = get("bad_pattern_after")) {
          rule.bad_pattern_after = v->AsBool("bad_pattern_after");
        }
        if (const auto* v = get("exclude")) rule.exclude = v->AsBool("exclude");
        if (const auto* v = get("input")) rule.input = side(*v);
        if (const auto* v = get("output")) rule.output = side(*v);
        rules.push_back(std::move(rule));
      }
      const auto res = ResolveLayerOverrides(a.model(0), rules);
      PassResult r;
      std::vector<json::Value> tensors;
      for (const auto& [t, dt, sym] : res.tensors) {
        tensors.push_back(
            json::Value::Array({json::Value::String(t), json::Value::String(dt),
                                json::Value::Bool(sym)}));
      }
      auto& m = r.info.MutableObject();
      m["tensors"] = json::Value::Array(std::move(tensors));
      m["excluded"] = StringArray(res.excluded);
      m["events"] = res.events;
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quark_activation_rules";
    p.category = "quantization";
    p.model_inputs = {};
    p.returns_model = false;
    p.description =
        "The quantize_full_qdq options for Quark's Q/DQ-removal, Relu "
        "folding and Align* options (no model): remove_qdq_after "
        "(RemoveQDQConvRelu / Clip / LeakyRelu / PRelu on, Gelu off by "
        "default), remove_qdq_producers (+ InstanceNormalization with "
        "RemoveQDQInstanceNorm), fold_activation (asymmetric activations; "
        "under the extended quantizer only with FoldRelu), "
        "adjust_activation_ranges, quantize_prelu_slope, align_ops (extended "
        "quantizer only), unshared_ops and shared_ops. info: those keys. "
        "Port of onnxsim/quark_compat.py _activation_rules.";
    for (const auto& key : FlagOptions()) {
      bool def = false;
      for (const auto& [op, k, d] : RemoveAfter()) {
        if (k == key) def = d;
      }
      p.options.push_back(OptBool(key, def, "Quark extra option"));
    }
    p.options.push_back(Opt("ExtraOpTypesToQuantize",
                            PassOptionType::kStringList, "[]",
                            "Quark extra option"));
    p.options.push_back(
        Opt("symmetric", PassOptionType::kBool, "", "symmetric activations"));
    p.options.push_back(OptBool("extended", false,
                                "Quark's extended (ExtendedQuantFormat) "
                                "quantizer"));
    p.options.push_back(OptBool("npu_cnn", false, "the NPU CNN scheme"));
    p.run = [](const PassArgs& a) {
      std::vector<std::pair<std::string, bool>> flags;
      for (const auto& key : FlagOptions()) {
        flags.emplace_back(key, a.GetBool(key));
      }
      PassResult r;
      r.info = QuarkActivationRules(
          flags, a.GetStringList("ExtraOpTypesToQuantize"),
          a.GetBool("symmetric"), a.GetBool("extended"), a.GetBool("npu_cnn"));
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quark_block_attr_overrides";
    p.category = "quantization";
    p.model_inputs = {};
    p.returns_model = false;
    p.description =
        "The attributes of the BFPQuantizeDequantize / MXQuantizeDequantize "
        "nodes Quark emits for an (activation, weight) dtype pair (no "
        "model): its default attributes (rounding_mode 0), updated by the "
        "BFPAttributes / MXAttributes extra options or -- only when both "
        "dtypes are the same MX4 / MX6 / MX9 / MXFP* / MXInt8 format -- that "
        "format's own. bfp_attributes_json / mx_attributes_json: a JSON "
        "array of [key, value] pairs (or an object). info: "
        "{BFPQuantizeDequantize, MXQuantizeDequantize}, each a [key, value] "
        "pair list in Python dict order. Port of onnxsim/quark_compat.py "
        "ModelQuantizer._block_attr_overrides.";
    p.options = {
        Opt("act_dtype", PassOptionType::kString, "", "activation dtype"),
        Opt("wt_dtype", PassOptionType::kString, "", "weight dtype"),
        Opt("bfp_attributes_json", PassOptionType::kString, "null",
            "the BFPAttributes extra option (null: not given)"),
        Opt("mx_attributes_json", PassOptionType::kString, "null",
            "the MXAttributes extra option (null: not given)"),
    };
    p.run = [](const PassArgs& a) {
      std::optional<AttrPairs> bfp, mx;
      if (a.Has("bfp_attributes_json")) {
        bfp = ParseAttrPairs(a.GetString("bfp_attributes_json"),
                             "bfp_attributes_json");
      }
      if (a.Has("mx_attributes_json")) {
        mx = ParseAttrPairs(a.GetString("mx_attributes_json"),
                            "mx_attributes_json");
      }
      PassResult r;
      r.info = QuarkBlockAttrOverrides(a.GetString("act_dtype"),
                                       a.GetString("wt_dtype"), bfp, mx);
      return r;
    };
    RegisterPass(std::move(p));
  }
}

}  // namespace onnxsim
