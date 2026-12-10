// SPDX-License-Identifier: Apache-2.0
//
// See ported_reconstruct.h. Ports of onnxsim/hf_reconstruct.py
// (_reconstruct_llama_family_hf) and onnxsim/qwen3_5_reconstruct.py
// (reconstruct_qwen3_5_language_model, reconstruct_qwen3_5_vision_encoder),
// including the op-building helpers they share with
// onnxsim/gguf_reconstruct.py (_Builder, _linear, _rmsnorm, _apply_rope, ...).
//
// Parity notes. Node, value and constant names come from one counter that
// every op and every *new* constant advances (constants are deduplicated by
// shape, dtype and bytes, exactly like _Builder.const), so the order of every
// Op/Const call below mirrors the Python evaluation order -- nested Python
// calls are spelled as separate statements because C++ leaves argument
// evaluation order unspecified. Attributes are emitted sorted by name, as
// onnx.helper.make_node does. Build-time constants (RoPE inverse frequencies,
// vision RoPE tables, interpolation weights) are computed in float64 with the
// same operation order as numpy and rounded to float32 once; floating-point
// contraction is disabled so no FMA changes that rounding.

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include "ported_reconstruct.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "json_lite.h"
#include "pass_registry.h"
#include "raw_data_le.h"

namespace onnxsim {

namespace {

constexpr int64_t kOpset = 17;
constexpr int64_t kIrVersion = 8;

// ---------------------------------------------------------------------------
// Config access with the Python originals' semantics (int(), float(), bool(),
// dict.get with a default).

const json::Value* Find(const json::Value& obj, const std::string& key) {
  const auto& members = obj.AsObject("config");
  auto it = members.find(key);
  return it == members.end() ? nullptr : &it->second;
}

const json::Value& Req(const json::Value& obj, const std::string& key) {
  const json::Value* v = Find(obj, key);
  if (v == nullptr) {
    throw std::invalid_argument("config is missing required key '" + key + "'");
  }
  return *v;
}

// Python int(): truncates a float, maps a bool to 0/1.
int64_t PyInt(const json::Value& v, const std::string& what) {
  if (v.is_bool()) return v.AsBool() ? 1 : 0;
  if (!v.is_number()) {
    throw std::invalid_argument("config '" + what + "' must be a number");
  }
  try {
    return v.AsInt(what);
  } catch (const std::invalid_argument&) {
    return static_cast<int64_t>(std::trunc(v.AsDouble(what)));
  }
}

double PyFloat(const json::Value& v, const std::string& what) {
  if (v.is_bool()) return v.AsBool() ? 1.0 : 0.0;
  if (!v.is_number()) {
    throw std::invalid_argument("config '" + what + "' must be a number");
  }
  return v.AsDouble(what);
}

bool Truthy(const json::Value& v) {
  switch (v.type()) {
    case json::Value::Type::kNull:
      return false;
    case json::Value::Type::kBool:
      return v.AsBool();
    case json::Value::Type::kNumber:
      return v.AsDouble() != 0.0;
    case json::Value::Type::kString:
      return !v.AsString().empty();
    case json::Value::Type::kArray:
      return !v.AsArray().empty();
    case json::Value::Type::kObject:
      return !v.AsObject().empty();
  }
  return false;
}

int64_t GetInt(const json::Value& obj, const std::string& key) {
  return PyInt(Req(obj, key), key);
}
int64_t GetInt(const json::Value& obj, const std::string& key, int64_t def) {
  const json::Value* v = Find(obj, key);
  return v == nullptr ? def : PyInt(*v, key);
}
double GetFloat(const json::Value& obj, const std::string& key, double def) {
  const json::Value* v = Find(obj, key);
  return v == nullptr ? def : PyFloat(*v, key);
}
bool GetBool(const json::Value& obj, const std::string& key, bool def) {
  const json::Value* v = Find(obj, key);
  return v == nullptr ? def : Truthy(*v);
}

int64_t FloorDiv(int64_t a, int64_t b, const std::string& what) {
  if (b == 0) throw std::invalid_argument(what + ": division by zero");
  int64_t q = a / b;
  if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
  return q;
}
int64_t PyMod(int64_t a, int64_t b, const std::string& what) {
  if (b == 0) throw std::invalid_argument(what + ": modulo by zero");
  int64_t r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) r += b;
  return r;
}

std::string PyStrRepr(const std::string& s) {
  const bool use_double =
      s.find('\'') != std::string::npos && s.find('"') == std::string::npos;
  const char q = use_double ? '"' : '\'';
  std::string out(1, q);
  for (char c : s) {
    if (c == '\\') {
      out += "\\\\";
    } else if (c == q) {
      out += '\\';
      out += c;
    } else if (c == '\n') {
      out += "\\n";
    } else if (c == '\r') {
      out += "\\r";
    } else if (c == '\t') {
      out += "\\t";
    } else {
      out += c;
    }
  }
  out += q;
  return out;
}

// Python repr() of a JSON value, for error messages.
std::string PyRepr(const json::Value& v) {
  switch (v.type()) {
    case json::Value::Type::kNull:
      return "None";
    case json::Value::Type::kBool:
      return v.AsBool() ? "True" : "False";
    case json::Value::Type::kString:
      return PyStrRepr(v.AsString());
    case json::Value::Type::kNumber:
      try {
        return std::to_string(v.AsInt());
      } catch (const std::invalid_argument&) {
        char buf[64];
        auto res = std::to_chars(buf, buf + sizeof(buf), v.AsDouble());
        return std::string(buf, res.ptr);
      }
    default:
      return v.Dump();
  }
}

// ---------------------------------------------------------------------------
// onnx.helper equivalents.

onnx::AttributeProto AttrInt(const std::string& name, int64_t v) {
  onnx::AttributeProto a;
  a.set_name(name);
  a.set_i(v);
  a.set_type(onnx::AttributeProto::INT);
  return a;
}

onnx::AttributeProto AttrInts(const std::string& name,
                              const std::vector<int64_t>& v) {
  onnx::AttributeProto a;
  a.set_name(name);
  for (int64_t x : v) a.add_ints(x);
  a.set_type(onnx::AttributeProto::INTS);
  return a;
}

onnx::AttributeProto AttrFloat(const std::string& name, double v) {
  onnx::AttributeProto a;
  a.set_name(name);
  a.set_f(static_cast<float>(v));
  a.set_type(onnx::AttributeProto::FLOAT);
  return a;
}

onnx::ValueInfoProto ValueInfo(const std::string& name, int32_t elem_type,
                               const std::vector<int64_t>& dims) {
  onnx::ValueInfoProto vi;
  vi.set_name(name);
  auto* tt = vi.mutable_type()->mutable_tensor_type();
  tt->set_elem_type(elem_type);
  auto* shape = tt->mutable_shape();
  for (int64_t d : dims) shape->add_dim()->set_dim_value(d);
  return vi;
}

// gguf_reconstruct._Builder.
class Builder {
 public:
  std::vector<onnx::NodeProto> nodes;
  std::vector<onnx::TensorProto> inits;

  std::string Name(const std::string& prefix) {
    ++counter_;
    return prefix + "." + std::to_string(counter_);
  }

  std::string Op(const std::string& op_type,
                 const std::vector<std::string>& inputs,
                 const std::string& prefix,
                 std::vector<onnx::AttributeProto> attrs = {}) {
    std::string out = Name(prefix);
    onnx::NodeProto n;
    for (const auto& i : inputs) n.add_input(i);
    n.add_output(out);
    n.set_op_type(op_type);
    std::stable_sort(
        attrs.begin(), attrs.end(),
        [](const onnx::AttributeProto& a, const onnx::AttributeProto& b) {
          return a.name() < b.name();
        });
    for (auto& a : attrs) *n.add_attribute() = std::move(a);
    nodes.push_back(std::move(n));
    return out;
  }

  // _Builder.const: deduplicated by (shape, dtype, bytes).
  std::string Const(int32_t data_type, const std::vector<int64_t>& dims,
                    std::string raw, const std::string& prefix) {
    std::string key = std::to_string(data_type) + ":";
    for (int64_t d : dims) key += std::to_string(d) + ",";
    key += ":" + raw;
    auto it = cache_.find(key);
    if (it != cache_.end()) return it->second;
    std::string name = Name(prefix);
    onnx::TensorProto t;
    for (int64_t d : dims) t.add_dims(d);
    t.set_data_type(data_type);
    t.set_name(name);
    t.set_raw_data(std::move(raw));
    inits.push_back(std::move(t));
    cache_.emplace(std::move(key), name);
    return name;
  }

  std::string ConstF(const std::vector<float>& v,
                     const std::vector<int64_t>& dims,
                     const std::string& prefix) {
    return Const(onnx::TensorProto::FLOAT, dims, EncodeLE(v), prefix);
  }
  std::string ScalarF(double v, const std::string& prefix) {
    return ConstF({static_cast<float>(v)}, {}, prefix);
  }
  std::string ConstI(const std::vector<int64_t>& v, const std::string& prefix) {
    return Const(onnx::TensorProto::INT64, {static_cast<int64_t>(v.size())},
                 EncodeLE(v), prefix);
  }
  std::string ShapeConst(const std::vector<int64_t>& dims) {
    return ConstI(dims, "shape");
  }

 private:
  int64_t counter_ = 0;
  std::unordered_map<std::string, std::string> cache_;
};

// Declares checkpoint weights into a Builder (the `declare` closures of the
// Python builders).
class WeightTable {
 public:
  WeightTable(const onnx::ModelProto& weights, Builder* b,
              std::vector<std::string>* declared)
      : b_(b), declared_(declared) {
    for (const auto& t : weights.graph().initializer()) {
      by_name_.emplace(t.name(), &t);
    }
  }

  bool Has(const std::string& name) const { return by_name_.count(name) > 0; }

  // Copies weight `name` into the graph and returns the value to use: the
  // weight itself if FLOAT, else a Cast to FLOAT. `missing_msg` is the error
  // when the weight is absent.
  std::string Declare(const std::string& name, const std::string& missing_msg) {
    auto it = by_name_.find(name);
    if (it == by_name_.end()) throw UnsupportedArchitectureError(missing_msg);
    const onnx::TensorProto& t = *it->second;
    if (t.data_type() == onnx::TensorProto::UNDEFINED) {
      throw UnsupportedArchitectureError(
          "tensor " + PyStrRepr(name) + " has safetensors dtype " +
          PyStrRepr(t.doc_string()) +
          ", which this reconstructor cannot decode (supported: "
          "F64/F32/F16/BF16/I64/I32/I16/I8/U8/BOOL)");
    }
    b_->inits.push_back(t);
    if (declared_ != nullptr) declared_->push_back(name);
    if (t.data_type() == onnx::TensorProto::FLOAT) return name;
    return b_->Op("Cast", {name}, name + ".f32",
                  {AttrInt("to", onnx::TensorProto::FLOAT)});
  }

 private:
  Builder* b_;
  std::vector<std::string>* declared_;
  std::unordered_map<std::string, const onnx::TensorProto*> by_name_;
};

// ---------------------------------------------------------------------------
// Shared op helpers (gguf_reconstruct.py / qwen3_5_reconstruct.py).

std::string Unsqueeze(Builder& b, const std::string& x,
                      const std::vector<int64_t>& axes,
                      const std::string& prefix) {
  std::string axes_c = b.ConstI(axes, "unsqueeze_axes");
  return b.Op("Unsqueeze", {x, axes_c}, prefix);
}

std::string Squeeze(Builder& b, const std::string& x,
                    const std::vector<int64_t>& axes,
                    const std::string& prefix) {
  std::string axes_c = b.ConstI(axes, "squeeze_axes");
  return b.Op("Squeeze", {x, axes_c}, prefix);
}

std::string Linear(Builder& b, const std::string& x, const std::string& weight,
                   const std::string* bias, const std::string& prefix) {
  std::string wt =
      b.Op("Transpose", {weight}, prefix + ".wt", {AttrInts("perm", {1, 0})});
  std::string out = b.Op("MatMul", {x, wt}, prefix + ".matmul");
  if (bias != nullptr) out = b.Op("Add", {out, *bias}, prefix + ".bias");
  return out;
}

std::string RmsNorm(Builder& b, const std::string& x, const std::string& weight,
                    double eps, const std::string& prefix) {
  std::string eps_c = b.ScalarF(eps, "eps");
  std::string x2 = b.Op("Mul", {x, x}, prefix + ".sq");
  std::string mean = b.Op("ReduceMean", {x2}, prefix + ".mean",
                          {AttrInts("axes", {-1}), AttrInt("keepdims", 1)});
  std::string var_eps = b.Op("Add", {mean, eps_c}, prefix + ".var_eps");
  std::string rms = b.Op("Sqrt", {var_eps}, prefix + ".rms");
  std::string normed = b.Op("Div", {x, rms}, prefix + ".normed");
  return b.Op("Mul", {normed, weight}, prefix + ".scaled");
}

std::string SliceAxis(Builder& b, const std::string& x, int64_t axis,
                      int64_t start, int64_t end, const std::string& prefix) {
  std::string starts = b.ConstI({start}, "slice_start");
  std::string ends = b.ConstI({end}, "slice_end");
  std::string axes = b.ConstI({axis}, "slice_axis");
  return b.Op("Slice", {x, starts, ends, axes}, prefix);
}

std::string SliceLastDim(Builder& b, const std::string& x, int64_t start,
                         int64_t end, const std::string& prefix) {
  return SliceAxis(b, x, -1, start, end, prefix);
}

std::string RotateHalf(Builder& b, const std::string& x, int64_t head_dim,
                       const std::string& prefix) {
  int64_t half = FloorDiv(head_dim, 2, "head_dim");
  std::string x1 = SliceLastDim(b, x, 0, half, prefix + ".x1");
  std::string x2 = SliceLastDim(b, x, half, head_dim, prefix + ".x2");
  std::string neg_x2 = b.Op("Neg", {x2}, prefix + ".negx2");
  return b.Op("Concat", {neg_x2, x1}, prefix, {AttrInt("axis", -1)});
}

std::string ApplyRope(Builder& b, const std::string& x, const std::string& cos,
                      const std::string& sin, int64_t head_dim,
                      const std::string& prefix) {
  std::string rotated = RotateHalf(b, x, head_dim, prefix + ".rot");
  std::string a = b.Op("Mul", {x, cos}, prefix + ".a");
  std::string c = b.Op("Mul", {rotated, sin}, prefix + ".c");
  return b.Op("Add", {a, c}, prefix);
}

std::string Reshape(Builder& b, const std::string& x,
                    const std::vector<int64_t>& dims,
                    const std::string& prefix) {
  std::string shape = b.ShapeConst(dims);
  return b.Op("Reshape", {x, shape}, prefix);
}

std::string Transpose(Builder& b, const std::string& x,
                      const std::vector<int64_t>& perm,
                      const std::string& prefix) {
  return b.Op("Transpose", {x}, prefix, {AttrInts("perm", perm)});
}

// 1.0 / (base ** (arange(0, dim, 2, float64) / dim)), as float32.
std::vector<float> InvFreq(double base, int64_t dim) {
  std::vector<float> out;
  for (int64_t i = 0; i < dim; i += 2) {
    double e = static_cast<double>(i) / static_cast<double>(dim);
    out.push_back(static_cast<float>(1.0 / std::pow(base, e)));
  }
  return out;
}

// np.triu(np.full((s, s), -1e9, float32), k=1).
std::vector<float> CausalMask(int64_t seq_len) {
  std::vector<float> m(static_cast<size_t>(seq_len * seq_len), 0.0f);
  for (int64_t i = 0; i < seq_len; ++i) {
    for (int64_t j = i + 1; j < seq_len; ++j) {
      m[static_cast<size_t>(i * seq_len + j)] = static_cast<float>(-1e9);
    }
  }
  return m;
}

onnx::ModelProto MakeModel(Builder& b, const std::string& graph_name,
                           std::vector<onnx::ValueInfoProto> inputs,
                           onnx::ValueInfoProto output) {
  onnx::ModelProto model;
  model.set_ir_version(kIrVersion);
  auto* g = model.mutable_graph();
  for (auto& n : b.nodes) *g->add_node() = std::move(n);
  g->set_name(graph_name);
  for (auto& t : b.inits) *g->add_initializer() = std::move(t);
  for (auto& i : inputs) *g->add_input() = std::move(i);
  *g->add_output() = std::move(output);
  auto* op = model.add_opset_import();
  op->set_domain("");
  op->set_version(kOpset);
  return model;
}

json::Value ParseConfig(const std::string& text) {
  json::Value v = json::Parse(text);
  if (!v.is_object()) {
    throw std::invalid_argument("config must be a JSON object");
  }
  return v;
}

}  // namespace

// ---------------------------------------------------------------------------
// hf_reconstruct._reconstruct_llama_family_hf

onnx::ModelProto ReconstructHfLlamaFamily(const std::string& config_json,
                                          const onnx::ModelProto& weights,
                                          int64_t batch_size, int64_t seq_len,
                                          std::vector<std::string>* declared) {
  const json::Value config = ParseConfig(config_json);
  const json::Value& model_type_v = Req(config, "model_type");
  {
    static const char* kSupported[] = {"llama", "mistral", "qwen2", "qwen3"};
    bool ok = false;
    if (model_type_v.is_string()) {
      for (const char* s : kSupported) ok = ok || model_type_v.AsString() == s;
    }
    if (!ok) {
      throw UnsupportedArchitectureError(
          "model_type=" + PyRepr(model_type_v) +
          " has no graph template here -- supported: ['llama', 'mistral', "
          "'qwen2', 'qwen3']");
    }
  }
  const std::string model_type = model_type_v.AsString();

  const int64_t n_embd = GetInt(config, "hidden_size");
  const int64_t n_layer = GetInt(config, "num_hidden_layers");
  const int64_t n_head = GetInt(config, "num_attention_heads");
  const int64_t n_head_kv = GetInt(config, "num_key_value_heads", n_head);
  const double eps = GetFloat(config, "rms_norm_eps", 1e-5);
  const double freq_base = GetFloat(config, "rope_theta", 10000.0);
  const bool attention_bias = GetBool(config, "attention_bias", false);
  const int64_t vocab_size = GetInt(config, "vocab_size");
  const bool tie_word_embeddings =
      GetBool(config, "tie_word_embeddings", false);

  for (const char* key : {"num_local_experts", "num_experts"}) {
    const json::Value* v = Find(config, key);
    if (v != nullptr && Truthy(*v)) {
      throw UnsupportedArchitectureError(
          std::string("config has ") + key + "=" + PyRepr(*v) +
          " -- MoE HF checkpoints are not supported (see this module's "
          "docstring for why)");
    }
  }

  const json::Value* head_dim_v = Find(config, "head_dim");
  if (PyMod(n_embd, n_head, "hidden_size % num_attention_heads") != 0 &&
      head_dim_v == nullptr) {
    throw UnsupportedArchitectureError(
        "hidden_size=" + std::to_string(n_embd) +
        " is not divisible by num_attention_heads=" + std::to_string(n_head) +
        ", and config has no explicit head_dim to fall back to");
  }
  const int64_t head_dim =
      (head_dim_v != nullptr && Truthy(*head_dim_v))
          ? PyInt(*head_dim_v, "head_dim")
          : FloorDiv(n_embd, n_head, "hidden_size // num_attention_heads");
  if (PyMod(n_head, n_head_kv, "num_attention_heads % num_key_value_heads") !=
      0) {
    throw UnsupportedArchitectureError(
        "num_attention_heads=" + std::to_string(n_head) +
        " is not a multiple of num_key_value_heads=" +
        std::to_string(n_head_kv) +
        " (grouped-query attention requires an integer head-repeat factor)");
  }
  const int64_t n_rep =
      FloorDiv(n_head, n_head_kv, "num_attention_heads // num_key_value_heads");
  const bool use_qk_norm = model_type == "qwen3";

  Builder b;
  WeightTable w(weights, &b, declared);
  auto declare = [&](const std::string& name) {
    return w.Declare(name, "checkpoint is missing required tensor " +
                               PyStrRepr(name) +
                               " for model_type=" + PyStrRepr(model_type));
  };

  const std::string token_embd = declare("model.embed_tokens.weight");
  const std::string input_ids = "input_ids";
  const std::string position_ids = "position_ids";
  std::vector<onnx::ValueInfoProto> graph_inputs = {
      ValueInfo(input_ids, onnx::TensorProto::INT64, {batch_size, seq_len}),
      ValueInfo(position_ids, onnx::TensorProto::INT64, {batch_size, seq_len}),
  };

  std::string x =
      b.Op("Gather", {token_embd, input_ids}, "embed", {AttrInt("axis", 0)});

  std::vector<float> inv_freq = InvFreq(freq_base, head_dim);
  const std::string inv_freq_c = b.ConstF(
      inv_freq, {1, 1, static_cast<int64_t>(inv_freq.size())}, "inv_freq");
  const std::string pos_f = b.Op("Cast", {position_ids}, "pos_f",
                                 {AttrInt("to", onnx::TensorProto::FLOAT)});
  const std::string pos_unsq = Unsqueeze(b, pos_f, {-1}, "pos_unsq");
  const std::string freqs = b.Op("Mul", {pos_unsq, inv_freq_c}, "freqs");
  const std::string emb =
      b.Op("Concat", {freqs, freqs}, "rope_emb", {AttrInt("axis", -1)});
  const std::string cos = b.Op("Cos", {emb}, "rope_cos");
  const std::string sin = b.Op("Sin", {emb}, "rope_sin");
  const std::string cos_b = Unsqueeze(b, cos, {1}, "rope_cos_b");
  const std::string sin_b = Unsqueeze(b, sin, {1}, "rope_sin_b");

  const std::string mask_c =
      b.ConstF(CausalMask(seq_len), {seq_len, seq_len}, "causal_mask");
  const std::string inv_sqrt_d =
      b.ScalarF(1.0 / std::sqrt(static_cast<double>(head_dim)), "inv_sqrt_d");

  auto opt_bias = [&](const std::string& name, std::string* storage) {
    if (!attention_bias || !w.Has(name))
      return static_cast<std::string*>(nullptr);
    *storage = declare(name);
    return storage;
  };

  for (int64_t i = 0; i < n_layer; ++i) {
    const std::string p = "model.layers." + std::to_string(i);
    std::string resid = x;
    std::string wn = declare(p + ".input_layernorm.weight");
    std::string h = RmsNorm(b, x, wn, eps, p + ".attn_norm");

    std::string bias_s;
    std::string wq = declare(p + ".self_attn.q_proj.weight");
    std::string* bq = opt_bias(p + ".self_attn.q_proj.bias", &bias_s);
    std::string q = Linear(b, h, wq, bq, p + ".q_proj");
    std::string wk = declare(p + ".self_attn.k_proj.weight");
    std::string* bk = opt_bias(p + ".self_attn.k_proj.bias", &bias_s);
    std::string k = Linear(b, h, wk, bk, p + ".k_proj");
    std::string wv = declare(p + ".self_attn.v_proj.weight");
    std::string* bv = opt_bias(p + ".self_attn.v_proj.bias", &bias_s);
    std::string v = Linear(b, h, wv, bv, p + ".v_proj");

    q = Reshape(b, q, {batch_size, seq_len, n_head, head_dim}, p + ".q_r");
    k = Reshape(b, k, {batch_size, seq_len, n_head_kv, head_dim}, p + ".k_r");
    v = Reshape(b, v, {batch_size, seq_len, n_head_kv, head_dim}, p + ".v_r");

    if (use_qk_norm) {
      std::string qn = declare(p + ".self_attn.q_norm.weight");
      q = RmsNorm(b, q, qn, eps, p + ".q_norm");
      std::string kn = declare(p + ".self_attn.k_norm.weight");
      k = RmsNorm(b, k, kn, eps, p + ".k_norm");
    }

    q = Transpose(b, q, {0, 2, 1, 3}, p + ".q_t");
    k = Transpose(b, k, {0, 2, 1, 3}, p + ".k_t");
    v = Transpose(b, v, {0, 2, 1, 3}, p + ".v_t");

    q = ApplyRope(b, q, cos_b, sin_b, head_dim, p + ".q_rope");
    k = ApplyRope(b, k, cos_b, sin_b, head_dim, p + ".k_rope");

    std::string q5 = Reshape(
        b, q, {batch_size, n_head_kv, n_rep, seq_len, head_dim}, p + ".q5");
    std::string k5 = Unsqueeze(b, k, {2}, p + ".k5");
    std::string v5 = Unsqueeze(b, v, {2}, p + ".v5");

    std::string k5t = Transpose(b, k5, {0, 1, 2, 4, 3}, p + ".k5t");
    std::string scores = b.Op("MatMul", {q5, k5t}, p + ".scores");
    scores = b.Op("Mul", {scores, inv_sqrt_d}, p + ".scores_scaled");
    scores = b.Op("Add", {scores, mask_c}, p + ".scores_masked");
    std::string attn =
        b.Op("Softmax", {scores}, p + ".softmax", {AttrInt("axis", -1)});
    std::string out5 = b.Op("MatMul", {attn, v5}, p + ".attn_out5");

    std::string out =
        Reshape(b, out5, {batch_size, n_head, seq_len, head_dim}, p + ".out_r");
    out = Transpose(b, out, {0, 2, 1, 3}, p + ".out_t");
    out = Reshape(b, out, {batch_size, seq_len, n_head * head_dim},
                  p + ".out_flat");
    std::string wo = declare(p + ".self_attn.o_proj.weight");
    std::string* bo = opt_bias(p + ".self_attn.o_proj.bias", &bias_s);
    out = Linear(b, out, wo, bo, p + ".o_proj");
    x = b.Op("Add", {resid, out}, p + ".attn_resid");

    resid = x;
    std::string wfn = declare(p + ".post_attention_layernorm.weight");
    h = RmsNorm(b, x, wfn, eps, p + ".ffn_norm");
    std::string wg = declare(p + ".mlp.gate_proj.weight");
    std::string gate = Linear(b, h, wg, nullptr, p + ".gate_proj");
    std::string wu = declare(p + ".mlp.up_proj.weight");
    std::string up = Linear(b, h, wu, nullptr, p + ".up_proj");
    std::string silu = b.Op("Sigmoid", {gate}, p + ".silu_sig");
    silu = b.Op("Mul", {gate, silu}, p + ".silu");
    std::string act = b.Op("Mul", {silu, up}, p + ".act");
    std::string wd = declare(p + ".mlp.down_proj.weight");
    std::string ffn_out = Linear(b, act, wd, nullptr, p + ".down_proj");
    x = b.Op("Add", {resid, ffn_out}, p + ".ffn_resid");
  }

  std::string wnorm = declare("model.norm.weight");
  x = RmsNorm(b, x, wnorm, eps, "output_norm");

  std::string lm_head;
  if (!tie_word_embeddings && w.Has("lm_head.weight")) {
    lm_head = declare("lm_head.weight");
  } else {
    lm_head = token_embd;
  }
  std::string logits = Linear(b, x, lm_head, nullptr, "lm_head");

  return MakeModel(b, "hf_" + model_type, std::move(graph_inputs),
                   ValueInfo(logits, onnx::TensorProto::FLOAT,
                             {batch_size, seq_len, vocab_size}));
}

// ---------------------------------------------------------------------------
// qwen3_5_reconstruct.py helpers

namespace {

std::string RmsNormZeroCentered(Builder& b, const std::string& x,
                                const std::string& weight, double eps,
                                const std::string& prefix) {
  std::string eps_c = b.ScalarF(eps, "eps");
  std::string one_c = b.ScalarF(1.0, "one");
  std::string x2 = b.Op("Mul", {x, x}, prefix + ".sq");
  std::string mean = b.Op("ReduceMean", {x2}, prefix + ".mean",
                          {AttrInts("axes", {-1}), AttrInt("keepdims", 1)});
  std::string var_eps = b.Op("Add", {mean, eps_c}, prefix + ".var_eps");
  std::string rms = b.Op("Sqrt", {var_eps}, prefix + ".rms");
  std::string normed = b.Op("Div", {x, rms}, prefix + ".normed");
  std::string weight_p1 = b.Op("Add", {weight, one_c}, prefix + ".weight_p1");
  return b.Op("Mul", {normed, weight_p1}, prefix + ".scaled");
}

std::string RmsNormGated(Builder& b, const std::string& x,
                         const std::string& gate, const std::string& weight,
                         double eps, const std::string& prefix) {
  std::string eps_c = b.ScalarF(eps, "eps");
  std::string x2 = b.Op("Mul", {x, x}, prefix + ".sq");
  std::string mean = b.Op("ReduceMean", {x2}, prefix + ".mean",
                          {AttrInts("axes", {-1}), AttrInt("keepdims", 1)});
  std::string var_eps = b.Op("Add", {mean, eps_c}, prefix + ".var_eps");
  std::string rms = b.Op("Sqrt", {var_eps}, prefix + ".rms");
  std::string normed = b.Op("Div", {x, rms}, prefix + ".normed");
  normed = b.Op("Mul", {normed, weight}, prefix + ".scaled");
  std::string gate_sig = b.Op("Sigmoid", {gate}, prefix + ".gate_sig");
  std::string silu_gate = b.Op("Mul", {gate, gate_sig}, prefix + ".silu_gate");
  return b.Op("Mul", {normed, silu_gate}, prefix);
}

std::string ReduceSum(Builder& b, const std::string& x,
                      const std::vector<int64_t>& axes, int64_t keepdims,
                      const std::string& prefix) {
  std::string axes_c = b.ConstI(axes, "reduce_axes");
  return b.Op("ReduceSum", {x, axes_c}, prefix,
              {AttrInt("keepdims", keepdims)});
}

std::string L2NormLastDim(Builder& b, const std::string& x, double eps,
                          const std::string& prefix) {
  std::string eps_c = b.ScalarF(eps, "l2eps");
  std::string x2 = b.Op("Mul", {x, x}, prefix + ".sq");
  std::string ss = ReduceSum(b, x2, {-1}, 1, prefix + ".ss");
  std::string ss_eps = b.Op("Add", {ss, eps_c}, prefix + ".ss_eps");
  std::string inv_norm = b.Op("Sqrt", {ss_eps}, prefix + ".norm");
  return b.Op("Div", {x, inv_norm}, prefix);
}

std::string Silu(Builder& b, const std::string& x, const std::string& prefix) {
  std::string sig = b.Op("Sigmoid", {x}, prefix + ".sig");
  return b.Op("Mul", {x, sig}, prefix);
}

std::string GeluTanh(Builder& b, const std::string& x,
                     const std::string& prefix) {
  std::string c0 = b.ScalarF(0.5, "gelu_half");
  std::string c1 = b.ScalarF(1.0, "gelu_one");
  std::string csqrt =
      b.ScalarF(std::sqrt(2.0 / 3.14159265358979323846), "gelu_sqrt2opi");
  std::string ccube = b.ScalarF(0.044715, "gelu_cube_c");
  std::string x2 = b.Op("Mul", {x, x}, prefix + ".x2");
  std::string x3 = b.Op("Mul", {x, x2}, prefix + ".x3");
  std::string x3c = b.Op("Mul", {x3, ccube}, prefix + ".x3c");
  std::string inner = b.Op("Add", {x, x3c}, prefix + ".inner");
  inner = b.Op("Mul", {inner, csqrt}, prefix + ".inner_scaled");
  std::string t = b.Op("Tanh", {inner}, prefix + ".tanh");
  std::string t1 = b.Op("Add", {t, c1}, prefix + ".tanh_p1");
  std::string half_x = b.Op("Mul", {x, c0}, prefix + ".half_x");
  return b.Op("Mul", {half_x, t1}, prefix);
}

std::string GeluErf(Builder& b, const std::string& x,
                    const std::string& prefix) {
  std::string c0 = b.ScalarF(0.5, "gelu_half");
  std::string c1 = b.ScalarF(1.0, "gelu_one");
  std::string inv_sqrt2 = b.ScalarF(1.0 / std::sqrt(2.0), "inv_sqrt2");
  std::string scaled = b.Op("Mul", {x, inv_sqrt2}, prefix + ".scaled");
  std::string erf = b.Op("Erf", {scaled}, prefix + ".erf");
  std::string half_x = b.Op("Mul", {x, c0}, prefix + ".half_x");
  std::string erf_p1 = b.Op("Add", {erf, c1}, prefix + ".erf_p1");
  return b.Op("Mul", {half_x, erf_p1}, prefix);
}

std::string RepeatInterleaveHeads(Builder& b, const std::string& x,
                                  const std::vector<int64_t>& dims,
                                  int64_t n_rep, const std::string& prefix) {
  const size_t lead = dims.size() - 2;
  const int64_t n_heads = dims[lead];
  const int64_t head_dim = dims[lead + 1];
  std::string y =
      Unsqueeze(b, x, {static_cast<int64_t>(lead) + 1}, prefix + ".unsq");
  std::vector<int64_t> reps(lead + 3, 1);
  reps[lead + 1] = n_rep;
  std::string reps_c = b.ConstI(reps, "tile_reps");
  y = b.Op("Tile", {y, reps_c}, prefix + ".tile");
  std::vector<int64_t> out_dims(dims.begin(), dims.begin() + lead);
  out_dims.push_back(n_heads * n_rep);
  out_dims.push_back(head_dim);
  std::string out_shape = b.ShapeConst(out_dims);
  return b.Op("Reshape", {y, out_shape}, prefix);
}

std::string ApplyPartialRope(Builder& b, const std::string& x,
                             const std::string& cos, const std::string& sin,
                             int64_t rotary_dim, int64_t head_dim,
                             const std::string& prefix) {
  if (rotary_dim == head_dim) {
    std::string rotated = RotateHalf(b, x, head_dim, prefix + ".rot");
    std::string a = b.Op("Mul", {x, cos}, prefix + ".a");
    std::string c = b.Op("Mul", {rotated, sin}, prefix + ".c");
    return b.Op("Add", {a, c}, prefix);
  }
  std::string x_rot = SliceLastDim(b, x, 0, rotary_dim, prefix + ".xrot");
  std::string x_pass =
      SliceLastDim(b, x, rotary_dim, head_dim, prefix + ".xpass");
  std::string rotated = RotateHalf(b, x_rot, rotary_dim, prefix + ".rot");
  std::string a = b.Op("Mul", {x_rot, cos}, prefix + ".a");
  std::string c = b.Op("Mul", {rotated, sin}, prefix + ".c");
  std::string x_embed = b.Op("Add", {a, c}, prefix + ".embed");
  return b.Op("Concat", {x_embed, x_pass}, prefix, {AttrInt("axis", -1)});
}

std::pair<std::string, std::string> TextMropeCosSin(
    Builder& b, const std::string& position_ids, int64_t rotary_dim,
    double rope_theta, const std::vector<int64_t>& mrope_section,
    const std::string& prefix) {
  const int64_t n_freq = FloorDiv(rotary_dim, 2, "rotary_dim");
  std::vector<float> inv_freq = InvFreq(rope_theta, rotary_dim);
  std::string inv_freq_c =
      b.ConstF(inv_freq, {1, 1, static_cast<int64_t>(inv_freq.size())},
               prefix + ".inv_freq");
  // _mrope_selection_masks
  if (mrope_section.size() < 3) {
    throw std::invalid_argument("mrope_section must have 3 entries");
  }
  const size_t nf = static_cast<size_t>(std::max<int64_t>(n_freq, 0));
  std::vector<float> sel_h(nf, 0.0f), sel_w(nf, 0.0f), sel_t(nf);
  const int64_t h_len = std::min(mrope_section[1] * 3, n_freq);
  for (int64_t i = 1; i < h_len; i += 3) sel_h[static_cast<size_t>(i)] = 1.0f;
  const int64_t w_len = std::min(mrope_section[2] * 3, n_freq);
  for (int64_t i = 2; i < w_len; i += 3) sel_w[static_cast<size_t>(i)] = 1.0f;
  for (size_t i = 0; i < nf; ++i) sel_t[i] = 1.0f - sel_h[i] - sel_w[i];
  const std::vector<int64_t> sel_dims = {1, 1, static_cast<int64_t>(nf)};
  std::string sel_t_c = b.ConstF(sel_t, sel_dims, prefix + ".sel_t");
  std::string sel_h_c = b.ConstF(sel_h, sel_dims, prefix + ".sel_h");
  std::string sel_w_c = b.ConstF(sel_w, sel_dims, prefix + ".sel_w");

  std::vector<std::string> axis_freqs;
  for (int64_t axis = 0; axis < 3; ++axis) {
    const std::string pa = prefix + ".pos" + std::to_string(axis);
    std::string pos = SliceAxis(b, position_ids, 0, axis, axis + 1, pa);
    pos = Squeeze(b, pos, {0}, pa + ".sq");
    std::string pos_f = b.Op("Cast", {pos}, pa + ".f",
                             {AttrInt("to", onnx::TensorProto::FLOAT)});
    pos_f = Unsqueeze(b, pos_f, {-1}, pa + ".unsq");
    axis_freqs.push_back(b.Op("Mul", {pos_f, inv_freq_c},
                              prefix + ".freq" + std::to_string(axis)));
  }
  std::string freqs = b.Op("Mul", {axis_freqs[0], sel_t_c}, prefix + ".ft");
  std::string fh = b.Op("Mul", {axis_freqs[1], sel_h_c}, prefix + ".fh");
  freqs = b.Op("Add", {freqs, fh}, prefix + ".fth");
  std::string fw = b.Op("Mul", {axis_freqs[2], sel_w_c}, prefix + ".fw");
  freqs = b.Op("Add", {freqs, fw}, prefix + ".fthw");
  std::string emb =
      b.Op("Concat", {freqs, freqs}, prefix + ".emb", {AttrInt("axis", -1)});
  std::string cos = b.Op("Cos", {emb}, prefix + ".cos");
  std::string sin = b.Op("Sin", {emb}, prefix + ".sin");
  return {cos, sin};
}

using DeclareFn = std::function<std::string(const std::string&)>;

std::string GatedDeltaNetLayer(Builder& b, const std::string& h,
                               const DeclareFn& declare, const std::string& p,
                               int64_t batch_size, int64_t seq_len,
                               int64_t num_k_heads, int64_t num_v_heads,
                               int64_t head_k_dim, int64_t head_v_dim,
                               int64_t conv_kernel_dim, double eps) {
  const int64_t key_dim = head_k_dim * num_k_heads;
  const int64_t value_dim = head_v_dim * num_v_heads;
  const int64_t conv_dim = key_dim * 2 + value_dim;

  std::string w_qkv = declare(p + ".in_proj_qkv.weight");
  std::string mixed_qkv = Linear(b, h, w_qkv, nullptr, p + ".in_proj_qkv");
  std::string w_z = declare(p + ".in_proj_z.weight");
  std::string z = Linear(b, h, w_z, nullptr, p + ".in_proj_z");
  std::string w_b = declare(p + ".in_proj_b.weight");
  std::string beta_pre = Linear(b, h, w_b, nullptr, p + ".in_proj_b");
  std::string w_a = declare(p + ".in_proj_a.weight");
  std::string a_pre = Linear(b, h, w_a, nullptr, p + ".in_proj_a");

  std::string mixed_qkv_t = Transpose(b, mixed_qkv, {0, 2, 1}, p + ".qkv_t");
  std::string conv_w = declare(p + ".conv1d.weight");
  std::string conv_out = b.Op(
      "Conv", {mixed_qkv_t, conv_w}, p + ".conv",
      {AttrInts("kernel_shape", {conv_kernel_dim}), AttrInt("group", conv_dim),
       AttrInts("pads", {conv_kernel_dim - 1, 0})});
  conv_out = Silu(b, conv_out, p + ".conv_silu");
  mixed_qkv = Transpose(b, conv_out, {0, 2, 1}, p + ".qkv_back");

  std::string query = SliceLastDim(b, mixed_qkv, 0, key_dim, p + ".q_split");
  std::string key =
      SliceLastDim(b, mixed_qkv, key_dim, 2 * key_dim, p + ".k_split");
  std::string value = SliceLastDim(b, mixed_qkv, 2 * key_dim,
                                   2 * key_dim + value_dim, p + ".v_split");

  query = Reshape(b, query, {batch_size, seq_len, num_k_heads, head_k_dim},
                  p + ".q_r");
  key = Reshape(b, key, {batch_size, seq_len, num_k_heads, head_k_dim},
                p + ".k_r");
  value = Reshape(b, value, {batch_size, seq_len, num_v_heads, head_v_dim},
                  p + ".v_r");
  z = Reshape(b, z, {batch_size, seq_len, num_v_heads, head_v_dim}, p + ".z_r");

  std::string beta = b.Op("Sigmoid", {beta_pre}, p + ".beta");
  std::string a_log = declare(p + ".A_log");
  std::string dt_bias = declare(p + ".dt_bias");
  std::string a_log_exp = b.Op("Exp", {a_log}, p + ".a_log_exp");
  std::string neg_exp_a_log = b.Op("Neg", {a_log_exp}, p + ".neg_exp_a_log");
  std::string softplus_in = b.Op("Add", {a_pre, dt_bias}, p + ".softplus_in");
  std::string softplus = b.Op("Softplus", {softplus_in}, p + ".softplus");
  std::string g = b.Op("Mul", {neg_exp_a_log, softplus}, p + ".g");

  const int64_t n_rep =
      FloorDiv(num_v_heads, num_k_heads,
               "linear_num_value_heads // linear_num_key_heads");
  if (n_rep > 1) {
    query = RepeatInterleaveHeads(
        b, query, {batch_size, seq_len, num_k_heads, head_k_dim}, n_rep,
        p + ".q_rep");
    key = RepeatInterleaveHeads(b, key,
                                {batch_size, seq_len, num_k_heads, head_k_dim},
                                n_rep, p + ".k_rep");
  }

  query = L2NormLastDim(b, query, 1e-6, p + ".q_l2");
  key = L2NormLastDim(b, key, 1e-6, p + ".k_l2");
  std::string inv_sqrt_hk = b.ScalarF(
      1.0 / std::sqrt(static_cast<double>(head_k_dim)), "inv_sqrt_hk");
  query = b.Op("Mul", {query, inv_sqrt_hk}, p + ".q_scaled");

  const std::vector<int64_t> state_shape = {batch_size, num_v_heads, head_k_dim,
                                            head_v_dim};
  int64_t state_n = 1;
  for (int64_t d : state_shape) state_n *= d;
  std::string state =
      b.ConstF(std::vector<float>(
                   static_cast<size_t>(std::max<int64_t>(state_n, 0)), 0.0f),
               state_shape, p + ".state0");
  std::vector<std::string> outputs;
  for (int64_t t = 0; t < seq_len; ++t) {
    const std::string ts = std::to_string(t);
    auto step = [&](const std::string& src, const std::string& name) {
      std::string s = SliceAxis(b, src, 1, t, t + 1, p + "." + name + ts);
      return Squeeze(b, s, {1}, p + "." + name + ts + ".sq");
    };
    std::string q_t = step(query, "q");
    std::string k_t = step(key, "k");
    std::string v_t = step(value, "v");
    std::string g_t = step(g, "g");
    std::string beta_t = step(beta, "beta");

    std::string decay = b.Op("Exp", {g_t}, p + ".decay" + ts);
    std::string decay_t =
        Unsqueeze(b, decay, {2, 3}, p + ".decay" + ts + ".unsq");
    state = b.Op("Mul", {state, decay_t}, p + ".state" + ts + ".decay");

    std::string k_col = Unsqueeze(b, k_t, {-1}, p + ".k" + ts + ".col");
    std::string kvmul = b.Op("Mul", {state, k_col}, p + ".kvmem" + ts + ".mul");
    std::string kv_mem = ReduceSum(b, kvmul, {-2}, 0, p + ".kvmem" + ts);
    std::string diff = b.Op("Sub", {v_t, kv_mem}, p + ".delta" + ts + ".diff");
    std::string beta_unsq =
        Unsqueeze(b, beta_t, {-1}, p + ".beta" + ts + ".unsq");
    std::string delta = b.Op("Mul", {diff, beta_unsq}, p + ".delta" + ts);
    std::string delta_row =
        Unsqueeze(b, delta, {-2}, p + ".delta" + ts + ".rowunsq");
    std::string update = b.Op("Mul", {k_col, delta_row}, p + ".update" + ts);
    state = b.Op("Add", {state, update}, p + ".state" + ts + ".upd");

    std::string q_col = Unsqueeze(b, q_t, {-1}, p + ".q" + ts + ".col");
    std::string omul = b.Op("Mul", {state, q_col}, p + ".out" + ts + ".mul");
    std::string out_t = ReduceSum(b, omul, {-2}, 0, p + ".out" + ts);
    outputs.push_back(Unsqueeze(b, out_t, {1}, p + ".out" + ts + ".seq"));
  }
  if (outputs.empty()) {
    throw std::invalid_argument("seq_len must be at least 1");
  }
  std::string core_attn_out =
      seq_len > 1
          ? b.Op("Concat", outputs, p + ".core_attn_out", {AttrInt("axis", 1)})
          : outputs[0];
  core_attn_out = Reshape(b, core_attn_out, {-1, head_v_dim}, p + ".core_flat");
  std::string z_flat = Reshape(b, z, {-1, head_v_dim}, p + ".z_flat");
  std::string norm_w = declare(p + ".norm.weight");
  std::string normed =
      RmsNormGated(b, core_attn_out, z_flat, norm_w, eps, p + ".gated_norm");
  normed =
      Reshape(b, normed, {batch_size, seq_len, value_dim}, p + ".gated_norm_r");
  std::string w_out = declare(p + ".out_proj.weight");
  return Linear(b, normed, w_out, nullptr, p + ".out_proj");
}

std::string FullAttentionLayer(Builder& b, const std::string& h,
                               const DeclareFn& declare, const std::string& p,
                               int64_t batch_size, int64_t seq_len,
                               int64_t n_head, int64_t n_head_kv,
                               int64_t head_dim, int64_t rotary_dim, double eps,
                               const std::string& cos, const std::string& sin,
                               const std::string& causal_mask) {
  const int64_t n_rep =
      FloorDiv(n_head, n_head_kv, "num_attention_heads // num_key_value_heads");

  std::string wq = declare(p + ".q_proj.weight");
  std::string q_gate = Linear(b, h, wq, nullptr, p + ".q_proj");
  q_gate = Reshape(b, q_gate, {batch_size, seq_len, n_head, 2 * head_dim},
                   p + ".q_gate_r");
  std::string q = SliceLastDim(b, q_gate, 0, head_dim, p + ".q_only");
  std::string gate =
      SliceLastDim(b, q_gate, head_dim, 2 * head_dim, p + ".gate_only");
  gate = Reshape(b, gate, {batch_size, seq_len, n_head * head_dim},
                 p + ".gate_flat");

  std::string wk = declare(p + ".k_proj.weight");
  std::string k = Linear(b, h, wk, nullptr, p + ".k_proj");
  std::string wv = declare(p + ".v_proj.weight");
  std::string v = Linear(b, h, wv, nullptr, p + ".v_proj");
  k = Reshape(b, k, {batch_size, seq_len, n_head_kv, head_dim}, p + ".k_r");
  v = Reshape(b, v, {batch_size, seq_len, n_head_kv, head_dim}, p + ".v_r");

  std::string qn = declare(p + ".q_norm.weight");
  q = RmsNormZeroCentered(b, q, qn, eps, p + ".q_norm");
  std::string kn = declare(p + ".k_norm.weight");
  k = RmsNormZeroCentered(b, k, kn, eps, p + ".k_norm");

  q = Transpose(b, q, {0, 2, 1, 3}, p + ".q_t");
  k = Transpose(b, k, {0, 2, 1, 3}, p + ".k_t");
  v = Transpose(b, v, {0, 2, 1, 3}, p + ".v_t");

  q = ApplyPartialRope(b, q, cos, sin, rotary_dim, head_dim, p + ".q_rope");
  k = ApplyPartialRope(b, k, cos, sin, rotary_dim, head_dim, p + ".k_rope");

  std::string q5 = Reshape(
      b, q, {batch_size, n_head_kv, n_rep, seq_len, head_dim}, p + ".q5");
  std::string k5 = Unsqueeze(b, k, {2}, p + ".k5");
  std::string v5 = Unsqueeze(b, v, {2}, p + ".v5");
  std::string k5t = Transpose(b, k5, {0, 1, 2, 4, 3}, p + ".k5t");
  std::string inv_sqrt_d =
      b.ScalarF(1.0 / std::sqrt(static_cast<double>(head_dim)), "inv_sqrt_d");
  std::string scores = b.Op("MatMul", {q5, k5t}, p + ".scores");
  scores = b.Op("Mul", {scores, inv_sqrt_d}, p + ".scores_scaled");
  scores = b.Op("Add", {scores, causal_mask}, p + ".scores_masked");
  std::string attn =
      b.Op("Softmax", {scores}, p + ".softmax", {AttrInt("axis", -1)});
  std::string out5 = b.Op("MatMul", {attn, v5}, p + ".attn_out5");

  std::string out =
      Reshape(b, out5, {batch_size, n_head, seq_len, head_dim}, p + ".out_r");
  out = Transpose(b, out, {0, 2, 1, 3}, p + ".out_t");
  out = Reshape(b, out, {batch_size, seq_len, n_head * head_dim},
                p + ".out_flat");
  std::string gate_sig = b.Op("Sigmoid", {gate}, p + ".gate_sig");
  out = b.Op("Mul", {out, gate_sig}, p + ".out_gated");
  std::string wo = declare(p + ".o_proj.weight");
  return Linear(b, out, wo, nullptr, p + ".o_proj");
}

bool StartsWith(const std::string& s, const std::string& prefix) {
  return s.compare(0, prefix.size(), prefix) == 0;
}

}  // namespace

// ---------------------------------------------------------------------------
// qwen3_5_reconstruct.reconstruct_qwen3_5_language_model

onnx::ModelProto ReconstructQwen35LanguageModel(
    const std::string& text_config_json, const onnx::ModelProto& weights,
    int64_t batch_size, int64_t seq_len, const std::string& key_prefix,
    const std::string& lm_head_prefix, std::vector<std::string>* declared) {
  const json::Value cfg = ParseConfig(text_config_json);
  const int64_t hidden_size = GetInt(cfg, "hidden_size");
  const int64_t n_layer = GetInt(cfg, "num_hidden_layers");
  const int64_t n_head = GetInt(cfg, "num_attention_heads");
  const int64_t n_head_kv = GetInt(cfg, "num_key_value_heads");
  const json::Value* head_dim_v = Find(cfg, "head_dim");
  const int64_t head_dim =
      (head_dim_v != nullptr && Truthy(*head_dim_v))
          ? PyInt(*head_dim_v, "head_dim")
          : FloorDiv(hidden_size, n_head, "hidden_size // num_attention_heads");
  const double eps = GetFloat(cfg, "rms_norm_eps", 1e-6);
  const int64_t vocab_size = GetInt(cfg, "vocab_size");
  const bool tie_word_embeddings = GetBool(cfg, "tie_word_embeddings", false);
  {
    const json::Value* act = Find(cfg, "hidden_act");
    if (act != nullptr && !(act->is_string() && act->AsString() == "silu")) {
      throw UnsupportedArchitectureError(
          "text_config.hidden_act=" + PyRepr(*act) +
          " -- this builder's MLP/Gated-DeltaNet-conv activation is "
          "hardcoded to SiLU (the only value confirmed against a real "
          "Qwen3.5 checkpoint)");
    }
  }
  const auto& layer_types = Req(cfg, "layer_types").AsArray("layer_types");
  const json::Value& rope_params = Req(cfg, "rope_parameters");
  const double rope_theta =
      PyFloat(Req(rope_params, "rope_theta"), "rope_theta");
  const double partial_rotary_factor =
      GetFloat(rope_params, "partial_rotary_factor", 1.0);
  std::vector<int64_t> mrope_section = {11, 11, 10};
  if (const json::Value* ms = Find(rope_params, "mrope_section")) {
    mrope_section.clear();
    for (const auto& e : ms->AsArray("mrope_section")) {
      mrope_section.push_back(PyInt(e, "mrope_section"));
    }
  }
  const int64_t rotary_dim = static_cast<int64_t>(
      std::trunc(static_cast<double>(head_dim) * partial_rotary_factor));

  const int64_t num_k_heads = GetInt(cfg, "linear_num_key_heads");
  const int64_t num_v_heads = GetInt(cfg, "linear_num_value_heads");
  const int64_t head_k_dim = GetInt(cfg, "linear_key_head_dim");
  const int64_t head_v_dim = GetInt(cfg, "linear_value_head_dim");
  const int64_t conv_kernel_dim = GetInt(cfg, "linear_conv_kernel_dim");

  Builder b;
  WeightTable w(weights, &b, declared);
  DeclareFn declare = [&](const std::string& name) {
    const std::string full_name =
        StartsWith(name, lm_head_prefix) ? name : key_prefix + name;
    return w.Declare(full_name, "checkpoint is missing required tensor " +
                                    PyStrRepr(full_name));
  };

  const std::string inputs_embeds = "inputs_embeds";
  const std::string position_ids = "position_ids";
  std::vector<onnx::ValueInfoProto> graph_inputs = {
      ValueInfo(inputs_embeds, onnx::TensorProto::FLOAT,
                {batch_size, seq_len, hidden_size}),
      ValueInfo(position_ids, onnx::TensorProto::INT64,
                {3, batch_size, seq_len}),
  };

  auto cs = TextMropeCosSin(b, position_ids, rotary_dim, rope_theta,
                            mrope_section, "mrope");
  const std::string cos_b = Unsqueeze(b, cs.first, {1}, "mrope.cos_b");
  const std::string sin_b = Unsqueeze(b, cs.second, {1}, "mrope.sin_b");
  const std::string mask_c =
      b.ConstF(CausalMask(seq_len), {seq_len, seq_len}, "causal_mask");

  std::string x = inputs_embeds;
  for (int64_t i = 0; i < n_layer; ++i) {
    const std::string p = "layers." + std::to_string(i);
    std::string resid = x;
    std::string wn = declare(p + ".input_layernorm.weight");
    std::string h = RmsNormZeroCentered(b, x, wn, eps, p + ".attn_norm");
    if (static_cast<size_t>(i) >= layer_types.size()) {
      throw std::invalid_argument(
          "layer_types has fewer entries than "
          "num_hidden_layers");
    }
    const json::Value& lt = layer_types[static_cast<size_t>(i)];
    std::string attn_out;
    if (lt.is_string() && lt.AsString() == "linear_attention") {
      attn_out = GatedDeltaNetLayer(
          b, h, declare, p + ".linear_attn", batch_size, seq_len, num_k_heads,
          num_v_heads, head_k_dim, head_v_dim, conv_kernel_dim, eps);
    } else if (lt.is_string() && lt.AsString() == "full_attention") {
      attn_out = FullAttentionLayer(b, h, declare, p + ".self_attn", batch_size,
                                    seq_len, n_head, n_head_kv, head_dim,
                                    rotary_dim, eps, cos_b, sin_b, mask_c);
    } else {
      throw UnsupportedArchitectureError("unknown layer_types[" +
                                         std::to_string(i) + "]=" + PyRepr(lt));
    }
    x = b.Op("Add", {resid, attn_out}, p + ".attn_resid");

    resid = x;
    std::string wfn = declare(p + ".post_attention_layernorm.weight");
    h = RmsNormZeroCentered(b, x, wfn, eps, p + ".ffn_norm");
    std::string wg = declare(p + ".mlp.gate_proj.weight");
    std::string gate = Linear(b, h, wg, nullptr, p + ".gate_proj");
    std::string wu = declare(p + ".mlp.up_proj.weight");
    std::string up = Linear(b, h, wu, nullptr, p + ".up_proj");
    std::string silu = Silu(b, gate, p + ".silu");
    std::string act = b.Op("Mul", {silu, up}, p + ".act");
    std::string wd = declare(p + ".mlp.down_proj.weight");
    std::string ffn_out = Linear(b, act, wd, nullptr, p + ".down_proj");
    x = b.Op("Add", {resid, ffn_out}, p + ".ffn_resid");
  }

  std::string wnorm = declare("norm.weight");
  x = RmsNormZeroCentered(b, x, wnorm, eps, "output_norm");

  std::string lm_head;
  if (!tie_word_embeddings && w.Has(lm_head_prefix)) {
    lm_head = declare(lm_head_prefix);
  } else {
    lm_head = declare("embed_tokens.weight");
  }
  std::string logits = Linear(b, x, lm_head, nullptr, "lm_head");

  return MakeModel(b, "qwen3_5_language_model", std::move(graph_inputs),
                   ValueInfo(logits, onnx::TensorProto::FLOAT,
                             {batch_size, seq_len, vocab_size}));
}

// ---------------------------------------------------------------------------
// qwen3_5_reconstruct.reconstruct_qwen3_5_vision_encoder

namespace {

// _vision_position_ids: (h*w*t) (row, col) pairs in spatial-merge-block order.
std::vector<std::pair<int64_t, int64_t>> VisionPositionIds(int64_t t, int64_t h,
                                                           int64_t w,
                                                           int64_t merge) {
  std::vector<std::pair<int64_t, int64_t>> one;
  for (int64_t bh = 0; bh < h / merge; ++bh) {
    for (int64_t bw = 0; bw < w / merge; ++bw) {
      for (int64_t mh = 0; mh < merge; ++mh) {
        for (int64_t mw = 0; mw < merge; ++mw) {
          one.emplace_back(bh * merge + mh, bw * merge + mw);
        }
      }
    }
  }
  std::vector<std::pair<int64_t, int64_t>> out;
  for (int64_t i = 0; i < t; ++i) out.insert(out.end(), one.begin(), one.end());
  return out;
}

// _interpolation axis taps / weights for one coordinate.
void AxisTapsWeights(int64_t index, int64_t size, int64_t side, int64_t taps[2],
                     double weights[2]) {
  const double denom = static_cast<double>(std::max<int64_t>(size - 1, 1));
  const double src =
      static_cast<double>(index) * static_cast<double>(side - 1) / denom;
  const double fl = std::floor(src);
  for (int o = 0; o < 2; ++o) {
    const double raw = fl + static_cast<double>(o);
    const double clipped =
        std::min(std::max(raw, 0.0), static_cast<double>(side - 1));
    taps[o] = static_cast<int64_t>(clipped);
    const double distance = std::fabs(src - fl - static_cast<double>(o));
    const double wgt = 1.0 - distance;
    weights[o] = wgt < 0.0 ? 0.0 : wgt;
  }
}

}  // namespace

onnx::ModelProto ReconstructQwen35VisionEncoder(
    const std::string& vision_config_json, const onnx::ModelProto& weights,
    const std::vector<int64_t>& grid_thw, const std::string& key_prefix,
    std::vector<std::string>* declared) {
  if (grid_thw.size() != 3) {
    throw std::invalid_argument("grid_thw must have exactly 3 entries");
  }
  const int64_t t = grid_thw[0], h = grid_thw[1], wd = grid_thw[2];
  if (t != 1) {
    throw UnsupportedArchitectureError(
        "reconstruct_qwen3_5_vision_encoder only builds a single-image "
        "(grid_thw[0] == 1) graph, got t=" +
        std::to_string(t) + " -- see this module's scope note");
  }
  const json::Value cfg = ParseConfig(vision_config_json);
  {
    const json::Value* act = Find(cfg, "hidden_act");
    if (act != nullptr &&
        !(act->is_string() && act->AsString() == "gelu_pytorch_tanh")) {
      throw UnsupportedArchitectureError(
          "vision_config.hidden_act=" + PyRepr(*act) +
          " -- this builder's vision-block MLP activation is hardcoded to the "
          "tanh GELU approximation (the only value confirmed against a real "
          "Qwen3.5-VL checkpoint)");
    }
  }
  const int64_t hidden_size = GetInt(cfg, "hidden_size");
  const int64_t depth = GetInt(cfg, "depth");
  const int64_t num_heads = GetInt(cfg, "num_heads");
  const int64_t head_dim =
      FloorDiv(hidden_size, num_heads, "hidden_size // num_heads");
  const int64_t patch_size = GetInt(cfg, "patch_size");
  const int64_t temporal_patch_size = GetInt(cfg, "temporal_patch_size");
  const int64_t in_channels = GetInt(cfg, "in_channels");
  const int64_t spatial_merge_size = GetInt(cfg, "spatial_merge_size");
  const int64_t out_hidden_size = GetInt(cfg, "out_hidden_size");
  const int64_t num_position_embeddings =
      GetInt(cfg, "num_position_embeddings");
  const int64_t num_grid_per_side = static_cast<int64_t>(std::nearbyint(
      std::pow(static_cast<double>(num_position_embeddings), 0.5)));
  double rope_theta = 10000.0;
  if (const json::Value* rp = Find(cfg, "rope_parameters")) {
    rope_theta = GetFloat(*rp, "rope_theta", 10000.0);
  }

  if (PyMod(h, spatial_merge_size, "h % spatial_merge_size") != 0 ||
      PyMod(wd, spatial_merge_size, "w % spatial_merge_size") != 0) {
    throw UnsupportedArchitectureError(
        "grid_thw h=" + std::to_string(h) + ", w=" + std::to_string(wd) +
        " must both be divisible by spatial_merge_size=" +
        std::to_string(spatial_merge_size));
  }

  const int64_t num_patches = t * h * wd;
  const int64_t patch_dim =
      in_channels * temporal_patch_size * patch_size * patch_size;

  Builder b;
  WeightTable wt(weights, &b, declared);
  auto declare = [&](const std::string& name) {
    const std::string full_name = key_prefix + name;
    return wt.Declare(full_name, "checkpoint is missing required tensor " +
                                     PyStrRepr(full_name));
  };

  const std::string pixel_values = "pixel_values";
  std::vector<onnx::ValueInfoProto> graph_inputs = {ValueInfo(
      pixel_values, onnx::TensorProto::FLOAT, {num_patches, patch_dim})};

  std::string conv_w = declare("patch_embed.proj.weight");
  std::string conv_w_flat =
      Reshape(b, conv_w, {hidden_size, patch_dim}, "patch_embed.w_flat");
  std::string conv_b = declare("patch_embed.proj.bias");
  std::string x = Linear(b, pixel_values, conv_w_flat, &conv_b, "patch_embed");

  // _vision_pos_embed_interp_indices_weights
  const auto pos = VisionPositionIds(t, h, wd, spatial_merge_size);
  std::vector<int64_t> interp_idx;
  std::vector<float> interp_w;
  const int64_t side = num_grid_per_side;
  for (const auto& rc : pos) {
    int64_t ht[2], wtp[2];
    double hw[2], ww[2];
    AxisTapsWeights(rc.first, h, side, ht, hw);
    AxisTapsWeights(rc.second, wd, side, wtp, ww);
    for (int i = 0; i < 2; ++i) {
      for (int j = 0; j < 2; ++j) {
        interp_idx.push_back(ht[i] * side + wtp[j]);
        interp_w.push_back(static_cast<float>(hw[i] * ww[j]));
      }
    }
  }
  const int64_t n_pos = static_cast<int64_t>(pos.size());
  std::string idx_c = b.Const(onnx::TensorProto::INT64, {n_pos, 4},
                              EncodeLE(interp_idx), "pos_interp_idx");
  std::string weight_c =
      b.ConstF(interp_w, {num_patches, 4, 1}, "pos_interp_weight");
  std::string pos_embed_w = declare("pos_embed.weight");
  std::string idx_flat = Reshape(b, idx_c, {-1}, "pos_interp_idx_flat");
  std::string gathered = b.Op("Gather", {pos_embed_w, idx_flat},
                              "pos_embed_gathered", {AttrInt("axis", 0)});
  gathered = Reshape(b, gathered, {num_patches, 4, hidden_size},
                     "pos_embed_gathered_r");
  std::string weighted =
      b.Op("Mul", {gathered, weight_c}, "pos_embed_weighted");
  std::string pos_embeds = ReduceSum(b, weighted, {1}, 0, "pos_embeds");
  x = b.Op("Add", {x, pos_embeds}, "patch_plus_pos");

  // _vision_rope_cos_sin
  const int64_t spatial_dim = FloorDiv(head_dim, 2, "head_dim");
  std::vector<double> inv_freq;
  for (int64_t i = 0; i < spatial_dim; i += 2) {
    double e = static_cast<double>(i) / static_cast<double>(spatial_dim);
    inv_freq.push_back(1.0 / std::pow(rope_theta, e));
  }
  const size_t nf = inv_freq.size();
  if (static_cast<int64_t>(4 * nf) != head_dim) {
    throw std::invalid_argument(
        "vision head_dim must be a multiple of 4 for the axial 2D RoPE table");
  }
  std::vector<float> cos_v, sin_v;
  cos_v.reserve(pos.size() * 4 * nf);
  sin_v.reserve(pos.size() * 4 * nf);
  for (const auto& rc : pos) {
    std::vector<double> row;
    for (size_t i = 0; i < nf; ++i) {
      row.push_back(static_cast<double>(rc.first) * inv_freq[i]);
    }
    for (size_t i = 0; i < nf; ++i) {
      row.push_back(static_cast<double>(rc.second) * inv_freq[i]);
    }
    for (int rep = 0; rep < 2; ++rep) {
      for (size_t i = 0; i < 2 * nf; ++i) {
        cos_v.push_back(static_cast<float>(std::cos(row[i])));
        sin_v.push_back(static_cast<float>(std::sin(row[i])));
      }
    }
  }
  std::string cos_c =
      b.ConstF(cos_v, {num_patches, 1, head_dim}, "vis_rope_cos");
  std::string sin_c =
      b.ConstF(sin_v, {num_patches, 1, head_dim}, "vis_rope_sin");

  for (int64_t i = 0; i < depth; ++i) {
    const std::string p = "blocks." + std::to_string(i);
    std::string resid = x;
    std::string n1w = declare(p + ".norm1.weight");
    std::string n1b = declare(p + ".norm1.bias");
    std::string hn = b.Op("LayerNormalization", {x, n1w, n1b}, p + ".norm1",
                          {AttrInt("axis", -1), AttrFloat("epsilon", 1e-6)});
    std::string qkv_w = declare(p + ".attn.qkv.weight");
    std::string qkv_b = declare(p + ".attn.qkv.bias");
    std::string qkv = Linear(b, hn, qkv_w, &qkv_b, p + ".attn.qkv");
    qkv = Reshape(b, qkv, {num_patches, 3, num_heads, head_dim},
                  p + ".attn.qkv_r");
    std::string q = SliceAxis(b, qkv, 1, 0, 1, p + ".attn.q");
    q = Squeeze(b, q, {1}, p + ".attn.q.sq");
    std::string k = SliceAxis(b, qkv, 1, 1, 2, p + ".attn.k");
    k = Squeeze(b, k, {1}, p + ".attn.k.sq");
    std::string v = SliceAxis(b, qkv, 1, 2, 3, p + ".attn.v");
    v = Squeeze(b, v, {1}, p + ".attn.v.sq");

    std::string q_rot = RotateHalf(b, q, head_dim, p + ".attn.q_rot");
    std::string q_cos = b.Op("Mul", {q, cos_c}, p + ".attn.q_cos");
    std::string q_sin = b.Op("Mul", {q_rot, sin_c}, p + ".attn.q_sin");
    q = b.Op("Add", {q_cos, q_sin}, p + ".attn.q_rope");
    std::string k_rot = RotateHalf(b, k, head_dim, p + ".attn.k_rot");
    std::string k_cos = b.Op("Mul", {k, cos_c}, p + ".attn.k_cos");
    std::string k_sin = b.Op("Mul", {k_rot, sin_c}, p + ".attn.k_sin");
    k = b.Op("Add", {k_cos, k_sin}, p + ".attn.k_rope");

    q = Transpose(b, q, {1, 0, 2}, p + ".attn.q_t");
    q = Unsqueeze(b, q, {0}, p + ".attn.q_b");
    k = Transpose(b, k, {1, 0, 2}, p + ".attn.k_t");
    k = Unsqueeze(b, k, {0}, p + ".attn.k_b");
    v = Transpose(b, v, {1, 0, 2}, p + ".attn.v_t");
    v = Unsqueeze(b, v, {0}, p + ".attn.v_b");

    std::string inv_sqrt_d = b.ScalarF(
        1.0 / std::sqrt(static_cast<double>(head_dim)), "vis_inv_sqrt_d");
    std::string kt = Transpose(b, k, {0, 1, 3, 2}, p + ".attn.kt");
    std::string scores = b.Op("MatMul", {q, kt}, p + ".attn.scores");
    scores = b.Op("Mul", {scores, inv_sqrt_d}, p + ".attn.scores_scaled");
    std::string attn =
        b.Op("Softmax", {scores}, p + ".attn.softmax", {AttrInt("axis", -1)});
    std::string out = b.Op("MatMul", {attn, v}, p + ".attn.out");
    out = Squeeze(b, out, {0}, p + ".attn.out_sq");
    out = Transpose(b, out, {1, 0, 2}, p + ".attn.out_t");
    out = Reshape(b, out, {num_patches, hidden_size}, p + ".attn.out_flat");
    std::string pw = declare(p + ".attn.proj.weight");
    std::string pb = declare(p + ".attn.proj.bias");
    out = Linear(b, out, pw, &pb, p + ".attn.proj");
    x = b.Op("Add", {resid, out}, p + ".attn_resid");

    resid = x;
    std::string n2w = declare(p + ".norm2.weight");
    std::string n2b = declare(p + ".norm2.bias");
    hn = b.Op("LayerNormalization", {x, n2w, n2b}, p + ".norm2",
              {AttrInt("axis", -1), AttrFloat("epsilon", 1e-6)});
    std::string f1w = declare(p + ".mlp.linear_fc1.weight");
    std::string f1b = declare(p + ".mlp.linear_fc1.bias");
    std::string fc1 = Linear(b, hn, f1w, &f1b, p + ".mlp.fc1");
    std::string act = GeluTanh(b, fc1, p + ".mlp.act");
    std::string f2w = declare(p + ".mlp.linear_fc2.weight");
    std::string f2b = declare(p + ".mlp.linear_fc2.bias");
    std::string fc2 = Linear(b, act, f2w, &f2b, p + ".mlp.fc2");
    x = b.Op("Add", {resid, fc2}, p + ".mlp_resid");
  }

  std::string mnw = declare("merger.norm.weight");
  std::string mnb = declare("merger.norm.bias");
  x = b.Op("LayerNormalization", {x, mnw, mnb}, "merger.norm",
           {AttrInt("axis", -1), AttrFloat("epsilon", 1e-6)});
  const int64_t merge_unit = spatial_merge_size * spatial_merge_size;
  const int64_t merged_hidden = hidden_size * merge_unit;
  const int64_t n_merged =
      FloorDiv(num_patches, merge_unit, "num_patches // merge_unit");
  x = Reshape(b, x, {n_merged, merged_hidden}, "merger.grouped");
  std::string m1w = declare("merger.linear_fc1.weight");
  std::string m1b = declare("merger.linear_fc1.bias");
  std::string fc1 = Linear(b, x, m1w, &m1b, "merger.fc1");
  std::string act = GeluErf(b, fc1, "merger.act");
  std::string m2w = declare("merger.linear_fc2.weight");
  std::string m2b = declare("merger.linear_fc2.bias");
  std::string image_embeds = Linear(b, act, m2w, &m2b, "merger.fc2");

  return MakeModel(b, "qwen3_5_vision_encoder", std::move(graph_inputs),
                   ValueInfo(image_embeds, onnx::TensorProto::FLOAT,
                             {n_merged, out_hidden_size}));
}

// ---------------------------------------------------------------------------
// Registration

namespace {

PassResult WithDeclared(onnx::ModelProto model,
                        const std::vector<std::string>& declared) {
  PassResult r;
  r.model = std::move(model);
  std::vector<json::Value> names;
  names.reserve(declared.size());
  for (const auto& n : declared) names.push_back(json::Value::String(n));
  r.info.MutableObject()["weights"] = json::Value::Array(std::move(names));
  return r;
}

const char* kWeightsDoc =
    " The checkpoint's tensors are the initializers of the `weights` model; "
    "the declared ones are copied into the built graph in first-use order "
    "(FLOAT used directly, any other dtype through a Cast to FLOAT). info: "
    "{weights: [declared weight names, in order]}.";

}  // namespace

void RegisterReconstructPasses() {
  {
    PassInfo p;
    p.name = "reconstruct_hf_llama_family";
    p.category = "reconstruct";
    p.model_inputs = {"weights"};
    p.description =
        std::string(
            "Builds a runnable Llama-family decoder graph (HuggingFace "
            "model_type llama / mistral / qwen2 / qwen3: RMSNorm, RoPE, "
            "grouped-query attention, SwiGLU FFN, Qwen3 per-head QK-RMSNorm) "
            "from the checkpoint's config.json (option `config`, JSON text). "
            "Inputs input_ids / position_ids int64[batch_size, seq_len], "
            "output logits; opset 17.") +
        kWeightsDoc +
        " Port of onnxsim/hf_reconstruct.py _reconstruct_llama_family_hf.";
    p.options = {
        Opt("config", PassOptionType::kString, "",
            "the checkpoint's config.json, as JSON text"),
        OptInt("batch_size", 1, "static batch dimension"),
        OptInt("seq_len", 8, "static sequence length"),
    };
    p.run = [](const PassArgs& a) {
      std::vector<std::string> declared;
      auto m = ReconstructHfLlamaFamily(a.GetString("config"), a.model(0),
                                        a.GetInt("batch_size"),
                                        a.GetInt("seq_len"), &declared);
      return WithDeclared(std::move(m), declared);
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "reconstruct_qwen3_5_language_model";
    p.category = "reconstruct";
    p.model_inputs = {"weights"};
    p.description =
        std::string(
            "Builds the Qwen3.5 hybrid linear-attention (Gated DeltaNet, "
            "unrolled sequential recurrence) / full-attention text decoder "
            "from its text_config (option `config`, JSON text). Inputs "
            "inputs_embeds float[batch_size, seq_len, hidden_size] and "
            "position_ids int64[3, batch_size, seq_len] (M-RoPE T/H/W "
            "rows), output logits; opset 17. Weight names are key_prefix + "
            "module path, except lm_head_prefix itself.") +
        kWeightsDoc +
        " Port of onnxsim/qwen3_5_reconstruct.py "
        "reconstruct_qwen3_5_language_model.";
    p.options = {
        Opt("config", PassOptionType::kString, "",
            "the text_config, as JSON text"),
        OptInt("batch_size", 1, "static batch dimension"),
        OptInt("seq_len", 8, "static sequence length"),
        OptString("key_prefix", "model.language_model.",
                  "prefix of the decoder's weight names"),
        OptString("lm_head_prefix", "lm_head.weight",
                  "name of the untied output projection weight"),
    };
    p.run = [](const PassArgs& a) {
      std::vector<std::string> declared;
      auto m = ReconstructQwen35LanguageModel(
          a.GetString("config"), a.model(0), a.GetInt("batch_size"),
          a.GetInt("seq_len"), a.GetString("key_prefix"),
          a.GetString("lm_head_prefix"), &declared);
      return WithDeclared(std::move(m), declared);
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "reconstruct_qwen3_5_vision_encoder";
    p.category = "reconstruct";
    p.model_inputs = {"weights"};
    p.description =
        std::string(
            "Builds the Qwen3.5-VL vision tower for one image of grid_thw "
            "[t, h, w] patches (t must be 1) from its vision_config (option "
            "`config`, JSON text): patch embedding, bilinearly interpolated "
            "learned position embeddings, axial 2D RoPE attention blocks and "
            "the spatial-merge patch merger. Input pixel_values float[t*h*w, "
            "patch_dim], output image_embeds; opset 17.") +
        kWeightsDoc +
        " Port of onnxsim/qwen3_5_reconstruct.py "
        "reconstruct_qwen3_5_vision_encoder.";
    p.options = {
        Opt("config", PassOptionType::kString, "",
            "the vision_config, as JSON text"),
        Opt("grid_thw", PassOptionType::kIntList, "[1, 4, 4]",
            "static (t, h, w) patch grid"),
        OptString("key_prefix", "model.visual.",
                  "prefix of the vision tower's weight names"),
    };
    p.run = [](const PassArgs& a) {
      std::vector<std::string> declared;
      auto m = ReconstructQwen35VisionEncoder(
          a.GetString("config"), a.model(0), a.GetIntList("grid_thw"),
          a.GetString("key_prefix"), &declared);
      return WithDeclared(std::move(m), declared);
    };
    RegisterPass(std::move(p));
  }
}

}  // namespace onnxsim
