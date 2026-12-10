// SPDX-License-Identifier: Apache-2.0
//
// The pass-registry face of onnxsim's graph-level training machinery:
// graph_grad.h (reverse-mode AD emitting ONNX nodes), graph_grad_model.h (the
// gradient of a whole model) and qat_graph_builder.h (Adam/SGD-momentum
// updates and step-graph assembly). Those C++ twins of onnxsim/graph_grad.py
// and onnxsim/qat_graph.py already existed, but only qat_entry.cpp and the C
// API's onnxsim_gradient_model reached them; registering them here makes them
// reachable from Python (onnxsim.run_pass), the C API, Rust and WASM alike,
// and lets the Python modules delegate to them.
//
// Also here: C++ ports of graph_grad.py's last Python-only rules --
// _PYTHON_ONLY_RULES (DepthToSpace, Elu, GlobalAveragePool, IsNaN, LeakyRelu,
// PRelu with a scalar slope, QuantizeLinear/DequantizeLinear, Softplus) and
// _MULTI_OUTPUT_RULES (Split, inference-mode Dropout) -- plugged into
// BuildBackward's walk through graph_grad.h's ExtraGradRules seam, so the
// parity-pinned Rules()/SupportedOps() table stays exactly as it was.
//
// **The builder-fragment protocol.** The Python builds a step graph
// incrementally on a qat_graph.GraphBuilder whose tensor names are
// "<prefix><hint>_<n>" from one running counter. A pass that appends to such a
// builder therefore takes the builder's numbering state as options (`prefix`,
// `counter`, and for the passes that intern hyperparameters the builder's
// shared constants) and returns only the *delta*: a model whose graph holds
// the new nodes and initializers (and whose functions are the model-local
// functions those nodes call), plus info carrying the advanced `counter`.
// Appending that delta to the builder leaves it byte-for-byte where the
// Python emitter would have left it. Every emitted node carries an explicit
// (empty) domain, as onnx.helper.make_node(..., domain="") writes it.
//
// Passes (all category "training"):
//   graph_grad_build_backward  <- graph_grad.build_backward (default rules)
//   graph_grad_gradient_model  <- graph_grad_model.h BuildGradientModel
//   qat_adam_update            <- qat_graph.adam_update
//   qat_sgd_momentum_update    <- qat_graph.sgd_momentum_update
//   qat_make_step_graph        <- qat_graph.make_step_graph (simplify=False)
//   graph_grad_op_sets         analysis: BACKWARD_OPS, SUPPORTED_OPS,
//                              supported_ops() and EP_FRIENDLY_OPS

#pragma once

#include <onnx/onnx_pb.h>

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "graph_grad.h"

namespace onnxsim {

// graph_grad.py's _PYTHON_ONLY_RULES and _MULTI_OUTPUT_RULES, ported.
const ExtraGradRules& PortedGradRules();

// The op types graph_grad.build_backward differentiates with its default rule
// table (supported_ops() minus custom registrations): SupportedOps() plus
// PortedGradRules()'s single- and multi-output op types.
std::vector<std::string> DefaultBackwardOpTypes();

// Which rule table GraphGradBackward uses.
enum class GradRuleSet {
  kDefault,      // build_backward's default: Rules() + PortedGradRules()
  kSupported,    // Rules() alone (BuildBackward, SUPPORTED_OPS)
  kHandWritten,  // BuildBackwardWithHandWrittenRules
};

struct BackwardFragment {
  onnx::ModelProto delta;  // the new nodes, initializers and functions
  std::vector<std::pair<std::string, std::string>> gradients;  // target order
  int64_t counter = 0;
};

// Runs the walk over `slice`'s nodes with a builder resumed at
// (`prefix`, `counter`), seeded with `slice`'s initializers (the builder
// constants a rule may read: Reshape/Slice/Pad operands, Dropout's
// training_mode, ...). Shapes come from `slice`'s value_info, input and
// output entries; an entry with a symbolic dimension throws
// std::invalid_argument (the Python keeps those on its own walk).
BackwardFragment GraphGradBackward(
    const onnx::ModelProto& slice,
    const std::vector<std::pair<std::string, std::string>>& grad_outputs,
    const std::vector<std::string>& targets, const std::string& prefix = "",
    int64_t counter = 0, GradRuleSet rules = GradRuleSet::kDefault);

// Registers the passes listed at the top of this file.
void RegisterGraphGradPasses();

}  // namespace onnxsim
