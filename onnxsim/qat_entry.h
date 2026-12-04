#pragma once

// Block-wise QAT, reachable without Python.
//
// onnxsim/qat.py builds a training step graph for one block of a model and
// then drives it: capture the float model's activations, run the step graph in
// a loop, write the trained weights back. The graph-building half is pure
// graph surgery and is what this header ports; the driving half is not here
// and should not be, because the caller already has an inference runtime --
// onnxruntime-web in the browser -- and running a graph in a loop is that
// runtime's job.
//
// That split is what makes the port small enough to be worth trusting.
// qat.py's _build_step_graph reads its captured activations for `value.shape`
// and nothing else: the values become graph *inputs* the caller binds, never
// baked-in constants. So building the step graph needs shapes, not data, and
// the browser can capture the activations itself and hand them straight to the
// loop.
//
// The intended browser flow:
//   1. BuildQatStepGraph(float, quantized, block in/out, rows, opts)
//        -> a step graph, the state ping-pong map, the list of activations to
//           capture, and the initial state tensors
//   2. the caller captures those activations from the float model (ort-web),
//      binds them plus the initial state, and runs the step graph `n` times,
//      feeding the per-step scalars and carrying state outputs back to inputs
//   3. WriteBackQatState(quantized, plan, final state) -> the tuned model
//
// **Parity with the Python is a hard requirement, not an aspiration.** Two
// implementations that disagree would train a model differently in the browser
// than in Python and nothing would say so. onnxsim/qat_parity_fixtures.txt and
// its two tests already enforce that for the emitter primitives; a planner
// case is added there for the same reason. Emit the same nodes in the same
// order as qat.py, because GraphBuilder's name counter makes tensor names out
// of that order and the fixture compares names.

#include <onnx/onnx_pb.h>

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "qat_graph_builder.h"

// Which quantization scheme a run targets, and what it trains.
//
// These mirror apply_qat's own parameters. `learn_activation_scales` is the
// one that selects a *scheme* rather than adding a feature: with it off the
// target is quantize_weight_only_int4's INT4 weight-only layers, with it on it
// is quantize_static's QDQ layers, because a weight-only model has no
// activation quantizer anywhere to train. Asking for the wrong pairing is an
// error, not a silent no-op -- see BuildQatStepGraph's contract below.
struct QatOptions {
  // Which optimizer trains the block's *own weight* -- "adam" (the default)
  // or "sgd_momentum" (classic heavy-ball momentum SGD, qat_graph_builder.h's
  // SgdMomentumUpdate). Mirrors apply_qat's own `optimizer` parameter, scope
  // boundary included: this is deliberately confined to the weight alone.
  // With learn_scales and/or learn_activation_scales also on, the LSQ scale
  // and activation-quantizer parameters always train with Adam regardless of
  // this string -- a uniform choice across all three would mean plumbing the
  // same either/or through three independently-shaped state groups (Adam's
  // two moment tensors plus two bias-correction scalars vs. SGD-momentum's
  // one tensor and no scalars) instead of just the one every trained block
  // always has. Parsed once, at BuildQatStepGraph's own boundary, into the
  // internal Optimizer enum (see qat_entry.cpp's ParseOptimizer) -- anything
  // other than the two recognized strings throws std::invalid_argument
  // naming the bad value, the same way an unrecognized `importance_norm`
  // does in structured_pruning_entry.cpp.
  std::string optimizer = "adam";
  bool learn_scales = false;
  bool learn_activation_scales = false;
  // With false, drop the fake-quantizer and train the *second model's own
  // float weights* directly -- apply_block_finetune rather than apply_qat.
  // Everything else here (the teacher, the reconstruction loss, the backward,
  // Adam, the minibatch) is unchanged, so this is the same block-wise,
  // label-free distillation with the quantizer taken out of the middle: plain
  // fine-tuning. The trainable layers stop being the quantized ones and become
  // the *quantized_model* argument's own MatMul/Gemms whose weight is a 2-D
  // fp32 initializer -- scanned out of the student, and seeded from the
  // student, because its weights are the starting point precisely by *not*
  // being the teacher's (they were pruned, or simplified, or already tuned).
  // Incompatible with the two flags above, which have no scales to learn:
  // asking for either alongside this is refused rather than ignored.
  bool fake_quant = true;
  // Hold every weight element that starts at zero at zero for the whole run --
  // qat.py's preserve_sparsity. Off by default, and the caller's call rather
  // than a detected one, because "this element is zero" and "this element was
  // pruned away" are the same bit pattern and only the caller knows which they
  // meant. Turn it on for an unstructured-pruned model: without it a pruned
  // zero gets a gradient like any other element and leaves zero on the very
  // first step, while the loss falls by orders of magnitude, so every signal a
  // caller would look at says the run went well. Structured pruning needs
  // nothing here -- the channel is gone from the tensor rather than zeroed
  // inside it. The mask is the zero pattern of the master weight's seed, and
  // one Mul on the gradient holds those elements at zero *exactly*: with a
  // gradient of 0 every step Adam's m and v stay 0 and its step is
  // lr * 0 / (sqrt(0) + eps), which is 0.
  bool preserve_sparsity = false;
  // The Rotated Fourier Surrogate's amplitude A (arXiv:2612.00568; qat.py's
  // rfs_amplitude). 0 is the straight-through estimator and emits nothing
  // extra. Must be in [0, 1/(sqrt(2) pi)). Weights and LSQ scales use the
  // per-element surrogate; activation quantizers the batch-normalized one.
  // Refused with fake_quant=false, where there is no rounding to replace.
  double rfs_amplitude = 0.0;
  // Rows per optimizer step. 0 means full batch, which is the default and the
  // only mode with no per-step input beyond the scalars.
  int64_t batch_size = 0;
  // Only consulted when batch_size > 0. It plays minibatch_indices' role --
  // the per-epoch permutation is a function of (batch_seed, epoch) alone, so
  // an interrupted run resumes on the same schedule -- but it does *not*
  // reproduce that function's output, and no caller of this header can.
  // minibatch_indices draws from np.random.default_rng([seed, epoch]), i.e.
  // numpy's PCG64, which a browser has no way to regenerate. So the same seed
  // picks different, equally valid batches here than in Python. That is the
  // one place the Python and this port are deliberately not bit-comparable,
  // and it is confined to *which rows* a step sees rather than to any emitted
  // graph -- the step graph itself stays byte-identical, which is what
  // qat_parity_fixtures.txt pins.
  int64_t batch_seed = 0;
  bool shuffle = true;
};

// One tensor the caller must capture from the *float* model and bind for the
// life of the loop.
//
// `source_tensor` is the name to read out of the float graph;
// `step_graph_input` is what to bind it to. They differ whenever the step
// graph renames a tensor -- with a minibatch the whole set is bound to a
// resident table (`qat__all_<name>`) and the block reads rows gathered out of
// it, so a caller that assumed the two names were equal would bind the wrong
// input and train on uninitialized memory.
struct QatCapture {
  std::string step_graph_input;
  std::string source_tensor;
  std::vector<int64_t> dims;
  // The ONNX element type (onnx::TensorProto::DataType) to capture and bind
  // `source_tensor` as. FLOAT for every capture this ever had, and now
  // whatever non-float type the float model itself gives a genuine
  // block-external tensor -- in practice a Gather's `indices`. A caller that
  // captured everything as float32 the way this used to assume would corrupt
  // an integer tensor's values and then hand the step graph a tensor of the
  // wrong ONNX type for the input it declared.
  int32_t elem_type = onnx::TensorProto::FLOAT;
  // True for the block's reconstruction target -- the float model's own output
  // for this block, which is the teacher. It is captured the same way as the
  // rest; the flag exists so a caller can label it in a UI.
  bool is_teacher = false;
};

// One trained layer, as the write-back needs to see it.
//
// This is the bridge between the loop's state tensors and the quantized
// model's initializers, and it exists because those two are named differently
// on purpose: state inputs are `qat__`-prefixed so they cannot collide with a
// tensor name carried over from the float model, while the initializers keep
// whatever the quantized model calls them.
//
// The two schemes are already normalized away here. A per-output-channel scale
// *is* a block-wise scale whose block spans the whole reduction axis, so INT4's
// 32-element blocks and INT8's per-channel scales are both just
// (block_axis, block_size, grid), and the write-back needs no special case.
//
// The third scheme -- QatOptions::fake_quant off -- normalizes away
// differently: see `fake_quant` below. There is nothing between the master
// weight and the stored tensor there, so the trained tensor *is* the stored
// tensor, and every field describing a quantizer is unread.
struct QatTrainedLayer {
  // Loop state inputs. The last three are empty when not trained.
  std::string weight_state_input;
  std::string weight_scale_state_input;
  std::string log_act_scale_state_input;
  std::string act_zero_point_state_input;

  // Initializers in the quantized model these write back into.
  // `codes_initializer` names the weight initializer itself when `fake_quant`
  // is off, since then the write-back stores the trained fp32 tensor rather
  // than codes derived from it.
  std::string codes_initializer;
  std::string weight_scale_initializer;
  std::string act_scale_initializer;
  std::string act_zero_point_initializer;

  std::vector<int64_t> weight_dims;
  std::vector<int64_t> weight_scale_dims;
  int64_t block_axis = 0;
  int64_t block_size = 0;
  // The integer grid the codes are clipped to: [-7, 7] for INT4, [-127, 127]
  // for quantize_static's per-channel INT8.
  float code_min = 0.0f;
  float code_max = 0.0f;
  // INT4 codes are packed two to a byte on export; INT8 codes are not.
  bool packed_int4 = false;
  // The weight scale as the model currently stores it. Needed to re-derive
  // codes when learn_scales is off, since then no state tensor carries it.
  onnx::TensorProto frozen_weight_scale;
  // QatOptions::fake_quant, carried per layer because it is what the
  // write-back branches on. With it false there is no quantizer between the
  // master weight and what the model stores, so WriteBackQatState writes
  // `weight_state_input`'s final value straight back as a FLOAT initializer
  // named `codes_initializer`: no rounding, no clipping to a code grid, and no
  // scale -- the trained tensor is the stored tensor. Every quantizer field
  // above is then unread, and carries a value chosen to fail loudly rather
  // than plausibly if some future caller reads one anyway (a `block_size` of
  // 0, an empty code grid), exactly as qat.py's _from_float does.
  bool fake_quant = true;
};

// Everything needed to run the loop and then write its result back.
struct QatStepPlan {
  onnx::ModelProto step_graph;
  // Input name -> the output carrying its next value. This is what makes the
  // loop a ping-pong of two buffers rather than a rebuild per step.
  std::vector<std::pair<std::string, std::string>> state;
  // Scalar float inputs supplied fresh each step, by name, because feeding the
  // right count of values in the wrong order is silent -- every one of them is
  // a bare float and nothing downstream can tell a weight learning rate from an
  // activation one:
  //   "qat__lr"        the master weights' own learning rate, for whichever
  //                    of QatOptions::optimizer's two optimizers trains them
  //   "m_correction"   Adam's first-moment bias correction, 1/(1 - beta1^(t+1))
  //   "v_correction"   ... and its second, 1/(1 - beta2^(t+1))
  //   "qat__lr_scale"  present only with learn_scales
  //   "qat__lr_act"    present only with learn_activation_scales
  // "m_correction"/"v_correction" are present exactly when *something* in
  // this run uses Adam -- the weight itself (optimizer == "adam") or, if
  // not, learn_scales/learn_activation_scales, whose parameters are always
  // Adam regardless of `optimizer`. A caller must feed exactly the scalars
  // named here, in whatever order it likes (they are fed by name) -- binding
  // a scalar this list omits, or omitting one it names, is what a step graph
  // built with optimizer="sgd_momentum" and neither scale flag looks like if
  // a caller assumes the two corrections are always present.
  // AdamBiasCorrections computes the two corrections. apply_qat decays each
  // learning rate linearly (lr * (1 - t/num_iterations)) when lr_decay is on;
  // that schedule is the caller's to reproduce, since nothing here sees t.
  std::vector<std::string> scalars;
  // The scalar output carrying this step's loss. Empty if none.
  std::string loss_name;
  // Bound once, for the life of the loop.
  std::vector<QatCapture> captures;
  // The state tensors' starting values: each trained layer's master weight
  // seeded from the *float* model's own weight, and zeroed Adam moments.
  // Seeding from the float weight rather than the quantized one is what makes
  // step 0 reproduce round-to-nearest exactly, so every later step is a
  // measured improvement on it rather than on an arbitrary re-initialization.
  // With QatOptions::fake_quant off the seed is the *student's* own weight
  // instead, and for the same kind of reason: there is no encoding to invert,
  // and the student's weights are the starting point precisely by not being
  // the teacher's.
  std::vector<onnx::TensorProto> initial_state;
  // The minibatch row index input, when batch_size > 0. Empty otherwise.
  // It is rank-1 int64 and is the only non-float input a step graph ever has.
  std::string row_index_input;
  int64_t row_index_size = 0;
  // How many rows the captures carry, i.e. what the row index selects from.
  int64_t num_rows = 0;
  // The layers this run trains, for WriteBackQatState.
  std::vector<QatTrainedLayer> layers;
};

// Builds the step graph for one block.
//
// `num_rows` is how many calibration rows the caller will bind -- the leading
// dimension of every captured activation. It is a shape, not data: nothing
// here runs the model.
//
// Refuses loudly rather than returning something unusable, matching
// apply_qat's own contract. Throws std::invalid_argument when the block is
// empty or not closed, when any node in it has no gradient rule (the message
// names the op types and the supported set, as graph_grad does), or when the
// slice contains no layer of the scheme `options` selects -- including the
// case where the caller asked for activation training over a weight-only
// model, which is a scheme error rather than a boundary error and says so.
// `options.fake_quant` off with either scale flag on is refused the same way,
// and for the same reason it is refused rather than ignored in the Python:
// both flags name a parameter of a quantizer, and that is the mode with no
// quantizer in it. `options.optimizer` outside {"adam", "sgd_momentum"} is
// refused the same way too, naming the bad value.
QatStepPlan BuildQatStepGraph(const onnx::ModelProto& float_model,
                              const onnx::ModelProto& quantized_model,
                              const std::string& block_input_name,
                              const std::string& block_output_name,
                              int64_t num_rows, const QatOptions& options);

// Writes a finished loop's state back into the quantized model.
//
// `final_state` is the loop's last state values, keyed by the same input names
// QatStepPlan::state uses. Returns `quantized_model` with this block's
// initializers rewritten and every other byte untouched: the weight codes
// re-derived from the trained master weights, the weight scales if they were
// trained, and the activation scale and zero-point if they were.
//
// The projections back onto what the model can store happen here -- codes
// rounded and clipped to the grid, the activation scale taken out of log
// space, the zero-point rounded onto uint8's integer grid -- for the reason
// qat.py does them here too: the optimizer needs those parameters continuous,
// and the model can only hold what it can hold. A layer trained with
// `fake_quant` off has no such projection to make: its trained master weight
// is written back verbatim as a FLOAT initializer, which is the identity the
// two quantized schemes' rounding and clipping stand in for.
onnx::ModelProto WriteBackQatState(
    const onnx::ModelProto& quantized_model, const QatStepPlan& plan,
    const std::map<std::string, onnx::TensorProto>& final_state);
