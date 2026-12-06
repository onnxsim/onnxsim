# PocketRL × onnxsim: Dr. GRPO + ActGRA as ONNX training graphs

[PocketRL](https://github.com/dualverse-ai/pocketrl) (arXiv 2611.37942) trains
a 7B LLM with RLVR on one RTX 5090. Its key piece is **ActGRA**, a gradient
compression that keeps Adam state for a rank-`r` projection of every decoder
`nn.Linear` gradient instead of the full matrix. [`onnxsim/pocketrl.py`](../../onnxsim/pocketrl.py)
reproduces the update as **one ONNX graph per step**, with
[`onnxsim.graph_grad`](../../onnxsim/graph_grad.py) doing the differentiation. That
means the update runs on any ONNX runtime or execution provider (CPU, CUDA,
OpenVINO on an Intel Arc GPU, ...).

| PocketRL (PyTorch) | here (ONNX) |
|---|---|
| `loss.group_advantages` (Dr. GRPO: centered, no std) | `pocketrl.group_advantages` |
| `loss.policy_loss`: clipped token surrogate, `min(exp(logp - rollout), 2)` correction, `/ (rollouts * max_new_tokens)` | inside the step graph (correction detached) |
| `ActGRA` forward/backward hooks: `P = dYᵀ (X Qᵀ)` | step graph: `dL/dY` from `build_backward`, then two small MatMuls. The dense `dW` is pruned and never computed |
| row-wise Adam, betas (0.9, 0.95), global-norm clip | step graph |
| logged loss: ratio form at ratio 1, `-Σ A·corr·mask / N` | step output `loss` (the gradient comes from the equivalent log-prob form) |
| lift: `W += -lr·sqrt(d_in/r)·normalized @ Q` | step graph |
| refit every `refresh` steps: activation sketch, QR, sign fix, jitter, momentum transport | host (`ActGRATrainer.calibrate`) on activations the forward graph reports |
| norm scales / biases: AdamW; embedding and `lm_head` frozen | same |

**Not reproduced:** BF16 weight storage with the 4/8-bit stochastic-rounding
remainder, and BF16 momentum. Weights and state are float32 graph
inputs/outputs here. This changes storage only, not the update rule. The
activation sketch also uses numpy's RNG, so bases aren't bit-identical to
PyTorch's.

## Files

- `toy_model.py`: a tiny pre-LN transformer written in ONNX text.
- `train_toy.py`: PocketRL's full loop on a verifiable toy task
  (`<bos> a + b =`, reward 1 if the first sampled token is `max(a, b)`):
  sampling, Dr. GRPO advantages, ActGRA refit, one step graph per update.
- `export_hf.py`: exports a Hugging Face causal LM (e.g. `Qwen/Qwen2.5-Math-1.5B`,
  PocketRL's `paper-1.5b` policy) to `tokens [B, T] -> logits [B, T, V]`
  with named MatMul weights, ready for `python -m onnxsim.pocketrl`.

## Toy run

```
python scripts/pocketrl/train_toy.py                  # ActGRA, rank 8 of d_model 32
python scripts/pocketrl/train_toy.py --method dense   # PocketRL's dense baseline
```

Mean reward per 50 updates (400 updates, lr 1e-2, 8 prompts × 8 samples,
seed 42, CPU, about 0.03 s per update):

| task | method | updates 0-50 → 350-400 |
|---|---|---|
| `max` | ActGRA r=8 | 0.18 → 0.62 |
| `max` | dense | 0.12 → 0.30 |
| `copy` | ActGRA r=8 | 0.13 → 0.10 (does not learn at this rank/lr) |
| `copy` | dense | 0.13 → 0.50 |

These are single-seed toy numbers. They show that the loop trains end to end;
they are not a reproduction of the paper's MATH-500 results.

## Real models

```
python scripts/pocketrl/export_hf.py Qwen/Qwen2.5-Math-1.5B -o qwen.onnx --batch 8 --seq 512 --external-data
python -m onnxsim.pocketrl qwen.onnx -o qwen_step.onnx --batch 8 --seq 512 --rank 128 \
    --frozen lm_head.weight_t --external-data
```

`build_policy_step` preprocesses the forward model for exported LLMs:
- folds `Constant` nodes into initializers;
- drops no-op float32 `Cast`s (RMSNorm's `.to(float32)`);
- differentiates RMSNorm's `Pow(x, 2)` with a rule local to this module;
- when the graph computes shapes at runtime (the attention-mask
  `Shape`/`Where`/`Expand` plumbing), runs `onnxsim.simplify` with
  `initializers_as_constants=False` and the Gemm fusions skipped, so
  parameters stay distinct MatMul operands;
- refuses a "small" parameter that is read more than once, which is what
  `torch.onnx.export`'s deduplication of equal-valued initializers looks like.

Checked against PyTorch: on a random-init 2-layer Qwen2 exported by
`export_hf.py --tiny-qwen2`, the step graph's loss and the gradients of all 25
trainable tensors (14 projected Linears, 11 biases/norm scales) match
`torch.autograd` to a relative error of 8e-7.

On an Intel Arc B60 (OpenVINO GPU, `INFERENCE_PRECISION_HINT=f32`), the
Qwen2.5-0.5B step graph (fp32, B=2, T=256, rank 128, `lm_head` frozen) builds
in 15 s and compiles in 23 s. A warm update takes 7.8 s and uses 7.8 GB of
device memory, which is slower than ORT on the CPU (6.3 s) and not yet
profiled. Its per-layer `P` matches an FP32 torch-xpu run of PocketRL's
ActGRA hook math to a median relative error of 8e-5, and `grad_norm` matches
to 2e-5.

## Faster updates: low-precision MatMuls and device-resident state

Two options attack the two remaining costs of an update: f32 GEMMs, and the
weight/state copies between host and device.

- `build_policy_step(..., matmul_dtype="bfloat16" | "float16")` (CLI
  `--matmul-dtype`) runs every float `MatMul` of the forward in that type,
  including attention and `lm_head`. The matching backward MatMuls follow
  automatically. Operands are cast down and products cast back to float32.
  Weights, Adam state, norms, softmax, the loss, ActGRA's rank-`r` products
  (`X Qᵀ`, `P`, the lift) and the update stay float32. This is PocketRL's own
  split: bf16 compute with an fp32 master copy. With `float16`, pass a
  `loss_scale` (e.g. 1024) so small gradients don't flush to zero. ORT's CPU
  provider has no bfloat16 MatMul, so bfloat16 needs OpenVINO or a GPU
  provider.
- `ActGRATrainer(..., backend="openvino", device="GPU")` keeps weights,
  optimizer state and bases in device memory (OpenVINO remote tensors). Each
  state tensor has two buffers: an update reads one and writes the next state
  into the other, then they swap. Only the batch goes in, and only
  `loss`/`grad_norm`/`logprobs` come out. State crosses to the host only when
  read through `trainer.state[name]`, and refits move only momentum and bases.
  `INFERENCE_PRECISION_HINT=f32` is set by default: without it OpenVINO runs
  float32 graphs in f16 on GPU, or bf16 on CPUs that support it.

Checked on CPU:
- The OpenVINO backend matches the ORT one to 4e-7 over 7 updates and 3 refits.
- fp16 MatMuls (loss scale 1024) keep gradients within 1e-3 relative of fp32.
- bf16 MatMuls (OpenVINO CPU) keep `grad_norm` within 3e-3.

On the toy `max` task (200 updates, lr 1e-2, seeds 1-4), the mean final
reward was 0.47 for fp32, 0.42 for bf16 and 0.39 for fp16. Seed-to-seed spread
(0.19 to 0.73) is larger than those gaps.

The step graph takes int64 `target_ids [B, T]` and builds the one-hot
itself. Before, it took a `[B, T, V]` float one-hot, which was 311 MB per
update at Qwen's vocabulary.

On the Intel Arc B60 (OpenVINO GPU, f32 hint), with Qwen2.5-0.5B (B=2, T=256,
rank 128):

| | warm update | device memory |
|---|---|---|
| host numpy feeds | 4.22 s | 7.7 GB |
| device-resident state (`backend="openvino"`) | 0.71 s | 14.2 GB |

Device time fell from 2.96 s to 0.21 s: weights fed from host memory had made
the GEMMs read across PCIe. Memory roughly doubles because every state tensor
has two buffers. Parity against the CPU f32 step: `grad_norm` 1.5e-5, per-layer
`P` median 7e-5.

**`matmul_dtype` has no effect on the B60.** Under the `f32` precision hint,
OpenVINO's GPU plugin promotes the Cast-MatMul-Cast pattern back to f32. The
results are bit-identical to f32 and the kernels are f32. With an `f16` hint,
the plugin also runs its fused RMSNorm, RoPE and Softmax in f16, which breaks
the log-probs. `matmul_dtype` lowers MatMuls on ORT (float16) and OpenVINO CPU
(bfloat16) only.

```
python scripts/pocketrl/train_toy.py --backend openvino --device GPU
```

## Device memory

On OpenVINO, device memory goes to the compiled models' constants, the state
buffers, and each model's activations. Two measures cut it:

- **Frozen weights are stored once.** The frozen embedding and `lm_head`, and
  any other large constant, are inputs of both the step model and the
  rollout/calibration model. Both bind one shared device buffer. Before, each
  compiled model held its own copy.
- **`inplace_state=True`** (CLI `--inplace-state` in `train_toy.py`) keeps one
  buffer per state tensor, bound as both input and output, instead of two.
  This saves one full copy of the trainable weights and optimizer state:
  about 1.7 GB at Qwen2.5-0.5B, 6 GB at 1.5B.
  - It is safe when every read of a state tensor precedes its write. In the
    step graph every weight read is upstream of the gradient norm, which
    every write depends on.
  - The trainer checks this on the graph (`_inplace_hazards`) and refuses
    in-place if any reader could run after the write.
  - The cost: a nonfinite update has already overwritten the state when it
    is detected.

One exception to storing frozen weights once: a frozen weight that a MatMul
reads (`lm_head`) stays a compiled-in constant of the step model. OpenVINO's
GPU plugin repacks a MatMul weight that arrives as a runtime input on every
run, which cost 0.25 s per update at Qwen2.5-0.5B. As a constant it is
repacked once, at compile time. On the B60 an update takes 0.44–0.48 s
instead of 0.70 s, for about 0.8 GB more device memory. The rollout and
calibration forward still binds the shared buffer, and the embedding table,
read by `Gather`, stays shared.

The step graph also no longer carries dead backward nodes. A gradient helper
function could take an input its body never reads, and after inlining that
input's producer stayed in the graph (46 nodes on a 4-layer Qwen2).

OpenVINO CPU, a Qwen2.5-0.5B-shaped model with 4 layers (vocab 151936,
hidden 896, tied embeddings; B=2, T=256), resident memory after 3 updates:

| | GB |
|---|---|
| before | 9.90 |
| frozen weights shared, dead nodes pruned | 7.06 |
| + `inplace_state` | 6.81 (this model has only 0.25 GB of state) |

Parity with the two-buffer and ONNX Runtime runs is checked in
`tests/test_pocketrl.py`.

The step graph also rewrites `Transpose(MatMul(Transpose(A), B))` (both
transposes swapping the last two axes) into the equal `MatMul(Transpose(B), A)`.
This is the gradient of attention's `Kᵀ`. OpenVINO's GPU plugin (2026.5, f32
hint) miscompiles the original form when there is more than one head of size
128 or 256, which made Qwen2.5-Math-1.5B's gradients come out about 1e6× too
large on the B60. The rewritten form is also one transpose shorter.

## tinygrad backend

`ActGRATrainer(..., backend="tinygrad", device="CL")` (`train_toy.py
--backend tinygrad --device CL`) runs both graphs with tinygrad's ONNX runner,
each wrapped in `TinyJit`: the first two calls trace and compile, later ones
replay the captured kernels. Device names are tinygrad's (`CPU`, `CL` for
OpenCL on Intel Arc, `METAL`, ...). Weights, optimizer state, bases and the
frozen constants are device tensors. Each update `assign`s the next state into
the same buffers: one buffer per state tensor, like OpenVINO's
`inplace_state`, with the same cost on a nonfinite update. Host writes from a
refit assign into the existing buffers, which the replayed kernels keep reading.

Two things the step graph needed for tinygrad:
- Inlining now drops the helper functions and their `onnxsim.grad` opset
  import, which tinygrad's parser refuses even when nothing uses it.
- tinygrad's `Gather` fast path crashes on constant indices of rank > 1 (the
  HF export's attention-mask path). The runner patches it to index with a
  tensor instead.

Checked here, on tinygrad's CPU device:
- Toy model: matches the ORT trainer over 7 updates and 3 refits (`grad_norm`
  1e-5, state 1e-4 relative).
- A 2-layer Qwen2.5-0.5B-shaped model (vocab 8192, B=2, T=256, rank 128):
  `grad_norm` matches ORT to 3e-6 relative over 3 updates.
- Speed on CPU is poor: 78 s for the first update, about 32 s per jitted
  replay, against 0.3 s for ORT. tinygrad's CPU codegen without `BEAM` reaches
  about 10 GFLOPS on the MLP's backward GEMMs. GPU speed (`CL` on the B60) is
  not measured yet.
