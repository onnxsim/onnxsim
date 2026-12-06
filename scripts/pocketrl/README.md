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
