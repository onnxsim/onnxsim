# KLM-1.6-Chat → ONNX → onnxsim → ONNX Runtime chat

An end-to-end field test: take a small hybrid (Gated DeltaNet-2 + attention) chat
model from the Hugging Face Hub, export it to ONNX, simplify it with onnxsim, and
chat with it on CPU using only ONNX Runtime. The model is
[`MinimaLabs/KLM-1.6-Chat`](https://huggingface.co/MinimaLabs/KLM-1.6-Chat)
(99M parameters, Apache-2.0), the model behind the
[KLM-1.6-Chat Space](https://huggingface.co/spaces/Eclipse-Senpai/KLM-1.6-Chat).
The Space itself ships no weights (it pulls a private checkpoint at startup), so
the public model repo is the thing to export.

## Run it

```bash
pip install torch transformers onnxscript onnxruntime tokenizers huggingface_hub
huggingface-cli download MinimaLabs/KLM-1.6-Chat --local-dir klm
python export_klm.py klm klm_step.onnx          # also checks the wrapper against the HF model
onnxsim klm_step.onnx klm_step_sim.onnx         # writes klm_step_sim.onnx + klm_step_sim.onnx.data
python run_klm.py klm_step_sim.onnx klm/tokenizer.json "Write a haiku about rain." --temperature 0.7
python run_klm.py klm_step_sim.onnx klm/tokenizer.json "What is 48 + 24 / 2?" --think
```

`export_klm.py` runs the model's own `modeling_klm.py` (`trust_remote_code=True`);
read it first if you don't trust the checkpoint.

## What gets exported

The model is recurrent (18 Gated DeltaNet-2 layers keep a 128×128 state per head),
so the graph is **one decode step** with the state made explicit:

| Inputs | Outputs |
| --- | --- |
| `input_id` `[1,1]`, `position` `[1]`, `history` `[1,2]` (last two tokens, for the n-gram memory) | `logits` `[1,4160]`, `history_out` |
| per DeltaNet layer: `state_i` `[1,4,128,128]`, `conv_i` `[1,3,1536]` (short-conv window) | `state_out_i`, `conv_out_i` |
| per attention layer: `past_k_i` / `past_v_i` `[1,4,past,64]` (dynamic `past`) | `present_k_i` / `present_v_i` |

The prompt is prefilled through the same step graph, one token at a time.
Limitations: batch 1, and a single document per sequence (no `<eos>` inside the
prompt; chat turns end with `<|im_end|>`, a different token, so chat is unaffected).
The Space's tools and "Agent Swarm" mode are application code, not part of the model.

## Results (4-core CPU container)

| Check | Result |
| --- | --- |
| Step wrapper vs. HF `forward` (45-token chat prompt) | max \|Δlogit\| 1e-4, argmax identical at every position |
| Raw ONNX vs. HF | max \|Δlogit\| 7.8e-5, argmax identical; greedy text identical to HF `generate()` |
| onnxsim | 3258 → 3207 nodes (MatMul+Add → 18 Gemm, 49 Gather folded), ~15 s |
| Simplified vs. raw under ONNX Runtime | bit-identical logits; same speed (~35 tok/s) |

## Experience notes: what got in the way

**Export (PyTorch side)**
- `torch.onnx.export(..., dynamo=True)` with a `forward(self, a, b, c, *states)`
  signature: `dynamic_shapes` must mirror the *nested* structure
  `(None, None, None, (spec, spec, ...))`, not a flat 51-entry tuple; the flat form
  fails with "`inputs` has 4 elements, but `dynamic_shapes` has 51 elements".
- The reference model is written for training/prefill, not export, so the wrapper
  re-expresses a few ops with plain tensor math rather than relying on exporter
  coverage: `torch.searchsorted` (n-gram key lookup → `(keys < q).sum()` over the
  sorted key bank, exact and cheap at 163K keys), `Tensor.unfold` (short conv →
  concat + multiply), `scaled_dot_product_attention(enable_gqa=True)` (→ explicit
  `repeat_interleave` + softmax), `F.rms_norm`, and the per-token Python loop of
  the DeltaNet recurrence (→ a single step). These were rewritten preemptively;
  whether today's exporter handles the originals was not tested.

**Simplify (onnxsim side)**
- **Bug, fixed alongside this example:** the output is >100 MB, so onnxsim saves
  it as `<out>.onnx` + `<out>.onnx.data` (the default `--external-data-threshold`).
  The code that removes a stale `.data` file before saving looked for it relative
  to the *current directory*, not next to the output, and `onnx.save` appends to
  an existing data file. Re-running `onnxsim in.onnx some/dir/out.onnx` from
  another directory therefore grew `out.onnx.data` by a full extra copy of the
  weights each time (405 MB → 810 MB here), and could delete an unrelated
  same-named file in the current directory. Fixed in `onnx_simplifier.py`
  (`_save_as_external_data`), with regression tests for both the CLI and
  `simplify(output_path=...)`.
- The switch to external data is silent: a 399 MB single-file input comes out as
  a 2 MB `.onnx` plus a 405 MB `.data`, which looks broken at first glance. Pass
  `--external-data-threshold 2GB` to keep a single file.
- The "model contains Tile/ConstantOfShape/Expand ops ... can make the simplified
  model much larger" warning fires; here growth was modest (380 → 388 MiB of
  initializers).
- Nothing else needed a workaround: default (random) input fill works despite the
  int64 token/position inputs, and the dynamic KV length survives simplification.
- Building onnxsim from source takes ~20 min on 4 cores even with
  `ONNXSIM_NON_CORE_FEATURES=0`, and needs `git submodule update --init --recursive`
  first.
