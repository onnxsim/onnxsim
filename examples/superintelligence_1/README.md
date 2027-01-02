# Superintelligence-1 → ONNX → onnxsim → ONNX Runtime

Export [`plasmova/Superintelligence-1`](https://huggingface.co/plasmova/Superintelligence-1)
([source](https://github.com/CyberTofue/Superintelligence-1), Apache-2.0, 72.9M
parameters) to ONNX, simplify it with onnxsim, and generate text on CPU with
ONNX Runtime.

## Run it

```bash
pip install torch transformers onnx onnxsim onnxruntime tokenizers huggingface_hub
hf download plasmova/Superintelligence-1 --revision ba4ae3a5e9423f31fd2fe5d1c654ce124374acce --local-dir si1
python export.py si1 si1.onnx
python simplify_and_check.py si1 si1.onnx si1_sim.onnx
python generate.py si1_sim.onnx si1/tokenizer.json "What is 48 + 24 / 2?"
```

`export.py` runs the model's own `modeling_reasoning_lm.py`
(`trust_remote_code=True`); read it first if you don't trust the checkpoint.

## Why not the built-in exporters

- `onnxsim.export_causal_lm_static_cache` fails: the custom `forward` branches on
  the sequence length, which `torch.export` cannot trace.
- A plain TorchScript export of `forward` fails on
  `scaled_dot_product_attention(enable_gqa=True)`.

`export.py` therefore reuses the model's layers and builds the causal and
1024-token sliding-window masks from the input shapes. One graph does both the
prefill (past length 0) and single-token decoding.

## Results

With torch 2.16, transformers 5.27, onnxsim 0.9.0 and ONNX Runtime 1.32 on CPU:

- onnxsim takes the graph from 5121 to 2484 nodes.
- At 16 and 1200 tokens, with and without cached steps, the largest logit
  difference from PyTorch is below 1e-4 and the top token matches everywhere.
- The file is about 360 MB against 292 MB of weights: the tied embedding is
  stored a second time, transposed, for the output layer.

`generate.py` is plain greedy decoding. Hugging Face `generate` also applies the
checkpoint's `repetition_penalty=1.05`, so its text can differ: for the example
question with the boxed-answer instruction, plain greedy answers 36 and
`generate` answers 84. Both are wrong (it is 60), which is the model, not the
export.
