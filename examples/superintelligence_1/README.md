# Superintelligence-1 → ONNX → onnxsim → ONNX Runtime

Export [`plasmova/Superintelligence-1`](https://huggingface.co/plasmova/Superintelligence-1)
([source](https://github.com/CyberTofue/Superintelligence-1), Apache-2.0, 72.9M
parameters) to ONNX with `torch.onnx.export(dynamo=True)`, simplify it with
onnxsim, and generate text on CPU with ONNX Runtime.

## Run it

```bash
pip install torch transformers onnxscript onnx onnxsim onnxruntime tokenizers huggingface_hub
hf download plasmova/Superintelligence-1 --revision ba4ae3a5e9423f31fd2fe5d1c654ce124374acce --local-dir si1
python export.py si1 onnx
python simplify_and_check.py si1 onnx onnx_sim
python generate.py onnx_sim si1/tokenizer.json "What is 48 + 24 / 2?"
```

`export.py` runs the model's own `modeling_reasoning_lm.py`
(`trust_remote_code=True`); read it first if you don't trust the checkpoint.

## The four graphs

The model is exported as it is, with no wrapper. Its `forward` branches on
whether there is a single token and whether a length exceeds the 1024-token
sliding window, so each graph covers one side of those branches:

| Graph | New tokens | Cached tokens |
| :--- | :--- | :--- |
| `prefill` | 2–1024 | none |
| `decode` | 1 | 1–1023 |
| `prefill_long` | 1025–2048 | none |
| `decode_long` | 1 | 1024–2047 |

The first two are enough for up to 1024 tokens in total. `generate.py` picks the
graph from the lengths. Each file holds its own copy of the weights.

## Results

With torch 2.16, transformers 5.27, onnxsim 0.9.0 and ONNX Runtime 1.32 on CPU,
logits and cache outputs of all four graphs, before and after onnxsim, match
PyTorch at the ends and middle of each range.

## Experience notes

What was tried, with the versions above unless noted.

| Method | Outcome |
| :--- | :--- |
| `onnxsim.export_causal_lm_static_cache` | Fails: `torch.export` cannot guard on the `T == 1` branch in `forward`. |
| TorchScript `torch.onnx.export` (`dynamo=False`) of `forward` | Fails: `scaled_dot_product_attention` with `enable_gqa=True` is not supported. |
| TorchScript export of a custom wrapper that rebuilds the masks and expands the key/value heads | Works as a single graph for every length, but repeats the model's `forward` in the example. Replaced by the export here. |
| `dynamo=True`, one graph with `min=1, max=2048` | **Exports without an error but is wrong past 1024 tokens**: the sliding window is lost. |
| `dynamo=True`, four length ranges | Works. Used here. |
| `optimum-onnx` 0.1.0 (transformers 4.57.6), no config | Fails: `reasoning_lm` is a custom architecture. |
| `optimum-onnx`, config based on Llama's | Fails: it passes `position_ids`, which `forward` does not take. |
| `optimum-onnx`, without `position_ids` | Fails on grouped-query attention (8 query heads, 2 key/value heads). |
| `optimum-onnx`, also with `_SDPA_HAS_GQA = False`, `text-generation` | Works without a KV cache. The result depends on padding in optimum's dummy `attention_mask`, which selects the branch that applies the window. |
| `optimum-onnx`, same, `text-generation-with-past` | Fails: the model silently ignores the `DynamicCache` that optimum passes. |

Lessons:

- A successful export says nothing about lengths on the other side of a branch.
  Compare with PyTorch past every threshold in `forward`.
- onnxsim makes each dynamo file larger (about 297 MB to 364 MB). This matches
  the tied embedding being folded into a second, transposed copy for the output
  layer. `tensor_size_threshold="16MB"` did not change it.
- `generate.py` is plain greedy decoding. Hugging Face `generate` also applies
  the checkpoint's `repetition_penalty=1.05`, so its text can differ.
- Matching PyTorch says nothing about answer quality. The model gets simple
  arithmetic such as the example question wrong.
