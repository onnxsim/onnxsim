# PLaMo 3 Translate 2B on the Intel NPU (OpenVINO's compiler, baseline)

`pfnet/plamo-3-translate-2b` translates on the Intel NPU 5020, one token per step. `plamo3_npu.py` exports each of the 24
decoder layers as its own graph (`scripts/axera/plamo3_onnx.py`'s `build_chunk`: one token, a static KV cache of 255
slots, int8 per-column weights), plus an int8 LM head, and compiles them with OpenVINO for the NPU. The host keeps the
embedding table (fp16) and the KV caches and runs the steps: the prompt token by token, then greedy decoding until
`<|plamo:tag|>` or `<|plamo:bos|>`. This is the baseline for moving the model onto our own program generator
(`../dpu-probes`).

```sh
python plamo3_npu.py export CHECKPOINT OUT          # ~1 min, about 5 GB peak memory (weights are memory-mapped)
python plamo3_npu.py compile OUT                    # ~40 s; 24 x 96 MB layer blobs and a 265 MB head
TOKENIZER_PYTHON=... python plamo3_npu.py run CHECKPOINT OUT --text "..." --target en --check
```

`TOKENIZER_PYTHON` is a Python with `numba` and `transformers` (for the checkpoint's `tokenization_plamo.py`). `--check`
runs the float32 numpy reference (`plamo3_reference.py`) once over the prompt and the output, one layer's weights at a time.

## Measured (NPU 5020, 6 GB host, 2026-12-06)

| input | output | ms/token, generation (prompt) | reference greedy = NPU | logit error, median (worst) |
|---|---|---|---|---|
| 会議は来週の月曜日に変更されました。 (ja→en, turbo) | The meeting has been rescheduled for next Monday. | 70 (78) | 11 of 11 | 0.0072 (0.0175) |
| an English sentence (en→ja, turbo) | NPUがデコーダ層を処理し、ホストがキーバリューキャッシュと埋め込みテーブルを保持します。 | 72 (76) | 20 of 20 | 0.0090 (0.0134) |
| a three-sentence Japanese paragraph (ja→en, default clock) | 50 tokens, a faithful translation | 74 (83) | 50 of 50 | 0.0082 (0.0138) |

Logit error is max |NPU - reference| / max |reference| of each step's logits. About 14 tokens/s; the NPU's layer launches
are 67-71 ms of each step, the LM head about 6 ms.

**It is weight-bandwidth bound.** Every step reads all weights once: 96 MB per layer in about 2.8 ms and the 265 MB head in
about 6 ms, both near 35-45 GB/s. Turbo does not change it. A single [2560 x 20480] matmul (`w4_probe.py`, three runs) gave:

| weights | blob | median launch |
|---|---|---|
| int8, per column | 50.5 MB | 1.2-1.5 ms |
| int4, per column | 25.4 MB | 0.82-0.91 ms |
| int4, groups of 128 rows | 91 MB (expanded by the compiler) | 2.1 ms |

So int4 per column would save about a third, but per-column int4 lost a lot of accuracy on PLaMo before (the group-wise
GPTQ weights of `scripts/axera/plamo3_gptq.py` fixed that), and OpenVINO's NPU compile expands group-wise int4.

## What our own generator would need

Linear layers here are decode-time matrix-vector products. The MLP blocks of `../dpu-probes/mlp_block.py` cover the matmul
form but assume every weight block fits the 2 MB on-chip memory; PLaMo's are 5 to 100 MB, so weights must stream through
in pieces. RMSNorm (six per layer, counting q and k), RoPE, Softmax and SiLU run on SHAVE, which we do not generate yet.
