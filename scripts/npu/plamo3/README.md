# PLaMo 3 Translate 2B on the Intel NPU (the NPU driver's compiler, no OpenVINO)

`pfnet/plamo-3-translate-2b` translates on the Intel NPU 5020. `plamo3_npu.py` exports each of the 24 decoder layers as
its own graph (`plamo3_onnx.py`'s `build_block`: a block of `--rows` token positions, a static KV cache of
255 slots), plus an int8 LM head. `compile` writes each as OpenVINO IR (`../ov_ir.py`) and has the NPU driver's own
compiler build it through Level Zero (`../zenpu.py`); `run` loads the blobs the same way. Only the driver packages are
needed (`intel-level-zero-npu`, `intel-driver-compiler-npu`), not OpenVINO. Weights are int8 per column, or int4 per
column from GPTQ. The host keeps the embedding table (fp16) and the KV caches, which live in each layer graph's own input
buffers: the prompt goes in 16 tokens per pass, then greedy decoding, one token per pass, until `<|plamo:tag|>` or
`<|plamo:bos|>`. This is also the baseline for moving the model onto our own program generator (`../dpu-probes`).

```sh
python plamo3_npu.py export CHECKPOINT OUT [--rows 16] [--int4 QDIR]  # ~1-4 min, about 5.4 GB peak (weights memory-mapped)
python plamo3_npu.py compile OUT                    # ~1-3 s a graph; 24 layer blobs (96 MB int8, 50 MB int4) and a 265 MB head
TOKENIZER_PYTHON=... python plamo3_npu.py run CHECKPOINT OUT --text "..." --target en --check
```

For `--int4`, QDIR holds per-layer GPTQ codes with one scale per output channel (the only int4 form the NPU compiler
keeps packed; see below):

```sh
plamo3_gptq.py CHECKPOINT QDIR --group 0 --text README.md ... --device cuda   # ~35 s per layer on an RTX 5050
plamo3_gptq.py CHECKPOINT QDIR --group 0 --ids IDS.npy --device cuda --layers 24-23 --head  # the LM head only, ~12 s
```

With `QDIR/head.npz` present, `export` writes the LM head as int4 too (133 MB instead of 265 MB).

`plamo3_npu.py head OUT --rows 4` compiles that head for 4 rows a run (`head_r4.blob`, as `[1, 4, 2560]`: a leading 4
fails to run). `run` (and `../dpu-probes/plamo_decode.py run`) picks it up, and `--spec` then fills a generated token's
pass with prompt-lookup drafts; the output is greedy decoding's, token for token (`../dpu-probes/RESEARCH.md`,
"Speculative passes").

`--medusa` takes the drafts from three Medusa draft heads run inside the LM head's graph (0.2 ms a pass): on the GPL text
40.6 -> 27.6 ms per token (1.47 tokens a pass), 26.1 with `--spec` too; the output is still greedy decoding's. The heads
are trained against the int4 build on a CUDA GPU and built into the head blob:

```sh
python medusa_train.py --gptq QDIR gen gen.jsonl --wiki-ja .. --wiki-en .. --web-ja .. --web-en ..  # ~45 min, RTX 5050
python medusa_train.py --gptq QDIR feats gen.jsonl feats.pt
python medusa_train.py --gptq QDIR train feats.pt heads.npz
python medusa_head.py OUT heads.npz          # OUT/head_med_k3_r4.blob, which run --medusa loads
```

(`../dpu-probes/RESEARCH.md`, "draft heads in the LM head").

`plamo3_onnx.py`, `plamo3_reference.py`, `llm_reference.py` and `plamo3_gptq.py` live here; they were in `scripts/axera`
until that directory moved to nfcxx without them.

`TOKENIZER_PYTHON` is a Python with `numba` and `transformers` (for the checkpoint's `tokenization_plamo.py`). `--check`
runs the float32 numpy reference (`plamo3_reference.py`) once over the prompt and the output, one layer's weights at a time.

## Measured (NPU 5020, 6 GB host, 2026-12-06)

| weights, rows per pass | prompt (62 tokens) | ms per generated token | the paragraph below (62 in, 50 out) |
|---|---|---|---|
| int8, 1 | 4.5 s | 70-72 | 8.1 s |
| int8, 16 | 0.48-0.54 s | 78 | 4.4 s |
| int4 GPTQ, 16 | 0.37 s | 53 | 3.0 s |
| int4 GPTQ, 16, without OpenVINO (Level Zero) | 0.32 s | 49 | 2.8 s |
| the same with an int4 GPTQ LM head | 0.30 s | 46 | 2.6 s |

The first three rows ran through OpenVINO (compile and inference); int8 rows are two runs each on an idle host,
alternating; int4 one run (with turbo; the clock barely matters here). A pass of 16 rows costs about 7 ms more than a
pass of one, so 16 rows win unless the output is about nine times the prompt.

**Without OpenVINO** the blobs are the same: compiled from `ov_ir.py`'s IR by the driver, the int8 and int4 layer graphs
and the head give bit-equal outputs to OpenVINO's blobs on random inputs, and the blobs differ from them in 11 bytes of
the ELF header area, plus the metadata OpenVINO appends. The run is a little faster: no OpenVINO tensors or infer
request per layer, and the KV cache stays in the graphs' input buffers instead of being passed in every pass. Accuracy
is unchanged (49 of 50 greedy tokens and the same logit errors as below).

**int4 LM head** (GPTQ on the final norm's outputs, one scale per vocabulary row): the head's launch halves (about 6 to
3 ms), so 46 ms per token. The translations stay word for word the same as with the int8 head, and the greedy agreement
with the float reference too (paragraph 49 of 50, the Japanese sentence 11 of 11, an English sentence into Japanese 21
of 22 with either head); the logit error grows, paragraph median 0.117 -> 0.175, worst 0.264 -> 0.352, and one step of
the en->ja sentence reaches 0.66 (0.20 with the int8 head) without changing its token.

Against the float32 reference, int4 with 16 rows:

| input | output | reference greedy = NPU | logit error, median (worst) |
|---|---|---|---|
| 会議は来週の月曜日に変更されました。 | The meeting has been rescheduled for next Monday. | 11 of 11 | 0.135 (0.243) |
| an English sentence (en→ja) | NPUがデコーダ層を処理し、ホストがキーバリューキャッシュと埋め込みテーブルを保持する。 (the reference: 保持します) | 19 of 20 | 0.138 (0.211) |
| the three-sentence paragraph | the same as the reference but "since" for "due to" | 49 of 50 | 0.117 (0.264) |

int8, one row per pass:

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

So only per-column int4 pays (`w4_probe.py`, compiled and run without OpenVINO now), and per-column
round-to-nearest int4 is poor on PLaMo. GPTQ with one scale per output channel
(`plamo3_gptq.py --group 0`) brings each matrix's output within 2-9 % of the float weights' on calibration text, about a
third of round-to-nearest's error; a layer becomes 50 MB and 2.0 ms instead of 96 MB and 3.0 ms.

**A pitfall on the way:** INT4 initializers need opset 21, and raising the layer graphs' opset from 17 to 21 by changing the
number broke every RMSNorm: from opset 18 `ReduceMean` takes its axes as an input, an axes attribute is ignored and the mean
goes over every axis (and `Split` without sizes needs `num_outputs`). The first int4 run produced garbage with the weights
exactly right; OpenVINO's CPU gave the same wrong answer, which pointed at the graph. `to_opset21()` now converts both ops
(and `ov_ir.py` reads ReduceMean's axes from either place).

## Several texts at once (`../dpu-probes/plamo_batch.py`)

A pass costs about the same whatever its rows hold, and decoding one text fills one row. `plamo_batch.py` fills the
rest with other texts: every row has its own sequence, position and cache slot, and the mask gives each row the slots
its own sequence wrote plus the earlier rows of that sequence in the block. Generating sequences get one row each;
sequences still reading their prompt fill the rows left over. The prompt template's first tokens are fed once, and
every sequence sees them. Each text's tokens are the ones it gets alone. The logits differ only by fp16 summation
order: keys sit in other slots, and the same keys in reversed slot order move a logit by up to 0.11.

It runs on either kind of build: our programs (`plamo_decode.py build`, 4 rows a pass, 1020 shared slots) or an
export of this script with its head compiled for as many rows (`Npu.feed_rows`: the mask is a full input there):

```sh
python plamo3_npu.py export CHECKPOINT OUT --rows 32 --cache-len 1024 --int4 QDIR && python plamo3_npu.py compile OUT \
  && python plamo3_npu.py head OUT --rows 32
TOKENIZER_PYTHON=... python ../dpu-probes/plamo_batch.py CHECKPOINT OUT - --text-file F --active 32 [--sentences]
```

F has one text a line; `--sentences` translates each line's sentences apart and joins them again. A sequence is
admitted when its prompt, plus as many generated tokens, fits the free slots; if a pass finds too few slots, the last
sequence admitted starts over later.

32 Japanese sentences into English (863 prompt and 492 generated tokens; int4 GPTQ layers and head; best of two
runs; every batched run gives every text the tokens it gets alone):

| build | rows a pass | texts at a time | passes | seconds | generated tokens/s | ms a pass |
|---|---|---|---|---|---|---|
| ours (`c-i4w`, the fastest single text) | 4 | 1 | 633 | 24.7 | 19.9 | 39.1 |
| ours | 4 | 4 | 290 | 11.7 | 42.0 | 40.4 |
| compiler's, 1024 slots | 16 | 16 | 84 | 5.6 | 87.4 | 67.0 |
| compiler's, 1024 slots | 32 | 32 | 49 | 3.9 | 126.4 | 79.5 |
| compiler's, 1024 slots | 64 | 64 | 38 | 4.8 | 103.0 | 126 |

One compiler-made int4 layer (layer 0, median launch time) costs 2.6 ms at 16 rows with 255 slots, 3.1 ms with 1024
slots and 4.2 ms with 2048. With 1024 slots it is 3.1 ms at 16 rows, 3.4 ms at 32 and 5.1 ms at 64. Our programs
cannot take more rows: at 8 rows, gate|up (320 KB) has no room left on chip.

The same 32 sentences as an 8-paragraph document: one paragraph at a time on our programs (`plamo_decode.py run`,
444 generated tokens) takes 23.6 s. Sentence by sentence, 32 at a time on the 32-row build, it takes 3.9 s, six times
faster, and the English is as good. In the one paragraph-mode slip, a photo "he took" (the source has no "he"), the
sentence mode has "you've taken".

## Against plamo-translate-desktop (llama.cpp), and the GGUF's weights on the NPU

[plamo-translate-desktop](https://github.com/tanakh/plamo-translate-desktop) v0.6.0 runs PFN's GGUF files through
llama.cpp. Its own headless CLI (`crates/engine/examples/translate.rs`, built from the v0.6.0 tag) ran next to the
release's libraries and `plamo-3-translate-2b-Q4_K_M.gguf`. For its NPU device, h8 got llama.cpp's OpenVINO backend,
built from the source the app pins against h8's OpenVINO 2026.5 (the app ships that backend for Windows only).

**Speed on h8** (the 8-paragraph document above, Japanese to English, generated tokens a second, second run):

| engine | device | load | total | generated tokens/s |
|---|---|---|---|---|
| the app (llama.cpp, Q4_K_M) | CPU, 5 threads | 2.5 s | 30 s | 19.5 |
| the app | iGPU, Vulkan | 2.1 s | 148 s | 3.1 |
| the app | NPU, OpenVINO | 26 s | 119 s | 6.1 |
| ours, one paragraph at a time | NPU | 2.4 s | 23.6 s | about 25 |
| ours, 32 sentences at a time | NPU | 3 s | 3.9 s | 126 |

**Quality**: the first 200 sentences of FLORES-200 devtest, each translated on its own (the app with `--history-tokens 0`;
the app's prompt is ours when no source language is given), chrF++ and BLEU (sacrebleu; `ja-mecab` for Japanese)
against the references, and chrF++ against the outputs of the unquantized model run by llama.cpp (BF16) and by PFN's own
model code (transformers, float32, greedy):

| system | ja→en chrF++ | BLEU | ≈ llama.cpp BF16 | ≈ PFN fp32 | en→ja chrF++ | BLEU | ≈ llama.cpp BF16 | ≈ PFN fp32 |
|---|---|---|---|---|---|---|---|---|
| PFN's model code, float32 | 58.43 | 30.82 | 83.4 | 100 | 34.39 | 36.81 | 56.4 | 100 |
| llama.cpp, BF16 | 58.71 | 31.27 | 100 | 83.3 | 35.53 | 38.69 | 100 | 57.7 |
| llama.cpp, Q4_K_M (the app) | 58.56 | 31.22 | 97.5 | 83.1 | 35.27 | 38.28 | 91.5 | 57.6 |
| NPU, int8 of the original weights | 58.23 | 30.54 | 83.6 | 99.3 | 34.29 | 36.77 | 56.2 | 97.6 |
| NPU, int8 of the Q4_K_M GGUF's weights | 58.17 | 30.66 | 83.9 | 96.5 | 34.08 | 36.50 | 56.0 | 89.9 |
| NPU, int4 GPTQ (the builds above) | 57.34 | 28.64 | 82.9 | 87.1 | 34.04 | 36.31 | 57.1 | 66.4 |

(NPU rows: the 32-row builds, `plamo_batch.py --active 32`; speeds on these 200 sentences, generated tokens a second:
int4 147-153, int8 103-108.)

- **Our NPU programs follow PFN's model:** int8 of the original weights scores chrF++ 99.3 (ja→en) and 97.6 (en→ja)
  against the float32 reference's output, and the reference's scores against FLORES within 0.2.
- **llama.cpp computes PLaMo 3 differently:** its BF16 scores only 83 / 58 chrF++ against PFN's float32, more than any
  quantization here moves it (its CPU and Vulkan backends agree to 99.8 %). Tokenization is the same
  (`llama-tokenize` gives PFN's tokenizer's ids). Its output happens to score higher here (en→ja +1.1 chrF++).
- **The GGUF's weights on the NPU** (`gguf_to_checkpoint.py`, then `export` as int8): Q4_K_M costs 0.06 (ja→en) and 0.2 (en→ja) chrF++ against
  int8 of the original weights at the same speed. The NPU has no fast form of Q4_K/Q6_K's groups, so they run as int8.
- **Our int4 GPTQ** costs 1.1 chrF++ / 2.2 BLEU ja→en and 0.35 / 0.5 en→ja against float32, for 40 % more speed than
  int8.
- **The prompts lacked `<|plamo:bos|>`:** the checkpoint's tokenizer does not add it, although its config asks to.
  The model card's format and llama.cpp start with it, and now ours do (`BOS`): +0.1-0.6 chrF++, up to +1.2 BLEU.

## What our own generator would need

Linear layers here are decode-time matrix-vector products. The MLP blocks of `../dpu-probes/mlp_block.py` cover the matmul
form but assume every weight block fits the 2 MB on-chip memory; PLaMo's are 5 to 100 MB, so weights must stream through
in pieces. RMSNorm (six per layer, counting q and k), RoPE, Softmax and SiLU run on SHAVE, which we do not generate yet.
