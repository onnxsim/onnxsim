# Qwen3 on a Hexagon cDSP through onnx-remote (Radxa Dragon Q8B, V68)

`Qwen/Qwen3-1.7B` decodes on the cDSP of a Radxa Dragon Q8B (SC8280XP, Hexagon V68, Linux). The pipeline is the same as
`../plamo3`. The decoder layers become row-block ONNX programs, each a group of layers over a block of 32 token positions,
with the KV caches kept on the DSP. The tinygrad fork's `examples/dsp_graph_onnx.py` compiles them (`../onnx_remote/compile_v69.sh`,
`HEXAGON_ARCH=v68`) and `onnx-remote-hexagon-worker` runs them. The host keeps the embedding, the final norm and the tied LM head.

```sh
export_blocks.py CHECKPOINT blk --chunk 7 --terms 2 --fuse-terms      # 4 programs x 7 layers, two int4 terms per matrix
compile_blocks.sh blk tghx       # needs TINYGRAD_ROOT (onnxsim/tinygrad), HEXAGON_SDK_ROOT, HEXAGON_TOOLCHAIN (.../Tools)
run_q8b.py CHECKPOINT tghx --prompt "The capital of France is" --max-new 20 --profile
run_q8b.py CHECKPOINT tghx --eval-text held_out.txt                     # top-1 agreement and perplexity against fp32
```

- `export_blocks.py`: layer matrices are group-wise int4, with 128 input rows per scale (`plamo3_onnx._qconst4_grouped`'s
  form, which the fork lowers to its HMX int4 GEMM with `ONNX_Q4_HMX=1`). `--terms 2` adds a second int4 matrix that quantizes
  the first one's residual. `--fuse-terms` makes the terms one GEMM: `[x, x]` times their codes stacked along K, the same sum
  with one output instead of two (not `down_proj`: its stacked K, 12288, is over the int4 kernel's 10240). `--terms 0` keeps
  fp32 weights. `--qdir` takes precomputed codes from `gptq.py`.
- `gptq.py`: GPTQ codes in the same format, from `../../../axera/plamo3_gptq.gptq_int4_group` on the fp32 reference's
  activations.
- `run_q8b.py`: greedy decoding with `../plamo3/run_phone_spec.py`'s loop, one chained `run_compiled` request per pass and
  prompt-lookup drafts (`--max-drafts`, default 8; each draft costs a row of the host LM head). Artifact ids carry a content
  hash, because the worker treats an already-loaded id as attached.

## The worker on the Q8B

The board runs Linux, so the worker is built natively. Generate the FastRPC stub on the host with the SDK's `qaic` from the
fork's `tg_graph.idl` (as `../openpilot_v65/build_worker.sh` does), copy it and the SDK's `incs/` to the board, then build:

```sh
gcc -O2 -c -I. -Iincs -Iincs/stddef tg_graph_stub.c
g++ -std=c++17 -O2 -I. -Iincs -Iincs/stddef -o onnx-remote-hexagon-worker remote_hexagon_worker.cpp remote_transport.cpp \
  tg_graph_stub.o -lcdsprpc
onnx-remote-hexagon-worker --port 39520 --cache-dir ~/onnx-remote/cache    # all interfaces, no authentication: a private network only
```

Killing the worker does not free the DSP heap its programs grew. About 1 GB per build stays used until a reboot, and later
loads then fail with `fastrpc-cb ... failed to allocate buffer` in dmesg. Restart it only after a reboot. A fresh board holds
the two-term model (about 1.5 GB) resident.

## Measured (2026-12-06)

Qwen3-1.7B, 32-row passes, a cache of 256 slots, a 224-token held-out text (fp32 perplexity 4.654):

| weights | programs | s/token greedy / speculative | device per pass | top-1 vs fp32 | perplexity |
|---|---|---|---|---|---|
| int4, one term | 7 x 4 layers | 0.28 / - | 0.246 s | 74.1% | 7.69 |
| int4, GPTQ (8k calibration tokens) | 7 x 4 | 0.28 / - | 0.246 s | 76.8% | 7.49 |
| int4, two terms | 7 x 4 | 0.400 / 0.325 | 0.363 s | 97.8% | 4.668 |
| int4, two terms, threaded int4 GEMM (onnxsim/tinygrad#19) | 4 x 7 | 0.254 / 0.221 | 0.220 s | 97.8% | 4.666 |
| the same, vector RoPE, fused terms (`--fuse-terms`) | 4 x 7 | 0.237 / 0.191 | 0.195 s | 97.8% | 4.667 |
| the same, qf32 barriers the scheduler can interleave | 4 x 7 | 0.235 / 0.185 | 0.193 s | 97.8% | 4.667 |
| the same, one kept connection, no ssh tunnel | 4 x 7 | **0.225 / 0.18** | 0.193 s | 97.8% | 4.667 |

Single-term attempts on the host's teacher-forced metric, which reproduces the device numbers above. Only the two-term
weights come close to fp32:

| one int4 term from | top-1 vs fp32 | perplexity |
|---|---|---|
| round to nearest | 74.1% | 7.70 |
| GPTQ | 76.8% | 7.49 |
| AWQ scales (`awq.py`), round to nearest | 82.6% | 5.68 |
| AWQ scales, then GPTQ (`gptq.py --weights-dir`) | 79.5% | 7.06 |
| (AWQ scales, two terms) | 98.2% | 4.763 |

A second term on only some matrices does not help either: the best mixes stay at 86-88% top-1, so the error is spread over all
of them. `awq.py` folds its per-channel scales into the RMSNorm gains, the `v_proj` rows and the `up_proj` rows, so the graph
and the kernel are unchanged (`export_blocks.py --weights-dir`).

The device output matches onnxruntime on the same graph (max relative difference 5e-4), so all the error is quantization.
Layers 2 and 27 and the `down_proj` matrices are the most sensitive to int4. Speculative decoding produced the same tokens as
greedy decoding. The speculative numbers are for a Python prompt that repeats its own text.

Where the time went, and what changed it:

- The int4 GEMM was bound by DDR latency, not by the HMX. Its two small `l2fetch`es per group replaced each other. With one
  prefetch box per column block, and the int4 unpacking and the per-group scale-and-sum spread over the DSP thread pool, the
  GEMMs reach 9-11 GB/s of codes (32x6144x2048: 905 -> 564 us).
- RoPE and the q/k norm run on `[rows, heads, hd]`, before the transpose to heads. After the transpose, the q kernel compiled
  to scalar code (994 -> 373 us per layer).
- The q RoPE was scalar code even on `[rows, heads, hd]` (350 us per layer). The rotate-half's `Concat` masks its two halves,
  and the fork upcast them as lanes i and i + 64 of one vector, with the rows as 8 KB-strided gathers for the rest. With
  `HVX_EW_DROP_MASKED=1` (in `compile_blocks.sh`) the halves stay a loop and each is one whole-vector select: 6 us per layer.
- Fused terms (`--fuse-terms`) make the int4 GEMMs 5.1 -> 4.5 ms per layer: a K of 4096 streams the weights at 12 GB/s where
  2048 got 10. The SwiGLU kernel reads half as much but stays at about 240 us: its fp32 exp and reciprocal are the cost.
- Those were one instruction per packet. The fork forces a computed float to IEEE sf before a multiply with an empty asm
  statement, and Hexagon's scheduler treats inline asm as a boundary, so the four 32-lane chains of a 128-lane exp ran one
  after another. With the barrier an integer identity on the bits (`vor`, onnxsim/tinygrad#19) they interleave: SwiGLU
  230 -> 180 us, the softmax exp 130 -> 60 us per layer, outputs bit-identical. (`-mllvm -hexagon-sched-inline-asm` would
  be the direct fix, but it trips an assertion in hexagon-clang 19's packetizer.)
- Each program run costs about 3 ms of fixed time, measured noisy at 1.4-3 ms for one layer. Keeping VTCM and the HMX
  acquired across runs did not change it, and neither did a DCVS performance vote (TURBO or MAX corner). Going
  from 7 programs of 4 layers to 4 programs of 7 layers saves about 20 ms per pass. Each 7-layer program is 379 MB, under the
  512 MB wire cap.
- The other kernels are about 2.2 ms per layer. A third of that is copies around attention: the `Concat` of cache and block
  (K transposed for the scores, 213 us; V, 147 us) and the cache write. Writing the block into the caches first and
  attending over them made it slower (other kernels 2.3 -> 4.0 ms per layer). The updated caches are also graph outputs,
  and tinygrad does not compute them once. It fuses the update into each consumer: the transposed K pack became 1.1 ms and
  the V write left the HMX. Scores computed transposed (`K @ q^T`) were slower still (5.2 ms).
- KV caches in fp16 (in-place fp16 state on the DSP) made the V `Concat` 150 -> 101 us and the cache writes 55 -> 37 us, but
  the transposed K `Concat` 230 -> 870-1140 us: the fork's transpose works on fp32 lanes, and fp16 rows came through as
  half-register vectors widened lane by lane. Not used until that transpose handles fp16; fp16 attention MatMuls are worse
  (the HMX lowering takes FLOAT MatMuls only). A 64 x 64 fp16 transpose tile (one register per row) doesn't fit the 288 cache
  + block positions either, and a single fp16 graph output isn't supported by the compiler.
- Streaming the int4 weights with the cDSP's user DMA engine did not help. One thread streams 16 MB at 6.4 GB/s with plain HVX
  loads, 20 GB/s with `l2fetch`, 22 GB/s by user DMA into DDR and 28 GB/s by user DMA into VTCM. Stage-dropped GEMM builds point
  at delivery: without the int4 expansion or without the HMX MACs the time barely moves, and without the prefetch it grows
  50%. Copying each column block's codes into VTCM, three blocks ahead, made the four GEMM shapes 4-20% faster alone, but the
  whole model is unchanged (0.195 s per pass against 0.193), so the fork keeps `l2fetch`. Pitfalls: a copy whose source or
  VTCM destination page the core had not touched yet never completed (the engine translates through the core's TLB), and
  the descriptor's cache-bypass bits killed the DSP process.
- A K cache kept transposed (`[nkv, hd, C]`) fused RoPE with a transposed store into a kernel with a 605 KB stack frame.
  That overruns the 192 KB pool-thread stack and kills the DSP process: `tg_graph_run failed: 78`, then 39 for every
  program until a reboot. The fork's compile now rejects kernels with frames over 160 KB.
- The host reaches the worker straight over Tailscale (`run_q8b.py --host <board's tailnet address>`). `run_q8b.py` keeps one
  connection for all passes (`onnx_remote_client.Client(keepalive=True)`; the hexagon worker serves several requests per
  connection). A new connection per pass restarted TCP slow start for each ~0.6 MB exchange: transfer per pass 30 ms
  direct, 20 ms through an `ssh -L` tunnel (whose own connection stays warm), 10 ms with the kept connection.
- Check that the Tailscale path is direct (`tailscale status`). Through a DERP relay, the transfer per pass went from
  0.02 s to 0.36 s.
