# Metis 113m int8 GEMM optimization notes (updated 2026-12-05)

Card: Axelera Embedded 113m (metis-0:3:0), 800 MHz, mvm=100%, 8.5 W limit, Voyager SDK 1.9.0 venv.
Scripts: ~/layerprof/fused.py (hand-written fused datapath, all modes below), micro.py (atomic ops),
ddr.py (host-input vs on-card DDR), pipe_unroll.py (old baseline).

## Result ladder (end-to-end, host numpy in -> numpy out, all bit-exact vs host int reference)
| config | per call | TOPS |
|---|---|---|
| pipe_unroll baseline 1024x512x512 (atomic ops, weights as input) | ~1.9 ms | 0.29 |
| fused datapath, weights as input, 1 thread | ~3.1 ms (noisy) | ~0.35 |
| + weights as A.alloc_constant (on-card), 1 thread | 1.15-1.85 ms | 0.3-0.47 |
| + 4 threads x 4 connections (one sub-device each) | 0.41 ms | 1.32 |
| K=N=1024, 4 threads | 1.0 ms | 2.15 |
| 8 chained 512x512 layers on-card, M=1024, 4 threads | 0.48 ms | 8.95 |
| 16 chained layers, M=2048, 4 threads | 1.07 ms | 16.0 |
| 32 layers (8 MiB weights, constants in card DDR), M=2048, 4 threads | 1.50 ms | 22.9 |
| 64 layers (16 MiB), M=2048, 4 threads | 2.35 ms | 29.2 |
| 128 layers (32 MiB), M=2048, 4 threads | 3.83 ms | **35.9** |
| 32 layers K=N=1024 (32 MiB), M=1024, 4 threads | 2.72 ms | 25.3 |

## Where the time goes
- Device kernels are tiny: axdevice trace --alog-level I:wrn then --alog I --peek shows
  "[M] ai_core_kernel_N <cycles>" / "[B] Megakernel took <cycles>": ~28k-40k / ~55k-65k cycles (~70 us)
  for 1024x512x512, while the host sees 1-2 ms per call.
- Host-trace "krn" includes the PCIe transfer of input/output DDR buffers (inp/out fields are only
  host-side staging). Card link is PCIe Gen3 x2 (supports x4): host-input reads ~1.7 GB/s vs on-card
  DDR ~18 GB/s (ddr.py). Near-empty program floor ~0.82 ms per call.
- Weights passed as an input cost far more than their size suggests; A.alloc_constant puts them in an
  L2 constant pool (model.json "l2_constant"). Pool of 4 MiB loads; 8 MiB -> "Failed to create executor".
- Overlap comes from threads: run_async -> AXR_ERROR_NOT_IMPLEMENTED; double_buffer=1 gives nothing.
  Open one ctx.device_connect(None, 1) per thread (each reserves a different core) and call run().

## Multi-core in ONE program (A.AICore shards)
- Must pass num_sub_devices=NC to BOTH device_connect and load_model_instance. With
  num_sub_devices=1 (and aipu_cores=4) all 4 per-core kernels ran serially on core 0 (core-0 log shows
  ai_core_kernel_0..3), which is why 4 cores looked like "no gain" (4.65 ms). With num_sub_devices=4:
  1.88 ms. Still worse than 4 independent 1-core connections in threads.

## Gotchas
- pipe_unroll default mode (A.waits on copy ids) fails compile ("DMA POLL ... no matching pending START").
- "manifest.json not found" message is harmless.
- DEVICE_LOST (dmesg "IRQ MSI timeout"): unused L1 buffer; A.barrier inside A.AICore.
  Recover: axdevice --reload-firmware.
- DPU literal must be cast to float18x64. AxScript is SSA: one name per load_imc result.
- L1 4 MiB/core: s + o + full weight copy must fit (2048x2048 weights do not).
- Kernel time varies build to build by 10-50%; compare within one build (REP slope) or repeat.

## Weights > 4 MiB (2026-12-05)
- AltoConfig(enable_llm_support=True) (or memory_constraints={"global.l2": <bytes>}) puts the constant
  pool in card DDR (model.json "ddr_constant", memory "ddr"). fused.py: CFG='{"enable_llm_support": true}'.
  Same speed as the L2 pool at 16 layers (15.9 vs 16.0 TOPS); 128 layers / 32 MiB load fine.
- aipu_cores=4 on a 1-core model does NOT enlarge the L2 pool (still "Failed to create executor").

## Device-side cost model (DEVLOG=1 in fused.py: ctx.device_clear_log/peek_log on aicore0)
- Per 2048x512x512 layer: ~79.5k cycles; with the same weights reused (WSHARE=1) ~71k, so the weight
  DDR->L1 + IMC program is ~8k cycles/layer. Prefetching the next layer's weights (PREFETCH=1/2) changes
  nothing: the compiler already schedules it; IMC programming cannot overlap MVM execution.
- Datapath per output row: ~9-10 cycles floor for <=16 64x64 tiles, ~35 cycles for 64 tiles (K=N=512)
  => ~2 tiles/cycle (~8k MAC/cycle, ~13 TOPS/core, ~52 TOPS chip). The SDK perf model
  (calc_mvm_exe_cycles) assumes 8 cycles/row (8 tiles/cycle, the 214 TOPS spec); not reached, and not
  explained by clock (800 MHz), mvm_utilisation (100%) or thermal throttling (no sysctrl messages).
  Power limit 8.5 W not ruled out (not changed: would need --set-power-limit on the user's card).
- The atex dump (CFG='{"emit_atex_artifacts": true}') shows the schedule is already minimal: one mvmexe
  with loop_iter=M, IFD reads M*KB pwords once, DPU/ODR M*NB. Per-row datapath (DPROW=1) or EPI=cast
  change nothing.
- So 128 layers at 35.9 TOPS is ~75% of the measured ~48 TOPS chip ceiling for 512-wide layers; the rest
  is per-call link transfer (2 MiB in+out at M=2048, ~3 ms/call at ~1 GB/s) and the 8k-cycle weight load.

## Power limit and on-card data (2026-12-05)
The 8.5 W power limit (saved in the axdevice config) was the real MVM cap. powerset.py <W|0> changes it
for the session only (configure_device(..., persist=0)); the saved value stays 8.5 W and was restored.
Per 2048x512x512 layer, device cycles on one core:
| power limit | cycles/layer | same weights reused (WSHARE) |
|---|---|---|
| 8.5 W | 79.5k | 71k |
| 15 W | 62.9k | - |
| off | 28.3k | ~19k (SDK model ideal 16k) |
No thermal warnings in the sysctrl log after 58 s of sustained 4-core load with the limiter off
(slot reports 25 W SlotPowerLimit). No live temperature readout was found.

End-to-end, 4 threads, limiter off, all outputs exact:
| config | TOPS |
|---|---|
| 64 layers M=2048, host input/output (2 MiB/call over PCIe) | 53.0 |
| 128 layers M=2048, host input/output | 67.0 (66.5 sustained 58 s) |
| INCONST=1 OUTROWS=64 (input = DDR constant on card, 64 output rows back), 128 layers | 83.1 |
| same, 64 layers, weights shared (no per-layer reload) | 131.7 |
| same, 64 layers M=3072 | 98.6 |
| same, 64 layers M=3584 | 106.6 |
| 64 layers M=3584 + memory_constraints global.l2=7 MiB (28 layers' weights in L2) | **116.4** |
- With data on card, 4 concurrent cores are bound by card-DDR weight streaming (4 x 256 KiB per layer,
  ~20 GB/s): larger M (more rows per weight load, L1 limit ~M=3584 for 512-wide) and putting part of
  the weights in on-chip L2 (per-model L2 pool caps at ~7 MiB; 8 MiB fails) both help.
- fused.py knobs added: INCONST, OUTROWS, R (calls per thread), DEVLOG, WSHARE, PREFETCH, DPROW, AIPU, CFG.

## Next
- 2026-12-05: power limit set to OFF permanently at the owner's request (axdevice --set-power-limit off,
  saved in ~/.config/axelera/device_config). Revert: axdevice --set-power-limit 8.5
- Move the card to an x4 slot (should roughly double link-bound cases).
- Port a real model block (e.g. a transformer MLP) through this pattern.

## Toward 213 TOPS (2026-12-05)
- Clock is capped at 800 MHz (valid_clock_frequencies 100,200,400,600,700,800), so the MVM ceiling is
  4 cores x 512x512x2 / 8 cycles x 800 MHz = 209.7 TOPS. 213 TOPS is above that ceiling.
- Measured (weights shared, data on card): per 512x512 layer = 8.24 cycles/row + ~3.0k cycles fixed per
  datapath (M=1024: 11.46k, 2048: 19.88k, 3584: 32.54k). Asymptote 204 TOPS; at M=3584 (L1 max) 185 TOPS.
- Independent (unchained) datapaths (REP=64) cost the same: the fixed 3k does not overlap.
- Best end-to-end: WSHARE=1 INCONST=1 OUTROWS=64 LAYERS=256 M=3584, 4 threads: 177.3 TOPS, exact.

## Avoiding the fixed per-layer cost (2026-12-05)
- atex dump: before every layer the compiler waits for the previous ODR to finish, then copies the 256 B
  DPU scale constant (global_const_buffer) DDR->L1 again and polls it. EPI=cast (no constant) cuts the fixed
  cost from ~3.4k to ~0.7k cycles/layer; constants in L2 instead of DDR only gets it to ~3.0k.
- The DPU has no integer shift: X >> 12, A.shift_right, ldexp, q_multiply_shift all fail to compile
  (EPI=expr EXPR=... in fused.py tries arbitrary epilogues). So a requantizing epilogue always costs the
  constant reload per datapath.
- Fix for weight-resident GEMM: RGRID=R makes ONE datapath sweep the same L1 rows R times
  (A.grid(R, M, NB)). In-datapath cost is 8.02 cycles/row (ideal 8).
  | RGRID (M=2048, 4 threads, scale epilogue) | TOPS |
  |---|---|
  | 256 | 125.0 |
  | 2048 | 195.4 |
  | 8192 | **204.3** (97.4% of 209.7 TOPS = 4 x 65536 ops x 800 MHz) |
  All outputs exact. Board 54 C after the run, no MVM throttling.
- Chained layers (each needs the previous output) cannot use this; they stay at ~177 TOPS.

## ResNet50 throughput (2026-12-05, power limit off)
Recompiled torchvision ResNet50 (random weights, speed only) with ~/layerprof/compile_r50.py
NAME MODE CORES RESOURCES BATCH [CompilerConfig JSON]; outputs in ~/layerprof/r50c/. Bench: r50_cores.py
(4 x 1-core instances), r50_dev4.py (device kernel time with 0..3 busy neighbours), r50_sub.py.
| config | 4 inst img/s | 1-core device time |
|---|---|---|
| zoo axm / default recompile (8 MB L2 + 20.4 MB DDR weights) | 1181-1183 | 1.86 ms |
| group_ifdw_tasks=True | ~1225 (+4%) | 1.72 ms |
| use_list_scheduler | 1159 | 1.91 ms |
| + imc_double_buffer_* (needs list scheduler) | 1135 | 2.41 ms |
| input/output_dmabuf | 1155 | 1.88 ms |
- Device time per image rises 1.86 -> 2.6-3.0 ms with 4 cores busy: 20.4 MB DDR weights x 1180 img/s ~ 24 GB/s,
  at the card DDR ceiling. Host gap ~0.7 ms/call on top.
- Runtime L2 arena is ~8 MB per sub-device: resources_used > 0.25 for 1 core fails to load
  ("L2 arena: out of memory"). With num_sub_devices=4 one instance can hold all weights in L2: 472 img/s
  on one core (433 default) -> weights streaming is not the single-core limit; batch-1 IMC reload is.
- Not available in SDK 1.9: batch > 1 ("Only batch sizes of 1 supported"), PIPELINE/COOPERATIVE multicore
  modes ("Unsupported multicore mode"). BATCH mode with batch 1 on 4 cores: 418 img/s.
- MVM utilisation ~8% (4.1 GMAC/image vs 32k MAC/cycle).

## Batched ResNet50 convolutions in AxScript (2026-12-05)
- The ONNX compiler refuses batch > 1. axten.ops.vision.convolution_dpu_chain (readable, Apache-2.0) takes
  a (B, H, W, C/64) int8x64 input: weights are loaded into the IMC once and reused for all B images, with a
  fused DPU epilogue (mul scale -> int8). conv_batch.py B H W CIN COUT K STRIDE runs one layer (DDR in ->
  L1 -> conv -> DDR out), checks it against a numpy reference (exact or off by 1 from float18 ties) and prints
  device cycles per image. r50_shapes.sh sweeps all 23 ResNet50 conv shapes (stem excluded) at B=1 and the
  largest B (<=16) whose in+out fits ~3 MB of L1; results in r50_shapes.out.
- Weighted sum per image (convs only, each layer standalone incl. its DDR copies):
  | stage (input) | B=1 | batched |
  |---|---|---|
  | 56x56 | 1218 us | 1111 us |
  | 28x28 | 715 us | 528 us |
  | 14x14 | 990 us | 434 us |
  | 7x7 | 570 us | 123 us |
  | total | 3493 us | 2196 us |
  Compiled model (whole net, batch 1): 1.86 ms per image alone, 2.6-3.0 ms with 4 cores busy.
- Batching works where weights dominate (layer4 3x3: 102.6k -> 21.6k cycles/image at B=16), but the
  56x56 layers run at 1-5% MVM utilisation and batching does nothing there. (CORRECTION: an earlier line here
  said axol.core.convolution is slower on them; that number came from a script bug that emitted both ops.
  With its fused requantize (qparams) it is 53.9k vs 72.2k cycles on 64->64 3x3, and no better on the 1x1s.)
- A split (compiler for layers 1-2, batched AxScript for 3-4) would move ~400 KB per image across PCIe
  between the two models (~0.4 ms/image), which eats the gain.

## Hand-written batched ResNet50 in AxScript (r50b.py, 2026-12-06)
Random int8 weights; the device output is checked against a numpy model of the DPU's float18 rounding
(all results below exact). Stage B = layer3+layer4+fc+avgpool (input 28x28x512), stage A = stem+maxpool+
layer1+layer2 at batch 1 (STAGE=A).
- Constants > on-chip memory: enable_llm_support made the 40-op compile hang (>2 h). Instead compile normally and
  relabel the .axm's `l2_constant` pool to `"memory": "ddr"` (axm_pool.py; CONST_DDR=1). Loads and runs exact.
  A.alloc_constant(scope=A.DDR) by itself still lands in the l2 constant pool.
- Residual add (binary_dpu_chain) under L1 pressure at B=4 cost 165k cycles/image; written in place over the
  identity buffer (output=identity; INPLACE=1) it is ~33k. Stage B B=4: 3212 -> 1300 us/image, 879 -> 1996 img/s
  with 4 cores. B=8 does not fit: the stride-2 1x1 downsample conv takes its whole batch into L1 and the compiler
  cannot split the batch (same with L2 or DDR activations).
- Stage A is DPU-bound, not MVM-bound: each DPU op costs ~4.5 cycles per output PWORD (dependent ops, one PWORD
  per datapath; a 2nd push into one IFD stream is rejected, so they cannot be interleaved; dpu_ilp.py).
  64->256 1x1 at 56x56: 65k (no chain), 91k (1 step), 141k (2), 191k (3).
- So fewer DPU ops: OFFSET=1 stores post-relu tensors that only feed 1x1 convs as v-128. The int8 clip at -128 is
  then the relu, and +128*sum(w) folds into the next conv's bias. The residual add becomes a bare add.
  Stage A 2730 -> 2138 us.
- Stem: host pads, does a space-to-depth by 2 and packs the 4 horizontal taps into channels (48 of 64), so
  the 7x7 s2 conv is a 4x1 conv. The maxpool's padding is built in: one extra zero row/col in front plus
  indicator channels (127, weight -127) that push border outputs far negative, so relu/clip gives 0 = what a
  zero-padded maxpool sees after relu. Maxpool = axol.atomic.pool MAX (int8 out, L1 in), faster than dwpu_pool.
  stem+maxpool 356 -> 224 us. Stage A now 2007 us/image (1 core), 1077 img/s (4 cores).
- swICR stem (STEM=swicr, default): the host sends the padded image 16 pixels x 4 channels per PWORD
  ((231,16,64) = 236 KB instead of 860 KB), and the chain conv runs it with swicr=True, icr_factor=8, a
  (8,7,2,64,64) packed weight (replica r = output x 8j+r), stride (2,1). The spare 4th channel is the
  maxpool-border indicator. Same device time as the 4x1 column stem (231 us) but stem-only throughput
  1707 -> 3402 img/s; stage A 1077 -> 1227 img/s (4 cores).
- ICR 2 on layer1's 3x3 convs (conv_icr, default ICR_l1=2): stage A 2015 -> 1927 us/image; ICR on layer2's
  3x3 convs and ICR 4 on layer1 are slower.
- Reference point: the SDK compiler's stem+layer1 = 817 us and stem+layer1+layer2 = 1246 us device time
  (compile_r50.py with PART=l1/l2, group_ifdw_tasks). It packs the stem input the same way (230x240x4).
  Mine is still ~1.55x slower on stage A; the gap is DPU work on the 256-channel 56x56 tensors
  (c conv epilogue + separate residual-add pass).

## Full ResNet-50 on the card + tinygrad port (2026-12-06)
One definition, three executions, all bit-exact with each other (logits):
- r50q.py: the quantized model in numpy, no SDK import: spec, OFFSET epilogue plan (now in every layer incl.
  layer3/4 and fc), calibrated random params (`python r50q.py params.npz [l1,l2]`), reference forward.
  rf18 = uint32 bit trick (round 10 mantissa bits, ties to even); verified == emu.rf18 on 3M values incl.
  exact ties; emu.round_clip_cast == clip(round_half_even).
- r50_tg.py: the same model in tinygrad 0.14 (pip, --no-deps, in the SDK venv). Integer conv2d (int32 acc) +
  the DPU epilogue via bitcast. Run with DEV=CPU CC=/usr/bin/clang (the SDK's clang on PATH is RISC-V only).
- r50_metis.py: builds stage A (stem..layer2, batch 1) and stage B (layer3..logits, batch BB=4) AxScript
  programs from the same params file, runs image -> logits on the card; TG=1 also checks tinygrad.
Unfused: stage A 1928 us/image, stage B 1089 us/image (OFFSET also in stage B now), but only 375 img/s on 4
cores: per-image host calls (stage A at batch 1 + the 400 KB stage-A output round trip) dominate.
- Fused residual (fused_conv.py, params `l1,l2`): conv c + the residual add in one MVM datapath. The identity
  enters the accumulator as extra reduction rows with diagonal K*I tiles (K = 1/m, m snapped to 1/K, split in
  <=127 tiles), so the epilogue mul(1/K), add(b) gives m*acc + identity + b in int8 directly.
  Constraints found on the way: one IFD stream reads one buffer (if_then_else only for padding->Broadcast),
  one IFD0 sequence per pixel feeds every output block (so all identity blocks are pushed per pixel), the
  MatMul block takes exactly one reduction loop, and the memory analyzer rejects strided views of a buffer.
  Solution: z = [conv b output | identity] per block, written at channel offsets by a slot-conv op
  (SlotConvDPUChain: base plan with the logical output-channel count + ODR offset); the next block's conv a
  reads all of z with zero weights on the b slot. Only layer1/2 (OB 4/8); layer3/4 would push 16-32 blocks
  x 5-7 copies per pixel.
- Fused results (all bit-exact device == numpy == tinygrad): with full K (2 copies in layer1, 3 in layer2:
  10/30 MVM rows per pixel) stage A 1964 us/image, no better than unfused 1928. With K capped at 127
  (R50_KMAX=127 at param time: 1 copy, a quantization constraint on conv c) stage A 1788 us/image (-7%).
  Full net on 4 cores still ~380 img/s: host calls (stage A per image + 400 KB round trip) are the limit.
- Joined program (JOIN=1 CP_L2=1, r50_metis.py): stage A emitted once per image (4 copies, batch 1 each),
  each result put into slot b of stage B batch-4 buffer with axol.atomic.strided_write, then stage B.
  Needs the batch buffer in L2 (+1 copy to L1) and the per-conv chain constants in L2 (they are static, so 4
  stage-A copies of them overflowed L1). 65 ops, 119 s compile. Bit-exact logits; device 2885 us/image
  (= stage A 1788 + stage B 1088), wall 3650 us/image single thread, 995 img/s on 4 cores (was 380 with
  separate stage calls). Compiled SDK model: 1245 img/s.

## Fewer DPU ops: -128 padding + bias as an MVM row (2026-12-06)
Where the joined program lost time (r50q_fused_k127.npz, 995 img/s):
- 4 cores: device time per core only 2.9 -> 3.1 ms/image under load; the rest is ~2.4 ms per 4-image call of host
  time that does not overlap the same core (2 instances per connection: no gain; > 4 connections refused).
- Stage B is weight-streaming bound per call: 2295 / 2993 / 4352 us per batch of 1 / 2 / 4 (~1.6 ms fixed).
- Stage A per block (prof_a.py, cumulative prefixes): stem 212, maxpool 19, l1 389/229/224, l2 278/150/152/154 us.
  Each DPU chain op costs ~4 cycles per output PWORD, so the bias add (every conv) is ~30% of stage A.
Two model changes (flags in the params _fuse list, so r50q / r50_tg / r50_metis all follow them):
- padneg: conv a output is offset-stored too (no relu op) and the 3x3 b convs pad with -128 (= 0). The SDK
  IFD0 load hardcodes Broadcast(int8 0); r50_metis.set_pad_value patches cdc._build_ifd_load. Stage A 1808 -> 1703.
- mvmbias (+ mvmbias_all for layer3/4/fc): 1x1 convs add the bias in the MVM: one extra reduction row of
  Broadcast(-128) (the if_then_else false branch) whose weights sum to R = rint(-b / (m * 128)); the chain is a
  single mul. Model: v = rf18(rf18(acc - 128 R) * m) (bias rounded to 128 acc units). fused_conv.conv1x1_bias uses
  the res datapath (grid over z blocks, j < C predicate). Device bug: with a 1-block input the -128 row reads data
  (bias_test2.py H 1 OB fails in both datapaths; C >= 2 exact), so l1_0a / l1_0d keep the add op.
Results (r50q_mba.npz = l1,l2,padneg,mvmbias,mvmbias_all, K <= 127), all bit-exact, tinygrad == numpy:
  stage A 1343 us/image (SDK span 1246), stage B 904 us/image (B=4).
  Joined program: device 2222 us/image, wall 2822 us/image (1 thread), 1271 img/s on 4 cores (SDK compiled: 1245).

## Host overhead, double buffering, 8-image grouped program (2026-12-06)
- io_bench.py (trivial programs): per-call floor ~0.95 ms; 4 separate 236 KB inputs cost ~4.0 ms/call vs one
  945 KB input ~2.3 ms. Joined program now takes ONE batched input (copy x[b:b+1, ...] per image on the card):
  1271 -> 1387 img/s.
- load_model_instance(..., double_buffer=1): sync run() becomes a 2-deep pipeline, call k returns the output of
  call k-2 (db_lag.py). Joined.__call__ collects outputs 2 calls late and flushes with 2 extra calls; streaming
  ignores the lag. run_async / input_dmabuf: NOT_IMPLEMENTED / no gain. 1387 -> ~1460-1540 img/s.
  Scaling with double buffering: 412 / 801 / 1184 / 1539 img/s on 1-4 cores (device-bound now).
- IMC weight load (wload_bench.py): ~15 B/cycle from L2, ~12 from DDR, L1 staging no better. One LoadIMC task per
  64x64 tile. dpu_unroll / enable_datapath_fusion: no gain on stage A.
- Stage B per 4-image call (prof_b.py): l3 blocks ~250 us (DPU-bound: c + residual add on 12.5k PWORDs),
  l4 blocks ~436 us (IMC-load bound, 4.5 MB weights each), fc+pool 443 us.
- Grouped program (BB=8 HALF=4, build_grouped_source): stage A per image + layer3 at batch 4 per group of 4,
  layer3 outputs strided_written into an 8-image L2 buffer, then layer4 + fc + pool at batch 8 (weights loaded
  once per 8 images). The stride-2 l4_0d slot conv stages its whole weight in L1 (2 MB -> overflow at batch 8),
  so it is emitted in output-channel chunks of <= 1 MiB (out_offset). 263 s compile.
  Bit-exact (incl. reordered repeated calls), device 2110 us/image, 1648 img/s on 4 cores (SDK compiled: 1245).
  Run: BB=8 HALF=4 N=16 CP_L2=1 JOIN=1 python r50_metis.py r50q_mba.npz

## Left items: DPU cost per output PWORD, stem bias, 1-block inputs (2026-12-06)
- IMC weight load: fixed ~275 us per 4 MB (~19 B/cycle) + ~30 us/image for 4 layer4-size convs (wload_bench.py
  B=1..8); same from L2, DDR or L1, transposed or not, big or small convs. Left as is (one LoadIMC task per 4 KB
  tile; the graph-compiler backend merges a whole weight into one IFDW block, alto does not).
- Residual adds in stage B (NOADD=1 ablation): only ~80 us/image; not fused.
- Cost per output PWORD of a 1x1 conv (bias_test2.py REP=1/3 difference, copies excluded): cast only 2.34 cycles,
  + streamed mul 4.35, + mul + add 8.35 (independent of 2 vs 5 reduction rows; plain ODR store: no change).
- DPU-resident chain operands (fused_conv _impl_res_dpu / _impl_slot_dpu, DPU_RES=1 default): the per-channel
  operands are read inside the DPU at chain_params[oc_block * width + slot] instead of one IFD1 push per output
  PWORD: 4.38 -> 3.38 cycles. Index by the output-channel block only (not the ICR replica). Only for weights
  <= RES_MAX (600 KB): bigger convs get their output-block loop tiled and the DPU read index would depend on an
  outer loop var (compile error). Stage B 3x3 convs now go through slot_conv too.
- mp2: the maxpool output is strided_written into a 2-block buffer (zero weights on block 1), so l1_0a / l1_0d
  can take the -128 bias row too (1-block inputs misread; bias-first, clamped index, 2 rows all failed).
- stembias: channel 3 of the packed stem input is STEM_C0 = 32 off the 127 border; the 25 free channel-3 taps carry
  the bias (sum = rint(b / (m * 32))), stem chain = one mul. make_params asserts the stem border still clips.
Stage A: 1343 (mba) -> 1290 (mp2) -> 1222 (stembias) -> 1112 us (DPU-resident). All exact.
Full grouped program (r50q_sb.npz = l1,l2,padneg,mvmbias,mvmbias_all,mp2,stembias; BB=8 HALF=4):
  bit-exact (also reordered calls), tinygrad == numpy, device 1864 us/image, wall 1964 us/image single thread,
  1810 img/s on 4 cores (SDK compiled: 1245).

## tinygrad frontend: any int8 CNN -> Metis (~/layerprof/mtg, 2026-12-06)

Generalized the hand-written ResNet-50 into a frontend: Metis layers in tinygrad (nn.py), trace -> lowering
passes that apply the ResNet-50 tricks by pattern (lower.py), a tinygrad executor of the lowered IR as the bit-exact
reference (exec_tg.py), and a graph-driven AxScript emitter (metis.py, reuses fused_conv.py). See mtg/README.md.

- All bit-exact on the card: ResNet-18 3956 img/s (811 us/image), ResNet-34 2548 (1296), ResNet-50 1810-1834
  (1859-1867; same as the hand-written one), TinyNet 7665. ResNet-50 with the optional rewrites off: 1628.
- Semantic catch: offset storage (v - 128) holds 0..255, so relu outputs are uint8 in the frontend. With int8 relu
  outputs (clip 127) the adds were off by up to 109 (the hand-written r50q always had the 0..255 range).
- Widening (a conv reading a slot of a wider buffer with zero weights) only pays for 1x1 readers: TinyNet's fused
  residual with a 5x5 reader cost 528 vs 417 us. lower.py now only fuses / adds the 2-block copy when every other
  reader is a 1x1 conv.
- Chunking: strided convs > 1 MiB weight are split by output block (L1 staging overflow at batch 8); stride-1 ones
  only above 2.5 MiB (layer4's 2.4 MB 3x3s are faster whole: 1877 vs 1867 us).
- Offset storage costs float18 precision (v grows by 128*m*sum(w)); each op stays within 1 LSB of the traced model.

## tinygrad frontend: expanded op support (2026-12-06)

Added depthwise conv, relu6 (clip), LUT activations (SiLU etc.), concat, upsample, maxpool with padding, adds
without relu; new models MobileNetV2 and TinyDet (YOLO-like). All bit-exact on the card: MobileNetV2 1659 img/s
(2197 us/image), TinyDet 7564 (359), ResNet-50 1818, ResNet-34 2554, ResNet-18 3970, TinyNet 7767.

- Depthwise on the MVM: slot conv with block-diagonal IMC tiles, the input block = the output block (dw=1). With
  several output blocks in one op the SDK's lower_virtual_imc fails ("Repeat extent 1 is not divisible by old repeat
  factor N": it assumes the IFD stream repeats per output block), so one op per 64-channel block (in_offset).
  The DWPU's own dw_convolution_2d has no padding and outputs float32 (needs a second pass), not used.
  Cost (dw_test.py, incl. DDR copies): 56x56 s1 22 -> 14.4 cycles/output PWORD with ICR 2, s2 35 -> 29;
  14x14x6 blocks ~45 (per-op setup dominates).
- LUT: emulator apply_lut is compiled (no source); probing showed bin = #delims <= x, y = rf18(rf18(s*x)+o),
  0 past the last delimiter: matches 100%. TinyDet with SiLU everywhere was bit-exact on the first device run.
- Device maxpool padding pads -128 (pooling.py), i.e. -inf for int8: matches the frontend.
- Pad value is now per conv (SlotConvDPUChain pad_val), so SiLU (int8) tensors and offset relu tensors can mix.
- Offset storage costs precision when 128*m*sum(w) is large (depthwise: few taps -> large m; fold up to 23000):
  lowering skips the offset for kxk inputs with fold > 2048. Dead calibration channels gave m = 64 and fold 409k.
- MobileNetV2 profile by prefix (UPTO=tensor in metis.py): stem 257 us, first dw 260 us, the 112x112 part
  (to b1_1o) ~1400 of 2529 us before ICR 2.

## tinygrad frontend: more ops (2026-12-06)

Added QMul (same shape or an (N, C, 1, 1) gate: registered BcastBinaryDPUChain, rhs read at (n, 0, 0, cb)),
AvgPool2d (depthwise conv of ones), int8 GlobalAvgPool (whole-map depthwise conv; AvgPool2d(k) first above 256
pixels), Slice (alias of the producer's buffer via the channel map), Linear (1x1 on 1x1), several outputs,
hardswish/hard-sigmoid/sigmoid/leaky LUTs; models MobileNetV3-Small-like and YOLOv8-like.
All bit-exact on the card: MobileNetV3-S 2270 img/s (1277 us/image), YOLOv8-like 256x256 1525 img/s before
emitting heads early (1476 us/image, batch 1 throughout because the 32x32 head came last); after: 1418 us/image,
  1502 img/s (only the last C2f batches: the PAN neck keeps returning to 16x16 and 32x32).

- binary_dpu_chain with an int8 rhs fails in the DPU compiler ("Unexpected dtype int32x64" on IFD1): cast it to
  float16 with atomic.dpu_cast (exact). Making the branch conv float16 instead drops its int8 clip (corr 0.95).
- dwpu_pool cannot tile a 56x56 window (<= ~11x11 per scratchpad), and int8 input only. A whole-map depthwise
  conv needs one 64x64 IMC tile per tap (56x56: 12.5 MiB L1). One shared identity tile for all taps (IMC row
  index constant over the kernel loop) compiles but DEVICE_LOSTs the card even at 7x7: recovered with
  axdevice --reload-firmware.
- MVM bias resolution 128*m: on SE convs (1x1 maps) m ~ 0.075 -> 9.7 output units per step, 5 LSB errors;
  lowering now requires 64*m <= 0.25.
- tinygrad folds v * 0.0 to an untyped constant that cannot be bitcast (flat LUT bins): special-cased.
- Segment batches are now a suffix minimum over the spatial sizes of every later op (SE 1x1 convs inside a 56x56
  stage must not raise the batch); the last segment can run on fewer than BB images.

## tinygrad frontend: grouped and transposed convs (2026-12-06)

- Grouped conv (ResNeXt-50 32x4d, group widths 4..32): narrow groups become block-diagonal 64x64 tiles, one op
  per output block reading the same input block; groups of 64k channels: one op per group. SlotConvDPUChain dw
  mode now reads input blocks in_offset .. in_offset + in_blocks (no oc_var term; every dw op has one output
  block or a fixed input range). Bit-exact, 1156 img/s (2756 us/image); batch 8 for layer4 overflowed L1
  (4.70 MiB) -> metis.build retries with halved segment batches.
- Transposed conv, kernel == stride (UNet 2x2/s2): k^2 1x1 convs, each writing its phase strided (out_stride,
  out_py/px: the plan loops over the conv's own grid, the ODR index is s*i + py); per-phase bias (the offset fold
  sum_ci w differs per phase). UNet 128x128 -> 64x64x16 map: bit-exact first run, 3643 img/s (523 us/image).
- MobileNetV3-S re-checked after the dw change: exact, 2289 img/s.

## tinygrad frontend: general transposed conv, any groups, bilinear resize (2026-12-06)

- Transposed conv with any stride/padding/output_padding: zero-insertion (atomic.full with the pad value, then an
  identity 1x1 slot conv written at (lo + s i, lo + s j) via out_stride/out_py/out_px) + a regular conv with the
  flipped kernel; offsets fold like any conv (the inserted zeros are stored -128 when the input is offset).
- Grouped convs with any group widths: lowering expands to a dense block-sparse weight; the emitter makes one op per
  run of output blocks sharing the same nonzero input-block range. SegNet (widths 24 and 48) exact.
- Bilinear resize: the SDK's bilinear_resize matches nn.resize_int exactly (int8 matrices, rf18(acc/127), int8
  between passes), but its executor fails to load ("Failed to create executor for model: ai_core_kernel_0") once both
  padded output sides are 128 (64->96 in both axes) or with several channel blocks (28x28x4 -> 56x56).
  fused_conv.bilinear_resize_tiled: per channel block, H pass in 64-row output tiles, each transposed alone -> loads,
  exact. Slow: ~10 ms for 64x64x64 -> 100x100 (L2 or DDR staging alike) -> SegNet 10.8 ms/image, 276 img/s.
- metis.build also retries on "Failed to enforce memory constraint".

## Overlap simulator (mtg/sim.py, 2026-12-06)

Parses the generated AxScript and charges each op to MVM / IFD / DPU / DMA / IMC-load; schedules serial (now),
overlap (transfers hidden behind the previous op's compute), bound (perfect overlap), plus the MVM peak for the
useful MACs. Calibrated: IFD 1.0 cycles/push, DPU x1.2 vs bias_test2, setup 4750 cycles/op (--fit, 10 models,
rms 9%). Uncalibrated priors already gave YOLO 1.02x, MobileNetV3-S 1.01x.
Results (1 core, achievement = ideal / measured): overlap 73-91%, perfect-overlap bound 37-57%, MVM peak 0.1-11%;
DPU-bound almost everywhere (MobileNetV3-S: IMC-load bound; TinyNet/UNet: IFD). UNet at 4 cores is at the assumed
host-link cap (4539 vs 4723 img/s). Also: SegNet (general convT, groups of 24/48, bilinear) bit-exact, 276 img/s,
the re-tiled resize ~10 ms; UNet regression exact (4539 img/s this run).

## Real weights: pretrained ResNet-50 accuracy (mtg/real_resnet50.py, 2026-12-07)
Setup:
- torchvision IMAGENET1K_V1, BN folded.
- Weights per output channel; activations per tensor at the 99.99th percentile of 64 Imagenette train images.
- Each residual stage shares one scale (QAdd needs both inputs and its output on one scale).
- The residual 1x1 conv's weight scale is set so that m = 1/K exactly (fused residual).

Results, top-1 on 504 Imagenette val images (1000-way):
- float: 85.1%
- tinygrad graph: 84.3%
- lowered IR: 84.9%
- card: 84.9%, bit-exact with the lowered IR on all images

Speed: 2124 us/image on 1 core and 1571 images/s on 4 cores, against 1818 with random weights. The real scales make 15
convs (stages 3-4 and fc) fail the MVM bias-row guard (64*m <= 0.25), so they keep the DPU add.
Possible fix: put the bias in the MVM at a finer granularity, e.g. a bias row of 2^k times the input with the weight
pre-scaled.

## Attention, fast bilinear resize, real-weight speed (2026-12-07)
Attention:
- The SDK has a fused quantized attention op, axol.core.scaled_dot_product_attention: Q K^T, exp and 1/x LUTs (2
  chained each), f18 softmax, Newton-Raphson, int8 weights, P V, optional int8 output quantizer.
- nn.sdpa_np ports it; with DEVICE_SDPA = False it is exactly the SDK's _sdpa_emulation.
- The SDK emulation is NOT the card: it differs on ~0.3% of outputs (+-1). The device rounds rf18 after each multiply
  of acc * odq * inv (the emulation rounds once). It also rounds the LUT input to f18 first; nn.LUT now does too, which
  is a no-op for conv chains.
- The f16 stores of the scores and 1/sum are exact (f18 has the same mantissa).
- attn_test.py is bit-exact on the card for N 256 / 196 (keys padded to 64 with a -127 mask) and D 64 / 128.
- Mean error vs float attention is ~0.85 LSB (max 7-10): quantizing exp weights to int8 drops weights < 0.5/127.
- nn.Attention(heads) emits one SDK call per head on (B, 1, H*W, D/64) reshapes of the q / k / v conv outputs.
- AttnNet (convs to 14x14, 2 heads, residual): bit-exact, 234 us/image, 12579 images/s.
Fast bilinear resize:
- Integer factors (x2/x3/x4 up, /2 /3 /4 down, align_corners False) are depthwise convs on the MVM with exact
  bilinear weights / (2s)^2.
- Up: edge-replicate 1 pixel (strided_write copies), then s^2 phase convs written strided (out_stride). Each phase uses
  a 2x2 kernel on a shifted (H+1)x(W+1) view of the padded input.
- Down: one strided depthwise conv.
- Within 0.56 LSB of float bilinear.
- RsNet: 776 us/image (846 with 3x3 phase kernels), against 26002 on the old matmul path, which was also not
  bit-exact on these shapes.
- Depthwise ICR 2 at stride 4 (3x3) computes wrong values; ICR is now only used at stride <= 2.
Real-weight ResNet-50 speed (2124 -> 1986 us/image, = the random-weight model today):
- With real scales, 128*m ~ 1 for most 1x1 convs, so 35 failed the 0.25-LSB MVM bias guard. The new default is
  1.0 LSB: 2 left, and top-1 moves only within noise.
- The stem bias was out of range with c0 = 32; it now tries 64/96/127 (picked 96).
- Dead pretrained channels (BN gamma ~ 0) got a ~0 weight scale; they now get the median.
- Card: 83.9% top-1 (float 85.1%), bit-exact on 504 images, 1616 images/s.
- Tried and failed: an exact bias with a second constant +127 bias row (-128 a + 127 b = any integer).
  - The SDK takes the else-value of the IFD load's if_then_else as a pad value, which must be a literal.
  - A bias_in buffer with a second IFD push loop fails "Loop extent 8 is larger than reduction extent 4": the IFD
    loops must mirror the single MatMul reduction loop.
- Card drift: the hand-written r50_metis.py now runs 1938 us/image (was ~1860) with an unchanged program. The
  frontend ResNet-50 gives 1983 both from the PR-base code and with today's changes.

## Segment batching: B28, cuts at homed tensors (2026-12-07)
- Before, segments ran batch 1 for every map >= 28 px. Now 28..55 px run at B28 = 4.
- A cut may also end at a homed tensor: its whole home buffer (z / concat) is strided-written into the next
  segment's copy of that buffer, at the same offset.
- On an L1 overflow, build() halves B28 before capping all segments. ResNet-50's layer 2 at batch 4 overflows, and
  capping everything to 2 instead gave 2348 us.
- Same-day device us/image, all bit-exact (9 outputs):

  | model | before | after |
  |---|---|---|
  | ResNet-50 | 1978 | 1889 |
  | ResNet-18 | 876 | 807 |
  | MobileNetV2 | 2219 | 2132 |
  | YOLOv8-like | 1417 | 1144 |
  | TinyDet | 359 | 351 |
  | UNet | 523 | 523 |
  | ResNeXt-50 | 2756 | 2758 |

- The 4-core images/s figure is noisy, so use device cycles. YOLO at batch 1: 1850 (R=10), then 1575 (R=40).
- No gain:
  - IMC_ALT, alternating weightset partitions (_make_partitioned_imc_map) between consecutive convs: 1983 = 1983.
    load_imc is not overlapped across ops.
  - fuse_min_hw=1: L1 overflow even at batch 1.
  - fuse_min_hw=196: 2642 us/image.
