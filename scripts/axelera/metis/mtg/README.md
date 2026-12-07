# mtg: int8 CNNs in tinygrad, compiled for the Axelera Metis

Write a CNN with the Metis layers in tinygrad, check it on the CPU, compile it into one AxScript program, and run it
on the card. The device output is bit-exact with tinygrad.

| file | what |
|---|---|
| `nn.py` | layers (`QConv2d`, `QAdd`, `QMul`, `MaxPool2d`, `AvgPool2d`, `Concat`, `Slice`, `Upsample`, `Resize`, `GlobalAvgPool`, `Attention`), `LUT`, `sdpa_np`, `trace`, `calibrate`; tinygrad + numpy only |
| `lower.py` | traced graph -> Metis IR, with the rewrites the hand-written ResNet-50 found fast (see its docstring) |
| `exec_tg.py` | runs the IR in tinygrad: the bit-exact reference for the device |
| `metis.py` | IR -> AxScript program (segments at batch 1 / HALF / BB), compile, run, check, benchmark (needs the SDK and `../fused_conv.py`) |
| `models.py` | ResNet-18/34/50/101, ResNeXt-50 32x4d, MobileNetV2, MobileNetV3-Small-like, YOLOv8-like (3 outputs), UNet, SegNet, TinyDet, TinyNet, AttnNet (2-head self-attention), RsNet (bilinear x2/x3/x4, /2, /4), with random weights |
| `check_cpu.py` | build + calibrate + lower a model, compare IR vs traced graph, save `MODEL.pkl` |
| `oneop.py` | per-op check: each lowered op on the traced model's inputs (must be within 1-2 LSB; the `*o` add rows are not one-op tests) |
| `dw_test.py` | device unit test + cycles of one depthwise conv: `ICR=2 python dw_test.py H CB STRIDE [batch]` |
| `sim.py` | transfer / compute overlap simulator over the generated program: `python sim.py MODEL.pkl [measured_us]`, `--table`, `--fit` |
| `real_resnet50.py` | accuracy with real weights: torchvision's pretrained ResNet-50 quantized into `models.resnet50`, top-1 on Imagenette in torch / tinygrad / on the card (`prep`, `quant`, `device`) |
| `attn_test.py` | device unit test of one SDK SDPA call: card vs `nn.sdpa_np` vs the SDK's numpy emulation: `python attn_test.py B N D [NQ]` |
| `upto_check.py` | device vs tinygrad for intermediate tensors (the program cut after each): `python upto_check.py MODEL.pkl NAME ...` |
| `rs_test.py` | device unit test of one bilinear resize (SDK op, or `TILED=1` for the re-tiled one) vs `nn.resize_int` |

```
# CPU (anywhere with tinygrad 0.14; the SDK's clang is RISC-V only)
CC=/usr/bin/clang DEV=CPU python check_cpu.py resnet50 resnet50.pkl     # LOWER=mvm_bias=0,fuse_res=0,stem_bias=0 to disable rewrites
# card (h8, venv_1.9.0)
WORKDIR=$PWD/w50 python metis.py resnet50.pkl                            # BB=8 HALF=4 THREADS=4 R=10
```

Supported layers:

| layer | device op |
|---|---|
| `QConv2d` k x k, any stride/padding, groups=1 | MVM slot conv (+ MVM bias row for 1x1, fused residual, swICR stem) |
| `QConv2d` depthwise (`groups=C`) | MVM slot conv, block-diagonal IMC tiles, one op per 64-channel block, ICR 2 |
| `QConv2d` grouped, any group widths | dense block-sparse weight; one op per run of output blocks sharing an input-block range (`in_offset`, `in_blocks`) |
| `QConvTranspose2d` kernel == stride, no padding (UNet 2x2/s2) | k^2 1x1 convs, one per output phase, written strided (`out_stride`, `out_py/px`); per-phase bias |
| `QConvTranspose2d` any stride / padding / output_padding | zero-insertion (atomic.full + an identity conv written strided) and a regular conv with the flipped kernel |
| `Resize` bilinear, integer factor x2 / x3 / x4 up or /2 / /3 / /4 down (same for H and W, align_corners=False) | depthwise convs on the MVM with exact bilinear weights (/(2s)^2): up = 1-pixel edge replication + s^2 phase convs (2x2 kernels on shifted views) written strided; down = one strided depthwise conv |
| `Resize` bilinear, any other ratio / align_corners=True | the SDK's int8 blend-matrix resize, re-tiled (`fused_conv.bilinear_resize_tiled`): per 64-channel block, H pass in 64-row tiles (slow) |
| `Attention(heads)` on q, k, v (N, heads * D, H, W) int8, D a multiple of 64, any token count | the SDK's fused SDPA kernel per head (`axol.core.scaled_dot_product_attention`: Q K^T, exp / reciprocal LUTs (2 chained each), f18 softmax, Newton-Raphson, int8 weights, P V, int8 output quantizer); keys padded to 64 on the device with a -127 mask |
| activations: `relu`, `relu` + `clip_hi` (relu6), `lut` (any 16-bin PWL: SiLU, leaky relu, hardswish, ...) | DPU chain (relu is free when offset-stored) |
| `QAdd` with or without relu | in-place binary DPU op, or fused into the conv's MVM |
| `MaxPool2d` any k/stride/padding (pads -128) | atomic.pool |
| `Concat` (channels) | producers write into slots of one buffer (else strided_write copy) |
| `Upsample` (nearest, integer factor) | atomic.upsample_nearest2d |
| `GlobalAvgPool` (float32 logits) | dwpu_pool |
| `GlobalAvgPool(out="int8", scale)` (SE blocks, Linear heads) | depthwise conv over the whole map on the MVM (the DWPU cannot tile windows > ~11x11) |
| `AvgPool2d` k/stride/padding | depthwise conv with weights 1, scale 1/k^2 |
| `QMul` (same shape, or an (N, C, 1, 1) gate) | binary DPU op; broadcast gate via a registered variant (fused_conv.BcastBinaryDPUChain) |
| `Slice` (channel split) | free: an alias of the producer's buffer (readers use the channel map) |
| Linear | `QConv2d` 1x1 on an (N, C, 1, 1) tensor |
| several outputs (`return a, b, c`) | one DDR output each, written as soon as the tensor exists (any segment) |

Semantics: activations are int8, or uint8 after a relu (the device stores those as v - 128, so the int8 clip is the
relu). A conv's epilogue is the DPU's float18 chain `rf18(rf18(rf18(acc) * m) + b)`, then [relu] [min clip_hi]
[LUT], round and clip. `LUT` matches the SDK's apply_lut exactly (bin = number of delimiters <= x,
y = rf18(rf18(s x) + o), 0 past the last delimiter). A residual branch can output float16 (`out="float16"`). A
classifier is a 1x1 conv before `GlobalAvgPool`. `calibrate` understands `act="relu6"` / `act="silu"`.

Results (2026-12-06, random weights, 4 cores, all bit-exact device == tinygrad IR):

| model | input | device us/image (1 core) | images/s (4 cores) |
|---|---|---|---|
| ResNet-18 | 224 | 797 | 3970 |
| ResNet-34 | 224 | 1286 | 2554 |
| ResNet-50 | 224 | 1866 | 1818 (hand-written r50_metis.py: 1810; SDK compiler: 1245) |
| ResNet-50, rewrites off | 224 | 2188 | 1628 |
| MobileNetV2 | 224 | 2197 | 1659 |
| MobileNetV3-Small-like (hardswish, SE, 5x5 dw, Linear head) | 224 | 1277 | 2270 |
| YOLOv8-like (C2f splits, SPPF, PAN, 3 outputs) | 256 | 1418 | 1502 |
| UNet (2x2 transposed convs, skip concats; 64x64x16 map) | 128 | 523 | 3643 |
| ResNeXt-50 32x4d (layer3-4 at batch 4: batch 8 overflows L1) | 224 | 2756 | 1156 |
| SegNet (groups of 24/48, convT k4s2p1 + k3s2p1op1, bilinear 64 -> 100) | 128 | 10821 | 276 (the resize is ~10 ms) |
| TinyDet (SiLU, SPPF, concat, upsample; 20x20x64 map) | 160 | 359 | 7564 |
| TinyNet | 160 | 416 | 7767 |
| AttnNet (convs to 14x14, 2-head attention over 196 tokens, residual) | 112 | 234 | 12579 |
| RsNet (bilinear x2, /4, x3, /2, x4) | 128 | 776 | 3739 (the old resize path: 26002 us/image) |

IR vs traced graph (the rewrites round differently): every op within 1-2 LSB on the same inputs. Random deep nets
are chaotic (a 0.01 bias change in the stem alone gives logit corr 0.997 for ResNet-50, 0.970 for MobileNetV2), so
accuracy needs real weights.

Lowering decisions worth knowing:
* MVM bias row only when its rounding (64 * m output units) stays <= 1 LSB (`mvm_bias_err`, was 0.25; real-weight
  ResNet-50: 35 -> 2 convs on the DPU add, top-1 within noise): convs on small inputs (SE blocks:
  1x1 maps, m ~ 0.08) keep the DPU add (they were off by up to 5 LSB).
* the stem bias goes into the indicator channel's taps in steps of c0 * m: the lowering tries c0 = 32, 64, 96, 127
  and takes the first that fits the free taps within the same guard (real-weight ResNet-50: 96).
* depthwise ICR 2 only at stride <= 2: a 3x3 stride-4 depthwise conv with ICR 2 computed wrong values (RsNet's /4).
* card speed drifts between sessions: on 2026-12-07 the hand-written r50_metis.py ran 1938 us/image (was ~1860) and the
  frontend ResNet-50 1983 (was 1866) with unchanged programs; compare timings from the same session only.
* a binary op's second operand must be float on the DPU (int8 arrives as int32 and is refused): an int8 one gets a
  dpu_cast pass to float16 (exact). `f16_branch=1` makes the branch conv output float16 instead (saves the pass,
  but drops the branch's int8 clip: YOLO-like logits corr 0.9999 -> 0.95).
* an int8 global pool over > 256 pixels is AvgPool2d(k) to <= 16 x 16 first (frontend semantics included): the
  whole-map depthwise conv holds one 64x64 IMC tile per tap (a 56x56 map needed 12.5 MiB of L1). A shared-tile
  variant (`shared_tap`) compiles but sends the card DEVICE_LOST; do not use it.
* output heads nothing reads are emitted right after their inputs.
* when the compile overflows L1, metis.build retries with every segment batch capped at half (MAXB=n sets a cap).
* bilinear resize: the SDK op's executor fails to load once both padded output sides are 128 or the tensor has
  several channel blocks (rs_test.py); the re-tiled version loads and is exact, but its transposes / matmuls cost
  ~10 ms for 64x64x64 -> 100x100 (same in L2 or DDR). It reads a plain (not offset) input.
* offset storage is skipped for a kxk / depthwise conv input when the folded 128 * m * sum(w) exceeds 2048 (float18
  keeps 11 bits); a relu6 output (clip <= 127) is then stored plain at no range cost. 1x1 convs take the fold into
  the integer MVM bias row, exactly.
* the -128 padding is per conv (slot_conv pad_val), not the old global patch.
* dead channels (all-zero calibration input) get the median scale in calibrate (m = 64 / 1 broke float18).

Limits / known costs: MobileNetV2 is slower than ResNet-50 per image: depthwise convs cost ~14-29 cycles per output
PWORD (input feed, 9 loads per output with ICR sharing only 2 columns) plus a per-op setup per channel block, and the
112x112 layers run at batch 1. Attention is self/cross attention without causal masks (the SDK kernel's limit); other activation x activation
matmuls and a standalone softmax are not supported. The stem pattern needs <= 4 input channels, k <= 7, stride 2
and <= 64 output channels (else a generic conv on the input padded to 64 channels).

## Segment batching (2026-12-07)

Segments now run 28..55 px maps at batch 4 (`B28`, was 1). They may also end at a tensor that lives inside another
op's buffer (a fused-residual z or concat buffer), by carrying the whole buffer across the cut (`CUT_HOMES`). On an L1
overflow, the build first halves B28 (ResNet-50's layer 2 settles at batch 2), and only then caps every segment.

Same-day device time (us/image, 1 core), all bit-exact:

| model | before | after | segments after |
|---|---|---|---|
| ResNet-50 | 1978 | **1889** | stem..l2_0o @1, l2_1a..l3_0o @2, l3..l4_0o @4, rest @8 |
| ResNet-18 | 876 | **807** | |
| MobileNetV2 | 2219 | **2132** | |
| YOLOv8-like | 1417 | **1144** | stem..d2 @1, c2cv1..ncat4 @4, rest @8 |
| TinyDet | 359 | **351** | |
| UNet | 523 | 523 | |
| ResNeXt-50 | 2756 | 2758 | |

The 4-core images/s swing by up to 20% between identical runs, so compare device times. Tried and dropped:
- Alternating IMC weightset halves between consecutive convs gives no change: the compiler does not overlap one op's
  load_imc with another op's datapath.
- Fusing the residual adds below 28x28: L1 overflow (7x7), or 2642 us/image (14x14) from the smaller batches.

## Accuracy with real weights (`real_resnet50.py`)

torchvision's pretrained ResNet-50 (IMAGENET1K_V1), BN folded, post-training quantized:
- weights are per output channel; activations are per tensor, using the 99.99th percentile of 64 Imagenette train images;
- each residual stage shares one scale;
- the residual 1x1 conv's weight scale is chosen so that m = 1/K exactly, which keeps the fused residual;
- all-zero weight channels (BN gamma ~ 0) get the median weight scale (a ~0 scale put the stem bias out of range).

504 Imagenette val images (10 ImageNet classes; top-1 = argmax over all 1000 logits), card 2026-12-07:

| lowering | lowered IR top-1 | card top-1 | same top-1 as float | us/image (1 core) | images/s (4 cores) |
|---|---|---|---|---|---|
| torch float32 | 85.1% | | 100% | | |
| MVM bias guard 0.25 LSB, stem bias c0 = 32 (old defaults) | 84.9% | 84.9% | 91.3% | 2123 | 1574 |
| guard 1.0 LSB | 84.1% | 84.1% | 91.3% | 2052 | 1600 |
| guard 1.0 LSB + stem c0 = 96 (new defaults) | 83.9% | **83.9%** | 90.7% | **1986** | **1616** |

(the traced tinygrad graph, before the lowering rewrites: 84.3%.) The card is bit-exact with the lowered IR on all 504
images in every row. The random-weight ResNet-50 runs 1983 us/image on the same day, so the real-weight model now
matches it. With the old guard 35 convs (every 1x1 whose 128 * m > 0.5: real scales put m near 1/128) and the stem
kept a DPU bias add; with the new defaults 5 do (3 out of range, l2_0a, fc). The differences in top-1 are 1-5 images
of 504; agreement with float stays ~91%.

## Overlap simulator and ideal-performance achievement (`sim.py`)

`sim.py` parses the generated AxScript (the exact op list the card runs) and charges every op to five resources:
MVM (8 64x64 tile products per cycle), IFD (input PWORD pushes, shared by all output blocks of an op), DPU (per
output PWORD, by chain length and resident/streamed constants), DMA (copies: 30 B/cycle card DDR, 64 B/cycle L1/L2)
and IMC weight load (19 B/cycle). An op computes for max(MVM, IFD, DPU) (its datapath stages are pipelined), plus a
setup. IFD rate, DPU scale and setup are fitted to 10 measured models (`--fit`: 1.0 cycles/push, x1.2, 4750 cycles;
rms error 9%, worst 0.87x / 1.15x); the rest are this card's microbenchmarks.

Schedules: serial = what the programs do now (setup + transfers + compute per op, one op after another); overlap =
transfers of op i+1 hidden under the compute of op i; bound = perfect overlap (the busiest resource); MVM peak =
useful MACs (no padding, no group zeros) at 32768 MAC/cycle. Achievement = that time / measured time (1 core).

| model | measured us | serial | overlap | bound | MVM peak | overlap ach. | bound ach. | MVM ach. | bound by | 4 cores img/s | ideal 4c | host cap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TinyNet | 416 | 414 | 350 | 189 | 23 | 84% | 45% | 5.6% | IFD | 7767 | 21178 | 14085 |
| ResNet-18 | 797 | 827 | 694 | 320 | 71 | 87% | 40% | 8.9% | DPU | 3970 | 12510 | 6649 |
| ResNet-34 | 1286 | 1316 | 1063 | 504 | 140 | 83% | 39% | 10.9% | DPU | 2554 | 7937 | 6649 |
| ResNet-50 | 1866 | 2114 | 1624 | 1071 | 159 | 87% | 57% | 8.5% | DPU | 1818 | 3735 | 6649 |
| ResNeXt-50 | 2756 | 3194 | 2501 | 1577 | 164 | 91% | 57% | 6.0% | DPU | 1156 | 2536 | 6649 |
| MobileNetV2 | 2197 | 1909 | 1595 | 1206 | 14 | 73% | 55% | 0.6% | DPU | 1659 | 3315 | 7270 |
| MobileNetV3-S | 1278 | 1307 | 1017 | 552 | 2 | 80% | 43% | 0.2% | IMC | 2289 | 7252 | 7372 |
| TinyDet | 359 | 318 | 275 | 150 | 11 | 77% | 42% | 3.1% | DPU | 7564 | 26744 | 11515 |
| YOLOv8-like | 1418 | 1505 | 1280 | 554 | 16 | 90% | 39% | 1.1% | DPU | 1502 | 7224 | 2976 |
| UNet | 523 | 512 | 442 | 193 | 38 | 85% | 37% | 7.3% | IFD | 4539 | 20764 | 4723 |
| SegNet | 10821 | 11371 | 11193 | 10950 | 12 | (resize cost calibrated on this model) | | | resize | 276 | 365 | 2233 |

Reading it:
* the programs run at 73-91% of what hiding transfers alone would give: IMC weight loads and copies are 10-25% of
  device time;
* they reach 37-57% of the perfect-overlap bound: the rest is the ops being serial (one op's DPU idles while the
  next op's IFD / MVM could run) plus the per-op setup (~6 us each; 386-809 ops per 8 images on the mobile/YOLO nets);
* MVM utilisation is 0.1-11%: int8 CNNs here are bound by the DPU (2.3-3.4 cycles per output PWORD, every layer) and
  the input feed, not by the 210-TOPS MVM;
* with 4 cores, UNet (4539 vs a 4723 img/s cap) and YOLO (output maps of 144 channels, 2976 cap) are close to the
  host PCIe link (Gen3 x2, ~1.6 GB/s assumed), the rest have headroom.
