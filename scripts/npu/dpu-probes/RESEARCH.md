# Intel NPU 5020 DPU descriptors: research summary

What we have established about the DPU task descriptors of an OpenVINO-compiled blob (OpenVINO 2026.4, `compile_tool -d NPU`,
test machine Intel NPU 5020). Every claim is marked as device-confirmed (we ran a blob with an edit and checked the output),
compile-only (we compared compiled blobs), or rejected (a hypothesis we tested and dropped). Word indices are 32-bit words
within the section: `inv` = `task.dpu.invariant.0.0`, `var` = `task.dpu.variant.0.0`, `dmaX.Y` = `task.dma.X.Y`.

## Device-confirmed

| Field | What we established | How |
|---|---|---|
| Output read address | `dma0.1` word 10 is the output read address (bytes) | Shifting it shifts the output by exactly delta/2 elements |
| Input DMA destination | `dma0.0` word 292 is where the input lands | Prediction (input shifted by delta/2) matched at four offsets |
| Input read partner | `inv` word 17 (`base_offset_a`) moves with word 292 | Moving word 17 alone changes the output; moving word 17 and word 292 together leaves it unchanged, at three deltas |
| Weight DMA destination | `dma1.0` word 12 must agree with the device's read addresses | Moving it alone changes the output |
| Per-channel weight record | Each output channel has a 16-byte record at constant-buffer byte `320 + 256*(o//16) + 16*(o%16)` (1x1 and 3x3, one and two groups). Word 0 of the record is that channel's weight address relative to CMX base 0x40200000 | Adding 0x40 (two 1x1 rows) to channel c's word makes channel c compute with row c+2 and the same bias; matched to 0.002-0.007 |
| Weight layout | Slot for (o, i, tap) = `160 + 128*G + (o//16)*16*R + (o%16)*R + tap*cin + i` (stream index, minus addend/2), G = ceil(cout/16), R = roundup(cin*k*k, 16) | Single-element edits for 1x1 and 3x3, cout up to 96; each edit changes only its output channel, by the predicted amount |
| Bias | fp32 per output channel at byte `332 + 256*(o//16) + 16*(o%16)` of the constant buffer | Editing one channel's bias shifts only that channel, by exactly the edit |
| Post-scale | `inv` word 132 (1.0 when unused) | Setting it to 2.0 doubles the output (error 0.0000) |
| Clamp | `inv` word 128 = upper bound, word 129 = lower bound (fp32) | Upper 0.5 and lower -0.5 each give the clamp of the conv output (errors 0.0002 and 0.0005); lower 0 is Relu |
| Negative slope | `inv` word 133 = slope on the negative side (1.0 for Clip, -0.0 for Relu) | Editing to 0.5 and 2.0 scales negative outputs before the clip (four samples per value) |
| Lane mask (partial) | `inv` word 96 bit 20 removes exactly input channel 7 | Clearing bit 20 gives relative error 0.0006 against the removed-channel prediction |
| Weight source | The weight DMA source is the relocation addend (320). Shifting it by S bytes shifts each record by S/16 channels and each weight row by S/32 (1x1) or S/160 (3x3) rows; only whole-row shifts give usable results | 1x1 cout 32 at S = 64, 96; 3x3 cout 32 at S = 160, 320; fractional S = 32 does not match |
| DMA sizes | Halving the input or the output transfer size is rejected by the device | Two runs, both device errors |
| Generated conv | A 3x3 conv (cin 16, cout 32) with new weights, new biases and Relu, written by the layout rules into a compiled template | Maximum error 0.0075 against numpy, with and without Relu |

## Names for the fields, from the compiler source

Intel's open-source NPU compiler defines every register of the NPU 5 DPU descriptors, with names, offsets and bit fields
(`NPUReg50XX/types.td`). `decode_dpu.py` reads those definitions from a checkout and prints any blob by name. An invariant
entry is 352 bytes (88 words) and a variant entry 224 bytes (56 words), so the word indices above are `entry * 88 + word`
(invariant) and `entry * 56 + word` (variant).

A single-conv blob holds two DPU tasks. Entry 1 is the conv. Entry 0 is a 1x1 task whose output address is the conv's
input address, and whose `tensor_size_y` is the input channel count. We infer that it reorders the planar network input
into the conv's layout; this has not been checked on the device.

| Words as listed above | Entry: register |
|---|---|
| inv 10, 11 | 0: `tensor_size0`, `tensor_size1` |
| inv 17 (called `base_offset_a` above) | 0: `act_offset0` (the register named `base_offset_a` is word 21) |
| inv 28, 47 | 0: `te_dim0`, `odu_ac_base` |
| var 43, 45 | 0: `te_end0`, `weight_size` |
| inv 96 (lane mask at bit 20) | 1: `z_config`; bit 20 is bit 7 of `cm_sp_pattern` |
| inv 97, 98, 101 | 1: `kernel_pad_cfg`, `tensor_size0`, `tensor_mode` |
| inv 105 to 108 | 1: `act_offset0` to `act_offset3` |
| inv 112, 116, 135 | 1: `odu_cfg` (bit 18 is in `mode`), `te_dim0`, `odu_ac_base` |
| inv 128, 129, 132, 133 | 1: `ppe_scale_hclamp`, `ppe_scale_lclamp`, `ppe_fp_scale`, `ppe_fp_prelu` |
| var 57, 58 | 1: `workload_size0`, `workload_size1` (the "pad mask" is four `pad_count_*` fields) |
| var 99, 100 | 1: `te_end0`, `te_end1` |
| var 101, 102, 103 | 1: `weight_size`, `weight_num`, `weight_start` |

Compile-only (`check_field_names.py`, ten shapes with non-square tensors, rectangular kernels, asymmetric pads and unequal
strides): 67 of 70 checks match. The three misses are one shape, a 1x1 conv with stride 2, which the compiler rewrites by
halving the width and doubling the channels. Two of the rules checked were corrected on an earlier set of shapes first:
output channels and `weight_num` are rounded up to 16, and `weight_size` is `roundup(cin, 16) * kh * kw`. `pad_count_*`
holds only padding that some window reaches. `tensor_mode.stride` is the x stride minus 1; when the y stride differs,
`kernel_pad_cfg.stride_y_en` is 1 and `stride_y` is the y stride minus 1.

Device (`verify_fields_device.py`, a compiled 3x3 conv, cin 16, cout 32, 16x16):

- Editing the four pad counts gave the numpy prediction (max error 0.0039) for (top, left, bottom, right) = (1,0,1,2),
  (1,2,1,0), (0,1,2,1) and (0,0,2,2).
- With a top pad count of 2, (2,1,0,1) and (2,2,0,0), output row 0 is wrong (max error 6.2) and the other rows match.
  Compiled with a top pad of 2, the compiler keeps `pad_count_up` at 1 and makes the conv input one row taller.
- x stride 2, setting `tensor_mode.stride`, `stride_y_en`, `odu_cfg.mode` = 0, `te_dim_x`, `te_end_x` and
  `pad_count_right`: max error 0.0039. This replaces the rejected stride hypothesis below. The output DMA was not changed,
  and the layout of the narrower result in its buffer (compact planar, first half) was read off the output.

## Retargeting a compiled conv (`retarget_conv.py`)

From one compiled blob of a conv, `retarget_conv.py` writes the blob for another input height and width, stride, weights,
bias and Relu without the compiler. Scope: one Conv, optionally followed by Relu, odd square kernel, padding k // 2, stride
1 or 2, cin, cout, height and width multiples of 16, fp16 I/O. Within this scope, and where the compiler keeps one task,
the file length and the relocations do not depend on any of these. What it rewrites:

- DPU descriptors of both tasks, by register name.
- DMA descriptors: `dma_width` (source and destination) and `dma_src` or `dma_dst`.
- On-chip placement, from offset 0x18000: if the weight block (`2 * cout * roundup(cin * k * k, 16) + 256 * cout / 16`
  bytes) is larger than the input, then weights, input, reordered input; otherwise input, reordered input, weights. The
  output reuses the input's space when it fits there, and otherwise goes on top.
- Weights: fp16, from byte `320 + 256 * cout / 16` of the constant buffer, ordered output channel, kernel row, kernel
  column, input channel.
- Bias: fp32 at byte 12 of each per-channel record, with `ppe_scale_ctrl.ppe_fp_scale_override` = 0 and `ppe_fp_scale` = 0.
  Without bias: 0, 1 and 1.0.
- Relu: `ppe_scale_lclamp` = 0 and `ppe_fp_prelu` = -0.0; without it -FLT_MAX and 1.0.
- Stride 2: the output sizes, `tensor_mode.stride`, the pad counts, and `odu_cfg.mode`, which is the compiler's
  "superdense" output mode and is 1 when the output width is not a multiple of 16 (rule taken from the compiler source).
- `workload_size_x` / `_y` of the conv task: `min(size, (out - 1) * stride + k - pad)`, the input extent some window reads.
- The weight address at the start of each per-channel record, the graph metadata (sizes and strides in bits, height,
  width), the sizes of the three buffer sections and of the two I/O symbols. `perf.metrics` is not rewritten.

Every value is first computed for the template's own size and must equal what the template holds, so a template outside the
rules is refused. That includes templates whose transfers the compiler had already split.

`verify_retarget.py` compares with the compiler's blob for the same conv (`perf.metrics` aside) and runs the retargeted blob
on the NPU against numpy. "Options" draws a random stride, bias, Relu and new weights for every case. Results with the
current rules:

| Set | Flags | Identical to the compiler's | Compiler has other sections | Refused (0x100000 on-chip cap) | NPU runs correct (max error / max value below 5e-4) |
|---|---|---|---|---|---|
| first (7 convs, 7 sizes, 16x16 template) | none | 35 | 11 | 3 | 46 of 46 |
| second (6 convs, 6 sizes, 32x16 template) | `--held-out` | 13 | 13 | 10 | 26 of 26 |
| first | `--options` | 40 | 7 | 2 | 47 of 47 |
| second | `--held-out --options` | 15 | 11 | 10 | 26 of 26 |
| third (5 convs, 6 sizes) | `--third --options` | 27 | 3 | 0 | 30 of 30 |

With `--rich-templates` (templates that themselves have a random stride, bias, Relu and weights) the first and third sets
with options gave the same counts.

How the rules were arrived at, so the table is read correctly:

- The output-reuse rule and the symbol sizes were added after a first run of the first set. The second set was first run
  with a 32x48 template, where the compiler had already split some templates and they were refused; the template was made
  smaller with no rule changed.
- Bias, weights, Relu and stride came from diffs of one conv and passed the first run of the first set with options on the
  NPU. A closer comparison then showed `workload_size` wrong for 1x1 convs with stride 2 (it read one row and column more
  than the compiler; outputs were still correct). The third set was added after that fix.

Where the compiler has other sections (extra DMA descriptors or a longer file, which we take to be work splitting) the
retargeted blob keeps one task and is still correct.

On four shapes without options, the retargeted and compiled blobs gave identical outputs. Median run time over 600 runs
each: 0.182 / 0.179, 0.185 / 0.182, 0.167 / 0.161 and 0.135 / 0.133 ms (retargeted / compiled). Retargeting took 0.6 ms, a
`compile_tool` run about 91 ms including process startup. (Measured with a scratch script, before the options were added.)

## Compile-only (not checked on the device)

- Size formulas, all compiled: input bytes = cin*hin^2*2 (`dma0.0` 286); output bytes = cout*hout^2*2 (`dma0.1` 6); weight bytes = 2*cout*R + 256*ceil(cout/16) (`dma1.0` 6). Matched in 80 of 80 configs.
- Channel and kernel laws: `var` 45 = 256*cin; `inv` 28 and `var` 43 = cin - 1 (low bits); `inv` 116 and `var` 99 = ((cout-1) << 13) | (hout-1); `var` 102 = max(16, cout); `var` 101 = 16*k^2; `inv` 97 low 12 bits = 0x220*k; `var` 58 = pad mask 0x924 << (min(pad, k//2) - 1) for pad >= 1.
- Placement: the weight block sits at output address minus weight bytes in 27 of 32 layouts. The input is at 0x40218000 for these layouts. The grid's 32 configs all execute correctly on the device, including the five the rule does not predict.
- Multi-op: a DPU invariant per layer and a variant per tile; a conv followed by Relu gets the clamp in the same task; Sigmoid after a conv is folded into the conv task (variant grows by one entry).

## Rejected

- Stride field: `var` 58 bits 20-23 do not change the stride (device).
- Pooling address: `var` 48 moved by 0x1000 changes nothing in a conv + MaxPool (device, one configuration).
- Bias-enable: `var`/`inv` 126 set to 2 does not switch the bias off (device).
- `inv` 112 bit 18: no effect on a plain conv (device).
- `inv` 9 as the input read base: moving it alone is rejected by the device; co-edits fail.
- Stream-shift model for the weight destination (word 12): no shift of the weight stream explains the output (device).
- Overlap explanation for word 12: moving it corrupts almost the whole output, including the negative offsets that cannot overlap.
- Node order: listing the side branch first gives identical descriptors (compile-only).
- `inv` 18-20, 92 as the input read base: co-edits with word 292 do not restore the output (device).

## Open

Most items below now have a register name (above); the behaviour behind them is still open unless stated there.

- Mode bits: `inv` 96 bits outside the lane mask (cin 1 and cin 10 and up give different words; the cin 32 modes are not identified); `inv` 97 high bits.
- Lane mask low bits (13 and 16) do not remove a single channel.
- Pad-2 anomaly words (`var` 103, `inv` 135, `var` 45, `inv` 112 at 3x3 pad 2): not a function of the pad excess alone.
- Placement exceptions (five 8x8 configs where the input moves) and the in-place case.
- Multi-op blobs: on-chip allocation, barrier placement, the rule for folding an op into a conv, and the 832-byte SHAVE section that appears for fp32 Relu, LeakyRelu and Clip (identical bytes for Relu and LeakyRelu; not decoded).
- Pooling and stride fields inside a conv descriptor.

## Scripts in this directory

- `decode_dpu.py`: prints or diffs the DPU descriptors by register and field name (needs a compiler checkout).
- `check_field_names.py`: compile-only check of the named fields against conv shapes.
- `verify_fields_device.py`: device check of pad count and stride edits by name.
- `retarget_conv.py`, `verify_retarget.py`: retarget a compiled conv (size, stride, weights, bias, Relu) and check it.
- `reloc.py`: lists the ELF relocations of a compiled blob (what the loader patches).
- `litdiff.py`: diffs the literal descriptor words of two blobs, skipping relocated words.
- `verify_record.py`, `record_predict.py`: per-channel weight record checks.
- `wsrc_model.py`, `wsrc_3x3.py`: weight source shift checks.
- `confirm_base_offset_a.py`: input read partner check.
- `gen_conv_device.py`: generated-conv end-to-end check.
- `verify_dma_sizes.py`, `verify_dma_device.py`: DMA size checks.
- `grid_device.py`: placement grid, device run.
- `add_retarget.py`, `add_verify.py`: retarget a compiled elementwise add.
- `chain_decode.py`, `chain_retarget.py`, `chain_verify.py`, `chain_control_ref.py`, `chain_control.py`, `chain_speed.py`:
  two convs in one blob.
- `split_conv.py`, `split_verify.py`, `split_probe.py`: large convs as several launches, and the compiler's own split.
- `int8_common.py`, `int8_retarget.py`, `int8_verify.py`, `int8_speed.py`: int8 conv retargeting.
- `int8_chain_retarget.py`, `int8_chain_verify.py`, `int8_chain_speed.py`: two int8 convs in one blob.
- `int8_width_verify.py`, `int8_resnet_cover.py`: int8 convs at other widths, and the ResNet50 shapes among them.
- `cap_verify.py`: single convs using more than 1 MB of on-chip memory.
- `int8_pad.py`: int8 convs on 14x14, 7x7 and similar inputs, by padding on the host.
- `nchain_retarget.py`, `nchain_verify.py`, `nchain_speed.py`: chains of several int8 convs in one blob.
- `int8_group.py`: int8 convs as several output-channel blobs (used by `int8_resnet_cover.py`).
- `block_retarget.py`, `block_verify.py`, `block_speed.py`: int8 identity blocks (three convs and the add) in one blob.
- `blob_sched.py`, `blob_sched_verify.py`, `blob_sched_speed.py`, `barrier_check.py`: our own scheduler, several residual
  blocks in one blob; `down_block.py`, `blob_sched_run_verify.py`: blocks with a convolution shortcut, and mixed runs;
  `mlp_block.py`, `blob_sched_mlp_verify.py`: int8 transformer MLP blocks on tokens.
  `linear_block.py`, `blob_sched_linear_verify.py`: int8 linear layers whose weights are streamed through on-chip memory.
- `e2e_resnet50.py`: quantized ResNet50 end to end on real images.
- `launch_slowdown.py`: NPU launch time against what the host did before it, with and without `NPU_TURBO`.

All scripts compile and run through the NPU driver alone (`../zenpu.py`, see "Without OpenVINO" at the end); the older
probes also expect `reloc.py` in the home directory. The device runs were done one at a time, because the NPU is shared.

The sections below (add, two-conv chains, large convs, int8) were developed side by side on 2026-12-05. The device numbers
in them are from one later rerun with the final scripts, one suite at a time, with unmodified compiler blobs checked
against numpy before, between and after (all passed, no device errors), unless a line says otherwise.

## Elementwise Add, the ResNet residual (`add_retarget.py`)

The compiler runs `Add` (and `Add` + `Relu`) of two fp16 tensors of the same shape as **one DPU task with no weights**.

- Operand A is the activation input (`tensor_start`, `act_offset1..3`). Operand B is read through the **weight pointer**:
  `weight_start` = its on-chip offset >> 4, `weight_size` = number of elements, `weight_num` = the z extent.
- The task sees a flat reinterpretation (y, x, z) of the (C, H, W) buffer: (C, H, W) if W is a multiple of 16, else
  (H, W, C) if C is. With neither, the compiler uses other forms (padding to 16 channels was seen); not handled.
- Relu is the same two post-processing fields as for a conv (`ppe_fp_scale_lclamp`, `ppe_fp_prelu`).
- On-chip: A at 0x18000, B and the output follow, each start rounded up to 64 bytes. The output gets its own buffer if
  that ends by 0x1FC000, else it overwrites A. At an end of 0x200000 for the two inputs the compiler splits into two tasks.
- Three DMA loads/stores (one per tensor) and two barriers; no per-channel records, so **one template serves every
  channel count and size** (no dependence on weights).

`add_retarget.py` rewrites a template; `add_verify.py` compares with the compiler's blob for the same shape and runs on the
NPU against numpy (A + B in fp32, rounded to fp16).

| shapes | template | identical to compiler's (perf.metrics aside) | compiler used other sections | refused | NPU equal to numpy |
|---|---|---|---|---|---|
| first set | 64x16x16 | 24 | 10 | 2 | 34/34 |
| first set | 64x16x16, with Relu | 24 | 10 | 2 | 34/34 |
| held out | 32x24x10 | 14 | 18 | 4 | 32/32 |
| held out | 32x24x10, with Relu | 14 | 18 | 4 | 32/32 |
| around the on-chip limits | 64x16x16 | 0 | 12 | 2 | 12/12 |

Each row is 18 (or 7) shapes, each with and without Relu. Every NPU run was equal to numpy in every value (-0 and +0
counted as equal). In all "other sections" cases (the compiler splits the output transfer over two DMA engines once a
tensor is about 200 KB or more) the DPU descriptors, barrier fields left out, matched the compiler's; the one exception
before the on-chip limit was corrected was the output address at 64x64x68.

Provenance: two rules were fixed after a comparison run exposed them. Buffers start on 64-byte boundaries (16x17x23 and
16x1x1 gave different values in the first compile-only run). The limit up to which the output keeps its own buffer was
first taken as 0x1A0000 (device results were correct with it) and raised to 0x1FC000 after the 64x64x68 address
differed. The held-out shapes were run once with the older limit and again after it; the limit shapes were chosen to
probe it.

Limits: fp16 only, equal shapes (no broadcasting), W or C a multiple of 16, the two inputs must fit on chip together.
That covers ResNet50's residual adds at 28x28x512, 14x14x1024 and 7x7x2048 but **not 56x56x256** (two 1.6 MB inputs; the
compiler splits it into two tasks). Not measured: speed. No int8 add.

### Add behind a conv in one blob (characterisation only, compile-time observation)

For Conv -> Add(b) -> Relu the compiler emits three chained DPU tasks (reorder, conv, add). The add task has the same form
as the standalone one, with A = the conv's output buffer, B = an extra DMA load, and Relu on the add. Each task waits on
the barrier the previous one posts (wait/post masks 2/4, 4/8, 8/16; three managed barriers; one invariant and one variant
entry per task). Composing it from our templates therefore needs: appending a DPU invariant/variant entry, one more
barrier in the chain, one more load DMA, and moving the output DMA to wait on the add. Nothing of this was built or run.

## Two convs in one blob (`chain_retarget.py`)

### How the compiler orders the tasks (register names from npu_compiler `types.td`)

Conv -> Conv at the sizes surveyed is three DPU tasks (input reorder, conv 1, conv 2; conv 2 reads conv 1's output in
place on chip) and six barriers:

| barrier | producers | consumers |
|---|---|---|
| B0 | sync descriptor (DMA 0.0[3]) | DMA 0.0[4], first weight DMA |
| B1 | input DMA | reorder task |
| B2 | reorder task, first weight DMA | conv 1, and the second weight DMA if its target overlaps the input |
| B3 | conv 1, second weight DMA | conv 2 |
| B4 | conv 2 | output DMA |
| B5 | output DMA | end (`MMI_final_barrier`) |

- DPU tasks: `barriers_wait_mask_*`, `barriers_post_mask_*`, `barriers_group_mask_` (invariant), `cbarrier_*`, `pbarrier_*`
  (variant). DMA: `dma_barrier_prod_mask_*`, `dma_barrier_cons_mask_*`.
- Counts: `program.managedBarrier`, 24 bytes per barrier (producer count u16 at +4, consumer count u16 at +6), copied in the
  constant buffer at 64 + 16 * barrier with the same u32 encoding.
- The second weight DMA is either DMA 0.0[6] (after the input) or DMA 1.0[1] (after the first weights). Whether it waits
  for B2 is the only barrier difference seen between sizes: its wait mask and B2's consumer count, in both places.

### Retargeting

`chain_retarget.py` changes height, width, strides, weights, biases and Relus of such a template, chooses its own on-chip
placement (second weights and output 2 go into the smallest free hole that fits), and sets the B2 edge from whether the
second weights overlap the input. Descriptor values are first checked against the template's own placement. It does not
create tasks or barriers: the six barriers and the work item list are the template's.

Compared with the compiler's blob for the same graph (`perf.metrics` aside), templates compiled at 16x16:

| set (`chain_verify.py` flags) | identical | compiler other sections | values differ | refused (cap) | on the NPU against numpy |
|---|---|---|---|---|---|
| default | 26 | 8 | 2 | 0 | 36/36 |
| `--held-out` | 21 | 6 | 1 | 2 | 28/28 |
| `--options` | 26 | 7 | 3 | 0 | 36/36 |
| `--held-out --options` | 20 | 6 | 2 | 2 | 28/28 |
| `--serialize` (B2 edge forced) | 18 | 8 | 10 | 0 | 36/36 |

Within 5e-3 of numpy means max error / max value. The second template form (DMA 1.0[1]) was added after a first
compile-only run refused six cases. Where values differ the placement or the forced edge is not the compiler's.
`chain_control_ref.py` (unmodified compiler blobs, single and chain) passed.

**The B2 edge is needed** (`chain_control.py`, four shapes, five runs each): with the second weights placed over the input,
the blob with the wait was right in every run; with the wait removed it was wrong in every run (90 to 97 % of output
elements off, 6 to 14 % not finite). The first version of the script counted those runs as right because a nan error fails
`>=`; fixed.

**Fused against two launches** (`chain_speed.py`, one in-process launch, median of 800 calls, one session):

| channels, size | our fused blob | compiler's fused blob | two single-conv launches |
|---|---|---|---|
| 16-16-16, 64x64 | 0.110 ms | 0.112 ms | 0.197 ms |
| 16-32-48, 64x32 | 0.240 ms | 0.241 ms | 0.347 ms |
| 32-32-32, 64x64 | 0.129 ms | 0.127 ms | 0.209 ms |
| 64-64-64, 32x32 | 0.103 ms | 0.103 ms | 0.176 ms |
| 32-64-16, 64x32 | 0.101 ms | 0.100 ms | 0.183 ms |

The fused outputs were bit-identical to the two-launch outputs. Fusing is 1.4 to 1.8 times faster at these small sizes.

Limits: two convs only, same channels and kernels as the template; channels, height and width (also after each stride)
multiples of 16; fp16 I/O; templates and results with one DMA per input, output and weight block; on-chip use up to
0x100000.

## Convs too large for one retargeted blob (`split_conv.py`)

### How the compiler splits (compile-only, `split_probe.py`)

- Large convs are cut into slices of output rows, one conv task per slice. 3x3, cin 16, cout 32, 224x224: seven conv tasks
  of 32 output rows over the full width. Their inputs are 33 rows (first and last) or 34 rows, with no top or bottom pad on
  the sides that have a real neighbouring row. Inputs and outputs alternate between two on-chip buffers, the reorder task
  (entry 0) becomes two tasks of 112 along its z axis, and each slice has its own output DMA. `buffer.CMX_NN` ends at
  0x1a2600, above the 0x100000 bound of `retarget_conv.py`.
- Row slices also at 512x64 (four of 128 rows), 64x512 (four of 16), cin 64 cout 64 at 112x112 (23, 23, 22, 22, 22) and a
  1x1 cin 256 cout 64 at 56x56 (four of 14).
- Extra sections do not always mean split DPU work. At 80x48 and 64x64 (cin 16, cout 32) there is still one conv task; the
  added `task.dma.1.1` section goes with the output being moved in two halves.

### Our splitting

We did not retarget the compiler's split blobs. `split_conv.py` splits on the host into several launches of single-conv
blobs made by `retarget_conv.py`:

- Height and width: tiles of one shape. A tile away from the image edge repeats ceil((k // 2) / stride) outputs' worth of
  input and drops those outputs. Everything outside the image is fed as zeros, so one blob serves every tile.
- Output channels: one blob per group. Input channels: cut only when nothing else fits; the host then adds the partial
  results in fp32 and applies bias and Relu.
- Sizes that are not multiples of 16 (channels, height, width) are filled with zeros and the extra output dropped.
- Templates are still compiled by the compiler, one at 16x16 per distinct (input group, output group, kernel). Where the
  compiler had already split a 16x16 template, the retargeter refuses it and the next candidate split is taken.

Scope: one conv, optionally followed by Relu, odd square kernel, padding k // 2, stride 1 or 2, fp16 I/O.

### Device results (`split_verify.py`)

In every case the compiler's own blob for the whole conv ran on the same input as a control. "Same bits" compares our output
with the compiler's, for the cases without split input channels.

| Set | Correct (max error / max value) | Same bits as the compiler's | Split input channels | Launches | Sum of median ms, ours / compiler |
|---|---|---|---|---|---|
| 18 large or odd-sized convs (`--shapes`) | 18 of 18 | 16 of 16 | 2 | 107 | 22.9 / 9.3 |
| 10 further convs (`--held-out`) | 10 of 10 | 9 of 9 | 1 | 106 | 20.4 / 6.1 |
| the 53 convs of ResNet50, real weights and bias (`--resnet`) | 53 of 53 | 44 of 44 | 9 | 302 | 53.5 / 14.9 |

- **Splitting on the host is slower than the compiler's split in every case**: per conv 1.06 to 11.5 times the compiler's
  time. The cost is one launch per tile and group plus host copies (ResNet50: 36 of 53.5 ms inside `infer`).
- Timings move between sessions on this shared machine: earlier sessions the same day gave 25 to 41 ms for `--shapes` and
  57 to 65 ms for ResNet50 (some of them overlapping a lost-device episode), and per-conv ratios up to about 20.

### ResNet50 and the retargeter's scope

None of the 53 convs fits `retarget_conv.py` directly: the stem has 3 input channels and every other conv has a 56, 28, 14
or 7 pixel input, none a multiple of 16. With zero filling and splitting all 53 run. The classifier (Gemm) was not tried.
Inputs were random, not images, and each conv was checked on its own, not the network end to end.

### Limits and untried

- 7x7 and 14x14 feature maps are filled up to 16x16, which wastes memory and compute and forces extra channel groups (cin
  512, cout 512, 3x3 at 7x7 takes 16 launches).
- The 0x100000 on-chip bound causes much of the splitting. The compiler's blobs address up to at least 0x1a2600; raising the
  bound was not tried.
- Launches run one after another; overlapping host copies with the device was not tried.
- The candidate ranking uses rough constants and was not tuned against measurements.
- Offline only: 150 random shapes with random small memory bounds, with each blob replaced by a numpy conv, check the host
  tiling, grouping and summing (150 of 150, 19 with split input channels).

## Retargeting a compiled int8 conv (`int8_retarget.py`)

Template: uint8 in, per-channel int8 weights (zero point 0), optional int32 bias, optional Relu, uint8 out, compiled with
`-ip U8 -op U8`. Same two DPU tasks as fp16.

Differences from the fp16 conv (compile-only unless the table below says otherwise):

- One byte per activation and per weight; the same placement rule with those sizes. Weights are stored as `w + 128`, same
  order, from byte `320 + 256 * cout / 16`. Metadata strides count 8 bits per element.
- Record per output channel: word 0 weight address, word 1 0xffffff, word 2 fp32 multiplier `x' * ws / y'`, word 3 fp32
  bias in accumulator units, `f32(f32(f32(B) * f32(xs * ws)) / (x' * ws))`. `x'`, `y'` are the activation scales recomputed
  in double as `(f32((255 - zp) * s) - f32(-zp * s)) / 255`. Fitted on 192 channels of six random convs: all words equal.
- Conv task: `mpe_actbias` = input zero point (also in entry 0), `mpe_wtbias` = 128, `ppe_g8_bias_c` = output zero point,
  `ppe_scale_lclamp` / `hclamp` = -zp / 255 - zp, `ppe_scale_override` = 0 and `ppe_fp_scale` = 0 with or without bias,
  Relu only changes `ppe_fp_prelu` to -0.0, `odu_cfg.dtype` = 3.
- Entry 0 is an element-wise task here (`weight_size` = `weight_num` = width, no weight read, `act_offset0..3` = input).
- Mostly-zero weights are stored compressed (`wt_dense` = 0); such templates are refused.
- Width: at 48, 80, 96 and 112 the compiler splits entry 0 into variants of power-of-two widths. A retargeted blob with one
  variant of width 48 ran without error and returned garbage (device). The rules for these parts are below ("Other widths");
  the tables in this section were taken while the retargeter accepted widths 16, 32 and 64 only.

`int8_verify.py --no-device`, final code, against the compiler's blob (`perf.metrics` aside):

| Set | Identical | Compiler has other sections | Values differ | Refused (width) |
|---|---|---|---|---|
| first | 34 | 1 | 0 | 14 |
| `--held-out` | 13 | 5 | 0 | 18 |
| first `--options` | 31 | 4 | 0 | 14 |
| `--held-out --options` | 13 | 5 | 0 | 18 |
| `--third --options` | 14 | 6 | 0 | 10 |

Device (`int8_verify.py`, numpy reference: integer accumulation, requantization in double):

| Set | Within 1 uint8 step and over 99.9 % equal | Same output as the compiler's blob where the blobs differ |
|---|---|---|
| first | 35 of 35 | 1 of 1 |
| `--held-out` | 18 of 18 | 5 of 5 |
| first `--options` | 35 of 35 | 4 of 4 |
| `--held-out --options` | 18 of 18 | 5 of 5 |
| `--third --options` | 20 of 20 | 6 of 6 |

The option sets include new weights, scales, zero points, bias, stride 2 and Relu. The largest difference from numpy was
one step.

Speed (`int8_speed.py`, one in-process launch, median of 900 calls, two sessions agreeing within 0.004 ms):

| cin, cout, k, size | int8 retargeted | int8 compiler | fp16 retargeted |
|---|---|---|---|
| 16, 32, 3, 64x64 | 0.119-0.122 ms | 0.118-0.120 ms | 0.130-0.131 ms |
| 64, 64, 3, 64x32 | 0.126 ms | 0.125-0.126 ms | 0.147 ms |
| 64, 128, 3, 32x32 | 0.119 ms | 0.119 ms | 0.133 ms |
| 128, 128, 1, 32x32 | 0.170-0.171 ms | 0.296 ms | 0.196 ms |
| 128, 64, 3, 32x16 | 0.154 ms | 0.154 ms | 0.303-0.306 ms |

Outputs equalled the compiler's int8 blob bit for bit in all five. Why the compiler's 1x1 blob is slower is not known; in
an earlier session a different shape (64, 128, 3) showed such a gap once and not again.

History: the width rule came from an earlier run in which 35 of 49 size-only cases passed and the 14 width-48 cases failed.
Patching `weight_size` / `weight_num` of the entry-0 variant to 16 or 32 on a retargeted 16x48 blob hung the NPU
(`ZE_RESULT_ERROR_DEVICE_LOST`); do not repeat. The NPU worked again in the later rerun.

## Two int8 convs in one blob (`int8_chain_retarget.py`)

The compiler's blob for `DQ -> Conv -> [Relu] -> QDQ -> Conv -> [Relu] -> Q` has the same three tasks, six barriers and two
second-weight-DMA forms as the fp16 chain. The retargeter is `chain_retarget.py`'s ordering with `int8_retarget.py`'s
descriptor, record and quantization rules.

**Placement differs from fp16.** In the compiler's int8 blobs compared field by field, the input, the reordered input and
the two weight blocks sit one after another, largest first, and the second weights do not reuse the input's space (so their
load does not wait for B2). With the fp16 placement rule only 3 of 36 default cases were byte-identical and 12 had
different values; with this one, 13 and 2. The rule was taken from three of the default cases. On the held-out set it did
not help: identical went from 7 to 6 and different values from 1 to 2.

| `int8_chain_verify.py` set | identical to compiler's (perf.metrics aside) | compiler has other sections | values differ | NPU within 1 step of numpy | NPU output equals the compiler blob's |
|---|---|---|---|---|---|
| default | 13 | 21 | 2 | 36 of 36 | 36 of 36 |
| `--held-out` | 6 | 17 | 2 | 25 of 25 | 25 of 25 |
| `--options` | 13 | 21 | 2 | 36 of 36 | 36 of 36 |
| `--held-out --options` | 6 | 17 | 2 | 25 of 25 | 25 of 25 |

The option sets draw random strides, Relus and, in most cases, new weights, scales, zero points and biases. Equal elements
against numpy were above 0.99998 in each set, and the largest difference was one step. Control runs of unmodified compiler
blobs passed before and after.

Speed (`int8_chain_speed.py`, one in-process launch, median of 800 calls, two sessions):

| channels, size | int8 fused, ours | int8 fused, compiler | int8, two launches | fp16 fused, ours |
|---|---|---|---|---|
| 16-16-16, 64x64 | 0.101 ms | 0.100-0.101 ms | 0.176-0.177 ms | 0.105 ms |
| 16-32-48, 64x32 | 0.087 ms | 0.087-0.088 ms | 0.160 ms | 0.093 ms |
| 32-32-32, 64x64 | 0.106-0.107 ms | 0.107 ms | 0.191 ms | 0.127 ms |
| 64-64-64, 32x32 | 0.089-0.090 ms | 0.089-0.090 ms | 0.159-0.161 ms | 0.103-0.104 ms |
| 32-64-16, 64x32 | 0.084-0.102 ms | 0.083-0.103 ms | 0.169-0.204 ms | 0.100-0.122 ms |

The fused int8 output equalled both the compiler's fused blob and the two single int8 launches bit for bit in all five.
Fusing is 1.75 to 2 times faster than two int8 launches; fused int8 takes 4 to 16 % less time than fused fp16. These are
small convs, where per-launch overhead weighs heavily.

Limits: two convs only, from a compiler-made template with the same channels and kernels; input width 16, 32 or 64; other
dimensions multiples of 16; uint8 activations; weights stored uncompressed; on-chip use up to 0x100000.

## Other widths for int8 convs (`int8_retarget.py`, `first_task()`)

The element-wise first task of an int8 conv takes two forms in the compiler's blobs:

- **Width a multiple of 16:** it sees (x = height, y = channels, z = width) and z is split into powers of two of at most 64,
  one DPU variant each (48 = 32 + 16, 112 = 64 + 32 + 16, 224 = 64 + 64 + 64 + 32). Each part sets `workload_start_z` and
  `te_beg_z` to its offset, `te_end_z`, and `workload_size_z` = `weight_size` = `weight_num` = its length.
- **Width not a multiple of 16, height x width one:** it sees (x = height * width / 16, y = channels, z = 16) in one part
  (56x56 gives x = 196).
- Height x width not a multiple of 16 (14x14, 7x7): the compiler builds other task and DMA structures (one DPU task at 7x7,
  a conv split by rows at 14x14). Not handled.

A target needs a template with the same number of parts; the retargeter does not add variants.

`int8_width_verify.py` (56x56, 28x28, 16x8, 16x33, widths 40 to 224, heights not multiples of 16, ...):

| set | identical to compiler's (perf.metrics aside) | compiler other sections | values differ | refused | NPU within 1 step of numpy and equal to the compiler blob's output |
|---|---|---|---|---|---|
| default | 51 | 5 | 0 | 0 | 56 of 56 |
| `--held-out` | 26 | 10 | 0 | 0 | 36 of 36 |
| `--options` | 44 | 12 | 0 | 0 | 56 of 56 |
| `--held-out --options` | 25 | 11 | 0 | 0 | 36 of 36 |

Controls passed before and after, and the earlier int8 and int8 chain sets gave the same counts with the changed code.
History: the first compile-only run had 16 value differences, all `workload_start_z` of a later part left at the template's
value; those blobs were not run. The three- and four-part template heights were then lowered from 16 to 8, because at 16 the
compiler had split some of the templates themselves (two refusals in the held-out sets).

**ResNet50** (`int8_resnet_cover.py`): 15 of the 53 convs fit (inputs of 56x56 and 28x28, six distinct shapes). 26 have a
14x14 or 7x7 input, 11 pass the 0x100000 on-chip bound, and the stem has 3 input channels. The six shapes, with random int8
quantization rather than the model's, were within one step of numpy and equal to the compiler blob's output. Summed over the
15 convs the launch medians were 2.43 and 2.01 ms for ours in two sessions, against 2.39 and 1.97 ms for the compiler's: the
same speed, with large movement between sessions.

## On-chip memory bound (`retarget_conv.MAX_END`)

NPU 5020 has 2 MB of on-chip memory; the compiler's source gives its workspace as 2048 KB less 1 KB. The retargeters had
bounded themselves to 0x100000. The bound for single convs (fp16, int8) and for host splitting is now 0x1FC000, which
`add_verify.py` had already reached. Two-conv chains stay at 0x100000: they were not run higher. The tables above that
count refusals "past the cap" were taken with the old bound.

`cap_verify.py`: in every large case that could be retargeted the compiler's blob has other sections (for the int8
convs seen, extra DMA descriptors), so no blob is byte-identical and the check is the device run.

| set | retargeted and run | correct against numpy | output equal to the compiler blob's | highest end | not retargeted |
|---|---|---|---|---|---|
| default | 10 | 10 | 10 | 0x1e1400 | 8 |
| `--held-out` | 9 | 9 | 9 | 0x1b1200 | 5 |

Not retargeted: sizes past 0x1FC000, fp16 cases whose height is not a multiple of 16 (my case list, outside that
retargeter's scope), and templates the compiler had itself split.

Rerun with the new bound (controls passed before, between and after):

- `verify_retarget.py`, five sets: every case now retargets; identical 35 of 49, 13 of 36, 40 of 49, 15 of 36, 27 of 30,
  the rest with other sections; all 200 device runs within 2e-3 of numpy.
- `int8_verify.py` (first, options, held-out), `int8_width_verify.py` (default, held-out options),
  `int8_chain_verify.py --options` and `chain_verify.py --options`: same counts as before, all device runs correct.
- `split_verify.py`: all correct and bit-equal where compared. Sum of median ms, ours / compiler: `--shapes` 19.6 / 9.2,
  `--held-out` 18.4 / 6.1, `--resnet` 49.9 / 14.9. Still slower than the compiler's own split.
- `int8_resnet_cover.py`: **24 of the 53 ResNet50 convs fit** (was 15), 11 distinct shapes, all within one step of numpy
  and equal to the compiler blob's output. Summed launch medians over the 24: ours 3.79 ms, compiler 3.77 ms. Per shape,
  ours was up to 7 % slower where the compiler moves the output with two DMA engines, and faster on 256-512 56x56 stride 2
  (0.219 against 0.337 ms), where the compiler splits the conv.
- Still refused: 256-256 3x3 28x28 stride 2 and 512-1024 1x1 28x28 stride 2. The compiler splits their conv at all seven
  template sizes tried (3 or more DPU variants), so there is no one-task template to start from.

## 14x14 and 7x7 int8 inputs, by padding (`int8_pad.py`)

When height x width is not a multiple of 16 the compiler builds other structures (no element-wise first task; 14x14 as two
conv tasks by rows). We did not reproduce them. Instead the host pads the input on the right with the input zero point, a
real zero like the conv's own padding, to the next width whose output width is a multiple of 16 (x16 for stride 1, x32 for
stride 2), runs the retargeted blob at that shape and crops the output.

| set | cases | identical to compiler's at the padded shape | compiler other sections | refused | NPU within 1 step of numpy and equal to the compiler blob for the unpadded conv |
|---|---|---|---|---|---|
| default | 40 | 31 | 9 | 0 | 40 of 40 |
| `--held-out` | 35 | 19 | 2 | 14 | 21 of 21 |

The refusals are templates the compiler had split (256-256 3x3, 2048-512 1x1). The width rule for stride 2 was made after
a compile-only run showed two value differences (`odu_cfg.nthw`, `offset_addr.nthw_ntk`) at output areas of 7x8 and 3x8;
those blobs were not run. The rule behind that layout choice is not worked out.

**ResNet50 with padding** (`int8_resnet_cover.py`): **29 of the 53 convs fit**, 12 distinct shapes, all within one step of
numpy and bit-equal to the compiler blob's output. Summed launch medians over the 29, three runs: ours 4.81-4.82 ms (host
pad and crop included), compiler 4.79-4.81 ms. One earlier run showed 0.603 ms instead of 0.19 ms for the padded 1024-256
14x14 conv; it did not recur. An unrelated job was using one CPU core of the test machine during the last runs. Padding added
only the five 1024-256 convs. The 24 left: 13 whose 16x16 template has the conv split by the compiler, 6 whose template
differs in the output transfer, 4 past the on-chip bound, and the stem. Smaller template sizes were tried for the first two
groups and did not help.

## What fusing a whole ResNet50 block would gain (compiler-made blobs only)

A one-off measurement (script not kept) to decide whether chains of three or more tasks are worth generating. int8
bottleneck blocks with random quantization, one launch per blob, two runs agreeing within 0.002 ms:

| block | whole block with add, one blob | its three convs, one blob | three single-conv launches (no add) |
|---|---|---|---|
| 256-64-256, 56x56 | 0.395-0.396 ms | 0.304 ms | 0.478-0.479 ms |
| 512-128-512, 28x28 | 0.202-0.204 ms | 0.195-0.196 ms | 0.339-0.341 ms |
| 1024-256-1024, 14x14 | 0.253 ms | 0.249-0.250 ms | 0.425-0.427 ms |

The fused three convs gave the same output as the three launches and took 1.6 to 1.7 times less time. We have not generated
such a blob ourselves.

## Chains of three and more int8 convs (`nchain_retarget.py`)

The compiler's blob for a chain of N convs is the element-wise first task and N conv tasks, each waiting for the barrier the
one before posts; the input, each weight block and the output have their own DMA (at small sizes). So no task, barrier or
work item has to be generated: the retargeter rewrites a compiler-made template of the same channels and kernels.

- **DMAs** are found by on-chip address and length; the compiler reuses addresses, so a weight DMA must also have a relocated
  source and post a barrier its conv waits for.
- **Placement is ours:** an activation only has to miss the buffer its writer reads, and every weight block has memory of
  its own, above the activations. So no barrier edge is needed that the template may lack. No blob can then be byte-identical
  to the compiler's.
- `odu_cfg.mode` ("superdense") is set only on the chain's last conv, whatever the intermediate widths are. The first
  compile-only run had it on intermediate convs too.
- `odu_cfg.nthw` / `offset_addr.nthw_ntk` of the last conv differ from the compiler's at some widths that are not multiples
  of 16 with many output channels. Single convs with the same difference gave bit-identical outputs on the NPU
  (64-256 1x1 at 56x56 and 16x24), so ours are kept.

`nchain_verify.py` compares every other DPU field with the compiler's blob and does not run a blob where one differs.

| set (three and four convs) | cases | refused | not run | NPU output equals the compiler blob's | within 1 step and over 99.9 % equal to numpy |
|---|---|---|---|---|---|
| default | 24 | 0 | 0 | 24 of 24 | 24 of 24 |
| `--held-out` | 24 | 6 | 0 | 18 of 18 | 18 of 18 |
| `--options` | 24 | 0 | 1 (compiler has another task count) | 23 of 23 | 22 of 23 |
| `--held-out --options` | 24 | 6 | 0 | 18 of 18 | 17 of 18 |

The two outside the numpy criterion were within one step, with 99.65 % and 99.85 % equal; the compiler's blob gave the same
bytes. Controls passed before and after. Refused: a first task with another number of parts, and one size past the bound.

**ResNet50 bottleneck convs** (`nchain_speed.py`, random int8 quantization, kernels 1-3-1, two runs):

| channels, size | ours, one blob | compiler, one blob | three single-conv launches |
|---|---|---|---|
| 64-64-64-256, 56x56 | 0.236-0.237 ms | 0.225-0.226 ms | 0.406-0.408 ms |
| 256-64-64-256, 56x56 | 0.308-0.309 ms | 0.290 ms | 0.470-0.474 ms |
| 256-128-128-512, 56x56, middle stride 2 | 0.252-0.253 ms | 0.238-0.239 ms | 0.441-0.445 ms |
| 512-128-128-512, 28x28 | 0.199 ms | 0.194 ms | 0.337 ms |

Ours gave the same output as both others, is 1.5 to 1.75 times faster than three launches and 3 to 6 % slower than the
compiler's fused blob. The residual add of the block is not in the blob.

Limits: int8 only; a compiler-made template with the same channels, kernels and number of first-task parts; templates with
more than one DMA for the input, the output or a weight block are refused; no add, pooling or branch; chains were not tried
on 14x14 or 7x7 inputs (host padding is not exact inside a chain once a conv has a bias).

## Output-channel groups, and ResNet50 coverage (`int8_group.py`, `int8_resnet_cover.py`)

Where no single blob can be made (the compiler split the template itself, or the conv does not fit on chip), the output
channels are split into equal groups, one retargeted blob each, and the host concatenates. In int8 every output channel is
computed and requantized on its own, so this is the same conv.

**All 52 ResNet50 convs other than the stem (3 input channels) run:** 29 in one blob, 23 in 2 to 8 blobs; 22 distinct
shapes, random int8 quantization (not the model's), each conv on its own with random input, all within one step of numpy.
Output equal to the compiler's blob: 20 of 22 shapes (below).

| summed launch medians | ours, two runs | compiler, two runs |
|---|---|---|
| 29 one-blob convs | 5.21-5.24 ms | 5.83-5.89 ms |
| 23 grouped convs | 14.86-17.44 ms | 3.78-3.84 ms |
| all 52 | 20.09-22.66 ms | 9.67-9.68 ms |

Grouping gives coverage, not speed. Single entries moved a lot between runs (a grouped 8-blob conv at 1.3 and 7.3 ms, another
at 4.5 and 0.95 ms; the compiler's 1024-256 14x14 at 0.19 to 0.34 ms across sessions), so the one-blob sums do not show
that either side is faster. An unrelated job was using a CPU core of the test machine; whether that is the cause is not known.

**The two unequal shapes are 1x1 convs with stride 2** (256-512 at 56x56, 1024-2048 at 14x14): 2 of 401408 and 1 of 100352
outputs differed by one step, each within 5e-6 of a rounding tie, where the compiler's value equals the double-precision
numpy one. For a 1x1 stride-2 conv the compiler builds another program (extra per-channel records, one per input channel), and
about a quarter of its multipliers differ from `channel_records()` by one unit in the last place. At stride 1, and for 3x3 at
stride 2, every channel's multiplier is in the compiler's blob (checked on up to 2048 channels). Five other rounding orders
did not reproduce the stride-2 1x1 constants. So for such convs bit equality with the compiler is not to be expected; earlier
equal results on them met no tie. Our blob computes the stride-2 conv directly.

## Quantized ResNet50 end to end, real weights (`e2e_resnet50.py`)

Model: `resnet50_qdq_inet.onnx` (onnxsim's int8 quantization, calibrated on Imagenette training images). Images: the 100
Imagenette validation images listed for the earlier held-out evaluation (ten classes; none is in the calibration list).
Every conv but the stem runs on retargeted blobs with the model's weights; the stem on a compiler blob; add, max pool,
average pool and the classifier in numpy on the host.

| path | top-1 on the 100 images | same top-1 as onnxruntime | median time per image, two runs, idle host |
|---|---|---|---|
| onnxruntime, CPU, same QDQ model | 87 | | not timed |
| ours, one conv at a time | 86 | 99 | 59.2-61.0 ms |
| ours, one conv at a time, `--turbo` | 86 | 99 | 49.0-50.3 ms |
| ours, `--blocks` | 88 | 99 | 45.2-45.8 ms |
| ours, `--blocks --turbo` | 88 | 99 | 37.6-38.0 ms |
| OpenVINO, whole model compiled for the NPU | 86 | not compared | 2.41-2.46 ms |
| OpenVINO, whole model, `--turbo` | 86 | not compared | 1.33-1.34 ms |

On 100 images a difference of one or two is not meaningful. On the first image 50 of 52 retargeted convs equalled a compiler
blob of the same conv with the real weights, and with blocks 39 of 42 convs and blocks; the unequal ones are all 1x1
stride-2 downsample convs (above), off by at most one step. All five fused blocks were equal.

Best case (idle, `--blocks --turbo`): NPU launches 18.5 ms, host operators 15.4 ms, host padding, cropping and
concatenation about 4 ms per image. The whole-model compile remains about 28 times faster.

### Why launches were slow inside the run (`launch_slowdown.py`)

Earlier runs of this script gave 113-119 ms per image with 75-90 ms in NPU launches, against 20-23 ms for the same launches
replayed back to back. Two things were behind it.

1. **The NPU clock.** With launches spaced out, the driver reports 950 MHz and each launch keeps the NPU busy about 2.5 times
   longer than at 1900 MHz. `NPU_TURBO` (a per-model property, no root needed; it may raise power draw) holds 1900 MHz. One
   1x1 conv on an idle host, first of two rounds, median launch (NPU busy time):

   | before each launch | default | `NPU_TURBO` |
   |---|---|---|
   | nothing | 0.266 ms (0.195) | 0.182 ms (0.107) |
   | 10 ms of busy host | 0.430 ms (0.279) | 0.156 ms (0.114) |
   | 10 ms asleep | 0.921 ms (0.293) | 0.339 ms (0.115) |
   | 32 MB read and written | 0.487 ms (0.276) | 0.227 ms (0.124) |

   The default clock also depends on history (a default run right after a turbo one stayed at 1900 MHz), and the numbers
   move between rounds and sessions. What remains with turbo after a sleep is not NPU busy time. In the end-to-end replay on
   an idle host, 10 ms of busy host before each launch cost 37-42 ms summed by default and 13-14 ms with turbo.

2. **Another job on the test machine.** An unrelated process was using a CPU core during the earlier runs. With the host idle
   the same run took 59-61 ms. A single busy-loop process of ours, started on purpose, raised NPU launch time per image from
   29-31 to 48-64 ms by default, from 20 to 37-39 ms with turbo, and from 18.5 to 38 ms with blocks and turbo (end to end
   37.6-38.0 to 52.6-54.0 ms). So CPU contention slows the launches themselves. One default run with the busy loop took
   117 ms against 65 ms for the other; that spread is unexplained.

Timings in the sections above that were taken on 2026-12-05 may include that job. Comparisons there ran their contenders
alternately, but absolute numbers should be taken as upper bounds.

## int8 identity blocks in one blob (`block_retarget.py`)

`x -> conv 1x1 -> conv 3x3 -> conv 1x1 -> add x`, quantized as in ResNet50 (input zero point 0, Relu as zero point 0). The
compiler's unsplit blob is a first task, three conv tasks and the add, in a chain; the input is loaded twice from DDR, the
second time into a buffer of its own for the add. The first task and the add each read one operand through the weight
pointer. Views of the flat buffer: first task as `int8_retarget.first_task` but always in one part; add as (H, C, W) if W is
a multiple of 16, else (W, H, C).

**The add's constants.** From npu_compiler's `EltwiseQuantizationApproximation` (read, then reimplemented in
`add_constants()`): each of the two input scales and the inverse output scale becomes a 15-bit truncated mantissa and a
shift; the inputs are aligned to the finer shift if both still fit 16 bits, else to the coarser one. It reproduced all three
constants of 48 compiled blocks. (Before reading the source, a fit explained 45 of the 48.)

| `block_verify.py` set | cases | refused | NPU output equals the compiler blob's | within 1 step of numpy |
|---|---|---|---|---|
| default | 28 | 0 | 28 of 28 | 28 of 28 |
| `--options` | 28 | 0 | 28 of 28 | 28 of 28 |
| `--held-out` | 18 | 1 (past the memory bound) | 17 of 17 | 17 of 17 |
| `--held-out --options` | 18 | 1 | 17 of 17 | 17 of 17 |

"Within 1 step" here also requires over 99 % equal. No blob is byte-identical (our placement). The two output-layout fields of
the conv tasks may differ from the compiler's, as for chains.

How it got there:

- The first compile-only run had `odu_cfg.mode` wrong on the conv before the add (it takes "superdense" like a final output),
  and two templates were refused because both input loads target one address (the second one is the one that waits).
- The first held-out device runs were **wrong for all ten 512-128-128-512 cases** (about half of the values off) although the
  field comparison passed. Cause: the first task names its operand in `tensor_start` and `act_offset1..3`, which were left at
  the template's value; the other templates start their input where we do, so it did not show. The comparison skips address
  fields. `block_verify.py` now also checks that those fields agree with each other.
- While looking for that, we saw that in the 256 and 512 templates the second input load waits only for the first task, not
  for conv 1, so it must not use the reordered input's memory. `place()` follows the template's wait. That a violation
  breaks the result was not demonstrated.

**Speed** (`block_speed.py`, random quantization, two runs within 0.002 ms):

| block | ours | compiler | our three-conv chain, without the add | three launches, without the add |
|---|---|---|---|---|
| 256-64-64-256, 56x56 | 0.324-0.325 ms | 0.305-0.306 ms | 0.308-0.309 ms | 0.474-0.476 ms |
| 512-128-128-512, 28x28 | 0.208 ms | 0.198-0.199 ms | 0.200 ms | 0.340 ms |

Of ResNet50's 12 identity blocks five qualify (56x56 and 28x28); those at 14x14 and 7x7 do not (height x width not a
multiple of 16, and zero-point padding is not exact inside a block once a conv has a bias). Downsample blocks are not handled.

## Our own scheduler: two identity blocks in one blob (`blob_sched.py`)

The retargeters above keep a template's tasks, transfers and barriers. `blob_sched.py` generates them: it chains N identity
blocks and writes the DMA lists, the barrier tables, the work-item heads (through their relocations) and the ELF image. From
a compiler-made one-block blob it takes the sections that do not depend on the task count, one DMA descriptor of each kind
as a bit pattern, and, through `block_retarget.py`, the DPU descriptors of the five tasks.

**The program**, as read off compiler blobs of 2 to 23 tasks:

- DMA list 0.0: barrier table to the barrier FIFO (`0x2F010000`); the DPU invariants and variants to on-chip memory, ending
  at offsets `0x6800` and `0xCC00`; an empty transfer posting the start barrier; 4 bytes (the variants' start offset / 32) to
  the DPU FIFO (`0x2F000000`); then input loads. List 1.0 here holds the weight loads, list 0.1 the output.
- Barrier table: 16 physical barriers, four u32 slots each, `producers | consumers << 16`; slot k is the k-th use. The final
  barrier has `0x100` added to its producers. `program.managedBarrier` has 24 bytes per use (next use, counts, physical id).
- Task and DMA masks name physical barriers. A DPU invariant also names the barrier it waits for as a group of eight
  (`group_`, a bitmap) and a bit in it (`mask_`).
- `program.mapped_inference` words at 4 and 0x50 are the final barrier's index and the barrier count; no other section but
  those listed depends on the count (compared between a 3-conv chain and a block of the same I/O).
- Written into the descriptors without any relocation in the blob: each variant's invariant address (twice) and index; the
  invariant's own address / 32 in the upper half of the word at 0x34; the variant's own address / 32, lowest bit dropped, in
  the upper half of `dpu_cfg`; in `var_cfg`, a next-variant bit and that variant's address / 32.
- The DMA `ord` flag is set on the first descriptor of each list and on the DPU FIFO write.

**Placement** is ours: buffers have lifetimes in task order and are first-fit against everything alive at the same time;
weights are loaded as early as they fit, a later load waiting for the barrier of the first task its memory is free from; a
block's add may write over its first operand. The second block reads the first block's add output where it is: no second
input load, its first task reorders it.

**Limits.** (Of this first version: no reuse of physical barriers, so two blocks at most; lifted below.) Only identity
blocks, all of one shape.

**Device** (`blob_sched_verify.py`, random quantization, 12 cases and 12 held-out ones, one and two blocks):

| set | one-block cases bit-equal to the compiler's | two-block cases bit-equal to the compiler's blobs |
|---|---|---|
| default | 6 of 6 | 6 of 6 (against its two blobs in turn and its one blob) |
| `--held-out` | 6 of 6 | 6 of 6 (against its two blobs in turn) |

One-block outputs are within 1 step of numpy and over 99 % equal; two-block ones within 2 steps (rounding differences carry
into the second block), which the compiler's blobs share bit for bit.

How it got there:

- One-block programs were right on the first device run. **The first two-block program hung the NPU**
  (`ZE_RESULT_ERROR_DEVICE_LOST`; the device reset itself and a control run passed). Causes, found by comparing with the
  compiler's blob of the same two blocks, not by retrying on the device: the invariant's and the variant's own addresses and
  the next-variant link, all copied from the template. In a one-block program they happened to be right.
  `blob_sched_verify.py --positions` now applies the position rules to compiler blobs and requires that nothing changes.
- A build-time assertion had caught the group encoding for barriers above 7.
- The compiler builds two such blocks as nine tasks, not ten: the second block's first conv reads the add output directly,
  the add being done in the conv layout. We have not reproduced that.
- A 56x56 case first seemed to show the compiler's blobs wrong by up to 85 steps. The test's own quantization had pushed a
  conv's real range past fp16's 65504; the compiler then narrows that quantization (scale 385.4, zero point 69 became 361.2,
  74) and computes something else than the QDQ graph does on the CPU (ONNX Runtime, equal to our numpy reference). The test
  now keeps ranges well inside.

**Speed** (`blob_sched_speed.py`, two runs with no other load before or after, medians, ms; all four outputs equal):

| two blocks | ours, one blob | ours, two blobs | compiler, one blob | compiler, two blobs |
|---|---|---|---|---|
| 64-16-16-64, 28x28 | 0.122-0.129 | 0.203-0.216 | 0.111-0.121 | 0.209-0.221 |
| 256-64-64-256, 56x56 | 0.586-0.589 | 0.707-0.714 | 0.458-0.462 | 0.677-0.681 |
| 512-128-128-512, 28x28 | 0.380-0.382 | 0.503-0.508 | 0.310-0.315 | 0.482-0.491 |
| 64-16-16-64, 28x28, `NPU_TURBO` | 0.092 | 0.154-0.155 | 0.085 | 0.155 |
| 256-64-64-256, 56x56, `NPU_TURBO` | 0.612-0.637 | 0.713-0.740 | 0.476-0.499 | 0.670-0.702 |
| 512-128-128-512, 28x28, `NPU_TURBO` | 0.293-0.294 | 0.366-0.367 | 0.221 | 0.346-0.347 |

One blob saves 40 % over two launches at 64 channels and 14-25 % on the two ResNet50 shapes; the compiler's one blob is a
further 7-9 % faster than ours at 64 channels and 18-25 % on the others. We have not measured where that difference goes
(it also builds nine tasks instead of ten). At 56x56 `NPU_TURBO` measured slower than the default in both runs; unexplained.
Making our blob took 9-22 ms in Python, against 132-154 ms for `compile_tool` including process startup; ours also needs a
compiler-made one-block template of the same channels.

A first timing pass overlapped another job on the host and is not used.

### Reusing barriers: up to six blocks

5N + 3 barriers are needed, so from three blocks on physical barriers are used more than once.

**The hazard.** Masks name physical barriers only. Anything that looks at or signals use v while use v - 16 is not yet over
would act on the wrong one. The compiler's longer chains guard against it in two ways, both copied here:

- a load waits for a barrier close below the one it posts (here at most 8 below);
- the output list does not wait for its barrier from the start: it first holds empty transfers ("relays"), each waiting for
  use w and posting w + 1, ahead of the output transfer. Without them the head of that list would look at its barrier before
  its earlier uses are over.

The relays need a relocation section for list 0.1 that a one-block blob lacks; it is appended to the ELF.

**Past 32 tasks** (read from compiler chains of 40 and 70 convs, not implemented): one descriptor load holds 32 invariants
and 32 variants; the compiler uses a second region and refills the first, and beyond 64 barrier uses it refills the barrier
FIFO with DMAs. So `blob_sched.py` stops at 30 tasks, six blocks, 33 barrier uses.

**Host check** (`barrier_check.py`): builds what must happen before what from task order, list order and waits, and requires
that every signal and waiter of use v - 16 is done before anything can look at or signal use v. The model is ours. Compiler
blobs of 2 to 41 tasks pass it; every program of ours with three or more blocks fails it when built without relays.
`blob_sched_verify.py` runs it, and the position check, on every blob before it goes to the device.

**Device** (`blob_sched_verify.py --blocks 1 2 3 4 6`, default and `--held-out` sets):

| | cases | refused | bit-equal to the compiler's one-block blobs in turn | compiler's one blob of all blocks differs from ours |
|---|---|---|---|---|
| default | 30 | 3 (256 channels at 56x56, three blocks or more: activations do not fit our first-fit placement) | 27 of 27 | 0 of 21 |
| `--held-out` | 30 | 0 | 30 of 30 | 0 of 24 |

Against numpy rounded after every block the difference grows with the number of blocks, to 4 steps at six; the compiler's
blobs share it bit for bit. No device errors in these runs.

- `barrier_check.py` first rejected a correct held-out program: it assumed the barriers posted along a list only increase,
  but a weight for a later task may be loaded earlier. A posted use is now taken relative to its own transfer's wait.
- Chaining four random quantizations drove scales to 1e-7, which `compile_tool` refused ("postShift is not supported").
  The test now keeps each block's output scale near its input scale, so the one- and two-block numbers above this subsection
  were measured with different quantizations from these.

**Speed** (`blob_sched_speed.py`, two runs with no other load before or after, medians, ms; all outputs equal):

| blocks | ours, one blob | ours, one blob per block | compiler, one blob |
|---|---|---|---|
| 2 x 64-16-16-64, 28x28 | 0.127-0.137 | 0.207-0.227 | 0.116-0.125 |
| 4 x 64-16-16-64, 28x28 | 0.141-0.148 | 0.386-0.395 | 0.116-0.124 |
| 6 x 64-16-16-64, 28x28 | 0.166 | 0.574-0.575 | 0.124 |
| 2 x 256-64-64-256, 56x56 | 0.609-0.611 | 0.746-0.748 | 0.481-0.486 |
| 2 x 512-128-128-512, 28x28 | 0.380 | 0.502 | 0.310-0.311 |
| 3 x 512-128-128-512, 28x28 | 0.491-0.492 | 0.722-0.726 | 0.347 |
| 6 x 256-64-64-256, 28x28 | 0.423-0.424 | 0.957-0.958 | 0.247-0.249 |
| 2 x 64-16-16-64, `NPU_TURBO` | 0.092 | 0.154-0.155 | 0.084-0.085 |
| 4 x 64-16-16-64, `NPU_TURBO` | 0.105 | 0.266 | 0.080 |
| 6 x 64-16-16-64, `NPU_TURBO` | 0.128-0.129 | 0.396-0.398 | 0.088-0.089 |
| 2 x 256-64-64-256, 56x56, `NPU_TURBO` | 0.479-0.480 | 0.578-0.579 | 0.342 |
| 2 x 512-128-128-512, `NPU_TURBO` | 0.293 | 0.367 | 0.221 |
| 3 x 512-128-128-512, `NPU_TURBO` | 0.397 | 0.544-0.545 | 0.258 |
| 6 x 256-64-64-256, `NPU_TURBO` | 0.347-0.349 | 0.657-0.659 | 0.177-0.178 |

The longer the run, the more one blob saves over a launch per block (6 blocks: 2.3 to 3.5 times faster, turbo 1.9 to 3.1),
and the further we fall behind the compiler's one blob (6 x 256 channels: 1.7 times its time, turbo 2.0): each further block
costs us more than it costs the compiler (third 512-channel block: 0.11 ms against 0.04 ms). Not investigated. Making our
blob took 6-35 ms in Python.

In these runs turbo was faster than the default on the 56x56 case, unlike the two-block table above; that observation did
not repeat.

### Joining blocks as the compiler does: one task fewer per block

Why we fell behind with each block: the compiler's blob of three identity blocks has 13 tasks, ours had 15. It copies only
the first block's input into the layout the convs read. From then on, third convs and adds work in that layout, each later
block's first conv and add read the add before directly, and only the last add writes the network's output layout.

Against our one-block descriptors this changes little (compiler chains at eight shapes):

- third conv: `odu_cfg.mode` 0 and `permutation` 0;
- add: size `(x, y, z) = (width, height, channels)` for every width; the last one has `permutation` 5 and, for widths that
  are not multiples of 16, `mode` 1; its second operand (`weight_start`) is what the block's first conv reads;
- an add that does not change layout may write over its first operand, as the compiler does at 56x56.

`position()` now also sets the invariant's `nvar_tag` (task index + 1). It had been left as the template's in all earlier
multi-block blobs, which nevertheless ran correctly.

`blob_sched.py` builds this ("chained", 4 N + 1 tasks, no second input load, up to seven blocks) and falls back to the
old five tasks per block ("separate") when the activations do not fit: the last add cannot write over its operand, so two
blocks of 256 channels at 56x56 use the old layout. (For that shape the compiler splits the last tasks in two.)

**Host check:** `blob_sched_verify.py` compares every DPU field of a chained program of two or more blocks with the
compiler's blob of the same blocks, apart from placement and ordering, and does not run a program with a difference.

**Device** (`blob_sched_verify.py --blocks 1 2 3 4 6 7`, default and `--held-out` sets; one block is built the old way):

| | cases | refused | bit-equal to the compiler's one-block blobs in turn | compiler's one blob of all blocks differs from ours |
|---|---|---|---|---|
| default | 36 | 4 (256 channels at 56x56, three blocks or more) | 32 of 32 | 0 of 26 |
| `--held-out` | 36 | 0 | 36 of 36 | 0 of 30 |

All DPU fields equalled the compiler's in all 55 chained programs it was compared on. No device errors.

**Speed** (`blob_sched_speed.py`, `NPU_TURBO`, two runs agreeing to about 1 %, medians, ms; all outputs equal). Each run
started with the host idle; another job's python process was seen right after each.

| blocks | ours, chained | ours, separate | ours, one blob per block | compiler, one blob |
|---|---|---|---|---|
| 2 x 64-16-16-64, 28x28 | 0.085 | 0.092-0.093 | 0.156 | 0.085 |
| 4 x 64-16-16-64, 28x28 | 0.092 | 0.116 | 0.304-0.306 | 0.092 |
| 6 x 64-16-16-64, 28x28 | 0.100 | 0.140 | 0.455-0.456 | 0.100 |
| 2 x 512-128-128-512, 28x28 | 0.249-0.250 | 0.312 | 0.395 | 0.241-0.242 |
| 3 x 512-128-128-512, 28x28 | 0.286-0.287 | 0.412 | 0.579-0.580 | 0.279 |
| 6 x 256-64-64-256, 28x28 | 0.197 | 0.358 | 0.713-0.715 | 0.191 |
| 2 x 256-64-64-256, 56x56 | (does not fit: separate) | 0.506-0.507 | 0.614 | 0.370 |

Chained, our one blob is within 4 % of the compiler's on every case that fits, at the default clock too. The gap that grew
with each block was the extra copy and what came with it. What is left is the 56x56 pair (1.37 times the compiler's time),
which needs the compiler's splitting of the last tasks or a placement that makes room otherwise.

### Blocks with a convolution shortcut, and runs that change shape

ResNet50's downsample blocks. The compiler's unsplit blob of one is six tasks in a chain: the input copy, the shortcut
conv, the three convs and the add. `down_block.py` rewrites the descriptors of a stride 2 template for either stride and
checks first that the rules reproduce the template's own values. Against the identity block, the only new quantization
field is the add's second zero point, in `mpe_wtbias`; its multipliers follow `add_constants()` with that zero point.

`blob_sched.run()` now takes a list of blocks whose channels and size change along the run. Blocks after the first read
the add before them directly, shortcut included, so only the run's last add changes layout. The refactoring left every
byte of the identity-only blobs as it was (120 combinations compared by hash).

**The first downsample blob hung the NPU** (`ZE_RESULT_ERROR_DEVICE_LOST`; the device reset itself and the control run
passed). Cause, found on the host and not by retrying: the graph metadata declared the skeleton's output channels (64),
not the run's (128), so the runtime would have given the output transfer a buffer half the size it writes. The retargeters
never write the channel counts, which they keep. With the counts written the same case ran, bit-equal to the compiler's.
The DPU field comparison could not see this; `blob_sched_run_verify.py` now also requires the graph's input and output to
be declared as in the compiler's blob of the same run.

**Device** (`blob_sched_run_verify.py`, random int8 quantization):

| set | cases | refused | bit-equal to the compiler's one-block blobs in turn, and to its one blob of the run | DPU fields compared and equal |
|---|---|---|---|---|
| default | 12 | 2 (a 64-256 shortcut block at 56x56 whose add must change layout, alone or before one identity block: activations do not fit) | 10 of 10 | 10 |
| `--held-out` | 8 | 0 | 8 of 8 | 8 |

Among them ResNet50's first two stages (layer1 and layer2: seven blocks, 56x56 to 28x28, 31 tasks) as one blob. Against
numpy rounded after every block the difference reaches 5 steps there; the compiler's blobs give the same bytes as ours.
One held-out case of my list had a width of 64, outside the retargeter's scope, and was changed to 32 before any device
run. Control runs passed before, between and after.

**Speed** (`blob_sched_speed.py --runs`, random quantization, two runs with no other load before or after, medians, ms;
all outputs equal):

| ResNet50 stages, input 56x56 | ours, one blob | compiler, one blob | compiler, one blob per block |
|---|---|---|---|
| layer2.0 (one downsample block) | 0.317-0.325 | 0.305-0.306 | 0.305-0.310 |
| layer2 (4 blocks) | 0.470-0.477 | 0.458-0.463 | 0.928-0.961 |
| layer1 + layer2 (7 blocks) | 0.544-0.546 | 0.555-0.560 | 1.806-1.862 |
| layer2.0, `NPU_TURBO` | 0.248-0.251 | 0.235-0.236 | 0.234-0.239 |
| layer2, `NPU_TURBO` | 0.365-0.366 | 0.354 | 0.735 |
| layer1 + layer2, `NPU_TURBO` | 0.469-0.470 | 0.478-0.480 | 1.475-1.477 |

On the seven blocks ours took about 2 % less time than the compiler's one blob, and on one blob a third or less of the
time of one compiler blob per block; on one downsample block it takes 4 to 7 % more. Making ours took 17-48 ms in Python,
not counting the one-block templates the compiler makes for each block shape. Not yet run inside the end-to-end ResNet50.

## Transformers

### Where a ViT encoder layer's time goes (compiler-made blobs, profiled)

A pre-LayerNorm ViT-B encoder layer (196 tokens, hidden 768, 12 heads, MLP 3072; GELU in its erf form) built in ONNX,
compiled whole, run with OpenVINO's per-layer profiling (`PERF_COUNT`). One int8 version (QDQ around every MatMul, uint8
activations, int8 per-channel weights), median launch 2.0 ms, turbo or not:

| op | where | profiled ms |
|---|---|---|
| 8 MatMul (6 linear layers, Q K^T, P V) | DPU | 1.1 (P V alone 0.6, Q K^T 0.05: same work) |
| Softmax | SHAVE | 0.34 |
| 2 residual Add | DPU | 0.29 (one 0.28, the other 0.008) |
| 3 FakeQuantize | DPU | 0.19 |
| 2 MVN (LayerNorm) | SHAVE | 0.19 |

The profiled times overlap (their sum is above the launch time), so they say where work is, not what it costs alone. The
float version replaces Softmax and the attention matmuls by one SHAVE `ScaledDotProductAttention` (0.44 ms) and takes
2.2-2.3 ms. GELU did not show up as an operation of its own in either. Not investigated: why P V costs twelve times Q K^T,
and why one residual add costs thirty times the other.

### Linear layers are the conv tasks we already generate

An int8 linear layer on tokens [1, S, H] compiles to one 1x1 conv task, without the copy task of a conv: tokens are
already in the layout the DPU's convs use (channels innermost). The view is x = 4, y = S / 4 (for S a multiple of 4; 197
tokens become 4 x 50, 50 tokens 5 x 10), and the output stays in that layout (`odu_cfg.mode` 0, `permutation` 0). Its
fields are those of the 1x1 conv of the same channels at that view. An MLP block (linear, linear, residual add) is three
DPU tasks in a chain; with a GELU between the linear layers the compiler adds two SHAVE tasks and splits the DPU work in
halves to overlap them.

The add's view is either the linear layers' (4, S / 4, H) or flat (x, y, 16), x the largest divisor of S * H / 16 not above
its square root. Over 50 compiled (S, H) pairs the compiler took the first exactly when S >= H and S is a multiple of 16.
That rule was read off blobs, not the compiler's source; the held-out case (200 tokens, hidden 160) disproved a first
version (multiple of 8), so the held-out set below helped shape it.

### MLP blocks from our scheduler (`mlp_block.py`)

`blob_sched.run()` takes MLP blocks (no activation between the two linear layers: GELU needs SHAVE; zero points are free
everywhere, unlike the conv blocks). Each block reads the one before where it is, the first linear layer's weights load at
the start, and the graph's input and output are declared as token tensors (`reshape_tokens()`: the token count stands where
a 4-D tensor has its channels). The scheduler's buffer planning was made generic for this (blocks list their tasks and
what each reads); conv runs stayed byte-identical (120 identity and 20 downsample combinations compared by hash).

On the way: a first test quantization let scales grow block after block, and the compiler's whole-run blob then used other
zero points for the last block than the graph says (as with the fp16 range narrowing above); the test now keeps each
block's output scale near its input scale. The field comparison caught both that and the wrong add view before any device
run.

**Device** (`blob_sched_mlp_verify.py`, random int8 quantization, 1 to 8 blocks, 32 to 512 tokens, hidden 48 to 256):

| set | cases | bit-equal to the compiler's one-block blobs in turn, and to its one blob of the run | DPU fields compared and equal |
|---|---|---|---|
| default | 10 | 10 of 10 | 10 |
| `--held-out` | 6 | 6 of 6 | 6 |

Control runs passed before, between and after; no device errors.

**Speed** (`blob_sched_speed.py --mlp`, medians, ms, two runs; host idle before each, another python process seen after the
second):

| run | ours, one blob | compiler, one blob | compiler, one blob per block |
|---|---|---|---|
| 2 x 128-512-128, 128 tokens, `NPU_TURBO` | 0.076 | 0.076 | 0.139 |
| 6 x 128-512-128, 128 tokens, `NPU_TURBO` | 0.092 | 0.094 | 0.405-0.414 |
| 4 x 192-768-192, 196 tokens, `NPU_TURBO` | 0.111-0.122 | 0.113-0.124 | 0.280-0.322 |
| 4 x 64-256-64, 512 tokens, `NPU_TURBO` | 0.090 | 0.090-0.091 | 0.274 |
| 6 x 128-512-128, 128 tokens | 0.133-0.136 | 0.133-0.136 | 0.600-0.609 |

The same speed as the compiler's one blob. (Making ours took 18-25 ms where the one-block template was already compiled;
the 120-180 ms lines include compiling it.)

### What a whole transformer layer still needs

Q, K, V and output projections are linear layers of the kind above (no residual for Q, K, V). Missing: the attention
matmuls (both operands activations; the compiler runs them on the DPU), and Softmax, LayerNorm and GELU, which the compiler
runs as SHAVE kernels. For those the template approach would mean taking its SHAVE kernel binaries and writing their
invocations (`task.shave.range`, `task.shave.invocation`), not yet decoded.

### Linear layers whose weights do not fit on chip (`linear_block.py`, `blob_sched.linear()`)

PLaMo 3's decode-step projections hold 7.5 to 50 MB of int8 weights; on-chip memory is 2 MB. How the compiler builds
such a layer on 1 to 32 tokens (compiled blobs, K 512 to 3072, N up to 20480):

- one 1x1 conv task per chunk of c output channels, all reading the same input; c is the largest multiple of 16 dividing N
  whose weight block stays under about 600 KB (160 for K = 2560 and 3072, 128 for qkv's N = 4096, 256 for K = 2048);
- two weight buffers, chunk i's load waiting for task i - 2; the loads alternate between DMA lists 0.0 and 1.0;
- two output buffers; each chunk's output goes straight to its columns of the network output with one transfer (rows of c
  bytes, destination stride N: `num_dim` 1, `dim_size_dst_1` = `list_size_dst` = S - 1, `width_dst` c), the transfers
  alternating between lists 0.1 and 1.1, each freeing its buffer for task i + 2;
- the view is x = min(4, S / 4) (1 below 4 tokens), y = S / x, z = K (1 x 4 at 4 tokens, 4 x 8 at 32);
- 2560 -> 10240 becomes 64 tasks (the second descriptor region), 2560 -> 20480 129 tasks of mixed chunks, and
  10240 -> 2560 (MLP down) 65 tasks that split K instead. Those are past what we generate.

A one-chunk template ([4, K] x [K, c]) is one task with its weight load split in two halves, one per DMA list; at K = 2048
the compiler splits even that into two tasks of 128, and we then use 128-channel chunks (twice the compiler's tasks).

`blob_sched.linear()` builds the program: the template's task per chunk, the template's transfers as bit patterns, two
weight and two output buffers, chunk i's weights on list 1.0 (even) or 0.0 (odd), all outputs on list 0.1 (a list 1.1 would
be a new ELF section the program headers do not know). The token tensors' metadata now also changes row lengths
(`reshape_linear()`). The scheduler's list and ELF writing moved into `finish()` and `make_entry()`; identity, downsample
and MLP blobs stayed byte-identical (108 hashes).

**Host gates** (`blob_sched_linear_verify.py`): barrier check, positions, input/output declaration, every field of the input,
weight and output transfers but addresses, barriers and links (widths too where the chunks are the compiler's), and the DPU
fields where task counts match. All 18 cases passed them before any device run.

**Device** (random int8 quantization, 1 to 32 tokens):

| set | cases | bit-equal to the compiler's blob | DPU fields compared and equal |
|---|---|---|---|
| default (PLaMo's o 3072 -> 2560 and qkv 2560 -> 4096 among them) | 12 | 12 of 12 | 9 |
| `--held-out` | 6 | 6 of 6 | 2 |

Controls passed before, between and after; no device errors. The test quantization saturates 8 to 19 % of the outputs
(its output scale assumes a narrower input spread); the outputs still spread over about 70 steps.


**Speed** (`blob_sched_speed.py --linear`, two runs with no other load before or after, medians, ms; outputs equal):

| layer | ours | compiler | ours, `NPU_TURBO` | compiler, `NPU_TURBO` |
|---|---|---|---|---|
| PLaMo o, 4 tokens, 3072 -> 2560 (7.5 MB) | 0.263 | 0.261-0.265 | 0.232-0.240 | 0.230-0.240 |
| PLaMo qkv, 4 tokens, 2560 -> 4096 (10 MB) | 0.313-0.333 | 0.312-0.336 | 0.285 | 0.286 |
| 1 token, 2560 -> 2560 (6.2 MB) | 0.230-0.231 | 0.231-0.232 | 0.196-0.198 | 0.196-0.197 |
| 32 tokens, 2560 -> 2560 | 0.245-0.252 | 0.245-0.255 | 0.201-0.202 | 0.201 |
| 4 tokens, 2048 -> 2048 (4 MB) | 0.192-0.197 | 0.189-0.196 | 0.148 | 0.146 |

The same speed as the compiler's blob, with all outputs on one list instead of two and, at K = 2048, twice its tasks.
With turbo, about 35 GB/s of weights: bound by the weight stream, as the whole-model decode is. Making ours took 18-43 ms;
the one-chunk template is compiled once per (K, c).

Not done here: layers of more than 32 tasks (below) and the K split the compiler uses for the down projection
(10240 -> 2560).

### Linear layers of more than 32 tasks (`blob_sched.linear()`, `--big`)

How the driver's compiler (8.3) runs 64 and 129 tasks, read from its blobs of 2560 -> 10240 and 2560 -> 20480:

- **Descriptors** go in a ring of 64 slots in two regions of 32: invariants at 0x3C00 (region A, which ends at 0x6800
  where up to 32 tasks have always ended) and 0x6800 (B); variants at 0xB000 and 0xE800. Batch b of 32 tasks goes to
  region b % 2; a last batch of fewer than 32 sits at the end of its region (task 128 of 129 in slot 31 of A). Each
  variant links to the next task's slot, across regions too. The head of list 0.0 loads both regions (4 transfers); a
  later batch is reloaded mid-program into its region; `mapped_inference` changes only in the final barrier and the
  barrier count.
- **Barriers past 64.** The first FIFO write (256 bytes to 0x2F010000) gives each of the 16 physical barriers the counts
  of its first four uses (rows of 16 bytes, 0x20 apart). Later uses are pushed: 128 bytes, the next four uses of eight
  physical barriers (0-7 at 0x2F010000, 8-15 at 0x2F010100), from blocks of the constant buffer right after the first
  table; a block for the last round holds zeros for barriers that do not exist. The compiler waits, before pushing a
  half, for the barrier just after that half's last earlier use (56 and 64 for round 1, 120 for round 2).
- `dma_cfg_fields_ord` is set on the list heads, the DPU FIFO write and the pushes only; we read it as "wait for what came
  before in this list". The compiler's reloads are not ordered; it adds three barriers of its own around them (135 for
  129 tasks, where our chain would have 132).

What `linear()` does past 32 tasks: the same ring and slots, both regions at the start, and our own simpler ordering for
the rest. Batch b (b >= 2) is reloaded by two transfers placed in the list of chunk 32 b - 16's weight load, just before it,
waiting for what that load waits for (its region's earlier tasks are long done), and that load is ordered, so its signal,
and every task after it, comes after the reload. The push of round r, half h goes the same way before the load that
signals barrier 64 r + 8 h - 1, the barrier just below the pushed ones; `check_pushes()` checks that every transfer and
task that touches a pushed barrier comes after its push in the list or waits for a barrier that implies it. Up to 32 tasks
nothing changed: 53 block, MLP and linear programs are byte-identical to before.

**Device** (`blob_sched_linear_verify.py --big`, random int8 quantization; controls before and after each case, no device
errors):

| layer | tasks (compiler's) | against numpy | against the compiler's blob |
|---|---|---|---|
| 4 tokens, 2560 -> 8000 (region B, no reload or push) | 50 (50) | equal | bit-equal, DPU fields equal |
| 4 tokens, 2560 -> 10240 (a push) | 64 (64) | equal | bit-equal, DPU fields equal |
| 4 tokens, 2560 -> 12800 (a reload) | 80 (80) | equal | bit-equal, DPU fields equal |
| 4 tokens, 2560 -> 15040 | 94 (94) | equal | bit-equal, DPU fields equal |
| PLaMo gate/up, 1 token, 2560 -> 20480 | 128 (129) | equal | bit-equal |
| PLaMo gate/up, 4 tokens | 128 (129) | equal | bit-equal |
| PLaMo gate/up, 16 tokens | 128 (129) | within 1 step | 1 of 327680 elements one step apart |

The compiler splits 20480 into 129 chunks of mixed sizes; ours are 128 of 160.

**Speed** (`blob_sched_speed.py --linear --big`, two runs, medians, ms; outputs equal except that one element):

| layer | ours | compiler | ours, turbo | compiler, turbo |
|---|---|---|---|---|
| 4 tokens, 2560 -> 10240 (25 MB) | 0.635 | 0.626-0.632 | 0.610-0.668 | 0.607-0.652 |
| 4 tokens, 2560 -> 20480 (50 MB) | 1.200-1.331 | 1.209-1.333 | 1.250-1.263 | 1.232-1.237 |
| 16 tokens, 2560 -> 20480 | 1.276-1.341 | 1.334-1.335 | 1.215-1.326 | 1.211-1.304 |

The same as the compiler: about 40 GB/s of weights. Reloading 16 tasks ahead was enough here; how far the DPU reads ahead
is not known; the margin is a guess (the region is free about 15 tasks before the reload).

## Without OpenVINO (driver compiler 8.3, `../zenpu.py`)

Everything here used to compile templates with `compile_tool` of a local OpenVINO build (its bundled compiler is 8.5) and
run blobs through OpenVINO. Both now go through the NPU's Level Zero driver alone: `../ov_ir.py` writes the OpenVINO IR
from ONNX as OpenVINO's frontend would (with `-ip`/`-op` U8 as a Convert next to each argument), the driver's own compiler
(`intel-driver-compiler-npu`, 8.3) builds it, and `../zenpu.py` loads and runs the blobs. For one int8 residual block the
blob equals what OpenVINO makes with the same compiler except for 11 bytes near the header. Blobs straight from the driver
have no OpenVINO footer ("OVNPU"); `blob_sched.Elf` keeps one when it is there and writes none otherwise.

Every suite rerun on the device with 8.3 templates and references (controls before and after each, no device errors):

| suite | result |
|---|---|
| `check_field_names.py` | 67 fields matched, the 3 expected mismatches |
| `block_verify`, `nchain_verify`, `int8_chain_verify`, `chain_verify`, `add_verify`, `cap_verify`, `int8_verify` | all cases pass, as before |
| `blob_sched_linear_verify.py` (default, `--held-out`) | 12 of 12, 6 of 6 bit-equal to the compiler's blob |
| `blob_sched_verify.py` (default, `--held-out`) | 11 of 12, 11 of 12 bit-equal (one-block 128-32-32-128 differs in 18 of 98304 elements) |
| `blob_sched_run_verify.py` (default, `--held-out`) | 9 of 10 (2 refused, as with 8.5), 7 of 8 bit-equal; one case differs in 1 of 32768 elements |
| `blob_sched_mlp_verify.py` (default, `--held-out`) | 9 of 10, 5 of 6 bit-equal |

Two things changed from 8.5:

- **Rounding of a conv's requantization scale before an Add.** Where ours differs, the DPU descriptors are equal except
  for placement; the constants differ in the order of the weight tables (8.3 puts the last conv's first) and, for the conv
  that feeds the Add, in the fp32 multiplier of about one channel in eight, by exactly one ulp either way. Our expression
  (`int8_retarget.channel_records`, fitted to 8.5) still matches 8.3 for the other convs. No single rescaling, operation
  order or fp32/fp64 mix tried reproduces 8.3's values for all channels, so it is not refitted yet. The effect is one
  step in a few output elements; ours is as close to numpy as the compiler's blob.
- **8.3 pads some outputs.** A [1, 4, 2560] uint8 output is a 12640-byte buffer in its blob, 10240 in ours. The tensor
  descriptions (MetadataSection, symbol sizes) are equal, and `io_differences` now allows our I/O buffer to be smaller
  than the compiler's but not larger (a too-small description, the hang of the first downsample blob, is still caught
  by the metadata comparison).

### K cut in two: PLaMo's down projection (`linear_block.SplitTemplate`, `blob_sched.linear_split()`, `--split`)

The compiler gives one task at most 8192 input channels: 8192 stays whole; 8704, 9216, 10240 and 12288 go in two parts,
20480 in three (probed with [4, K] x [K, 1024]). For two parts, read from its blobs of [4, 10240] x [10240, c], c = 80,
160, 2560:

- each chunk of c output channels (the usual chunk rule on K / 2: 80 for N = 2560) is two 1x1 tasks, one per half of K,
  whose output is fp16 partial sums (odu dtype 4, no output quantization; `mpe_actbias` the input zero point) written into
  a partial tensor of all N channels (`te_dim_z` N - 1, the chunk at its offset); all chunks of half 0 run first;
- one elementwise task (`elop_wload` 1) adds the two partial tensors (`tensor_start` half 1's, `weight_start` half 0's,
  `weight_size` S N) and quantizes to uint8: `ppe_fp_scale` 1 / y, bias y_zp, clamps 255 - y_zp and -y_zp;
- the input arrives as two half tensors [S, K / 2], one transfer each (rows of K / 2 bytes, K apart); one transfer writes
  the output [S, N] after relays in list 0.1; the compiler then lays half 1's partial tensor over input half 0;
- the partial tasks' weight records: multiplier x_scale * w_scale, bias (accumulator units, fp32) on half 1 only; the
  record word after the address is no longer 0xFFFFFF but an offset per channel, which we keep from the template.
  The 8.3 compiler rounds about one record in eight, and now and then the add's scale, one ulp otherwise (as before an Add).
- `tensor_mode.pad_value` steps by 11 per task in every compiler blob (a sequence number, also in the plain linear
  layers); we keep the template's.

`linear_split()` builds that: the template is the compiler's blob of one chunk ([4, K] x [K, c]: two partial tasks and an
add), each half's partial tensor and the input halves in their own buffers, weights double-buffered, and the descriptor
ring and barrier pushes of the previous section (PLaMo's case is 65 tasks).

**Host gates** (`blob_sched_linear_verify.py --split`): all six cases have the compiler's DPU fields (a one-ulp
`ppe_fp_scale` allowed) and transfers, and pass the barrier and push checks.

**Device** (random int8 quantization; controls before and after each case, no device errors):

| layer | tasks | ours against numpy, within 1 step and equal | the compiler's blob against numpy | ours against the compiler |
|---|---|---|---|---|
| 4 tokens, 10240 -> 160 | 5 | 0.98594 | 0.98281 | 16 of 640 elements differ |
| 4 tokens, 10240 -> 640 | 17 | 0.99219 | | 27 of 2560 |
| 4 tokens, 10240 -> 1024 | 33 | 0.99243 | | 34 of 4096 |
| PLaMo down, 1 token | 65 | 0.99336 | | 28 of 2560 |
| PLaMo down, 16 tokens | 65 | 0.99026 | | 528 of 40960 |
| PLaMo down, 4 tokens | 65 | 0.99092 | 0.98965 | 129 of 10240 |

All within one step of numpy, as the compiler's blobs are; where they differ from the compiler's, ours are as close to
numpy or closer (fp16 partial sums leave about 1 % one step off either way).

**Speed** (`blob_sched_speed.py --linear --split`, two runs, ms): 1 token 0.616-0.639 (compiler 0.636), 4 tokens
0.628-0.664 (0.629-0.657), 16 tokens 0.643-0.740 (0.645-0.730); with turbo 0.605-0.624 against 0.606-0.618. The same.

With this, all four of PLaMo 3's projections (qkv, o, gate/up, down) come out of our scheduler at the compiler's speed.
What a whole layer still needs from the compiler: RMSNorm, RoPE, attention and SiLU (SHAVE), and joining the pieces.

## SHAVE tasks (`shave_task.py`)

PLaMo's other ops run on the two SHAVE units, from kernels the compiler ships (`sw_runtime_kernels`). What a SHAVE task
is in a blob, read from the driver compiler's blobs of single ops on fp16 tensors (`chain_decode` now also decodes
`VpuActKernelRange` and `VpuActKernelInvocation` from types.td):

- `shave.text` holds the kernels' code, `shave.data` their data, `shave.runtime` the SHAVE runtime (`program.nnrt_config`
  points at it). A range (`task.shave.range.0.k`, 40 bytes) is one kernel: entry 0x1D000000, code size, a relocation to
  its text. An invocation (`task.shave.invocation.0.k`, 96 bytes) is one call on SHAVE unit k: its range's on-chip address,
  wait and post barriers, `invo_index`, `kernel_range_index`, the next invocation's address (`next_aki_wl_addr`), and
  relocations to its argument block in `shave.params` and to `shave.data`.
- The head of DMA list 0.0 copies each unit's ranges and invocations on chip, then two 4-byte writes to 0x2F00C000 and
  0x2F00C020 start the units (words of the constant buffer), as the DPU FIFO write does; each unit is a work item.
- An argument block holds the kernel's arguments. Its tensors are memref descriptors of 40 bytes: address, 0, 1, rank, a
  pointer to the dims (u32, innermost first) and one to the strides (u64, in bits), element type (2 = fp16), order 0x4321,
  0, 2. Those two pointers are the block's relocations, so any kernel's tensors can be found without its argument struct;
  scalars sit between (Swish's beta 1.0, RMSNorm's epsilon, Softmax's axis and sizes).

What the compiler makes of PLaMo's ops alone, at 4 tokens: RMSNorm (x / sqrt(mean(x^2) + eps) * g) is one kernel, two
invocations (input, gain broadcast as one row, output); Softmax over [24, 16, 271] one kernel, two invocations of 12
heads; SiLU(a) * b two kernels in eight invocations (channels and tokens tiled); Add a DPU task.

**Retargeting** (`ElementwiseTemplate`, `shave_retarget_verify.py`): an elementwise kernel's blob, whose invocations each
take a share of the tokens, rewritten for another [1, S, N]: the argument blocks' addresses, dims and strides, the input
and output transfers, the on-chip size and the graph's input and output descriptions (`reshape_tokens16`). From the
compiler's Swish on [1, 4, 2560], our blobs for 4 x 2560, 8 x 2560, 2 x 4096, 16 x 4096 and 16 x 10240 give the same
bytes as the compiler's own blob of each size on the device (and numpy within 0.0058).

### Our own SHAVE programs (`TokenKernel.program()`, `shave_program_verify.py`)

`TokenKernel` reads one invocation of a one-kernel blob (a kernel whose tensors are [H, tokens] or one row [H, 1]); its
`program()` builds the whole program for [S, H] in tiles of our choosing: one argument block per tile (per-token tensors
at the tile's tokens, rows shared), one range and one invocation per tile, the tiles alternating between the two units,
each unit's ranges and invocations right-aligned where the template's end, chained by `next_aki_wl_addr`, `invo_index`
and `kernel_range_index` counting from 0, the doorbell words (first invocation's address >> 5) at 0 and 0x40 of the
constant buffer and the barrier table after them (0x80). Transfers on two lists only: the table, the ranges and
invocations, the start, the doorbells, the input and the row tensors (from the constant buffer) on list 0.0, the output
on list 0.1; work items for those two, and `mapped_inference`'s work item counts and engine masks to match. Barriers: 0
start, 1 loads, 2 every invocation (each waits for 1), 3 the output (final). `blob_sched.finish()` writes the lists and
counts (it now takes the table's offset and the barrier uses of SHAVE invocations, and allows a blob without DPU tasks).

Three things that cost a debugging round each:

- Relocations of the argument block's pointers are type 4 (a 32-bit write); written as type 0 (64-bit, as the transfers'
  addresses are) each one overwrote the strides pointer after it, and every invocation ran on nothing: the output was
  all zeros, with no error. Found by moving section groups from our blob into the compiler's one by one.
- After a failed launch (`0x7ffffffe`) every later launch in the same process fails; each variant of a bisection needs
  its own process. The device itself stayed healthy.
- With a gain that is not constant, the compiler does RMSNorm partly on the DPU: a template must be a blob of the kernel
  alone (`TokenKernel` refuses one with DPU tasks).

**Device** (RMSNorm on fp16 [1, S, 2560], a random gain; the compiler's blob of the same graph):

| S | tokens per invocation | invocations | ours, max error | compiler's | bit-equal | ours, ms | compiler's, ms |
|---|---|---|---|---|---|---|---|
| 4 | 2 | 2 | 0.0044 | 0.0044 | yes | 0.077 | 0.084 |
| 4 | 1 | 4 | 0.0027 | 0.0027 | yes | 0.083 | 0.084 |
| 16 | 1 | 16 | 0.0037 | 0.0037 | yes | 0.103 | 0.100 |
| 16 | 2 | 8 | 0.0039 | 0.0039 | yes | 0.095 | 0.099 |
| 16 | 4 | 4 | 0.0045 | 0.0045 | yes | 0.092 | 0.100 |
| 32 | 2 | 16 | 0.0041 | 0.0041 | no (the compiler tiles it otherwise) | 0.119 | 0.121 |

### fp16 activations with int8 weights (`linear_block.Template`, `blob_sched.linear()`)

PLaMo's layers are fp16 activations times int8 weights. The compiler's linear task for that differs from the uint8 one in
its modes only (`odu_cfg.dtype` 4, `wmode` 2, fp16 PPE with open clamps); the shape rules of `linear_block.values()` hold
as they are. Its weight records hold the multiplier (the weight scale, fp32) and no bias, and the weights are stored as
they are (uint8 layers store them offset by 0x80). The compiler does not keep our codes: it folds `Cast(int8) * scale` to
fp16 weights and quantizes them again with its own scales, so its blob is compared by error. `Template` reads either kind
(`fp16` when the output is dtype 4), finds its transfers by what they move rather than by position, and `linear()` sizes
the input, output buffers, output transfers and graph descriptions by the element size.

On the NPU (relative error against numpy; interleaved medians, ms): 2560 -> 2560 at 4 and 16 tokens 0.00033 and 0.00028
(compiler 0.00035, 0.00033), 0.252 ms (compiler 0.214); gate/up 2560 -> 20480, 128 tasks, 0.00031 (0.00040), 1.22 ms
(1.21). The small layer is 17 % slower: the compiler splits each fp16 weight load in two across both DMA lists and its
outputs over two lists (not tried yet). A first timing that showed 1.0 ms for 16 tokens was the benchmark: it reopened
graphs; the same blobs timed alternately in one process are equal.

### SHAVE and DPU tasks in one program (`linear(..., pre=...)`, `mixed_verify.py`)

`linear()` with `pre` puts a SHAVE kernel before the layer: the template is the compiler's blob of RMSNorm (constant gain)
followed by one chunk of the layer, whose program shows where things go when both engines are used. Its constant buffer
holds the SHAVE units' FIFO words at 0 and 0x40, the DPU's at 0x80 and the barrier table at 0xC0, and its SHAVE ranges and
invocations end at 0x10680 / 0x10F00 (unit 0) and 0x11780 / 0x12000 (unit 1), clear of the DPU ring (up to 0x10400). The
program: the table, the DPU descriptors, the SHAVE descriptors, the start, the graph's input and the gain (both signalling
barrier 0, and placed before the DPU FIFO write, which waits for barrier 0 and would otherwise block the list before them),
the DPU FIFO write, the SHAVE FIFO writes; the SHAVE invocations wait for barrier 0 and signal barrier 1, which DPU task 0
waits for anyway. `TokenKernel.attach()` writes a kernel's argument blocks, ranges and invocations into any program,
`set_work_items()` the work items of the lists used. Programs without SHAVE are unchanged (53 byte-identical).

| tokens | outputs | DPU tasks | SHAVE invocations | relative error, ours | compiler's | ms, ours | compiler's |
|---|---|---|---|---|---|---|---|
| 4 | 2560 | 16 | 2 | 0.00066 | 0.00071 | 0.27-0.31 | 0.24-0.26 |
| 16 | 2560 | 16 | 4 | 0.00056 | 0.00057 | 0.27-0.32 | 0.25-0.27 |
| 4 | 20480 | 128 | 4 | 0.00070 | 0.00060 | 1.24-1.37 | 1.23-1.32 |
| 16 | 20480 | 128 | 2 | 0.00056 | 0.00056 | 1.25-1.26 | 1.24-1.26 |

The small layer's gap is the fp16 linear's (above); the SHAVE part costs nothing visible. What a PLaMo layer still needs:
the other kernels (RoPE, Softmax, SwiGLU's product) through the same `attach()`, attention's matmuls on the DPU, and
programs that chain more than one stage.

### Several kernels and stages in one SHAVE program (`Kernel`, `ShaveProgram`, `shave_multi_verify.py`)

`Kernel` takes one kernel out of any compiler blob: its code (the part of `shave.text` its range points at), its data, one
argument block with its tensor descriptors, and its range and invocation records. `ShaveProgram` places on-chip buffers
(the graph's input, its output, constants from the constant buffer, intermediates), takes calls (kernel, unit, stage,
tensors as address, dims and strides, and scalar words) and builds the program around the transfers of a SHAVE-only
template: every kernel's code once in `shave.text` (at multiples of 0x800, as the compiler places a blob's second
kernel), argument blocks in `shave.params`, one range and one invocation per call, each unit's invocations in stage order.
Stage s waits for barrier 1 + s (1 is the loads) and signals 2 + s; the output store waits for the last stage.

What the compiler makes of PLaMo's other ops (fp16): RoPE in the rotate-half form fuses into one kernel (`rope`,
tensors x (D, tokens, heads), cos and sin (D, tokens), y; each unit takes half of the heads); SiLU(a) * b is Swish (one
scalar, beta = 1.0) then an elementwise product; Softmax over the last axis is one kernel whose block also holds shape
words after its tensors (axis, pad, mode, rank, then each dim and its input and output strides in elements, as the
compiler's `generateVpuipSoftmaxAttr` writes them; `softmax_scalars()`).

Two rules found on the device:

- These kernels read packed tensors only: with strides that are not the packed ones (a token-major [S, heads, D] read as
  (D, tokens, heads), or the gate columns of a [S, 2F] gate|up output) the first token is right and the rest are wrong.
  So data has to be laid out packed by whatever writes it: the gates of all tokens then the ups, head-major RoPE input.
- Softmax's shape words must be written for the shape the call runs on; with the template's (192 rows a unit) a call on
  fewer rows still came out right for 271 columns (it ran past its rows) and wrong for 512 and 2048.

**Device** (max error against numpy, the compiler's blob of the same graph, interleaved medians in ms):

| op | shape | calls | ours | compiler's | bit-equal | ours, ms | compiler's, ms |
|---|---|---|---|---|---|---|---|
| SwiGLU | 1 x 10240 | 2 + 2 (column tiles) | 0.0145 | 0.0145 | no | 0.081 | 0.110 |
| SwiGLU | 4 x 10240 | 2 + 2 | 0.0155 | 0.0155 | yes | 0.091 | 0.097 |
| SwiGLU | 4 x 10240 | 4 + 4 | 0.0249 | 0.0249 | yes | 0.105 | 0.101 |
| SwiGLU | 16 x 10240 | 2 + 2 | 0.0177 | 0.0177 | yes | 0.145 | 0.145 |
| SwiGLU | 16 x 10240 | 8 + 8 | 0.0190 | 0.0190 | yes | 0.160 | 0.145 |
| RoPE | 16 heads, 1 token | 2 | 0.0034 | 0.0034 | yes | 0.084 | 0.085 |
| RoPE | 16 heads, 4 tokens | 2 | 0.0039 | 0.0039 | yes | 0.087 | 0.087 |
| RoPE | 16 heads, 16 tokens | 2 | 0.0065 | 0.0065 | yes | 0.095 | 0.093 |
| Softmax | 16 x 271 | 2 | 0.0015 | 0.0015 | yes | 0.091 | 0.090 |
| Softmax | 64 x 512 | 2 | 0.0031 | 0.0031 | yes | 0.095 | 0.095 |
| Softmax | 384 x 271 | 2 | 0.0020 | 0.0020 | yes | 0.252 | 0.251 |
| Softmax | 32 x 2048 | 2 | 0.0058 | 0.0058 | yes | 0.108 | 0.108 |

(The compiler's SwiGLU graph takes the same packed [2S, F] input.) The one token SwiGLU differs from the compiler's in
some bits at the same error: the compiler tiles it otherwise. With these, every SHAVE op of a PLaMo layer (RMSNorm,
q/k norm, RoPE, Softmax, SwiGLU) can come out of our programs; what a layer still needs is attention's matmuls on the
DPU and DPU layers writing their outputs in the packed layouts these kernels read.

Also fixed on the way: `ov_ir` wrote Neg of an fp16 tensor as a product with an f32 -1, which the compiler refuses.

### Programs of several layers and SHAVE stages: PLaMo's MLP in one program (`layer_program.py`, `mlp_verify.py`)

`layer_program.Program` takes on-chip buffers, SHAVE stages (`ShaveProgram` calls) and fp16 linear layers in any order
and builds one program, every activation between them staying on chip. A layer is `linear()`'s streaming (one task per
chunk of output channels, weights double-buffered on both DMA lists, the descriptor ring and barrier FIFO pushes past 32
tasks and 64 barriers); its output goes to the graph's output or, chunk by chunk, to any on-chip buffer with any row
stride: gate/up writes the gates of all tokens and then the ups, the packed tensors the SwiGLU kernels need.

Barriers (`plan()`): every item (a SHAVE stage or a DPU task) waits for the barrier the one before signals and signals
the next; a weight load signals the barrier its task waits for, once the task two before (in the whole program) is done;
a chunk's output transfer waits for its task and signals the next barrier, so the task two after (reusing its output
buffer) and, after a layer's last task, the next item (reading the layer's output) wait for it: a layer takes one
barrier more than its tasks. `position()`, `finish()` and `check_pushes()` take explicit task barriers for this (their
defaults are the old 1 + i, 2 + i: 48 earlier programs come out byte for byte the same).

One thing found on the device: a SHAVE stage after DPU tasks must not be in its unit's chain from the start. A unit
given all its invocations at once runs into the later stage's as soon as the earlier ones end and waits on its physical
barrier, whose earlier use (16 barriers back) is not consumed yet: the launch fails (0x70000001, the device stays
healthy). Such a stage starts its own chain on each unit, by doorbell writes (`enqueues`) placed in the DMA lists before
the first weight load waiting for the barrier before the stage's (the compiler's "enqueue" ops do the same). A stage right
after another stays in the chain: its doorbell written early could reach the unit before the earlier stage's, and both
would wait.

The compiler's blob of the same graph does only RMSNorm on SHAVE; it makes SwiGLU DPU work (45 DPU tasks at F = 2048).

**Device** (RMSNorm -> gate/up 2560 -> 2F -> Swish, product -> down F -> 2560; relative error against numpy;
interleaved medians):

| tokens | F | DPU tasks | ours | compiler's | ms, ours | compiler's |
|---|---|---|---|---|---|---|
| 4 | 2048 | 32 + 10 | 0.00095 | 0.00091 | 0.503 | 0.492 |
| 16 | 2048 | 32 + 10 | 0.00112 | 0.00095 | 0.517 | 0.479 |
| 4 | 4096 | 64 + 20 | 0.00125 | 0.00080 | 0.841 | 0.811 |
| 16 | 4096 | 64 + 20 | 0.00107 | 0.00110 | 0.863 | 0.849 |
| 4 | 8192 | 128 + 40 | 0.00078 | 0.00083 | 1.523 | 1.479 |
| 16 | 8192 | 128 + 40 | 0.00122 | 0.00108 | 1.547 | 1.519 |

Within 2-8 % of the compiler's time. `mlp_bisect.py` builds the program up stage by stage, one variant a process.

**PLaMo 3's own MLP (F = 10240)**: its down layer has K = 10240, past the 8192 a task takes. `linear_split()`'s K split
is for uint8 layers (its add quantizes); in a program the split is simpler done by hand. gate/up writes each of the gates
and the ups as two packed halves of 5120 columns, SwiGLU runs over them in place (the kernels are elementwise, so the
halves change only gate/up's output addresses), two ordinary fp16 layers of K = 5120 write partial sums p0 and p1 on chip,
and one DPU task adds them (`Program.add()`, then `Program.store()` writes the sum out). The add is the compiler's own
fp16 Add of [S, 2560] (`AddTask`; every fp16 Add form tried, 1-D, broadcast, odd sizes, it puts on the DPU): one
elementwise task whose first input is act_offset1..3 and tensor_start, the second weight_start (the weight port), the
output odu_ac_base; only those move. A task without weights takes one barrier like any other; weight loads and the
double buffers count the weighted tasks only. On chip at 16 tokens: x, xn, gate|up (640 KB), p0, p1, y and two weight
buffers of 410 KB, 1.97 MB of 2.03.

| tokens | DPU tasks | ours | compiler's | ms, ours | compiler's |
|---|---|---|---|---|---|
| 4 | 128 + 2 x 32 + add | 0.00074 | 0.00092 | 1.824 | 1.813 |
| 16 | 128 + 2 x 32 + add | 0.00154 | 0.00125 | 1.866 | 1.856 |

PLaMo 3's MLP block comes out of our scheduler at the compiler's speed. What a whole decoder layer still needs: the
attention half (qkv written head-major for RoPE, q/k norm, the attention products on the DPU, Softmax), and the residual
adds (`Program.add()`).

### Attention's core: products of two activations through a weight table (`layer_program.TableTask`, `attn_verify.py`)

PLaMo 3 has 24 query heads in 4 groups (one key/value head each), head size 128. The compiler builds q x k^T
(MatMul(q [4, R, 128], Transpose(k [4, C, 128])), fp16) as one 1x1 conv task per KV head: the input is the group's
queries (R = 6 heads x S tokens rows of 128), the output channels the C cache positions, and the weights are k's rows
where they lie on chip, reached through a weight table: C records of 16 bytes (the row's on-chip address, 0xffffff, a
scale and a bias as fp32), loaded from the constant buffer. Nothing else moves k. Its task takes the scale and bias from
its own registers (`ppe_fp_scale_override`, 1.0 and 0; the records hold 1.0 and 0.0), and a Mul by 1 / sqrt(hd) or an Add
of a mask in the graph become tasks of their own. p x v the compiler builds the same way after one DPU task that
transposes v (workload operation 2).

`TableTask` takes the compiler's task of one such product (any shape: q x k^T and p x v are two templates) and moves its
input (act_offset0..3), table (weight_start) and output (odu_ac_base); our tasks clear the override, so every output
channel takes its record's scale and bias as the fp16 linear layers' weight records do. That puts attention's scale and
a mask in the table: the records of q x k^T carry 1 / sqrt(hd) and a bias of 0 or -inf per cache position (an unused
slot, or one outside the sliding window, is the same for every row), and Softmax needs nothing else. v is kept
transposed ([hd, C] a head), so p x v reads its rows through a table too and needs no transpose task. A program holds
4 q x k^T tasks, Softmax (two SHAVE calls of half the rows each), 4 p x v tasks.

**Device** (max error against numpy, the compiler's blob of the same graph with the mask as an input, interleaved
medians; our input is q, k and v^T of each head packed in one tensor):

| tokens | cache | masked | ours | compiler's | ms, ours | compiler's |
|---|---|---|---|---|---|---|
| 1 | 128 | 0 | 0.0004 | 0.0003 | 0.137 | 0.164 |
| 1 | 128 | 32 (-inf) | 0.0004 | 0.0004 | 0.139 | 0.173 |
| 4 | 128 | 0 | 0.0006 | 0.0006 | 0.138 | 0.173 |
| 4 | 128 | 32 (-inf) | 0.0005 | 0.0005 | 0.139 | 0.164 |
| 16 | 256 | 0 | 0.0008 | 0.0007 | 0.196 | 0.201 |
| 16 | 256 | 64 (-inf) | 0.0007 | 0.0009 | 0.186 | 0.194 |

(-30000 as the mask gives the same.) With the override kept, the records' bias is ignored: the masked runs were 0.34 to
0.58 off. A per-position bias is the same for every row: a decode step's mask. Causality inside a block of several new
tokens differs by row and still needs an elementwise add (`Program.add()`) before Softmax.

Not done yet: caches longer than on-chip memory holds (4 heads of k and v^T at C = 2048 are 4 MB; their rows have to be
streamed like weights, table records pointing into the buffer each head's rows are loaded to), and appending a step's
k and v to the caches (v^T takes a column per token).

### The attention half of a decoder layer in one program (`attn_layer_verify.py`, `attn_bisect.py`)

RMSNorm -> qkv (2560 -> 4096, 32 tasks) -> q and k RMSNorm per head -> RoPE -> attention over the step's S tokens and C
cached positions -> o (3072 -> 2560, 20 tasks) -> RMSNorm -> + x, as one program, every activation on chip. The input is
one tensor holding x, cos and sin of the step's positions, the caches k (after RoPE) and v [4, C, 128], the mask (S > 1)
and q x k^T's weight table (the host writes it: its bias is the step's mask); the output h1, then the step's k and v
for the caches. How the pieces fit:

- qkv writes each head's 128 columns (one chunk) head-major, [24, S, 128] q and [4, S, 128] k and v: the packed layout
  the per-head norm and the RoPE kernels read, and a KV head's queries (6 heads x S tokens) are q x k^T's packed input.
- Keys need not be in order (a bias masks what is not attended): q x k^T's table points first at the step's k rows
  where RoPE wrote them, then at the cache's. Nothing is copied into a cache.
- v^T, which p x v reads through its table, is one more product a KV head: the identity [128, 128] times v's rows (the
  step's, then the cache's), exact in fp16. So the cache v stays [C, 128] like k.
- Causality among the step's tokens differs by row: for S > 1 one DPU add a KV head adds the mask to the scores in place.
- The attention output [24, S, 128] becomes o's input [S, 3072] by 24 on-chip transfers (`Program.copy()`).
- Buffers whose use begins after another's ends share its place (`Program.alias()`): 1.8 MB at 16 tokens with o's
  weights double-buffered in chunks of 128 columns.

Three rules the program builder lacked, found by cutting the program after each step (`attn_bisect.py`):

- A SHAVE unit whose first call is in a stage that starts on its own doorbell (one token: the first RMSNorm runs on one
  unit) must get no doorbell at the start, or it runs into that stage early (launch failure, `ShaveProgram.attach`).
- The waits along a DMA list must not jump by more than 8 barriers (`relayed()`, the relays blob_sched has): the copies
  after qkv's last output waited for barrier 49 right after one waiting for 33, the same physical barrier; the first
  copy passed at once (33 was done) and copied head 0 before p x v had written it, the other 23 waited correctly. A store
  in the same place hung the launch.
- A weight load waits for a barrier at most 8 below the one it signals (blob_sched's WINDOW): o's first loads would
  otherwise wait inside qkv and signal past the whole attention.

And a fourth, of the descriptor ring: batch b's reload must wait until the task two before REFILL_AHEAD tasks before
the batch is done, as linear() does; placed by task index (before the load of task 32 b - 16) it waited, with tasks
without weights between, only for task 41 of 68, and the launch failed. All MLP programs stay byte for byte the same.

**Device** (relative error against numpy of h1, the step's k and v; the compiler's blob of the same graph; interleaved
medians; L = S + C = 128 keys, 40 cache slots in use, the rest masked):

| tokens | DPU tasks | h1, ours | compiler's | k | v | ms, ours | compiler's |
|---|---|---|---|---|---|---|---|
| 1 | 32 + 12 + 20 + 1 | 0.00068 | 0.00056 | 0.00092 / 0.00092 | 0.00035 / 0.00042 | 0.581 | 0.576 |
| 4 | 32 + 16 + 20 + 1 | 0.00074 | 0.00083 | 0.00073 / 0.00118 | 0.00060 / 0.00060 | 0.599 | 0.584 |
| 16 | 32 + 16 + 20 + 1 | 0.00073 | 0.00072 | 0.00092 / 0.00095 | 0.00061 / 0.00069 | 0.632 | 0.666 |

(A second run: 0.610 / 0.589, 0.614 / 0.601, 0.652 / 0.667.) The attention half of PLaMo 3's layer comes out of our
scheduler at the compiler's accuracy and speed; with the MLP half, a whole layer is these two programs. Still to do:
both halves in one program, and caches longer than on-chip memory (rows streamed like weights; PLaMo's window is 2048
positions, its full-attention layers longer).

### A whole decoder layer in one program (`layer_verify.py`)

The attention half (`attn_layer_verify.attention()`, now items added to any Program) and PLaMo 3's MLP (F = 10240,
down's K cut in two by hand as in `mlp_verify.program_split()`), with the MLP's post-norm and residual add, as one
program of 32 + (12 or 16) + 20 + 1 + 128 + 2 x 32 + 2 DPU tasks and 11 SHAVE calls a unit. At 16 tokens both halves'
buffers do not fit side by side (the MLP's gate|up alone is 640 KB), so they share an arena (`Program.alias(name,
other, offset)`): the attention half's buffers, then, once the step's k and v are written out, gate|up. h1 is written
over x in the input, the MLP's norm over the k cache (both read for the last time by then), and the partial sums, their
sum, its norm and h2 where the ups were. 1.93 MB of on-chip memory at 16 tokens, o's and the MLP's weights
double-buffered. Nothing new was needed in the builder: it ran right the first time.

**Device** (relative error against numpy of h2, the step's k and v; the compiler's blob of the same graph; interleaved
medians):

| tokens | h2, ours | compiler's | k | v | ms, ours | compiler's |
|---|---|---|---|---|---|---|
| 1 | 0.00078 | 0.00088 | 0.00110 / 0.00110 | 0.00060 / 0.00060 | 2.480 | 2.430 |
| 4 | 0.00077 | 0.00061 | 0.00146 / 0.00146 | 0.00044 / 0.00044 | 2.329 | 2.331 |
| 16 | 0.00092 | 0.00095 | 0.00076 / 0.00076 | 0.00084 / 0.00084 | 2.392 | 2.424 |

A PLaMo 3 decoder layer comes out of our scheduler as one program, at the compiler's accuracy and speed. Still to do for
a real decode: caches longer than on-chip memory (PLaMo's sliding window is 2048 positions; its rows would be streamed
in like weights), and the model's actual int4/int8 weights and RoPE tables.

### Caches longer than on-chip memory: PLaMo's 2048-position window (`Program.stream()`, `attn_long_verify.py`)

At C = 2047 the caches are 2 MB each (4 KV heads x 2047 x 128 fp16), as much as all of on-chip memory. The compiler's
blob of the attention half (S = 1) copies both whole caches in DDR (the Concat with the step's k and v; DMAs of 2 MB) and
then streams them: 71 DPU tasks, 241 transfers, 1.0 to 1.3 ms against 0.58 ms at 128 positions.

Ours reads every cache row from DDR once, into the weight buffers, as a layer's chunks are loaded:

- The program's input is a head part loaded on chip at the start (x, cos, sin, q x k^T's table, the mask) and the caches
  after it, left in DDR: k [4, C, 128] and v already transposed, [4, 128, C] (the host appends the step's v as a column).
- `Program.stream(task, at, src, nbytes, dst, rows)`: a DPU task whose "weights" are bytes of the graph's input, loaded
  double-buffered into w0 / w1 like a layer's chunk (the same waits: the buffer's task two before, at most 8 barriers
  below its own). q x k^T of head h streams the head's k rows; its table (host-written) points at the step's k rows, then
  into the weight buffer. p x v streams the head's v^T rows into rows of S + C (from column S, a strided load); the
  step's own v goes into columns 0 .. S - 1 by one on-chip transfer of 2-byte pieces (`Program.copy()` with two
  destination dims, the encoding read off the compiler's own transposing DMAs: num_dim 2, dim and list sizes, list_addr,
  remote_width_store), placed right before p x v (its buffer is free then; the load writes other columns).
- Head by head (q x k^T, mask, Softmax, p x v of one head, then the next): one head's scores on chip, and while a head's
  Softmax runs the next head's k rows load. Faster than all heads' q x k^T first even at one token (0.631 against 0.693
  ms), at the cost of a SHAVE stage a head.

**Device** (C = 2048 - S; all slots but 7 in use; relative error against numpy; the compiler's blob of the same graph;
interleaved medians):

| graph | tokens | out, ours | compiler's | ms, ours | compiler's |
|---|---|---|---|---|---|
| attention half, heads together | 1 | 0.00950 | 0.00985 | 0.693 | 1.039 |
| attention half, head by head | 1 | 0.00950 | 0.00985 | 0.631 | 1.002 |
| attention half, head by head | 4 | 0.00719 | 0.00716 | 0.660 | 0.969 |
| whole layer, head by head | 1 | 0.01062 | 0.01024 | 2.391 | 2.732 |
| whole layer, head by head | 4 | 0.00758 | 0.00734 | 2.408 | 2.706 |

(The error grows with C, ours and the compiler's alike: fp16 sums over 2048 positions.) With the cache at PLaMo's window
a decoder layer of ours is 12 % faster than the compiler's. Sixteen tokens do not fit: one head's scores and their
Softmax output are 384 KB each, the mask 384 KB more, beside 1 MB of weight buffers (blocks of 4 tokens do).

### PLaMo 3's own weights (`real_layer_verify.py`)

One decode step of a real layer: the reference model (`axera/plamo3_reference.py`, fp32) runs T + 1 = 101 tokens through
layers 0 .. i; layer i's input row T is the step's x, its post-RoPE keys and values of positions 0 .. 99 the caches (2047
slots, the rest masked), and its output row T and position T's k and v are what the step must give. The weights are
per-output-column symmetric int8 with fp16 scales (as `plamo3_onnx._qconst`), the norms' gains with the model's offsets,
RoPE tables of the layer's kind (layer 7 is a full-attention layer: YaRN frequencies, tables scaled by its attention
factor). Our program is `attn_long_verify.program(layer=True)`, head by head.

| layer | h2 against the fp32 model, ours | compiler's | against int8 numpy, ours | compiler's | ms, ours | compiler's |
|---|---|---|---|---|---|---|
| 0 (window; \|x\| up to 7.5) | 0.00230 | 0.00230 | 0.00014 | 0.00016 | 2.409 | 2.753 |
| 7 (full; \|x\| up to 93) | 0.00055 | 0.00133 | 0.00051 | 0.00027 | 2.562 | 2.864 |

(The step's k: 0.0032 / 0.0072 against the model, the same for both; against int8 numpy ours 0.0004 / 0.0006.) The int8
weights make the error against the model, the same for us and the compiler; the device adds a tenth of it or less. Real
activations stay well inside fp16.

### PLaMo 3 Translate 2B end to end on our programs (`plamo_decode.py`)

`build` makes the 24 decoder layers' programs from the checkpoint (per-column int8, 93 MB each, about a second each
after the templates); `run` is `../plamo3/plamo3_npu.py`'s run() (prompt, greedy decode, timing, `--check` against the
fp32 reference) on them, with that export's int8 LM head and embeddings. One token a pass: the step writes the token's
hidden state, cos and sin into a layer's input, runs it, then writes the token's k row and v column into the caches held
in that graph's own input (2047 slots, streamed from DDR by the program) and opens the slot in q x k^T's table (its
record's bias from -inf to 0). Nothing else crosses per token.

"The weather is nice today, so let's go for a walk in the park." -> Japanese, 28 prompt tokens:

| | cache slots | translation | ms per generated token | layer launches a pass |
|---|---|---|---|---|
| ours | 2047 | 今日はいい天気だから、公園に散歩に行こうよ。 | 64 | 61 ms |
| compiler's int8 blobs (`plamo3_npu.py`, m255) | 255 | the same | 67 | 65 ms |

`--check`: the reference's greedy choice is ours at 10 of 10 generated positions; logit error (max abs / max) 0.0086
first, 0.0105 median, 0.0134 worst. PLaMo 3 runs on programs our scheduler wrote, every layer, at the compiler's
accuracy, a little faster with eight times the context. (Prompt tokens go one a pass; blocks of 4 would cut the prompt's
2 s about fourfold. The int4 GPTQ path of plamo3_npu.py, 53 ms/token, halves weight bytes; our layers are int8.)

**Blocks of 4 tokens** (`--rows 4`): a layer program of 4 rows costs about what one of 1 row does (2.41 against 2.39 ms),
so one set of 4-row blobs serves both: the prompt goes 4 tokens a pass, a generated token is a block with one real row
(the rest zeros, their outputs dropped). The mask splits in two: cache slots open through q x k^T's table bias as
before, and causality inside the block is a fixed pattern written once into each graph's input (a padded row sees only
rows before it, never a real row a later one).

| rows a pass | prompt (28 tokens) | ms per generated token |
|---|---|---|
| 1 | 2.01 s | 64 |
| 4 | 0.61 s | 68 |

The same translation, 10 of 10 tokens the reference's greedy choices. A longer paragraph (107 prompt tokens, 104
generated, positions to 211): prompt 1.98 s, 66 ms per token, 104 of 104 the reference's choices, logit error median
0.0089, worst 0.0225.

### int4 weights (`linear_block.Template.int4`, `mlp_verify.linear_template4()`, `plamo_decode.py build --int4`)

The compiler builds an fp16 layer whose weights are DequantizeLinear of an INT4 initializer (per column) as the same one
1x1 conv task a chunk, with a weight palette: `wt_plt_cfg` 3 and the 16 fp16 values 0, 1 .. 7, -8 .. -1 in the task's
`pallet*` fields (`wmode` 0 rather than 2); the weights are 4-bit indices into it, two a byte (the first in the low half,
ONNX's order), after the same 16-byte records (address, scale, bias). A chunk of 128 x 2560 is 166 KB instead of 330 KB.
Every field our layers move is the same, so `Template` takes such a template unchanged but for the block's size and
packing; our block of the template's own weights is the template's byte for byte, and RMSNorm + int4 [2560 -> 4096]
comes out at relative error 0.0005 to 0.0008 (S 1 to 16).

PLaMo 3 with the GPTQ codes of `plamo3_gptq.py --group 0` (per-column int4) in our layers and the int4 LM head of that
export (`i4h`):

| | cache slots | prompt (28 tokens) | ms per generated token | against the fp32 reference |
|---|---|---|---|---|
| ours, int4 | 2047 | 0.40 s (4 a pass) | 39 | 8 of 9; logit error median 0.2327 |
| compiler's int4 blobs (`plamo3_npu.py`, i4h) | 255 | 0.23 s (16 a pass) | 49 | 8 of 9; median 0.2328 |
| ours, int8 | 2047 | 0.61 s | 68 | 10 of 10; median 0.0103 |

The same translation (今日はいい天気だから、公園を散歩しよう。), the same logit errors to the fourth digit: the error is
the int4 codes', the programs add nothing visible. On the long paragraph (107 + 102 tokens): 39 ms per token, 95 of 102
the reference's choices (int4 GPTQ's own drift), a fluent translation. Our int4 layers decode 20 % faster than the
compiler's with eight times the context.

### int4 chunks twice the int8 ones (`linear_block.chunk(..., int4=True)`, `plamo_decode.int4_chunks()`)

An int4 block is half an int8 one (16-byte records, then two weights a byte: `block_bytes()`), so under the same
`CHUNK_BYTES` a task takes twice the output channels. The compiler makes one task of every such one-chunk int4 template
it was given (320 x 2560 and 320 x 3072, 415 and 497 KB; 160 x 5120; 256 x 2560); 640 x 2560 (829 KB) it splits in two.
PLaMo 3's int4 layers: gate/up 160 -> 320 columns a task (128 -> 64 tasks), o 128 -> 320 (20 -> 8), down's halves
80 -> 160 (2 x 32 -> 2 x 16); qkv stays one head a task (its output is written head-major, a chunk a head). 244 layer tasks
become 136. The weight buffers do not grow: the largest block (o's, 497 KB) is under the 512 KB of a cache head's v^T rows
they already hold, and the 4-row program still ends at 0x1cd800.

With fewer loads, a later SHAVE stage's doorbells and a barrier push could fall before the same load, the push first;
`check_pushes()` takes the entry right after a push as its landing and found a doorbell write there. A push now goes
last, right before its load. Every program built before stays byte for byte the same: 15 int8 programs (attention half
and whole layer at 1, 4, 16 tokens with the cache on chip, the 2048-slot layer at 1 and 4, the MLPs at F = 2048 and
10240) and the int4 layers built with the old chunks.

**Device** (PLaMo 3 layers 0 and 7 with their GPTQ codes, 4 rows, 100 cache slots open; the two builds alternated in one
process, 60 rounds; medians, ms a layer):

| chunks | layer tasks | run 1 | run 2 | outputs |
|---|---|---|---|---|
| qkv 128, o 128, gate/up 160, down 80 | 244 | 1.472 | 1.542 | |
| qkv 128, o 320, gate/up 320, down 160 | 136 | 1.391 | 1.450 | bit-equal |

Whole decode (`plamo_decode.py run --check`, the prompt and the reference as before): 39 -> 37 ms per generated token,
the same translation, the same 8 of 9 greedy choices and logit errors (first 0.1695, median 0.2327, worst 0.3250).

**Where an int4 layer's time goes.** Not the weight stream: a build whose layer loads move only the 16-byte records
(4 % of the bytes; the weights left as whatever was in the buffer) takes as long as the real one (1.82 against 1.80-1.84
ms, two runs each), and the loads all on one DMA list or each split over both lists change nothing either. The DPU is the
limit. One layer of [4, 2560] x [2560, 10240] alone in a program of ours (after an RMSNorm stage; error 0.00055 in every
form):

| weights | output channels a task | tasks | ms |
|---|---|---|---|
| int8 | 160 | 64 | 0.66-0.69 |
| int4 (palette) | 80 | 128 | 0.45-0.49 |
| int4 (palette) | 160 | 64 | 0.41-0.45 |
| int4 (palette) | 320 | 32 | 0.39-0.43 |
| int4, `wmode` I4 (3) without the palette | 320 | 32 | 0.38-0.40 |
| int4, `wt_dense_opt_en` | 320 | 32 | 0.38-0.39 |
| int4, the tokens seen as x = 4, y = 1 | 320 | 32 | 0.39-0.40 |

(The compiler's own blob of the int4 layer: 0.51-0.54 ms.) Past the launch (~0.08 ms) that is about 87 G int4 weights a
second, 44 GB/s of int4 bytes, whatever the DMA does; a task costs about 0.6 us more. The I4 weight mode is right too
(fp16 activations, the weights' two's complement nibbles, the records' scale), but no faster than the palette. A whole
layer: about 97 M weights, 1.1 ms of it; the attention half's core (2048 keys, head by head) and the SHAVE stages
the rest. Programs of 256, 512, 1024 and 2048 keys (random int4 weights; a probe build with the scores buffer made
large enough for the MLP's sums) took 1.28, 1.28, 1.30 and 1.34 ms: a shorter cache would gain 0.06 ms a layer at most.

### A decode pass as one submit (`zenpu.Sequence`, `plamo_decode.py run`, `--turbo`)

A pass ran the 24 layer graphs one submit each (`zeCommandQueueExecuteCommandLists`, then synchronize), the host copying
each layer's h2 into the next one's input. `zenpu.Sequence` puts graphs and copies between their argument buffers in one
command list (`zeCommandListAppendMemoryCopy` between `AppendGraphExecute`s, a barrier between every two steps), and the
NPU driver runs the copies itself: two layers with a device copy gave the same bytes as with the host's. `plamo_decode`
now writes x into the first layer's input and cos and sin into every layer's, runs the whole pass as one submit, and then
appends the caches and opens the table slots of every layer (the next pass needs them, this one does not).
`--no-chain` keeps a submit a layer. The token's logits are bit-equal either way.

Where a generated token's time goes (int4 layers of the chunks above, 28 prompt tokens then 20 greedy steps, medians,
ms; two runs each, alternated):

| launches | turbo | token | layer runs | the rest (LM head 3.0, host) |
|---|---|---|---|---|
| a submit a layer | no | 37.15, 37.03 | 32.63, 32.64 | 4.51, 4.38 |
| a submit a layer | yes | 36.73 | 32.60 | 4.18 |
| one submit a pass | no | 36.16, 36.27 | 32.01, 32.06 | 4.15, 4.19 |
| one submit a pass | yes | 35.90 | 31.85 | 4.03 |

About 25 us saved per layer boundary, and the host's numpy between layers. Turbo (the driver's NPU_TURBO, now `run
--turbo`) adds a little here but not reliably in whole runs (below), so it stays off by default.

`plamo_decode.py run` on a longer text (two sentences, 26 generated tokens; median ms per token, two runs each,
alternated; the same translation in every run):

| layers | launches | ms per token |
|---|---|---|
| int4, the old chunks (before this) | a submit a layer | 40, 41 |
| int4, the new chunks | a submit a layer | 39, 39 |
| int4, the new chunks | one submit a pass | 36, 36 |
| int4, the new chunks | one submit a pass, `--turbo` | 37, 39 |

On the short prompt with `--check`: 37-38 ms per token, 8 of 9 the reference's greedy choices, logit error first 0.1695,
median 0.2327, worst 0.3250, as before (the logits are bit-equal to the old build's). The LM head (the compiler's int4 blob, 275 M weights, 3.0 ms) already runs at the DPU's int4
rate measured above, so a head of ours would not be faster.


### Past 2048 positions: a ring for the window, keys in chunks for full attention (`kv_slots.py`, `long_layer_verify.py`)

What the model does (pfnet's `modeling_plamo.py`): `swa_mask` lets a query at position p see keys p - 2047 .. p on
the sliding-window layers (key > p - window_size; the cache keeps window_size - 1 = 2047 earlier keys, and RoPE is applied
after the cache in a local frame, which is the same relative rotation); the full-attention layers (7, 15, 23) see every
earlier position. `axera/plamo3_reference.py` applied full causal attention to every layer (its docstring called the
window a no-op up to 2048 tokens, which it is); it now applies the window, attention and MLP a block of 256 rows at a
time (a few thousand tokens fit in the host's RAM; `reference_logits(first=...)` computes logits only for the rows asked).

**Sliding-window layers: a ring.** The slot of position p is p mod Cn, overwriting the oldest. A pass at positions
p .. p + S - 1 needs the 2047 positions before p for its first row, so Cn >= 2047: at 4 rows L = 2051 keys, rounded to
2064 (`window_keys()`; 2060 slots). One row a pass keeps L = 2048 (2047 slots, the window exactly). q x k^T's table bias
opens the slots of p - 2047 .. p - 1, the same for every row; the mask the program already adds for the block's
causality (S > 1, in the input) closes, for row r, the r oldest of them (positions before p + r - 2047). Keys need not
be in order: each was stored after RoPE at its own position. The program is the 2048-key one with L = 2064; the host
rewrites the bias and the mask's cache columns each pass (a few hundred microseconds for all 21 layers).

**Full-attention layers: keys in chunks** (`attn_long_verify.program(chunk=...)`). They need every position, more keys
than a weight buffer holds (k of one head at 4096 positions is 1 MB). Head by head: q x k^T `chunk` keys at a time
(1024: the same task templates at N = 1024), each [R, 1024] output copied into its columns of the head's [R, L] scores
(rows L apart, `Program.copy` with rows); the block's causality added to chunk 0's scores only (the mask is [R, 1024]);
Softmax over all L; then for each chunk its columns of Softmax's output gathered packed (`Program.copy` with
("src", n, stride): rows strided at the source, the encoding blob_sched's split input loads use) and p x v of the
chunk's v^T rows, the partial sums added up by fp16 DPU adds (`Program.add`). Chunk 0 is the block's S rows and the first
1024 - S slots, chunk c the next 1024; v is stored chunk by chunk, each chunk's columns packed ([128, n]), so every
stream is one contiguous read. Slot = position; the maximum context is L - S.

On chip (S = 4): the weight buffers hold a chunk (256 KB) or the largest weight chunk (the MLP's, 412 KB) instead of a
2048-key head (524 KB); the scores and Softmax's output are [24, L] each; the table 4 x L records. gate|up goes where
Softmax's output was (after h1), p x v's partial sum where x's norm was.

| keys a pass (full layer, S = 4) | on chip to | |
|---|---|---|
| 4096 | 0x1c4800 | the default (the model's initial_context_length, YaRN's original length) |
| 5120 | 0x1f0000 | fits |
| 6144 | 0x1fc800 | over MAX_END (0x1fc000) |

Two rules the builder lacked, both met by these programs only (every earlier program byte for byte the same, built with
the committed modules and compared):

- A barrier-FIFO push goes before a load in one DMA list; a load in the other list signalling a pushed barrier must wait
  for the load after the push (check_pushes). With tasks without weights between the weighted ones (the scores' copies,
  the adds), the task two before could be done earlier: such a load now waits for that barrier.
- The push goes right before its load (an enqueue placed at the same load came between them before).

**Device, one layer** (random weights and caches, `long_layer_verify.py --compiler`; relative error against numpy over
the keys each row sees; the compiler's blob of the same graph with the caches in slot order and the whole mask as an
input; interleaved medians):

| layer | positions | keys a row sees | h2, ours | compiler's | ms, ours | compiler's |
|---|---|---|---|---|---|---|
| window, ring (2064 keys) | 3000 .. 3003 | 2048 | 0.00721 | 0.00698 | 2.388 | 2.679 |
| full, 4 chunks of 1024 | 4000 .. 4003 | 4001 .. 4004 | 0.02663 | 0.02663 | 2.729 | 3.480 |

(The window's h2 against numpy without the window, every written slot open: 0.042 off. The full layer's error is the
compiler's to the fifth digit, ours and theirs 0.0017 apart: with random keys the attention output shrinks as the keys
grow, and the post-attention RMSNorm scales its fp16 rounding up: 0.0020 at 1000 positions, 0.0075 at 2040, 0.022 at
3000. With 2048 keys in 2 chunks or 1, 0.0081 / 0.0082, the unchunked program's.)

**Device, PLaMo 3 end to end** (`plamo_decode.py build --rows 4`, int8; `run --check` against the fp32 reference with
the window):

| prompt | generated (positions) | ms per generated token | the reference's greedy choices | logit error, median / worst |
|---|---|---|---|---|
| the weather sentence, 28 tokens | 10 (28 .. 37) | 70 | 10 of 10 | 0.0103 / 0.0139 |
| the first 21000 characters of the GPL v3, 3308 tokens | 40 (3308 .. 3347) | 73 | 40 of 40 | 0.0141 / 0.0957 |
| the same, against the reference without the window | | | 8 of 40 | 2.21 / 5.62 |

Before the window, 68 ms per token at 2047 slots (int8); the full layers' 4096 keys and the window's 2064 cost 2 ms. The
long prompt takes 57.5 s (4 tokens a pass, 17 ms a token); host work besides the layers (the LM head, the slots' bias
and mask) is 9 ms per generated token. The fp32 reference over 3348 tokens takes 5 minutes and 4 GB on the NPU host.
The windowed reference and the device agree on all 40 tokens; the reference with every layer full attention agrees on
8 (its logits 2 to 6 off): the window changes the output, and our programs apply it.

### Speculative passes, a 4-row LM head, and the head beside the cache writes (`plamo3_npu.py --spec`, `head`)

A pass of 4 rows costs what one of 1 row does, so a generated token's pass has three rows to spare. Three changes, all
with outputs bit-equal to greedy decoding before them (int4 GPTQ layers, `i4h` head):

**A 4-row LM head** (`plamo3_npu.py head OUT --rows 4`: `head.onnx` re-dimensioned and compiled). With the rows as the
leading dimension, [2, 2560], [4, 2560] and [8, 2560] compile but fail to run (`zeCommandQueueExecuteCommandLists`
0x7ffffffe; [1, 2560] and [16, 2560] run, 16 rows in 33 ms). As [1, R, 2560] they run, and in the head's time: 1, 4 and
8 rows 4.84, 4.97 and 4.93 ms in a fresh process; against the old head.blob in one process 3.28 / 3.30 ms, the logits
bit-equal.

**The head beside the cache writes** (`plamo_decode.Ours.feed`, chained passes). The driver's submit returns only when
the graph is done (`ExecuteCommandLists` 3.5 ms for the head, the synchronize 0.02 ms), but ctypes lets go of the GIL,
so the head runs in a thread while the host writes the pass's k and v into the 24 layers' caches (about 1 ms of numpy,
`kv_slots.v_offsets` the largest part). 60 generated tokens after a 60-token prompt, alternated processes, median ms a
pass: 39.67 / 38.99 without, 37.61 / 37.83 with; the logits bit-equal. What is left: 32.3 ms of layers (one submit),
3.5 ms of head, about 0.5 ms of host work before the pass.

**Prompt-lookup drafts** (`plamo3_npu.generate(spec=True)`, `run --spec`). A pass feeds the next token and up to 3
drafts: what followed the latest earlier occurrence of the sequence's last 4 .. 1 tokens. Row j's greedy choice checks
draft j + 1; the matching drafts and the choice after them come out. Every row's k and v go into its slot, but only the
kept rows' slots open (`Slots.write(pos, kept)`): a dropped row's slot holds a position no later pass sees (the window's
ring has the block's room, `window_keys()`), and is written again when that position comes. Drafts are capped by the
head's rows (a one-row head would run once a draft).

| text (windowed int4 build `c-i4w`, `run`, 2 runs each) | passes | ms per generated token | drafts kept |
|---|---|---|---|
| the first 3000 characters of the GPL v3 -> Japanese, 300 tokens | 299 | 40.1, 39.0 | |
| the same, `--spec` | 260 | 34.3, 34.4 | 39 of 308 |
| the Japanese paragraph -> English, 50 tokens (`a-i4new`, before the head overlap) | 49 | 39.4, 39.0 | |
| the same, `--spec` | 49 | 39.7, 39.3 | 0 of 6 |

The same 300 token ids with and without `--spec`; `--check --spec` on the weather sentence: 8 of 9 the reference's
choices, logit error 0.1695 / 0.2327 / 0.3250, as before. Drafts come from the source's English (names, URLs, dates)
and the translation's own repeats; prose translated into another language repeats nothing. Replaying the greedy ids
offline (a pass keeps exactly the drafts greedy decoding would have chosen): other lookups (8 .. 1, 4 .. 2, 2 .. 1,
1 token) and more rows give 1.12 to 1.18 tokens a pass on the GPL text, 4 rows with 4 .. 1 already 1.15; on the
paragraph 1.00 for all. Jacobi drafts (each row past the first rejected draft guesses the position after it) kept 1 of
72 on the paragraph.

Not levers here: the NPU reports one tile (`NPU_MAX_TILES` 1 from OpenVINO's NPU plugin, Core 3 304), and it runs at
its 1850-1900 MHz maximum through a decode (`npu_current_frequency_mhz`).

### What a pass uses of the NPU, and draft heads in the LM head (`medusa_head.py`, `medusa_train.py`, `run --medusa`)

**Utilization.** One int4 MatMul [1, M, 2560] x [2560, 10240] (the compiler's blob, `peak.py`-style sweep, medians):

| rows M | ms | G multiply-adds a second | |
|---|---|---|---|
| 1 | 0.571 | 46 | weight-bound |
| 4 | 0.564 | 186 | |
| 16 | 0.554 | 757 | |
| 64 | 1.017 | 1650 | |
| 2048 | 18.97 | 2830 | still rising |

Up to 16 rows cost one row's time; the fp16 peak is at least 2.8 T multiply-adds a second. A 4-row decode pass does about
350 G (12 % of that), counting only the tokens a pass keeps about 4 %. The weights stream from DDR at about 36 GB/s during
the layers (1.17 GB of int4 in 32.3 ms), at least what all the host's cores read together (numpy, 1 to 4 threads: 16.5,
32.3, 30.3, 33.6 GB/s). The DPU's weight intake binds first (a build loading only the weights' records is no faster, above),
DDR right after it: more weight bytes a second is not to be had, more tokens per weight read is.

**Draft heads.** Medusa heads: head k maps the final norm's output h to y = h + silu(W_k h + b_k) and the LM head reads
y as a guess of the token k + 1 after the one h picks. `medusa_head.py` puts three of them (W int4 per column, 20 M
weights) into the int4 head's graph: hn of the R rows, the three heads' rows after them, one MatMul by the LM head's
weights for all 16 rows. 3.92 ms a run against the 4-row head's 3.73; every row's argmax the numpy reference's (relative
error 0.0003-0.0008). The next pass's drafts are the heads' guesses after the last kept row, read off the head's output.

Training (`medusa_train.py`, on an RTX 5050): the checkpoint on the GPU with the NPU build's int4 GPTQ matrices and LM
head dequantized into it, so that its greedy choices are the NPU's (it gives the NPU's ja->en translation word for word);
24000 paragraphs of Wikipedia and FineWeb (ja->en, en->ja) translated greedily (23040 kept, 703 K tokens, ~45 min);
its final-norm outputs at every generated position; the heads trained with the LM head frozen (cross entropy on the
generated tokens, 3 epochs, 6 min). Held-out tokens a pass of 4 rows: 1.60 as a chain (heads' top-1 0.44, 0.18, 0.10).
The first try, trained on the bf16 model's Wikipedia translations, gave 1.29-1.36 on the device.

**A tree in the block** (`plamo_decode.Ours.feed(parents=...)`). The third head's guess rarely stays (3-10 %); the first
head's second best is right about as often as its best is wrong times 0.2. The 3 draft rows become [a1, a2 after a1, b1
beside a1]: row r sits at position pos + its depth (cos and sin are the host's), sees only its ancestors in the block
(the mask's block columns, rewritten when the tree changes) and, in a window layer, its depth's oldest slots
(`Slots.row_mask(p, depth)`); when b1 stays, its k and v are copied into the slot of position pos + 1 after the pass
(`move_rows`). Offline 1.68 tokens a pass against the chain's 1.60. `--no-tree` keeps chains.

**Device** (windowed int4 build `c-i4w`; ms per generated token, two runs each where given; every translation the same
as greedy decoding's):

| text | greedy | `--spec` | `--medusa`, chain | `--medusa`, tree | `--spec --medusa` (tree) |
|---|---|---|---|---|---|
| the Japanese paragraph -> en, 50 tokens | 39.4 | | 29.4, 29.2 (1.36 a pass) | 30.2, 29.0 (1.40) | |
| a news paragraph -> ja, 37 tokens | 38.6 | | 27.7, 27.5 (1.44) | 24.8, 24.2 (1.64) | |
| the first 3000 characters of the GPL v3 -> ja, 300 tokens | 40.6 | 34.3 (1.15) | | 27.6 (1.47) | 26.1 (1.55) |

`--check` with the tree: 49 of 50 and 35 of 37 the reference's greedy choices, logit error median 0.1746 / 0.1802, as
greedy decoding (0.1745 / 0.1804). With `--spec` as well, a lookup match shorter than 2 tokens no longer drafts
(`PLAMO_LOOKUP_MIN`; 1: 31.1 ms and 1.40 a pass on the GPL text, 2: 188 passes, 3: 193, 4: 194): one or two tokens of
context guess worse than the heads.
