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

All scripts assume the test machine layout: OpenVINO's `compile_tool` under `~/openvino_git/bin/intel64/Release`, the level-zero loader under `~/ze-loader/lib`, and `reloc.py` in the home directory. The device runs were done one at a time, because the NPU is shared.
