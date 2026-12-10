"""DeepSeek-V3-style fine-grained block FP8 quantization (DeepSeek-AI,
2024, "DeepSeek-V3 Technical Report", https://arxiv.org/abs/2412.19437,
Section 3.3's low-precision scheme). onnxsim ports the *quantization
scheme* as a post-training pass -- not the paper's own FP8 *training*
recipe, which this module makes no claim to reproduce -- the same
rationale :mod:`onnxsim.awq`/:mod:`onnxsim.gptq` give for porting an
algorithm rather than a framework's training code. This exact scheme
(FP8 E4M3, weight scaled per 128x128 block, activation scaled per-token
per-128-channel-group) is also the serving format both SGLang and vLLM
ship for DeepSeek-V3/R1 checkpoints (commonly labelled ``fp8_w8a8`` /
"DeepSeek block-quantized FP8" in their own docs).

Every FP8 pass already in onnxsim (:func:`onnxsim.quantize_fp8`) is a
whole-tensor, calibration-free, **unscaled** cast -- every value maps
directly onto FP8's own native dynamic range, with no separate scale
factor at all. That is fine for a format with FP8's own wide dynamic
range when the *whole* tensor's values are already reasonably close to
FP8's own representable magnitudes, but a large weight matrix or
activation tensor routinely has very different typical magnitudes in
different regions (different output channels, different token positions)
-- an unscaled cast wastes FP8's scarce 3-bit E4M3 mantissa on whichever
region happens to dominate. DeepSeek-V3's own fix is the opposite of
onnxsim's existing per-tensor `quantize_fp8`: quantize in small, scaled
**blocks**, each with its own scale chosen so that block's own values
actually use FP8's full range, at much finer granularity than a typical
per-tensor or per-channel INT8/FP8 scheme:

- **Weight**: one scale per **128x128 block** (tiling both the reduction
  and output-channel axes) -- finer than :func:`onnxsim.quantize_weight_only_int4`'s
  own 32-element-per-*row* blocks are wide, but tiled in *two* dimensions
  instead of one, matching the paper's own choice for a large GEMM weight.
- **Activation**: one scale per **token, per 128-element channel group**
  (i.e. grouping the feature dimension into contiguous chunks of 128, a
  separate scale for each chunk of each token) -- finer than this
  repo's own existing per-token dynamic INT8 schemes
  (:mod:`onnxsim.quarot`/:mod:`onnxsim.zeroquant`/:mod:`onnxsim.duquant`),
  which use one scale for a whole token's row.

Both operands are quantized via a **real** ONNX ``Cast`` to
``FLOAT8E4M3FN`` and back (opset 19+, when the ONNX ``Cast`` operator
gained float8 support) -- not a manually-simulated round-to-nearest the
way this repo's other float-round-trip passes approximate a bit-width
ONNX has no native tensor type for (:mod:`onnxsim.easyquant`,
:mod:`onnxsim.any_precision_llm`, ...). FP8 E4M3 *is* a native ONNX
tensor type, so the actual hardware rounding behavior is reproduced
exactly by delegating to the same ``Cast`` semantics a real runtime
would use, rather than approximating it.

Per-block/per-group **scale** itself is the ordinary choice for any
floating-point quantization format: ``scale = max(abs(block)) / 448``
(``448`` is E4M3's own largest finite magnitude), floored to avoid a
divide-by-zero on an all-zero block/group. Weight scales are folded
directly into a new float32 initializer (no calibration data needed,
same as every other onnxsim weight-only pass); activation scales are
computed at graph-run time via ``Reshape``/``Abs``/``ReduceMax``, since
the activation is a runtime tensor, not a constant.

**Implementation**: :func:`apply_deepseek_fp8`'s graph rewrite (weight
round trip included) lives in C++ (``onnxsim/ported_graph_misc.cpp``,
registered as the ``apply_deepseek_fp8_w8a8`` pass so every binding reaches
it; the older ``apply_deepseek_fp8`` pass is its weight-only half). Its FP8
rounding reproduces ml_dtypes' float64-to-FLOAT8E4M3FN cast bit for bit.
:func:`quantize_dequantize_block_fp8` and ``_fp8_round_trip`` stay here as
the numpy reference other modules build on.

**Scope**: only ``MatMul`` and "vanilla" ``Gemm`` (via
:func:`onnxsim.llm_int8._match_matmul_like`) with a constant 2-D float32
weight are matched; ``Conv`` is left untouched (a scope decision several
other onnxsim modules already make). Needs opset 19+ (``Cast``'s float8
support); an older-opset model is left unchanged.
"""

from __future__ import annotations

from typing import Iterable, Optional, Union

import ml_dtypes
import numpy as np
import onnx

from onnxsim.passes import run_model_pass

_FP8_MAX = 448.0  # FLOAT8E4M3FN's own largest finite magnitude


def _fp8_round_trip(values: np.ndarray) -> np.ndarray:
    # The real ONNX FLOAT8E4M3FN cast semantics -- ml_dtypes is the same
    # library onnx.helper.tensor_dtype_to_np_dtype itself maps
    # FLOAT8E4M3FN to internally, not a new/unverified dependency.
    clipped = np.clip(values, -_FP8_MAX, _FP8_MAX)
    return clipped.astype(ml_dtypes.float8_e4m3fn).astype(np.float64)


def quantize_dequantize_block_fp8(
    values: np.ndarray, block_size: int = 128
) -> np.ndarray:
    """FP8 E4M3 quantize-dequantize round trip over a 2-D array, one scale
    per ``block_size`` x ``block_size`` tile (DeepSeek-V3's own weight
    scheme). Padded with zeros up to whole tiles before quantizing (the
    padding is quantized along with the real data but discarded before
    returning, so it cannot change any real value, only -- very slightly
    -- a boundary tile's own chosen scale, when a dimension isn't itself a
    multiple of ``block_size``).

    :param values: 2-D float array
    :param block_size: tile size along both axes
    :returns: same shape as ``values``, float64
    """
    values = np.asarray(values, dtype=np.float64)
    rows, cols = values.shape
    padded_rows = -(-rows // block_size) * block_size
    padded_cols = -(-cols // block_size) * block_size
    padded = np.zeros((padded_rows, padded_cols), dtype=np.float64)
    padded[:rows, :cols] = values

    out = np.empty_like(padded)
    for r in range(0, padded_rows, block_size):
        for c in range(0, padded_cols, block_size):
            block = padded[r : r + block_size, c : c + block_size]
            scale = max(float(np.max(np.abs(block))), 1e-12) / _FP8_MAX
            out[r : r + block_size, c : c + block_size] = (
                _fp8_round_trip(block / scale) * scale
            )
    return out[:rows, :cols]


def apply_deepseek_fp8(
    float_model: Union[str, onnx.ModelProto],
    weight_block_size: int = 128,
    act_group_size: int = 128,
    skip_names: Optional[Iterable[str]] = None,
) -> onnx.ModelProto:
    """W8A8-quantizes every matched MatMul/"vanilla" Gemm layer to
    DeepSeek-V3's own block-wise FP8 E4M3 scheme -- see this module's own
    docstring for the technique. Needs no calibration data: every weight
    quantization decision comes from the weight tensor's own values, and
    every activation scale is computed fresh at graph-run time.

    :param float_model: the original (unquantized) onnx ModelProto or file
            path
    :param weight_block_size: weight tile size along both axes (K and N)
    :param act_group_size: activation channel-group size (one scale per
            token per this many contiguous feature-dimension elements)
    :param skip_names: weight initializer names to leave unquantized even
            if otherwise eligible
    :returns: ``float_model`` with every matched layer's weight replaced
            by its block-FP8 round trip and a Cast-based FP8 round trip
            inserted before its activation input. Layers with a
            non-constant, non-2-D weight are left untouched; a model with
            an opset below 19 is returned unchanged.
    """
    if isinstance(float_model, str):
        float_model = onnx.load(float_model, load_external_data=False)
    out, _ = run_model_pass(
        "apply_deepseek_fp8_w8a8",
        float_model,
        weight_block_size=int(weight_block_size),
        act_group_size=int(act_group_size),
        skip_names=sorted(set(skip_names)) if skip_names is not None else [],
    )
    return out
