"""Fake-quantizers (quantize -> dequantize, float32 in / float32 out) for the
block floating point and microscaling formats of AMD Quark's ONNX flow.

Independent implementations: Quark's CPU kernels (MIT) were read for the
*numeric definition* and our output is cross-checked against them
bit-for-bit in the tests' reference harness (not vendored here). The
arithmetic lives in onnxsim's C++ core (``onnxsim/ported_quark_rotation.cpp``),
registered as the passes ``quark_bfp16``, ``quark_bfp_prime``, ``quark_mx``,
``quark_fp16_round`` and ``quark_bf16_round`` -- which fake-quantize a model's
float32 initializers, so the C, Rust and WebAssembly bindings reach the same
code through ``run_pass``; the functions here run them on one array.

Formats:

- :func:`bfp16` -- "BFP16": per block, one shared 8-bit exponent (the block's
  maximum biased exponent) and a ``bit_width - 9`` bit signed mantissa per
  element (default: 16 bit, blocks of 8).
- :func:`bfp_prime` -- the shared-microexponent family Quark calls
  MX4 / MX6 / MX9 (``bit_width`` 11 / 13 / 16, blocks of 16, sub-blocks of 2
  with a 1-bit shift each).
- :func:`mx` -- OCP microscaling: blocks of 32 share a power-of-two scale
  ``2**(max_exp - emax)``; elements are int8, fp8 (e5m2 / e4m3), fp6
  (e3m2 / e2m3) or fp4 (e2m1).

All blocks run along ``axis`` (default 1, Quark's default); an axis length
that is not a multiple of the block size is zero-padded for the computation
and cropped afterwards. ``rounding`` is ``"std"`` (half away from zero),
``"dpu"`` (half up) or ``"py3"`` (half to even; Quark's default). The MX
floating-point element formats always round half to even, as in Quark.
Inf/NaN pass through unchanged in :func:`bfp16` and :func:`mx`.

Two deliberate differences from Quark's kernels: an axis length that is not
a block multiple is handled (Quark's kernel silently skips the remainder),
and NaN/Inf inputs are not special-cased in the shared-exponent search of
:func:`bfp_prime` beyond what Quark does (an Inf/NaN in a block yields an
all-NaN block there too). An empty array is returned as is.
"""

from __future__ import annotations

import numpy as np
import onnx
from onnx import numpy_helper

from onnxsim.passes import run_model_pass


def _run(name: str, x: np.ndarray, **options) -> np.ndarray:
    """Run the fake-quantization pass ``name`` on the float32 array ``x``."""
    model = onnx.ModelProto()
    model.graph.initializer.append(numpy_helper.from_array(x, "x"))
    out, _ = run_model_pass(name, model, tensors=["x"], **options)
    return np.array(numpy_helper.to_array(out.graph.initializer[0])).reshape(x.shape)


def bfp16(
    x,
    bit_width: int = 16,
    block_size: int = 8,
    axis: int = 1,
    rounding: str = "py3",
) -> np.ndarray:
    """Block floating point fake-quantization (see module docstring)."""
    return _run(
        "quark_bfp16",
        np.asarray(x, dtype=np.float32),
        bit_width=int(bit_width),
        block_size=int(block_size),
        axis=int(axis),
        rounding=rounding,
    )


def bfp_prime(
    x,
    bit_width: int = 13,
    block_size: int = 16,
    sub_block_size: int = 2,
    sub_block_shift_bits: int = 1,
    axis: int = 1,
    rounding: str = "py3",
) -> np.ndarray:
    """Shared-microexponent block format (Quark's MX4 / MX6 / MX9)."""
    return _run(
        "quark_bfp_prime",
        np.asarray(x, dtype=np.float32),
        bit_width=int(bit_width),
        block_size=int(block_size),
        sub_block_size=int(sub_block_size),
        sub_block_shift_bits=int(sub_block_shift_bits),
        axis=int(axis),
        rounding=rounding,
    )


def mx(
    x,
    element_dtype: str = "int8",
    block_size: int = 32,
    axis: int = 1,
    rounding: str = "py3",
) -> np.ndarray:
    """OCP microscaling fake-quantization (see module docstring)."""
    return _run(
        "quark_mx",
        np.asarray(x, dtype=np.float32),
        element_dtype=element_dtype,
        block_size=int(block_size),
        axis=int(axis),
        rounding=rounding,
    )


def fp16_round(x) -> np.ndarray:
    """Round to the nearest float16 (ties to even; overflow -> inf) and back to
    float32 -- Quark's ``FP16`` fake quantization."""
    return _run("quark_fp16_round", np.asarray(x, dtype=np.float32))


def bf16_round(x) -> np.ndarray:
    """Round to the nearest bfloat16 (ties to even; overflow -> inf, NaN kept)
    and back to float32 -- Quark's ``BF16`` fake quantization."""
    return _run("quark_bf16_round", np.ascontiguousarray(x, dtype=np.float32))


__all__ = ["bf16_round", "bfp16", "bfp_prime", "fp16_round", "mx"]
