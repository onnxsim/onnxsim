"""Workaround for an ONNX Runtime graph-optimizer bug (reproduced against
onnxruntime 1.29.0; not yet confirmed fixed in later releases -- check
before assuming this module is still needed) that silently miscomputes
``axis=0`` block-quantized ``DequantizeLinear`` feeding a plain (i.e. not
``Gemm transB=1``) MatMul/Gemm, under ONNX Runtime's *default* graph
optimization settings.

Every onnxsim INT4 weight-only scheme built on ``DequantizeLinear`` +
MatMul/Gemm -- :func:`onnxsim.quantize_weight_only_int4` itself, and
everything that refines its output in place (:func:`onnxsim.apply_adaround`,
:func:`onnxsim.apply_awq`, :func:`onnxsim.apply_gptq`,
:func:`onnxsim.apply_autoround`), plus :func:`onnxsim.quantize_weight_only_int4_hqq`,
which builds its own analogous ``DequantizeLinear`` -- picks
``axis = 0`` for a *plain* (not ``transB=1``) MatMul/Gemm weight, keeping
the weight in its natural ``[K, N]`` storage layout with no ``Transpose``
node needed (see ``passes/weight_only_quantize_int4_matmul.h``'s own
``channel_axis``/``reduction_axis`` comment). That choice is fully
ONNX-spec-compliant -- ``DequantizeLinear``'s ``axis`` attribute is
documented to support any axis -- but at ONNX Runtime's default graph
optimization level (``ORT_ENABLE_EXTENDED``/``ORT_ENABLE_ALL``, i.e.
level 2+), its ``MatMulNBitsFusion`` transformer fuses ``DequantizeLinear
+ MatMul`` into the ``com.microsoft.MatMulNBits`` contrib op *without
checking the ``axis`` attribute first*. ``MatMulNBits`` has no ``axis``
parameter of its own at all -- ONNX Runtime's own documentation describes
it as equivalent to ``DequantizeLinear + Transpose + MatMul``, i.e. it
only supports the ``axis = 1`` (one scale block per output row) layout.
Fusing an ``axis = 0`` graph into it silently reinterprets the weight
data as if it used that other layout, producing wrong results -- verified
by comparing the same model run with ``ORT_DISABLE_ALL``/``ORT_ENABLE_BASIC``
(correct, matches the float model almost exactly) against
``ORT_ENABLE_EXTENDED``/``ORT_ENABLE_ALL`` (matches
``ORT_DISABLE_ALL``'s number of blocks apart, i.e. wrong; the ``axis = 1``
-- ``Gemm transB=1`` -- path is unaffected at every level).

This module works around it by finding every ``axis = 0`` DequantizeLinear
feeding a plain MatMul/Gemm and rewriting it to the ``axis = 1`` shape the
fusion actually supports: transpose the (already-quantized, packed) INT4/
UINT4 codes, scale, and optional zero-point tensors themselves -- an exact,
lossless re-indexing, not a requantization -- into a new ``DequantizeLinear
(axis=1)`` followed by an explicit ``Transpose`` back to the original
layout, functionally identical to what a genuinely ``transB=1``-stored
weight would already look like. Verified empirically that ONNX Runtime's
optimizer no longer misfires ``MatMulNBitsFusion`` on this shape (a
different, correct fusion -- folding the ``Transpose`` into the following
MatMul -- applies instead), and that the result is numerically identical
with graph optimizations enabled or disabled.

This is deliberately a standalone, opt-in post-processing pass rather than
a change to the underlying quantizers' own default output: it leaves
every existing ``quantize_weight_only_int4``/AWQ/GPTQ/AdaRound/AutoRound/
HQQ model's own emitted format untouched unless you explicitly call it,
and is meant to be applied once, right before deployment, to any onnxsim
INT4-quantized model that will be run under ONNX Runtime's default
optimization settings.

The rewrite itself runs in C++ (``onnxsim/ported_quark_misc.cpp``, registry
pass ``workaround_ort_matmul_nbits_axis0_bug``), so it is reachable from every
binding.
"""

from __future__ import annotations

from typing import Union

import onnx

from onnxsim.passes import run_model_pass


def workaround_ort_matmul_nbits_axis0_bug(
    model: Union[str, onnx.ModelProto],
) -> onnx.ModelProto:
    """Rewrites every ``axis=0`` block-quantized ``DequantizeLinear``
    feeding a plain (not ``transB=1``) MatMul/Gemm into the ``axis=1``
    form ONNX Runtime's ``MatMulNBitsFusion`` transformer actually
    supports, avoiding the wrong results it silently produces for
    ``axis=0`` under default graph optimization settings. See this
    module's own docstring for the full story.

    :param model: an onnx ModelProto or file path, already quantized by
            :func:`onnxsim.quantize_weight_only_int4` (or anything built
            on it: :func:`onnxsim.apply_adaround`, :func:`onnxsim.apply_awq`,
            :func:`onnxsim.apply_gptq`, :func:`onnxsim.apply_autoround`,
            :func:`onnxsim.quantize_weight_only_int4_hqq`)
    :returns: ``model`` with every matched layer's weight input rewired to
            a new, transposed ``DequantizeLinear(axis=1)`` followed by a
            ``Transpose`` back to the original layout; the original
            ``DequantizeLinear`` and its own Wq/Ws/Wz initializers are left
            in place (unused, but not pruned, matching every onnxsim
            ``quantize_*``/``apply_*`` pass's own convention of never
            deleting a tensor it no longer needs). Layers whose weight
            isn't fed by a 2- or 3-input ``axis=0`` blockwise
            ``DequantizeLinear`` are left untouched.
    """
    if isinstance(model, str):
        model = onnx.load(model, load_external_data=False)
    return run_model_pass("workaround_ort_matmul_nbits_axis0_bug", model)[0]
