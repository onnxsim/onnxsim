"""The operator fusions Quark's ONNX pre-processing runs on the float model
(``FuseInstanceNorm``, ``FuseL2Norm``, ``FuseLayerNorm`` and ``FuseGelu``), for
:mod:`onnxsim.quark_compat`.

Where Quark runs them
---------------------

``quark.onnx`` pre-processes the float model in this order: ``ConvertOpsetVersion``,
fp16 -> fp32, onnxslim (``SimplifyModel``), ``RemoveInputInit``, ``CopyBiasInit``,
ONNX Runtime's basic graph optimizations (``OptimizeModel``), and then -- one call, all
four flags on by default, whatever the preset and whether or not the two optimizers
above ran -- the fusions, in this order, followed by ``FoldBatchNorm``:

1. ``FuseInstanceNorm`` (:func:`fuse_instance_norm`),
2. ``FuseL2Norm`` (:func:`fuse_l2_norm`),
3. ``FuseLayerNorm`` (:func:`fuse_layer_norm`; opset >= 17 only),
4. ``FuseGelu`` (:func:`fuse_gelu`; opset >= 20 only).

``SkipPreprocess`` skips all of it. The first two are Quark's own matchers; the last
two are ONNX Runtime's ``onnxruntime.transformers`` fusions (``FusionLayerNormalization``
and ``FusionGelu``). None of them runs again after the quantization algorithms
(``apply_pre_optimization_after_algo`` passes all four flags off), and
``apply_post_optimization_*`` on the quantized graph passes them off too.

Because ONNX Runtime's *own* basic optimizer (``OptimizeModel``, on in every preset
but ``VINT8``) already fuses a torch-exported LayerNorm at opset >= 17 and a Gelu at
opset >= 20, these passes matter in practice (a) when ``OptimizeModel`` is off,
(b) for the two Quark-only patterns (a TensorFlow-style InstanceNorm built from
``GlobalAveragePool`` / ``Reciprocal``, and an L2 normalization built from
``ReduceSum`` / ``Max`` / ``Reciprocal``), and (c) for what ONNX Runtime does not
match; below opset 17 / 20 nothing is fused, whatever the options are.

What they emit
--------------

- LayerNorm: ``LayerNormalization(x, scale, bias)``, ``epsilon`` only (the default
  ``axis=-1``; Quark does not look at the axes of the ``ReduceMean`` nodes it matches),
  named ``LayerNorm_<n>``. ONNX Runtime's own fusion (``style="ort"``, what the basic
  optimizer leaves) also writes ``axis=-1`` and ``stash_type=1``.
- Gelu: a ``com.microsoft`` ``Gelu`` with no attribute, named ``Gelu_<n>`` -- the
  contrib op, not the ``ai.onnx`` one; ONNX Runtime's own fusion (``style="ort"``)
  writes ``ai.onnx`` ``Gelu`` with ``approximate="none"``.
- InstanceNorm: ``InstanceNormalization(x, scale, bias)`` (the ``[1, C, 1, 1]``
  initializers become ``[C]`` in place), named after the final ``Add``.
- L2Norm: ``LpNormalization(x)`` with ``p=2`` and the default ``axis=-1`` (again no
  look at the ``ReduceSum`` axes), named after the final ``Mul``.

The matchers are walked as Quark walks them (graph order, the same loose checks: an
op type here and there, no look at most of the constants), so a pattern that Quark
fuses is fused here and one it does not is not. Two deliberate differences: a
subgraph of an ``If`` / ``Loop`` / ``Scan`` is left alone, and a fusion that would
delete a tensor that is a graph output is skipped (Quark would write a broken graph).

Implemented in C++ (``onnxsim/ported_quark_fusions.cpp``) and registered as the
``fuse_layer_norm``, ``fuse_gelu``, ``fuse_instance_norm``, ``fuse_l2_norm`` and
``apply_fusions`` passes, so the C, Rust and WebAssembly bindings reach the same code
through ``run_pass``; this module is its Python entry point.
"""

from __future__ import annotations

from typing import Optional

import onnx

from onnxsim.passes import run_model_pass

__all__ = [
    "apply_fusions",
    "fuse_gelu",
    "fuse_instance_norm",
    "fuse_l2_norm",
    "fuse_layer_norm",
]

# Quark: ``optimize_model`` skips the pass below these ai.onnx opsets (the fused op
# does not exist before them)
LAYER_NORM_MIN_OPSET = 17
GELU_MIN_OPSET = 20


def _opset(model: onnx.ModelProto) -> Optional[int]:
    versions = [o.version for o in model.opset_import if o.domain in ("", "ai.onnx")]
    return versions[0] if len(versions) == 1 else None


def _run(
    name: str, model: onnx.ModelProto, inplace: bool, **options: object
) -> onnx.ModelProto:
    out, _ = run_model_pass(name, model, **options)
    if inplace:
        model.CopyFrom(out)
        return model
    return out


def fuse_layer_norm(
    model: onnx.ModelProto, style: str = "quark", _inplace: bool = False
) -> onnx.ModelProto:
    """``ReduceMean`` / ``Sub`` / ``Pow`` / ``ReduceMean`` / ``Add`` / ``Sqrt`` /
    ``Div`` / ``Mul`` / ``Add`` -> ``LayerNormalization`` (Quark: ONNX Runtime's
    ``FusionLayerNormalization``). Needs opset >= 17 (the caller checks).

    The pattern starts at each ``ReduceMean``: its consumers are one or two ``Sub``
    reading the same input (the second is the duplicate older torch exports leave),
    one of them -- or a ``Cast`` after it -- feeds a ``Div`` whose denominator is
    ``Sqrt(ReduceMean(Pow(Sub, 2)) + eps)`` (``Cast`` allowed between the ``Pow`` and
    the ``Sub``), with ``0 < eps <= 1e-4``; the ``Div`` feeds a ``Mul`` by a 1-D
    constant and that an ``Add`` of a 1-D constant (a ``Cast`` between ``Div`` and
    ``Mul`` is removed as well). The intermediate tensors must have no other reader.
    """
    return _run("fuse_layer_norm", model, _inplace, style=str(style))


def fuse_gelu(
    model: onnx.ModelProto, style: str = "quark", _inplace: bool = False
) -> onnx.ModelProto:
    """The ``Erf`` form of Gelu -> one ``Gelu`` (Quark: ONNX Runtime's ``FusionGelu``).
    Needs opset >= 20 (the caller checks). Three shapes, each from an ``Erf``:

    - PyTorch: ``x / sqrt(2)`` -> ``Erf`` -> ``+ 1`` -> ``Mul`` by ``x`` and by 0.5
      (before, ``Mul(x, 0.5)`` feeding the last ``Mul``, or after it);
    - Keras: ``x / sqrt(2)`` (or ``/ Sqrt(2)``) -> ``Erf`` -> ``+ 1`` -> ``* 0.5`` -> ``* x``;
    - TensorFlow: ``x * 0.7071`` -> ``Erf`` -> ``+ 1`` -> ``* 0.5`` -> ``* x``;

    the last two want ``x`` to be the output of a node (not a graph input). The tanh
    form is not matched.
    """
    return _run("fuse_gelu", model, _inplace, style=str(style))


def fuse_instance_norm(
    model: onnx.ModelProto, _inplace: bool = False
) -> onnx.ModelProto:
    """The TensorFlow-style InstanceNorm -> ``InstanceNormalization`` (Quark's
    ``Optimizer.fuse_instance_norm``). The pattern, from the final ``Add``::

        mean = GlobalAveragePool(x)          d = x - mean            (Sub)
        var  = GlobalAveragePool(d * d)      (Mul)
        s    = Reciprocal(Sqrt(var + eps)) * scale                   (Add, Sqrt, Reciprocal, Mul)
        y    = (x * s) + (bias - mean * s)                           (Mul, Mul, Sub, Add)

    The ``scale`` and ``bias`` initializers (``[1, C, 1, 1]``) become ``[C]`` in
    place; ``epsilon`` is the ``eps`` initializer's value. Quark checks the op types of
    the chain and where the ``Sub``'s second input, the ``GlobalAveragePool`` nodes and
    the scale / bias / eps come from -- not what the ``Mul`` feeding the final ``Add``
    reads -- and the model is topologically sorted afterwards, matched or not.
    """
    return _run("fuse_instance_norm", model, _inplace)


def fuse_l2_norm(model: onnx.ModelProto, _inplace: bool = False) -> onnx.ModelProto:
    """The L2 normalization built from ``ReduceSum`` -> ``LpNormalization`` (Quark's
    ``Optimizer.fuse_l2_norm``). From the final ``Mul``::

        y = Unsqueeze(..) * Reciprocal(Sqrt(Max(ReduceSum(Mul(Unsqueeze(x), ..)), eps)))

    becomes ``LpNormalization(Unsqueeze(x), p=2)`` -- with the default ``axis=-1``
    whatever the ``ReduceSum`` reduced over (Quark does not look). The model is
    topologically sorted afterwards, matched or not.
    """
    return _run("fuse_l2_norm", model, _inplace)


def apply_fusions(
    model: onnx.ModelProto,
    instance_norm: bool = True,
    l2_norm: bool = True,
    layer_norm: bool = True,
    gelu: bool = True,
    style: str = "quark",
) -> onnx.ModelProto:
    """The four fusions in Quark's order (``style="ort"``: the fused nodes ONNX
    Runtime's own fusion writes, for a caller standing in for it). A copy is returned
    (the input itself when no pass applies)."""
    opset = _opset(model)
    run_ln = layer_norm and opset is not None and opset >= LAYER_NORM_MIN_OPSET
    run_gelu = gelu and opset is not None and opset >= GELU_MIN_OPSET
    if not (instance_norm or l2_norm or run_ln or run_gelu):
        return model
    return run_model_pass(
        "apply_fusions",
        model,
        instance_norm=bool(instance_norm),
        l2_norm=bool(l2_norm),
        layer_norm=bool(layer_norm),
        gelu=bool(gelu),
        style=str(style),
    )[0]
