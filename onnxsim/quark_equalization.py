"""Quark-faithful cross-layer equalization (``CLEConfig``) and stem-BN
equalization for ONNX graphs.

Where :mod:`onnxsim.quark_cle` equalizes Gemm / MatMul chains generically, this
module reproduces what ``quark.onnx.algorithm.cle`` does -- patterns, options
and arithmetic -- so a ``CLEConfig`` run through :mod:`onnxsim.quark_compat`
gives the weights Quark gives (``tests/test_quark_algo_parity.py`` compares
them against the installed ``amd-quark``):

- *pairs*: ``Conv|Gemm -> [Relu | LeakyRelu | Pad | ReduceMean]* -> Conv|Gemm``
  where every intermediate tensor has one consumer. The head's output channels
  are multiplied by ``s = sqrt(r_tail / r_head)`` and the tail's matching input
  channels divided by it (``r``: per-channel max-abs weight; the head's range
  optionally includes its bias, see ``scale_append_bias``);
- *triples* ``Conv -> [Relu] -> depthwise Conv -> [Relu] -> pointwise Conv``:
  one cube-root balance across the three layers;
- options ``steps`` (``CLESteps``; ``-1`` = until the summed weight change falls
  below ``total_layer_diff_threshold``), ``weight_threshold``,
  ``scale_append_bias``, ``scale_use_threshold``; ``balance_method`` is
  accepted and, as in Quark, only ``"max"`` exists;
- ``replace_clip6`` (``ReplaceClip6Relu``): ``Clip(0, 6)`` -> ``Relu`` first;
- :func:`stem_equalize`: scale the weak output channels of the first Conv up
  (clamped to 16x) and fold ``1/s`` into every BatchNormalization behind it.

Only float32 constant weights are touched. Differences from Quark, all in
cases where Quark would emit a model that computes something else (or crash):
an intermediate tensor that is also a graph output ends a pattern, and a pair
whose channel counts disagree is skipped.

Implemented in C++ (``onnxsim/ported_quark_equalization.cpp``) and registered
as the ``replace_clip6_with_relu``, ``quark_equalize``,
``quark_stem_equalize`` and ``apply_cle_config`` passes, so the C, Rust and
WebAssembly bindings reach the same code through ``run_pass``.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Sequence

import onnx

from onnxsim.passes import run_model_pass

#: Quark's static ``op_types_to_quantize`` contain these two; CLE only looks at them
DEFAULT_OP_TYPES = ("Conv", "Gemm")


def replace_clip6_with_relu(model: onnx.ModelProto) -> onnx.ModelProto:
    """``Clip(0, 6)`` with constant bounds -> ``Relu`` (in place)."""
    out, info = run_model_pass("replace_clip6_with_relu", model)
    if info.get("changed"):
        model.CopyFrom(out)
    return model


def equalize(
    model: onnx.ModelProto,
    steps: int = 1,
    balance_method: str = "max",
    weight_threshold: float = 0.5,
    scale_append_bias: bool = True,
    scale_use_threshold: bool = True,
    total_layer_diff_threshold: float = 1.9e-7,
    op_types: Iterable[str] = DEFAULT_OP_TYPES,
    nodes_to_quantize: Sequence[str] = (),
    nodes_to_exclude: Sequence[str] = (),
    replace_clip6: bool = False,
) -> onnx.ModelProto:
    """Quark's ``cle_transforms`` (see the module docstring). Returns a
    modified copy of ``model``."""
    if balance_method != "max":
        raise ValueError(f"unknown CLE balance method {balance_method!r}")
    return run_model_pass(
        "quark_equalize",
        model,
        steps=int(steps),
        balance_method=str(balance_method),
        weight_threshold=float(weight_threshold),
        scale_append_bias=bool(scale_append_bias),
        scale_use_threshold=bool(scale_use_threshold),
        total_layer_diff_threshold=float(total_layer_diff_threshold),
        op_types=[str(t) for t in op_types],
        nodes_to_quantize=[str(n) for n in nodes_to_quantize],
        nodes_to_exclude=[str(n) for n in nodes_to_exclude],
        replace_clip6=bool(replace_clip6),
    )[0]


def stem_equalize(
    model: onnx.ModelProto,
    op_types: Iterable[str] = DEFAULT_OP_TYPES + ("MatMul",),
    nodes_to_quantize: Sequence[str] = (),
    nodes_to_exclude: Sequence[str] = (),
) -> onnx.ModelProto:
    """Quark's ``stem_equalize_transforms``: weak channels of the first Conv
    are scaled up by ``clip(max_absmax / absmax_c, 1, 16)`` and the inverse is
    folded into the BatchNormalizations downstream (``gamma /= s``,
    ``mean *= s``), which keeps the float function exact. No-op unless the stem
    Conv's output reaches BatchNormalizations through Relu / pooling /
    Identity / zero Pad / Concat only. Returns a modified copy."""
    return run_model_pass(
        "quark_stem_equalize",
        model,
        op_types=[str(t) for t in op_types],
        nodes_to_quantize=[str(n) for n in nodes_to_quantize],
        nodes_to_exclude=[str(n) for n in nodes_to_exclude],
    )[0]


def apply_cle_config(
    model: onnx.ModelProto,
    params: Dict[str, Any],
    extra_options: Dict[str, Any],
    exclude: Sequence[str] = (),
    op_types: Iterable[str] = DEFAULT_OP_TYPES + ("MatMul",),
) -> onnx.ModelProto:
    """Quark's pre-quantization CLE stage: stem equalization, then
    ``cle_transforms``. ``params`` are a ``CLEConfig``'s keyword arguments;
    ``extra_options`` (``CLESteps`` ...) take precedence over them, as in
    Quark's ``CLEConfig.get_options``."""

    def opt(key: str, name: str, default: Any) -> Any:
        return extra_options.get(key, params.get(name, default))

    balance_method = opt("CLEBalanceMethod", "cle_balance_method", "max")
    if balance_method != "max":
        raise ValueError(f"unknown CLE balance method {balance_method!r}")
    # (shape inference -- the stem search reads static channel counts from
    # value_info -- runs in C++, best effort as before)
    return run_model_pass(
        "apply_cle_config",
        model,
        steps=int(opt("CLESteps", "cle_steps", 1)),
        balance_method=str(balance_method),
        weight_threshold=float(opt("CLEWeightThreshold", "cle_weight_threshold", 0.5)),
        scale_append_bias=bool(
            opt("CLEScaleAppendBias", "cle_scale_append_bias", True)
        ),
        scale_use_threshold=bool(
            opt("CLEScaleUseThreshold", "cle_scale_use_threshold", True)
        ),
        total_layer_diff_threshold=float(
            opt("CLETotalLayerDiffThreshold", "cle_total_layer_diff_threshold", 1.9e-7)
        ),
        replace_clip6=bool(extra_options.get("ReplaceClip6Relu", False)),
        exclude=[str(n) for n in exclude],
        op_types=[str(t) for t in op_types],
    )[0]


__all__ = [
    "apply_cle_config",
    "equalize",
    "replace_clip6_with_relu",
    "stem_equalize",
]
