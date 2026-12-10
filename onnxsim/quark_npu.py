"""The NPU graph rewrites Quark's ``XINT8`` (power-of-two scales, ``EnableNPUCnn``)
quantizer applies to the Q/DQ graph it has just built, for the Q/DQ models
:mod:`onnxsim.quark_compat` emits. Two stages, in Quark's order:

**DPU simulation** (``SimulateDPU``, each switchable like Quark's option):

- ``ConvertLeakyReluToDPUVersion``: ``LeakyRelu`` ``alpha`` -> ``round(alpha *
  256) / 256``;
- ``ConvertSigmoidToHardSigmoid``: ``Sigmoid`` -> ``HardSigmoid(alpha=1/6)``;
- ``ConvertHardSigmoidToDPUVersion``: a ``Mul`` by ``(2731 / 16384) / (1 / 6)``
  after every ``HardSigmoid(alpha=1/6)``;
- ``ConvertAvgPoolToDPUVersion``: a ``Mul`` after every ``AveragePool`` /
  ``GlobalAveragePool`` with a square kernel that makes ``sum / n`` behave like
  the NPU's fixed-point reciprocal (``9 * 7 / 64`` for 3x3, ... , the best
  ``k / 2**n`` approximation of ``1 / (kh * kw)`` otherwise, ``1.0`` beyond
  255);
- ``ConvertReduceMeanToDPUVersion``: the same for a ``ReduceMean``;
- ``ConvertClipToDPUVersion`` (opt-in): ``Clip`` bounds rounded into the int8
  range.

**Quantization-position refinement** (``adjust_quantize_info``): the scales of
the Q/DQ pairs are powers of two ``2**-pos``; the NPU limits the shifts between
them, and ``MaxLoopNum`` (5) rounds of the following passes move the positions
until none changes -- ``AlignConcat`` (output and inputs of a ``Concat`` take
the smallest position), ``AlignPool`` / ``AlignPad`` / ``AlignSlice`` (input
and output of a pool / pad / slice take the smaller position),
``AdjustShiftRead`` (``Add`` / ``Sub`` inputs at most 7 positions apart),
``AdjustShiftWrite`` (``Add``: ``min(ipos) - opos`` in [-7, 25]; ``Mul``:
``sum(ipos) - opos`` in [0, 32]), ``AdjustShiftCut`` (``wpos + ipos - opos`` of
a ``Conv`` / ``Gemm`` in [0, 16], moving the *weight* position),
``AdjustShiftBias`` (``wpos + ipos - bpos`` in ``[min(0, shift_cut - 16), 15]``,
moving the *bias* position), ``AdjustHardSigmoid`` and ``AdjustShiftSwish``.
Only the scales change: the stored integer codes stay, so moving a weight or
bias position rescales that constant by a power of two -- as Quark does.

The lookups (which Q/DQ node is "the input position of this node": the one
producing its first input, through a ``Pad`` for a pool; "the output position":
the first Q/DQ reading its output, through the DPU ``Mul`` of a pool /
``HardSigmoid`` or a following Relu-like node whose Q/DQ was removed) follow
Quark's, including its first-match-in-graph-order rule.

The passes visit the nodes in list order, so the order matters: the caller
(:mod:`onnxsim.quark_compat`) first sorts the Q/DQ graph the way Quark's
``topological_sort`` does (:func:`onnxsim.quark_marking.quark_qdq_sorted`), and the
rewrites append their nodes at the end of the list like Quark's ``insert_mul``: the
``HardSigmoid`` that replaces a ``Sigmoid``, then each ``Constant`` + ``Mul``. Pool and
``ReduceMean`` shapes come from the graph as it was before any rewrite
(``value_info``; a graph input or output has none, and its pool / mean is left alone).

``ConvertSoftmaxToDPUVersion`` (:func:`softmax_dpu_nodes`: the bfloat16
polynomial exponential, the sum and a division) and
``ConvertInstanceNormToDPUVersion`` (``ExtendedInstanceNormalization`` of the
``com.amd.quark`` domain, a custom operator) are opt-in like in Quark.

Quark's extended quantizer (``A8W8`` and the 16-bit presets) runs the same
``simulate_transforms`` (:func:`apply_extended_rewrites`), every conversion opt-in
and on a graph without ``value_info``: a ``GlobalAveragePool`` / ``ReduceMean`` is
never rescaled there, an ``AveragePool`` with a square ``kernel_shape`` is.

The graph rewrites run in C++ (``onnxsim/ported_quark_graphs.cpp``: the
``quark_simulate_dpu``, ``quark_adjust_quantize_info``, ``apply_npu_cnn_rewrites``
and ``apply_extended_rewrites`` passes, reachable from every binding); this module
maps Quark's option names and its Python callables onto them.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

import numpy as np
import onnx
from onnx import helper

from onnxsim.passes import run_model_pass

_QDQ = ("QuantizeLinear", "DequantizeLinear")
_ANNOTATE_OPS = (
    "Conv",
    "Add",
    "MaxPool",
    "AveragePool",
    "GlobalAveragePool",
    "MatMul",
    "Gemm",
    "ConvTranspose",
)
_AVG_POOLS = ("AveragePool", "GlobalAveragePool")
HARD_SIGMOID_SCALE = (2731.0 / 16384.0) / (1.0 / 6.0)
# Quark's option names for the refinement passes -> defaults
_ADJUST_OPTIONS = (
    "AdjustShiftCut",
    "AdjustShiftBias",
    "AdjustShiftRead",
    "AdjustShiftWrite",
    "AdjustHardSigmoid",
    "AdjustShiftSwish",
    "AlignConcat",
    "AlignPool",
    "AlignPad",
    "AlignSlice",
)
_SIMULATE_DEFAULTS = {
    "ConvertLeakyReluToDPUVersion": True,
    "ConvertSigmoidToHardSigmoid": True,
    "ConvertHardSigmoidToDPUVersion": True,
    "ConvertAvgPoolToDPUVersion": True,
    "ConvertReduceMeanToDPUVersion": True,
    "ConvertSoftmaxToDPUVersion": False,
    "ConvertInstanceNormToDPUVersion": False,
    "ConvertClipToDPUVersion": False,
}
#: the extended quantizer (``A8W8``, the 16-bit presets) runs the same
#: ``simulate_transforms``, but every conversion is off unless asked for
_EXTENDED_SIMULATE_DEFAULTS = {k: False for k in _SIMULATE_DEFAULTS}


def scale2pos(scale: float) -> int:
    """Fixed-point position of a power-of-two scale (``round(-log2(scale))``,
    the scale clamped to ``[2**-127, 2**127]``)."""
    scale = min(max(float(scale), 2.0**-127), 2.0**127)
    return int(np.rint(-np.log2(scale)))


def pos2scale(pos: int) -> float:
    return float(np.power(2.0, -pos))


def _approx(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(b))


def dpu_leaky_relu_alpha(alpha: float) -> float:
    """The NPU's LeakyRelu slope: ``alpha`` as a multiple of 1/256."""
    return round(alpha * 256) / 256.0


def avg_pool_dpu_scale(kh: int, kw: int) -> float:
    """The factor the NPU's fixed-point average pooling is off by for a
    ``kh x kw`` window (``sum * k / 2**n`` instead of ``sum / (kh * kw)``,
    rescaled to ``1`` for the exact reciprocal)."""
    if kh > 255 or kw > 255:
        return 1.0
    special = {
        (3, 3): 9.0 * 7.0 / 64.0,
        (5, 5): 25.0 * 10.0 / 256.0,
        (6, 6): 36.0 * 7.0 / 256.0,
        (7, 7): 49.0 * 21.0 / 1024.0,
        (14, 14): 196.0 * 21.0 / 4096.0,
    }
    if (kh, kw) in special:
        return special[(kh, kw)]
    return reciprocal_dpu_scale(kh * kw)


def reciprocal_dpu_scale(rec: int) -> float:
    """``k / 2**n * rec`` for the ``n`` (below ``7 + ceil(log2(rec))``) at which
    ``k / 2**n`` is closest to ``1 / rec``, ``k = round(2**n / rec)``."""
    n_max = 7 + math.ceil(math.log2(rec))
    pows = [2**n for n in range(n_max)]
    ks = [round(p / rec) for p in pows]
    diffs = [abs(k / p - 1 / rec) for k, p in zip(ks, pows)]
    n = diffs.index(min(diffs))
    return (ks[n] / 2**n) * rec


def _is_hard_sigmoid(node: onnx.NodeProto) -> bool:
    """Quark's ``check_hard_sigmoid_condition``: ``alpha`` ~ 1/6 and ``beta``
    absent or ~ 0.5 (whatever the op type)."""
    attrs = {a.name: a for a in node.attribute}
    alpha = "alpha" in attrs and _approx(attrs["alpha"].f, 1.0 / 6.0)
    beta = "beta" not in attrs or _approx(attrs["beta"].f, 0.5)
    return bool(alpha and beta)


# Quark's option names -> the options of the C++ passes
# (onnxsim/ported_quark_graphs.cpp)
_SIMULATE_PASS_OPTIONS = {
    "ConvertLeakyReluToDPUVersion": "convert_leaky_relu",
    "ConvertSigmoidToHardSigmoid": "convert_sigmoid",
    "ConvertHardSigmoidToDPUVersion": "convert_hard_sigmoid",
    "ConvertAvgPoolToDPUVersion": "convert_avg_pool",
    "ConvertReduceMeanToDPUVersion": "convert_reduce_mean",
    "ConvertSoftmaxToDPUVersion": "convert_softmax",
    "ConvertInstanceNormToDPUVersion": "convert_instance_norm",
    "ConvertClipToDPUVersion": "convert_clip",
}
_ADJUST_PASS_OPTIONS = {
    "AdjustShiftCut": "adjust_shift_cut",
    "AdjustShiftBias": "adjust_shift_bias",
    "AdjustShiftRead": "adjust_shift_read",
    "AdjustShiftWrite": "adjust_shift_write",
    "AdjustHardSigmoid": "adjust_hard_sigmoid",
    "AdjustShiftSwish": "adjust_shift_swish",
    "AlignConcat": "align_concat",
    "AlignPool": "align_pool",
    "AlignPad": "align_pad",
    "AlignSlice": "align_slice",
}


def _simulate_options(
    model: onnx.ModelProto,
    options: Dict[str, Any],
    defaults: Dict[str, bool],
    should_simulate: Optional[Callable[[onnx.NodeProto], bool]],
) -> Dict[str, Any]:
    """The simulation options of the C++ passes: every conversion switched on or
    off (``options`` over ``defaults``, by truthiness as in Quark), and the nodes
    ``should_simulate`` refuses, by index (it is only ever asked about the
    model's own nodes, before any of them is rewritten)."""
    out: Dict[str, Any] = {
        _SIMULATE_PASS_OPTIONS[k]: bool(options.get(k, defaults[k]))
        for k in _SIMULATE_PASS_OPTIONS
    }
    out["unsimulated_nodes"] = (
        []
        if should_simulate is None
        else [i for i, n in enumerate(model.graph.node) if not should_simulate(n)]
    )
    return out


def adjust_quantize_info(
    model: onnx.ModelProto,
    relu_like: Callable[[onnx.NodeProto], bool],
    max_loop_num: int = 5,
    **flags: bool,
) -> onnx.ModelProto:
    """Quark's ``adjust_quantize_info`` on the Q/DQ ``model`` (in place): up to
    ``max_loop_num`` rounds of the alignment passes, then the shift passes,
    until a round changes nothing. ``flags`` are the ``Adjust*`` / ``Align*``
    option names (all default on)."""
    options: Dict[str, Any] = {
        _ADJUST_PASS_OPTIONS[k]: bool(flags.get(k, True)) for k in _ADJUST_OPTIONS
    }
    out, _ = run_model_pass(
        "quark_adjust_quantize_info",
        model,
        max_loop_num=int(max_loop_num),
        relu_like_nodes=[i for i, n in enumerate(model.graph.node) if relu_like(n)],
        **options,
    )
    model.CopyFrom(out)
    return model


def softmax_dpu_nodes(node: onnx.NodeProto, opset: int) -> List[onnx.NodeProto]:
    """The nodes Quark's ``SimulateDPUSoftmax`` replaces a ``Softmax`` with: an
    exponential from a degree-3 polynomial around ``x - floor(x / ln 2) * ln 2``
    scaled by ``2 ** floor(x / ln 2)``, the sum over the softmax axis and a
    division, every step in bfloat16 as the DPU does (Newton-Raphson reciprocal
    left out, as there). ``[]`` below opset 7."""
    if opset < 7:
        return []
    sm = onnx.NodeProto()
    sm.CopyFrom(node)
    sm.op_type = "Softmax"  # (the replacement does not depend on it)
    probe = helper.make_model(
        helper.make_graph([sm], "softmax", [], []),
        opset_imports=[helper.make_opsetid("", int(opset))],
    )
    off = {v: False for v in _SIMULATE_PASS_OPTIONS.values()}
    off["convert_softmax"] = True
    out, _ = run_model_pass("quark_simulate_dpu", probe, value_info=False, **off)
    return list(out.graph.node)


def simulate_dpu(
    model: onnx.ModelProto,
    should_simulate: Callable[[onnx.NodeProto], bool],
    options: Dict[str, Any],
    nodes_to_skip: Optional[Set[str]] = None,
    defaults: Optional[Dict[str, bool]] = None,
    value_info: bool = True,
) -> onnx.ModelProto:
    """Quark's ``simulate_transforms`` (see the module docstring), in place.
    ``defaults`` are the per-option defaults of the quantizer
    (:data:`_SIMULATE_DEFAULTS` for the NPU CNN one). ``value_info`` False: the
    graph Quark's extended quantizer hands over has no ``value_info``, so a
    ``GlobalAveragePool`` / ``ReduceMean`` (whose window comes from the input shape)
    is never converted -- only an ``AveragePool`` with a square ``kernel_shape``."""
    dflt = _SIMULATE_DEFAULTS if defaults is None else defaults
    out, _ = run_model_pass(
        "quark_simulate_dpu",
        model,
        value_info=bool(value_info),
        nodes_to_skip=sorted(str(x) for x in (nodes_to_skip or ())),
        **_simulate_options(model, options, dflt, should_simulate),
    )
    model.CopyFrom(out)
    return model


def apply_npu_cnn_rewrites(
    model: onnx.ModelProto,
    options: Dict[str, Any],
    relu_like_ops: Sequence[str],
    should_simulate: Optional[Callable[[onnx.NodeProto], bool]] = None,
) -> onnx.ModelProto:
    """Run Quark's NPU CNN post-quantization stages on a copy of ``model``:
    DPU simulation unless ``SimulateDPU`` is False, then position refinement
    unless ``NPULimitationCheck`` is False. ``relu_like_ops`` are the op types
    whose Q/DQ pair behind a Conv / Add / pool Quark removed (``Relu``,
    ``Clip`` with (0, 6) / (0, 1) bounds, ...), through which an output
    position is looked up."""
    adjust = {
        _ADJUST_PASS_OPTIONS[k]: bool(options[k])
        for k in _ADJUST_OPTIONS
        if k in options
    }
    return run_model_pass(
        "apply_npu_cnn_rewrites",
        model,
        simulate_dpu=options.get("SimulateDPU", True) is not False,
        npu_limitation_check=options.get("NPULimitationCheck", True) is not False,
        max_loop_num=int(options.get("MaxLoopNum", 5)),
        relu_like_ops=[str(x) for x in relu_like_ops],
        **_simulate_options(model, options, _SIMULATE_DEFAULTS, should_simulate),
        **adjust,
    )[0]


def extended_simulates(options: Dict[str, Any]) -> bool:
    """Whether Quark's extended quantizer converts anything for the DPU: one of
    the ``Convert*ToDPUVersion`` / ``ConvertSigmoidToHardSigmoid`` options is on
    (they all default to off there) and ``SimulateDPU`` is not ``False``."""
    return options.get("SimulateDPU", True) is not False and any(
        bool(options.get(k, False)) for k in _EXTENDED_SIMULATE_DEFAULTS
    )


def apply_extended_rewrites(
    model: onnx.ModelProto,
    options: Dict[str, Any],
    should_simulate: Optional[Callable[[onnx.NodeProto], bool]] = None,
) -> onnx.ModelProto:
    """Quark's extended quantizer's DPU simulation (``_simulate_transforms``) on a
    copy of ``model``: the same conversions as the NPU CNN quantizer's, all opt-in."""
    return run_model_pass(
        "apply_extended_rewrites",
        model,
        **_simulate_options(
            model, options, _EXTENDED_SIMULATE_DEFAULTS, should_simulate
        ),
    )[0]


__all__: Any = [
    "adjust_quantize_info",
    "apply_extended_rewrites",
    "apply_npu_cnn_rewrites",
    "extended_simulates",
    "avg_pool_dpu_scale",
    "dpu_leaky_relu_alpha",
    "pos2scale",
    "reciprocal_dpu_scale",
    "scale2pos",
    "simulate_dpu",
    "softmax_dpu_nodes",
]
