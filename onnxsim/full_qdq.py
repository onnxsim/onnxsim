"""Whole-graph static QDQ quantization for NPU backends (QNN HTP, ...).

:func:`onnxsim.quantize_static` wraps only the *inputs* of MatMul/Gemm/Conv in
QuantizeLinear/DequantizeLinear. That is the right shape for a CPU runtime
that fuses ``DQ -> MatMul`` into an integer kernel, but an NPU compiler such
as Qualcomm's QNN HTP backend only runs a node in integer arithmetic when it
forms a complete *QDQ node unit*: every float input comes from a
``DequantizeLinear`` and every output goes straight into a
``QuantizeLinear``. A Conv whose output stays float (and every Relu/Add/
MaxPool in between) runs in fp16 instead, with conversions on both sides.

:func:`quantize_full_qdq` produces that whole-graph form:

- every float activation touching a quantized node gets a calibrated
  ``Q -> DQ`` pair (uint8 by default, uint16 for ``activation_dtype="uint16"``);
- Conv/ConvTranspose/Gemm/MatMul constant weights become int8, symmetric,
  per output channel; Conv/Gemm biases become int32 with scale
  ``input_scale * weight_scale`` (what integer accumulators need);
- any other constant input of a quantized node is quantized per tensor with
  the activation dtype;
- data-movement ops (Reshape, Transpose, MaxPool, Resize, GridSample, ...)
  reuse their input's quantization parameters for their output, so they are
  exact and need no requantization;
- a Relu right after a quantized producer is folded into that producer's
  output quantization (a uint8 Q with zero point 0 already clamps at 0);
- ``remove_qdq_after`` / ``fold_activation`` / ``adjust_activation_ranges`` /
  ``align_ops`` / ``unshared_ops`` / ``shared_ops`` / ``weight_symmetric`` /
  ``quantize_bias`` reproduce AMD Quark's graph-placement and quantizer
  options (:mod:`onnxsim.quark_compat` sets them from ``extra_options``);
- nodes can be left in float (``op_types`` include list, ``exclude_op_types``,
  ``exclude_nodes``): mixed precision, e.g. keeping LayerNorm/Softmax and
  sampling coordinates in fp16 while the Linear layers run in int8.

:func:`quantized_io` then optionally drops the float boundary: a graph input
becomes the uint8 tensor its ``QuantizeLinear`` produced (the caller
quantizes on the host, typically for free in preprocessing), a graph output
becomes the quantized tensor before its ``DequantizeLinear``.

Calibration reuses :func:`onnxsim.calibration.calibrate` (every calibration
method it supports is available through ``method``).

The graph rewriting runs in C++ (``onnxsim/ported_full_qdq.cpp``) through the
pass registry -- ``quantize_full_qdq`` (with precomputed ``ranges``),
``list_full_qdq_activations``, ``quantized_io`` and
``sampling_coordinate_tensors`` -- so the C API, Rust and WebAssembly bindings
reach the same code. Calibration (ONNX Runtime and its many methods) stays
here: :func:`quantize_full_qdq` asks ``list_full_qdq_activations`` what to
calibrate and hands the ranges to the C++ pass.
"""

import json
import warnings
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import onnx
from onnx import TensorProto

from onnxsim.calibration import Tensors, calibrate
from onnxsim.passes import _jsonable, run_pass

__all__ = ["quantize_full_qdq", "quantized_io", "sampling_coordinate_tensors"]

# Output values are a subset / convex combination of the data input's values
# (with 0 for padding, and every range here contains 0), so the output can
# share the input's quantization parameters exactly.
_SHARED_QPARAM_OPS = {
    "Reshape",
    "Transpose",
    "Flatten",
    "Squeeze",
    "Unsqueeze",
    "MaxPool",
    "Slice",
    "Split",
    "Expand",
    "Tile",
    "Gather",
    "DepthToSpace",
    "SpaceToDepth",
    "Identity",
    "GridSample",
    "Resize",
}

# Inputs that carry tensor data; the rest (shapes, indices, scales, axes, ...)
# are never quantized. Ops not listed: every input is data.
_DATA_INPUTS = {
    "Reshape": (0,),
    "Expand": (0,),
    "Tile": (0,),
    "Slice": (0,),
    "Split": (0,),
    "Squeeze": (0,),
    "Unsqueeze": (0,),
    "Gather": (0,),
    "Resize": (0,),
    "Pad": (0, 2),
    "Clip": (0,),
    "TopK": (0,),
    "ReduceMean": (0,),
    "ReduceSum": (0,),
    "ReduceMax": (0,),
}

# Never quantized: shape arithmetic, existing Q/DQ, control flow.
_NEVER_QUANTIZED = {
    "QuantizeLinear",
    "DequantizeLinear",
    "Shape",
    "Size",
    "Constant",
    "ConstantOfShape",
    "Range",
    "NonZero",
    "Cast",
    "If",
    "Loop",
    "Scan",
    "ArgMax",
    "ArgMin",
}

#: producers whose output Quark leaves un-Q/DQ'd before a Relu-like consumer
QUARK_QDQ_PRODUCERS = (
    "Conv",
    "Add",
    "MaxPool",
    "AveragePool",
    "GlobalAveragePool",
    "MatMul",
    "Gemm",
    "ConvTranspose",
)
_DTYPES = {
    "uint8": (TensorProto.UINT8, np.uint8, 0, 255),
    "uint16": (TensorProto.UINT16, np.uint16, 0, 65535),
    "int8": (TensorProto.INT8, np.int8, -128, 127),
    "int16": (TensorProto.INT16, np.int16, -32768, 32767),
}
# the code ranges ``reduce_range`` leaves weights (Quark's reduced-range table)
def _pof2(scale: float) -> float:
    """The smallest power of two >= ``scale`` (never clips more than ``scale``).
    A scale a rounding error above a power of two (``absmax / 127 * 127``)
    counts as that power of two."""
    return float(2.0 ** np.ceil(np.log2(scale) - 1e-9)) if scale > 0 else scale


# Quark's symmetric integer ranges (``get_qmin_qmax_for_qType(symmetric=True)``)
def _weight_qparams(
    lo: object, hi: object, qmin: int, qmax: int, symmetric: bool
) -> Tuple[np.float32, int]:
    """``(scale, zero_point)`` of a weight tensor (or channel) on the
    ``[qmin, qmax]`` grid, in the dtypes Quark's ``compute_scale_zp`` uses:
    float32 range, float64 scale and zero point, float32 scale stored."""
    lo32 = np.minimum(np.float32(lo), np.float32(0))
    hi32 = np.maximum(np.float32(hi), np.float32(0))
    if symmetric:
        a = np.maximum(np.abs(lo32), np.abs(hi32))
        lo32, hi32 = -a, a
    scale = np.float64(hi32 - lo32) / np.float64(qmax - qmin)
    if scale < np.finfo(np.float32).tiny:
        return np.float32(1.0), 0
    zp = int(np.round(np.float64(qmin) - np.float64(lo32) / scale))
    if symmetric and qmin == 0 and qmax == 255 and zp == 127:
        zp = 128
    return np.float32(scale), zp


def _float_tensor_names(model: onnx.ModelProto) -> set:
    g = model.graph
    floats = set()
    for vi in list(g.input) + list(g.value_info) + list(g.output):
        if vi.type.tensor_type.elem_type in (TensorProto.FLOAT, TensorProto.FLOAT16):
            floats.add(vi.name)
    for init in g.initializer:
        if init.data_type in (TensorProto.FLOAT, TensorProto.FLOAT16):
            floats.add(init.name)
    return floats


def _constants_to_initializers(
    model: onnx.ModelProto, keep: Optional[set] = None
) -> None:
    """Fold the ``Constant`` nodes into initializers, except those producing a
    tensor of ``keep``."""
    g = model.graph
    kept = []
    for n in g.node:
        if (
            n.op_type == "Constant"
            and len(n.attribute) == 1
            and n.attribute[0].name == "value"
            and not (keep and n.output[0] in keep)
        ):
            t = onnx.TensorProto()
            t.CopyFrom(n.attribute[0].t)
            t.name = n.output[0]
            g.initializer.append(t)
        else:
            kept.append(n)
    del g.node[:]
    g.node.extend(kept)


def _is_quantized_node(
    n: onnx.NodeProto,
    op_types: Optional[set],
    exclude_op_types: set,
    exclude_nodes: set,
    skip_nodes: Optional[set] = None,
    contrib_ops: Optional[set] = None,
    constants: bool = False,
) -> bool:
    if (
        n.domain not in ("", "ai.onnx")
        and not (n.domain == "com.microsoft" and n.op_type in (contrib_ops or ()))
    ) or (
        n.op_type in _NEVER_QUANTIZED and not (constants and n.op_type == "Constant")
    ):
        return False
    if op_types is not None and n.op_type not in op_types:
        return False
    if skip_nodes and (n.name in skip_nodes or n.output[0] in skip_nodes):
        return False
    return (
        n.op_type not in exclude_op_types
        and n.name not in exclude_nodes
        and n.output[0] not in exclude_nodes
    )


def _data_inputs(
    n: onnx.NodeProto, inits: Optional[Dict[str, TensorProto]] = None
) -> List[str]:
    """The inputs of ``n`` that carry data. With ``inits``, the bias of a Conv /
    ConvTranspose / Gemm / InstanceNormalization that is not a constant is left out as well: Quark's
    quantizers only quantize a bias that is a weight (a Gemm whose ONNX Runtime
    fused ``C`` is an activation keeps it float)."""
    idx = _DATA_INPUTS.get(n.op_type)
    out = [x for i, x in enumerate(n.input) if x and (idx is None or i in idx)]
    if (
        inits is not None
        and n.op_type in ("Conv", "ConvTranspose", "Gemm", "InstanceNormalization")
        and len(n.input) > 2
        and n.input[2]
        and n.input[2] not in inits
    ):
        out = [x for x in out if x != n.input[2] or x in n.input[:2]]
    return out


def _pass_options(
    keep_constants: Union[bool, Iterable[str]] = False,
    tensor_dtypes: Optional[Dict[str, str]] = None,
    tensor_symmetric: Optional[Dict[str, bool]] = None,
    fake_weight_attributes: Optional[Dict[str, Dict[str, object]]] = None,
    **kwargs: object,
) -> Dict[str, object]:
    """:func:`quantize_full_qdq`'s keywords as the ``quantize_full_qdq`` /
    ``list_full_qdq_activations`` pass options (JSON-friendly: lists, string
    pairs, a JSON string for the fake-quant attribute overrides)."""
    opts: Dict[str, object] = {}
    for k, v in kwargs.items():
        if k == "align_ops":
            v = list(v or ())
        elif isinstance(v, (set, frozenset, tuple, list)) or (
            v is not None
            and not isinstance(v, (str, bool, int, float))
            and isinstance(v, Iterable)
        ):
            v = list(v)  # type: ignore[arg-type]
        opts[k] = v
    opts["tensor_dtypes"] = [[k, v] for k, v in (tensor_dtypes or {}).items()]
    opts["tensor_symmetric"] = [
        [k, "true" if v else "false"] for k, v in (tensor_symmetric or {}).items()
    ]
    if keep_constants is True or keep_constants is False:
        opts["keep_constants"] = keep_constants
        opts["keep_constant_names"] = []
    else:
        opts["keep_constants"] = False
        opts["keep_constant_names"] = list(keep_constants)  # type: ignore[arg-type]
    opts["fake_weight_attributes"] = (
        json.dumps(_jsonable(fake_weight_attributes)) if fake_weight_attributes else ""
    )
    return opts


def quantize_full_qdq(
    model: Union[str, onnx.ModelProto],
    calibration_data: Optional[Sequence[Tensors]] = None,
    activation_dtype: str = "uint8",
    per_channel: bool = True,
    op_types: Optional[Iterable[str]] = None,
    exclude_op_types: Iterable[str] = (),
    exclude_nodes: Iterable[str] = (),
    skip_nodes: Iterable[str] = (),
    fold_relu: bool = True,
    method: str = "minmax",
    providers: Optional[Sequence[str]] = None,
    ranges: Optional[Dict[str, Tuple[float, float]]] = None,
    tensor_dtypes: Optional[Dict[str, str]] = None,
    symmetric_activations: Optional[bool] = None,
    power_of_two: bool = False,
    weight_dtype: str = "int8",
    convert_inputs: bool = True,
    pof2_mode: str = "ceil",
    int8_bias: bool = False,
    int8_constants: bool = False,
    reduce_range: bool = False,
    softmax_unit_range: bool = False,
    align_eltwise_dtype: bool = False,
    ort_gemm_beta: bool = False,
    asymmetric_minmse_pof2: bool = False,
    prelu_slope_per_row: bool = False,
    excluded_nodes_stay_float: bool = True,
    adjust_bias_scale: Optional[bool] = None,
    tensor_symmetric: Optional[Dict[str, bool]] = None,
    calibrate_options: Optional[Dict[str, object]] = None,
    remove_qdq_after: Optional[Iterable[str]] = None,
    remove_qdq_producers: Iterable[str] = QUARK_QDQ_PRODUCERS,
    fold_activation: Optional[bool] = None,
    adjust_activation_ranges: bool = False,
    quantize_prelu_slope: bool = False,
    align_ops: Optional[Iterable[str]] = None,
    unshared_ops: Iterable[str] = (),
    quantize_bias: bool = True,
    weight_symmetric: bool = True,
    shared_ops: Iterable[str] = (),
    float_clamp_input: bool = False,
    contrib_ops: Iterable[str] = (),
    keep_constants: Union[bool, Iterable[str]] = False,
    fake_weight_dtype: Optional[str] = None,
    fake_weight_attributes: Optional[Dict[str, Dict[str, object]]] = None,
    fake_int32_bias: bool = False,
    quark_fp16: bool = False,
) -> onnx.ModelProto:
    """
    Quantize the whole graph to QDQ form for an NPU backend (see the module
    docstring for the exact rules).

    :param model: onnx ModelProto object or file path (float32)
    :param calibration_data: representative input batches (``{name: array}``),
            run through ONNX Runtime by :func:`onnxsim.calibration.calibrate`.
            Not needed when ``ranges`` is given.
    :param activation_dtype: ``"uint8"`` (default), ``"uint16"`` (W8A16;
            opset < 21 models get ``com.microsoft`` Q/DQ, which ONNX Runtime
            and its QNN execution provider accept), or the signed ``"int8"`` /
            ``"int16"`` (zero point 0)
    :param per_channel: int8 weights per output channel (default) or per tensor.
            Per channel needs a ``DequantizeLinear`` ``axis``, so a model below
            opset 13 raises (as Quark does); pass ``per_channel=False`` there --
            such models are quantized in place with per-tensor Q/DQ nodes (no
            ``axis``; the opset is never converted)
    :param op_types: only quantize nodes of these op types (default: all)
    :param exclude_op_types: never quantize nodes of these op types
    :param exclude_nodes: node names (or first-output names) to keep in float
    :param skip_nodes: node names (or first-output names) a quantizer would
            leave alone like a node outside ``op_types`` (it marks none of its
            tensors; its neighbours' quantizers still do), e.g. Quark's
            ``Relu`` / ``Clip`` fed by an unquantized tensor
    :param fold_relu: fold a Relu into its quantized producer's output Q (not
            done with symmetric activations: their zero point is centred)
    :param method: calibration method, passed to
            :func:`onnxsim.calibration.calibrate`
    :param providers: onnxruntime providers for calibration
    :param ranges: precomputed ``{tensor: (min, max)}`` (e.g. calibrated on a
            batch-1 twin of the model); skips calibration for those tensors
    :param tensor_dtypes: per-activation overrides of ``activation_dtype``
            (``{tensor: "uint16"}``), e.g. 16-bit sampling coordinates in an
            otherwise 8-bit graph. Data-movement ops pass their input's dtype
            on unless their output is overridden too.
    :param symmetric_activations: ``scale = absmax / half-range`` with a
            centred zero point (0 for signed types, 128 / 32768 for unsigned).
            Default: on for the signed dtypes, off for the unsigned ones.
    :param tensor_symmetric: per-activation overrides of
            ``symmetric_activations`` (``{tensor: True}``), alongside
            ``tensor_dtypes``
    :param power_of_two: round every activation and weight scale up to a
            power of two (fixed-point friendly, as Quark's ``XINT8``)
    :param weight_dtype: ``"int8"`` (default), ``"int16"`` or ``"uint8"`` for the
            Conv / ConvTranspose / Gemm / MatMul weights (int16 weights use
            ``com.microsoft`` Q/DQ below opset 21, like the 16-bit activations)
    :param convert_inputs: re-quantize an input whose dtype differs from its
            node's output dtype (the 8/16-bit "convert" described above);
            False leaves such nodes consuming one dtype and producing the
            other, as Quark's mixed-precision presets do
    :param pof2_mode: how ``power_of_two`` rounds the *weight* (and int8 bias)
            scales: ``"ceil"`` (default) takes the smallest power of two that
            does not clip; ``"minmse"`` is Quark's ``MinMSE`` search -- the
            power of two among five around the min/max scale with the least
            squared error over the weight values
            (:func:`onnxsim.calibration.pof2_minmse_weight_scale`), which may
            clip a few outliers for finer resolution. Activations are rounded
            by ``method`` instead: ``"minmse_pof2"`` searches them the same
            way (Quark's activation calibrator), any other method rounds up
    :param int8_bias: quantize Conv/ConvTranspose/Gemm biases to int8 with a
            per-tensor scale (a power of two under ``power_of_two``) instead
            of int32 with ``input_scale * weight_scale`` -- what Quark's
            ``XINT8`` emits
    :param reduce_range: Quark's legacy ``reduce_range``: weights (and the other
            constants quantized like weights) use the reduced code range --
            ``[-64, 64]`` for int8, ``[0, 127]`` for uint8, ``[-16384, 16384]``
            for int16 -- instead of the full one; activations and the biases'
            ``input * weight`` scales follow. Not with ``power_of_two``.
    :param int8_constants: quantize the other constant inputs of quantized
            nodes (a LayerNorm scale, a Mul operand, ...) to per-tensor
            symmetric int8 like weights, instead of the activation dtype
    :param align_eltwise_dtype: with ``int8_constants``, constant operands of
            Add / Sub / Mul / Div / Min / Max keep the activation dtype
            (Quark's ``AlignEltwiseQuantType``, set by its ``A16W8`` presets)
    :param ort_gemm_beta: ONNX Runtime's ``QDQGemm`` (Quark's): a quantized
            ``Gemm`` with a constant bias gets ``beta = 1`` and the beta moves into
            the int32 bias scale (``input scale * weight scale * beta``) -- the
            bias then stands for the original bias, not ``beta`` times it
    :param excluded_nodes_stay_float: an explicitly excluded node whose data
            inputs are all quantized and whose outputs would all be quantized
            (it would form a QDQ unit and run quantized) stays float, its
            consumers read the float value. ``False``: ONNX Runtime's (and
            Quark's) behaviour, the quantizer only does not mark the node -- its
            neighbours still put Q/DQ pairs around it
    :param prelu_slope_per_row: with ``per_channel``, a PRelu slope of rank > 1
            gets one scale per row (Quark's ``QDQPRelu``, in its NPU registry --
            the extended quantizer); otherwise per tensor
    :param asymmetric_minmse_pof2: allow ``method="minmse_pof2"`` with asymmetric
            activations: Quark's MinMSE calibration reports its (symmetric)
            ranges whatever ``ActivationSymmetric`` says, and the asymmetric
            quantizer formula then finds zero points of 0 (Softmax outputs
            excepted, which ONNX Runtime sets to ``(0, 1)``)
    :param adjust_bias_scale: Quark's ``adjust_bias_scale`` for the int32 biases:
            ``None`` -- run it after each round of the ``align_ops`` loop (if
            any); ``True`` -- also once without any alignment (its extended
            quantizer's refinement always runs); ``False`` -- never
    :param softmax_unit_range: calibrate every Softmax output to exactly
            ``(0, 1)`` instead of its observed range (what ONNX Runtime's QDQ
            quantizer, and so Quark's non-power-of-two presets, do)
    :param calibrate_options: extra keyword arguments for
            :func:`onnxsim.calibration.calibrate` (``range_symmetric``,
            ``moving_average``, ``quark_num_bins``, ...)
    :param remove_qdq_after: switches on Quark's rule for dropping the Q/DQ
            pair of an activation: the output of a ``remove_qdq_producers``
            node that has exactly one consumer, of one of these op types
            (``"Relu"``, ``"LeakyRelu"``, ``"PRelu"``, ``"Gelu"`` and
            ``"Clip"`` -- the latter only with constant bounds ``(0, 6)`` or
            ``(0, 1)``), stays float. ``None`` (default) keeps the older
            Relu-only behaviour of ``fold_relu``.
    :param remove_qdq_producers: producer op types of ``remove_qdq_after``
            (Quark's: Conv, Add, MaxPool, AveragePool, GlobalAveragePool,
            MatMul, Gemm, ConvTranspose; ``RemoveQDQInstanceNorm`` adds
            InstanceNormalization)
    :param fold_activation: with ``remove_qdq_after``: drop a Relu / Clip node
            that follows a quantized single-consumer producer, the producer
            quantizing straight to the node's output range (what ONNX Runtime's
            QDQ quantizer does for asymmetric activations). ``None``: only for
            non-symmetric activations, like ``fold_relu``
    :param adjust_activation_ranges: give the input of a single-consumer Relu /
            Clip the calibrated range of its output (ONNX Runtime's
            ``adjust_tensor_ranges``, which Quark inherits)
    :param quantize_prelu_slope: quantize a ``PRelu`` slope like a weight (int8,
            per tensor) even when the PRelu's input is left float (Quark does so
            for symmetric activations)
    :param align_ops: Quark's ``Align*`` options, by op type: after the
            parameters are chosen, ``Concat`` / ``Pad`` / ``Transpose`` /
            ``Reshape`` give their input the output's quantization parameters,
            and ``MaxPool`` / ``AveragePool`` / ``GlobalAveragePool`` /
            ``Slice`` give their output(s) the input's (up to five rounds, in
            Quark's order, so chains settle)
    :param unshared_ops: ops that would reuse their input's parameters (the
            data-movement ops) but calibrate their output on its own instead --
            Quark's behaviour for ``Slice`` and ``Split``
    :param quantize_bias: False leaves Conv / ConvTranspose / Gemm biases float
            (Quark's ``QuantizeBias=False``)
    :param weight_symmetric: False quantizes the Conv / ConvTranspose / Gemm /
            MatMul weights asymmetrically (scale over the observed range,
            non-zero zero point; Quark's ``WeightSymmetric=False``).
            ``weight_dtype="uint8"`` is asymmetric unsigned like Quark's
            ``U8U8_AAWA`` weights, or the centred unsigned grid when symmetric
    :param shared_ops: further op types whose output reuses the input's
            quantization parameters (on top of the data-movement ops), e.g.
            ``AveragePool`` under ONNX Runtime's plain QDQ quantizer
    :param float_clamp_input: leave the output of a quantized node float when
            its only consumer is a Relu / LeakyRelu / PRelu / Clip(0, 6 or 1)
            that is *not* itself quantized (outside ``op_types``) -- Quark's
            "remove Q/DQ between Gemm and Relu" in its NPU transformer
            scheme. (``fold_relu`` handles the quantized-Relu case.)
    :param contrib_ops: op types whose ``com.microsoft`` version is quantized
            like the ``ai.onnx`` one (Quark's quantizers go by op type, not by
            domain: the contrib ``Gelu`` its fusion writes is quantized). Other
            ``com.microsoft`` nodes are left alone, as is any node of another domain.
    :param keep_constants: leave the ``Constant`` nodes of the graph as they are
            instead of folding them into initializers first (what Quark does when
            neither its ``OptimizeModel`` nor its ``SimplifyModel`` pass runs): a
            ``Constant`` output is then a float activation like any other tensor
            -- a Conv weight or a Mul operand gets a calibrated ``Q -> DQ`` pair
            around it, the bias of a Conv / Gemm (not an initializer) stays as it is.
            An iterable of tensor names keeps just the ``Constant`` nodes producing
            them (the ones Quark's own conversions add after its graph optimizers
            have run, e.g. the ``Slice`` parameters of a converted ``Split``)
    :returns: the quantized ModelProto
    """
    if weight_dtype not in ("int8", "int16", "uint8"):
        raise ValueError(f"unsupported weight_dtype: {weight_dtype!r}")
    if activation_dtype not in _DTYPES:
        raise ValueError(f"unsupported activation_dtype: {activation_dtype!r}")
    if reduce_range and power_of_two:
        raise NotImplementedError("reduce_range with power-of-two weights")
    if pof2_mode not in ("ceil", "minmse"):
        raise ValueError(f"pof2_mode must be 'ceil' or 'minmse', got {pof2_mode!r}")
    if symmetric_activations is None:
        symmetric_activations = _DTYPES[activation_dtype][2] < 0
    if (
        method == "minmse_pof2"
        and not symmetric_activations
        and not asymmetric_minmse_pof2
    ):
        raise ValueError("method 'minmse_pof2' needs symmetric activations")
    if isinstance(model, str):
        model = onnx.load(model)
    options = _pass_options(
        activation_dtype=activation_dtype,
        per_channel=per_channel,
        op_types=op_types,
        exclude_op_types=exclude_op_types,
        exclude_nodes=exclude_nodes,
        skip_nodes=skip_nodes,
        fold_relu=fold_relu,
        tensor_dtypes=tensor_dtypes,
        symmetric_activations=symmetric_activations,
        power_of_two=power_of_two,
        weight_dtype=weight_dtype,
        convert_inputs=convert_inputs,
        pof2_mode=pof2_mode,
        int8_bias=int8_bias,
        int8_constants=int8_constants,
        reduce_range=reduce_range,
        softmax_unit_range=softmax_unit_range,
        align_eltwise_dtype=align_eltwise_dtype,
        ort_gemm_beta=ort_gemm_beta,
        prelu_slope_per_row=prelu_slope_per_row,
        excluded_nodes_stay_float=excluded_nodes_stay_float,
        adjust_bias_scale=adjust_bias_scale,
        tensor_symmetric=tensor_symmetric,
        remove_qdq_after=remove_qdq_after,
        remove_qdq_producers=remove_qdq_producers,
        fold_activation=fold_activation,
        adjust_activation_ranges=adjust_activation_ranges,
        quantize_prelu_slope=quantize_prelu_slope,
        align_ops=align_ops,
        unshared_ops=unshared_ops,
        quantize_bias=quantize_bias,
        weight_symmetric=weight_symmetric,
        shared_ops=shared_ops,
        float_clamp_input=float_clamp_input,
        contrib_ops=contrib_ops,
        keep_constants=keep_constants,
        fake_weight_dtype=fake_weight_dtype,
        fake_weight_attributes=fake_weight_attributes,
        fake_int32_bias=fake_int32_bias,
        quark_fp16=quark_fp16,
    )
    # What to calibrate, and the model as quantize_full_qdq calibrates it
    # (Constant nodes folded, shapes inferred).
    listed = run_pass("list_full_qdq_activations", model, **options)
    ranges = dict(ranges or {})
    missing = [a for a in listed.info["names"] if a not in ranges]
    if missing:
        if calibration_data is None:
            raise ValueError(
                f"no calibration data and no ranges for {len(missing)} tensors, e.g. {missing[:3]}"
            )
        # calibrate() reports every quantizable activation, not just the missing ones: the
        # caller's precomputed ranges must win over it
        calibrated = calibrate(
            listed.model,
            calibration_data,
            providers=providers,
            method=method,
            extra_tensor_names=missing,
            activation_type=activation_dtype,
            tensor_dtypes=tensor_dtypes,
            **(calibrate_options or {}),  # type: ignore[arg-type]
        )
        ranges = {**calibrated, **ranges}
    result = run_pass("quantize_full_qdq", model, ranges=ranges, **options)
    for message in result.info.get("warnings", []):
        warnings.warn(message, UserWarning, stacklevel=2)
    assert result.model is not None
    return result.model


def _toposort(g: onnx.GraphProto) -> None:
    avail = {i.name for i in g.input} | {i.name for i in g.initializer} | {""}
    pending = list(g.node)
    order = []
    while pending:
        rest = []
        for n in pending:
            if all(x in avail for x in n.input):
                order.append(n)
                avail.update(n.output)
            else:
                rest.append(n)
        if len(rest) == len(pending):
            raise ValueError(
                f"graph has a cycle or dangling input at {rest[0].name}: {list(rest[0].input)}"
            )
        pending = rest
    del g.node[:]
    g.node.extend(order)


def quantized_io(
    model: onnx.ModelProto,
    inputs: Optional[Iterable[str]] = None,
    outputs: Optional[Iterable[str]] = None,
    nhwc_inputs: Iterable[str] = (),
) -> Tuple[onnx.ModelProto, Dict[str, Dict[str, Union[float, str]]]]:
    """
    Make a :func:`quantize_full_qdq` model take/return quantized tensors.

    A float graph input ``x`` whose only consumer is its ``QuantizeLinear``
    becomes the integer tensor ``x`` itself (the host quantizes it:
    ``round(x / scale) + zero_point``); a graph output ``y`` produced by a
    ``DequantizeLinear`` becomes the integer tensor before it (the host
    dequantizes, or feeds it to the next quantized model as-is). Both are
    lossless: the graph quantized/dequantized there anyway. ``nhwc_inputs``
    additionally take the input channels-last (``[N, H, W, C]``), transposed
    in the graph before the DequantizeLinear.

    :param inputs: input names to convert (default: every quantized input)
    :param outputs: output names to convert (default: every quantized output)
    :returns: ``(model, {tensor: {"scale": s, "zero_point": zp, "dtype": ...}})``
            (``"layout": "nhwc"`` added for ``nhwc_inputs``)
    """
    result = run_pass(
        "quantized_io",
        model,
        inputs=None if inputs is None else list(inputs),
        outputs=None if outputs is None else list(outputs),
        nhwc_inputs=list(nhwc_inputs),
    )
    info: Dict[str, Dict[str, Union[float, str]]] = {}
    tensors = result.info["tensors"]
    for name in result.info["order"]:
        entry = tensors[name]
        info[name] = {
            "scale": float(entry["scale"]),
            "zero_point": int(entry["zero_point"]),
            "dtype": str(entry["dtype"]),
        }
        if "layout" in entry:
            info[name]["layout"] = entry["layout"]
    assert result.model is not None
    return result.model, info


def sampling_coordinate_tensors(
    model: onnx.ModelProto, stop_op_types: Iterable[str] = ("Gemm", "MatMul", "Conv")
) -> List[str]:
    """
    The tensors that compute ``GridSample``'s sampling grid: a backward slice
    from every GridSample's grid input through elementwise/data-movement ops,
    stopping at (and including) the outputs of ``stop_op_types`` (the offset
    projection) and graph inputs (host-computed reference points).

    Sampling coordinates need far more resolution than 8 bits over their
    range (a uint8 step of a [-1, 1] grid is ~0.4% of the feature map, i.e.
    most of a pixel on a 25-wide map), so these are the natural
    ``tensor_dtypes={t: "uint16" ...}`` of :func:`quantize_full_qdq` in a
    deformable-attention model.
    """
    return list(
        run_pass(
            "sampling_coordinate_tensors", model, stop_op_types=list(stop_op_types)
        ).info["names"]
    )

