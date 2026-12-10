"""Graph builders for the Quark presets that combine two number formats
(``MX9_INT8`` and the ``BF16_MIXED_*`` presets), on top of
:mod:`onnxsim.quark_fakequant_graph`.

Everything here was derived by running AMD Quark on probe graphs and is
re-checked against the installed ``amd-quark`` by ``tests/test_quark_parity.py``
(the "preset combinations" section).

``MX9_INT8``
    Activations get the same ``BFPQuantizeDequantize`` (``to_bfp_prime``, 16
    bits) nodes as the plain ``MX9`` preset; every constant that preset would
    quantize (weights *and* biases) is instead stored as an ``int8`` initializer
    with a symmetric per-tensor scale ``max|w| / 127`` and read through a
    ``com.microsoft`` ``DequantizeLinear`` -- the offline-quantized form Quark's
    int8 path emits.

``BF16_MIXED_BFP16`` / ``BF16_MIXED_MXINT8``
    A bfloat16 model (weights, activations; biases are *not* quantized) in which
    every ``Conv`` / ``ConvTranspose`` / ``Gemm`` / ``MatMul`` is promoted to a
    block format (Quark runs its AutoMixprecision with the threshold disabled,
    so every candidate is promoted -- there is no sensitivity ranking to
    reproduce). Promoting a node replaces the bfloat16 quantizers on its
    activation inputs and weight with block-format nodes (default block axis 1,
    no axis refinement); its outputs stay bfloat16. Wherever a promoted node
    meets a bfloat16 quantizer on the other side of a tensor ("precision
    boundary") an extra node of the promoted format is inserted -- Quark's
    ``DualQuantNodes``. See :func:`apply_mixed_block_format` for the exact rule.

The graph builders run in C++ (``onnxsim/ported_quark_graphs.cpp``: the
``apply_fake_quant_int_constants``, ``apply_mixed_block_format``,
``requantize_biases_int8``, ``dedicate_qdq_pairs``, ``dedicate_dq_nodes`` and
``quark_with_node_names`` passes, reachable from every binding).
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Set

import onnx

from onnxsim.passes import run_model_pass

MS_DOMAIN = "com.microsoft"
PROMOTABLE_OPS = ("Conv", "ConvTranspose", "Gemm", "MatMul")


# -- MX9_INT8 --------------------------------------------------------------------


def apply_block_activations_int8_constants(
    model: onnx.ModelProto,
    act_dtype: str,
    exclude: Sequence[str] = (),
    marking: Optional[Mapping[str, object]] = None,
) -> onnx.ModelProto:
    """``act_dtype`` (a block format) fake-quantization on the activations,
    int8 symmetric per-tensor constants (see the module docstring); ``marking``
    as for :func:`apply_fake_quant_format`."""
    return apply_fake_quant_int_constants(
        model, act_dtype, "int8", exclude, marking=marking
    )


_INT_WEIGHT_OPS = ("Conv", "ConvTranspose", "Gemm")


def apply_fake_quant_int_constants(
    model: onnx.ModelProto,
    act_dtype: str,
    const_dtype: str = "int8",
    exclude: Sequence[str] = (),
    attr_overrides: Optional[Dict[str, Dict[str, object]]] = None,
    weight_symmetric: Optional[bool] = None,
    int32_bias: bool = True,
    quantize_bias: bool = True,
    marking: Optional[Mapping[str, object]] = None,
) -> onnx.ModelProto:
    """Fake-quantization in ``act_dtype`` (a block format or ``float16`` /
    ``bfloat16``) on the activations, ``int8`` / ``uint8`` per-tensor constants
    read through a ``com.microsoft`` ``DequantizeLinear`` (the offline-quantized
    form Quark's integer weight path emits).

    The weights take ``compute_scale_zp`` over their own range (symmetric by
    default for int8, asymmetric for uint8). A bias is stored int32 with scale
    ``weight scale * 1.0`` -- the half-precision activations' scale is 1.0 --
    when ``int32_bias`` and the activations are ``float16`` / ``bfloat16``;
    behind block-format activations (which have no scale) it is quantized like a
    weight, from its own range. ``quantize_bias=False`` leaves biases float.
    """
    from onnxsim.quark_fakequant_graph import _jsonable_attrs

    if const_dtype not in ("int8", "uint8"):
        raise ValueError("const_dtype must be int8 or uint8")
    options: Dict[str, Any] = dict(
        act_dtype=act_dtype,
        const_dtype=const_dtype,
        exclude=[str(x) for x in exclude],
        attr_overrides=None
        if attr_overrides is None
        else json.dumps(_jsonable_attrs(attr_overrides)),
        weight_symmetric=None if weight_symmetric is None else bool(weight_symmetric),
        int32_bias=bool(int32_bias),
        quantize_bias=bool(quantize_bias),
        marking=marking is not None,
    )
    if marking is not None:
        op_types = marking.get("op_types")
        options["marking_op_types"] = (
            None if op_types is None else [str(x) for x in op_types]  # type: ignore
        )
        if "force_no_input_check" in marking:
            options["force_no_input_check"] = bool(marking["force_no_input_check"])
    return run_model_pass("apply_fake_quant_int_constants", model, **options)[0]


# -- BF16_MIXED_* -----------------------------------------------------------------


def _with_node_names(model: onnx.ModelProto) -> onnx.ModelProto:
    """``model`` with every unnamed node named ``<op_type>_<index>`` (made unique
    with ``_``); ``model`` itself when every node has a name."""
    if all(n.name for n in model.graph.node):
        return model
    return run_model_pass("quark_with_node_names", model)[0]


def apply_mixed_block_format(
    model: onnx.ModelProto,
    block_dtype: str,
    exclude: Sequence[str] = (),
    target_ops: Sequence[str] = PROMOTABLE_OPS,
    include_layers: Sequence[str] = (),
    exclude_layers: Sequence[str] = (),
    dual_nodes: bool = True,
    marking: Optional[Mapping[str, object]] = None,
    remove_after: Optional[Iterable[str]] = None,
) -> onnx.ModelProto:
    """Quark's ``BF16_MIXED_<block_dtype>``: a bfloat16 fake-quantized model
    (biases left alone) whose ``Conv`` / ``ConvTranspose`` / ``Gemm`` /
    ``MatMul`` nodes are promoted to ``block_dtype`` (``"bfp16"`` or
    ``"mxint8"``), with dual nodes at the precision boundaries.

    Promotion: for each target node, the quantizer feeding input 0 and input 1
    (weight or second activation) is replaced by a block-format node (default
    block axis, attributes of the format); the bias and the outputs are left.
    Boundaries: for every other node, each tensor edge whose quantizer differs
    from the node's *template* gets a copy of the template inserted --
    the template of a promoted node is its first edge that carries a promoted
    tensor, the template of any other node is its first edge that does not.
    So a promoted node's output into a bfloat16 quantizer gets a block node in
    front of it, and a bfloat16 node reading a promoted tensor gets a
    bfloat16 pair behind the block node. ``dual_nodes=False`` (Quark's
    ``DualQuantNodes=False``, and the model its sensitivity analysis scores)
    skips the boundaries and only swaps the promoted nodes' own slots.
    ``marking`` and ``remove_after`` select the baseline tensors with the same
    rules as :func:`apply_fake_quant_format`; with ``marking`` the promoted graph
    is cleaned and sorted like Quark's, including unused quantization parameters.
    """
    options: Dict[str, Any] = dict(
        block_dtype=block_dtype,
        exclude=[str(x) for x in exclude],
        target_ops=[str(x) for x in target_ops],
        include_layers=[str(x) for x in include_layers],
        exclude_layers=[str(x) for x in exclude_layers],
        dual_nodes=bool(dual_nodes),
        marking=marking is not None,
        remove_after=None if remove_after is None else [str(x) for x in remove_after],
    )
    if marking is not None:
        op_types = marking.get("op_types")
        options["marking_op_types"] = (
            None if op_types is None else [str(x) for x in op_types]  # type: ignore
        )
        options["force_no_input_check"] = bool(
            marking.get("force_no_input_check", True)
        )
    return run_model_pass("apply_mixed_block_format", model, **options)[0]


# -- Int32Bias=False (S16S16_MIXED_S8S8, VINT8) -------------------------------------


def requantize_biases_int8(
    model: onnx.ModelProto,
    float_model: onnx.ModelProto,
    target_ops: Sequence[str] = PROMOTABLE_OPS,
    include_layers: Sequence[str] = (),
    exclude_layers: Sequence[str] = (),
    power_of_two: bool = False,
    dtype: str = "int8",
    per_channel: bool = False,
    symmetric: bool = True,
) -> onnx.ModelProto:
    """Replace the int32 bias (``input_scale * weight_scale``) of every
    promoted node by Quark's ``Int32Bias=False`` form: the bias quantized like
    a weight of ``dtype`` (``"int8"`` or ``"int16"``), symmetric per tensor,
    scale ``max|b| / qmax`` (rounded up to a power of two with
    ``power_of_two``, as Quark's ``VINT8``), zero point 0. The codes come from
    the float model's bias (the int32 form is too coarse to recover them
    from). ``per_channel``: one scale per element (``axis=0``); a not
    ``symmetric`` bias takes the asymmetric grid over its range."""
    if dtype not in ("int8", "int16"):
        raise KeyError(dtype)
    return run_model_pass(
        "requantize_biases_int8",
        model,
        float_model,
        target_ops=[str(x) for x in target_ops],
        include_layers=[str(x) for x in include_layers],
        exclude_layers=[str(x) for x in exclude_layers],
        power_of_two=bool(power_of_two),
        dtype=dtype,
        per_channel=bool(per_channel),
        symmetric=bool(symmetric),
    )[0]


# -- VINT8 ---------------------------------------------------------------------------


def dedicate_qdq_pairs(
    model: onnx.ModelProto,
    receivers: Optional[Set[str]] = None,
    receiver_order: Optional[Sequence[str]] = None,
) -> onnx.ModelProto:
    """Quark's ``DedicatedQDQPair``: an activation ``Q -> DQ`` pair read by
    several nodes is replaced by one pair (same scale and zero point) per
    consumer, so each consumer owns the quantizer in front of it. The DQ of a
    graph output stays as it is.

    Quark counts the *quantized* nodes that read the tensor (``receivers``: their
    names, default every named node; a node reading the tensor twice counts
    twice, and takes the first pair -- the other is left unused): with more than
    one, only those get a pair and any other reader sees the float tensor; with
    one or none the single pair stays in front of every reader. ``receiver_order``
    preserves the marking order of the float graph before Q/DQ insertion changes
    its topological order."""
    return run_model_pass(
        "dedicate_qdq_pairs",
        model,
        receivers=None if receivers is None else sorted(str(x) for x in receivers),
        receiver_order=None
        if receiver_order is None
        else [str(x) for x in receiver_order],
    )[0]


def dedicate_dq_nodes(model: onnx.ModelProto) -> onnx.ModelProto:
    """Quark's ``DedicateDQNode`` post-processing: a DequantizeLinear read by
    several nodes (a graph output counts as a reader) is copied so that each
    reader has its own (``<name>_1``, ``<name>_2``, ... -- the first reader
    keeps the original); the Q of a constant (a shared weight) is copied too.
    Only block / half-type pairs matter here, but any Q/DQ pair is handled."""
    return run_model_pass("dedicate_dq_nodes", model)[0]


__all__ = [
    "PROMOTABLE_OPS",
    "dedicate_dq_nodes",
    "dedicate_qdq_pairs",
    "requantize_biases_int8",
    "apply_block_activations_int8_constants",
    "apply_mixed_block_format",
]
