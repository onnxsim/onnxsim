"""Post-quantization graph utilities modelled on the scripts in
``quark.onnx.tools``. Independent implementations: Quark's source was read for
the names and intent only, and ``tests/test_quark_parity.py`` re-checks them
against the installed ``amd-quark`` in CI.

Correspondence with Quark (verified on the parity models):

- :func:`remove_qdq` ~ Quark's ``convert_quant_to_float`` (strip every Q/DQ and
  fold quantized weights back to float; identical outputs). Quark's own
  ``remove_qdq()`` is a different, narrower transform pipeline -- on the models
  probed it returned the model unchanged -- so it is *not* what this does;
  :func:`convert_quant_to_float` is the same function under the matching name.
- :func:`convert_s8s8_to_u8s8` is a superset of Quark's, which only converts
  activation zero points equal to 0 (to uint8 128); this handles any int8 zero
  point (``zp + 128``) and gives the same result for zero.
- :func:`convert_opset_version`, :func:`convert_shared_initializer_to_unique`,
  :func:`convert_dynamic_to_fixed`, :func:`replace_inf_weights`,
  :func:`convert_fp32_to_fp16` / ``bf16`` and :func:`convert_fp16_to_fp32` /
  ``bf16_to_fp32`` follow the Quark tool of the same name.

The remaining tools of ``quark.onnx.tools`` (and the graph helpers of
``quark.onnx.utils.model_utils``) live in :mod:`onnxsim.quark_tools_extra` and
are re-exported here; that module's docstrings note each deliberate difference:

- ``convert_a8w8_npu_to_a8w8_cpu``, ``convert_bias_int32_to_int16`` (returns
  ``(model, changed)`` like Quark), ``convert_custom_ops``,
  ``convert_customqdq_to_qdq``, ``convert_nchw_to_nhwc``, ``convert_qdq_to_qop``,
  ``convert_resize_fs_to_pof2s``, ``convert_u16s8_to_s16s8``,
  ``convert_u16u8_to_u8u8``, ``convert_fp16_to_bf16`` (Quark's ``bf16`` format),
  ``fix_shapes`` (+ ``fix_input_and_output_shapes``), ``insert_clip_bfloat16_qdq``,
  ``remove_bf16_cast``, ``remove_qdq_between_ops``, ``remove_qdq_mul_add``,
  ``replace_bfloat16_qdq_cast``, ``convert_onnx_to_onnxtxt`` /
  ``convert_onnxtxt_to_onnx`` (model <-> text; Quark's are CLI-only) and
  ``a16w8_a8w8_nodes`` (Quark's ``print_a16w8_a8w8_nodes`` takes a path).
- From ``model_utils``: ``copy_shared_nodes``, ``check_shared_initializers``,
  ``clean_initializer_in_input``, ``save_onnx_model_with_external_data``.
- Not implemented: ``convert_lstm_to_customlstm`` (needs Quark's ``ExtendedLSTM``
  custom op), ``convert_fp16_to_bfp16`` / ``convert_fp32_to_bfp16`` and
  ``random_quantize`` (thin drivers around Quark's whole quantizer; onnxsim's
  BFP16 / MX fake-quantizers are in ``quark_compat``), ``evaluate`` and
  ``save_tensor_hist`` / ``save_weights_hist`` (image metrics / matplotlib
  reports, not graph edits).

Every function takes and returns an ``onnx.ModelProto`` (the input is not
modified) and only rewrites the **top-level graph** -- nodes inside
control-flow subgraphs are left alone.

The functions defined here are implemented in C++ (``onnxsim/ported_quark_tools.cpp``)
and registered in the pass registry under the same names (``remove_qdq``,
``convert_s8s8_to_u8s8``, ...), so the C, Rust and WebAssembly bindings reach
the same code through ``run_pass``. The exception is :func:`convert_opset_version`,
which keeps calling the installed ``onnx.version_converter`` (as Quark does); its
registry pass uses onnxsim's vendored ONNX converter, whose output can differ.
"""

from __future__ import annotations

from typing import Dict, Sequence

import onnx
import onnx.version_converter

from onnxsim.passes import run_model_pass


def remove_qdq(model: onnx.ModelProto, fold_weights: bool = True) -> onnx.ModelProto:
    """Strip quantization from a QDQ model, returning a float32 graph.

    - ``QuantizeLinear -> DequantizeLinear`` pairs are removed and their
      consumers wired to the pair's float input (a pair whose DQ output is a
      graph output keeps that name through an ``Identity``).
    - With ``fold_weights``, a ``DequantizeLinear`` over constant
      initializers is evaluated and replaced by a float32 initializer of the
      same name as its output; the now-unused quantized tensor, scale and
      zero-point initializers are dropped.

    A Q whose output feeds anything other than ``DequantizeLinear``, and
    blocked (``block_size``) dequantization, are left untouched.
    """
    return run_model_pass("remove_qdq", model, fold_weights=bool(fold_weights))[0]


def convert_quant_to_float(
    model: onnx.ModelProto, fold_weights: bool = True
) -> onnx.ModelProto:
    """Quark's name for :func:`remove_qdq`: strip the quantization from a QDQ
    model, returning the float32 graph."""
    return run_model_pass(
        "convert_quant_to_float", model, fold_weights=bool(fold_weights)
    )[0]


def convert_shared_initializer_to_unique(model: onnx.ModelProto) -> onnx.ModelProto:
    """Give each node its own copy of an initializer that several nodes use
    (the first consumer keeps the original name; the others get
    ``<name>_copy<k>``)."""
    return run_model_pass("convert_shared_initializer_to_unique", model)[0]


def convert_dynamic_to_fixed(
    model: onnx.ModelProto, input_shapes: Dict[str, Sequence[int]]
) -> onnx.ModelProto:
    """Fix graph input shapes (``{name: [dims]}``), drop stale intermediate
    and output shape info, and re-run shape inference so static shapes
    propagate."""
    # The registry pass takes "name:d0,d1,..." entries (split at the last ':').
    specs = [
        f"{name}:{','.join(str(int(v)) for v in dims)}"
        for name, dims in input_shapes.items()
    ]
    return run_model_pass("convert_dynamic_to_fixed", model, input_shapes=specs)[0]


def replace_inf_weights(
    model: onnx.ModelProto, max_value: float = 3.0e38
) -> onnx.ModelProto:
    """Clamp +-inf in float initializers to +-``max_value`` (NaN is kept)."""
    return run_model_pass("replace_inf_weights", model, max_value=float(max_value))[0]


def convert_s8s8_to_u8s8(model: onnx.ModelProto) -> onnx.ModelProto:
    """Re-express int8 *activation* Q/DQ pairs as uint8 (weights stay int8).

    Exact: ``(q - zp) * scale`` is unchanged by ``q' = q + 128``,
    ``zp' = zp + 128``, and the int8 / uint8 clamp ranges map onto each
    other. A ``QuantizeLinear`` is converted when its input is not an
    initializer and its zero point is an int8 initializer; the
    ``DequantizeLinear`` nodes consuming it follow (so Q and DQ agree). A
    zero-point initializer also used by a node that is *not* converted is
    copied rather than changed. Q nodes with no zero point, or a non-constant
    one, are left untouched.
    """
    return run_model_pass("convert_s8s8_to_u8s8", model)[0]


def convert_fp16_to_fp32(model: onnx.ModelProto) -> onnx.ModelProto:
    """float16 -> float32: initializers, ``Constant`` values, graph and
    intermediate types and ``Cast`` targets; casts that become float32 ->
    float32 are removed (so ``quantize_fp16(..., keep_io_types=True)``
    round-trips to the original structure)."""
    return run_model_pass("convert_fp16_to_fp32", model)[0]


def convert_bf16_to_fp32(model: onnx.ModelProto) -> onnx.ModelProto:
    """bfloat16 -> float32; see :func:`convert_fp16_to_fp32`."""
    return run_model_pass("convert_bf16_to_fp32", model)[0]


def convert_fp32_to_fp16(
    model: onnx.ModelProto, keep_io_types: bool = True
) -> onnx.ModelProto:
    """float32 -> float16 (onnxsim's own :func:`onnxsim.quantize_fp16`)."""
    return run_model_pass(
        "convert_fp32_to_fp16", model, keep_io_types=bool(keep_io_types)
    )[0]


def convert_fp32_to_bf16(
    model: onnx.ModelProto, keep_io_types: bool = True
) -> onnx.ModelProto:
    """float32 -> bfloat16 (onnxsim's own :func:`onnxsim.quantize_bf16`)."""
    return run_model_pass(
        "convert_fp32_to_bf16", model, keep_io_types=bool(keep_io_types)
    )[0]


def convert_opset_version(model: onnx.ModelProto, target: int) -> onnx.ModelProto:
    """Convert the default-domain opset with ``onnx.version_converter``;
    ``ValueError`` if the converter cannot do it.

    Deliberately uses the *installed* ``onnx`` package's converter -- the one
    Quark itself calls -- rather than the ``convert_opset_version`` registry
    pass, which runs onnxsim's vendored (possibly newer) ONNX converter: the
    two can differ (e.g. the vendored one spells out Upsample's
    ``coordinate_transformation_mode`` / ``nearest_mode`` on the Resize it
    emits), and this function's contract is parity with Quark."""
    out = onnx.ModelProto()
    out.CopyFrom(model)
    try:
        return onnx.version_converter.convert_version(out, target)
    except Exception as e:  # the converter raises assorted types
        raise ValueError(f"cannot convert to opset {target}: {e}") from e


def remove_initializer_from_input(model: onnx.ModelProto) -> onnx.ModelProto:
    """Drop graph inputs that merely mirror an initializer (old exporters
    list every weight as an input). Same behavior as onnxsim's internal pass:
    a model with IR version < 4 is bumped to IR 4 (unless its opset is too
    old for that to be safe, in which case it is returned unchanged)."""
    return run_model_pass("remove_initializer_from_input", model)[0]


from onnxsim.quark_tools_extra import (  # noqa: E402
    CUSTOM_OP_NAME_MAPPING,
    a16w8_a8w8_nodes,
    check_shared_initializers,
    clean_initializer_in_input,
    convert_a8w8_npu_to_a8w8_cpu,
    convert_bias_int32_to_int16,
    convert_custom_ops,
    convert_customqdq_to_qdq,
    convert_fp16_to_bf16,
    convert_nchw_to_nhwc,
    convert_onnx_to_onnxtxt,
    convert_onnxtxt_to_onnx,
    convert_qdq_to_qop,
    convert_resize_fs_to_pof2s,
    convert_u16s8_to_s16s8,
    convert_u16u8_to_u8u8,
    copy_shared_nodes,
    fix_input_and_output_shapes,
    fix_shapes,
    insert_clip_bfloat16_qdq,
    parse_input_and_output_shapes,
    remove_bf16_cast,
    remove_qdq_between_ops,
    remove_qdq_mul_add,
    replace_bfloat16_qdq_cast,
    save_onnx_model_with_external_data,
)

__all__ = [
    "convert_bf16_to_fp32",
    "convert_dynamic_to_fixed",
    "convert_fp16_to_fp32",
    "convert_fp32_to_bf16",
    "convert_fp32_to_fp16",
    "convert_opset_version",
    "convert_quant_to_float",
    "convert_s8s8_to_u8s8",
    "convert_shared_initializer_to_unique",
    "remove_initializer_from_input",
    "remove_qdq",
    "replace_inf_weights",
    "CUSTOM_OP_NAME_MAPPING",
    "a16w8_a8w8_nodes",
    "check_shared_initializers",
    "clean_initializer_in_input",
    "convert_a8w8_npu_to_a8w8_cpu",
    "convert_bias_int32_to_int16",
    "convert_custom_ops",
    "convert_customqdq_to_qdq",
    "convert_fp16_to_bf16",
    "convert_nchw_to_nhwc",
    "convert_onnx_to_onnxtxt",
    "convert_onnxtxt_to_onnx",
    "convert_qdq_to_qop",
    "convert_resize_fs_to_pof2s",
    "convert_u16s8_to_s16s8",
    "convert_u16u8_to_u8u8",
    "copy_shared_nodes",
    "fix_input_and_output_shapes",
    "fix_shapes",
    "insert_clip_bfloat16_qdq",
    "parse_input_and_output_shapes",
    "remove_bf16_cast",
    "remove_qdq_between_ops",
    "remove_qdq_mul_add",
    "replace_bfloat16_qdq_cast",
    "save_onnx_model_with_external_data",
]
