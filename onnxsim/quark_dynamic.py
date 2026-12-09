"""Dynamic-activation quantization, the graph Quark's ``UINT8_DYNAMIC_QUANT``
preset produces (ONNX Runtime's ``quantize_dynamic`` pattern): constant weights
become per-tensor integers, activations are quantized at run time.

- ``MatMul(x, W)`` -> ``DynamicQuantizeLinear(x)``, ``MatMulInteger``, ``Cast``,
  ``Mul(x_scale, w_scale)``, ``Mul`` -- the output is the int32 accumulator
  times both scales.
- ``Conv(x, W[, b])`` -> the same with ``ConvInteger``; the bias is added in
  float afterwards (reshaped to ``[1, C, 1, 1...]``). Only ``group == 1``.
- ``Gemm(x, W[, b])`` with ``alpha == beta == 1`` and ``transA == 0`` is first
  split into ``MatMul`` (+ ``Transpose`` of a constant ``W`` folded away) and
  ``Add``, as Quark does.

Weights: ``uint8`` asymmetric (Quark's default, zero point ``round(-min /
scale)``) or ``int8`` symmetric (zero point 0). ``DynamicQuantizeLinear`` is
uint8 asymmetric by definition. Below opset 11 (no ``DynamicQuantizeLinear``) the
scale and zero point are computed with ``ReduceMin`` / ``ReduceMax`` / ``Sub`` /
``Div`` / ``Floor`` / ``Cast`` nodes and a ``QuantizeLinear``, as ONNX Runtime's
quantizer (and Quark) do; ``MatMulInteger`` / ``ConvInteger`` need opset 10.

Independent implementation; the node pattern, naming and weight parameters
were checked against Quark's output (``tests/test_quark_parity.py``). The
transform runs in C++ (``onnxsim/ported_quark_misc.cpp``, registry pass
``quantize_dynamic_integer``), so it is reachable from every binding.
"""

from __future__ import annotations

from typing import Iterable, Optional

import onnx

from onnxsim.passes import run_model_pass


def quantize_dynamic_integer(
    model: onnx.ModelProto,
    weight_dtype: str = "uint8",
    exclude_nodes: Iterable[str] = (),
    op_types: Optional[Iterable[str]] = None,
) -> onnx.ModelProto:
    """Return ``model`` with dynamic-activation integer quantization applied
    (see the module docstring).

    :param weight_dtype: ``"uint8"`` (asymmetric) or ``"int8"`` (symmetric)
    :param exclude_nodes: node names (or first-output names) kept in float
    :param op_types: restrict to these of ``MatMul`` / ``Conv`` / ``Gemm``
    """
    if weight_dtype not in ("uint8", "int8"):
        raise ValueError("weight_dtype must be 'uint8' or 'int8'")
    options = {
        "weight_dtype": weight_dtype,
        "exclude_nodes": [str(x) for x in exclude_nodes],
    }
    if op_types is not None:
        options["op_types"] = [str(x) for x in op_types]
    return run_model_pass("quantize_dynamic_integer", model, **options)[0]


__all__ = ["quantize_dynamic_integer"]
