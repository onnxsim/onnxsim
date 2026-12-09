"""Quark's float16 detection and conversion of quantized FP16 graphs.

:func:`convert_fp16_scale_to_fp32` runs in C++ (``onnxsim/ported_quark_misc.cpp``,
registry pass ``convert_fp16_scale_to_fp32``), so it is reachable from every
binding."""

from __future__ import annotations

from typing import Sequence

import onnx
from onnx import TensorProto

from onnxsim.passes import run_model_pass


def is_fp16_model(model: onnx.ModelProto) -> bool:
    types = [
        v.type.tensor_type.elem_type for v in (*model.graph.input, *model.graph.output)
    ]
    types.extend(t.data_type for t in model.graph.initializer)
    return TensorProto.FLOAT16 in types and TensorProto.FLOAT not in types


def convert_fp16_scale_to_fp32(
    model: onnx.ModelProto, include: Sequence[str] = (), exclude: Sequence[str] = ()
) -> onnx.ModelProto:
    """Convert internal FP16 tensors, retaining the FP16 interface with Casts.

    Quark's legacy UseFP32Scale option converts the whole selected computation,
    including FP16 zero points; BF16 type markers keep their original type.
    """
    return run_model_pass(
        "convert_fp16_scale_to_fp32",
        model,
        include=[str(x) for x in include],
        exclude=[str(x) for x in exclude],
    )[0]
