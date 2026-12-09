"""Full-graph QDQ quantization: every float activation, not just MatMul/Conv inputs.

:func:`onnxsim.quantize_static`'s default scheme puts a QuantizeLinear/
DequantizeLinear pair only on the activation input of each MatMul/Gemm/Conv
(and dequantizes the INT8 weight): enough for a CPU runtime that fuses those
into integer kernels, but an NPU that runs *whole graphs* in integer -- the
Qualcomm HTP through ONNX Runtime's QNN EP, for example -- needs every op
wrapped. Its converter groups each ``DQ -> op -> Q`` "node unit" into one
quantized op, so a float edge anywhere (a SiLU's Sigmoid/Mul, a residual Add,
a Concat, a Resize) either falls back to the CPU or, in a strict all-NPU
session, fails to compile.

:func:`quantize_full_graph` places the pairs the way ONNX Runtime's own QDQ
quantizer does for such targets:

- **Activations** (graph inputs and every float node output): uint8 (or
  uint16, int8, int16) asymmetric, per tensor, from the calibrated ``(min, max)`` widened
  to include 0. Value-preserving ops (Reshape, Transpose, MaxPool, Split,
  Slice, Resize...) reuse their input's scale and zero point instead.
- **Conv/ConvTranspose/Gemm/MatMul weights** (constant input 1): INT8
  symmetric (zero point 0), per output channel by default.
- **Biases** (Conv/Gemm constant input 2): INT32 with scale
  ``activation_scale * weight_scale`` and zero point 0 -- the integer
  accumulator's own scale, so the bias adds in without a requantize.
- **Other float constants in data positions** (an Add's or Mul's constant
  operand, a Concat's constant piece...): quantized like an activation of
  their own range. Non-data inputs (Resize scales, Clip bounds, shape
  tensors) stay float.
- **Excluded nodes** (by name or op type) stay float: they read their inputs
  through the DequantizeLinear their quantized producers already emit, and
  their outputs are quantized only where a quantized node reads them. A tensor mixing two very different
  ranges (e.g. a detector head's final Concat of box pixels and 0..1 class
  scores) is the typical node to exclude.

Implemented in C++ (``QuantizeFullGraph`` / ``ListFullGraphActivations`` /
``BoundedOutputTensors`` in ``onnxsim/ported_qdq_graph.cpp``) and registered as
the ``quantize_full_graph``, ``list_full_graph_activations`` and
``bounded_output_tensors`` passes, so the C, Rust and WebAssembly bindings reach
the same code through ``run_pass``.
"""

from typing import Dict, Iterable, List, Tuple

import numpy as np
import onnx

from onnxsim.passes import run_model_pass, run_pass


def _activation_qparams(
    lo: float, hi: float, qmin: int, qmax: int
) -> Tuple[float, int]:
    """Asymmetric ``(scale, zero_point)`` for the calibrated ``[lo, hi]`` (widened
    to contain 0) on the integer grid ``[qmin, qmax]``. ``qmin=0`` gives the
    unsigned grid, ``qmin=-128`` / ``-32768`` the signed int8 / int16 one."""
    lo, hi = min(float(lo), 0.0), max(float(hi), 0.0)
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi - lo <= 0.0:
        return 1.0, 0
    scale = (hi - lo) / (qmax - qmin)
    zp = int(np.clip(np.round(qmin - lo / scale), qmin, qmax))
    return scale, zp


def bounded_output_tensors(model: onnx.ModelProto) -> List[str]:
    """Outputs of Sigmoid/HardSigmoid/Softmax/Tanh, which calibration
    should never clip: their range is already at most 1 wide (a uint8 step
    of <= 1/255), so a percentile/entropy/mse clip saves almost no
    resolution, while the rare values it cuts off are what a classifier
    head's scores *are* -- YOLO11n's class Sigmoid is ~672k values per image,
    nearly all ~0, and clipping it at its 99.99th percentile pushes every
    score under the 0.25 detection threshold (0 detections)."""
    return list(run_pass("bounded_output_tensors", model).info["names"])


def list_full_graph_activations(
    model: onnx.ModelProto,
    nodes_to_exclude: Iterable[str] = (),
    op_types_to_exclude: Iterable[str] = (),
) -> List[str]:
    """The float activation tensors :func:`quantize_full_graph` will QDQ --
    what to pass :func:`onnxsim.calibrate` as ``tensor_names``."""
    return list(
        run_pass(
            "list_full_graph_activations",
            model,
            nodes_to_exclude=[str(n) for n in nodes_to_exclude],
            op_types_to_exclude=[str(o) for o in op_types_to_exclude],
        ).info["names"]
    )


def quantize_full_graph(
    model: onnx.ModelProto,
    ranges: Dict[str, Tuple[float, float]],
    per_channel: bool = True,
    nodes_to_exclude: Iterable[str] = (),
    op_types_to_exclude: Iterable[str] = (),
    activation_type: str = "uint8",
) -> onnx.ModelProto:
    """
    QDQ every float activation of ``model`` with the calibrated ``ranges``
    (``{tensor: (min, max)}`` covering :func:`list_full_graph_activations`,
    e.g. from :func:`onnxsim.calibrate` with ``tensor_names=`` that list),
    with INT8 weights and INT32 biases -- see the module docstring.

    :param per_channel: per-output-channel weight scales (free on the HTP)
            rather than one per tensor
    :param nodes_to_exclude: node names left in float
    :param op_types_to_exclude: op types left in float
    :param activation_type: ``"uint8"`` (default), ``"int8"``, ``"uint16"`` or
            ``"int16"``. The signed types quantize onto the full signed grid
            ``[-128, 127]`` / ``[-32768, 32767]`` with the zero point fitted
            the same way (asymmetric); ``uint16`` and ``int16`` need opset >= 21
    :returns: the quantized model
    """
    return run_model_pass(
        "quantize_full_graph",
        model,
        ranges={str(k): [float(v[0]), float(v[1])] for k, v in ranges.items()},
        per_channel=bool(per_channel),
        nodes_to_exclude=[str(n) for n in nodes_to_exclude],
        op_types_to_exclude=[str(o) for o in op_types_to_exclude],
        activation_type=str(activation_type),
    )[0]
