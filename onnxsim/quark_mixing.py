"""In-place precision mixing of a quantized model -- a port of the graph surgery
of AMD Quark's ``MixingStrategy`` (``quark.onnx.algorithm.mprecision``).
Independent implementation: Quark's source was read for the contract.

Quark's AutoMixprecision does not re-quantize anything: it edits the *quantized*
baseline model in place, one node at a time, and :class:`QuarkMixer` does the
same on any model whose quantizers have Quark's shape -- ``QuantizeLinear`` /
``DequantizeLinear`` pairs (``ExtendedQuantizeLinear`` /
``ExtendedDequantizeLinear`` for the half types), the ``com.amd.quark``
``BFPQuantizeDequantize`` / ``MXQuantizeDequantize`` nodes, and constants held
as a ``DequantizeLinear`` over their codes (the quantizer folded the ``Q``).
So a mix can go between any two of integer, ``float16`` / ``bfloat16``, BFP and
MX precisions, whichever way the baseline was built.

For a node, Quark handles its slots in this order: activation input 0, the
weight (a constant second input) or second activation, the bias (and then
refreshes the int32 bias scale) or third activation, further activations, the
outputs. A slot's current quantizer and its target decide the edit:

=============== =========================== ================================
current         target                      edit
=============== =========================== ================================
Q/DQ pair       integer / half              new scale and zero point (and, for a
                                            folded constant, new codes); the
                                            op type / domain follow the dtype
Q/DQ pair       BFP / MX                    the pair becomes a ``BFP`` / ``MX``
                                            node (a folded constant is
                                            dequantized to float first)
BFP / MX node   BFP / MX                    a fresh node (``<name>_Mixed``,
                                            default block axis)
BFP / MX node   integer / half              a Q/DQ pair (``<name>_Mixed_Q`` /
                                            ``_DQ``)
=============== =========================== ================================

Scales and zero points of an integer or half target come from the tensor's
calibrated range (activations), the float constant, or the dequantized
constant, with Quark's ``compute_scale_zp`` / ``compute_scale_zp_fp``
(including its power-of-two rounding for ``pof2`` specs). ``shared_param_mode``
is Quark's: scale / zero point initializers shared with nodes outside the
promoted pair are either kept (``"propagate"``: every sharing Q / DQ takes the
new op type / domain, and sees the new values) or copied for the pair
(``"unshare"``).

The graph surgery runs in C++ (the ``quark_mixer`` pass,
``onnxsim/ported_quark_graphs.cpp``, reachable from every binding); the numpy
helpers below (``compute_scale_zp``, ...) stay for the Python callers.
"""

from __future__ import annotations

import json
import warnings
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import onnx
from onnx import TensorProto

from onnxsim.passes import run_model_pass

COP_DOMAIN = "com.amd.quark"
Q_OPS = ("QuantizeLinear", "ExtendedQuantizeLinear")
DQ_OPS = ("DequantizeLinear", "ExtendedDequantizeLinear")
FN_OPS = ("BFPQuantizeDequantize", "MXQuantizeDequantize")

INT_DTYPES = ("int8", "uint8", "int16", "uint16", "int32", "uint32")
HALF_DTYPES = ("float16", "bfloat16")

_TENSOR_TYPE = {
    "int8": TensorProto.INT8,
    "uint8": TensorProto.UINT8,
    "int16": TensorProto.INT16,
    "uint16": TensorProto.UINT16,
    "int32": TensorProto.INT32,
    "uint32": TensorProto.UINT32,
    "float16": TensorProto.FLOAT16,
    "bfloat16": TensorProto.BFLOAT16,
}
_NP = {
    "int8": np.int8,
    "uint8": np.uint8,
    "int16": np.int16,
    "uint16": np.uint16,
    "int32": np.int32,
    "uint32": np.uint32,
}
#: Quark's ``ONNX_INT_TYPE_RANGE`` / ``ONNX_INT_TYPE_SYMMETRIC_RANGE``
_RANGE = {
    "uint8": (0, 255),
    "int8": (-128, 127),
    "uint16": (0, 65535),
    "int16": (-32768, 32767),
    "uint32": (0, 4294967295),
    "int32": (-2147483648, 2147483647),
}
_SYM_RANGE = {
    "int8": (-127, 127),
    "int16": (-32767, 32767),
    "int32": (-2147483647, 2147483647),
}

#: ``(Precision, ...)``: ``(dtype, symmetric)`` or ``(dtype, symmetric, pof2)``
Precision = Tuple[Any, ...]


def kind_of(dtype: str) -> str:
    """``"int"`` / ``"half"`` / ``"block"`` (BFP and MX formats)."""
    if dtype in INT_DTYPES:
        return "int"
    if dtype in HALF_DTYPES:
        return "half"
    from onnxsim.quark_fakequant_graph import node_spec

    node_spec(dtype)  # raises for an unknown dtype
    return "block"


def unpack(prec: Precision) -> Tuple[str, bool, bool]:
    """``(dtype, symmetric, power of two)`` of a precision tuple."""
    dtype = prec[0]
    sym = bool(prec[1]) if len(prec) > 1 and prec[1] is not None else False
    pof2 = bool(prec[2]) if len(prec) > 2 else False
    return dtype, sym, pof2


def _np_half(dtype: str) -> Any:
    return onnx.helper.tensor_dtype_to_np_dtype(_TENSOR_TYPE[dtype])


def _qmin_qmax(dtype: str, symmetric: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Quark's ``get_qmin_qmax_for_qType`` (``reduce_range=False``)."""
    if dtype == "float16":
        return np.array(-65504.0, np.float32), np.array(65504.0, np.float32)
    if dtype == "bfloat16":
        return np.array(-3.38953139e38, np.float32), np.array(3.38953139e38, np.float32)
    table = _SYM_RANGE if symmetric and dtype in _SYM_RANGE else _RANGE
    lo, hi = table[dtype]
    return np.array(lo, _NP[dtype]), np.array(hi, _NP[dtype])


def _scale2pos(scale: float) -> int:
    scale = min(max(scale, float(2**-127)), float(2**127))
    return int(np.rint(-np.log2(scale)))


def _pos2scale(pos: int) -> float:
    return float(np.power(2.0, -pos))


def compute_scale_zp(
    rmin: np.ndarray,
    rmax: np.ndarray,
    dtype: str,
    symmetric: bool,
    pof2: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """``(zero_point, scale)`` of Quark's ``compute_scale_zp`` for an integer
    ``dtype`` over the float range ``[rmin, rmax]`` (``pof2``: Quark's
    ``PowerOfTwoMethod`` rounding of the scale to the nearest power of two)."""
    qmin, qmax = _qmin_qmax(dtype, symmetric)
    rmin = np.minimum(rmin, np.array(0, dtype=rmin.dtype))
    rmax = np.maximum(rmax, np.array(0, dtype=rmax.dtype))
    f32max = np.finfo(np.float32).max
    if rmin == -np.inf or rmin < -f32max / 2:
        rmin = np.full_like(rmin, -f32max / 2)
    if rmax == np.inf or rmax > f32max / 2:
        rmax = np.full_like(rmax, f32max / 2)
    if symmetric:
        absmax = np.maximum(np.abs(rmin), np.abs(rmax))
        rmin = -absmax
        rmax = +absmax
    dr = np.array(rmax - rmin, dtype=np.float64)
    dq = np.array(qmax, dtype=np.float64) - np.array(qmin, dtype=np.float64)
    scale = np.array(dr / dq)
    if np.isnan(scale):
        raise ValueError("NaN detected, please check the correctness of the model")
    if scale < np.finfo(rmax.dtype).tiny:
        scale = np.array(1.0, dtype=rmax.dtype)
        zero_point = np.array(0, dtype=qmin.dtype)
    else:
        zero_point = np.array(np.round(qmin - rmin / scale), dtype=qmin.dtype)
        scale = scale.astype(rmax.dtype)
    if not pof2:
        if symmetric and dtype == "uint8" and zero_point == 127:
            zero_point = np.array(128, dtype=qmin.dtype)
        return zero_point, scale
    pos = _scale2pos(scale.item())
    pof2_scale = np.array(_pos2scale(pos), dtype=scale.dtype)
    new_rmin = np.minimum(
        (qmin.astype(np.float32) - zero_point.astype(np.float32)) * pof2_scale,
        np.array(0, dtype=rmin.dtype),
    )
    new_zp = np.array(np.round(qmin - new_rmin / pof2_scale), dtype=qmin.dtype)
    if symmetric and dtype == "uint8" and new_zp == 127:
        new_zp = np.array(128, dtype=qmin.dtype)
    return new_zp, pof2_scale


def compute_scale_zp_fp(
    rmin: np.ndarray, rmax: np.ndarray, dtype: str, symmetric: bool
) -> Tuple[np.ndarray, np.ndarray]:
    """``(zero_point, scale)`` of Quark's ``compute_scale_zp_fp`` for
    ``float16`` / ``bfloat16``: scale 1.0, the zero point 0 (symmetric) or the
    type's lowest value."""
    qmin, qmax = _qmin_qmax(dtype, symmetric)
    rmin = np.minimum(rmin, np.array(0, dtype=rmin.dtype))
    rmax = np.maximum(rmax, np.array(0, dtype=rmax.dtype))
    f32max = np.finfo(np.float32).max
    if rmin == -np.inf or rmin < -f32max / 2:
        rmin = np.full_like(rmin, -f32max / 2)
    if rmax == np.inf or rmax > f32max / 2:
        rmax = np.full_like(rmax, f32max / 2)
    if symmetric:
        absmax = np.maximum(np.abs(rmin), np.abs(rmax))
        rmin = -absmax
        rmax = +absmax
    scale = np.array(1.0, dtype=np.float32)
    if scale < np.finfo(rmax.dtype).tiny:
        return np.array(0, dtype=scale.dtype), np.array(1.0, dtype=rmax.dtype)
    scale = scale.astype(rmax.dtype)
    if symmetric:
        zero_point = np.array(0, dtype=scale.dtype)
    else:
        zero_point = np.array(np.round(qmin - rmin / scale), dtype=scale.dtype)
    return zero_point, scale


def fake_ranges(model: onnx.ModelProto) -> Dict[str, Tuple[float, float]]:
    """Quark's ``fake_calibration``: the range ``[0, 1]`` for every node input /
    output that is not an initializer -- what its AutoMixprecision is given
    when the baseline uses a float / block format (no calibration is run)."""
    inits = {t.name for t in model.graph.initializer}
    out: Dict[str, Tuple[float, float]] = {}
    for n in model.graph.node:
        for x in list(n.input) + list(n.output):
            if x not in inits and x not in out:
                out[x] = (0.0, 1.0)
    return out


_F32_MAX = float(np.finfo(np.float32).max)


def _range_payload(model: onnx.ModelProto, range_of: Callable[[str], Any]) -> Dict:
    """The ``quark_mixer`` pass's range options: ``range_of`` asked about every
    tensor of ``model`` (the mixer only looks up the model's own tensor names),
    each answer as Quark's mixer reads it -- float16 when the low end is a
    float16 array (``f16_ranges``), float32 otherwise. JSON has no infinities: an
    infinite end is sent as float32's largest value, which the clamps (and a
    float16 cast) map exactly where an infinity goes; a NaN end is listed in
    ``nan_lo_ranges`` / ``nan_hi_ranges``."""
    payload: Dict[str, List[float]] = {}
    f16: List[str] = []
    nan_lo: List[str] = []
    nan_hi: List[str] = []
    names = dict.fromkeys(
        x for n in model.graph.node for x in list(n.input) + list(n.output) if x
    )
    names.update(dict.fromkeys(o.name for o in model.graph.output))
    for name in names:
        r = range_of(name)
        if r is None:
            continue
        lo, hi = np.asarray(r[0]), np.asarray(r[1])
        if lo.dtype == np.float16:
            lo, hi = lo.astype(np.float16), hi.astype(np.float16)
            f16.append(name)
        else:
            lo, hi = lo.astype(np.float32), hi.astype(np.float32)
        vals = []
        for v, nans in ((lo, nan_lo), (hi, nan_hi)):
            x = float(v.reshape(-1)[0])
            if np.isnan(x):
                nans.append(name)
                x = 0.0
            elif np.isinf(x):
                x = _F32_MAX if x > 0 else -_F32_MAX
            vals.append(x)
        payload[name] = vals
    return {
        "ranges": payload,
        "f16_ranges": f16,
        "nan_lo_ranges": nan_lo,
        "nan_hi_ranges": nan_hi,
    }


def _precision_json(prec: Optional[Precision]) -> Optional[List[Any]]:
    if prec is None:
        return None
    dtype, sym, pof2 = unpack(prec)
    return [str(dtype), sym, pof2]


class QuarkMixer:
    """Promotes nodes of a quantized model to a target precision in place.

    :param model: the quantized baseline (copied; not modified)
    :param ranges: ``f(float tensor name) -> (lo, hi) or None``, a mapping, or
            ``None`` -- the calibrated range of an activation
    :param shared_param_mode: ``"propagate"`` or ``"unshare"`` (see the module
            docstring)

    The graph surgery runs in C++ (the ``quark_mixer`` pass,
    ``onnxsim/ported_quark_graphs.cpp``): :meth:`promote_node` records the
    promotions, :meth:`result` (and :attr:`promoted_tensors` /
    :attr:`promoted_nodes`) applies them.
    """

    def __init__(
        self,
        model: onnx.ModelProto,
        ranges: Any = None,
        shared_param_mode: str = "propagate",
    ) -> None:
        if shared_param_mode not in ("propagate", "unshare"):
            raise ValueError("shared_param_mode must be 'propagate' or 'unshare'")
        self.mode = shared_param_mode
        self._model = onnx.ModelProto()
        self._model.CopyFrom(model)
        self._range: Optional[Callable[[str], Any]]
        if ranges is None:
            self._range = None
        elif callable(ranges):
            self._range = ranges
        else:
            table = ranges

            def table_range(name: str) -> Any:
                return table.get(name)

            self._range = table_range
        self._promotions: List[List[Any]] = []
        self._done: Optional[Tuple[int, onnx.ModelProto, Dict[str, Any]]] = None

    def promote_node(self, node_name: str, spec: Any) -> None:
        """Promote one node to ``spec`` (a ``TargetSpec``: ``inputs`` /
        ``outputs`` / ``weight`` / ``bias`` precisions, ``None`` = untouched)."""
        if not (spec.inputs or spec.weight or spec.bias or spec.outputs):
            return
        self._promotions.append(
            [
                str(node_name),
                {
                    "inputs": _precision_json(spec.inputs),
                    "weight": _precision_json(spec.weight),
                    "bias": _precision_json(spec.bias),
                    "outputs": _precision_json(spec.outputs),
                },
            ]
        )

    def _run(self) -> Tuple[onnx.ModelProto, Dict[str, Any]]:
        if self._done is None or self._done[0] != len(self._promotions):
            options: Dict[str, Any] = (
                _range_payload(self._model, self._range)
                if self._range is not None
                else {"ranges": None}
            )
            m, info = run_model_pass(
                "quark_mixer",
                self._model,
                promotions=json.dumps(self._promotions),
                shared_param_mode=self.mode,
                **options,
            )
            for kind, name in info["warnings"]:
                what = " to QDQ nodes" if kind == "fn" else ""
                warnings.warn(
                    f"cannot promote the quant node {name!r}{what}: no "
                    "calibration range or initializer found",
                    UserWarning,
                    stacklevel=3,
                )
            self._done = (len(self._promotions), m, info)
        return self._done[1], self._done[2]

    @property
    def promoted_tensors(self) -> Set[str]:
        """The float tensors whose quantizer a promotion changed."""
        if not self._promotions:
            return set()
        return set(self._run()[1]["promoted_tensors"])

    @property
    def promoted_nodes(self) -> Set[str]:
        """The names of the promoted nodes."""
        if not self._promotions:
            return set()
        return set(self._run()[1]["promoted_nodes"])

    def result(self) -> onnx.ModelProto:
        """The edited model: nodes topologically sorted, unused initializers
        dropped (Quark runs ``clean_initializers`` and ``topological_sort``)."""
        m = onnx.ModelProto()
        m.CopyFrom(self._run()[0])
        return m


__all__ = [
    "QuarkMixer",
    "compute_scale_zp",
    "compute_scale_zp_fp",
    "fake_ranges",
    "kind_of",
]
