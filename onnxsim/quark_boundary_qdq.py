"""Quantizer pairs at precision boundaries -- a port of the post-processing AMD
Quark's AutoMixprecision applies with ``dual_quant_nodes=True``
(``insert_quant_nodes_at_boundaries``). Independent implementation: Quark's
source was read for the contract.

Quark's mixing leaves a node that is promoted to another precision reading
tensors that another precision produced (and the other way round): each
quantizer chain is edited in place, so the node consumes one precision and
produces the other. With ``dual_quant_nodes`` it then walks the *final* model
once (the candidates are scored without these nodes) and, for every node,

1. collects its *stages*: for every activation input, the Q/DQ pair (or the
   ``BFPQuantizeDequantize`` / ``MXQuantizeDequantize`` node) that produces it
   (constants and graph inputs without a quantizer are skipped), and for every
   output, the Q/DQ pair or block node that consumes it;
2. picks a *template* stage -- for a promoted node (or when no node is
   promoted) the first stage whose tensor is a promoted one, for an unpromoted
   node the first stage whose tensor is not; a node with no such stage borrows
   one from a neighbour that shares the tensor;
3. inserts, in front of every stage that differs from the template (different
   quantizer op, domain, zero point type or block attributes), a copy of the
   template's quantizer: a Q/DQ pair gets a scale and zero point recomputed
   from the tensor's calibrated range at the template's type (``int8`` /
   ``int16`` / half types symmetric, the unsigned ones asymmetric,
   ``compute_scale_zp`` / ``compute_scale_zp_fp``), a block node is copied
   as is.

So a tensor crossing a boundary is quantized twice, to the neighbour's
precision first and then to its own.

The graph surgery runs in C++ (``onnxsim/ported_quark_qdq.cpp``, registry pass
``insert_boundary_quant_nodes``), so it is reachable from every binding; the
``ranges`` callable is evaluated here for every node input / output and handed over
as a range map.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional

import numpy as np
import onnx

from onnxsim.passes import run_model_pass

_F32_MAX = float(np.finfo(np.float32).max)


def _range_payload(
    model: onnx.ModelProto, ranges: Callable[[str], Any]
) -> Dict[str, Any]:
    """The ``ranges`` callable as the pass's options: ``{tensor: [lo, hi]}`` for
    every node input / output it knows (the only names the pass asks about), the
    values as numpy's ``compute_scale_zp`` sees them -- float32, or float16 when
    the low end is a float16 array (``f16_ranges``). JSON has no infinities: an
    infinite end is sent as float32's largest value, which the float32 clamp (and
    a float16 cast) map exactly where an infinity goes; a NaN end is listed in
    ``nan_ranges`` (the pass raises on it as numpy does)."""
    payload: Dict[str, List[float]] = {}
    f16: List[str] = []
    nan: List[str] = []
    names = dict.fromkeys(
        x for n in model.graph.node for x in list(n.input) + list(n.output) if x
    )
    for name in names:
        r = ranges(name)
        if r is None:
            continue
        lo, hi = np.asarray(r[0]), np.asarray(r[1])
        if lo.dtype == np.float16:
            lo, hi = lo.astype(np.float16), hi.astype(np.float16)
            f16.append(name)
        else:
            lo, hi = lo.astype(np.float32), hi.astype(np.float32)
        vals = []
        for v in (lo, hi):
            x = float(v.reshape(-1)[0])
            if np.isnan(x):
                if name not in nan:
                    nan.append(name)
                x = 0.0
            elif np.isinf(x):
                x = _F32_MAX if x > 0 else -_F32_MAX
            vals.append(x)
        payload[name] = vals
    return {"ranges": payload, "f16_ranges": f16, "nan_ranges": nan}


def insert_boundary_quant_nodes(
    model: onnx.ModelProto,
    ranges: Optional[Callable[[str], Any]],
    promoted_tensors: Iterable[str] = (),
    promoted_nodes: Iterable[str] = (),
    override_tensors: Iterable[str] = (),
    mixed_nodes: Iterable[str] = (),
) -> onnx.ModelProto:
    """``model`` with quantizer pairs inserted at its precision boundaries.

    :param ranges: ``f(float tensor name) -> (lo, hi)`` or ``None``: the
            calibrated range a boundary pair's scale / zero point come from (a
            tensor without one keeps the template's scale and zero point)
    :param promoted_tensors: float tensors the mixing step promoted (Quark's
            ``promoted_tensors``: they count as tensors with overrides)
    :param promoted_nodes: the promoted nodes' names
    :param override_tensors: tensors with quantization overrides of their own
            (Quark's ``TensorQuantOverrides``) besides the promoted ones
    :param mixed_nodes: nodes with a precision of their own (Quark's
            ``NodesWithMixedPrecision`` option), besides the promoted ones
    """
    options: Dict[str, Any] = (
        _range_payload(model, ranges) if ranges is not None else {"ranges": None}
    )
    return run_model_pass(
        "insert_boundary_quant_nodes",
        model,
        promoted_tensors=[str(t) for t in promoted_tensors],
        promoted_nodes=[str(n) for n in promoted_nodes],
        override_tensors=[str(t) for t in override_tensors],
        mixed_nodes=[str(n) for n in mixed_nodes],
        **options,
    )[0]


__all__ = ["insert_boundary_quant_nodes"]
