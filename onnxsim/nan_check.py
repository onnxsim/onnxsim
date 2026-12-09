"""Static NaN and Inf hazard detection on top of interval propagation.

``interval.propagate`` bounds every tensor over the input boxes. A node is a *hazard*
when the operand intervals admit an input for which its IEEE operation yields NaN
(``kind="nan"``) or an infinity (``kind="inf"``), or when a float output may overflow
the range of its dtype. The analysis over-approximates: with no hazard, no NaN or Inf is
reachable inside the boxes; a reported hazard may be unreachable when the intervals are
loose. Inputs without a range are unbounded, so without ``input_ranges`` (or
``onnxsim.range.*`` annotations) nearly every arithmetic node is reported.

Ops fall in three groups. Ops with an exact rule (``_RULES``) are checked for their
specific domains and accumulation overflow. Ops in ``_INF_NAN`` are checked
conservatively: any infinite operand is a NaN hazard. Ops in ``_INF_SAFE`` never create
NaN from an infinite operand. Anything else is ``unmodelled``: its operands are checked
for infinities, but its own NaN behaviour is assumed.

The hazard rules run in C++ (the ``check_nan`` pass of :func:`onnxsim.run_pass`,
``onnxsim/ported_analysis_checks.cpp``); this module propagates the intervals with
:mod:`onnxsim.interval` and hands them to the pass as a second model (see
:func:`_pack_intervals`).
"""

import dataclasses
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from onnxsim import interval as _interval
from onnxsim.passes import run_pass


@dataclasses.dataclass(frozen=True)
class Hazard:
    tensor: str  # first output of the node that may produce the value
    op_type: str
    kind: str  # "nan" or "inf"
    count: int  # elements that may be affected
    detail: str


@dataclasses.dataclass
class NanReport:
    hazards: List[Hazard]
    unmodelled: List[str]  # op types whose NaN behaviour is assumed, not checked
    unanalysed: List[str]  # output tensors of nodes whose operands have no interval

    @property
    def nan_free(self) -> bool:
        """No NaN is reachable through the checked ops, and every node was analysed."""
        return not self.unanalysed and not self._any("nan")

    @property
    def finite(self) -> bool:
        """No NaN or Inf is reachable through the checked ops, and every node was analysed."""
        return self.nan_free and not self._any("inf")

    @property
    def complete(self) -> bool:
        """Every op has a rule (no assumed NaN behaviour) and every node was analysed."""
        return not self.unmodelled and not self.unanalysed

    def _any(self, kind: str) -> bool:
        return any(h.kind == kind for h in self.hazards)


# Initializer dtypes the C++ side decodes itself (``"points"`` below).
_DECODABLE = frozenset(
    {
        TensorProto.FLOAT, TensorProto.DOUBLE, TensorProto.FLOAT16, TensorProto.BFLOAT16,
        TensorProto.INT8, TensorProto.UINT8, TensorProto.INT16, TensorProto.UINT16,
        TensorProto.INT32, TensorProto.UINT32, TensorProto.INT64, TensorProto.UINT64,
        TensorProto.BOOL,
    }
)  # fmt: skip


def _pack_intervals(
    res: _interval.IntervalResult, model: onnx.ModelProto
) -> onnx.ModelProto:
    """``res`` as the "intervals" model the ``check_nan``/``certify_no_overflow`` passes take.

    Element-wise bounds become DOUBLE initializers ``lo:<name>``/``hi:<name>``, the hull
    of a ranged tensor ``ranged:<name>``. A tensor whose bounds are exactly the value of
    the model's initializer of that name is only listed in ``points``, so weights are
    not shipped a second time.
    """
    inits = {t.name: t for t in model.graph.initializer}
    tensors = []
    points = []
    for name, (lo, hi) in res.intervals.items():
        lo = np.asarray(lo, np.float64)
        hi = np.asarray(hi, np.float64)
        if lo.shape != hi.shape:
            lo, hi = np.broadcast_arrays(lo, hi)
        init = inits.get(name)
        if init is not None and init.data_type in _DECODABLE and not init.external_data:
            value = numpy_helper.to_array(init).astype(np.float64)
            if (
                value.shape == lo.shape
                and np.array_equal(lo, value)
                and np.array_equal(hi, value)
            ):
                points.append(name)
                continue
        tensors.append(numpy_helper.from_array(np.ascontiguousarray(lo), "lo:" + name))
        tensors.append(numpy_helper.from_array(np.ascontiguousarray(hi), "hi:" + name))
    for name, r in res.ranged.items():
        tensors.append(
            numpy_helper.from_array(
                np.asarray([float(r.hull[0]), float(r.hull[1])], np.float64),
                "ranged:" + name,
            )
        )
    if points:
        tensors.append(
            helper.make_tensor("points", TensorProto.STRING, [len(points)], points)
        )
    return helper.make_model(
        helper.make_graph([], "intervals", [], [], initializer=tensors)
    )


def check_nan(
    model: onnx.ModelProto,
    input_ranges: Optional[Dict[str, Tuple]] = None,
) -> NanReport:
    """Report the NaN and Inf hazards of ``model`` over the boxes in ``input_ranges``.

    :param input_ranges: ``{input: (lo, hi)}``, merged over the model's ``onnxsim.range.*``
        annotations. An input with neither is unbounded.
    """
    res = _interval.propagate(model, input_ranges)
    info = run_pass("check_nan", model, _pack_intervals(res, model)).info
    return NanReport(
        [
            Hazard(h["tensor"], h["op_type"], h["kind"], int(h["count"]), h["detail"])
            for h in info["hazards"]
        ],
        list(info["unmodelled"]),
        list(info["unanalysed"]),
    )
