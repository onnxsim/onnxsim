"""Overflow and wraparound certificates for integer and fixed-point graphs.

A zero-knowledge circuit, or an integer-only accelerator, computes in a fixed ring: a signed
``b``-bit word, or a prime field ``F_p`` whose elements are read back as integers in
``[-(p-1)/2, (p-1)/2]``. A value outside that window wraps around, and the circuit then computes
a different function from the model. :func:`certify_no_overflow` uses the interval analysis of
:mod:`onnxsim.interval` to decide whether any value the graph can reach, for inputs in the declared
box, stays inside the window.

Per node it checks:

* every tensor of integer type (every tensor, for a field), against the window. An integer tensor
  whose dtype range already lies inside the window is certified from its dtype alone;
* the accumulator of each MatMul/Gemm/Conv and of ``MatMulInteger``, ``ConvInteger``,
  ``QLinearMatMul`` and ``QLinearConv``. Its bound is the worst partial sum,
  ``sum_k |w_k| * max|x - zx|`` over the reduction plus the bias, so intermediate overflow is
  covered and not only the final value. A non-constant weight uses ``K * max|x| * max|w|``;
* the input of every ``Cast`` to an integer type, against that type's full range.

Soundness: a tensor or accumulator whose bound cannot be computed (unbounded interval, dynamic
reduction depth, non-constant or per-channel zero point) is listed as ``unanalysed``, and a graph
with any such entry never ``fits``. A graph input of integer type defaults to its dtype range;
other inputs need a range from ``input_ranges`` or an ``onnxsim.range.*`` annotation.

Bounds are computed in float64, so they are exact for integer-valued operands below 2**53. For
non-integer operands they carry float64 rounding error.

The checks run in C++ (the ``certify_no_overflow`` pass of :func:`onnxsim.run_pass`,
``onnxsim/ported_analysis_checks.cpp``); this module propagates the intervals with
:mod:`onnxsim.interval` and hands them to the pass.
"""

import dataclasses
from typing import Any, Dict, List, Optional, Tuple

import onnx

from onnxsim import interval as _interval
from onnxsim import ranges as _ranges
from onnxsim.nan_check import _pack_intervals
from onnxsim.passes import run_pass

_NATIVE = {
    **_interval._INT_RANGE,
    onnx.TensorProto.INT64: (-(2**63), 2**63 - 1),
    onnx.TensorProto.UINT64: (0, 2**64 - 1),
}
_DEFAULT_INPUT = {**_NATIVE, onnx.TensorProto.BOOL: (0, 1)}


@dataclasses.dataclass(frozen=True)
class Window:
    name: str
    lo: int
    hi: int


@dataclasses.dataclass(frozen=True)
class OverflowFinding:
    node: str
    tensor: str
    kind: str  # "tensor", "accumulator" or "cast"
    lo: int  # integer lower bound on the checked values
    hi: int  # integer upper bound on the checked values
    required_bits: int  # smallest signed width holding [lo, hi]
    fits: bool


@dataclasses.dataclass
class OverflowReport:
    window: str
    findings: List[OverflowFinding]
    unanalysed: List[str]  # "<node>: <reason>"

    @property
    def violations(self) -> List[OverflowFinding]:
        return [f for f in self.findings if not f.fits]

    @property
    def fits(self) -> bool:
        return not self.violations and not self.unanalysed


def _window(bits: Optional[int], field_modulus: Optional[int]) -> Window:
    if (bits is None) == (field_modulus is None):
        raise ValueError("pass exactly one of bits or field_modulus")
    if bits is not None:
        if not 2 <= bits <= 64:
            raise ValueError(f"bits must be in [2, 64], got {bits}")
        return Window(f"int{bits}", -(2 ** (bits - 1)), 2 ** (bits - 1) - 1)
    p = int(field_modulus or 0)
    if p < 3 or p % 2 == 0:
        raise ValueError(f"field modulus must be odd and at least 3, got {p}")
    half = (p - 1) // 2
    return Window(f"F_{p}", -half, half)


def _feeds(model: onnx.ModelProto, input_ranges: Optional[Dict]) -> Dict:
    feeds = dict(input_ranges or {})
    annotated = _ranges.get_ranges(model)
    consts = {t.name for t in model.graph.initializer}
    elem = _interval._elem_types(model)
    for vi in model.graph.input:
        n = vi.name
        if n in feeds or n in annotated or n in consts:
            continue
        if elem.get(n) in _DEFAULT_INPUT:
            feeds[n] = _DEFAULT_INPUT[elem[n]]
    return feeds


def certify_no_overflow(
    model: onnx.ModelProto,
    input_ranges: Optional[Dict[str, Tuple]] = None,
    *,
    bits: Optional[int] = None,
    field_modulus: Optional[int] = None,
) -> OverflowReport:
    """Check that no reachable value of ``model`` leaves a signed ``bits``-bit word, or a field.

    :param input_ranges: ``{input: (lo, hi)}``, merged over the model's ``onnxsim.range.*``
        annotations. Integer graph inputs without a range use their dtype range.
    :param bits: check against the signed ``bits``-bit window ``[-2**(bits-1), 2**(bits-1)-1]``.
    :param field_modulus: check against the window ``[-(p-1)/2, (p-1)/2]`` of an odd prime ``p``.
        Every tensor is checked, since a field circuit computes on integers only.

    Exactly one of ``bits`` and ``field_modulus`` must be given. ``report.fits`` is true only when
    every checked value is bounded and inside the window.
    """
    window = _window(bits, field_modulus)
    result = _interval.propagate(model, _feeds(model, input_ranges))
    options: Dict[str, Any] = (
        {"bits": int(bits)}
        if bits is not None
        else {"field_modulus": str(int(field_modulus or 0))}
    )
    info = run_pass(
        "certify_no_overflow", model, _pack_intervals(result, model), **options
    ).info
    return OverflowReport(
        window.name,
        [
            OverflowFinding(
                f["node"],
                f["tensor"],
                f["kind"],
                int(f["lo"]),
                int(f["hi"]),
                int(f["required_bits"]),
                bool(f["fits"]),
            )
            for f in info["findings"]
        ],
        list(info["unanalysed"]),
    )
