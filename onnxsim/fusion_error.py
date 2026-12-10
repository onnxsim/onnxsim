"""Certified error bound for a graph rewrite that is exact in real arithmetic.

BatchNormalization folding (``fuse_bn_into_conv``) and constant folding change the float
execution but not the real function. For two graphs ``original`` and ``fused`` with the same
inputs and outputs, :func:`fusion_error_bound` returns, per output, a bound on
``|run(original) - run(fused)|`` over every input in the box, in three parts:

* ``roundoff_original`` / ``roundoff_fused``: :func:`onnxsim.fp_error.roundoff_bound` for each
  graph. The fused graph's folded constants are read as the stored values (exact in the
  real semantics), so the rounding that created them is not counted here.
* ``real_difference``: :func:`onnxsim.zonotope.bound_difference` on the two real semantics.
  The folded constants are real numbers equal to the stored values, so this term carries the
  rounding of the fold (``w * gamma / sqrt(var + eps)`` stored in fp32) and propagates it through
  every later layer.

The absolute bound is their sum (:func:`onnxsim.fp_error.tolerance_for`). ``ulps`` expresses it
in units of the precision's unit roundoff ``u`` times the output's magnitude bound
(``absolute / (u * max|output|)``, not the exact ULP of the output).

Assumptions, all inherited from :mod:`onnxsim.fp_error`:

* round-to-nearest arithmetic in ``precision``, with the stated elementary-function error model;
* no overflow or underflow beyond the modelled subnormal term;
* the input box ``input_ranges`` (merged with ``onnxsim.ranges`` annotations) is the whole input
  domain; without a box every magnitude is unbounded and every bound is ``inf``;
* the two graphs have identical input and output names and shapes.

The bound is sound, not tight: intervals and zonotopes widen with depth.

The analysis is the ``fusion_error_bound`` C++ pass of the pass registry
(``onnxsim/ported_fusion.cpp``), composed of the ``fp_error``, ``zonotope`` and
``interval`` ports.
"""

from typing import Dict, Optional, Tuple

import onnx

from . import fp_error as _fp_error
from .passes import run_pass


def fusion_error_bound(
    original: onnx.ModelProto,
    fused: onnx.ModelProto,
    input_ranges: Optional[Dict[str, Tuple]] = None,
    precision: str = "fp32",
) -> dict:
    """Certified per-output bound on ``|run(original) - run(fused)|`` for inputs in the box.

    Returns ``{"outputs": {name: {...}}, "worst_absolute": float, "worst_ulps": float,
    "notes": [...]}``. Each output entry has ``absolute``, ``ulps``, ``real_difference``,
    ``roundoff_original`` and ``roundoff_fused``. ``inf`` means the analysis could not bound it.

    Runs the ``fusion_error_bound`` C++ pass (``onnxsim.run_pass``); ``input_ranges``
    travel to it as ``onnxsim.range.*`` annotations on both models.
    """
    res = run_pass(
        "fusion_error_bound",
        _fp_error._with_ranges(original, input_ranges),
        _fp_error._with_ranges(fused, input_ranges),
        precision=precision,
    )
    info = res.info  # non-finite numbers arrive as "inf" / "nan", which float() reads
    outputs: Dict[str, dict] = {}
    for name in info["output_order"]:
        entry = info["outputs"][name]
        outputs[name] = {
            key: float(entry[key])
            for key in (
                "absolute",
                "ulps",
                "real_difference",
                "roundoff_original",
                "roundoff_fused",
            )
        }
    return {
        "outputs": outputs,
        "worst_absolute": float(info["worst_absolute"]),
        "worst_ulps": float(info["worst_ulps"]),
        "notes": list(info["notes"]),
    }
