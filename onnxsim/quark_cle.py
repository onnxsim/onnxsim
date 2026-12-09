"""Cross-layer equalization for fully-connected chains (``Gemm`` / constant-weight
``MatMul``), the part of Quark's ``CLEConfig`` that onnxsim's Conv-only
:func:`onnxsim.onnx_simplifier.cross_layer_equalize` does not cover.

For ``L1 -> [Relu | LeakyRelu | PRelu] -> L2`` where the intermediate tensor
has no other consumer, every shared channel ``c`` is rescaled by
``S[c] = sqrt(r1[c] / r2[c])`` (``r1`` / ``r2``: the channel's weight range in
``L1`` -- bias included -- / ``L2``): ``L1``'s output channel ``c`` (weight column and bias) is
divided by ``S[c]`` and ``L2``'s input channel ``c`` (weight row) multiplied by
it. The activations are positive-homogeneous, so the composed function is
unchanged, and both layers end up with the same per-channel range. One sweep
over the pairs is Quark's default; a layer shared by two pairs of a chain is
only fully balanced after repeated sweeps (``steps=-1``).

Implemented in C++ (``EqualizeLinearLayers`` in ``onnxsim/ported_passes.cpp``)
and registered as the ``equalize_linear_layers`` pass, so the C, Rust and
WebAssembly bindings reach the same code through ``run_pass``. Independent
implementation; the scale rule was checked against Quark's output
(``tests/test_quark_parity.py::test_cle_matches_quarks_equalization``).
"""

from __future__ import annotations

import onnx

from onnxsim.passes import run_model_pass

__all__ = ["equalize_linear_layers"]


def equalize_linear_layers(
    model: onnx.ModelProto,
    steps: int = 1,
    tolerance: float = 1e-7,
    weight_threshold: float = 0.5,
) -> onnx.ModelProto:
    """Return ``model`` with its Gemm/MatMul chains equalized (see the module
    docstring). Constant float32 weights only; other patterns are left alone.
    The bias takes part in the head layer's range, shrunk by the same
    magnitude-dependent factor (2 / 5 / 10 / 20) Quark uses, so the scales
    agree with Quark's. The input is never mutated; a copy is returned.

    :param steps: sweeps over all pairs; 1 is Quark's default (``CLESteps``),
            a negative value repeats until the scales settle (at most 20)
    :param tolerance: convergence threshold on ``max |S - 1|`` when
            ``steps`` is negative
    :param weight_threshold: channels whose two ranges sum to less than this
            are left alone (Quark's ``CLEWeightThreshold``, default 0.5)"""
    return run_model_pass(
        "equalize_linear_layers",
        model,
        steps=int(steps),
        tolerance=float(tolerance),
        weight_threshold=float(weight_threshold),
    )[0]
