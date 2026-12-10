"""Rotated Fourier Surrogate (RFS): a quantization-aware replacement for the
straight-through estimator's identity derivative.

From "Quantization Everywhere with Rotated Fourier Surrogate"
(arXiv:2612.00568). The straight-through estimator (STE) treats
``d round(x) / dx`` as 1 everywhere, which ignores the staircase it is
standing in for. RFS keeps the hard ``round`` in the forward pass and replaces
only that derivative:

* Rotate the ``(x, x_q = round(x))`` plane by 45 degrees. The staircase becomes
  a continuous triangle wave of period ``sqrt(2)``.
* Expand the triangle wave as a Fourier series, keep the first ``M + 1`` terms,
  and replace its exact amplitude ``2*sqrt(2)/pi**2`` with a damped ``A``.
* Rotate back and differentiate implicitly. With the first-order (``M = 0``)
  truncation the paper uses by default, this gives

      g_RFS(x, x_q; A) = (1 - c cos(pi (x + x_q))) / (1 + c cos(pi (x + x_q))),
      c = sqrt(2) * pi * A

  (Equation 7), and the backward pass becomes ``dL/dx = dL/dx_q * g_RFS``.
  ``A = 0`` gives ``g_RFS == 1``, which is the STE exactly.

``g_RFS`` is smallest (``(1 - c)/(1 + c)``) where ``x`` sits on a grid point,
where ``round`` is flat, and is 1 halfway between two grid points, where
``round`` jumps. The ratio of those two extremes is the condition number
``kappa = (1 + c) / (1 - c)``, which is how the paper picks ``A``.
:func:`amplitude_for_condition_number` gives the conversion. The paper's
default ``kappa = 10`` corresponds to :data:`DEFAULT_AMPLITUDE` (about 0.184).
``A`` must stay below ``1 / (sqrt(2) pi)`` (about 0.2251, ``kappa -> inf``):
past that point the numerator changes sign and the surrogate stops being a
descent direction. See :data:`MAX_AMPLITUDE`.

Paper Section 3.5 treats weights and activations differently:

* **Weights** are each their own variable, so each element's gradient is
  scaled by its own ``g_RFS``.
* **Activations** are not trained themselves. Their gradient flows into a
  shared step size (and zero-point) summed over every element of the batch,
  where a few outliers with large ``g_RFS`` could dominate the sum. The
  paper therefore normalizes by the batch mean, held as a stop-gradient:
  ``g_act = g_RFS / mean(g_RFS)`` (Equation 10). This keeps the average
  gradient scale at the STE's own while keeping the per-element differences.

This module holds the numpy reference (:func:`rfs_gradient`, used by the
tests and handy for checking a training loop elsewhere) and the ONNX emitter
(:func:`emit_rfs_gradient`) that :mod:`onnxsim.qat`'s step graph uses. The
emitter's node construction lives in C++ (``onnxsim/ported_graph_misc.cpp``,
the ``rfs_gradient`` pass, which appends to a
:class:`onnxsim.qat_graph.GraphBuilder` through the builder-fragment protocol
of ``onnxsim/ported_graph_grad.h``); the numpy reference deliberately stays
here, as an independent check on it.

**Implementation note: no ``Cos`` node.** Step graphs only emit
:data:`onnxsim.qat_graph.EP_FRIENDLY_OPS`, and ``Cos`` is not in that set.
It does not need to be. ``x_q`` is an integer, so
``cos(pi (x + x_q)) = cos(pi (x - x_q) + 2 pi x_q) = cos(pi d)`` with
``d = x - x_q``. ``d`` is the rounding residual and lies in ``[-1/2, 1/2]``,
so ``cos(pi d)`` only ever has to be evaluated on ``[-pi/2, pi/2]``. On that
interval the Taylor series truncated after its ``u**12`` term is within about
``6e-9`` of the true cosine, below float32's own resolution near 1. It is
evaluated by Horner's rule in ``u**2``, using only ``Mul`` and ``Add``.
:func:`emit_rfs_gradient` clips ``d`` into ``[-1/2, 1/2]`` first, so that a
saturated (clipped) element, whose ``x_q`` is the clipping bound rather than
``round(x)``, cannot push the polynomial into overflow. Such an element is
masked out of the gradient by its caller anyway, and ``0 * inf`` would still
be ``NaN``.

**Scope.** Only the first-order (``M = 0``) surrogate on a uniform integer
grid is implemented, because that is what every quantizer in
:mod:`onnxsim.qat` is. The paper's floating-point variant uses the same
formula after normalizing ``x`` locally by each pair of adjacent codebook
levels. That would be a change to how ``x`` is formed, not to anything in
this module.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from onnxsim import qat_graph

#: ``1 / (sqrt(2) * pi)``: the open upper bound on the amplitude. At this
#: amplitude the surrogate's minimum reaches zero (``kappa`` is infinite).
#: Above it, the minimum goes negative and the gradient flips sign on the
#: plateaus of ``round``.
MAX_AMPLITUDE = 1.0 / (math.sqrt(2.0) * math.pi)


def amplitude_for_condition_number(kappa: float) -> float:
    """The first-order RFS amplitude whose surrogate gradient has condition
    number ``kappa`` (the ratio of its largest to smallest value).

    From the paper's Section 3.2, ``A = (kappa - 1) / ((kappa + 1) sqrt(2) pi B_0)``
    with ``B_0 = 1`` at ``M = 0``. ``kappa = 1`` gives ``A = 0`` (the STE),
    ``kappa = 10`` gives about 0.184 (the paper's default), and
    ``kappa = 100`` gives about 0.2206.
    """
    if not kappa >= 1.0:
        raise ValueError(f"kappa must be >= 1, got {kappa!r}")
    if math.isinf(kappa):
        raise ValueError(
            "kappa must be finite: kappa = inf is A = MAX_AMPLITUDE, excluded"
        )
    return MAX_AMPLITUDE * (kappa - 1.0) / (kappa + 1.0)


#: The paper's default amplitude, ``kappa = 10``, about 0.184.
DEFAULT_AMPLITUDE = amplitude_for_condition_number(10.0)


def check_amplitude(amplitude: float) -> float:
    """``amplitude`` as a float, after checking that it lies in
    ``[0, MAX_AMPLITUDE)``. Raises :class:`ValueError` otherwise."""
    a = float(amplitude)
    if not (0.0 <= a < MAX_AMPLITUDE):
        raise ValueError(
            f"rfs_amplitude must be in [0, {MAX_AMPLITUDE:.4f}) "
            f"(0 is the plain straight-through estimator; the paper's default "
            f"is {DEFAULT_AMPLITUDE:.4f}), got {amplitude!r}"
        )
    return a


def rfs_gradient(x: np.ndarray, x_q: np.ndarray, amplitude: float) -> np.ndarray:
    """Equation 7 of the paper: the first-order RFS surrogate for
    ``d x_q / d x`` where ``x_q = round(x)`` on an integer grid.

    The numpy reference: it uses the real cosine of ``pi (x + x_q)``, with no
    identity or residual tricks, so it is an independent check on
    :func:`emit_rfs_gradient`.
    """
    c = math.sqrt(2.0) * math.pi * check_amplitude(amplitude)
    cos = np.cos(
        np.pi * (np.asarray(x, dtype=np.float64) + np.asarray(x_q, dtype=np.float64))
    )
    return (1.0 - c * cos) / (1.0 + c * cos)


def normalized_rfs_gradient(
    x: np.ndarray, x_q: np.ndarray, amplitude: float
) -> np.ndarray:
    """Equation 10 of the paper: :func:`rfs_gradient` divided by its mean
    over all elements. This is the activation variant."""
    g = rfs_gradient(x, x_q, amplitude)
    return g / g.mean()


def _emit(
    b: "qat_graph.GraphBuilder", x: str, x_q: str, amplitude: float, normalized: bool
) -> str:
    # Imported lazily: qat_graph is only needed when a graph is being built.
    from onnxsim import qat_graph

    info = qat_graph._run_builder_pass(
        "rfs_gradient",
        b,
        x=x,
        x_q=x_q,
        amplitude=check_amplitude(amplitude),
        normalized=normalized,
    )
    return str(info["output"])


def emit_rfs_gradient(
    b: "qat_graph.GraphBuilder", x: str, x_q: str, amplitude: float
) -> str:
    """Emit nodes computing :func:`rfs_gradient` of ``x`` against its
    integer code ``x_q``, and return the tensor holding it.

    Uses only ``Sub``/``Clip``/``Mul``/``Add``/``Div``. See this module's
    docstring for why no ``Cos`` is needed. The result is meant to be used as
    a constant multiplier in a backward pass. It is never itself
    differentiated, so none of these nodes belong in a list handed to
    :func:`onnxsim.graph_grad.build_backward`.
    """
    return _emit(b, x, x_q, amplitude, normalized=False)


def emit_normalized_rfs_gradient(
    b: "qat_graph.GraphBuilder", x: str, x_q: str, amplitude: float
) -> str:
    """:func:`emit_rfs_gradient` divided by its mean over every element
    (Equation 10), for an activation quantizer. ``ReduceMean`` over all axes
    with ``keepdims=1`` broadcasts back against the tensor."""
    return _emit(b, x, x_q, amplitude, normalized=True)
