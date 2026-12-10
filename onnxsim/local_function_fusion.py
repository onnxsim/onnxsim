# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Outline a residual Add feeding a LayerNormalization into a model-local function.

``Add(x, skip) -> LayerNormalization`` is a memory-bound pair: the sum is
written by the Add and read again by the norm. Packaging the pair as a model-
local function ``FunctionProto`` makes the fused unit explicit: the call is one
node, so the per-kernel traffic model (``kernel_traffic_breakdown`` with
``decompose_functions=False``) charges only its boundary tensors, and the sum
drops out of the total.

The gate is the traffic model itself: each pair is outlined on its own, the
model's total before and after is compared, and only pairs whose measured
saving reaches the threshold are kept together.

The saving is only real if the runtime runs the call as one kernel. Runtimes
that inline model-local functions back to primitive ops (ORT does) keep the
sum in memory again, so ``decompose_functions=True`` costs the same as the
original graph. By default a pair is only outlined when a fused kernel can take
it (the conditions of ``fuse_skip_layer_norm``, see
:func:`outline_residual_add_norm`); the kernel itself is still the runtime's
responsibility.

The rewrite and its traffic gate are the ``outline_residual_add_norm`` C++ pass
of the pass registry (``onnxsim/ported_fusion.cpp``).
"""

from dataclasses import dataclass
from typing import Tuple

import onnx

from onnxsim.model_info import Macs, _poly_to_metric
from onnxsim.passes import run_model_pass

__all__ = ["LOCAL_DOMAIN", "OutlineResult", "outline_residual_add_norm"]

LOCAL_DOMAIN = "onnxsim.local"


@dataclass(frozen=True)
class OutlineResult:
    """``model``: the outlined copy. ``saved_bytes``: the traffic model's measured
    saving for each outlined pair, in graph order."""

    model: onnx.ModelProto
    saved_bytes: Tuple[Macs, ...]

    @property
    def count(self) -> int:
        return len(self.saved_bytes)


def outline_residual_add_norm(
    model: onnx.ModelProto,
    min_bytes_saved: int = 0,
    require_fused_target: bool = True,
) -> OutlineResult:
    """Outline each eligible ``Add -> LayerNormalization`` pair whose measured
    saving under the per-kernel traffic model is at least ``min_bytes_saved``.

    Each pair is measured on its own: the model's total traffic with and
    without that pair outlined (``decompose_functions=False``). Pairs are
    disjoint, so the accepted pairs are then outlined together.

    A pair is eligible when the Add has two non-empty inputs and its only use
    is the norm, which is not a graph output, and neither node has a subgraph.
    Each outlined pair becomes a call to a new function
    ``ResidualAddNorm_<k>(x, skip, scale[, bias])`` in :data:`LOCAL_DOMAIN`
    whose body is the Add followed by the LayerNormalization (attributes
    copied).

    With ``require_fused_target`` (the default), a pair is only considered if
    a fused kernel can take it -- what ``fuse_skip_layer_norm`` requires:
    opset >= 17, a rank-3 float sum with identical static shapes for both Add
    operands, a last-axis norm whose extra outputs are unused, and 1-D scale
    and bias. Pass ``False`` to outline every structural match and rely on the
    measured saving alone.

    Runs the ``outline_residual_add_norm`` C++ pass (``onnxsim.run_pass``).
    """
    try:
        out, info = run_model_pass(
            "outline_residual_add_norm",
            model,
            min_bytes_saved=int(min_bytes_saved),
            require_fused_target=bool(require_fused_target),
        )
    except ValueError as e:
        # a symbolic saving that cannot be compared with the threshold (sympy's error)
        if str(e).startswith("cannot determine truth value of Relational"):
            raise TypeError(str(e)) from None
        raise
    return OutlineResult(out, tuple(_poly_to_metric(p) for p in info["saved_bytes"]))
