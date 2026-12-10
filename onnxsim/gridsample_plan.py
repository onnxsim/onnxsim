"""The host-side plan for a ``GridSample``: which cells to tap and how to weight them.

None of the hand-written exporters has a native grid-sample kernel -- Core ML's
MIL has no grid-sample op at all, and TFLite's converter has no ONNX-to-TFLite
translation for one -- so each lowers the op itself as a handful of corner
``gather``/``gather_nd`` taps plus elementwise weighting. That means the
*arithmetic* (mapping normalized grid coordinates to source pixels, choosing the
neighbouring corners, and weighting them) is pure numpy and identical everywhere,
while only the emission differs: one target builds TensorFlow ops, another builds
MIL ops.

This module holds that shared arithmetic. ``grid_sample_plan`` reduces a
``(x_shape, grid_shape, grid, mode, padding_mode, align_corners)`` tuple to the
list of taps, each with its own gather indices, gather weight and validity mask;
every exporter lowers that plan with its own ops. Keeping one copy is what makes
the Core ML and TFLite lowerings equivalent to each other (and to ONNX's
reference implementation, ``onnx/reference/ops/op_grid_sample.py``) instead of
two lookalike reimplementations that can drift apart.

Everything here is computed on the host because the exporters' target ops carry
static shapes: the gather indices and the corner weights are compile-time
constants of the emitted graph, not runtime tensors.

The arithmetic itself lives in C++ (``onnxsim/ported_graph_misc.cpp``,
registered as the ``grid_sample_plan`` pass so every binding reaches it): the
pass plans a model's ``GridSample`` node, and :func:`grid_sample_plan` wraps
its arguments in a one-node model for it. The float32 arithmetic is numpy's,
bit for bit.
"""

from __future__ import annotations

from typing import List, NamedTuple, Sequence

import numpy as np
import onnx
import onnx.helper
import onnx.numpy_helper

from onnxsim.passes import run_pass

__all__ = ["grid_sample_plan", "GridSampleTap"]


class GridSampleTap(NamedTuple):
    """One corner tap of a grid sample.

    Attributes:
        indices: ``(N, flat, 1 + xd)`` int32 gather indices -- the batch index
            stacked in front of one index per spatial axis, i.e. the layout
            ``gather_nd`` consumes on a channel-last view of ``x``.
        gather_weight: ``(N, flat)`` float32 bilinear weight of this corner.
        valid: ``(N, flat)`` bool, False for corners that fall outside ``x``
            under ``padding_mode="zeros"`` (they still contribute a clamped
            gather, which the mask then zeroes out).
    """

    indices: np.ndarray
    gather_weight: np.ndarray
    valid: np.ndarray


def grid_sample_plan(
    x_shape: Sequence[int],
    grid_shape: Sequence[int],
    grid: np.ndarray,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = False,
) -> List[GridSampleTap]:
    """Reduce a ``GridSample`` to its list of corner taps.

    ``x_shape`` is ``(N, C, *spatial)`` and ``grid_shape`` ``(N, *out, d)``;
    ``grid`` is the grid's value (shape ``grid_shape``), needed because the
    sampling coordinates are compile-time constants of the emitted graph.

    Returns 4 taps for 2-D bilinear, 8 for 3-D trilinear, or 1 for ``nearest``
    (whatever the spatial rank), each carrying that corner's gather indices,
    bilinear weight and out-of-range mask.
    """
    x_shape = [int(d) for d in x_shape]
    grid_shape = [int(d) for d in grid_shape]
    grid = np.asarray(grid, dtype=np.float32)
    if grid.size == int(np.prod(grid_shape)):
        grid = grid.reshape(grid_shape)
    else:
        # The pass rejects it: the grid's own shape is not grid_shape.
        grid = grid.reshape(-1)
    # The one-node model the `grid_sample_plan` pass plans.
    graph = onnx.helper.make_graph(
        [
            onnx.helper.make_node(
                "GridSample",
                ["x", "grid"],
                ["y"],
                mode=mode,
                padding_mode=padding_mode,
                align_corners=int(bool(align_corners)),
            )
        ],
        "grid_sample_plan",
        [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, x_shape)],
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, None)],
        [onnx.numpy_helper.from_array(grid, "grid")],
    )
    model = onnx.helper.make_model(
        graph, opset_imports=[onnx.helper.make_opsetid("", 16)]
    )
    result = run_pass("grid_sample_plan", model)
    assert result.model is not None
    tensors = {
        t.name: onnx.numpy_helper.to_array(t) for t in result.model.graph.initializer
    }
    return [
        GridSampleTap(
            tensors[f"tap{i}_indices"],
            tensors[f"tap{i}_gather_weight"],
            tensors[f"tap{i}_valid"],
        )
        for i in range(int(result.info["num_taps"]))
    ]
