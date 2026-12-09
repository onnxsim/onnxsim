# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Export a device partition plan as a model with one ONNX function per region.

:func:`onnxsim.graph_partition.partition_graph` decides which device runs each
node. This module writes that decision out as a model: every *convex*
same-device region becomes one call to a model-local ``FunctionProto`` in the
``onnxsim.partition`` domain, and the function body holds the region's original
nodes. A runtime or a reader then sees one node per device region, with the
region's boundary tensors as the call's inputs and outputs.

Rules:

* Only convex regions are outlined. A non-convex region would turn into a call
  that both feeds and consumes a node outside it, so it stays inline.
* Regions with fewer than ``min_nodes`` nodes stay inline, and so do regions
  containing a subgraph attribute (``If``, ``Loop``, ``Scan``), whose bodies
  reference outer-scope names that a function cannot capture.
* Collapsing regions can create a cycle between two regions that are each
  convex on their own. The lowest-ordered region is kept when this happens;
  the others are dropped until the outer graph is acyclic again.
* Tensor names are unchanged, so graph inputs, outputs and initializers keep
  their names. Each function's formal inputs and outputs use the outer names.

The output model is a plain ONNX model with functions. It is not the
device-specific runtime artifact; it records the partition structure so that
the plan can be inspected, verified (run with the reference evaluator), or
lowered by a backend that supports model-local functions.

The export runs in C++ (``onnxsim/ported_partition.cpp``, registry pass
``export_partitioned_model``), so it is reachable from every binding.
"""

from __future__ import annotations

import dataclasses
import heapq
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import onnx

from onnxsim.graph_partition import CPU
from onnxsim.passes import run_model_pass

__all__ = [
    "EXPORT_DOMAIN",
    "PartitionExport",
    "PartitionFunction",
    "export_partitioned_model",
]

EXPORT_DOMAIN = "onnxsim.partition"


@dataclasses.dataclass(frozen=True)
class PartitionFunction:
    """One outlined region.

    :param name: the function name (also the call node's op_type).
    :param device: the device the region runs on.
    :param node_count: how many original nodes the function body holds.
    :param node_indices: indices of those nodes in the input model's graph.
    """

    name: str
    device: str
    node_count: int
    node_indices: Tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class PartitionExport:
    """Result of :func:`export_partitioned_model`.

    :param model: the exported model, with one call per outlined region.
    :param functions: the outlined regions, in graph order.
    :param inline_nodes: nodes left directly in the outer graph.
    :param skipped: regions that were not outlined, as
            ``(device, node_indices, reason)`` tuples.
    """

    model: onnx.ModelProto
    functions: Tuple[PartitionFunction, ...]
    inline_nodes: int
    skipped: Tuple[Tuple[str, Tuple[int, ...], str], ...]


def _order(
    entries: List[Tuple[int, List[str], List[str], object]],
) -> Optional[List[object]]:
    """Topologically sort ``(key, inputs, outputs, payload)`` entries, keeping
    the original order where possible. Returns ``None`` on a cycle.

    The export itself uses the C++ twin of this (``Order`` in
    ``ported_partition.cpp``); this copy stays for callers and tests."""
    producer: Dict[str, int] = {}
    for idx, (_, _, outs, _) in enumerate(entries):
        for name in outs:
            if name:
                producer[name] = idx

    deps: List[Set[int]] = []
    dependents: Dict[int, List[int]] = {idx: [] for idx in range(len(entries))}
    for idx, (_, ins, _, _) in enumerate(entries):
        src = {
            producer[name] for name in ins if name in producer and producer[name] != idx
        }
        deps.append(src)
        for s in src:
            dependents[s].append(idx)

    remaining = [len(d) for d in deps]
    heap = [
        (entries[idx][0], idx) for idx in range(len(entries)) if remaining[idx] == 0
    ]
    heapq.heapify(heap)
    out: List[object] = []
    while heap:
        _, idx = heapq.heappop(heap)
        out.append(entries[idx][3])
        for nxt in dependents[idx]:
            remaining[nxt] -= 1
            if remaining[nxt] == 0:
                heapq.heappush(heap, (entries[nxt][0], nxt))
    if len(out) != len(entries):
        return None
    return out


def export_partitioned_model(
    model: Union[str, onnx.ModelProto],
    primary: str,
    fallback: Sequence[str] = (CPU,),
    *,
    min_nodes: int = 2,
) -> PartitionExport:
    """Place ``model``'s nodes as :func:`partition_graph` does and export each
    convex device region as one model-local function call.

    :param model: the ONNX model, or a file path. Run it on a simplified model.
    :param primary: the preferred device, one of ``"webnn"``, ``"webgpu"``.
    :param fallback: devices tried in order after ``primary``.
    :param min_nodes: smallest region to outline; smaller regions stay inline.
    :returns: a :class:`PartitionExport`. The input model is not modified.
    """
    out, info = run_model_pass(
        "export_partitioned_model",
        model,
        primary=str(primary),
        fallback=[str(d) for d in fallback],
        min_nodes=int(min_nodes),
    )
    return PartitionExport(
        model=out,
        functions=tuple(
            PartitionFunction(
                name=f["name"],
                device=f["device"],
                node_count=f["node_count"],
                node_indices=tuple(f["node_indices"]),
            )
            for f in info["functions"]
        ),
        inline_nodes=info["inline_nodes"],
        skipped=tuple(
            (s["device"], tuple(s["node_indices"]), s["reason"])
            for s in info["skipped"]
        ),
    )
