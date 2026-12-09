"""Heuristic placement of a graph's nodes onto a primary device with a fallback.

This is the planning half of what an execution provider (EP) partitioner does
in ONNX Runtime: decide which device runs each node, then cut the graph into
same-device regions and count the tensors that cross between them. It is
advisory: it reports a plan and never rewrites the model.

Devices are op-type sets. A device claims a node when its set holds the node's
op type and the device-specific checks in :mod:`onnxsim.webnn_target` and
:mod:`onnxsim.webgpu_target` do not flag it. ``"cpu"`` supports every op and is
always the last resort.

Placement heuristic, in order:

1. Heavy ops (``Conv``, ``ConvTranspose``, ``MatMul``, ``Gemm``, ``Attention``,
   ``MultiHeadAttention``) go to the first device in priority order that
   supports them. This keeps the compute on the primary device whenever it can
   run it.
2. Activation fusion: an elementwise op that reads a placed heavy op's output,
   with that output used only there, follows the heavy op onto its device when
   the device supports it. This matches the epilogue fusion of the kernel
   traffic model, so a fused kernel is never split across devices.
3. Everything else, in graph order: stay on the device of its producers when
   that device supports it, else on the device of its already-placed consumers,
   else the first supporting device. Glue ops follow their neighbours and do not
   add boundaries needlessly.

Partitions are the connected same-device regions. A region is *convex* when no
path leaves it and re-enters it, which an ORT-style scheduler needs; non-convex
regions are counted in :attr:`PartitionPlan.nonconvex_partitions`.

Op support for the WebGPU device comes from :data:`WEBGPU_OPS`. It is an
assumption: onnxruntime-web's operator table is not in this repository, so the
set is derived from the WebNN list plus ops commonly implemented on WebGPU.
Check it against ``js/web/docs/webgpu-operators.md`` before trusting a result.

The planner runs in C++ (``onnxsim/ported_partition.cpp``, registry pass
``partition_graph``), so it is reachable from every binding; the op tables
below mirror the C++ ones. Boundary tensors are sized from onnx shape
inference; a tensor with a symbolic (``dim_param``) or unknown dimension makes
:attr:`PartitionPlan.transfer_bytes` ``None``.
"""

from __future__ import annotations

import dataclasses
from collections import defaultdict
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple, Union

import onnx

from onnxsim.passes import run_pass

WEBNN_SUPPORTED_OPS: FrozenSet[str] = frozenset(
    {
        "Abs",
        "Add",
        "And",
        "ArgMax",
        "ArgMin",
        "AveragePool",
        "BatchNormalization",
        "Cast",
        "Ceil",
        "Clip",
        "Concat",
        "Constant",
        "Conv",
        "ConvTranspose",
        "Cos",
        "Div",
        "Elu",
        "Equal",
        "Erf",
        "Exp",
        "Expand",
        "Flatten",
        "Floor",
        "Gather",
        "Gelu",
        "Gemm",
        "GlobalAveragePool",
        "GlobalMaxPool",
        "Greater",
        "GreaterOrEqual",
        "HardSigmoid",
        "HardSwish",
        "Identity",
        "InstanceNormalization",
        "LayerNormalization",
        "LeakyRelu",
        "Less",
        "LessOrEqual",
        "Log",
        "MatMul",
        "Max",
        "MaxPool",
        "Min",
        "Mul",
        "Neg",
        "Not",
        "Or",
        "PRelu",
        "Pad",
        "Pow",
        "Reciprocal",
        "ReduceL1",
        "ReduceL2",
        "ReduceLogSum",
        "ReduceLogSumExp",
        "ReduceMax",
        "ReduceMean",
        "ReduceMin",
        "ReduceProd",
        "ReduceSum",
        "ReduceSumSquare",
        "Relu",
        "Reshape",
        "Round",
        "Sigmoid",
        "Sign",
        "Sin",
        "Slice",
        "Softmax",
        "Softplus",
        "Softsign",
        "Split",
        "Sqrt",
        "Squeeze",
        "Sub",
        "Sum",
        "Tan",
        "Tanh",
        "Transpose",
        "Unsqueeze",
        "Where",
        "Xor",
    }
)

__all__ = [
    "CPU",
    "WEBGPU_OPS",
    "HEAVY_OPS",
    "PartitionPlan",
    "Partition",
    "partition_graph",
]

CPU = "cpu"
HEAVY_OPS: FrozenSet[str] = frozenset(
    {"Conv", "ConvTranspose", "MatMul", "Gemm", "Attention", "MultiHeadAttention"}
)

#: Assumed WebGPU op set (default domain). See the module docstring.
WEBGPU_OPS: FrozenSet[str] = WEBNN_SUPPORTED_OPS | frozenset(
    {"MatMul", "Attention", "MultiHeadAttention", "Erf", "Sqrt", "Pow", "Neg", "Shape"}
)

_BUILTIN_DEVICES = {"webnn": WEBNN_SUPPORTED_OPS, "webgpu": WEBGPU_OPS}

#: Contrib-domain ops a device runs (attention is ``com.microsoft`` in fused exports).
_CONTRIB_OPS: Dict[str, FrozenSet[Tuple[str, str]]] = {
    "webgpu": frozenset(
        {("com.microsoft", "Attention"), ("com.microsoft", "MultiHeadAttention")}
    ),
}


@dataclasses.dataclass
class Partition:
    """A connected region of nodes on one device.

    :param device: the device the region runs on.
    :param node_indices: indices into the graph's node list, in graph order.
    :param convex: whether the region is convex (see the module docstring).
    """

    device: str
    node_indices: List[int]
    convex: bool


@dataclasses.dataclass
class PartitionPlan:
    """Result of :func:`partition_graph`.

    :param assignment: device for every node index.
    :param partitions: the same-device regions.
    :param boundary_tensors: ``(tensor name, producer device, consumer device)``
            for every node-to-node tensor that crosses devices.
    :param transfer_bytes: bytes moved across those boundaries, each tensor
            counted once per consuming device; ``None`` when a shape is unknown.
    :param heavy_on_primary: how many heavy ops landed on the primary device.
    :param heavy_total: how many heavy ops the graph has.
    :param hazards: node indices a device check flags for the primary device.
            The plan still places them on a fallback. A runtime that commits a
            node at partition time, as ONNX Runtime does for WebGPU ``Attention``
            masks, would ignore that placement.
    """

    assignment: Dict[int, str]
    partitions: List[Partition]
    boundary_tensors: List[Tuple[str, str, str]]
    transfer_bytes: Optional[int]
    heavy_on_primary: int
    heavy_total: int
    hazards: List[int]

    @property
    def nonconvex_partitions(self) -> int:
        return sum(1 for p in self.partitions if not p.convex)

    def counts(self) -> Dict[str, int]:
        out: Dict[str, int] = defaultdict(int)
        for device in self.assignment.values():
            out[device] += 1
        return dict(out)


def partition_graph(
    model: Union[str, onnx.ModelProto],
    primary: str,
    fallback: Sequence[str] = (CPU,),
) -> PartitionPlan:
    """Place ``model``'s nodes on ``primary``, falling back in order.

    :param model: the ONNX model, or a file path. Run it on a simplified model.
    :param primary: the preferred device, one of ``"webnn"``, ``"webgpu"``.
    :param fallback: devices tried in order after ``primary``. ``"cpu"`` is
            appended when missing, so every node always has a home.
    :returns: a :class:`PartitionPlan`
    """
    info = run_pass(
        "partition_graph",
        model,
        primary=str(primary),
        fallback=[str(d) for d in fallback],
    ).info
    return PartitionPlan(
        assignment={int(i): d for i, d in info["assignment"]},
        partitions=[
            Partition(
                device=p["device"],
                node_indices=list(p["node_indices"]),
                convex=bool(p["convex"]),
            )
            for p in info["partitions"]
        ],
        boundary_tensors=[tuple(t) for t in info["boundary_tensors"]],
        transfer_bytes=info["transfer_bytes"],
        heavy_on_primary=info["heavy_on_primary"],
        heavy_total=info["heavy_total"],
        hazards=list(info["hazards"]),
    )
