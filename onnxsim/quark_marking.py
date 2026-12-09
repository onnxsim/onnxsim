"""Which nodes Quark's QDQ quantizer leaves alone, and in which order it visits
them, for :mod:`onnxsim.quark_compat`.

Quark's static quantizer (a ``QDQOperatorBase`` per node, in the node order of
the topologically sorted float graph) *marks* tensors for a Q/DQ pair. Three
things in that pass are visible in the quantized graph and were not reproduced
by looking at a node's neighbours alone:

- **the op-type list**: only the op types of Quark's op registries are quantized
  (:data:`QUARK_QDQ_OP_TYPES`, plus :data:`QUARK_NPU_CNN_OP_TYPES` for the NPU /
  extended quantizers). A ``Flatten`` -- or an ``Exp`` or a ``Neg`` -- marks
  nothing; only a consumer that is in the list gives its input (and so the
  output of the Flatten) a Q/DQ pair, and the Flatten's output is calibrated on
  its own instead of sharing its input's parameters;
- **order-dependent conditions**: a ``Relu`` / ``Clip`` is quantized only if its
  input has been marked by a node visited *before* it
  (``QDQRemovableActivation``), so a ``Relu`` / ``Clip`` fed straight by a graph
  input stays a plain float node whose *output* is quantized for its consumer
  (unless a ``Conv`` that reads the same input came first); the data-movement
  ops (``Reshape``, ``Transpose``, ...) behave alike without
  ``ForceQuantizeNoInputCheck``; a ``HardSigmoid`` that does not meet the DPU
  condition is never quantized;
- **the visiting order itself**: ``ONNXModel.topological_sort`` -- not a
  textbook Kahn sort: nodes without inputs first, then the nodes released by the
  graph inputs and initializers *in alphabetical order of their names*, then a
  breadth-first sweep over the outputs.

:func:`quark_node_order` reproduces the sort exactly, :func:`skipped_nodes` runs
the marking pass for the nodes that decide nothing by themselves. Both run in C++
(``onnxsim/ported_quark_qdq.cpp``, registry passes ``quark_node_order``,
``quark_sorted``, ``quark_qdq_sorted`` and ``quark_skipped_nodes``), so they are
reachable from every binding.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

import onnx

from onnxsim.passes import run_pass

# the union of ``QLinearOpsRegistry`` and ``QDQRegistry`` (quark.onnx.quantizers.registry)
QUARK_QDQ_OP_TYPES = frozenset(
    {
        "Add",
        "ArgMax",
        "AveragePool",
        "Clip",
        "Concat",
        "Conv",
        "ConvTranspose",
        "EmbedLayerNormalization",
        "Gather",
        "Gelu",
        "Gemm",
        "GlobalAveragePool",
        "InstanceNormalization",
        "LayerNormalization",
        "LeakyRelu",
        "MatMul",
        "MaxPool",
        "Mul",
        "Pad",
        "Relu",
        "Reshape",
        "Resize",
        "Sigmoid",
        "Softmax",
        "Split",
        "Squeeze",
        "Tanh",
        "Transpose",
        "Unsqueeze",
        "Where",
    }
)
#: ``NPUCnnRegistry`` -- added for the NPU CNN scheme and the extended quantizer
QUARK_NPU_CNN_OP_TYPES = frozenset(
    {
        "DepthToSpace",
        "Div",
        "Erf",
        "HardSigmoid",
        "LpNormalization",
        "Max",
        "Min",
        "PRelu",
        "ReduceMean",
        "Slice",
        "SpaceToDepth",
        "Sub",
    }
)


def quark_op_types(npu_cnn_ops: bool, extra: Iterable[str] = ()) -> "frozenset[str]":
    """Quark's default ``op_types_to_quantize`` (``get_static_op_types``)."""
    types = set(QUARK_QDQ_OP_TYPES)
    if npu_cnn_ops:
        types |= QUARK_NPU_CNN_OP_TYPES
    types |= set(extra)
    return frozenset(types)


def _skeleton(
    model: onnx.ModelProto, nodes: Optional[Iterable[onnx.NodeProto]] = None
) -> onnx.ModelProto:
    """What the C++ order / marking passes read of ``model``: its nodes (or
    ``nodes``), graph inputs and outputs and the *names* and types of its
    initializers (their data stays here)."""
    s = onnx.ModelProto()
    s.ir_version = model.ir_version
    s.opset_import.extend(model.opset_import)
    g = s.graph
    g.node.extend(model.graph.node if nodes is None else nodes)
    g.input.extend(model.graph.input)
    g.output.extend(model.graph.output)
    for t in model.graph.initializer:
        g.initializer.add(name=t.name, data_type=t.data_type)
    return s


def _order_info(model: onnx.ModelProto, qdq_names: bool = False) -> Dict[str, Any]:
    return run_pass("quark_node_order", _skeleton(model), qdq_names=qdq_names).info


def _order_indices(model: onnx.ModelProto) -> List[int]:
    info = _order_info(model)
    if not info["is_dag"]:
        raise ValueError("Graph is not a DAG")
    return list(info["order"])


def quark_node_order(model: onnx.ModelProto) -> List[onnx.NodeProto]:
    """The nodes of ``model`` in the order of Quark's (ONNX Runtime's)
    ``ONNXModel.topological_sort``. Raises ``ValueError`` on a cycle."""
    nodes = list(model.graph.node)
    return [nodes[i] for i in _order_indices(model)]


def quark_sort_inplace(model: onnx.ModelProto) -> None:
    """Reorder the nodes of ``model`` in place as :func:`quark_node_order` says
    (a cycle leaves it as it is)."""
    try:
        order = _order_indices(model)
    except ValueError:  # pragma: no cover - not a DAG
        return
    nodes = [onnx.NodeProto() for _ in order]
    for dst, i in zip(nodes, order):
        dst.CopyFrom(model.graph.node[i])
    del model.graph.node[:]
    model.graph.node.extend(nodes)


def quark_sorted(model: onnx.ModelProto) -> onnx.ModelProto:
    """A copy of ``model`` with its nodes in :func:`quark_node_order`."""
    out = onnx.ModelProto()
    out.CopyFrom(model)
    try:
        order = quark_node_order(out)
    except ValueError:  # pragma: no cover - not a DAG
        return out
    nodes = [onnx.NodeProto() for _ in order]
    for dst, src in zip(nodes, order):
        dst.CopyFrom(src)
    del out.graph.node[:]
    out.graph.node.extend(nodes)
    return out


def _quark_names(model: onnx.ModelProto) -> Dict[str, str]:
    """``{initializer name: the name Quark gives it}`` for the scale, zero-point
    and quantized-data initializers of the Q/DQ pairs of a quantized ``model``
    built by :func:`onnxsim.full_qdq.quantize_full_qdq` (Quark names them after
    the tensor: ``<t>_scale`` / ``<t>_zero_point``, and ``<w>_quantized`` /
    ``<w>_scale`` / ``<w>_zero_point`` for a constant; an int32 bias's are
    ``<b>_quantized_scale`` / ``<b>_quantized_zero_point``)."""
    return dict(_order_info(model, qdq_names=True)["rename"])


def quark_qdq_sorted(model: onnx.ModelProto) -> onnx.ModelProto:
    """A copy of a quantized ``model`` with its nodes in the order Quark's own
    ``topological_sort`` gives the equivalent graph: the sort seeds on the
    alphabetical order of the initializer and input names, so it is run on a
    copy whose Q/DQ parameters carry Quark's names."""
    info = _order_info(model, qdq_names=True)
    if not info["is_dag"]:  # pragma: no cover - not a DAG
        return model
    order = info["order"]
    out = onnx.ModelProto()
    out.CopyFrom(model)
    nodes = [onnx.NodeProto() for _ in order]
    for dst, i in zip(nodes, order):
        dst.CopyFrom(model.graph.node[i])
    del out.graph.node[:]
    out.graph.node.extend(nodes)
    return out


def opset_unquantized_ops(model: onnx.ModelProto) -> "frozenset[str]":
    """Op types ONNX Runtime's QDQ operator quantizers (which Quark's registries
    reuse) leave alone for the model's default-domain opset: ``MaxPool`` below
    opset 12 (int8 / uint8 ``MaxPool`` arrived with opset 12) and ``Resize`` below
    opset 11 (``QDQMaxPool`` / ``QDQResize`` just return)."""
    opset = next(
        (o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), 0
    )
    out = set()
    if opset < 12:
        out.add("MaxPool")
    if opset < 11:
        out.add("Resize")
    return frozenset(out)


def skipped_nodes(
    model: onnx.ModelProto,
    op_types: "Optional[Iterable[str]]",
    excluded: Iterable[str] = (),
    force_no_input_check: bool = True,
    direct_pool: bool = False,
    order: Optional[Sequence[onnx.NodeProto]] = None,
    npu_registry: bool = True,
    unquantized_ops: Iterable[str] = (),
    marked_out: "Optional[List[str]]" = None,
) -> Set[str]:
    """Names (first outputs, for unnamed nodes) of the nodes in ``op_types`` whose
    Quark op quantizer marks nothing, visiting the nodes in ``order`` (default:
    :func:`quark_node_order`):

    - a ``Relu`` / ``Clip`` whose input no earlier node marked;
    - a ``Reshape`` / ``Transpose`` / ``Squeeze`` / ``Unsqueeze`` / ``Resize`` /
      ``MaxPool`` (and ``AveragePool`` with ``direct_pool``, ONNX Runtime's plain
      scheme) whose input is unmarked, unless ``force_no_input_check``; likewise a
      ``Gather`` and a ``Where``;
    - a ``LayerNormalization`` whose input is unmarked, unless ``force_no_input_check``;
    - a ``HardSigmoid`` that is not ``alpha = 1/6``, ``beta = 0.5`` (only with
      ``npu_registry``: Quark's ``QDQHardSigmoid`` belongs to the NPU CNN registry,
      the plain quantizer marks a HardSigmoid like any other op);
    - any node whose op type is in ``unquantized_ops`` (ONNX Runtime's
      ``QDQMaxPool`` / ``QDQResize`` return without marking anything below opset
      12 / 11: see :func:`opset_unquantized_ops`).

    Everything else marks its inputs and outputs. ``marked_out``, when given, is
    filled with the marked tensors in the order the nodes marked them."""
    options: Dict[str, Any] = dict(
        op_types=None if op_types is None else [str(x) for x in op_types],
        excluded=[str(x) for x in excluded],
        force_no_input_check=bool(force_no_input_check),
        direct_pool=bool(direct_pool),
        npu_registry=bool(npu_registry),
        unquantized_ops=[str(x) for x in unquantized_ops],
    )
    if order is not None:
        skeleton = _skeleton(model, order)
        options["graph_order"] = True
        options["constant_outputs"] = [
            o for n in model.graph.node if n.op_type == "Constant" for o in n.output
        ]
    else:
        skeleton = _skeleton(model)
    info = run_pass("quark_skipped_nodes", skeleton, **options).info
    if marked_out is not None:
        marked_out.extend(info["marked"])
    return set(info["skipped"])


__all__: Any = [
    "QUARK_NPU_CNN_OP_TYPES",
    "QUARK_QDQ_OP_TYPES",
    "quark_node_order",
    "quark_op_types",
    "quark_qdq_sorted",
    "quark_sort_inplace",
    "quark_sorted",
    "opset_unquantized_ops",
    "skipped_nodes",
]
