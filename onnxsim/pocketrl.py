"""PocketRL-style RLVR training (Dr. GRPO + ActGRA) as plain ONNX step graphs.

`PocketRL <https://github.com/dualverse-ai/pocketrl>`_ (arXiv 2611.37942)
trains a 7B language model with reinforcement learning from verifiable
rewards on one 32 GB GPU. Its memory win comes from **ActGRA**, a gradient
compression for every ``nn.Linear`` inside the decoder layers:

* Each layer's weight gradient is ``dW = dYᵀ X`` -- a sum of outer products
  with the layer's *input activations* ``X`` -- and those activations
  concentrate in a few directions. So ActGRA fits a rank-``r`` orthonormal
  basis ``Q`` (``[r, d_in]``) to a random sketch of ``X`` with a QR
  factorization, refreshed every ``refresh`` updates.
* The backward pass never materializes ``dW``: it accumulates the projected
  gradient ``P = dYᵀ (X Qᵀ)`` (``[d_out, r]``) directly.
* Adam runs on ``P`` alone, *row-wise*: momentum ``[d_out, r]``, one variance
  per output row ``[d_out, 1]`` -- instead of two ``[d_out, d_in]`` moments.
* The normalized update is lifted back into the full matrix,
  ``W += -lr * sqrt(d_in / r) * normalized @ Q``.
* When the basis is refit, the momentum is transported into the new basis
  (``M <- M (Q_old Q_newᵀ)``) rather than reset.

Everything else -- norm scales, biases -- trains with ordinary AdamW, and the
embedding/``lm_head`` stay frozen. The policy objective is Dr. GRPO:
group-centered (not std-normalized) rewards as advantages, a token-wise
clipped surrogate with one optimizer update per rollout, a capped
importance correction ``min(exp(logp_train - logp_rollout), 2)`` for
rollout/training drift, and a sum divided by ``rollouts * max_new_tokens``.

This module reproduces that algorithm with :mod:`onnxsim.graph_grad` doing
the differentiation, so one training update is **one ONNX graph** -- the
forward pass, the policy loss, the projected backward, global-norm clipping,
the row-wise Adam and the lift -- that runs on any ONNX runtime/execution
provider (CPU, CUDA, OpenVINO on an Intel Arc GPU, WebGPU, ...). The host
only samples rollouts, scores them and, every ``refresh`` updates, refits the
bases from activations the forward model itself reports
(:func:`build_calibration_model`).

**How the projected gradient is obtained without ``dW``.** For every
projected ``MatMul(X, W) -> Y`` the backward slice is seeded at the loss and
asked for ``dL/dY`` (a target like any other). ``P`` is then two small
matmuls on tensors the step graph already holds. :func:`onnxsim.graph_grad.
build_backward`'s MatMul rule also emits ``dL/dW``, but nothing consumes it,
so :func:`_prune` removes it before the graph ships -- the dense gradient is
never computed at run time.

**Deliberate differences from the PyTorch reference**, all on the storage
side rather than the algorithm:

* Weights and optimizer state are float32 graph inputs/outputs. PocketRL
  keeps BF16 weights shared with its rollout engine plus a 4/8-bit
  stochastic-rounding remainder, and BF16 momentum -- a storage format, not
  a change to the update rule, and one ONNX runtimes do not share across
  sessions anyway.
* The activation sketch uses numpy's RNG, so a basis is not bit-identical to
  one PyTorch's generator would draw; it is the same distribution and the
  same QR/sign-fix/jitter procedure.
* PocketRL's PPO ratio is ``exp(logp - stop_grad(logp))`` -- identically 1 in
  value with gradient ``dlogp`` -- because it takes one optimizer update per
  rollout, so the clip never binds. The step graph therefore writes the
  surrogate's gradient directly as ``-A * correction * dlogp``, which is what
  the reference computes.
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import onnx
import onnx.inliner
import onnx.shape_inference

from onnxsim import graph_grad, qat_graph

BETAS = (0.9, 0.95)
EPSILON = 1e-8
_OPSET = 17
_IR_VERSION = 8

__all__ = [
    "BETAS",
    "EPSILON",
    "ProjectedLayer",
    "PolicyStep",
    "group_advantages",
    "build_policy_step",
    "build_calibration_model",
    "ActivationSketch",
    "refit_basis",
    "ActGRATrainer",
]


# --------------------------------------------------------------------------
# Rewards -> advantages
# --------------------------------------------------------------------------


def group_advantages(
    rewards: Sequence[float], objective: str = "dr-grpo"
) -> List[float]:
    """Advantages for one group of samples drawn from the same prompt.

    ``dr-grpo`` (PocketRL's default) only centers the rewards; ``grpo``
    additionally divides by their standard deviation (+1e-4).
    """
    if objective not in ("dr-grpo", "grpo"):
        raise ValueError("objective must be 'dr-grpo' or 'grpo'")
    mean = math.fsum(rewards) / len(rewards)
    centered = [r - mean for r in rewards]
    if objective == "grpo":
        deviation = math.sqrt(math.fsum(v * v for v in centered) / len(centered))
        return [v / (deviation + 1e-4) for v in centered]
    return centered


# --------------------------------------------------------------------------
# Step graph construction
# --------------------------------------------------------------------------


@dataclass
class ProjectedLayer:
    """One ``MatMul(x, weight) -> y`` whose weight ActGRA trains.

    ``weight`` is ``[d_in, d_out]`` (ONNX MatMul layout -- the transpose of
    ``nn.Linear.weight``); the projected gradient, momentum and variance are
    laid out per *output row* exactly as PocketRL's are: ``[d_out, rank]``,
    ``[d_out, rank]`` and ``[d_out, 1]``.
    """

    weight: str
    x: str
    y: str
    d_in: int
    d_out: int
    rank: int

    @property
    def basis(self) -> str:
        return f"{self.weight}.actgra_basis"

    @property
    def momentum(self) -> str:
        return f"{self.weight}.actgra_momentum"

    @property
    def variance(self) -> str:
        return f"{self.weight}.actgra_variance"


@dataclass
class PolicyStep:
    """A built step graph plus everything a driver needs to feed it.

    ``state`` maps every state input to the output holding its next value
    (weights, optimizer moments). Bases are inputs but *not* state -- the
    graph reads them, the host refits them.
    """

    model: onnx.ModelProto
    method: str
    projected: List[ProjectedLayer]
    small: List[str]
    state: Dict[str, str]
    state_shapes: Dict[str, Tuple[int, ...]]
    tokens: str
    batch: int
    seq: int
    vocab: int
    outputs: Dict[str, str] = field(default_factory=dict)


def _initializers(model: onnx.ModelProto) -> Dict[str, onnx.TensorProto]:
    return {t.name: t for t in model.graph.initializer}


# Models past protobuf's 2 GiB serialization limit (an fp32 checkpoint of
# ~0.5B parameters or more) cannot go through anything that serializes the
# whole ModelProto: onnx shape inference, the checker, simplify(), or an ORT
# session created from bytes. Every such step works on a *skeleton* instead --
# the same graph with each initializer above _LARGE_TENSOR_BYTES turned into
# a typed graph input -- and ORT sessions for big models load from a file
# with external data. Module-level so tests can shrink them.
_LARGE_TENSOR_BYTES = 1 << 20
_PROTO_LIMIT = (1 << 31) - (1 << 27)


def _tensor_nbytes(t: onnx.TensorProto) -> int:
    itemsize = onnx.helper.tensor_dtype_to_np_dtype(t.data_type).itemsize
    return int(np.prod(t.dims, dtype=np.int64)) * itemsize


def _is_large(t: onnx.TensorProto) -> bool:
    # Integer tensors are never lifted: they are shape/axes/index operands
    # whose *values* shape inference (data_prop) and folding need.
    dtype = onnx.helper.tensor_dtype_to_np_dtype(t.data_type)
    return (
        not np.issubdtype(dtype, np.integer) and _tensor_nbytes(t) > _LARGE_TENSOR_BYTES
    )


def _skeleton(model: onnx.ModelProto) -> onnx.ModelProto:
    """``model`` without its large initializers' data: each becomes a graph
    input of the same type and shape, which is all shape/type inference,
    the checker and simplify() need from a tensor they do not fold."""
    graph = onnx.GraphProto()
    graph.name = model.graph.name
    graph.node.extend(model.graph.node)
    graph.input.extend(model.graph.input)
    graph.output.extend(model.graph.output)
    graph.value_info.extend(model.graph.value_info)
    existing = {i.name for i in model.graph.input}
    for t in model.graph.initializer:
        if _is_large(t):
            if t.name not in existing:
                graph.input.append(
                    onnx.helper.make_tensor_value_info(
                        t.name, t.data_type, list(t.dims)
                    )
                )
        else:
            graph.initializer.append(t)
    skeleton = onnx.ModelProto()
    skeleton.ir_version = model.ir_version
    skeleton.opset_import.extend(model.opset_import)
    skeleton.functions.extend(model.functions)
    skeleton.graph.CopyFrom(graph)
    return skeleton


def _infer(model: onnx.ModelProto, **kwargs) -> onnx.ModelProto:
    return onnx.shape_inference.infer_shapes(_skeleton(model), **kwargs)


def _value_types(model: onnx.ModelProto) -> Dict[str, int]:
    inferred = _infer(model)
    types = {
        vi.name: vi.type.tensor_type.elem_type
        for vi in list(inferred.graph.input)
        + list(inferred.graph.value_info)
        + list(inferred.graph.output)
    }
    types.update({t.name: t.data_type for t in model.graph.initializer})
    return types


def _shape_map(model: onnx.ModelProto) -> Dict[str, Tuple[int, ...]]:
    inferred = _infer(model, strict_mode=True, data_prop=True)
    shapes: Dict[str, Tuple[int, ...]] = {}
    for vi in (
        list(inferred.graph.input)
        + list(inferred.graph.value_info)
        + list(inferred.graph.output)
    ):
        dims = vi.type.tensor_type.shape.dim
        shapes[vi.name] = tuple(
            d.dim_value if d.HasField("dim_value") else d.dim_param for d in dims
        )
    for t in model.graph.initializer:
        shapes[t.name] = tuple(t.dims)
    return shapes


def _simplify_forward(model: onnx.ModelProto) -> onnx.ModelProto:
    from onnxsim.onnx_simplifier import simplify as _simplify

    # Simplify the skeleton, then re-attach the large weights it left out:
    # with initializers_as_constants=False they are never folded anyway, so a
    # graph input is exactly how simplify() would have treated them.
    skeleton = _skeleton(model)
    lifted = {i.name for i in skeleton.graph.input} - {
        i.name for i in model.graph.input
    }
    simplified, ok = _simplify(
        skeleton,
        skipped_optimizers=[
            "fuse_matmul_add_bias_into_gemm",
            "fuse_transpose_into_gemm",
        ],
        import_custom_schemas=False,
        # Parameters are tunable tensors, not constants: no folding them into
        # neighbors and no merging equal-valued ones (a zero-init bias or an
        # all-ones norm scale would otherwise become one tied parameter).
        initializers_as_constants=False,
    )
    if not ok:
        raise RuntimeError(
            "onnxsim.simplify could not verify the simplified forward model"
        )
    if lifted:
        used = {i for n in simplified.graph.node for i in n.input}
        kept = [i for i in simplified.graph.input if i.name not in lifted]
        del simplified.graph.input[:]
        simplified.graph.input.extend(kept)
        simplified.graph.initializer.extend(
            t for t in model.graph.initializer if t.name in lifted and t.name in used
        )
    return _strip_noop_casts(_constants_to_initializers(simplified))


def _resolve_unknown_shapes(
    model: onnx.ModelProto, shapes: Dict[str, Tuple], tokens: str, batch: int, seq: int
) -> None:
    """Fills in shapes static inference left symbolic (an exporter's
    attention-mask plumbing often defeats it) by running the forward once on
    dummy tokens and reading the concrete shapes of just those tensors."""
    unknown = [
        n for n, shape in shapes.items() if any(not isinstance(d, int) for d in shape)
    ]
    produced = {o for node in model.graph.node for o in node.output}
    unknown = [n for n in unknown if n in produced]
    if not unknown:
        return
    elem = _value_types(model)
    # Shapes never depend on weight values: run the skeleton, feeding zeros for
    # the lifted weights (np.zeros pages are not touched until written, so a
    # multi-GB zero tensor costs next to nothing).
    probe = _skeleton(model)
    lifted = {
        t.name: np.zeros(
            tuple(t.dims), onnx.helper.tensor_dtype_to_np_dtype(t.data_type)
        )
        for t in model.graph.initializer
        if _is_large(t)
    }
    del probe.graph.output[:]
    for name in unknown:
        vi = onnx.helper.make_tensor_value_info(
            name, elem.get(name, onnx.TensorProto.FLOAT), None
        )
        vi.type.tensor_type.ClearField("shape")
        probe.graph.output.append(vi)
    run = _session(probe)
    values = run({tokens: np.zeros((batch, seq), np.int64), **lifted}, unknown)
    for name, value in zip(unknown, values):
        shapes[name] = tuple(np.shape(value))


def _prune(
    nodes: Sequence[onnx.NodeProto], keep: Iterable[str]
) -> List[onnx.NodeProto]:
    """Drops every node no kept output depends on (dead-code elimination).

    This is what removes the dense ``dL/dW`` that the MatMul gradient rule
    emits for every projected weight: ActGRA never reads it.
    """
    needed = set(keep)
    live: List[onnx.NodeProto] = []
    for node in reversed(nodes):
        if any(o in needed for o in node.output):
            live.append(node)
            needed.update(i for i in node.input if i)
    live.reverse()
    return live


def _swaps_last_two(node: onnx.NodeProto) -> Optional[int]:
    """The rank of a ``Transpose`` that swaps only its last two axes, or
    ``None`` for any other node."""
    if node.op_type != "Transpose":
        return None
    perm = next((list(a.ints) for a in node.attribute if a.name == "perm"), None)
    if not perm or len(perm) < 2:
        return None
    r = len(perm)
    return r if perm == list(range(r - 2)) + [r - 1, r - 2] else None


def _fold_transposed_matmuls(model: onnx.ModelProto) -> int:
    """Rewrites ``Transpose(MatMul(Transpose(A), B))`` -- both transposes
    swapping the last two axes -- as the equal ``MatMul(Transpose(B), A)``,
    in place. Returns how many were rewritten.

    The MatMul gradient rule emits this shape for the gradient of attention's
    ``K^T`` (``dK = (Q^T dS)^T``). It is one transpose shorter rewritten, and
    OpenVINO's GPU plugin (2026.5, f32) miscompiles the original form when
    there is more than one head of size 128 or 256: Qwen2.5-1.5B's gradients
    came out ~1e6x too large. B's rank must equal A's (no broadcasting
    between them), which shape inference on the skeleton tells."""
    nodes = list(model.graph.node)
    producer = {o: n for n in nodes for o in n.output}
    inferred = _infer(model)
    ranks = {
        vi.name: len(vi.type.tensor_type.shape.dim)
        for vi in list(inferred.graph.input)
        + list(inferred.graph.value_info)
        + list(inferred.graph.output)
        if vi.type.tensor_type.HasField("shape")
    }
    ranks.update({t.name: len(t.dims) for t in model.graph.initializer})
    out: List[onnx.NodeProto] = []
    count = 0
    for node in nodes:
        r = _swaps_last_two(node)
        mm = producer.get(node.input[0]) if r else None
        if r is None or mm is None or mm.op_type != "MatMul":
            out.append(node)
            continue
        inner = producer.get(mm.input[0])
        if inner is None or _swaps_last_two(inner) != r or ranks.get(mm.input[1]) != r:
            out.append(node)
            continue
        a, b = inner.input[0], mm.input[1]
        perm = list(range(r - 2)) + [r - 1, r - 2]
        bt = f"{node.output[0]}__bt"
        out.append(onnx.helper.make_node("Transpose", [b], [bt], perm=perm))
        out.append(onnx.helper.make_node("MatMul", [bt, a], [node.output[0]]))
        count += 1
    if count:
        live = _prune(out, [o.name for o in model.graph.output])
        del model.graph.node[:]
        model.graph.node.extend(live)
    return count


def _strip_noop_casts(model: onnx.ModelProto) -> onnx.ModelProto:
    """Removes ``Cast`` nodes whose target type is the type the input already
    has -- e.g. the ``.to(float32)`` an RMSNorm does around its variance, which
    is a no-op in a float32 export but which :mod:`onnxsim.graph_grad`
    (rightly) refuses to differentiate as a float32 Cast."""
    types = _value_types(model)
    graph_outputs = {o.name for o in model.graph.output}
    rename: Dict[str, str] = {}
    kept: List[onnx.NodeProto] = []
    for node in model.graph.node:
        for i, name in enumerate(node.input):
            if name in rename:
                node.input[i] = rename[name]
        if node.op_type == "Cast" and node.output[0] not in graph_outputs:
            to = next(a.i for a in node.attribute if a.name == "to")
            if types.get(node.input[0]) == to:
                rename[node.output[0]] = node.input[0]
                continue
        kept.append(node)
    if rename:
        del model.graph.node[:]
        model.graph.node.extend(kept)
    return model


def _grad_pow_constant_exponent(
    ctx, node: onnx.NodeProto, g: str
) -> List[Optional[str]]:
    """``Pow(x, c)`` with a constant scalar ``c`` (an RMSNorm's ``x ** 2``):
    ``dx = g * c * x^(c-1)``. Kept local to this module rather than added to
    :mod:`onnxsim.graph_grad`'s table, which only admits ops its WebGPU/NPU
    step graphs need; a data-dependent exponent is refused."""
    exponent = ctx.constant(node.input[1])
    if exponent is None or onnx.numpy_helper.to_array(exponent).size != 1:
        raise graph_grad.UnsupportedOpError(
            f"Pow with a non-constant or non-scalar exponent (node {node.output[0]!r})"
        )
    c = float(onnx.numpy_helper.to_array(exponent).reshape(()))
    x = node.input[0]
    if c == 2.0:
        local = ctx.b.mul(x, ctx.b.const(2.0))
    elif c == 1.0:
        return [g, None]
    else:
        local = ctx.b.mul(ctx.b.op("Pow", [x, ctx.b.const(c - 1.0)]), ctx.b.const(c))
    return [ctx.b.mul(g, local), None]


def _gradient_rules(
    widened: Optional[Dict[str, int]] = None,
) -> Dict[str, "graph_grad.Rule"]:
    """``widened``: outputs of the Casts :func:`_lower_matmuls` inserts,
    mapped to the type their gradient is cast to (the Cast's input type).
    ``graph_grad``'s Cast rule cannot recover an input type (it refuses a Cast
    to float32 and does not know bfloat16); here the type is known."""
    rules = dict(
        graph_grad._RULES, **graph_grad._PYTHON_ONLY_RULES, **graph_grad._CUSTOM_RULES
    )
    rules.setdefault("Pow", _grad_pow_constant_exponent)
    if widened:
        base_cast = rules["Cast"]

        def cast_rule(ctx, node, g):
            src = widened.get(node.output[0])
            if src is None:
                return base_cast(ctx, node, g)
            return [ctx.b.op("Cast", [g], "dlowp", to=src)]

        rules["Cast"] = cast_rule
    return rules


_LOW_PRECISION = {
    "bfloat16": onnx.TensorProto.BFLOAT16,
    "float16": onnx.TensorProto.FLOAT16,
}


def _lower_matmuls(
    model: onnx.ModelProto, nodes: List[onnx.NodeProto], dtype: str
) -> Tuple[List[onnx.NodeProto], Dict[str, int]]:
    """Rewrites each float32 ``MatMul(A, B) -> Y`` in ``nodes`` as
    ``Cast(MatMul(Cast(A), Cast(B))) -> Y`` in ``dtype``. Tensor names other
    than the new ones are unchanged, so a projected layer's ``X`` and ``Y``
    stay float32. Each operand is cast once however many MatMuls read it (a
    shared attention input feeds Q, K and V). Returns the new node list and
    every inserted Cast's output mapped to its input type, for
    :func:`_gradient_rules`."""
    if dtype not in _LOW_PRECISION:
        raise ValueError(f"matmul_dtype must be one of {sorted(_LOW_PRECISION)}")
    low = _LOW_PRECISION[dtype]
    types = _value_types(model)
    out: List[onnx.NodeProto] = []
    narrowed: Dict[str, str] = {}
    widened: Dict[str, int] = {}

    def narrow(name: str) -> str:
        if name not in narrowed:
            narrowed[name] = f"{name}__{dtype}"
            out.append(
                onnx.helper.make_node(
                    "Cast", [name], [narrowed[name]], name=f"{name}__to_{dtype}", to=low
                )
            )
            widened[narrowed[name]] = onnx.TensorProto.FLOAT
        return narrowed[name]

    for node in nodes:
        if node.op_type != "MatMul" or any(
            types.get(i) != onnx.TensorProto.FLOAT for i in node.input
        ):
            out.append(node)
            continue
        y = node.output[0]
        low_y = f"{y}__{dtype}"
        mm = onnx.NodeProto()
        mm.CopyFrom(node)
        del mm.input[:]
        mm.input.extend(narrow(i) for i in node.input)
        mm.output[0] = low_y
        out.append(mm)
        out.append(
            onnx.helper.make_node(
                "Cast", [low_y], [y], name=f"{y}__to_float", to=onnx.TensorProto.FLOAT
            )
        )
        widened[y] = low
    return out, widened


def _fix_input_shapes(
    model: onnx.ModelProto, tokens: str, batch: int, seq: int
) -> onnx.ModelProto:
    # CopyFrom instead of a SerializeToString round-trip: serialization fails past
    # protobuf's 2 GB limit, which an inlined >0.5B checkpoint exceeds.
    copied = onnx.ModelProto()
    copied.CopyFrom(model)
    model = copied
    for vi in model.graph.input:
        if vi.name == tokens:
            dims = vi.type.tensor_type.shape.dim
            if len(dims) != 2:
                raise ValueError(f"token input {tokens!r} must be rank 2 [batch, seq]")
            for d, v in zip(dims, (batch, seq)):
                d.Clear()
                d.dim_value = v
    return _strip_noop_casts(_constants_to_initializers(model))


def _constants_to_initializers(model: onnx.ModelProto) -> onnx.ModelProto:
    """Turns ``Constant(value=...)`` nodes into initializers so gradient rules
    can read operands (a ``Pow`` exponent, a ``Reshape`` shape) that are not
    themselves downstream of a trainable parameter."""
    kept: List[onnx.NodeProto] = []
    for node in model.graph.node:
        value = (
            next((a for a in node.attribute if a.name == "value"), None)
            if node.op_type == "Constant"
            else None
        )
        if value is not None and value.type == onnx.AttributeProto.TENSOR:
            t = onnx.TensorProto()
            t.CopyFrom(value.t)
            t.name = node.output[0]
            model.graph.initializer.append(t)
        else:
            kept.append(node)
    del model.graph.node[:]
    model.graph.node.extend(kept)
    return model


def build_policy_step(
    forward: onnx.ModelProto,
    *,
    batch: int,
    seq: int,
    rank: int = 128,
    method: str = "actgra",
    frozen: Sequence[str] = (),
    tokens: Optional[str] = None,
    logits: Optional[str] = None,
    max_grad_norm: float = 1.0,
    emit_gradients: bool = False,
    simplify: Optional[bool] = None,
    matmul_dtype: Optional[str] = None,
    loss_scale: float = 1.0,
) -> PolicyStep:
    """Builds one Dr. GRPO + ActGRA training update as an ONNX graph.

    :param forward: a causal LM: one int64 ``[batch, seq]`` token input and a
        float ``[batch, seq, vocab]`` logits output (the first input/output
        unless ``tokens``/``logits`` say otherwise). Its trainable parameters
        are initializers.
    :param batch, seq: the static rollout batch shape the step is built for
        (rows are right-padded to ``seq``; the action mask excludes padding).
    :param rank: ActGRA rank, clamped per layer to ``min(rank, d_in, d_out)``.
    :param method: ``"actgra"`` (projected row-wise Adam on every 2-D MatMul
        weight) or ``"dense"`` (full AdamW on them -- PocketRL's ``dense``
        baseline).
    :param frozen: initializer names never trained (PocketRL freezes the
        embedding and ``lm_head``; a ``Gather`` table is frozen implicitly).
    :param simplify: constant-fold the forward with
        :func:`onnxsim.onnx_simplifier.simplify` first (Gemm fusions skipped, so
        trainable weights stay MatMul operands). ``None`` (default) does so
        only when the graph computes shapes at run time.
    :param emit_gradients: also output the raw gradients (projected ``P`` for
        ActGRA, ``dW`` for dense, ``dp`` for small parameters) -- for tests and
        parity checks.
    :param matmul_dtype: ``"bfloat16"`` or ``"float16"`` runs every float
        ``MatMul`` of the forward -- and so the matching backward MatMuls -- in
        that type: operands are cast down, the product is cast back to
        float32. Weights, optimizer state, norms, softmax, the loss, ``P`` and
        the lift stay float32 (PocketRL's bf16 compute with an fp32 master
        copy). ``None`` (default) keeps everything float32. Whether a runtime
        honours it is its own choice: OpenVINO's GPU plugin under the ``f32``
        precision hint promotes these MatMuls back to float32.
    :param loss_scale: static loss scale: the backward is seeded with this
        instead of 1 and the gradients divided by it before clipping, so small
        ``float16`` gradients do not flush to zero. Leave it at 1 for float32
        and bfloat16.

    Step-graph inputs, besides the state: ``tokens`` (int64 ``[B, T]``),
    ``target_ids`` (int64 ``[B, T]``: entry ``t`` is token ``t+1`` at response
    positions, any valid id elsewhere; the one-hot is built in the graph, so
    a ``[B, T, V]`` tensor never crosses to the device), ``rollout_logprobs``
    and ``action_mask`` (``[B, T]``, aligned the same way; ``logprobs`` is
    zero where the mask is), ``advantages``
    (``[B, 1]``), and the ``[1]``-shaped scalars ``normalizer``, ``lr``,
    ``bias_correction1`` (``1 - beta1^t``) and ``bias_correction2``.
    Outputs: the next state, ``loss``, ``grad_norm`` and ``logprobs``.
    ``loss`` is reported the way PocketRL's ``policy_loss`` reports it (the
    clipped ratio surrogate at ratio 1, ``-sum(adv * corr * mask) / N``); the
    gradient is taken of the log-prob form ``-sum(adv * corr * mask * logp) / N``,
    which has the same gradient.
    """
    if method not in ("actgra", "dense"):
        raise ValueError("method must be 'actgra' or 'dense'")
    tokens = tokens or forward.graph.input[0].name
    logits = logits or forward.graph.output[0].name
    forward = _fix_input_shapes(forward, tokens, batch, seq)
    if simplify is None:
        # An exporter's runtime shape plumbing (Shape -> ... -> Expand of the
        # attention mask) has no gradient rule but is constant once [B, T] is.
        simplify = any(
            n.op_type in ("Shape", "ConstantOfShape", "Range")
            for n in forward.graph.node
        )
    if simplify:
        forward = _simplify_forward(forward)
    shapes = _shape_map(forward)
    _resolve_unknown_shapes(forward, shapes, tokens, batch, seq)
    inits = _initializers(forward)
    frozen_set = set(frozen)
    vocab = int(shapes[logits][-1])
    if tuple(shapes[logits]) != (batch, seq, vocab):
        raise ValueError(
            f"logits {logits!r} must be [batch, seq, vocab], got {shapes[logits]}"
        )

    # Which initializers train, and how.
    gather_tables = {n.input[0] for n in forward.graph.node if n.op_type == "Gather"}
    projected: List[ProjectedLayer] = []
    small: List[str] = []
    seen = set()
    for node in forward.graph.node:
        if node.op_type != "MatMul" or len(node.input) != 2:
            continue
        w = node.input[1]
        t = inits.get(w)
        if t is None or w in frozen_set or len(t.dims) != 2:
            continue
        if t.data_type != onnx.TensorProto.FLOAT:
            raise ValueError(f"trainable weight {w!r} must be float32")
        if w in seen:
            raise ValueError(
                f"weight {w!r} is read by more than one MatMul; tie-break unsupported"
            )
        seen.add(w)
        d_in, d_out = int(t.dims[0]), int(t.dims[1])
        projected.append(
            ProjectedLayer(
                w, node.input[0], node.output[0], d_in, d_out, min(rank, d_in, d_out)
            )
        )
    for t in forward.graph.initializer:
        if (
            t.name not in seen
            and t.name not in frozen_set
            and t.name not in gather_tables
            and len(t.dims) == 1
            and t.data_type == onnx.TensorProto.FLOAT
            and any(t.name in n.input for n in forward.graph.node)
        ):
            small.append(t.name)
    if not projected:
        raise ValueError("no trainable 2-D MatMul weights found")
    for name in small:
        readers = sum(list(n.input).count(name) for n in forward.graph.node)
        if readers > 1:
            raise ValueError(
                f"trainable parameter {name!r} is read {readers} times: probably distinct "
                "parameters an exporter deduplicated because their values were identical "
                "(torch.onnx.export does this); freeze it or export distinct values"
            )
    trainable = [p.weight for p in projected] + small
    forward_nodes = list(forward.graph.node)
    widened: Dict[str, int] = {}
    if matmul_dtype is not None:
        forward_nodes, widened = _lower_matmuls(forward, forward_nodes, matmul_dtype)

    b = qat_graph.GraphBuilder(prefix="prl_")
    # Fixed (non-trainable) initializers of the forward model stay initializers.
    b.initializer.extend(
        t for t in forward.graph.initializer if t.name not in trainable
    )
    b.nodes.extend(forward_nodes)

    # --- Dr. GRPO loss -----------------------------------------------------
    target_ids, rollout_lp, mask, adv = (
        "target_ids",
        "rollout_logprobs",
        "action_mask",
        "advantages",
    )
    normalizer, lr, bc1, bc2 = (
        "normalizer",
        "lr",
        "bias_correction1",
        "bias_correction2",
    )
    # Not differentiated: target_ids is data, so the one-hot is a constant of
    # the backward.
    onehot = b.op(
        "OneHot",
        [target_ids, _i64(b, [vocab]), b.const(np.array([0.0, 1.0], np.float32))],
        "target_onehot",
        axis=-1,
    )
    logprob_start = len(b.nodes)
    logsm = b.op("LogSoftmax", [logits], "logsoftmax", axis=-1)
    lp_all = b.op("Mul", [logsm, onehot], "picked")
    picked = b.op("ReduceSum", [lp_all, _i64(b, [-1])], "picked_sum", keepdims=0)
    logprobs = b.op("Mul", [picked, mask], "logprobs")
    logprob_nodes = b.nodes[logprob_start:]
    # Detached importance correction (not part of the differentiated slice).
    drift = b.op("Sub", [logprobs, rollout_lp], "drift")
    drift = b.op("Clip", [drift, b.const(-20.0), b.const(20.0)], "drift_clip")
    correction = b.op(
        "Min", [b.op("Exp", [drift], "ratio"), b.const(2.0)], "correction"
    )
    weight = b.mul(b.mul(correction, mask), adv)  # [B, T]
    loss_nodes_start = len(b.nodes)
    weighted = b.mul(logprobs, weight)
    total = b.op("ReduceSum", [weighted], "total", keepdims=1)  # [1, 1]
    total = b.op("Reshape", [total, _i64(b, [1])], "total_1")
    # The differentiated objective: -sum(adv * corr * mask * logp) / N.
    surrogate = b.op(
        "Div", [b.op("Neg", [total], "neg_total"), normalizer], "surrogate"
    )
    loss_nodes = b.nodes[loss_nodes_start:]
    # The reported loss, in PocketRL's ratio form: its clipped surrogate at
    # ratio = exp(logp - stopgrad(logp)) = 1 is -sum(adv * corr * mask) / N.
    # Same gradient as ``surrogate``, and comparable with PocketRL's logs.
    ratio_total = b.op("ReduceSum", [weight], "ratio_total", keepdims=1)
    ratio_total = b.op("Reshape", [ratio_total, _i64(b, [1])], "ratio_total_1")
    loss = b.op("Div", [b.op("Neg", [ratio_total], "neg_ratio"), normalizer], "loss")

    # --- Backward ----------------------------------------------------------
    # Differentiate only nodes downstream of a trainable parameter: a Gather
    # over a frozen embedding table, the detached correction, etc. stay out.
    grad_tensors = set(trainable)
    slice_nodes: List[onnx.NodeProto] = []
    for node in forward_nodes:
        if any(i in grad_tensors for i in node.input):
            slice_nodes.append(node)
            grad_tensors.update(node.output)
    slice_nodes += logprob_nodes + loss_nodes

    all_shapes: Dict[str, Sequence[Union[int, str]]] = dict(shapes)
    all_shapes.update(
        {
            target_ids: (batch, seq),
            onehot: (batch, seq, vocab),
            rollout_lp: (batch, seq),
            mask: (batch, seq),
            adv: (batch, 1),
            normalizer: (1,),
        }
    )
    tmp = _model_from(
        b,
        extra_inputs={
            tokens: ((batch, seq), onnx.TensorProto.INT64),
            target_ids: ((batch, seq), onnx.TensorProto.INT64),
            rollout_lp: ((batch, seq), onnx.TensorProto.FLOAT),
            mask: ((batch, seq), onnx.TensorProto.FLOAT),
            adv: ((batch, 1), onnx.TensorProto.FLOAT),
            normalizer: ((1,), onnx.TensorProto.FLOAT),
            **{t: (tuple(inits[t].dims), onnx.TensorProto.FLOAT) for t in trainable},
        },
        outputs=[(surrogate, (1,))],
        weights=False,
    )
    for name, shape in _shape_map(tmp).items():
        # Keep shapes already resolved concretely (see _resolve_unknown_shapes).
        all_shapes.setdefault(name, shape)

    if loss_scale <= 0:
        raise ValueError("loss_scale must be positive")
    seed = b.const(np.full((1,), loss_scale, np.float32), "dloss")
    if method == "actgra":
        targets = [p.y for p in projected] + small
    else:
        targets = list(trainable)
    grads = graph_grad.build_backward(
        b,
        slice_nodes,
        all_shapes,
        {surrogate: seed},
        targets,
        rules=_gradient_rules(widened),
    )

    # Gradients in the layout the optimizer consumes.
    opt_grads: Dict[str, str] = {}
    for p in projected:
        if method == "actgra":
            x2 = b.op("Reshape", [p.x, _i64(b, [-1, p.d_in])], "x2")
            dy2 = b.op("Reshape", [grads[p.y], _i64(b, [-1, p.d_out])], "dy2")
            xq = b.matmul(x2, b.transpose(p.basis, [1, 0]))  # [N, r]
            opt_grads[p.weight] = b.matmul(b.transpose(dy2, [1, 0]), xq)  # [d_out, r]
        else:
            opt_grads[p.weight] = grads[p.weight]  # [d_in, d_out]
    for s in small:
        opt_grads[s] = grads[s]
    if loss_scale != 1.0:
        inv_scale = b.const(1.0 / loss_scale, "inv_loss_scale")
        opt_grads = {k: b.mul(g, inv_scale) for k, g in opt_grads.items()}

    # Global-norm clip over everything that trains.
    # One Concat + ReduceSum rather than a chain of scalar Adds: OpenVINO's GPU
    # plugin fuses a long Add chain into a single kernel, which fails to build
    # (CL_BUILD_PROGRAM_FAILURE) at Qwen2.5-0.5B's 289 trainable tensors.
    sq = [
        b.op(
            "Reshape",
            [b.op("ReduceSum", [b.mul(g, g)], "sq", keepdims=0), _i64(b, [1])],
            "sq_1",
        )
        for g in opt_grads.values()
    ]
    acc = b.op(
        "ReduceSum", [b.op("Concat", sq, "sq_all", axis=0)], "sq_total", keepdims=0
    )
    grad_norm = b.op("Reshape", [b.sqrt(acc), _i64(b, [1])], "grad_norm")
    clip = b.op(
        "Min",
        [
            b.const(np.ones(1, np.float32)),
            b.div(
                b.const(float(max_grad_norm)), b.op("Max", [grad_norm, b.const(1e-12)])
            ),
        ],
        "clip",
    )

    beta1, beta2 = BETAS
    c_b1, c_b2 = b.const(beta1, "beta1"), b.const(beta2, "beta2")
    c_1b1, c_1b2 = (
        b.const(1 - beta1, "one_minus_beta1"),
        b.const(1 - beta2, "one_minus_beta2"),
    )
    eps = b.const(EPSILON, "eps")

    state: Dict[str, str] = {}
    state_shapes: Dict[str, Tuple[int, ...]] = {}
    outputs: Dict[str, str] = {
        "loss": loss,
        "grad_norm": grad_norm,
        "logprobs": logprobs,
    }

    def adam_moments(g: str, m: str, v_in: str, row_wise: bool) -> Tuple[str, str, str]:
        m_next = b.add(b.mul(c_b1, m), b.mul(c_1b1, g))
        g2 = b.mul(g, g)
        if row_wise:
            g2 = b.op("ReduceMean", [g2], "rowmean", axes=[1], keepdims=1)
        v_next = b.add(b.mul(c_b2, v_in), b.mul(c_1b2, g2))
        normalized = b.div(b.div(m_next, bc1), b.add(b.sqrt(b.div(v_next, bc2)), eps))
        return normalized, m_next, v_next

    for p in projected:
        g = b.mul(opt_grads[p.weight], clip)
        if method == "actgra":
            normalized, m_next, v_next = adam_moments(
                g, p.momentum, p.variance, row_wise=True
            )
            scale = b.mul(lr, b.const(-math.sqrt(p.d_in / p.rank), "lift_scale"))
            update = b.mul(normalized, scale)  # [d_out, r]
            # (update @ Q)^T written as Q^T @ update^T: transposing the small
            # [r, d_in] / [d_out, r] operands (which runtimes fold into the GEMM)
            # instead of the dense [d_out, d_in] product. On OpenVINO GPU the
            # dense transpose ran a reference permute kernel and was ~60% of
            # a Qwen2.5-0.5B update.
            delta = b.matmul(
                b.transpose(p.basis, [1, 0]), b.transpose(update, [1, 0])
            )  # [d_in, d_out]
            state_shapes[p.momentum] = (p.d_out, p.rank)
            state_shapes[p.variance] = (p.d_out, 1)
        else:
            normalized, m_next, v_next = adam_moments(
                g, p.momentum, p.variance, row_wise=False
            )
            delta = b.mul(normalized, b.op("Neg", [lr]))
            state_shapes[p.momentum] = (p.d_in, p.d_out)
            state_shapes[p.variance] = (p.d_in, p.d_out)
        w_next = b.add(p.weight, delta)
        state[p.weight], state[p.momentum], state[p.variance] = w_next, m_next, v_next
        state_shapes[p.weight] = (p.d_in, p.d_out)
    for s in small:
        g = b.mul(opt_grads[s], clip)
        m_name, v_name = f"{s}.adam_m", f"{s}.adam_v"
        normalized, m_next, v_next = adam_moments(g, m_name, v_name, row_wise=False)
        state[s] = b.add(s, b.mul(normalized, b.op("Neg", [lr])))
        state[m_name], state[v_name] = m_next, v_next
        dims = tuple(int(d) for d in inits[s].dims)
        state_shapes[s] = state_shapes[m_name] = state_shapes[v_name] = dims

    # Name every state output after its input so drivers can close the loop by name.
    renamed: Dict[str, str] = {}
    for name, out in state.items():
        renamed[name] = b.op("Identity", [out], hint=f"{name}.next")
    state = renamed
    if emit_gradients:
        for name, g in opt_grads.items():
            outputs[f"grad:{name}"] = b.op("Identity", [g], hint=f"{name}.grad")

    inputs: Dict[str, Tuple[Tuple, int]] = {
        tokens: ((batch, seq), onnx.TensorProto.INT64),
        target_ids: ((batch, seq), onnx.TensorProto.INT64),
        rollout_lp: ((batch, seq), onnx.TensorProto.FLOAT),
        mask: ((batch, seq), onnx.TensorProto.FLOAT),
        adv: ((batch, 1), onnx.TensorProto.FLOAT),
        normalizer: ((1,), onnx.TensorProto.FLOAT),
        lr: ((1,), onnx.TensorProto.FLOAT),
        bc1: ((1,), onnx.TensorProto.FLOAT),
        bc2: ((1,), onnx.TensorProto.FLOAT),
    }
    if method == "actgra":
        for p in projected:
            inputs[p.basis] = ((p.rank, p.d_in), onnx.TensorProto.FLOAT)
    for name, shape in state_shapes.items():
        inputs[name] = (shape, onnx.TensorProto.FLOAT)

    out_list = [(o, state_shapes[n]) for n, o in state.items()]
    out_list += [(loss, (1,)), (grad_norm, (1,)), (logprobs, (batch, seq))]
    if emit_gradients:
        for p in projected:
            shape = (p.d_out, p.rank) if method == "actgra" else (p.d_in, p.d_out)
            out_list.append((outputs[f"grad:{p.weight}"], shape))
        for s in small:
            out_list.append((outputs[f"grad:{s}"], state_shapes[s]))
    keep = [o for o, _ in out_list]
    b.nodes[:] = _prune(b.nodes, keep)
    model = _model_from(
        b, extra_inputs=inputs, outputs=out_list, name=f"pocketrl_{method}_step"
    )
    _fold_transposed_matmuls(model)
    used = {i for n in model.graph.node for i in n.input}
    kept_inits = [t for t in model.graph.initializer if t.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_inits)
    onnx.checker.check_model(_skeleton(model))
    return PolicyStep(
        model=model,
        method=method,
        projected=projected,
        small=small,
        state=state,
        state_shapes=state_shapes,
        tokens=tokens,
        batch=batch,
        seq=seq,
        vocab=vocab,
        outputs=outputs,
    )


def _i64(b: qat_graph.GraphBuilder, values: Sequence[int]) -> str:
    name = b.name("i64")
    b.initializer.append(
        onnx.numpy_helper.from_array(np.asarray(values, np.int64), name)
    )
    return name


def _model_from(
    b: qat_graph.GraphBuilder,
    *,
    extra_inputs: Dict[str, Tuple[Tuple, int]],
    outputs: Sequence[Tuple[str, Optional[Tuple]]],
    name: str = "pocketrl",
    weights: bool = True,
) -> onnx.ModelProto:
    """Wraps ``b`` into a model. ``weights=False`` builds a skeleton (see
    :func:`_skeleton`) directly, without first copying the large tensors."""
    inputs = [
        onnx.helper.make_tensor_value_info(n, et, list(shape))
        for n, (shape, et) in extra_inputs.items()
    ]
    initializer = list(b.initializer)
    if not weights:
        initializer = [t for t in b.initializer if not _is_large(t)]
        inputs += [
            onnx.helper.make_tensor_value_info(t.name, t.data_type, list(t.dims))
            for t in b.initializer
            if _is_large(t)
        ]
    outs = [
        onnx.helper.make_tensor_value_info(
            n, onnx.TensorProto.FLOAT, None if s is None else list(s)
        )
        for n, s in outputs
    ]
    # Large tensors are attached after inlining: the inliner serializes the
    # whole model, which fails past 2 GiB, and never needs their values.
    large = [t for t in initializer if _is_large(t)]
    graph = onnx.helper.make_graph(
        list(b.nodes),
        name,
        inputs,
        outs,
        initializer=[t for t in initializer if not _is_large(t)],
    )
    opsets = [onnx.helper.make_opsetid("", _OPSET)]
    if b.functions:
        opsets += [
            onnx.helper.make_opsetid(d, 1)
            for d in sorted({f.domain for f in b.functions})
        ]
    model = onnx.helper.make_model(
        graph, opset_imports=opsets, functions=list(b.functions)
    )
    model.ir_version = _IR_VERSION
    if b.functions:
        model = onnx.inliner.inline_local_functions(model)
        # A call can take an input its body never reads; once inlined, that
        # input's producer is dead (46 backward nodes on a 4-layer Qwen2).
        live = _prune(model.graph.node, [o.name for o in model.graph.output])
        del model.graph.node[:]
        model.graph.node.extend(live)
        # Every call is inlined: drop the function bodies and their domains'
        # opset imports, which runtimes that do not know the domain (tinygrad)
        # refuse even when nothing uses it.
        used = {n.domain for n in model.graph.node}
        opsets = [o for o in model.opset_import if o.domain in used or not o.domain]
        del model.opset_import[:]
        model.opset_import.extend(opsets)
        del model.functions[:]
    model.graph.initializer.extend(large)
    return model


# --------------------------------------------------------------------------
# Basis fitting
# --------------------------------------------------------------------------


def build_calibration_model(
    forward: onnx.ModelProto, step: PolicyStep
) -> onnx.ModelProto:
    """The forward model with every projected layer's input activation as an
    extra output, so the host can sketch it for :func:`refit_basis`."""
    model = _fix_input_shapes(forward, step.tokens, step.batch, step.seq)
    existing = {o.name for o in model.graph.output}
    for p in step.projected:
        if p.x not in existing:
            # Rank left unstated: no shape field at all, not a rank-0 one.
            vi = onnx.helper.make_tensor_value_info(p.x, onnx.TensorProto.FLOAT, None)
            vi.type.tensor_type.ClearField("shape")
            model.graph.output.append(vi)
            existing.add(p.x)
    return model


class ActivationSketch:
    """``omega @ X`` accumulated over calibration tokens, ``omega ~ N(0, 1)``
    of shape ``[rank, tokens]`` -- PocketRL's ``_ActivationSketch``."""

    def __init__(self, rank: int, width: int, seed: int) -> None:
        self.value = np.zeros((rank, width), np.float64)
        self.seed = seed
        self.tokens = 0
        self.sequences = 0

    def add(self, activations: np.ndarray) -> None:
        x = np.asarray(activations, np.float64).reshape(-1, activations.shape[-1])
        x = x[np.abs(x).max(axis=-1) > 0]
        if x.shape[0] == 0:
            return
        self.sequences += 1
        rng = np.random.default_rng(
            (self.seed + 65537 * self.sequences) & 0x7FFFFFFFFFFFFFFF
        )
        omega = rng.standard_normal((self.value.shape[0], x.shape[0]))
        self.value += omega @ x
        self.tokens += x.shape[0]


def refit_basis(
    sketch: np.ndarray,
    tokens: int,
    seed: int,
    old_basis: Optional[np.ndarray] = None,
    momentum: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """QR-fits a ``[rank, width]`` orthonormal basis to an activation sketch
    and transports ``momentum`` (``[d_out, rank]``) from ``old_basis`` into it.

    Same procedure as PocketRL's ``_ProjectedLinear.refit``: scale by
    ``1/sqrt(tokens)``, add a tiny ±``1e-3 * mean_row_norm / sqrt(width)``
    jitter so the QR stays well conditioned, take ``Q`` of ``sketchᵀ`` with
    the signs fixed so ``diag(R) >= 0``.
    """
    sketch = np.asarray(sketch, np.float64) / math.sqrt(max(tokens, 1))
    rank, width = sketch.shape
    rng = np.random.default_rng((seed + 7919) & 0x7FFFFFFFFFFFFFFF)
    signs = np.where(rng.integers(0, 2, sketch.shape) > 0, 1.0, -1.0) / math.sqrt(width)
    mean_norm = max(float(np.linalg.norm(sketch, axis=1).mean()), 1e-6)
    sketch = sketch + signs * (1e-3 * mean_norm)
    q, r = np.linalg.qr(sketch.T, mode="reduced")
    diag = np.sign(np.diag(r))
    diag[diag == 0] = 1
    basis = (q * diag).T.astype(np.float32)
    moved = None
    if momentum is not None and old_basis is not None:
        moved = (
            momentum.astype(np.float64)
            @ (old_basis.astype(np.float64) @ basis.T.astype(np.float64))
        ).astype(np.float32)
    return basis, moved


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def _session(
    model: onnx.ModelProto,
    providers: Optional[Sequence] = None,
    external: Optional[Sequence[onnx.TensorProto]] = None,
):
    """A ``run(feeds, names=None)`` callable for ``model``.

    ``external``: tensors that ``model`` declares as graph inputs but that are
    really constant weights held elsewhere (by the caller's original model).
    They are written to an external data file straight from those protos, so
    a big model's weights are never copied into a second ModelProto."""
    try:
        import onnxruntime as ort
    except ImportError:  # pragma: no cover - exercised only without ORT
        from onnx.reference import ReferenceEvaluator

        ref = ReferenceEvaluator(model)
        return lambda feeds, names=None: ref.run(names, feeds)
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    providers = list(providers or ["CPUExecutionProvider"])
    # Not model.ByteSize(): protobuf raises EncodeError past 2 GiB instead of
    # answering. Initializer payloads are what make a model big.
    small_enough = (
        sum(_tensor_nbytes(t) for t in model.graph.initializer) <= _PROTO_LIMIT
    )
    if small_enough and not external:
        sess = ort.InferenceSession(
            model.SerializeToString(), opts, providers=providers
        )
        return lambda feeds, names=None: sess.run(names, feeds)
    # Too big to serialize: write it out with external data and load by path.
    import tempfile

    tmp = tempfile.TemporaryDirectory(prefix="pocketrl_")
    path = _save_external(model, tmp.name, external)
    sess = ort.InferenceSession(path, opts, providers=providers)

    def run(feeds, names=None, _keep=tmp):  # _keep: the files outlive the session
        return sess.run(names, feeds)

    return run


def _save_external(
    model: onnx.ModelProto,
    directory: str,
    external: Optional[Sequence[onnx.TensorProto]] = None,
) -> str:
    """Saves ``model`` with its large tensors in one external data file,
    writing them one at a time. ``onnx.save(..., save_as_external_data=True)``
    rewrites the proto it is given, so it would need a full copy first -- one
    more copy of every weight -- to leave ``model`` intact."""
    data_name = "model.onnx.data"
    shell = _skeleton(model)
    tensors = [t for t in model.graph.initializer if _is_large(t)] + list(
        external or []
    )
    lifted = {t.name for t in tensors}
    kept_inputs = [i for i in shell.graph.input if i.name not in lifted]
    del shell.graph.input[:]
    shell.graph.input.extend(kept_inputs)
    offset = 0
    with open(os.path.join(directory, data_name), "wb") as data:
        for t in tensors:
            payload = (
                t.raw_data
                if t.HasField("raw_data")
                else onnx.numpy_helper.to_array(t).tobytes()
            )
            data.write(payload)
            stub = onnx.TensorProto(name=t.name, data_type=t.data_type, dims=t.dims)
            stub.data_location = onnx.TensorProto.EXTERNAL
            for key, value in (
                ("location", data_name),
                ("offset", str(offset)),
                ("length", str(len(payload))),
            ):
                entry = stub.external_data.add()
                entry.key, entry.value = key, value
            shell.graph.initializer.append(stub)
            offset += len(payload)
            pad = -offset % 4096  # keep every tensor page-aligned for mmap
            data.write(b"\0" * pad)
            offset += pad
    path = os.path.join(directory, "model.onnx")
    with open(path, "wb") as f:
        f.write(shell.SerializeToString())
    return path


class _HostRunner:
    """Weights and optimizer state as numpy arrays, fed to ORT every call."""

    def __init__(self, step_model, forward_model, frozen_large, state, providers):
        self._state: Dict[str, np.ndarray] = state
        self._fixed: Dict[str, np.ndarray] = {}
        self._pending: Dict[str, np.ndarray] = {}
        self._run_step = _session(step_model, providers)
        self._step_outputs = [o.name for o in step_model.graph.output]
        self._run_forward = _session(forward_model, providers, external=frozen_large)
        self._fwd_outputs = [o.name for o in forward_model.graph.output]
        self._fwd_params = [
            i.name for i in forward_model.graph.input if i.name in state
        ]

    def __getitem__(self, name: str) -> np.ndarray:
        return self._state[name]

    def __setitem__(self, name: str, value: np.ndarray) -> None:
        self._state[name] = np.ascontiguousarray(value, np.float32)

    def keys(self):
        return self._state.keys()

    def set_fixed(self, name: str, value: np.ndarray) -> None:
        self._fixed[name] = np.ascontiguousarray(value, np.float32)

    def step(
        self, feeds: Dict[str, np.ndarray], state_outputs: Dict[str, str]
    ) -> Dict[str, np.ndarray]:
        values = dict(
            zip(
                self._step_outputs,
                self._run_step({**feeds, **self._fixed, **self._state}),
            )
        )
        self._pending = {name: values.pop(out) for name, out in state_outputs.items()}
        return values

    def commit(self) -> None:
        """Makes the last :meth:`step`'s next state current."""
        self._state.update(self._pending)
        self._pending = {}

    def forward(self, feeds: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        params = {n: self._state[n] for n in self._fwd_params}
        return dict(zip(self._fwd_outputs, self._run_forward({**feeds, **params})))


def _inplace_hazards(
    model: onnx.ModelProto, state_outputs: Dict[str, str]
) -> List[str]:
    """For updating each state tensor in place (one buffer bound as both the
    input ``s`` and the output ``o``): the nodes that read ``s`` but are not
    ancestors of ``o``'s producer. Such a reader could run after the new
    value has overwritten the buffer. An empty list means every read of
    every state tensor precedes its write in any schedule that respects the
    graph's dependencies. In the step graph that holds by construction: every
    weight read is upstream of the global gradient norm, which every write
    depends on.

    Ancestor sets are Python ints used as bitsets over the (topologically
    ordered) node list."""
    nodes = list(model.graph.node)
    producer: Dict[str, int] = {}
    consumers: Dict[str, List[int]] = {}
    ancestors: List[int] = []
    for i, node in enumerate(nodes):
        bits = 0
        for name in node.input:
            readers = consumers.setdefault(name, [])
            if not readers or readers[-1] != i:  # Mul(w, w) reads w once
                readers.append(i)
            p = producer.get(name)
            if p is not None:
                bits |= ancestors[p] | (1 << p)
        ancestors.append(bits)
        for name in node.output:
            producer[name] = i
    hazards = []
    for s, o in state_outputs.items():
        w = producer.get(o)
        if w is None:
            hazards.append(f"{o!r} (next {s!r}) has no producer")
            continue
        before = ancestors[w] | (1 << w)
        for c in consumers.get(s, []):
            if not (before >> c) & 1:
                hazards.append(
                    f"{nodes[c].op_type} {nodes[c].output[0]!r} reads {s!r} "
                    f"but is not upstream of its update {o!r}"
                )
    return hazards


def _keep_matmul_weights_constant(
    shell: onnx.ModelProto, consts: Sequence[onnx.TensorProto]
) -> List[str]:
    """In ``shell`` (a skeleton, where ``consts`` are graph inputs), turns
    each of ``consts`` that some ``MatMul`` reads as its weight (input 1)
    back into an initializer, in place. Returns the names still read as
    inputs (shared with the forward model).

    OpenVINO's GPU plugin lowers a MatMul whose weight is a runtime input to
    a FullyConnected that repacks the weight on every run. For Qwen2.5-0.5B's
    ``lm_head`` that took 0.25 s per update on its reference permute kernel.
    Compiled in as a constant, the weight is repacked once: about 0.8 GB more
    device memory, 0.44 s instead of 0.70 s per update on the B60. Other
    large constants (the embedding table read by ``Gather``) stay shared."""
    weights = {n.input[1] for n in shell.graph.node if n.op_type == "MatMul"}
    keep = [t for t in consts if t.name in weights]
    names = {t.name for t in keep}
    inputs = [i for i in shell.graph.input if i.name not in names]
    del shell.graph.input[:]
    shell.graph.input.extend(inputs)
    shell.graph.initializer.extend(keep)
    return [t.name for t in consts if t.name not in names]


class _OpenVINORunner:
    """Weights, optimizer state and bases stay in device memory between
    updates. Only the per-step batch goes in, and only
    ``loss``/``grad_norm``/``logprobs`` (and the calibration activations a
    refit asks for) come out; state crosses to the host only when read
    through ``runner[name]``. On a device without a remote context (CPU) the
    buffers are host tensors bound the same way.

    Each state tensor has two device buffers by default: an update reads one
    and writes the next state into the other, then they swap. With
    ``inplace=True`` it has one, bound as both input and output, which saves
    a full copy of the trainable weights and optimizer state;
    :func:`_inplace_hazards` must find nothing. The frozen weights (and any
    other large constant) are graph inputs of both compiled models, bound to
    one shared device buffer, not constants each model keeps its own copy of."""

    def __init__(
        self,
        step_model,
        forward_model,
        frozen_large,
        state,
        state_outputs,
        device,
        config,
        inplace=False,
    ):
        import tempfile

        import openvino as ov

        self._ov = ov
        core = ov.Core()
        config = dict(config or {})
        # OpenVINO's default runs float32 graphs in float16 (GPU) or bfloat16
        # (CPUs with AMX/AVX512-BF16), which wrecks Adam's second moment and
        # epsilon. Low precision is opted into per MatMul (``matmul_dtype``).
        config.setdefault("INFERENCE_PRECISION_HINT", "f32")
        if inplace:
            hazards = _inplace_hazards(step_model, state_outputs)
            if hazards:
                raise ValueError(
                    "in-place state is unsafe for this step graph: "
                    + "; ".join(hazards[:5])
                )
        # Large constants as inputs: the step graph's (frozen weights the
        # step graph keeps as initializers) and the forward's (lifted by
        # _skeleton already). Both models bind the same buffer per name.
        step_consts = [t for t in step_model.graph.initializer if _is_large(t)]
        step_shell = _skeleton(step_model)
        step_inputs = _keep_matmul_weights_constant(step_shell, step_consts)
        self._tmp = tempfile.TemporaryDirectory(prefix="pocketrl_ov_")
        paths = []
        for sub, model in (("step", step_shell), ("forward", forward_model)):
            directory = os.path.join(self._tmp.name, sub)
            os.mkdir(directory)
            paths.append(_save_external(model, directory))
        del step_shell
        self._step = core.compile_model(paths[0], device, config).create_infer_request()
        self._fwd = core.compile_model(paths[1], device, config).create_infer_request()
        self._step_outputs = [o.name for o in step_model.graph.output]
        self._fwd_outputs = [o.name for o in forward_model.graph.output]
        self._fwd_params = [
            i.name for i in forward_model.graph.input if i.name in state
        ]
        try:
            self._context = core.get_default_context(device)
        except RuntimeError:  # CPU: no remote context, host tensors instead
            self._context = None
        self._state_outputs = dict(state_outputs)
        self._owned: List[np.ndarray] = []
        self._cur = {n: self._alloc(a, owned=True) for n, a in state.items()}
        self._next = (
            self._cur
            if inplace
            else {
                n: self._alloc(np.zeros_like(a), upload=False, owned=True)
                for n, a in state.items()
            }
        )
        self.inplace = inplace
        self._fixed: Dict[str, object] = {}
        self._consts: Dict[str, object] = {}
        bound = set(step_inputs) | {t.name for t in frozen_large}
        for t in list(frozen_large) + step_consts:
            if t.name in bound and t.name not in self._consts:
                self._consts[t.name] = self._alloc(
                    onnx.numpy_helper.to_array(t), owned=True
                )
        self._step_consts = step_inputs
        self._fwd_consts = [t.name for t in frozen_large]

    def _alloc(self, value: np.ndarray, upload: bool = True, owned: bool = False):
        """A device buffer holding ``value``. ``owned``: nobody else holds
        ``value``, so on CPU the buffer can be the array itself, not a copy
        (it is kept alive in ``self._owned``)."""
        ov = self._ov
        # np.asarray, not np.ascontiguousarray: that one turns a 0-d scalar
        # into shape (1,), which a [] input rejects.
        value = np.asarray(
            value, value.dtype if value.dtype != np.float64 else np.float32
        )
        if not value.flags.c_contiguous:
            value = value.copy()
        if self._context is None:
            if owned and value.flags.writeable:  # to_array may give a read-only view
                self._owned.append(value)
                return ov.Tensor(value, shared_memory=True)
            return ov.Tensor(value)  # copies: the tensor owns its memory
        # A view for the upload; OpenVINO refuses to share a read-only array.
        host = ov.Tensor(value, shared_memory=bool(value.flags.writeable))
        tensor = self._context.create_tensor(
            host.get_element_type(), ov.Shape(list(value.shape)), {}
        )
        if upload:
            tensor.copy_from(host)
        return tensor

    def __getitem__(self, name: str) -> np.ndarray:
        tensor = self._cur[name]
        if self._context is None:
            return tensor.data.copy()
        host = self._ov.Tensor(self._ov.Type.f32, tensor.get_shape())
        tensor.copy_to(host)
        return host.data.copy()

    def __setitem__(self, name: str, value: np.ndarray) -> None:
        self._cur[name] = self._alloc(value)

    def keys(self):
        return self._cur.keys()

    def set_fixed(self, name: str, value: np.ndarray) -> None:
        self._fixed[name] = self._alloc(value)

    def _bind(self, request, feeds):
        for name, value in feeds.items():
            request.set_tensor(name, self._ov.Tensor(np.ascontiguousarray(value)))

    def step(
        self, feeds: Dict[str, np.ndarray], state_outputs: Dict[str, str]
    ) -> Dict[str, np.ndarray]:
        req = self._step
        self._bind(req, feeds)
        for name in self._step_consts:
            req.set_tensor(name, self._consts[name])
        for name, tensor in {**self._fixed, **self._cur}.items():
            req.set_tensor(name, tensor)
        for name, out in state_outputs.items():
            req.set_tensor(out, self._next[name])
        req.start_async()
        req.wait()
        skip = set(state_outputs.values())
        return {
            o: req.get_tensor(o).data.copy()
            for o in self._step_outputs
            if o not in skip
        }

    def commit(self) -> None:
        """Makes the last :meth:`step`'s next state current (swaps buffers;
        nothing to do in place)."""
        if not self.inplace:
            self._cur, self._next = self._next, self._cur

    def forward(self, feeds: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        req = self._fwd
        self._bind(req, feeds)
        for name in self._fwd_consts:
            req.set_tensor(name, self._consts[name])
        for name in self._fwd_params:
            req.set_tensor(name, self._cur[name])
        req.start_async()
        req.wait()
        return {o: req.get_tensor(o).data.copy() for o in self._fwd_outputs}


def _tinygrad_ops(onnx_ops):
    """tinygrad's ONNX op table with fixes the step graphs need: ``Gather``
    whose indices are a constant of rank > 1 (an HF export's attention mask
    path) crashes its constant-index fast path, which expects a flat list."""
    from tinygrad import Tensor

    gather = onnx_ops["Gather"]

    def Gather(x, indices, axis=0):
        if isinstance(indices, list) and indices and isinstance(indices[0], list):
            indices = Tensor(indices, device=x.device)
        return gather(x, indices, axis)

    concat = onnx_ops["Concat"]

    def Concat(*xs, axis):
        # The step's global-norm Concat has one input per trainable tensor
        # (289 at Qwen2.5-0.5B). tinygrad fuses it with every producer into one
        # kernel, which Intel's OpenCL compiler fails to build, and unfused it
        # would still exceed the driver's 2 KB kernel-argument limit. Materialize
        # the inputs and concatenate in groups of 32.
        if len(xs) <= 32:
            return concat(*xs, axis=axis)
        xs = [x.contiguous() for x in xs]
        while len(xs) > 32:
            xs = [
                concat(*xs[i : i + 32], axis=axis).contiguous()
                for i in range(0, len(xs), 32)
            ]
        return concat(*xs, axis=axis)

    return {**onnx_ops, "Gather": Gather, "Concat": Concat}


class _TinygradRunner:
    """Runs both graphs with tinygrad on ``device`` (its device names:
    ``"CPU"``, ``"CL"`` for OpenCL, ``"METAL"``, ...), each jitted with
    :class:`tinygrad.TinyJit` so later calls replay the compiled kernels.

    Weights, optimizer state, bases and the frozen large constants are device
    tensors captured by the jitted functions; each update writes the next
    state into the same buffers with ``Tensor.assign``. tinygrad orders the
    graph's reads of a buffer before the assign that overwrites it, so this
    is in place like ``_OpenVINORunner(inplace=True)``: one buffer per state
    tensor, and a nonfinite update has already overwritten the state.
    Host writes (``runner[name] = ...``, :meth:`set_fixed`) also assign into
    the existing buffer, which the captured kernels keep reading."""

    inplace = True

    def __init__(
        self, step_model, forward_model, frozen_large, state, state_outputs, device
    ):
        import tempfile

        from tinygrad import Tensor, TinyJit
        from tinygrad.helpers import Context
        from tinygrad.nn.onnx import OnnxRunner

        self._Tensor = Tensor
        self._TinyJit = TinyJit
        # OnnxRunner and the ops put new tensors on the default device.
        self._device = lambda: Context(DEV=device.upper())
        step_consts = [t for t in step_model.graph.initializer if _is_large(t)]
        # Large constants become inputs, bound to one device tensor per name.
        step_shell = _skeleton(step_model)
        runners = []
        with self._device(), tempfile.TemporaryDirectory(prefix="pocketrl_tg_") as tmp:
            for sub, model in (("step", step_shell), ("forward", forward_model)):
                directory = os.path.join(tmp, sub)
                os.mkdir(directory)
                runner = OnnxRunner(_save_external(model, directory))
                runner.onnx_ops = _tinygrad_ops(runner.onnx_ops)
                runners.append(runner)
        del step_shell
        self._step, self._fwd = runners
        self._state = {n: self._upload(a) for n, a in state.items()}
        self._fixed: Dict[str, Any] = {}
        self._consts = {
            t.name: self._upload(onnx.numpy_helper.to_array(t))
            for t in list(frozen_large) + step_consts
        }
        self._step_consts = [t.name for t in step_consts]
        self._fwd_consts = [t.name for t in frozen_large]
        self._state_outputs = dict(state_outputs)
        skip = set(state_outputs.values())
        self._step_outputs = [
            o.name for o in step_model.graph.output if o.name not in skip
        ]
        self._fwd_outputs = [o.name for o in forward_model.graph.output]
        self._fwd_params = [
            i.name for i in forward_model.graph.input if i.name in state
        ]
        self._run_step = TinyJit(self._step_body)
        self._run_forward = TinyJit(self._forward_body)

    def _step_body(self, **feeds):
        consts = {n: self._consts[n] for n in self._step_consts}
        out = self._step({**feeds, **consts, **self._fixed, **self._state})
        for name, o in self._state_outputs.items():
            self._state[name].assign(out[o])
        values = [out[o] for o in self._step_outputs]
        self._Tensor.realize(*values, *self._state.values())
        return values

    def _forward_body(self, **feeds):
        consts = {n: self._consts[n] for n in self._fwd_consts}
        params = {n: self._state[n] for n in self._fwd_params}
        out = self._fwd({**feeds, **consts, **params})
        values = [out[o] for o in self._fwd_outputs]
        self._Tensor.realize(*values)
        return values

    def _upload(self, value: np.ndarray):
        value = np.asarray(value)
        if value.dtype == np.float64:
            value = value.astype(np.float32)
        if not value.flags.writeable:
            # tinygrad's OpenCL copy-in re-buffers a source that is not
            # 16-byte aligned through ctypes, which needs a writable buffer;
            # onnx.numpy_helper.to_array can return read-only views.
            value = value.copy()
        with self._device():
            return self._Tensor(
                np.ascontiguousarray(value) if value.ndim else value
            ).realize()

    def __getitem__(self, name: str) -> np.ndarray:
        return self._state[name].numpy().copy()

    def __setitem__(self, name: str, value: np.ndarray) -> None:
        self._state[name].assign(self._upload(np.asarray(value, np.float32))).realize()

    def keys(self):
        return self._state.keys()

    def set_fixed(self, name: str, value: np.ndarray) -> None:
        value = self._upload(np.asarray(value, np.float32))
        if name in self._fixed:
            self._fixed[name].assign(value).realize()
        else:
            # A new buffer the captured kernels do not know: capture again.
            self._fixed[name] = value
            self._run_step = self._TinyJit(self._step_body)

    def _feeds(self, feeds: Dict[str, np.ndarray]):
        return {k: self._upload(v) for k, v in feeds.items()}

    def step(
        self, feeds: Dict[str, np.ndarray], state_outputs: Dict[str, str]
    ) -> Dict[str, np.ndarray]:
        assert state_outputs == self._state_outputs
        with self._device():
            values = self._run_step(**self._feeds(feeds))
        # Copies: a replay reuses the jit's output buffers.
        return {o: v.numpy().copy() for o, v in zip(self._step_outputs, values)}

    def commit(self) -> None:
        """Nothing to do: :meth:`step` updated the state in place."""

    def forward(self, feeds: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        with self._device():
            values = self._run_forward(**self._feeds(feeds))
        return {o: v.numpy().copy() for o, v in zip(self._fwd_outputs, values)}


class ActGRATrainer:
    """Host-side loop around a :class:`PolicyStep`: holds the weights and
    optimizer state as numpy arrays, refits bases on schedule, and feeds one
    update per call to :meth:`update`.

    Mirrors PocketRL's ``ActGRA`` object (``needs_refit``/``calibrate``/
    ``step``), with the forward/backward/optimizer math living in the graph.
    """

    def __init__(
        self,
        forward: onnx.ModelProto,
        *,
        batch: int,
        seq: int,
        rank: int = 128,
        refresh: int = 8,
        lr: float = 1e-6,
        max_grad_norm: float = 1.0,
        min_sketch_tokens: int = 0,
        method: str = "actgra",
        frozen: Sequence[str] = (),
        seed: int = 42,
        providers: Optional[Sequence] = None,
        matmul_dtype: Optional[str] = None,
        loss_scale: float = 1.0,
        backend: str = "onnxruntime",
        device: str = "CPU",
        ov_config: Optional[Dict[str, str]] = None,
        inplace_state: bool = False,
    ) -> None:
        """``backend="openvino"`` runs both graphs with OpenVINO on
        ``device`` (e.g. ``"GPU"``) and keeps weights, optimizer state and
        bases in device memory between updates (see :class:`_OpenVINORunner`);
        ``"onnxruntime"`` (default) passes numpy arrays every call.
        ``matmul_dtype``/``loss_scale`` go to :func:`build_policy_step` (the
        rollout forward stays float32). ``inplace_state`` (OpenVINO only)
        keeps one device buffer per state tensor instead of two, updated in
        place; a nonfinite update then has already overwritten the state.
        ``backend="tinygrad"`` runs both graphs jitted with tinygrad on
        ``device`` (tinygrad's names, e.g. ``"CL"``), always in place (see
        :class:`_TinygradRunner`)."""
        if backend not in ("onnxruntime", "openvino", "tinygrad"):
            raise ValueError("backend must be 'onnxruntime', 'openvino' or 'tinygrad'")
        self.step_graph = build_policy_step(
            forward,
            batch=batch,
            seq=seq,
            rank=rank,
            method=method,
            frozen=frozen,
            max_grad_norm=max_grad_norm,
            matmul_dtype=matmul_dtype,
            loss_scale=loss_scale,
        )
        self.refresh = refresh
        self.lr = lr
        self.min_sketch_tokens = min_sketch_tokens
        self.seed = seed
        self.step_number = 0
        self._refitted_at = -1
        inits = _initializers(forward)
        sg = self.step_graph
        state: Dict[str, np.ndarray] = {}
        for name, shape in sg.state_shapes.items():
            if name in inits:
                state[name] = onnx.numpy_helper.to_array(inits[name]).astype(np.float32)
            else:
                state[name] = np.zeros(shape, np.float32)
        self.bases: Dict[str, np.ndarray] = {}
        # Forward models (policy + calibration) read the *current* weights,
        # so trainable initializers are lifted to inputs.
        # Build the rollout/calibration model from the weight-free skeleton:
        # its large float tensors are inputs, trainable ones stay inputs (fed
        # the current weights), and frozen ones are written to the session's
        # data file straight from ``forward`` -- no copy of a big checkpoint.
        params = set(sg.small) | {p.weight for p in sg.projected}
        shell = _skeleton(forward)
        shell = (
            build_calibration_model(shell, sg)
            if method == "actgra"
            else _fix_input_shapes(shell, sg.tokens, batch, seq)
        )
        shell = self._with_param_inputs(shell)
        frozen_large = [
            t
            for t in forward.graph.initializer
            if _is_large(t) and t.name not in params
        ]
        self.state: Union[_HostRunner, _OpenVINORunner, _TinygradRunner]
        if backend == "tinygrad":
            self.state = _TinygradRunner(
                sg.model, shell, frozen_large, state, sg.state, device
            )
        elif backend == "openvino":
            self.state = _OpenVINORunner(
                sg.model,
                shell,
                frozen_large,
                state,
                sg.state,
                device,
                ov_config,
                inplace=inplace_state,
            )
        else:
            if inplace_state:
                raise ValueError(
                    "inplace_state needs backend='openvino' (tinygrad is always in place)"
                )
            self.state = _HostRunner(sg.model, shell, frozen_large, state, providers)

    def _with_param_inputs(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Turns the trainable initializers of ``model`` (a copy this class
        owns) into graph inputs, in place, so a session reads current weights."""
        params = set(self.step_graph.small) | {
            p.weight for p in self.step_graph.projected
        }
        kept = []
        for t in model.graph.initializer:
            if t.name in params:
                model.graph.input.append(
                    onnx.helper.make_tensor_value_info(
                        t.name, onnx.TensorProto.FLOAT, list(t.dims)
                    )
                )
            else:
                kept.append(t)
        del model.graph.initializer[:]
        model.graph.initializer.extend(kept)
        return model

    @property
    def params(self) -> Dict[str, np.ndarray]:
        names = set(self.step_graph.small) | {
            p.weight for p in self.step_graph.projected
        }
        return {n: self.state[n] for n in names}

    def forward(self, tokens: np.ndarray) -> Dict[str, np.ndarray]:
        return self.state.forward({self.step_graph.tokens: tokens.astype(np.int64)})

    @property
    def needs_refit(self) -> bool:
        return (
            self.step_graph.method == "actgra"
            and self.step_number % self.refresh == 0
            and self._refitted_at != self.step_number
        )

    def calibrate(self, tokens: np.ndarray, valid: np.ndarray) -> None:
        """Refits every basis from activations at the ``valid`` (``[B, T]``
        bool: prompt+response, not padding) positions of ``tokens``."""
        sg = self.step_graph
        outs = self.forward(tokens)
        for i, p in enumerate(sg.projected):
            layer_seed = self.seed * 10007 + i * 1009 + 17
            sketch = ActivationSketch(
                p.rank, p.d_in, layer_seed + 100003 + self.step_number
            )
            x = outs[p.x].reshape(sg.batch, sg.seq, p.d_in)
            budget = max(1, self.min_sketch_tokens)
            for row in range(sg.batch):
                if sketch.tokens >= budget and self.min_sketch_tokens:
                    break
                sketch.add(x[row][valid[row].astype(bool)])
            if sketch.tokens == 0:
                raise RuntimeError(f"no calibration activations for {p.weight}")
            basis, moved = refit_basis(
                sketch.value,
                sketch.tokens,
                sketch.seed,
                self.bases.get(p.weight),
                self.state[p.momentum],
            )
            self.bases[p.weight] = basis
            self.state.set_fixed(p.basis, basis)
            if moved is not None:
                self.state[p.momentum] = moved
        self._refitted_at = self.step_number

    def update(
        self,
        tokens: np.ndarray,
        targets: np.ndarray,
        rollout_logprobs: np.ndarray,
        action_mask: np.ndarray,
        advantages: np.ndarray,
        normalizer: float,
    ) -> Dict[str, np.ndarray]:
        """One Dr. GRPO update. Returns ``loss``, ``grad_norm``, ``logprobs``.

        ``targets``: int ``[B, T]`` target token ids (see ``target_ids`` in
        :func:`build_policy_step`), or a ``[B, T, V]`` one-hot, converted."""
        if targets.ndim == 3:
            targets = targets.argmax(-1)
        if self.needs_refit:
            raise RuntimeError("call calibrate() before this update (refit is due)")
        sg = self.step_graph
        t = self.step_number + 1
        feeds: Dict[str, np.ndarray] = {
            sg.tokens: tokens.astype(np.int64),
            "target_ids": targets.astype(np.int64),
            "rollout_logprobs": rollout_logprobs.astype(np.float32),
            "action_mask": action_mask.astype(np.float32),
            "advantages": advantages.reshape(sg.batch, 1).astype(np.float32),
            "normalizer": np.array([normalizer], np.float32),
            "lr": np.array([self.lr], np.float32),
            "bias_correction1": np.array([1 - BETAS[0] ** t], np.float32),
            "bias_correction2": np.array([1 - BETAS[1] ** t], np.float32),
        }
        values = self.state.step(feeds, sg.state)
        if not np.isfinite(values[sg.outputs["grad_norm"]]).all():
            if getattr(self.state, "inplace", False):
                raise FloatingPointError(
                    "gradient norm is nonfinite; with inplace_state the state "
                    "has already been overwritten by this update"
                )
            raise FloatingPointError("gradient norm is nonfinite")
        self.state.commit()
        self.step_number = t
        return {k: values[v] for k, v in sg.outputs.items() if v in values}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m onnxsim.pocketrl",
        description="Build a PocketRL (Dr. GRPO + ActGRA) training-step graph from a causal-LM ONNX model.",
    )
    parser.add_argument(
        "model", help="forward model: int64 [B, T] tokens -> [B, T, V] logits"
    )
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--seq", type=int, required=True)
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--method", choices=["actgra", "dense"], default="actgra")
    parser.add_argument(
        "--frozen",
        action="append",
        default=[],
        help="initializer to keep frozen (repeatable)",
    )
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument(
        "--simplify", action="store_true", help="always constant-fold the forward first"
    )
    parser.add_argument(
        "--external-data",
        action="store_true",
        help="save weights as external data (>2 GB models)",
    )
    parser.add_argument(
        "--matmul-dtype",
        choices=sorted(_LOW_PRECISION),
        help="run the forward/backward MatMuls in this type (weights stay float32)",
    )
    parser.add_argument(
        "--loss-scale", type=float, default=1.0, help="static loss scale (float16)"
    )
    args = parser.parse_args(argv)
    forward = onnx.load(args.model)
    step = build_policy_step(
        forward,
        batch=args.batch,
        seq=args.seq,
        rank=args.rank,
        method=args.method,
        frozen=args.frozen,
        max_grad_norm=args.max_grad_norm,
        simplify=True if args.simplify else None,
        matmul_dtype=args.matmul_dtype,
        loss_scale=args.loss_scale,
    )
    if args.external_data:
        # Name the data file after the model, not a random UUID.
        location = os.path.basename(args.output) + ".data"
        data_path = os.path.join(
            os.path.dirname(os.path.abspath(args.output)), location
        )
        if os.path.exists(data_path):
            os.remove(data_path)  # onnx appends to an existing data file
        onnx.save(
            step.model, args.output, save_as_external_data=True, location=location
        )
    else:
        onnx.save(step.model, args.output)
    print(
        f"wrote {args.output}: {len(step.projected)} projected weights, {len(step.small)} small params, "
        f"{len(step.model.graph.node)} nodes"
    )


if __name__ == "__main__":
    main()
