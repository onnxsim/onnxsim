"""Tests for ``onnxsim.graph_grad`` -- reverse-mode differentiation of an ONNX
slice, emitted as ONNX nodes.

A gradient is the one kind of code whose bugs do not announce themselves: a
wrong VJP still produces a finite number of the right shape, the optimizer
still runs, and the only symptom is that training converges somewhere
slightly worse. So almost every test here is the same experiment -- build a
small forward graph, emit its backward with
:func:`onnxsim.graph_grad.build_backward`, run both through onnxruntime, and
check the result against a central finite difference of the same forward
evaluated in float64 by onnx's reference evaluator. The finite difference is
an independent implementation in a different precision through a different
runtime, which is what makes it worth comparing against; the tolerances are
set by the float32 the backward graph itself computes in, not by the
reference.

Two things beyond correctness are also checked, for the same reason
``tests/test_qat_graph.py`` checks them: that the emitted graph stays inside
the operator allowlist the accelerator execution providers actually
implement, and that an op with no rule is refused loudly instead of silently
skipped.
"""

import math

import numpy as np
import onnx
import onnx.inliner
import onnx.parser
import onnx.shape_inference
import pytest
from onnx import numpy_helper
from onnx.reference import ReferenceEvaluator
from onnx.reference.op_run import OpRun

from onnxsim import graph_grad, qat_graph

ort = pytest.importorskip("onnxruntime")


class Erf(OpRun):  # noqa: D101 -- the class name is how the evaluator binds it
    """A float64 ``Erf`` for the reference evaluator.

    onnx's own reference implementation rounds to float32
    (``np.vectorize(erf, otypes=["f"])``) whatever it is given, which leaves
    the finite difference below with ~1e-7 of noise over a 1e-5 step -- a 1%
    error, an order of magnitude worse than the float32 gradient it is meant
    to be the reference for. This one keeps the precision the rest of the
    reference forward runs in.
    """

    op_domain = ""

    def _run(self, x):
        return (np.vectorize(math.erf, otypes=[np.float64])(x).astype(x.dtype),)


# Same opset/IR pairing qat_graph builds its step graphs with.
_HEADER = '<ir_version: 8, opset_import: ["": 17]>'

# Step for the central difference. The reference forward runs in float64, so
# this can be small enough for the O(h^2) truncation error to fall well below
# the float32 noise in the graph being tested without round-off taking over.
_H = 1e-5


def _model(body: str) -> onnx.ModelProto:
    return onnx.parser.parse_model(f"{_HEADER}\n{body}")


def _static_shapes(model: onnx.ModelProto) -> dict:
    """Every tensor's static shape -- what ``build_backward`` asks its caller
    for, obtained the way a real caller would."""
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    shapes = {}
    for value in (
        list(inferred.graph.input)
        + list(inferred.graph.output)
        + list(inferred.graph.value_info)
    ):
        shapes[value.name] = [d.dim_value for d in value.type.tensor_type.shape.dim]
    for initializer in inferred.graph.initializer:
        shapes[initializer.name] = list(initializer.dims)
    return shapes


def _as_double(model: onnx.ModelProto) -> onnx.ModelProto:
    """The same forward, retyped float64.

    The point of the reference is to be *more* accurate than the thing under
    test; running the finite difference in the float32 the backward graph
    uses would measure the two against the same round-off and prove nothing.
    """
    doubled = onnx.ModelProto()
    doubled.CopyFrom(model)
    for value in list(doubled.graph.input) + list(doubled.graph.output):
        if value.type.tensor_type.elem_type == onnx.TensorProto.FLOAT:
            value.type.tensor_type.elem_type = onnx.TensorProto.DOUBLE
    converted = []
    for initializer in doubled.graph.initializer:
        array = onnx.numpy_helper.to_array(initializer)
        if array.dtype == np.float32:
            array = array.astype(np.float64)
        converted.append(onnx.numpy_helper.from_array(array, initializer.name))
    del doubled.graph.initializer[:]
    doubled.graph.initializer.extend(converted)
    return doubled


def _backward_model(
    model: onnx.ModelProto,
    targets,
    seed_name="dY",
    seed_type=onnx.TensorProto.FLOAT,
):
    """``model``'s forward nodes followed by the emitted backward, as one
    graph whose outputs are the requested gradients.

    Wiring the backward into the *same* graph as the forward is not a test
    convenience -- it is the contract: the rules read forward tensors
    (including intermediate node outputs) by name, so they only mean anything
    where those tensors exist.

    A templated rule (see graph_grad.py's "Templated rules" section --
    :data:`graph_grad._RULES` uses one for "Add" and "BatchNormalization")
    appends a call to a model-local function rather than plain ops directly,
    so ``b.functions`` has to be attached and every call site inlined via
    ``onnx.inliner.inline_local_functions`` before the result is a plain
    graph a runtime can execute -- exactly what
    :func:`onnxsim.qat_graph.make_step_graph` does for a real step graph, and
    what ``tests/test_graph_grad_templates.py``'s own ``_backward_model``
    already does. Skipping this would leave an unresolved "onnxsim.grad"
    -domain call node in the graph, which is not itself an op in
    :data:`graph_grad.BACKWARD_OPS`.
    """
    shapes = _static_shapes(model)
    output = model.graph.output[0].name
    b = qat_graph.GraphBuilder("bw_")
    # Forward constants (a Slice's starts, a Pad's pads, an Expand's shape) are
    # read by the rules from the builder's own initializer list, the way
    # compile_training.py seeds it, so the forward initializers go there and
    # the emitted graph's initializer list is that one list, not a second copy.
    b.initializer = list(model.graph.initializer)
    grads = graph_grad.build_backward(
        b, list(model.graph.node), shapes, {output: seed_name}, targets
    )

    # A returned gradient can be an alias of an existing tensor (Identity
    # emits no node at all), and a graph output has to be produced by a node,
    # so each one is copied out under a stable name. Their names are recorded
    # so the allowlist check below can tell this scaffolding's own Identity
    # nodes apart from a real one a rule emitted (see
    # graph_grad.BACKWARD_OPS's own comment on why "Identity" is now in that
    # set at all) -- a blanket exclusion of every "Identity" node would hide
    # the latter along with the former.
    nodes = list(model.graph.node) + list(b.nodes)
    outputs = []
    copy_out_names = set()
    for target in targets:
        name = f"grad_{target}"
        copy_out_names.add(name)
        nodes.append(onnx.helper.make_node("Identity", [grads[target]], [name]))
        outputs.append(
            onnx.helper.make_tensor_value_info(
                name, onnx.TensorProto.FLOAT, shapes[target]
            )
        )
    inputs = list(model.graph.input) + [
        onnx.helper.make_tensor_value_info(seed_name, seed_type, shapes[output])
    ]
    graph = onnx.helper.make_graph(
        nodes,
        "backward",
        inputs,
        outputs,
        initializer=list(b.initializer),
    )
    opset_imports = [onnx.helper.make_opsetid("", 17)]
    opset_imports += [onnx.helper.make_opsetid(fn.domain, 1) for fn in b.functions]
    built = onnx.helper.make_model(
        graph, functions=list(b.functions), opset_imports=opset_imports
    )
    built.ir_version = 8
    onnx.checker.check_model(built)
    if b.functions:
        built = onnx.inliner.inline_local_functions(built)

    # Everything the backward pass itself emitted, forward nodes and this
    # function's own copy-out Identity nodes excluded, must stay inside the
    # execution-provider allowlist -- checked post-inlining so a templated
    # rule's call node (resolved away by inlining) does not need its own
    # entry in the allowlist.
    forward_ops = {node.op_type for node in model.graph.node}
    emitted = {
        node.op_type
        for node in built.graph.node
        if node.output[0] not in copy_out_names
    } - forward_ops
    assert emitted <= graph_grad.BACKWARD_OPS, (
        f"backward graph reached outside the allowlist: "
        f"{sorted(emitted - graph_grad.BACKWARD_OPS)}"
    )
    return built


def _feeds(model: onnx.ModelProto, rng, overrides=None) -> dict:
    """Random float32 values for every graph input.

    float32 rather than float64 so the analytic and the finite-difference
    paths start from bit-identical inputs -- otherwise the comparison would
    also be measuring the rounding of the inputs themselves.
    """
    overrides = overrides or {}
    feeds = {}
    for value in model.graph.input:
        name = value.name
        shape = [d.dim_value for d in value.type.tensor_type.shape.dim]
        if name in overrides:
            feeds[name] = np.asarray(overrides[name](rng, shape), dtype=np.float32)
        else:
            feeds[name] = rng.standard_normal(shape).astype(np.float32)
    return feeds


def _finite_difference(evaluator, feeds64, target, seed):
    """d/d(target) of ``sum(forward(feeds) * seed)``, by central differences.

    That scalar is exactly the quantity a VJP computes: seeding the backward
    with ``seed`` and asking for ``target``'s gradient must give the same
    thing, for every ``seed``.
    """
    working = {k: np.array(v, dtype=np.float64) for k, v in feeds64.items()}
    flat = working[target].reshape(-1)
    result = np.empty_like(flat)
    for i in range(flat.size):
        original = flat[i]
        flat[i] = original + _H
        plus = float((evaluator.run(None, working)[0] * seed).sum())
        flat[i] = original - _H
        minus = float((evaluator.run(None, working)[0] * seed).sum())
        flat[i] = original
        result[i] = (plus - minus) / (2.0 * _H)
    return result.reshape(working[target].shape)


def _check(model, targets=None, overrides=None, seed=0, rtol=2e-3, atol=2e-4):
    """The whole experiment: emitted gradients against finite differences."""
    rng = np.random.default_rng(seed)
    targets = targets or [value.name for value in model.graph.input]
    feeds = _feeds(model, rng, overrides)

    backward = _backward_model(model, targets)
    output_shape = _static_shapes(model)[model.graph.output[0].name]
    grad_seed = rng.standard_normal(output_shape).astype(np.float32)
    session = ort.InferenceSession(
        backward.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    analytic = session.run([f"grad_{t}" for t in targets], dict(feeds, dY=grad_seed))

    evaluator = ReferenceEvaluator(_as_double(model), new_ops=[Erf])
    feeds64 = {k: v.astype(np.float64) for k, v in feeds.items()}
    for target, got in zip(targets, analytic):
        expected = _finite_difference(
            evaluator, feeds64, target, grad_seed.astype(np.float64)
        )
        assert got.shape == expected.shape, f"{target}: {got.shape} != {expected.shape}"
        np.testing.assert_allclose(got, expected, rtol=rtol, atol=atol)
    return backward


def _positive(rng, shape):
    return np.abs(rng.standard_normal(shape)) + 0.5


def _away_from_zero(rng, shape):
    x = rng.standard_normal(shape)
    return np.where(x >= 0, x + 0.5, x - 0.5)


# Every rule, one small graph each. Shapes are kept tiny because the finite
# difference costs two full forward passes per element.
_CASES = {
    "matmul": (
        """
        g (float[3,4] A, float[4,5] B) => (float[3,5] Y) {
          Y = MatMul(A, B)
        }
        """,
        None,
    ),
    "matmul_batched": (
        """
        g (float[2,3,4] A, float[2,4,5] B) => (float[2,3,5] Y) {
          Y = MatMul(A, B)
        }
        """,
        None,
    ),
    "matmul_broadcast_batch": (
        """
        g (float[1,3,4] A, float[2,4,5] B) => (float[2,3,5] Y) {
          Y = MatMul(A, B)
        }
        """,
        None,
    ),
    "matmul_rank_mix": (
        """
        g (float[2,3,4] A, float[4,5] B) => (float[2,3,5] Y) {
          Y = MatMul(A, B)
        }
        """,
        None,
    ),
    "add": (
        """
        g (float[3,4] A, float[3,4] B) => (float[3,4] Y) {
          Y = Add(A, B)
        }
        """,
        None,
    ),
    "sub": (
        """
        g (float[3,4] A, float[3,4] B) => (float[3,4] Y) {
          Y = Sub(A, B)
        }
        """,
        None,
    ),
    "mul": (
        """
        g (float[3,4] A, float[3,4] B) => (float[3,4] Y) {
          Y = Mul(A, B)
        }
        """,
        None,
    ),
    "div": (
        """
        g (float[3,4] A, float[3,4] B) => (float[3,4] Y) {
          Y = Div(A, B)
        }
        """,
        {"B": _away_from_zero},
    ),
    "neg": (
        """
        g (float[3,4] A) => (float[3,4] Y) {
          Y = Neg(A)
        }
        """,
        None,
    ),
    "identity": (
        """
        g (float[3,4] A) => (float[3,4] Y) {
          Y = Identity(A)
        }
        """,
        None,
    ),
    "relu": (
        """
        g (float[3,4] A) => (float[3,4] Y) {
          Y = Relu(A)
        }
        """,
        None,
    ),
    "sigmoid": (
        """
        g (float[3,4] A) => (float[3,4] Y) {
          Y = Sigmoid(A)
        }
        """,
        None,
    ),
    "tanh": (
        """
        g (float[3,4] A) => (float[3,4] Y) {
          Y = Tanh(A)
        }
        """,
        None,
    ),
    "erf": (
        """
        g (float[3,4] A) => (float[3,4] Y) {
          Y = Erf(A)
        }
        """,
        None,
    ),
    "exp": (
        """
        g (float[3,4] A) => (float[3,4] Y) {
          Y = Exp(A)
        }
        """,
        None,
    ),
    "sqrt": (
        """
        g (float[3,4] A) => (float[3,4] Y) {
          Y = Sqrt(A)
        }
        """,
        {"A": _positive},
    ),
    "log": (
        """
        g (float[3,4] A) => (float[3,4] Y) {
          Y = Log(A)
        }
        """,
        {"A": _positive},
    ),
    "transpose_default": (
        """
        g (float[2,3,4] A) => (float[4,3,2] Y) {
          Y = Transpose(A)
        }
        """,
        None,
    ),
    "transpose_perm": (
        """
        g (float[2,3,4] A) => (float[3,2,4] Y) {
          Y = Transpose <perm = [1, 0, 2]> (A)
        }
        """,
        None,
    ),
    "reshape": (
        """
        g (float[2,3,4] A) => (float[6,4] Y)
        <int64[2] target = {6, 4}>
        {
          Y = Reshape(A, target)
        }
        """,
        None,
    ),
    "reducesum_keepdims": (
        """
        g (float[2,3,4] A) => (float[2,1,4] Y)
        <int64[1] axes = {1}>
        {
          Y = ReduceSum <keepdims = 1> (A, axes)
        }
        """,
        None,
    ),
    "reducesum_dropdims": (
        """
        g (float[2,3,4] A) => (float[2,4] Y)
        <int64[1] axes = {1}>
        {
          Y = ReduceSum <keepdims = 0> (A, axes)
        }
        """,
        None,
    ),
    "reducesum_all": (
        """
        g (float[2,3] A) => (float Y) {
          Y = ReduceSum <keepdims = 0> (A)
        }
        """,
        None,
    ),
    # ReduceMean only takes its axes as a tensor input from opset 18; at the
    # opset 17 this whole module targets they are still an attribute, so both
    # spellings of "which axes" get exercised across these two cases.
    "reducemean_axes_attribute": (
        """
        g (float[2,3,4] A) => (float[2,3,1] Y) {
          Y = ReduceMean <axes = [2], keepdims = 1> (A)
        }
        """,
        None,
    ),
    "reducemean_dropdims": (
        """
        g (float[2,3,4] A) => (float[2,4] Y) {
          Y = ReduceMean <axes = [1], keepdims = 0> (A)
        }
        """,
        None,
    ),
    "reducemean_all": (
        """
        g (float[3,4] A) => (float Y) {
          Y = ReduceMean <keepdims = 0> (A)
        }
        """,
        None,
    ),
    "softmax_last_axis": (
        """
        g (float[3,4] A) => (float[3,4] Y) {
          Y = Softmax (A)
        }
        """,
        None,
    ),
    # ReduceMax/ReduceMin with random (tie-free) inputs: the arg-extreme
    # is unique almost surely, so the finite difference is a clean
    # reference here. Ties are checked exactly below, where the central
    # difference is not a valid reference (it gives 1/2 per tied element,
    # not 1/k for k ties).
    "reducemax_all": (
        """
        g (float[3,4] A) => (float Y) {
          Y = ReduceMax <keepdims = 0> (A)
        }
        """,
        None,
    ),
    "reducemax_axis1_keepdims": (
        """
        g (float[3,4] A) => (float[3,1] Y) {
          Y = ReduceMax <axes = [1], keepdims = 1> (A)
        }
        """,
        None,
    ),
    "reducemin_axis0": (
        """
        g (float[3,4] A) => (float[4] Y) {
          Y = ReduceMin <axes = [0], keepdims = 0> (A)
        }
        """,
        None,
    ),
    "logsoftmax_last_axis": (
        """
        g (float[3,4] A) => (float[3,4] Y) {
          Y = LogSoftmax (A)
        }
        """,
        None,
    ),
    "logsoftmax_axis0": (
        """
        g (float[3,4] A) => (float[3,4] Y) {
          Y = LogSoftmax <axis = 0> (A)
        }
        """,
        None,
    ),
    # LayerNormalization: the one op a pre-norm transformer block needs that
    # plain arithmetic does not provide. Its dx depends on every element in
    # the normalization group through both the mean and the variance, so a
    # rule that dropped either mean term would still look plausible and would
    # still be wrong -- which is what these finite differences are for.
    "layer_norm": (
        """
        g (float[2,3,4] A, float[4] S, float[4] B) => (float[2,3,4] Y) {
          Y = LayerNormalization (A, S, B)
        }
        """,
        None,
    ),
    "layer_norm_no_bias": (
        """
        g (float[2,3,4] A, float[4] S) => (float[2,3,4] Y) {
          Y = LayerNormalization (A, S)
        }
        """,
        None,
    ),
    "layer_norm_axis_1": (
        """
        g (float[2,3,4] A, float[3,4] S, float[3,4] B) => (float[2,3,4] Y) {
          Y = LayerNormalization <axis = 1> (A, S, B)
        }
        """,
        None,
    ),
    "layer_norm_epsilon": (
        """
        g (float[2,3,4] A, float[4] S, float[4] B) => (float[2,3,4] Y) {
          Y = LayerNormalization <epsilon = 0.001> (A, S, B)
        }
        """,
        None,
    ),
    # ...and composed, since a block never contains a bare LayerNorm: the
    # gradient has to flow through it into an upstream MatMul's weight.
    "layer_norm_in_a_chain": (
        """
        g (float[2,4] A, float[4,4] W, float[4] S, float[4] B) => (float[2,4] Y) {
          H = MatMul (A, W)
          N = LayerNormalization (H, S, B)
          Y = Relu (N)
        }
        """,
        None,
    ),
    "softmax_first_axis": (
        """
        g (float[3,4] A) => (float[3,4] Y) {
          Y = Softmax <axis = 0> (A)
        }
        """,
        None,
    ),
    # Conv, whose rule is written as im2col rather than as the ConvTranspose
    # a convolution's gradient naturally is (see _grad_conv for why). Every
    # attribute below changes the index tables that stand in for the
    # convolution, and a table that is wrong produces a gradient that is
    # finite, correctly shaped and quietly wrong -- so each combination is
    # differenced separately rather than trusted to the plain case.
    "conv": (
        """
        g (float[1,2,4,4] A, float[3,2,3,3] B) => (float[1,3,2,2] Y) {
          Y = Conv(A, B)
        }
        """,
        None,
    ),
    "conv_bias": (
        """
        g (float[1,1,4,4] A, float[2,1,3,3] B, float[2] C)
            => (float[1,2,2,2] Y) {
          Y = Conv(A, B, C)
        }
        """,
        None,
    ),
    "conv_pointwise": (
        """
        g (float[1,2,3,3] A, float[3,2,1,1] B) => (float[1,3,3,3] Y) {
          Y = Conv(A, B)
        }
        """,
        None,
    ),
    "conv_strided_padded": (
        """
        g (float[1,2,5,5] A, float[2,2,3,3] B) => (float[1,2,3,3] Y) {
          Y = Conv <strides = [2, 2], pads = [1, 1, 1, 1]> (A, B)
        }
        """,
        None,
    ),
    "conv_dilated": (
        """
        g (float[1,1,5,5] A, float[1,1,2,2] B) => (float[1,1,3,3] Y) {
          Y = Conv <dilations = [2, 2]> (A, B)
        }
        """,
        None,
    ),
    "conv_grouped": (
        """
        g (float[1,4,3,3] A, float[4,2,2,2] B) => (float[1,4,2,2] Y) {
          Y = Conv <group = 2> (A, B)
        }
        """,
        None,
    ),
    "conv_depthwise": (
        """
        g (float[1,3,3,3] A, float[3,1,2,2] B, float[3] C)
            => (float[1,3,2,2] Y) {
          Y = Conv <group = 3> (A, B, C)
        }
        """,
        None,
    ),
    "conv_1d": (
        """
        g (float[1,2,7] A, float[2,2,3] B) => (float[1,2,3] Y) {
          Y = Conv <strides = [2]> (A, B)
        }
        """,
        None,
    ),
    "conv_3d": (
        """
        g (float[1,1,3,3,3] A, float[2,1,2,2,2] B) => (float[1,2,2,2,2] Y) {
          Y = Conv(A, B)
        }
        """,
        None,
    ),
    # The two ``auto_pad`` spellings whose padding is asymmetric, which is
    # what makes them worth differencing rather than only checking
    # structurally: 5 and 6 against a 3-wide kernel at stride 2 need two and
    # one pad respectively, so SAME_UPPER and SAME_LOWER put them in
    # different places and a rule that confused the two would still produce
    # the right *shape*. Both are two-input-channel on purpose -- see
    # ``test_auto_pad_resolves_to_the_padding_the_spec_asks_for`` for the
    # reference evaluator bug that makes the single-channel case unusable as
    # a reference here.
    "conv_same_upper": (
        """
        g (float[1,2,5,6] A, float[2,2,3,3] B) => (float[1,2,3,3] Y) {
          Y = Conv <strides = [2, 2], auto_pad = "SAME_UPPER"> (A, B)
        }
        """,
        None,
    ),
    "conv_same_lower": (
        """
        g (float[1,2,5,6] A, float[2,2,3,3] B) => (float[1,2,3,3] Y) {
          Y = Conv <strides = [2, 2], auto_pad = "SAME_LOWER"> (A, B)
        }
        """,
        None,
    ),
    # MaxPool/AveragePool: both share _pool_geometry with Conv's discipline
    # (resolve attributes, then require the resolved geometry to reproduce
    # the node's own declared output shape), and both rules reuse the same
    # im2col/col2im index tables Conv's rule does -- see _grad_maxpool and
    # _grad_averagepool for why neither needs a MatMul or a ReduceMax.
    "maxpool": (
        """
        g (float[1,2,4,4] A) => (float[1,2,2,2] Y) {
          Y = MaxPool <kernel_shape = [2, 2], strides = [2, 2]> (A)
        }
        """,
        None,
    ),
    "maxpool_strided_padded": (
        """
        g (float[1,2,5,5] A) => (float[1,2,3,3] Y) {
          Y = MaxPool <kernel_shape = [3, 3], strides = [2, 2],
                       pads = [1, 1, 1, 1]> (A)
        }
        """,
        None,
    ),
    # dilations is MaxPool-only -- AveragePool has no such attribute, per the
    # ONNX spec, and this rule does not invent support for it.
    "maxpool_dilated": (
        """
        g (float[1,1,5,5] A) => (float[1,1,3,3] Y) {
          Y = MaxPool <kernel_shape = [2, 2], dilations = [2, 2]> (A)
        }
        """,
        None,
    ),
    "maxpool_1d": (
        """
        g (float[1,2,7] A) => (float[1,2,3] Y) {
          Y = MaxPool <kernel_shape = [3], strides = [2]> (A)
        }
        """,
        None,
    ),
    "maxpool_3d": (
        """
        g (float[1,1,4,4,4] A) => (float[1,1,2,2,2] Y) {
          Y = MaxPool <kernel_shape = [2, 2, 2], strides = [2, 2, 2]> (A)
        }
        """,
        None,
    ),
    # SAME_UPPER only: onnx's reference evaluator itself computes the wrong
    # output shape for a MaxPool with auto_pad=SAME_LOWER (checked against
    # onnxruntime when this was written -- the same shape of reference-
    # evaluator bug the Conv auto_pad cases' comment already notes for a
    # different attribute combination). SAME_LOWER is covered instead, for
    # both ops, by the graph-equivalence check beside the Conv one.
    "maxpool_same_upper": (
        """
        g (float[1,2,5,6] A) => (float[1,2,3,3] Y) {
          Y = MaxPool <kernel_shape = [3, 3], strides = [2, 2],
                       auto_pad = "SAME_UPPER"> (A)
        }
        """,
        None,
    ),
    "averagepool": (
        """
        g (float[1,2,4,4] A) => (float[1,2,2,2] Y) {
          Y = AveragePool <kernel_shape = [2, 2], strides = [2, 2]> (A)
        }
        """,
        None,
    ),
    # The interesting AveragePool path: count_include_pad=0 (the default)
    # with nonzero padding gives each border window a smaller divisor than
    # the interior windows get, which is exactly what a uniform
    # prod(kernel) divisor would get wrong.
    "averagepool_count_exclude_pad": (
        """
        g (float[1,2,5,5] A) => (float[1,2,3,3] Y) {
          Y = AveragePool <kernel_shape = [3, 3], strides = [2, 2],
                           pads = [1, 1, 1, 1]> (A)
        }
        """,
        None,
    ),
    # A regression case for a real bug this rule had while count_include_pad
    # was applied to the padding's *begin* side only: an all-zero pads_begin
    # with a nonzero pads_end (asymmetric, end-only padding) was
    # misdetected as "no padding at all" and given a uniform prod(kernel)
    # divisor instead of the smaller one its last window actually needs.
    "averagepool_count_exclude_pad_end_only": (
        """
        g (float[1,1,4,4] A) => (float[1,1,4,4] Y) {
          Y = AveragePool <kernel_shape = [2, 2], strides = [1, 1],
                           pads = [0, 0, 1, 1]> (A)
        }
        """,
        None,
    ),
    # Same shape and padding, but count_include_pad=1: the divisor is
    # prod(kernel) everywhere, including the border windows the case above
    # gives a smaller divisor -- the two cases are a minimal pair for that
    # branch in the divisor computation.
    "averagepool_count_include_pad": (
        """
        g (float[1,2,5,5] A) => (float[1,2,3,3] Y) {
          Y = AveragePool <kernel_shape = [3, 3], strides = [2, 2],
                           pads = [1, 1, 1, 1], count_include_pad = 1> (A)
        }
        """,
        None,
    ),
    "averagepool_1d": (
        """
        g (float[1,2,7] A) => (float[1,2,3] Y) {
          Y = AveragePool <kernel_shape = [3], strides = [2]> (A)
        }
        """,
        None,
    ),
    "averagepool_3d": (
        """
        g (float[1,1,4,4,4] A) => (float[1,1,2,2,2] Y) {
          Y = AveragePool <kernel_shape = [2, 2, 2], strides = [2, 2, 2]> (A)
        }
        """,
        None,
    ),
    # Unlike MaxPool's, onnx's reference evaluator agrees with onnxruntime on
    # AveragePool's SAME_LOWER, so both spellings are differenced directly
    # here rather than only checked for graph equivalence.
    "averagepool_same_upper": (
        """
        g (float[1,2,5,6] A) => (float[1,2,3,3] Y) {
          Y = AveragePool <kernel_shape = [3, 3], strides = [2, 2],
                           auto_pad = "SAME_UPPER"> (A)
        }
        """,
        None,
    ),
    "averagepool_same_lower": (
        """
        g (float[1,2,5,6] A) => (float[1,2,3,3] Y) {
          Y = AveragePool <kernel_shape = [3, 3], strides = [2, 2],
                           auto_pad = "SAME_LOWER"> (A)
        }
        """,
        None,
    ),
    # BatchNormalization, inference mode (training_mode omitted, the opset-17
    # default): mean/var are the node's own *inputs*, fixed per-channel
    # numbers rather than reductions of X, so unlike LayerNormalization dX
    # does not depend on every other element in its group -- see
    # _grad_batch_normalization for the derivation. V is kept positive
    # (variance) via _positive, the same way sqrt's own case does.
    "batch_norm": (
        """
        g (float[2,3,4,4] X, float[3] S, float[3] Bs, float[3] M, float[3] V)
            => (float[2,3,4,4] Y) {
          Y = BatchNormalization(X, S, Bs, M, V)
        }
        """,
        {"V": _positive},
    ),
    # A non-trivial channel count together with a different spatial rank (one
    # spatial axis instead of two), to catch a rule that hardcoded "axis 1 of
    # 4" rather than reading the rank generically.
    "batch_norm_channel_count": (
        """
        g (float[2,5,7] X, float[5] S, float[5] Bs, float[5] M, float[5] V)
            => (float[2,5,7] Y) {
          Y = BatchNormalization(X, S, Bs, M, V)
        }
        """,
        {"V": _positive},
    ),
    # Rank 2 -- batch and channel only, no spatial axis at all. The
    # broadcast/reduce subtlety this exercises: dscale/db/dmean/dvar's
    # ReduceSum then has only the batch axis to sum over, not "batch and
    # spatial", and a rule that assumed a spatial axis exists (e.g. hardcoded
    # axes=[0, 2, 3]) would break here instead of merely computing a
    # differently-shaped right answer.
    "batch_norm_no_spatial": (
        """
        g (float[4,3] X, float[3] S, float[3] Bs, float[3] M, float[3] V)
            => (float[4,3] Y) {
          Y = BatchNormalization(X, S, Bs, M, V)
        }
        """,
        {"V": _positive},
    ),
    "batch_norm_epsilon": (
        """
        g (float[2,3,4,4] X, float[3] S, float[3] Bs, float[3] M, float[3] V)
            => (float[2,3,4,4] Y) {
          Y = BatchNormalization <epsilon = 0.01> (X, S, Bs, M, V)
        }
        """,
        {"V": _positive},
    ),
    # InstanceNormalization: mean/var computed from X itself, like
    # LayerNormalization, but over the spatial axes only -- see
    # _grad_instance_normalization. No override needed: X is continuous
    # random data, so its per-(batch, channel) spatial variance is never
    # exactly zero.
    "instance_norm": (
        """
        g (float[2,3,4,4] X, float[3] S, float[3] Bs) => (float[2,3,4,4] Y) {
          Y = InstanceNormalization(X, S, Bs)
        }
        """,
        None,
    ),
    "instance_norm_channel_count": (
        """
        g (float[2,5,3,3] X, float[5] S, float[5] Bs) => (float[2,5,3,3] Y) {
          Y = InstanceNormalization(X, S, Bs)
        }
        """,
        None,
    ),
    # The minimum rank this rule accepts: one spatial axis (rank 3 total).
    "instance_norm_1d_spatial": (
        """
        g (float[2,3,5] X, float[3] S, float[3] Bs) => (float[2,3,5] Y) {
          Y = InstanceNormalization(X, S, Bs)
        }
        """,
        None,
    ),
    "instance_norm_epsilon": (
        """
        g (float[2,3,4,4] X, float[3] S, float[3] Bs) => (float[2,3,4,4] Y) {
          Y = InstanceNormalization <epsilon = 0.001> (X, S, Bs)
        }
        """,
        None,
    ),
    "clip": (
        """
        g (float[3,4] A) => (float[3,4] Y)
        <float lo = {-0.5}, float hi = {0.5}>
        {
          Y = Clip(A, lo, hi)
        }
        """,
        None,
    ),
    "clip_lower_only": (
        """
        g (float[3,4] A) => (float[3,4] Y)
        <float lo = {-0.25}>
        {
          Y = Clip(A, lo)
        }
        """,
        None,
    ),
    # Gather: an embedding lookup. `idx` is a text-literal int64 initializer,
    # not a graph input -- `_feeds` only ever produces random float32, so an
    # integer index has to be spelled as a constant the way AGENTS.md's
    # guidance describes, and it also means `data` is the only graph input,
    # so it is the only (and therefore the default) differentiation target.
    "gather_embedding": (
        """
        g (float[5,3] data) => (float[3,3] Y)
        <int64[3] idx = {0, 2, 4}>
        {
          Y = Gather(data, idx)
        }
        """,
        None,
    ),
    # A repeated index: row 1 is read twice, so its gradient must be the sum
    # of both readings' contributions -- the scatter-add case the one-hot
    # matmul exists for, not just a permutation of rows.
    "gather_repeated_index": (
        """
        g (float[4,2] data) => (float[3,2] Y)
        <int64[3] idx = {1, 1, 3}>
        {
          Y = Gather(data, idx)
        }
        """,
        None,
    ),
    # A negative axis (resolved at build time) and a negative index value
    # (resolved in the graph, since it is only known at run time), together
    # with a non-trivial `pre`/`post` split around the gathered axis.
    "gather_negative_axis_and_index": (
        """
        g (float[2,5,3] data) => (float[2,2,3] Y)
        <int64[2] idx = {-1, 0}>
        {
          Y = Gather <axis = -2> (data, idx)
        }
        """,
        None,
    ),
    # A scalar (rank-0) index -- the other rank Gather's own spec allows.
    "gather_scalar_index": (
        """
        g (float[4,3] data) => (float[3] Y)
        <int64 idx = {2}>
        {
          Y = Gather(data, idx)
        }
        """,
        None,
    ),
    # `Split` is a MultiOutputRule (`_MULTI_OUTPUT_RULES`, not `_RULES`) --
    # both outputs consumed, equal sizes (opset 17 has no `split` attribute
    # or `num_outputs`; omitting the optional `split` input means "divide
    # evenly among however many outputs are named").
    "split_add_both_outputs": (
        """
        g (float[4,6] A) => (float[4,3] Y) {
          S0, S1 = Split <axis=1> (A)
          Y = Add(S0, S1)
        }
        """,
        None,
    ),
    # Uneven sizes (the `split` input, opset 13+) and a negative axis, with
    # only *one* of the two outputs consumed -- exercises the "no term for a
    # gradient-less output" path and the offset arithmetic for a piece that
    # does not start at 0.
    "split_uneven_negative_axis_one_output": (
        """
        g (float[2,6] A) => (float[2,4] Y)
        <int64[2] sizes = {2, 4}>
        {
          S0, S1 = Split <axis=-1> (A, sizes)
          Y = Identity(S1)
        }
        """,
        None,
    ),
    # The split axis is not the last one -- the rule's own Transpose-to-last
    # step actually has to move something, unlike the two cases above (both
    # split their input's last axis).
    "split_not_last_axis": (
        """
        g (float[6,4] A) => (float[4,4] Y)
        <int64[2] sizes = {2, 4}>
        {
          S0, S1 = Split <axis=0> (A, sizes)
          Y = Identity(S1)
        }
        """,
        None,
    ),
    # `Where`/`IsNaN` are `_PYTHON_ONLY_RULES` (no C++/WASM mirror, see that
    # table's own comment) rather than `_RULES` -- otherwise ordinary
    # single-output rules, tested the same way every other rule here is.
    #
    # `cond` is spelled as a plain `bool` initializer (ONNX text format
    # supports the dtype directly), never a graph input: a `Where` whose
    # condition depends on the very value being perturbed would put the
    # decision boundary itself in the differentiated path, which is not what
    # this rule's gradient (a *fixed* mask multiplied in) means to test --
    # `nfcxx docs/notes/axera-audio-speech-op-coverage.md`'s wav2vec2 finding this rule
    # exists for is exactly this shape: a condition computed once, reused as
    # a constant selector against the branch tensors.
    "where_branch_select": (
        """
        g (float[3,4] X, float[3,4] Y) => (float[3,4] Out)
        <bool[3,4] cond = {1, 0, 1, 0, 0, 1, 0, 1, 1, 1, 0, 0}>
        {
          Out = Where(cond, X, Y)
        }
        """,
        None,
    ),
    # `X` is narrower than the output and `cond`/`Y`; the rule's dX has to
    # reduce back down through the broadcast the same way `_grad_add`'s does,
    # not just multiply-by-mask and stop.
    "where_broadcasts_x": (
        """
        g (float[4] X, float[3,4] Y) => (float[3,4] Out)
        <bool[4] cond = {1, 0, 1, 0}>
        {
          Out = Where(cond, X, Y)
        }
        """,
        None,
    ),
    # The real shape this pair of rules exists for (see
    # `nfcxx docs/notes/axera-audio-speech-op-coverage.md`'s wav2vec2 finding):
    # numerical-stability cleanup sitting inline in a forward slice,
    # `Y = Where(IsNaN(X), 0, X)`. `X` is ordinary random data and so never
    # actually NaN, which is the point of this case -- it exercises
    # `build_backward` walking over a live `IsNaN` node whose own gradient
    # nothing needs (only `_grad_is_nan`'s existence, not its body, is
    # actually load-bearing here), while confirming the always-taken `Y`
    # branch still gets exactly `dOut` through, i.e. this guard is a no-op
    # for well-formed data, the same property the real wav2vec2 graph needs.
    "where_isnan_guard": (
        """
        g (float[3,4] X) => (float[3,4] Out)
        <float zero = {0.0}>
        {
          nan_mask = IsNaN(X)
          Out = Where(nan_mask, zero, X)
        }
        """,
        None,
    ),
    "abs": (
        """
        g (float[3,4] X) => (float[3,4] Y) {
          Y = Abs(X)
        }
        """,
        None,
    ),
    # Exact zeros, every third element. A central difference across |x| at 0
    # is (|h| - |-h|) / 2h = 0, so the finite difference itself lands on the
    # convention sign(0) = 0 that _grad_abs documents.
    "abs_at_zero": (
        """
        g (float[3,4] X) => (float[3,4] Y) {
          Y = Abs(X)
        }
        """,
        {
            "X": lambda rng, shape: np.where(
                np.arange(12).reshape(shape) % 3 == 0, 0.0, rng.standard_normal(shape)
            )
        },
    ),
    # Broadcasting: B is narrower than the output, so its gradient has to be
    # summed back down over the broadcast axis.
    "max": (
        """
        g (float[3,4] A, float[4] B) => (float[3,4] Y) {
          Y = Max(A, B)
        }
        """,
        None,
    ),
    "min": (
        """
        g (float[3,4] A, float[4] B) => (float[3,4] Y) {
          Y = Min(A, B)
        }
        """,
        None,
    ),
    # Exact ties against a constant: A == C at four of the six positions (the
    # other two are strict wins, so both kinds are in the one case). A central
    # difference across a kink is the average of the two one-sided slopes,
    # which is exactly the even split (1/2 each) that _grad_max_min documents.
    "max_ties": (
        """
        g (float[2,3] A) => (float[2,3] Y)
        <float[2,3] C = {0.5, -1.0, 2.0, 0.5, -1.0, 2.0}>
        {
          Y = Max(A, C)
        }
        """,
        {"A": lambda rng, shape: np.array([[0.5, 3.0, 2.0], [0.5, -1.0, 4.0]])},
    ),
    "min_ties": (
        """
        g (float[2,3] A) => (float[2,3] Y)
        <float[2,3] C = {0.5, -1.0, 2.0, 0.5, -1.0, 2.0}>
        {
          Y = Min(A, C)
        }
        """,
        {"A": lambda rng, shape: np.array([[0.5, -3.0, 2.0], [0.5, -1.0, -4.0]])},
    ),
    # Found real and load-bearing, not theoretical: a real NVIDIA Parakeet
    # decoder export (nfcxx docs/notes/axera-audio-speech-op-coverage.md's LSTM/GRU
    # section) has a bare `Squeeze` between its two LSTM layers that
    # `build_backward` refused to walk over at all before `_grad_
    # squeeze_or_unsqueeze` existed.
    "squeeze": (
        """
        g (float[2,1,4] A) => (float[2,4] Y)
        <int64[1] axes = {1}>
        {
          Y = Squeeze(A, axes)
        }
        """,
        None,
    ),
    "unsqueeze": (
        """
        g (float[2,4] A) => (float[2,1,4] Y)
        <int64[1] axes = {1}>
        {
          Y = Unsqueeze(A, axes)
        }
        """,
        None,
    ),
    # `nn.PixelShuffle`'s ONNX form -- the sub-pixel convolution upsampler
    # every real super-resolution architecture surveyed
    # (nfcxx docs/notes/axera-super-resolution-op-coverage.md) uses. `CRD` is
    # what `torch.onnx.export` always emits for `nn.PixelShuffle`; `DCR`
    # (TensorFlow's own convention) is covered too since `_grad_depth_to_
    # space` branches on `mode` and a wrong branch would fail silently, not
    # loudly -- exactly the class of mistake this project's LSTM/GRU gate-
    # order work already found once (an initial `linear_before_reset`
    # assumption off by up to 0.48).
    "depth_to_space_crd": (
        """
        g (float[2,8,3,3] X) => (float[2,2,6,6] Y) {
          Y = DepthToSpace <blocksize = 2, mode = "CRD"> (X)
        }
        """,
        None,
    ),
    "depth_to_space_dcr": (
        """
        g (float[2,8,3,3] X) => (float[2,2,6,6] Y) {
          Y = DepthToSpace <blocksize = 2, mode = "DCR"> (X)
        }
        """,
        None,
    ),
    # Slice with constant parameters, one per shape of the rule: the unit
    # step, a strided step (the selection matrix picks the strided positions
    # exactly, so no Pad or scatter is needed), and two axes at once with
    # negative bounds and an axis that is not the last one (so the Transposes
    # run). Starts/ends/axes/steps are initializers, as they are in every
    # exported model.
    "slice_unit": (
        """
        g (float[4,6] X) => (float[4,4] Y)
        <int64[1] starts = {1}, int64[1] ends = {5}, int64[1] axes = {1}>
        {
          Y = Slice(X, starts, ends, axes)
        }
        """,
        None,
    ),
    "slice_strided": (
        """
        g (float[4,7] X) => (float[4,3] Y)
        <int64[1] starts = {1}, int64[1] ends = {7}, int64[1] axes = {1},
         int64[1] steps = {2}>
        {
          Y = Slice(X, starts, ends, axes, steps)
        }
        """,
        None,
    ),
    "slice_two_axes_negative_bounds": (
        """
        g (float[4,6,5] X) => (float[2,6,3] Y)
        <int64[2] starts = {1,-6}, int64[2] ends = {-1,5}, int64[2] axes = {0,2},
         int64[2] steps = {1,2}>
        {
          Y = Slice(X, starts, ends, axes, steps)
        }
        """,
        None,
    ),
    # Concat over three inputs of different widths, and a negative axis.
    "concat_three_inputs": (
        """
        g (float[2,3] A, float[2,1] B, float[2,4] C) => (float[2,8] Y) {
          Y = Concat <axis = 1> (A, B, C)
        }
        """,
        None,
    ),
    "concat_negative_axis": (
        """
        g (float[2,3] A, float[2,3] B) => (float[4,3] Y) {
          Y = Concat <axis = -2> (A, B)
        }
        """,
        None,
    ),
    # Asymmetric constant-mode Pad: front padding on one axis, back padding
    # on the other. The second case has a nonzero constant value, which is a
    # constant of the forward and so has no gradient of its own.
    "pad_asymmetric": (
        """
        g (float[2,3] X) => (float[3,5] Y)
        <int64[4] pads = {1,0,0,2}>
        {
          Y = Pad <mode = "constant"> (X, pads)
        }
        """,
        None,
    ),
    "pad_nonzero_value": (
        """
        g (float[2,3] X) => (float[4,5] Y)
        <int64[4] pads = {1,1,1,1}, float value = {1.5}>
        {
          Y = Pad(X, pads, value)
        }
        """,
        None,
    ),
    # Expand is a broadcast, so its gradient sums over the broadcast axes:
    # one axis that was a size-1 leading axis of the data, and a rank
    # extension plus a size-1 trailing axis.
    "expand_leading_size_one": (
        """
        g (float[1,4] X) => (float[3,4] Y)
        <int64[2] shape = {3,4}>
        {
          Y = Expand(X, shape)
        }
        """,
        None,
    ),
    "expand_rank_extension": (
        """
        g (float[3,1] X) => (float[2,3,4] Y)
        <int64[3] shape = {2,3,4}>
        {
          Y = Expand(X, shape)
        }
        """,
        None,
    ),
}


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("case", sorted(_CASES), ids=sorted(_CASES))
def test_rule_matches_finite_differences(case, seed):
    # Two draws rather than one: a single random point can miss a sign error
    # on a term that happens to be small there, and the finite difference is
    # cheap at these sizes.
    body, overrides = _CASES[case]
    _check(_model(body), overrides=overrides, seed=seed)


def _exact_gradients(body, feeds, seed, targets):
    """The emitted backward's gradients for ``targets``, as onnxruntime
    computes them -- compared against hand-derived arrays, not a finite
    difference, so the expected values can be exact."""
    backward = _backward_model(_model(body), targets)
    session = ort.InferenceSession(
        backward.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    return session.run([f"grad_{t}" for t in targets], dict(feeds, dY=seed))


# Every value below is a small integer or a half, so the float32 products and
# sums are exact and the comparisons are exact too.
_MINMAX_BODY = """
    g (float[2,3] A, float[3] B) => (float[2,3] Y) {{
      Y = {op}(A, B)
    }}
    """
_MINMAX_A = np.array([[1.0, 3.0, 2.0], [0.0, -1.0, 4.0]], dtype=np.float32)
_MINMAX_B = np.array([2.0, 3.0, -5.0], dtype=np.float32)
_MINMAX_SEED = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)


def test_abs_gradient_is_the_sign_of_the_input_with_zero_at_zero():
    body = """
        g (float[4] X) => (float[4] Y) {
          Y = Abs(X)
        }
        """
    x = np.array([-2.0, 0.0, 3.0, -0.5], dtype=np.float32)
    seed = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    (dx,) = _exact_gradients(body, {"X": x}, seed, ["X"])
    # dX = seed * sign(X): the 0 at x = 0 is the convention, not a slope.
    np.testing.assert_array_equal(dx, [-1.0, 0.0, 3.0, -4.0])


def test_max_routes_the_gradient_to_the_larger_input_and_splits_ties():
    # A = [[1, 3, 2], [0, -1, 4]] against a broadcast B = [2, 3, -5]:
    #   (0,0) B wins; (0,1) tie; (0,2) A wins; (1,0) B wins; (1,1) B wins;
    #   (1,2) A wins. So A's share is [[0, 1/2, 1], [0, 0, 1]] of the seed,
    # and B's share is the complement, summed over the broadcast axis:
    #   dA = [[0, 1, 3], [0, 0, 6]];  dB = [1 + 4, 1 + 5, 0] = [5, 6, 0].
    da, db = _exact_gradients(
        _MINMAX_BODY.format(op="Max"),
        {"A": _MINMAX_A, "B": _MINMAX_B},
        _MINMAX_SEED,
        ["A", "B"],
    )
    np.testing.assert_array_equal(da, [[0.0, 1.0, 3.0], [0.0, 0.0, 6.0]])
    np.testing.assert_array_equal(db, [5.0, 6.0, 0.0])


def test_min_routes_the_gradient_to_the_smaller_input_and_splits_ties():
    # The same inputs under Min: (0,0) A wins; (0,1) tie; (0,2) B wins;
    # (1,0) A wins; (1,1) A wins; (1,2) B wins.
    #   dA = [[1, 1, 0], [4, 5, 0]];  dB = [0 + 0, 1 + 0, 3 + 6] = [0, 1, 9].
    da, db = _exact_gradients(
        _MINMAX_BODY.format(op="Min"),
        {"A": _MINMAX_A, "B": _MINMAX_B},
        _MINMAX_SEED,
        ["A", "B"],
    )
    np.testing.assert_array_equal(da, [[1.0, 1.0, 0.0], [4.0, 5.0, 0.0]])
    np.testing.assert_array_equal(db, [0.0, 1.0, 9.0])


def test_where_routes_the_gradient_by_condition_and_never_to_the_condition():
    body = """
        g (float[3] X, float[2,3] Z) => (float[2,3] Out)
        <bool[2,3] cond = {1, 0, 1, 0, 0, 1}>
        {
          Out = Where(cond, X, Z)
        }
        """
    x = np.array([10.0, 20.0, 30.0], dtype=np.float32)
    z = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    seed = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    dx, dz = _exact_gradients(body, {"X": x, "Z": z}, seed, ["X", "Z"])
    # cond = [[1, 0, 1], [0, 0, 1]]: X takes seed where cond is true, summed
    # over the broadcast axis: [1 + 0, 0 + 0, 3 + 6] = [1, 0, 9].
    # Z takes the complement: [[0, 2, 0], [4, 5, 0]].
    np.testing.assert_array_equal(dx, [1.0, 0.0, 9.0])
    np.testing.assert_array_equal(dz, [[0.0, 2.0, 0.0], [4.0, 5.0, 0.0]])


def test_a_variadic_max_is_refused_rather_than_guessed():
    # Only the two-input form has a single "selected input" to route to.
    body = """
        g (float[3] A, float[3] B, float[3] C) => (float[3] Y) {
          Y = Max(A, B, C)
        }
        """
    model = _model(body)
    with pytest.raises(graph_grad.UnsupportedOpError, match="two-input"):
        graph_grad.build_backward(
            qat_graph.GraphBuilder("bw_"),
            list(model.graph.node),
            _static_shapes(model),
            {"Y": "dY"},
            ["A"],
        )


@pytest.mark.parametrize(
    "op, expected",
    [
        # Max: the selected-A mask is Greater(A, B) then Greater(B, A).
        ("Max", ["Greater", "Cast", "Greater", "Cast"]),
        # Min: the same shape with Less, so the two rules differ only there.
        ("Min", ["Less", "Cast", "Less", "Cast"]),
    ],
)
def test_the_minmax_rules_emit_a_fixed_node_sequence_and_names(op, expected):
    """The exact emitted sequence, names included, for the rules whose C++
    port (``GradMaxMin``) pins the same list in ``graph_grad_test.cpp``. A
    reorder on either side is a parity break, and this is what says so."""
    model = _model(_MINMAX_BODY.format(op=op))
    b = qat_graph.GraphBuilder("bw_")
    grads = graph_grad.build_backward(
        b, list(model.graph.node), _static_shapes(model), {"Y": "dY"}, ["A", "B"]
    )
    assert [n.op_type for n in b.nodes] == expected + [
        "Sub",
        "Add",
        "Mul",
        "Sub",
        "Mul",
        "Mul",
        "ReduceSum",
        "Reshape",
    ]
    assert [n.output[0] for n in b.nodes] == [
        "bw_greater_1" if op == "Max" else "bw_less_1",
        "bw_cast_2",
        "bw_greater_3" if op == "Max" else "bw_less_3",
        "bw_cast_4",
        "bw_sub_5",
        "bw_add_8",
        "bw_mul_9",
        "bw_sub_10",
        "bw_mul_11",
        "bw_mul_12",
        "bw_unbcast_14",
        "bw_unbcast_16",
    ]
    assert grads == {"A": "bw_mul_11", "B": "bw_unbcast_16"}
    assert len(b.initializer) == 4


def test_the_new_rules_are_in_the_python_rule_table_and_the_cpp_port_agrees():
    """Parity of the rule table and emittable-op set, checked without building
    the C++ port: the Python tables against the fixture, and the C++ source's
    own ``Rules()`` and ``BackwardOps()`` against the same Python sets.

    graph_grad_test.cpp and qat_graph_parity_test.cpp check the C++ side the
    other way round, when the C++ is built; this is the check that runs with
    only Python."""
    import os
    import re

    new = {"Abs", "Max", "Min", "Where"}
    assert new <= graph_grad.SUPPORTED_OPS
    assert new <= graph_grad.supported_ops()
    assert not (new & set(graph_grad._PYTHON_ONLY_RULES))

    root = os.path.join(os.path.dirname(__file__), "..", "onnxsim")
    fixture = open(os.path.join(root, "qat_parity_fixtures.txt")).read()
    pinned = {
        line.split(" ", 1)[0]: line.split(" ", 1)[1].split(",")
        for line in fixture.splitlines()
        if line.startswith(("rules ", "backward_ops "))
    }
    assert pinned["rules"] == sorted(graph_grad.SUPPORTED_OPS)
    assert pinned["backward_ops"] == sorted(graph_grad.BACKWARD_OPS)

    cpp = open(os.path.join(root, "graph_grad.cpp")).read()

    def cpp_block(opener, closer):
        start = cpp.index(opener)
        return cpp[start : cpp.index(closer, start)]

    rules_block = cpp_block("Rules() {", "return *rules;")
    cpp_rules = set(re.findall(r'\{"(\w+)", &Grad\w+\}', rules_block))
    assert cpp_rules == set(graph_grad.SUPPORTED_OPS)
    assert new <= cpp_rules

    allow_block = cpp_block("BackwardOps() {", "return *ops;")
    cpp_backward = set(re.findall(r'"(\w+)"', allow_block))
    assert cpp_backward == set(graph_grad.BACKWARD_OPS)


@pytest.mark.parametrize(
    "attributes",
    [
        "",
        "<alpha = 0.75>",
        "<beta = 0.5>",
        "<alpha = 1.5, beta = -0.25>",
        "<transB = 1>",
        "<transA = 1>",
        "<transA = 1, transB = 1, alpha = 0.5, beta = 2.0>",
    ],
    ids=["plain", "alpha", "beta", "alpha_beta", "transB", "transA", "everything"],
)
def test_gemm_honours_its_attributes(attributes):
    """Gemm's four attributes each change the gradient, and getting one of
    them wrong is invisible in the forward -- the Y a wrongly-differentiated
    Gemm produces is still correct."""
    trans_a = "transA = 1" in attributes
    trans_b = "transB = 1" in attributes
    a_shape = "4,3" if trans_a else "3,4"
    b_shape = "5,4" if trans_b else "4,5"
    _check(
        _model(
            f"""
            g (float[{a_shape}] A, float[{b_shape}] B, float[5] C)
                => (float[3,5] Y) {{
              Y = Gemm {attributes} (A, B, C)
            }}
            """
        )
    )


@pytest.mark.parametrize(
    "op", ["Add", "Sub", "Mul", "Div"], ids=["add", "sub", "mul", "div"]
)
@pytest.mark.parametrize(
    "a_shape,b_shape,out_shape",
    [
        ("4,3", "3", "4,3"),
        ("4,1", "1,3", "4,3"),
        ("3", "4,3", "4,3"),
        ("2,3,4", "4", "2,3,4"),
        ("1,3,1", "2,1,4", "2,3,4"),
    ],
    ids=["row", "outer", "left_smaller", "batched", "both_broadcast"],
)
def test_broadcasting_gradients_are_reduced_to_the_input_shape(
    op, a_shape, b_shape, out_shape
):
    """The single most common way a VJP goes quietly wrong: a broadcast
    operand's gradient must be summed over the axes that were replicated, and
    reshaped back to the operand's own shape. A gradient of the wrong shape
    does not fail -- it broadcasts again inside the optimizer and applies a
    multiple of the intended step."""
    overrides = {"B": _away_from_zero} if op == "Div" else None
    _check(
        _model(
            f"""
            g (float[{a_shape}] A, float[{b_shape}] B) => (float[{out_shape}] Y) {{
              Y = {op}(A, B)
            }}
            """
        ),
        overrides=overrides,
    )


@pytest.mark.parametrize(
    "grad_shape,target_shape",
    [
        ((4, 3), (3,)),
        ((4, 3), (1, 3)),
        ((4, 3), (4, 1)),
        ((2, 3, 4), (4,)),
        ((2, 3, 4), (1, 3, 1)),
        ((2, 3, 4), ()),
        ((2, 3, 4), (2, 3, 4)),
    ],
)
def test_reduce_to_matches_a_numpy_broadcast_reduction(grad_shape, target_shape):
    """The broadcast-undoing helper on its own, against the numpy sum it is
    supposed to be."""
    b = qat_graph.GraphBuilder()
    ctx = graph_grad._Backward(b, {})
    out = ctx.reduce_to("G", grad_shape, target_shape)
    reduced = onnx.helper.make_node("Identity", [out], ["R"])
    graph = onnx.helper.make_graph(
        b.nodes + [reduced],
        "reduce_to",
        [
            onnx.helper.make_tensor_value_info(
                "G", onnx.TensorProto.FLOAT, list(grad_shape)
            )
        ],
        [
            onnx.helper.make_tensor_value_info(
                "R", onnx.TensorProto.FLOAT, list(target_shape)
            )
        ],
        initializer=b.initializer,
    )
    model = onnx.helper.make_model(
        graph, opset_imports=[onnx.helper.make_opsetid("", 17)]
    )
    model.ir_version = 8
    onnx.checker.check_model(model)

    g = np.random.default_rng(0).standard_normal(grad_shape).astype(np.float32)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    got = session.run(None, {"G": g})[0]

    offset = len(grad_shape) - len(target_shape)
    axes = tuple(range(offset)) + tuple(
        offset + i
        for i, d in enumerate(target_shape)
        if d == 1 and grad_shape[offset + i] != 1
    )
    expected = g.sum(axis=axes).reshape(target_shape)
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)


# Blocks rather than single ops: gradient accumulation, and the two halves of
# a transformer layer. Kept beside `_CASES` because the allowlist test needs
# both corpora -- accumulation is the only thing that emits an `Add`.
_BLOCKS = {
    "shared_input": """
        g (float[3,4] A, float[3,4] B) => (float[3,4] Y) {
          T = Mul(A, B)
          U = Add(T, A)
          Y = Mul(U, A)
        }
        """,
    "gelu_block": """
        g (float[4,6] X, float[6,8] W1, float[8] B1, float[8,6] W2, float[6] B2)
            => (float[4,6] Y)
        <float half = {0.5}, float one = {1.0}, float inv_sqrt2 = {0.70710678}>
        {
          H = MatMul(X, W1)
          Hb = Add(H, B1)
          S = Mul(Hb, inv_sqrt2)
          E = Erf(S)
          Ep = Add(E, one)
          Hh = Mul(half, Ep)
          G = Mul(Hb, Hh)
          P = MatMul(G, W2)
          Pb = Add(P, B2)
          Y = Add(Pb, X)
        }
        """,
    "attention_block": """
        g (float[2,3,4] Q, float[2,3,4] K, float[2,3,4] V) => (float[2,3,4] Y)
        <float scale = {0.5}>
        {
          Kt = Transpose <perm = [0, 2, 1]> (K)
          L = MatMul(Q, Kt)
          Ls = Mul(L, scale)
          P = Softmax (Ls)
          Y = MatMul(P, V)
        }
        """,
}


def test_a_tensor_consumed_twice_sums_its_gradients():
    """``A`` reaches the output down two paths, so its gradient is the sum of
    both. Dropping one is the classic residual-connection bug, and it is
    invisible unless the two paths are compared against a reference."""
    backward = _check(_model(_BLOCKS["shared_input"]))
    # The sum is a real Add in the graph, not an accident of the arithmetic.
    assert sum(node.op_type == "Add" for node in backward.graph.node) >= 1


def test_a_gradient_seeded_on_an_intermediate_tensor_is_added_in():
    """Seeding an intermediate value adds to what the slice itself
    contributes to it, which is what an auxiliary loss on an activation
    means. Checked against the equivalent single-seed graph rather than
    against a number, so the claim being tested is the additivity itself."""
    model = _model(
        """
        g (float[3,4] A) => (float[3,4] Y) {
          H = Mul(A, A)
          Y = Tanh(H)
        }
        """
    )
    shapes = _static_shapes(model)
    b = qat_graph.GraphBuilder("bw_")
    grads = graph_grad.build_backward(
        b, list(model.graph.node), shapes, {"Y": "dY", "H": "dH"}, ["A"]
    )
    nodes = list(model.graph.node) + list(b.nodes)
    nodes.append(onnx.helper.make_node("Identity", [grads["A"]], ["grad_A"]))
    graph = onnx.helper.make_graph(
        nodes,
        "seeded",
        list(model.graph.input)
        + [
            onnx.helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT, [3, 4])
            for n in ("dY", "dH")
        ],
        [onnx.helper.make_tensor_value_info("grad_A", onnx.TensorProto.FLOAT, [3, 4])],
        initializer=list(b.initializer),
    )
    # Both Mul and Tanh are templated rules (see graph_grad.py's "Templated
    # rules" section), so b.functions may hold model-local functions that
    # need attaching and inlining -- exactly what _backward_model above does,
    # spelled out here since this test needs two simultaneous seeds and so
    # cannot reuse that single-seed helper.
    opset_imports = [onnx.helper.make_opsetid("", 17)]
    opset_imports += [onnx.helper.make_opsetid(fn.domain, 1) for fn in b.functions]
    model2 = onnx.helper.make_model(
        graph, functions=list(b.functions), opset_imports=opset_imports
    )
    model2.ir_version = 8
    onnx.checker.check_model(model2)
    if b.functions:
        model2 = onnx.inliner.inline_local_functions(model2)

    rng = np.random.default_rng(7)
    a = rng.standard_normal((3, 4)).astype(np.float32)
    dy = rng.standard_normal((3, 4)).astype(np.float32)
    dh = rng.standard_normal((3, 4)).astype(np.float32)
    session = ort.InferenceSession(
        model2.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    both = session.run(None, {"A": a, "dY": dy, "dH": dh})[0]
    only_y = session.run(None, {"A": a, "dY": dy, "dH": np.zeros_like(dh)})[0]
    only_h = session.run(None, {"A": a, "dY": np.zeros_like(dy), "dH": dh})[0]
    np.testing.assert_allclose(both, only_y + only_h, rtol=1e-5, atol=1e-6)
    # dL/dH = dh flowing through H = A*A gives 2*A*dh; a sanity anchor on the
    # intermediate seed actually being used at all.
    np.testing.assert_allclose(only_h, 2.0 * a * dh, rtol=1e-5, atol=1e-6)


def test_a_quantize_dequantize_sandwich_passes_the_seed_through():
    """Straight-through estimation for fake quantization: the true gradient
    of rounding is zero almost everywhere, so QAT convention passes the seed
    through both `QuantizeLinear` and `DequantizeLinear` unchanged -- the
    pair differentiates as the identity and emits no nodes at all."""
    model = _model(
        """
        g (float[2,3] A) => (float[2,3] Y) {
          Q = QuantizeLinear (A, s, zp)
          Y = DequantizeLinear (Q, s, zp)
        }
        """
    )
    model.graph.initializer.extend(
        [
            numpy_helper.from_array(np.array(0.05, dtype=np.float32), name="s"),
            numpy_helper.from_array(np.array(0, dtype=np.int8), name="zp"),
        ]
    )
    shapes = _static_shapes(model)
    b = qat_graph.GraphBuilder("bw_")
    grads = graph_grad.build_backward(
        b, list(model.graph.node), shapes, {"Y": "dY"}, ["A"]
    )
    # Straight-through: no backward nodes emitted, the gradient is the seed.
    assert len(b.nodes) == 0
    nodes = list(model.graph.node)
    nodes.append(onnx.helper.make_node("Identity", [grads["A"]], ["grad_A"]))
    graph = onnx.helper.make_graph(
        nodes,
        "ste",
        list(model.graph.input)
        + [onnx.helper.make_tensor_value_info("dY", onnx.TensorProto.FLOAT, [2, 3])],
        [onnx.helper.make_tensor_value_info("grad_A", onnx.TensorProto.FLOAT, [2, 3])],
        initializer=list(model.graph.initializer),
    )
    model2 = onnx.helper.make_model(
        graph, opset_imports=[onnx.helper.make_opsetid("", 17)]
    )
    model2.ir_version = 8
    onnx.checker.check_model(model2)

    rng = np.random.default_rng(11)
    a = rng.standard_normal((2, 3)).astype(np.float32)
    dy = rng.standard_normal((2, 3)).astype(np.float32)
    session = ort.InferenceSession(
        model2.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (got,) = session.run(None, {"A": a, "dY": dy})
    np.testing.assert_array_equal(got, dy)


def test_a_transformer_style_block_end_to_end():
    """Two linear layers, a GELU in its exact ``erf`` form, and a residual
    Add -- the shape :mod:`onnxsim.brecq` cannot currently reconstruct
    because its block discovery only walks a linear MatMul chain, and the
    reason this module exists (``docs/qat.md``, deliverable B).

    Note ``X`` feeds both the first projection and the residual, so this also
    exercises gradient accumulation through a whole block rather than through
    a three-node toy.
    """
    _check(_model(_BLOCKS["gelu_block"]))


def test_an_attention_style_block_end_to_end():
    """The other half of a transformer block: a scaled dot product, a
    Softmax, and a second MatMul, batched over heads."""
    _check(_model(_BLOCKS["attention_block"]))


def test_the_emitted_backward_stays_inside_the_operator_allowlist():
    """Every rule at once, checked against :data:`graph_grad.BACKWARD_OPS`.

    The allowlist is not decoration: this machinery exists so a training step
    can run on WebGPU and NPU execution providers, and a backward graph using
    an op none of them implement would pass every numerical test above and
    still be useless for what it is for.
    """
    emitted = set()
    bodies = [body for body, _ in _CASES.values()] + list(_BLOCKS.values())
    for body in bodies:
        model = _model(body)
        targets = [value.name for value in model.graph.input]
        # _backward_model attaches and inlines any templated rule's
        # model-local function (see its own docstring) -- needed here too,
        # not just by the numeric tests, since a templated rule's raw call
        # node is not itself an op in BACKWARD_OPS.
        backward = _backward_model(model, targets)
        forward_ops = {node.op_type for node in model.graph.node}
        # _backward_model's own copy-out Identity nodes (named "grad_<target>"
        # there), excluded the same way -- a genuine Identity a rule emitted
        # (GradAddTemplated's inlined body) is not scaffolding and must count.
        copy_out_names = {f"grad_{t}" for t in targets}
        emitted |= {
            node.op_type
            for node in backward.graph.node
            if node.output[0] not in copy_out_names
        } - forward_ops

    # Exact equality, both ways: nothing escapes the allowlist, and the
    # allowlist is not padded with ops no rule can actually produce.
    assert emitted == set(graph_grad.BACKWARD_OPS)

    # And this module's own allowlist has to sit inside the package-wide one a
    # step graph is held to -- an emitted backward is appended to the same
    # builder as the forward, so anything it can produce is something the
    # execution provider has to be able to run.
    assert graph_grad.BACKWARD_OPS <= qat_graph.EP_FRIENDLY_OPS


def test_an_unsupported_op_is_refused():
    """No rule means no gradient -- not a zero, not a straight-through
    approximation. Refusing is recoverable; a quietly wrong gradient is
    not."""
    model = _model(
        """
        g (float[3,4] A) => (float[3,4] Y) {
          Y = Sin(A)
        }
        """
    )
    b = qat_graph.GraphBuilder()
    with pytest.raises(graph_grad.UnsupportedOpError, match="Sin"):
        graph_grad.build_backward(
            b, list(model.graph.node), _static_shapes(model), {"Y": "dY"}, ["A"]
        )


def test_an_unsupported_op_is_refused_even_when_no_gradient_reaches_it():
    """The refusal is a property of the slice, not of where the seed happens
    to reach: a caller should learn its block is out of scope from the block,
    not from which tensor it asked about."""
    model = _model(
        """
        g (float[3,4] A) => (float[3,4] Y, float[3,4] Z) {
          Y = Relu(A)
          Z = Sin(A)
        }
        """
    )
    b = qat_graph.GraphBuilder()
    with pytest.raises(graph_grad.UnsupportedOpError, match="Sin"):
        graph_grad.build_backward(
            b, list(model.graph.node), _static_shapes(model), {"Y": "dY"}, ["A"]
        )


def test_a_control_flow_op_refusal_hints_at_simplify():
    """``If``/``Loop``/``Scan`` are refused like any other uncovered op type
    (see :func:`test_an_unsupported_op_is_refused`), but the message adds one
    extra sentence for these specifically: a caller hitting this is often
    looking at an ``If`` a tracer inserted for something statically
    resolvable, which ``onnxsim.onnx_simplifier.simplify()``'s
    ``eliminate_if_with_const_cond`` pass already eliminates on its own, so
    the fix is usually "simplify first," not "teach graph_grad control
    flow." An ordinary unsupported op (``Sin``) gets no such hint -- it isn't
    something simplify would ever remove."""
    model = _model(
        """
        g (float[3,4] A, bool cond) => (float[3,4] Y) {
          Y = If <
            then_branch = then_graph () => (float[3,4] T) { T = Identity(A) },
            else_branch = else_graph () => (float[3,4] E) { E = Identity(A) }
          > (cond)
        }
        """
    )
    b = qat_graph.GraphBuilder()
    with pytest.raises(graph_grad.UnsupportedOpError, match="simplify"):
        graph_grad.build_backward(
            b, list(model.graph.node), _static_shapes(model), {"Y": "dY"}, ["A"]
        )

    with pytest.raises(graph_grad.UnsupportedOpError) as excinfo:
        graph_grad.build_backward(
            qat_graph.GraphBuilder(),
            list(
                _model(
                    """
                    g (float[3,4] A) => (float[3,4] Y) {
                      Y = Sin(A)
                    }
                    """
                ).graph.node
            ),
            {"A": [3, 4], "Y": [3, 4]},
            {"Y": "dY"},
            ["A"],
        )
    assert "simplify" not in str(excinfo.value)


def test_a_matmul_with_a_1d_operand_is_refused():
    """A covered op type in a configuration the rule does not handle is
    refused the same way an uncovered op type is -- the caller's remedy is
    the same either way."""
    model = _model(
        """
        g (float[3,4] A, float[4] B) => (float[3] Y) {
          Y = MatMul(A, B)
        }
        """
    )
    b = qat_graph.GraphBuilder()
    with pytest.raises(graph_grad.UnsupportedOpError, match="1-D"):
        graph_grad.build_backward(
            b, list(model.graph.node), _static_shapes(model), {"Y": "dY"}, ["A"]
        )


def test_a_gather_with_rank_2_indices_is_refused():
    """Batched lookups (``indices: [batch, seq]``) are a real use case, but
    the one-hot-matmul construction only handles a scalar or a rank-1 index
    vector here -- see :func:`onnxsim.graph_grad._grad_gather` for why a
    higher rank is refused rather than risked."""
    model = _model(
        """
        g (float[5,3] data) => (float[2,2,3] Y)
        <int64[2,2] idx = {0, 1, 2, 3}>
        {
          Y = Gather(data, idx)
        }
        """
    )
    b = qat_graph.GraphBuilder()
    with pytest.raises(graph_grad.UnsupportedOpError, match="rank-2"):
        graph_grad.build_backward(
            b, list(model.graph.node), _static_shapes(model), {"Y": "dY"}, ["data"]
        )


def _emitted(model: onnx.ModelProto):
    """The backward a model's nodes emit, as comparable plain data.

    Node op types, names and attributes plus every initializer's name, shape
    and values -- the same things ``onnx/qat_parity_fixtures.txt`` compares,
    and for the same reason: the builder's counter makes the names, so two
    emissions with equal names ran the same operations in the same order.
    """
    shapes = _static_shapes(model)
    b = qat_graph.GraphBuilder("bw_")
    graph_grad.build_backward(
        b,
        list(model.graph.node),
        shapes,
        {model.graph.output[0].name: "dY"},
        [value.name for value in model.graph.input],
    )
    nodes = [
        (
            n.op_type,
            list(n.input),
            list(n.output),
            [onnx.helper.printable_attribute(a) for a in n.attribute],
        )
        for n in b.nodes
    ]
    initializers = [
        (t.name, list(t.dims), t.data_type, onnx.numpy_helper.to_array(t).tolist())
        for t in b.initializer
    ]
    return nodes, initializers


@pytest.mark.parametrize(
    "auto_pad,pads,in_shape,out_shape",
    [
        ("VALID", "0, 0, 0, 0", "1,2,5,5", "1,2,3,3"),
        ("SAME_UPPER", "1, 0, 1, 1", "1,2,5,6", "1,2,3,3"),
        ("SAME_LOWER", "1, 1, 1, 0", "1,2,5,6", "1,2,3,3"),
        ("SAME_UPPER", "1, 0, 1, 1", "1,1,5,6", "1,2,3,3"),
    ],
    ids=["valid", "same_upper", "same_lower", "same_upper_single_channel"],
)
def test_auto_pad_resolves_to_the_padding_the_spec_asks_for(
    auto_pad, pads, in_shape, out_shape
):
    """``auto_pad`` is resolved at build time, so the gradient of a
    ``SAME_UPPER`` convolution must be *the same graph* as the gradient of the
    explicitly padded one it stands for.

    The expected padding is written out here rather than recomputed: 5 and 6
    against a 3-wide kernel at stride 2 need 2 and 1 pads, and SAME_UPPER puts
    the odd one at the end where SAME_LOWER puts it at the beginning. This is
    the check that a misreading of the spec cannot pass.

    It is also the only check ``VALID`` gets, and the reason is worth
    recording: onnx's reference evaluator computes ``auto_pad="VALID"`` as if
    it were ``SAME`` (a 5x5 input through a 3x3 kernel comes back 5x5 rather
    than 3x3), and it disagrees with onnxruntime on ``SAME_UPPER`` for a
    single-channel input as well. Both were checked against onnxruntime and
    against a hand-written convolution when this rule was written; the
    finite-difference cases above therefore avoid exactly those two shapes,
    and the equivalence here covers them instead.
    """
    strides = "" if auto_pad == "VALID" else "strides = [2, 2], "
    channels = in_shape.split(",")[1]
    features = out_shape.split(",")[1]
    automatic = _model(
        f"""
        g (float[{in_shape}] A, float[{features},{channels},3,3] B)
            => (float[{out_shape}] Y) {{
          Y = Conv <{strides}auto_pad = "{auto_pad}"> (A, B)
        }}
        """
    )
    explicit = _model(
        f"""
        g (float[{in_shape}] A, float[{features},{channels},3,3] B)
            => (float[{out_shape}] Y) {{
          Y = Conv <{strides}pads = [{pads}]> (A, B)
        }}
        """
    )
    assert _emitted(automatic) == _emitted(explicit)


def test_maxpool_same_lower_resolves_to_the_padding_the_spec_asks_for():
    """The pooling equivalent of the Conv check above, for the one auto_pad
    spelling ``_CASES`` cannot finite-difference directly.

    5 and 6 against a 3-wide kernel at stride 2 need 2 and 1 pads
    respectively, so SAME_LOWER puts the odd one at the *beginning* --
    ``pads = [1, 1, 1, 0]`` -- where SAME_UPPER (already differenced in
    ``_CASES`` as ``maxpool_same_upper``) puts it at the end. onnx's own
    reference evaluator computes the wrong *output shape* for a MaxPool with
    auto_pad=SAME_LOWER (checked against onnxruntime when this rule was
    written -- shape ``(1, 2, 2, 3)`` instead of ``(1, 2, 3, 3)``), which
    rules out finite-differencing this one the way every other case here is
    checked; this equivalence covers it instead.
    """
    automatic = _model(
        """
        g (float[1,2,5,6] A) => (float[1,2,3,3] Y) {
          Y = MaxPool <kernel_shape = [3, 3], strides = [2, 2],
                       auto_pad = "SAME_LOWER"> (A)
        }
        """
    )
    explicit = _model(
        """
        g (float[1,2,5,6] A) => (float[1,2,3,3] Y) {
          Y = MaxPool <kernel_shape = [3, 3], strides = [2, 2],
                       pads = [1, 1, 1, 0]> (A)
        }
        """
    )
    assert _emitted(automatic) == _emitted(explicit)


def test_a_convolutions_gradient_contains_no_convolution():
    """The design claim of :func:`onnxsim.graph_grad._grad_conv`, checked
    rather than only argued.

    ``dX`` is naturally a ``ConvTranspose`` and ``dW`` a ``Conv``, and neither
    is in :data:`onnxsim.qat_graph.EP_FRIENDLY_OPS` -- the note beside that
    set records what their coverage on the WebGPU and WebNN backends actually
    is and why it was not enough. So the rule is written as im2col instead,
    and what it emits has to stay inside the allowlist like every other rule.
    """
    model = _model(_CASES["conv_grouped"][0])
    b = qat_graph.GraphBuilder()
    graph_grad.build_backward(
        b,
        list(model.graph.node),
        _static_shapes(model),
        {"Y": "dY"},
        ["A", "B"],
    )
    emitted = {node.op_type for node in b.nodes}
    assert not emitted & {"Conv", "ConvTranspose"}
    assert emitted <= graph_grad.BACKWARD_OPS
    # And the one operator this rule needed that arithmetic does not give: a
    # Gather with a constant index, the same shape of thing gather_rows was
    # admitted to EP_FRIENDLY_OPS for.
    assert "Gather" in emitted


@pytest.mark.parametrize(
    "body,fragment",
    [
        (
            """
            g (float[2,3] A, float[3,4] B) => (float[2,4] Y) {
              Y = Conv(A, B)
            }
            """,
            "spatial dimension",
        ),
        (
            """
            g (float[1,4,5,5] A, float[4,2,3,3] B) => (float[1,4,3,3] Y) {
              Y = Conv <group = 3> (A, B)
            }
            """,
            "group=3",
        ),
        (
            """
            g (float[1,4,5,5] A, float[2,2,3,3] B) => (float[1,2,3,3] Y) {
              Y = Conv(A, B)
            }
            """,
            "channels per group",
        ),
        (
            """
            g (float[1,2,5,5] A, float[2,2,3,3] B) => (float[1,2,3,3] Y) {
              Y = Conv <kernel_shape = [2, 2]> (A, B)
            }
            """,
            "kernel_shape",
        ),
        (
            """
            g (float[1,2,5,5] A, float[2,2,3,3] B) => (float[1,2,3,3] Y) {
              Y = Conv <auto_pad = "SAME"> (A, B)
            }
            """,
            "auto_pad",
        ),
        (
            """
            g (float[1,2,5,5] A, float[2,2,3,3] B) => (float[1,2,3,3] Y) {
              Y = Conv <strides = [2]> (A, B)
            }
            """,
            "one entry per spatial axis",
        ),
        (
            """
            g (float[1,2,4,4] A, float[3,2,3,3] B, float[1,3] C)
                => (float[1,3,2,2] Y) {
              Y = Conv(A, B, C)
            }
            """,
            "B has shape",
        ),
    ],
    ids=[
        "no_spatial_axis",
        "group_does_not_divide",
        "weight_channel_mismatch",
        "kernel_shape_disagrees",
        "unknown_auto_pad",
        "wrong_strides_length",
        "bias_not_rank_1",
    ],
)
def test_a_conv_this_rule_cannot_invert_is_refused(body, fragment):
    """A convolution whose geometry does not add up is refused by name.

    This is the boundary that matters most for this rule, because its whole
    method is to precompute *where every element came from*: a misread
    attribute does not produce an error at build time or a wrong shape at run
    time, it produces index tables that gather the wrong elements, and the
    gradient that comes out is finite, correctly shaped and wrong. So each
    disagreement between the attributes, the weight and the declared output
    is refused rather than resolved in favour of one of them.
    """
    model = _model(body)
    # The parser accepts these; onnx's own shape inference is not asked,
    # because several of them are exactly the case where it would object
    # first and the point is what this module does with them.
    shapes = {
        value.name: [d.dim_value for d in value.type.tensor_type.shape.dim]
        for value in list(model.graph.input) + list(model.graph.output)
    }
    with pytest.raises(graph_grad.UnsupportedOpError, match=fragment):
        graph_grad.build_backward(
            qat_graph.GraphBuilder(),
            list(model.graph.node),
            shapes,
            {"Y": "dY"},
            ["A"],
        )


def test_a_conv_whose_output_shape_does_not_follow_is_refused():
    """The catch-all the rest of the refusals lean on: whatever the
    attributes say, the geometry they resolve to has to reproduce the output
    shape the node itself declares.

    Written with the shapes passed in by hand rather than inferred, since a
    model this inconsistent is one onnx's shape inference rejects outright --
    which is the point: ``build_backward`` is given shapes by its caller, and
    a caller that got them from somewhere else must not be trusted to have
    got them right.
    """
    model = _model(
        """
        g (float[1,2,5,5] A, float[2,2,3,3] B) => (float[1,2,3,3] Y) {
          Y = Conv(A, B)
        }
        """
    )
    shapes = {"A": [1, 2, 5, 5], "B": [2, 2, 3, 3], "Y": [1, 2, 4, 4]}
    with pytest.raises(graph_grad.UnsupportedOpError, match="does not follow from"):
        graph_grad.build_backward(
            qat_graph.GraphBuilder(),
            list(model.graph.node),
            shapes,
            {"Y": "dY"},
            ["A"],
        )


@pytest.mark.parametrize(
    "op", ["MaxPool", "AveragePool"], ids=["maxpool", "averagepool"]
)
@pytest.mark.parametrize(
    "attributes,fragment",
    [
        ("", "kernel_shape"),
        ("<kernel_shape = [3, 3], strides = [2]>", "one entry per spatial axis"),
        (
            '<kernel_shape = [3, 3], strides = [2, 2], auto_pad = "SAME">',
            "auto_pad",
        ),
        (
            "<kernel_shape = [2, 2], strides = [2, 2], ceil_mode = 1>",
            "ceil_mode",
        ),
    ],
    ids=["no_kernel_shape", "wrong_strides_length", "unknown_auto_pad", "ceil_mode"],
)
def test_a_pool_this_rule_cannot_invert_is_refused(op, attributes, fragment):
    """A ``MaxPool``/``AveragePool`` whose geometry does not add up, or whose
    ``ceil_mode``/``auto_pad`` this rule refuses to guess at, is refused by
    name -- the same discipline :func:`_conv_geometry` is held to, since
    :func:`_pool_geometry` is written to the same standard.

    ``ceil_mode=1`` is deliberately never made to work here (see
    ``_pool_geometry``'s docstring): it can put a window's far edge fully
    inside the padding, a case runtimes do not agree on, and this rule cannot
    reproduce a convention it has not pinned down.
    """
    # The declared output shape only has to be one the parser accepts -- each
    # of these is refused before _pool_geometry ever reaches its own
    # output-shape check.
    model = _model(
        f"""
        g (float[1,2,5,5] A) => (float[1,2,2,2] Y) {{
          Y = {op} {attributes} (A)
        }}
        """
    )
    shapes = {
        value.name: [d.dim_value for d in value.type.tensor_type.shape.dim]
        for value in list(model.graph.input) + list(model.graph.output)
    }
    with pytest.raises(graph_grad.UnsupportedOpError, match=fragment):
        graph_grad.build_backward(
            qat_graph.GraphBuilder(),
            list(model.graph.node),
            shapes,
            {"Y": "dY"},
            ["A"],
        )


@pytest.mark.parametrize(
    "op", ["MaxPool", "AveragePool"], ids=["maxpool", "averagepool"]
)
def test_a_pool_with_a_window_that_is_entirely_padding_is_refused(op):
    """A geometry where some window has no non-padding element in it at all
    -- the pooling analogue of dividing by zero. ``kernel_shape=[1]`` with a
    pad of 1 on each side of a length-1 input puts the first and last of the
    three output windows entirely in the padding, which this rule refuses
    rather than emitting a graph that divides by zero (AveragePool's
    divisor) or a tie count of zero (MaxPool's credit) at run time.
    """
    model = _model(
        f"""
        g (float[1,1,1] A) => (float[1,1,3] Y) {{
          Y = {op} <kernel_shape = [1], pads = [1, 1]> (A)
        }}
        """
    )
    with pytest.raises(graph_grad.UnsupportedOpError, match="no non-padding elements"):
        graph_grad.build_backward(
            qat_graph.GraphBuilder(),
            list(model.graph.node),
            {"A": [1, 1, 1], "Y": [1, 1, 3]},
            {"Y": "dY"},
            ["A"],
        )


@pytest.mark.parametrize(
    "body,fragment",
    [
        (
            """
            g (float[3] X, float[3] S, float[3] Bs, float[3] M, float[3] V)
                => (float[3] Y) {
              Y = BatchNormalization(X, S, Bs, M, V)
            }
            """,
            "channel axis",
        ),
        (
            """
            g (float[1,3,4,4] X, float[2] S, float[3] Bs, float[3] M, float[3] V)
                => (float[1,3,4,4] Y) {
              Y = BatchNormalization(X, S, Bs, M, V)
            }
            """,
            "scale has shape",
        ),
        (
            """
            g (float[1,3,4,4] X, float[3] S, float[2] Bs, float[3] M, float[3] V)
                => (float[1,3,4,4] Y) {
              Y = BatchNormalization(X, S, Bs, M, V)
            }
            """,
            "B has shape",
        ),
        (
            """
            g (float[1,3,4,4] X, float[3] S, float[3] Bs, float[2] M, float[3] V)
                => (float[1,3,4,4] Y) {
              Y = BatchNormalization(X, S, Bs, M, V)
            }
            """,
            "mean has shape",
        ),
        (
            """
            g (float[1,3,4,4] X, float[3] S, float[3] Bs, float[3] M, float[2] V)
                => (float[1,3,4,4] Y) {
              Y = BatchNormalization(X, S, Bs, M, V)
            }
            """,
            "var has shape",
        ),
    ],
    ids=[
        "no_batch_or_channel_axis",
        "scale_shape_mismatch",
        "bias_shape_mismatch",
        "mean_shape_mismatch",
        "var_shape_mismatch",
    ],
)
def test_a_batch_norm_this_rule_cannot_invert_is_refused(body, fragment):
    """A ``BatchNormalization`` whose rank or per-channel operand shapes
    don't add up is refused by name -- the same discipline
    :func:`_conv_geometry`/:func:`_pool_geometry` are held to.

    ``training_mode=1`` gets no case here: per the spec it always comes with
    three declared outputs, so it is already refused by
    :func:`build_backward`'s own single-output check (see
    :func:`test_a_maxpools_indices_output_is_refused` for the same shape of
    refusal on ``MaxPool``'s ``Indices``), and there is no spec-conformant
    graph left to construct that would reach a training_mode-specific check
    in the rule itself.
    """
    model = _model(body)
    shapes = {
        value.name: [d.dim_value for d in value.type.tensor_type.shape.dim]
        for value in list(model.graph.input) + list(model.graph.output)
    }
    with pytest.raises(graph_grad.UnsupportedOpError, match=fragment):
        graph_grad.build_backward(
            qat_graph.GraphBuilder(),
            list(model.graph.node),
            shapes,
            {"Y": "dY"},
            ["X"],
        )


def test_a_batch_norms_training_mode_output_is_refused():
    """``training_mode=1`` -- computing batch statistics live rather than
    taking fixed running ones -- is refused the same way ``MaxPool``'s
    ``Indices`` output is: the spec requires three outputs
    (``Y``, ``running_mean``, ``running_var``) whenever ``training_mode=1``,
    so :func:`build_backward`'s own single-output check refuses it before
    :func:`onnxsim.graph_grad._grad_batch_normalization` ever runs.
    """
    model = onnx.parser.parse_model(
        f"{_HEADER}\n"
        """
        g (float[1,2,3,3] X, float[2] S, float[2] Bs, float[2] M, float[2] V)
            => (float[1,2,3,3] Y, float[2] RM, float[2] RV) {
          Y, RM, RV = BatchNormalization <training_mode = 1> (X, S, Bs, M, V)
        }
        """
    )
    with pytest.raises(graph_grad.UnsupportedOpError, match="3 outputs"):
        graph_grad.build_backward(
            qat_graph.GraphBuilder(),
            list(model.graph.node),
            {
                "X": [1, 2, 3, 3],
                "S": [2],
                "Bs": [2],
                "M": [2],
                "V": [2],
                "Y": [1, 2, 3, 3],
            },
            {"Y": "dY"},
            ["X"],
        )


@pytest.mark.parametrize(
    "body,fragment",
    [
        (
            """
            g (float[4,3] X, float[3] S, float[3] Bs) => (float[4,3] Y) {
              Y = InstanceNormalization(X, S, Bs)
            }
            """,
            "spatial dimension",
        ),
        (
            """
            g (float[1,3,4,4] X, float[2] S, float[3] Bs) => (float[1,3,4,4] Y) {
              Y = InstanceNormalization(X, S, Bs)
            }
            """,
            "scale has shape",
        ),
        (
            """
            g (float[1,3,4,4] X, float[3] S, float[2] Bs) => (float[1,3,4,4] Y) {
              Y = InstanceNormalization(X, S, Bs)
            }
            """,
            "B has shape",
        ),
    ],
    ids=["no_spatial_axis", "scale_shape_mismatch", "bias_shape_mismatch"],
)
def test_an_instance_norm_this_rule_cannot_invert_is_refused(body, fragment):
    """The ``InstanceNormalization`` analogue of the ``BatchNormalization``
    refusals above: a rank with no spatial axis at all, or a ``scale``/``B``
    that does not have one entry per channel."""
    model = _model(body)
    shapes = {
        value.name: [d.dim_value for d in value.type.tensor_type.shape.dim]
        for value in list(model.graph.input) + list(model.graph.output)
    }
    with pytest.raises(graph_grad.UnsupportedOpError, match=fragment):
        graph_grad.build_backward(
            qat_graph.GraphBuilder(),
            list(model.graph.node),
            shapes,
            {"Y": "dY"},
            ["X"],
        )


def test_a_maxpools_indices_output_is_refused():
    """``MaxPool``'s optional second output is refused the same way any
    multi-output node is -- ``build_backward``'s own single-output check,
    which runs before any rule does -- rather than by a check in
    ``_grad_maxpool`` itself. There is nothing this rule could sensibly
    return a gradient *for* on an integer ``Indices`` tensor anyway, so the
    existing refusal already covers it exactly.
    """
    model = onnx.parser.parse_model(
        f"{_HEADER}\n"
        """
        g (float[1,1,4,4] A) => (float[1,1,2,2] Y) {
          Y, Ind = MaxPool <kernel_shape = [2, 2], strides = [2, 2]> (A)
        }
        """
    )
    with pytest.raises(graph_grad.UnsupportedOpError, match="2 outputs"):
        graph_grad.build_backward(
            qat_graph.GraphBuilder(),
            list(model.graph.node),
            {"A": [1, 1, 4, 4], "Y": [1, 1, 2, 2]},
            {"Y": "dY"},
            ["A"],
        )


def test_ambiguous_reduced_axes_are_refused():
    """``[3, 3] -> [3]`` with ``keepdims=0`` could have reduced either axis,
    and the two answers put the gradient in different places. The axes are a
    tensor input the slice does not carry, so this is refused rather than
    guessed."""
    model = _model(
        """
        g (float[3,3] A) => (float[3] Y)
        <int64[1] axes = {0}>
        {
          Y = ReduceSum <keepdims = 0> (A, axes)
        }
        """
    )
    b = qat_graph.GraphBuilder()
    with pytest.raises(graph_grad.UnsupportedOpError, match="ambiguous"):
        graph_grad.build_backward(
            b, list(model.graph.node), _static_shapes(model), {"Y": "dY"}, ["A"]
        )


def test_a_disconnected_target_is_refused():
    """Returning a zero gradient for a target nothing reaches would hide a
    wrong slice or a typo in a parameter name."""
    model = _model(
        """
        g (float[3,4] A, float[3,4] B) => (float[3,4] Y) {
          Y = Relu(A)
        }
        """
    )
    b = qat_graph.GraphBuilder()
    with pytest.raises(ValueError, match="no gradient reaches"):
        graph_grad.build_backward(
            b, list(model.graph.node), _static_shapes(model), {"Y": "dY"}, ["A", "B"]
        )


def test_a_missing_shape_is_refused():
    """Shapes are what makes undoing a broadcast possible at build time;
    a missing one has to be an error, not a shrug."""
    model = _model(
        """
        g (float[4,3] A, float[3] B) => (float[4,3] Y) {
          Y = Mul(A, B)
        }
        """
    )
    b = qat_graph.GraphBuilder()
    with pytest.raises(ValueError, match="no static shape"):
        graph_grad.build_backward(
            b, list(model.graph.node), {"Y": [4, 3], "A": [4, 3]}, {"Y": "dY"}, ["A"]
        )


def test_the_backward_composes_into_a_step_graph_that_trains():
    """The point of emitting ONNX rather than computing numbers: the result
    drops straight into :mod:`onnxsim.qat_graph`'s Adam step and optimizes,
    on whatever execution provider the caller names.

    The task is deliberately one no hand-derived gradient in this repo covers
    -- fitting a two-layer block with a GELU in the middle against a teacher's
    output, which is exactly ``docs/qat.md``'s block reconstruction in
    miniature.
    """
    rows, k, hidden = 16, 4, 6
    forward = _model(
        f"""
        g (float[{rows},{k}] x, float[{k},{hidden}] w1, float[{hidden},{k}] w2)
            => (float[{rows},{k}] y_hat)
        <float half = {{0.5}}, float one = {{1.0}}, float inv_sqrt2 = {{0.70710678}}>
        {{
          h = MatMul(x, w1)
          s = Mul(h, inv_sqrt2)
          e = Erf(s)
          ep = Add(e, one)
          hh = Mul(half, ep)
          gelu = Mul(h, hh)
          y_hat = MatMul(gelu, w2)
        }}
        """
    )
    shapes = _static_shapes(forward)

    b = qat_graph.GraphBuilder()
    b.nodes.extend(forward.graph.node)
    b.initializer.extend(forward.graph.initializer)
    diff = b.sub("y_hat", "y")
    dl_dy = b.mul(diff, b.const(2.0 / (rows * k)))
    grads = graph_grad.build_backward(
        b, list(forward.graph.node), shapes, {"y_hat": dl_dy}, ["w2"]
    )
    w2_next, m_next, v_next = qat_graph.adam_update(
        b, "w2", grads["w2"], "m", "vv", "lr", "m_correction", "v_correction"
    )
    step = qat_graph.make_step_graph(
        b,
        constants={
            "x": ([rows, k], onnx.TensorProto.FLOAT),
            "y": ([rows, k], onnx.TensorProto.FLOAT),
            "w1": ([k, hidden], onnx.TensorProto.FLOAT),
        },
        state={
            "w2": ([hidden, k], w2_next),
            "m": ([hidden, k], m_next),
            "vv": ([hidden, k], v_next),
        },
        scalars=["lr", "m_correction", "v_correction"],
        loss=b.mean_square(diff),
    )
    onnx.checker.check_model(step.model)

    rng = np.random.default_rng(21)
    x = rng.standard_normal((rows, k)).astype(np.float32)
    w1 = rng.standard_normal((k, hidden)).astype(np.float32)
    w2_true = rng.standard_normal((hidden, k)).astype(np.float32)
    teacher = ReferenceEvaluator(_as_double(forward), new_ops=[Erf])
    y = teacher.run(
        None,
        {
            "x": x.astype(np.float64),
            "w1": w1.astype(np.float64),
            "w2": w2_true.astype(np.float64),
        },
    )[0].astype(np.float32)

    losses: list = []
    final = qat_graph.run_step_graph(
        step,
        constants={"x": x, "y": y, "w1": w1},
        state={
            "w2": np.zeros_like(w2_true),
            "m": np.zeros_like(w2_true),
            "vv": np.zeros_like(w2_true),
        },
        num_steps=1500,
        scalars=lambda t: dict(lr=0.05, **qat_graph.adam_bias_corrections(t)),
        losses=losses,
    )
    assert losses[-1] < losses[0] * 1e-4
    np.testing.assert_allclose(final["w2"], w2_true, rtol=1e-2, atol=1e-2)


# --- Dynamic (dim_param) axes ------------------------------------------
#
# tools/onnx-finetune/scripts/generate_distillation_step_graph.py is the
# motivating caller: a step graph whose batch size is decided at Run() time,
# not baked in when the graph was built. _Backward.shape()/reduce_to() and
# _grad_reduce()'s own docstrings explain the mechanism (a str shape entry is
# handled structurally, never arithmetically) and _grad_reduce's own
# UnsupportedOpError case for ReduceMean; these two tests are the direct,
# caller-independent check that both actually hold.


def test_reduce_sum_over_a_dynamic_axis_matches_finite_differences():
    """A ``ReduceSum`` reducing *every* axis of a ``[batch, 3]`` tensor
    (``batch`` a ``dim_param``, not a number) to a scalar -- the same shape
    the distillation step graph's own final loss reduction has -- still
    differentiates correctly, checked the same way every other rule in this
    file is: against an independent float64 finite difference. The forward
    graph is built directly (not through ``_model``/``_check``, which assume
    every shape is fully static, right down to using it to draw random feed
    values) since a dynamic dim needs its own concrete size supplied by the
    *caller*, not read off the graph.
    """
    forward = onnx.parser.parse_model(
        f"{_HEADER}\n"
        "g (float[batch,3] X) => (float[] Y) { Y = ReduceSum <keepdims = 0> (X) }"
    )
    shapes = {"X": ["batch", 3], "Y": []}

    b = qat_graph.GraphBuilder("bw_")
    grads = graph_grad.build_backward(
        b, list(forward.graph.node), shapes, {"Y": "dY"}, ["X"]
    )
    nodes = list(forward.graph.node) + list(b.nodes)
    nodes.append(onnx.helper.make_node("Identity", [grads["X"]], ["grad_X"]))
    graph = onnx.helper.make_graph(
        nodes,
        "backward",
        list(forward.graph.input)
        + [onnx.helper.make_tensor_value_info("dY", onnx.TensorProto.FLOAT, [])],
        [
            onnx.helper.make_tensor_value_info(
                "grad_X", onnx.TensorProto.FLOAT, ["batch", 3]
            )
        ],
        initializer=list(forward.graph.initializer) + list(b.initializer),
    )
    built = onnx.helper.make_model(
        graph, opset_imports=[onnx.helper.make_opsetid("", 17)]
    )
    built.ir_version = 8
    onnx.checker.check_model(built)

    rng = np.random.default_rng(0)
    batch = 5
    x = rng.standard_normal((batch, 3)).astype(np.float32)
    dy = rng.standard_normal(()).astype(np.float32)

    session = ort.InferenceSession(
        built.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    analytic = session.run(["grad_X"], {"X": x, "dY": dy})[0]

    # ReduceSum's own VJP is the constant dY broadcast over every element --
    # independent of graph_grad entirely, the most direct possible reference.
    expected = np.full_like(x, float(dy))
    np.testing.assert_allclose(analytic, expected, rtol=1e-6, atol=1e-6)

    # And the general finite-difference check, for good measure: perturb one
    # element of x, re-run the *forward* op itself (no graph_grad involved),
    # and confirm the numeric derivative agrees too.
    def forward_sum(values):
        return float(values.astype(np.float64).sum()) * float(dy)

    i = (2, 1)
    h = 1e-3
    x64 = x.astype(np.float64)
    x64[i] += h
    plus = forward_sum(x64)
    x64[i] -= 2 * h
    minus = forward_sum(x64)
    fd = (plus - minus) / (2 * h)
    np.testing.assert_allclose(float(analytic[i]), fd, rtol=1e-3)


def test_reduce_mean_over_a_dynamic_axis_is_refused():
    """The one rule a dynamic axis genuinely breaks: ``ReduceMean``'s ``1/N``
    is a build-time Python float, which a size only known at ``Run()`` time
    cannot supply -- refused with :class:`graph_grad.UnsupportedOpError`
    rather than guessed at (a wrong constant would still produce a
    plausible-looking, silently-scaled-wrong gradient, exactly what this
    module's own docstring says a refusal exists to avoid)."""
    forward = onnx.parser.parse_model(
        f"{_HEADER}\n"
        "g (float[batch,3] X) => (float[] Y) { Y = ReduceMean <keepdims = 0> (X) }"
    )
    shapes = {"X": ["batch", 3], "Y": []}
    b = qat_graph.GraphBuilder()
    with pytest.raises(graph_grad.UnsupportedOpError, match="ReduceMean"):
        graph_grad.build_backward(
            b, list(forward.graph.node), shapes, {"Y": "dY"}, ["X"]
        )


def _emitted_casts(backward):
    """The Cast nodes the backward builder emitted, not the forward's own
    (the builder names every node it emits with its ``bw_`` prefix)."""
    return [
        n
        for n in backward.graph.node
        if n.op_type == "Cast" and n.output[0].startswith("bw_")
    ]


def _analytic(model, feeds, seed, target, seed_type=onnx.TensorProto.FLOAT):
    """The emitted backward's gradient of ``model``'s output w.r.t.
    ``target``, run through onnxruntime. ``seed`` is the incoming gradient
    of the output, fed as-is."""
    backward = _backward_model(model, [target], seed_type=seed_type)
    session = ort.InferenceSession(
        backward.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (grad,) = session.run([f"grad_{target}"], dict(feeds, dY=seed))
    return grad


# The structural rules (Slice, Concat, Pad, Expand, Squeeze, Unsqueeze) are
# checked against finite differences above, and against hand-derived values
# here. Finite differences show the gradient is the derivative; the exact
# values show *which* entries it lands in, which a derivative check on random
# inputs can get right only by accident of the seed.


def _gradient_of(model, target, feeds, seed):
    """The emitted backward's gradient for ``target``, run through ORT."""
    backward = _backward_model(model, [target])
    session = ort.InferenceSession(
        backward.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (grad,) = session.run([f"grad_{target}"], dict(feeds, dY=seed))
    return grad


# Ties for ReduceMax/ReduceMin. The expected gradients are written out by
# hand: the arg-extreme elements of each reduced group share the incoming
# gradient evenly, so a group with k ties gives each of them 1/k.
@pytest.mark.parametrize(
    "op,values,seed,expected",
    [
        (
            "ReduceMax",
            # Row 0: max 3 tied twice. Row 1: max 2 tied twice. Row 2: all
            # three tied at 5.
            [[1.0, 3.0, 3.0], [2.0, 2.0, 0.0], [5.0, 5.0, 5.0]],
            [1.0, 2.0, 3.0],
            [[0.0, 0.5, 0.5], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]],
        ),
        (
            "ReduceMin",
            [[4.0, 1.0, 1.0], [2.0, 2.0, 3.0], [0.0, 0.0, 0.0]],
            [1.0, 2.0, 3.0],
            [[0.0, 0.5, 0.5], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]],
        ),
    ],
)
def test_reduce_max_and_min_split_a_tie_evenly(op, values, seed, expected):
    model = _model(
        f"""
        g (float[3,3] A) => (float[3] Y) {{
          Y = {op} <axes = [1], keepdims = 0> (A)
        }}
        """
    )
    feeds = {"A": np.asarray(values, dtype=np.float32)}
    got = _analytic(model, feeds, np.asarray(seed, dtype=np.float32), "A")
    np.testing.assert_allclose(got, np.asarray(expected, dtype=np.float32), atol=1e-7)


def test_reduce_max_over_a_fully_tied_tensor_splits_across_all_elements():
    """All four elements tie, so each takes a quarter of the gradient --
    the k-way case the central difference cannot be used to check."""
    model = _model(
        """
        g (float[2,2] A) => (float Y) {
          Y = ReduceMax <keepdims = 0> (A)
        }
        """
    )
    feeds = {"A": np.full((2, 2), 7.0, dtype=np.float32)}
    got = _analytic(model, feeds, np.asarray(8.0, dtype=np.float32), "A")
    np.testing.assert_allclose(got, np.full((2, 2), 2.0, dtype=np.float32))


def test_reduce_max_gradient_sums_to_the_seed_per_reduced_group():
    """Each reduced group passes exactly its own incoming gradient on, however
    many elements tie: the gradients in a group sum to the seed."""
    model = _model(
        """
        g (float[4,3] A) => (float[4] Y) {
          Y = ReduceMax <axes = [1], keepdims = 0> (A)
        }
        """
    )
    rng = np.random.default_rng(3)
    values = rng.integers(0, 3, size=(4, 3)).astype(np.float32)
    seed = rng.standard_normal(4).astype(np.float32)
    got = _analytic(model, {"A": values}, seed, "A")
    np.testing.assert_allclose(got.sum(axis=1), seed, rtol=1e-6, atol=1e-6)


# LogSoftmax against the Softmax-based identity log_softmax(x) = log(softmax(x)).
# Two independent emissions -- the new LogSoftmax rule, and the existing
# Softmax rule chained through the existing Log rule -- must produce the same
# gradient for the same forward value.
@pytest.mark.parametrize("axis", [-1, 0])
def test_logsoftmax_gradient_matches_log_of_softmax(axis):
    direct = _model(
        f"""
        g (float[3,4] A) => (float[3,4] Y) {{
          Y = LogSoftmax <axis = {axis}> (A)
        }}
        """
    )
    via_softmax = _model(
        f"""
        g (float[3,4] A) => (float[3,4] Y) {{
          S = Softmax <axis = {axis}> (A)
          Y = Log (S)
        }}
        """
    )
    rng = np.random.default_rng(11)
    feeds = {"A": rng.standard_normal((3, 4)).astype(np.float32)}
    seed = rng.standard_normal((3, 4)).astype(np.float32)
    np.testing.assert_allclose(
        _analytic(direct, feeds, seed, "A"),
        _analytic(via_softmax, feeds, seed, "A"),
        rtol=1e-4,
        atol=1e-5,
    )


def test_cast_to_double_gradient_is_cast_back_to_float32_with_rounding():
    """A float32 -> float64 Cast is exact in the forward; its VJP narrows the
    incoming float64 gradient to float32, which rounds. So the gradient is
    the float32 nearest the seed, exactly -- the one place the rounding is
    visible, and it is the rounding the emitted Cast actually does."""
    model = _model(
        """
        g (float[2,3] A) => (double[2,3] Y) {
          Y = Cast <to = 11> (A)
        }
        """
    )
    backward = _backward_model(model, ["A"], seed_type=onnx.TensorProto.DOUBLE)
    casts = _emitted_casts(backward)
    assert [n.attribute[0].i for n in casts] == [onnx.TensorProto.FLOAT]
    rng = np.random.default_rng(5)
    seed = rng.standard_normal((2, 3))
    got = _analytic(
        model,
        {"A": rng.standard_normal((2, 3)).astype(np.float32)},
        seed,
        "A",
        seed_type=onnx.TensorProto.DOUBLE,
    )
    np.testing.assert_array_equal(got, seed.astype(np.float32))


def test_cast_round_trip_through_double_matches_the_analytic_square():
    """``y = (double(x))**2``: the Cast sits inside a chain whose derivative is
    known in closed form, ``2 x seed``. The gradient is correct to float32
    precision, which is what the narrowing back to float32 leaves."""
    model = _model(
        """
        g (float[2,3] A) => (double[2,3] Y) {
          D = Cast <to = 11> (A)
          Y = Mul (D, D)
        }
        """
    )
    rng = np.random.default_rng(7)
    x = rng.standard_normal((2, 3)).astype(np.float32)
    seed = rng.standard_normal((2, 3))
    got = _analytic(model, {"A": x}, seed, "A", seed_type=onnx.TensorProto.DOUBLE)
    expected = 2.0 * x.astype(np.float64) * seed
    np.testing.assert_allclose(got, expected.astype(np.float32), rtol=1e-6, atol=1e-6)


def test_cast_to_float16_gradient_is_widened_exactly():
    """A narrowing Cast (float32 -> float16) rounds in the forward; its VJP
    widens the gradient back to float32, which is exact. The emitted node is
    the widening Cast, with no other op."""
    model = _model(
        """
        g (float[2,3] A) => (float16[2,3] Y) {
          Y = Cast <to = 10> (A)
        }
        """
    )
    backward = _backward_model(model, ["A"])
    casts = _emitted_casts(backward)
    assert [n.attribute[0].i for n in casts] == [onnx.TensorProto.FLOAT]


@pytest.mark.parametrize(
    "to,type_name",
    [
        (onnx.TensorProto.FLOAT, "float"),
        (onnx.TensorProto.INT64, "int64"),
        (onnx.TensorProto.BOOL, "bool"),
    ],
)
def test_a_cast_this_rule_cannot_invert_is_refused(to, type_name):
    """A Cast to float32 leaves the input type unknowable (see
    ``graph_grad._grad_cast``), and a Cast to a non-float type carries no
    gradient. Both are refused rather than guessed."""
    forward = _model(
        f"""
        g (float[2,3] A) => ({type_name}[2,3] Y) {{
          Y = Cast <to = {to}> (A)
        }}
        """
    )
    b = qat_graph.GraphBuilder()
    with pytest.raises(graph_grad.UnsupportedOpError, match="not differentiated"):
        graph_grad.build_backward(
            b, list(forward.graph.node), _static_shapes(forward), {"Y": "dY"}, ["A"]
        )


def test_a_strided_slice_scatters_the_seed_to_the_strided_positions():
    # X[7] sliced [1:7:2] keeps positions 1, 3, 5. The seed [10, 20, 30] must
    # land exactly there, with zeros elsewhere -- not merely have the right
    # total or the right derivative at a random point.
    model = _model(
        """
        g (float[7] X) => (float[3] Y)
        <int64[1] starts = {1}, int64[1] ends = {7}, int64[1] axes = {0},
         int64[1] steps = {2}>
        {
          Y = Slice(X, starts, ends, axes, steps)
        }
        """
    )
    feeds = {"X": np.arange(7, dtype=np.float32)}
    seed = np.array([10, 20, 30], dtype=np.float32)
    grad = _gradient_of(model, "X", feeds, seed)
    np.testing.assert_array_equal(grad, [0, 10, 0, 20, 0, 30, 0])


def test_a_concat_splits_the_seed_back_into_its_inputs_exactly():
    model = _model(
        """
        g (float[2,2] A, float[2,1] B) => (float[2,3] Y) {
          Y = Concat <axis = 1> (A, B)
        }
        """
    )
    feeds = {
        "A": np.zeros((2, 2), dtype=np.float32),
        "B": np.zeros((2, 1), dtype=np.float32),
    }
    seed = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    np.testing.assert_array_equal(
        _gradient_of(model, "A", feeds, seed), [[1, 2], [4, 5]]
    )
    np.testing.assert_array_equal(_gradient_of(model, "B", feeds, seed), [[3], [6]])


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(
            """
            g (float[2,2] X) => (float[3,3] Y)
            <int64[4] pads = {1,0,0,1}>
            {
              Y = Pad <mode = "constant"> (X, pads)
            }
            """,
            id="zero-pad-value",
        ),
        pytest.param(
            """
            g (float[2,2] X) => (float[3,3] Y)
            <int64[4] pads = {1,0,0,1}, float value = {1.5}>
            {
              Y = Pad(X, pads, value)
            }
            """,
            id="nonzero-pad-value",
        ),
    ],
)
def test_an_asymmetric_pad_crops_the_seed_exactly(body):
    # pads [1,0, 0,1] pads one row in front and one column behind, so the
    # input occupies rows 1..2 and columns 0..1 of the [3, 3] output. Its
    # gradient is seed[1:3, 0:2]. A nonzero constant value changes the output
    # but not that gradient.
    model = _model(body)
    feeds = {"X": np.ones((2, 2), dtype=np.float32)}
    seed = np.arange(9, dtype=np.float32).reshape(3, 3)
    np.testing.assert_array_equal(
        _gradient_of(model, "X", feeds, seed), [[3, 4], [6, 7]]
    )


def test_an_expand_sums_each_broadcast_axis_exactly():
    # X[3,1] broadcast to [2,3,4]: axis 0 (new) and axis 2 (size 1 to 4) are
    # summed. For row i the gradient is the sum of seed[:, i, :]. With seed =
    # arange(24) that is 0..3 + 12..15 = 60, 4..7 + 16..19 = 92, and
    # 8..11 + 20..23 = 124.
    model = _model(
        """
        g (float[3,1] X) => (float[2,3,4] Y)
        <int64[3] shape = {2,3,4}>
        {
          Y = Expand(X, shape)
        }
        """
    )
    feeds = {"X": np.zeros((3, 1), dtype=np.float32)}
    seed = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    np.testing.assert_array_equal(
        _gradient_of(model, "X", feeds, seed), [[60], [92], [124]]
    )


def test_the_structural_rules_are_builtin_and_not_python_only():
    # They are in the parity-pinned table, not the Python-only one, because
    # graph_grad.cpp now carries a mirror of each. tests/test_qat_parity.py
    # checks that mirror against the fixture.
    structural = {"Concat", "Expand", "Pad", "Slice", "Squeeze", "Unsqueeze"}
    assert structural <= graph_grad.SUPPORTED_OPS
    assert not (structural & set(graph_grad._PYTHON_ONLY_RULES))


def _refused(body, fragment):
    """``build_backward`` on ``body`` must raise UnsupportedOpError naming
    ``fragment``. Built directly, not through the harness, since the harness
    would only re-raise the same refusal."""
    model = _model(body)
    shapes = _static_shapes(model)
    b = qat_graph.GraphBuilder("bw_")
    b.initializer = list(model.graph.initializer)
    with pytest.raises(graph_grad.UnsupportedOpError, match=fragment):
        graph_grad.build_backward(
            b,
            list(model.graph.node),
            shapes,
            {model.graph.output[0].name: "dY"},
            [value.name for value in model.graph.input],
        )


@pytest.mark.parametrize(
    "body, fragment",
    [
        pytest.param(
            """
            g (float[2,1,4] A, int64[1] axes) => (float[2,4] Y) {
              Y = Squeeze(A, axes)
            }
            """,
            "'axes' must be a constant initializer",
            id="squeeze-runtime-axes",
        ),
        pytest.param(
            """
            g (float[2,4] A, int64[1] axes) => (float[2,1,4] Y) {
              Y = Unsqueeze(A, axes)
            }
            """,
            "'axes' must be a constant initializer",
            id="unsqueeze-runtime-axes",
        ),
        pytest.param(
            """
            g (float[4,6] X, int64[1] starts) => (float[4,4] Y)
            <int64[1] ends = {5}, int64[1] axes = {1}>
            {
              Y = Slice(X, starts, ends, axes)
            }
            """,
            "'starts' must be a constant initializer",
            id="slice-runtime-starts",
        ),
        pytest.param(
            """
            g (float[4,6] X) => (float[4,5] Y)
            <int64[1] starts = {5}, int64[1] ends = {0}, int64[1] axes = {1},
             int64[1] steps = {-1}>
            {
              Y = Slice(X, starts, ends, axes, steps)
            }
            """,
            "positive steps",
            id="slice-negative-step",
        ),
        pytest.param(
            """
            g (float[2,3] X) => (float[2,5] Y)
            <int64[4] pads = {0,1,0,1}>
            {
              Y = Pad <mode = "reflect"> (X, pads)
            }
            """,
            "Pad mode",
            id="pad-reflect",
        ),
        pytest.param(
            """
            g (float[2,3] X, int64[4] pads) => (float[2,5] Y) {
              Y = Pad(X, pads)
            }
            """,
            "'pads' must be a constant initializer",
            id="pad-runtime-pads",
        ),
        pytest.param(
            """
            g (float[3,1] X, int64[3] shape) => (float[2,3,4] Y) {
              Y = Expand(X, shape)
            }
            """,
            "'shape' must be a constant initializer",
            id="expand-runtime-shape",
        ),
    ],
)
def test_a_structural_op_outside_its_static_contract_is_refused(body, fragment):
    _refused(body, fragment)


def test_constant_node_axes_are_read_like_an_initializer():
    """A Squeeze whose axes are a Constant node's value builds the one Reshape an initializer would."""
    model = onnx.parser.parse_model(
        """
        <ir_version: 8, opset_import: ["" : 18]>
        g (float[2,1,4] A) => (float[2,4] Y) {
          axes = Constant<value = int64[1] {1}>()
          Y = Squeeze(A, axes)
        }
        """
    )
    b = qat_graph.GraphBuilder("bw_")
    graph_grad.build_backward(
        b, list(model.graph.node), _static_shapes(model), {"Y": "dY"}, ["A"]
    )
    assert [node.op_type for node in b.nodes] == ["Reshape"]
