"""Tests for ``onnxsim/ported_graph_grad.cpp``: the pass-registry face of the
C++ gradient machinery (``graph_grad_build_backward``,
``graph_grad_gradient_model``, ``qat_adam_update``,
``qat_sgd_momentum_update``, ``qat_make_step_graph``, ``graph_grad_op_sets``)
and the C++ ports of graph_grad.py's formerly Python-only rules, through
``onnxsim.run_pass`` and through the Python modules that now delegate to them
(:func:`onnxsim.graph_grad.build_backward`, :func:`onnxsim.qat_graph.adam_update`,
:func:`onnxsim.qat_graph.sgd_momentum_update`,
:func:`onnxsim.qat_graph.make_step_graph`).

Parity is checked byte for byte against the pure-Python references: the
Python rule walk (``build_backward`` with an explicit ``rules`` table never
delegates) and, for the qat_graph emitters, the original Python emission
transcribed below."""

import numpy as np
import onnx
import onnx.inliner
import pytest
from onnx import TensorProto, numpy_helper, parser
from onnx.reference import ReferenceEvaluator

import onnxsim
from onnxsim import graph_grad, qat_graph

RNG = np.random.default_rng(0)


def _model(body, initializer=(), opset=17, ir_version=8):
    model = parser.parse_model(
        f'<ir_version: {ir_version}, opset_import: ["": {opset}]> {body}'
    )
    model.graph.initializer.extend(initializer)
    return model


def _shapes(model):
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    shapes = {}
    g = inferred.graph
    for vi in list(g.value_info) + list(g.input) + list(g.output):
        dims = vi.type.tensor_type.shape.dim
        shapes[vi.name] = [d.dim_param if d.dim_param else d.dim_value for d in dims]
    for t in g.initializer:
        shapes[t.name] = list(t.dims)
    return shapes


def _clone(b):
    c = qat_graph.GraphBuilder(b._prefix)
    c.nodes = list(b.nodes)
    c.initializer = list(b.initializer)
    c.functions = list(b.functions)
    c._function_ids = set(b._function_ids)
    c._counter = b._counter
    c._shared_consts = dict(b._shared_consts)
    return c


def _state(b):
    return (
        [n.SerializeToString() for n in b.nodes],
        [t.SerializeToString() for t in b.initializer],
        [f.SerializeToString() for f in b.functions],
        b._counter,
        sorted(b._shared_consts.items()),
    )


@pytest.fixture
def pass_calls(monkeypatch):
    """Counts the registry calls the Python modules make."""
    calls = []

    def counting(name, *models, **options):
        calls.append(name)
        return onnxsim.run_pass(name, *models, **options)

    monkeypatch.setattr(graph_grad, "run_pass", counting)
    monkeypatch.setattr(qat_graph, "run_pass", counting)
    return calls


def _python_rules():
    return dict(
        graph_grad._RULES, **graph_grad._PYTHON_ONLY_RULES, **graph_grad._CUSTOM_RULES
    )


def _check_delegated(model, seeds, targets, pass_calls, prefix="", counter=0):
    """build_backward (delegated to C++) leaves the builder byte-identical to
    the Python rule walk, and returns the same gradient names."""
    shapes = _shapes(model)
    b = qat_graph.GraphBuilder(prefix)
    b._counter = counter
    b.initializer.extend(model.graph.initializer)
    ref_b = _clone(b)
    nodes = list(model.graph.node)
    grad_outputs = {s: f"d_{s}" for s in seeds}
    ref = graph_grad.build_backward(
        ref_b, nodes, shapes, grad_outputs, targets, rules=_python_rules()
    )
    assert pass_calls == []
    out = graph_grad.build_backward(b, nodes, shapes, grad_outputs, targets)
    assert pass_calls == ["graph_grad_build_backward"]
    assert out == ref
    assert _state(b) == _state(ref_b)
    return b, out


# One slice per formerly Python-only rule, plus builtin ones around them.
_SLICES = {
    "elu": (
        "g (float[2, 3] X) => (float[2, 3] Y) { Y = Elu <alpha = 0.7> (X) }",
        ["Y"],
        ["X"],
    ),
    "leaky_relu": (
        "g (float[4] X) => (float[4] Y) { Y = LeakyRelu (X) }",
        ["Y"],
        ["X"],
    ),
    "softplus": (
        "g (float[3, 2] X) => (float[3, 2] Y) { Y = Softplus (X) }",
        ["Y"],
        ["X"],
    ),
    "prelu": (
        "g (float[2, 3] X, float[1] S) => (float[2, 3] Y) { Y = PRelu (X, S) }",
        ["Y"],
        ["X", "S"],
    ),
    "global_average_pool": (
        "g (float[1, 2, 3, 4] X) => (float[1, 2, 1, 1] Y) { Y = GlobalAveragePool (X) }",
        ["Y"],
        ["X"],
    ),
    "depth_to_space_crd": (
        "g (float[1, 8, 2, 3] X) => (float[1, 2, 4, 6] Y) "
        '{ Y = DepthToSpace <blocksize = 2, mode = "CRD"> (X) }',
        ["Y"],
        ["X"],
    ),
    "depth_to_space_dcr": (
        "g (float[2, 9, 1, 2] X) => (float[2, 1, 3, 6] Y) "
        "{ Y = DepthToSpace <blocksize = 3> (X) }",
        ["Y"],
        ["X"],
    ),
    "isnan_where": (
        "g (float[5] X) => (float[5] Y) <float zero = {0.0}> "
        "{ m = IsNaN (X) Y = Where (m, zero, X) }",
        ["Y"],
        ["X"],
    ),
    "qdq": (
        "g (float[2, 2] X) => (float[2, 2] Y) <float sc = {0.1}, uint8 zp = {0}> "
        "{ q = QuantizeLinear (X, sc, zp) d = DequantizeLinear (q, sc, zp) Y = Mul (d, X) }",
        ["Y"],
        ["X"],
    ),
    "split_partial": (
        "g (float[2, 7] X) => (float[2, 3] B) <int64[3] sp = {2, 3, 2}> "
        "{ a, b, c = Split <axis = -1> (X, sp) B = Mul (b, b) }",
        ["B"],
        ["X"],
    ),
    "split_axis0": (
        "g (float[5, 2] X) => (float[2, 2] A, float[3, 2] B) "
        "<int64[2] sp = {2, 3}> "
        "{ a, b = Split (X, sp) A = Neg (a) B = Sigmoid (b) }",
        ["A", "B"],
        ["X"],
    ),
    "dropout": (
        "g (float[3] X) => (float[3] Y) <float r = {0.5}, bool tm = {0}> "
        "{ d, mask = Dropout (X, r, tm) Y = Mul (d, d) }",
        ["Y"],
        ["X"],
    ),
    "mlp_block": (
        "g (float[2, 3] X, float[3, 4] W, float[4] B) => (float Y) "
        "{ h = MatMul (X, W) a = Add (h, B) e = Elu (a) r = Add (e, a) "
        "Y = ReduceMean <keepdims = 0> (r) }",
        ["Y"],
        ["W", "B", "X"],
    ),
    "batch_norm": (
        "g (float[1, 2, 3, 3] X, float[2] s, float[2] bb, float[2] mu, float[2] v) "
        "=> (float[1, 2, 3, 3] Y) "
        "{ Y = BatchNormalization <epsilon = 0.001> (X, s, bb, mu, v) }",
        ["Y"],
        ["X", "s", "bb"],
    ),
}


@pytest.mark.parametrize("case", sorted(_SLICES))
def test_build_backward_delegates_byte_identically(case, pass_calls):
    body, seeds, targets = _SLICES[case]
    _check_delegated(_model(body), seeds, targets, pass_calls, prefix="bw_", counter=7)


def test_build_backward_with_weights_as_builder_initializers(pass_calls):
    w = numpy_helper.from_array(RNG.standard_normal((3, 4)).astype(np.float32), "W")
    model = _model(
        "g (float[2, 3] X) => (float[2, 4] Y) "
        "<int64[2] shape = {2, 4}> "
        "{ h = MatMul (X, W) s = LeakyRelu <alpha = 0.2> (h) Y = Reshape (s, shape) }",
        [w],
    )
    _check_delegated(model, ["Y"], ["W"], pass_calls)


def test_build_backward_stays_on_python_for_dynamic_dims(pass_calls):
    model = _model("g (float[N, 3] X) => (float[N, 3] Y) { Y = Elu (X) }")
    b = qat_graph.GraphBuilder()
    shapes = {"X": ["N", 3], "Y": ["N", 3]}
    grads = graph_grad.build_backward(
        b, list(model.graph.node), shapes, {"Y": "g"}, ["X"]
    )
    assert pass_calls == []
    assert grads["X"] == b.nodes[-1].output[0]


def test_build_backward_stays_on_python_for_custom_rules(pass_calls):
    model = _model("g (float[3] X) => (float[3] Y) { Y = Relu (X) }")
    seen = []

    def spy(ctx, node, g):
        seen.append(node.op_type)
        return graph_grad._grad_relu(ctx, node, g)

    with graph_grad.custom_gradient("Relu", spy, override=True):
        graph_grad.build_backward(
            qat_graph.GraphBuilder(),
            list(model.graph.node),
            _shapes(model),
            {"Y": "g"},
            ["X"],
        )
    assert seen == ["Relu"]
    assert pass_calls == []


def test_refusals_keep_the_python_wording(pass_calls):
    model = _model(
        "g (float[2, 3] X, float[3] S) => (float[2, 3] Y) { Y = PRelu (X, S) }"
    )
    with pytest.raises(
        graph_grad.UnsupportedOpError, match="scalar \\(size-one\\) slope"
    ):
        graph_grad.build_backward(
            qat_graph.GraphBuilder(),
            list(model.graph.node),
            _shapes(model),
            {"Y": "g"},
            ["X"],
        )
    assert pass_calls == ["graph_grad_build_backward"]
    # The registry itself marks the refusal for the other bindings.
    with pytest.raises(ValueError, match="^UnsupportedOpError: PRelu currently"):
        onnxsim.run_pass(
            "graph_grad_build_backward",
            model,
            grad_outputs=[["Y", "g"]],
            targets=["X"],
        )


def test_build_backward_pass_directly():
    model = _model("g (float[4] X) => (float[4] Y) { Y = Softplus (X) }")
    result = onnxsim.run_pass(
        "graph_grad_build_backward",
        model,
        grad_outputs=[["Y", "gY"]],
        targets=["X"],
        prefix="p.",
        counter=10,
    )
    assert [n.op_type for n in result.model.graph.node] == ["Neg", "Exp", "Add", "Div"]
    assert all(n.HasField("domain") and n.domain == "" for n in result.model.graph.node)
    assert result.info == {"gradients": [["X", "p.div_15"]], "counter": 15}
    assert [t.name for t in result.model.graph.initializer] == ["p.softplus_one_13"]


def test_op_sets_match_the_python_constants():
    info = onnxsim.run_pass("graph_grad_op_sets").info
    assert info["backward_ops"] == sorted(graph_grad.BACKWARD_OPS)
    assert info["supported_ops"] == sorted(graph_grad.SUPPORTED_OPS)
    assert info["ep_friendly_ops"] == sorted(qat_graph.EP_FRIENDLY_OPS)
    builtin = graph_grad.supported_ops() - frozenset(graph_grad._CUSTOM_RULES)
    assert info["default_ops"] == sorted(builtin)


# --- qat_graph emitters -------------------------------------------------


def _adam_reference(b, param, grad, m, v, lr, m_correction, v_correction, eps):
    """qat_graph.adam_update's original Python emission."""
    beta1 = b.shared_const(qat_graph.ADAM_BETA1, "beta1")
    beta2 = b.shared_const(qat_graph.ADAM_BETA2, "beta2")
    one_minus_beta1 = b.shared_const(1.0 - qat_graph.ADAM_BETA1, "one_minus_beta1")
    one_minus_beta2 = b.shared_const(1.0 - qat_graph.ADAM_BETA2, "one_minus_beta2")
    m_next = b.add(b.mul(beta1, m), b.mul(one_minus_beta1, grad))
    v_next = b.add(b.mul(beta2, v), b.mul(one_minus_beta2, b.mul(grad, grad)))
    m_hat = b.mul(m_next, m_correction)
    v_hat = b.mul(v_next, v_correction)
    step = b.div(b.mul(lr, m_hat), b.add(b.sqrt(v_hat), b.shared_const(eps, "eps")))
    return b.sub(param, step), m_next, v_next


def _sgd_reference(b, param, grad, mom, lr, momentum):
    """qat_graph.sgd_momentum_update's original Python emission."""
    momentum_const = b.shared_const(momentum, "momentum")
    mom_next = b.add(b.mul(momentum_const, mom), grad)
    return b.sub(param, b.mul(lr, mom_next)), mom_next


@pytest.mark.parametrize("eps", [qat_graph.ADAM_EPS, 1e-6, 0.1])
@pytest.mark.parametrize("prefix", ["", "s_"])
def test_adam_update_matches_the_python_emission(eps, prefix, pass_calls):
    b = qat_graph.GraphBuilder(prefix)
    b.const(1.0)
    b.shared_const(qat_graph.ADAM_BETA2, "preinterned")
    for k in range(2):
        ref_b = _clone(b)
        ref = _adam_reference(ref_b, f"p{k}", "g", "m", "v", "lr", "mc", "vc", eps)
        out = qat_graph.adam_update(
            b, f"p{k}", "g", "m", "v", "lr", "mc", "vc", eps=eps
        )
        assert out == ref
        assert _state(b) == _state(ref_b)
    assert pass_calls == ["qat_adam_update"] * 2


@pytest.mark.parametrize("momentum", [qat_graph.SGD_MOMENTUM, 0.5, 0.0])
def test_sgd_momentum_update_matches_the_python_emission(momentum, pass_calls):
    b = qat_graph.GraphBuilder("x.")
    for k in range(2):
        ref_b = _clone(b)
        ref = _sgd_reference(ref_b, f"p{k}", "g", "mom", "lr", momentum)
        out = qat_graph.sgd_momentum_update(
            b, f"p{k}", "g", "mom", "lr", momentum=momentum
        )
        assert out == ref
        assert _state(b) == _state(ref_b)
    assert pass_calls == ["qat_sgd_momentum_update"] * 2


def _step_graph_reference(
    b, constants, state, scalars, loss, loss_shape, name, per_step
):
    """qat_graph.make_step_graph's original Python assembly (simplify=False)."""
    h = onnx.helper
    inputs = [
        h.make_tensor_value_info(n, t, list(s)) for n, (s, t) in constants.items()
    ]
    inputs += [
        h.make_tensor_value_info(n, TensorProto.FLOAT, list(s))
        for n, (s, _) in state.items()
    ]
    inputs += [h.make_tensor_value_info(n, TensorProto.FLOAT, []) for n in scalars]
    inputs += [
        h.make_tensor_value_info(n, t, list(s))
        for n, (s, t) in (per_step or {}).items()
    ]
    outputs = [
        h.make_tensor_value_info(out, TensorProto.FLOAT, list(s))
        for _, (s, out) in state.items()
    ]
    if loss is not None:
        outputs.append(
            h.make_tensor_value_info(loss, TensorProto.FLOAT, list(loss_shape))
        )
    graph = h.make_graph(b.nodes, name, inputs, outputs, initializer=b.initializer)
    opsets = [h.make_opsetid("", 17)]
    if b.functions:
        opsets += [
            h.make_opsetid(d, 1) for d in sorted({f.domain for f in b.functions})
        ]
    model = h.make_model(graph, opset_imports=opsets, functions=list(b.functions))
    model.ir_version = 8
    if b.functions:
        model = onnx.inliner.inline_local_functions(model)
    return model


@pytest.mark.parametrize("dynamic_batch", [False, True])
@pytest.mark.parametrize("with_loss", [False, True])
def test_make_step_graph_matches_the_python_assembly(dynamic_batch, with_loss):
    b = qat_graph.GraphBuilder()
    forward = _model(
        "g (float[2, 3] x, float[2, 3] w) => (float[2, 3] y) { y = Add (x, w) }"
    )
    b.nodes.extend(forward.graph.node)
    diff = b.sub("y", "t")
    loss = b.mean_square(diff)
    g = b.mul(diff, b.const(1.0 / 3.0))
    # The templated Add rule: a model-local function, inlined at assembly.
    grads = graph_grad.build_backward(
        b,
        list(forward.graph.node),
        {"x": [2, 3], "w": [2, 3], "y": [2, 3]},
        {"y": g},
        ["w"],
    )
    assert b.functions
    p, m, v = qat_graph.adam_update(b, "w", grads["w"], "m", "v", "lr", "mc", "vc")
    batch = "batch" if dynamic_batch else 2
    constants = {"x": ([batch, 3], TensorProto.FLOAT), "t": ([2, 3], TensorProto.FLOAT)}
    state = {"w": ([2, 3], p), "m": ([2, 3], m), "v": ([2, 3], v)}
    per_step = {"rows": ([2], TensorProto.INT64)}
    kwargs = dict(
        scalars=["lr", "mc", "vc"],
        loss=loss if with_loss else None,
        loss_shape=(),
        name="step",
        per_step=per_step,
    )
    ref = _step_graph_reference(b, constants, state, **kwargs)
    out = qat_graph.make_step_graph(b, constants, state, simplify=False, **kwargs)
    assert out.model.SerializeToString() == ref.SerializeToString()
    assert out.state == {"w": p, "m": m, "v": v}
    assert out.loss_name == (loss if with_loss else None)


def test_gradient_model_pass():
    w = RNG.standard_normal((3, 4)).astype(np.float32)
    x = RNG.standard_normal((2, 3)).astype(np.float32)
    forward = _model(
        "f (float[2, 3] x) => (float loss) { y = MatMul (x, w) loss = ReduceSum <keepdims = 0> (y) }",
        [numpy_helper.from_array(w, "w")],
    )
    result = onnxsim.run_pass(
        "graph_grad_gradient_model", forward, loss="loss", wrt=["w"]
    )
    assert [o.name for o in result.model.graph.output] == ["grad_grad_0"]
    (dw,) = ReferenceEvaluator(result.model).run(None, {"x": x})
    # d sum(x @ w) / dw = x^T @ ones: one column sum of x per row of w.
    expected = np.repeat(x.sum(axis=0, dtype=np.float32)[:, None], 4, axis=1)
    np.testing.assert_allclose(dw, expected, rtol=1e-5, atol=1e-6)


def test_registered_passes_are_listed():
    names = {p["name"] for p in onnxsim.list_passes()}
    assert {
        "graph_grad_build_backward",
        "graph_grad_gradient_model",
        "qat_adam_update",
        "qat_sgd_momentum_update",
        "qat_make_step_graph",
        "graph_grad_op_sets",
    } <= names


def test_make_step_graph_sorts_function_domains():
    """Two function domains, registered out of order: the opset imports are
    sorted by domain, as the Python assembly always did."""
    b = qat_graph.GraphBuilder()
    forward = _model("g (float[3] x, float[3] w) => (float[3] y) { y = Add (x, w) }")
    b.nodes.extend(forward.graph.node)
    twice = parser.parse_function(
        '<domain: "zz.custom", opset_import: ["": 17]> Twice (a) => (b) { b = Add (a, a) }'
    )
    (doubled,) = b.call(twice, ["y"])
    grads = graph_grad.build_backward(
        b,
        list(forward.graph.node),
        {"x": [3], "w": [3], "y": [3]},
        {"y": doubled},
        ["w"],
    )
    p, mom = qat_graph.sgd_momentum_update(b, "w", grads["w"], "mom", "lr")
    constants = {"x": ([3], TensorProto.FLOAT)}
    state = {"w": ([3], p), "mom": ([3], mom)}
    kwargs = dict(scalars=["lr"], loss=None, loss_shape=(), name="step", per_step=None)
    ref = _step_graph_reference(b, constants, state, **kwargs)
    out = qat_graph.make_step_graph(b, constants, state, simplify=False, **kwargs)
    assert [o.domain for o in ref.opset_import][1:] == sorted(
        {f.domain for f in b.functions}
    )
    assert out.model.SerializeToString() == ref.SerializeToString()
