"""The C++ port of :mod:`onnxsim.quark_fusions` (``onnxsim/ported_quark_fusions.cpp``)
through the pass registry: the ``fuse_layer_norm``, ``fuse_gelu``,
``fuse_instance_norm``, ``fuse_l2_norm`` and ``apply_fusions`` passes, and the Python
module functions that now delegate to them. The behaviour of the fusions against Quark
itself is covered by ``tests/test_quark_fusions.py`` / ``test_quark_fusions_parity.py``.
"""

import numpy as np
import onnx
import pytest
from onnx import numpy_helper, parser

import onnxsim
from onnxsim import quark_fusions as qf

F32 = np.float32


def _t(name, value, dtype=F32):
    return numpy_helper.from_array(np.array(value, dtype), name)


def _model(body, initializer=(), opset=17, shape=(2, 4, 16), out_shape=None):
    out_shape = out_shape or shape
    model = parser.parse_model(
        f"""<ir_version: 8, opset_import: ["": {opset}]>
        g (float{list(shape)} x) => (float{list(out_shape)} y) {{ {body} }}"""
    )
    model.graph.initializer.extend(initializer)
    return model


def _ops(m):
    return [n.op_type for n in m.graph.node]


def _attrs(n):
    return {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}


def _ln_body(p="", x="x", y="y", eps_first=False):
    add_eps = (
        f"{p}ve = Add({p}eps, {p}v)" if eps_first else f"{p}ve = Add({p}v, {p}eps)"
    )
    return f"""
        {p}m = ReduceMean<axes=[-1]>({x})
        {p}d = Sub({x}, {p}m)
        {p}p = Pow({p}d, {p}two)
        {p}v = ReduceMean<axes=[-1]>({p}p)
        {add_eps}
        {p}s = Sqrt({p}ve)
        {p}n = Div({p}d, {p}s)
        {p}sc = Mul({p}n, {p}w)
        {y} = Add({p}sc, {p}b)
    """


def _ln_inits(p="", eps=1e-5, d=16):
    rng = np.random.default_rng(0)
    return [
        _t(f"{p}w", 1 + rng.random(d)),
        _t(f"{p}b", rng.standard_normal(d)),
        _t(f"{p}two", 2.0),
        _t(f"{p}eps", eps),
    ]


def _ln_model(opset=17, eps=1e-5, eps_first=False):
    return _model(_ln_body(eps_first=eps_first), _ln_inits(eps=eps), opset)


_GELU = {
    "torch_mul_half_first": "h = Mul(x, half)\nd = Div(x, rt2)\ne = Erf(d)\na = Add(e, one)\ny = Mul(h, a)",
    "torch_mul_half_last": "d = Div(x, rt2)\ne = Erf(d)\na = Add(e, one)\nm = Mul(x, a)\ny = Mul(m, half)",
    "keras": "r = Relu(x)\nd = Div(r, rt2)\ne = Erf(d)\na = Add(e, one)\nmh = Mul(a, half)\ny = Mul(mh, r)",
    "keras_sqrt": "r = Relu(x)\nsq = Sqrt(two)\nd = Div(r, sq)\ne = Erf(d)\na = Add(e, one)\nmh = Mul(a, half)\ny = Mul(r, mh)",
    "tf": "r = Relu(x)\nf = Mul(r, rrt2)\ne = Erf(f)\na = Add(e, one)\nmh = Mul(a, half)\ny = Mul(mh, r)",
}


def _gelu_model(body, opset=20):
    return _model(
        body,
        [
            _t("half", 0.5),
            _t("one", 1.0),
            _t("two", 2.0),
            _t("rt2", 1.4142135623730951),
            _t("rrt2", 0.7071067690849304),
        ],
        opset,
    )


_IN = """
    mean = GlobalAveragePool(x)
    d = Sub(x, mean)
    sq = Mul(d, d)
    var = GlobalAveragePool(sq)
    ve = Add(var, eps)
    sd = Sqrt(ve)
    rc = Reciprocal(sd)
    s = Mul(rc, scale)
    xs = Mul(x, s)
    ms = Mul(mean, s)
    b2 = Sub(bias, ms)
    y = Add(xs, b2)
"""


def _in_model(c=4):
    rng = np.random.default_rng(0)
    m = _model(
        _IN,
        [
            _t("eps", 1e-3),
            _t("scale", 1 + rng.random((1, c, 1, 1))),
            _t("bias", rng.standard_normal((1, c, 1, 1))),
        ],
        13,
        shape=(2, c, 6, 6),
    )
    m.graph.node[-1].name = "final_add"
    return m


_L2 = """
    u = Unsqueeze(x, ax)
    sq = Mul(u, u)
    rs = ReduceSum<keepdims=1>(sq, rax)
    mx = Max(rs, eps)
    sr = Sqrt(mx)
    rc = Reciprocal(sr)
    y = Mul(u, rc)
"""


def _l2_model():
    return _model(
        _L2,
        [_t("ax", [1], np.int64), _t("rax", [2], np.int64), _t("eps", [1e-12])],
        13,
        shape=(3, 8),
        out_shape=(3, 1, 8),
    )


def _run_ort(model, x):
    ort = pytest.importorskip("onnxruntime")
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.log_severity_level = 4
    sess = ort.InferenceSession(
        model.SerializeToString(), so, providers=["CPUExecutionProvider"]
    )
    return sess.run(None, {"x": x})[0]


# -- the registry entries ---------------------------------------------------------


def test_passes_are_registered_with_their_options():
    passes = {p["name"]: p for p in onnxsim.list_passes()}
    for name in ("fuse_layer_norm", "fuse_gelu", "apply_fusions"):
        opts = {o["name"]: o for o in passes[name]["options"]}
        assert opts["style"]["type"] == "string"
        assert opts["style"]["default"] == "quark"
    for name in ("fuse_instance_norm", "fuse_l2_norm"):
        assert passes[name]["options"] == []
        assert passes[name]["returns_model"]
    opts = {o["name"]: o for o in passes["apply_fusions"]["options"]}
    for flag in ("instance_norm", "l2_norm", "layer_norm", "gelu"):
        assert opts[flag]["type"] == "bool" and opts[flag]["default"] is True


def test_unknown_option_is_rejected():
    with pytest.raises(ValueError):
        onnxsim.run_pass("fuse_gelu", _ln_model(), stile="ort")


@pytest.mark.parametrize(
    "name, model, opts",
    [
        ("fuse_layer_norm", _ln_model(), {}),
        ("fuse_layer_norm", _ln_model(eps_first=True), {"style": "ort"}),
        ("fuse_gelu", _gelu_model(_GELU["keras"]), {}),
        ("fuse_gelu", _gelu_model(_GELU["torch_mul_half_last"]), {"style": "ort"}),
        ("fuse_instance_norm", _in_model(), {}),
        ("fuse_l2_norm", _l2_model(), {}),
    ],
)
def test_module_functions_and_registry_agree(name, model, opts):
    before = model.SerializeToString()
    res = onnxsim.run_pass(name, model, **opts)
    assert res.info == {"changed": True}
    via_module = getattr(qf, name)(model, **opts)
    assert via_module.SerializeToString() == res.model.SerializeToString()
    assert model.SerializeToString() == before  # the input is never mutated


def test_inplace_flag_writes_into_the_argument():
    m = _ln_model()
    out = qf.fuse_layer_norm(m, _inplace=True)
    assert out is m and _ops(m) == ["LayerNormalization"]


# -- LayerNorm ----------------------------------------------------------------------


def test_layer_norm_quark_style():
    m = qf.fuse_layer_norm(_ln_model())
    (n,) = m.graph.node
    assert (n.op_type, n.name, n.domain) == ("LayerNormalization", "LayerNorm_0", "")
    assert list(n.input) == ["x", "w", "b"] and list(n.output) == ["y"]
    assert _attrs(n) == {"epsilon": pytest.approx(1e-5, rel=1e-6)}
    assert [t.name for t in m.graph.initializer] == ["w", "b"]


def test_layer_norm_ort_style():
    m = qf.fuse_layer_norm(_ln_model(), style="ort")
    (n,) = m.graph.node
    assert n.name == "sc/LayerNormFusion/"
    assert [a.name for a in n.attribute] == ["axis", "epsilon", "stash_type"]
    assert _attrs(n)["axis"] == -1 and _attrs(n)["stash_type"] == 1


@pytest.mark.parametrize(
    "eps, style, fused",
    [
        (1e-4, "quark", True),
        (1.0001e-4, "quark", False),
        (1e-3, "ort", True),
        (0.0, "ort", False),
        (-1e-5, "quark", False),
    ],
)
def test_layer_norm_epsilon_bounds(eps, style, fused):
    res = onnxsim.run_pass("fuse_layer_norm", _ln_model(eps=eps), style=style)
    assert res.info["changed"] is fused
    assert ("LayerNormalization" in _ops(res.model)) is fused


def test_layer_norm_names_count_past_existing_nodes():
    body = _ln_body(p="a_", y="h") + _ln_body(p="b_", x="h") + "\n"
    m = _model(body, _ln_inits("a_") + _ln_inits("b_"))
    m.graph.node[0].name = "LayerNorm_4"
    out = qf.fuse_layer_norm(m)
    assert [n.name for n in out.graph.node] == ["LayerNorm_5", "LayerNorm_6"]


def test_layer_norm_numerics():
    m = _ln_model()
    x = np.random.default_rng(1).standard_normal((2, 4, 16)).astype(F32)
    np.testing.assert_allclose(
        _run_ort(qf.fuse_layer_norm(m), x), _run_ort(m, x), rtol=1e-4, atol=1e-5
    )


# -- Gelu ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(_GELU))
def test_gelu_shapes(name):
    m = _gelu_model(_GELU[name])
    out = qf.fuse_gelu(m)
    g = out.graph.node[-1]
    assert (g.op_type, g.domain, g.name) == ("Gelu", "com.microsoft", "Gelu_0")
    assert list(g.output) == ["y"] and not g.attribute
    assert any(o.domain == "com.microsoft" for o in out.opset_import)
    ort_out = onnxsim.run_pass("fuse_gelu", m, style="ort").model
    if name.startswith("torch"):
        (n,) = ort_out.graph.node
        assert (n.domain, _attrs(n)) == ("", {"approximate": b"none"})
    else:
        assert "Gelu" not in _ops(ort_out)


@pytest.mark.parametrize(
    "body",
    [
        # Keras / TF want the input to be a node's output
        "d = Div(x, rt2)\ne = Erf(d)\na = Add(e, one)\nmh = Mul(a, half)\ny = Mul(mh, x)",
        # the Add's result is read twice
        "h = Mul(x, half)\nd = Div(x, rt2)\ne = Erf(d)\na = Add(e, one)\ny0 = Mul(h, a)\ny = Add(y0, a)",
        "h = Mul(x, x)\nd = Div(x, rt2)\ne = Erf(d)\na = Add(e, one)\ny = Mul(h, a)",
    ],
)
def test_gelu_negative_cases(body):
    m = _gelu_model(body)
    res = onnxsim.run_pass("fuse_gelu", m)
    assert res.info == {"changed": False}
    assert res.model.SerializeToString() == m.SerializeToString()


# -- InstanceNorm / L2Norm ------------------------------------------------------------


def test_instance_norm():
    m = _in_model()
    out = qf.fuse_instance_norm(m)
    (n,) = out.graph.node
    assert (n.op_type, n.name) == ("InstanceNormalization", "final_add")
    assert list(n.input) == ["x", "scale", "bias"]
    assert _attrs(n)["epsilon"] == pytest.approx(1e-3)
    assert {t.name: list(t.dims) for t in out.graph.initializer} == {
        "scale": [4],
        "bias": [4],
    }
    x = np.random.default_rng(2).standard_normal((2, 4, 6, 6)).astype(F32)
    np.testing.assert_allclose(_run_ort(out, x), _run_ort(m, x), rtol=1e-4, atol=1e-4)


def test_instance_norm_with_a_non_initializer_scale_is_left_alone():
    # (the Python original reshaped the bias to [C] before giving up here)
    m = _in_model()
    scale = [t for t in m.graph.initializer if t.name == "scale"][0]
    const = parser.parse_node("scale = Identity(scale_src)")
    scale_src = onnx.TensorProto()
    scale_src.CopyFrom(scale)
    scale_src.name = "scale_src"
    m.graph.initializer.remove(scale)
    m.graph.initializer.append(scale_src)
    m.graph.node.insert(0, const)
    out = qf.fuse_instance_norm(m)
    assert "InstanceNormalization" not in _ops(out)
    bias = [t for t in out.graph.initializer if t.name == "bias"][0]
    assert list(bias.dims) == [1, 4, 1, 1]


def test_l2_norm():
    m = _l2_model()
    out = qf.fuse_l2_norm(m)
    assert _ops(out) == ["Unsqueeze", "LpNormalization"]
    n = out.graph.node[1]
    assert list(n.input) == ["u"] and _attrs(n) == {"p": 2}
    assert [t.name for t in out.graph.initializer] == ["ax"]


def test_quark_matchers_sort_the_graph():
    m = _model("a = Relu(x)\ny = Neg(a)", (), 13, shape=(2,))
    nodes = list(m.graph.node)[::-1]
    del m.graph.node[:]
    m.graph.node.extend(nodes)
    res = onnxsim.run_pass("fuse_l2_norm", m)
    assert res.info == {"changed": True}
    assert _ops(res.model) == ["Relu", "Neg"]
    again = onnxsim.run_pass("fuse_instance_norm", res.model)
    assert again.info == {"changed": False}


# -- apply_fusions --------------------------------------------------------------------


@pytest.mark.parametrize("opset, fused", [(16, False), (17, True), (18, True)])
def test_apply_fusions_layer_norm_opset_gate(opset, fused):
    m = _ln_model(opset) if opset < 18 else None
    if m is None:
        body = (
            _ln_body()
            .replace("<axes=[-1]>(x)", "(x, axes)")
            .replace("<axes=[-1]>(p)", "(p, axes)")
        )
        m = _model(body, _ln_inits() + [_t("axes", [-1], np.int64)], opset)
    assert ("LayerNormalization" in _ops(qf.apply_fusions(m))) is fused


@pytest.mark.parametrize("opset, fused", [(17, False), (20, True), (21, True)])
def test_apply_fusions_gelu_opset_gate(opset, fused):
    m = _gelu_model(_GELU["torch_mul_half_first"], opset)
    assert ("Gelu" in _ops(qf.apply_fusions(m))) is fused


def test_apply_fusions_flags_and_identity():
    m = _ln_model(16)
    # nothing can run: the input itself comes back
    assert qf.apply_fusions(m, instance_norm=False, l2_norm=False) is m
    out = qf.apply_fusions(_ln_model(17), layer_norm=False)
    assert "LayerNormalization" not in _ops(out)
    res = onnxsim.run_pass(
        "apply_fusions", _ln_model(17), instance_norm=False, l2_norm=False, style="ort"
    )
    assert res.info == {"changed": True}
    assert res.model.graph.node[0].name == "sc/LayerNormFusion/"
