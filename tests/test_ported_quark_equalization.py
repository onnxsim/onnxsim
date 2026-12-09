"""The C++ port of :mod:`onnxsim.quark_equalization` (Quark-faithful CLE, stem
equalization, Clip6 -> Relu and the ``CLEConfig`` driver), reached through the
pass registry (``onnxsim.run_pass``) and through the module's functions, which
now delegate to it.

The golden weights below were produced by the original numpy implementation
of the module (before the port); the C++ port mirrors its float32 arithmetic,
so they agree to the last bit. ``tests/test_quark_algo_options.py`` and
``tests/test_quark_algo_parity.py`` (against AMD Quark itself) cover the
module's behaviour in depth.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import numpy_helper, parser

import onnxsim
from onnxsim.quark_equalization import (
    DEFAULT_OP_TYPES,
    apply_cle_config,
    equalize,
    replace_clip6_with_relu,
    stem_equalize,
)

ort = pytest.importorskip("onnxruntime")


def _model(body, inits=None, opset=17, ir_version=9):
    model = parser.parse_model(
        f'<ir_version: {ir_version}, opset_import: ["" : {opset}]> {body}'
    )
    model.graph.initializer.extend(
        numpy_helper.from_array(np.asarray(v, np.float32), k)
        for k, v in (inits or {}).items()
    )
    for i, n in enumerate(model.graph.node):
        n.name = f"n{i}_{n.op_type}"
    return model


def _w(rng, *shape, scale=0.5):
    return (rng.standard_normal(shape) * scale).astype(np.float32)


def _arr(model, name):
    return numpy_helper.to_array(
        next(t for t in model.graph.initializer if t.name == name)
    )


def _same(a, b):
    return [t.SerializeToString() for t in a.graph.initializer] == [
        t.SerializeToString() for t in b.graph.initializer
    ]


def _run(model, x):
    sess = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    return sess.run(None, {"x": x})[0]


# -- catalogue ---------------------------------------------------------------------


def test_catalogue_lists_the_ported_passes_with_their_options():
    passes = {p["name"]: p for p in onnxsim.list_passes()}
    for name in (
        "replace_clip6_with_relu",
        "quark_equalize",
        "quark_stem_equalize",
        "apply_cle_config",
    ):
        assert name in passes
        assert passes[name]["returns_model"]
        assert not passes[name]["needs_calibration"]
    opts = {o["name"]: o for o in passes["quark_equalize"]["options"]}
    assert opts["steps"]["default"] == 1
    assert opts["balance_method"]["default"] == "max"
    assert opts["weight_threshold"]["default"] == 0.5
    assert opts["scale_append_bias"]["default"] is True
    assert opts["scale_use_threshold"]["default"] is True
    assert opts["total_layer_diff_threshold"]["default"] == pytest.approx(1.9e-7)
    assert opts["op_types"]["default"] == list(DEFAULT_OP_TYPES)
    assert opts["op_types"]["type"] == "string_list"
    assert opts["replace_clip6"]["default"] is False
    stem = {o["name"]: o for o in passes["quark_stem_equalize"]["options"]}
    assert stem["op_types"]["default"] == ["Conv", "Gemm", "MatMul"]
    cfg = {o["name"] for o in passes["apply_cle_config"]["options"]}
    assert {"steps", "weight_threshold", "replace_clip6", "exclude", "op_types"} <= cfg


# -- golden weights from the original numpy implementation -------------------------

PAIR_BODY = """g (float[1,2,4,4] x) => (float[1,3,4,4] y) {
    c0 = Conv<group=1>(x, w0, b0)
    r0 = Relu(c0)
    y = Conv<group=1>(r0, w1)
}"""

PAIR_INITS = dict(
    w0=np.array([0.5, -1.5, 2.0, 0.25, -0.1, 0.05, 3.0, -4.0]).reshape(4, 2, 1, 1),
    b0=[0.3, -12.0, 0.01, 2.5],
    w1=np.array(
        [1.0, -0.2, 4.0, 0.5, 0.3, 0.7, -2.0, 0.1, -1.0, 0.05, 0.6, -0.9]
    ).reshape(3, 4, 1, 1),
)

_PAIR_DEFAULT = dict(
    w0=[0.40824828, -1.2247448, 0.6831301, 0.08539126]
    + [-0.6324555, 0.31622776, 1.423025, -1.8973666],
    b0=[0.24494897, -4.0987806, 0.06324555, 1.1858542],
    w1=[1.2247449, -0.58554, 0.6324555, 1.0540925, 0.36742347, 2.04939]
    + [-0.31622776, 0.21081851, -1.2247449, 0.146385, 0.09486833, -1.8973665],
)

PAIR_GOLDEN = [
    ({}, _PAIR_DEFAULT),
    ({"weight_threshold": 2.0}, _PAIR_DEFAULT),
    (
        {"steps": -1},
        dict(
            w0=[0.40824828, -1.2247448, 0.68313, 0.08539125]
            + [-0.6324555, 0.31622776, 1.423025, -1.8973666],
            b0=[0.24494897, -4.09878, 0.06324555, 1.1858542],
            w1=[1.2247449, -0.58554006, 0.6324555, 1.0540925, 0.36742347]
            + [2.0493903, -0.31622776, 0.21081851, -1.2247449, 0.14638501]
            + [0.09486833, -1.8973665],
        ),
    ),
    (
        {"scale_append_bias": False},
        dict(
            w0=[0.40824828, -1.2247448, 1.183216, 0.147902]
            + [-0.6324555, 0.31622776, 1.423025, -1.8973666],
            b0=[0.24494897, -7.0992956, 0.06324555, 1.1858542],
            w1=[1.2247449, -0.3380617, 0.6324555, 1.0540925, 0.36742347]
            + [1.1832159, -0.31622776, 0.21081851, -1.2247449, 0.08451542]
            + [0.09486833, -1.8973665],
        ),
    ),
]


@pytest.mark.parametrize("options, golden", PAIR_GOLDEN)
def test_conv_pair_matches_the_original_bit_for_bit(options, golden):
    model = _model(PAIR_BODY, PAIR_INITS)
    for out in (
        equalize(model, **options),
        onnxsim.run_pass("quark_equalize", model, **options).model,
    ):
        for name, want in golden.items():
            np.testing.assert_allclose(
                _arr(out, name).ravel(), np.float32(want), rtol=1e-7, atol=0
            )


def test_gemm_pair_matches_the_original_bit_for_bit():
    model = _model(
        """g (float[2,3] x) => (float[2,2] y) {
            h = Gemm<transB=1>(x, w0, b0)
            r = LeakyRelu<alpha=0.1>(h)
            y = Gemm(r, w1)
        }""",
        dict(
            w0=[[1.0, -2.0, 0.5], [0.1, 0.2, -0.05], [4.0, 0.0, -3.0]],
            b0=[0.5, -0.2, 7.0],
            w1=[[0.3, -1.0], [2.0, 0.4], [-0.6, 0.9]],
        ),
    )
    out = equalize(model)
    golden = dict(
        w0=[0.70710677, -1.4142135, 0.35355338, 0.31622776, 0.6324555]
        + [-0.15811388, 1.8973666, 0.0, -1.423025],
        b0=[0.35355338, -0.6324555, 3.3203917],
        w1=[0.42426407, -1.4142135, 0.6324555, 0.12649111, -1.264911, 1.8973665],
    )
    for name, want in golden.items():
        np.testing.assert_allclose(
            _arr(out, name).ravel(), np.float32(want), rtol=1e-7, atol=0
        )


# -- behaviour ---------------------------------------------------------------------


def _conv_chain(seed=0):
    rng = np.random.default_rng(seed)
    return _model(
        """g (float[1,3,8,8] x) => (float[1,4,8,8] y) {
            c0 = Conv<group=1, pads=[1,1,1,1]>(x, w0, b0)
            r0 = Relu(c0)
            c1 = Conv<group=8, pads=[1,1,1,1]>(r0, w1, b1)
            r1 = Relu(c1)
            c2 = Conv<group=1>(r1, w2, b2)
            r2 = LeakyRelu<alpha=0.1>(c2)
            y = Conv<group=1>(r2, w3)
        }""",
        dict(
            w0=_w(rng, 8, 3, 3, 3, scale=2.0),
            b0=_w(rng, 8),
            w1=_w(rng, 8, 1, 3, 3),
            b1=_w(rng, 8),
            w2=_w(rng, 4, 8, 1, 1, scale=0.3),
            b2=_w(rng, 4),
            w3=_w(rng, 4, 4, 1, 1, scale=0.2),
        ),
    )


X = np.random.default_rng(1).standard_normal((1, 3, 8, 8)).astype(np.float32)


@pytest.mark.parametrize("steps", [1, 2, -1])
def test_quark_equalize_preserves_the_function(steps):
    model = _conv_chain()
    before = model.SerializeToString()
    result = onnxsim.run_pass("quark_equalize", model, steps=steps)
    assert result.info == {"changed": True}
    assert model.SerializeToString() == before  # input untouched
    assert not _same(model, result.model)
    np.testing.assert_allclose(
        _run(result.model, X), _run(model, X), rtol=1e-4, atol=1e-4
    )
    out = equalize(model, steps=steps)
    assert out is not model
    assert _same(out, result.model)


def test_quark_equalize_options_and_negative_cases():
    model = _conv_chain()
    names = [n.name for n in model.graph.node]
    unchanged = [
        dict(steps=0),
        dict(nodes_to_exclude=[n for n in names if "Conv" in n]),
        dict(op_types=["Gemm"]),
    ]
    for opts in unchanged:
        result = onnxsim.run_pass("quark_equalize", model, **opts)
        assert result.info == {"changed": False}, opts
        assert _same(model, result.model)
    only = onnxsim.run_pass(
        "quark_equalize", model, nodes_to_quantize=["n0_Conv", "n2_Conv"]
    )
    assert only.info == {"changed": True}
    with pytest.raises(ValueError, match="balance method"):
        onnxsim.run_pass("quark_equalize", model, balance_method="mean")
    with pytest.raises(ValueError, match="balance method"):
        equalize(model, balance_method="mean")


def test_quark_equalize_replace_clip6():
    rng = np.random.default_rng(3)
    model = _model(
        """g (float[1,3,8,8] x) => (float[1,4,8,8] y) {
            c0 = Conv<group=1, pads=[1,1,1,1]>(x, w0, b0)
            r0 = Clip(c0, lo, hi)
            y = Conv<group=1>(r0, w1)
        }""",
        dict(
            w0=_w(rng, 8, 3, 3, 3, scale=2),
            b0=_w(rng, 8),
            w1=_w(rng, 4, 8, 1, 1),
            lo=np.float32(0),
            hi=np.float32(6),
        ),
    )
    assert onnxsim.run_pass("quark_equalize", model).info == {"changed": False}
    out = onnxsim.run_pass("quark_equalize", model, replace_clip6=True)
    assert out.info == {"changed": True}
    assert [n.op_type for n in out.model.graph.node] == ["Conv", "Relu", "Conv"]
    assert {t.name for t in out.model.graph.initializer} == {"w0", "b0", "w1"}


def test_replace_clip6_with_relu_works_in_place():
    model = _model(
        """g (float[1,3] x) => (float[1,3] y) {
            a = Clip(x, lo, hi)
            b = Clip(a, lo, five)
            y = Identity(b)
        }""",
        dict(lo=np.float32(0), hi=np.float32(6), five=np.float32(5)),
    )
    result = onnxsim.run_pass("replace_clip6_with_relu", model)
    assert result.info == {"changed": True}
    assert [n.op_type for n in result.model.graph.node] == ["Relu", "Clip", "Identity"]
    relu = result.model.graph.node[0]
    assert (list(relu.input), list(relu.output), relu.name) == (["x"], ["a"], "n0_Clip")
    assert not relu.attribute and not relu.domain
    assert {t.name for t in result.model.graph.initializer} == {"lo", "five"}

    same = replace_clip6_with_relu(model)
    assert same is model  # in place, like the original
    assert model.SerializeToString() == result.model.SerializeToString()
    assert onnxsim.run_pass("replace_clip6_with_relu", model).info == {"changed": False}


def _stem(activation="Relu"):
    rng = np.random.default_rng(4)
    ramp = np.linspace(0.05, 2, 8).astype(np.float32)
    return _model(
        f"""g (float[1,3,8,8] x) => (float[1,4,8,8] y) {{
            c0 = Conv<group=1, pads=[1,1,1,1]>(x, w0, b0)
            r0 = {activation}(c0)
            bn = BatchNormalization(r0, g, be, mu, var)
            y = Conv<group=1>(bn, w1)
        }}""",
        dict(
            w0=_w(rng, 8, 3, 3, 3) * ramp[:, None, None, None],
            b0=_w(rng, 8),
            g=np.abs(_w(rng, 8)) + 0.5,
            be=_w(rng, 8),
            mu=_w(rng, 8),
            var=np.abs(_w(rng, 8)) + 0.5,
            w1=_w(rng, 4, 8, 1, 1),
        ),
    )


def test_quark_stem_equalize():
    model = _stem()
    result = onnxsim.run_pass("quark_stem_equalize", model, op_types=["Conv"])
    assert result.info == {"changed": True}
    out = result.model
    np.testing.assert_allclose(_run(out, X), _run(model, X), rtol=1e-4, atol=1e-4)
    w = _arr(model, "w0")
    absmax = np.abs(w).reshape(8, -1).max(1)
    s = np.clip(absmax.max() / absmax, 1, 16).astype(np.float32)
    np.testing.assert_array_equal(_arr(out, "w0"), w * s[:, None, None, None])
    np.testing.assert_array_equal(_arr(out, "b0"), _arr(model, "b0") * s)
    np.testing.assert_array_equal(_arr(out, "g"), _arr(model, "g") / s)
    np.testing.assert_array_equal(_arr(out, "mu"), _arr(model, "mu") * s)
    assert _same(stem_equalize(model, ["Conv"]), out)
    # not positively homogeneous / not a stem under the op filter
    for m, ops in ((_stem("Sigmoid"), ["Conv"]), (_stem(), ["Gemm"])):
        r = onnxsim.run_pass("quark_stem_equalize", m, op_types=ops)
        assert r.info == {"changed": False}
        assert _same(m, stem_equalize(m, ops))


def test_stem_equalize_scales_a_conv1d_stem_per_channel():
    # the original's ``s[:, None, None, None]`` broadcast a 3-D weight into the
    # wrong shape; the port scales any rank per output channel
    rng = np.random.default_rng(6)
    model = _model(
        """g (float[1,3,8] x) => (float[1,4,8] y) {
            c0 = Conv<group=1, pads=[1,1]>(x, w0)
            bn = BatchNormalization(c0, g, be, mu, var)
            y = Conv<group=1>(bn, w1)
        }""",
        dict(
            w0=_w(rng, 6, 3, 3)
            * np.linspace(0.1, 2, 6, dtype=np.float32)[:, None, None],
            g=np.abs(_w(rng, 6)) + 0.5,
            be=_w(rng, 6),
            mu=_w(rng, 6),
            var=np.abs(_w(rng, 6)) + 0.5,
            w1=_w(rng, 4, 6, 1),
        ),
    )
    out = stem_equalize(model, ["Conv"])
    assert list(out.graph.initializer[0].dims) == [6, 3, 3]
    assert not _same(model, out)
    x = rng.standard_normal((1, 3, 8)).astype(np.float32)
    np.testing.assert_allclose(_run(out, x), _run(model, x), rtol=1e-4, atol=1e-4)


def test_depthwise_conv1d_tail_is_skipped_not_reshaped():
    # the original broadcast a 3-D depthwise tail weight into 4-D; the port
    # leaves such a pair alone
    rng = np.random.default_rng(7)
    model = _model(
        """g (float[1,3,8] x) => (float[1,4,8] y) {
            c0 = Conv<group=1, pads=[1,1]>(x, w0, b0)
            r0 = Relu(c0)
            c1 = Conv<group=4, pads=[1,1]>(r0, w1)
            r1 = Relu(c1)
            y = Conv<group=1>(r1, w2)
        }""",
        dict(
            w0=_w(rng, 4, 3, 3, scale=2),
            b0=_w(rng, 4),
            w1=_w(rng, 4, 1, 3),
            w2=_w(rng, 4, 4, 1),
        ),
    )
    result = onnxsim.run_pass("quark_equalize", model)
    assert result.info == {"changed": False}
    out = equalize(model)
    assert [list(t.dims) for t in out.graph.initializer] == [
        list(t.dims) for t in model.graph.initializer
    ]
    x = rng.standard_normal((1, 3, 8)).astype(np.float32)
    np.testing.assert_allclose(_run(out, x), _run(model, x), rtol=1e-4, atol=1e-4)


def test_apply_cle_config_maps_params_and_extra_options():
    model = _conv_chain()
    default = apply_cle_config(model, {}, {}, [])
    assert len(default.graph.value_info) > 0  # shapes were inferred
    np.testing.assert_allclose(_run(default, X), _run(model, X), rtol=1e-4, atol=1e-4)
    from_params = apply_cle_config(model, {"cle_steps": -1}, {}, [])
    from_extra = apply_cle_config(model, {}, {"CLESteps": -1}, [])
    assert not _same(default, from_params)
    assert _same(from_params, from_extra)
    # extra_options win over the config's fields
    assert _same(
        apply_cle_config(model, {"cle_steps": -1}, {"CLESteps": 1}, []), default
    )
    assert _same(
        apply_cle_config(model, {"cle_weight_threshold": 1e6}, {}, []),
        apply_cle_config(model, {}, {"CLEWeightThreshold": 1e6}, []),
    )
    excluded = apply_cle_config(model, {}, {}, [n.name for n in model.graph.node])
    assert _same(model, excluded)
    with pytest.raises(ValueError, match="balance method"):
        apply_cle_config(model, {"cle_balance_method": "mean"}, {})
    # the registry pass takes the same options flattened
    direct = onnxsim.run_pass("apply_cle_config", model, steps=-1)
    assert direct.info == {"changed": True}
    assert _same(direct.model, from_params)
