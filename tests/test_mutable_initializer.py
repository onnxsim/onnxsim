"""``mutable_initializer=True`` keeps initializers that are also inputs overridable."""

import numpy as np
import pytest
from onnx import numpy_helper, parser

import onnxsim


def _model(body, **defaults):
    model = parser.parse_model(f'<ir_version: 8, opset_import: ["": 17]> {body}')
    for name, value in defaults.items():
        model.graph.initializer.append(numpy_helper.from_array(value, name))
    return model


def _run(model, feeds):
    ort = pytest.importorskip("onnxruntime")
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    return session.run(None, feeds)[0]


def _assert_still_overridable(model, feeds):
    simplified, ok = onnxsim.simplify(model, mutable_initializer=True)
    assert ok
    assert [i.name for i in simplified.graph.input] == [
        i.name for i in model.graph.input
    ]
    np.testing.assert_allclose(_run(simplified, feeds), _run(model, feeds), rtol=1e-5)
    return simplified


def test_node_reading_only_defaults_is_not_folded():
    model = _model(
        "g (float[3] x, float[3] w) => (float[3] y) { a = Mul(w, w)  y = Add(x, a) }",
        w=np.ones(3, np.float32),
    )
    _assert_still_overridable(
        model, {"x": np.zeros(3, np.float32), "w": np.full(3, 5, np.float32)}
    )
    simplified, ok = onnxsim.simplify(model)
    assert ok
    assert [n.op_type for n in simplified.graph.node] == ["Add"]


def test_default_shape_is_not_a_known_value():
    model = _model(
        """g (float[2,6] x, int64[2] s) => (float[a,b] y)
        { two = Constant<value_ints = [1, 1]>()  t = Mul(s, two)  y = Reshape(x, t) }""",
        s=np.array([3, 4], np.int64),
    )
    feeds = {
        "x": np.arange(12, dtype=np.float32).reshape(2, 6),
        "s": np.array([4, 3], np.int64),
    }
    _assert_still_overridable(model, feeds)


def test_zero_default_initial_state_is_kept():
    rng = np.random.default_rng(0)
    model = _model(
        """g (float[2,1,3] x, float[1,1,4] h) => (float[2,1,1,4] y)
        { y = GRU<hidden_size = 4>(x, w, r, , , h) }""",
        h=np.zeros((1, 1, 4), np.float32),
        w=rng.random((1, 12, 3), np.float32),
        r=rng.random((1, 12, 4), np.float32),
    )
    feeds = {
        "x": rng.random((2, 1, 3), np.float32),
        "h": np.ones((1, 1, 4), np.float32),
    }
    _assert_still_overridable(model, feeds)
