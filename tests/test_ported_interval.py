"""Tests for the C++ interval passes (``interval_propagate``, ``interval_quant_bounds``)
and the Python wrappers in onnxsim.interval that delegate to them.

Expected values are computed here with plain numpy in the same float64 order the
original Python implementation used, so the comparisons are exact (IEEE add/mul/div
only; no transcendental functions whose last bit depends on the host libm).
"""

import json

import numpy as np
import onnx
import pytest
from onnx import numpy_helper, parser

import onnxsim
from onnxsim import interval as I
from onnxsim import shape_ranges as sr

_EPS = 64 * np.finfo(np.float64).eps


def _model(body, initializer=None, opset=17, ir_version=8):
    model = parser.parse_model(
        f'<ir_version: {ir_version}, opset_import: ["" : {opset}]> {body}'
    )
    model.graph.initializer.extend(
        numpy_helper.from_array(v, k) for k, v in (initializer or {}).items()
    )
    onnx.checker.check_model(model)
    return model


def _widen(lo, hi):
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    return lo - _EPS * np.abs(lo), hi + _EPS * np.abs(hi)


def _tensors(result):
    return {t.name: numpy_helper.to_array(t) for t in result.model.graph.initializer}


W = np.array([[1.0, -2.0], [0.5, 3.0]], np.float32)
B = np.array([0.25, -1.0], np.float32)
MLP = """
g (float[1, 2] x) => (float[1, 2] y) {
  h = MatMul(x, w)
  r = Relu(h)
  y = Add(r, b)
}"""


def test_run_pass_returns_intervals_as_tensors():
    m = _model(MLP, {"w": W, "b": B})
    res = onnxsim.run_pass("interval_propagate", m, input_ranges={"x": [-1.0, 1.0]})
    t = _tensors(res)
    assert res.info["order"] == ["w", "b", "x", "h", "r", "y"]
    assert sorted(res.info["init_points"]) == ["b", "w"]
    assert res.info["unsupported"] == [] and res.info["ranged"] == []
    # x is a broadcast scalar box; h's bounds are the corner products summed
    # column-wise, then widened
    lo = -np.abs(W.astype(np.float64)).sum(0)
    want_lo, want_hi = _widen(lo, -lo)
    np.testing.assert_array_equal(t["lo:h"].reshape(-1), want_lo)
    np.testing.assert_array_equal(t["hi:h"].reshape(-1), want_hi)
    assert t["lo:h"].dtype == np.float64


def test_propagate_wrapper_rebuilds_the_result_types():
    m = _model(MLP, {"w": W, "b": B})
    res = I.propagate(m, {"x": (-1.0, 1.0)})
    assert isinstance(res, I.IntervalResult)
    assert list(res.intervals) == ["w", "b", "x", "h", "r", "y"]
    w_lo, w_hi = res.intervals["w"]
    assert w_lo is w_hi and w_lo.dtype == np.float32  # constants stay points
    lo, hi = res.intervals["y"]
    assert (
        lo.shape == (1, 2) and np.all(lo <= [0.25, -1.0]) and np.all(hi >= [1.75, 4.0])
    )
    assert res.unsupported == [] and res.ranged == {}
    assert res.contains("y", np.array([[1.0, 2.0]]))


def test_div_by_float32_constant_uses_a_float32_reciprocal():
    # numpy evaluates `1.0 / b` of a float32 initializer in float32 (NEP 50)
    c = np.array([3.0, 7.0], np.float32)
    m = _model("g (float[2] x) => (float[2] y) { y = Div(x, c) }", {"c": c})
    res = I.propagate(m, {"x": (-1.0, 2.0)})
    r = (np.float32(1.0) / c).astype(np.float64)
    want_lo, want_hi = _widen(-1.0 * r, 2.0 * r)
    np.testing.assert_array_equal(res.intervals["y"][0], want_lo)
    np.testing.assert_array_equal(res.intervals["y"][1], want_hi)


def test_unbounded_input_is_unbounded_and_annotations_are_used():
    m = _model(MLP, {"w": W, "b": B})
    res = I.propagate(m)
    assert np.all(np.isinf(res.intervals["y"][1]))
    # one-sided ranges cross the JSON boundary as strings
    res = I.propagate(m, {"x": (0.0, np.inf)})
    lo, hi = res.intervals["h"]
    assert np.isinf(hi).all() or np.isinf(lo).any()


def test_unsupported_op_is_listed():
    m = _model("g (float[3] x) => (float[3] y) { y = Det(x) }")
    res = I.propagate(m, {"x": (-1.0, 1.0)})
    assert res.unsupported == ["Det"]
    assert np.all(np.isinf(res.intervals["y"][0]))


def test_dynamic_dims_give_ranged_shapes():
    m = _model(
        "g (float[N, 4] x) => (float[N, 2] y) { y = MatMul(x, w) }",
        {"w": np.full((4, 2), 0.5, np.float32)},
    )
    res = I.propagate(m, {"x": (0.0, 2.0)}, {"x": [(1, 16), 4]})
    assert res.ranged_names == ["x", "y"]
    shape = res.shape("y")
    assert shape == (sr.Dim(1, 16), sr.exact(2))
    lo, hi = res.hull("y")
    assert lo <= 0.0 and 4.0 <= hi < 4.0 + 1e-9


def test_shape_overrides_option_fills_failed_nodes():
    # an op without a ranged rule fails; the override supplies its shape
    m = _model(
        "g (float[N] x) => (float[N] y) { y = Det(x) }",
    )
    res = onnxsim.run_pass(
        "interval_propagate",
        m,
        input_ranges={"x": [0.0, 1.0]},
        input_shapes=json.dumps({"x": [[1, 5]]}),
    )
    assert [f[0] for f in res.info["failed"]] == [0]
    res = onnxsim.run_pass(
        "interval_propagate",
        m,
        input_ranges={"x": [0.0, 1.0]},
        input_shapes=json.dumps({"x": [[1, 5]]}),
        shape_overrides=json.dumps({"y": [[1, 5, None]]}),
    )
    assert ["y", [[1, 5, None]]] in res.info["ranged"]


def test_shape_fallback_is_replayed_through_the_wrapper():
    seen = []

    def fallback(node, in_shapes, iv):
        seen.append(node.op_type)
        return [in_shapes[0]]

    m = _model("g (float[N] x) => (float[N] y) { y = Det(x) }")
    res = I.propagate(m, {"x": (0.0, 1.0)}, {"x": [(2, 9)]}, shape_fallback=fallback)
    assert seen == ["Det"]
    assert res.shape("y") == (sr.Dim(2, 9),)


def test_einsum_with_ellipsis():
    m = _model(
        'g (float[2, 3, 4] x) => (float[2, 3, 5] y) { y = Einsum<equation="...k,kj->...j">(x, w) }',
        {"w": np.full((4, 5), 0.5, np.float32)},
        opset=13,
    )
    res = I.propagate(m, {"x": (-1.0, 1.0)})
    lo, hi = res.intervals["y"]
    assert lo.shape == (2, 3, 5) and res.unsupported == []
    # term count falls back to the product of every operand's size
    n = 24 * 20
    np.testing.assert_array_equal(hi, _widen(0.0, n * 0.5)[1])


def test_quantization_bounds_through_the_pass():
    m = _model(MLP, {"w": W, "b": B})
    bounds = I.quantization_bounds(m, {"x": (-1.0, 1.0)})
    assert [b.op_type for b in bounds] == ["MatMul"]
    b = bounds[0]
    assert b.reduction_depth == 2 and b.int32_safe and b.fp32_cast_exact
    # activation range [-1, 1] (widened), 8 bits: zero point near the middle
    assert b.act_range[0] <= -1.0 and b.act_range[1] >= 1.0
    assert 127 <= b.act_zero_point <= 128
    assert "MatMul" in I.format_quantization_report(bounds)


def test_bad_options_are_rejected():
    m = _model(MLP, {"w": W, "b": B})
    with pytest.raises(Exception):
        onnxsim.run_pass("interval_propagate", m, bogus=1)
