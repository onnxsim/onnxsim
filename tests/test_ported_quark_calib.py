"""Tests for the C++ ports in ``onnxsim/ported_quark_calib.cpp``: AMD Quark's
histogram calibrators (``quark_histogram_update`` / ``quark_histogram_range``
/ ``quark_histogram_ranges``, onnxsim/quark_calibration.py) and the
AutoMixprecision cache key (``quark_amp_named_nodes`` /
``quark_amp_cache_key``, onnxsim/quark_amp_cache.py), through the pass
registry and the Python modules that now delegate to them."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from onnx import parser

import onnxsim
from onnxsim.quark_amp_cache import (
    cache_key,
    quark_cache_key,
    quark_named_nodes,
    target_config_repr,
)
from onnxsim.quark_calibration import QuarkHistogram, lwp_select

RNG = np.random.default_rng(0)
PASSES = {
    "quark_histogram_update",
    "quark_histogram_range",
    "quark_histogram_ranges",
    "quark_amp_named_nodes",
    "quark_amp_cache_key",
}


def _model(body, opset=17, ir_version=9):
    return parser.parse_model(
        f'<ir_version: {ir_version}, opset_import: ["": {opset}]> {body}'
    )


def test_passes_are_registered():
    by_name = {p["name"]: p for p in onnxsim.list_passes()}
    assert PASSES <= set(by_name)
    assert by_name["quark_histogram_update"]["needs_calibration"]
    assert by_name["quark_amp_named_nodes"]["model_inputs"] == ["model"]
    assert by_name["quark_amp_cache_key"]["model_inputs"] == []


# -- histograms ----------------------------------------------------------------


@pytest.mark.parametrize("num_bins", [8, 128, 2048])
def test_signed_first_batch_is_numpys_histogram(num_bins):
    x = RNG.normal(0, 3, 1000).astype(np.float32)
    h = QuarkHistogram(num_bins, absolute=False)
    h.add(x)
    t = np.float32(max(abs(x.min()), abs(x.max())))
    hist, edges = np.histogram(x, num_bins, range=(-t, t))
    np.testing.assert_array_equal(h.hist, hist)
    assert h.edges.dtype == np.float32
    np.testing.assert_array_equal(h.edges, edges)


def test_signed_growth_matches_numpys_histogram_over_the_grown_range():
    first = RNG.uniform(-1, 1, 200).astype(np.float32)
    second = RNG.uniform(-3, 3, 200).astype(np.float32)
    h = QuarkHistogram(16, absolute=False)
    h.add(first)
    old_hist, old_thr = h.hist.copy(), h.threshold
    h.add(second)
    half = (len(h.hist) - 16) // 2
    assert half > 0 and float(h.threshold) > 3 * 0.9
    stride = np.float32(2) * old_thr / np.float32(16)
    assert h.threshold == np.float32(half) * stride + old_thr
    hist, edges = np.histogram(second, len(h.hist), range=(-h.threshold, h.threshold))
    hist[half : len(hist) - half] += old_hist
    np.testing.assert_array_equal(h.hist, hist)
    np.testing.assert_array_equal(h.edges, edges)
    assert int(h.hist.sum()) == 400


def test_absolute_layout_first_batch_and_appended_bins():
    h = QuarkHistogram(10, absolute=True)
    h.add(np.array([0.5, 0.6, 0.7, 1.0], np.float32))
    hist, edges = np.histogram(np.array([0.5, 0.6, 0.7, 1.0], np.float32), 10)
    np.testing.assert_array_equal(h.hist, hist)
    np.testing.assert_array_equal(h.edges, edges.astype(np.float32))
    h.add(np.array([2.0, 0.1, -1.5], np.float32))
    # the original's values: 0.1 (below the first batch's smallest magnitude)
    # and 2.0 (past the last float32-rounded edge) are dropped
    assert h.hist.size == 30 and int(h.hist.sum()) == 5
    assert float(h.edges[-1]) == 1.9999990463256836
    assert h.percentile_range(50) == (-0.699999988079071, 0.699999988079071)
    assert lwp_select(h, [50, 90, 100], "int8") == (
        -1.4999995231628418,
        1.4999995231628418,
    )


def test_float16_data_keeps_float16_edges():
    h = QuarkHistogram(4, absolute=True)
    h.add(np.array([0.1, 0.3, 1.0], np.float16))
    h.add(np.array([3.3], np.float16))
    assert h.edges.dtype == np.float16
    assert h.edges.tolist()[:3] == [0.0999755859375, 0.324951171875, 0.5498046875]
    assert float(h.edges[-1]) == 3.470703125
    assert h.hist.tolist() == [2, 0, 0, 1] + [0] * 10 + [1]


def test_ranges_of_a_grown_signed_histogram():
    h = QuarkHistogram(8, absolute=False)
    h.add(np.array([-1, -0.5, 0.25, 1.0], np.float32))
    h.add(np.array([2.5, -2.5], np.float32))
    assert h.hist.size == 22
    assert h.percentile_range(90, symmetric=False) == (-2.5, 2.5)
    assert h.distribution_range() == (-2.75, 2.75)
    assert h.entropy_range(4) == (-1.0, 1.25)


def test_percentile_is_the_cumulative_share_edge():
    x = RNG.normal(0, 1, 5000).astype(np.float32)
    h = QuarkHistogram(2048, absolute=True)
    h.add(x)
    for p in (50.0, 99.0, 99.999, 100.0):
        cdf = np.cumsum(h.hist / h.hist.sum())
        e = h.edges[np.searchsorted(cdf, p / 100.0)]
        want = (max(float(-e), float(h.rmin)), min(float(e), float(h.rmax)))
        assert h.percentile_range(p) == want


def test_entropy_search_opens_with_growth():
    h = QuarkHistogram(128, absolute=False)
    h.add(RNG.normal(0, 1, 2000).astype(np.float32))
    assert h.entropy_range() == (float(h.rmin), float(h.rmax))
    h.add(RNG.normal(0, 4, 2000).astype(np.float32))
    assert h.hist.size > 128
    lo, hi = h.entropy_range()
    assert float(h.rmin) <= lo < 0 < hi <= float(h.rmax)


def test_errors():
    h = QuarkHistogram(16, absolute=False)
    with pytest.raises(ValueError):
        h.add(np.array([1.0, np.inf], np.float32))
    h.add(np.array([1.0, -2.0], np.float32))
    with pytest.raises(ValueError):
        h.percentile_range(101, symmetric=False)
    with pytest.raises(ValueError):
        h.percentile_range(99)  # symmetric needs the absolute layout
    with pytest.raises(KeyError):
        lwp_select(h, [99], "int4", symmetric=False)
    with pytest.raises(ValueError):
        lwp_select(h, [99], "int8", metric="l1", symmetric=False)
    a = QuarkHistogram(16, absolute=True)
    with pytest.raises(ValueError):
        a.add(np.array([1.0, np.nan], np.float32))  # np.histogram's autodetected range


def test_many_tensor_pass_matches_the_wrapper():
    batches = [
        {
            "a": RNG.normal(0, 1, 300).astype(np.float32),
            "b": RNG.uniform(-2, 5, 300).astype(np.float32),
        }
        for _ in range(3)
    ]
    for method, absolute, opts in [
        ("percentile", True, {"percentile": 99.9}),
        ("percentile", False, {"percentile": 99.0, "symmetric": False}),
        ("entropy", False, {"num_quantized_bins": 64}),
        ("distribution", False, {}),
        ("layerwise_percentile", True, {"candidates": [99.0, 99.9, 100.0]}),
    ]:
        info = onnxsim.run_pass(
            "quark_histogram_ranges",
            calibration_data=batches,
            num_bins=256,
            absolute=absolute,
            method=method,
            **opts,
        ).info
        for name in ("a", "b"):
            h = QuarkHistogram(256, absolute)
            for b in batches:
                h.add(b[name])
            if method == "percentile":
                want = h.percentile_range(opts["percentile"], absolute)
            elif method == "entropy":
                want = h.entropy_range(64)
            elif method == "distribution":
                want = h.distribution_range()
            else:
                want = lwp_select(h, opts["candidates"], "int8")
            assert tuple(info["ranges"][name]) == want


# -- AutoMixprecision cache key ------------------------------------------------------

_QDQ = """
g (float[2] x) => (float[2] y)
  <float s = {0.5}, uint8 z = {0}, int8 wq = {1, 2}, float ws = {0.1},
   int8 wz = {0}, int32 bq = {3, 4}, float bs = {0.05}, int32 bz = {0, 0}> {
  q = QuantizeLinear(x, s, z)
  dq = DequantizeLinear(q, s, z)
  w = DequantizeLinear(wq, ws, wz)
  b = DequantizeLinear(bq, bs, bz)
  t = Add(dq, w)
  tf = Identity(t)
  y = Add(tf, b)
}
"""


def _qdq_model():
    # The text format's identifiers cannot contain "/", which onnxsim's float
    # tensors (``t/f``) and Quark's names use, so rename after parsing.
    m = _model(_QDQ)
    for n in m.graph.node:
        n.input[:] = ["t/f" if x == "tf" else x for x in n.input]
        n.output[:] = ["t/f" if x == "tf" else x for x in n.output]
    return m


def test_named_nodes_follow_quarks_quantizer_naming():
    nodes = quark_named_nodes(_qdq_model())
    assert nodes[0] == (
        "x_QuantizeLinear",
        "QuantizeLinear",
        ["x", "x_scale", "x_zero_point"],
        ["x_QuantizeLinear_Output"],
    )
    assert nodes[1][0] == "x_DequantizeLinear"
    assert nodes[1][3] == ["x_DequantizeLinear_Output"]
    assert nodes[2] == (
        "w_DequantizeLinear",
        "DequantizeLinear",
        ["w_quantized", "w_scale", "w_zero_point"],
        ["w_DequantizeLinear_Output"],
    )
    # an int32 zero point marks a bias: the output keeps the plain name
    assert nodes[3] == (
        "b_DequantizeLinear",
        "DequantizeLinear",
        ["b_quantized", "b_quantized_scale", "b_quantized_zero_point"],
        ["b"],
    )
    assert nodes[4][2] == ["x_DequantizeLinear_Output", "w_DequantizeLinear_Output"]
    # "t/f" is not a quantized tensor here: only "/f_" is rewritten
    assert nodes[5][3] == ["t/f"] and nodes[6][2] == ["t/f", "b"]


def _ref_key(nodes, ops, config, include=(), exclude=()):
    parts = [
        f"{n}|{op}|{','.join(i)}|{','.join(o)}"
        for n, op, i, o in sorted(nodes, key=lambda n: (n[0], n[1]))
    ]
    parts.append("target_op_type:" + ",".join(sorted(ops)))
    parts.append("target_layer_config:" + config)
    parts.append("include_layers:" + ",".join(sorted(include)))
    parts.append("exclude_layers:" + ",".join(sorted(exclude)))
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def test_cache_key_is_the_sha256_of_quarks_text():
    nodes = [
        ("é/b", "Relu", ["x", "y\n"], ["z"]),
        ("a", "MatMul", [], ["o1", "o2"]),
        ("a", "Add", ["p"], []),
    ]
    ops = ["MatMul", "Conv"]
    config = json.dumps({"activation": {"data_type": "Int8"}}, sort_keys=True)
    want = _ref_key(nodes, ops, config, ["l2", "l1"], ["é"])
    assert cache_key(nodes, ops, config, ["l2", "l1"], ["é"]) == want
    info = onnxsim.run_pass(
        "quark_amp_cache_key",
        nodes_json=json.dumps(nodes),
        target_op_types=ops,
        target_config_repr=config,
        include_layers=["l2", "l1"],
        exclude_layers=["é"],
    ).info
    assert info["key"] == want


def test_quark_cache_key_of_a_model():
    spec = SimpleNamespace(
        calibration_method="minmax",
        symmetric=True,
        pof2=False,
        dtype="int8",
    )
    target = SimpleNamespace(
        activation=spec, weight=spec, bias=None, output_tensors=None
    )
    m = _qdq_model()
    key = quark_cache_key(m, target, ["MatMul", "Add"], exclude_layers=["n1"])
    want = _ref_key(
        quark_named_nodes(m), ["MatMul", "Add"], target_config_repr(target), (), ["n1"]
    )
    assert key == want
    info = onnxsim.run_pass("quark_amp_named_nodes", m).info
    assert "key" not in info and len(info["nodes"]) == 7
