"""The C++ port of ``onnxsim/qdq_full_graph.py`` (``onnxsim/ported_qdq_graph.cpp``)
reached through the pass registry: ``quantize_full_graph`` and the
``list_full_graph_activations`` / ``bounded_output_tensors`` analyses.

The module functions in :mod:`onnxsim.qdq_full_graph` now delegate to these
passes; the numbers below are re-derived with numpy exactly the way the former
Python implementation computed them (float32 weight scales, float64 activation
and bias arithmetic, round-half-to-even), so the port's byte-level parity is
pinned here. ``test_full_graph_signed_activations.py``,
``test_calibration_streaming.py`` and ``test_calibration_auto.py`` cover the
scheme end to end through ``quantize_static(full_graph=True)``.
"""

from __future__ import annotations

import numpy as np
import onnx
import pytest
from onnx import numpy_helper, parser

import onnxsim
from onnxsim import qdq_full_graph
from onnxsim.qdq_full_graph import (
    _activation_qparams,
    bounded_output_tensors,
    list_full_graph_activations,
    quantize_full_graph,
)


def _model(body, initializer=(), opset=17, ir_version=8):
    model = parser.parse_model(
        f'<ir_version: {ir_version}, opset_import: ["" : {opset}]> {body}'
    )
    model.graph.initializer.extend(initializer)
    return model


def _conv_model(opset=17, seed=0):
    rng = np.random.default_rng(seed)
    w = numpy_helper.from_array(
        (rng.standard_normal((4, 3, 3, 3)) * 0.3).astype(np.float32), "w"
    )
    b = numpy_helper.from_array((rng.standard_normal(4) * 0.1).astype(np.float32), "b")
    k = numpy_helper.from_array(
        rng.standard_normal((1, 4, 1, 1)).astype(np.float32), "k"
    )
    model = _model(
        "g (float[1, 3, 6, 6] x) => (float[1, 4, 6, 6] y, float[1, 4, 6, 6] s) {"
        "  c = Conv<pads = [1, 1, 1, 1]>(x, w, b)"
        "  r = Relu(c)"
        "  t = Transpose<perm = [0, 1, 3, 2]>(r)"
        "  y = Add(t, k)"
        "  s = Sigmoid(y)"
        "}",
        initializer=[w, b, k],
        opset=opset,
    )
    model.graph.node[0].name = "conv"
    return model


def _ranges(model, **exclude):
    rng = np.random.default_rng(1)
    return {
        name: (float(rng.uniform(-3.0, 0.0)), float(rng.uniform(0.5, 4.0)))
        for name in list_full_graph_activations(model, **exclude)
    }


def _inits(model):
    return {t.name: t for t in model.graph.initializer}


def test_catalogue_entries():
    passes = {p["name"]: p for p in onnxsim.list_passes()}
    q = passes["quantize_full_graph"]
    assert q["returns_model"] and q["category"] == "quantization"
    opts = {o["name"]: o for o in q["options"]}
    assert list(opts) == [
        "ranges",
        "per_channel",
        "nodes_to_exclude",
        "op_types_to_exclude",
        "activation_type",
    ]
    assert opts["ranges"]["type"] == "range_map" and opts["ranges"]["required"]
    assert opts["per_channel"]["default"] is True
    assert opts["activation_type"]["default"] == "uint8"
    assert opts["nodes_to_exclude"]["default"] == []
    for name in ("list_full_graph_activations", "bounded_output_tensors"):
        assert not passes[name]["returns_model"]
    assert [o["name"] for o in passes["list_full_graph_activations"]["options"]] == [
        "nodes_to_exclude",
        "op_types_to_exclude",
    ]


def test_analyses():
    model = _conv_model()
    assert list_full_graph_activations(model) == ["c", "r", "s", "t", "x", "y"]
    assert list_full_graph_activations(model, op_types_to_exclude=["Sigmoid"]) == [
        "c",
        "r",
        "t",
        "x",
        "y",
    ]
    # an excluded node's own inputs are only QDQ'd when a quantized node reads them
    assert "x" not in list_full_graph_activations(model, nodes_to_exclude=["conv"])
    assert bounded_output_tensors(model) == ["s"]
    res = onnxsim.run_pass("list_full_graph_activations", model)
    assert res.model is None
    assert res.info == {"names": ["c", "r", "s", "t", "x", "y"]}
    assert onnxsim.run_pass("bounded_output_tensors", model).info == {"names": ["s"]}


def test_run_pass_matches_module_function():
    model = _conv_model()
    ranges = _ranges(model)
    q = quantize_full_graph(model, ranges)
    res = onnxsim.run_pass(
        "quantize_full_graph",
        model,
        ranges={k: list(v) for k, v in ranges.items()},
    )
    assert res.info == {"changed": True}
    assert res.model.SerializeToString() == q.SerializeToString()


def test_structure_and_names():
    model = _conv_model()
    q = quantize_full_graph(model, _ranges(model))
    names = [(n.op_type, n.name) for n in q.graph.node]
    assert names[:5] == [
        ("QuantizeLinear", "x_QuantizeLinear"),
        ("DequantizeLinear", "x_DequantizeLinear"),
        ("DequantizeLinear", "w_w_0_dequantized_DequantizeLinear"),
        ("DequantizeLinear", "b_b_conv_dequantized_DequantizeLinear"),
        ("Conv", "conv"),
    ]
    conv = q.graph.node[4]
    assert list(conv.input) == [
        "x_dequantized",
        "w_w_0_dequantized",
        "b_b_conv_dequantized",
    ]
    assert list(conv.output) == ["c_float"]
    assert [n.op_type for n in q.graph.node].count("QuantizeLinear") == 6
    # the Add's constant operand is quantized like an activation
    add = next(n for n in q.graph.node if n.op_type == "Add")
    assert add.input[1] == "k_c_dequantized"
    assert not q.graph.value_info
    inits = _inits(q)
    assert "w" not in inits and "b" not in inits
    for t in q.graph.initializer:  # numpy_helper.from_array encoding
        assert t.HasField("raw_data")
    onnx.checker.check_model(q)


def _np_activation(lo, hi, qmin=0, qmax=255):
    scale, zp = _activation_qparams(lo, hi, qmin, qmax)
    return np.float32(scale), zp


@pytest.mark.parametrize("per_channel", [True, False])
def test_quantized_values_match_numpy_reference(per_channel):
    model = _conv_model()
    ranges = _ranges(model)
    q = quantize_full_graph(model, ranges, per_channel=per_channel)
    inits = {k: numpy_helper.to_array(v) for k, v in _inits(q).items()}
    src = {k: numpy_helper.to_array(v) for k, v in _inits(model).items()}

    # activations: float64 qparams, scale stored as float32
    for name, (lo, hi) in ranges.items():
        if name == "t":  # Transpose shares its input's scale and zero point
            lo, hi = ranges["r"]
        scale, zp = _np_activation(lo, hi)
        assert inits[f"{name}_scale"] == scale
        assert inits[f"{name}_zero_point"] == zp
        assert inits[f"{name}_zero_point"].dtype == np.uint8

    w = src["w"]
    if per_channel:
        s = (np.maximum(np.abs(w).max(axis=(1, 2, 3)), 1e-12) / 127.0).astype(
            np.float32
        )
        wq = np.clip(np.round(w / s.reshape(-1, 1, 1, 1)), -127, 127).astype(np.int8)
        tag = "w_0"
    else:
        s = np.float32(max(float(np.abs(w).max()), 1e-12) / 127.0)
        wq = np.clip(np.round(w / s), -127, 127).astype(np.int8)
        tag = "w"
    np.testing.assert_array_equal(inits[f"w_{tag}_quantized"], wq)
    np.testing.assert_array_equal(inits[f"w_{tag}_quantized_scale"], s)

    x_scale, _ = _activation_qparams(*ranges["x"], 0, 255)
    bs = (x_scale * np.atleast_1d(s).astype(np.float64)).astype(np.float32)
    bs = np.maximum(bs, np.float32(1e-30))
    bq = np.clip(
        np.round(src["b"].astype(np.float64) / bs), -(2**31), 2**31 - 1
    ).astype(np.int32)
    np.testing.assert_array_equal(inits["b_b_conv_quantized"], bq)

    k = src["k"]
    scale, zp = _activation_qparams(k.min(), k.max(), 0, 255)
    kq = np.clip(np.round(k / scale) + zp, 0, 255).astype(np.uint8)
    np.testing.assert_array_equal(inits["k_c_quantized"], kq)
    assert inits["k_c_quantized_scale"] == np.float32(scale)


def test_ranges_keep_float64_precision():
    # The activation scale is computed from the Python floats in float64 and
    # only then rounded to float32, as the original Python did.
    model = _model("g (float[1, 4] x) => (float[1, 4] y) { y = Relu(x) }")
    ranges = {"x": (-0.1234567891234, 0.9876543210987), "y": (0.0, 0.3333333333333)}
    q = quantize_full_graph(model, ranges)
    inits = {k: numpy_helper.to_array(v) for k, v in _inits(q).items()}
    for name, (lo, hi) in ranges.items():
        scale, zp = _activation_qparams(lo, hi, 0, 255)
        assert inits[f"{name}_scale"] == np.float32(scale)
        assert inits[f"{name}_zero_point"] == zp


@pytest.mark.parametrize("activation_type", ["int8", "uint16", "int16"])
def test_activation_types(activation_type):
    model = _conv_model(opset=21)
    ranges = _ranges(model)
    q = quantize_full_graph(model, ranges, activation_type=activation_type)
    dtype, qmin, qmax = {
        "int8": (np.int8, -128, 127),
        "uint16": (np.uint16, 0, 65535),
        "int16": (np.int16, -32768, 32767),
    }[activation_type]
    zp = numpy_helper.to_array(_inits(q)["x_zero_point"])
    assert zp.dtype == dtype
    assert zp == _activation_qparams(*ranges["x"], qmin, qmax)[1]


def test_exclusions():
    model = _conv_model()
    q = quantize_full_graph(
        model,
        _ranges(model, nodes_to_exclude=["conv"]),
        nodes_to_exclude=["conv"],
    )
    conv = next(n for n in q.graph.node if n.name == "conv")
    assert list(conv.input) == ["x", "w", "b"]  # float weight, no input QDQ
    q = quantize_full_graph(
        model,
        _ranges(model, op_types_to_exclude=["Sigmoid"]),
        op_types_to_exclude=["Sigmoid"],
    )
    assert "s_QuantizeLinear" not in {n.name for n in q.graph.node}


def test_constant_nodes_become_quantized_initializers():
    model = _model(
        "g (float[1, 3] x) => (float[1, 3] y) {"
        "  c = Constant<value = float[1, 3] {0.5, -1.0, 2.0}>()"
        "  y = Mul(x, c)"
        "}"
    )
    q = quantize_full_graph(model, {"x": (-1.0, 1.0), "y": (-2.0, 2.0)})
    assert "Constant" not in {n.op_type for n in q.graph.node}
    assert "c_c_quantized" in _inits(q)


def test_errors():
    model = _conv_model()
    ranges = _ranges(model)
    with pytest.raises(ValueError, match="activation_type must be one of"):
        quantize_full_graph(model, ranges, activation_type="float8")
    with pytest.raises(ValueError, match="opset >= 13"):
        quantize_full_graph(_conv_model(opset=12), ranges)
    with pytest.raises(ValueError, match="uint16 QuantizeLinear"):
        quantize_full_graph(model, ranges, activation_type="uint16")
    with pytest.raises(ValueError, match="no calibrated range for 1 tensors"):
        quantize_full_graph(model, {k: v for k, v in ranges.items() if k != "y"})
    with pytest.raises(ValueError):
        onnxsim.run_pass("quantize_full_graph", model)  # ranges is required


def test_quantized_model_tracks_float_model():
    ort = pytest.importorskip("onnxruntime")
    model = _conv_model()
    rng = np.random.default_rng(3)
    feed = {"x": rng.standard_normal((1, 3, 6, 6)).astype(np.float32)}

    def run(m):
        sess = ort.InferenceSession(
            m.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        return sess.run(None, feed)

    ref = run(model)
    names = list_full_graph_activations(model)
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    existing = {o.name for o in probe.graph.output}
    for n in names:
        if n not in existing:
            probe.graph.output.append(
                onnx.helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT, None)
            )
    vals = dict(zip([o.name for o in probe.graph.output], run(probe)))
    vals["x"] = feed["x"]
    ranges = {n: (float(vals[n].min()), float(vals[n].max())) for n in names}
    out = run(quantize_full_graph(model, ranges))
    for a, b in zip(ref, out):
        a, b = a.ravel(), b.ravel()
        assert float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))) > 0.99


def test_module_keeps_its_public_names():
    for name in (
        "quantize_full_graph",
        "list_full_graph_activations",
        "bounded_output_tensors",
        "_activation_qparams",
    ):
        assert hasattr(qdq_full_graph, name)
