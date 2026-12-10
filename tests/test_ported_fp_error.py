"""Tests for the C++ ``fp_roundoff_bound`` pass (onnxsim/ported_fp_error.cpp) and the
``onnxsim.fp_error`` wrapper that delegates to it.

Expected values are worked out from the rules of ``fp_error`` by hand (the first-order
model ``fl(a op b) = (a op b)(1 + d)``, ``gamma_n`` for dot products); the soundness of the
bounds against real executions is tested in ``tests/test_fp_error.py``.
"""

import numpy as np
import onnx
import pytest
from onnx import numpy_helper, parser

import onnxsim
from onnxsim import fp_error

U = 2.0**-24
ETA = 2.0**-150


def _model(body, initializer=(), opset=17, ir_version=8):
    m = parser.parse_model(
        f'<ir_version: {ir_version}, opset_import: ["" : {opset}]> {body}'
    )
    m.graph.initializer.extend(initializer)
    return m


def _decode(res):
    errs = {}
    local = {}
    for t in res.model.graph.initializer:
        if t.name.startswith("err:"):
            errs[t.name[4:]] = numpy_helper.to_array(t)
        elif t.name.startswith("local:"):
            local[t.name[6:]] = numpy_helper.to_array(t)
    return errs, local


MUL = "g (float[2, 3] x) => (float[2, 3] y) { y = Mul(x, x) }"


def _mlp():
    rng = np.random.default_rng(0)
    w = numpy_helper.from_array(rng.standard_normal((3, 2)).astype(np.float32), "w")
    return _model("g (float[1, 3] x) => (float[1, 2] y) { y = MatMul(x, w) }", [w]), w


def test_pass_is_registered():
    names = {p["name"] for p in onnxsim.list_passes()}
    assert "fp_roundoff_bound" in names


def test_pass_mul_rounding():
    res = onnxsim.run_pass(
        "fp_roundoff_bound", _model(MUL), onnx.ModelProto(), input_ranges={"x": [-2, 2]}
    )
    errs, local = _decode(res)
    assert list(errs) == ["x", "y"]
    assert np.all(errs["x"] == 0.0)
    np.testing.assert_allclose(errs["y"], np.full((2, 3), U * 4.0 + ETA), rtol=1e-12)
    np.testing.assert_array_equal(local["y"], errs["y"])
    assert res.info["outputs"] == ["y"]
    assert res.info["tight_ok"] and not res.info["overflowed"]
    assert res.info["n_input_elements"] == 6


def test_pass_matmul_gamma():
    m, w = _mlp()
    res = onnxsim.run_pass(
        "fp_roundoff_bound", m, onnx.ModelProto(), input_ranges={"x": [-1, 1]}
    )
    errs, _ = _decode(res)
    g3 = 3 * U / (1 - 3 * U)
    expect = g3 * np.abs(numpy_helper.to_array(w)).sum(axis=0, dtype=np.float64)
    np.testing.assert_allclose(errs["y"][0], expect, rtol=1e-12)
    assert np.all(errs["w"] == 0.0)  # float32 weights are exact in fp32
    res16 = onnxsim.run_pass(
        "fp_roundoff_bound",
        m,
        onnx.ModelProto(),
        input_ranges={"x": [-1, 1]},
        precision="fp16",
    )
    assert np.all(_decode(res16)[0]["w"] > 0)  # ... but rounded in fp16


def test_pass_range_hints_tighten():
    m = _model(MUL)
    hints = onnx.ModelProto()
    hints.graph.initializer.extend(
        [
            numpy_helper.from_array(np.full((2, 3), -0.5), "lo:x"),
            numpy_helper.from_array(np.full((2, 3), 0.5), "hi:x"),
        ]
    )
    plain = _decode(
        onnxsim.run_pass(
            "fp_roundoff_bound", m, onnx.ModelProto(), input_ranges={"x": [-2, 2]}
        )
    )[0]["y"]
    hinted = _decode(
        onnxsim.run_pass("fp_roundoff_bound", m, hints, input_ranges={"x": [-2, 2]})
    )[0]["y"]
    assert np.all(hinted < plain)
    np.testing.assert_allclose(hinted, U * 0.25 + ETA, rtol=1e-12)


def test_pass_rejects_bad_options():
    with pytest.raises(ValueError):
        onnxsim.run_pass(
            "fp_roundoff_bound", _model(MUL), onnx.ModelProto(), precision="fp8"
        )
    with pytest.raises(ValueError):
        onnxsim.run_pass("fp_roundoff_bound", _model(MUL), onnx.ModelProto(), bogus=1)


def test_wrapper_matches_pass():
    m, _ = _mlp()
    r = fp_error.roundoff_bound(m, {"x": (-1.0, 1.0)}, ranges="interval", tight=False)
    errs, _ = _decode(
        onnxsim.run_pass(
            "fp_roundoff_bound", m, onnx.ModelProto(), input_ranges={"x": [-1, 1]}
        )
    )
    assert list(r.errors) == list(errs)
    for k in errs:
        np.testing.assert_array_equal(r.errors[k], errs[k])
    assert list(r.outputs) == ["y"]
    assert r.bounded and r.worst == r.bound("y")
    assert r.precision == "fp32" and r.unsupported == [] and r.notes == []


def test_wrapper_array_ranges():
    lo = np.array([[-1.0, -2.0, 0.0], [0.0, 0.0, 0.0]])
    hi = np.array([[1.0, 0.5, 3.0], [1.0, 1.0, 1.0]])
    r = fp_error.roundoff_bound(_model(MUL), {"x": (lo, hi)}, ranges="interval")
    m = np.maximum(np.abs(lo), np.abs(hi))
    np.testing.assert_allclose(r.errors["y"], U * m * m + ETA, rtol=1e-12)


def test_wrapper_unsupported_and_overflow():
    m = _model(
        "g (float[4] x) => (float[4] y, float[4] z) { y = Cos(x) z = Mul(x, x) }"
    )
    r = fp_error.roundoff_bound(m, {"x": (-1e20, 1e20)})
    assert np.all(np.isinf(r.outputs["y"])) and np.all(np.isinf(r.outputs["z"]))
    assert r.unsupported == ["Cos"] and not r.bounded
    assert any("no roundoff rule for Cos" in n for n in r.notes)
    assert any("largest finite number" in n for n in r.notes)
    assert "tight pass skipped: a value may overflow the format" in r.notes


def test_wrapper_gemm_alpha_skips_tight_pass():
    rng = np.random.default_rng(1)
    w = numpy_helper.from_array(rng.standard_normal((3, 2)).astype(np.float32), "w")
    m = _model(
        "g (float[1, 3] x) => (float[1, 2] y) { y = Gemm<alpha=0.5>(x, w) }", [w]
    )
    r = fp_error.roundoff_bound(m, {"x": (-1.0, 1.0)})
    assert np.all(np.isfinite(r.outputs["y"]))
    assert any("not expressible as noise" in n for n in r.notes)


def test_wrapper_tight_pass_tightens():
    rng = np.random.default_rng(2)
    w1 = numpy_helper.from_array(rng.standard_normal((6, 6)).astype(np.float32), "w1")
    w2 = numpy_helper.from_array(rng.standard_normal((6, 6)).astype(np.float32), "w2")
    m = _model(
        """g (float[1, 6] x) => (float[1, 6] y) {
            a = MatMul(x, w1)
            b = Relu(a)
            y = MatMul(b, w2)
        }""",
        [w1, w2],
    )
    loose = fp_error.roundoff_bound(m, {"x": (-1.0, 1.0)}, tight=False)
    tight = fp_error.roundoff_bound(m, {"x": (-1.0, 1.0)}, tight=True)
    assert np.all(tight.outputs["y"] <= loose.outputs["y"])
    assert any(n.startswith("tight pass: tightened") for n in tight.notes)


def test_wrapper_ranges_modes():
    m, _ = _mlp()
    with pytest.raises(ValueError):
        fp_error.roundoff_bound(m, {"x": (-1.0, 1.0)}, ranges="bogus")
    with pytest.raises(ValueError):
        fp_error.roundoff_bound(m, {"x": (-1.0, 1.0)}, precision="fp8")
    big = _model("g (float[1, 5000] x) => (float[1, 5000] y) { y = Mul(x, x) }")
    r = fp_error.roundoff_bound(big, {"x": (-1.0, 1.0)}, ranges="auto", tight=False)
    assert r.notes[0] == "zonotope ranges skipped: 5000 input elements > 4096"
    # strict zonotope ranges raise when the zonotope cannot run (no input range)
    with pytest.raises(ValueError):
        fp_error.roundoff_bound(m, None, ranges="zonotope")
    unbounded = fp_error.roundoff_bound(m, None, ranges="auto", tight=False)
    assert unbounded.notes[0].startswith("zonotope ranges unavailable")
    assert not unbounded.bounded


def test_wrapper_constant_node_exact_under_zonotope_ranges():
    # A float32 Constant is stored exactly; intersecting with zonotope ranges must not
    # turn it into an "inexact float64 constant" (the pre-port Python did, under "auto").
    m = _model(
        """g (float[2] x) => (float[2] y) {
            c = Constant<value=float[2] {0.1, 3.0}>()
            y = Mul(x, c)
        }"""
    )
    for ranges in ("interval", "auto", "zonotope"):
        r = fp_error.roundoff_bound(m, {"x": (-1.0, 1.0)}, ranges=ranges)
        assert np.all(r.errors["c"] == 0.0), ranges


def test_wrapper_lib_model():
    m = _model("g (float[2, 4] x) => (float[2, 4] y) { y = Tanh(x) }")
    base = fp_error.roundoff_bound(m, {"x": (-1.0, 1.0)}, ranges="interval")
    lib = fp_error.LibmModel(
        {**fp_error.DEFAULT_LIBM.rel, "Tanh": 32.0}, dict(fp_error.DEFAULT_LIBM.abs_)
    )
    loose = fp_error.roundoff_bound(m, {"x": (-1.0, 1.0)}, ranges="interval", lib=lib)
    np.testing.assert_allclose(
        loose.outputs["y"] - ETA, 2 * (base.outputs["y"] - ETA), rtol=1e-12
    )
    missing = fp_error.LibmModel({"Exp": 4.0}, {"Exp": 0.0})
    r = fp_error.roundoff_bound(m, {"x": (-1.0, 1.0)}, lib=missing)
    assert np.all(np.isinf(r.outputs["y"]))
    assert any("internal limitation (KeyError)" in n for n in r.notes)


def test_tolerance_for_identical_models():
    m, _ = _mlp()
    tol = fp_error.tolerance_for(m, m, {"x": (-1.0, 1.0)})
    assert tol.bounded
    assert tol.real_difference["y"] == 0.0
    assert tol.atol["y"] == tol.roundoff_orig["y"] + tol.roundoff_simplified["y"]
