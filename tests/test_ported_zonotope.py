"""Tests for the C++ zonotope passes (``zonotope_propagate``, ``zonotope_bound_difference``,
``backward_diff_graph``) and the Python wrappers in onnxsim.zonotope / onnxsim.backward_diff
that delegate to them.

Affine / Relu expectations are computed here in float64 with values that make every step
exact, so they are compared exactly (up to the documented ``_REL_SLACK`` widening). Values
that go through Sigmoid / Tanh (numpy's SIMD transcendentals) or a MatMul / Conv summation
the original left to BLAS / einsum are compared with a tolerance only.
"""

import numpy as np
import onnx
import pytest
from onnx import helper, numpy_helper, parser

import onnxsim
from onnxsim import backward_diff as BD
from onnxsim import zonotope as Z


def _model(body, initializer=None, opset=17, ir_version=8):
    model = parser.parse_model(
        f'<ir_version: {ir_version}, opset_import: ["" : {opset}]> {body}'
    )
    model.graph.initializer.extend(
        numpy_helper.from_array(v, k) for k, v in (initializer or {}).items()
    )
    return model


def _tensors(result):
    return {t.name: numpy_helper.to_array(t) for t in result.model.graph.initializer}


AFFINE = """
g (float[1, 2] x) => (float[1, 2] y) {
  a = Mul(x, two)
  b = Add(a, one)
  y = Relu(b)
}"""
AFFINE_INIT = {
    "two": np.array([2.0, -1.0], np.float32),
    "one": np.array([1.0, 0.5], np.float32),
}

W = np.array([[1.0, -2.0], [0.5, 1.5]], np.float32)
V = np.array([[1.0, 0.0], [-1.0, 2.0]], np.float32)
GEMM = """
g (float[1, 2] x) => (float[1, 2] y) {
  h = Gemm<transB = 1>(x, w, bias)
  r = Relu(h)
  y = MatMul(r, v)
}"""


def _gemm(bias0=0.125):
    return _model(GEMM, {"w": W, "v": V, "bias": np.array([bias0, -0.25], np.float32)})


def test_run_pass_packs_centres_and_radii():
    m = _model(AFFINE, AFFINE_INIT)
    res = onnxsim.run_pass("zonotope_propagate", m, input_ranges={"x": [-1.0, 1.0]})
    t = _tensors(res)
    kinds = {name: kind for name, kind, _ in res.info["tensors"]}
    assert [n for n, _, _ in res.info["tensors"]] == ["two", "one", "x", "a", "b", "y"]
    assert kinds == {
        "two": "init",
        "one": "init",
        "x": "zono",
        "a": "zono",
        "b": "zono",
        "y": "zono",
    }
    # b = (2x + 1, -x + 0.5): exact centre and radius
    np.testing.assert_array_equal(t["c:b"], [[1.0, 0.5]])
    np.testing.assert_array_equal(t["rad:b"], [[2.0, 1.0]])
    # Relu of [-1, 3] (DeepZ: lam = 3/4, mu = 3/8) and of [-0.5, 1.5] (lam = 3/4, mu = 3/16)
    # (mu carries the documented _REL_SLACK widening, hence the 1e-9 tolerance)
    np.testing.assert_allclose(
        t["c:y"], [[0.75 * 1.0 + 0.375, 0.75 * 0.5 + 0.1875]], rtol=1e-9
    )
    np.testing.assert_allclose(
        t["rad:y"], [[0.75 * 2.0 + 0.375, 0.75 * 1.0 + 0.1875]], rtol=1e-9
    )
    assert res.info["notes"] == []
    assert res.info["stats"]["max_symbols"] == 4  # x's 2 symbols + one fresh per Relu


def test_propagate_wrapper_matches_run_pass():
    m = _model(AFFINE, AFFINE_INIT)
    r = Z.propagate(m, {"x": (-1.0, 1.0)})
    assert isinstance(r.tensors["y"], Z.ZonotopeBounds)
    assert r.tensors["y"].num_symbols == 4
    np.testing.assert_array_equal(r.tensors["two"], AFFINE_INIT["two"])
    lo, hi = r.bounds("b")
    slack = Z._REL_SLACK * np.array([[3.0, 1.5]])
    np.testing.assert_array_equal(lo, np.array([[-1.0, -0.5]]) - slack)
    np.testing.assert_array_equal(hi, np.array([[3.0, 1.5]]) + slack)


def test_ranges_from_annotations_and_missing_range():
    m = _model(AFFINE, AFFINE_INIT)
    with pytest.raises(ValueError, match="x"):
        Z.propagate(m)
    m.metadata_props.add(key="onnxsim.range.x", value='{"min": [-1.0], "max": [1.0]}')
    lo, hi = Z.propagate(m).bounds("a")
    assert lo[0, 0] <= -2.0 and hi[0, 0] >= 2.0 and hi[0, 0] < 2.0 + 1e-8


def test_unknown_option_is_an_error():
    with pytest.raises(Exception, match="nope"):
        onnxsim.run_pass("zonotope_propagate", _model(AFFINE, AFFINE_INIT), nope=1)


def test_box_inputs_use_the_box_part():
    m = _model(AFFINE, AFFINE_INIT)
    r = Z.propagate(m, {"x": (-1.0, 1.0)}, box_inputs=["x*"])
    assert r.stats["max_symbols"] == 0 and r.stats["max_box_elements"] == 2
    lo, hi = r.bounds("y")
    assert np.all(lo <= 0.0) and hi[0, 0] >= 3.0 and hi[0, 1] >= 1.5


def test_fallback_note_and_interval_box():
    m = _model("""
g (float[1, 3] x) => (float[1, 3] y) {
  y = Softmax(x)
}""")
    r = Z.propagate(m, {"x": (-1.0, 1.0)})
    assert len(r.notes) == 1 and r.notes[0].startswith("precision lost at Softmax")
    lo, hi = r.bounds("y")
    assert np.all(lo >= -1e-8) and np.all(hi <= 1.0 + 1e-8) and np.all(lo < hi)


def test_sigmoid_tanh_enclose_samples():
    # transcendental: compared against samples, not bit patterns
    m = _model("""
g (float[1, 4] x) => (float[1, 4] y) {
  s = Sigmoid(x)
  y = Tanh(s)
}""")
    r = Z.propagate(m, {"x": (-2.0, 3.0)})
    lo, hi = r.bounds("y")
    xs = np.linspace(-2.0, 3.0, 101)
    ys = np.tanh(1.0 / (1.0 + np.exp(-xs)))
    assert lo.min() <= ys.min() and hi.max() >= ys.max()
    assert hi.max() - lo.min() < 1.0


def test_bound_difference_identical_and_perturbed():
    ranges = {"x": (-1.0, 1.0)}
    same = Z.bound_difference(_gemm(), _gemm(), ranges)
    assert same.worst < 1e-9 and same.within()
    assert Z.proves_equal(_gemm(), _gemm(), ranges)
    other = Z.bound_difference(_gemm(), _gemm(0.625), ranges)
    assert 0.5 - 1e-6 <= other.worst < 2.0 and not other.within()
    unpaired = Z._bound_difference(_gemm(), _gemm(), ranges, 4096, pair=False).worst
    assert unpaired > same.worst


def test_bound_difference_run_pass_info():
    res = onnxsim.run_pass(
        "zonotope_bound_difference", _gemm(), _gemm(0.625), input_ranges={"x": [-1, 1]}
    )
    t = _tensors(res)
    assert res.info["outputs"] == ["y"]
    assert set(res.info["stats"]) == {"orig", "simplified"}
    assert t["max_abs:y"].shape == (1, 2) and t["max_abs:y"].max() >= 0.5 - 1e-6
    assert np.all(t["ref_min:y"] >= 0.0)


def test_bound_difference_unbounded_input_is_a_note():
    d = Z.bound_difference(_gemm(), _gemm(), {})
    assert not d.bounded and d.notes[0].startswith("unbounded input: input 'x'")


def test_bound_difference_rejects_different_outputs():
    renamed = _gemm()
    renamed.graph.output[0].name = "q"
    renamed.graph.node[-1].output[0] = "q"
    with pytest.raises(ValueError):
        Z.bound_difference(_gemm(), renamed, {"x": (-1.0, 1.0)})


def test_symbol_cap_note():
    d = Z.bound_difference(_gemm(), _gemm(), {"x": (-1.0, 1.0)}, max_symbols=1)
    assert d.bounded and any("symbol cap (1) reached" in n for n in d.notes)


def test_int4_weights_are_decoded():
    # weight-only int4: interval::ArrayFromTensor has no INT4, the zonotope port unpacks it.
    m = _model(
        """
g (float[1, 2] x) => (float[1, 2] y) {
  wf = DequantizeLinear(wq, s)
  y = MatMul(x, wf)
}""",
        {"s": np.array(0.5, np.float32)},
        opset=21,
        ir_version=10,
    )
    # numpy_helper.from_array has no int4 path here; make_tensor packs it
    m.graph.initializer.append(
        helper.make_tensor("wq", onnx.TensorProto.INT4, [2, 2], [3, -2, -8, 7])
    )
    r = Z.propagate(m, {"x": (-1.0, 1.0)})
    np.testing.assert_array_equal(r.tensors["wf"], [[1.5, -1.0], [-4.0, 3.5]])
    lo, hi = r.bounds("y")
    assert hi[0, 0] >= 5.5 and hi[0, 0] < 5.5 + 1e-8 and lo[0, 1] <= -4.5


def test_backward_diff_identical_is_zero_without_a_graph():
    res = onnxsim.run_pass(
        "backward_diff_graph", _gemm(), _gemm(), input_ranges={"x": [-1, 1]}
    )
    assert res.info["has_graph"] is False and res.info["aligned"] == []
    t = _tensors(res)
    np.testing.assert_array_equal(t["__bd__/max_abs/y"], 0.0)


def test_backward_diff_chain_graph_and_wrapper():
    res = onnxsim.run_pass(
        "backward_diff_graph", _gemm(), _gemm(0.625), input_ranges={"x": [-1, 1]}
    )
    assert res.info["has_graph"] is True and [a[0] for a in res.info["aligned"]] == [
        "y"
    ]
    t = _tensors(res)
    lo, hi = t["__bd__/chain_lo/y"], t["__bd__/chain_hi/y"]
    # only the first hidden unit's bias moved (by 0.5); Relu can absorb part of it
    assert lo.ravel()[0] <= -0.5 + 1e-9 and hi.ravel()[0] >= -1e-12
    d = BD.bound_difference(_gemm(), _gemm(0.625), {"x": (-1.0, 1.0)})
    zd = Z.bound_difference(_gemm(), _gemm(0.625), {"x": (-1.0, 1.0)})
    assert d.bounded and 0.5 - 1e-6 <= d.worst <= zd.worst + 1e-6


def test_backward_diff_missing_range_note():
    d = BD.bound_difference(_gemm(), _gemm(0.625), {})
    assert not d.bounded and d.notes == ["unbounded input: ['x'] have no range"]
