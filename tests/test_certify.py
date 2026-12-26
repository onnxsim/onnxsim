"""Tests for onnxsim.certify (Z3 translation validation of simplify()).

Two kinds of test: (1) the op encodings a proof trusts are checked against
onnx's reference evaluator on concrete inputs, and (2) end-to-end verdicts --
real ``simplify()`` output is proved, and deliberately wrong rewrites (a bad
bias, an RGB<->BGR channel swap) are refuted with a counterexample that is then
replayed on the reference evaluator to confirm it is a genuine difference.
"""

import re
import time

import numpy as np
import onnx
import pytest
from onnx import numpy_helper, parser
from onnx.reference import ReferenceEvaluator

import onnxsim

pytest.importorskip("z3", reason="onnxsim.certify needs the 'verify' extra (z3-solver)")
from onnxsim import certify as C  # noqa: E402


def _model(body, initializer=None, opset=13, ir_version=8):
    model = parser.parse_model(
        f'<ir_version: {ir_version}, opset_import: ["" : {opset}]> {body}'
    )
    model.graph.initializer.extend(
        numpy_helper.from_array(v, k) for k, v in (initializer or {}).items()
    )
    onnx.checker.check_model(model)
    return model


def _f32(rng, *shape):
    return rng.standard_normal(shape).astype(np.float32)


def _conv_bn_relu(rng, k=4, relu=True):
    body = f"""
    m (float[1,3,6,6] x) => (float[1,{k},4,4] y) {{
      c = Conv(x, W, B)
      b = BatchNormalization<epsilon=1e-5>(c, g, be, mu, var)
      {"y = Relu(b)" if relu else "y = Identity(b)"}
    }}"""
    return _model(
        body,
        dict(
            W=_f32(rng, k, 3, 3, 3),
            B=_f32(rng, k),
            g=rng.uniform(0.5, 1.5, k).astype(np.float32),
            be=_f32(rng, k),
            mu=_f32(rng, k),
            var=rng.uniform(0.5, 2, k).astype(np.float32),
        ),
    )


# ---- (1) encodings vs the reference evaluator ------------------------------

_ENCODING_CASES = {
    "conv_stride_pad_dilation": (
        "m (float[1,2,7,7] x) => (float[1,3,3,3] y) "
        "{ y = Conv<strides=[2,2], pads=[1,1,1,1], dilations=[2,2]>(x, W, B) }",
        dict(W=(3, 2, 3, 3), B=(3,)),
        (1, 2, 7, 7),
    ),
    "conv_group": (
        "m (float[1,4,5,5] x) => (float[1,4,3,3] y) { y = Conv<group=2>(x, W) }",
        dict(W=(4, 2, 3, 3)),
        (1, 4, 5, 5),
    ),
    "gemm_trans_alpha_beta": (
        "m (float[3,5] x) => (float[3,4] y) "
        "{ y = Gemm<transB=1, alpha=0.5, beta=2.0>(x, W, C) }",
        dict(W=(4, 5), C=(4,)),
        (3, 5),
    ),
    "matmul_batched": (
        "m (float[2,3,4] x) => (float[2,3,5] y) { y = MatMul(x, W) }",
        dict(W=(4, 5)),
        (2, 3, 4),
    ),
    "batchnorm": (
        "m (float[1,3,2,2] x) => (float[1,3,2,2] y) "
        "{ y = BatchNormalization<epsilon=1e-3>(x, g, be, mu, var) }",
        dict(g=(3,), be=(3,), mu=(3,), var=(3,)),
        (1, 3, 2, 2),
    ),
    "relu_clip_sub_mul": (
        "m (float[6] x) => (float[6] y) "
        "{ a = Relu(x)  lo = Constant<value=float {-0.5}>()  hi = Constant<value=float {0.7}>() "
        "b = Clip(x, lo, hi)  c = Sub(a, b)  y = Mul(c, x) }",
        {},
        (6,),
    ),
    "reshape_transpose_flatten": (
        "m (float[2,3,4] x) => (float[3,8] y) "
        "{ t = Transpose<perm=[1,0,2]>(x)  y = Flatten<axis=1>(t) }",
        {},
        (2, 3, 4),
    ),
}


@pytest.mark.parametrize("case", sorted(_ENCODING_CASES))
def test_encoding_matches_reference_evaluator(case):
    body, shapes, in_shape = _ENCODING_CASES[case]
    rng = np.random.default_rng(0)
    inits = {
        k: rng.uniform(0.5, 1.5, s).astype(np.float32) if k == "var" else _f32(rng, *s)
        for k, s in shapes.items()
    }
    # opset 15, not 13: onnx's ReferenceEvaluator disagrees with onnxruntime and with
    # this encoding on opset-13 BatchNormalization (off by ~0.09 whatever epsilon is),
    # and matches both from opset 15.
    model = _model(body, inits, opset=15)
    x = _f32(rng, *in_shape)
    want = ReferenceEvaluator(model).run(None, {"x": x})[0]
    got = C._concrete_eval(model, {"x": x})["y"]
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


# ---- (2) end-to-end verdicts -----------------------------------------------

_BOX = {"x": (-1.0, 1.0)}


@pytest.fixture
def solver_only(monkeypatch):
    """Without the proved bound on the difference, which would settle these models first."""
    monkeypatch.setattr(C._Prover, "fact", lambda self, a, b: None)


def test_proves_real_simplify_conv_bn_relu():
    model = _conv_bn_relu(np.random.default_rng(1))
    sim, _ = onnxsim.simplify(model)
    assert "BatchNormalization" not in {n.op_type for n in sim.graph.node}
    report = C.certify(model, sim, input_ranges=_BOX)
    assert report.ok, str(report)
    assert report.outputs["y"] == C.PROVED_BOUND


def test_proves_real_simplify_matmul_add_to_gemm():
    rng = np.random.default_rng(2)
    model = _model(
        """
        m (float[1,16] x) => (float[1,4] y) {
          a = MatMul(x, W1)
          b = Add(a, B1)
          r = Relu(b)
          c = MatMul(r, W2)
          y = Add(c, B2)
        }""",
        dict(W1=_f32(rng, 16, 8), B1=_f32(rng, 8), W2=_f32(rng, 8, 4), B2=_f32(rng, 4)),
    )
    sim, _ = onnxsim.simplify(model)
    assert "Gemm" in {n.op_type for n in sim.graph.node}
    report = C.certify(model, sim, input_ranges=_BOX)
    assert report.ok, str(report)


def test_identical_models_are_structural():
    model = _conv_bn_relu(np.random.default_rng(3))
    report = C.certify(model, model)
    assert report.ok and report.outputs["y"] == C.PROVED_STRUCTURAL
    assert report.windows == []


def test_wrong_bias_is_refuted_and_counterexample_is_real():
    rng = np.random.default_rng(4)
    model = _conv_bn_relu(rng, relu=False)
    bad = onnx.ModelProto()
    bad.CopyFrom(model)
    for t in bad.graph.initializer:
        if t.name == "be":
            t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(t) + 0.25, "be"))
    report = C.certify(model, bad, input_ranges=_BOX)
    assert not report.ok and report.outputs["y"] == C.REFUTED
    cex = report.windows[0].counterexample
    x = cex["x"].astype(np.float32)
    a = ReferenceEvaluator(model).run(None, {"x": x})[0]
    b = ReferenceEvaluator(bad).run(None, {"x": x})[0]
    assert np.abs(a - b).max() > 0.2


def _conv_with_weights(w):
    return _model(
        "m (float[1,3,6,6] x) => (float[1,4,4,4] y) { y = Conv(x, W, B) }",
        dict(W=w, B=np.zeros(4, np.float32)),
    )


def test_rgb_bgr_swap_is_refuted_but_symmetric_weights_are_not():
    rng = np.random.default_rng(5)
    w = _f32(rng, 4, 3, 3, 3)
    swapped = C.certify(
        _conv_with_weights(w),
        _conv_with_weights(w[:, ::-1].copy()),
        input_ranges={"x": (0.0, 1.0)},
    )
    assert swapped.outputs["y"] == C.REFUTED

    sym = np.repeat(w[:, :1], 3, axis=1)  # identical across channels: a swap is a no-op
    harmless = C.certify(
        _conv_with_weights(sym),
        _conv_with_weights(sym[:, ::-1].copy()),
        input_ranges={"x": (0.0, 1.0)},
    )
    assert harmless.ok, str(harmless)


def test_unbounded_refutation_explains_missing_ranges():
    model = _conv_bn_relu(np.random.default_rng(6), relu=False)
    sim, _ = onnxsim.simplify(model)
    report = C.certify(model, sim)  # no input_ranges
    if (
        not report.ok
    ):  # folded constants differ by float rounding, amplified by a huge input
        assert "input_ranges" in report.windows[0].detail


def test_unsupported_op_is_skipped_not_proved():
    model = _model("m (float[4] x) => (float[4] y) { y = Abs(x) }")
    other = _model(
        "m (float[4] x) => (float[4] y) { a = Relu(x)  n = Neg(x)  b = Relu(n)  y = Add(a, b) }"
    )
    report = C.certify(model, other)
    assert not report.ok and report.outputs["y"] == C.SKIPPED
    assert "Abs" in report.windows[0].detail


@pytest.mark.usefixtures("solver_only")
def test_large_window_is_not_proved(monkeypatch):
    rng = np.random.default_rng(7)
    model = _conv_bn_relu(rng, relu=False)
    sim, _ = onnxsim.simplify(model)
    # Z3 steps only: the zonotope fallback (below) would otherwise prove this linear fold.
    monkeypatch.setattr(C, "_ZONOTOPE_MAX_ELEMENTS", 0)
    report = C.certify(model, sim, input_ranges=_BOX, max_work=100)
    assert report.outputs["y"] == C.ROUNDED and "too large" in report.windows[0].detail


@pytest.mark.usefixtures("solver_only")
def test_large_window_falls_back_to_zonotope():
    rng = np.random.default_rng(7)
    model = _conv_bn_relu(rng, relu=False)
    sim, _ = onnxsim.simplify(model)
    report = C.certify(model, sim, input_ranges=_BOX, max_work=100)
    assert report.ok and report.outputs["y"] == C.PROVED_AFFINE, str(report)


def test_mismatched_inputs_raise():
    a = _model("m (float[4] x) => (float[4] y) { y = Relu(x) }")
    b = _model("m (float[4] z) => (float[4] y) { y = Relu(z) }")
    with pytest.raises(ValueError, match="inputs differ"):
        C.certify(a, b)


# ---- (3) spatial shrink of windows too large for the full-size encoding ------
#
# A window of spatially local ops is re-encoded at a smaller spatial size that keeps
# all of its border behaviour (see the "Spatial shrink" notes in onnxsim/certify.py).


def _conv_bn_model(rng, h, w, strides=(1, 1), pads=(1, 1, 1, 1), k=4, relu=False):
    oh = (h + pads[0] + pads[2] - 3) // strides[0] + 1
    ow = (w + pads[1] + pads[3] - 3) // strides[1] + 1
    last = "b = BatchNormalization" if relu else "y = BatchNormalization"
    return _model(
        f"""
        m (float[1,3,{h},{w}] x) => (float[1,{k},{oh},{ow}] y) {{
          c = Conv<strides={list(strides)}, pads={list(pads)}>(x, W, B)
          {last}<epsilon=1e-5>(c, g, be, mu, var)
          {"y = Relu(b)" if relu else ""}
        }}""",
        dict(
            W=_f32(rng, k, 3, 3, 3),
            B=_f32(rng, k),
            g=rng.uniform(0.5, 1.5, k).astype(np.float32),
            be=_f32(rng, k),
            mu=_f32(rng, k),
            var=rng.uniform(0.5, 2, k).astype(np.float32),
        ),
        opset=15,
    )


def _with_conv_bias_shifted(model, delta):
    bad = onnx.ModelProto()
    bad.CopyFrom(model)
    conv = next(n for n in bad.graph.node if n.op_type == "Conv")
    bias_name = conv.input[2]
    for t in bad.graph.initializer:
        if t.name == bias_name:
            t.CopyFrom(
                numpy_helper.from_array(numpy_helper.to_array(t) + delta, bias_name)
            )
    return bad


def _run(model, x):
    ort = pytest.importorskip("onnxruntime")
    sess = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    return sess.run(None, {"x": x.astype(np.float32)})[0]


@pytest.mark.usefixtures("solver_only")
@pytest.mark.parametrize(
    "h,w,strides,pads",
    [
        (64, 64, (1, 1), (1, 1, 1, 1)),
        (128, 128, (2, 2), (1, 1, 1, 1)),
        (129, 127, (2, 2), (1, 1, 1, 1)),  # odd sizes: the residue mod stride is kept
        (100, 100, (1, 1), (0, 0, 0, 0)),  # no padding at all: every position interior
        (128, 96, (2, 1), (1, 0, 0, 1)),  # asymmetric strides and pads
    ],
)
def test_shrink_proves_real_simplify_at_realistic_sizes(h, w, strides, pads):
    import re

    model = _conv_bn_model(np.random.default_rng(10), h, w, strides, pads)
    sim, _ = onnxsim.simplify(model, certify=False)
    assert "BatchNormalization" not in {n.op_type for n in sim.graph.node}
    report = C.certify(model, sim, input_ranges=_BOX)
    assert report.ok, str(report)
    win = next(x for x in report.windows if x.status == C.PROVED_REDUCED)
    # "<H>x<W> -> <h>x<w> spatial": smaller, with the same residue modulo the stride
    m = re.search(r"(\d+)x(\d+) -> (\d+)x(\d+) spatial", win.detail)
    fh, fw, rh, rw = map(int, m.groups())
    assert (fh, fw) == (h, w) and rh < h and rw < w
    assert (h - rh) % strides[0] == 0 and (w - rw) % strides[1] == 0


def test_shrink_through_two_stacked_convs():
    # Two 3x3 convs compose to a 5x5 receptive field: two top and two bottom border
    # positions, so the reduced extent must still contain all of them.
    rng = np.random.default_rng(11)
    k = 2

    def bn(tag):
        return {
            "g" + tag: rng.uniform(0.5, 1.5, k).astype(np.float32),
            "be" + tag: _f32(rng, k),
            "mu" + tag: _f32(rng, k),
            "var" + tag: rng.uniform(0.5, 2, k).astype(np.float32),
        }

    model = _model(
        """
        m (float[1,3,32,32] x) => (float[1,2,32,32] y) {
          c1 = Conv<pads=[1,1,1,1]>(x, W1, B1)
          b1 = BatchNormalization<epsilon=1e-5>(c1, g1, be1, mu1, var1)
          c2 = Conv<pads=[1,1,1,1]>(b1, W2, B2)
          y = BatchNormalization<epsilon=1e-5>(c2, g2, be2, mu2, var2)
        }""",
        dict(
            W1=_f32(rng, k, 3, 3, 3),
            B1=_f32(rng, k),
            W2=_f32(rng, k, k, 3, 3),
            B2=_f32(rng, k),
            **bn("1"),
            **bn("2"),
        ),
        opset=15,
    )
    sim, _ = onnxsim.simplify(model, certify=False)
    # a small max_work forces the shrink at this (cheap-to-test) size
    report = C.certify(model, sim, input_ranges=_BOX, max_work=20_000)
    assert report.ok, str(report)
    win = next(w for w in report.windows if w.status == C.PROVED_REDUCED)
    assert "32x32 -> 5x5" in win.detail  # 2 top + 1 interior + 2 bottom positions


@pytest.mark.usefixtures("solver_only")
def test_shrink_peels_a_relu_on_top_of_a_shrunk_window():
    model = _conv_bn_model(np.random.default_rng(18), 64, 64, relu=True)
    sim, _ = onnxsim.simplify(model, certify=False)
    report = C.certify(model, sim, input_ranges=_BOX)
    assert report.ok, str(report)
    assert report.outputs["y"] == C.PROVED_CONGRUENCE  # Relu peeled by congruence
    assert any(w.status == C.PROVED_REDUCED for w in report.windows)


def test_shrink_wrong_rewrite_is_refuted_with_a_full_size_counterexample():
    model = _conv_bn_model(np.random.default_rng(12), 64, 64)
    sim, _ = onnxsim.simplify(model, certify=False)
    bad = _with_conv_bias_shifted(sim, 0.25)
    report = C.certify(model, bad, input_ranges=_BOX)
    assert not report.ok and report.outputs["y"] == C.REFUTED
    win = report.windows[0]
    assert "reduced shape" in win.detail
    assert "confirmed on the original models" in win.detail
    x = win.counterexample["x"]
    assert x.shape == (1, 3, 64, 64)  # the ORIGINAL size, not the reduced one
    assert x.min() >= -1.0 and x.max() <= 1.0  # still inside the declared box
    # independent replay of the counterexample on the two real models
    assert np.abs(_run(model, x) - _run(bad, x)).max() > 0.2


def test_shrink_border_only_bug_is_found_and_lifted_to_the_bottom_right():
    # A: Conv(x) + d*sum(W);  B: Conv(x + d).  Equal in the interior, different only
    # where the window touches the (bottom/right) zero padding -- which the lift must
    # reproduce by moving the violating position to the real bottom-right edge.
    rng = np.random.default_rng(13)
    w = _f32(rng, 4, 3, 3, 3)
    d = np.float32(0.5)
    shift = (d * w.sum(axis=(1, 2, 3))).reshape(1, 4, 1, 1).astype(np.float32)
    a = _model(
        """
        m (float[1,3,64,64] x) => (float[1,4,64,64] y) {
          c = Conv<pads=[0,0,2,2]>(x, W)
          y = Add(c, S)
        }""",
        dict(W=w, S=shift),
        opset=15,
    )
    b = _model(
        """
        m (float[1,3,64,64] x) => (float[1,4,64,64] y) {
          xd = Add(x, D)
          y = Conv<pads=[0,0,2,2]>(xd, W)
        }""",
        dict(W=w, D=np.asarray(d)),
        opset=15,
    )
    report = C.certify(a, b, input_ranges=_BOX)
    assert not report.ok and report.outputs["y"] == C.REFUTED, str(report)
    win = report.windows[0]
    assert "confirmed on the original models" in win.detail
    x = win.counterexample["x"]
    assert x.shape == (1, 3, 64, 64)
    diff = np.abs(_run(a, x) - _run(b, x))
    assert diff.max() > 0.05  # a real difference at full size ...
    assert diff[:, :, :62, :62].max() < 1e-4  # ... only along the bottom/right border


def _forced_shrink_refutation(monkeypatch, replay):
    model = _conv_bn_model(np.random.default_rng(14), 64, 64)
    sim, _ = onnxsim.simplify(model, certify=False)
    bad = _with_conv_bias_shifted(sim, 0.25)
    monkeypatch.setattr(C, "_make_replay", lambda *a, **k: replay)
    return C.certify(model, bad, input_ranges=_BOX)


def test_shrink_replay_that_disagrees_downgrades_refuted_to_skipped(monkeypatch):
    report = _forced_shrink_refutation(monkeypatch, lambda a, b, lifted: False)
    assert report.outputs["y"] == C.SKIPPED and not report.ok
    assert "did not reproduce" in report.windows[0].detail


def test_shrink_without_a_replay_still_refutes_but_says_so(monkeypatch):
    report = _forced_shrink_refutation(monkeypatch, None)
    assert report.outputs["y"] == C.REFUTED
    assert "not replayed" in report.windows[0].detail


def _skipped_with_reason(a, b, reason, status=C.SKIPPED):
    report = C.certify(a, b, max_work=500)
    assert not report.ok and report.outputs["y"] == status, str(report)
    detail = report.windows[0].detail
    assert "not shrinkable" in detail and reason in detail, detail


def test_shrink_refuses_a_non_spatially_local_op():
    rng = np.random.default_rng(15)
    conv = dict(W=_f32(rng, 4, 3, 3, 3), B=_f32(rng, 4))
    a = _model(
        """
        m (float[1,3,16,16] x) => (float[1,1024] y) {
          c = Conv<pads=[1,1,1,1]>(x, W, B)
          y = Flatten(c)
        }""",
        conv,
        opset=15,
    )
    b = _model(
        """
        m (float[1,3,16,16] x) => (float[1,1024] y) {
          c = Conv<pads=[1,1,1,1]>(x, W, B)
          y = Reshape(c, S)
        }""",
        dict(conv, S=np.array([1, -1], dtype=np.int64)),
        opset=15,
    )
    _skipped_with_reason(a, b, "Flatten")


@pytest.mark.usefixtures("solver_only")
def test_shrink_refuses_a_positional_constant():
    rng = np.random.default_rng(16)
    conv = dict(W=_f32(rng, 4, 3, 3, 3), B=_f32(rng, 4))
    pos = _f32(rng, 1, 4, 16, 16)  # a different value at every position
    a = _model(
        """
        m (float[1,3,16,16] x) => (float[1,4,16,16] y) {
          c = Conv<pads=[1,1,1,1]>(x, W, B)
          y = Add(c, P)
        }""",
        dict(conv, P=pos),
        opset=15,
    )
    b = _model(
        """
        m (float[1,3,16,16] x) => (float[1,4,16,16] y) {
          c = Conv<pads=[1,1,1,1]>(x, W, B)
          y = Sub(c, N)
        }""",
        dict(conv, N=-pos),
        opset=15,
    )
    # the same numbers, so nothing is off at all, and yet not proved
    _skipped_with_reason(a, b, "varies over space", C.ROUNDED)


@pytest.mark.usefixtures("solver_only")
def test_shrink_refuses_an_input_range_that_varies_over_space():
    model = _conv_bn_model(np.random.default_rng(17), 64, 64)
    sim, _ = onnxsim.simplify(model, certify=False)
    lo = -np.ones((1, 3, 64, 64), dtype=np.float32)
    hi = np.ones((1, 3, 64, 64), dtype=np.float32)
    report = C.certify(model, sim, input_ranges={"x": (lo, hi)})
    assert report.outputs["y"] == C.ROUNDED and not report.ok
    assert "input range" in report.windows[0].detail


# ---- cost: nothing to prove must cost nothing, and the budget must hold -----


class _NoSolver:
    def __init__(self):
        raise AssertionError("the solver must not be needed")


def test_transposed_and_reshaped_weights_need_no_solver(monkeypatch):
    w = _f32(np.random.default_rng(0), 300, 200)
    body = "m (float[N,300] x) => (float[N,200] y) {{ {} }}"
    orig = _model(
        body.format("t = Transpose(R) f = Reshape(t, s) y = MatMul(x, f)"),
        dict(R=w.T.reshape(200, 300), s=np.array([0, -1], np.int64)),
    )
    same = _model(body.format("y = MatMul(x, W)"), dict(W=w))
    monkeypatch.setattr(C._z3(), "Solver", _NoSolver)
    assert C.certify(orig, same).outputs == {"y": C.PROVED_STRUCTURAL}


def test_transposed_weight_that_differs_is_refuted():
    w = _f32(np.random.default_rng(0), 3, 2)
    body = "m (float[1,3] x) => (float[1,2] y) {{ {} }}"
    orig = _model(body.format("t = Transpose(R) y = MatMul(x, t)"), dict(R=w.T))
    wrong = _model(body.format("y = MatMul(x, W)"), dict(W=w + np.float32(1)))
    assert C.certify(orig, wrong).outputs == {"y": C.REFUTED}


def test_moved_activation_elements_need_no_solver_query(monkeypatch):
    body = "m (float[200,150] x) => (float[200,150] y) {{ {} }}"
    orig = _model(body.format("t = Transpose(x) y = Transpose(t)"))
    simplified = _model(body.format("y = Identity(x)"))

    def check(self, *args):
        raise AssertionError("equal terms must not be sent to the solver")

    monkeypatch.setattr(C._z3().Solver, "check", check)
    report = C.certify(orig, simplified)
    assert report.outputs == {"y": C.PROVED_SMT}


@pytest.mark.usefixtures("solver_only")
def test_total_budget_holds_inside_one_window():
    # Every element needs its own query; all of them take far longer than this.
    n = 40_000
    rng = np.random.default_rng(0)
    a, b = _f32(rng, n), _f32(rng, n)
    body = f"m (float[{n}] x) => (float[{n}] y) {{{{ {{}} }}}}"
    orig = _model(body.format("h = Mul(x, A) y = Mul(h, B)"), dict(A=a, B=b))
    simplified = _model(body.format("y = Mul(x, C)"), dict(C=a * b))
    start = time.monotonic()
    report = C.certify(
        orig, simplified, input_ranges={"x": (-1.0, 1.0)}, total_timeout_ms=1000
    )
    assert time.monotonic() - start < 10
    # Whether the time left is enough to confirm the rounding depends on the machine.
    assert report.outputs["y"] in (C.SKIPPED, C.ROUNDED) and not report.ok
    assert "budget exhausted" in report.windows[0].detail


_TEXT = """<ir_version: 8, opset_import: ["" : {opset}{more}]>
g ({type}[2,3] x) => (float[2,3] y) {{ {body} }} {functions}"""


def _text(body, opset=17, type="float", functions="", more=""):
    return parser.parse_model(
        _TEXT.format(body=body, opset=opset, type=type, functions=functions, more=more)
    )


def _structural(a, b):
    return C.certify(a, b).outputs == {"y": "proved-structural"}


def test_operators_of_other_definitions_are_not_the_same():
    # Softmax normalizes over all axes from ``axis`` on up to opset 12.
    soft = "y = Softmax<axis=0>(x)"
    assert _structural(_text(soft, 11), _text(soft, 11))
    assert _structural(_text(soft, 13), _text(soft, 17))
    assert not C.certify(_text(soft, 11), _text(soft, 13)).ok


def test_local_functions_are_compared_by_what_they_do():
    def model(op):
        body = f'<domain: "l", opset_import: ["" : 17]> f (a) => (b) {{ b = {op}(a) }}'
        return _text("y = l.f(x)", functions=body, more=', "l" : 1')

    assert _structural(model("Relu"), model("Relu"))
    assert _structural(model("Relu"), _text("y = Relu(x)"))
    assert not C.certify(model("Relu"), model("Neg")).ok


def test_random_draws_are_not_merged():
    draw = "a = RandomNormalLike(x) "
    two = _text(draw + "b = RandomNormalLike(x) y = Sub(a, b)")
    assert _structural(two, two)
    assert not C.certify(two, _text(draw + "y = Sub(a, a)")).ok
    # Without training_mode, Dropout draws nothing.
    drop = "a = Dropout(x) "
    twice = _text(drop + "b = Dropout(x) y = Sub(a, b)")
    assert _structural(twice, _text(drop + "y = Sub(a, a)"))


def test_other_input_types_raise():
    cast = "y = Cast<to=1>(x)"
    with pytest.raises(ValueError, match="other types"):
        C.certify(_text(cast), _text(cast, type="int32"))


def test_edits_that_keep_the_computation_are_structural():
    before = _text(
        "a = Relu(x) b = Relu(x) c = Identity(b) d = Neg(x) e = Exp(d) y = Add(a, c)"
    )
    assert _structural(before, _text("r = Relu(x) y = Add(r, r)"))


def test_a_wrong_numbering_is_found(monkeypatch):
    before, after = _text("y = Relu(x)"), _text("y = Neg(x)")
    monkeypatch.setattr(C._Numbering, "_definition", lambda self, node: ("", "same", 1))
    # An operator number that says too little is beyond the check ...
    assert _structural(before, after)
    monkeypatch.undo()
    # ... but a tensor that gets the id of another one is not.
    monkeypatch.setattr(C._Space, "intern", _first_id_always(C._Space.intern))
    with pytest.raises(RuntimeError, match="wrongly"):
        C.certify(before, after)


def _first_id_always(intern):
    def wrong(self, op, args, make):
        return min(intern(self, op, args, make), 1)

    return wrong


def _layers(before, after, consts, ranges=None, opset=17, shape="[2,3]", **kw):
    head = f"g (float{shape} x) => (float y) "
    a = _model(head + "{ " + before + " }", consts, opset=opset)
    b = _model(head + "{ " + after + " }", consts, opset=opset)
    return C.certify(a, b, input_ranges=ranges, **kw).outputs["y"]


def test_folded_constants_are_proved_for_every_input():
    w = np.array([[1, 2], [3, 4], [5, 6]], np.float32)
    b = np.array([1, -2], np.float32)
    s = np.array([2, 0.5], np.float32)
    c = dict(W=w, WT=w.T, b=b, s=s, Ws=w * s, bs=b * s, n=-w, nb=-b, W2=w / 2)
    c["wrong"] = w * s[::-1]
    bound = C.PROVED_BOUND
    add = "m = MatMul(x, W) y = Add(m, b)"
    assert _layers(add, "y = Gemm(x, W, b)", c) == bound
    assert _layers(add, "y = Gemm<transB=1>(x, WT, b)", c) == bound
    assert _layers(add, "y = Gemm<alpha=2.0>(x, W2, b)", c) == bound
    # Neg of a constant is not a constant here.
    assert _layers(add, "m = MatMul(x, W) t = Neg(b) y = Sub(m, t)", c) != bound
    mul = "m = Gemm(x, W, b) y = Mul(s, m)"
    assert _layers(mul, "y = Gemm(x, Ws, bs)", c) == bound
    assert _layers(mul, "y = Gemm(x, wrong, bs)", c) != bound
    assert _layers(mul, "y = Gemm(x, Ws, b)", c) != bound
    assert _layers("m = Gemm(x, W, b) y = Neg(m)", "y = Gemm(x, n, nb)", c) == bound
    # The order of the operators after the layer.
    then = "m = MatMul(x, W) k = Mul(m, s) y = Add(k, b)"
    assert _layers(then, "y = Gemm(x, Ws, b)", c) == bound
    assert _layers(then, "y = Gemm(x, Ws, bs)", c) != bound


def test_rounded_constants_need_a_range():
    rng = np.random.default_rng(3)
    w, s = _f32(rng, 3, 4), _f32(rng, 4)
    c = dict(W=w, s=s, Ws=w * s)
    pair = ("m = MatMul(x, W) y = Mul(m, s)", "y = MatMul(x, Ws)", c)
    assert _layers(*pair, ranges=_BOX) == C.PROVED_BOUND
    assert _layers(*pair) != C.PROVED_BOUND
    assert _layers(*pair, ranges=_BOX, atol=1e-9) != C.PROVED_BOUND


def test_constants_that_are_not_per_channel_are_no_layer():
    w = np.ones((2, 2), np.float32)
    c = dict(W=w, row=np.array([[1], [2]], np.float32), s=np.array([1, 2], np.float32))
    # One factor for each row of the batch, not for each output channel.
    assert (
        _layers(
            "m = MatMul(x, W) y = Mul(m, row)", "y = MatMul(x, W)", c, shape="[2,2]"
        )
        != C.PROVED_BOUND
    )
    k = dict(K=np.ones((2, 2, 1, 1), np.float32), s=np.array([1, 2], np.float32))
    k["Ks"] = k["K"] * k["s"].reshape(2, 1, 1, 1)
    # Along the last axis of a Conv, which is not its channels.
    assert (
        _layers("m = Conv(x, K) y = Mul(m, s)", "y = Conv(x, Ks)", k, shape="[1,2,2,2]")
        != C.PROVED_BOUND
    )


def test_the_padding_of_a_conv_counts_as_an_input():
    kernel = np.ones((1, 1, 2, 2), np.float32)
    c = dict(K=kernel, L=kernel + 1, b=np.array([-4], np.float32))
    pair = (
        "y = Conv<pads=[{0},{0},{0},{0}]>(x, K)",
        "y = Conv<pads=[{0},{0},{0},{0}]>(x, L, b)",
    )
    ones = {"x": (1.0, 1.0)}

    def status(pad):
        return _layers(
            *(p.format(pad) for p in pair), c, ranges=ones, shape="[1,1,4,4]"
        )

    assert status(0) == C.PROVED_BOUND
    assert not status(1).startswith("proved")


def test_stacked_layers_that_are_equal_need_no_solver(monkeypatch):
    rng = np.random.default_rng(5)
    c = dict(W=_f32(rng, 3, 4), b=_f32(rng, 4), V=_f32(rng, 4, 3), c=_f32(rng, 3))
    before = """m = MatMul(x, W) n = Add(m, b) r = Relu(n)
                k = MatMul(r, V) y = Add(k, c)"""
    after = "n = Gemm(x, W, b) r = {}(n) y = Gemm(r, V, c)"
    monkeypatch.setattr(C._Prover, "_smt", lambda self, a, b, mk: mk(C.SKIPPED))
    assert _layers(before, after.format("Relu"), c) == C.PROVED_BOUND
    assert _layers(before, after.format("Sigmoid"), c) != C.PROVED_BOUND
    # A small difference is made greater by the layers after it, and that counts.
    c["b2"] = c["b"] + np.float32(2**-20)
    close = after.format("Relu").replace("x, W, b", "x, W, b2")
    assert _layers(before, close, c) == C.PROVED_BOUND
    assert _layers(before, close, c, atol=1e-6) != C.PROVED_BOUND


# Operators between two layers; the shape after them is [2,4,6,6] or [2,4,3,3].
_BETWEEN = [
    "o = Relu(i)",
    "o = Clip(i, lo, hi)",
    "o = Clip(i, , hi)",
    "o = Neg(i)",
    "t = Relu(i) o = Add(t, i)",
    "t = Relu(i) o = Sub(i, t)",
    "t = Neg(i) u = Relu(i) o = Sum(i, t, u)",
    "o = Mul(i, grid)",
    "o = Sub(grid, i)",
    "o = BatchNormalization(i, s, b, m, v)",
    "o = MaxPool<kernel_shape=[3,3], pads=[1,1,1,1]>(i)",
    "o = MaxPool<kernel_shape=[2,2], strides=[2,2]>(i)",
    "o = AveragePool<kernel_shape=[3,3], pads=[1,1,1,1]>(i)",
    "o = AveragePool<kernel_shape=[3,3], pads=[1,1,1,1], count_include_pad=1>(i)",
    "o = AveragePool<kernel_shape=[2,2], strides=[2,2]>(i)",
    "t = GlobalAveragePool(i) o = Add(i, t)",
    "t = GlobalMaxPool(i) o = Sub(i, t)",
    "t = ReduceMean<axes=[2,3]>(i) o = Add(i, t)",
    "t = ReduceMax<axes=[1]>(i) o = Add(i, t)",
    "t = Transpose<perm=[0,1,3,2]>(i) o = Add(i, t)",
    "t = Relu(i) u = Concat<axis=1>(i, t) o = Gather<axis=1>(u, pick)",
    "t = Concat<axis=2>(i, pair) o = Slice(t, two, eight, two)",
    "t, o = Split<axis=0>(twice)",
    "t = Flatten(i) o = Reshape(t, whole)",
    "t = Neg(i) o = Where(mask, i, t)",
]


def _random_network(rng, names):
    """One network twice, the constants of the second a little different."""
    first, second, body, last = {}, {}, [], "x"

    def number(name, value):
        first[name] = np.asarray(value, np.float32)
        noise = rng.uniform(-1, 1, first[name].shape).astype(np.float32)
        second[name] = (first[name] * (1 + 1e-3 * noise)).astype(np.float32)

    size, channels = 6, 3
    for n, between in enumerate(names):
        number(f"W{n}", rng.normal(size=(4, channels, 3, 3)) * 0.4)
        number(f"B{n}", rng.normal(size=4) * 0.3)
        body.append(f"c{n} = Conv<pads=[1,1,1,1]>({last}, W{n}, B{n})")
        common = dict(
            lo=np.float32(-0.4),
            hi=np.float32(0.5),
            pick=np.array([6, 1, 4, 3]),
            two=np.array([2]),
            eight=np.array([2 + size]),
            whole=np.array([2, 4, size, size]),
            mask=rng.random((4, 1, size)) < 0.5,
        )
        common["grid"] = rng.normal(size=(4, size, size)).astype(np.float32)
        common["pair"] = rng.normal(size=(2, 4, size, size)).astype(np.float32)
        if "twice" in between:
            between = f"twice = Concat<axis=0>(i, i) {between}"
        for name, value in common.items():
            first[f"{name}{n}"] = second[f"{name}{n}"] = np.asarray(value)
        if "Batch" in between:
            for name in "sbm":
                number(f"{name}{n}", rng.normal(size=4) * 0.5)
            number(f"v{n}", rng.uniform(0.5, 2, 4))
        words = {"i": f"c{n}", "o": f"o{n}"}
        words.update({k: f"{k}{n}" for k in (*common, *"sbmvtu", "twice")})
        text = re.sub(
            r"(?<![\w<])(\w+)(?=[,)]| =)",
            lambda m: words.get(m.group(1), m.group(1)),
            between,
        )
        body.append(text)
        last, channels = f"o{n}", 4
        size //= 2 if "strides" in between else 1
    head = f"g (float[2,3,6,6] x) => (float {last})"
    text = f"{head} {{ {' '.join(body)} }}"
    return [
        _model(text, {k: v for k, v in c.items() if re.search(rf"\b{k}\b", text)}, 13)
        for c in (first, second)
    ]


@pytest.mark.parametrize("n", range(len(_BETWEEN)))
def test_the_proved_bound_holds_in_executions(n, monkeypatch):
    rng = np.random.default_rng(n)
    strided = [k for k, text in enumerate(_BETWEEN) if "strides" in text]
    others = [k for k in range(len(_BETWEEN)) if k not in strided]
    second = _BETWEEN[others[int(rng.integers(len(others)))]]
    a, b = _random_network(rng, [_BETWEEN[n], second])
    facts = []
    real = C._Prover.fact

    def fact(self, i, j):
        facts.append(real(self, i, j))
        return facts[-1]

    monkeypatch.setattr(C._Prover, "fact", fact)
    C.certify(a, b, input_ranges={"x": (-0.5, 1.0)}, atol=1e6)
    assert facts[0] is not None and facts[0].box is not None
    lo, hi = facts[0].box
    run = [ReferenceEvaluator(m) for m in (a, b)]
    greatest = 0.0
    for k in range(12):
        x = rng.uniform(-0.5, 1.0, (2, 3, 6, 6))
        if k % 2:
            x = np.where(x > 0.25, 1.0, -0.5)
        y, z = (r.run(None, {"x": x.astype(np.float32)})[0] for r in run)
        assert y.min() >= lo - 1e-4 and y.max() <= hi + 1e-4
        greatest = max(greatest, float(np.abs(y.astype(np.float64) - z).max()))
    assert 0 < greatest <= facts[0].difference + 1e-5
    # Not a bound that says nothing.
    assert facts[0].difference < 1


def test_operators_that_differ_have_no_bound():
    def bound(first, second, **consts):
        k = dict(W=np.ones((1, 1, 1, 1), np.float32), **consts)
        k["V"] = k["W"] + np.float32(2**-10)
        a, b = (f"c = Conv(x, {w}) {t}" for w, t in (("W", first), ("V", second)))
        return _layers(a, b, k, ranges=_BOX, atol=1.0, shape="[1,1,4,4]")

    assert bound("y = Relu(c)", "y = Relu(c)") == C.PROVED_BOUND
    hard = "y = Clip(c, lo, {})".format
    limits = dict(lo=np.float32(-1), hi=np.float32(1), more=np.float32(2))
    assert bound(hard("hi"), hard("hi"), **limits) == C.PROVED_BOUND
    assert bound(hard("hi"), hard("more"), **limits) != C.PROVED_BOUND
    pool = "y = MaxPool<kernel_shape=[{0},{0}], strides=[2,2]>(c)".format
    assert bound(pool(2), pool(2)) == C.PROVED_BOUND
    assert bound(pool(2), pool(1)) != C.PROVED_BOUND
    move = "y = Transpose<perm=[0,1,{}]>(c)".format
    assert bound(move("3,2"), move("3,2")) == C.PROVED_BOUND
    assert bound(move("3,2"), move("2,3")) != C.PROVED_BOUND
    # Nothing is known of how much an operator without a rule makes of a difference.
    assert bound("y = Exp(c)", "y = Exp(c)") != C.PROVED_BOUND


def test_a_batch_of_any_size():
    rng = np.random.default_rng(6)
    c = dict(W=_f32(rng, 3, 4), s=_f32(rng, 4), V=_f32(rng, 4, 3))
    c["Ws"] = c["W"] * c["s"]
    before = "m = MatMul(x, W) n = Mul(m, s) r = Relu(n) y = MatMul(r, V)"
    after = "n = MatMul(x, Ws) r = Relu(n) y = MatMul(r, V)"
    assert _layers(before, after, c, ranges=_BOX, shape="[N,3]") == C.PROVED_BOUND


# -- constants that differ by rounding alone --------------------------------


def _deep(rng, blocks, k=6):
    """Conv+BN+Relu blocks with a skip connection now and then."""
    body, consts, x, channels = [], {}, "x", 3
    for i in range(blocks):
        body.append(f"c{i} = Conv<pads=[1,1,1,1]>({x}, W{i}, B{i})")
        body.append(f"n{i} = BatchNormalization(c{i}, s{i}, o{i}, m{i}, v{i})")
        body.append(f"r{i} = Relu(n{i})")
        x = f"r{i}"
        if i % 3 == 2:
            body.append(f"a{i} = Add(r{i}, r{i - 1})")
            x = f"a{i}"
        consts.update(
            {
                f"W{i}": _f32(rng, k, channels, 3, 3),
                f"B{i}": _f32(rng, k),
                f"s{i}": rng.uniform(0.5, 1.5, k).astype(np.float32),
                f"o{i}": _f32(rng, k),
                f"m{i}": _f32(rng, k),
                f"v{i}": rng.uniform(0.5, 2, k).astype(np.float32),
            }
        )
        channels = k
    body.append(f"y = Softmax<axis=1>({x})")
    lines = " ".join(body)
    return _model(f"m (float[1,3,8,8] x) => (float[1,{k},8,8] y) {{ {lines} }}", consts)


def _change(model, name, edit):
    out = onnx.ModelProto()
    out.CopyFrom(model)
    tensor = next(t for t in out.graph.initializer if t.name == name)
    value = numpy_helper.to_array(tensor).copy()
    edit(value)
    tensor.CopyFrom(numpy_helper.from_array(value, name))
    return out


_FAST = dict(max_work=10)  # keep Z3 out of it


@pytest.mark.parametrize("blocks", [1, 3, 20])
@pytest.mark.parametrize("ranges", [None, _BOX])
def test_folds_are_rounded_at_any_depth(blocks, ranges):
    model = _deep(np.random.default_rng(blocks), blocks)
    simplified, _ = onnxsim.simplify(model, certify=False)
    assert "BatchNormalization" not in {n.op_type for n in simplified.graph.node}
    report = C.certify(model, simplified, input_ranges=ranges, **_FAST)
    if ranges and blocks == 1:
        assert report.outputs == {"y": C.PROVED_BOUND} and not report.rounding
        return
    assert report.outputs == {"y": C.ROUNDED}
    assert not report.ok  # it does not bound the difference of the outputs
    assert 0 < report.rounding["y"] <= 5 * 2.0**-24


def test_a_constant_that_is_off_by_more_is_not_rounded():
    model = _deep(np.random.default_rng(0), 6)
    simplified, _ = onnxsim.simplify(model, certify=False)
    names = [t.name for t in simplified.graph.initializer]
    assert len(names) >= 12
    for name in names:

        def off(value):
            if value.ndim == 4:
                value.reshape(-1)[-1] *= np.float32(1 + 3e-6)
            else:  # a bias: a sum, off relative to its terms
                value[-1] += np.float32(1e-4)

        report = C.certify(model, _change(simplified, name, off), **_FAST)
        assert report.outputs == {"y": C.SKIPPED} and not report.rounding, name


def test_a_weight_that_was_zero_must_stay_zero():
    def model(w):
        text = "m (float[1,2] x) => (float[1,1] y) { a = MatMul(x, W) y = Relu(a) }"
        return _model(text, {"W": np.array([[1.0], [w]], np.float32)})

    assert not C.certify(model(0.0), model(1e-30), **_FAST).rounding


def test_other_operators_are_not_rounding():
    model = _deep(np.random.default_rng(1), 4)
    simplified, _ = onnxsim.simplify(model, certify=False)
    assert C.certify(model, simplified, **_FAST).rounding
    relu = next(n for n in simplified.graph.node if n.op_type == "Relu")
    relu.op_type = "Abs"
    assert not C.certify(model, simplified, **_FAST).rounding


def test_rounding_that_exceeds_the_tolerance_stays_refuted():
    rng = np.random.default_rng(2)
    model = _conv_bn_model(rng, 4, 4, pads=(0, 0, 0, 0))
    simplified, _ = onnxsim.simplify(model, certify=False)
    report = C.certify(model, simplified, input_ranges={"x": (-1e6, 1e6)}, rtol=0.0)
    assert set(report.outputs.values()) == {C.REFUTED}
    assert set(report.rounding) == set(report.outputs)


def test_rounding_keeps_to_the_time_limit():
    model = _deep(np.random.default_rng(3), 12, k=32)
    simplified, _ = onnxsim.simplify(model, certify=False)
    start = time.monotonic()
    report = C.certify(model, simplified, total_timeout_ms=0, **_FAST)
    assert time.monotonic() - start < 5
    assert report.outputs == {"y": C.SKIPPED} and not report.rounding


# -- operators that make a small difference greater --------------------------


def _off_by(tail, delta, consts=None, output="float[1,4]"):
    """Two biases, and one that should be their sum but is off by ``delta``; then ``tail``."""
    rng = np.random.default_rng(0)
    b, d = _f32(rng, 4), _f32(rng, 4)
    consts = dict(W=_f32(rng, 3, 4), **(consts or {}))
    head = f"m (float[1,3] x) => ({output} y) {{ c = MatMul(x, W)"
    two = _model(
        f"{head} e = Add(c, B) d = Add(e, D) {tail} }}", dict(consts, B=b, D=d)
    )
    one = _model(
        f"{head} d = Add(c, B) {tail} }}", dict(consts, B=b + d + np.float32(delta))
    )
    return two, one


_GROWING = {
    "MatMul": "r = Relu(d) y = MatMul(r, V)",
    "Mul": "y = Mul(d, S)",
    "Div": "o = Constant<value_float=1.0>() y = Div(o, d)",
    "Exp": "y = Exp(d)",
    "Pow": "p = Constant<value_float=3.0>() y = Pow(d, p)",
    "Floor": "y = Floor(d)",
    "Add": "y = Add(d, d)",
    "ReduceSum": "y = ReduceSum<keepdims=1>(d)",
    "Mean": "y = GlobalAveragePool(d)",
}


@pytest.mark.parametrize("name", _GROWING)
def test_close_inputs_do_not_prove_close_outputs(name, monkeypatch):
    # The two models are 8e-6 apart before the operator, which is within the tolerance of 1e-5.
    consts = {"V": np.eye(4, dtype=np.float32) * 1e4, "S": np.float32([1e4])}
    a, b = _off_by(_GROWING[name], 8e-6, consts)
    for bounds in (True, False):
        if not bounds:  # leave the tolerance to Z3
            monkeypatch.setattr(C._Prover, "fact", lambda self, a, b: None)
        report = C.certify(a, b, input_ranges=_BOX, timeout_ms=5000)
        assert C.PROVED_CONGRUENCE not in report.outputs.values(), str(report)
        if name in ("MatMul", "Mul", "Div", "Floor"):
            assert not report.ok, str(report)


@pytest.mark.parametrize(
    "tail, status",
    [
        ("y = Relu(d)", C.PROVED_CONGRUENCE),
        ("y = Clip(d, L, H)", C.PROVED_CONGRUENCE),
        ("t = Transpose(d) y = Transpose(t)", C.PROVED_CONGRUENCE),
        ("y = Max(d, c)", C.PROVED_CONGRUENCE),
        ("t = Relu(d) y = Concat<axis=0>(t, c)", C.PROVED_CONGRUENCE),
        ("q = Greater(c, d) y = Where(q, d, c)", C.SKIPPED),  # q can differ
        ("q = Greater(c, L) y = Where(q, d, c)", C.PROVED_CONGRUENCE),
        ("i = ArgMax(d) y = Cast<to=1>(i)", C.SKIPPED),
    ],
)
def test_operators_that_keep_inputs_close(tail, status, monkeypatch):
    monkeypatch.setattr(C._Prover, "fact", lambda self, a, b: None)
    consts = {"L": np.float32(-0.5), "H": np.float32(0.5)}
    a, b = _off_by(tail, 8e-6, consts)
    assert C.certify(a, b, input_ranges=_BOX).outputs == {"y": status}
    # A relative tolerance above 1 is not kept: 0 and -1 are then close to each other.
    report = C.certify(a, b, input_ranges=_BOX, rtol=1.5)
    assert C.PROVED_CONGRUENCE not in report.outputs.values()


def test_equal_inputs_prove_any_operator():
    a, b = _off_by("p = Exp(d) y = Div(p, d)", 0.0)
    c = _f32(np.random.default_rng(1), 4)
    # B + D without rounding, so that the inputs of Exp and Div are equal
    for model, value in ((a, {"B": c, "D": c}), (b, {"B": c + c})):
        for tensor in model.graph.initializer:
            if tensor.name in value:
                tensor.CopyFrom(
                    numpy_helper.from_array(value[tensor.name], tensor.name)
                )
    report = C.certify(a, b)  # no range: there is no tolerance that would be enough
    assert report.outputs == {"y": C.PROVED_BOUND}
    assert "at most 0" in report.windows[0].detail


@pytest.mark.parametrize("name", sorted(C._GENTLE))
def test_functions_that_never_make_a_difference_greater(name):
    lo, hi = C._GENTLE[name]
    a, b = _off_by(f"y = {name}(d)", 8e-6)
    assert C.certify(a, b, input_ranges=_BOX).outputs == {"y": C.PROVED_BOUND}
    # What is assumed of the function, on numbers near and far.
    model = _model(f"m (double[N,4] x) => (double[N,4] y) {{ y = {name}(x) }}")
    run = ReferenceEvaluator(model)
    rng = np.random.default_rng(5)
    x = rng.standard_normal((20000, 4)) * rng.choice([0.1, 1, 10], (20000, 1))
    step = rng.uniform(-1, 1, x.shape) * rng.choice([1e-3, 1, 5], (20000, 1))
    y, z = (run.run(None, {"x": v})[0] for v in (x, x + step))
    assert np.all((lo <= y) & (y <= hi))
    assert np.all(np.abs(y - z).max(1) <= np.abs(step).max(1) + 1e-12)
