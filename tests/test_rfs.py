"""Rotated Fourier Surrogate (arXiv:2612.00568) in :mod:`onnxsim.qat`.

Three things are pinned here:

* the closed form itself (:mod:`onnxsim.rfs`'s numpy reference, and the
  ``Cos``-free ONNX emitter checked against it),
* that ``rfs_amplitude=0`` really is the straight-through estimator the step
  graph always had, byte for byte, and
* that a nonzero amplitude lands in the gradients exactly where the paper puts
  it. That is per element on a weight, inside the LSQ scale gradient, and
  batch-normalized on an activation quantizer. Each is checked against numpy
  rather than against the graph itself.
"""

import math

import numpy as np
import onnx
import pytest
from onnx import parser

import onnxsim
from onnxsim import qat, qat_graph, rfs

ort = pytest.importorskip("onnxruntime")

from test_qat import (  # noqa: E402  (after importorskip, like the module it borrows from)
    D,
    _correlated_calibration,
    _f32,
    _inferred,
    _outlier_calibrated,
    _quantize_chain_int4,
    _relu_block_error,
    _relu_block_model,
    _static_tensors_for,
    _weights_of,
)

A = rfs.DEFAULT_AMPLITUDE


def _round_half_away(x):
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


# ---------------------------------------------------------------------------
# The closed form


def test_amplitude_matches_the_papers_condition_numbers():
    """Section 3.2: kappa = 10 is A of about 0.184 (the default), and
    kappa <= 100 is A <= 0.2206."""
    assert rfs.amplitude_for_condition_number(1.0) == 0.0
    assert A == pytest.approx(0.184, abs=5e-4)
    assert rfs.amplitude_for_condition_number(100.0) == pytest.approx(0.2206, abs=5e-4)
    assert rfs.MAX_AMPLITUDE == pytest.approx(1.0 / (math.sqrt(2.0) * math.pi))


@pytest.mark.parametrize("kappa", [2.0, 10.0, 100.0])
def test_the_surrogates_extremes_have_the_requested_condition_number(kappa):
    """``g`` is smallest on a grid point and 1 halfway between two."""
    amplitude = rfs.amplitude_for_condition_number(kappa)
    x = np.linspace(-3.0, 3.0, 6001)
    g = rfs.rfs_gradient(x, _round_half_away(x), amplitude)
    assert g.max() / g.min() == pytest.approx(kappa, rel=1e-6)
    assert rfs.rfs_gradient(np.array([2.5 - 1e-9]), np.array([2.0]), amplitude)[0] == (
        pytest.approx(1.0, abs=1e-6)
    )


def test_zero_amplitude_is_the_straight_through_estimator():
    x = np.random.default_rng(0).uniform(-5, 5, 100)
    np.testing.assert_array_equal(rfs.rfs_gradient(x, np.round(x), 0.0), np.ones(100))


def test_the_normalized_variant_has_unit_mean():
    """Equation 10's normalized scalars average to exactly 1."""
    x = np.random.default_rng(1).standard_normal(500) * 3
    g = rfs.normalized_rfs_gradient(x, np.round(x), A)
    assert g.mean() == pytest.approx(1.0)
    assert g.std() > 0.1  # and the per-element heterogeneity is kept


@pytest.mark.parametrize("bad", [-0.01, rfs.MAX_AMPLITUDE, 0.287, float("nan")])
def test_an_amplitude_outside_the_well_conditioned_region_is_refused(bad):
    with pytest.raises(ValueError, match="rfs_amplitude"):
        rfs.check_amplitude(bad)


@pytest.mark.parametrize("normalized", [False, True])
def test_the_emitted_surrogate_matches_the_reference(normalized):
    """The ONNX version uses no ``Cos`` (``cos(pi (x + x_q)) = cos(pi (x -
    x_q))`` and a short polynomial); it must agree with the real cosine. The
    last few elements are saturated (``x_q`` is a clipping bound far from
    ``x``), where the emitter must still produce a finite value."""
    rng = np.random.default_rng(2)
    x = (rng.standard_normal(256) * 4).astype(np.float32)
    x_q = _round_half_away(x).astype(np.float32)
    x[-4:] = [40.0, -40.0, 1e6, -1e6]
    x_q[-4:] = [7.0, -7.0, 7.0, -7.0]

    b = qat_graph.GraphBuilder("t_")
    emit = rfs.emit_normalized_rfs_gradient if normalized else rfs.emit_rfs_gradient
    out = emit(b, "x", "xq", A)
    graph = onnx.helper.make_graph(
        b.nodes,
        "g",
        [
            onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [256]),
            onnx.helper.make_tensor_value_info("xq", onnx.TensorProto.FLOAT, [256]),
        ],
        [onnx.helper.make_tensor_value_info(out, onnx.TensorProto.FLOAT, [256])],
        b.initializer,
    )
    model = onnx.helper.make_model(
        graph, opset_imports=[onnx.helper.make_opsetid("", 21)], ir_version=10
    )
    assert {n.op_type for n in model.graph.node} <= set(qat_graph.EP_FRIENDLY_OPS)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (got,) = session.run(None, {"x": x, "xq": x_q})

    assert np.isfinite(got).all()
    # Only the unsaturated elements have a reference value: the reference
    # evaluates cos(pi * (x + x_q)) directly, which for a saturated element is
    # not the residual-clipped quantity the emitter computes (and is never
    # used, since the caller masks it).
    head = slice(None, -4)
    expected = rfs.rfs_gradient(x[head], x_q[head], A)
    if normalized:
        # The emitter's mean includes the saturated elements (whose clipped
        # residual is +-1/2, so g = 1); match that.
        expected = expected / np.concatenate([expected, np.ones(4)]).mean()
    np.testing.assert_allclose(got[head], expected, rtol=2e-6, atol=2e-7)


# ---------------------------------------------------------------------------
# In the QAT step graph


def _spy(monkeypatch):
    """Record every Adam gradient tensor, every emitted surrogate (with its
    ``x``/``x_q`` inputs), and the run_step_graph call."""
    seen = {"grads": {}, "surrogates": []}
    real_adam = qat_graph.adam_update
    real_run = qat_graph.run_step_graph
    real_emit = rfs.emit_rfs_gradient

    def spy_adam(b, param, grad, *args, **kwargs):
        seen["grads"][param] = grad
        return real_adam(b, param, grad, *args, **kwargs)

    def spy_run(step, **kwargs):
        seen["run"] = dict(kwargs, step=step)
        return real_run(step, **kwargs)

    def spy_emit(b, x, x_q, amplitude):
        out = real_emit(b, x, x_q, amplitude)
        seen["surrogates"].append((x, x_q, out))
        return out

    monkeypatch.setattr(qat.qat_graph, "adam_update", spy_adam)
    monkeypatch.setattr(qat.qat_graph, "run_step_graph", spy_run)
    monkeypatch.setattr(rfs, "emit_rfs_gradient", spy_emit)
    return seen


def _evaluate(seen, names):
    """Evaluate ``names`` inside the captured step graph at its first step."""
    run = seen["run"]
    probe = onnx.ModelProto()
    probe.CopyFrom(run["step"].model)
    for name in names:
        probe.graph.output.append(onnx.ValueInfoProto(name=name))
    feeds = {k: np.asarray(v, np.float32) for k, v in run["constants"].items()}
    feeds.update({k: np.asarray(v, np.float32) for k, v in run["state"].items()})
    feeds.update({k: np.asarray(v, np.float32) for k, v in run["scalars"](0).items()})
    session = ort.InferenceSession(
        probe.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    return dict(zip(names, session.run(list(names), feeds)))


def _single_matmul_int4(seed=0):
    rng = np.random.default_rng(seed)
    w = (rng.standard_normal((D, D)) * 0.3).astype(np.float32)
    model = parser.parse_model(
        f"""
        <ir_version: 10, opset_import: ["": 21]>
        g (float[batch,{D}] X) => (float[batch,{D}] Y)
        {{
          Y = MatMul(X, W)
        }}
        """
    )
    model.graph.initializer.append(_f32(w, "W"))
    return model, _quantize_chain_int4(model, {"W"})


def test_zero_amplitude_is_byte_identical_to_the_default():
    """``rfs_amplitude=0`` must not add a node: same trained model, byte for
    byte, as not passing it at all, with and without the scale and activation
    flags that the surrogate would otherwise reach."""
    model = _relu_block_model(seed=0)
    x = _correlated_calibration(rank=2, num_samples=16)
    quant = _quantize_chain_int4(model, {"W1", "W2"})
    kwargs = dict(calibration_data=[{"X": x}], num_iterations=20, learn_scales=True)
    default = onnxsim.apply_qat(model, quant, "X", "Yout", **kwargs)
    explicit = onnxsim.apply_qat(model, quant, "X", "Yout", rfs_amplitude=0.0, **kwargs)
    assert default.SerializeToString() == explicit.SerializeToString()


def test_the_weight_and_scale_gradients_carry_the_surrogate(monkeypatch):
    """At step 0 the fake-quantized weight is the same under STE and RFS, so
    ``dL/dw_hat`` is too. RFS's weight gradient must be STE's times the
    per-element surrogate, and its LSQ scale gradient must be
    ``sum(dL/dw_hat * (code - active * g * w/s))`` over each block."""
    model, quant = _single_matmul_int4()
    data = [{"X": _correlated_calibration(rank=4, num_samples=16)}]
    kwargs = dict(calibration_data=data, num_iterations=1, learn_scales=True)

    ste = _spy(monkeypatch)
    onnxsim.apply_qat(model, quant, "X", "Y", **kwargs)
    (w_param,) = [p for p in ste["grads"] if p.startswith("qat__w")]
    (s_param,) = [p for p in ste["grads"] if p.startswith("qat__s")]
    ste_vals = _evaluate(ste, [ste["grads"][w_param], ste["grads"][s_param]])
    ste_w_grad = ste_vals[ste["grads"][w_param]]
    ste_s_grad = ste_vals[ste["grads"][s_param]]

    monkeypatch.undo()
    seen = _spy(monkeypatch)
    onnxsim.apply_qat(model, quant, "X", "Y", rfs_amplitude=A, **kwargs)
    assert len(seen["surrogates"]) == 1
    ratio, code, surrogate = seen["surrogates"][0]
    vals = _evaluate(
        seen, [seen["grads"][w_param], seen["grads"][s_param], ratio, code, surrogate]
    )
    r, q = vals[ratio].astype(np.float64), vals[code].astype(np.float64)
    active = ((r > -7.0) & (r < 7.0)).astype(np.float64)
    g = rfs.rfs_gradient(r, q, A)
    np.testing.assert_allclose(vals[surrogate][active > 0], g[active > 0], rtol=1e-5)

    np.testing.assert_allclose(
        vals[seen["grads"][w_param]], ste_w_grad * g * active, rtol=1e-4, atol=1e-9
    )
    # Not vacuous: the surrogate really does reweight the elements.
    assert not np.allclose(vals[seen["grads"][w_param]], ste_w_grad, rtol=1e-2)

    # The LSQ scale gradient. Recover dL/dw_hat from STE's weight gradient
    # (on active elements, where it is dL/dw_hat itself). A saturated element
    # contributes dL/dw_hat * code under both estimators, so STE's own scale
    # gradient carries those terms already.
    dl_dwhat = ste_w_grad.astype(np.float64)
    delta = (dl_dwhat * active * r * (1.0 - g)).reshape(ste_s_grad.shape[0], -1, D)
    # quantize_weight_only_int4 blocks along the weight's first (K) axis.
    expected_s_grad = ste_s_grad + delta.sum(axis=1)
    np.testing.assert_allclose(
        vals[seen["grads"][s_param]], expected_s_grad, rtol=2e-3, atol=1e-7
    )


def test_the_activation_scale_gradient_is_equation_9_normalized(monkeypatch):
    """``test_qat.test_the_activation_gradients_are_adaquants`` with the
    rounding's derivative replaced by Equation 10's normalized surrogate:
    ``d(xdq)/ds = (xq - zp) - active * g_act * x/s``. The zero-point's
    gradient does not pass through the round and is unchanged."""
    rng = np.random.default_rng(0)
    w = (rng.standard_normal((D, D)) * 0.3).astype(np.float32)
    model = _inferred(
        f"""
        g (float[8,{D}] X) => (float[8,{D}] Y)
        {{
          Y = MatMul(X, W)
        }}
        """,
        [_f32(w, "W")],
    )
    x = _correlated_calibration(rank=3, num_samples=8)
    quant = _outlier_calibrated(model, x)

    seen = _spy(monkeypatch)
    onnxsim.apply_qat(
        model,
        quant,
        "X",
        "Y",
        calibration_data=[{"X": x}],
        num_iterations=1,
        learn_activation_scales=True,
        rfs_amplitude=A,
    )
    got = _evaluate(seen, [seen["grads"]["qat__as0"], seen["grads"]["qat__az0"]])
    grad_log_s = got[seen["grads"]["qat__as0"]]
    grad_zp = got[seen["grads"]["qat__az0"]]

    _, ws_name, xs_name, xzp_name = _static_tensors_for(quant, "Y")
    stored = _weights_of(quant)
    scale_full = np.repeat(stored[ws_name].astype(np.float64).reshape(1, -1), D, axis=0)
    w64 = w.astype(np.float64)
    r_w = w64 / scale_full
    w_hat = np.clip(_round_half_away(r_w), -127.0, 127.0) * scale_full
    s = float(stored[xs_name])
    zp = float(stored[xzp_name])
    xf = x.astype(np.float64)
    ratio = xf / s
    code = _round_half_away(ratio)
    g_act = rfs.normalized_rfs_gradient(ratio, code, A)
    raw = code + zp
    active = ((raw > 0.0) & (raw < 255.0)).astype(np.float64)
    centred = np.clip(raw, 0.0, 255.0) - zp
    xdq = centred * s
    teacher = xf @ w64
    dl_dy = 2.0 * (xdq @ w_hat - teacher) / teacher.size
    dl_dxdq = dl_dy @ w_hat.T
    expected_log_s = float(np.sum(dl_dxdq * (centred - active * g_act * ratio)) * s)
    expected_zp = float(np.sum(dl_dxdq * (s * (active - 1.0))))
    ste_log_s = float(np.sum(dl_dxdq * (centred - active * ratio)) * s)

    assert grad_log_s == pytest.approx(expected_log_s, rel=2e-3)
    assert grad_zp == pytest.approx(expected_zp, rel=2e-3)
    assert abs(expected_log_s - ste_log_s) > 1e-3 * abs(ste_log_s)


def test_the_rfs_step_graph_stays_inside_the_allowlist(monkeypatch):
    """Weights, LSQ scales and activation quantizers all on: the surrogate
    must not bring in an op the accelerator EPs lack (``Cos`` above all)."""
    model = _relu_block_model(seed=0)
    quant = _outlier_calibrated(
        _inferred(
            f"""
            g (float[batch,{D}] X) => (float[batch,{D}] Yout)
            {{
              Y1 = MatMul(X, W1)
              A1 = Relu(Y1)
              Y2 = MatMul(A1, W2)
              Yout = Add(Y2, X)
            }}
            """,
            list(model.graph.initializer),
        ),
        _correlated_calibration(rank=2, num_samples=8),
    )
    seen = _spy(monkeypatch)
    onnxsim.apply_qat(
        model,
        quant,
        "X",
        "Yout",
        calibration_data=[{"X": _correlated_calibration(rank=2, num_samples=8)}],
        num_iterations=1,
        learn_scales=True,
        learn_activation_scales=True,
        rfs_amplitude=A,
    )
    block_ops = {n.op_type for n in model.graph.node}
    emitted = {n.op_type for n in seen["run"]["step"].model.graph.node} - block_ops
    assert emitted <= set(qat_graph.EP_FRIENDLY_OPS), sorted(
        emitted - set(qat_graph.EP_FRIENDLY_OPS)
    )


def test_rfs_trains_a_block_below_round_to_nearest():
    """End to end on ``test_qat``'s reference scenario: the block error at
    round-to-nearest is 16.0, and training with the surrogate must bring it
    well down, as STE does (to about 6.5)."""
    model = _relu_block_model(seed=0)
    x = _correlated_calibration(rank=2)
    quant = _quantize_chain_int4(model, {"W1", "W2"})
    weights = _weights_of(model)
    tuned = onnxsim.apply_qat(
        model, quant, "X", "Yout", calibration_data=[{"X": x}], rfs_amplitude=A
    )
    before = _relu_block_error(quant, x, weights["W1"], weights["W2"])
    after = _relu_block_error(tuned, x, weights["W1"], weights["W2"])
    assert before == pytest.approx(16.0, abs=0.05)
    assert after < 0.5 * before


def test_the_whole_model_walk_forwards_the_amplitude(monkeypatch):
    model = _relu_block_model(seed=0)
    quant = _quantize_chain_int4(model, {"W1", "W2"})
    seen = _spy(monkeypatch)
    _, results = onnxsim.apply_qat_all_blocks(
        model,
        quant,
        calibration_data=[{"X": _correlated_calibration(rank=2, num_samples=8)}],
        num_iterations=2,
        rfs_amplitude=A,
    )
    assert any(r.trained for r in results)
    assert seen["surrogates"]


def test_rfs_without_a_quantizer_is_refused():
    model = _relu_block_model(seed=0)
    data = [{"X": _correlated_calibration(rank=2, num_samples=8)}]
    with pytest.raises(
        ValueError, match="rfs_amplitude cannot be used with fake_quant=False"
    ):
        onnxsim.apply_qat(
            model,
            model,
            "X",
            "Yout",
            calibration_data=data,
            fake_quant=False,
            rfs_amplitude=A,
        )
    quant = _quantize_chain_int4(model, {"W1", "W2"})
    with pytest.raises(ValueError, match="rfs_amplitude must be in"):
        onnxsim.apply_qat(
            model, quant, "X", "Yout", calibration_data=data, rfs_amplitude=0.3
        )
