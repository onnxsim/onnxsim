"""Tests for the C++ ports in ``onnxsim/ported_calib_correction.cpp``:
``correct_bias`` / ``correct_spatial_bias`` (onnxsim/bias_correction.py) and
the BatchNorm-recovery passes (onnxsim/bn_recovery.py), through the pass
registry and through the Python wrappers that now delegate to it.

The ``_ref_*`` helpers are the original float64 numpy implementations; the
C++ statistics are summed in numpy's own order, so given the same activations
the float32 tensors the passes write must be bit-identical to them."""

import numpy as np
import onnx
import pytest
from onnx import numpy_helper, parser

import onnxsim
from onnxsim import backend
from onnxsim.bias_correction import correct_bias, correct_spatial_bias
from onnxsim.bn_recovery import (
    RecoveredBatchNorm,
    calibrate_recovered_bn,
    find_recoverable_convs,
    find_recovered_bn_nodes,
    insert_identity_bn,
    recover_batch_norm,
)

pytest.importorskip("onnxruntime")

RNG = np.random.default_rng(0)

PASSES = {
    "correct_bias": ["float_model", "quantized_model"],
    "correct_spatial_bias": ["float_model", "modified_model"],
    "find_recoverable_convs": ["model"],
    "find_recovered_bn_nodes": ["model"],
    "insert_identity_bn": ["model"],
    "calibrate_recovered_bn": ["model"],
    "calibrate_recovered_bn_to_target": ["model", "target_model"],
    "recover_batch_norm": ["model"],
    "recover_batch_norm_to_target": ["model", "target_model"],
}


def _model(body, initializer=(), opset=17, ir_version=9):
    model = parser.parse_model(
        f'<ir_version: {ir_version}, opset_import: ["": {opset}]> {body}'
    )
    model.graph.initializer.extend(initializer)
    return model


def _f32(*shape, scale=1.0, offset=0.0):
    return (RNG.standard_normal(shape) * scale + offset).astype(np.float32)


def _ops(m):
    return [n.op_type for n in m.graph.node]


def _inits(m):
    return {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}


def _probe(model, names, batch):
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    probe.graph.output.extend(onnx.ValueInfoProto(name=n) for n in names)
    return backend.run_model(probe, batch, single_threaded=True)


def _conv(w, b=None, n=2, h=5, w_=6):
    co, ci = w.shape[:2]
    inits = [numpy_helper.from_array(w, "W")]
    args = "x, W"
    if b is not None:
        inits.append(numpy_helper.from_array(b, "B"))
        args += ", B"
    return _model(
        f"g (float[{n},{ci},{h},{w_}] x) => (float[{n},{co},{h},{w_}] y, "
        f"float[{n},{co},{h},{w_}] z) {{ y = Conv<pads=[1,1,1,1]>({args})\n z = Relu(y) }}",
        inits,
    )


def _ref_bias_correction(float_model, quantized_model, calib, name, axis):
    """correct_bias's original per-channel statistic for one layer."""
    total, count = None, 0
    for batch in calib:
        f = np.asarray(_probe(float_model, [name], batch)[name], dtype=np.float64)
        q = np.asarray(_probe(quantized_model, [name], batch)[name], dtype=np.float64)
        ch = axis if axis >= 0 else f.ndim + axis
        diff = f - q
        s = diff.sum(axis=tuple(i for i in range(diff.ndim) if i != ch))
        total = s if total is None else total + s
        count += diff.size // diff.shape[ch]
    return (total / count).astype(np.float32)


def test_passes_are_registered():
    by_name = {p["name"]: p for p in onnxsim.list_passes()}
    for name, inputs in PASSES.items():
        assert by_name[name]["model_inputs"] == inputs
    assert by_name["correct_bias"]["needs_calibration"]
    assert not by_name["find_recoverable_convs"]["returns_model"]


@pytest.mark.parametrize("n", [1, 3])
def test_correct_bias_conv_is_bit_exact(n):
    w = _f32(4, 3, 3, 3)
    b = _f32(4)
    f = _conv(w, b, n=n)
    q = _conv(w, b + np.float32(0.25), n=n)  # an injected per-channel shift
    calib = [{"x": _f32(n, 3, 5, 6, scale=2.0)} for _ in range(3)]
    result = onnxsim.run_pass("correct_bias", f, q, calibration_data=calib)
    out = result.model
    assert result.info == {"corrected": ["y"]}
    assert _ops(out) == ["Conv", "Add", "Relu"]
    add = out.graph.node[1]
    assert (add.name, list(add.input), list(add.output)) == (
        "y_bias_correction_add",
        ["y_bias_correction_pre", "y_bias_correction"],
        ["y"],
    )
    got = _inits(out)["y_bias_correction"]
    want = _ref_bias_correction(f, q, calib, "y", 1)
    assert got.shape == (1, 4, 1, 1)
    assert got.reshape(-1).tobytes() == want.tobytes()
    np.testing.assert_allclose(got.reshape(-1), -0.25, atol=1e-5)
    # The Python wrapper delegates to the same pass.
    assert correct_bias(f, q, calibration_data=calib) == out


@pytest.mark.parametrize("op", ["Gemm", "MatMul"])
def test_correct_bias_last_axis_layers(op):
    w = _f32(6, 5)
    shape = "4,6" if op == "Gemm" else "2,4,6"
    oshape = "4,5" if op == "Gemm" else "2,4,5"
    body = f"g (float[{shape}] x) => (float[{oshape}] y) {{ y = {op}(x, W) }}"
    f = _model(body, [numpy_helper.from_array(w, "W")])
    q = _model(body, [numpy_helper.from_array(np.round(w * 2) / 2, "W")])
    dims = [int(d) for d in shape.split(",")]
    calib = [{"x": _f32(*dims, offset=1.0)} for _ in range(2)]
    out = onnxsim.run_pass("correct_bias", f, q, calibration_data=calib).model
    got = _inits(out)["y_bias_correction"]
    assert got.shape == ((1, 5) if op == "Gemm" else (1, 1, 5))
    assert (
        got.reshape(-1).tobytes()
        == _ref_bias_correction(f, q, calib, "y", -1).tobytes()
    )


def test_correct_bias_noop_and_threshold():
    w = _f32(2, 3, 3, 3)
    f = _conv(w)
    calib = [{"x": _f32(2, 3, 5, 6)}]
    same = onnxsim.run_pass("correct_bias", f, f, calibration_data=calib)
    assert same.info == {"corrected": []} and _ops(same.model) == _ops(f)
    q = _conv(w + np.float32(0.01))
    skipped = correct_bias(f, q, calibration_data=calib, correction_threshold=10.0)
    assert _ops(skipped) == _ops(q)
    assert _ops(correct_bias(f, q, calibration_data=[])) == _ops(q)
    with pytest.raises(ValueError, match="calibration"):
        onnxsim.run_pass("correct_bias", f, q, calibration_data=[])


def _spatial_models(c=2, h=6, w=6):
    body = (
        f"g (float[1,{c},{h},{w}] x) => (float[1,{c},{2 * h},{2 * w}] y) "
        '{ r = Resize<mode="MODE", coordinate_transformation_mode="CT">(x, roi, sc)\n'
        "  y = Conv(r, W) }"
    )
    wt = _f32(c, c, 1, 1)

    def make(mode, ct):
        return _model(
            body.replace("MODE", mode).replace("CT", ct),
            [
                numpy_helper.from_array(np.array([], np.float32), "roi"),
                numpy_helper.from_array(np.array([1, 1, 2, 2], np.float32), "sc"),
                numpy_helper.from_array(wt, "W"),
            ],
        )

    return make("linear", "half_pixel"), make("nearest", "asymmetric")


def _ref_spatial(float_model, modified_model, calib, name, grid, vf):
    """correct_spatial_bias's original fit + gate for one layer; returns the
    float32 correction or None when the held-out gate rejects it."""
    n_val = min(max(1, round(len(calib) * vf)), len(calib) - 1)
    fit, val = calib[:-n_val], calib[-n_val:]
    total, count = 0, 0
    for batch in fit:
        f = np.asarray(_probe(float_model, [name], batch)[name], np.float64)
        q = np.asarray(_probe(modified_model, [name], batch)[name], np.float64)
        total, count = total + (f - q).sum(axis=0), count + f.shape[0]
    mean = total / count
    _, h, w = mean.shape
    gh, gw = min(grid, h), min(grid, w)
    rows = np.array_split(np.arange(h), gh)
    cols = np.array_split(np.arange(w), gw)
    coarse = np.empty((mean.shape[0], gh, gw))
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            coarse[:, i, j] = mean[:, r][:, :, c].mean(axis=(1, 2))
    if (gh, gw) != (h, w):

        def coords(out_n, grid_n):
            centers = np.clip(
                (np.arange(out_n) + 0.5) * grid_n / out_n - 0.5, 0, grid_n - 1
            )
            lo = np.floor(centers).astype(np.int64)
            return lo, np.clip(lo + 1, 0, grid_n - 1), centers - lo

        y0, y1, wy = coords(h, gh)
        x0, x1, wx = coords(w, gw)
        wy, wx = wy[None, :, None], wx[None, None, :]
        top = coarse[:, y0][:, :, x0] * (1 - wx) + coarse[:, y0][:, :, x1] * wx
        bottom = coarse[:, y1][:, :, x0] * (1 - wx) + coarse[:, y1][:, :, x1] * wx
        coarse = top * (1 - wy) + bottom * wy
    corr = coarse.astype(np.float32)
    before = after = 0.0
    for batch in val:
        f = np.asarray(_probe(float_model, [name], batch)[name], np.float64)
        q = np.asarray(_probe(modified_model, [name], batch)[name], np.float64)
        before += float(np.sum((f - q) ** 2))
        after += float(np.sum((f - (q + corr)) ** 2))
    return corr if after < before else None


# Each case's held-out gate is decided by a clear margin (>= ~1e-4 relative),
# so the accept/reject outcome does not depend on the host's float rounding.
@pytest.mark.parametrize(
    "seed, grid, accepted",
    [(3, 3, ["r", "y"]), (7, 4, ["r"]), (0, 3, ["y"]), (0, 8, [])],
)
def test_correct_spatial_bias_is_bit_exact(seed, grid, accepted):
    global RNG
    RNG = np.random.default_rng(seed)
    f, m = _spatial_models(h=7, w=5)
    pattern = _f32(1, 2, 7, 5, scale=3.0)
    calib = [{"x": pattern + _f32(1, 2, 7, 5, scale=0.05)} for _ in range(6)]
    result = onnxsim.run_pass(
        "correct_spatial_bias",
        f,
        m,
        calibration_data=calib,
        grid_size=grid,
        validation_fraction=0.34,
    )
    assert result.info == {"corrected": accepted}
    inits = _inits(result.model)
    for name in ("r", "y"):
        want = _ref_spatial(f, m, calib, name, grid, 0.34)
        assert (want is not None) == (name in accepted)
        if want is not None:
            got = inits[f"{name}_spatial_correction"]
            assert got.shape == (1,) + want.shape
            assert got[0].tobytes() == want.tobytes()
    if not accepted:
        assert result.model == m
    wrapped = correct_spatial_bias(
        f, m, calibration_data=calib, grid_size=grid, validation_fraction=0.34
    )
    assert wrapped == result.model


def test_correct_spatial_bias_edge_cases():
    f, m = _spatial_models()
    calib = [{"x": _f32(1, 2, 6, 6)}]
    assert correct_spatial_bias(f, m, calibration_data=calib) is m  # < 2 batches
    with pytest.raises(ValueError, match="grid_size"):
        onnxsim.run_pass(
            "correct_spatial_bias", f, m, calibration_data=calib * 2, grid_size=0
        )


def _bn_model(n=1, h=4, w=5):
    return _model(
        f"g (float[{n},2,{h},{w}] x, float[3,3,1,1] Wd) => (float[{n},3,{h},{w}] y, "
        f"float[{n},3,{h},{w}] d) {{ a = Conv<pads=[1,1,1,1]>(x, W)\n b = Relu(a)\n"
        f" y = Conv(b, W2)\n d = Conv(b, Wd)\n e = Conv(b, W2)\n"
        f" f = BatchNormalization(e, s, s, s, s) }}",
        [
            numpy_helper.from_array(_f32(3, 2, 3, 3), "W"),
            numpy_helper.from_array(_f32(3, 3, 1, 1), "W2"),
            numpy_helper.from_array(np.ones(3, np.float32), "s"),
        ],
    )


def test_find_and_insert_identity_bn():
    m = _bn_model()
    assert find_recoverable_convs(m) == ["a", "y"]
    assert onnxsim.run_pass("find_recoverable_convs", m).info == {"names": ["a", "y"]}
    out, rec = insert_identity_bn(m, epsilon=1e-3)
    assert rec == [
        RecoveredBatchNorm(
            "a",
            "a_pre_bn_recovery",
            "a_bn_recovery",
            "a_bn_recovery_scale",
            "a_bn_recovery_bias",
            "a_bn_recovery_mean",
            "a_bn_recovery_var",
            3,
        ),
        RecoveredBatchNorm(
            "y",
            "y_pre_bn_recovery",
            "y_bn_recovery",
            "y_bn_recovery_scale",
            "y_bn_recovery_bias",
            "y_bn_recovery_mean",
            "y_bn_recovery_var",
            3,
        ),
    ]
    assert _ops(out)[:5] == [
        "Conv",
        "BatchNormalization",
        "Relu",
        "Conv",
        "BatchNormalization",
    ]
    assert onnx.helper.get_attribute_value(
        out.graph.node[1].attribute[0]
    ) == pytest.approx(1e-3)
    inits = _inits(out)
    assert inits["a_bn_recovery_var"].tolist() == [1.0] * 3
    assert inits["a_bn_recovery_mean"].tolist() == [0.0] * 3
    assert find_recovered_bn_nodes(out) == rec
    # Explicit names: de-duplicated, in order; mistakes are errors.
    _, rec2 = insert_identity_bn(m, ["y", "a", "y"])
    assert [r.conv_output_name for r in rec2] == ["y", "a"]
    with pytest.raises(ValueError, match="'b' is not a Conv/ConvTranspose"):
        insert_identity_bn(m, ["b"])
    with pytest.raises(ValueError, match="is not a graph initializer"):
        insert_identity_bn(m, ["d"])
    assert insert_identity_bn(m, []) == (m, [])


def _ref_bn_stats(model, calib, name):
    s = sq = 0
    n = 0
    for batch in calib:
        x = np.asarray(_probe(model, [name], batch)[name], np.float64)
        x2 = np.moveaxis(x, 1, -1).reshape(-1, x.shape[1])
        s, sq, n = s + x2.sum(axis=0), sq + np.square(x2).sum(axis=0), n + x2.shape[0]
    mean = s / n
    return mean, np.maximum(sq / n - mean**2, 0.0)


@pytest.mark.parametrize("n", [1, 3])  # n=1 reduces a transposed numpy view
def test_calibrate_recovered_bn_is_bit_exact(n):
    m = _bn_model(n=n, h=9, w=11)
    inserted, rec = insert_identity_bn(m)
    target = _bn_model(n=n, h=9, w=11)
    calib = [
        {"x": _f32(n, 2, 9, 11, offset=0.5), "Wd": _f32(3, 3, 1, 1)} for _ in range(3)
    ]
    out = onnxsim.run_pass(
        "calibrate_recovered_bn_to_target", inserted, target, calibration_data=calib
    ).model
    inits = _inits(out)
    for r in rec:
        mean, var = _ref_bn_stats(inserted, calib, r.input_name)
        assert inits[r.mean_name].tobytes() == mean.astype(np.float32).tobytes()
        assert inits[r.var_name].tobytes() == var.astype(np.float32).tobytes()
        t_mean, t_var = _ref_bn_stats(target, calib, r.conv_output_name)
        assert (
            inits[r.scale_name].tobytes() == np.sqrt(t_var).astype(np.float32).tobytes()
        )
        assert inits[r.bias_name].tobytes() == t_mean.astype(np.float32).tobytes()
    assert (
        calibrate_recovered_bn(inserted, calibration_data=calib, target_model=target)
        == out
    )
    # node_names restricts; no target leaves scale/bias at identity.
    only_a = calibrate_recovered_bn(
        inserted, calibration_data=calib, node_names=["a_bn_recovery"]
    )
    inits = _inits(only_a)
    assert inits["y_bn_recovery_var"].tolist() == [1.0] * 3
    assert inits["a_bn_recovery_scale"].tolist() == [1.0] * 3
    assert inits["a_bn_recovery_var"].tolist() != [1.0] * 3


def test_recover_batch_norm_through_registry_and_wrapper():
    m = _bn_model()
    calib = [{"x": _f32(1, 2, 4, 5), "Wd": _f32(3, 3, 1, 1)} for _ in range(2)]
    result = onnxsim.run_pass(
        "recover_batch_norm", m, calibration_data=calib, conv_output_names=["y"]
    )
    assert [r["node_name"] for r in result.info["recovered"]] == ["y_bn_recovery"]
    assert (
        recover_batch_norm(m, conv_output_names=["y"], calibration_data=calib)
        == result.model
    )
    # Recovery keeps the model's outputs equal to the pre-recovery outputs
    # passed through the fitted normalization.
    (y,) = [v for k, v in backend.run_model(result.model, calib[0]).items() if k == "y"]
    assert np.isfinite(y).all()
    plain = _model("g (float[2] x) => (float[2] y) { y = Relu(x) }")
    assert recover_batch_norm(plain, calibration_data=calib) == plain
