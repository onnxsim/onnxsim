"""The C++ ports in ``onnxsim/ported_graph_misc.cpp``, through the pass
registry (``onnxsim.run_pass``) and through the Python modules that now
delegate to them: ``grid_sample_plan`` (gridsample_plan.py), ``rfs_gradient``
(rfs.py), ``apply_deepseek_fp8_w8a8`` (deepseek_fp8.py) and
``onnxnet_chain_slim`` (onnxnet_encoder.py)."""

import itertools

import numpy as np
import onnx
import pytest
from onnx import numpy_helper, parser
from onnx.reference import ReferenceEvaluator

import onnxsim
from onnxsim import deepseek_fp8, onnxnet_encoder, qat_graph, rfs
from onnxsim.gridsample_plan import grid_sample_plan


def _model(body, initializer=(), opset=19, ir_version=9):
    model = parser.parse_model(
        f'<ir_version: {ir_version}, opset_import: ["": {opset}]> {body}'
    )
    model.graph.initializer.extend(initializer)
    return model


# ---------------------------------------------------------------------------
# grid_sample_plan


def _numpy_plan(x_shape, grid_shape, grid, mode, padding_mode, align_corners):
    """The original numpy arithmetic, as the parity reference."""
    xd = len(x_shape) - 2
    n, dims, out = x_shape[0], x_shape[2:], grid_shape[1:-1]
    flat = int(np.prod(out))
    grid = np.asarray(grid, np.float32).reshape([n] + list(out) + [xd])
    sc = []
    for j in range(xd):
        c = grid[..., xd - 1 - j]
        if align_corners:
            sc.append((c + 1) / 2 * (dims[j] - 1))
        else:
            sc.append(((c + 1) * dims[j] - 1) / 2)
    bilinear = mode != "nearest"
    base = [np.floor(c) if bilinear else np.rint(c) for c in sc]
    frac = [c - b for c, b in zip(sc, base)]
    combos = list(itertools.product([0, 1], repeat=xd)) if bilinear else [()]
    taps = []
    for combo in combos:
        corners = [b + c for b, c in zip(base, combo)] if combo else base
        corners = [c.reshape(n, flat) for c in corners]
        weight = np.ones((n, flat), np.float32)
        if bilinear:
            for j in range(xd):
                weight = weight * (frac[j] if combo[j] else 1 - frac[j]).reshape(
                    n, flat
                )
        valid = np.ones((n, flat), bool)
        idx = np.zeros((n, flat, xd + 1), np.int32)
        idx[..., 0] = np.arange(n, dtype=np.int32).reshape(n, 1)
        for j, dim in enumerate(dims):
            if padding_mode == "zeros":
                valid = valid & (corners[j] >= 0) & (corners[j] < dim)
            idx[..., j + 1] = np.clip(corners[j], 0, dim - 1).astype(np.int32)
        taps.append((idx, weight, valid))
    return taps


@pytest.mark.parametrize(
    "x_shape, grid_shape, mode, padding_mode, align_corners",
    [
        ((2, 3, 8, 8), (2, 3, 3, 2), "bilinear", "zeros", False),
        ((1, 2, 5, 7), (1, 4, 2, 2), "linear", "border", True),
        ((1, 2, 5, 5), (1, 3, 3, 2), "nearest", "zeros", False),
        ((1, 2, 5, 5), (1, 3, 3, 2), "nearest", "border", True),
        ((2, 1, 4, 3, 5), (2, 2, 2, 2, 3), "bilinear", "zeros", False),
        ((1, 1, 1, 6, 6), (1, 2, 1, 2, 3), "nearest", "zeros", True),
    ],
)
def test_grid_sample_plan_matches_numpy(
    x_shape, grid_shape, mode, padding_mode, align_corners
):
    rng = np.random.default_rng(0)
    grid = rng.random(grid_shape).astype(np.float32) * 3.0 - 1.5
    # Exact ties for nearest's round-half-to-even and bilinear's floor.
    grid.flat[::3] = (rng.integers(-8, 9, grid.size)[::3] / 8.0).astype(np.float32)
    got = grid_sample_plan(x_shape, grid_shape, grid, mode, padding_mode, align_corners)
    want = _numpy_plan(x_shape, grid_shape, grid, mode, padding_mode, align_corners)
    assert (
        len(got) == len(want) == (2 ** (len(x_shape) - 2) if mode != "nearest" else 1)
    )
    for tap, (idx, weight, valid) in zip(got, want):
        assert tap.indices.dtype == np.int32 and tap.valid.dtype == bool
        np.testing.assert_array_equal(tap.indices, idx)
        assert tap.gather_weight.dtype == np.float32
        assert tap.gather_weight.tobytes() == weight.tobytes()
        np.testing.assert_array_equal(tap.valid, valid)


def test_grid_sample_plan_pass_on_a_model():
    grid = np.array([[[[0.0, 0.0]]]], np.float32)
    model = _model(
        """
        g (float[1,1,2,2] x) => (float[1,1,1,1] y) {
          y = GridSample<mode="bilinear", align_corners=0>(x, grid)
        }
        """,
        [numpy_helper.from_array(grid, "grid")],
        opset=16,
    )
    result = onnxsim.run_pass("grid_sample_plan", model)
    assert result.info["num_taps"] == 4
    tensors = {t.name: numpy_helper.to_array(t) for t in result.model.graph.initializer}
    assert sum(tensors[f"tap{i}_gather_weight"] for i in range(4)) == 1.0
    np.testing.assert_array_equal(tensors["tap3_indices"], [[[0, 1, 1]]])


def test_grid_sample_plan_errors():
    grid = np.zeros((1, 2, 2, 2), np.float32)
    with pytest.raises(ValueError, match="mode"):
        grid_sample_plan((1, 1, 4, 4), (1, 2, 2, 2), grid, mode="bicubic")
    with pytest.raises(ValueError, match="padding_mode"):
        grid_sample_plan((1, 1, 4, 4), (1, 2, 2, 2), grid, padding_mode="reflection")
    with pytest.raises(ValueError, match="2-D/3-D"):
        grid_sample_plan((1, 1, 4), (1, 2, 1), np.zeros(2, np.float32))


# ---------------------------------------------------------------------------
# rfs_gradient

A = rfs.DEFAULT_AMPLITUDE


@pytest.mark.parametrize("normalized", [False, True])
def test_rfs_gradient_pass_and_wrapper(normalized):
    b = qat_graph.GraphBuilder("t_")
    b.add("a", "b")  # some prior numbering
    emit = rfs.emit_normalized_rfs_gradient if normalized else rfs.emit_rfs_gradient
    out = emit(b, "x", "xq", A)
    assert b._counter > 1 and out == f"t_div_{b._counter}"
    assert {n.op_type for n in b.nodes} <= set(qat_graph.EP_FRIENDLY_OPS)

    # The same fragment straight from the registry.
    result = onnxsim.run_pass(
        "rfs_gradient",
        x="x",
        x_q="xq",
        amplitude=A,
        normalized=normalized,
        prefix="t_",
        counter=1,
    )
    assert result.info["output"] == out
    assert [n.SerializeToString() for n in result.model.graph.node] == [
        n.SerializeToString() for n in b.nodes[1:]
    ]

    # Evaluate it against the numpy reference.
    rng = np.random.default_rng(3)
    x = (rng.standard_normal(64) * 4).astype(np.float32)
    x_q = np.round(x).astype(np.float32)
    graph = onnx.helper.make_graph(
        b.nodes[1:],
        "g",
        [
            onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [64]),
            onnx.helper.make_tensor_value_info("xq", onnx.TensorProto.FLOAT, [64]),
        ],
        [onnx.helper.make_tensor_value_info(out, onnx.TensorProto.FLOAT, [64])],
        b.initializer,
    )
    model = onnx.helper.make_model(
        graph, opset_imports=[onnx.helper.make_opsetid("", 17)], ir_version=8
    )
    (got,) = ReferenceEvaluator(model).run(None, {"x": x, "xq": x_q})
    ref = (rfs.normalized_rfs_gradient if normalized else rfs.rfs_gradient)(x, x_q, A)
    np.testing.assert_allclose(got, ref, rtol=2e-5, atol=2e-6)


def test_rfs_gradient_reuses_the_builders_interned_constants():
    b = qat_graph.GraphBuilder("p_")
    one = b.shared_const(1.0, "one")
    rfs.emit_rfs_gradient(b, "x", "xq", A)
    assert sum(1 for t in b.initializer if numpy_helper.to_array(t) == 1.0) == 1
    assert any(one in n.input for n in b.nodes)
    # Constants interned by the pass are interned on the builder too.
    before = len(b.initializer)
    rfs.emit_rfs_gradient(b, "y", "yq", A)
    assert len(b.initializer) == before + 2  # only the Clip bounds are new


@pytest.mark.parametrize("bad", [-0.01, rfs.MAX_AMPLITUDE, 0.3])
def test_rfs_gradient_rejects_bad_amplitudes(bad):
    with pytest.raises(ValueError, match="rfs_amplitude must be in"):
        onnxsim.run_pass("rfs_gradient", x="x", x_q="q", amplitude=bad)
    with pytest.raises(ValueError, match="rfs_amplitude must be in"):
        rfs.emit_rfs_gradient(qat_graph.GraphBuilder(), "x", "q", bad)


# ---------------------------------------------------------------------------
# apply_deepseek_fp8_w8a8


def _deepseek_model(k=8, n=6, opset=19, gemm=False, seed=0):
    rng = np.random.default_rng(seed)
    if gemm:
        w = (rng.standard_normal((n, k)) * 2).astype(np.float32)
        body = f"g (float[2,{k}] X) => (float[2,{n}] Y) {{ Y = Gemm<transB=1>(X, W) }}"
    else:
        w = (rng.standard_normal((k, n)) * 2).astype(np.float32)
        body = f"g (float[2,{k}] X) => (float[2,{n}] Y) {{ Y = MatMul(X, W) }}"
    return _model(body, [numpy_helper.from_array(w, "W")], opset=opset), w


@pytest.mark.parametrize("gemm", [False, True])
def test_deepseek_fp8_weights_match_the_numpy_reference(gemm):
    model, w = _deepseek_model(k=12, n=10, gemm=gemm)
    out = deepseek_fp8.apply_deepseek_fp8(model, weight_block_size=4, act_group_size=4)
    via_pass = onnxsim.run_pass(
        "apply_deepseek_fp8_w8a8", model, weight_block_size=4, act_group_size=4
    )
    assert via_pass.info == {"changed": True}
    assert out.SerializeToString() == via_pass.model.SerializeToString()

    new_w = {t.name: t for t in out.graph.initializer}["W_deepseek_fp8"]
    w_nk = w.astype(np.float64) if gemm else w.astype(np.float64).T
    ref = deepseek_fp8.quantize_dequantize_block_fp8(w_nk, 4)
    ref = (ref if gemm else ref.T).astype(np.float32)
    assert numpy_helper.to_array(new_w).tobytes() == ref.tobytes()

    ops = [n.op_type for n in out.graph.node]
    assert ops == [
        "Reshape", "Abs", "ReduceMax", "Clip", "Div", "Div", "Cast", "Cast",
        "Mul", "Reshape", "Gemm" if gemm else "MatMul",
    ]  # fmt: skip
    assert out.graph.node[-1].input[0] == "Y_deepseek_fp8_dequant_flat"
    assert out.graph.node[6].attribute[0].i == onnx.TensorProto.FLOAT8E4M3FN


def test_deepseek_fp8_runs_and_stays_close():
    model, w = _deepseek_model(k=8, n=6)
    out = deepseek_fp8.apply_deepseek_fp8(model, weight_block_size=4, act_group_size=4)
    x = np.random.default_rng(1).standard_normal((2, 8)).astype(np.float32)
    (got,) = ReferenceEvaluator(out).run(None, {"X": x})
    np.testing.assert_allclose(got, x @ w, rtol=0.15, atol=0.3)


def test_deepseek_fp8_declines():
    model, _ = _deepseek_model(opset=18)
    out = deepseek_fp8.apply_deepseek_fp8(model)
    assert out.SerializeToString() == model.SerializeToString()
    model, _ = _deepseek_model()
    assert not onnxsim.run_pass(
        "apply_deepseek_fp8_w8a8", model, skip_names=["W"]
    ).info["changed"]
    # K = 8 not divisible by 3: weight only, no activation nodes.
    out = deepseek_fp8.apply_deepseek_fp8(model, act_group_size=3)
    assert [n.op_type for n in out.graph.node] == ["MatMul"]
    assert out.graph.node[0].input[1] == "W_deepseek_fp8"


# ---------------------------------------------------------------------------
# onnxnet_chain_slim


def _mlp():
    zeros = np.zeros
    return _model(
        """
        g (float[1,8] X) => (float[1,4] Y) {
          A = Gemm<transB=1, alpha=1.0>(X, W1, B1)
          R = Relu(A)
          Y = Gemm<transB=1>(R, W2, B2)
        }
        """,
        [
            numpy_helper.from_array(zeros((16, 8), np.float32), "W1"),
            numpy_helper.from_array(zeros(16, np.float32), "B1"),
            numpy_helper.from_array(zeros((4, 16), np.float32), "W2"),
            numpy_helper.from_array(zeros(4, np.float32), "B2"),
        ],
        opset=17,
        ir_version=8,
    )


def test_onnxnet_chain_slim_pass_and_wrapper():
    model = _mlp()
    text = onnxnet_encoder.chain_slim(model)
    assert text == (
        "Gemm(1x8, Param[16,8], Param[16]) --> Value1:1x16\n"
        "Relu(Value1) --> Gemm(prev, Param[4,16], Param[4]) --> Out"
    )
    result = onnxsim.run_pass("onnxnet_chain_slim", model)
    assert result.model is None and result.info["text"] == text
    base = onnxnet_encoder.chain_slim_base(model)
    assert base == "Gemm --> Value\nRelu --> Gemm --> Out"
    assert (
        onnxsim.run_pass("onnxnet_chain_slim", model, mode="chain_slim_base").info[
            "text"
        ]
        == base
    )


def test_onnxnet_chain_slim_attribute_rendering_matches_the_python_reference():
    model = _model(
        """
        g (float[1,3,8,8] X) => (float[1,3,8,8] Y) {
          C = Conv<kernel_shape=[3,3], pads=[1,2,1,2], strides=[1,1]>(X, Wc)
          R = LeakyRelu<alpha=0.1>(C)
          Y = Add(R, X)
        }
        """,
        [numpy_helper.from_array(np.zeros((3, 3, 3, 3), np.float32), "Wc")],
        opset=17,
        ir_version=8,
    )
    # onnx.parser has no syntax for these list attributes' exact values.
    model.graph.node[1].attribute.append(
        onnx.helper.make_attribute("fl", [0.1, 1e-7, 1e20, -0.0])
    )
    model.graph.node[1].attribute.append(
        onnx.helper.make_attribute("st", [b"a b", b"it's", b"\x00\t"])
    )
    text = onnxnet_encoder.chain_slim(model)
    assert onnxnet_encoder._format_attrs(model.graph.node[0]) in text
    assert onnxnet_encoder._format_attrs(model.graph.node[1]) in text
    assert "kernel_shape=3,pads=[1,2,1,2],strides=1" in text
    assert "fl=[0.10000000149011612,1.0000000116860974e-07," in text


def test_onnxnet_chain_slim_rejects_unknown_modes():
    with pytest.raises(ValueError, match="mode"):
        onnxsim.run_pass("onnxnet_chain_slim", _mlp(), mode="full")
