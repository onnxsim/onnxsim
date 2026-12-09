"""fuse_dequantize_matmul_nbits: int4 DequantizeLinear + MatMul -> com.microsoft::MatMulNBits with the same codes."""

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper, parser

from onnxsim.dequantize_matmul_nbits import (
    fuse_dequantize_matmul_nbits,
    unpack_matmul_nbits,
)

_FT = {
    np.float32: ("float", TensorProto.FLOAT),
    np.float16: ("float16", TensorProto.FLOAT16),
}


def _model(body, initializer=(), opset=21):
    m = parser.parse_model(f'<ir_version: 10, opset_import: ["" : {opset}]> {body}')
    m.graph.initializer.extend(initializer)
    return m


def _int4(name, vals, signed=True):
    # helper.make_tensor packs the nibbles; numpy_helper.from_array has no int4 numpy type to start from
    t = TensorProto.INT4 if signed else TensorProto.UINT4
    return helper.make_tensor(name, t, vals.shape, vals.reshape(-1).tolist())


def _weight(
    rng, k, n, block, signed=True, zp=False, transposed=False, ftype=np.float32
):
    """Initializers W, s[, z] and the float [K, N] weight they dequantize to."""
    nb = -(-k // block)
    lo, hi = (-8, 8) if signed else (0, 16)
    q = rng.integers(lo, hi, (k, n))
    s = (rng.random((nb, n)) * 0.1 + 0.01).astype(ftype)
    z = rng.integers(lo, hi, (nb, n)) if zp else np.zeros((nb, n), np.int64)
    w = (q - np.repeat(z, block, axis=0)[:k]).astype(np.float32) * np.repeat(
        s.astype(np.float32), block, axis=0
    )[:k]
    if transposed:
        q, s, z = q.T, s.T, z.T
    inits = [_int4("W", q, signed), numpy_helper.from_array(s, "s")]
    if zp:
        inits.append(_int4("z", z, signed))
    return inits, w


def _run(m, feeds):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(
        m.SerializeToString(), so, providers=["CPUExecutionProvider"]
    ).run(None, feeds)


def _ops(m):
    return [n.op_type for n in m.graph.node]


def _fused_weight(m, k):
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    (node,) = [n for n in m.graph.node if n.op_type == "MatMulNBits"]
    zp = inits[node.input[3]] if len(node.input) > 3 else None
    return unpack_matmul_nbits(inits[node.input[1]], inits[node.input[2]], zp, k), node


@pytest.mark.parametrize(
    "k,n,block,signed,zp,transposed,ftype",
    [
        (
            256,
            48,
            128,
            True,
            False,
            False,
            np.float32,
        ),  # the int4 g128 weights of an LLM export
        (200, 40, 64, True, False, False, np.float32),  # ragged last block
        (192, 24, 32, False, True, False, np.float32),  # uint4 with zero points
        (
            160,
            33,
            16,
            True,
            True,
            False,
            np.float32,
        ),  # int4 with zero points, odd block count, odd N
        (
            256,
            32,
            128,
            True,
            False,
            True,
            np.float32,
        ),  # [N, K] axis=1 + Transpose: MatMulNBits' own definition
        (256, 32, 64, True, False, False, np.float16),
    ],
)
def test_fused_weight_is_the_dequantized_weight(
    k, n, block, signed, zp, transposed, ftype
):
    rng = np.random.default_rng(k * n + block)
    inits, w = _weight(rng, k, n, block, signed, zp, transposed, ftype)
    ft, _ = _FT[ftype]
    zin = ", z" if zp else ""
    dq_axis = 1 if transposed else 0
    body = f"""
      g (float[2,3,{k}] a) => ({ft}[2,3,{n}] y) {{
        a16 = Cast<to={_FT[ftype][1]}>(a)
        d = DequantizeLinear<axis={dq_axis}, block_size={block}>(W, s{zin})
        {"t = Transpose<perm=[1,0]>(d)" if transposed else ""}
        y = MatMul(a16, {"t" if transposed else "d"})
      }}"""
    m = _model(body, inits)
    onnx.checker.check_model(m, full_check=True)
    f = fuse_dequantize_matmul_nbits(m)
    assert "DequantizeLinear" not in _ops(f) and "MatMulNBits" in _ops(f)
    assert {t.name for t in f.graph.initializer} == {"W_nbits", "W_nbits_scales"} | (
        {"W_nbits_zp"} if zp else set()
    )
    assert any(o.domain == "com.microsoft" for o in f.opset_import)

    # the same weight bit for bit: MatMulNBits' documented dequantization of the packed codes
    wf, node = _fused_weight(f, k)
    np.testing.assert_array_equal(wf, w)
    assert {a.name: helper.get_attribute_value(a) for a in node.attribute} == {
        "K": k,
        "N": n,
        "bits": 4,
        "block_size": block,
    }
    # INT4 without zero points needs none (MatMulNBits' default is 8); UINT4 always carries them
    assert (len(node.input) > 3) == (zp or not signed)

    a = rng.standard_normal((2, 3, k)).astype(np.float32)
    (y0,) = _run(m, {"a": a})
    (y1,) = _run(f, {"a": a})
    tol = 1e-5 if ftype == np.float32 else 2e-2
    np.testing.assert_allclose(
        y1.astype(np.float32),
        y0.astype(np.float32),
        rtol=tol,
        atol=tol * np.abs(y0).max(),
    )


def test_unsigned_without_zero_points_emits_zeros():
    rng = np.random.default_rng(1)
    inits, w = _weight(rng, 128, 16, 64, signed=False)
    m = _model(
        "g (float[4,128] a) => (float[4,16] y) { d = DequantizeLinear<axis=0, block_size=64>(W, s) y = MatMul(a, d) }",
        inits,
    )
    f = fuse_dequantize_matmul_nbits(m)
    wf, node = _fused_weight(f, 128)
    np.testing.assert_array_equal(wf, w)
    zp = numpy_helper.to_array({t.name: t for t in f.graph.initializer}[node.input[3]])
    assert (zp == 0).all()


def test_shared_weight_is_packed_once_and_other_consumers_keep_the_dequantize():
    rng = np.random.default_rng(2)
    inits, _ = _weight(rng, 128, 32, 128)
    m = _model(
        """g (float[4,128] a, float[4,128] b) => (float[4,32] y, float[4,32] x, float[128,32] r) {
             d = DequantizeLinear<axis=0, block_size=128>(W, s)
             y = MatMul(a, d)
             x = MatMul(b, d)
             r = Relu(d)
           }""",
        inits,
    )
    f = fuse_dequantize_matmul_nbits(m)
    assert _ops(f) == ["DequantizeLinear", "MatMulNBits", "MatMulNBits", "Relu"]
    a, b = rng.standard_normal((2, 4, 128)).astype(np.float32)
    for y0, y1 in zip(_run(m, {"a": a, "b": b}), _run(f, {"a": a, "b": b})):
        np.testing.assert_allclose(y1, y0, rtol=1e-5, atol=1e-5)
    nb = [n for n in f.graph.node if n.op_type == "MatMulNBits"]
    assert nb[0].input[1:] == nb[1].input[1:]
    assert (
        len(f.graph.initializer) == 4
    )  # W, s for the Relu; the packed codes and scales once


@pytest.mark.parametrize(
    "dq, why",
    [
        ("DequantizeLinear<axis=0, block_size=8>(W, s)", "block below 16"),
        ("DequantizeLinear<axis=1, block_size=128>(W, s)", "blocks along N"),
    ],
)
def test_left_alone(dq, why):
    rng = np.random.default_rng(3)
    block = 8 if "block_size=8" in dq else 128
    k, n = 128, 128
    q = rng.integers(-8, 8, (k, n))
    s = np.ones((k // block, n) if "axis=0" in dq else (k, n // block), np.float32)
    m = _model(
        f"g (float[4,{k}] a) => (float[4,{n}] y) {{ d = {dq} y = MatMul(a, d) }}",
        [_int4("W", q), numpy_helper.from_array(s, "s")],
    )
    assert _ops(fuse_dequantize_matmul_nbits(m)) == ["DequantizeLinear", "MatMul"], why


def test_int8_and_non_constant_weights_are_left_alone():
    m = _model(
        """g (float[4,64] a, int4[64,16] w, float[1,16] s) => (float[4,16] y, float[4,16] x) {
             d = DequantizeLinear<axis=0, block_size=64>(w, s)
             y = MatMul(a, d)
             e = DequantizeLinear<axis=0, block_size=64>(W8, s8)
             x = MatMul(a, e)
           }""",
        [
            numpy_helper.from_array(np.ones((64, 16), np.int8), "W8"),
            numpy_helper.from_array(np.ones((1, 16), np.float32), "s8"),
        ],
    )
    f = fuse_dequantize_matmul_nbits(m)
    assert _ops(f) == _ops(m)
    assert not any(o.domain == "com.microsoft" for o in f.opset_import)
