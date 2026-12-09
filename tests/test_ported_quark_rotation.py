"""Tests for the C++ ports in ``onnxsim/ported_quark_rotation.cpp``:
``hadamard_rotation`` (onnxsim/quark_hadamard.py), ``quark_rotate_model``
(onnxsim/quark_quarot.py rotate_model) and the block-format fake quantizers
``quark_bfp16`` / ``quark_bfp_prime`` / ``quark_mx`` / ``quark_fp16_round`` /
``quark_bf16_round`` (onnxsim/quark_block_formats.py), through the pass
registry and the Python wrappers that delegate to it."""

import json

import numpy as np
import pytest
from onnx import numpy_helper, parser

import onnxsim
from onnxsim import quark_block_formats as qbf
from onnxsim import quark_hadamard as qh
from onnxsim import quark_quarot as qr

PASSES = (
    "hadamard_rotation",
    "quark_rotate_model",
    "quark_bfp16",
    "quark_bfp_prime",
    "quark_mx",
    "quark_fp16_round",
    "quark_bf16_round",
)


def _model(body, initializer=(), opset=17, ir_version=9):
    model = parser.parse_model(
        f'<ir_version: {ir_version}, opset_import: ["": {opset}]> {body}'
    )
    model.graph.initializer.extend(initializer)
    return model


def _inits(m):
    return {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}


def _matrix(n, **options):
    res = onnxsim.run_pass("hadamard_rotation", n=n, **options)
    inits = res.model.graph.initializer
    return (numpy_helper.to_array(inits[0]) if inits else None), res.info["k"]


def test_passes_are_listed():
    names = {p["name"] for p in onnxsim.list_passes()}
    assert set(PASSES) <= names


# -- hadamard_rotation ----------------------------------------------------------


def _sylvester(n):
    h = np.ones((1, 1))
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


@pytest.mark.parametrize("k", [12, 20, 28, 36, 40, 52, 60, 108, 140, 156, 172])
def test_tabulated_factors_are_hadamard_and_kron_builds_the_matrix(k):
    h, got = _matrix(k, part="factor")
    assert got == k and h.dtype == np.float64 and h.shape == (k, k)
    np.testing.assert_array_equal(h @ h.T, k * np.eye(k))
    # 2k picks the largest tabulated order dividing it (40 for 2 * 20)
    big, k2 = _matrix(2 * k, part="matrix")
    np.testing.assert_array_equal(
        big, np.kron(_matrix(k2, part="factor")[0], _sylvester(2 * k // k2))
    )


@pytest.mark.parametrize("n", [1, 2, 8, 12, 24, 40, 64, 172])
def test_rotation_matches_the_numpy_definition(n):
    r, _ = _matrix(n)
    h = _sylvester(n) if qh.is_pow2(n) else qh.hadamard_matrix(n)
    np.testing.assert_array_equal(r, h * (1.0 / np.sqrt(float(n))))
    signs = np.where(np.arange(n) % 3 == 0, -1.0, 1.0)
    rs, _ = _matrix(n, signs=signs.tolist())
    np.testing.assert_array_equal(rs, (signs[:, None] * h) / np.sqrt(np.float32(n)))
    # sqrt_n overrides the normalization (the wrapper passes torch's value)
    np.testing.assert_array_equal(_matrix(n, sqrt_n=2.0)[0], h * 0.5)


def test_hadamard_errors_and_validation():
    with pytest.raises(
        ValueError, match=r"Could not find an Hadamard matrix for the size n=30\."
    ):
        onnxsim.run_pass("hadamard_rotation", n=30)
    assert _matrix(96, part="none") == (None, 12)
    with pytest.raises(ValueError, match="signs must be 12 values"):
        onnxsim.run_pass("hadamard_rotation", n=12, signs=[1.0] * 11)
    with pytest.raises(ValueError, match="signs"):
        qh.hadamard_rotation(12, np.full(12, np.nan))
    assert qh.supports(5120) and not qh.supports(4097)
    assert qh.hadamard_factor(5120)[1] == 40


# -- quark_rotate_model -----------------------------------------------------------

D = 12


def _llm(seed=0, transb=1):
    rng = np.random.default_rng(seed)

    def w(*shape, scale=0.5):
        return numpy_helper.from_array(
            (rng.standard_normal(shape) * scale).astype(np.float32)
        )

    inits = {
        "emb": w(16, D),
        "g1": w(D, scale=0.2),
        "wq": w(D, D),
        "bq": w(D),
        "ln_s": w(D, scale=0.2),
        "ln_b": w(D),
        "wo": w(D, 5) if not transb else w(5, D),
        "bo": w(5),
    }
    for k, t in inits.items():
        t.name = k
    m = _model(
        f"""g (int64[3] ids) => (float[3,5] y) {{
            e = Gather(emb, ids)
            n = Mul(e, g1)
            q = Gemm<transB=1>(n, wq, bq)
            l = LayerNormalization<axis=-1>(q, ln_s, ln_b)
            y = Gemm<transB={transb}>(l, wo, bo)
        }}""",
        inits.values(),
    )
    for n in m.graph.node:
        n.name = n.output[0]
    return m


CFG = {
    "R1_pairs": [
        {"prev_nodes": ["e"], "next_nodes": ["q"], "norm_node": "n"},
        {"prev_nodes": ["q"], "next_nodes": ["y"], "norm_node": "l"},
    ]
}


def _assert_close_ulp(a, b):
    for k in b:
        assert a[k].dtype == b[k].dtype == np.float32, k
        np.testing.assert_array_max_ulp(a[k], b[k], maxulp=1)


@pytest.mark.parametrize("transb", [0, 1])
@pytest.mark.parametrize("random_had", [False, True])
def test_rotate_model_pass_matches_the_python_function(transb, random_had):
    model = _llm(seed=transb, transb=transb)
    ours = qr.rotate_model(
        model, CFG, r_matrix_dim=D, use_random_had=random_had, seed=3
    )
    options = dict(rotation_config=json.dumps(CFG), r_matrix_dim=D)
    if random_had:
        options["signs"] = np.random.default_rng(3).choice([-1.0, 1.0], size=D).tolist()
    res = onnxsim.run_pass("quark_rotate_model", model, **options)
    a, b = _inits(res.model), _inits(ours)
    assert list(a) == list(b)
    # the C++ products accumulate with one FMA per term; numpy's BLAS kernel
    # order can differ in the last float32 bit on some shapes
    _assert_close_ulp(a, b)
    np.testing.assert_array_equal(a["g1"], np.ones(D, np.float32))
    np.testing.assert_array_equal(a["ln_b"], np.zeros(D, np.float32))


def test_rotate_model_custom_rotation_initializer():
    model = _llm()
    r = qr.make_rotation(D, orthogonal_fallback=True)  # a Hadamard of 12
    q, _ = np.linalg.qr(np.random.default_rng(1).standard_normal((D, D)))
    for rot in (r, q):
        with_r = _llm()
        with_r.graph.initializer.append(numpy_helper.from_array(rot, "__r1"))
        res = onnxsim.run_pass(
            "quark_rotate_model",
            with_r,
            rotation_config=json.dumps(CFG),
            r1_initializer="__r1",
        )
        assert "__r1" not in _inits(res.model)
        _assert_close_ulp(
            _inits(res.model), _inits(qr.rotate_model(model, CFG, r1=rot))
        )
    bad = _llm()
    bad.graph.initializer.append(numpy_helper.from_array(np.ones((D, D)), "__r1"))
    with pytest.raises(ValueError, match="not orthogonal"):
        onnxsim.run_pass("quark_rotate_model", bad, r1_initializer="__r1")


def test_rotate_model_errors_mirror_the_python_function():
    model = _llm()
    cases = [
        (
            dict(
                rotation_config=json.dumps({"R1_pairs": [{"prev_nodes": ["zz"]}]}),
                r_matrix_dim=D,
            ),
            "node 'zz' not found in the model",
        ),
        (
            dict(
                rotation_config=json.dumps(
                    {"R1_pairs": [{"prev_nodes": ["q"]}, {"prev_nodes": ["q"]}]}
                ),
                r_matrix_dim=D,
            ),
            "'q' is a prev_node of more than one pair",
        ),
        (dict(r_matrix_dim=30), "Could not find an Hadamard matrix for the size n=30."),
        (dict(), "pass either r1 or r_matrix_dim"),
    ]
    for options, msg in cases:
        with pytest.raises(ValueError, match=msg.replace(".", r"\.")):
            onnxsim.run_pass("quark_rotate_model", model, **options)
    # LayerNorm bias folding needs a Gemm bias on the reader
    cfg = {"R1_pairs": [{"next_nodes": ["y"], "norm_node": "l"}]}
    nobias = _llm()
    nobias.graph.node[-1].input.pop()
    with pytest.raises(ValueError, match="has no constant bias to fold it into"):
        onnxsim.run_pass(
            "quark_rotate_model",
            nobias,
            rotation_config=json.dumps(cfg),
            r_matrix_dim=D,
        )


# -- block formats -----------------------------------------------------------------


def _block_model(**arrays):
    return _model(
        "g (float[1] x) => (float[1] y) { y = Identity(x) }",
        [numpy_helper.from_array(v, k) for k, v in arrays.items()],
    )


def test_block_passes_rewrite_float_initializers():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((4, 40)).astype(np.float32)
    b = rng.standard_normal((3, 16)).astype(np.float32)
    s = np.array(0.1, np.float32)
    i = np.arange(4, dtype=np.int64)
    m = _block_model(a=a, b=b, s=s, i=i)
    res = onnxsim.run_pass("quark_bfp16", m)
    assert res.info == {"tensors": ["a", "b"]}  # scalars and non-floats skipped
    out = _inits(res.model)
    np.testing.assert_array_equal(out["a"], qbf.bfp16(a))
    np.testing.assert_array_equal(out["b"], qbf.bfp16(b))
    np.testing.assert_array_equal(out["s"], s)
    np.testing.assert_array_equal(out["i"], i)
    res = onnxsim.run_pass(
        "quark_mx", m, tensors=["b"], element_dtype="fp4_e2m1", block_size=8, axis=0
    )
    out = _inits(res.model)
    np.testing.assert_array_equal(out["a"], a)
    np.testing.assert_array_equal(
        out["b"], qbf.mx(b, element_dtype="fp4_e2m1", block_size=8, axis=0)
    )
    res = onnxsim.run_pass("quark_bf16_round", m, tensors=["s"])
    assert _inits(res.model)["s"] == qbf.bf16_round(s)[0]
    with pytest.raises(ValueError, match="not float32"):
        onnxsim.run_pass("quark_fp16_round", m, tensors=["i"])
    with pytest.raises(ValueError, match="no initializer named 'zz'"):
        onnxsim.run_pass("quark_bfp_prime", m, tensors=["zz"])


def _bfp16_reference(x, bit_width=16, block_size=8):
    """numpy BFP16 of a 1-D array whose length is a block multiple (py3)."""
    blocks = x.reshape(-1, block_size)
    e = (blocks.view(np.uint32) >> 23) & 0xFF
    shared = np.where(e == 255, 0, e).max(axis=1, keepdims=True).astype(np.int64)
    m = bit_width - 9
    scale = np.exp2((shared - 127 - (m - 1)).astype(np.float64)).astype(np.float32)
    max_v = (np.exp2((shared - 126).astype(np.float64)) - scale).astype(np.float32)
    q = np.round(blocks / scale) * scale
    return np.maximum(-max_v, np.minimum(q, max_v)).astype(np.float32).reshape(-1)


@pytest.mark.parametrize("bit_width", [11, 13, 16])
def test_bfp16_matches_a_numpy_reference(bit_width):
    rng = np.random.default_rng(bit_width)
    x = (rng.standard_normal(256) * np.exp2(rng.integers(-20, 20, 256))).astype(
        np.float32
    )
    np.testing.assert_array_equal(
        qbf.bfp16(x, bit_width=bit_width, axis=0), _bfp16_reference(x, bit_width)
    )


def test_half_rounding_matches_numpy_casts_including_nan_payloads():
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2**32, 20000, dtype=np.uint64).astype(np.uint32)
    x = bits.view(np.float32)
    nan = np.isnan(x)
    # numpy's own float16 casts are hardware conversions on some hosts (aarch64
    # quiets signaling NaNs), so NaN results are pinned to numpy's portable
    # npy_floatbits_to_halfbits rule instead: the payload's top 10 bits, kept
    # non-zero.
    payload = np.maximum((bits & 0x7FFFFF) >> 13, 1)
    nan_bits = (bits & 0x80000000) | 0x7F800000 | (payload << 13)
    with np.errstate(invalid="ignore"):
        cast = x.astype(np.float16).astype(np.float32).view(np.uint32)
    np.testing.assert_array_equal(
        qbf.fp16_round(x).view(np.uint32), np.where(nan, nan_bits, cast)
    )
    b64 = bits.astype(np.uint64)
    bf = ((b64 + 0x7FFF + ((b64 >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    expected = np.where(nan, bits, bf)
    np.testing.assert_array_equal(qbf.bf16_round(x).view(np.uint32), expected)


def test_block_wrappers_keep_shapes_and_errors():
    x = np.random.default_rng(1).standard_normal((2, 3, 21)).astype(np.float32)
    for fn in (qbf.bfp16, qbf.bfp_prime, qbf.mx):
        out = fn(x, axis=-1)
        assert out.shape == x.shape and out.dtype == np.float32
        np.testing.assert_array_equal(
            fn(np.moveaxis(x, 2, 0), axis=0), np.moveaxis(out, 2, 0)
        )
    assert qbf.bfp16(np.zeros((0, 4), np.float32)).shape == (0, 4)
    assert qbf.bf16_round(np.float32(1.0)).shape == (1,)  # np.ascontiguousarray
    assert qbf.fp16_round(np.float32(1.0)).shape == ()
    with pytest.raises(ValueError, match="scalar input has no block axis"):
        qbf.mx(np.float32(1.0))
    with pytest.raises(ValueError, match="unknown rounding mode 'up'"):
        qbf.bfp_prime(np.ones(4, np.float32), rounding="up")
