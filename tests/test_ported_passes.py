"""The generic pass registry (``onnxsim.run_pass`` / ``onnxsim.list_passes``)
and the C++ ports of formerly Python-only transforms it exposes.

The same registry backs the C ABI (``onnxsim_run_pass``), the Rust crate and
the WebAssembly module, so these tests pin the contract every binding sees:
option validation and defaults, model-count checks, analysis passes returning
no model, and the ``info`` dict. The module-specific suites
(``test_bitwise_xor_decompose.py``, ``test_dequantize_matmul_nbits.py``,
``test_quark_cle.py``) cover the ported passes' behaviour in depth.
"""

from __future__ import annotations

import numpy as np
import onnx
import pytest
from onnx import numpy_helper, parser

import onnxsim
from onnxsim.bitwise_decompose import decompose_bitwise_xor
from onnxsim.einsum_decompose import decompose_einsum


def _model(body: str, initializer=(), opset: int = 17) -> onnx.ModelProto:
    model = parser.parse_model(f'<ir_version: 8, opset_import: ["" : {opset}]> {body}')
    model.graph.initializer.extend(initializer)
    return model


def _ops(model: onnx.ModelProto) -> list:
    return [n.op_type for n in model.graph.node]


def _matmul_model() -> onnx.ModelProto:
    w = numpy_helper.from_array(
        np.linspace(-1, 1, 12, dtype=np.float32).reshape(4, 3), "w"
    )
    return _model(
        "g (float[2, 4] x) => (float[2, 3] y) { y = MatMul(x, w) }",
        initializer=[w],
    )


def test_catalogue_lists_core_and_ported_passes():
    passes = {p["name"]: p for p in onnxsim.list_passes()}
    for name in (
        "quantize_dynamic",
        "quantize_static",
        "inject_lora",
        "decompose_bitwise_xor",
        "decompose_einsum",
        "fuse_dequantize_matmul_nbits",
        "equalize_linear_layers",
    ):
        assert name in passes
    eq = passes["equalize_linear_layers"]
    assert eq["model_inputs"] == ["model"]
    assert not eq["needs_calibration"]
    assert [o["name"] for o in eq["options"]] == [
        "steps",
        "tolerance",
        "weight_threshold",
    ]
    assert eq["options"][0]["default"] == 1
    for p in passes.values():
        assert p["description"]
        for o in p["options"]:
            assert o["required"] == ("default" not in o)


def test_run_pass_matches_the_dedicated_function():
    model = _matmul_model()
    via_registry = onnxsim.run_pass("quantize_fp16", model).model
    direct = onnxsim.quantize_fp16(model)
    assert via_registry.SerializeToString() == direct.SerializeToString()


def test_run_pass_validates_names_options_and_models():
    model = _matmul_model()
    with pytest.raises(ValueError, match="unknown pass"):
        onnxsim.run_pass("no_such_pass", model)
    with pytest.raises(ValueError, match="has no option 'bogus'"):
        onnxsim.run_pass("quantize_dynamic", model, bogus=1)
    with pytest.raises(ValueError, match="equalize_linear_layers.steps"):
        onnxsim.run_pass("equalize_linear_layers", model, steps="many")
    with pytest.raises(ValueError, match="takes 1 model"):
        onnxsim.run_pass("quantize_dynamic", model, model)
    with pytest.raises(ValueError, match="missing required option"):
        onnxsim.run_pass("quantize_static", model)


def test_run_pass_range_map_and_analysis_passes():
    model = _matmul_model()
    names = onnxsim.run_pass("list_quantizable_activations", model)
    assert names.model is None
    assert isinstance(names.info["names"], list)
    quantized = onnxsim.run_pass(
        "quantize_static",
        model,
        activation_ranges={"x": (-1.0, 1.0), "y": (np.float32(-2), 2)},
    )
    assert "QuantizeLinear" in _ops(quantized.model)


def test_decompose_bitwise_xor_reports_changed_and_keeps_identity():
    model = _model(
        "g (int32[4] a, int32[4] b) => (int32[4] z) { z = BitwiseXor(a, b) }",
        opset=18,
    )
    result = onnxsim.run_pass("decompose_bitwise_xor", model)
    assert result.info == {"changed": True}
    assert _ops(result.model) == ["BitwiseOr", "BitwiseAnd", "Sub"]
    onnx.checker.check_model(result.model, full_check=True)

    floats = _model(
        "g (float[4] a, float[4] b) => (float[4] z) { z = BitwiseXor(a, b) }",
        opset=18,
    )
    assert onnxsim.run_pass("decompose_bitwise_xor", floats).info == {"changed": False}
    assert decompose_bitwise_xor(floats) is floats


@pytest.mark.parametrize(
    "equation, a, b, y, ops",
    [
        ("ij,jk->ik", "[2, 3]", "[3, 4]", "[2, 4]", ["MatMul"]),
        ("bij,bjk->bik", "[5, 2, 3]", "[5, 3, 4]", "[5, 2, 4]", ["MatMul"]),
        ("nc,cd->nd", "[2, 3]", "[3, 4]", "[2, 4]", ["MatMul"]),
        ("ji,jk->ik", "[3, 2]", "[3, 4]", "[2, 4]", ["Transpose", "MatMul"]),
        ("ij,jk->ki", "[2, 3]", "[3, 4]", "[4, 2]", ["MatMul", "Transpose"]),
        ("bnc,cd->bnd", "[2, 5, 3]", "[3, 4]", "[2, 5, 4]", ["MatMul"]),
        ("ii,ij->ij", "[3, 3]", "[3, 3]", "[3, 3]", ["Einsum"]),
        ("i,i->", "[3]", "[3]", "[]", ["Einsum"]),
    ],
)
def test_decompose_einsum_two_operand(equation, a, b, y, ops):
    model = _model(
        f"g (float{a} a, float{b} b) => (float{y} y) "
        f'{{ y = Einsum<equation = "{equation}">(a, b) }}'
    )
    out = decompose_einsum(model)
    assert _ops(out) == ops
    if ops == ["Einsum"]:
        assert out is model
        return
    onnx.checker.check_model(out, full_check=True)
    try:
        import onnxruntime as ort
    except ImportError:
        return
    rng = np.random.default_rng(0)
    feeds = {
        i.name: rng.standard_normal(
            [d.dim_value for d in i.type.tensor_type.shape.dim]
        ).astype(np.float32)
        for i in model.graph.input
    }
    want = np.einsum(equation, feeds["a"], feeds["b"])
    sess = ort.InferenceSession(
        out.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    np.testing.assert_allclose(sess.run(None, feeds)[0], want, rtol=1e-5, atol=1e-6)


def test_decompose_einsum_three_operands_via_opt_einsum():
    pytest.importorskip("opt_einsum")
    model = _model(
        "g (float[2, 3] a, float[3, 4] b, float[4, 5] c) => (float[2, 5] y) "
        '{ y = Einsum<equation = "ij,jk,kl->il">(a, b, c) }'
    )
    out = decompose_einsum(model)
    assert "Einsum" not in _ops(out)
    assert _ops(out).count("MatMul") == 2


def test_equalize_linear_layers_preserves_the_function():
    rng = np.random.default_rng(0)
    w1 = (rng.standard_normal((4, 6)) * [[1, 10, 0.1, 3, 1, 1]]).astype(np.float32)
    b1 = rng.standard_normal(6).astype(np.float32)
    w2 = rng.standard_normal((3, 6)).astype(np.float32)  # Gemm transB=1
    model = _model(
        "g (float[1, 4] x) => (float[1, 3] y) {"
        " h = Gemm(x, w1, b1) r = Relu(h) y = Gemm<transB = 1>(r, w2) }",
        initializer=[
            numpy_helper.from_array(w1, "w1"),
            numpy_helper.from_array(b1, "b1"),
            numpy_helper.from_array(w2, "w2"),
        ],
    )
    out = onnxsim.run_pass("equalize_linear_layers", model, steps=-1)
    assert out.info == {"changed": True}
    new = {t.name: numpy_helper.to_array(t) for t in out.model.graph.initializer}
    assert not np.allclose(new["w1"], w1)
    x = rng.standard_normal((1, 4)).astype(np.float32)

    def run(a1, c1, a2):
        return np.maximum(x @ a1 + c1, 0) @ a2.T

    np.testing.assert_allclose(
        run(new["w1"], new["b1"], new["w2"]), run(w1, b1, w2), rtol=1e-4, atol=1e-5
    )
