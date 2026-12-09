"""The C++ ports of onnxsim/quark_tools.py's model -> model functions
(onnxsim/ported_quark_tools.cpp), reached through the pass registry and through
the Python functions that now delegate to it.

Byte-for-byte parity with the former pure-Python implementations was checked
when they were ported; these tests pin the behaviour itself."""

import numpy as np
import onnx
import onnx.version_converter
import pytest
from onnx import numpy_helper, parser
from onnx.reference import ReferenceEvaluator

import onnxsim
from onnxsim import quark_tools as qt

PASSES = [
    "remove_qdq",
    "convert_quant_to_float",
    "convert_shared_initializer_to_unique",
    "convert_dynamic_to_fixed",
    "replace_inf_weights",
    "convert_s8s8_to_u8s8",
    "convert_fp16_to_fp32",
    "convert_bf16_to_fp32",
    "convert_fp32_to_fp16",
    "convert_fp32_to_bf16",
    "convert_opset_version",
    "remove_initializer_from_input",
]


def _model(body, initializer=(), opset=21, ir_version=10):
    model = parser.parse_model(
        f'<ir_version: {ir_version}, opset_import: ["": {opset}]> {body}'
    )
    model.graph.initializer.extend(initializer)
    return model


def _ops(model):
    return [n.op_type for n in model.graph.node]


def _inits(model):
    return {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}


def test_passes_are_registered():
    by_name = {p["name"]: p for p in onnxsim.list_passes()}
    for name in PASSES:
        assert name in by_name, name
        assert by_name[name]["returns_model"]
    opts = {o["name"]: o for o in by_name["convert_dynamic_to_fixed"]["options"]}
    assert opts["input_shapes"]["type"] == "string_list"
    assert opts["input_shapes"]["required"]
    opts = {o["name"]: o for o in by_name["replace_inf_weights"]["options"]}
    assert opts["max_value"]["default"] == pytest.approx(3.0e38)


def _qdq_model():
    rng = np.random.default_rng(0)
    wq = rng.integers(-100, 100, size=(3, 4)).astype(np.int8)
    return (
        _model(
            """
        g (float[N, 4] x) => (float[N, 3] y)
          <float[3] ws = {0.5, 0.25, 2.0}, int8[3] wz = {1, 0, -1},
           float s = {0.1}, int8 z = {0}> {
          q = QuantizeLinear(x, s, z)
          dq = DequantizeLinear(q, s, z)
          w = DequantizeLinear <axis = 0> (wq, ws, wz)
          wt = Transpose(w)
          y = MatMul(dq, wt)
        }
        """,
            [numpy_helper.from_array(wq, "wq")],
        ),
        wq,
    )


def test_remove_qdq_folds_weights_and_rewires():
    model, wq = _qdq_model()
    result = onnxsim.run_pass("remove_qdq", model)
    out = result.model
    assert result.info == {"changed": True}
    assert _ops(out) == ["Transpose", "MatMul"]
    assert out.graph.node[1].input[0] == "x"
    want = (wq.astype(np.float32) - np.array([[1], [0], [-1]], np.float32)) * (
        np.array([[0.5], [0.25], [2.0]], np.float32)
    )
    w = next(t for t in out.graph.initializer if t.name == "w")
    assert w.HasField("raw_data")
    np.testing.assert_array_equal(numpy_helper.to_array(w), want)
    assert not {"wq", "wz", "ws", "s", "z"} & set(_inits(out))
    # the module function and Quark's name agree byte for byte
    assert qt.remove_qdq(model).SerializeToString() == out.SerializeToString()
    assert (
        qt.convert_quant_to_float(model).SerializeToString() == out.SerializeToString()
    )


def test_remove_qdq_without_fold_and_graph_output_identity():
    model, _ = _qdq_model()
    out = qt.remove_qdq(model, fold_weights=False)
    assert _ops(out) == ["DequantizeLinear", "Transpose", "MatMul"]

    io = _model("""
        g (float[2] x) => (float[2] dq) <float s = {0.1}, int8 z = {0}> {
          q = QuantizeLinear(x, s, z)
          dq = DequantizeLinear(q, s, z)
        }
        """)
    out = onnxsim.run_pass("remove_qdq", io).model
    assert _ops(out) == ["Identity"]
    assert list(out.graph.node[0].input) == ["x"]
    assert list(out.graph.node[0].output) == ["dq"]


def test_remove_qdq_unchanged_reports_it():
    plain = _model("g (float[2] x) => (float[2] y) { y = Relu(x) }")
    assert onnxsim.run_pass("remove_qdq", plain).info == {"changed": False}


def test_shared_initializer_made_unique():
    model = _model(
        """
        g (float[2] x) => (float[2] y) <float[2] c = {1.0, 2.0}> {
          a = Add(x, c)
          b = Mul(a, c)
          y = Add(c, c)
        }
        """,
        opset=17,
    )
    out = onnxsim.run_pass("convert_shared_initializer_to_unique", model).model
    assert [list(n.input) for n in out.graph.node] == [
        ["x", "c"],
        ["a", "c_copy1"],
        ["c_copy2", "c_copy2"],
    ]
    assert [t.name for t in out.graph.initializer] == ["c", "c_copy1", "c_copy2"]
    assert (
        qt.convert_shared_initializer_to_unique(model).SerializeToString()
        == out.SerializeToString()
    )


def test_dynamic_to_fixed():
    model = _model("g (float[N, 4] x) => (float[N, 4] y) { y = Relu(x) }", opset=17)
    out = qt.convert_dynamic_to_fixed(model, {"x": [8, 4]})
    dims = [d.dim_value for d in out.graph.output[0].type.tensor_type.shape.dim]
    assert dims == [8, 4]
    via_registry = onnxsim.run_pass(
        "convert_dynamic_to_fixed", model, input_shapes=["x:8,4"]
    ).model
    assert via_registry.SerializeToString() == out.SerializeToString()
    with pytest.raises(ValueError, match="'nope' is not a graph input"):
        qt.convert_dynamic_to_fixed(model, {"nope": [1, 4]})
    with pytest.raises(ValueError, match="has rank 2, got 1 dims"):
        qt.convert_dynamic_to_fixed(model, {"x": [4]})


def test_replace_inf_weights():
    w = np.array([np.inf, -np.inf, np.nan, 1.5], np.float32)
    d = np.array([np.inf, 2.0], np.float64)
    model = _model(
        "g (float[4] x) => (float[4] y) { y = Add(x, w) }",
        [numpy_helper.from_array(w, "w"), numpy_helper.from_array(d, "d")],
        opset=17,
    )
    out = qt.replace_inf_weights(model, max_value=1e30)
    got = _inits(out)
    np.testing.assert_array_equal(
        got["w"], np.array([1e30, -1e30, np.nan, 1.5], np.float32)
    )
    np.testing.assert_array_equal(got["d"], np.array([1e30, 2.0]))
    result = onnxsim.run_pass("replace_inf_weights", out)
    assert result.info == {"changed": False}


def test_s8s8_to_u8s8_copies_a_shared_zero_point():
    model = _model("""
        g (float[2] x, float[2] x2) => (float[2] y, int8[2] q2)
          <float s = {0.1}, int8 z = {-3}> {
          q = QuantizeLinear(x, s, z)
          y = DequantizeLinear(q, s, z)
          q2 = QuantizeLinear(x2, s, z)
        }
        """)
    out = qt.convert_s8s8_to_u8s8(model)
    assert [n.input[2] for n in out.graph.node] == ["z_u8", "z_u8", "z"]
    inits = _inits(out)
    assert inits["z_u8"].dtype == np.uint8 and inits["z_u8"] == 125
    assert inits["z"].dtype == np.int8
    x = np.array([0.37, -1.2], np.float32)
    ref = ReferenceEvaluator(model).run(["y"], {"x": x, "x2": x})
    got = ReferenceEvaluator(out).run(["y"], {"x": x, "x2": x})
    np.testing.assert_array_equal(ref[0], got[0])


def _add_model():
    return _model(
        """
        g (float[N, 4] x) => (float[N, 5] y) {
          t = MatMul(x, w)
          y = Add(t, b)
        }
        """,
        [
            numpy_helper.from_array(
                np.arange(20, dtype=np.float32).reshape(4, 5) / 7, "w"
            ),
            numpy_helper.from_array(np.full(5, 0.25, np.float32), "b"),
        ],
        opset=17,
    )


@pytest.mark.parametrize(
    "to_half, back",
    [
        ("convert_fp32_to_fp16", "convert_fp16_to_fp32"),
        ("convert_fp32_to_bf16", "convert_bf16_to_fp32"),
    ],
)
def test_half_round_trip(to_half, back):
    model = _add_model()
    half = onnxsim.run_pass(to_half, model).model
    restored = onnxsim.run_pass(back, half).model
    assert _ops(restored) == ["MatMul", "Add"]
    assert all(
        t.data_type == onnx.TensorProto.FLOAT for t in restored.graph.initializer
    )
    assert (
        getattr(qt, back)(getattr(qt, to_half)(model)).SerializeToString()
        == restored.SerializeToString()
    )


def test_fp16_to_fp32_widens_exactly_including_specials():
    bits = np.array([0x3C00, 0x7C00, 0xFC00, 0x7C01, 0x0001, 0x8000], np.uint16)
    w = bits.view(np.float16)
    model = _model(
        "g (float16[6] x) => (float16[6] y) { y = Add(x, w) }",
        [numpy_helper.from_array(w, "w")],
        opset=17,
    )
    out = qt.convert_fp16_to_fp32(model)
    got = _inits(out)["w"]
    assert got.dtype == np.float32
    # Exact float32 bit patterns, spelled out rather than taken from numpy's
    # astype: numpy widens the signaling NaN 0x7C01 in software on x86
    # (payload kept, still signaling) but with the CPU's conversion on ARM64,
    # which sets the quiet bit. The C++ port widens bit-exactly everywhere.
    expected = np.array(
        [0x3F800000, 0x7F800000, 0xFF800000, 0x7F802000, 0x33800000, 0x80000000],
        np.uint32,
    )
    np.testing.assert_array_equal(got.view(np.uint32), expected)
    assert out.graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT


def test_convert_opset_version():
    model = _add_model()
    out = qt.convert_opset_version(model, 21)
    assert [o.version for o in out.opset_import if o.domain == ""] == [21]
    assert [o.version for o in model.opset_import if o.domain == ""] == [17]
    with pytest.raises(ValueError, match="cannot convert to opset 1000"):
        qt.convert_opset_version(model, 1000)
    with pytest.raises(ValueError, match="cannot convert to opset"):
        onnxsim.run_pass("convert_opset_version", model, target=1000)
    via_registry = onnxsim.run_pass("convert_opset_version", model, target=21)
    assert [o.version for o in via_registry.model.opset_import if o.domain == ""] == [
        21
    ]
    assert via_registry.info == {"changed": True}


def test_convert_opset_version_uses_the_installed_onnx_converter():
    # Quark converts with the pip-installed onnx.version_converter; the
    # Python function must match it exactly (the registry pass uses
    # onnxsim's vendored converter, which may emit e.g. extra Resize
    # attributes for Upsample).
    model = _model(
        """
        g (float[1, 3, 4, 4] x) => (float[1, 3, 8, 8] y)
          <float[4] sc = {1.0, 1.0, 2.0, 2.0}> {
          y = Upsample <mode = "nearest"> (x, sc)
        }
        """,
        opset=9,
        ir_version=7,
    )
    want = onnx.version_converter.convert_version(model, 13)
    got = qt.convert_opset_version(model, 13)
    assert got.SerializeToString() == want.SerializeToString()
    assert _ops(got) == _ops(
        onnxsim.run_pass("convert_opset_version", model, target=13).model
    )


def test_remove_initializer_from_input():
    body = """
        g (float[2] x, float[2] c) => (float[2] y) <float[2] c = {1.0, 2.0}> {
          y = Add(x, c)
        }
    """
    out = qt.remove_initializer_from_input(_model(body, opset=17, ir_version=3))
    assert [i.name for i in out.graph.input] == ["x"]
    assert out.ir_version == 4
    ancient = _model(body, opset=5, ir_version=3)
    result = onnxsim.run_pass("remove_initializer_from_input", ancient)
    assert result.info == {"changed": False}
    assert [i.name for i in result.model.graph.input] == ["x", "c"]


def test_inputs_are_not_mutated():
    model, _ = _qdq_model()
    before = model.SerializeToString()
    for fn in (qt.remove_qdq, qt.convert_s8s8_to_u8s8, qt.convert_fp32_to_fp16):
        fn(model)
    assert model.SerializeToString() == before
