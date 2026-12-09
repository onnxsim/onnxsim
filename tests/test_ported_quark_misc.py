"""Tests for the C++ ports in ``onnxsim/ported_quark_misc.cpp``:
``quantize_dynamic_integer`` (onnxsim/quark_dynamic.py),
``convert_fp16_scale_to_fp32`` (onnxsim/quark_fp16.py) and
``workaround_ort_matmul_nbits_axis0_bug``
(onnxsim/ort_matmul_nbits_workaround.py), through the pass registry and the
Python wrappers that now delegate to it."""

import numpy as np
import onnx
import pytest
from onnx import TensorProto, numpy_helper, parser

import onnxsim
from onnxsim.ort_matmul_nbits_workaround import workaround_ort_matmul_nbits_axis0_bug
from onnxsim.quark_dynamic import quantize_dynamic_integer
from onnxsim.quark_fp16 import convert_fp16_scale_to_fp32

RNG = np.random.default_rng(0)


def _model(body, initializer=(), opset=17, ir_version=9):
    model = parser.parse_model(
        f'<ir_version: {ir_version}, opset_import: ["": {opset}]> {body}'
    )
    model.graph.initializer.extend(initializer)
    return model


def _ops(m):
    return [n.op_type for n in m.graph.node]


def _inits(m):
    return {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}


def _matmul(w, opset=17):
    k, n = w.shape
    return _model(
        f"g (float[3,{k}] x) => (float[3,{n}] y) {{ y = MatMul(x, w) }}",
        [numpy_helper.from_array(w, "w")],
        opset=opset,
    )


def _ref_weight_params(w, weight_dtype):
    """The original Python implementation's weight parameters (float32
    arithmetic, round half to even)."""
    if weight_dtype == "int8":
        absmax = max(float(np.abs(w).max()), 1e-12)
        scale = absmax / 127.0
        q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
        return q, np.float32(scale), 0
    lo = np.float32(min(float(w.min()), 0.0))
    hi = np.float32(max(float(w.max()), 0.0))
    scale = np.float32((hi - lo) / np.float32(255.0))
    if not scale > 0:
        scale = np.float32(1.0)
    zp = int(np.clip(np.round(-lo / scale), 0, 255))
    q = np.clip(np.round(w / scale) + zp, 0, 255).astype(np.uint8)
    return q, scale, zp


def test_passes_are_registered_with_their_options():
    passes = {p["name"]: p for p in onnxsim.list_passes()}
    dyn = passes["quantize_dynamic_integer"]
    opts = {o["name"]: o for o in dyn["options"]}
    assert opts["weight_dtype"]["default"] == "uint8"
    assert opts["exclude_nodes"]["default"] == []
    assert opts["op_types"]["default"] is None
    fp16 = passes["convert_fp16_scale_to_fp32"]
    assert {o["name"] for o in fp16["options"]} == {"include", "exclude"}
    assert passes["workaround_ort_matmul_nbits_axis0_bug"]["options"] == []
    for name in (
        "quantize_dynamic_integer",
        "convert_fp16_scale_to_fp32",
        "workaround_ort_matmul_nbits_axis0_bug",
    ):
        assert passes[name]["returns_model"]


# -- quantize_dynamic_integer --------------------------------------------------


@pytest.mark.parametrize("weight_dtype", ["uint8", "int8"])
@pytest.mark.parametrize(
    "kind", ["normal", "positive", "ties", "zeros"], ids=lambda k: k
)
def test_dynamic_weight_parameters_match_the_reference(weight_dtype, kind):
    shape = (int(RNG.integers(2, 9)), int(RNG.integers(1, 7)))
    if kind == "normal":
        w = RNG.standard_normal(shape).astype(np.float32)
    elif kind == "positive":
        w = np.abs(RNG.standard_normal(shape)).astype(np.float32) + 0.1
    elif kind == "ties":
        w = (RNG.integers(-20, 20, shape) * 0.5).astype(np.float32)
    else:
        w = np.zeros(shape, np.float32)
    m = _matmul(w)
    result = onnxsim.run_pass("quantize_dynamic_integer", m, weight_dtype=weight_dtype)
    assert result.info == {"changed": True}
    q = result.model
    assert _ops(q) == ["DynamicQuantizeLinear", "MatMulInteger", "Cast", "Mul", "Mul"]
    inits = _inits(q)
    rq, rs, rz = _ref_weight_params(w, weight_dtype)
    np.testing.assert_array_equal(inits["w_quantized"], rq)
    assert inits["w_quantized"].dtype == rq.dtype
    assert inits["w_scale"] == rs and inits["w_scale"].dtype == np.float32
    assert int(inits["w_zero_point"]) == rz
    assert "w" not in inits
    names = [n.name for n in q.graph.node]
    assert names[0] == "x_QuantizeLinear"
    assert q.graph.node[3].output[0] == "x_scale_w_scale_mul:0"
    assert q.graph.node[4].output[0] == "y"


def test_dynamic_wrapper_matches_the_registry_and_keeps_the_input():
    w = RNG.standard_normal((8, 5)).astype(np.float32)
    m = _matmul(w)
    before = m.SerializeToString()
    via_wrapper = quantize_dynamic_integer(m, weight_dtype="int8")
    via_registry = onnxsim.run_pass(
        "quantize_dynamic_integer", m, weight_dtype="int8"
    ).model
    assert via_wrapper.SerializeToString() == via_registry.SerializeToString()
    assert m.SerializeToString() == before
    with pytest.raises(ValueError, match="weight_dtype"):
        quantize_dynamic_integer(m, weight_dtype="int4")
    with pytest.raises(ValueError, match="weight_dtype"):
        onnxsim.run_pass("quantize_dynamic_integer", m, weight_dtype="int4")


def test_dynamic_exclude_and_op_types():
    w = RNG.standard_normal((8, 5)).astype(np.float32)
    m = _matmul(w)
    m.graph.node[0].name = "mm"
    for kwargs in (
        {"exclude_nodes": ["mm"]},
        {"exclude_nodes": ["y"]},
        {"op_types": ["Conv"]},
    ):
        result = onnxsim.run_pass("quantize_dynamic_integer", m, **kwargs)
        assert result.info == {"changed": False}
        assert _ops(result.model) == ["MatMul"]
        assert _ops(quantize_dynamic_integer(m, **kwargs)) == ["MatMul"]
    assert "MatMulInteger" in _ops(quantize_dynamic_integer(m, op_types=["MatMul"]))
    assert _ops(quantize_dynamic_integer(m))[1] == "MatMulInteger"
    assert quantize_dynamic_integer(m).graph.node[1].name == "mm_quant"


@pytest.mark.parametrize("opset", [9, 10])
def test_dynamic_below_opset_11_is_unfused(opset):
    m = _matmul(RNG.standard_normal((8, 5)).astype(np.float32), opset=opset)
    q = quantize_dynamic_integer(m)
    assert _ops(q)[:9] == [
        "ReduceMin",
        "ReduceMax",
        "Sub",
        "Div",
        "Sub",
        "Div",
        "Floor",
        "Cast",
        "QuantizeLinear",
    ]
    consts = {t.name: t for t in q.graph.initializer}
    # helper.make_tensor's encoding (float_data), as the original emitted
    assert list(consts["fixed_quantization_range_uint8"].float_data) == [255.0]
    assert list(consts["fixed_zero"].float_data) == [0.0]


def test_dynamic_shared_input_and_weight_are_quantized_once():
    w = RNG.standard_normal((8, 5)).astype(np.float32)
    m = _model(
        "g (float[3,8] x) => (float[3,5] y, float[3,5] z) { y = MatMul(x, w)  z = MatMul(x, w) }",
        [numpy_helper.from_array(w, "w")],
    )
    q = quantize_dynamic_integer(m)
    assert _ops(q).count("DynamicQuantizeLinear") == 1
    assert [t.name for t in q.graph.initializer] == [
        "w_quantized",
        "w_scale",
        "w_zero_point",
    ]


@pytest.mark.parametrize("trans_b", [0, 1])
@pytest.mark.parametrize("bias", [True, False])
def test_dynamic_gemm(trans_b, bias):
    w = RNG.standard_normal((5, 8) if trans_b else (8, 5)).astype(np.float32)
    inits = [numpy_helper.from_array(w, "w")]
    args = "x, w"
    if bias:
        inits.append(
            numpy_helper.from_array(RNG.standard_normal(5).astype(np.float32), "b")
        )
        args += ", b"
    m = _model(
        f"g (float[3,8] x) => (float[3,5] y) {{ y = Gemm<transB={trans_b}>({args}) }}",
        inits,
    )
    q = quantize_dynamic_integer(m)
    assert "MatMulInteger" in _ops(q)
    wname = "w_T" if trans_b else "w"
    assert wname + "_quantized" in _inits(q)
    # The graph output is produced (the Python original left it dangling for
    # a Gemm without a bias).
    produced = {y for n in q.graph.node for y in n.output}
    assert "y" in produced
    onnx.checker.check_model(q)
    ort = pytest.importorskip("onnxruntime")
    x = RNG.standard_normal((3, 8)).astype(np.float32)
    run = lambda mm: ort.InferenceSession(  # noqa: E731
        mm.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, {"x": x})[0]
    ref, got = run(m), run(q)
    assert np.linalg.norm(ref - got) / np.linalg.norm(ref) < 0.03


def test_dynamic_conv_with_bias_and_untouched_cases():
    m = _model(
        "g (float[1,3,6,6] x) => (float y, float z) {"
        " y = Conv<pads=[1,1,1,1]>(x, w, b)"
        " z = Conv<group=3>(x, dw) }",
        [
            numpy_helper.from_array(
                RNG.standard_normal((4, 3, 3, 3)).astype(np.float32), "w"
            ),
            numpy_helper.from_array(RNG.standard_normal(4).astype(np.float32), "b"),
            numpy_helper.from_array(
                RNG.standard_normal((3, 1, 3, 3)).astype(np.float32), "dw"
            ),
        ],
    )
    q = quantize_dynamic_integer(m)
    assert _ops(q) == [
        "DynamicQuantizeLinear",
        "ConvInteger",
        "Cast",
        "Mul",
        "Mul",
        "Reshape",
        "Add",
        "Conv",  # group 3 stays float
    ]
    conv_int = q.graph.node[1]
    assert [a.name for a in conv_int.attribute] == ["pads"]
    np.testing.assert_array_equal(_inits(q)["y_bias_reshape_shape"], [1, -1, 1, 1])
    assert q.graph.node[4].output[0] == "yquant_scaled_output"


# -- convert_fp16_scale_to_fp32 -------------------------------------------------


def _fp16_qdq():
    m = _model(
        "g (float16[2,3] x) => (float16[2,3] y) {"
        " q = QuantizeLinear(x, s, z)"
        " d = DequantizeLinear(q, s, z)"
        " y = Relu(d) }",
        [
            numpy_helper.from_array(np.array(0.25, np.float16), "s"),
            numpy_helper.from_array(np.array(3, np.uint8), "z"),
        ],
        opset=21,
    )
    for n, name in zip(m.graph.node, ["q", "dq", "relu"]):
        n.name = name
    return m


def test_fp16_whole_graph_conversion():
    m = _fp16_qdq()
    result = onnxsim.run_pass("convert_fp16_scale_to_fp32", m)
    assert result.info == {"changed": True}
    out = result.model
    assert _ops(out) == ["Cast", "QuantizeLinear", "DequantizeLinear", "Relu", "Cast"]
    assert [n.name for n in out.graph.node] == ["x_Cast_0", "q", "dq", "relu", "y_Cast"]
    s = next(t for t in out.graph.initializer if t.name == "s")
    assert s.data_type == TensorProto.FLOAT and numpy_helper.to_array(s) == 0.25
    # the FP16 interface is kept
    assert out.graph.input[0].type.tensor_type.elem_type == TensorProto.FLOAT16
    assert out.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT16
    assert out.graph.node[-1].attribute[0].i == TensorProto.FLOAT16
    wrapped = convert_fp16_scale_to_fp32(m)
    assert wrapped.SerializeToString() == out.SerializeToString()
    ort = pytest.importorskip("onnxruntime")
    x = (RNG.standard_normal((2, 3)) * 4).astype(np.float16)
    got = ort.InferenceSession(
        out.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, {"x": x})[0]
    assert got.dtype == np.float16
    q = np.clip(np.round(x.astype(np.float32) / 0.25) + 3, 0, 255)
    np.testing.assert_array_equal(got, np.maximum((q - 3) * 0.25, 0).astype(np.float16))


def test_fp16_exclude_keeps_nodes_and_casts_back_at_the_boundary():
    m = _fp16_qdq()
    out = convert_fp16_scale_to_fp32(m, exclude=["relu", "not-a-node"])
    names = [n.name for n in out.graph.node]
    # the DequantizeLinear output is cast back to FP16 for the excluded Relu,
    # and no output Cast is added when a selection is given
    assert "d_Cast_0" in names and "y_Cast" not in names
    relu = next(n for n in out.graph.node if n.name == "relu")
    assert list(relu.input) == ["d_Cast_0_output"]
    cast = next(n for n in out.graph.node if n.name == "d_Cast_0")
    assert cast.attribute[0].i == TensorProto.FLOAT16
    out2 = convert_fp16_scale_to_fp32(m, include=["q"])
    assert out2.SerializeToString() != out.SerializeToString()


def test_fp16_float_model_is_reported_unchanged():
    m = _matmul(RNG.standard_normal((4, 3)).astype(np.float32))
    m.graph.node[0].name = "mm"
    result = onnxsim.run_pass("convert_fp16_scale_to_fp32", m)
    assert result.info == {"changed": False}
    assert result.model.SerializeToString() == m.SerializeToString()


# -- workaround_ort_matmul_nbits_axis0_bug --------------------------------------


def _int4_axis0_model(k=32, n=16, seed=0):
    rng = np.random.default_rng(seed)
    w = (rng.standard_normal((k, n)) * 0.5).astype(np.float32)
    m = _model(
        f"g (float[batch,{k}] X) => (float[batch,{n}] Y) {{ Y = MatMul(X, W) }}",
        [numpy_helper.from_array(w, "W")],
        opset=21,
        ir_version=10,
    )
    return onnxsim.quantize_weight_only_int4(m)


def test_workaround_transposes_the_codes_exactly():
    quant = _int4_axis0_model()
    dq = next(n for n in quant.graph.node if n.op_type == "DequantizeLinear")
    assert next(a.i for a in dq.attribute if a.name == "axis") == 0
    result = onnxsim.run_pass("workaround_ort_matmul_nbits_axis0_bug", quant)
    assert result.info == {"changed": True}
    fixed = result.model
    inits = _inits(fixed)
    for name in dq.input:
        np.testing.assert_array_equal(inits[name + "_axis1"], inits[name].T)
    new_dq = next(n for n in fixed.graph.node if n.name.endswith("_axis1_dq_node"))
    assert [(a.name, a.i) for a in new_dq.attribute][0] == ("axis", 1)
    transpose = next(n for n in fixed.graph.node if n.op_type == "Transpose")
    assert list(transpose.attribute[0].ints) == [1, 0]
    matmul = next(n for n in fixed.graph.node if n.op_type == "MatMul")
    assert matmul.input[1] == transpose.output[0]
    # inserted right before the MatMul
    ops = _ops(fixed)
    assert ops[ops.index("MatMul") - 2 : ops.index("MatMul")] == [
        "DequantizeLinear",
        "Transpose",
    ]
    ort = pytest.importorskip("onnxruntime")
    x = np.random.default_rng(1).standard_normal((4, 32)).astype(np.float32)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    ref = ort.InferenceSession(
        quant.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"]
    ).run(None, {"X": x})[0]
    got = ort.InferenceSession(
        fixed.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, {"X": x})[0]
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_workaround_wrapper_accepts_a_path(tmp_path):
    quant = _int4_axis0_model(seed=3)
    path = str(tmp_path / "q.onnx")
    onnx.save(quant, path)
    from_path = workaround_ort_matmul_nbits_axis0_bug(path)
    from_model = workaround_ort_matmul_nbits_axis0_bug(quant)
    assert from_path.SerializeToString() == from_model.SerializeToString()


def test_workaround_leaves_other_layouts_alone():
    m = _model(
        "g (float[1,4] x) => (float[1,2] y) {"
        " wd = DequantizeLinear<axis=1, block_size=2>(w, s)"
        " y = Gemm<transB=1>(x, wd) }",
        [
            numpy_helper.from_array(np.arange(8, dtype=np.int8).reshape(2, 4), "w"),
            numpy_helper.from_array(np.ones((2, 2), np.float32), "s"),
        ],
        opset=21,
        ir_version=10,
    )
    result = onnxsim.run_pass("workaround_ort_matmul_nbits_axis0_bug", m)
    assert result.info == {"changed": False}
    assert result.model.SerializeToString() == m.SerializeToString()
