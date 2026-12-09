"""The C++ port of onnxsim/full_qdq.py (onnxsim/ported_full_qdq.cpp) through the
pass registry, and the Python wrappers that now delegate to it."""

import numpy as np
import onnx
import pytest
from onnx import numpy_helper, parser

import onnxsim
from onnxsim.full_qdq import (
    quantize_full_qdq,
    quantized_io,
    sampling_coordinate_tensors,
)

PASSES = (
    "quantize_full_qdq",
    "list_full_qdq_activations",
    "quantized_io",
    "sampling_coordinate_tensors",
)


def _model(body, initializer=(), opset=17, extra_opsets=""):
    model = parser.parse_model(
        f'<ir_version: 8, opset_import: ["": {opset}{extra_opsets}]> {body}'
    )
    model.graph.initializer.extend(initializer)
    return model


def _conv_relu_pool():
    rng = np.random.default_rng(0)
    return _model(
        """
        g (float[1,2,4,4] x) => (float[1,3,2,2] y) {
          c = Conv (x, W, B)
          r = Relu (c)
          y = MaxPool <kernel_shape=[2,2], strides=[2,2]> (r)
        }""",
        [
            numpy_helper.from_array(
                rng.standard_normal((3, 2, 1, 1)).astype(np.float32), "W"
            ),
            numpy_helper.from_array(rng.standard_normal(3).astype(np.float32), "B"),
        ],
    )


RANGES = {"x": (-1.0, 1.0), "c": (-2.0, 3.0), "r": (0.0, 3.0), "y": (0.0, 3.0)}


def _inits(model):
    return {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}


def _producer(model, name):
    return next(n for n in model.graph.node if name in n.output)


def test_passes_are_registered():
    names = {p["name"] for p in onnxsim.list_passes()}
    assert set(PASSES) <= names


def test_list_full_qdq_activations():
    res = onnxsim.run_pass("list_full_qdq_activations", _conv_relu_pool())
    assert res.info["names"] == ["x", "c", "r", "y"]
    assert res.model is not None  # the model to calibrate


def test_quantize_full_qdq_pass_folds_relu_and_shares_pool_params():
    res = onnxsim.run_pass("quantize_full_qdq", _conv_relu_pool(), ranges=RANGES)
    m = res.model
    ops = [n.op_type for n in m.graph.node]
    assert "Relu" not in ops
    assert ops.count("QuantizeLinear") == 3
    conv = _producer(m, "r/f")
    assert conv.op_type == "Conv"
    inits = _inits(m)
    w_dq = _producer(m, conv.input[1])
    assert inits[w_dq.input[0]].dtype == np.int8
    assert inits[w_dq.input[1]].shape == (3,)
    b_dq = _producer(m, conv.input[2])
    assert inits[b_dq.input[0]].dtype == np.int32
    x_scale = inits[_producer(m, "x/q").input[1]]
    np.testing.assert_array_equal(
        inits[b_dq.input[1]], (x_scale * inits[w_dq.input[1]]).astype(np.float32)
    )
    assert inits[_producer(m, "r/q").input[2]] == 0
    assert res.info["warnings"] == []


def test_wrapper_matches_pass():
    model = _conv_relu_pool()
    via_pass = onnxsim.run_pass("quantize_full_qdq", model, ranges=RANGES).model
    via_wrapper = quantize_full_qdq(model, ranges=RANGES)
    assert via_pass.SerializeToString() == via_wrapper.SerializeToString()


def test_wrapper_options_reach_the_pass():
    model = _conv_relu_pool()
    q = quantize_full_qdq(
        model,
        ranges=RANGES,
        activation_dtype="int8",
        per_channel=False,
        tensor_symmetric={"x": True},
        keep_constants=["nothing"],
    )
    inits = _inits(q)
    conv = next(n for n in q.graph.node if n.op_type == "Conv")
    assert inits[_producer(q, conv.input[1]).input[1]].shape == ()
    assert inits[_producer(q, "x/q").input[2]].dtype == np.int8


def test_missing_ranges_without_calibration_data_raise():
    with pytest.raises(ValueError, match="no calibration data and no ranges for 3"):
        quantize_full_qdq(_conv_relu_pool(), ranges={"x": (0.0, 1.0)})
    with pytest.raises(ValueError, match="no calibration data and no ranges"):
        onnxsim.run_pass("quantize_full_qdq", _conv_relu_pool(), ranges={})


def test_bad_options_raise():
    with pytest.raises(ValueError, match="unsupported weight_dtype"):
        onnxsim.run_pass(
            "quantize_full_qdq", _conv_relu_pool(), ranges=RANGES, weight_dtype="uint16"
        )
    with pytest.raises(NotImplementedError):
        quantize_full_qdq(
            _conv_relu_pool(), ranges=RANGES, reduce_range=True, power_of_two=True
        )


def test_wrapper_calibrates_missing_ranges():
    rng = np.random.default_rng(1)
    data = [
        {"x": rng.standard_normal((1, 2, 4, 4)).astype(np.float32)} for _ in range(2)
    ]
    q = quantize_full_qdq(_conv_relu_pool(), calibration_data=data)
    assert sum(n.op_type == "QuantizeLinear" for n in q.graph.node) == 3


def test_quark_rules_warning_is_reemitted():
    with pytest.warns(UserWarning, match="reaches below zero"):
        quantize_full_qdq(
            _conv_relu_pool(),
            ranges={**RANGES, "r": (-0.5, 3.0)},
            remove_qdq_after=["Relu"],
            fold_activation=True,
        )


def test_contrib_op_quantized_and_masked_from_shape_inference():
    m = _model(
        """
        g (float[1,4] x) => (float[1,4] y) {
          g1 = com.microsoft.Gelu (x)
          y = Tanh (g1)
        }""",
        extra_opsets=', "com.microsoft": 1',
    )
    # Python's onnx has no com.microsoft schemas: g1 is not known to be float
    names = onnxsim.run_pass("list_full_qdq_activations", m, contrib_ops=["Gelu"]).info[
        "names"
    ]
    assert names == ["x", "y"]


def test_quantized_io_pass_and_wrapper():
    q = quantize_full_qdq(_conv_relu_pool(), ranges=RANGES, per_channel=False)
    res = onnxsim.run_pass("quantized_io", q, nhwc_inputs=["x"])
    assert res.info["order"] == ["x", "y"]
    assert res.info["tensors"]["x"]["layout"] == "nhwc"
    m, info = quantized_io(q, nhwc_inputs=["x"])
    assert m.SerializeToString() == res.model.SerializeToString()
    assert list(info) == ["x", "y"]
    assert info["x"]["dtype"] == "uint8" and info["x"]["zero_point"] == 128
    assert info["x"]["layout"] == "nhwc"
    assert [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim] == [
        1,
        4,
        4,
        2,
    ]
    assert m.graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.UINT8


def test_sampling_coordinate_tensors():
    m = _model(
        """
        g (float[1,3,4,4] x, float[1,4,4,2] ref, float[1,4,4,8] h) => (float[1,3,4,4] y) {
          off = MatMul (h, Wo)
          g1 = Add (ref, off)
          g2 = Tanh (g1)
          y = GridSample (x, g2)
        }""",
        [numpy_helper.from_array(np.ones((8, 2), np.float32), "Wo")],
    )
    want = ["g2", "g1", "off", "ref"]
    assert onnxsim.run_pass("sampling_coordinate_tensors", m).info["names"] == want
    assert sampling_coordinate_tensors(m) == want
    assert sampling_coordinate_tensors(m, ("Tanh",)) == ["g2"]
